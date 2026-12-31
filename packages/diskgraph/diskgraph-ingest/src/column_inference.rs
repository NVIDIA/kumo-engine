// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Infer stage-extension [`ColumnSpec`]s from a parquet file's Arrow schema.
//!
//! Shared by the TT-NG stage-ingest callers (the PQL path in
//! `diskgraph-pybind/src/tt_executor.rs` and the source-agnostic path in
//! `diskgraph-train-table/src/tt_stage_ingest.rs`), both of which feed the
//! result into [`crate::ingest_stage_extension_with_resolution`]. Sits next to that primitive
//! and owns the dtype/timestamp-unit/semantic-type mapping so the two callers
//! stay byte-for-byte identical.

use std::path::Path;

use anyhow::{Context, Result};
use arrow_schema::DataType;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::graph_config::{ColumnSpec, IngestedType, SemanticType, TimestampUnit};
use diskgraph_core::tt_builder::{PRIMARY_ENTITY_COL, TIMESTAMP_COL, PRIMARY_TARGET_COL, WEIGHT_COL};

/// Infer `ColumnSpec`s for a TT stage parquet from its Arrow schema.
pub fn infer_stage_columns(parquet_path: &Path) -> Result<Vec<ColumnSpec>> {
    let file = std::fs::File::open(parquet_path)
        .with_context(|| format!("opening stage parquet {}", parquet_path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("reading parquet schema {}", parquet_path.display()))?;
    builder
        .schema()
        .fields()
        .iter()
        .map(|field| {
            let ingested_dtype = arrow_dtype_to_ingested(field.data_type()).ok_or_else(|| {
                anyhow::anyhow!(
                    "unsupported TT stage column {} dtype {:?}",
                    field.name(),
                    field.data_type()
                )
            })?;
            let fixed_len = match field.data_type() {
                DataType::FixedSizeList(elem, len)
                    if *len >= 0
                        && !matches!(elem.data_type(), DataType::Utf8 | DataType::LargeUtf8) =>
                {
                    Some(*len as usize)
                }
                _ => None,
            };
            Ok(ColumnSpec {
                source_name: None,
                name: field.name().clone(),
                source_dtype: Some(format!("{:?}", field.data_type())),
                ingested_dtype,
                fixed_len,
                timestamp_format: None,
                timestamp_unit: match field.data_type() {
                    DataType::Timestamp(unit, _) => Some(match unit {
                        arrow_schema::TimeUnit::Second => TimestampUnit::Seconds,
                        arrow_schema::TimeUnit::Millisecond => TimestampUnit::Millis,
                        arrow_schema::TimeUnit::Microsecond => TimestampUnit::Micros,
                        arrow_schema::TimeUnit::Nanosecond => TimestampUnit::Nanos,
                    }),
                    _ => None,
                },
                precision: None,
                scale: None,
                semantic_type: infer_semantic_type(field.name(), field.data_type()),
                multicategorical_delimiter: None,
            })
        })
        .collect()
}

fn arrow_dtype_to_ingested(dtype: &DataType) -> Option<IngestedType> {
    match dtype {
        DataType::Int8 => Some(IngestedType::Int8),
        DataType::Int16 => Some(IngestedType::Int16),
        DataType::Int32 => Some(IngestedType::Int32),
        DataType::Int64 => Some(IngestedType::Int64),
        DataType::UInt8 => Some(IngestedType::UInt8),
        DataType::UInt16 => Some(IngestedType::UInt16),
        DataType::UInt32 => Some(IngestedType::UInt32),
        DataType::UInt64 => Some(IngestedType::UInt64),
        DataType::Float32 => Some(IngestedType::Float32),
        DataType::Float64 => Some(IngestedType::Float64),
        DataType::Boolean => Some(IngestedType::Bool),
        DataType::Utf8 | DataType::LargeUtf8 => Some(IngestedType::String),
        DataType::Binary | DataType::LargeBinary => Some(IngestedType::Bytes),
        DataType::Date32 => Some(IngestedType::Date),
        DataType::Timestamp(_, _) => Some(IngestedType::Timestamp),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _) => {
            if let DataType::FixedSizeList(_, len) = dtype {
                if *len < 0 {
                    return None;
                }
            }
            match field.data_type() {
                DataType::Float16 => Some(IngestedType::Float16Array),
                DataType::Float32 => Some(IngestedType::Float32Array),
                DataType::Float64 => Some(IngestedType::Float64Array),
                DataType::Int64 => Some(IngestedType::Int64Array),
                DataType::Utf8 | DataType::LargeUtf8 => Some(IngestedType::StringArray),
                _ => None,
            }
        }
        _ => None,
    }
}

fn infer_semantic_type(name: &str, dtype: &DataType) -> Option<SemanticType> {
    if name == PRIMARY_ENTITY_COL {
        return Some(SemanticType::Id);
    }
    if name == TIMESTAMP_COL || matches!(dtype, DataType::Timestamp(_, _) | DataType::Date32) {
        return Some(SemanticType::Timestamp);
    }
    if name == PRIMARY_TARGET_COL || name == WEIGHT_COL {
        return Some(SemanticType::Numerical);
    }
    match dtype {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float32
        | DataType::Float64 => Some(SemanticType::Numerical),
        DataType::Boolean => Some(SemanticType::Categorical),
        DataType::Utf8 | DataType::LargeUtf8 => Some(SemanticType::Categorical),
        DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _) => {
            Some(SemanticType::Sequence)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_array::builder::{
        FixedSizeListBuilder, Float16Builder, Float32Builder, Float64Builder, Int64Builder,
        LargeListBuilder, ListBuilder, StringBuilder,
    };
    use arrow_array::{ArrayRef, Int64Array, RecordBatch};
    use arrow_schema::{Field, Schema};
    use half::f16;
    use parquet::arrow::ArrowWriter;

    #[test]
    fn infer_stage_columns_handles_lists_and_fixed_size_lists() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stage.parquet");

        let mut list_f16 = ListBuilder::new(Float16Builder::new());
        list_f16.values().append_slice(&[f16::from_f32(1.0), f16::from_f32(2.0)]);
        list_f16.append(true);

        let mut large_list_f32 = LargeListBuilder::new(Float32Builder::new());
        large_list_f32.values().append_slice(&[1.0f32, 2.0f32]);
        large_list_f32.append(true);

        let mut fsl_f16 = FixedSizeListBuilder::new(Float16Builder::new(), 4);
        fsl_f16
            .values()
            .append_slice(&[f16::from_f32(1.0); 4]);
        fsl_f16.append(true);

        let mut fsl_f32 = FixedSizeListBuilder::new(Float32Builder::new(), 3);
        fsl_f32.values().append_slice(&[1.0f32, 2.0, 3.0]);
        fsl_f32.append(true);

        let mut fsl_f64 = FixedSizeListBuilder::new(Float64Builder::new(), 2);
        fsl_f64.values().append_slice(&[1.0f64, 2.0]);
        fsl_f64.append(true);

        let mut fsl_i64 = FixedSizeListBuilder::new(Int64Builder::new(), 2);
        fsl_i64.values().append_slice(&[10i64, 20]);
        fsl_i64.append(true);

        let mut fsl_str = FixedSizeListBuilder::new(StringBuilder::new(), 2);
        fsl_str.values().append_value("a");
        fsl_str.values().append_value("b");
        fsl_str.append(true);

        let arrays: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(list_f16.finish()),
            Arc::new(large_list_f32.finish()),
            Arc::new(fsl_f16.finish()),
            Arc::new(fsl_f32.finish()),
            Arc::new(fsl_f64.finish()),
            Arc::new(fsl_i64.finish()),
            Arc::new(fsl_str.finish()),
        ];
        let schema = Arc::new(Schema::new(vec![
            Field::new(PRIMARY_ENTITY_COL, DataType::Int64, false),
            Field::new("list_f16", arrays[1].data_type().clone(), true),
            Field::new("large_list_f32", arrays[2].data_type().clone(), true),
            Field::new("fsl_f16", arrays[3].data_type().clone(), true),
            Field::new("fsl_f32", arrays[4].data_type().clone(), true),
            Field::new("fsl_f64", arrays[5].data_type().clone(), true),
            Field::new("fsl_i64", arrays[6].data_type().clone(), true),
            Field::new("fsl_str", arrays[7].data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let cols = infer_stage_columns(&path).unwrap();
        let by_name = |name: &str| cols.iter().find(|c| c.name == name).unwrap();

        assert_eq!(by_name("list_f16").ingested_dtype, IngestedType::Float16Array);
        assert_eq!(by_name("list_f16").fixed_len, None);
        assert_eq!(by_name("list_f16").semantic_type, Some(SemanticType::Sequence));

        assert_eq!(
            by_name("large_list_f32").ingested_dtype,
            IngestedType::Float32Array
        );
        assert_eq!(by_name("large_list_f32").fixed_len, None);

        assert_eq!(by_name("fsl_f16").ingested_dtype, IngestedType::Float16Array);
        assert_eq!(by_name("fsl_f16").fixed_len, Some(4));
        assert_eq!(by_name("fsl_f16").semantic_type, Some(SemanticType::Sequence));

        assert_eq!(by_name("fsl_f32").ingested_dtype, IngestedType::Float32Array);
        assert_eq!(by_name("fsl_f32").fixed_len, Some(3));
        assert_eq!(by_name("fsl_f32").semantic_type, Some(SemanticType::Sequence));

        assert_eq!(by_name("fsl_f64").ingested_dtype, IngestedType::Float64Array);
        assert_eq!(by_name("fsl_f64").fixed_len, Some(2));

        assert_eq!(by_name("fsl_i64").ingested_dtype, IngestedType::Int64Array);
        assert_eq!(by_name("fsl_i64").fixed_len, Some(2));

        assert_eq!(by_name("fsl_str").ingested_dtype, IngestedType::StringArray);
        assert_eq!(by_name("fsl_str").fixed_len, None);
    }
}

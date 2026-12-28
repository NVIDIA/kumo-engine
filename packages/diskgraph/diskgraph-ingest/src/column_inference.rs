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

use anyhow::{anyhow, Context, Result};
use arrow_schema::DataType;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::graph_config::{ColumnSpec, IngestedType, SemanticType, TimestampUnit};
use diskgraph_core::tt_builder::{PRIMARY_ENTITY_COL, PRIMARY_TARGET_COL, TIMESTAMP_COL, WEIGHT_COL};

/// Canonical Arrow `DataType` to DiskGraph `IngestedType` + type-metadata mapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowInferredType {
    pub ingested_dtype: IngestedType,
    pub fixed_len: Option<usize>,
    pub precision: Option<u32>,
    pub scale: Option<i32>,
}

/// Map an Arrow [`DataType`] to its canonical DiskGraph [`IngestedType`] along
/// with type-level metadata (`fixed_len`, `precision`, `scale`).
///
/// Shared by parquet schema inference (`diskgraph-infer`) and TT stage column
/// inference (`infer_stage_columns`) so the two paths stay in lockstep.
pub fn arrow_datatype_to_ingested_type(dtype: &DataType) -> Result<ArrowInferredType> {
    let mut fixed_len = None;
    let mut precision = None;
    let mut scale = None;
    let ingested_dtype = match dtype {
        DataType::Int8 => IngestedType::Int8,
        DataType::Int16 => IngestedType::Int16,
        DataType::Int32 => IngestedType::Int32,
        DataType::Int64 => IngestedType::Int64,
        DataType::UInt8 => IngestedType::UInt8,
        DataType::UInt16 => IngestedType::UInt16,
        DataType::UInt32 => IngestedType::UInt32,
        DataType::UInt64 => IngestedType::UInt64,
        DataType::Float32 => IngestedType::Float32,
        DataType::Float64 => IngestedType::Float64,
        DataType::Boolean => IngestedType::Bool,
        DataType::Utf8 | DataType::LargeUtf8 => IngestedType::String,
        DataType::Binary | DataType::LargeBinary => IngestedType::Bytes,
        DataType::FixedSizeBinary(len) => {
            if *len < 0 {
                return Err(anyhow!("invalid fixed-size binary length {}", len));
            }
            fixed_len = Some(*len as usize);
            IngestedType::Bytes
        }
        DataType::Date32 => IngestedType::Date,
        DataType::Timestamp(_, _) => IngestedType::Timestamp,
        DataType::Decimal128(p, s) => {
            precision = Some(*p as u32);
            scale = Some(*s as i32);
            IngestedType::Decimal128
        }
        DataType::Decimal256(p, s) => {
            precision = Some(*p as u32);
            scale = Some(*s as i32);
            IngestedType::Decimal256
        }
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _) => {
            let fsl_len = match dtype {
                DataType::FixedSizeList(_, len) => {
                    if *len < 0 {
                        return Err(anyhow!(
                            "invalid fixed-size list length {} for field {}",
                            len,
                            field.name()
                        ));
                    }
                    Some(*len as usize)
                }
                _ => None,
            };
            match field.data_type() {
                DataType::Float16 => {
                    fixed_len = fsl_len;
                    IngestedType::Float16Array
                }
                DataType::Float32 => {
                    fixed_len = fsl_len;
                    IngestedType::Float32Array
                }
                DataType::Float64 => {
                    fixed_len = fsl_len;
                    IngestedType::Float64Array
                }
                // Pick the smallest signed width that losslessly fits each Arrow
                // integer type, matching the scalar inference policy. UInt32/UInt64
                // stay on Int64Array (existing behavior — tightening that is
                // a separate change).
                DataType::Int8 => {
                    fixed_len = fsl_len;
                    IngestedType::Int8Array
                }
                DataType::Int16 | DataType::UInt8 => {
                    fixed_len = fsl_len;
                    IngestedType::Int16Array
                }
                DataType::Int32 | DataType::UInt16 => {
                    fixed_len = fsl_len;
                    IngestedType::Int32Array
                }
                DataType::Int64 | DataType::UInt32 | DataType::UInt64 => {
                    fixed_len = fsl_len;
                    IngestedType::Int64Array
                }
                DataType::Utf8 | DataType::LargeUtf8 => {
                    // GraphConfig validation and RowPack only support fixed_len
                    // on string/bytes scalars and numeric arrays, not StringArray.
                    IngestedType::StringArray
                }
                _ => {
                    return Err(anyhow!(
                        "unsupported list element type {} for field {}",
                        field.data_type(),
                        field.name()
                    ));
                }
            }
        }
        _ => return Err(anyhow!("unsupported arrow type {}", dtype)),
    };
    Ok(ArrowInferredType {
        ingested_dtype,
        fixed_len,
        precision,
        scale,
    })
}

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
            let inferred = arrow_datatype_to_ingested_type(field.data_type()).with_context(
                || {
                    format!(
                        "unsupported TT stage column {} dtype {:?}",
                        field.name(),
                        field.data_type()
                    )
                },
            )?;
            Ok(ColumnSpec {
                source_name: None,
                name: field.name().clone(),
                source_dtype: Some(format!("{:?}", field.data_type())),
                ingested_dtype: inferred.ingested_dtype,
                fixed_len: inferred.fixed_len,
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
                precision: inferred.precision,
                scale: inferred.scale,
                semantic_type: infer_semantic_type(field.name(), field.data_type()),
                multicategorical_delimiter: None,
            })
        })
        .collect()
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
        | DataType::Float64
        | DataType::Decimal128(_, _)
        | DataType::Decimal256(_, _) => Some(SemanticType::Numerical),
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

    #[test]
    fn arrow_datatype_to_ingested_type_covers_scalars_decimals_and_lists() {
        let item = |dt: DataType| Arc::new(Field::new("item", dt, true));

        // Scalars & metadata
        assert_eq!(
            arrow_datatype_to_ingested_type(&DataType::FixedSizeBinary(16)).unwrap(),
            ArrowInferredType {
                ingested_dtype: IngestedType::Bytes,
                fixed_len: Some(16),
                precision: None,
                scale: None,
            }
        );
        assert!(arrow_datatype_to_ingested_type(&DataType::FixedSizeBinary(-1)).is_err());

        assert_eq!(
            arrow_datatype_to_ingested_type(&DataType::Decimal128(18, 4)).unwrap(),
            ArrowInferredType {
                ingested_dtype: IngestedType::Decimal128,
                fixed_len: None,
                precision: Some(18),
                scale: Some(4),
            }
        );
        assert_eq!(
            arrow_datatype_to_ingested_type(&DataType::Decimal256(50, 6)).unwrap(),
            ArrowInferredType {
                ingested_dtype: IngestedType::Decimal256,
                fixed_len: None,
                precision: Some(50),
                scale: Some(6),
            }
        );

        // Signed & unsigned integer list widening policy
        let int_cases = [
            (DataType::Int8, IngestedType::Int8Array),
            (DataType::Int16, IngestedType::Int16Array),
            (DataType::UInt8, IngestedType::Int16Array),
            (DataType::Int32, IngestedType::Int32Array),
            (DataType::UInt16, IngestedType::Int32Array),
            (DataType::Int64, IngestedType::Int64Array),
            (DataType::UInt32, IngestedType::Int64Array),
            (DataType::UInt64, IngestedType::Int64Array),
            (DataType::Float16, IngestedType::Float16Array),
            (DataType::Float32, IngestedType::Float32Array),
            (DataType::Float64, IngestedType::Float64Array),
        ];
        for (elem, expected) in int_cases {
            let list = arrow_datatype_to_ingested_type(&DataType::List(item(elem.clone()))).unwrap();
            assert_eq!(list.ingested_dtype, expected);
            assert_eq!(list.fixed_len, None);

            let large =
                arrow_datatype_to_ingested_type(&DataType::LargeList(item(elem.clone()))).unwrap();
            assert_eq!(large.ingested_dtype, expected);
            assert_eq!(large.fixed_len, None);

            let fsl =
                arrow_datatype_to_ingested_type(&DataType::FixedSizeList(item(elem), 5)).unwrap();
            assert_eq!(fsl.ingested_dtype, expected);
            assert_eq!(fsl.fixed_len, Some(5));
        }

        // Utf8 / LargeUtf8 FixedSizeList leaves fixed_len = None
        for str_dt in [DataType::Utf8, DataType::LargeUtf8] {
            let fsl =
                arrow_datatype_to_ingested_type(&DataType::FixedSizeList(item(str_dt), 3)).unwrap();
            assert_eq!(fsl.ingested_dtype, IngestedType::StringArray);
            assert_eq!(fsl.fixed_len, None);
        }

        // Invalid / unsupported shapes error cleanly
        assert!(
            arrow_datatype_to_ingested_type(&DataType::FixedSizeList(item(DataType::Float32), -1))
                .is_err()
        );
        assert!(arrow_datatype_to_ingested_type(&DataType::List(item(DataType::Boolean))).is_err());
        assert!(arrow_datatype_to_ingested_type(&DataType::Null).is_err());
    }

    #[test]
    fn infer_stage_columns_propagates_decimal_fixed_binary_and_widened_int_lists() {
        use arrow_array::builder::{FixedSizeBinaryBuilder, UInt8Builder};
        use arrow_array::Decimal128Array;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stage_meta.parquet");

        let dec = Decimal128Array::from(vec![12345i128])
            .with_precision_and_scale(10, 2)
            .unwrap();

        let mut fsb = FixedSizeBinaryBuilder::new(16);
        fsb.append_value([0u8; 16]).unwrap();

        let mut fsl_u8 = FixedSizeListBuilder::new(UInt8Builder::new(), 3);
        fsl_u8.values().append_slice(&[1u8, 2, 3]);
        fsl_u8.append(true);

        let arrays: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(dec),
            Arc::new(fsb.finish()),
            Arc::new(fsl_u8.finish()),
        ];
        let schema = Arc::new(Schema::new(vec![
            Field::new(PRIMARY_ENTITY_COL, DataType::Int64, false),
            Field::new("amount", arrays[1].data_type().clone(), true),
            Field::new("raw_key", arrays[2].data_type().clone(), true),
            Field::new("u8_vec", arrays[3].data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let cols = infer_stage_columns(&path).unwrap();
        let by_name = |name: &str| cols.iter().find(|c| c.name == name).unwrap();

        assert_eq!(by_name("amount").ingested_dtype, IngestedType::Decimal128);
        assert_eq!(by_name("amount").precision, Some(10));
        assert_eq!(by_name("amount").scale, Some(2));
        assert_eq!(by_name("amount").semantic_type, Some(SemanticType::Numerical));

        assert_eq!(by_name("raw_key").ingested_dtype, IngestedType::Bytes);
        assert_eq!(by_name("raw_key").fixed_len, Some(16));
        assert_eq!(by_name("raw_key").semantic_type, None);

        assert_eq!(by_name("u8_vec").ingested_dtype, IngestedType::Int16Array);
        assert_eq!(by_name("u8_vec").fixed_len, Some(3));
        assert_eq!(by_name("u8_vec").semantic_type, Some(SemanticType::Sequence));
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parallel local Parquet footer/schema inspection backed by Rayon.

use std::fs::File;
use std::path::Path;

use arrow_schema::SchemaRef;
use parquet::arrow::arrow_reader::ArrowReaderMetadata;
use rayon::prelude::*;

/// Failure reading a Parquet footer/schema for a specific local path.
#[derive(Debug, thiserror::Error)]
pub enum ParquetSchemaError {
    #[error("num_threads must be positive")]
    InvalidThreadCount,
    #[error("failed to create Rayon thread pool: {0}")]
    ThreadPool(#[source] rayon::ThreadPoolBuildError),
    #[error("in '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("in '{path}': {source}")]
    Parquet {
        path: String,
        #[source]
        source: parquet::errors::ParquetError,
    },
}

fn read_single_parquet_schema(path: &str) -> Result<SchemaRef, ParquetSchemaError> {
    let file = File::open(Path::new(path)).map_err(|source| ParquetSchemaError::Io {
        path: path.to_string(),
        source,
    })?;
    let metadata = ArrowReaderMetadata::load(&file, Default::default()).map_err(|source| {
        ParquetSchemaError::Parquet {
            path: path.to_string(),
            source,
        }
    })?;
    Ok(metadata.schema().clone())
}

/// Read Arrow schemas from local Parquet footers in parallel, preserving input order.
pub fn read_parquet_schemas_parallel(
    paths: &[String],
    num_threads: Option<usize>,
) -> Result<Vec<SchemaRef>, ParquetSchemaError> {
    if matches!(num_threads, Some(0)) {
        return Err(ParquetSchemaError::InvalidThreadCount);
    }
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    if paths.len() == 1 || num_threads == Some(1) {
        return paths
            .iter()
            .map(|p| read_single_parquet_schema(p))
            .collect();
    }
    let work = || {
        paths
            .par_iter()
            .map(|p| read_single_parquet_schema(p))
            .collect::<Result<Vec<_>, _>>()
    };
    match num_threads {
        Some(n) => {
            let capped = n.min(paths.len());
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(capped)
                .build()
                .map_err(ParquetSchemaError::ThreadPool)?;
            pool.install(work)
        }
        None => work(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{ArrayRef, Float64Array, Int64Array, LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field, Schema, TimeUnit};
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;
    use tempfile::tempdir;

    fn write_parquet(path: &Path, schema: Schema, columns: Vec<ArrayRef>) {
        let file = File::create(path).unwrap();
        let schema_ref = Arc::new(schema);
        let batch = RecordBatch::try_new(schema_ref.clone(), columns).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema_ref, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    #[test]
    fn empty_paths_returns_empty() {
        assert!(read_parquet_schemas_parallel(&[], None).unwrap().is_empty());
        assert!(read_parquet_schemas_parallel(&[], Some(2))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn zero_threads_is_rejected() {
        let err = read_parquet_schemas_parallel(&[], Some(0)).unwrap_err();
        assert!(matches!(err, ParquetSchemaError::InvalidThreadCount));
    }

    #[test]
    fn reads_multiple_shards_in_order_preserving_types() {
        let dir = tempdir().unwrap();
        let p1 = dir.path().join("part-000.parquet");
        let p2 = dir.path().join("part-001.parquet");
        let p3 = dir.path().join("part-002.parquet");

        write_parquet(
            &p1,
            Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("val", DataType::Float64, true),
            ]),
            vec![
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(1.5)])) as ArrayRef,
            ],
        );
        write_parquet(
            &p2,
            Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("label", DataType::LargeUtf8, true),
            ]),
            vec![
                Arc::new(Int64Array::from(vec![2])) as ArrayRef,
                Arc::new(LargeStringArray::from(vec![Some("hello")])) as ArrayRef,
            ],
        );
        write_parquet(
            &p3,
            Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new(
                    "ts",
                    DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                    true,
                ),
            ]),
            vec![
                Arc::new(Int64Array::from(vec![3])) as ArrayRef,
                Arc::new(
                    arrow_array::TimestampMicrosecondArray::from(vec![Some(1000)])
                        .with_timezone("UTC"),
                ) as ArrayRef,
            ],
        );

        let paths: Vec<String> = [&p1, &p2, &p3]
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();

        for threads in [None, Some(1), Some(2), Some(8)] {
            let schemas = read_parquet_schemas_parallel(&paths, threads).unwrap();
            assert_eq!(schemas.len(), 3);
            assert_eq!(schemas[0].field(1).name(), "val");
            assert_eq!(schemas[0].field(1).data_type(), &DataType::Float64);
            assert_eq!(schemas[1].field(1).name(), "label");
            assert_eq!(schemas[1].field(1).data_type(), &DataType::LargeUtf8);
            assert_eq!(schemas[2].field(1).name(), "ts");
            assert_eq!(
                schemas[2].field(1).data_type(),
                &DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
            );
        }
    }

    #[test]
    fn reports_corrupt_and_missing_paths() {
        let dir = tempdir().unwrap();
        let corrupt = dir.path().join("broken.parquet");
        std::fs::write(&corrupt, b"not parquet").unwrap();
        let err = read_parquet_schemas_parallel(&[corrupt.to_string_lossy().into_owned()], Some(2))
            .unwrap_err();
        assert!(matches!(err, ParquetSchemaError::Parquet { .. }));
        assert!(err.to_string().contains("broken.parquet"));

        let missing = dir.path().join("absent.parquet");
        let err = read_parquet_schemas_parallel(&[missing.to_string_lossy().into_owned()], Some(2))
            .unwrap_err();
        assert!(matches!(err, ParquetSchemaError::Io { .. }));
        assert!(err.to_string().contains("absent.parquet"));
    }
}

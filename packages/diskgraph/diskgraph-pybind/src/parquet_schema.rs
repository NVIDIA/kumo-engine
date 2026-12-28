// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PyO3 binding for parallel local Parquet footer/schema inspection.

use arrow::pyarrow::ToPyArrow;
use arrow_schema::SchemaRef;
use diskgraph_ingest::parquet_schema::{read_parquet_schemas_parallel, ParquetSchemaError};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;

fn map_schema_err(err: ParquetSchemaError) -> PyErr {
    match err {
        ParquetSchemaError::InvalidThreadCount => PyValueError::new_err(err.to_string()),
        ParquetSchemaError::ThreadPool(_) | ParquetSchemaError::Io { .. } => {
            PyOSError::new_err(err.to_string())
        }
        ParquetSchemaError::Parquet { .. } => PyValueError::new_err(err.to_string()),
    }
}

/// Read PyArrow schemas for local Parquet files in parallel using Rayon.
///
/// Releases the GIL during footer I/O and deduplicates identical Arrow schemas
/// before exporting through the Arrow C Data Interface.
#[pyfunction]
#[pyo3(signature = (paths, num_threads=None))]
pub fn read_parquet_schema_parallel<'py>(
    py: Python<'py>,
    paths: Vec<String>,
    num_threads: Option<usize>,
) -> PyResult<Bound<'py, PyList>> {
    let schemas = py
        .detach(|| read_parquet_schemas_parallel(&paths, num_threads))
        .map_err(map_schema_err)?;

    // Deduplicate identical Arrow schemas so tables with thousands of identically
    // typed shards pay only one PyArrow C Data Interface export.
    let mut unique: Vec<(SchemaRef, Py<PyAny>)> = Vec::new();
    let mut py_schemas: Vec<Py<PyAny>> = Vec::with_capacity(schemas.len());
    for schema in schemas {
        if let Some((_, cached)) = unique
            .last()
            .filter(|(s, _)| s.as_ref() == schema.as_ref())
            .or_else(|| unique.iter().find(|(s, _)| s.as_ref() == schema.as_ref()))
        {
            py_schemas.push(cached.clone_ref(py));
        } else {
            let exported = schema.as_ref().to_pyarrow(py)?.unbind();
            py_schemas.push(exported.clone_ref(py));
            unique.push((schema, exported));
        }
    }
    PyList::new(py, py_schemas)
}

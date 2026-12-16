// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::{ensure, Context, Result};
use arrow::array::{Array, Int32Array, ListArray, RecordBatch};
use arrow::pyarrow::FromPyArrow;
use diskgraph_index::builder::task_index::{write_task_table, FittedBatch};
use diskgraph_rowpack::ValueRef;
use pyo3::prelude::*;
use std::path::PathBuf;

struct Batch(RecordBatch);

impl FittedBatch for Batch {
    fn append_row<'a>(&'a self, row: usize, values: &mut Vec<ValueRef<'a>>) -> Result<()> {
        for array in self.0.columns() {
            values.push(fitted_value(array.as_ref(), row)?);
        }
        Ok(())
    }
}

fn fitted_value(array: &dyn Array, row: usize) -> Result<ValueRef<'_>> {
    if array.is_null(row) {
        return Ok(ValueRef::Null);
    }
    if let Some(ids) = array.as_any().downcast_ref::<Int32Array>() {
        return Ok(ValueRef::Int32(ids.value(row)));
    }
    let lists = array
        .as_any()
        .downcast_ref::<ListArray>()
        .context("expected token lists")?;
    let ids = lists
        .values()
        .as_any()
        .downcast_ref::<Int32Array>()
        .context("expected int32 token IDs")?;
    ensure!(ids.null_count() == 0, "NULL token in a fitted list");
    let offsets = lists.value_offsets();
    let pieces = &ids.values()[offsets[row] as usize..offsets[row + 1] as usize];
    ensure!(
        pieces.len() <= diskgraph_rowpack::MAX_ARRAY_LEN,
        "fitted token list exceeds the RowPack limit of {} values",
        diskgraph_rowpack::MAX_ARRAY_LEN
    );
    Ok(ValueRef::Int32Array(pieces))
}

#[pyfunction]
pub fn _write_task_table(
    base: PathBuf,
    destination: PathBuf,
    table: String,
    raw: Vec<String>,
    fitted: Vec<(String, bool)>,
    relations: Vec<String>,
    encode: Py<PyAny>,
    py: Python<'_>,
) -> PyResult<()> {
    py.detach(|| {
        write_task_table(
            &base,
            &destination,
            &table,
            &raw,
            &fitted,
            &relations,
            |start, count| {
                Python::attach(|py| {
                    let obj = encode.bind(py).call1((start, count))?;
                    let batch = RecordBatch::from_pyarrow_bound(&obj)?;
                    ensure!(
                        batch.num_rows() == count && batch.num_columns() == fitted.len(),
                        "wrong fitted batch dimensions"
                    );
                    Ok(Batch(batch))
                })
            },
        )
    })
    .map_err(|e| {
        crate::DiskgraphConfigError::new_err(format!("writing fitted {table} rows: {e:#}"))
    })
}

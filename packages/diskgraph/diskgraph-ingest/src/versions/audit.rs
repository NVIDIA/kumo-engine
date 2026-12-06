// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::fs::File;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Date64Type, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType,
};
use arrow_array::{Array, ArrayRef, StringArray};
use arrow_schema::{DataType, TimeUnit as ArrowTimeUnit};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_core::time::{convert_trunc, TimeUnit};
use diskgraph_index::graph::TableReader;
use diskgraph_rowpack::{
    RowAccess, RowAccessHints, RowAccessStats, RowPackDecodeScratch, ValueRef,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value as JsonValue;

use super::gate::Refusal;
use super::roles::{column_roles, ColumnRoles};
use super::spec::AuditLogSpec;
use super::{reasons, CellChange, RefusalSample, VersionsReport};
use crate::graph_config::{GraphConfig, TableSpec};

struct Cell {
    node_id: u64,
    shard: usize,
    local: u64,
    column_index: usize,
    tick: i64,
    raw: i128,
}

pub(super) struct AuditTable<'a> {
    name: &'a str,
    table: &'a TableSpec,
    pk_idx: usize,
    reader: &'a TableReader,
    roles: ColumnRoles,
    create_idx: Option<usize>,
    clock: TimeUnit,
    access: RowAccess<'static>,
    seen: HashSet<(u64, usize, i128)>,
    buf: Vec<u8>,
    scratch: RowPackDecodeScratch,
}

impl<'a> AuditTable<'a> {
    pub(super) fn new(
        name: &'a str,
        table: &'a TableSpec,
        pk_idx: usize,
        reader: &'a TableReader,
        config: &GraphConfig,
        metadata: &DatasetMetadata,
    ) -> Result<Self> {
        let mut hints = vec![RowAccessHints::default(); 5];
        hints[0] = crate::build_row_access_hints(table).swap_remove(pk_idx);
        Ok(Self {
            name,
            table,
            pk_idx,
            reader,
            roles: column_roles(config, metadata, table)?,
            create_idx: table
                .create_time
                .as_ref()
                .and_then(|time| table.columns.iter().position(|c| &c.name == time)),
            clock: metadata.timestamp_unit,
            access: RowAccess::new(hints, RowAccessStats::new(None))
                .with_clock(TimeUnit::Nanoseconds),
            seen: HashSet::new(),
            buf: Vec::new(),
            scratch: RowPackDecodeScratch::default(),
        })
    }

    pub(super) fn gate(
        &mut self,
        audit: &AuditLogSpec,
        report: &mut VersionsReport,
        changes: &mut Vec<CellChange>,
    ) -> Result<()> {
        let mut row_order = 0u64;
        for path in &audit.paths {
            let file = File::open(path).with_context(|| format!("open audit log {path}"))?;
            let batches = ParquetRecordBatchReaderBuilder::try_new(file)
                .with_context(|| format!("read audit log {path}"))?
                .build()?;
            for batch in batches {
                let batch = batch.with_context(|| format!("read audit log {path}"))?;
                let roles = [
                    &audit.key,
                    &audit.changed_at,
                    &audit.column,
                    &audit.old_value,
                    &audit.new_value,
                ];
                let arrays = roles
                    .iter()
                    .map(|name| {
                        let array = batch.column_by_name(name).cloned();
                        array.ok_or_else(|| anyhow!("audit log {path} has no column {name}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.access.set_cols(&arrays);
                for row in 0..batch.num_rows() {
                    self.access.set_row(row);
                    let text = |role: usize| {
                        text_at(self.access.array(role)?, row)
                            .with_context(|| format!("audit log {path} column {}", roles[role]))
                    };
                    let column = text(2)?;
                    let old_value = text(3)?;
                    let new_value = text(4)?;
                    match self.check(row, column.as_deref())? {
                        Ok(cell) => changes.push(CellChange {
                            table: self.name.to_string(),
                            node_id: cell.node_id,
                            shard: cell.shard,
                            local: cell.local,
                            column: column.unwrap_or_default(),
                            column_index: cell.column_index,
                            tick: cell.tick,
                            raw_changed_at: cell.raw,
                            row_order,
                            old_value,
                            new_value,
                        }),
                        Err((reason, detail)) => report.refuse(
                            reason,
                            RefusalSample {
                                table: self.name.to_string(),
                                column,
                                key: cell_text(self.access.array(0)?, row),
                                changed_at: cell_text(self.access.array(1)?, row),
                                detail,
                            },
                        ),
                    }
                    row_order += 1;
                }
            }
        }
        Ok(())
    }

    fn check(
        &mut self,
        row: usize,
        column: Option<&str>,
    ) -> Result<std::result::Result<Cell, Refusal>> {
        let refuse = |reason: &'static str, detail: String| Ok(Err((reason, detail)));
        if is_null(self.access.array(0)?, row) {
            return refuse(reasons::NEW_ROW, "the key is null".into());
        }
        let (table, reader) = (self.table, self.reader);
        let pk = &table.columns[self.pk_idx];
        let key = crate::key_from_access_into_buf(
            &mut self.access,
            0,
            pk,
            &pk.ingested_dtype,
            &mut self.buf,
        )
        .ok()
        .and_then(|()| {
            crate::read_key_from_buf_for_type(&mut self.buf.as_slice(), &pk.ingested_dtype).ok()
        });
        let Some(key) = key else {
            let detail = format!("the key does not parse as {:?}", pk.ingested_dtype);
            return refuse(reasons::UNPARSABLE, detail);
        };
        let Some(node_id) = reader.node_id_from_pk(&crate::mapping::to_index_key(&key))? else {
            return refuse(reasons::NEW_ROW, "no base row has this key".into());
        };
        let Some(column) = column else {
            return refuse(reasons::NEW_COLUMN, "the column name is null".into());
        };
        if let Some(&(reason, role)) = self.roles.get(column) {
            return refuse(reason, format!("{column} is {role} of table {}", self.name));
        }
        let Some(column_index) = table.columns.iter().position(|c| c.name == column) else {
            let detail = format!("{} has no column {column}", self.name);
            return refuse(reasons::NEW_COLUMN, detail);
        };
        let Some(raw) = changed_at_nanos(&self.access, row) else {
            let detail = "changed_at is null or does not parse as a time".into();
            return refuse(reasons::UNPARSABLE, detail);
        };
        let Some(tick) = ceil_ticks(raw, self.clock) else {
            let detail = "changed_at is outside the index clock".into();
            return refuse(reasons::UNPARSABLE, detail);
        };
        let view = reader.edges_for_node(node_id)?;
        let Some(base) = view.node_data()?.filter(|base| !base.is_empty()) else {
            let detail = format!("node {node_id} stores no row");
            return refuse(reasons::EMPTY_BASE_ROW, detail);
        };
        if let Some(create) = self.create_tick(base)? {
            if tick <= create {
                let detail = format!("change tick {tick} is not after create tick {create}");
                return refuse(reasons::NOT_AFTER_CREATE_TIME, detail);
            }
        }
        if !self.seen.insert((node_id, column_index, raw)) {
            let detail = "another change of this cell has the same changed_at".into();
            return refuse(reasons::DUPLICATE_CELL_TIME, detail);
        }
        let (shard, local) = reader
            .shard_for_node(node_id)
            .ok_or_else(|| anyhow!("node {node_id} is outside the shards of {}", self.name))?;
        Ok(Ok(Cell {
            node_id,
            shard,
            local,
            column_index,
            tick,
            raw,
        }))
    }

    fn create_tick(&mut self, base: &[u8]) -> Result<Option<i64>> {
        let (Some(idx), Some(decoder)) = (self.create_idx, self.reader.node_data_decoder()) else {
            return Ok(None);
        };
        let value = decoder.decode_column_value(base, idx, &mut self.scratch)?;
        Ok(match value {
            ValueRef::Timestamp(ticks) => Some(ticks),
            ValueRef::Date(days) => {
                Some(convert_trunc(i64::from(days), TimeUnit::Days, self.clock))
            }
            _ => None,
        })
    }
}

pub(super) fn changed_at_nanos(access: &RowAccess<'_>, row: usize) -> Option<i128> {
    timestamp_ns_at(access, 1, row)
}

pub(super) fn timestamp_ns_at(access: &RowAccess<'_>, col: usize, row: usize) -> Option<i128> {
    let times = access.array(col).ok()?;
    if is_null(times, row) {
        return None;
    }
    let (value, nanos) = match times.data_type() {
        DataType::Timestamp(ArrowTimeUnit::Second, _) => (
            times.as_primitive_opt::<TimestampSecondType>()?.value(row),
            1_000_000_000,
        ),
        DataType::Timestamp(ArrowTimeUnit::Millisecond, _) => (
            times
                .as_primitive_opt::<TimestampMillisecondType>()?
                .value(row),
            1_000_000,
        ),
        DataType::Timestamp(ArrowTimeUnit::Microsecond, _) => (
            times
                .as_primitive_opt::<TimestampMicrosecondType>()?
                .value(row),
            1_000,
        ),
        DataType::Timestamp(ArrowTimeUnit::Nanosecond, _) => (
            times
                .as_primitive_opt::<TimestampNanosecondType>()?
                .value(row),
            1,
        ),
        DataType::Date32 => (
            i64::from(times.as_primitive_opt::<Date32Type>()?.value(row)),
            86_400_000_000_000,
        ),
        DataType::Date64 => (
            times.as_primitive_opt::<Date64Type>()?.value(row),
            1_000_000,
        ),
        DataType::Utf8 | DataType::LargeUtf8 => (access.get_timestamp(col).ok()??, 1),
        DataType::Utf8View => {
            let text = times.as_string_view_opt()?.value(row);
            let mut single = RowAccess::new(
                vec![RowAccessHints::default()],
                RowAccessStats::new(None),
            )
            .with_clock(TimeUnit::Nanoseconds);
            let arr: [ArrayRef; 1] = [Arc::new(StringArray::from_iter_values([text]))];
            single.set_cols(&arr);
            single.set_row(0);
            (single.get_timestamp(0).ok()??, 1)
        }
        _ => return None,
    };
    Some(i128::from(value) * nanos)
}

pub(super) fn ceil_ticks(nanos: i128, clock: TimeUnit) -> Option<i64> {
    let tick = i128::from(clock.tick_nanos());
    i64::try_from(nanos.div_euclid(tick) + i128::from(nanos.rem_euclid(tick) != 0)).ok()
}

pub(super) fn is_null(array: &ArrayRef, row: usize) -> bool {
    array.is_null(row) || array.data_type() == &DataType::Null
}

pub(super) fn str_at(array: &ArrayRef, row: usize) -> Result<Option<&str>> {
    if is_null(array, row) {
        return Ok(None);
    }
    let text = if let Some(strings) = array.as_string_opt::<i32>() {
        strings.value(row)
    } else if let Some(strings) = array.as_string_opt::<i64>() {
        strings.value(row)
    } else if let Some(strings) = array.as_string_view_opt() {
        strings.value(row)
    } else {
        bail!("expected strings, found {}", array.data_type());
    };
    Ok(Some(text))
}

pub(super) fn text_at(array: &ArrayRef, row: usize) -> Result<Option<String>> {
    Ok(str_at(array, row)?.map(str::to_string))
}

pub(super) fn cell_text(array: &ArrayRef, row: usize) -> Option<String> {
    if let Ok(text) = text_at(array, row) {
        return text;
    }
    match crate::value_from_array(array, row).ok()? {
        JsonValue::Null => None,
        JsonValue::String(text) => Some(text),
        other => Some(other.to_string()),
    }
}

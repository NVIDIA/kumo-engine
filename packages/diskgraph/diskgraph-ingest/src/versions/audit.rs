// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs::File;
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Context, Result};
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
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use parquet::arrow::ProjectionMask;
use rayon::prelude::*;
use serde_json::Value as JsonValue;

use super::gate::{GatedTable, Refusal, NULL_VALUE};
use super::roles::{column_roles, ColumnRoles};
use super::spec::AuditLogSpec;
use super::{changed_at_text, reasons, CellChange, RefusalSample, VersionsReport};
use crate::graph_config::{GraphConfig, TableSpec};

type Dictionary = gxhash::HashMap<Box<str>, u32>;

struct Cell {
    node_id: u64,
    column_index: usize,
    raw: i128,
}

#[derive(Default)]
struct KeyMemo {
    key: Option<Vec<u8>>,
    node_id: Option<u64>,
    base: Option<(bool, Option<i64>)>,
}

#[derive(Default)]
struct TablePart {
    changes: Vec<CellChange>,
    values: Vec<Dictionary>,
}

impl TablePart {
    fn merge(&mut self, part: TablePart) -> Result<()> {
        let TablePart { changes, values } = part;
        self.values.resize_with(values.len(), Dictionary::default);
        let mut ids = Vec::with_capacity(values.len());
        for (all, part) in self.values.iter_mut().zip(values) {
            let part_ids = by_id(part).into_iter().map(|text| intern_owned(all, text));
            ids.push(part_ids.collect::<Result<Vec<_>>>()?);
        }
        for mut change in changes {
            let ids = &ids[change.column_index as usize];
            for id in [&mut change.old_value, &mut change.new_value] {
                if *id != NULL_VALUE {
                    *id = ids[*id as usize];
                }
            }
            self.changes.push(change);
        }
        Ok(())
    }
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
    buf: Vec<u8>,
    memo: KeyMemo,
    scratch: RowPackDecodeScratch,
}

impl<'a> AuditTable<'a> {
    pub(super) fn new(
        table: &'a TableSpec,
        pk_idx: usize,
        reader: &'a TableReader,
        config: &GraphConfig,
        metadata: &DatasetMetadata,
    ) -> Result<Self> {
        let mut hints = vec![RowAccessHints::default(); 5];
        hints[0] = crate::build_row_access_hints(table).swap_remove(pk_idx);
        Ok(Self {
            name: &table.name,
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
            buf: Vec::new(),
            memo: KeyMemo::default(),
            scratch: RowPackDecodeScratch::default(),
        })
    }

    fn part(&self) -> TablePart {
        TablePart {
            changes: Vec::new(),
            values: vec![Dictionary::default(); self.table.columns.len()],
        }
    }

    fn row(
        &mut self,
        row: usize,
        row_order: u64,
        plain: &[ArrayRef],
        roles: &[&String; 5],
        report: &mut VersionsReport,
        part: &mut TablePart,
    ) -> Result<()> {
        self.access.set_row(row);
        let text = |role: usize| {
            text_at(&plain[role], row).with_context(|| format!("audit log column {}", roles[role]))
        };
        let column = text(2)?;
        let old_value = text(3)?;
        let new_value = text(4)?;
        match self.check(row, column)? {
            Ok(cell) => {
                let values = &mut part.values[cell.column_index];
                let change = CellChange {
                    node_id: cell.node_id,
                    raw_changed_at: cell.raw,
                    row_order,
                    old_value: intern(values, old_value)?,
                    new_value: intern(values, new_value)?,
                    column_index: cell.column_index as u32,
                };
                part.changes.push(change);
            }
            Err((reason, detail)) => {
                let times = self.access.array(1)?;
                let time = changed_at_nanos(&self.access, row).map(changed_at_text);
                let sample = RefusalSample {
                    table: self.name.to_string(),
                    column: column.map(str::to_string),
                    key: cell_text(self.access.array(0)?, row),
                    changed_at: time.or_else(|| cell_text(times, row)),
                    detail,
                };
                report.refuse(reason, sample);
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
        let parsed = crate::key_from_access_into_buf(
            &mut self.access,
            0,
            pk,
            &pk.ingested_dtype,
            &mut self.buf,
        )
        .is_ok();
        if !parsed || self.memo.key.as_ref() != Some(&self.buf) {
            let key = parsed.then(|| {
                crate::read_key_from_buf_for_type(&mut self.buf.as_slice(), &pk.ingested_dtype)
            });
            let Some(Ok(key)) = key else {
                let detail = format!("the key does not parse as {:?}", pk.ingested_dtype);
                return refuse(reasons::UNPARSABLE, detail);
            };
            self.memo.node_id = reader.node_id_from_pk(&crate::mapping::to_index_key(&key))?;
            self.memo.key.get_or_insert_default().clone_from(&self.buf);
            self.memo.base = None;
        }
        let Some(node_id) = self.memo.node_id else {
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
        let (empty, create) = match self.memo.base {
            Some(cached) => cached,
            None => {
                let view = reader.edges_for_node(node_id)?;
                let base = view.node_data()?.filter(|base| !base.is_empty());
                let create = match base {
                    Some(base) => self.create_tick(base)?,
                    None => None,
                };
                *self.memo.base.insert((base.is_none(), create))
            }
        };
        if empty {
            let detail = format!("node {node_id} stores no row");
            return refuse(reasons::EMPTY_BASE_ROW, detail);
        }
        if let Some(create) = create {
            if tick <= create {
                let detail = format!("change tick {tick} is not after create tick {create}");
                return refuse(reasons::NOT_AFTER_CREATE_TIME, detail);
            }
        }
        Ok(Ok(Cell {
            node_id,
            column_index,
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

pub(super) fn read_log<'a>(
    audit: &AuditLogSpec,
    tables: impl Fn() -> Result<Vec<AuditTable<'a>>> + Sync + Send,
    gated: &mut [GatedTable],
    report: &mut VersionsReport,
) -> Result<()> {
    let mut groups = Vec::new();
    let mut first_row = 0u64;
    for path in &audit.paths {
        let file = File::open(path).with_context(|| format!("open audit log {path}"))?;
        let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default())
            .with_context(|| format!("read audit log {path}"))?;
        for (group, meta) in metadata.metadata().row_groups().iter().enumerate() {
            groups.push((path, metadata.clone(), group, first_row));
            first_row += meta.num_rows() as u64;
        }
    }
    let parts = groups
        .par_iter()
        .map_init(tables, |tables, (path, metadata, group, first_row)| {
            let tables = tables.as_mut().map_err(|error| anyhow!("{error:#}"))?;
            let parts = tables.iter().map(AuditTable::part).collect();
            let mut part = (parts, VersionsReport::new(String::new()));
            let group = (metadata, *group, *first_row);
            read_group(audit, path, group, tables, &mut part)?;
            Ok(part)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut logged: Vec<TablePart> = gated.iter().map(|_| TablePart::default()).collect();
    for (i, all) in logged.iter_mut().enumerate() {
        all.changes
            .reserve(parts.iter().map(|(part, _)| part[i].changes.len()).sum());
    }
    for (part, part_report) in parts {
        for (all, part) in logged.iter_mut().zip(part) {
            all.merge(part)?;
        }
        report.merge(part_report);
    }
    for (table, all) in gated.iter_mut().zip(logged) {
        table.changes = all.changes;
        table.values = all.values.into_iter().map(by_id).collect();
    }
    Ok(())
}

fn read_group(
    audit: &AuditLogSpec,
    path: &str,
    (metadata, group, mut row_order): (&ArrowReaderMetadata, usize, u64),
    tables: &mut [AuditTable<'_>],
    (parts, report): &mut (Vec<TablePart>, VersionsReport),
) -> Result<()> {
    let roles = [
        &audit.key,
        &audit.changed_at,
        &audit.column,
        &audit.old_value,
        &audit.new_value,
    ];
    let file = File::open(path).with_context(|| format!("open audit log {path}"))?;
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata.clone());
    let wanted = || roles.into_iter().chain(&audit.table);
    let roots = wanted().filter_map(|name| metadata.schema().index_of(name).ok());
    let mask = ProjectionMask::roots(builder.parquet_schema(), roots);
    let builder = builder.with_row_groups(vec![group]).with_projection(mask);
    for batch in builder.build()? {
        let batch = batch.with_context(|| format!("read audit log {path}"))?;
        let column = |name: &String| {
            let array = batch.column_by_name(name).cloned();
            array.ok_or_else(|| anyhow!("audit log {path} has no column {name}"))
        };
        let arrays = wanted().map(column).collect::<Result<Vec<_>>>()?;
        for table in tables.iter_mut() {
            table.access.set_cols(&arrays);
        }
        let plain = (0..arrays.len()).map(|role| tables[0].access.array(role).cloned());
        let plain = plain.collect::<Result<Vec<_>>>()?;
        for row in 0..batch.num_rows() {
            let target = if audit.table.is_some() {
                let name = text_at(&plain[5], row)
                    .with_context(|| format!("audit log {path} table column"))?;
                tables.iter().position(|table| Some(table.name) == name)
            } else {
                Some(0)
            };
            match target {
                Some(i) => tables[i]
                    .row(row, row_order, &plain, &roles, report, &mut parts[i])
                    .with_context(|| format!("audit log {path}"))?,
                None => report.skipped_rows += 1,
            }
            row_order += 1;
        }
    }
    Ok(())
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
    let ticks = nanos.div_euclid(tick) + i128::from(nanos.rem_euclid(tick) != 0);
    i64::try_from(ticks).ok().filter(|&ticks| ticks != i64::MIN)
}

pub(super) fn is_null(array: &ArrayRef, row: usize) -> bool {
    array.is_null(row) || array.data_type() == &DataType::Null
}

pub(super) fn str_at(array: &ArrayRef, row: usize) -> Result<Option<&str>> {
    text_at(array, row)
}

fn text_at(array: &ArrayRef, row: usize) -> Result<Option<&str>> {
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

fn intern(values: &mut Dictionary, text: Option<&str>) -> Result<u32> {
    let Some(text) = text else {
        return Ok(NULL_VALUE);
    };
    if let Some(&id) = values.get(text) {
        return Ok(id);
    }
    intern_owned(values, text.into())
}

fn intern_owned(values: &mut Dictionary, text: Box<str>) -> Result<u32> {
    let next = u32::try_from(values.len())?;
    let id = *values.entry(text).or_insert(next);
    ensure!(id != NULL_VALUE, "over {NULL_VALUE} distinct values");
    Ok(id)
}

fn by_id(values: Dictionary) -> Vec<Box<str>> {
    let mut texts = vec![Box::default(); values.len()];
    for (text, id) in values {
        texts[id as usize] = text;
    }
    texts
}

pub(super) fn cell_text(array: &ArrayRef, row: usize) -> Option<String> {
    if let Ok(text) = text_at(array, row) {
        return text.map(str::to_string);
    }
    match crate::value_from_array(array, row).ok()? {
        JsonValue::Null => None,
        JsonValue::String(text) => Some(text),
        other => Some(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ceil_ticks_leaves_i64_min_to_the_create_time_row() {
        let (second, unit) = (1_000_000_000, TimeUnit::Seconds);
        let min = i128::from(i64::MIN) * second;
        assert_eq!(ceil_ticks(min, unit), None);
        assert_eq!(ceil_ticks(min + second, unit), Some(i64::MIN + 1));
    }

    #[test]
    fn changed_at_text_shows_nanoseconds_outside_the_calendar() {
        let nanos = i128::from(i64::MAX) * 1_000_000_000;
        assert_eq!(changed_at_text(nanos), format!("{nanos} ns"));
    }
}

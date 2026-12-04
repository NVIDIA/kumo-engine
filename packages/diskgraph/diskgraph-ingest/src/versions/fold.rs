// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Result};
use arrow_array::types::{Decimal256Type, DecimalType, Float64Type};
use arrow_array::{ArrayRef, ListArray, StringArray, TimestampNanosecondArray};
use arrow_buffer::i256;
use chrono::{DateTime, SecondsFormat};
use diskgraph_core::time::Nanoseconds;
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::versions::{
    write_versions, ShardVersionsInput, TableVersionsInput, VersionEntry, VERSIONS_DIR,
};
use diskgraph_rowpack::{
    ColumnEncoding, ColumnValueObserver, FloatListView, IngestedType, IntListView, RowAccess,
    RowAccessStats, RowPackDecodeScratch, RowPackDecoder, RowPackEncoder, StringListView,
};
use half::f16;

use super::audit::cell_text;
use super::spec::HistorySpec;
use super::{read_and_gate, reasons, CellChange, GatedHistory, RefusalSample, VersionsReport};
use crate::consts::MAX_NODE_DATA_LEN;
use crate::errors::VersionsGateError;
use crate::graph_config::{read_persisted_config, GraphConfig, TableSpec};
use crate::index_metadata::INDEX_METADATA_FILENAME;
use crate::snapshot_mirror::relist_manifest_dir;

type NodesByShard<'a> = BTreeMap<usize, Vec<&'a [CellChange]>>;

pub fn build_versions(index_dir: &Path, spec: &HistorySpec) -> Result<VersionsReport> {
    let GatedHistory {
        mut report,
        changes,
    } = read_and_gate(index_dir, spec)?;
    let config = read_persisted_config(index_dir)?;
    let mut nodes: BTreeMap<&str, NodesByShard> = BTreeMap::new();
    for (table, changes) in &changes {
        for node in changes.chunk_by(|a, b| a.node_id == b.node_id) {
            let shards = nodes.entry(table).or_default();
            shards.entry(node[0].shard).or_default().push(node);
        }
    }
    let names: HashSet<String> = nodes.keys().map(|name| name.to_string()).collect();
    let metadata_path = index_dir.join(INDEX_METADATA_FILENAME);
    let index = GraphIndexReader::open_subset_without_versions(&metadata_path, index_dir, &names)?;
    let clock = index.metadata().timestamp_unit;
    let mut tables = BTreeMap::new();
    for (name, shards) in nodes {
        let table = fold_table(&index, &config, name, shards, &mut report)?;
        tables.insert(name.to_string(), table);
    }
    ensure!(report.refusals.is_empty(), VersionsGateError(report));
    let history_spec = serde_json::to_value(spec)?;
    let build_id = &report.base_index_build_id;
    write_versions(index_dir, build_id, clock, history_spec, &tables)?;
    relist_manifest_dir(index_dir, VERSIONS_DIR)?;
    Ok(report)
}

fn fold_table(
    index: &GraphIndexReader,
    config: &GraphConfig,
    name: &str,
    shards: NodesByShard,
    report: &mut VersionsReport,
) -> Result<TableVersionsInput> {
    let reader = index
        .table(name)
        .ok_or_else(|| anyhow!("the index has no node table {name}"))?;
    let table = config
        .tables
        .iter()
        .find(|table| table.name == name)
        .ok_or_else(|| anyhow!("the config has no table {name}"))?;
    let mut fold = TableFold::new(&reader, table)?;
    let mut changed_columns = BTreeSet::new();
    let mut inputs = Vec::with_capacity(shards.len());
    for (shard, nodes) in shards {
        let changes = nodes.iter().copied().flatten();
        changed_columns.extend(changes.map(|c| table.columns[c.column_index].name.as_str()));
        let (min_id, max_id) = reader
            .shard_id_range(shard)
            .ok_or_else(|| anyhow!("table {name} has no shard {shard}"))?;
        let entries = nodes.iter().map(|node| fold.node(node, report));
        inputs.push(ShardVersionsInput {
            shard,
            nodes: max_id - min_id + 1,
            entries: entries.collect::<Result<_>>()?,
        });
    }
    Ok(TableVersionsInput {
        changed_columns: changed_columns.into_iter().map(String::from).collect(),
        shards: inputs,
    })
}

struct TableFold<'a> {
    spec: &'a TableSpec,
    reader: &'a TableReader,
    decoder: &'a RowPackDecoder,
    encoder: RowPackEncoder,
    access: RowAccess<'static>,
    pk_idx: Option<usize>,
    columns: Vec<usize>,
    key_bufs: Vec<Vec<u8>>,
    tags: Vec<u8>,
    bools: Vec<u8>,
    data: Vec<u8>,
    halves: Vec<f16>,
    scratch: RowPackDecodeScratch,
}

impl<'a> TableFold<'a> {
    fn new(reader: &'a TableReader, table: &'a TableSpec) -> Result<Self> {
        let decoder = reader
            .node_data_decoder()
            .ok_or_else(|| anyhow!("table {} stores no rows", table.name))?;
        let hints = crate::build_row_access_hints(table);
        let key_bufs = vec![Vec::new(); hints.len()];
        let pk_idx = table
            .primary_key
            .as_ref()
            .and_then(|pk| table.columns.iter().position(|c| &c.name == pk));
        Ok(Self {
            spec: table,
            reader,
            decoder,
            encoder: RowPackEncoder::new(decoder.context().clone())?,
            access: RowAccess::new(hints, RowAccessStats::new(None)).with_clock(decoder.clock()),
            pk_idx,
            columns: (0..decoder.context().columns.len()).collect(),
            key_bufs,
            tags: Vec::new(),
            bools: Vec::new(),
            data: Vec::new(),
            halves: Vec::new(),
            scratch: RowPackDecodeScratch::default(),
        })
    }

    fn node(
        &mut self,
        changes: &[CellChange],
        report: &mut VersionsReport,
    ) -> Result<VersionEntry> {
        let (first, spec) = (&changes[0], self.spec);
        let (table, node_id) = (&spec.name, first.node_id);
        let base = self.reader.edges_for_node(node_id)?.node_data()?;
        let base = base.ok_or_else(|| anyhow!("table {table} node {node_id} stores no row"))?;
        let batch = self.decoder.decode_batch_to_arrow(&[base], &self.columns)?;
        let mut state = batch.columns().to_vec();
        let mut current = self
            .encode(&state, None)
            .map_err(|detail| anyhow!("table {table} node {node_id}: base row: {detail}"))?;
        ensure!(
            current == base,
            "table {table} node {node_id}: the base row does not encode back to its stored bytes"
        );
        let key = self.pk_idx.and_then(|idx| cell_text(&state[idx], 0));
        let mut refuse = |reason, change, detail| {
            report.refuse(reason, sample(spec, change, key.clone(), detail));
        };
        let mut entry = VersionEntry {
            local: first.local,
            times: Vec::new(),
            rows: Vec::new(),
        };
        for (i, change) in changes.iter().enumerate() {
            let column = change.column_index;
            let before = self.old_row(&mut state, column, change.old_value.as_deref(), &current);
            let new = change.new_value.as_deref();
            let native = new.and_then(|new| self.native(&mut state, column, new));
            state[column] = native.unwrap_or_else(|| text(new));
            match before {
                Err(detail) => refuse(reasons::UNPARSABLE, change, format!("old_value: {detail}")),
                Ok(row) if row != current => {
                    let value = crate::truncate_sample(&self.value(&current, column));
                    let detail =
                        format!("old_value differs from the value before the change, {value}");
                    refuse(reasons::OLD_VALUE_MISMATCH, change, detail);
                }
                Ok(_) => {}
            }
            match self.encode(&state, Some(column)) {
                Ok(row) => current = row,
                Err(detail) => {
                    refuse(reasons::UNPARSABLE, change, format!("new_value: {detail}"));
                    break;
                }
            }
            if changes.get(i + 1).map(|next| next.tick) != Some(change.tick) {
                if current.len() > MAX_NODE_DATA_LEN {
                    let detail = format!("the row has {} bytes", current.len());
                    refuse(reasons::ROW_TOO_LONG, change, detail);
                }
                entry.times.push(change.tick);
                entry.rows.push(current.clone());
            }
        }
        Ok(entry)
    }

    fn old_row(
        &mut self,
        state: &mut [ArrayRef],
        column: usize,
        old: Option<&str>,
        current: &[u8],
    ) -> std::result::Result<Vec<u8>, String> {
        state[column] = text(old);
        let row = self.encode(state, Some(column));
        if row.as_deref() == Ok(current) {
            return row;
        }
        let Some(native) = old.and_then(|old| self.native(state, column, old)) else {
            return row;
        };
        state[column] = native;
        self.encode(state, Some(column)).or(row)
    }

    fn native(&mut self, state: &mut [ArrayRef], column: usize, value: &str) -> Option<ArrayRef> {
        match self.decoder.context().columns[column].logical_type {
            IngestedType::Timestamp | IngestedType::Date => {
                state[column] = text(Some(value));
                let access = &mut self.access;
                access.set_cols(state);
                access.set_row(0);
                let nanos = access.timestamp_in::<Nanoseconds>(column).ok().flatten()?;
                Some(Arc::new(TimestampNanosecondArray::from(vec![nanos])))
            }
            IngestedType::Float64Array => float64_list(value),
            _ => None,
        }
    }

    fn encode(
        &mut self,
        state: &[ArrayRef],
        changed: Option<usize>,
    ) -> std::result::Result<Vec<u8>, String> {
        self.access.set_cols(state);
        self.access.set_row(0);
        self.tags.clear();
        self.bools.clear();
        self.data.clear();
        let mut failures = ParseFailures::default();
        self.encoder
            .encode_row_observed(
                &mut self.access,
                &mut self.tags,
                &mut self.bools,
                &mut self.data,
                &mut self.halves,
                &self.key_bufs,
                None,
                None,
                &mut failures,
            )
            .map_err(|error| format!("{error:#}"))?;
        let columns = &self.decoder.context().columns;
        let failed = failures.0.first().copied();
        match failed.or_else(|| changed.filter(|&column| !self.fits(column))) {
            Some(idx) => Err(format!(
                "{} does not parse as {:?}",
                columns[idx].name, columns[idx].logical_type
            )),
            None => Ok([&self.tags[..], &self.bools, &self.data].concat()),
        }
    }

    fn fits(&self, column: usize) -> bool {
        let access = &self.access;
        let context = &self.decoder.context().columns[column];
        let precision = match context.encoding {
            ColumnEncoding::Decimal { precision, .. } => precision as u8,
            _ => 0,
        };
        let in_precision = |v: i256| Decimal256Type::is_valid_decimal_precision(v, precision);
        let fits = match context.logical_type {
            IngestedType::Int8 => access
                .get_int32(column)
                .map(|v| v.map(|v| i8::try_from(v).is_ok())),
            IngestedType::Int16 => access
                .get_int32(column)
                .map(|v| v.map(|v| i16::try_from(v).is_ok())),
            IngestedType::UInt8 => access
                .get_uint32(column)
                .map(|v| v.map(|v| u8::try_from(v).is_ok())),
            IngestedType::UInt16 => access
                .get_uint32(column)
                .map(|v| v.map(|v| u16::try_from(v).is_ok())),
            IngestedType::Decimal128 => access
                .get_decimal128(column)
                .map(|v| v.map(|v| in_precision(i256::from_i128(v)))),
            IngestedType::Decimal256 => access
                .get_decimal256(column)
                .map(|v| v.map(|v| in_precision(i256::from_le_bytes(v)))),
            _ => Ok(None),
        };
        !matches!(fits, Ok(Some(false)))
    }

    fn value(&mut self, row: &[u8], column: usize) -> String {
        match self
            .decoder
            .decode_column_value(row, column, &mut self.scratch)
        {
            Ok(value) => format!("{value:?}"),
            Err(error) => format!("{error:#}"),
        }
    }
}

#[derive(Default)]
struct ParseFailures(Vec<usize>);

impl ColumnValueObserver for ParseFailures {
    fn observe_i64(&mut self, _: usize, _: i64) {}
    fn observe_f64(&mut self, _: usize, _: f64) {}
    fn observe_string(&mut self, _: usize, _: &str) {}
    fn observe_timestamp(&mut self, _: usize, _: i64) {}
    fn observe_float_list(&mut self, _: usize, _: &FloatListView) {}
    fn observe_int64_list(&mut self, _: usize, _: &IntListView) {}
    fn observe_string_list(&mut self, _: usize, _: &StringListView) {}
    fn observe_null(&mut self, _: usize) {}
    fn observe_parse_failure(&mut self, col_idx: usize) {
        self.0.push(col_idx);
    }
}

fn text(value: Option<&str>) -> ArrayRef {
    Arc::new(StringArray::from(vec![value]))
}

fn float64_list(text: &str) -> Option<ArrayRef> {
    let text = text.trim();
    let inner = text
        .strip_prefix('[')
        .and_then(|text| text.strip_suffix(']'))
        .unwrap_or(text)
        .trim();
    let values: Vec<Option<f64>> = match inner {
        "" => Vec::new(),
        _ => inner
            .split(',')
            .map(|value| value.trim().parse::<f64>().ok().map(Some))
            .collect::<Option<_>>()?,
    };
    let list = ListArray::from_iter_primitive::<Float64Type, _, _>([Some(values)]);
    Some(Arc::new(list))
}

fn sample(
    spec: &TableSpec,
    change: &CellChange,
    key: Option<String>,
    detail: String,
) -> RefusalSample {
    let nanos = change.raw_changed_at;
    let secs = i64::try_from(nanos.div_euclid(1_000_000_000)).ok();
    let time = secs
        .and_then(|secs| DateTime::from_timestamp(secs, nanos.rem_euclid(1_000_000_000) as u32));
    RefusalSample {
        table: spec.name.clone(),
        column: Some(spec.columns[change.column_index].name.clone()),
        key,
        changed_at: Some(time.map_or_else(
            || format!("{nanos} ns"),
            |time| time.to_rfc3339_opts(SecondsFormat::AutoSi, true),
        )),
        detail,
    }
}

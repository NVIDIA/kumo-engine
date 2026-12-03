// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Result};
use arrow_array::types::Float64Type;
use arrow_array::{ArrayRef, ListArray, StringArray, TimestampNanosecondArray};
use arrow_buffer::i256;
use chrono::{DateTime, SecondsFormat};
use diskgraph_core::time::Nanoseconds;
use diskgraph_index::graph::{GraphIndexReader, TableReader};
use diskgraph_index::versions::{
    write_versions, ShardVersionsInput, TableVersionsInput, VersionEntry,
};
use diskgraph_rowpack::{
    ColumnEncoding, ColumnValueObserver, FloatListView, IngestedType, IntListView, RowAccess,
    RowAccessStats, RowPackDecodeScratch, RowPackDecoder, RowPackEncoder, StringListView,
};
use half::f16;

use super::audit::cell_text;
use super::spec::HistorySpec;
use super::{
    read_and_gate, reasons, CellChange, GatedHistory, RefusalSample, VersionsReport, VersionsStatus,
};
use crate::consts::MAX_NODE_DATA_LEN;
use crate::errors::VersionsGateError;
use crate::graph_config::{read_persisted_config, GraphConfig, TableSpec};
use crate::index_metadata::INDEX_METADATA_FILENAME;

type NodesByShard<'a> = BTreeMap<usize, Vec<&'a [CellChange]>>;

pub fn build_versions(index_dir: &Path, history_json: &str) -> Result<VersionsReport> {
    let spec = HistorySpec::from_json(history_json)?;
    let GatedHistory {
        mut report,
        changes,
    } = read_and_gate(index_dir, &spec)?;
    let config = read_persisted_config(index_dir)?;
    let mut nodes: BTreeMap<&str, NodesByShard> = BTreeMap::new();
    let mut rest = changes.as_slice();
    while let Some(first) = rest.first() {
        let same = |c: &&CellChange| c.table == first.table && c.node_id == first.node_id;
        let (node, tail) = rest.split_at(rest.iter().take_while(same).count());
        let shards = nodes.entry(&first.table).or_default();
        shards.entry(first.shard).or_default().push(node);
        rest = tail;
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
    drop(index);
    if report.status == VersionsStatus::Refused {
        return Err(VersionsGateError(report).into());
    }
    let history_spec = serde_json::to_value(&spec)?;
    let build_id = &report.base_index_build_id;
    write_versions(index_dir, build_id, clock, history_spec, &tables)?;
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
        let columns = nodes.iter().flat_map(|node| node.iter());
        changed_columns.extend(columns.map(|change| change.column.clone()));
        let (min_id, max_id) = reader
            .shard_id_range(shard)
            .ok_or_else(|| anyhow!("table {name} has no shard {shard}"))?;
        inputs.push(ShardVersionsInput {
            shard,
            nodes: max_id - min_id + 1,
            entries: fold.shard(&nodes, report)?,
        });
    }
    Ok(TableVersionsInput {
        changed_columns: changed_columns.into_iter().collect(),
        shards: inputs,
    })
}

struct TableFold<'a> {
    reader: &'a TableReader,
    decoder: &'a RowPackDecoder,
    encoder: RowPackEncoder,
    access: RowAccess<'static>,
    pk_idx: Option<usize>,
    key_bufs: Vec<Vec<u8>>,
    tags: Vec<u8>,
    bools: Vec<u8>,
    data: Vec<u8>,
    halves: Vec<f16>,
    scratch: RowPackDecodeScratch,
}

impl<'a> TableFold<'a> {
    fn new(reader: &'a TableReader, table: &TableSpec) -> Result<Self> {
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
            reader,
            decoder,
            encoder: RowPackEncoder::new(decoder.context().clone())?,
            access: RowAccess::new(hints, RowAccessStats::new(None)).with_clock(decoder.clock()),
            pk_idx,
            key_bufs,
            tags: Vec::new(),
            bools: Vec::new(),
            data: Vec::new(),
            halves: Vec::new(),
            scratch: RowPackDecodeScratch::default(),
        })
    }

    fn shard(
        &mut self,
        nodes: &[&[CellChange]],
        report: &mut VersionsReport,
    ) -> Result<Vec<VersionEntry>> {
        let columns: Vec<usize> = (0..self.decoder.context().columns.len()).collect();
        let mut entries = Vec::with_capacity(nodes.len());
        for &node in nodes {
            let first = &node[0];
            match self.reader.edges_for_node(first.node_id)?.node_data()? {
                Some(base) if !base.is_empty() => {
                    let state = self.decoder.decode_batch_to_arrow(&[base], &columns)?;
                    entries.push(self.node(node, state.columns().to_vec(), base, report)?);
                }
                _ => {
                    let detail = format!("node {} stores no row", first.node_id);
                    report.refuse(reasons::EMPTY_BASE_ROW, sample(first, None, detail));
                }
            }
        }
        Ok(entries)
    }

    fn node(
        &mut self,
        changes: &[CellChange],
        mut state: Vec<ArrayRef>,
        base: &[u8],
        report: &mut VersionsReport,
    ) -> Result<VersionEntry> {
        let first = &changes[0];
        let (table, node_id) = (&first.table, first.node_id);
        let mut current = self
            .encode(&state, None)
            .map_err(|detail| anyhow!("table {table} node {node_id}: base row: {detail}"))?;
        ensure!(
            current == base,
            "table {table} node {node_id}: the base row does not encode back to its stored bytes"
        );
        let key = self.pk_idx.and_then(|idx| cell_text(&state[idx], 0));
        let refuse = |report: &mut VersionsReport, reason, change, detail| {
            report.refuse(reason, sample(change, key.clone(), detail));
        };
        let mut entry = VersionEntry {
            local: first.local,
            times: Vec::new(),
            rows: Vec::new(),
        };
        for (i, change) in changes.iter().enumerate() {
            let column = change.column_index;
            let before = self.old_row(&mut state, column, change.old_value.as_deref(), &current);
            state[column] = text(change.new_value.as_deref());
            match before {
                Err(detail) => refuse(
                    report,
                    reasons::UNPARSABLE,
                    change,
                    format!("old_value: {detail}"),
                ),
                Ok(row) if row != current => {
                    let value = crate::truncate_sample(&self.value(&current, column));
                    let detail =
                        format!("old_value differs from the value before the change, {value}");
                    refuse(report, reasons::OLD_VALUE_MISMATCH, change, detail);
                }
                Ok(_) => {}
            }
            match self.encode(&state, Some(column)) {
                Ok(row) => current = row,
                Err(detail) => {
                    refuse(
                        report,
                        reasons::UNPARSABLE,
                        change,
                        format!("new_value: {detail}"),
                    );
                    break;
                }
            }
            if changes.get(i + 1).map(|next| next.tick) != Some(change.tick) {
                if current.len() > MAX_NODE_DATA_LEN {
                    let detail = format!("the row has {} bytes", current.len());
                    refuse(report, reasons::ROW_TOO_LONG, change, detail);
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
        let row = self.encode(state, Some(column))?;
        if row == current {
            return Ok(row);
        }
        let native = match (old, self.decoder.context().columns[column].logical_type) {
            (Some(_), IngestedType::Timestamp | IngestedType::Date) => self
                .access
                .timestamp_in::<Nanoseconds>(column)
                .ok()
                .flatten()
                .map(|nanos| Arc::new(TimestampNanosecondArray::from(vec![nanos])) as ArrayRef),
            (Some(old), IngestedType::Float64Array) => float64_list(old),
            _ => None,
        };
        let Some(native) = native else {
            return Ok(row);
        };
        state[column] = native;
        Ok(self.encode(state, Some(column)).unwrap_or(row))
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
            ColumnEncoding::Decimal { precision, .. } => precision,
            _ => 0,
        };
        let digits = |value: i256| {
            let digits = value
                .checked_abs()
                .map(|v| v.checked_ilog10().map_or(0, |log| log + 1));
            digits.is_some_and(|digits| digits <= precision)
        };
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
                .map(|v| v.map(|v| digits(i256::from_i128(v)))),
            IngestedType::Decimal256 => access
                .get_decimal256(column)
                .map(|v| v.map(|v| digits(i256::from_le_bytes(v)))),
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

fn sample(change: &CellChange, key: Option<String>, detail: String) -> RefusalSample {
    let nanos = change.raw_changed_at;
    let secs = i64::try_from(nanos.div_euclid(1_000_000_000)).ok();
    let time = secs
        .and_then(|secs| DateTime::from_timestamp(secs, nanos.rem_euclid(1_000_000_000) as u32));
    RefusalSample {
        table: change.table.clone(),
        column: Some(change.column.clone()),
        key,
        changed_at: Some(time.map_or_else(
            || format!("{nanos} ns"),
            |time| time.to_rfc3339_opts(SecondsFormat::AutoSi, true),
        )),
        detail,
    }
}

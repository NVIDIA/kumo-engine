// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Result};
use arrow_array::types::{Decimal256Type, DecimalType, Float64Type};
use arrow_array::{ArrayRef, ListArray, StringArray, TimestampNanosecondArray};
use arrow_buffer::i256;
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
use rayon::prelude::*;

use super::audit::cell_text;
use super::spec::HistorySpec;
use super::{read_and_gate, reasons, sample, CellChange, GatedHistory, VersionsReport};
use crate::col_stats::{
    add_history_vocab, CategoryCountStrategy, ColumnVocab, FileColStats, HistoryVocab, StatSet,
    TableCategoryCounts,
};
use crate::consts::MAX_NODE_DATA_LEN;
use crate::cutoff_col_stats::add_history_vocab_to_cutoff_files;
use crate::errors::VersionsGateError;
use crate::graph_config::{
    read_persisted_config, ColumnSpec, GraphConfig, SemanticType, TableSpec,
};
use crate::index_metadata::INDEX_METADATA_FILENAME;
use crate::snapshot_mirror::relist_manifest_dir;

type NodesByShard<'a> = BTreeMap<usize, Vec<&'a [CellChange]>>;

const FOLD_CHUNK_NODES: usize = 1024;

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
    let mut vocab = HistoryVocab::new();
    for (name, shards) in nodes {
        let (table, columns) = fold_table(&index, &config, name, shards, &mut report)?;
        tables.insert(name.to_string(), table);
        if !columns.is_empty() {
            vocab.insert(name.to_string(), columns);
        }
    }
    ensure!(report.refusals.is_empty(), VersionsGateError(report));
    let mut rewritten = add_history_vocab(index_dir, &vocab)?;
    rewritten.extend(add_history_vocab_to_cutoff_files(index_dir, &vocab)?);
    relist_manifest_dir(index_dir, VERSIONS_DIR, &rewritten)?;
    let history_spec = serde_json::to_value(spec)?;
    let build_id = &report.base_index_build_id;
    let vocab = serde_json::to_vec(&vocab)?;
    write_versions(index_dir, build_id, clock, history_spec, &tables, &vocab)?;
    relist_manifest_dir(index_dir, VERSIONS_DIR, &[])?;
    Ok(report)
}

fn fold_table(
    index: &GraphIndexReader,
    config: &GraphConfig,
    name: &str,
    shards: NodesByShard,
    report: &mut VersionsReport,
) -> Result<(TableVersionsInput, BTreeMap<String, ColumnVocab>)> {
    let reader = index
        .table(name)
        .ok_or_else(|| anyhow!("the index has no node table {name}"))?;
    let table = config
        .tables
        .iter()
        .find(|table| table.name == name)
        .ok_or_else(|| anyhow!("the config has no table {name}"))?;
    let mut changed = BTreeSet::new();
    let mut inputs = Vec::with_capacity(shards.len());
    let mut chunks = Vec::new();
    for (shard, nodes) in &shards {
        changed.extend(nodes.iter().copied().flatten().map(|c| c.column_index));
        let (min_id, max_id) = reader
            .shard_id_range(*shard)
            .ok_or_else(|| anyhow!("table {name} has no shard {shard}"))?;
        let input = inputs.len();
        chunks.extend(nodes.chunks(FOLD_CHUNK_NODES).map(|c| (input, c)));
        inputs.push(ShardVersionsInput {
            shard: *shard,
            nodes: max_id - min_id + 1,
            entries: Vec::with_capacity(nodes.len()),
        });
    }
    let vocab_types = [
        SemanticType::Categorical,
        SemanticType::Id,
        SemanticType::Multicategorical,
    ];
    let stat_set = |(c, column): (usize, &ColumnSpec)| match column.semantic_type {
        Some(stype) if changed.contains(&c) && vocab_types.contains(&stype) => Some(stype).into(),
        _ => StatSet::default(),
    };
    let stat_sets: Vec<StatSet> = table.columns.iter().enumerate().map(stat_set).collect();
    let counted = stat_sets.iter().any(|set| *set != StatSet::default());
    let strategy = CategoryCountStrategy::Hybrid;
    let new_counts = || Arc::new(TableCategoryCounts::new(strategy, &stat_sets, false));
    let counts = counted.then(new_counts);
    let history = counts.as_ref().map(|counts| (&stat_sets[..], counts));
    let folded = chunks
        .par_iter()
        .map_init(
            || TableFold::new(&reader, table, history),
            |fold, &(input, nodes)| {
                let fold = fold.as_mut().map_err(|error| anyhow!("{error:#}"))?;
                let mut chunk_report = VersionsReport::new(String::new());
                let entries = nodes.iter().map(|node| fold.node(node, &mut chunk_report));
                let entries = entries.collect::<Result<Vec<_>>>()?;
                if let Some((stats, _)) = &mut fold.history {
                    stats.flush_categories();
                }
                Ok((input, entries, chunk_report))
            },
        )
        .collect::<Result<Vec<_>>>()?;
    for (input, entries, chunk_report) in folded {
        inputs[input].entries.extend(entries);
        report.merge(chunk_report);
    }
    let mut vocab = BTreeMap::new();
    if let Some(counts) = counts {
        let shared = || anyhow!("the history counts of table {name} are still shared");
        let counts = Arc::try_unwrap(counts).map_err(|_| shared())?;
        for (column, counts) in table.columns.iter().zip(counts.columns) {
            let (Some(counts), Some(semantic_type)) = (counts, column.semantic_type) else {
                continue;
            };
            let column_counts = Arc::try_unwrap(counts).map_err(|_| shared())?;
            let published = column_counts.into_sorted_counts();
            let capped = published.capped || published.counts.is_none();
            let entry = ColumnVocab {
                semantic_type,
                ingested_dtype: column.ingested_dtype.clone(),
                capped,
                counts: published.counts.filter(|_| !capped).unwrap_or_default(),
            };
            vocab.insert(column.name.clone(), entry);
        }
    }
    let names = changed.iter().map(|&c| table.columns[c].name.clone());
    let mut changed_columns: Vec<String> = names.collect();
    changed_columns.sort();
    let input = TableVersionsInput {
        changed_columns,
        shards: inputs,
    };
    Ok((input, vocab))
}

struct TableFold<'a> {
    spec: &'a TableSpec,
    reader: &'a TableReader,
    decoder: &'a RowPackDecoder,
    encoder: RowEncoder,
    pk_idx: Option<usize>,
    columns: Vec<usize>,
    scratch: RowPackDecodeScratch,
    history: Option<(FileColStats, Vec<bool>)>,
}

type History<'a> = Option<(&'a [StatSet], &'a Arc<TableCategoryCounts>)>;

impl<'a> TableFold<'a> {
    fn new(reader: &'a TableReader, table: &'a TableSpec, history: History<'_>) -> Result<Self> {
        let decoder = reader
            .node_data_decoder()
            .ok_or_else(|| anyhow!("table {} stores no rows", table.name))?;
        let hints = crate::build_row_access_hints(table);
        let pk_idx = table
            .primary_key
            .as_ref()
            .and_then(|pk| table.columns.iter().position(|c| &c.name == pk));
        let stats = |(sets, counts): (&[StatSet], &Arc<TableCategoryCounts>)| {
            FileColStats::new_with_stat_sets(&table.columns, sets, Arc::clone(counts))
        };
        let history = history.map(stats).transpose()?;
        Ok(Self {
            spec: table,
            reader,
            decoder,
            encoder: RowEncoder {
                pack: RowPackEncoder::new(decoder.context().clone())?,
                key_bufs: vec![Vec::new(); hints.len()],
                access: RowAccess::new(hints, RowAccessStats::new(None))
                    .with_clock(decoder.clock()),
                tags: Vec::new(),
                bools: Vec::new(),
                data: Vec::new(),
                halves: Vec::new(),
            },
            pk_idx,
            columns: (0..decoder.context().columns.len()).collect(),
            scratch: RowPackDecodeScratch::default(),
            history: history.map(|stats| (stats, vec![true; table.columns.len()])),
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
        let refused = Cell::new(false);
        let mut refuse = |reason, change, detail| {
            refused.set(true);
            report.refuse(reason, sample(spec, change, key.clone(), detail));
        };
        let mut entry = VersionEntry {
            local: first.local,
            times: Vec::new(),
            rows: Vec::new(),
        };
        let mut columns = Vec::new();
        let mut texts = vec![None; state.len()];
        for change in changes {
            let column = change.column_index;
            if columns.contains(&column) {
                continue;
            }
            columns.push(column);
            texts[column] = change.old_value.as_deref();
            match self.set(&mut state, column, texts[column]) {
                Ok(row) => current = row,
                Err(detail) => {
                    refuse(reasons::UNPARSABLE, change, format!("old_value: {detail}"));
                    return Ok(entry);
                }
            }
        }
        let (mut time, mut at) = (i64::MIN, first);
        let mut ticks = changes.chunk_by(|a, b| a.tick == b.tick);
        loop {
            if current.len() > MAX_NODE_DATA_LEN {
                let row = if entry.times.is_empty() {
                    "the create-time row"
                } else {
                    "the row"
                };
                let detail = format!("{row} has {} bytes", current.len());
                refuse(reasons::ROW_TOO_LONG, at, detail);
            }
            entry.times.push(time);
            entry.rows.push(current.clone());
            let Some(tick) = ticks.next() else {
                break;
            };
            self.observe(&state, tick)?;
            for change in tick {
                let column = change.column_index;
                let old = change.old_value.as_deref();
                if texts[column] != old {
                    match self.old_row(&mut state, column, old, &current) {
                        Err(detail) => {
                            refuse(reasons::UNPARSABLE, change, format!("old_value: {detail}"))
                        }
                        Ok(row) if row != current => {
                            let value = crate::truncate_sample(&self.value(&current, column));
                            let detail = format!(
                                "old_value differs from the value before the change, {value}"
                            );
                            refuse(reasons::OLD_VALUE_MISMATCH, change, detail);
                        }
                        Ok(_) => {}
                    }
                }
                texts[column] = change.new_value.as_deref();
                match self.set(&mut state, column, texts[column]) {
                    Ok(row) => current = row,
                    Err(detail) => {
                        refuse(reasons::UNPARSABLE, change, format!("new_value: {detail}"));
                        return Ok(entry);
                    }
                }
            }
            at = &tick[tick.len() - 1];
            time = at.tick;
        }
        if refused.get() {
            return Ok(entry);
        }
        let mut stored = batch.columns().to_vec();
        for &column in &columns {
            let last = changes.iter().rev().find(|c| c.column_index == column);
            let last = last.expect("each column comes from a change");
            let row = self.old_row(&mut stored, column, last.new_value.as_deref(), base);
            if row.as_deref() != Ok(base) {
                let value = crate::truncate_sample(&self.value(base, column));
                let detail = format!("the stored row has {value}");
                refuse(reasons::LAST_VALUE_MISMATCH, last, detail);
                break;
            }
        }
        Ok(entry)
    }

    fn set(
        &mut self,
        state: &mut [ArrayRef],
        column: usize,
        value: Option<&str>,
    ) -> std::result::Result<Vec<u8>, String> {
        let native = value.and_then(|value| self.native(state, column, value));
        state[column] = native.unwrap_or_else(|| text(value));
        self.encode(state, Some(column))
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
                let access = &mut self.encoder.access;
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
        let mut failures = ParseFailures::default();
        self.encoder
            .encode(state, None, &mut failures)
            .map_err(|error| format!("{error:#}"))?;
        let columns = &self.decoder.context().columns;
        let failed = failures.0.first().copied();
        match failed.or_else(|| changed.filter(|&column| !self.fits(column))) {
            Some(idx) => Err(format!(
                "{} does not parse as {:?}",
                columns[idx].name, columns[idx].logical_type
            )),
            None => {
                let encoder = &self.encoder;
                Ok([&encoder.tags[..], &encoder.bools, &encoder.data].concat())
            }
        }
    }

    fn observe(&mut self, state: &[ArrayRef], tick: &[CellChange]) -> Result<()> {
        let Some((stats, skip)) = &mut self.history else {
            return Ok(());
        };
        skip.fill(true);
        for change in tick {
            skip[change.column_index] = !stats.collects(change.column_index);
        }
        if skip.iter().all(|&skip| skip) {
            return Ok(());
        }
        self.encoder.encode(state, Some(skip), stats)
    }

    fn fits(&self, column: usize) -> bool {
        let access = &self.encoder.access;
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

struct RowEncoder {
    pack: RowPackEncoder,
    access: RowAccess<'static>,
    key_bufs: Vec<Vec<u8>>,
    tags: Vec<u8>,
    bools: Vec<u8>,
    data: Vec<u8>,
    halves: Vec<f16>,
}

impl RowEncoder {
    fn encode(
        &mut self,
        state: &[ArrayRef],
        null_columns: Option<&[bool]>,
        observer: &mut impl ColumnValueObserver,
    ) -> Result<()> {
        self.access.set_cols(state);
        self.access.set_row(0);
        self.tags.clear();
        self.bools.clear();
        self.data.clear();
        self.pack.encode_row_observed(
            &mut self.access,
            &mut self.tags,
            &mut self.bools,
            &mut self.data,
            &mut self.halves,
            &self.key_bufs,
            None,
            null_columns,
            observer,
        )?;
        Ok(())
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

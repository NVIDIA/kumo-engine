// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Project existing shards in node order. The caller supplies fitted values in
//! bounded Arrow batches, so each field has exactly one encoder implementation.
use crate::{
    builder::{compute_relation_layouts, OffsetChunkWriter},
    reader::ShardReader,
};
use anyhow::{ensure, Context, Result};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_rowpack::{
    IngestedType, RowPackColumn, RowPackConfig, RowPackContext, RowPackContextBuilder,
    RowPackDecodeScratch, RowPackDecoder, RowPackEncoder, RowPackScratch, ValueRef,
};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};

/// Borrow final model IDs from one bounded batch, in projected column order.
pub trait FittedBatch {
    fn append_row<'a>(&'a self, row: usize, values: &mut Vec<ValueRef<'a>>) -> Result<()>;
}

/// Write the projected shards without changing node IDs or temporal edge order.
pub fn write_task_table<B: FittedBatch>(
    base: &Path,
    destination: &Path,
    table: &str,
    raw: &[String],
    fitted: &[(String, bool)],
    relations: &[String],
    mut encode: impl FnMut(u64, usize) -> Result<B>,
) -> Result<()> {
    let meta: DatasetMetadata =
        serde_json::from_reader(File::open(base.join("index_metadata.json"))?)?;
    let node = meta
        .node_types
        .iter()
        .find(|t| t.name == table)
        .context("unknown table")?;
    let src = base.join("nodes").join(table);
    let dst = destination.join("nodes").join(table);
    let ctx = RowPackContext::from_bytes(&fs::read(src.join("node_data.ctx"))?)?;
    let indices = raw
        .iter()
        .map(|name| {
            ctx.columns
                .iter()
                .position(|c| &c.name == name)
                .with_context(|| format!("missing {table}.{name}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let columns = fitted
        .iter()
        .map(|(name, list)| RowPackColumn {
            name: name.clone(),
            logical_type: if *list {
                IngestedType::Int32Array
            } else {
                IngestedType::Int32
            },
            fixed_len: None,
            scale: None,
            precision: None,
        })
        .collect();
    let mut target = RowPackContextBuilder::new(columns, RowPackConfig::default()).finish()?;
    target
        .columns
        .splice(0..0, indices.iter().map(|i| ctx.columns[*i].clone()));
    fs::write(dst.join("node_data.ctx"), target.to_bytes()?)?;
    let encoder = RowPackEncoder::new(target)?;
    let decoder = RowPackDecoder::new(ctx)?;
    let edges = meta
        .edge_relations
        .iter()
        .filter(|r| r.src_type == table)
        .cloned()
        .collect::<Vec<_>>();
    let layouts = Arc::new(compute_relation_layouts(&edges, &meta.node_types)?);
    let selected = edges
        .iter()
        .enumerate()
        .filter_map(|(i, r)| relations.contains(&r.name).then_some(i))
        .collect::<Vec<_>>();
    ensure!(!selected.is_empty(), "no projected relation for {table}");

    for (shard, bounds) in node.shards.iter().enumerate() {
        if bounds.min_id > bounds.max_id {
            continue;
        }
        let name = format!("shard-{shard:05}");
        let source = ShardReader::open(&src.join(&name), layouts.clone(), true)?;
        let rows = source.header().nodes;
        ensure!(
            rows == bounds.max_id - bounds.min_id + 1,
            "shard bounds differ"
        );
        let dir = dst.join(name);
        fs::create_dir(&dir)?;
        let mut output = BufWriter::new(
            File::options()
                .write(true)
                .create_new(true)
                .open(dir.join("edges.bin"))?,
        );
        let mut offsets = OffsetChunkWriter::try_new(&dir.join("offsets.bin"), 4, 4)?;
        let mut scratch = RowPackScratch::new(encoder.context());
        let mut raw_scratch: Vec<_> = indices
            .iter()
            .map(|_| RowPackDecodeScratch::default())
            .collect();
        let mut payload = Vec::new();
        let mut edge_count = 0u64;
        let mut pos = 0;
        offsets.push(0)?;
        for start in (0..rows).step_by(8192) {
            let count = (rows - start).min(8192) as usize;
            let batch = if fitted.is_empty() {
                None
            } else {
                Some(encode(bounds.min_id + start, count)?)
            };
            for row in 0..count {
                let record = source.edges_for_node(start + row as u64)?;
                let (segments, data) = record.parse()?;
                // The parent and child use the same destination ID and clock widths.
                // Copy selected count prefixes and packed edges in original order.
                let mut cursor = 0;
                for (i, segment) in segments.iter().enumerate() {
                    let end = cursor + super::count_len(segment.count as usize) as usize;
                    if selected.contains(&i) {
                        output.write_all(&record.raw[cursor..end])?;
                        pos += (end - cursor + segment.data.len()) as u64;
                        edge_count += u64::from(segment.count);
                    }
                    cursor = end;
                }
                let original = decoder.row_or_null(data.context("missing row payload")?);
                let mut values = Vec::with_capacity(indices.len() + fitted.len());
                for (&col, buf) in indices.iter().zip(&mut raw_scratch) {
                    values.push(decoder.decode_column_value(original, col, buf)?);
                }
                if let Some(batch) = &batch {
                    batch.append_row(row, &mut values)?;
                }
                encoder.encode_row_into(&values, &mut payload, &mut scratch)?;
                let len = u32::try_from(payload.len())?;
                output.write_all(&len.to_le_bytes())?;
                for &i in &selected {
                    output.write_all(segments[i].data)?;
                }
                output.write_all(&payload)?;
                pos += 4 + u64::from(len);
                offsets.push(pos)?;
            }
        }
        output.flush()?;
        offsets.finish(rows, edge_count)?;
    }
    Ok(())
}

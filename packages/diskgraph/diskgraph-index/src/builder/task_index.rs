// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Project existing shards in node order. The caller supplies fitted values in
//! bounded Arrow batches, so each field has exactly one encoder implementation.
use crate::{
    builder::{
        compute_relation_layouts, count_len, max_delta_for_bytes, shard_node_count, write_len_le,
        OffsetChunkWriter,
    },
    layout::{RelationLayout, EDGES_FILENAME, OFFSETS_FILENAME},
    reader::ShardReader,
};
use anyhow::{ensure, Context, Result};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_rowpack::{
    ColumnEncoding, IngestedType, RowPackColumn, RowPackConfig, RowPackContext,
    RowPackContextBuilder, RowPackDecodeScratch, RowPackDecoder, RowPackEncoder, RowPackScratch,
    ValueRef,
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

// A delta spans the full projected record, including the length field itself.
// Use the same width for the delta and length, as the ordinary builder does.
fn record_width(bytes_without_length: u64) -> Result<u8> {
    (2..=4)
        .find(|&width| bytes_without_length <= max_delta_for_bytes(width) - u64::from(width))
        .context("projected record exceeds the four-byte DiskGraph limit")
}

struct ProjectedShard {
    output: BufWriter<File>,
    offsets: OffsetChunkWriter,
    pos: u64,
}

impl ProjectedShard {
    fn new(dir: &Path, width: u8) -> Result<Self> {
        let output = BufWriter::new(
            File::options()
                .write(true)
                .create_new(true)
                .open(dir.join(EDGES_FILENAME))?,
        );
        let mut offsets = OffsetChunkWriter::try_new(&dir.join(OFFSETS_FILENAME), width, width)?;
        offsets.push(0)?;
        Ok(Self {
            output,
            offsets,
            pos: 0,
        })
    }

    fn end_record(&mut self, bytes: u64) -> Result<()> {
        self.pos += bytes;
        self.offsets.push(self.pos)
    }

    fn finish(mut self, rows: u64, edges: u64) -> Result<()> {
        self.output.flush()?;
        self.offsets.finish(rows, edges)?;
        Ok(())
    }

    // Widths are shard-wide. Only an overflow needs a second pass over the
    // prefix. Reuse the stored IDs and adjacency without calling the encoders again.
    fn widen(
        self,
        dir: &Path,
        width: u8,
        layouts: Arc<Vec<RelationLayout>>,
        rows: u64,
        edges: u64,
    ) -> Result<Self> {
        let padding = usize::from(width - self.offsets.node_data_len_bytes);
        self.finish(rows, edges)?;
        let old = tempfile::tempdir_in(dir)?;
        for name in [EDGES_FILENAME, OFFSETS_FILENAME] {
            fs::rename(dir.join(name), old.path().join(name))?;
        }
        let mut next = Self::new(dir, width)?;
        if rows > 0 {
            let previous = ShardReader::open(old.path(), layouts, true)?;
            for i in 0..rows {
                let record = previous.edges_for_node(i)?;
                let (segments, _) = record.parse()?;
                let counts: usize = segments
                    .iter()
                    .map(|s| count_len(s.count as usize) as usize)
                    .sum();
                // Zero-extend just the little-endian length after the count prefixes.
                let split = counts + usize::from(record.node_data_len_bytes);
                next.output.write_all(&record.raw[..split])?;
                next.output.write_all(&[0; 2][..padding])?;
                next.output.write_all(&record.raw[split..])?;
                next.end_record((record.raw.len() + padding) as u64)?;
            }
        }
        Ok(next)
    }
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
    let table_dir = table.to_lowercase();
    let src = base.join("nodes").join(&table_dir);
    let dst = destination.join("nodes").join(&table_dir);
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
    // The projection has no statistics pass. Use RowPack's variable-length
    // encoding for scalar model IDs before adding the original raw columns.
    for column in &mut target.columns {
        if let ColumnEncoding::Int { varint, .. } = &mut column.encoding {
            *varint = true;
        }
    }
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

    let projected_layouts = Arc::new(
        selected
            .iter()
            .map(|&i| layouts[i].clone())
            .collect::<Vec<_>>(),
    );
    for (shard, bounds) in node.shards.iter().enumerate() {
        // Every metadata entry needs a readable shard, including zero-row shards.
        let name = format!("shard-{shard:05}");
        let source = ShardReader::open(&src.join(&name), layouts.clone(), true)?;
        let rows = source.header().nodes;
        ensure!(
            rows == shard_node_count(node, shard)?,
            "shard bounds differ"
        );
        let dir = dst.join(name);
        fs::create_dir(&dir)?;
        let mut writer = ProjectedShard::new(&dir, 2)?;
        let mut prefix = Vec::new();
        let mut scratch = RowPackScratch::new(encoder.context());
        let mut raw_scratch: Vec<_> = indices
            .iter()
            .map(|_| RowPackDecodeScratch::default())
            .collect();
        let mut payload = Vec::new();
        let mut edge_count = 0u64;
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
                prefix.clear();
                let mut edge_bytes = 0;
                let mut row_edges = 0;
                let mut cursor = 0;
                for (i, segment) in segments.iter().enumerate() {
                    let end = cursor + count_len(segment.count as usize) as usize;
                    if selected.contains(&i) {
                        prefix.extend_from_slice(&record.raw[cursor..end]);
                        edge_bytes += segment.data.len() as u64;
                        row_edges += u64::from(segment.count);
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
                let size = prefix.len() as u64 + edge_bytes + payload.len() as u64;
                let width = record_width(size)?;
                if width > writer.offsets.delta_bytes {
                    writer = writer.widen(
                        &dir,
                        width,
                        projected_layouts.clone(),
                        start + row as u64,
                        edge_count,
                    )?;
                }
                let width = writer.offsets.node_data_len_bytes;
                write_len_le(&mut prefix, u32::try_from(payload.len())?, width)?;
                writer.output.write_all(&prefix)?;
                for &i in &selected {
                    writer.output.write_all(segments[i].data)?;
                }
                writer.output.write_all(&payload)?;
                writer.end_record(size + u64::from(width))?;
                edge_count += row_edges;
            }
        }
        writer.finish(rows, edge_count)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_width_includes_the_length_prefix() {
        for (width, maximum) in [(2, 0xffff), (3, 0xff_ffff), (4, 0xffff_ffff)] {
            let exact = maximum - u64::from(width);
            assert_eq!(record_width(exact).unwrap(), width);
            if width == 4 {
                assert!(record_width(exact + 1).is_err());
            } else {
                assert_eq!(record_width(exact + 1).unwrap(), width + 1);
            }
        }
    }
}

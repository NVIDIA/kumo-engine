// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Experimental local two-pass ingest for the DiskGraph SSD investigation.
use super::*;
use diskgraph_index::builder::{compute_relation_layouts, select_delta_bytes, OffsetChunkWriter};
use diskgraph_index::layout::{OffsetFileHeader, RelationLayout, LAYOUT_VERSION};
use std::io::BufReader;

mod source;
mod writer;
pub(super) use source::{batch_start, origin_path, ReplayPlan};

pub(super) fn validate(source: &GraphConfig, options: &IngestOptions) -> Result<()> {
    ensure!(
        options.parent_index_path.is_none() && options.resolve_columns.is_empty(),
        "only fresh base graphs supported"
    );
    for table in &source.tables {
        ensure!(
            matches!(
                &table.source,
                graph_config::DataSource::Parquet { .. }
                    | graph_config::DataSource::ObjectStoreParquet { .. }
            ) && table.edge_table.is_none()
                && !table.group_by_timestamp,
            "deferred encoding requires ungrouped Parquet node tables"
        );
    }
    Ok(())
}

// Read each skeleton sequentially. Copy already-packed neighbor entries verbatim.
// Start with the skeleton width; widen previous records if adding rows changes
// the eager builder's choice. Its 2/3/4-byte thresholds are part of physical equivalence.
struct Shard {
    path: PathBuf,
    output: BufWriter<fs::File>,
    offsets: OffsetChunkWriter,
    width: u8,
    expected: u64,
    rows: u64,
    position: u64,
    max_payload: u32,
    max_counts: Vec<usize>,
    edges: u64,
    expected_edges: u64,
    consumed: u64,
    entry_buf: Vec<u8>,
    input_width: u8,
    mapped_input: Option<Mmap>,
}

impl Shard {
    fn open(path: PathBuf, relations: usize) -> Result<Self> {
        let header: OffsetFileHeader =
            bincode::deserialize_from(fs::File::open(path.join("offsets.bin"))?)?;
        ensure!(
            header.version == LAYOUT_VERSION,
            "unexpected skeleton version"
        );
        let width = header.delta_bytes;
        ensure!(
            (2..=4).contains(&width) && header.node_data_len_bytes == width,
            "invalid layout width"
        );
        let mut offsets = OffsetChunkWriter::try_new(&path.join("offsets.late"), width, width)?;
        offsets.push(0)?;
        let file = fs::File::open(path.join("edges.bin"))?;
        // SAFETY: the unpublished topology stays immutable until finish replaces its directory entry.
        let mapped_input = if file.metadata()?.len() > 0 {
            Some(unsafe { Mmap::map(&file)? })
        } else {
            None
        };
        Ok(Self {
            mapped_input,
            output: BufWriter::with_capacity(
                256 * 1024,
                fs::File::create(path.join("edges.late"))?,
            ),
            expected: header.nodes,
            expected_edges: header.edge_count,
            path,
            offsets,
            width,
            consumed: 0,
            rows: 0,
            position: 0,
            max_payload: 0,
            max_counts: vec![0; relations],
            edges: 0,
            entry_buf: vec![],
            input_width: width,
        })
    }

    // Copy counts and neighbors directly out of the immutable topology mapping.
    // Decode each count once to preserve width selection and detect truncated input.
    fn append_payload(&mut self, layouts: &[RelationLayout], payload: &[u8]) -> Result<()> {
        ensure!(
            self.rows < self.expected && payload.len() <= MAX_NODE_DATA_LEN,
            "invalid replayed row"
        );
        self.max_payload = self.max_payload.max(payload.len() as u32);
        let start = usize::try_from(self.consumed)?;
        let input = self
            .mapped_input
            .as_deref()
            .unwrap_or_default()
            .get(start..)
            .context("short topology")?;
        let mut header = 0;
        let mut neighbors = 0;
        for (layout, maximum) in layouts.iter().zip(&mut self.max_counts) {
            let first = *input.get(header).context("short count")?;
            header += 1;
            let extra = usize::from(first >> 6);
            let mut count = usize::from(first & 63);
            if extra != 0 {
                for byte in input.get(header..header + extra).context("short count")? {
                    count = (count << 8) | usize::from(*byte);
                }
                header += extra;
            }
            *maximum = (*maximum).max(count);
            self.edges += count as u64;
            neighbors += count * layout.entry_bytes;
        }
        let edge_start = header + usize::from(self.input_width);
        let end = edge_start + neighbors;
        ensure!(
            input
                .get(header..edge_start)
                .is_some_and(|s| s.iter().all(|&b| b == 0))
                && end <= input.len(),
            "bad topology record"
        );
        let body = header + neighbors + payload.len();
        if (body + usize::from(self.width)) as u64 >= 1u64 << (8 * self.width) {
            let width = select_delta_bytes(layouts, &self.max_counts, self.max_payload, true)?;
            ensure!(width > self.width, "oversized record");
            self.widen(layouts, width)?;
        }
        let input = &self.mapped_input.as_ref().unwrap()[start..start + end];
        self.output.write_all(&input[..header])?;
        self.output
            .write_all(&(payload.len() as u32).to_le_bytes()[..usize::from(self.width)])?;
        self.output.write_all(&input[edge_start..])?;
        self.output.write_all(payload)?;
        self.position += (body + usize::from(self.width)) as u64;
        self.offsets.push(self.position)?;
        self.rows += 1;
        self.consumed += end as u64;
        Ok(())
    }

    /// Widen only this unpublished shard. The typed length field is already
    /// present for every row, so rewrite sequentially without touching Parquet.
    fn widen(&mut self, layouts: &[RelationLayout], new_width: u8) -> Result<()> {
        self.output.flush()?;
        let old_path = self.path.join("edges.late");
        let widened_path = self.path.join("edges.wide");
        let mut reader = BufReader::with_capacity(256 * 1024, fs::File::open(&old_path)?);
        let mut writer = BufWriter::with_capacity(256 * 1024, fs::File::create(&widened_path)?);
        let mut offsets =
            OffsetChunkWriter::try_new(&self.path.join("offsets.wide"), new_width, new_width)?;
        let mut position = 0u64;
        offsets.push(0)?;
        for _ in 0..self.rows {
            let mut body = 0usize;
            for layout in layouts {
                let mut bytes = [0u8; 4];
                reader.read_exact(&mut bytes[..1])?;
                let n = usize::from(bytes[0] >> 6) + 1;
                reader.read_exact(&mut bytes[1..n])?;
                writer.write_all(&bytes[..n])?;
                let mut count = usize::from(bytes[0] & 63);
                for byte in &bytes[1..n] {
                    count = (count << 8) | usize::from(*byte);
                }
                body += count * layout.entry_bytes;
                position += n as u64;
            }
            let mut bytes = [0u8; 4];
            reader.read_exact(&mut bytes[..self.width as usize])?;
            body += u32::from_le_bytes(bytes) as usize;
            writer.write_all(&bytes[..new_width as usize])?;
            self.entry_buf.resize(body, 0);
            reader.read_exact(&mut self.entry_buf)?;
            writer.write_all(&self.entry_buf)?;
            position += u64::from(new_width) + body as u64;
            offsets.push(position)?;
        }
        ensure!(
            reader.read(&mut [0])? == 0,
            "unexpected bytes after last attached row"
        );
        drop(reader);
        writer.flush()?;
        // Close both replaced handles before renaming over their paths on Windows.
        self.output = writer;
        self.offsets = offsets;
        fs::rename(widened_path, old_path)?;
        fs::rename(
            self.path.join("offsets.wide"),
            self.path.join("offsets.late"),
        )?;
        self.position = position;
        self.width = new_width;
        Ok(())
    }

    fn finish(mut self, layouts: &[RelationLayout]) -> Result<()> {
        ensure!(
            self.rows == self.expected
                && self.edges == self.expected_edges
                && self.consumed == self.mapped_input.as_deref().unwrap_or_default().len() as u64,
            "skeleton/source count mismatch"
        );
        let width = select_delta_bytes(layouts, &self.max_counts, self.max_payload, true)?;
        if width != self.width {
            ensure!(width > self.width, "unexpected narrower eager width");
            self.widen(layouts, width)?;
        }
        self.offsets.finish(self.rows, self.edges)?;
        self.output.flush()?;
        self.output.get_ref().sync_all()?;
        drop(self.output);
        drop(self.mapped_input);
        fs::OpenOptions::new()
            .write(true)
            .open(self.path.join("offsets.late"))?
            .sync_all()?;
        let stats_path = self.path.join("build_stats.json");
        let mut stats: JsonValue = serde_json::from_reader(fs::File::open(&stats_path)?)?;
        ensure!(
            stats["build_stats"]["truncated_nodes"] == 0,
            "truncated skeleton unsupported"
        );
        stats["node_edge_stats"]["byte_len"] = self.position.into();
        let mut stats_file = fs::File::create(stats_path)?;
        stats_file.write_all(&serde_json::to_vec_pretty(&stats)?)?;
        stats_file.sync_all()?;
        for name in ["edges", "offsets"] {
            fs::rename(
                self.path.join(format!("{name}.late")),
                self.path.join(format!("{name}.bin")),
            )?;
        }
        #[cfg(unix)]
        fs::File::open(&self.path)?.sync_all()?;
        Ok(())
    }
}

pub(super) fn attach(ctx: &IngestContext, root: &Path, meta: &DatasetMetadata) -> Result<()> {
    let mut stats = HashMap::new();
    let mut cutoff_tables = Vec::new();
    for table in &ctx.source.tables {
        let dir = root.join("nodes").join(table.name.to_lowercase());
        let row_ctx =
            diskgraph_rowpack::RowPackContext::from_bytes(&fs::read(dir.join("node_data.ctx"))?)?;
        let encoder = RowPackEncoder::new(row_ctx)?;
        let relations: Vec<_> = meta
            .edge_relations
            .iter()
            .filter(|r| r.src_type == table.name)
            .cloned()
            .collect();
        let layouts = compute_relation_layouts(&relations, &meta.node_types)?;
        let mut cutoff = ctx
            .cutoff_col_stats
            .as_ref()
            .and_then(|req| req.table(table));
        if let Some(merged) =
            writer::attach_table(ctx, root, table, &encoder, &dir, &layouts, cutoff.as_mut())?
        {
            stats.insert(table.name.clone(), merged);
        }
        cutoff_tables.extend(cutoff);
    }
    if let Some(request) = &ctx.cutoff_col_stats {
        request.publish(root, ctx.source.timestamp_unit, cutoff_tables)?;
    }
    ctx.publish_column_stats(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskgraph_index::reader::ShardReader;

    #[test]
    fn widening_preserves_earlier_rows_and_offsets() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let mut offsets = OffsetChunkWriter::try_new(&dir.join("offsets.bin"), 2, 2)?;
        for offset in [0, 2, 4] {
            offsets.push(offset)?;
        }
        offsets.finish(2, 0)?;
        fs::write(dir.join("edges.bin"), [0; 4])?;
        fs::write(
            dir.join("build_stats.json"),
            br#"{"build_stats":{"truncated_nodes":0},"node_edge_stats":{}}"#,
        )?;
        let large = vec![42; 70_000];
        let mut writer = Shard::open(dir.to_owned(), 0)?;
        writer.append_payload(&[], b"first")?;
        writer.append_payload(&[], &large)?;
        writer.finish(&[])?;
        let reader = ShardReader::open(dir, Arc::new(vec![]), true)?;
        assert_eq!(reader.header().delta_bytes, 3);
        assert_eq!(
            reader.edges_for_node(0)?.node_data()?,
            Some(b"first".as_slice())
        );
        assert_eq!(
            reader.edges_for_node(1)?.node_data()?,
            Some(large.as_slice())
        );
        Ok(())
    }
}

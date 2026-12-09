// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source positions follow accepted rows through the ordinary parallel node writer.
//! A table-sized, read-only set of encoded chunks serves all shard writers.
use super::*;
use rayon::prelude::*;

mod coordinated;

pub(crate) fn origin_path(root: &Path, table: &str, shard: usize) -> PathBuf {
    root.join("_tmp/deferred_origin")
        .join(table.to_lowercase())
        .join(format!("{shard:05}.bin"))
}

pub(crate) fn source_starts(table: &TableSpec) -> Result<HashMap<String, u32>> {
    let mut starts = HashMap::new();
    let mut rows = 0u32;
    for file in parquet_inputs(table) {
        let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(&file.path)?)?;
        ensure!(
            starts.insert(file.path, rows).is_none(),
            "duplicate source path"
        );
        rows = rows
            .checked_add(reader.metadata().file_metadata().num_rows().try_into()?)
            .context("source ordinal exceeds 32 bits")?;
    }
    Ok(starts)
}

pub(crate) fn batch_start(batch: &RecordBatch, starts: &HashMap<String, u32>) -> Result<u32> {
    let schema = batch.schema();
    let path = schema
        .metadata
        .get("diskgraph.source.path")
        .context("no source path")?;
    let within: u32 = schema
        .metadata
        .get("diskgraph.source.row")
        .context("no source row")?
        .parse()?;
    let base = starts
        .get(path)
        .context("unexpected source path")?
        .checked_add(within)
        .context("source ordinal overflow")?;
    base.checked_add(batch.num_rows().try_into()?)
        .context("batch ordinal overflow")?;
    Ok(base)
}

struct Group {
    start: u32,
    path: Arc<String>,
    metadata: ArrowReaderMetadata,
    index: usize,
    rows: usize,
}

struct Payloads {
    start: u32,
    ends: Vec<u32>,
    data: Vec<u8>,
}

fn encode_group(
    group: &Group,
    table: &TableSpec,
    clock: TimeUnit,
    encoder: &RowPackEncoder,
    keyspecs: &[(usize, IngestedType)],
    chunk_rows: usize,
    mut publish: impl FnMut(Payloads) -> Result<()>,
) -> Result<()> {
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
        fs::File::open(group.path.as_str())?,
        group.metadata.clone(),
    )
    .with_row_groups(vec![group.index])
    .with_batch_size(8192)
    .build()?;
    let mut access =
        RowAccess::new(build_row_access_hints(table), RowAccessStats::default()).with_clock(clock);
    let mut keys = vec![Vec::new(); table.columns.len()];
    let (mut tags, mut bools, mut bytes, mut floats) = (vec![], vec![], vec![], vec![]);
    let mut data = Vec::new();
    let mut start = group.start;
    let mut remaining = group.rows;
    let mut ends = Vec::with_capacity(remaining.min(chunk_rows) + 1);
    ends.push(0);
    for batch in reader {
        let batch = batch?;
        let cols = build_access_cols(&batch, table, &HashSet::new())?;
        access.set_cols(&cols);
        for row in 0..batch.num_rows() {
            access.set_row(row);
            for (idx, ty) in keyspecs {
                let key = &mut keys[*idx];
                key.clear();
                if key_from_access_into_buf(&mut access, *idx, &table.columns[*idx], ty, key)
                    .is_err()
                {
                    key.clear();
                }
            }
            tags.clear();
            bools.clear();
            bytes.clear();
            encoder.encode_row_from_access_into_buffers(
                &mut access,
                &mut tags,
                &mut bools,
                &mut bytes,
                &mut floats,
                &keys,
            )?;
            data.extend_from_slice(&tags);
            data.extend_from_slice(&bools);
            data.extend_from_slice(&bytes);
            ends.push(u32::try_from(data.len()).context("encoded source chunk exceeds 4 GiB")?);
            let rows = ends.len() - 1;
            if rows == chunk_rows || rows == remaining {
                publish(Payloads {
                    start,
                    data: std::mem::take(&mut data),
                    ends: std::mem::take(&mut ends),
                })?;
                remaining = remaining.checked_sub(rows).context("extra replay rows")?;
                start = start
                    .checked_add(rows.try_into()?)
                    .context("source position overflow")?;
                if remaining > 0 {
                    ends = Vec::with_capacity(remaining.min(chunk_rows) + 1);
                    ends.push(0);
                }
            }
        }
        access.set_cols(&[]);
    }
    ensure!(
        remaining == 0 && ends.is_empty(),
        "source group row count changed"
    );
    Ok(())
}

pub(super) fn attach_table(
    ctx: &IngestContext,
    root: &Path,
    table: &TableSpec,
    encoder: &RowPackEncoder,
    dir: &Path,
    layouts: &[RelationLayout],
) -> Result<()> {
    let mut groups = Vec::new();
    let mut start = 0u32;
    for file in parquet_inputs(table) {
        let path = Arc::new(file.path);
        let metadata =
            ArrowReaderMetadata::load(&fs::File::open(path.as_str())?, Default::default())?;
        for (index, group) in metadata.metadata().row_groups().iter().enumerate() {
            let rows = u32::try_from(group.num_rows())?;
            if rows > 0 {
                groups.push(Group {
                    path: path.clone(),
                    metadata: metadata.clone(),
                    index,
                    start,
                    rows: rows as usize,
                });
                start = start.checked_add(rows).context("source ordinal overflow")?;
            }
        }
    }
    let mut keyspecs = Vec::new();
    if let Some(name) = &table.primary_key {
        let idx = column_index(table, name)?;
        keyspecs.push((idx, table.columns[idx].ingested_dtype.clone()));
    }
    for relation in ctx
        .relationships
        .iter()
        .filter(|r| r.src_table == table.name)
    {
        let idx = column_index(table, &relation.src_column)?;
        let ty = ctx
            .fk_edge_targets
            .get(&format!("{}.{}", table.name, relation.src_column))
            .map(|v| v.target_type.clone())
            .unwrap_or_else(|| table.columns[idx].ingested_dtype.clone());
        keyspecs.push((idx, ty));
    }
    // RowPack consults pre-parsed key bytes only for these three logical types.
    // The structural pass has already performed validation and the FK join.
    keyspecs.retain(|(idx, _)| {
        matches!(
            encoder.context().columns[*idx].logical_type,
            diskgraph_rowpack::IngestedType::Uuid
                | diskgraph_rowpack::IngestedType::Uuid256
                | diskgraph_rowpack::IngestedType::Ip
        )
    });
    if std::env::var("DG_COORDINATED_ATTACH").as_deref() == Ok("1") {
        return coordinated::write_table(
            ctx, root, table, encoder, dir, layouts, &groups, &keyspecs,
        );
    }
    let packed: Vec<Payloads> = groups
        .par_iter()
        .map(|g| {
            let mut packed = None;
            encode_group(
                g,
                table,
                ctx.source.timestamp_unit,
                encoder,
                &keyspecs,
                g.rows,
                |payload| {
                    packed = Some(payload);
                    Ok(())
                },
            )?;
            packed.context("missing encoded row group")
        })
        .collect::<Result<_>>()?;
    // Seed each source page with its first group. Adjacent tiny groups share a page.
    let pages: Vec<usize> = (0..u64::from(start))
        .step_by(4096)
        .map(|base| packed.partition_point(|g| u64::from(g.start) <= base) - 1)
        .collect();
    (0..ctx.num_shards)
        .into_par_iter()
        .try_for_each(|id| -> Result<()> {
            let mut shard = Shard::open(dir.join(format!("shard-{id:05}")), layouts.len())?;
            let path = origin_path(root, &table.name, id);
            if shard.expected > 0 {
                let mut origins = BufReader::with_capacity(256 * 1024, fs::File::open(&path)?);
                let mut buf = [0u8; 32 * 1024];
                let mut remaining = shard.expected;
                while remaining > 0 {
                    let n = remaining.min((buf.len() / 4) as u64) as usize;
                    origins.read_exact(&mut buf[..n * 4])?;
                    for &word in buf[..n * 4].as_chunks::<4>().0 {
                        let row = u32::from_le_bytes(word);
                        ensure!(row < start, "source ordinal outside table");
                        let mut i = pages[row as usize / 4096];
                        while i + 1 < packed.len() && packed[i + 1].start <= row {
                            i += 1;
                        }
                        let g = &packed[i];
                        let j = (row - g.start) as usize;
                        shard.append_payload(
                            layouts,
                            &g.data[g.ends[j] as usize..g.ends[j + 1] as usize],
                        )?;
                    }
                    remaining -= n as u64;
                }
                ensure!(origins.read(&mut [0])? == 0, "extra source ordinals");
            }
            shard.finish(layouts)?;
            if path.exists() {
                fs::remove_file(path)?;
            }
            Ok(())
        })?;
    Ok(())
}

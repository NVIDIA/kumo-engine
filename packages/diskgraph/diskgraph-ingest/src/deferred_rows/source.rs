// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source positions follow accepted rows through the ordinary parallel node writer.
//! Reopen those source row groups and encode chunks with byte boundaries.
use super::*;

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

pub(super) struct Group {
    pub(super) start: u32,
    path: Arc<String>,
    metadata: ArrowReaderMetadata,
    index: usize,
    pub(super) rows: usize,
}

pub(super) struct Payloads {
    pub(super) start: u32,
    pub(super) ends: Vec<u32>,
    pub(super) data: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_group<O: diskgraph_rowpack::ColumnValueObserver>(
    group: &Group,
    table: &TableSpec,
    clock: TimeUnit,
    encoder: &RowPackEncoder,
    keyspecs: &[(usize, IngestedType, bool)],
    chunk_rows: usize,
    observer: &mut O,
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
    // Ordinary ingestion skips a null source clock or an unparseable PK before
    // invoking its observer. A non-null clock that fails conversion is observed.
    let clock_idx = table
        .create_time
        .as_deref()
        .map(|name| column_index(table, name))
        .transpose()?;
    for batch in reader {
        let batch = batch?;
        let cols = build_access_cols(&batch, table, &HashSet::new())?;
        let clock_array = clock_idx.map(|idx| &cols[idx]);
        access.set_cols(&cols);
        for row in 0..batch.num_rows() {
            access.set_row(row);
            let mut eligible = clock_array.is_none_or(|clock| clock.is_valid(row));
            for (idx, ty, required) in keyspecs {
                let key = &mut keys[*idx];
                key.clear();
                if key_from_access_into_buf(&mut access, *idx, &table.columns[*idx], ty, key)
                    .is_err()
                {
                    key.clear();
                    if *required {
                        eligible = false;
                    }
                }
            }
            if eligible {
                tags.clear();
                bools.clear();
                bytes.clear();
                if observer.wants_create_time() {
                    observer.start_row(
                        clock_idx.and_then(|idx| access.get_timestamp(idx).ok().flatten()),
                    );
                }
                encoder.encode_row_observed(
                    &mut access,
                    &mut tags,
                    &mut bools,
                    &mut bytes,
                    &mut floats,
                    &keys,
                    None,
                    None,
                    observer,
                )?;
                if observer.wants_create_time() {
                    observer.finish_row(
                        !encoded_clock_is_null(&tags, clock_idx)
                            && tags.len() + bools.len() + bytes.len() <= MAX_NODE_DATA_LEN,
                    );
                }
                data.extend_from_slice(&tags);
                data.extend_from_slice(&bools);
                data.extend_from_slice(&bytes);
            }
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

pub(super) fn row_groups(table: &TableSpec) -> Result<Vec<Group>> {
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
    Ok(groups)
}

pub(super) fn encoding_keys(
    ctx: &IngestContext,
    table: &TableSpec,
    encoder: &RowPackEncoder,
    collecting_stats: bool,
) -> Result<Vec<(usize, IngestedType, bool)>> {
    let mut keyspecs = Vec::new();
    if let Some(name) = &table.primary_key {
        let idx = column_index(table, name)?;
        keyspecs.push((
            idx,
            table.columns[idx].ingested_dtype.clone(),
            collecting_stats,
        ));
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
        keyspecs.push((idx, ty, false));
    }
    // Replay needs the PK for stats eligibility and these three types for their packed bytes.
    keyspecs.retain(|(idx, _, required)| {
        *required
            || matches!(
                encoder.context().columns[*idx].logical_type,
                diskgraph_rowpack::IngestedType::Uuid
                    | diskgraph_rowpack::IngestedType::Uuid256
                    | diskgraph_rowpack::IngestedType::Ip
            )
    });
    Ok(keyspecs)
}

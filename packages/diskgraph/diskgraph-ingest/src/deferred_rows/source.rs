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

// Captured before either pass. The manifest order defines source row numbers;
// worker completion order never participates in the mapping.
pub(crate) struct ReplayPlan {
    files: Vec<ReplayFile>,
    pub(super) groups: Vec<Group>,
}

struct ReplayFile {
    input: ParquetInput,
    first_row: u32,
    groups: std::ops::Range<usize>,
    local_stamp: Option<LocalStamp>,
}

#[derive(PartialEq)]
struct LocalStamp {
    size: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

impl LocalStamp {
    fn read(path: &str) -> Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        let meta = fs::metadata(path)?;
        Ok(Self {
            size: meta.len(),
            modified: meta.modified()?,
            #[cfg(unix)]
            identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
        })
    }
}

impl ReplayPlan {
    pub(crate) fn capture(table: &TableSpec, transfer: Option<&CloudTransfer>) -> Result<Self> {
        let mut files = Vec::new();
        let mut groups = Vec::new();
        let mut next = 0u32;
        for input in parquet_inputs(table) {
            let local_stamp = (!is_cloud_path(&input.path))
                .then(|| LocalStamp::read(&input.path))
                .transpose()?;
            // No resident budget here: cloud planning reads only the pinned footer.
            let resident = ResidentFile::load(
                &input.path,
                TableFormat::Parquet,
                transfer,
                None,
                input.condition.clone(),
            )?;
            let metadata = resident
                .parquet_metadata
                .context("missing Parquet metadata")?;
            let first_row = next;
            let first_group = groups.len();
            for (index, group) in metadata.metadata().row_groups().iter().enumerate() {
                let rows = u32::try_from(group.num_rows())?;
                if rows > 0 {
                    groups.push(Group {
                        file: files.len(),
                        index,
                        start: next,
                        rows: rows as usize,
                    });
                    next = next
                        .checked_add(rows)
                        .context("source ordinal exceeds 32 bits")?;
                }
            }
            files.push(ReplayFile {
                input,
                first_row,
                groups: first_group..groups.len(),
                local_stamp,
            });
        }
        Ok(Self { files, groups })
    }

    pub(crate) fn starts(&self) -> Result<HashMap<String, u32>> {
        let starts: HashMap<_, _> = self
            .files
            .iter()
            .map(|f| (f.input.path.clone(), f.first_row))
            .collect();
        ensure!(starts.len() == self.files.len(), "duplicate source path");
        Ok(starts)
    }

    pub(super) fn check_local_files(&self) -> Result<()> {
        for file in &self.files {
            if let Some(stamp) = &file.local_stamp {
                ensure!(
                    LocalStamp::read(&file.input.path)? == *stamp,
                    "local Parquet source changed during deferred ingestion: {}",
                    file.input.path
                );
            }
        }
        Ok(())
    }

    // Admit a group of complete objects that fit simultaneously *before* loading
    // any. Waiting for another permit while holding the whole budget would deadlock.
    pub(super) fn replay(
        &self,
        transfer: Option<&CloudTransfer>,
        loaders: usize,
        mut encode: impl FnMut(std::ops::Range<usize>, usize, &[ResidentFile]) -> Result<()>,
    ) -> Result<()> {
        use rayon::prelude::*;
        let budget = resident_object_budget(transfer)?;
        let slots = transfer.map_or(usize::MAX, |t| {
            t.stats_handle().snapshot().total_buffers.min(loaders)
        });
        let mut first = 0;
        while first < self.files.len() {
            let mut remaining = budget.as_ref().map_or(u64::MAX, |b| b.normal_limit_bytes());
            let mut count = 0;
            for file in self.files[first..].iter().take(slots.max(1)) {
                let size = file.input.condition.as_ref().map_or(0, |c| c.size);
                let Some(left) = remaining.checked_sub(size) else {
                    break;
                };
                remaining = left;
                count += 1;
            }
            // Let ordinary admission report a single object larger than the budget.
            let files = &self.files[first..first + count.max(1)];
            let residents = files
                .par_iter()
                .map(|f| {
                    ResidentFile::load(
                        &f.input.path,
                        TableFormat::Parquet,
                        transfer,
                        budget.as_ref(),
                        f.input.condition.clone(),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            encode(
                files[0].groups.start..files.last().unwrap().groups.end,
                first,
                &residents,
            )?;
            first += files.len();
        }
        Ok(())
    }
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
    pub(super) file: usize,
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
    resident: &ResidentFile,
    table: &TableSpec,
    clock: TimeUnit,
    encoder: &RowPackEncoder,
    keyspecs: &[(usize, IngestedType, bool)],
    chunk_rows: usize,
    observer: &mut O,
    mut publish: impl FnMut(Payloads) -> Result<()>,
) -> Result<()> {
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
        resident.source.reader(false)?,
        resident
            .parquet_metadata
            .as_ref()
            .context("missing replay metadata")?
            .clone(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident_parquet_tests::int_batch;
    use object_store::{memory::InMemory, ObjectStoreExt};
    use parquet::arrow::ArrowWriter;

    // Equal-size valid replacements exercise identity checks independently of size and row count.
    fn parquet(value: i64) -> Result<Vec<u8>> {
        let batch = int_batch("id", [value]);
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None)?;
        for _ in 0..3 {
            writer.write(&batch)?;
            writer.flush()?;
        }
        Ok(writer.into_inner()?)
    }

    #[test]
    fn replay_uses_one_pinned_download_per_file_and_rejects_replacement() -> Result<()> {
        let runtime = tokio::runtime::Runtime::new()?;
        let store = Arc::new(InMemory::new());
        let files = ["b.parquet", "a.parquet", "c.parquet"];
        let original = parquet(42)?;
        let replacement = parquet(43)?;
        assert_eq!(original.len(), replacement.len());
        for file in files {
            runtime.block_on(store.put(&file.into(), original.clone().into()))?;
        }
        let mut config = diskgraph_fs::CloudTransferConfig::from_env();
        config.max_bytes = 2 * original.len() as u64;
        config.buffer_count = 2;
        config.max_file_retries = 0;
        let transfer = CloudTransfer::new(store.clone(), config);
        let mut table = crate::tests_repopulate_helpers::node_table("nodes", Some("id"));
        table.source = graph_config::DataSource::Parquet {
            paths: files.map(|f| format!("s3://bucket/{f}")).to_vec(),
        };
        promote_legacy_cloud_parquet_table(&mut table, &transfer)?;
        let plan = ReplayPlan::capture(&table, Some(&transfer))?;
        let starts = plan.starts()?;
        assert_eq!(
            files.map(|f| starts[&format!("s3://bucket/{f}")]),
            [0, 3, 6]
        );
        let before = transfer.stats_handle().snapshot().parts_started;
        let mut windows = Vec::new();
        plan.replay(Some(&transfer), 4, |range, first, residents| {
            windows.push(residents.len());
            for group in &plan.groups[range] {
                let file = &residents[group.file - first];
                let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
                    file.source.reader(false)?,
                    file.parquet_metadata.clone().unwrap(),
                )
                .with_row_groups(vec![group.index])
                .build()?;
                assert_eq!(
                    reader.collect::<Result<Vec<_>, _>>()?,
                    [int_batch("id", [42])]
                );
            }
            Ok(())
        })?;
        assert_eq!(windows, [2, 1]);
        // Each object is smaller than a transfer part. Nine row groups cost three GETs.
        assert_eq!(transfer.stats_handle().snapshot().parts_started - before, 3);
        runtime.block_on(store.put(&files[0].into(), replacement.into()))?;
        assert!(plan
            .replay(Some(&transfer), 4, |_, _, _| panic!(
                "accepted changed object"
            ))
            .is_err());
        Ok(())
    }

    #[test]
    fn changed_local_input_aborts_before_publication() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("source.parquet");
        let replacement = tmp.path().join("new.parquet");
        fs::write(&path, parquet(42)?)?;
        fs::write(&replacement, parquet(43)?)?;
        let source = serde_json::from_value(serde_json::json!({
            "dataset_name":"changed", "tables":[{"name":"nodes",
            "source":{"type":"parquet","paths":[path]},
            "columns":[{"name":"id","ingested_dtype":"int64"}]}]
        }))?;
        let output = tmp.path().join("index");
        let once = std::sync::Once::new();
        let options = IngestOptions {
            defer_row_encoding: true,
            progress: Some(Arc::new(move |event| {
                if event.phase == ProgressPhase::Index {
                    once.call_once(|| fs::rename(&replacement, &path).unwrap());
                }
            })),
            ..Default::default()
        };
        let err = ingest_with_stats_from_source(
            source,
            None,
            output.to_str().unwrap(),
            Dest::Local,
            options,
            None,
            None,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("local Parquet source changed"));
        assert!(!output.join("index_metadata.json").exists());
        Ok(())
    }
}

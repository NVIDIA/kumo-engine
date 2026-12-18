// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::source::{encode_group, encoding_keys, Payloads};
use super::*;
use rayon::prelude::*;
use std::sync::mpsc::sync_channel;

const CHUNK_ROWS: usize = 131_072;
const DELIVERY_BATCH: usize = 8;

// Each span covers consecutive nodes in a shard that all read the same chunk.
struct Span {
    chunk: usize,
    end: usize,
}

struct Writer {
    shard: Option<Shard>,
    origins: Option<Mmap>,
    path: PathBuf,
    spans: Vec<Span>,
    next: usize,
    consumed: usize,
    finished: Vec<usize>,
}

impl Writer {
    fn advance(&mut self, ready: &[Option<Payloads>], layouts: &[RelationLayout]) -> Result<()> {
        let Some(shard) = &mut self.shard else {
            return Ok(());
        };
        let bytes = self.origins.as_deref().unwrap_or_default();
        while let Some(span) = self.spans.get(self.next) {
            let Some(chunk) = &ready[span.chunk] else {
                break;
            };
            for &word in bytes[self.consumed * 4..span.end * 4].as_chunks::<4>().0 {
                let row = (u32::from_le_bytes(word) - chunk.start) as usize;
                shard.append_payload(
                    layouts,
                    &chunk.data[chunk.ends[row] as usize..chunk.ends[row + 1] as usize],
                )?;
            }
            self.finished.push(span.chunk);
            self.consumed = span.end;
            self.next += 1;
        }
        if self.next == self.spans.len() {
            self.shard.take().unwrap().finish(layouts)?;
            drop(self.origins.take());
            if self.path.exists() {
                fs::remove_file(&self.path)?;
            }
        }
        Ok(())
    }
}

pub(super) fn attach_table(
    ctx: &IngestContext,
    root: &Path,
    table: &TableSpec,
    encoder: &RowPackEncoder,
    dir: &Path,
    layouts: &[RelationLayout],
    mut cutoff: Option<&mut cutoff_col_stats::CutoffTable>,
) -> Result<Option<col_stats::FileColStats>> {
    let plan = ctx
        .replay_plans
        .get(&table.name)
        .context("missing deferred source plan")?;
    plan.check_local_files()?;
    let groups = &plan.groups;
    let transfer = restricted_input_transfer_for_table(table)?;
    let collecting_stats = ctx.col_stats || cutoff.is_some();
    let keyspecs = encoding_keys(ctx, table, encoder, collecting_stats)?;
    let started = std::time::Instant::now();
    let mut starts = Vec::new();
    let mut owners = Vec::new();
    for (group_id, g) in groups.iter().enumerate() {
        for offset in (0..g.rows).step_by(CHUNK_ROWS) {
            starts.push(g.start + offset as u32);
            owners.push(group_id);
        }
    }
    let total = groups
        .last()
        .map_or(0, |g| u64::from(g.start) + g.rows as u64);
    let pages: Vec<_> = (0..total)
        .step_by(4096)
        .map(|row| starts.partition_point(|&s| u64::from(s) <= row) - 1)
        .collect();
    let mut writers = (0..ctx.num_shards)
        .into_par_iter()
        .map(|id| -> Result<_> {
            let shard = Shard::open(dir.join(format!("shard-{id:05}")), layouts.len())?;
            let path = origin_path(root, &table.name, id);
            let origins = if shard.expected > 0 {
                let file = fs::File::open(&path)?;
                ensure!(
                    file.metadata()?.len() == shard.expected * 4,
                    "origin count mismatch"
                );
                // SAFETY: this unpublished file is immutable until its own writer is finished.
                Some(unsafe { Mmap::map(&file)? })
            } else {
                None
            };
            let mut spans: Vec<Span> = Vec::new();
            for (pos, &word) in origins
                .as_deref()
                .unwrap_or_default()
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                let row = u32::from_le_bytes(word);
                ensure!(u64::from(row) < total, "origin outside table");
                let mut idx = pages[row as usize / 4096];
                while idx + 1 < starts.len() && starts[idx + 1] <= row {
                    idx += 1;
                }
                if let Some(last) = spans.last_mut() {
                    if last.chunk == idx {
                        last.end = pos + 1;
                        continue;
                    }
                }
                spans.push(Span {
                    chunk: idx,
                    end: pos + 1,
                });
            }
            Ok(Writer {
                shard: Some(shard),
                path,
                origins,
                spans,
                next: 0,
                consumed: 0,
                finished: Vec::new(),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    // Count actual uses, including across shards. Replay source groups needed early
    // in shard order first, keeping one sequential Parquet reader per group.
    let mut uses = vec![0usize; starts.len()];
    let mut priority = vec![u64::MAX; groups.len()];
    for writer in &writers {
        let nodes = writer.shard.as_ref().unwrap().expected.max(1);
        let mut position = 0;
        for span in &writer.spans {
            uses[span.chunk] += 1;
            let group = owners[span.chunk];
            priority[group] = priority[group].min(((position as u64) << 32) / nodes);
            position = span.end;
        }
    }
    let mut ready: Vec<Option<Payloads>> = (0..starts.len()).map(|_| None).collect();
    let parallelism = rayon::current_num_threads();
    let producer_threads = parallelism
        .div_ceil(3)
        .clamp(1, 16)
        .min(groups.len().max(1));
    let producer_threads = if collecting_stats {
        producer_threads.min(ctx.encoder_workers())
    } else {
        producer_threads
    };
    let categories = ctx.table_category_counts(table);
    let mut observers: Vec<_> = (0..producer_threads)
        .map(|_| {
            let full = ctx
                .col_stats
                .then(|| col_stats::FileColStats::for_worker(&table.columns, categories.as_ref()));
            Ok((
                full,
                cutoff.as_ref().map(|table| table.sinks()).transpose()?,
            ))
        })
        .collect::<Result<_>>()?;
    let producers = rayon::ThreadPoolBuilder::new()
        .num_threads(producer_threads)
        .build()?;
    let (tx, rx) = sync_channel::<Payloads>(producer_threads);
    let mut peak = 0usize;
    let mut retained = 0usize;
    let plan_s = started.elapsed().as_secs_f64();
    let merged = std::thread::scope(|scope| {
        let producer = scope.spawn(move || {
            producers.install(|| -> Result<_> {
                let loaders = ctx.source_loader_threads.unwrap_or(producer_threads).max(1);
                plan.replay(transfer.as_ref(), loaders, |range, first, residents| {
                    let mut order: Vec<_> = range.collect();
                    if !collecting_stats || producer_threads > 1 {
                        order.sort_by_key(|&i| (priority[i], i));
                    }
                    for window in order.chunks(producer_threads) {
                        window
                            .par_iter()
                            .zip(observers.par_iter_mut())
                            .try_for_each(|(&idx, (full, sinks))| {
                                let publish = |chunk| {
                                    tx.send(chunk)
                                        .map_err(|_| anyhow!("attachment consumer stopped"))
                                };
                                macro_rules! encode {
                                    ($observer:expr) => {
                                        encode_group(
                                            &groups[idx],
                                            &residents[groups[idx].file - first],
                                            table,
                                            ctx.source.timestamp_unit,
                                            encoder,
                                            &keyspecs,
                                            CHUNK_ROWS,
                                            $observer,
                                            publish,
                                        )
                                    };
                                }
                                if let Some(stats) = full {
                                    encode!(stats)
                                } else if let Some(stats) = sinks {
                                    encode!(stats)
                                } else {
                                    encode!(&mut diskgraph_rowpack::NoOpObserver)
                                }
                            })?;
                    }
                    Ok(())
                })?;
                let mut merged = None;
                for (full, sinks) in observers {
                    if let Some(mut stats) = full {
                        stats.flush_categories();
                        stats.merge_into(&mut merged);
                    }
                    if let (Some(table), Some(sinks)) = (cutoff.as_deref_mut(), sinks) {
                        table.add(sinks);
                    }
                }
                Ok(merged)
            })
        });
        // The queue bounds producer lead. Always accept more completed chunks even
        // when every writer is waiting for a missing chunk: a hard cache cap here can deadlock.
        let consume = (|| -> Result<()> {
            loop {
                let mut received = 0;
                for chunk in rx.iter().take(DELIVERY_BATCH) {
                    let id = starts
                        .binary_search(&chunk.start)
                        .map_err(|_| anyhow!("unexpected chunk start"))?;
                    ensure!(
                        chunk.ends.len() - 1
                            == (starts.get(id + 1).map_or(total, |&x| u64::from(x))
                                - u64::from(chunk.start)) as usize,
                        "replayed chunk length mismatch"
                    );
                    if uses[id] > 0 {
                        ensure!(ready[id].is_none(), "duplicate replay chunk");
                        retained += chunk.data.capacity() + chunk.ends.capacity() * 4;
                        ready[id] = Some(chunk);
                    }
                    received += 1;
                }
                peak = peak.max(retained);
                writers
                    .par_iter_mut()
                    .try_for_each(|w| w.advance(&ready, layouts))?;
                for w in &mut writers {
                    for id in w.finished.drain(..) {
                        uses[id] -= 1;
                        if uses[id] == 0 {
                            let chunk = ready[id].take().context("missing completed chunk")?;
                            retained -= chunk.data.capacity() + chunk.ends.capacity() * 4;
                        }
                    }
                }
                if received < DELIVERY_BATCH {
                    break;
                }
            }
            Ok(())
        })();
        // Release a producer blocked on send on any consumer error before joining.
        drop(rx);
        let produced = producer.join().map_err(|_| anyhow!("encoder panicked"))?;
        consume?;
        produced
    })?;
    ensure!(
        writers.iter().all(|w| w.shard.is_none()) && retained == 0,
        "incomplete attachment"
    );
    eprintln!(
        "coordinated table={} plan_s={:.3} total_s={:.3} peak_ready_bytes={}",
        table.name,
        plan_s,
        started.elapsed().as_secs_f64(),
        peak
    );
    plan.check_local_files()?;
    Ok(merged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskgraph_index::reader::ShardReader;

    #[test]
    fn writer_pauses_at_missing_chunk_and_revisits_an_earlier_chunk() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let mut offsets = OffsetChunkWriter::try_new(&dir.join("offsets.bin"), 2, 2)?;
        for boundary in [0, 2, 4, 6] {
            offsets.push(boundary)?;
        }
        offsets.finish(3, 0)?;
        fs::write(dir.join("edges.bin"), [0; 6])?;
        fs::write(
            dir.join("build_stats.json"),
            br#"{"build_stats":{"truncated_nodes":0},"node_edge_stats":{}}"#,
        )?;
        let path = dir.join("origins");
        let bytes: Vec<_> = [1u32, 2, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        fs::write(&path, bytes)?;
        // SAFETY: the fixture writes the file once and the writer unlinks it after unmapping.
        let origins = unsafe { Mmap::map(&fs::File::open(&path)?)? };
        let mut writer = Writer {
            shard: Some(Shard::open(dir.to_owned(), 0)?),
            path,
            origins: Some(origins),
            spans: vec![
                Span { chunk: 0, end: 1 },
                Span { chunk: 1, end: 2 },
                Span { chunk: 0, end: 3 },
            ],
            next: 0,
            consumed: 0,
            finished: vec![],
        };
        let mut ready = [
            Some(Payloads {
                start: 0,
                data: b"ab".to_vec(),
                ends: vec![0, 1, 2],
            }),
            None,
        ];
        writer.advance(&ready, &[])?;
        assert_eq!(writer.finished, [0]);
        assert_eq!(writer.consumed, 1);
        writer.advance(&ready, &[])?;
        assert_eq!(writer.consumed, 1);
        ready[1] = Some(Payloads {
            start: 2,
            data: b"c".to_vec(),
            ends: vec![0, 1],
        });
        writer.advance(&ready, &[])?;
        assert_eq!(writer.finished, [0, 1, 0]);
        assert!(writer.shard.is_none());
        let reader = ShardReader::open(dir, Arc::new(vec![]), true)?;
        for (id, expected) in [b"b", b"c", b"a"].into_iter().enumerate() {
            assert_eq!(
                reader.edges_for_node(id as u64)?.node_data()?,
                Some(expected.as_slice())
            );
        }
        Ok(())
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::PathBuf;

type Anchor = (usize, u64);

/// Merge one bounded pool from each ordered stage by original Parquet position.
/// Shuffled passes concatenate the existing per-stage seed permutations.
struct StageStream {
    pools: Vec<VecDeque<(u64, u64)>>,
    heads: BinaryHeap<Reverse<(u64, usize, u64)>>,
    shuffle: bool,
    refill: Option<usize>,
    started: bool,
}

impl StageStream {
    fn read_head(
        &mut self,
        index: usize,
        stage: &mut RuntimeBatchIterator,
    ) -> PyResult<Option<(u64, u64)>> {
        let pool = &mut self.pools[index];
        if pool.is_empty() {
            let Some(batch) = stage.inner.next_batch().map_err(map_runtime_err)? else {
                return Ok(None);
            };
            let planner = stage
                .planning
                .as_mut()
                .ok_or_else(|| length_error("missing stage planner"))?;
            planner.measure(
                &batch,
                stage
                    .history
                    .as_ref()
                    .ok_or_else(|| length_error("missing history"))?,
            )?;
            if self.shuffle {
                pool.extend(batch.task.tt_stage_node_ids.into_iter().map(|id| (0, id)));
            } else {
                let bank = batch
                    .raw_features
                    .get(stage.inner.stage_table_key())
                    .ok_or_else(|| length_error("missing anchor stage features"))?;
                let mut ids = batch.task.tt_stage_node_ids.iter();
                for rows in &bank.batches {
                    let positions = rows
                        .column_by_name("anchor_position")
                        .and_then(|a| a.as_any().downcast_ref::<Int64Array>())
                        .ok_or_else(|| length_error("missing int64 anchor_position"))?;
                    for pos in positions {
                        let pos = pos
                            .and_then(|p| u64::try_from(p).ok())
                            .ok_or_else(|| length_error("invalid anchor_position"))?;
                        let id = ids
                            .next()
                            .ok_or_else(|| length_error("extra anchor positions"))?;
                        pool.push_back((pos, *id));
                    }
                }
                if ids.next().is_some() {
                    return Err(length_error("missing anchor positions"));
                }
            }
        }
        Ok(pool.pop_front())
    }

    fn next(&mut self, stages: &mut [&mut RuntimeBatchIterator]) -> PyResult<Option<Anchor>> {
        if self.shuffle {
            let mut index = self.refill.unwrap_or(0);
            while index < stages.len() {
                if let Some((_, id)) = self.read_head(index, stages[index])? {
                    self.refill = Some(index);
                    return Ok(Some((index, id)));
                }
                index += 1;
            }
            self.refill = Some(index);
            return Ok(None);
        }
        if !self.started {
            for (index, stage) in stages.iter_mut().enumerate() {
                if let Some((pos, id)) = self.read_head(index, stage)? {
                    self.heads.push(Reverse((pos, index, id)));
                }
            }
            self.started = true;
        } else if let Some(index) = self.refill.take() {
            if let Some((pos, id)) = self.read_head(index, stages[index])? {
                self.heads.push(Reverse((pos, index, id)));
            }
        }
        Ok(self.heads.pop().map(|Reverse((_, index, id))| {
            self.refill = Some(index);
            (index, id)
        }))
    }
}

struct CrossStagePlan {
    stream: StageStream,
    order: Option<diskgraph_runtime::MappedAnchorOrder>,
    bucket_ready: bool,
    ordered_cursor: usize,
    current: Vec<Anchor>,
    costs: BatchCosts,
    finished: bool,
}

fn measured(stage: &RuntimeBatchIterator, id: u64) -> PyResult<[usize; 3]> {
    stage
        .planning
        .as_ref()
        .ok_or_else(|| length_error("missing stage planner"))?
        .cache
        .lock()
        .map_err(|_| length_error("length cache poisoned"))?
        .get(id as usize)
        .ok_or_else(|| length_error("anchor has no planned length"))
}

impl CrossStagePlan {
    fn next_anchor(
        &mut self,
        stages: &mut [&mut RuntimeBatchIterator],
    ) -> PyResult<Option<Anchor>> {
        let Some(order) = self.order.as_mut() else {
            return self.stream.next(stages);
        };
        if !self.bucket_ready {
            let mut ordinal = 0;
            while let Some((stage, id)) = self.stream.next(stages)? {
                let length = measured(stages[stage], id)?[1];
                order
                    .push(length as u64, ordinal, stage, id)
                    .map_err(map_runtime_err)?;
                ordinal += 1;
            }
            order.finish();
            self.bucket_ready = true;
        }
        let next = order.get(self.ordered_cursor);
        if next.is_some() {
            self.ordered_cursor += 1;
        }
        Ok(next)
    }

    fn next(&mut self, stages: &mut [&mut RuntimeBatchIterator]) -> PyResult<Option<Vec<Anchor>>> {
        if self.finished {
            return Ok(None);
        }
        while let Some(anchor) = self.next_anchor(stages)? {
            let lengths = measured(stages[anchor.0], anchor.1)?;
            let contract = &stages[0].planning.as_ref().unwrap().contract;
            if self.costs.add(contract, lengths)? {
                return Ok(Some(std::mem::replace(&mut self.current, vec![anchor])));
            }
            self.current.push(anchor);
        }
        self.finished = true;
        self.order = None;
        let contract = &stages[0].planning.as_ref().unwrap().contract;
        if self.current.is_empty()
            || (contract.drop_last && self.current.len() < contract.max_samples)
        {
            return Ok(None);
        }
        Ok(Some(std::mem::take(&mut self.current)))
    }
}

/// One native pass over fresh per-stage history iterators with a common contract.
#[pyclass]
pub(super) struct CrossStageBatchIterator {
    iterators: Vec<Py<RuntimeBatchIterator>>,
    plan: CrossStagePlan,
}

#[pymethods]
impl CrossStageBatchIterator {
    #[new]
    #[pyo3(signature = (iterators, shuffle, order_path=None))]
    fn new(
        py: Python<'_>,
        iterators: Vec<Py<RuntimeBatchIterator>>,
        shuffle: bool,
        order_path: Option<PathBuf>,
    ) -> PyResult<Self> {
        let stages = iterators
            .iter()
            .map(|i| i.try_borrow(py))
            .collect::<Result<Vec<_>, _>>()?;
        let first = stages
            .first()
            .ok_or_else(|| length_error("missing anchor stages"))?;
        let planning = first
            .planning
            .as_ref()
            .ok_or_else(|| length_error("missing stage planner"))?;
        let mut count = 0usize;
        for stage in &stages {
            let planner = stage
                .planning
                .as_ref()
                .ok_or_else(|| length_error("missing stage planner"))?;
            if !first.inner.can_combine_anchor_stage(&stage.inner)
                || planning.contract != planner.contract
                || planner.consumed != 0
                || stage.history.is_none()
            {
                return Err(length_error("cross-stage batching requires fresh iterators with the same anchor index and length contract"));
            }
            count = count
                .checked_add(stage.inner.num_samples())
                .ok_or_else(|| length_error("anchor count overflow"))?;
        }
        let order = if planning.contract.bucket {
            let path = order_path.ok_or_else(|| {
                length_error("bucketed anchor ordering requires a scratch directory")
            })?;
            Some(diskgraph_runtime::MappedAnchorOrder::new(&path, count).map_err(map_runtime_err)?)
        } else {
            None
        };
        let pools = vec![VecDeque::new(); stages.len()];
        drop(stages);
        Ok(Self {
            iterators,
            plan: CrossStagePlan {
                stream: StageStream {
                    pools,
                    heads: BinaryHeap::new(),
                    shuffle,
                    refill: None,
                    started: false,
                },
                order,
                bucket_ready: false,
                ordered_cursor: 0,
                current: Vec::new(),
                costs: BatchCosts::default(),
                finished: false,
            },
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let next = self.next_batch(py);
        if next.is_err() {
            self.close();
        }
        next
    }

    fn length_planning_stats(&self, py: Python<'_>) -> PyResult<(usize, usize)> {
        let mut stats = (0, 0);
        for stage in &self.iterators {
            let (computed, hits) = stage.try_borrow(py)?.length_planning_stats();
            stats.0 += computed;
            stats.1 += hits;
        }
        Ok(stats)
    }

    fn close(&mut self) {
        self.plan.finished = true;
        self.plan.order = None;
        self.plan.stream.pools.clear();
        self.plan.stream.heads.clear();
        self.plan.current.clear();
        self.iterators.clear();
    }
}

impl CrossStageBatchIterator {
    fn next_batch(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let mut guards = self
            .iterators
            .iter()
            .map(|i| i.try_borrow_mut(py))
            .collect::<Result<Vec<_>, _>>()?;
        let mut stages: Vec<_> = guards.iter_mut().map(|guard| &mut **guard).collect();
        let plan = &mut self.plan;
        let Some((mut batch, key)) = py.detach(|| {
            let Some(anchors) = plan.next(&mut stages)? else {
                return Ok::<_, PyErr>(None);
            };
            let names = stages
                .iter()
                .map(|s| s.inner.stage_table_key())
                .collect::<Vec<_>>();
            let key = names[anchors[0].0].to_owned();
            let batch = stages[0]
                .inner
                .sample_cross_stage_anchors(&names, &anchors)
                .map_err(map_runtime_err)?;
            Ok(Some((batch, key)))
        })?
        else {
            return Ok(None);
        };
        let rows = batch
            .raw_features
            .remove(&key)
            .ok_or_else(|| length_error("missing anchor rows"))?;
        let output = stages[0].batch_to_python(py, batch)?;
        output.bind(py).set_item(
            "anchor_record_batches",
            py_record_batch_list(py, &rows.batches)?,
        )?;
        Ok(Some(output))
    }
}

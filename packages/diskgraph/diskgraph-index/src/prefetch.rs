// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Best-effort read-ahead for a worker's already selected shard records.
//! Each prepared table and operation has its own policy. Only advisory state
//! is shared between workers. Neither order nor error handling depends on it.

use crate::layout::EdgeListView;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::time::Instant;

const SAMPLE: usize = 4;
const PROBE: u8 = 0;
// A quiet hinted group triggers an ordinary probe. Also probe every 32
// active groups in case other I/O masks a transition to cached records.
const ACTIVE: u8 = 1;
const RECHECK: u8 = ACTIVE + 31;
const QUIET: u8 = RECHECK + 1;

#[derive(Debug, Default)]
pub struct ReadPolicy {
    window: usize,
    adaptive: bool,
    state: AtomicU8,
}

/// Standalone reads and seed rowpacks bypass the iterator policy.
pub static DIRECT: ReadPolicy = ReadPolicy {
    window: 0,
    adaptive: false,
    state: AtomicU8::new(PROBE),
};

impl ReadPolicy {
    /// Snapshot the opt-in once during plan construction, outside worker loops.
    pub fn from_env() -> Self {
        if !cfg!(target_os = "linux") {
            return Self::default();
        }
        let adaptive = match std::env::var("DISKGRAPH_PREFETCH").as_deref() {
            Ok("adaptive") => true,
            Ok("always") => false,
            _ => return Self::default(),
        };
        let window = std::env::var("DISKGRAPH_PREFETCH_WINDOW")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|w| (1..=512).contains(w))
            .unwrap_or(128);
        Self {
            window,
            adaptive,
            ..Self::default()
        }
    }

    /// Lookup only resolves offsets. Consume touches the record and handles
    /// any lookup failure in input order, even when the window was planned ahead.
    pub fn visit<'a, T, L, E>(
        &self,
        items: &[T],
        mut lookup: impl FnMut(&T) -> Result<EdgeListView<'a>, L>,
        mut consume: impl FnMut(&T, Result<EdgeListView<'a>, L>) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut ordinary = |slice: &[T]| {
            for item in slice {
                consume(item, lookup(item))?;
            }
            Ok(())
        };
        if self.window == 0 || (self.adaptive && items.len() < 2 * SAMPLE) {
            return ordinary(items);
        }
        let mut rest = items;
        let mut monitor = None;
        if self.adaptive {
            let state = self.state.load(Relaxed);
            let Some(before) = usage() else {
                return ordinary(items);
            };
            if state == PROBE || state == QUIET || state == RECHECK {
                let start = Instant::now();
                // A cached prefix can hide scattered cold rows. Extend a quiet
                // sample once for large groups, without re-reading any records.
                let mut n = SAMPLE;
                ordinary(&items[..n])?;
                let Some(mut after) = usage() else {
                    return ordinary(&items[n..]);
                };
                if after == before && items.len() >= 64 {
                    ordinary(&items[n..16])?;
                    n = 16;
                    let Some(end) = usage() else {
                        return ordinary(&items[n..]);
                    };
                    after = end;
                }
                rest = &items[n..];
                let next = after.decide(before, start.elapsed().as_micros(), state);
                if next != state {
                    self.update(state, next);
                }
                if next == PROBE {
                    return ordinary(rest);
                }
            } else {
                monitor = Some((state, before));
            }
        }

        let mut views = Vec::with_capacity(self.window.min(rest.len()));
        let mut ranges = Vec::with_capacity(views.capacity());
        for group in rest.chunks(self.window) {
            views.extend(group.iter().map(&mut lookup));
            advise(
                views.iter().filter_map(|v| v.as_ref().ok().map(|v| v.raw)),
                &mut ranges,
            );
            for (item, view) in group.iter().zip(views.drain(..)) {
                consume(item, view)?;
            }
        }
        if let Some((state, before)) = monitor {
            if let Some(after) = usage() {
                // Successful hints suppress faults but still cause block input.
                self.update(state, if after == before { QUIET } else { state + 1 });
            }
        }
        Ok(())
    }

    fn update(&self, prev: u8, next: u8) {
        let _ = self.state.compare_exchange(prev, next, Relaxed, Relaxed);
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
struct Usage {
    faults: libc::c_long,
    input: libc::c_long,
}

impl Usage {
    fn decide(self, before: Self, micros: u128, state: u8) -> u8 {
        if self.faults > before.faults && micros >= 40 {
            ACTIVE
        } else if self == before {
            if state == RECHECK {
                QUIET
            } else {
                PROBE
            }
        } else if state >= ACTIVE {
            ACTIVE
        } else {
            PROBE
        }
    }
}

#[cfg(target_os = "linux")]
fn usage() -> Option<Usage> {
    let mut raw = std::mem::MaybeUninit::uninit();
    // SAFETY: getrusage initializes the supplied rusage on success.
    unsafe {
        if libc::getrusage(libc::RUSAGE_THREAD, raw.as_mut_ptr()) != 0 {
            return None;
        }
        let raw = raw.assume_init();
        Some(Usage {
            faults: raw.ru_majflt,
            input: raw.ru_inblock,
        })
    }
}

#[cfg(not(target_os = "linux"))]
fn usage() -> Option<Usage> {
    None
}

fn merge(ranges: &mut [(usize, usize)], mut issue: impl FnMut(usize, usize)) {
    ranges.sort_unstable();
    let mut i = 0;
    while i < ranges.len() {
        let (start, mut end) = ranges[i];
        i += 1;
        while i < ranges.len() && ranges[i].0 <= end {
            end = end.max(ranges[i].1);
            i += 1;
        }
        issue(start, end - start);
    }
}

#[cfg(target_os = "linux")]
fn advise<'a>(rows: impl Iterator<Item = &'a [u8]>, ranges: &mut Vec<(usize, usize)>) {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: sysconf takes a constant selector and no pointers.
    let page = *PAGE.get_or_init(|| {
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) }
            .try_into()
            .unwrap_or(0)
    });
    if page == 0 {
        return;
    }
    ranges.clear();
    for row in rows.filter(|row| !row.is_empty()) {
        let p = row.as_ptr() as usize;
        let end = (p + row.len() - 1) / page * page;
        ranges.push((p / page * page, end.saturating_add(page)));
    }
    merge(ranges, |start, len| {
        // SAFETY: each range covers only pages touched by live mapped views.
        // Advice is non-mutating. Ordinary accesses also work if it fails.
        unsafe {
            libc::madvise(start as *mut _, len, libc::MADV_WILLNEED);
        }
    });
}

#[cfg(not(target_os = "linux"))]
fn advise<'a>(_: impl Iterator<Item = &'a [u8]>, _: &mut Vec<(usize, usize)>) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_merge_across_a_gap() {
        let mut got = Vec::new();
        merge(&mut [(30, 40), (5, 9), (2, 8), (9, 15), (2, 8)], |p, n| {
            got.push((p, n))
        });
        assert_eq!(got, [(2, 13), (30, 10)]);
        merge(&mut [], |_, _| panic!("empty window"));
    }

    #[test]
    fn decisions_require_io_and_delay() {
        let before = Usage {
            faults: 10,
            input: 20,
        };
        let miss = Usage {
            faults: 12,
            input: 40,
        };
        let hinted = Usage {
            faults: 10,
            input: 40,
        };
        assert_eq!(before.decide(before, 500, PROBE), PROBE);
        assert_eq!(miss.decide(before, 1, PROBE), PROBE);
        assert_eq!(miss.decide(before, 500, PROBE), ACTIVE);
        assert_eq!(hinted.decide(before, 500, RECHECK), ACTIVE);
        assert_eq!(before.decide(before, 1, RECHECK), QUIET);
        assert_eq!(miss.decide(before, 500, QUIET), ACTIVE);
        assert_eq!(before.decide(before, 1, QUIET), PROBE);
    }

    #[test]
    fn stale_worker_cannot_override_a_new_decision() {
        let reads = ReadPolicy::default();
        reads.update(PROBE, ACTIVE);
        reads.update(PROBE, PROBE);
        assert_eq!(reads.state.load(Relaxed), ACTIVE);
    }

    #[test]
    fn every_mode_preserves_record_order_and_first_error() {
        let file = tempfile::tempfile().unwrap();
        file.set_len(16384).unwrap();
        // SAFETY: the private test file is never modified after mapping.
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        let ids = [3, 2, 2, 0, 1, 0, 3, 2, 3, 0, 1, 2, 3, 1, 2, 0];
        for (adaptive, window, state) in [
            (false, 0, PROBE),
            (false, 3, PROBE),
            (true, 4, ACTIVE),
            (true, 4, PROBE),
        ] {
            let reads = ReadPolicy {
                adaptive,
                window,
                state: AtomicU8::new(state),
            };
            let mut seen = vec![];
            let mut lookups = 0;
            let lookup = |&id: &usize| {
                lookups += 1;
                let start = id * 4096;
                Ok::<_, &str>(EdgeListView {
                    raw: &map[start..start + 4],
                    layouts: &[],
                    has_node_data: false,
                    node_data_len_bytes: 2,
                })
            };
            reads
                .visit(&ids, lookup, |id, view| {
                    assert_eq!(view?.raw.as_ptr(), map[id * 4096..].as_ptr());
                    seen.push(*id);
                    Ok::<_, &str>(())
                })
                .unwrap();
            assert_eq!(lookups, ids.len());
            assert_eq!(seen, ids);
            let result = reads.visit(
                &ids,
                |&id| {
                    if id == 0 {
                        return Err("later lookup");
                    }
                    Ok(EdgeListView {
                        raw: &map[..4],
                        layouts: &[],
                        has_node_data: false,
                        node_data_len_bytes: 2,
                    })
                },
                |&id, view| {
                    view?;
                    if id == 2 {
                        return Err("earlier decode");
                    }
                    Ok(())
                },
            );
            assert_eq!(result, Err("earlier decode"));
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::layout::{
    EdgeListView, OffsetFileHeader, RelationLayout, RelationSegment, DELTA_CHUNK, EDGES_FILENAME,
    FEATURES_FILENAME, FEATURE_OFFSETS_FILENAME, LAYOUT_VERSION, OFFSETS_FILENAME,
    SPLIT_LAYOUT_VERSION,
};
use anyhow::{Context, Result};
use diskgraph_core::errors::DiskgraphError;
#[cfg(unix)]
use libc::madvise;
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

struct SplitFeatures {
    offsets: Mmap,
    data: Mmap,
}

#[derive(Clone, Copy)]
enum SplitStream {
    Topology,
    Features,
}

/// Memory-mapped shard reader. Provides zero-copy edge list access by decoding
/// offsets and slicing into the edge data file.
pub struct ShardReader {
    offsets_mmap: Mmap,
    edges: Mmap,
    features: Option<SplitFeatures>,
    header: OffsetFileHeader,
    header_len: usize,
    layouts: Arc<Vec<RelationLayout>>,
    edge_count: u64,
    has_node_data: bool,
}

impl ShardReader {
    pub fn open(
        dir: &Path,
        layouts: Arc<Vec<RelationLayout>>,
        has_node_data: bool,
    ) -> Result<Self> {
        let offsets_path = dir.join(OFFSETS_FILENAME);
        let edges_path = dir.join(EDGES_FILENAME);
        let offsets_file = File::open(&offsets_path)?;
        let edges_file = File::open(&edges_path)?;
        let offsets = unsafe { Mmap::map(&offsets_file)? };
        let edges = unsafe { Mmap::map(&edges_file)? };
        advise_random(&edges);
        let header_len = bincode::serialized_size(&OffsetFileHeader::new(0, 0))
            .map_err(|_| DiskgraphError::InvalidMetadata("invalid offsets header".into()))?
            as usize;
        if offsets.len() < header_len {
            return Err(DiskgraphError::InvalidMetadata("invalid offsets header".into()).into());
        }
        let header: OffsetFileHeader = bincode::deserialize(&offsets[..header_len])
            .map_err(|_| DiskgraphError::InvalidMetadata("invalid offsets header".into()))?;
        let split = match header.version {
            LAYOUT_VERSION => false,
            SPLIT_LAYOUT_VERSION => true,
            version => {
                return Err(DiskgraphError::InvalidMetadata(format!(
                    "unsupported offsets layout version {version}, expected {LAYOUT_VERSION} or {SPLIT_LAYOUT_VERSION}"
                ))
                .into());
            }
        };
        if !matches!(header.delta_bytes, 2..=4) {
            return Err(
                DiskgraphError::InvalidMetadata("offset delta width invalid".into()).into(),
            );
        }
        let features = if split {
            if !has_node_data
                || header.node_data_len_bytes != 0
                || header.delta_chunk as usize != DELTA_CHUNK
                || header.nodes.checked_add(1) != Some(header.total_offsets)
                || header.nodes > offsets.len() as u64
            {
                return Err(
                    DiskgraphError::InvalidMetadata("invalid split offsets header".into()).into(),
                );
            }
            let file = File::open(dir.join(FEATURE_OFFSETS_FILENAME)).with_context(|| {
                format!(
                    "cannot open {FEATURE_OFFSETS_FILENAME} in {}. Rebuild split indexes created with paired offsets",
                    dir.display()
                )
            })?;
            let row_offsets = unsafe { Mmap::map(&file)? };
            if row_offsets.len() != offsets.len() - header_len {
                return Err(
                    DiskgraphError::InvalidMetadata("split offset length mismatch".into()).into(),
                );
            }
            let file = File::open(dir.join(FEATURES_FILENAME))?;
            let data = unsafe { Mmap::map(&file)? };
            advise_random(&data);
            Some(SplitFeatures {
                offsets: row_offsets,
                data,
            })
        } else {
            None
        };
        if features.is_none() && !matches!(header.node_data_len_bytes, 2..=4) {
            return Err(
                DiskgraphError::InvalidMetadata("node data len width invalid".into()).into(),
            );
        }
        let edge_count = header.edge_count;
        tracing::info!(
            dir = %dir.display(),
            edge_count,
            total_offsets = header.total_offsets,
            delta_bytes = header.delta_bytes,
            node_data_len_bytes = header.node_data_len_bytes,
            "Shard reader opened"
        );
        let reader = Self {
            offsets_mmap: offsets,
            features,
            edges,
            header,
            header_len,
            layouts,
            edge_count,
            has_node_data,
        };
        if let Some(features) = &reader.features {
            if reader.split_offset(header.nodes, SplitStream::Topology)? != reader.edges.len()
                || reader.split_offset(header.nodes, SplitStream::Features)? != features.data.len()
            {
                return Err(
                    DiskgraphError::InvalidMetadata("split shard size mismatch".into()).into(),
                );
            }
        }
        Ok(reader)
    }

    pub fn has_separate_features(&self) -> bool {
        self.features.is_some()
    }

    pub fn header(&self) -> &OffsetFileHeader {
        &self.header
    }

    pub fn edge_count(&self) -> u64 {
        self.edge_count
    }

    pub fn offsets_len(&self) -> u64 {
        self.offsets_mmap.len() as u64
            + self.features.as_ref().map_or(0, |f| f.offsets.len() as u64)
    }

    pub fn edges_len(&self) -> u64 {
        self.edges.len() as u64
    }

    /// Total mapped payload, including node data in either layout.
    pub fn data_len(&self) -> u64 {
        self.edges_len() + self.features.as_ref().map_or(0, |f| f.data.len() as u64)
    }

    fn split_offset(&self, idx: u64, stream: SplitStream) -> Result<usize> {
        let (offsets, start) = match stream {
            SplitStream::Topology => (&self.offsets_mmap, self.header_len),
            SplitStream::Features => (&self.features.as_ref().expect("split shard").offsets, 0),
        };
        Ok(decode_offset(offsets, self.header.delta_bytes, start, idx)? as usize)
    }

    fn split_slice<'a>(
        &self,
        node_idx: u64,
        stream: SplitStream,
        data: &'a [u8],
    ) -> Result<&'a [u8]> {
        let start = self.split_offset(node_idx, stream)?;
        let end = self.split_offset(node_idx + 1, stream)?;
        data.get(start..end).ok_or_else(|| {
            DiskgraphError::InvalidMetadata("split offset outside blob".into()).into()
        })
    }

    fn check_node(&self, node_idx: u64) -> Result<()> {
        if node_idx >= self.header.total_offsets.saturating_sub(1) {
            return Err(DiskgraphError::InvalidMetadata("node index out of range".into()).into());
        }
        Ok(())
    }

    /// Borrow the packed row without decoding topology offsets on split shards.
    pub fn features_for_node(&self, node_idx: u64) -> Result<Option<&[u8]>> {
        if let Some(features) = &self.features {
            self.check_node(node_idx)?;
            return self
                .split_slice(node_idx, SplitStream::Features, &features.data)
                .map(Some);
        }
        Ok(self.edges_for_node(node_idx)?.node_data()?)
    }

    /// Traverse relations without decoding feature offsets on split shards.
    pub fn topology_for_node(&self, node_idx: u64) -> Result<Vec<RelationSegment<'_>>> {
        Ok(self.edge_view(node_idx, false)?.relation_segments()?)
    }

    /// Borrow one relation's packed edges without decoding feature offsets or allocating siblings.
    pub fn relation_segment_for_node(
        &self,
        node_idx: u64,
        relation_id: u16,
    ) -> Result<Option<RelationSegment<'_>>> {
        Ok(self.edge_view(node_idx, false)?.relation_segment(relation_id)?)
    }

    /// Look up the complete record for callers that consume both parts.
    pub fn edges_for_node(&self, node_idx: u64) -> Result<EdgeListView<'_>> {
        self.edge_view(node_idx, true)
    }

    fn edge_view(&self, node_idx: u64, include_features: bool) -> Result<EdgeListView<'_>> {
        self.check_node(node_idx)?;
        if let Some(features) = &self.features {
            let raw = self.split_slice(node_idx, SplitStream::Topology, &self.edges)?;
            let split_data = if include_features {
                Some(self.split_slice(node_idx, SplitStream::Features, &features.data)?)
            } else {
                None
            };
            return Ok(EdgeListView {
                raw,
                split_data,
                layouts: &self.layouts,
                has_node_data: include_features,
                node_data_len_bytes: 0,
            });
        }
        let start = decode_offset(
            &self.offsets_mmap,
            self.header.delta_bytes,
            self.header_len,
            node_idx,
        )?;
        let end = decode_offset(
            &self.offsets_mmap,
            self.header.delta_bytes,
            self.header_len,
            node_idx + 1,
        )?;
        let start_byte = start as usize;
        let end_byte = end as usize;
        if end_byte > self.edges.len() || start_byte > end_byte {
            return Err(
                DiskgraphError::InvalidMetadata("offset points outside edge blob".into()).into(),
            );
        }
        let raw = &self.edges[start_byte..end_byte];
        Ok(EdgeListView {
            raw,
            split_data: None,
            layouts: self.layouts.as_slice(),
            has_node_data: self.has_node_data,
            node_data_len_bytes: self.header.node_data_len_bytes,
        })
    }
}

#[cfg(unix)]
fn advise_random(map: &Mmap) {
    let ret = unsafe {
        madvise(
            map.as_ptr() as *mut libc::c_void,
            map.len(),
            libc::MADV_RANDOM,
        )
    };
    if ret != 0 {
        let _ = std::io::Error::last_os_error();
    }
}

#[cfg(windows)]
fn advise_random(_map: &Mmap) {}

pub(crate) fn decode_offset(
    offsets: &[u8],
    delta_bytes: u8,
    header_len: usize,
    idx: u64,
) -> Result<u64> {
    let (mut cursor, within) = locate_chunk(offsets, delta_bytes, header_len, idx)?;
    cursor += 2;
    let base_bytes: [u8; 8] = offsets[cursor..cursor + 8]
        .try_into()
        .map_err(|_| DiskgraphError::InvalidMetadata("offset base slice error".into()))?;
    let base = u64::from_le_bytes(base_bytes);
    if within == 0 {
        return Ok(base);
    }
    cursor += 8;
    let mut acc = base;
    match delta_bytes {
        2 => {
            for _ in 0..within {
                if cursor + 2 > offsets.len() {
                    return Err(DiskgraphError::InvalidMetadata(
                        "offset delta out of bounds".into(),
                    )
                    .into());
                }
                let delta = u16::from_le_bytes([offsets[cursor], offsets[cursor + 1]]);
                acc = acc.checked_add(delta as u64).ok_or_else(|| {
                    DiskgraphError::InvalidMetadata("offset delta overflow".into())
                })?;
                cursor += 2;
            }
        }
        3 => {
            let mut remaining = within;
            while remaining >= 4 {
                if cursor + 12 > offsets.len() {
                    return Err(DiskgraphError::InvalidMetadata(
                        "offset delta out of bounds".into(),
                    )
                    .into());
                }
                for _ in 0..4 {
                    let delta = offsets[cursor] as u64
                        | ((offsets[cursor + 1] as u64) << 8)
                        | ((offsets[cursor + 2] as u64) << 16);
                    acc = acc.checked_add(delta).ok_or_else(|| {
                        DiskgraphError::InvalidMetadata("offset delta overflow".into())
                    })?;
                    cursor += 3;
                }
                remaining -= 4;
            }
            for _ in 0..remaining {
                if cursor + 3 > offsets.len() {
                    return Err(DiskgraphError::InvalidMetadata(
                        "offset delta out of bounds".into(),
                    )
                    .into());
                }
                let delta = offsets[cursor] as u64
                    | ((offsets[cursor + 1] as u64) << 8)
                    | ((offsets[cursor + 2] as u64) << 16);
                acc = acc.checked_add(delta).ok_or_else(|| {
                    DiskgraphError::InvalidMetadata("offset delta overflow".into())
                })?;
                cursor += 3;
            }
        }
        4 => {
            for _ in 0..within {
                if cursor + 4 > offsets.len() {
                    return Err(DiskgraphError::InvalidMetadata(
                        "offset delta out of bounds".into(),
                    )
                    .into());
                }
                let delta = u32::from_le_bytes([
                    offsets[cursor],
                    offsets[cursor + 1],
                    offsets[cursor + 2],
                    offsets[cursor + 3],
                ]);
                acc = acc.checked_add(delta as u64).ok_or_else(|| {
                    DiskgraphError::InvalidMetadata("offset delta overflow".into())
                })?;
                cursor += 4;
            }
        }
        _ => {
            return Err(
                DiskgraphError::InvalidMetadata("offset delta width invalid".into()).into(),
            );
        }
    }
    Ok(acc)
}

fn chunk_bytes(count: usize, width: u8) -> usize {
    10 + (count - 1) * width as usize
}

/// Chunks are fixed-size (`DELTA_CHUNK` offsets, last one partial), so a
/// chunk's byte position follows from its index without a directory.
fn locate_chunk(
    offsets: &[u8],
    delta_bytes: u8,
    header_len: usize,
    idx: u64,
) -> Result<(usize, u64)> {
    let chunk = DELTA_CHUNK as u64;
    let chunk_idx = idx / chunk;
    let stride = chunk_bytes(DELTA_CHUNK, delta_bytes) as u64;
    let cursor = header_len as u64 + chunk_idx * stride;
    if cursor + 10 > offsets.len() as u64 {
        return Err(DiskgraphError::InvalidMetadata("offset chunk missing".into()).into());
    }
    let cursor = cursor as usize;
    let count = u16::from_le_bytes([offsets[cursor], offsets[cursor + 1]]) as u64;
    let within = idx % chunk;
    if within >= count {
        return Err(DiskgraphError::InvalidMetadata("offset chunk range mismatch".into()).into());
    }
    Ok((cursor, within))
}

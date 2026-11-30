// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use crate::{Result, RuntimeError};
use memmap2::MmapMut;

// Big-endian fields make bytewise comparison equivalent to sorting by length
// then input ordinal. Stage and row identify the anchor after reordering.
const RECORD_BYTES: usize = 4 * size_of::<u64>();

/// File-backed ordering of a selected pass, released when its iterator closes.
pub struct MappedAnchorOrder {
    mapping: MmapMut,
    capacity: usize,
    len: usize,
}

impl MappedAnchorOrder {
    pub fn new(directory: &Path, capacity: usize) -> Result<Self> {
        let bytes = capacity
            .checked_mul(RECORD_BYTES)
            .ok_or_else(|| RuntimeError::config("anchor order size overflow"))?;
        let io_error = |err: std::io::Error| RuntimeError::system(err.to_string());
        let file = tempfile::tempfile_in(directory).map_err(io_error)?;
        file.set_len(bytes.max(1) as u64).map_err(io_error)?;
        // The anonymous file has no other writer and is never resized.
        let mapping = unsafe { MmapMut::map_mut(&file) }.map_err(io_error)?;
        Ok(Self {
            mapping,
            capacity,
            len: 0,
        })
    }

    pub fn push(&mut self, key: u64, ordinal: u64, stage: usize, id: u64) -> Result<()> {
        if self.len == self.capacity {
            return Err(RuntimeError::data(
                "anchor order exceeded the selected row count",
            ));
        }
        let record = &mut self.mapping.as_chunks_mut::<RECORD_BYTES>().0[self.len];
        for (field, value) in
            record
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip([key, ordinal, stage as u64, id])
        {
            field.copy_from_slice(&value.to_be_bytes());
        }
        self.len += 1;
        Ok(())
    }

    pub fn finish(&mut self) {
        self.mapping.as_chunks_mut::<RECORD_BYTES>().0[..self.len].sort_unstable();
    }

    pub fn get(&self, index: usize) -> Option<(usize, u64)> {
        let record = self.mapping.as_chunks::<RECORD_BYTES>().0[..self.len].get(index)?;
        let stage = u64::from_be_bytes(record[16..24].try_into().unwrap());
        let id = u64::from_be_bytes(record[24..32].try_into().unwrap());
        Some((stage as usize, id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_by_length_then_original_ordinal_across_stages() {
        let dir = tempfile::tempdir().unwrap();
        let mut order = MappedAnchorOrder::new(dir.path(), 4).unwrap();
        order.push(256, 0, 0, 1000).unwrap();
        order.push(3, 2, 0, 1050).unwrap();
        order.push(3, 1, 1, 300).unwrap();
        order.finish();
        assert_eq!(order.get(0), Some((1, 300)));
        assert_eq!(order.get(1), Some((0, 1050)));
        assert_eq!(order.get(2), Some((0, 1000)));
        assert_eq!(order.get(3), None);
    }
}

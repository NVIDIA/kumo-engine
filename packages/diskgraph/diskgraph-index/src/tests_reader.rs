// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::builder::delta_encode_offsets_into;
use crate::layout::{
    OffsetFileHeader, RelationLayout, DELTA_CHUNK, EDGES_FILENAME, FEATURES_FILENAME,
    FEATURE_OFFSETS_FILENAME, OFFSETS_FILENAME, SPLIT_LAYOUT_VERSION,
};
use crate::reader::{decode_offset, ShardReader};
use std::sync::Arc;

struct LegacyChunk {
    base_idx: u64,
    count: u16,
    data_offset: usize,
}

fn legacy_chunks(
    offsets: &[u8],
    total_offsets: u64,
    delta_bytes: u8,
    header_len: usize,
) -> Vec<LegacyChunk> {
    let mut chunks = Vec::new();
    let mut cursor = header_len;
    let mut base_idx = 0u64;
    while cursor < offsets.len() && base_idx < total_offsets {
        if cursor + 10 > offsets.len() {
            break;
        }
        let count = u16::from_le_bytes([offsets[cursor], offsets[cursor + 1]]);
        chunks.push(LegacyChunk {
            base_idx,
            count,
            data_offset: cursor,
        });
        cursor += 10 + (count.saturating_sub(1) as usize) * delta_bytes as usize;
        base_idx += count as u64;
    }
    chunks
}

fn legacy_decode(offsets: &[u8], chunks: &[LegacyChunk], idx: u64, delta_bytes: u8) -> Option<u64> {
    let chunk = chunks.get((idx / DELTA_CHUNK as u64) as usize)?;
    if idx < chunk.base_idx || idx >= chunk.base_idx + chunk.count as u64 {
        return None;
    }
    let mut cursor = chunk.data_offset + 2;
    let mut acc = u64::from_le_bytes(offsets[cursor..cursor + 8].try_into().unwrap());
    cursor += 8;
    for _ in 0..idx - chunk.base_idx {
        let width = delta_bytes as usize;
        if cursor + width > offsets.len() {
            return None;
        }
        let mut buf = [0u8; 8];
        buf[..width].copy_from_slice(&offsets[cursor..cursor + width]);
        acc += u64::from_le_bytes(buf);
        cursor += width;
    }
    Some(acc)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn random_offsets(rng: &mut Rng, total: usize, delta_bytes: u8) -> Vec<u64> {
    let max_delta = (1u64 << (8 * delta_bytes as u32)) - 1;
    let mut offsets = Vec::with_capacity(total);
    let mut cur = rng.next() % 1000;
    for i in 0..total {
        if i > 0 {
            cur += match rng.next() % 4 {
                0 => 0,
                1 => max_delta,
                _ => rng.next() % (max_delta + 1),
            };
        }
        offsets.push(cur);
    }
    offsets
}

fn offsets_file(offsets: &[u64], delta_bytes: u8) -> (Vec<u8>, OffsetFileHeader, usize) {
    let mut header =
        OffsetFileHeader::new(offsets.len().saturating_sub(1) as u64, offsets.len() as u64);
    header.delta_bytes = delta_bytes;
    let mut buf = bincode::serialize(&header).unwrap();
    let header_len = buf.len();
    delta_encode_offsets_into(offsets, &mut buf, delta_bytes).unwrap();
    (buf, header, header_len)
}

const SIZES: [usize; 11] = [1, 2, 63, 64, 65, 127, 128, 129, 191, 4096, 5000];

#[test]
fn computed_chunk_positions_match_legacy_directory() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for delta_bytes in 2..=4u8 {
        for &size in SIZES
            .iter()
            .chain([1 + (rng.next() % 20_000) as usize].iter())
        {
            let offsets = random_offsets(&mut rng, size, delta_bytes);
            let (buf, header, header_len) = offsets_file(&offsets, delta_bytes);
            let legacy = legacy_chunks(&buf, header.total_offsets, delta_bytes, header_len);
            for idx in 0..size as u64 {
                let new = decode_offset(&buf, delta_bytes, header_len, idx).unwrap();
                assert_eq!(Some(new), legacy_decode(&buf, &legacy, idx, delta_bytes));
                assert_eq!(new, offsets[idx as usize]);
            }
            assert!(decode_offset(&buf, delta_bytes, header_len, size as u64).is_err());
        }
    }
}

#[test]
fn truncated_offsets_fail_on_the_same_indices_as_legacy() {
    let mut rng = Rng(42);
    for delta_bytes in 2..=4u8 {
        let offsets = random_offsets(&mut rng, 300, delta_bytes);
        let (full, header, header_len) = offsets_file(&offsets, delta_bytes);
        for cut in [
            header_len,
            header_len + 9,
            header_len + 10,
            full.len() / 2,
            full.len() - 1,
        ] {
            let buf = &full[..cut];
            let legacy = legacy_chunks(buf, header.total_offsets, delta_bytes, header_len);
            for idx in 0..offsets.len() as u64 {
                let new = decode_offset(buf, delta_bytes, header_len, idx).ok();
                assert_eq!(
                    new,
                    legacy_decode(buf, &legacy, idx, delta_bytes),
                    "cut={cut} idx={idx}"
                );
            }
        }
    }
}

#[test]
fn unknown_layout_cannot_fall_back_to_fused() {
    let dir = tempfile::tempdir().unwrap();
    let (mut bytes, mut header, header_len) = offsets_file(&[0, 3], 2);
    header.version = 99;
    bincode::serialize_into(&mut bytes[..header_len], &header).unwrap();
    std::fs::write(dir.path().join(OFFSETS_FILENAME), bytes).unwrap();
    std::fs::write(dir.path().join(EDGES_FILENAME), [1, 0, 42]).unwrap();
    let err = ShardReader::open(dir.path(), Arc::new(Vec::new()), true)
        .err()
        .expect("unknown layout must be rejected before reading rows");
    assert!(err
        .to_string()
        .contains("unsupported offsets layout version 99"));
}

#[test]
fn split_reader_rejects_one_byte_deltas() {
    let dir = tempfile::tempdir().unwrap();
    let mut header = OffsetFileHeader::new(1, 2);
    header.version = SPLIT_LAYOUT_VERSION;
    header.node_data_len_bytes = 0;
    header.delta_bytes = 1;
    let mut bytes = bincode::serialize(&header).unwrap();
    // Each stream starts at zero and contains a single one-byte record.
    let start = bytes.len();
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.push(1);
    std::fs::write(dir.path().join(FEATURE_OFFSETS_FILENAME), &bytes[start..]).unwrap();
    std::fs::write(dir.path().join(OFFSETS_FILENAME), bytes).unwrap();
    std::fs::write(dir.path().join(EDGES_FILENAME), [0]).unwrap();
    std::fs::write(dir.path().join(FEATURES_FILENAME), [0]).unwrap();
    assert!(ShardReader::open(dir.path(), Arc::new(Vec::new()), true).is_err());
}

#[test]
fn split_reader_handles_partial_and_full_chunks() {
    let layouts = Arc::new(vec![RelationLayout {
        relation_id: 0,
        dst_bits: 8,
        dest_sort_key_bits: None,
        entry_bytes: 1,
        dst_mask: 255,
        dest_sort_key_mask: None,
    }]);
    for width in 2..=4 {
        for n in [0, 1, 63, 64, 65, 127, 128] {
            let dir = tempfile::tempdir().unwrap();
            let mut header = OffsetFileHeader::new(n, n + 1);
            header.version = SPLIT_LAYOUT_VERSION;
            header.node_data_len_bytes = 0;
            header.delta_bytes = width;
            let mut bytes = bincode::serialize(&header).unwrap();
            let mut feature_offsets = Vec::new();
            let positions: Vec<_> = (0..=n).collect();
            for chunk in positions.chunks(DELTA_CHUNK) {
                let edges: Vec<_> = chunk.iter().map(|i| 2 * i).collect();
                delta_encode_offsets_into(&edges, &mut bytes, width).unwrap();
                let rows: Vec<_> = chunk.iter().map(|i| i / 2).collect();
                delta_encode_offsets_into(&rows, &mut feature_offsets, width).unwrap();
            }
            std::fs::write(dir.path().join(OFFSETS_FILENAME), bytes).unwrap();
            std::fs::write(
                dir.path().join(EDGES_FILENAME),
                (0..n as u8).flat_map(|i| [1, i]).collect::<Vec<_>>(),
            )
            .unwrap();
            let features = dir.path().join(FEATURES_FILENAME);
            let open = || ShardReader::open(dir.path(), layouts.clone(), true);
            let path = dir.path().join(FEATURE_OFFSETS_FILENAME);
            std::fs::write(&path, &feature_offsets).unwrap();
            assert!(open().is_err());
            std::fs::write(&features, (0..(n / 2) as u8).collect::<Vec<_>>()).unwrap();
            std::fs::remove_file(&path).unwrap();
            let err = open().err().expect("missing feature offsets");
            assert!(err.to_string().contains(FEATURE_OFFSETS_FILENAME));
            std::fs::write(&path, &feature_offsets[1..]).unwrap();
            assert!(open().is_err());
            std::fs::write(&path, &feature_offsets).unwrap();
            let reader = open().unwrap();
            for i in 0..n {
                let view = reader.edges_for_node(i).unwrap();
                assert_eq!(view.raw, &[1, i as u8]);
                let segments = reader.topology_for_node(i).unwrap();
                assert_eq!(segments[0].data, &[i as u8]);
                assert_eq!(
                    reader.features_for_node(i).unwrap(),
                    view.node_data().unwrap()
                );
                let expected = [(i / 2) as u8];
                assert_eq!(
                    view.node_data().unwrap().unwrap(),
                    &expected[..(i % 2) as usize]
                );
            }
            assert!(reader.edges_for_node(n).is_err());
            assert!(reader.topology_for_node(n).is_err());
            assert!(reader.features_for_node(n).is_err());
            drop(reader);
            std::fs::write(&features, b"wrong size").unwrap();
            assert!(open().is_err());
        }
    }
}

#[test]
fn split_reads_decode_only_the_requested_offsets() {
    // Keep the final chunks intact so open can validate both file lengths.
    for bad_stream in 0..2 {
        let dir = tempfile::tempdir().unwrap();
        let mut header = OffsetFileHeader::new(64, 65);
        header.version = SPLIT_LAYOUT_VERSION;
        header.node_data_len_bytes = 0;
        for (stream, name) in [OFFSETS_FILENAME, FEATURE_OFFSETS_FILENAME]
            .iter()
            .enumerate()
        {
            let mut bytes = if stream == 0 {
                bincode::serialize(&header).unwrap()
            } else {
                Vec::new()
            };
            let start = bytes.len();
            delta_encode_offsets_into(&[0; DELTA_CHUNK], &mut bytes, 2).unwrap();
            if stream == bad_stream {
                bytes[start..start + 2].fill(0); // Invalid offset count.
            }
            delta_encode_offsets_into(&[0], &mut bytes, 2).unwrap();
            std::fs::write(dir.path().join(name), bytes).unwrap();
        }
        std::fs::write(dir.path().join(EDGES_FILENAME), []).unwrap();
        std::fs::write(dir.path().join(FEATURES_FILENAME), []).unwrap();
        let reader = ShardReader::open(dir.path(), Arc::new(Vec::new()), true).unwrap();
        assert!(reader.edges_for_node(0).is_err());
        assert_eq!(reader.topology_for_node(0).is_err(), bad_stream == 0);
        assert_eq!(reader.features_for_node(0).is_err(), bad_stream == 1);
    }
}

#[test]
fn fused_reads_still_parse_the_inline_row() {
    let dir = tempfile::tempdir().unwrap();
    let (buf, _, _) = offsets_file(&[0, 3], 2);
    std::fs::write(dir.path().join(OFFSETS_FILENAME), buf).unwrap();
    std::fs::write(dir.path().join(EDGES_FILENAME), [1, 0, 42]).unwrap();
    let reader = ShardReader::open(dir.path(), Arc::new(Vec::new()), true).unwrap();
    assert!(reader.topology_for_node(0).unwrap().is_empty());
    assert_eq!(reader.features_for_node(0).unwrap().unwrap(), &[42]);
}

#[test]
fn shard_reader_slices_match_offsets() {
    let mut rng = Rng(7);
    for delta_bytes in 2..=4u8 {
        let mut offsets = vec![0u64];
        for _ in 0..2 * DELTA_CHUNK + 17 {
            offsets.push(offsets.last().unwrap() + rng.next() % 300);
        }
        let (buf, _, _) = offsets_file(&offsets, delta_bytes);
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(OFFSETS_FILENAME), &buf).unwrap();
        std::fs::write(
            dir.path().join(EDGES_FILENAME),
            vec![0u8; *offsets.last().unwrap() as usize],
        )
        .unwrap();
        let reader = ShardReader::open(dir.path(), Arc::new(Vec::new()), false).unwrap();
        let base = reader.edges_for_node(0).unwrap().raw.as_ptr() as u64 - offsets[0];
        for node in 0..offsets.len() as u64 - 1 {
            let view = reader.edges_for_node(node).unwrap();
            assert_eq!(view.raw.as_ptr() as u64 - base, offsets[node as usize]);
            assert_eq!(
                view.raw.len() as u64,
                offsets[node as usize + 1] - offsets[node as usize]
            );
        }
        assert!(reader.edges_for_node(offsets.len() as u64 - 1).is_err());
    }
}

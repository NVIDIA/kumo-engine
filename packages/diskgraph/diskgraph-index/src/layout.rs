// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::pkmap::{parse_key_from_str, Key, KeyType};
use anyhow::anyhow;
use diskgraph_core::metadata::PrimaryKeyMap;
use diskgraph_rowpack::{
    ColumnContext, ColumnEncoding, IngestedType, RowPackDecodeScratch, RowPackDecoder, ValueRef,
};
use serde::{Deserialize, Serialize};

/// Logical layout version for on-disk shard artifacts.
/// v4: offset deltas are 16/24/32-bit; node_data_len width stored in header.
/// v3: compact count varints (1–2 bytes, capped at 10k per relation per node).
/// v2: zero-edge nodes write no counts or data; offsets may repeat (delta 0).
pub const LAYOUT_VERSION: u32 = 4;
/// v5 stores each offset stream separately. The header in
/// offsets.bin describes both streams, which share a chunk size and width.
/// RowPack bytes live in features.bin, with no in-record length prefix.
pub const SPLIT_LAYOUT_VERSION: u32 = 5;

/// Filename conventions for artifacts emitted per shard.
pub const OFFSETS_FILENAME: &str = "offsets.bin";
pub const FEATURE_OFFSETS_FILENAME: &str = "feature_offsets.bin";
pub const EDGES_FILENAME: &str = "edges.bin";
pub const FEATURES_FILENAME: &str = "features.bin";

/// Number of offsets to delta-pack in a chunk.
pub const DELTA_CHUNK: usize = 64;

/// Header persisted at the start of the offsets file.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OffsetFileHeader {
    pub version: u32,
    pub nodes: u64,
    pub total_offsets: u64,
    pub delta_chunk: u16,
    /// Offsets refer to byte positions in the edge blob.
    pub edge_blob_word_size: u16,
    /// Number of bytes per delta in each offset stream (2, 3, or 4).
    pub delta_bytes: u8,
    /// Width of node_data_len in edges.bin (2, 3, or 4). Zero for split shards.
    pub node_data_len_bytes: u8,
    /// Total edges encoded across all relations (optional; may be zero if not set).
    pub edge_count: u64,
}

impl OffsetFileHeader {
    pub fn new(nodes: u64, total_offsets: u64) -> Self {
        Self {
            version: LAYOUT_VERSION,
            nodes,
            total_offsets,
            delta_chunk: DELTA_CHUNK as u16,
            edge_blob_word_size: 1,
            delta_bytes: 2,
            node_data_len_bytes: 2,
            edge_count: 0,
        }
    }
}

/// Metadata captured per node while building the shard.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct NodeEdgeStats {
    pub edge_count: u64,
    pub byte_len: u64,
}

/// Relation-specific layout information used to decode packed edges.
#[derive(Debug, Clone)]
pub struct RelationLayout {
    pub relation_id: u16,
    pub dst_bits: u8,
    pub dest_sort_key_bits: Option<u8>,
    pub entry_bytes: usize,
    /// Precomputed masks to avoid per-edge recomputation.
    pub dst_mask: u64,
    pub dest_sort_key_mask: Option<u64>,
}

/// A view over an edge list stored in the edge data file. This is a lightweight
/// pointer into an mmapped region; decoding uses the on-disk layout rather than
/// copying data out.
pub struct EdgeListView<'a> {
    pub raw: &'a [u8],
    pub layouts: &'a [RelationLayout],
    pub has_node_data: bool,
    // Forming the slice needs only the offsets. The payload stays untouched
    // until a caller reads the node's features.
    pub(crate) split_data: Option<&'a [u8]>,
    pub node_data_len_bytes: u8,
}

impl<'a> EdgeListView<'a> {
    /// Returns the relation segments for this node. Each entry contains the
    /// edge count and raw slice for that relation's edges.
    pub fn relation_segments(&self) -> Result<Vec<RelationSegment<'a>>, std::io::Error> {
        Ok(self.parse()?.0)
    }

    /// Borrow one relation's packed edges without allocating descriptors for its siblings.
    pub fn relation_segment(&self, id: u16) -> Result<Option<RelationSegment<'a>>, std::io::Error> {
        let mut selected = None;
        let (edges, _) = self.walk_record(|layout, count, range| {
            if layout.relation_id == id {
                selected = Some((layout.clone(), count, range));
            }
        })?;
        Ok(selected.map(|(layout, count, range)| RelationSegment {
            layout,
            count,
            data: &edges[range],
        }))
    }

    /// Return relation segments and feature bytes with a single record walk.
    pub fn parse(&self) -> Result<(Vec<RelationSegment<'a>>, Option<&'a [u8]>), std::io::Error> {
        let mut segments = Vec::with_capacity(self.layouts.len());
        let (edges, node_data) = self.walk_record(|layout, count, range| {
            segments.push((layout.clone(), count, range));
        })?;
        let segments = segments
            .into_iter()
            .map(|(layout, count, range)| RelationSegment {
                layout,
                count,
                data: &edges[range],
            })
            .collect();
        Ok((segments, node_data))
    }

    pub fn node_data(&self) -> Result<Option<&'a [u8]>, std::io::Error> {
        if let Some(data) = self.split_data {
            return Ok(Some(data));
        }
        Ok(self.walk_record(|_, _, _| {})?.1)
    }

    pub fn pk_matches(
        &self,
        pk: &PrimaryKeyMap,
        decoder: &RowPackDecoder,
        key: &Key,
    ) -> Result<Option<bool>, std::io::Error> {
        let raw = match self.node_data()? {
            Some(raw) => raw,
            None => return Ok(None),
        };
        let ctx = decoder.context();
        let Some(col_idx) = pk_column_index(pk, decoder) else {
            return Ok(None);
        };
        let mut scratch = RowPackDecodeScratch::default();
        let value = match decoder.decode_column_value(raw, col_idx, &mut scratch) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        Ok(pk_value_matches(key, &value, &ctx.columns[col_idx]))
    }

    /// Decode each count once, reporting segment ranges relative to the edge payload.
    /// The caller may collect them; feature-only reads use an allocation-free no-op.
    fn walk_record(
        &self,
        mut segment: impl FnMut(&RelationLayout, u32, std::ops::Range<usize>),
    ) -> Result<(&'a [u8], Option<&'a [u8]>), std::io::Error> {
        use std::io::ErrorKind::{InvalidData, UnexpectedEof};
        let inline = self.has_node_data && self.split_data.is_none();
        if self.raw.is_empty() {
            if inline {
                return Err(InvalidData.into());
            }
            for layout in self.layouts.iter() {
                segment(layout, 0, 0..0);
            }
            return Ok((&[], self.split_data));
        }
        let mut cursor = 0usize;
        let mut edge_bytes = 0usize;
        for layout in self.layouts.iter() {
            let (count, consumed) = decode_varint(&self.raw[cursor..])?;
            cursor += consumed;
            let bytes = count
                .checked_mul(layout.entry_bytes as u32)
                .ok_or(InvalidData)? as usize;
            let end = edge_bytes.checked_add(bytes).ok_or(InvalidData)?;
            segment(layout, count, edge_bytes..end);
            edge_bytes = end;
        }
        let node_data_len = if inline {
            let width = self.node_data_len_bytes as usize;
            if width == 0 || width > 4 {
                return Err(InvalidData.into());
            }
            let end = cursor.checked_add(width).ok_or(InvalidData)?;
            let len = read_len_le(self.raw.get(cursor..end).ok_or(UnexpectedEof)?);
            cursor = end;
            len
        } else {
            0
        };
        let edge_end = cursor.checked_add(edge_bytes).ok_or(InvalidData)?;
        let end = edge_end.checked_add(node_data_len).ok_or(InvalidData)?;
        if end > self.raw.len() {
            return Err(UnexpectedEof.into());
        }
        if end != self.raw.len() {
            return Err(InvalidData.into());
        }
        Ok((
            &self.raw[cursor..edge_end],
            self.split_data
                .or(inline.then_some(&self.raw[edge_end..end])),
        ))
    }
}

/// The rowpack column holding the primary key.
pub(crate) fn pk_column_index(pk: &PrimaryKeyMap, decoder: &RowPackDecoder) -> Option<usize> {
    let columns = &decoder.context().columns;
    pk.pk_column_index
        .filter(|&idx| columns.get(idx).is_some_and(|col| col.name == pk.column))
        .or_else(|| columns.iter().position(|col| col.name == pk.column))
}

/// The pkmap key of a decoded stored PK `value`, built as a key read back
/// through Arrow is (`SamplerEngine.canonical_node_mask`).
pub(crate) fn pk_key_from_value(
    pk: &PrimaryKeyMap,
    key_type: KeyType,
    value: &ValueRef<'_>,
    column: &ColumnContext,
) -> anyhow::Result<Key> {
    let key = match (key_type, value) {
        (_, ValueRef::Null) => return Err(anyhow!("null primary key")),
        (KeyType::Int64, ValueRef::String(text))
            if column.logical_type == IngestedType::Decimal128 =>
        {
            decimal_scale(column)
                .and_then(|scale| decimal128_key_from_text(text, scale))
                .map(Key::Int)
        }
        (KeyType::Int64, ValueRef::Int64(v)) => Some(Key::Int(*v as u64)),
        (KeyType::Int64, ValueRef::Int32(v)) => Some(Key::Int(*v as i64 as u64)),
        (KeyType::Int64, ValueRef::UInt64(v)) => Some(Key::Int(*v)),
        (KeyType::Int64, ValueRef::UInt32(v)) => Some(Key::Int(*v as u64)),
        (KeyType::VarBytes, ValueRef::String(text))
            if column.logical_type == IngestedType::Decimal256 =>
        {
            diskgraph_core::decimal_key::normalize_base10_key(text.as_bytes())
                .ok()
                .map(Key::Bytes)
        }
        (KeyType::VarBytes, ValueRef::String(text)) => Some(Key::Bytes(text.as_bytes().to_vec())),
        (KeyType::VarBytes, ValueRef::Bytes(bytes)) => Some(Key::Bytes(bytes.to_vec())),
        (KeyType::Uuid | KeyType::Uuid256 | KeyType::Ip, ValueRef::String(text)) => {
            Some(parse_key_from_str(pk, text)?)
        }
        (KeyType::Uuid, ValueRef::Uuid(bytes)) => Some(Key::Uuid(*bytes)),
        (KeyType::Uuid256, ValueRef::Uuid256(bytes)) => Some(Key::Uuid256(*bytes)),
        (KeyType::Ip, ValueRef::Ip(bytes)) => Some(Key::Ip(*bytes)),
        (KeyType::Uuid, ValueRef::Bytes(bytes)) => (*bytes).try_into().ok().map(Key::Uuid),
        (KeyType::Uuid256, ValueRef::Bytes(bytes)) => (*bytes).try_into().ok().map(Key::Uuid256),
        (KeyType::Ip, ValueRef::Bytes(bytes)) => (*bytes).try_into().ok().map(Key::Ip),
        _ => None,
    };
    key.ok_or_else(|| anyhow!("{key_type:?} primary key cannot be read from {value:?}"))
}

/// Compare a lookup `key` against the node's decoded stored PK `value`.
///
/// Returns `Some(bool)` only for genuinely comparable combinations; `None`
/// when the stored PK's type has no comparison arm (e.g. Date/Timestamp PK
/// columns) — callers must treat `None` as "cannot verify"
/// and TRUST the pkmap hit, never drop, matching the table-level
/// unverifiable fallback in `validate_pk_at_node`. Integer keys are compared
/// in the two's-complement u64 domain the pkmap keys are built in, so
/// negative PK values match their own keys. A `Null` stored PK is a genuine
/// mismatch: the pkmap never maps a key to a node whose PK is NULL.
pub(crate) fn pk_value_matches(
    key: &Key,
    value: &ValueRef<'_>,
    column: &ColumnContext,
) -> Option<bool> {
    if column.logical_type == IngestedType::Decimal128 {
        let scale = decimal_scale(column)?;
        let stored = match value {
            ValueRef::Decimal128(raw) => decimal128_key_from_raw(*raw, scale)?,
            ValueRef::String(text) => decimal128_key_from_text(text, scale)?,
            ValueRef::Null => return Some(false),
            _ => return None,
        };
        return match key {
            Key::Int(key) => Some(*key == stored),
            _ => Some(false),
        };
    }
    if column.logical_type == IngestedType::Decimal256 {
        let stored = match value {
            ValueRef::String(text) => {
                diskgraph_core::decimal_key::normalize_base10_key(text.as_bytes()).ok()?
            }
            ValueRef::Null => return Some(false),
            _ => return None,
        };
        return match key {
            Key::Bytes(key) => Some(*key == stored),
            _ => Some(false),
        };
    }
    match (key, value) {
        (Key::Int(k), ValueRef::Int64(v)) => Some(*k == *v as u64),
        (Key::Int(k), ValueRef::Int32(v)) => Some(*k == *v as i64 as u64),
        (Key::Int(k), ValueRef::UInt64(v)) => Some(*k == *v),
        (Key::Int(k), ValueRef::UInt32(v)) => Some(*k == *v as u64),
        (Key::Bytes(k), ValueRef::Bytes(v)) => Some(k.as_slice() == *v),
        (Key::Bytes(k), ValueRef::String(v)) => {
            let bytes = v.as_bytes();
            let trimmed = trim_trailing_nuls(bytes);
            Some(k.as_slice() == trimmed)
        }
        (Key::Uuid(k), ValueRef::Uuid(v)) => Some(k == v),
        (Key::Uuid256(k), ValueRef::Uuid256(v)) => Some(k == v),
        (Key::Ip(k), ValueRef::Ip(v)) => Some(k == v),
        (_, ValueRef::Null) => Some(false),
        _ => None,
    }
}

fn decimal_scale(column: &ColumnContext) -> Option<i32> {
    match &column.encoding {
        ColumnEncoding::Decimal { scale, .. } => Some(*scale),
        _ => None,
    }
}

fn decimal128_key_from_raw(mut raw: i128, scale: i32) -> Option<u64> {
    if scale > 0 {
        raw /= 10i128.checked_pow(scale as u32)?;
    }
    Some(i64::try_from(raw).ok()? as u64)
}

fn decimal128_key_from_text(text: &str, scale: i32) -> Option<u64> {
    let (negative, unsigned) = match text.strip_prefix('-') {
        Some(unsigned) => (true, unsigned),
        None => (false, text),
    };
    let mut parts = unsigned.split('.');
    let int_part = parts.next()?;
    let frac_part = parts.next();
    if int_part.is_empty()
        || parts.next().is_some()
        || !int_part.bytes().all(|byte| byte.is_ascii_digit())
        || frac_part.is_some_and(|frac| !frac.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return None;
    }
    let magnitude = int_part.parse::<i128>().ok()?;
    let mut value = if negative { -magnitude } else { magnitude };
    if scale < 0 {
        value /= 10i128.checked_pow(scale.unsigned_abs())?;
    }
    Some(i64::try_from(value).ok()? as u64)
}

fn trim_trailing_nuls(bytes: &[u8]) -> &[u8] {
    match bytes.iter().rposition(|b| *b != 0) {
        Some(idx) => &bytes[..=idx],
        None => &[],
    }
}

/// A relation-specific slice of edges for a node.
pub struct RelationSegment<'a> {
    pub layout: RelationLayout,
    pub count: u32,
    pub data: &'a [u8],
}

fn read_len_le(buf: &[u8]) -> usize {
    match buf.len() {
        2 => u16::from_le_bytes([buf[0], buf[1]]) as usize,
        3 => (buf[0] as u32 | ((buf[1] as u32) << 8) | ((buf[2] as u32) << 16)) as usize,
        4 => u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize,
        _ => 0,
    }
}

fn decode_varint(buf: &[u8]) -> Result<(u32, usize), std::io::Error> {
    if buf.is_empty() {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    let first = buf[0];
    let tag = first >> 6;
    // Fast path: 1-byte count (0..=63).
    if tag == 0 {
        return Ok(((first & 0x3F) as u32, 1));
    }
    // Fast path: 2-byte count (64..=0x3FFF).
    if tag == 1 {
        if buf.len() < 2 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        let hi = (first & 0x3F) as u32;
        let lo = buf[1] as u32;
        return Ok(((hi << 8) | lo, 2));
    }
    // Extended counts: 3 or 4 bytes.
    if tag == 2 {
        if buf.len() < 3 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        let b0 = (first & 0x3F) as u32;
        let b1 = buf[1] as u32;
        let b2 = buf[2] as u32;
        return Ok(((b0 << 16) | (b1 << 8) | b2, 3));
    }
    if tag == 3 {
        if buf.len() < 4 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        let b0 = (first & 0x3F) as u32;
        let b1 = buf[1] as u32;
        let b2 = buf[2] as u32;
        let b3 = buf[3] as u32;
        return Ok(((b0 << 24) | (b1 << 16) | (b2 << 8) | b3, 4));
    }
    Err(std::io::ErrorKind::InvalidData.into())
}

#[cfg(test)]
mod pk_value_matches_tests {
    use super::pk_value_matches;
    use crate::pkmap::Key;
    use diskgraph_rowpack::{
        ColumnContext, ColumnEncoding, DecimalStorage, IngestedType, ValueRef,
    };

    fn column(logical_type: IngestedType) -> ColumnContext {
        let encoding = match logical_type {
            IngestedType::Decimal128 => ColumnEncoding::Decimal {
                precision: 38,
                scale: 2,
                bytes: 16,
                storage: DecimalStorage::Raw,
            },
            IngestedType::Decimal256 => ColumnEncoding::Decimal {
                precision: 76,
                scale: 2,
                bytes: 32,
                storage: DecimalStorage::Raw,
            },
            _ => ColumnEncoding::Int {
                signed: true,
                varint: false,
                bits: 64,
            },
        };
        ColumnContext {
            name: "id".to_string(),
            logical_type,
            encoding,
        }
    }

    #[test]
    fn negative_int_pk_matches_its_own_key() {
        // Keys for negative PKs are built as two's-complement u64; a member
        // node with a negative id must verify true, never drop.
        let key = Key::Int((-5i64) as u64);
        let column = column(IngestedType::Int64);
        assert_eq!(
            pk_value_matches(&key, &ValueRef::Int64(-5), &column),
            Some(true)
        );
        assert_eq!(
            pk_value_matches(&key, &ValueRef::Int64(-4), &column),
            Some(false)
        );
        let key32 = Key::Int((-7i64) as u64);
        assert_eq!(
            pk_value_matches(&key32, &ValueRef::Int32(-7), &column),
            Some(true)
        );
    }

    #[test]
    fn decimal128_string_value_verifies_the_integer_lookup_key() {
        let column = column(IngestedType::Decimal128);
        assert_eq!(
            pk_value_matches(&Key::Int(123), &ValueRef::String("123.00"), &column),
            Some(true)
        );
        assert_eq!(
            pk_value_matches(
                &Key::Int((-7i64) as u64),
                &ValueRef::String("-7.90"),
                &column,
            ),
            Some(true)
        );
        assert_eq!(
            pk_value_matches(&Key::Int(999), &ValueRef::String("123.00"), &column),
            Some(false)
        );
    }

    #[test]
    fn decimal256_string_value_verifies_the_normalized_lookup_key() {
        let column = column(IngestedType::Decimal256);
        assert_eq!(
            pk_value_matches(
                &Key::Bytes(b"123".to_vec()),
                &ValueRef::String("00123.0000"),
                &column,
            ),
            Some(true)
        );
        assert_eq!(
            pk_value_matches(
                &Key::Bytes(b"-7.5".to_vec()),
                &ValueRef::String("-007.500"),
                &column,
            ),
            Some(true)
        );
        assert_eq!(
            pk_value_matches(
                &Key::Bytes(b"999".to_vec()),
                &ValueRef::String("123.00"),
                &column,
            ),
            Some(false)
        );
    }

    #[test]
    fn uncomparable_pk_types_are_unverifiable_not_mismatch() {
        let key = Key::Int(42);
        let column = column(IngestedType::Date);
        assert_eq!(pk_value_matches(&key, &ValueRef::Date(42), &column), None);
        assert_eq!(
            pk_value_matches(&key, &ValueRef::Timestamp(42), &column),
            None
        );
    }

    #[test]
    fn null_stored_pk_is_a_mismatch() {
        // The pkmap never maps a key to a node whose PK is NULL.
        assert_eq!(
            pk_value_matches(
                &Key::Int(1),
                &ValueRef::Null,
                &column(IngestedType::Int64),
            ),
            Some(false)
        );
    }
}

#[cfg(test)]
mod record_walk_tests {
    use super::*;

    #[test]
    fn segments_and_features_share_record_validation() {
        let layouts: Vec<RelationLayout> = [1, 2]
            .into_iter()
            .enumerate()
            .map(|(i, entry_bytes)| RelationLayout {
                relation_id: i as u16,
                dst_bits: 8,
                dest_sort_key_bits: None,
                entry_bytes,
                dst_mask: 255,
                dest_sort_key_mask: None,
            })
            .collect();
        let mut view = EdgeListView {
            raw: &[],
            layouts: &layouts,
            has_node_data: true,
            split_data: None,
            node_data_len_bytes: 2,
        };
        // Two counts, feature length, two relation payloads, then feature bytes.
        let raw = [2, 1, 3, 0, 10, 11, 20, 21, 30, 31, 32];
        view.raw = &raw;
        let (segments, combined_data) = view.parse().unwrap();
        assert_eq!(combined_data, Some(&raw[8..]));
        assert_eq!((segments[0].count, segments[0].data), (2, &raw[4..6]));
        assert_eq!((segments[1].count, segments[1].data), (1, &raw[6..8]));
        let data = view.node_data().unwrap().unwrap();
        assert_eq!(data, &raw[8..]);
        assert_eq!(data.as_ptr(), raw[8..].as_ptr());
        for end in 0..raw.len() {
            view.raw = &raw[..end];
            assert!(view.relation_segments().is_err());
            assert!(view.node_data().is_err());
        }
        for raw in [
            &[2, 1, 0, 0, 10, 11, 20, 21, 99][..],
            &[255, 255, 255, 255, 0, 0, 0][..],
        ] {
            view.raw = raw;
            assert!(view.relation_segments().is_err());
            assert!(view.node_data().is_err());
        }
        view.raw = &raw;
        for width in [0, 5] {
            view.node_data_len_bytes = width;
            assert!(view.node_data().is_err());
            assert!(view.relation_segments().is_err());
        }
        view.node_data_len_bytes = 2;
        view.raw = &[];
        view.has_node_data = false;
        assert_eq!(view.node_data().unwrap(), None);
        let segments = view.relation_segments().unwrap();
        assert_eq!(segments.len(), 2);
        assert!(segments.iter().all(|s| s.count == 0 && s.data.is_empty()));
        view.raw = &[2, 1, 10, 11, 20, 21];
        assert_eq!(view.node_data().unwrap(), None);
        assert_eq!(view.relation_segments().unwrap()[1].data, &[20, 21]);
    }
}

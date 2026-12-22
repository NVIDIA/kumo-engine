// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::errors::{DiskgraphError, Result};
use crate::time::TimeUnit;
use serde::{Deserialize, Serialize};
use serde_with::serde_as;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

pub const INDEX_METADATA_FILENAME: &str = "index_metadata.json";
pub const INDEX_METADATA_V2_FILENAME: &str = "index_metadata.v2.json";
pub const FEATURE_VERSIONS_V2: &str = "versions/v2";
pub const FEATURE_EDGE_VERSIONS_V1: &str = "edge_versions/v1";
pub const SUPPORTED_REQUIRED_FEATURES: &[&str] = &[FEATURE_VERSIONS_V2, FEATURE_EDGE_VERSIONS_V1];

/// Resolve `index_metadata.json` to `index_metadata.v2.json` when a v2 metadata
/// file is present alongside it (used for fail-closed temporal-history indexes).
pub fn resolve_metadata_path(metadata_path: &Path) -> PathBuf {
    if metadata_path.file_name() == Some(OsStr::new(INDEX_METADATA_FILENAME)) {
        if let Some(parent) = metadata_path.parent() {
            let v2 = parent.join(INDEX_METADATA_V2_FILENAME);
            if v2.exists() {
                return v2;
            }
        }
    }
    metadata_path.to_path_buf()
}

#[derive(Debug, Deserialize)]
struct V2MetadataStub {
    format_version: u32,
    metadata_file: String,
    #[serde(default)]
    index_build_id: Option<String>,
    timestamp_unit: TimeUnit,
    #[serde(default)]
    required_features: Vec<String>,
}

/// Read and validate [`DatasetMetadata`] from `metadata_path`.
///
/// When `metadata_path` points to `index_metadata.json`:
/// - If companion `index_metadata.v2.json` exists alongside it, validates that
///   `index_metadata.json` is a valid v2 stub (`format_version == 2`,
///   `metadata_file == "index_metadata.v2.json"`) whose shared fields
///   (`index_build_id`, `timestamp_unit`, `required_features`) agree with
///   `index_metadata.v2.json`.
/// - If `index_metadata.v2.json` is missing, fails closed when
///   `index_metadata.json` is a v2 stub referencing a missing companion.
///
/// Callers that pass `index_metadata.v2.json` directly continue to parse that
/// file as [`DatasetMetadata`].
pub fn read_index_metadata(metadata_path: &Path) -> Result<DatasetMetadata> {
    if metadata_path.file_name() != Some(OsStr::new(INDEX_METADATA_FILENAME)) {
        let bytes = std::fs::read(metadata_path)?;
        return Ok(serde_json::from_slice(&bytes)?);
    }

    let v2_path = metadata_path
        .parent()
        .map(|parent| parent.join(INDEX_METADATA_V2_FILENAME));
    let v2_companion = match &v2_path {
        Some(v2) => match std::fs::read(v2) {
            Ok(bytes) => Some((v2.as_path(), bytes)),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => return Err(DiskgraphError::Io(err)),
        },
        None => None,
    };

    if let Some((v2, v2_bytes)) = v2_companion {
        let stub_bytes = match std::fs::read(metadata_path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(DiskgraphError::InvalidMetadata(format!(
                    "{} exists but {} is missing",
                    v2.display(),
                    metadata_path.display()
                )));
            }
            Err(err) => return Err(DiskgraphError::Io(err)),
        };
        let stub: V2MetadataStub = serde_json::from_slice(&stub_bytes).map_err(|err| {
            DiskgraphError::InvalidMetadata(format!(
                "{} exists but {} is not a valid v2 metadata stub: {err}",
                v2.display(),
                metadata_path.display()
            ))
        })?;
        if stub.format_version != 2 || stub.metadata_file != INDEX_METADATA_V2_FILENAME {
            return Err(DiskgraphError::InvalidMetadata(format!(
                "{} has invalid v2 stub header (format_version={}, metadata_file={:?}); \
                 expected format_version=2 and metadata_file={:?}",
                metadata_path.display(),
                stub.format_version,
                stub.metadata_file,
                INDEX_METADATA_V2_FILENAME
            )));
        }
        let metadata: DatasetMetadata = serde_json::from_slice(&v2_bytes)?;
        if stub.index_build_id != metadata.index_build_id
            || stub.timestamp_unit != metadata.timestamp_unit
            || stub.required_features != metadata.required_features
        {
            return Err(DiskgraphError::InvalidMetadata(format!(
                "v2 metadata stub at {} disagrees with companion {} \
                 (stub: build={:?}, unit={:?}, features={:?}; \
                  v2: build={:?}, unit={:?}, features={:?})",
                metadata_path.display(),
                v2.display(),
                stub.index_build_id,
                stub.timestamp_unit,
                stub.required_features,
                metadata.index_build_id,
                metadata.timestamp_unit,
                metadata.required_features,
            )));
        }
        return Ok(metadata);
    }

    let bytes = std::fs::read(metadata_path)?;
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) {
        let is_v2_stub = val.get("format_version").and_then(|v| v.as_u64()) == Some(2)
            || val.get("metadata_file").is_some();
        if is_v2_stub {
            let features: Vec<String> = val
                .get("required_features")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            return Err(DiskgraphError::InvalidMetadata(format!(
                "index metadata at {} is a v2 stub (required_features={:?}) referencing {} which is missing",
                metadata_path.display(),
                features,
                INDEX_METADATA_V2_FILENAME
            )));
        }
    }
    Ok(serde_json::from_slice(&bytes)?)
}

/// Fail-closed stub written to `index_metadata.json` on versioned indexes so
/// older DiskGraph readers that lack temporal-history support reject the index
/// instead of silently serving latest values.
pub fn v2_metadata_stub_json(metadata: &DatasetMetadata) -> serde_json::Value {
    serde_json::json!({
        "format_version": 2,
        "metadata_file": INDEX_METADATA_V2_FILENAME,
        "index_build_id": metadata.index_build_id,
        "timestamp_unit": metadata.timestamp_unit,
        "required_features": metadata.required_features,
        "error": "This DiskGraph index contains temporal history and cannot be opened by older DiskGraph wheels that lack temporal-history support."
    })
}

/// Optional compression metadata for node data blobs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeDataCompression {
    pub codec: String,
    pub context_path: String,
}

/// Optional primary key mapping metadata for node tables.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrimaryKeyMap {
    pub column: String,
    pub dtype: String,
    pub mapping_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash_path: Option<String>,
    pub mapping_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_len: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pk_column_index: Option<usize>,
}

/// Per-shard node metadata to route lookups.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeShardMetadata {
    pub min_id: u64,
    pub max_id: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_data_paths: Option<Vec<String>>,
}

/// Node type definition pulled from index_metadata.json.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeTypeMetadata {
    pub name: String,
    /// Maximum node id observed for the type.
    pub max_id: u64,
    #[serde(default)]
    pub has_node_data: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_data_compression: Option<NodeDataCompression>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_key_map: Option<PrimaryKeyMap>,
    /// Name of the create_time column (if configured in graph config).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub create_time_col: Option<String>,
    /// Name of the end_time column (if configured in graph config).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_time_col: Option<String>,
    /// Contiguous ID ranges for node shards.
    pub shards: Vec<NodeShardMetadata>,
}

/// Per-shard edge metadata to route source id lookups.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeShardMetadata {
    pub path: String,
    pub src_min_id: u64,
    pub src_max_id: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EdgeStorageFormat {
    Parquet,
    Binary,
}

fn default_edge_storage_format() -> EdgeStorageFormat {
    EdgeStorageFormat::Binary
}

/// Edge relation definition pulled from index_metadata.json.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeRelationMetadata {
    pub name: String,
    /// Source node type name.
    pub src_type: String,
    /// Destination node type name.
    pub dst_type: String,
    /// Relative paths to the edge shards from the dataset root.
    pub shards: Vec<EdgeShardMetadata>,
    /// Optional dest_sort_key configuration (bit width when present).
    pub dest_sort_key_bits: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dest_sort_key: Option<EdgeSortKeyMetadata>,
    #[serde(default = "default_edge_storage_format")]
    pub format: EdgeStorageFormat,
    /// Name of the paired reverse relation, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverse_of: Option<String>,
}

/// Optional dest_sort_key decoding metadata (when present).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeSortKeyMetadata {
    pub width_bits: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<EdgeSortKeyTimestampMetadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<EdgeSortKeyWeightMetadata>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeSortKeyTimestampMetadata {
    pub table: String,
    pub column: String,
    pub encoding: EdgeSortKeyTimestampEncoding,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeSortKeyTimestampEncoding {
    pub kind: EdgeSortKeyTimestampKind,
    pub anchor: i64,
    pub step: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EdgeSortKeyTimestampKind {
    Int8,
    Int16,
    Int32,
    Int64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeSortKeyWeightMetadata {
    pub table: String,
    pub expr: String,
    pub encoding: EdgeSortKeyWeightEncoding,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeSortKeyWeightEncoding {
    pub dtype: EdgeSortKeyWeightKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EdgeSortKeyWeightKind {
    Byte,
    UInt16,
    UInt32,
    Float16,
    Float32,
}

/// Root metadata payload found in index_metadata.json.
#[serde_as]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetMetadata {
    pub dataset_name: String,
    /// Exact physical build identity; independent ingests have different IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_build_id: Option<String>,
    /// Exact base build used to create an extension.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_index_build_id: Option<String>,
    #[serde(default)]
    pub timestamp_unit: TimeUnit,
    /// Features a reader MUST understand to open this index safely.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_features: Vec<String>,
    pub node_types: Vec<NodeTypeMetadata>,
    pub edge_relations: Vec<EdgeRelationMetadata>,
}

/// Allocate an identity for one physical index build before choosing its path.
pub fn new_index_build_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

impl DatasetMetadata {
    /// Heuristic size estimation that uses the bit widths of ids and optional
    /// edge payloads. The output must be conservative (over-estimate) to keep
    /// admission control safe.
    pub fn estimate_ondisk_bytes(&self) -> Result<u64> {
        let mut bytes: u64 = 0;
        // Nodes: ids only, packed densely with minimal overhead.
        for node in &self.node_types {
            let count_from_shards: u64 = node
                .shards
                .iter()
                .map(|s| {
                    if s.max_id >= s.min_id {
                        s.max_id - s.min_id + 1
                    } else {
                        0
                    }
                })
                .sum();
            let count = count_from_shards.max(node.max_id + 1);
            let per_node = 8u64;
            bytes = bytes
                .checked_add(count.saturating_mul(per_node))
                .ok_or_else(|| DiskgraphError::InvalidMetadata("node size overflow".into()))?;
        }
        // Edges: id + dest_sort_key + layout overhead (~16 bytes).
        for edge in &self.edge_relations {
            // We do not know the exact edge count from metadata. Use a conservative
            // heuristic: assume a fanout per source id (default 16) across the
            // covered src_id ranges. This intentionally over-estimates to keep
            // admission control safe.
            let src_span: u64 = edge
                .shards
                .iter()
                .map(|s| {
                    if s.src_max_id >= s.src_min_id {
                        s.src_max_id - s.src_min_id + 1
                    } else {
                        0
                    }
                })
                .sum();
            let assumed_fanout = 16u64;
            let count = src_span.saturating_mul(assumed_fanout).max(src_span);
            let mut per_edge = 8u64; // src_id + dst_id minimum footprint.
            if let Some(bits) = edge.dest_sort_key_bits {
                per_edge = per_edge.saturating_add((bits as u64).saturating_div(8).max(1));
            }
            // Allow for encoding overhead and indexing structures.
            per_edge = per_edge.saturating_add(16);
            bytes = bytes
                .checked_add(count.saturating_mul(per_edge))
                .ok_or_else(|| DiskgraphError::InvalidMetadata("edge size overflow".into()))?;
        }
        // Inflate by 20% to account for alignment, compression dictionaries, and
        // small files on disk.
        let inflated = bytes
            .saturating_mul(12)
            .checked_div(10)
            .ok_or_else(|| DiskgraphError::InvalidMetadata("size inflation overflow".into()))?;
        Ok(inflated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempTestDir(PathBuf);

    impl TempTestDir {
        fn new() -> Self {
            let dir = std::env::temp_dir()
                .join(format!("diskgraph-metadata-test-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sample_metadata(features: Vec<&str>) -> DatasetMetadata {
        DatasetMetadata {
            dataset_name: "test".into(),
            index_build_id: Some("build-1".into()),
            parent_index_build_id: None,
            timestamp_unit: TimeUnit::Seconds,
            required_features: features.into_iter().map(String::from).collect(),
            node_types: vec![],
            edge_relations: vec![],
        }
    }

    #[test]
    fn read_index_metadata_v1_and_v2_roundtrip() {
        let dir = TempTestDir::new();
        let meta = sample_metadata(vec![]);
        let p = dir.path().join(INDEX_METADATA_FILENAME);
        std::fs::write(&p, serde_json::to_vec(&meta).unwrap()).unwrap();
        let read = read_index_metadata(&p).unwrap();
        assert_eq!(read.index_build_id, meta.index_build_id);

        let v2_meta = sample_metadata(vec![FEATURE_VERSIONS_V2]);
        let v2_path = dir.path().join(INDEX_METADATA_V2_FILENAME);
        std::fs::write(&v2_path, serde_json::to_vec(&v2_meta).unwrap()).unwrap();
        std::fs::write(&p, serde_json::to_vec(&v2_metadata_stub_json(&v2_meta)).unwrap()).unwrap();

        let from_stub = read_index_metadata(&p).unwrap();
        assert_eq!(from_stub.required_features, vec![FEATURE_VERSIONS_V2]);

        let from_v2 = read_index_metadata(&v2_path).unwrap();
        assert_eq!(from_v2.required_features, vec![FEATURE_VERSIONS_V2]);
    }

    #[test]
    fn read_index_metadata_rejects_mismatched_stub_and_missing_companion() {
        let dir = TempTestDir::new();
        let p = dir.path().join(INDEX_METADATA_FILENAME);
        let v2_path = dir.path().join(INDEX_METADATA_V2_FILENAME);

        // Stub without companion must fail closed.
        let v2_meta = sample_metadata(vec![FEATURE_VERSIONS_V2]);
        std::fs::write(&p, serde_json::to_vec(&v2_metadata_stub_json(&v2_meta)).unwrap()).unwrap();
        assert!(matches!(
            read_index_metadata(&p),
            Err(DiskgraphError::InvalidMetadata(_))
        ));

        // Companion exists alongside v1 (non-stub) index_metadata.json -> fail.
        let v1_meta = sample_metadata(vec![]);
        std::fs::write(&p, serde_json::to_vec(&v1_meta).unwrap()).unwrap();
        std::fs::write(&v2_path, serde_json::to_vec(&v2_meta).unwrap()).unwrap();
        assert!(matches!(
            read_index_metadata(&p),
            Err(DiskgraphError::InvalidMetadata(_))
        ));

        // Companion exists but index_metadata.json missing -> fail.
        std::fs::remove_file(&p).unwrap();
        assert!(matches!(
            read_index_metadata(&p),
            Err(DiskgraphError::InvalidMetadata(_))
        ));

        // Stub disagrees on index_build_id -> fail.
        let mut bad_stub = v2_metadata_stub_json(&v2_meta);
        bad_stub["index_build_id"] = serde_json::json!("other-build");
        std::fs::write(&p, serde_json::to_vec(&bad_stub).unwrap()).unwrap();
        assert!(matches!(
            read_index_metadata(&p),
            Err(DiskgraphError::InvalidMetadata(_))
        ));

        // Stub disagrees on timestamp_unit -> fail.
        let mut bad_stub = v2_metadata_stub_json(&v2_meta);
        bad_stub["timestamp_unit"] = serde_json::json!("milliseconds");
        std::fs::write(&p, serde_json::to_vec(&bad_stub).unwrap()).unwrap();
        assert!(matches!(
            read_index_metadata(&p),
            Err(DiskgraphError::InvalidMetadata(_))
        ));

        // Stub disagrees on required_features -> fail.
        let mut bad_stub = v2_metadata_stub_json(&v2_meta);
        bad_stub["required_features"] = serde_json::json!([]);
        std::fs::write(&p, serde_json::to_vec(&bad_stub).unwrap()).unwrap();
        assert!(matches!(
            read_index_metadata(&p),
            Err(DiskgraphError::InvalidMetadata(_))
        ));

        // Stub wrong format_version -> fail.
        let mut bad_stub = v2_metadata_stub_json(&v2_meta);
        bad_stub["format_version"] = serde_json::json!(3);
        std::fs::write(&p, serde_json::to_vec(&bad_stub).unwrap()).unwrap();
        assert!(matches!(
            read_index_metadata(&p),
            Err(DiskgraphError::InvalidMetadata(_))
        ));

        // Stub wrong metadata_file -> fail.
        let mut bad_stub = v2_metadata_stub_json(&v2_meta);
        bad_stub["metadata_file"] = serde_json::json!("other.json");
        std::fs::write(&p, serde_json::to_vec(&bad_stub).unwrap()).unwrap();
        assert!(matches!(
            read_index_metadata(&p),
            Err(DiskgraphError::InvalidMetadata(_))
        ));
    }
}

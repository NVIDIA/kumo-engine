// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Metadata-only construction of the same seed schedules used by local readers.

use crate::{Result, RuntimeError, SeedSchedule, SeedScheduleConfig};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Manifest {
    kind: String,
    graph_index_path: Option<PathBuf>,
    graph: Option<Graph>,
    stages: HashMap<String, Stage>,
}

#[derive(Deserialize)]
struct Graph {
    index_path: PathBuf,
}

#[derive(Deserialize)]
struct Stage {
    table_name: String,
    index_path: PathBuf,
    row_count: u64,
    #[serde(default)]
    binary_label_index: Value,
    #[serde(default)]
    sample_weight_index: Value,
}

#[derive(Deserialize)]
struct IndexMetadata {
    node_types: Vec<TableMetadata>,
}

#[derive(Deserialize)]
struct TableMetadata {
    name: String,
    shards: Vec<Shard>,
}

#[derive(Deserialize)]
struct Shard {
    min_id: u64,
    max_id: u64,
}

#[derive(Deserialize)]
struct WeightedSampling {
    num_samples: u64,
    false_weight: Option<f64>,
    true_weight: Option<f64>,
    #[serde(default)]
    use_sample_weights: bool,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let file = std::fs::File::open(path)
        .map_err(|error| RuntimeError::system(format!("{}: {error}", path.display())))?;
    serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|error| RuntimeError::data(format!("{}: {error}", path.display())))
}

/// Build native weighted sidecar settings shared by local and standalone paths.
/// Returns configuration errors for missing paths or invalid sampling settings.
pub fn weighted_sampling_json(stage_json: &str, options_json: &str) -> Result<String> {
    let stage: Value = serde_json::from_str(stage_json)
        .map_err(|error| RuntimeError::config(error.to_string()))?;
    let options: WeightedSampling = serde_json::from_str(options_json)
        .map_err(|error| RuntimeError::config(error.to_string()))?;
    let root =
        Path::new(stage["index_path"].as_str().ok_or_else(|| {
            RuntimeError::config("weighted_seed_sampling requires stage index_path")
        })?);
    let path = |value: &Value, context: &str| -> Result<String> {
        let value = value
            .as_str()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                RuntimeError::config(format!("weighted_seed_sampling missing {context}"))
            })?;
        Ok(root.join(value).to_string_lossy().into_owned())
    };
    let weights = [
        ("false", options.false_weight.unwrap_or(1.0)),
        ("true", options.true_weight.unwrap_or(1.0)),
    ];
    let mut buckets = Vec::with_capacity(2);
    if options.use_sample_weights {
        let index = stage["sample_weight_index"].as_object().ok_or_else(|| {
            RuntimeError::config("weighted_seed_sampling requires sample_weight_index")
        })?;
        let keys = if options.false_weight.is_some() || options.true_weight.is_some() {
            vec![
                ("false_bucket", weights[0].1),
                ("true_bucket", weights[1].1),
            ]
        } else {
            vec![("all", 1.0)]
        };
        for (key, multiplier) in keys {
            let bucket = index
                .get(key)
                .filter(|value| value.is_object())
                .ok_or_else(|| {
                    RuntimeError::config(format!("sample_weight_index missing {key} bucket"))
                })?;
            let total_weight = bucket["total_weight"].as_f64().unwrap_or(0.0);
            buckets.push(json!({
                "name": key,
                "node_ids_path": path(&bucket["node_ids"], &format!("{key}.node_ids"))?,
                "count": bucket["count"].as_u64().unwrap_or(0),
                "mass": total_weight * multiplier,
                "cdf_path": path(&bucket["cdf"], &format!("{key}.cdf"))?,
                "total_weight": total_weight,
            }));
        }
    } else {
        let index = stage["binary_label_index"].as_object().ok_or_else(|| {
            RuntimeError::config("weighted_seed_sampling requires binary_label_index")
        })?;
        for (key, weight) in weights {
            let node_key = format!("{key}_node_ids");
            let count = index
                .get(&format!("{key}_count"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            buckets.push(json!({
                "name": key,
                "node_ids_path": path(index.get(&node_key).unwrap_or(&Value::Null), &node_key)?,
                "count": count,
                "mass": count as f64 * weight,
            }));
        }
    }
    Ok(json!({"buckets": buckets, "num_samples": options.num_samples}).to_string())
}

impl SeedScheduleConfig {
    /// Resolve mode-specific RNG identity identically for both scheduling paths.
    pub(crate) fn stage_key(
        table: &str,
        namespace: &str,
        rhs: Option<&str>,
        qualified: bool,
    ) -> String {
        match rhs {
            Some(rhs) => rhs.to_owned(),
            None if qualified && !table.contains('/') => format!("{namespace}/{table}"),
            None => table.to_owned(),
        }
    }
}

impl SeedSchedule {
    /// Open only a task manifest, shard metadata, and required seed sidecars.
    ///
    /// `config.stage_key` identifies the requested manifest stage; ranges and
    /// sidecar locations are resolved here. Errors classify invalid metadata,
    /// settings, and filesystem failures without opening graph readers.
    pub fn from_manifest(
        dataset_ref: &Path,
        mut config: SeedScheduleConfig,
        rhs_type: Option<&str>,
        group_by_timestamp: bool,
        weighted_options: Option<&str>,
    ) -> Result<Self> {
        let manifest: Manifest = read_json(dataset_ref)?;
        if manifest.kind != "diskgraph_task_dataset" {
            return Err(RuntimeError::config(
                "expected diskgraph_task_dataset manifest",
            ));
        }
        let stage = manifest
            .stages
            .get(&config.stage_key)
            .filter(|stage| stage.row_count > 0)
            .ok_or_else(|| {
                RuntimeError::config(format!(
                    "stage {:?} not available on this dataset",
                    config.stage_key
                ))
            })?;
        let parent = manifest
            .graph_index_path
            .or_else(|| manifest.graph.map(|graph| graph.index_path))
            .ok_or_else(|| {
                RuntimeError::config("runtime manifest must include graph.index_path")
            })?;
        let resolve = parent
            .components()
            .chain(stage.index_path.components())
            .any(|part| part == std::path::Component::ParentDir);
        let root = if resolve {
            std::fs::canonicalize(&stage.index_path)
        } else {
            std::path::absolute(&stage.index_path)
        }
        .map_err(|error| RuntimeError::system(error.to_string()))?;
        let metadata: IndexMetadata = read_json(
            &if rhs_type.is_some() {
                parent
            } else {
                root.clone()
            }
            .join("index_metadata.json"),
        )?;
        let table_name = rhs_type
            .unwrap_or(&stage.table_name)
            .rsplit('/')
            .next()
            .unwrap_or("");
        let table = metadata
            .node_types
            .into_iter()
            .find(|table| table.name == table_name)
            .ok_or_else(|| {
                RuntimeError::config(format!("missing seed metadata for {table_name:?}"))
            })?;
        config.ranges = table
            .shards
            .into_iter()
            .map(|shard| (shard.min_id, shard.max_id))
            .collect();
        if rhs_type.is_some() {
            let mut nonempty = config.ranges.iter().filter(|(lo, hi)| hi >= lo);
            let &(mut lo, mut hi) = nonempty
                .next()
                .ok_or_else(|| RuntimeError::config("empty RHS candidate domain"))?;
            for &(next_lo, next_hi) in nonempty {
                lo = lo.min(next_lo);
                hi = hi.max(next_hi);
            }
            config.ranges = vec![(lo, hi)];
        }
        config.weighted_seed_sampling_json = weighted_options
            .map(|options| {
                weighted_sampling_json(
                    &json!({
                        "index_path": stage.index_path,
                        "binary_label_index": stage.binary_label_index,
                        "sample_weight_index": stage.sample_weight_index,
                    })
                    .to_string(),
                    options,
                )
            })
            .transpose()?;
        config.stage_key = SeedScheduleConfig::stage_key(
            &stage.table_name,
            &root.file_name().unwrap_or_default().to_string_lossy(),
            rhs_type,
            group_by_timestamp || weighted_options.is_some(),
        );
        config.rhs = rhs_type.is_some();
        config.bucket_extension_root = group_by_timestamp.then_some(root);
        Self::new(config)
    }
}

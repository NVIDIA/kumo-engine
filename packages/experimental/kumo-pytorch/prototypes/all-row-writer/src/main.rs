// Build immutable all-row task shards from a frozen encoder recipe.
// Preserve original node numbers and the task relation in both directions.
use anyhow::{anyhow, bail, ensure, Context, Result};
use diskgraph_core::metadata::DatasetMetadata;
use diskgraph_index::{
    builder::{compute_relation_layouts, OffsetChunkWriter},
    reader::ShardReader,
};
use diskgraph_rowpack::{
    IngestedType as T, RowPackColumn, RowPackConfig, RowPackContext, RowPackContextBuilder,
    RowPackDecodeScratch, RowPackDecoder, RowPackEncoder, RowPackScratch, ValueRef as V,
};
use rayon::prelude::*;
use serde_json::Value;
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};
use tokenizers::Tokenizer;

enum Transform {
    Vocab {
        strings: HashMap<String, i32>,
        ints: HashMap<i64, i32>,
        unknown: i32,
    },
    Buckets {
        bounds: Vec<f64>,
        ids: Vec<i32>,
        zero: bool,
    },
    Text {
        tokenizer: Box<Tokenizer>,
        ids: Vec<i32>,
        empty: Option<i32>,
    },
}
impl Transform {
    fn from_spec(v: &Value) -> Result<Self> {
        let ids: Vec<i32> = serde_json::from_value(v["ids"].clone())?;
        let e = &v["encoder"];
        Ok(match e["kind"].as_str().context("encoder kind")? {
            "vocabulary" => {
                let mut strings = HashMap::new();
                let mut ints = HashMap::new();
                for pair in e["entries"].as_array().context("entries")? {
                    let id = ids[pair[1].as_u64().context("local id")? as usize];
                    if let Some(s) = pair[0].as_str() {
                        strings.insert(s.to_string(), id);
                    } else {
                        ints.insert(pair[0].as_i64().context("integer category")?, id);
                    }
                }
                Self::Vocab {
                    strings,
                    ints,
                    unknown: ids[e["roles"]["unknown"].as_u64().unwrap() as usize],
                }
            }
            "buckets" => Self::Buckets {
                bounds: serde_json::from_value(e["boundaries"].clone())?,
                ids,
                zero: e["separate_zero"].as_bool().unwrap(),
            },
            "text" => {
                let mut tok =
                    Tokenizer::from_bytes(e["tokenizer_json"].as_str().unwrap().as_bytes())
                        .map_err(|e| anyhow!("{e}"))?;
                tok.with_padding(None);
                let empty = (v["empty"] == "unknown")
                    .then(|| ids[e["roles"]["unknown"].as_u64().unwrap() as usize]);
                Self::Text {
                    tokenizer: Box::new(tok),
                    ids,
                    empty,
                }
            }
            k => bail!("unsupported transform {k}"),
        })
    }
    fn value<'a>(&self, raw: V, cache: &'a mut HashMap<String, Vec<i32>>) -> Result<V<'a>> {
        Ok(match (self, raw) {
            (_, V::Null) => V::Null,
            (
                Self::Vocab {
                    strings, unknown, ..
                },
                V::String(s),
            ) => V::Int32(*strings.get(s).unwrap_or(unknown)),
            (Self::Vocab { ints, unknown, .. }, V::Int64(n)) => {
                V::Int32(*ints.get(&n).unwrap_or(unknown))
            }
            (Self::Buckets { bounds, ids, zero }, V::Float64(n)) => {
                ensure!(n.is_finite());
                V::Int32(
                    ids[if *zero && n == 0.0 {
                        1
                    } else {
                        1 + usize::from(*zero) + bounds.partition_point(|b| *b <= n)
                    }],
                )
            }
            (
                Self::Text {
                    tokenizer,
                    ids,
                    empty,
                },
                V::String(s),
            ) => {
                if !cache.contains_key(s) {
                    if cache.len() >= 100_000 {
                        cache.clear();
                    }
                    let encoding = tokenizer.encode_fast(s, true).map_err(|e| anyhow!("{e}"))?;
                    let mut tokens: Vec<_> = encoding
                        .get_ids()
                        .iter()
                        .map(|&i| ids[i as usize])
                        .collect();
                    if tokens.is_empty() {
                        tokens.extend(empty);
                    }
                    cache.insert(s.to_owned(), tokens);
                }
                V::Int32Array(&cache[s])
            }
            (_, v) => bail!("unexpected input {v:?}"),
        })
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let (base, out) = (Path::new(&args[1]), Path::new(&args[2]));
    let keep_topology = args.get(4).is_some_and(|arg| arg == "--keep-topology");
    let spec: Value = serde_json::from_slice(&fs::read(&args[3])?)?;
    let meta: DatasetMetadata =
        serde_json::from_reader(File::open(base.join("index_metadata.json"))?)?;
    for (table, fields) in spec["tables"].as_object().unwrap() {
        let src = base.join("nodes").join(table);
        let dst = out.join("nodes").join(table);
        let ctx = RowPackContext::from_bytes(&fs::read(src.join("node_data.ctx"))?)?;
        let mut raw_cols = Vec::new();
        for name in spec["raw"][table].as_array().context("raw task columns")? {
            let col = ctx
                .columns
                .iter()
                .position(|c| Some(c.name.as_str()) == name.as_str())
                .context("missing raw field")?;
            raw_cols.push(col);
        }
        let mut cols = Vec::new();
        let mut transforms = Vec::new();
        for (name, f) in fields.as_object().unwrap() {
            let col = ctx
                .columns
                .iter()
                .position(|c| c.name == *name)
                .context("missing input column")?;
            let tr = Transform::from_spec(f)?;
            cols.push(RowPackColumn {
                name: format!("task_encoded_{name}"),
                logical_type: if matches!(tr, Transform::Text { .. }) {
                    T::Int32Array
                } else {
                    T::Int32
                },
                fixed_len: None,
                scale: None,
                precision: None,
            });
            transforms.push((col, tr));
        }
        let m = cols.len();
        let mut final_ctx = RowPackContextBuilder::new(cols, RowPackConfig::default()).finish()?;
        final_ctx
            .columns
            .splice(0..0, raw_cols.iter().map(|i| ctx.columns[*i].clone()));
        let decoder = RowPackDecoder::new(ctx)?;
        fs::write(dst.join("node_data.ctx"), final_ctx.to_bytes()?)?;
        let encoder = RowPackEncoder::new(final_ctx)?;
        let relation = meta
            .edge_relations
            .iter()
            .filter(|r| r.src_type == *table)
            .cloned()
            .collect::<Vec<_>>();
        let layouts = Arc::new(compute_relation_layouts(&relation, &meta.node_types)?);
        let selected: Vec<_> = relation
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                spec["relations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|n| n.as_str() == Some(r.name.as_str()))
            })
            .collect();
        ensure!(selected.len() == 1, "one task relation required per table");
        let (relation_idx, rel) = selected[0];
        let final_layout = if keep_topology {
            layouts.clone()
        } else {
            Arc::new(compute_relation_layouts(std::slice::from_ref(rel), &meta.node_types)?)
        };
        let t = meta.node_types.iter().find(|t| t.name == *table).unwrap();
        t.shards
            .par_iter()
            .enumerate()
            .try_for_each(|(i, bounds)| -> Result<()> {
                let name = format!("shard-{i:05}");
                let old = ShardReader::open(&src.join(&name), layouts.clone(), true)?;
                let dir = dst.join(name);
                fs::create_dir(&dir)?;
                let mut output =
                    BufWriter::with_capacity(1024 * 1024, File::create_new(dir.join("edges.bin"))?);
                let mut offsets = OffsetChunkWriter::try_new(&dir.join("offsets.bin"), 4, 4)?;
                let mut enc = RowPackScratch::new(encoder.context());
                let mut dec = RowPackDecodeScratch::default();
                let mut caches: Vec<_> = (0..m).map(|_| HashMap::new()).collect();
                let mut payload = Vec::new();
                let mut raw_scratch: Vec<_> = raw_cols.iter().map(|_|RowPackDecodeScratch::default()).collect();
                let mut edge_count = 0u64;
                let mut omitted_adjacency_bytes = 0u64;
                let mut pos = 0;
                offsets.push(0)?;
                for row in 0..old.header().nodes {
                    let r = old.edges_for_node(row)?;
                    let (prefix, edges, count, data) = if keep_topology {
                        let (edges, data) = r.payloads()?;
                        let n = r.raw.len() - edges.len() - data.context("missing row")?.len() - usize::from(r.node_data_len_bytes);
                        (&r.raw[..n], edges, 0, data)
                    } else {
                        r.projected_payload(relation_idx)?
                    };
                    edge_count += u64::from(count);
                    let raw = data.context("missing row")?;
                    let original_adjacency = r.raw.len() - raw.len() - usize::from(r.node_data_len_bytes);
                    omitted_adjacency_bytes += (original_adjacency - prefix.len() - edges.len()) as u64;
                    let data = decoder.row_or_null(raw);
                    let mut vals = Vec::with_capacity(m + raw_cols.len());
                    for (&col, scratch) in raw_cols.iter().zip(&mut raw_scratch) {
                        vals.push(decoder.decode_column_value(data, col, scratch)?);
                    }
                    for ((col, tr), cache) in transforms.iter().zip(caches.iter_mut()) {
                        vals.push(
                            tr.value(decoder.decode_column_value(data, *col, &mut dec)?, cache)?,
                        );
                    }
                    encoder.encode_row_into(&vals, &mut payload, &mut enc)?;
                    let len = u32::try_from(payload.len())?;
                    for part in [prefix, &len.to_le_bytes(), edges, &payload] {
                        output.write_all(part)?;
                    }
                    pos += (prefix.len() + 4 + edges.len() + len as usize) as u64;
                    offsets.push(pos)?;
                }
                let rows = old.header().nodes;
                ensure!(rows == bounds.max_id - bounds.min_id + 1);
                output.flush()?;
                if keep_topology { edge_count = old.edge_count(); }
                offsets.finish(rows, edge_count)?;
                let check = ShardReader::open(&dir, final_layout.clone(), true)?;
                for index in (0..rows)
                    .step_by((rows / 64).max(1) as usize)
                    .chain([rows - 1])
                {
                    let r = old.edges_for_node(index)?;
                    let c = check.edges_for_node(index)?;
                    let (a, _) = r.parse()?;
                    let (b, _) = c.parse()?;
                    let expected = if keep_topology { &a[..] } else { &a[relation_idx..=relation_idx] };
                    ensure!(expected.len()==b.len() && expected.iter().zip(&b).all(|(x,y)|x.count==y.count && x.data==y.data));
                }
                eprintln!("{table} shard {i}: {rows} rows, {pos} bytes, {edge_count} edges, {omitted_adjacency_bytes} omitted adjacency bytes");
                Ok(())
            })?;
    }
    Ok(())
}

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Date32Array, Decimal128Array, Decimal256Array,
    Float32Array, Float64Array, Int16Array, Int32Array, Int64Array, Int8Array, ListArray,
    RecordBatch, StringArray, StringViewArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt16Array, UInt32Array, UInt64Array,
    UInt8Array,
};
use arrow_buffer::i256;
use diskgraph_index::graph::GraphIndexReader;
use diskgraph_ingest::graph_config::GraphConfig;
use diskgraph_ingest::versions::{
    materialize_event_tables, precheck_history, read_and_gate, reasons, EventTableBaseState,
    EventTableOptions, HistorySpec, VersionsGateError, VersionsStatus,
};
use diskgraph_ingest::{ingest_with_stats_from_source, Dest, IngestOptions};
use diskgraph_rowpack::{RowPackDecodeScratch, ValueRef};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use serde_json::{json, Value};
use tempfile::TempDir;

type Change<'a> = (i64, &'a str, Option<&'a str>, Option<&'a str>, i64);
type EventUserRow = (i64, i64, Option<String>, Option<f64>);

fn i64a(v: &[i64]) -> ArrayRef { Arc::new(Int64Array::from(v.to_vec())) }
fn f64a(v: &[f64]) -> ArrayRef { Arc::new(Float64Array::from(v.to_vec())) }
fn stra(v: &[&str]) -> ArrayRef { Arc::new(StringArray::from(v.to_vec())) }
fn tsa(v: &[i64]) -> ArrayRef { Arc::new(TimestampSecondArray::from(v.to_vec())) }

fn col_spec(name: &str, dtype: &str) -> Value { json!({"name": name, "ingested_dtype": dtype}) }

fn table_cfg(
    name: &str,
    pk: &str,
    create_time: Option<&str>,
    data_version: Option<&str>,
    cols: &[(&str, &str)],
    path: &Path,
) -> Result<GraphConfig> {
    let mut tbl = json!({
        "name": name,
        "primary_key": pk,
        "columns": cols.iter().map(|(n, d)| col_spec(n, d)).collect::<Vec<_>>(),
        "source": {"type": "parquet", "paths": [path.to_str().unwrap()]}
    });
    if let Some(ct) = create_time { tbl["create_time"] = json!(ct); }
    if let Some(dv) = data_version { tbl["data_version"] = json!(dv); }
    Ok(serde_json::from_value(json!({"dataset_name": name, "num_shards": 2, "tables": [tbl]}))?)
}

fn write_parquet(path: &Path, cols: Vec<(&str, ArrayRef)>) -> Result<()> {
    let batch = RecordBatch::try_from_iter_with_nullable(cols.into_iter().map(|(n, a)| (n, a, true)))?;
    let mut w = ArrowWriter::try_new(fs::File::create(path)?, batch.schema(), None)?;
    w.write(&batch)?;
    w.close()?;
    Ok(())
}

fn write_audit_s(path: &Path, rows: &[Change<'_>]) -> Result<()> {
    write_parquet(
        path,
        vec![
            ("row_key", Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0)))),
            ("field", Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.1)))),
            ("before", Arc::new(StringArray::from(rows.iter().map(|r| r.2).collect::<Vec<_>>()))),
            ("after", Arc::new(StringArray::from(rows.iter().map(|r| r.3).collect::<Vec<_>>()))),
            ("at", Arc::new(TimestampSecondArray::from_iter_values(rows.iter().map(|r| r.4)))),
        ],
    )
}

fn audit_spec(table: &str, paths: &[&Path]) -> Result<HistorySpec> {
    let ps: Vec<&str> = paths.iter().map(|p| p.to_str().unwrap()).collect();
    HistorySpec::from_json(&json!({"tables": {table: {"audit_log": {
        "paths": ps, "key": "row_key", "column": "field",
        "old_value": "before", "new_value": "after", "changed_at": "at"
    }}}}).to_string())
}

fn unified_spec(paths: &[&Path], ignore_unknown: bool) -> Result<HistorySpec> {
    let ps: Vec<&str> = paths.iter().map(|p| p.to_str().unwrap()).collect();
    HistorySpec::from_json(&json!({"audit_log": {
        "paths": ps, "table_column": "tbl", "key": "row_key", "column": "field",
        "old_value": "before", "new_value": "after", "changed_at": "at",
        "ignore_unknown_tables": ignore_unknown
    }}).to_string())
}

fn read_user_events(paths: &[String], time_col: &str) -> Result<Vec<EventUserRow>> {
    let mut rows = Vec::new();
    for p in paths {
        for b in ParquetRecordBatchReaderBuilder::try_new(fs::File::open(p)?)?.build()? {
            let b = b?;
            let ids = b.column_by_name("id").unwrap().as_primitive::<Int64Type>();
            let ts = b.column_by_name(time_col).unwrap().as_primitive::<TimestampSecondType>();
            let names = b.column_by_name("name").unwrap().as_string::<i32>();
            let scores = b.column_by_name("score").unwrap().as_primitive::<Float64Type>();
            for i in 0..b.num_rows() {
                rows.push((
                    ids.value(i),
                    ts.value(i),
                    (!names.is_null(i)).then(|| names.value(i).to_string()),
                    (!scores.is_null(i)).then(|| scores.value(i)),
                ));
            }
        }
    }
    rows.sort_by_key(|r| (r.0, r.1));
    Ok(rows)
}

fn ingest_config(config: GraphConfig, index_dir: &Path) -> Result<()> {
    ingest_with_stats_from_source(
        config, None, index_dir.to_str().unwrap(), Dest::Local, IngestOptions::default(), None, None,
    )?;
    Ok(())
}

fn str_list(rows: &[Option<&[&str]>]) -> ArrayRef {
    let mut b = ListBuilder::new(StringBuilder::new());
    for row in rows {
        match row {
            None => b.append_null(),
            Some(items) => {
                for s in *items { b.values().append_value(s); }
                b.append(true);
            }
        }
    }
    Arc::new(b.finish())
}

#[test]
fn latest_default_temporal_forward_filled_and_diskgraph_ingest() -> Result<()> {
    let dir = TempDir::new()?;
    let (users_p, audit_p) = (dir.path().join("users.parquet"), dir.path().join("audit.parquet"));

    // Base stores Latest state: u1=(annie,9.0)@500, u2=(bob,3.0)@800, u3=(cy,3.5)@900 (unmutated)
    write_parquet(&users_p, vec![
        ("id", i64a(&[1, 2, 3])),
        ("country", stra(&["US", "UK", "DE"])),
        ("name", stra(&["annie", "bob", "cy"])),
        ("score", f64a(&[9.0, 3.0, 3.5])),
        ("signup_ts", tsa(&[500, 800, 900])),
    ])?;
    let base_before = fs::read(&users_p)?;
    write_audit_s(&audit_p, &[
        (1, "name", Some("ann"), Some("anna"), 1_000),
        (1, "score", Some("1.5"), Some("9.0"), 1_000),
        (1, "name", Some("anna"), Some("annie"), 2_000),
        (2, "score", Some("2.5"), Some("3.0"), 1_500),
    ])?;

    let cols = &[("id", "int64"), ("country", "string"), ("name", "string"), ("score", "float64"), ("signup_ts", "timestamp")];
    let config = table_cfg("users", "id", Some("signup_ts"), Some("v42"), cols, &users_p)?;
    let spec = audit_spec("users", &[&audit_p])?;

    let ff = materialize_event_tables(
        &config, &spec, &dir.path().join("ff"),
        &EventTableOptions { partitions: Some(4), ..Default::default() },
    )?;
    assert_eq!(fs::read(&users_p)?, base_before);
    assert_eq!(ff.report.status, VersionsStatus::Ok);

    let base_cols: Vec<&str> = ff.config.tables.iter().find(|t| t.name == "users").unwrap()
        .columns.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(base_cols, vec!["id", "country", "signup_ts"]);

    let ev = ff.config.tables.iter().find(|t| t.name == "users__events").unwrap();
    assert_eq!((ev.primary_key.as_deref(), ev.create_time.as_deref(), ev.data_version.as_deref()), (None, Some("at"), Some("v42")));
    assert_eq!(
        ev.fkeys[0].reverse.as_ref().and_then(|d| d.time.as_ref()).map(|t| (t.table.as_str(), t.column.as_str(), t.unit.as_str())),
        Some(("users__events", "at", "s"))
    );

    let s = &ff.report.tables["users"];
    assert_eq!((s.v0_timestamp, s.base_rows, s.changes, s.versioned_nodes, s.event_rows), (None, 3, 4, 2, 6));
    assert_eq!(read_user_events(&s.paths, "at")?, vec![
        (1, 500, Some("ann".into()), Some(1.5)),
        (1, 1_000, Some("anna".into()), Some(9.0)),
        (1, 2_000, Some("annie".into()), Some(9.0)),
        (2, 800, Some("bob".into()), Some(2.5)),
        (2, 1_500, Some("bob".into()), Some(3.0)),
        (3, 900, Some("cy".into()), Some(3.5)),
    ]);

    let index_dir = dir.path().join("index");
    ingest_config(ff.config, &index_dir)?;
    let reader = GraphIndexReader::open(&index_dir.join("index_metadata.json"), &index_dir)?;
    let (users_r, events_r) = (reader.table("users").unwrap(), reader.table("users__events").unwrap());
    let rev = reader.metadata().edge_relations.iter().find(|r| r.src_type == "users" && r.dst_type == "users__events").unwrap();
    assert!(rev.dest_sort_key.is_some() && rev.dest_sort_key_bits.is_some());

    let u1 = users_r.node_id_from_pk(&users_r.parse_pk_key("1")?)?.unwrap();
    let rel_idx = users_r.relations().iter().position(|r| r.name == rev.name).unwrap();
    let view = users_r.edges_for_node(u1)?;
    let seg = &view.relation_segments()?[rel_idx];
    assert_eq!(seg.count, 3);
    let (dec, mut scratch, mut got) = (events_r.node_data_decoder().unwrap(), RowPackDecodeScratch::default(), Vec::new());
    for chunk in seg.data.chunks(seg.layout.entry_bytes) {
        let mut buf = [0u8; 16];
        buf[..seg.layout.entry_bytes].copy_from_slice(chunk);
        let ev_view = events_r.edges_for_node((u128::from_le_bytes(buf) & (seg.layout.dst_mask as u128)) as u64)?;
        let ValueRef::Timestamp(ts) = dec.decode_column_value(ev_view.node_data()?.unwrap(), 1, &mut scratch)? else { panic!() };
        let j = events_r.decode_node_data_json(&ev_view)?.unwrap();
        got.push((ts, j["name"].as_str().unwrap().to_string(), j["score"].as_f64().unwrap()));
    }
    assert_eq!(got, vec![(2_000, "annie".into(), 9.0), (1_000, "anna".into(), 9.0), (500, "ann".into(), 1.5)]);
    Ok(())
}

#[test]
fn initial_base_state_parity_forward_filled() -> Result<()> {
    let dir = TempDir::new()?;
    let (init_p, latest_p, audit_p) = (dir.path().join("init.parquet"), dir.path().join("latest.parquet"), dir.path().join("audit.parquet"));
    write_parquet(&init_p, vec![("id", i64a(&[1, 2, 3])), ("name", stra(&["ann", "bob", "cy"])), ("score", f64a(&[1.5, 2.5, 3.5]))])?;
    write_parquet(&latest_p, vec![("id", i64a(&[1, 2, 3])), ("name", stra(&["annie", "bob", "cy"])), ("score", f64a(&[10.0, 4.0, 3.5]))])?;
    write_audit_s(&audit_p, &[
        (1, "name", Some("ann"), Some("anna"), 1_000),
        (1, "name", Some("anna"), Some("annie"), 2_000),
        (1, "score", Some("1.5"), Some("9.0"), 2_000),
        (1, "score", Some("9.0"), Some("10.0"), 3_000),
        (2, "score", Some("2.5"), Some("4.0"), 1_500),
    ])?;

    let cols = &[("id", "int64"), ("name", "string"), ("score", "float64")];
    let (cfg_i, cfg_l, spec) = (
        table_cfg("users", "id", None, None, cols, &init_p)?,
        table_cfg("users", "id", None, None, cols, &latest_p)?,
        audit_spec("users", &[&audit_p])?,
    );
    let mi = materialize_event_tables(
        &cfg_i, &spec, &dir.path().join("i_ff"),
        &EventTableOptions { base_state: EventTableBaseState::Initial, partitions: Some(3), ..Default::default() },
    )?;
    let ml = materialize_event_tables(
        &cfg_l, &spec, &dir.path().join("l_ff"),
        &EventTableOptions { base_state: EventTableBaseState::Latest, partitions: Some(3), ..Default::default() },
    )?;
    assert_eq!(read_user_events(&mi.report.tables["users"].paths, "at")?, read_user_events(&ml.report.tables["users"].paths, "at")?);
    Ok(())
}

#[test]
fn unified_multi_table_audit_log_mixed_pk_types_and_ignore_unknown() -> Result<()> {
    let dir = TempDir::new()?;
    let (users_p, items_p, audit_p) = (dir.path().join("u.parquet"), dir.path().join("i.parquet"), dir.path().join("a.parquet"));
    write_parquet(&users_p, vec![("id", i64a(&[1, 2])), ("name", stra(&["anna", "bob"]))])?;
    write_parquet(&items_p, vec![("sku", stra(&["SKU-1", "SKU-2"])), ("price", f64a(&[19.5, 5.0]))])?;
    write_parquet(&audit_p, vec![
        ("tbl", stra(&["users", "items", "ghost"])),
        ("row_key", stra(&["1", "SKU-1", "999"])),
        ("field", stra(&["name", "price", "x"])),
        ("before", stra(&["ann", "12.0", "a"])),
        ("after", stra(&["anna", "19.5", "b"])),
        ("at", tsa(&[1_000, 2_000, 3_000])),
    ])?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "unified", "num_shards": 2,
        "tables": [
            {"name": "users", "primary_key": "id", "columns": [col_spec("id", "int64"), col_spec("name", "string")], "source": {"type": "parquet", "paths": [users_p.to_str().unwrap()]}},
            {"name": "items", "primary_key": "sku", "columns": [col_spec("sku", "string"), col_spec("price", "float64")], "source": {"type": "parquet", "paths": [items_p.to_str().unwrap()]}}
        ]
    }))?;

    let strict_out = dir.path().join("strict_out");
    let err = materialize_event_tables(&config, &unified_spec(&[&audit_p], false)?, &strict_out, &EventTableOptions::default()).unwrap_err();
    assert!(err.downcast_ref::<VersionsGateError>().unwrap().0.refusals.contains_key(reasons::UNKNOWN_TABLE));
    assert!(!strict_out.exists());

    let mat = materialize_event_tables(
        &config, &unified_spec(&[&audit_p], true)?, &dir.path().join("ok_out"),
        &EventTableOptions { partitions: Some(2), ..Default::default() },
    )?;
    assert_eq!((mat.report.tables.len(), mat.report.tables["users"].event_rows, mat.report.tables["items"].event_rows), (2, 3, 3));

    let mut item_rows = Vec::new();
    for p in &mat.report.tables["items"].paths {
        for b in ParquetRecordBatchReaderBuilder::try_new(fs::File::open(p)?)?.build()? {
            let b = b?;
            let (skus, ts, prices) = (
                b.column_by_name("sku").unwrap().as_string::<i32>(),
                b.column_by_name("at").unwrap().as_primitive::<TimestampSecondType>(),
                b.column_by_name("price").unwrap().as_primitive::<Float64Type>(),
            );
            for i in 0..b.num_rows() { item_rows.push((skus.value(i).to_string(), ts.value(i), prices.value(i))); }
        }
    }
    item_rows.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    assert_eq!(item_rows, vec![("SKU-1".into(), 0, 12.0), ("SKU-1".into(), 2_000, 19.5), ("SKU-2".into(), 0, 5.0)]);
    ingest_config(mat.config, &dir.path().join("unified_index"))?;
    Ok(())
}

#[test]
fn bounded_memory_multi_run_external_sort_merge_exact_and_no_spill_leftovers() -> Result<()> {
    let dir = TempDir::new()?;
    let (users_p, audit_p, out_dir) = (dir.path().join("u.parquet"), dir.path().join("a.parquet"), dir.path().join("events"));

    // 6,000 base rows (5,000 mutated x 3 = 15,000 changes, 1,000 unmutated) -> 21,000 event rows.
    const N_BASE: i64 = 6_000;
    const N_MUT: i64 = 5_000;
    let pad = "x".repeat(64);
    let ids: Vec<i64> = (0..N_BASE).collect();
    let tags: Vec<String> = (0..N_BASE).map(|id| format!("u{id}_v{}_{pad}", if id < N_MUT { 3 } else { 0 })).collect();
    let vals: Vec<i64> = (0..N_BASE).map(|id| id * 10 + if id < N_MUT { 3 } else { 0 }).collect();
    write_parquet(&users_p, vec![("id", Arc::new(Int64Array::from(ids))), ("tag", Arc::new(StringArray::from(tags))), ("val", Arc::new(Int64Array::from(vals)))])?;

    let cap = (N_MUT * 3) as usize;
    let (mut keys, mut cols, mut old, mut new, mut ts) = (Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap));
    for step in [3i64, 1, 2] {
        for idx in 0..N_MUT {
            let id = (idx * 7919) % N_MUT;
            keys.push(id);
            cols.push(if step == 2 { "val" } else { "tag" });
            match step {
                1 => { old.push(format!("u{id}_v0_{pad}")); new.push(format!("u{id}_v1_{pad}")); }
                2 => { old.push((id * 10).to_string()); new.push((id * 10 + 3).to_string()); }
                _ => { old.push(format!("u{id}_v1_{pad}")); new.push(format!("u{id}_v3_{pad}")); }
            }
            ts.push(step * 1_000);
        }
    }
    write_parquet(&audit_p, vec![
        ("row_key", Arc::new(Int64Array::from(keys))), ("field", Arc::new(StringArray::from(cols))),
        ("before", Arc::new(StringArray::from(old))), ("after", Arc::new(StringArray::from(new))),
        ("at", Arc::new(TimestampSecondArray::from(ts))),
    ])?;

    let config = table_cfg("users", "id", None, None, &[("id", "int64"), ("tag", "string"), ("val", "int64")], &users_p)?;
    let mat = materialize_event_tables(
        &config, &audit_spec("users", &[&audit_p])?, &out_dir,
        &EventTableOptions { partitions: Some(4), mem_budget_mb: Some(1), ..Default::default() },
    )?;
    let s = &mat.report.tables["users"];
    assert_eq!((s.base_rows, s.changes, s.versioned_nodes, s.event_rows, s.paths.len()), (6_000, 15_000, 5_000, 21_000, 4));
    for e in fs::read_dir(dir.path())? {
        let n = e?.file_name().to_string_lossy().into_owned();
        assert!(!n.starts_with(".tmp") && !n.ends_with(".bin"), "leftover spill entry: {n}");
    }

    let (mut seen, mut total) = (vec![0u8; N_BASE as usize], 0u64);
    for p in &s.paths {
        for b in ParquetRecordBatchReaderBuilder::try_new(fs::File::open(p)?)?.build()? {
            let b = b?;
            let (id_c, ts_c, tag_c, val_c) = (
                b.column_by_name("id").unwrap().as_primitive::<Int64Type>(),
                b.column_by_name("at").unwrap().as_primitive::<TimestampSecondType>(),
                b.column_by_name("tag").unwrap().as_string::<i32>(),
                b.column_by_name("val").unwrap().as_primitive::<Int64Type>(),
            );
            for i in 0..b.num_rows() {
                let (id, t) = (id_c.value(i), ts_c.value(i));
                let (exp_tag, exp_val) = match t {
                    0 => (format!("u{id}_v0_{pad}"), id * 10),
                    1_000 => (format!("u{id}_v1_{pad}"), id * 10),
                    2_000 => (format!("u{id}_v1_{pad}"), id * 10 + 3),
                    3_000 => (format!("u{id}_v3_{pad}"), id * 10 + 3),
                    o => panic!("unexpected ts {o}"),
                };
                assert_eq!((tag_c.value(i), val_c.value(i)), (exp_tag.as_str(), exp_val));
                seen[id as usize] += 1;
                total += 1;
            }
        }
    }
    assert_eq!(total, 21_000);
    assert!(seen[..N_MUT as usize].iter().all(|&c| c == 4) && seen[N_MUT as usize..].iter().all(|&c| c == 1));
    Ok(())
}

#[test]
fn timeless_base_table_and_pre_1970_timestamp_guard() -> Result<()> {
    let dir = TempDir::new()?;
    let users_p = dir.path().join("users.parquet");
    write_parquet(&users_p, vec![("id", i64a(&[1, 2])), ("name", stra(&["anna", "bob"]))])?;
    let config = table_cfg("users", "id", None, None, &[("id", "int64"), ("name", "string")], &users_p)?;

    for (label, audit_ts, exp_v0) in [("pos", 1_000i64, 0i64), ("zero", 0, -1), ("neg", -500, -501)] {
        let ap = dir.path().join(format!("a_{label}.parquet"));
        write_audit_s(&ap, &[(1, "name", Some("ann"), Some("anna"), audit_ts)])?;
        let mat = materialize_event_tables(&config, &audit_spec("users", &[&ap])?, &dir.path().join(label), &EventTableOptions::default())?;
        assert_eq!(mat.report.tables["users"].v0_timestamp, Some(exp_v0));
        assert!(exp_v0 < audit_ts);
        if label == "neg" { ingest_config(mat.config, &dir.path().join("neg_index"))?; }
    }

    let floor_p = dir.path().join("floor.parquet");
    write_audit_s(&floor_p, &[(1, "name", Some("ann"), Some("anna"), i64::from(i32::MIN) + 1)])?;
    let err = materialize_event_tables(&config, &audit_spec("users", &[&floor_p])?, &dir.path().join("floor_out"), &EventTableOptions::default()).unwrap_err();
    assert!(err.to_string().contains("NaT floor"), "unexpected error: {err:#}");
    Ok(())
}

#[test]
fn full_native_arrow_dtype_roundtrip_and_ingest() -> Result<()> {
    let dir = TempDir::new()?;
    let (users_p, audit_p) = (dir.path().join("u.parquet"), dir.path().join("a.parquet"));
    let (f64_v0, f64_v1, date_v0, date_v1) = (1.000000123456789_f64, 2.000000987654321_f64, 19_675_i32, 19_681_i32);
    let (ts_v0_ns, ts_v1_ns) = (1_700_000_000_500_000_000_i64, 1_700_006_400_000_000_000_i64);

    write_parquet(&users_p, vec![
        ("id", i64a(&[1])),
        ("c_i8", Arc::new(Int8Array::from(vec![Some(-12)]))),
        ("c_i16", Arc::new(Int16Array::from(vec![Some(-3000)]))),
        ("c_i32", Arc::new(Int32Array::from(vec![Some(70_000)]))),
        ("c_i64", Arc::new(Int64Array::from(vec![Option::<i64>::None]))),
        ("c_u8", Arc::new(UInt8Array::from(vec![Some(200)]))),
        ("c_u16", Arc::new(UInt16Array::from(vec![Some(50_000)]))),
        ("c_u32", Arc::new(UInt32Array::from(vec![Some(3_000_000_000)]))),
        ("c_u64", Arc::new(UInt64Array::from(vec![Some(10_000_000_000)]))),
        ("c_f32", Arc::new(Float32Array::from(vec![Some(2.5_f32)]))),
        ("c_f64", Arc::new(Float64Array::from(vec![Some(7.5)]))),
        ("c_bool", Arc::new(BooleanArray::from(vec![Some(false)]))),
        ("c_str", Arc::new(StringArray::from(vec![Option::<&str>::None]))),
        ("c_bytes", Arc::new(BinaryArray::from_opt_vec(vec![Some(b"after".as_slice())]))),
        ("c_date", Arc::new(Date32Array::from(vec![Some(date_v1)]))),
        ("c_ts", Arc::new(TimestampNanosecondArray::from(vec![Some(ts_v1_ns)]))),
        ("c_d128", Arc::new(Decimal128Array::from(vec![Some(-50_i128)]).with_precision_and_scale(10, 2)?)),
        ("c_d256", Arc::new(Decimal256Array::from(vec![Some(i256::from_i128(98_765_432_101_234_567_890_i128))]).with_precision_and_scale(40, 2)?)),
        ("c_uuid", stra(&["00000000-0000-4000-8000-000000000001"])),
        ("c_ip", stra(&["2001:db8::1"])),
        ("c_f32a", Arc::new(ListArray::from_iter_primitive::<Float32Type, _, _>([Some(vec![Some(4.5_f32), Some(-1.25)])]))),
        ("c_f64a", Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>([Option::<Vec<Option<f64>>>::None]))),
        ("c_i64a", Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>([Some(vec![Some(5_000_000_000), Some(0)])]))),
        ("c_stra", str_list(&[Some(&["gamma"])])),
    ])?;

    write_audit_s(&audit_p, &[
        (1, "c_i8", Some("7"), Some("-12"), 1_000), (1, "c_i16", Some("1000"), Some("-3000"), 1_000),
        (1, "c_i32", Some("-5"), Some("70000"), 1_000), (1, "c_i64", Some("42"), Some("-99"), 1_000),
        (1, "c_u8", Some("1"), Some("200"), 1_000), (1, "c_u16", Some("2"), Some("50000"), 1_000),
        (1, "c_u32", Some("3"), Some("3000000000"), 1_000), (1, "c_u64", Some("4"), Some("10000000000"), 1_000),
        (1, "c_f32", Some("1.25"), Some("2.5"), 1_000), (1, "c_f64", Some("3.25"), Some("7.5"), 1_000),
        (1, "c_bool", Some("true"), None, 1_000), (1, "c_str", None, Some("vip"), 1_000),
        (1, "c_bytes", Some("before"), Some("after"), 1_000), (1, "c_date", Some("2023-11-14"), Some("2023-11-20"), 1_000),
        (1, "c_ts", Some("2023-11-14T22:13:20.5Z"), Some("2023-11-15T00:00:00Z"), 1_000),
        (1, "c_d128", Some("12.34"), Some("-0.50"), 1_000), (1, "c_d256", Some("100.25"), Some("987654321012345678.90"), 1_000),
        (1, "c_uuid", Some("6F1C2D3E-4A5B-4C6D-8E7F-8091A2B3C4D5"), Some("00000000-0000-4000-8000-000000000001"), 1_000),
        (1, "c_ip", Some("192.0.2.1"), Some("2001:db8::1"), 1_000),
        (1, "c_f32a", Some("[1.5]"), Some("[4.5, -1.25]"), 1_000),
        (1, "c_f64a", Some("[1.000000123456789]"), Some("[2.000000987654321]"), 1_000),
        (1, "c_i64a", Some("[10, -20]"), Some("[5000000000, 0]"), 1_000),
        (1, "c_stra", Some(r#"["alpha", "beta"]"#), Some(r#"["gamma"]"#), 1_000),
        (1, "c_i64", Some("-99"), None, 2_000), (1, "c_bool", None, Some("false"), 2_000),
        (1, "c_str", Some("vip"), None, 2_000), (1, "c_f64a", Some("[2.000000987654321]"), None, 2_000),
    ])?;

    let cols = &[
        ("id", "int64"), ("c_i8", "int8"), ("c_i16", "int16"), ("c_i32", "int32"), ("c_i64", "int64"),
        ("c_u8", "u_int8"), ("c_u16", "u_int16"), ("c_u32", "u_int32"), ("c_u64", "u_int64"),
        ("c_f32", "float32"), ("c_f64", "float64"), ("c_bool", "bool"), ("c_str", "string"), ("c_bytes", "bytes"),
        ("c_date", "date"), ("c_ts", "timestamp"), ("c_d128", "decimal128"), ("c_d256", "decimal256"),
        ("c_uuid", "uuid"), ("c_ip", "ip"), ("c_f32a", "float32_array"), ("c_f64a", "float64_array"),
        ("c_i64a", "int64_array"), ("c_stra", "string_array"),
    ];
    let config = table_cfg("users", "id", None, None, cols, &users_p)?;
    let mat = materialize_event_tables(&config, &audit_spec("users", &[&audit_p])?, &dir.path().join("ev"), &EventTableOptions::default())?;

    let b = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(&mat.report.tables["users"].paths[0])?)?.build()?.next().unwrap()?;
    let ts = b.column_by_name("at").unwrap().as_primitive::<TimestampSecondType>();
    let at = |t: i64| (0..b.num_rows()).find(|&i| ts.value(i) == t).unwrap();
    let (r0, r1, r2) = (at(0), at(1_000), at(2_000));

    assert_eq!((b.column_by_name("c_i8").unwrap().as_primitive::<Int8Type>().value(r0), b.column_by_name("c_i8").unwrap().as_primitive::<Int8Type>().value(r1)), (7, -12));
    assert_eq!((b.column_by_name("c_i16").unwrap().as_primitive::<Int16Type>().value(r0), b.column_by_name("c_i32").unwrap().as_primitive::<Int32Type>().value(r1)), (1000, 70_000));
    let c_i64 = b.column_by_name("c_i64").unwrap().as_primitive::<Int64Type>();
    assert_eq!((c_i64.value(r0), c_i64.value(r1), c_i64.is_null(r2)), (42, -99, true));
    assert_eq!(b.column_by_name("c_u8").unwrap().as_primitive::<UInt8Type>().value(r1), 200);
    assert_eq!(b.column_by_name("c_u16").unwrap().as_primitive::<UInt16Type>().value(r1), 50_000);
    assert_eq!(b.column_by_name("c_u32").unwrap().as_primitive::<UInt32Type>().value(r1), 3_000_000_000);
    assert_eq!(b.column_by_name("c_u64").unwrap().as_primitive::<UInt64Type>().value(r1), 10_000_000_000);
    assert_eq!((b.column_by_name("c_f32").unwrap().as_primitive::<Float32Type>().value(r0), b.column_by_name("c_f64").unwrap().as_primitive::<Float64Type>().value(r1)), (1.25, 7.5));
    let (c_bool, c_str) = (b.column_by_name("c_bool").unwrap().as_boolean(), b.column_by_name("c_str").unwrap().as_string::<i32>());
    assert_eq!((c_bool.value(r0), c_bool.is_null(r1), c_bool.value(r2)), (true, true, false));
    assert_eq!((c_str.is_null(r0), c_str.value(r1), c_str.is_null(r2)), (true, "vip", true));
    assert_eq!((b.column_by_name("c_bytes").unwrap().as_binary::<i32>().value(r0), b.column_by_name("c_bytes").unwrap().as_binary::<i32>().value(r1)), (&b"before"[..], &b"after"[..]));
    assert_eq!((b.column_by_name("c_date").unwrap().as_primitive::<Date32Type>().value(r0), b.column_by_name("c_date").unwrap().as_primitive::<Date32Type>().value(r1)), (date_v0, date_v1));
    assert_eq!((b.column_by_name("c_ts").unwrap().as_primitive::<TimestampNanosecondType>().value(r0), b.column_by_name("c_ts").unwrap().as_primitive::<TimestampNanosecondType>().value(r1)), (ts_v0_ns, ts_v1_ns));
    assert_eq!((b.column_by_name("c_d128").unwrap().as_primitive::<Decimal128Type>().value(r0), b.column_by_name("c_d128").unwrap().as_primitive::<Decimal128Type>().value(r1)), (1234, -50));
    assert_eq!(b.column_by_name("c_d256").unwrap().as_primitive::<Decimal256Type>().value(r0), i256::from_i128(10025));
    assert_eq!(b.column_by_name("c_uuid").unwrap().as_string::<i32>().value(r0), "6f1c2d3e-4a5b-4c6d-8e7f-8091a2b3c4d5");
    assert_eq!((b.column_by_name("c_ip").unwrap().as_string::<i32>().value(r0), b.column_by_name("c_ip").unwrap().as_string::<i32>().value(r1)), ("192.0.2.1", "2001:db8::1"));
    assert_eq!(b.column_by_name("c_f32a").unwrap().as_list::<i32>().value(r1).as_primitive::<Float32Type>().values(), &[4.5_f32, -1.25]);
    let c_f64a = b.column_by_name("c_f64a").unwrap().as_list::<i32>();
    assert_eq!((c_f64a.value(r0).as_primitive::<Float64Type>().values().as_ref(), c_f64a.value(r1).as_primitive::<Float64Type>().values().as_ref(), c_f64a.is_null(r2)), (&[f64_v0][..], &[f64_v1][..], true));
    let c_i64a = b.column_by_name("c_i64a").unwrap().as_list::<i32>();
    assert_eq!((c_i64a.value(r0).as_primitive::<Int64Type>().values().as_ref(), c_i64a.value(r1).as_primitive::<Int64Type>().values().as_ref()), (&[10, -20][..], &[5_000_000_000, 0][..]));
    let c_stra = b.column_by_name("c_stra").unwrap().as_list::<i32>();
    let strs = |a: ArrayRef| (0..a.len()).map(|i| a.as_string::<i32>().value(i).to_string()).collect::<Vec<_>>();
    assert_eq!((strs(c_stra.value(r0)), strs(c_stra.value(r1))), (vec!["alpha".into(), "beta".into()], vec!["gamma".into()]));

    ingest_config(mat.config, &dir.path().join("all_types_index"))?;
    Ok(())
}

#[test]
fn all_fail_closed_refusal_gates_leave_no_output_dir() -> Result<()> {
    let dir = TempDir::new()?;
    let (users_p, orders_p, dup_p) = (dir.path().join("u.parquet"), dir.path().join("o.parquet"), dir.path().join("d.parquet"));
    write_parquet(&users_p, vec![
        ("id", i64a(&[1, 2])), ("name", stra(&["anna", "bob"])), ("age", stra(&["40", "50"])),
        ("signup_ts", tsa(&[500, 600])),
        ("closed_ts", Arc::new(TimestampSecondArray::from(vec![Some(9_000), None]))),
        ("sort_ts", tsa(&[700, 800])),
    ])?;
    write_parquet(&orders_p, vec![("order_id", i64a(&[10])), ("user_id", i64a(&[1])), ("note", stra(&["ok"]))])?;
    write_parquet(&dup_p, vec![("id", i64a(&[1, 1])), ("name", stra(&["a", "b"]))])?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "refusals", "num_shards": 1,
        "tables": [
            {
                "name": "users", "primary_key": "id", "create_time": "signup_ts", "end_time": "closed_ts",
                "columns": [col_spec("id", "int64"), col_spec("name", "string"), col_spec("age", "int8"),
                            col_spec("signup_ts", "timestamp"), col_spec("closed_ts", "timestamp"), col_spec("sort_ts", "timestamp")],
                "source": {"type": "parquet", "paths": [users_p.to_str().unwrap()]}
            },
            {
                "name": "orders", "primary_key": "order_id",
                "columns": [col_spec("order_id", "int64"), col_spec("user_id", "int64"), col_spec("note", "string")],
                "fkeys": [{"src_column": "user_id", "dst_table": "users", "forward": {"time": {"table": "users", "column": "sort_ts", "unit": "s"}}}],
                "source": {"type": "parquet", "paths": [orders_p.to_str().unwrap()]}
            }
        ]
    }))?;

    let check = |label: &str, cfg: &GraphConfig, spec: &HistorySpec, opts: &EventTableOptions, expected: &str| {
        let out = dir.path().join(format!("out_{label}"));
        let err = materialize_event_tables(cfg, spec, &out, opts).unwrap_err();
        let gate = err.downcast_ref::<VersionsGateError>().unwrap_or_else(|| panic!("{label}: got {err:#}"));
        assert_eq!(gate.0.status, VersionsStatus::Refused);
        assert!(gate.0.refusals.contains_key(expected), "{label}: got {:?}", gate.0.refusals.keys().collect::<Vec<_>>());
        assert!(!out.exists(), "{label}: output dir must not exist");
    };

    let valid_p = dir.path().join("valid.parquet");
    write_audit_s(&valid_p, &[(1, "name", Some("ann"), Some("anna"), 1_000)])?;
    let def = EventTableOptions::default();

    check("unknown_table", &config, &audit_spec("accounts", &[&valid_p])?, &def, reasons::UNKNOWN_TABLE);
    let snap = HistorySpec::from_json(&json!({"tables": {"users": {"snapshots": {"paths": ["s.parquet"], "snapshot_time": "ts"}}}}).to_string())?;
    check("snapshot_spec", &config, &snap, &def, reasons::SNAPSHOT_SPEC);

    let cases: Vec<(&str, &str, Vec<Change<'_>>, EventTableBaseState, &str)> = vec![
        ("new_row", "users", vec![(99, "name", Some("x"), Some("y"), 1_000)], EventTableBaseState::Latest, reasons::NEW_ROW),
        ("new_column", "users", vec![(1, "ghost", Some("a"), Some("b"), 1_000)], EventTableBaseState::Latest, reasons::NEW_COLUMN),
        ("primary_key", "users", vec![(1, "id", Some("1"), Some("2"), 1_000)], EventTableBaseState::Latest, reasons::PRIMARY_KEY),
        ("foreign_key", "orders", vec![(10, "user_id", Some("1"), Some("2"), 1_000)], EventTableBaseState::Latest, reasons::FOREIGN_KEY),
        ("create_time", "users", vec![(1, "signup_ts", Some("500"), Some("501"), 1_000)], EventTableBaseState::Latest, reasons::CREATE_TIME),
        ("end_time", "users", vec![(1, "closed_ts", Some("9000"), Some("9001"), 1_000)], EventTableBaseState::Latest, reasons::END_TIME),
        ("edge_sort_key", "users", vec![(1, "sort_ts", Some("700"), Some("701"), 1_000)], EventTableBaseState::Latest, reasons::EDGE_SORT_KEY),
        ("not_after_create", "users", vec![(1, "name", Some("ann"), Some("anna"), 500)], EventTableBaseState::Latest, reasons::NOT_AFTER_CREATE_TIME),
        ("dup_cell_time", "users", vec![(1, "name", Some("ann"), Some("a1"), 1_000), (1, "name", Some("a1"), Some("anna"), 1_000)], EventTableBaseState::Latest, reasons::DUPLICATE_CELL_TIME),
        ("mismatch_latest", "users", vec![(1, "name", Some("ann"), Some("wrong"), 1_000)], EventTableBaseState::Latest, reasons::LAST_VALUE_MISMATCH),
        ("midchain_mismatch_latest", "users", vec![(1, "name", Some("ann"), Some("mid_bad"), 1_000), (1, "name", Some("mid_ok"), Some("anna"), 2_000)], EventTableBaseState::Latest, reasons::OLD_VALUE_MISMATCH),
        ("mismatch_initial", "users", vec![(1, "name", Some("wrong"), Some("anna"), 1_000)], EventTableBaseState::Initial, reasons::OLD_VALUE_MISMATCH),
        ("unparsable_i8", "users", vec![(1, "age", Some("300"), Some("40"), 1_000)], EventTableBaseState::Latest, reasons::UNPARSABLE),
    ];
    for (label, tbl, rows, base_state, expected) in cases {
        let p = dir.path().join(format!("a_{label}.parquet"));
        write_audit_s(&p, &rows)?;
        check(label, &config, &audit_spec(tbl, &[&p])?, &EventTableOptions { base_state, ..Default::default() }, expected);
    }

    // Sub-tick NOT_AFTER_CREATE_TIME (500.200s < 500.500s) vs next-tick accept (501.000s)
    let ms_u = dir.path().join("ms_u.parquet");
    write_parquet(&ms_u, vec![("id", i64a(&[1])), ("name", stra(&["anna"])), ("signup_ts", Arc::new(TimestampMillisecondArray::from(vec![500_500])))])?;
    let ms_cfg = table_cfg("users", "id", Some("signup_ts"), None, &[("id", "int64"), ("name", "string"), ("signup_ts", "timestamp")], &ms_u)?;
    let write_ms = |p: &Path, ms: i64| write_parquet(p, vec![
        ("row_key", i64a(&[1])), ("field", stra(&["name"])), ("before", stra(&["ann"])), ("after", stra(&["anna"])),
        ("at", Arc::new(TimestampMillisecondArray::from(vec![ms]))),
    ]);
    let (sub_p, next_p) = (dir.path().join("sub.parquet"), dir.path().join("next.parquet"));
    write_ms(&sub_p, 500_200)?;
    check("subtick", &ms_cfg, &audit_spec("users", &[&sub_p])?, &def, reasons::NOT_AFTER_CREATE_TIME);
    write_ms(&next_p, 501_000)?;
    assert_eq!(materialize_event_tables(&ms_cfg, &audit_spec("users", &[&next_p])?, &dir.path().join("ok_ms"), &def)?.report.tables["users"].event_rows, 2);

    let bad_ts = dir.path().join("bad_ts.parquet");
    write_parquet(&bad_ts, vec![("row_key", i64a(&[1])), ("field", stra(&["name"])), ("before", stra(&["ann"])), ("after", stra(&["anna"])), ("at", stra(&["not-a-ts"]))])?;
    check("bad_ts", &config, &audit_spec("users", &[&bad_ts])?, &def, reasons::UNPARSABLE);

    let dup_cfg = table_cfg("users", "id", None, None, &[("id", "int64"), ("name", "string")], &dup_p)?;
    check("dup_pks", &dup_cfg, &audit_spec("users", &[&valid_p])?, &def, reasons::DUPLICATE_PKS);
    Ok(())
}

#[test]
fn empty_inputs_source_alias_time_collision_and_data_version() -> Result<()> {
    let dir = TempDir::new()?;
    let (users_p, empty_b, empty_a, audit_p) = (
        dir.path().join("u.parquet"), dir.path().join("eb.parquet"), dir.path().join("ea.parquet"), dir.path().join("a.parquet"),
    );
    write_parquet(&users_p, vec![("raw_id", i64a(&[1, 2])), ("raw_at", stra(&["office", "work"]))])?;
    write_parquet(&empty_b, vec![("raw_id", i64a(&[])), ("raw_at", stra(&[]))])?;
    write_audit_s(&empty_a, &[])?;
    write_audit_s(&audit_p, &[(1, "at", Some("home"), Some("office"), 1_000)])?;

    let cfg = |p: &Path| -> Result<GraphConfig> {
        Ok(serde_json::from_value(json!({
            "dataset_name": "edge", "num_shards": 1,
            "tables": [{
                "name": "users", "primary_key": "id", "data_version": "dv7",
                "columns": [
                    {"name": "id", "source_name": "raw_id", "ingested_dtype": "int64"},
                    {"name": "at", "source_name": "raw_at", "ingested_dtype": "string"}
                ],
                "source": {"type": "parquet", "paths": [p.to_str().unwrap()]}
            }]
        }))?)
    };

    let noop = materialize_event_tables(&cfg(&users_p)?, &audit_spec("users", &[&empty_a])?, &dir.path().join("noop"), &EventTableOptions::default())?;
    assert_eq!((noop.report.status, noop.report.tables.len(), noop.config.tables.len()), (VersionsStatus::Ok, 0, 1));

    let orphan_out = dir.path().join("orphan");
    let err = materialize_event_tables(
        &cfg(&empty_b)?, &audit_spec("users", &[&audit_p])?, &orphan_out,
        &EventTableOptions { partitions: Some(4), ..Default::default() },
    ).unwrap_err();
    assert!(err.downcast_ref::<VersionsGateError>().unwrap().0.refusals.contains_key(reasons::NEW_ROW));
    assert!(!orphan_out.exists());

    let mat = materialize_event_tables(&cfg(&users_p)?, &audit_spec("users", &[&audit_p])?, &dir.path().join("alias"), &EventTableOptions::default())?;
    let ev = mat.config.tables.iter().find(|t| t.name == "users__events").unwrap();
    assert_eq!((ev.create_time.as_deref(), ev.data_version.as_deref()), (Some("__changed_at"), Some("dv7")));
    assert_eq!(ev.columns.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), vec!["id", "__changed_at", "at"]);
    ingest_config(mat.config, &dir.path().join("alias_index"))?;
    Ok(())
}

#[test]
fn subtick_clock_alignment_float16_utf8view_unified_rejection_and_consistency() -> Result<()> {
    let dir = TempDir::new()?;

    // 1. Sub-tick clock alignment: create_time=500.500s, change=500.800s on Seconds clock -> v0=500, event=501.
    let sub_u = dir.path().join("sub_u.parquet");
    let sub_a = dir.path().join("sub_a.parquet");
    write_parquet(&sub_u, vec![
        ("id", i64a(&[1])),
        ("name", stra(&["anna"])),
        ("signup_ts", Arc::new(TimestampMillisecondArray::from(vec![500_500]))),
    ])?;
    write_parquet(&sub_a, vec![
        ("row_key", i64a(&[1])),
        ("field", stra(&["name"])),
        ("before", stra(&["ann"])),
        ("after", stra(&["anna"])),
        ("at", Arc::new(TimestampMillisecondArray::from(vec![500_800]))),
    ])?;
    let sub_cfg = table_cfg(
        "users", "id", Some("signup_ts"), None,
        &[("id", "int64"), ("name", "string"), ("signup_ts", "timestamp")], &sub_u,
    )?;
    let sub_mat = materialize_event_tables(&sub_cfg, &audit_spec("users", &[&sub_a])?, &dir.path().join("sub_out"), &EventTableOptions::default())?;
    let sub_summary = &sub_mat.report.tables["users"];
    assert_eq!(sub_summary.timestamp_unit, "s");
    let b = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(&sub_summary.paths[0])?)?.build()?.next().unwrap()?;
    let ts_col = b.column_by_name("at").unwrap().as_primitive::<TimestampSecondType>();
    let name_col = b.column_by_name("name").unwrap().as_string::<i32>();
    let mut rows: Vec<(i64, String)> = (0..b.num_rows()).map(|i| (ts_col.value(i), name_col.value(i).to_string())).collect();
    rows.sort_by_key(|r| r.0);
    assert_eq!(rows, vec![(500, "ann".into()), (501, "anna".into())]);

    // 2. Float16Array quantization + Utf8View audit timestamp
    let f16_u = dir.path().join("f16_u.parquet");
    let f16_a = dir.path().join("f16_a.parquet");
    let q = |v: f32| half::f16::from_f32(v).to_f32();
    write_parquet(&f16_u, vec![
        ("id", i64a(&[1])),
        ("emb", Arc::new(ListArray::from_iter_primitive::<Float16Type, _, _>([Some(vec![Some(half::f16::from_f32(0.1)), Some(half::f16::from_f32(0.3))])]))),
    ])?;
    write_parquet(&f16_a, vec![
        ("row_key", i64a(&[1])),
        ("field", stra(&["emb"])),
        ("before", stra(&["[0.2, 0.7]"])),
        ("after", stra(&["[0.1, 0.3]"])),
        ("at", Arc::new(StringViewArray::from(vec!["1970-01-01T00:16:40Z"]))),
    ])?;
    let f16_cfg = table_cfg("users", "id", None, None, &[("id", "int64"), ("emb", "float16_array")], &f16_u)?;
    let f16_mat = materialize_event_tables(&f16_cfg, &audit_spec("users", &[&f16_a])?, &dir.path().join("f16_out"), &EventTableOptions::default())?;
    let fb = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(&f16_mat.report.tables["users"].paths[0])?)?.build()?.next().unwrap()?;
    let fts = fb.column_by_name("at").unwrap().as_primitive::<TimestampSecondType>();
    let femb = fb.column_by_name("emb").unwrap().as_list::<i32>();
    let r0 = (0..fb.num_rows()).find(|&i| fts.value(i) == 0).unwrap();
    let r1 = (0..fb.num_rows()).find(|&i| fts.value(i) == 1_000).unwrap();
    assert_eq!(femb.value(r0).as_primitive::<Float32Type>().values().as_ref(), &[q(0.2), q(0.7)]);
    assert_eq!(femb.value(r1).as_primitive::<Float32Type>().values().as_ref(), &[q(0.1), q(0.3)]);

    // 3. Unified audit_log rejected by versions mode (precheck_history & read_and_gate)
    let uni_a = dir.path().join("uni_a.parquet");
    write_parquet(&uni_a, vec![
        ("tbl", stra(&["ghost", "ghost", "ghost"])),
        ("row_key", stra(&["1", "2", "3"])),
        ("field", stra(&["name", "name", "name"])),
        ("before", stra(&["a", "b", "c"])),
        ("after", stra(&["x", "y", "z"])),
        ("at", tsa(&[1_000, 2_000, 3_000])),
    ])?;
    let uni_spec = unified_spec(&[&uni_a], false)?;
    assert!(precheck_history(&sub_cfg, &uni_spec).unwrap_err().to_string().contains("event_table mode"));
    assert!(read_and_gate(dir.path(), &uni_spec).unwrap_err().to_string().contains("event_table mode"));

    // 4. Unified unknown-table refusal counts per row (3 rows -> count == 3)
    let uni_err = materialize_event_tables(&sub_cfg, &uni_spec, &dir.path().join("uni_out"), &EventTableOptions::default()).unwrap_err();
    let uni_gate = uni_err.downcast_ref::<VersionsGateError>().unwrap();
    assert_eq!(uni_gate.0.refusals[reasons::UNKNOWN_TABLE].count, 3);

    // 5. Unparsable base PK records reasons::UNPARSABLE refusal (consistent with null PK)
    let bad_pk_u = dir.path().join("bad_pk_u.parquet");
    let bad_pk_a = dir.path().join("bad_pk_a.parquet");
    write_parquet(&bad_pk_u, vec![("id", stra(&["1", "not-an-int"])), ("name", stra(&["anna", "bob"]))])?;
    write_audit_s(&bad_pk_a, &[(1, "name", Some("ann"), Some("anna"), 1_000)])?;
    let bad_pk_cfg = table_cfg("users", "id", None, None, &[("id", "int64"), ("name", "string")], &bad_pk_u)?;
    let bad_pk_err = materialize_event_tables(&bad_pk_cfg, &audit_spec("users", &[&bad_pk_a])?, &dir.path().join("bad_pk_out"), &EventTableOptions::default()).unwrap_err();
    let bad_pk_gate = bad_pk_err.downcast_ref::<VersionsGateError>().unwrap();
    assert_eq!(bad_pk_gate.0.refusals[reasons::UNPARSABLE].count, 1);

    Ok(())
}

#[test]
fn mutable_foreign_key_opt_in_migrates_fk_and_ingests() -> Result<()> {
    let dir = TempDir::new()?;
    let (groups_p, users_p, tickets_p, audit_p) = (
        dir.path().join("groups.parquet"),
        dir.path().join("users.parquet"),
        dir.path().join("tickets.parquet"),
        dir.path().join("audit.parquet"),
    );
    write_parquet(&groups_p, vec![("id", i64a(&[10, 20])), ("name", stra(&["Group A", "Group B"]))])?;
    write_parquet(&users_p, vec![("id", i64a(&[100])), ("name", stra(&["alice"]))])?;
    write_parquet(&tickets_p, vec![
        ("id", i64a(&[1, 2])),
        ("created_at", tsa(&[500, 600])),
        ("requester_id", i64a(&[100, 100])),
        ("assignment_group", i64a(&[20, 10])),
        ("title", stra(&["t1", "t2"])),
    ])?;
    write_audit_s(&audit_p, &[(1, "assignment_group", Some("10"), Some("20"), 1_000)])?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "mutable_fk",
        "num_shards": 2,
        "tables": [
            {
                "name": "groups", "primary_key": "id",
                "columns": [col_spec("id", "int64"), col_spec("name", "string")],
                "source": {"type": "parquet", "paths": [groups_p.to_str().unwrap()]}
            },
            {
                "name": "users", "primary_key": "id",
                "columns": [col_spec("id", "int64"), col_spec("name", "string")],
                "source": {"type": "parquet", "paths": [users_p.to_str().unwrap()]}
            },
            {
                "name": "tickets", "primary_key": "id", "create_time": "created_at",
                "columns": [
                    col_spec("id", "int64"), col_spec("created_at", "timestamp"),
                    col_spec("requester_id", "int64"), col_spec("assignment_group", "int64"),
                    col_spec("title", "string")
                ],
                "fkeys": [
                    {"src_column": "requester_id", "dst_table": "users"},
                    {
                        "src_column": "assignment_group", "dst_table": "groups",
                        "reverse": {"time": {"table": "tickets", "column": "created_at", "unit": "s"}}
                    }
                ],
                "source": {"type": "parquet", "paths": [tickets_p.to_str().unwrap()]}
            }
        ]
    }))?;
    let spec = audit_spec("tickets", &[&audit_p])?;

    // Refused by default (allow_mutable_fkeys = false).
    let refused_out = dir.path().join("refused");
    let err = materialize_event_tables(&config, &spec, &refused_out, &EventTableOptions::default()).unwrap_err();
    assert!(err.downcast_ref::<VersionsGateError>().unwrap().0.refusals.contains_key(reasons::FOREIGN_KEY));
    assert!(!refused_out.exists());

    // Succeeds when allow_mutable_fkeys = true, migrates assignment_group FK to tickets__events.
    let mat = materialize_event_tables(
        &config,
        &spec,
        &dir.path().join("ok"),
        &EventTableOptions { allow_mutable_fkeys: true, partitions: Some(2), ..Default::default() },
    )?;
    let tickets_tbl = mat.config.tables.iter().find(|t| t.name == "tickets").unwrap();
    assert_eq!(
        tickets_tbl.columns.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        vec!["id", "created_at", "requester_id", "title"]
    );
    assert_eq!(tickets_tbl.fkeys.len(), 1);
    assert_eq!(tickets_tbl.fkeys[0].src_column, "requester_id");

    let ev_tbl = mat.config.tables.iter().find(|t| t.name == "tickets__events").unwrap();
    assert_eq!(ev_tbl.fkeys.len(), 2);
    let moved = ev_tbl.fkeys.iter().find(|fk| fk.src_column == "assignment_group").unwrap();
    assert_eq!(moved.dst_table, "groups");
    assert_eq!(
        moved.reverse.as_ref().and_then(|d| d.time.as_ref()).map(|t| (t.table.as_str(), t.column.as_str(), t.unit.as_str())),
        Some(("tickets__events", "at", "s"))
    );

    let index_dir = dir.path().join("index");
    ingest_config(mat.config, &index_dir)?;
    let reader = GraphIndexReader::open(&index_dir.join("index_metadata.json"), &index_dir)?;
    assert!(reader.metadata().edge_relations.iter().any(|r| r.src_type == "tickets__events" && r.dst_type == "groups"));
    assert!(reader.metadata().edge_relations.iter().any(|r| r.src_type == "tickets" && r.dst_type == "tickets__events"));
    Ok(())
}

#[test]
fn per_table_shared_log_routing_isolates_unrelated_tables() -> Result<()> {
    let dir = TempDir::new()?;
    let (users_p, items_p, log_a, log_b) = (
        dir.path().join("users.parquet"),
        dir.path().join("items.parquet"),
        dir.path().join("log_a.parquet"),
        dir.path().join("log_b.parquet"),
    );
    write_parquet(&users_p, vec![("id", i64a(&[1])), ("name", stra(&["anna"]))])?;
    write_parquet(&items_p, vec![("id", i64a(&[10])), ("price", f64a(&[25.0]))])?;
    // log_a is mapped ONLY to `users`, but also contains a bogus row with tbl == "items".
    write_parquet(&log_a, vec![
        ("tbl", stra(&["users", "items"])),
        ("row_key", i64a(&[1, 999])),
        ("field", stra(&["name", "price"])),
        ("before", stra(&["ann", "1.0"])),
        ("after", stra(&["anna", "999.0"])),
        ("at", tsa(&[1_000, 1_500])),
    ])?;
    write_parquet(&log_b, vec![
        ("tbl", stra(&["items"])),
        ("row_key", i64a(&[10])),
        ("field", stra(&["price"])),
        ("before", stra(&["10.0"])),
        ("after", stra(&["25.0"])),
        ("at", tsa(&[2_000])),
    ])?;

    let config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "isolated_logs", "num_shards": 2,
        "tables": [
            {"name": "users", "primary_key": "id", "columns": [col_spec("id", "int64"), col_spec("name", "string")], "source": {"type": "parquet", "paths": [users_p.to_str().unwrap()]}},
            {"name": "items", "primary_key": "id", "columns": [col_spec("id", "int64"), col_spec("price", "float64")], "source": {"type": "parquet", "paths": [items_p.to_str().unwrap()]}}
        ]
    }))?;
    let spec = HistorySpec::from_json(&json!({
        "tables": {
            "users": {"audit_log": {"paths": [log_a.to_str().unwrap()], "table": "tbl", "key": "row_key", "column": "field", "old_value": "before", "new_value": "after", "changed_at": "at"}},
            "items": {"audit_log": {"paths": [log_b.to_str().unwrap()], "table": "tbl", "key": "row_key", "column": "field", "old_value": "before", "new_value": "after", "changed_at": "at"}}
        }
    }).to_string())?;

    let mat = materialize_event_tables(&config, &spec, &dir.path().join("out"), &EventTableOptions::default())?;
    assert_eq!(mat.report.tables["users"].changes, 1);
    assert_eq!(mat.report.tables["items"].changes, 1);
    assert_eq!(mat.report.tables["items"].event_rows, 2);
    Ok(())
}

#[test]
fn decimal_backed_non_decimal_and_pipe_multicategorical_roundtrip() -> Result<()> {
    let dir = TempDir::new()?;
    let (users_p, audit_p) = (dir.path().join("u.parquet"), dir.path().join("a.parquet"));
    write_parquet(&users_p, vec![
        ("id", i64a(&[1])),
        ("amount", Arc::new(Decimal128Array::from(vec![Some(250_i128)]).with_precision_and_scale(10, 2)?)),
        ("tags", stra(&["x|y"])),
    ])?;
    write_audit_s(&audit_p, &[
        (1, "amount", Some("1.5"), Some("2.5"), 1_000),
        (1, "tags", Some("a|b"), Some("x|y"), 1_000),
    ])?;

    let mut config: GraphConfig = serde_json::from_value(json!({
        "dataset_name": "dec_and_multicat", "num_shards": 2,
        "tables": [{
            "name": "users", "primary_key": "id",
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "amount", "ingested_dtype": "float64", "source_dtype": "Decimal128(10, 2)", "precision": 10, "scale": 2},
                {"name": "tags", "ingested_dtype": "string", "semantic_type": "multicategorical", "multicategorical_delimiter": "|"}
            ],
            "source": {"type": "parquet", "paths": [users_p.to_str().unwrap()]}
        }]
    }))?;
    config.normalize_multicat_pseudo_list();
    config.validate()?;

    let mat = materialize_event_tables(
        &config, &audit_spec("users", &[&audit_p])?, &dir.path().join("ev"), &EventTableOptions::default(),
    )?;
    let ev = mat.config.tables.iter().find(|t| t.name == "users__events").unwrap();
    let amount_col = ev.columns.iter().find(|c| c.name == "amount").unwrap();
    assert_eq!((amount_col.precision, amount_col.scale), (None, None));
    let tags_col = ev.columns.iter().find(|c| c.name == "tags").unwrap();
    assert_eq!(tags_col.multicategorical_delimiter, None);

    let b = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(&mat.report.tables["users"].paths[0])?)?.build()?.next().unwrap()?;
    let ts = b.column_by_name("at").unwrap().as_primitive::<TimestampSecondType>();
    let tags = b.column_by_name("tags").unwrap().as_list::<i32>();
    let strs = |r: usize| {
        let a = tags.value(r);
        (0..a.len()).map(|i| a.as_string::<i32>().value(i).to_string()).collect::<Vec<_>>()
    };
    let r0 = (0..b.num_rows()).find(|&i| ts.value(i) == 0).unwrap();
    let r1 = (0..b.num_rows()).find(|&i| ts.value(i) == 1_000).unwrap();
    assert_eq!((strs(r0), strs(r1)), (vec!["a".into(), "b".into()], vec!["x".into(), "y".into()]));

    ingest_config(mat.config, &dir.path().join("idx"))?;
    Ok(())
}

#[test]
fn mutable_fk_safety_table_weight_and_self_fk_rewrite() -> Result<()> {
    let dir = TempDir::new()?;
    let (groups_p, tickets_p) = (dir.path().join("groups.parquet"), dir.path().join("tickets.parquet"));
    write_parquet(&groups_p, vec![("id", i64a(&[10, 20])), ("name", stra(&["A", "B"]))])?;
    write_parquet(&tickets_p, vec![
        ("id", i64a(&[1, 2])),
        ("created_at", tsa(&[500, 600])),
        ("updated_at", tsa(&[700, 800])),
        ("w", f64a(&[1.0, 2.0])),
        ("group_id", i64a(&[20, 10])),
        ("parent_id", i64a(&[2, 1])),
    ])?;

    let audit_w = dir.path().join("a_w.parquet");
    let audit_g = dir.path().join("a_g.parquet");
    let audit_self = dir.path().join("a_self.parquet");
    write_audit_s(&audit_w, &[(1, "w", Some("0.5"), Some("1.0"), 1_000)])?;
    write_audit_s(&audit_g, &[(1, "group_id", Some("10"), Some("20"), 1_000)])?;
    write_audit_s(&audit_self, &[(1, "parent_id", Some("1"), Some("2"), 1_000)])?;

    let mk_cfg = |fkeys: Value, weight: Option<&str>| -> Result<GraphConfig> {
        let mut tbl = json!({
            "name": "tickets", "primary_key": "id", "create_time": "created_at",
            "columns": [
                col_spec("id", "int64"), col_spec("created_at", "timestamp"),
                col_spec("updated_at", "timestamp"), col_spec("w", "float64"),
                col_spec("group_id", "int64"), col_spec("parent_id", "int64")
            ],
            "fkeys": fkeys,
            "source": {"type": "parquet", "paths": [tickets_p.to_str().unwrap()]}
        });
        if let Some(w) = weight { tbl["weight"] = json!(w); }
        Ok(serde_json::from_value(json!({
            "dataset_name": "fk_safety", "num_shards": 2,
            "tables": [
                {"name": "groups", "primary_key": "id", "columns": [col_spec("id", "int64"), col_spec("name", "string")], "source": {"type": "parquet", "paths": [groups_p.to_str().unwrap()]}},
                tbl
            ]
        }))?)
    };

    let allow = EventTableOptions { allow_mutable_fkeys: true, ..Default::default() };

    // 1. table.weight column is protected as immutable.
    let err_w = materialize_event_tables(&mk_cfg(json!([]), Some("w"))?, &audit_spec("tickets", &[&audit_w])?, &dir.path().join("o_w"), &allow).unwrap_err();
    assert!(err_w.downcast_ref::<VersionsGateError>().unwrap().0.refusals.contains_key(reasons::EDGE_SORT_KEY));

    // 2. Mutable FK whose DirectionSpec references a non-create_time base column is refused.
    let bad_time_fk = json!([{
        "src_column": "group_id", "dst_table": "groups",
        "reverse": {"time": {"table": "tickets", "column": "updated_at", "unit": "s"}}
    }]);
    let err_t = materialize_event_tables(&mk_cfg(bad_time_fk, None)?, &audit_spec("tickets", &[&audit_g])?, &dir.path().join("o_t"), &allow).unwrap_err();
    assert!(err_t.downcast_ref::<VersionsGateError>().unwrap().0.refusals.contains_key(reasons::FOREIGN_KEY));

    // 3. Mutable FK whose DirectionSpec references a base weight expression is refused.
    let bad_weight_fk = json!([{
        "src_column": "group_id", "dst_table": "groups",
        "reverse": {"weight": {"table": "tickets", "expr": "w", "dtype": "float32"}}
    }]);
    let err_wt = materialize_event_tables(&mk_cfg(bad_weight_fk, None)?, &audit_spec("tickets", &[&audit_g])?, &dir.path().join("o_wt"), &allow).unwrap_err();
    assert!(err_wt.downcast_ref::<VersionsGateError>().unwrap().0.refusals.contains_key(reasons::FOREIGN_KEY));

    // 4. Self-FK keeps forward.time pointing to base table while rewriting reverse.time to event table.
    let self_fk = json!([{
        "src_column": "parent_id", "dst_table": "tickets",
        "forward": {"time": {"table": "tickets", "column": "created_at", "unit": "s"}},
        "reverse": {"time": {"table": "tickets", "column": "created_at", "unit": "s"}}
    }]);
    let mat = materialize_event_tables(&mk_cfg(self_fk, None)?, &audit_spec("tickets", &[&audit_self])?, &dir.path().join("o_self"), &allow)?;
    let ev = mat.config.tables.iter().find(|t| t.name == "tickets__events").unwrap();
    let moved = ev.fkeys.iter().find(|fk| fk.src_column == "parent_id").unwrap();
    assert_eq!(
        moved.forward.as_ref().and_then(|d| d.time.as_ref()).map(|t| (t.table.as_str(), t.column.as_str())),
        Some(("tickets", "created_at"))
    );
    assert_eq!(
        moved.reverse.as_ref().and_then(|d| d.time.as_ref()).map(|t| (t.table.as_str(), t.column.as_str())),
        Some(("tickets__events", "at"))
    );
    ingest_config(mat.config, &dir.path().join("idx_self"))?;
    Ok(())
}

#[test]
fn option_validation_and_create_time_skips_timeless_v0_guard() -> Result<()> {
    let dir = TempDir::new()?;
    let (users_p, audit_p) = (dir.path().join("u.parquet"), dir.path().join("a.parquet"));
    let floor = i64::from(i32::MIN) + 1;
    write_parquet(&users_p, vec![
        ("id", i64a(&[1])),
        ("name", stra(&["anna"])),
        ("signup_ts", tsa(&[floor - 1])),
    ])?;
    write_audit_s(&audit_p, &[(1, "name", Some("ann"), Some("anna"), floor)])?;
    let cfg = table_cfg(
        "users", "id", Some("signup_ts"), None,
        &[("id", "int64"), ("name", "string"), ("signup_ts", "timestamp")], &users_p,
    )?;
    let spec = audit_spec("users", &[&audit_p])?;

    for (label, opts) in [
        ("zero_parts", EventTableOptions { partitions: Some(0), ..Default::default() }),
        ("zero_mem", EventTableOptions { mem_budget_mb: Some(0), ..Default::default() }),
        ("empty_suffix", EventTableOptions { table_suffix: "   ".into(), ..Default::default() }),
    ] {
        let out = dir.path().join(label);
        assert!(materialize_event_tables(&cfg, &spec, &out, &opts).is_err(), "{label} should fail");
        assert!(!out.exists(), "{label} should not create output_dir");
    }

    // With create_time present, audit tick at Seconds NaT floor succeeds (timeless v0 guard skipped).
    let mat = materialize_event_tables(&cfg, &spec, &dir.path().join("ok_floor"), &EventTableOptions::default())?;
    assert_eq!(mat.report.tables["users"].v0_timestamp, None);
    assert_eq!(mat.report.tables["users"].event_rows, 2);
    Ok(())
}

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import diskgraph
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

UNKNOWN_TABLE = "the index has no node table with this name"
UNKNOWN_TABLE_IN_AUDIT = (
    "an audit row names a table not in the history spec; "
    "fix the table name or set ignore_unknown_tables=true"
)
TOO_MANY_VERSIONS_PER_NODE = (
    "a node exceeds max_versions_per_node; "
    "raise or unset max_versions_per_node on Graph.snapshot/build_versions to allow more versions"
)
NEW_ROW = "a key with no base row"
NAMES = ["annie", "bob", "cyd", "di", "ed", "flo", "gus", "hal", "ivy", "jo", "kim", "lu"]
SCORES = [1.5, 3.0, 3.5, 5.0, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5]
CHANGES = [
    (1, "name", "ann", "anna", 1_000),
    (2, "score", "2.5", "3.0", 1_000),
    (1, "name", "anna", "annie", 2_000),
    (3, "name", "cy", "cyd", 1_500),
]
REPLACED = {"ann": 1, "anna": 1, "cy": 1}
ROLES = {"key": "row_key", "column": "field", "old_value": "before", "new_value": "after",
         "changed_at": "at"}
SNAPSHOTS = {"snapshots": {"paths": ["snapshots.parquet"], "snapshot_time": "snapshot_ts"}}


@pytest.fixture(scope="module")
def users(tmp_path_factory):
    path = tmp_path_factory.mktemp("versions") / "users.parquet"
    pq.write_table(pa.table({"id": list(range(1, 13)), "name": NAMES, "score": SCORES}), path)
    return path


@pytest.fixture
def index(users, tmp_path):
    diskgraph.ingest(config(users), str(tmp_path / "index"))
    return tmp_path / "index"


def config(users, primary_key="id"):
    return json.dumps({
        "dataset_name": "versions",
        "num_shards": 2,
        "tables": [{
            "name": "users",
            "primary_key": primary_key,
            "columns": [
                {"name": "id", "ingested_dtype": "int64"},
                {"name": "name", "ingested_dtype": "string", "semantic_type": "categorical"},
                {"name": "score", "ingested_dtype": "float64"},
            ],
            "source": {"type": "parquet", "paths": [str(users)]},
        }],
    })


def history(path, changes, table="users"):
    keys, columns, old, new, at = (list(values) for values in zip(*changes))
    pq.write_table(
        pa.table({
            "row_key": pa.array(keys, pa.int64()),
            "field": columns,
            "before": old,
            "after": new,
            "at": pa.array(at, pa.timestamp("s")),
        }),
        path,
    )
    return json.dumps({"tables": {table: {"audit_log": {"paths": [str(path)], **ROLES}}}})


def refusal(error):
    first, report = str(error.value).split("\n", 1)
    return first, json.loads(report)


def build_id(index):
    return json.loads(diskgraph.read_index_metadata(str(index)))["index_build_id"]


def manifest(index):
    return json.loads((index / "versions" / "manifest.json").read_text())


def sidecar_files(index):
    return {p: p.read_bytes() for p in (index / "versions").rglob("*") if p.is_file()}


def contents(root):
    run_files = {"index_metadata.json", "index_metadata.v2.json", "ingest_stats.json", "manifest.json"}
    return {
        p.relative_to(root): None if p.is_dir() or p.name in run_files else p.read_bytes()
        for p in root.rglob("*")
    }


def write_shared_audit(path, rows):
    tbls, keys, columns, old, new, at = (list(values) for values in zip(*rows))
    pq.write_table(
        pa.table({
            "tbl": pa.array(tbls, pa.string()),
            "row_key": pa.array(keys, pa.int64()),
            "field": pa.array(columns, pa.string()),
            "before": pa.array(old, pa.string()),
            "after": pa.array(new, pa.string()),
            "at": pa.array(at, pa.timestamp("s")),
        }),
        path,
    )
    return path


def fetch_value(engine, table, pk, column, anchor_time):
    nid = engine.lookup_node_ids(table, pa.array([pk], pa.int64()))[0]
    events = engine.fetch_features([{
        "node_type": table,
        "node_ids": [nid],
        "feature_names": [column],
        "anchor_time": anchor_time,
    }])
    batches = [event["batch"] for event in events if event["type"] == "feature"]
    return pa.Table.from_batches(batches).column(column).to_pylist()[0]


def test_build_versions_writes_the_sidecar_and_no_snapshot_manifest(index, tmp_path):
    report = diskgraph.build_versions(str(index), history(tmp_path / "a.parquet", CHANGES))
    assert json.loads(report) == {
        "status": "ok",
        "base_index_build_id": build_id(index),
        "tables": {"users": {"changes": 4, "nodes": 3}},
        "skipped_rows": 0,
        "refusals": {},
    }
    assert manifest(index)["base_index_build_id"] == build_id(index)
    assert not (index / "_MANIFEST.json").exists()


def test_a_longer_history_replaces_the_sidecar(index, tmp_path):
    diskgraph.build_versions(str(index), history(tmp_path / "a.parquet", CHANGES))
    longer = history(tmp_path / "b.parquet", CHANGES + [(4, "score", "4.5", "5.0", 3_000)])
    report = json.loads(diskgraph.build_versions(str(index), longer))
    assert report["tables"] == {"users": {"changes": 5, "nodes": 4}}
    saved_log = manifest(index)["history_spec"]["tables"]["users"]["audit_log"]
    assert json.loads(longer)["tables"]["users"]["audit_log"].items() <= saved_log.items()
    assert saved_log.get("ignore_unknown_tables", False) is False
    shards = manifest(index)["tables"]["users"]["shards"]
    assert sum(shard["versioned_nodes"] for shard in shards) == 4


def test_a_shorter_history_replaces_the_sidecar(index, tmp_path):
    shorter = history(tmp_path / "a.parquet", [(4, "score", "4.5", "5.0", 3_000)])
    diskgraph.build_versions(str(index), shorter)
    expected = sidecar_files(index)
    diskgraph.build_versions(str(index), history(tmp_path / "b.parquet", CHANGES))
    diskgraph.build_versions(str(index), shorter)
    assert sidecar_files(index) == expected


def test_an_unknown_table_is_refused_without_a_sidecar(index, tmp_path):
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.build_versions(str(index), history(tmp_path / "a.parquet", CHANGES, "accounts"))
    first, report = refusal(error)
    assert UNKNOWN_TABLE in first
    assert report["status"] == "refused"
    assert report["refusals"][UNKNOWN_TABLE]["samples"][0]["table"] == "accounts"
    assert not (index / "versions").exists()


def test_a_refused_rerun_keeps_the_sidecar(index, tmp_path):
    diskgraph.build_versions(str(index), history(tmp_path / "a.parquet", CHANGES))
    before = sidecar_files(index)
    new_key = history(tmp_path / "b.parquet", CHANGES + [(99, "name", "x", "y", 3_000)])
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.build_versions(str(index), new_key)
    assert NEW_ROW in refusal(error)[0]
    assert sidecar_files(index) == before


@pytest.mark.parametrize("spec", [
    "{not json",
    json.dumps({"tables": {}}),
    json.dumps({"tables": {"users": {"snapshots": {"paths": ["s.parquet"]}}}}),
    json.dumps({"tables": {"users": {"snapshots": {
        "paths": ["s.parquet"],
        "snapshot_time": "ts",
        "times": ["2026-01-01T00:00:00Z"],
    }}}}),
    json.dumps({"tables": {"users": {"scd2": {
        "paths": ["s.parquet"],
        "valid_from": "vf",
        "valid_to": "vf",
    }}}}),
    json.dumps({"tables": {"users": {
        "audit_log": {"paths": ["a.parquet"], **ROLES},
        **SNAPSHOTS,
    }}}),
])
def test_an_invalid_history_is_a_config_error(users, index, tmp_path, spec):
    with pytest.raises(diskgraph.DiskgraphConfigError, match="^Invalid history JSON"):
        diskgraph.build_versions(str(index), spec)
    with pytest.raises(diskgraph.DiskgraphConfigError, match="^Invalid history JSON"):
        diskgraph.ingest_with_history(config(users), spec, str(tmp_path / "other"))
    assert not (tmp_path / "other").exists()


def test_a_snapshot_spec_builds_versions_natively(index, tmp_path):
    snap_path = tmp_path / "snapshots.parquet"
    pq.write_table(
        pa.table({
            "id": pa.array([1, 1], pa.int64()),
            "name": ["ann", "annie"],
            "score": [1.5, 1.5],
            "snapshot_ts": pa.array([1_000, 2_000], pa.timestamp("s")),
        }),
        snap_path,
    )
    spec = json.dumps({
        "tables": {
            "users": {
                "snapshots": {
                    "paths": [str(snap_path)],
                    "snapshot_time": "snapshot_ts",
                }
            }
        }
    })
    report = json.loads(diskgraph.build_versions(str(index), spec))
    assert report["status"] == "ok"
    assert report["tables"] == {"users": {"changes": 1, "nodes": 1}}
    engine = diskgraph.SamplerEngine(str(index))
    assert fetch_value(engine, "users", 1, "name", 1_500) == "ann"
    assert fetch_value(engine, "users", 1, "name", 2_000) == "annie"


def test_ingest_with_history_with_options_equals_ingest_then_build_versions(users, tmp_path):
    spec = history(tmp_path / "a.parquet", CHANGES)
    plain, index = tmp_path / "plain", tmp_path / "index"
    options = {"index_build_id": diskgraph.new_index_build_id()}
    stats = json.loads(diskgraph.ingest(config(users), str(plain), **options))
    expected = json.loads(diskgraph.build_versions(str(plain), spec))
    result = json.loads(diskgraph.ingest_with_history(config(users), spec, str(index), **options))
    assert result.keys() == {"ingest", "versions"}
    assert result["ingest"] == {**stats, "output": str(index), "perf": result["ingest"]["perf"]}
    assert result["versions"] == expected
    assert manifest(index)["base_index_build_id"] == build_id(index)
    assert contents(index) == contents(plain)


def test_cutoff_col_stats_after_build_versions_have_the_replaced_values(index, tmp_path):
    diskgraph.build_versions(str(index), history(tmp_path / "a.parquet", CHANGES))
    request = {"cutoffs": [None], "dirs": ["all"], "columns": {"users": {"name": ["categorical"]}}}
    diskgraph.cutoff_col_stats(str(index), json.dumps(request))
    stats = json.loads((index / "col_stats" / "all" / "users.col_stats.json").read_text())
    assert REPLACED.items() <= dict(stats["users"]["name"]["category_counts"]).items()


@pytest.mark.parametrize("name, value", [
    ("output_dataplane_dir", "s3://bucket/index"),
    ("success_marker_content", "{}"),
])
def test_ingest_with_history_refuses_the_publish_options(users, tmp_path, name, value):
    spec = history(tmp_path / "a.parquet", CHANGES)
    index = tmp_path / "index"
    with pytest.raises(diskgraph.DiskgraphConfigError,
                       match=f"not take {name}: .*then build_versions, then publish"):
        diskgraph.ingest_with_history(config(users), spec, str(index), **{name: value})
    assert not index.exists()


def test_ingest_with_history_rejects_an_invalid_config(tmp_path):
    spec = history(tmp_path / "a.parquet", CHANGES)
    with pytest.raises(diskgraph.DiskgraphConfigError, match="^Invalid config JSON"):
        diskgraph.ingest_with_history("{", spec, str(tmp_path / "index"))


def test_ingest_with_history_raises_the_ingest_error_for_an_invalid_config(users, tmp_path):
    invalid = config(users, primary_key="uid")
    with pytest.raises(Exception) as expected:
        diskgraph.ingest(invalid, str(tmp_path / "plain"))
    with pytest.raises(Exception) as error:
        diskgraph.ingest_with_history(invalid, history(tmp_path / "a.parquet", CHANGES),
                                      str(tmp_path / "index"))
    assert (type(error.value), str(error.value)) == (type(expected.value), str(expected.value))
    assert not (tmp_path / "index").exists()


def test_ingest_with_history_checks_the_spec_before_ingest(users, tmp_path):
    spec = history(tmp_path / "a.parquet", CHANGES, "accounts")
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.ingest_with_history(config(users), spec, str(tmp_path / "index"))
    first, report = refusal(error)
    assert UNKNOWN_TABLE in first
    assert report["base_index_build_id"] == ""
    assert not (tmp_path / "index").exists()


def test_ingest_with_history_keeps_the_base_index_on_a_refusal(users, tmp_path):
    spec = history(tmp_path / "a.parquet", [(99, "name", "x", "y", 1_000)])
    index = tmp_path / "index"
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.ingest_with_history(config(users), spec, str(index))
    first, report = refusal(error)
    assert NEW_ROW in first
    assert report["base_index_build_id"] == build_id(index)
    assert json.loads((index / "index_metadata.json").read_text())["index_build_id"] == report["base_index_build_id"]
    assert not (index / "versions").exists()
    with pytest.raises(diskgraph.DiskgraphSystemError, match="versions/v2"):
        diskgraph.SamplerEngine(str(index))


def test_build_versions_writes_fail_closed_v2_metadata_and_refuses_missing_sidecar(index, tmp_path):
    diskgraph.build_versions(str(index), history(tmp_path / "a.parquet", CHANGES))

    stub = json.loads((index / "index_metadata.json").read_text())
    assert stub["format_version"] == 2
    assert stub["metadata_file"] == "index_metadata.v2.json"
    assert stub["required_features"] == ["versions/v2"]
    assert stub["index_build_id"] == build_id(index)
    assert "node_types" not in stub

    v2 = json.loads((index / "index_metadata.v2.json").read_text())
    assert v2["required_features"] == ["versions/v2"]
    assert v2["index_build_id"] == build_id(index)
    assert "node_types" in v2

    engine = diskgraph.SamplerEngine(str(index))
    assert fetch_value(engine, "users", 1, "name", 999) == "ann"

    (index / "versions" / "manifest.json").unlink()
    with pytest.raises(diskgraph.DiskgraphSystemError, match="versions/v2"):
        diskgraph.SamplerEngine(str(index))


def test_shared_audit_log_refuses_unknown_tables_unless_ignored(index, tmp_path):
    audit_path = write_shared_audit(
        tmp_path / "shared.parquet",
        [
            ("users", 1, "name", "ann", "anna", 1_000),
            ("users", 1, "name", "anna", "annie", 2_000),
            ("orders", 1, "score", "1.0", "2.0", 1_500),
        ],
    )
    spec_strict = json.dumps({
        "tables": {"users": {"audit_log": {"paths": [str(audit_path)], "table": "tbl", **ROLES}}}
    })
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.build_versions(str(index), spec_strict)
    first, report = refusal(error)
    assert UNKNOWN_TABLE_IN_AUDIT in first
    assert report["status"] == "refused"
    assert report["refusals"][UNKNOWN_TABLE_IN_AUDIT]["count"] == 1
    assert not (index / "versions").exists()

    spec_ignore = json.dumps({
        "tables": {
            "users": {
                "audit_log": {
                    "paths": [str(audit_path)],
                    "table": "tbl",
                    "ignore_unknown_tables": True,
                    **ROLES,
                }
            }
        }
    })
    ok_report = json.loads(diskgraph.build_versions(str(index), spec_ignore))
    assert ok_report["status"] == "ok"
    assert ok_report["skipped_rows"] == 1
    assert ok_report["tables"] == {"users": {"changes": 2, "nodes": 1}}


def test_unified_top_level_audit_log_works_in_versions_mode(users, index, tmp_path):
    shared_path = write_shared_audit(
        tmp_path / "unified_extra.parquet",
        [("users", *c) for c in CHANGES] + [("orders", 1, "score", "1.0", "2.0", 1_500)],
    )
    spec_strict = json.dumps({
        "audit_log": {"paths": [str(shared_path)], "table_column": "tbl", **ROLES}
    })
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.build_versions(str(index), spec_strict)
    first, report = refusal(error)
    assert UNKNOWN_TABLE_IN_AUDIT in first
    assert report["refusals"][UNKNOWN_TABLE_IN_AUDIT]["count"] == 1

    spec_ignore = json.dumps({
        "audit_log": {
            "paths": [str(shared_path)],
            "table_column": "tbl",
            "ignore_unknown_tables": True,
            **ROLES,
        }
    })
    bv_report = json.loads(diskgraph.build_versions(str(index), spec_ignore))
    assert bv_report["status"] == "ok"
    assert bv_report["skipped_rows"] == 1
    assert bv_report["tables"] == {"users": {"changes": 4, "nodes": 3}}
    engine = diskgraph.SamplerEngine(str(index))
    assert fetch_value(engine, "users", 1, "name", 999) == "ann"
    assert fetch_value(engine, "users", 1, "name", 1_500) == "anna"
    assert fetch_value(engine, "users", 1, "name", 2_000) == "annie"

    clean_path = write_shared_audit(tmp_path / "unified_clean.parquet", [("users", *c) for c in CHANGES])
    spec_clean = json.dumps({
        "audit_log": {"paths": [str(clean_path)], "table_column": "tbl", **ROLES}
    })
    iwh_dir = tmp_path / "unified_iwh"
    iwh_res = json.loads(diskgraph.ingest_with_history(config(users), spec_clean, str(iwh_dir), mode="versions"))
    assert iwh_res["versions"]["status"] == "ok"
    assert iwh_res["versions"]["skipped_rows"] == 0
    assert iwh_res["versions"]["tables"] == {"users": {"changes": 4, "nodes": 3}}
    iwh_engine = diskgraph.SamplerEngine(str(iwh_dir))
    assert fetch_value(iwh_engine, "users", 1, "name", 999) == "ann"
    assert fetch_value(iwh_engine, "users", 2, "score", 999) == 2.5


def test_max_versions_per_node_cap_override_and_validation(users, index, tmp_path):
    many_changes = [
        (1, "name", f"v{i}", "annie" if i == 50 else f"v{i + 1}", 1_000 + i)
        for i in range(51)
    ]
    spec = history(tmp_path / "many.parquet", many_changes)

    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.build_versions(str(index), spec)
    first, report = refusal(error)
    assert TOO_MANY_VERSIONS_PER_NODE in first
    assert report["status"] == "refused"
    assert TOO_MANY_VERSIONS_PER_NODE in report["refusals"]

    with pytest.raises(diskgraph.DiskgraphConfigError, match="max_versions_per_node must be >= 1 or None"):
        diskgraph.build_versions(str(index), spec, max_versions_per_node=0)
    with pytest.raises(diskgraph.DiskgraphConfigError, match="max_versions_per_node must be >= 1 or None"):
        diskgraph.ingest_with_history(config(users), spec, str(tmp_path / "m0"), max_versions_per_node=0)
    assert not (tmp_path / "m0").exists()

    rep_60 = json.loads(diskgraph.build_versions(str(index), spec, max_versions_per_node=60))
    assert rep_60["status"] == "ok"
    assert rep_60["tables"] == {"users": {"changes": 51, "nodes": 1}}

    rep_none = json.loads(diskgraph.build_versions(str(index), spec, max_versions_per_node=None))
    assert rep_none["status"] == "ok"
    assert rep_none["tables"] == {"users": {"changes": 51, "nodes": 1}}
    engine = diskgraph.SamplerEngine(str(index))
    assert fetch_value(engine, "users", 1, "name", 999) == "v0"
    assert fetch_value(engine, "users", 1, "name", 1_025) == "v26"
    assert fetch_value(engine, "users", 1, "name", 1_050) == "annie"


def test_an_io_failure_is_a_system_error(users, tmp_path):
    spec = history(tmp_path / "a.parquet", CHANGES)
    with pytest.raises(diskgraph.DiskgraphSystemError):
        diskgraph.build_versions(str(tmp_path / "missing"), spec)
    assert not (tmp_path / "missing").exists()
    (tmp_path / "a.parquet").unlink()
    with pytest.raises(diskgraph.DiskgraphSystemError):
        diskgraph.ingest_with_history(config(users), spec, str(tmp_path / "index"))
    assert not (tmp_path / "index" / "versions").exists()


def test_the_versions_functions_are_exported():
    assert {"build_versions", "ingest_with_history"} <= set(diskgraph.__all__)

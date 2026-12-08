# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import diskgraph
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

UNKNOWN_TABLE = "the index has no node table with this name"
NEW_ROW = "a key with no base row"
SNAPSHOT_SPEC = "a snapshot history"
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
    run_files = {"index_metadata.json", "ingest_stats.json", "manifest.json"}
    return {
        p.relative_to(root): None if p.is_dir() or p.name in run_files else p.read_bytes()
        for p in root.rglob("*")
    }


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
    assert manifest(index)["history_spec"] == json.loads(longer)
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
    json.dumps({"tables": {"users": {"audit_log": {"paths": ["a.parquet"], **ROLES}},
                           "orders": SNAPSHOTS}}),
])
def test_an_invalid_history_is_a_config_error(users, index, tmp_path, spec):
    with pytest.raises(diskgraph.DiskgraphConfigError, match="^Invalid history JSON"):
        diskgraph.build_versions(str(index), spec)
    with pytest.raises(diskgraph.DiskgraphConfigError, match="^Invalid history JSON"):
        diskgraph.ingest_with_history(config(users), spec, str(tmp_path / "other"))
    assert not (tmp_path / "other").exists()


def test_a_snapshot_spec_is_refused(index):
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.build_versions(str(index), json.dumps({"tables": {"users": SNAPSHOTS}}))
    assert SNAPSHOT_SPEC in refusal(error)[0]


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
    assert not (index / "versions").exists()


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
    assert {"build_versions", "append_versions", "ingest_with_history"} <= set(diskgraph.__all__)


def rows_at(index, tau):
    seeds = list(range(len(NAMES)))
    events = diskgraph.SamplerEngine(str(index)).sample(
        {"users": seeds}, json.dumps({"layers": []}), fused=True,
        seed_timestamps={"users": [tau] * len(seeds)},
        seed_timestamp_unit=diskgraph.TimeUnit.Seconds)
    rows = [row for e in events if e["type"] == "feature" for row in e["batch"].to_pylist()]
    return {row["id"]: (row["name"], row["score"]) for row in rows}


def test_append_versions_round_trip(index, tmp_path):
    diskgraph.build_versions(str(index), history(tmp_path / "a.parquet", CHANGES))
    later = [(1, "name", "annie", "ann", 3_000), (4, "score", "5.0", "6.0", 3_500)]
    report = diskgraph.append_versions(str(index), history(tmp_path / "b.parquet", later))
    assert json.loads(report) == {
        "status": "ok",
        "base_index_build_id": build_id(index),
        "tables": {"users": {"changes": 2, "nodes": 2}},
        "skipped_rows": 0,
        "refusals": {},
    }
    generation = index / "versions" / "append" / "000001" / "manifest.json"
    assert json.loads(generation.read_text())["tables"]["users"]["history_end"] == 3_500
    assert manifest(index)["tables"]["users"]["history_end"] == 2_000
    states = {1_999: ("anna", 5.0), 2_000: ("annie", 5.0), 3_000: ("ann", 5.0),
              3_500: ("ann", 6.0)}
    for tau, (name, score) in states.items():
        rows = rows_at(index, tau)
        assert (rows[1][0], rows[4][1]) == (name, score), tau
    before = sidecar_files(index)
    late = history(tmp_path / "c.parquet", [(2, "name", "bob", "bobby", 3_500)])
    with pytest.raises(diskgraph.DiskgraphDataError) as error:
        diskgraph.append_versions(str(index), late)
    first, refused = refusal(error)
    [(reason, group)] = refused["refusals"].items()
    assert reason in first
    assert (group["count"], group["samples"][0]["key"]) == (1, "2")
    assert sidecar_files(index) == before

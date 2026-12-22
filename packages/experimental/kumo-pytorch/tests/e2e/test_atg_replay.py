# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the small Pin–Pin replay fixture with python -m tests.e2e.test_atg_replay DIR."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api


def write_fixture(root):
    """One logical Pin–Pin hop through timestamped engagements, using scalar node features."""
    root.mkdir(parents=True, exist_ok=True)
    for name in ("contract.json", "pin.parquet", "engagement.parquet", "trace.parquet"):
        if (root / name).exists():
            raise FileExistsError(root / name)
    integer = api.DType("int64")
    timestamp = api.DType("timestamp", unit="s", timezone="UTC")
    schema = api.DataSchema(
        tables=(
            api.TableSpec(
                "pin", "id", {"id": integer, "value": integer}, time_column=api.NON_TEMPORAL
            ),
            api.TableSpec(
                "engagement",
                "id",
                {"id": integer, "src": integer, "dst": integer, "time": timestamp},
                time_column="time",
            ),
        ),
        relations=(
            api.RelationSpec("source_pin", "engagement", "src", "pin", "id"),
            api.RelationSpec("destination_pin", "engagement", "dst", "pin", "id"),
        ),
    )
    sample = api.SampleSpec(
        entity=api.EntitySpec("pin"),
        neighborhoods={
            "neighbors": api.NeighborhoodSpec(
                (
                    api.GraphLayer(
                        (api.GraphSample("source_pin", 50, direction="reverse", strategy="recent"),)
                    ),
                    api.GraphLayer((api.GraphSample("destination_pin", 1),)),
                )
            )
        },
    )
    graph = api.Graph(
        node_fields={"pin": api.Fields((api.Encode("value", api.Raw()),))}, topology="sampled"
    )
    contract = api.DataLoaderSpec(
        schema,
        sample,
        api.BatchSpec(
            inputs={"graph": api.Input(api.NeighborhoodSource("neighbors"), graph, None)}
        ),
    )
    (root / "contract.json").write_text(contract.to_json() + "\n")
    pq.write_table(
        pa.table({"id": [10, 20, 30, 40], "value": [100, 200, 300, 400]}), root / "pin.parquet"
    )
    pq.write_table(
        pa.table(
            {
                "id": [1, 2, 3],
                "src": [10, 10, 20],
                "dst": [20, 30, 30],
                "time": pa.array([10, 20, 15], type=timestamp.to_arrow()),
            }
        ),
        root / "engagement.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "entity_id": [10, 99, 10, 40, 20, 99, 10],
                "cutoff": pa.array([15, 25, 25, 25, 25, 25, 5], type=timestamp.to_arrow()),
                "expected_neighbors": [1, 0, 2, 0, 1, 0, 0],
            }
        ),
        root / "trace.parquet",
    )


@pytest.mark.parametrize("expected_counts", [True, False])
def test_replay_local_graph(tmp_path, expected_counts):
    from tests.e2e.atg_replay import replay

    root = tmp_path / "pin_fixture"
    write_fixture(root)
    if not expected_counts:
        trace = pq.read_table(root / "trace.parquet").drop(["expected_neighbors"])
        pq.write_table(trace, root / "trace.parquet")
    report = replay(
        root, tmp_path / "index", target_table="pin", batch_size=2, threads=1, repeats=1, warmups=0
    )
    assert (report["trace_roots"], report["missing_roots"]) == (7, 2)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert {run["backend"] for run in report["runs"]} == {"native", "loader"}
    for run in report["runs"]:
        assert (run["roots"], run["neighbors"], run["empty_roots"], run["batches"]) == (5, 4, 2, 3)


def test_rejects_swapped_counts(tmp_path):
    from tests.e2e.atg_replay import replay

    root = tmp_path / "pin_fixture"
    write_fixture(root)
    path = root / "trace.parquet"
    trace = pq.read_table(path)
    column = trace.schema.get_field_index("expected_neighbors")
    pq.write_table(trace.set_column(column, "expected_neighbors", [[2, 0, 1, 0, 1, 0, 0]]), path)
    with pytest.raises(ValueError, match="disagree with oracle"):
        replay(
            root,
            tmp_path / "index",
            target_table="pin",
            batch_size=2,
            threads=1,
            repeats=1,
            warmups=0,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    write_fixture(parser.parse_args().directory)

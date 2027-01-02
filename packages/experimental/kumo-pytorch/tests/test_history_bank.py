# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kumo.pytorch import api
from kumo.pytorch.engines.history_stats import encode
from kumo.pytorch.history_bank import compile_history_bank


def _tables(cutoff):
    clock = pa.timestamp("s", tz="UTC")
    prior = cutoff - timedelta(days=1)
    root = pa.table({"id": [4, 1, 3, 2], "x": [44.0, 11.0, 33.0, 22.0]})
    products = pa.table({"id": [21, 20], "z": [3.0, 1.0]})
    ownership = pa.table(
        {
            "id": [12, 11, 13, 14, 15],
            "root": [2, 1, 3, 4, 1],
            "kind": ["b", "a", None, "a", "a"],
            "available": pa.array([prior, prior, prior, cutoff, prior], type=clock),
        }
    )
    activity = pa.table(
        {
            "id": [31, 33, 32, 36, 35, 34, 37, 38],
            "from_id": [11, 14, 11, 15, 12, 13, 12, 11],
            "to_id": [12, 13, 12, 12, 11, 13, 11, 12],
            "product": [20, 20, 20, None, 21, 21, 20, 21],
            "amount": [2.0, 900.0, 6.0, 8.0, None, -2.0, 999.0, 1000.0],
            "available": pa.array([prior] * 6 + [cutoff, cutoff + timedelta(days=1)], type=clock),
        }
    )
    membership = pa.table(
        {
            "id": [1, 2, 3, 4, 5],
            "root": [1, 1, 2, 3, 4],
            "product": [20, 20, 20, 21, 21],
            "available": pa.array([prior, prior, prior, prior, cutoff], type=clock),
        }
    )
    tail = pa.table({"parent": [31, 32, 33, 37], "amount": [4.0, 8.0, 900.0, 999.0]})
    return {
        "roots": root,
        "products": products,
        "ownership": ownership,
        "activity": activity,
        "membership": membership,
        "tail": tail,
    }


def _contract(tables):
    layouts = (
        ("roots", "id", ("x",), (), None),
        ("products", "id", ("z",), (), None),
        ("ownership", "id", (), ("kind",), "available"),
        ("activity", "id", ("amount",), (), "available"),
        ("membership", "id", (), (), "available"),
        ("tail", None, ("amount",), (), None),
    )
    fks = (
        ("owns", "roots", "id", "ownership", "root"),
        ("from", "ownership", "id", "activity", "from_id"),
        ("to", "ownership", "id", "activity", "to_id"),
        ("purchase", "products", "id", "activity", "product"),
        ("member", "roots", "id", "membership", "root"),
        ("club", "products", "id", "membership", "product"),
        ("tail", "activity", "id", "tail", "parent"),
    )
    bank_schema = dict(
        root="roots",
        depth=6,
        fanout=1,
        tables=[
            dict(name=name, key=key, numeric=numeric, categorical=category, dates=(), clock=clock)
            for name, key, numeric, category, clock in layouts
        ],
        relations=[
            dict(name=name, source=a, source_key=ak, destination=b, destination_key=bk)
            for name, a, ak, b, bk in fks
        ],
    )
    native_schema = api.DataSchema(
        tuple(
            api.TableSpec(
                name,
                key,
                {f.name: api.DType.from_arrow(f.type) for f in tables[name].schema},
                time_column=clock or api.NON_TEMPORAL,
            )
            for name, key, _, _, clock in layouts
        ),
        tuple(api.RelationSpec(*relation) for relation in fks),
    )
    return bank_schema, native_schema


def test_bank_reads_native_index_with_strict_cutoffs(tmp_path):
    pytest.importorskip("diskgraph")
    cutoff = datetime(2025, 2, 1, tzinfo=UTC)
    tables = _tables(cutoff)
    bank, native = _contract(tables)
    paths = {name: tmp_path / f"{name}.parquet" for name in tables}
    for name, path in paths.items():
        pq.write_table(tables[name], path)
    engine = api.DiskGraphEngine(num_threads=1, num_shards=2)
    source = engine.open(
        api.Dataset({name: api.Parquet(str(path)) for name, path in paths.items()}), native
    )
    source.close()

    # A bound index is sufficient, even after the input Parquet is removed.
    for path in paths.values():
        path.unlink()
    bound = api.DiskGraphEngine.from_snapshot(
        SimpleNamespace(index_path=engine.index, id=None), num_threads=1
    ).open(None, native)
    try:
        directory = compile_history_bank(bound, bank, cutoff, tmp_path / "bank", batch_size=2)
        with pytest.raises(FileExistsError):
            compile_history_bank(bound, bank, cutoff, directory)
    finally:
        bound.close()

    np.testing.assert_array_equal(np.load(directory / "ids.npy"), [1, 2, 3, 4])
    descriptions = {}
    for path in directory.glob("own-*.json"):
        with np.load(path.with_suffix(".npz")) as values:
            for token, field in enumerate(json.loads(path.read_text())):
                descriptions[field["group"], field["field"]] = values["values"][:, token]
    prefix = "roots / ownership via root / activity via from_id"
    amounts = descriptions[prefix + " with kind = a", "amount"]
    expected = [
        3,
        16 / 3,
        np.std([2, 6, 8]),
        2,
        8,
        16,
        8,
        3,
        16 / 3,
        16,
        3,
        16 / 3,
        16,
        3,
        16 / 3,
        16,
    ]
    np.testing.assert_array_equal(amounts[0], encode(np.array(expected, dtype=np.float32)))
    assert np.isnan(amounts[3]).all()
    null_amount = descriptions[prefix + " with kind = b", "amount"][1]
    assert null_amount[0] == 0 and np.isnan(null_amount[1])
    tail = descriptions[prefix + " / tail via parent with kind = a", "amount"]
    assert tail[0, 5] == encode(np.float32(12)) and np.isnan(tail[3]).all()
    upward = descriptions[prefix + " / products via product with kind = a", "z"]
    assert upward[0, 0] == encode(np.float32(2))
    with np.load(directory / "neighbors.npz") as peers:
        assert len(peers["roles"]) == 3
        assert peers["neighbors"][0, 0, 0] == 1
        assert peers["frequency"][0, 0, 0] == pytest.approx(np.log1p(3))
        assert peers["neighbors"][0, 2, 0] == 1
        assert peers["frequency"][0, 2, 0] == pytest.approx(np.log(2))
        assert (peers["neighbors"][3] == -1).all()


def test_bank_peer_moments_and_key_ties(tmp_path):
    pytest.importorskip("diskgraph")
    cutoff = datetime(2025, 2, 1, tzinfo=UTC)
    tables = _tables(cutoff)
    ids = np.arange(1200)
    tables["roots"] = pa.table({"id": ids, "x": ids * 2.0})
    tables["membership"] = pa.table(
        {
            "id": ids,
            "root": ids,
            "product": np.where(ids % 2, 20, 21),
            "available": pa.array(
                [cutoff - timedelta(days=1)] * len(ids), type=pa.timestamp("s", tz="UTC")
            ),
        }
    )
    bank, native = _contract(tables)
    paths = {name: tmp_path / f"{name}.parquet" for name in tables}
    for name, path in paths.items():
        pq.write_table(tables[name], path)
    source = api.DiskGraphEngine(num_threads=1).open(
        api.Dataset({name: api.Parquet(str(path)) for name, path in paths.items()}), native
    )
    try:
        directory = compile_history_bank(source, bank, cutoff, tmp_path / "bank")
    finally:
        source.close()
    with np.load(directory / "own-000.npz") as own:
        root_mean = own["values"][:, 0, 1].astype(np.float32)
        root_mean = np.expm1(root_mean)
    blocks = {}
    for path in directory.glob("peer-*.json"):
        with np.load(path.with_suffix(".npz")) as stored:
            for index, token in enumerate(json.loads(path.read_text())):
                assert token["hops"] <= bank["depth"]
                blocks[token["group"], token["field"]] = stored["values"][:, index]
    group = "roots / ownership via root / activity via from_id to peer via "
    group += "roots / ownership via root / activity via to_id forward: roots"
    bridge = blocks[group, "x mean"]
    expected = np.full(16, np.nan, dtype=np.float32)
    expected[:8] = [1, root_mean[2], 0, root_mean[2], root_mean[2], root_mean[2], root_mean[2], 3]
    np.testing.assert_array_equal(bridge[1], encode(expected))
    hub = blocks["roots / membership via root through products to peer: roots", "x mean"]
    peers = root_mean[3::2]
    expected[:8] = [
        len(peers),
        peers.mean(),
        peers.std(),
        np.nan,
        np.nan,
        peers.sum(),
        peers.mean(),
        len(peers),
    ]
    np.testing.assert_array_equal(hub[1], encode(expected))
    with np.load(directory / "neighbors.npz") as neighbors:
        assert neighbors["neighbors"][1, 2, 0] == 713

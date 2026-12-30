# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public graph batches checked against the exact stationary scores of a star."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from kumo.pytorch import api


def star():
    integer = api.DType("int64")
    clock = api.DType("timestamp", unit="s", timezone="UTC")
    schema = api.DataSchema(
        (
            api.TableSpec("pins", "id", {"id": integer}, time_column=api.NON_TEMPORAL),
            api.TableSpec("boards", "id", {"id": integer}, time_column=api.NON_TEMPORAL),
            api.TableSpec(
                "membership",
                "id",
                {"id": integer, "pin": integer, "board": integer, "at": clock},
                time_column="at",
            ),
        ),
        (
            api.RelationSpec("pin_links", "pins", "id", "membership", "pin"),
            api.RelationSpec("board_links", "boards", "id", "membership", "board"),
        ),
    )
    rows = {
        "pins": [{"id": i} for i in range(1, 5)],
        "boards": [{"id": 10}],
        "membership": [
            {"id": i, "pin": pin, "board": 10, "at": at}
            for i, (pin, at) in enumerate(((1, 10), (2, 10), (3, 20), (3, 20)), 1)
        ],
    }
    return schema, rows


def walk_contract(schema, *, after_hops=False, budget=100_000):
    walk = api.WalkSample("walk", ("membership",), {"pins": 2, "boards": 1}, 0.5, budget)
    layers = (
        (
            api.GraphLayer((api.GraphSample("board_links", 10, strategy="recent"),)),
            api.GraphLayer((api.GraphSample("pin_links", 1, direction="reverse"),)),
        )
        if after_hops
        else ()
    )
    return api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            api.EntitySpec("boards" if after_hops else "pins"),
            neighborhoods={"graph": api.NeighborhoodSpec(layers + (api.GraphLayer((walk,)),))},
        ),
        api.BatchSpec(
            inputs={"graph": api.Input(api.NeighborhoodSource("graph"), api.Graph(), None)},
            batching=api.Batching(max_samples=3),
        ),
    )


def write_parquet(schema, rows, requests, directory):
    sources = {}
    for table in schema.tables:
        path = directory / f"{table.name}.parquet"
        fields = pa.schema([(name, dtype.to_arrow()) for name, dtype in table.columns.items()])
        pq.write_table(pa.Table.from_pylist(rows[table.name], schema=fields), path)
        sources[table.name] = api.Parquet(str(path))
    path = directory / "anchors.parquet"
    pq.write_table(
        pa.table(
            {
                "sid": [request.sample_id for request in requests],
                "entity": [request.entity_id for request in requests],
                "at": pa.array([r.as_of_time for r in requests], type=pa.timestamp("s", tz="UTC")),
            }
        ),
        path,
    )
    return api.Dataset(sources), api.AnchorTable(
        api.Parquet(str(path)), "entity", "at", sample_id="sid"
    )


def walk_answer(batches):
    answer = {}
    for batch in batches:
        graph = batch.inputs["graph"]
        samples = batch.metadata["sample_ids"]
        for sid in samples:
            answer[sid] = {}
        for table in ("pins", "boards"):
            if isinstance(graph, api.ColumnarGraph):
                edge = graph.edges[f"walk.{table}"]
                assert edge.score.type == pa.float32() and edge.rank.type == pa.int64()
                src, dst = (arr.to_pylist() for arr in edge.index.columns)
                scores, ranks = edge.score.to_pylist(), edge.rank.to_pylist()
                roots = graph.nodes["pins"]
                owners, root_ids = roots.owners.to_pylist(), roots.ids.to_pylist()
                dest = graph.nodes[table]
                dest_owners, ids = dest.owners.to_pylist(), dest.ids.to_pylist()
            else:
                edge = graph["edges"][f"walk.{table}"]
                assert edge["score"].dtype == torch.float32 and edge["rank"].dtype == torch.long
                src, dst = edge["index"].tolist()
                scores, ranks = edge["score"].tolist(), edge["rank"].tolist()
                roots = graph["nodes"]["pins"]
                owners, root_ids = roots["batch"].tolist(), roots["ids"].tolist()
                dest = graph["nodes"][table]
                dest_owners, ids = dest["batch"].tolist(), dest["ids"].tolist()
            for i, j, score, rank in zip(src, dst, scores, ranks, strict=True):
                assert owners[i] == dest_owners[j]
                key = root_ids[i], table, rank
                record = answer[samples[owners[i]]]
                assert key not in record
                record[key] = ids[j], score
    return answer


def assert_oracle(answer):
    # On the bipartite star at restart=1/2, board mass is 1/3. Half that
    # mass returns to Pins in proportion to their visible edge multiplicity.
    expected = {
        "early": {(1, "boards", 0): (10, 1 / 3), (1, "pins", 0): (2, 1 / 12)},
        "late": {
            (1, "boards", 0): (10, 1 / 3),
            (1, "pins", 0): (3, 1 / 12),
            (1, "pins", 1): (2, 1 / 24),
        },
        "isolated": {},
    }
    assert answer.keys() == expected.keys()
    for sid, rows in expected.items():
        assert answer[sid].keys() == rows.keys()
        for key, (node, score) in rows.items():
            actual_id, actual_score = answer[sid][key]
            assert actual_id == node
            assert actual_score == pytest.approx(score, abs=0.0001)


def test_walk_scores_at_two_cutoffs_and_an_isolate(tmp_path):
    schema, rows = star()
    requests = (
        api.SampleRequest("early", 1, 10),
        api.SampleRequest("late", 1, 20),
        api.SampleRequest("isolated", 4, 20),
    )
    dataset, anchors = write_parquet(schema, rows, requests, tmp_path)
    engine = api.DiskGraphEngine(num_threads=1)
    with (
        api.prepare(walk_contract(schema), dataset, engine) as plan,
        plan.materialize(anchors) as task,
    ):
        for fmt in ("inspectable", "model"):
            assert_oracle(walk_answer(task.request_batches(requests, output_format=fmt)))
        for fmt in ("inspectable", "model", "columnar"):
            assert_oracle(walk_answer(task.batches(output_format=fmt)))


def test_walk_starts_from_each_history_pin(tmp_path):
    schema, rows = star()
    requests = [api.SampleRequest("history", 10, 10)]
    engine = api.DiskGraphEngine(num_threads=1)
    dataset, anchors = write_parquet(schema, rows, requests, tmp_path)
    with (
        api.prepare(walk_contract(schema, after_hops=True), dataset, engine) as plan,
        plan.materialize(anchors) as task,
    ):
        result = walk_answer(task.request_batches(requests))["history"]
        assert set(result) == {(root, kind, 0) for root in (1, 2) for kind in ("pins", "boards")}
        for root, other in ((1, 2), (2, 1)):
            assert result[root, "pins", 0] == pytest.approx((other, 1 / 12), abs=0.0001)
        assert walk_answer(task.batches(output_format="columnar"))["history"] == result


def test_pin_board_and_pin_pin_walks_in_one_mixed_layer(tmp_path):
    """One Pin seed produces both OmniSage walks and an ordinary relation hop."""
    from dataclasses import replace

    schema, rows = star()
    integer = api.DType("int64")
    engaged = api.TableSpec(
        "engaged", None, {"src": integer, "dst": integer}, time_column=api.NON_TEMPORAL
    )
    schema = replace(
        schema,
        tables=(*schema.tables, engaged),
        relations=(
            *schema.relations,
            api.RelationSpec("engaged_from", "pins", "id", "engaged", "src"),
            api.RelationSpec("engaged_to", "pins", "id", "engaged", "dst"),
        ),
    )
    rows["engaged"] = [{"src": 1, "dst": 4}]
    requests = [api.SampleRequest("pin", 1, 10)]
    declarations = (
        api.GraphSample("pin_links", 1, strategy="recent"),
        api.WalkSample("pin_board", ("membership",), {"pins": 25, "boards": 75}, 0.5, 100_000),
        api.WalkSample("pin_pin", ("engaged",), {"pins": 50}, 0.5, 100_000),
    )
    contract = walk_contract(schema)
    contract = replace(
        contract,
        sample=replace(
            contract.sample,
            neighborhoods={"graph": api.NeighborhoodSpec((api.GraphLayer(declarations),))},
        ),
    )
    dataset, anchors = write_parquet(schema, rows, requests, tmp_path)
    engine = api.DiskGraphEngine(num_threads=2)
    with api.prepare(contract, dataset, engine) as plan, plan.materialize(anchors) as task:
        batch = next(task.batches(output_format="model"))
        graph = batch.inputs["graph"]
        assert set(graph["edges"]) == {
            "pin_links",
            "pin_board.pins",
            "pin_board.boards",
            "pin_pin.pins",
        }
        assert "score" not in graph["edges"]["pin_links"]
        for group, table, want_id, score in (
            ("pin_board.pins", "pins", 2, 1 / 12),
            ("pin_board.boards", "boards", 10, 1 / 3),
            ("pin_pin.pins", "pins", 4, 1 / 3),
        ):
            edge = graph["edges"][group]
            src, dst = edge["index"]
            assert graph["nodes"]["pins"]["ids"][src].tolist() == [1]
            assert graph["nodes"][table]["ids"][dst].tolist() == [want_id]
            assert edge["rank"].tolist() == [0]
            assert edge["score"].tolist() == pytest.approx([score], abs=0.0001)


@pytest.mark.parametrize("budget, expected", [(1, {}), (2, {1: 0.25}), (100_000, {1: 1 / 3})])
def test_direct_relation_uses_residual_degree_threshold(tmp_path, budget, expected):
    schema, rows = star()
    walk = api.WalkSample("direct", ("pin_links",), {"membership": 1}, 0.5, budget)
    spec = api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            api.EntitySpec("pins"),
            neighborhoods={"g": api.NeighborhoodSpec((api.GraphLayer((walk,)),))},
        ),
        api.BatchSpec(inputs={"g": api.Input(api.NeighborhoodSource("g"), api.Graph(), None)}),
    )
    requests = [api.SampleRequest("one_edge", 1, 10)]
    dataset, anchors = write_parquet(schema, rows, requests, tmp_path)
    with (
        api.prepare(spec, dataset, api.DiskGraphEngine(num_threads=1)) as plan,
        plan.materialize(anchors) as task,
    ):
        graph = next(task.request_batches(requests, batch_size=1)).inputs["g"]
    edge = graph["edges"]["direct.membership"]
    ids = graph["nodes"]["membership"]["ids"][edge["index"][1]].tolist()
    assert dict(zip(ids, edge["score"].tolist(), strict=True)) == pytest.approx(
        expected, abs=0.0001
    )
    assert edge["rank"].tolist() == list(range(len(expected)))


def test_next_hop_expands_a_walk_destination_already_seen(tmp_path):
    """Returning to an existing root places it on the next frontier for each owner."""
    schema, rows = star()
    requests = [api.SampleRequest(sid, 10, 20) for sid in ("a", "b")]
    layers = (
        api.GraphLayer((api.GraphSample("board_links", 1, strategy="recent"),)),
        api.GraphLayer((api.GraphSample("pin_links", 1, direction="reverse"),)),
        api.GraphLayer((api.WalkSample("back", ("membership",), {"boards": 1}, 0.5, 100),)),
        api.GraphLayer((api.GraphSample("board_links", 4, strategy="recent"),)),
    )
    contract = api.DataLoaderSpec(
        schema,
        api.SampleSpec(api.EntitySpec("boards"), neighborhoods={"g": api.NeighborhoodSpec(layers)}),
        api.BatchSpec(
            inputs={"g": api.Input(api.NeighborhoodSource("g"), api.Graph(), None)},
            batching=api.Batching(max_samples=2),
        ),
    )
    dataset, anchors = write_parquet(schema, rows, requests, tmp_path)
    engine = api.DiskGraphEngine(num_threads=1)

    def check(batch):
        g = batch.inputs["g"]
        nodes = g["nodes"]["membership"]
        for owner in (0, 1):
            assert sorted(nodes["ids"][nodes["batch"] == owner].tolist()) == [1, 2, 3, 4]
        # Each walk starts from its own Pin frontier and returns its owning board.
        back = g["edges"]["back.boards"]
        assert back["rank"].tolist() == [0, 0]
        src, dst = back["index"]
        assert sorted(g["nodes"]["pins"]["batch"][src].tolist()) == [0, 1]
        assert torch.equal(g["nodes"]["pins"]["batch"][src], g["nodes"]["boards"]["batch"][dst])

    with api.prepare(contract, dataset, engine) as plan, plan.materialize(anchors) as task:
        check(next(task.request_batches(requests)))
        check(next(task.batches(output_format="model")))


def _copurchase_fixture(*, temporal_products: bool, backdated_edge: bool = True):
    integer = api.DType("int64")
    real = api.DType("float64")
    clock = api.DType("timestamp", unit="s", timezone="UTC")
    prod_cols = {"product_id": integer, "price": real}
    if temporal_products:
        prod_cols["created_at"] = clock
    schema = api.DataSchema(
        (
            api.TableSpec(
                "products",
                "product_id",
                prod_cols,
                time_column="created_at" if temporal_products else api.NON_TEMPORAL,
            ),
            api.TableSpec(
                "copurchase",
                None,
                {"src_id": integer, "dst_id": integer, "weight": real, "at": clock},
                time_column="at",
            ),
        ),
        (
            api.RelationSpec("cp_src", "copurchase", "src_id", "products", "product_id"),
            api.RelationSpec("cp_dst", "copurchase", "dst_id", "products", "product_id"),
        ),
    )
    prod_times = {1: 5, 2: 5, 3: 8, 4: 12, 5: 25 if backdated_edge else 15, 6: 6, 7: 5}
    products = [
        {
            "product_id": pid,
            "price": float(pid * 10),
            **({"created_at": created} if temporal_products else {}),
        }
        for pid, created in prod_times.items()
    ]
    copurchase = [
        {"src_id": 1, "dst_id": 2, "weight": 1.0, "at": 10},
        {"src_id": 1, "dst_id": 2, "weight": 2.0, "at": 14},  # parallel link row
        {"src_id": 1, "dst_id": 3, "weight": 1.5, "at": 16},
        {"src_id": 3, "dst_id": 1, "weight": 0.5, "at": 12},  # reverse orientation
        {"src_id": 2, "dst_id": 4, "weight": 3.0, "at": 20},
        {"src_id": 2, "dst_id": 5, "weight": 4.0, "at": 18},  # product 5 created_at=25 > at=18
        {"src_id": 3, "dst_id": 6, "weight": 2.5, "at": 30},
    ]
    requests = [
        api.SampleRequest("s0", 1, 4),
        api.SampleRequest("s1", 1, 11),
        api.SampleRequest("s2", 1, 15),
        api.SampleRequest("s3", 1, 19),
        api.SampleRequest("s4", 1, 25),
        api.SampleRequest("s5", 2, 18),
        api.SampleRequest("s6", 2, 25),
        api.SampleRequest("s7", 3, 16),
        api.SampleRequest("s8", 3, 35),
        api.SampleRequest("s9", 7, 25),  # isolated product
    ]
    return schema, {"products": products, "copurchase": copurchase}, requests


def _copurchase_walk_and_degree_contract(schema):
    walk = api.WalkSample("cp", ("copurchase",), {"products": 8}, restart=0.35, budget=512)
    src_deg = api.Aggregate(api.Rows(("cp_src",), api.TimeWindow("at", stop=0)), "count")
    dst_deg = api.Aggregate(api.Rows(("cp_dst",), api.TimeWindow("at", stop=0)), "count")
    return api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            api.EntitySpec("products"),
            entity_values={"root_src_deg": src_deg, "root_dst_deg": dst_deg},
            neighborhoods={
                "graph": api.NeighborhoodSpec(
                    (api.GraphLayer((walk,)),),
                    node_values={"products": {"src_deg": src_deg, "dst_deg": dst_deg}},
                )
            },
        ),
        api.BatchSpec(
            inputs={
                "root": api.Input(
                    api.EntitySource(),
                    api.Fields(
                        (
                            api.Encode("root_src_deg", api.Raw()),
                            api.Encode("root_dst_deg", api.Raw()),
                        )
                    ),
                    api.Separate(),
                ),
                "graph": api.Input(
                    api.NeighborhoodSource("graph"),
                    api.Graph(
                        node_fields={
                            "products": api.Fields(
                                (
                                    api.Encode("price", api.Raw()),
                                    api.Encode("src_deg", api.Raw()),
                                    api.Encode("dst_deg", api.Raw()),
                                )
                            )
                        }
                    ),
                    None,
                ),
            },
            batching=api.Batching(max_samples=4),
        ),
    )


def _extract_walk_and_degree_signature(batches):
    out = {}
    for batch in batches:
        sids = batch.metadata["sample_ids"]
        root_col = batch.inputs["root"]
        root_src = root_col["root_src_deg"]["values"].tolist()
        root_dst = root_col["root_dst_deg"]["values"].tolist()
        graph = batch.inputs["graph"]
        nodes = graph["nodes"]["products"]
        ids = nodes["ids"].tolist()
        owners = nodes["batch"].tolist()
        prices = nodes["features"]["price"]["values"].tolist()
        src_degs = nodes["features"]["src_deg"]["values"].tolist()
        dst_degs = nodes["features"]["dst_deg"]["values"].tolist()
        edge = graph["edges"]["cp.products"]
        esrc, edst = edge["index"].tolist()
        scores = edge["score"].tolist()
        ranks = edge["rank"].tolist()

        for idx, sid in enumerate(sids):
            node_map = {
                ids[pos]: (prices[pos], src_degs[pos], dst_degs[pos])
                for pos, owner in enumerate(owners)
                if owner == idx
            }
            hits = sorted(
                (
                    ranks[e],
                    ids[edst[e]],
                    torch.tensor(scores[e], dtype=torch.float32).view(torch.int32).item(),
                )
                for e in range(len(esrc))
                if owners[esrc[e]] == idx
            )
            out[sid] = ((root_src[idx], root_dst[idx]), node_map, hits)
    return out


@pytest.mark.parametrize(
    ("temporal_products", "backdated_edge"),
    [(False, False), (True, False), (True, True)],
)
def test_edge_table_lowering_is_bit_exact_with_two_step_link_table(
    tmp_path, monkeypatch, temporal_products, backdated_edge
):
    import json
    from types import SimpleNamespace

    scratch_root = tmp_path / "scratch"
    monkeypatch.setenv("KUMO_SCRATCH_DIR", str(scratch_root))

    schema, rows, requests = _copurchase_fixture(
        temporal_products=temporal_products, backdated_edge=backdated_edge
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dataset, anchors = write_parquet(schema, rows, requests, data_dir)
    contract = _copurchase_walk_and_degree_contract(schema)

    two_step_engine = api.DiskGraphEngine(num_threads=2, lower_edge_tables=False)
    one_step_engine = api.DiskGraphEngine(num_threads=2, lower_edge_tables=True)

    with (
        api.prepare(contract, dataset, two_step_engine) as plan_two,
        plan_two.materialize(anchors) as task_two,
    ):
        sig_two = _extract_walk_and_degree_signature(
            list(task_two.batches(output_format="model"))
        )
        meta_two = json.loads((two_step_engine.index / "index_metadata.json").read_text())
        assert {n["name"] for n in meta_two["node_types"]} == {"copurchase", "products"}

    with (
        api.prepare(contract, dataset, one_step_engine) as plan_one,
        plan_one.materialize(anchors) as task_one,
    ):
        sig_one = _extract_walk_and_degree_signature(
            list(task_one.batches(output_format="model"))
        )
        meta_one = json.loads((one_step_engine.index / "index_metadata.json").read_text())
        assert {n["name"] for n in meta_one["node_types"]} == {"products"}
        assert {e["name"] for e in meta_one["edge_relations"]} == {
            "edge_copurchase_src_to_dst",
            "edge_copurchase_dst_to_src",
        }
        rel_map = plan_one._source._relation_mapping
        assert rel_map["cp_src"]["edge_table"] == "copurchase"
        assert rel_map["cp_dst"]["edge_table"] == "copurchase"
        assert {rel_map["cp_src"]["reverse"], rel_map["cp_dst"]["reverse"]} == {
            "edge_copurchase_src_to_dst",
            "edge_copurchase_dst_to_src",
        }

    # WalkSample hits are always bit-exact between 1-step lowered and 2-step link table.
    assert {sid: val[2] for sid, val in sig_one.items()} == {
        sid: val[2] for sid, val in sig_two.items()
    }
    if not (temporal_products and backdated_edge):
        assert sig_one == sig_two
    else:
        # When edge (2 -> 5, at=18) has dst product 5 created_at=25 > at=18, Option B clamps
        # its sort key to max(18, 25) = 25. Walk hits match 2-step bit-for-bit everywhere, and
        # non-backdated cutoffs match on 1-hop degree too; at t=18 (s5) and t=19 (s3), product
        # 2's 1-hop src_deg excludes the future destination (0 vs 1 on the raw link table).
        for sid in sig_one:
            if sid not in ("s3", "s5"):
                assert sig_one[sid] == sig_two[sid]
        assert sig_one["s5"][0] == (0, 2)
        assert sig_one["s3"][1][2] == (20.0, 0, 2)
        # At t=19 (s3), link (2 -> 5, at=18) is within cutoff, but product 5 was created at t=25.
        assert all(pid != 5 for _, pid, _ in sig_one["s3"][2])
        assert any(pid == 5 for _, pid, _ in sig_one["s4"][2])
    if not temporal_products:
        assert any(pid == 5 for _, pid, _ in sig_one["s3"][2])

    # Verify from_snapshot round-trip on the lowered index AND rejection of payload contracts.
    snap = SimpleNamespace(index_path=str(one_step_engine.index), id=one_step_engine.index_build_id)
    snap_engine = api.DiskGraphEngine.from_snapshot(snap, num_threads=2)
    with (
        api.prepare(contract=contract, engine=snap_engine) as plan_snap,
        plan_snap.materialize(anchors) as task_snap,
    ):
        sig_snap = _extract_walk_and_degree_signature(
            list(task_snap.batches(output_format="model"))
        )
    assert sig_snap == sig_one

    payload_contract = api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            api.EntitySpec("products"),
            entity_values={
                "w_sum": api.Aggregate(
                    api.Rows(("cp_src",), api.TimeWindow("at", stop=0)),
                    "sum",
                    column="weight",
                )
            },
        ),
        api.BatchSpec(
            inputs={
                "root": api.Input(
                    api.EntitySource(),
                    api.Fields((api.Encode("w_sum", api.Raw()),)),
                    api.Separate(),
                )
            }
        ),
    )
    with pytest.raises(api.ValidationError, match="lowered edge table"):
        api.prepare(contract=payload_contract, engine=snap_engine)


def test_link_table_with_payload_consumer_automatically_keeps_node_table(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("KUMO_SCRATCH_DIR", str(tmp_path / "scratch"))
    schema, rows, requests = _copurchase_fixture(temporal_products=False)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dataset, anchors = write_parquet(schema, rows, requests, data_dir)

    walk = api.WalkSample("cp", ("copurchase",), {"products": 4}, restart=0.35, budget=256)
    contract = api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            api.EntitySpec("products"),
            entity_values={
                "w_sum": api.Aggregate(
                    api.Rows(("cp_src",), api.TimeWindow("at", stop=0)),
                    "sum",
                    column="weight",
                )
            },
            neighborhoods={"graph": api.NeighborhoodSpec((api.GraphLayer((walk,)),))},
        ),
        api.BatchSpec(
            inputs={
                "root": api.Input(
                    api.EntitySource(),
                    api.Fields((api.Encode("w_sum", api.Raw()),)),
                    api.Separate(),
                ),
                "graph": api.Input(api.NeighborhoodSource("graph"), api.Graph(), None),
            },
            batching=api.Batching(max_samples=4),
        ),
    )
    engine = api.DiskGraphEngine(num_threads=1)
    with api.prepare(contract, dataset, engine) as plan, plan.materialize(anchors) as task:
        batch = next(iter(task.batches(output_format="model")))
        root_col = batch.inputs["root"]
        vals = root_col["w_sum"]["values"].tolist()
        assert len(vals) > 0
        meta = json.loads((engine.index / "index_metadata.json").read_text())
        assert {n["name"] for n in meta["node_types"]} == {"copurchase", "products"}


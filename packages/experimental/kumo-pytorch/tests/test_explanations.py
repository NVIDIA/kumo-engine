# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explanation records: one format, Parquet and JSON, saved with the artifact, from serving."""

from __future__ import annotations

import datetime as dt
import itertools
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

import kumo.pytorch as kp
from kumo.pytorch import explain
from kumo.pytorch.serving import ServingAssembler
from kumo.pytorch.units import units_fingerprint
from tests import lifecycle_app as shop

ROOT = Path(__file__).resolve().parents[1]
USER = 3
REQUEST = kp.SampleRequest("u3", USER, shop.TRAIN_AT)
WEEKS = {"week": kp.Unit("purchases", bucket="week")}
IDENTITY = explain.ModelIdentity("sha256:a", "sha256:c", "sha256:i", "sha256:w", "1.0")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A saved artifact, its model, and a serving assembler over it."""

    torch.manual_seed(0)
    training = shop.anchors(shop.TRAIN_AT, split="train")
    with kp.prepare(shop.contract(), shop.dataset(shop.tables()), kp.InMemoryEngine()) as plan:
        with plan.materialize(training, fit_split="train") as task:
            artifact = task.to_artifact()
            model = shop.ActivityModel(task.output_schema).eval()
    directory = tmp_path_factory.mktemp("artifact")
    artifact.save(directory)
    return kp.Artifact.load(directory), model


def _kernel_shap(value, n: int) -> tuple[np.ndarray, float]:
    """Kernel SHAP over every coalition: Shapley-kernel weighted least squares with the
    empty and full coalitions as constraints. Returns the values and v(empty)."""

    coalitions = [c for size in range(1, n) for c in itertools.combinations(range(n), size)]
    empty, full = value(()), value(tuple(range(n)))
    if n == 1:
        return np.array([full - empty]), empty
    x = np.zeros((len(coalitions), n))
    for row, members in enumerate(coalitions):
        x[row, list(members)] = 1
    sizes = x.sum(1)
    weights = (n - 1) / (np.array([math.comb(n, int(s)) for s in sizes]) * sizes * (n - sizes))
    y = np.array([value(c) for c in coalitions]) - empty
    # Eliminate the last player with sum(phi) = full - empty.
    a = x[:, :-1] - x[:, -1:]
    b = y - x[:, -1] * (full - empty)
    w = np.sqrt(weights)
    head = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
    return np.append(head, (full - empty) - head.sum()), empty


def _exact_shapley(value, n: int) -> np.ndarray:
    """The Shapley formula, computed independently of `_kernel_shap`."""

    phi = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for size in range(n):
            for subset in itertools.combinations(others, size):
                weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
                phi[i] += weight * (value(tuple(sorted((*subset, i)))) - value(subset))
    return phi


def _unit_shap(server, rows, request, model, budget=None) -> explain.Explanation:
    """Kernel SHAP with weeks of purchases as players, through perturb and the adapter."""

    adapter = explain.ModuleAdapter(model, ["active"])
    units = server.units(rows, request, units=WEEKS)
    n = len(units)
    coalitions = [c for size in range(n + 1) for c in itertools.combinations(range(n), size)]
    if budget is not None and len(coalitions) > budget:
        raise AssertionError("a test explainer plans within its budget")
    variants = [
        [edit for i in range(n) if i not in kept for edit in units[i].edits()]
        for kept in coalitions
    ]
    (batch,) = server.perturb(rows, request, variants, units=WEEKS)
    scores = adapter.score(batch)[:, 0].double().numpy()
    table = dict(zip(coalitions, scores[1:].tolist(), strict=True))
    phi, empty = _kernel_shap(table.__getitem__, n)
    identity = explain.ModelIdentity.of(server_artifact(server), model.state_dict())
    return explain.Explanation(
        method="kernel_shap",
        identity=identity,
        attributions=[explain.Attribution.of_unit(u, v) for u, v in zip(units, phi, strict=True)],
        parameters={"coalitions": len(coalitions), "players": "week"},
        sample_id=request.sample_id,
        entity_id=request.entity_id,
        as_of_time=request.as_of_time,
        output="active",
        prediction=float(scores[0]),
        baseline_score=empty,
        additive=True,
        units=WEEKS,
    )


_ARTIFACTS: dict[int, kp.Artifact] = {}


def server_artifact(server) -> kp.Artifact:
    return _ARTIFACTS[id(server)]


def _server(artifact: kp.Artifact) -> ServingAssembler:
    server = ServingAssembler(artifact)
    _ARTIFACTS[id(server)] = artifact
    return server


def _ablation(artifact, model, users) -> explain.Explanation:
    """Global column importance: mean |score change| when a column's cells take Marginal draws."""

    columns = [("users", "segment"), ("purchases", "amount"), ("purchases", "category")]
    data = shop.dataset(shop.tables())
    with kp.prepare(artifact.contract, data, kp.InMemoryEngine(), inference=True) as plan:
        training = shop.anchors(shop.TRAIN_AT, split="train")
        with plan.materialize(training, fitted=artifact.fitted_state) as task:
            baselines = kp.Baselines(
                artifact,
                {column: kp.Marginal() for column in columns},
                dataset=data,
                seed=0,
                population=task,
            )
    adapter = explain.ModuleAdapter(model, ["active"])
    server = _server(artifact)
    totals = dict.fromkeys(columns, 0.0)
    for user in users:
        rows = shop.rows_for(user, shop.TRAIN_AT)
        request = kp.SampleRequest(f"u{user}", user, shop.TRAIN_AT)
        variants = []
        for table, column in columns:
            key = "user_id" if table == "users" else "purchase_id"
            cells = [(table, row[key], column) for row in rows[table]]
            variants.append(list(baselines.edits(request, cells).edits))
        (batch,) = server.perturb(rows, request, variants)
        scores = adapter.score(batch)[:, 0].double()
        for column, score in zip(columns, scores[1:].tolist(), strict=True):
            totals[column] += abs(score - scores[0].item()) / len(users)
    return explain.Explanation(
        method="marginal_ablation",
        identity=explain.ModelIdentity.of(artifact, model.state_dict()),
        attributions=[
            explain.Attribution(value, table=table, column=column)
            for (table, column), value in totals.items()
        ],
        parameters={"anchors": len(users), "seed": 0},
        scope="global",
        output="active",
        baselines=baselines.record(),
    )


# -- the format -----------------------------------------------------------------------


def _awkward() -> explain.Explanations:
    """Records with mixed key types, bytes, timestamps, nulls and non-finite values."""

    utc = dt.UTC
    local = explain.Explanation(
        method="kernel_shap",
        identity=IDENTITY,
        attributions=[
            explain.Attribution(np.float32(0.5), table="t", key=3, column="c", time=1_700_000_000),
            explain.Attribution(
                -0.25, table="t", key="3", time=dt.datetime(2024, 1, 1, tzinfo=utc)
            ),
            explain.Attribution(1e-300, key=b"\x00\xff", time=dt.date(2024, 1, 2)),
            explain.Attribution(0.0, key=None, unit="day", label=dt.date(2024, 1, 2)),
            explain.Attribution(float("nan"), key=(1, "a"), input="recent", index=(0, 2)),
            explain.Attribution(float("-inf"), key=np.int64(7), keys=(b"\x01", None, 2, "x")),
            explain.Attribution(2.0, unit="w", label=None, path=(dt.datetime(2024, 1, 1), "a")),
        ],
        parameters={"nsamples": 64, "players": ["a", "b"], "nested": {"k": None}},
        sample_id="s1",
        entity_id=b"\x02",
        as_of_time=dt.datetime(2024, 1, 2, 3, 4, 5, 123456),
        output="active",
        candidate=None,
        horizon=7,
        prediction=0.75,
        baseline_score=0.5,
        additive=True,
        baselines=[{"level": "source", "table": "t", "column": "c", "value": None, "seed": 0}],
        units={"day": kp.Unit("t", bucket="day")},
    )
    other = explain.Explanation(
        method="integrated_gradients",
        identity=explain.ModelIdentity("sha256:a", "sha256:c", "sha256:i"),
        attributions=[],
        sample_id=11,
        entity_id=11,
        as_of_time=1_700_000_000,
    )
    overall = explain.Explanation(
        method="permutation",
        identity=IDENTITY,
        attributions=[
            explain.Attribution(0.1, table="t", column="c"),
            explain.Attribution(0.2, unit="day"),
        ],
        scope="global",
    )
    return explain.Explanations((local, other, overall))


def test_records_round_trip_through_parquet_and_json_without_loss(tmp_path):
    records = _awkward()
    (local, other, _overall) = records
    assert local.attributions[0].value == 0.5 and isinstance(local.attributions[0].value, float)
    assert local.attributions[5].key == 7 and type(local.attributions[5].key) is int
    assert local.parameters["players"] == ("a", "b")
    assert local.units_fingerprint == units_fingerprint(local.units)
    assert other.residual is None and other.units_fingerprint is None

    records.write_parquet(tmp_path / "records.parquet")
    (tmp_path / "records.json").write_text(records.to_json())
    from_parquet = explain.Explanations.read_parquet(tmp_path / "records.parquet")
    from_json = explain.Explanations.from_json((tmp_path / "records.json").read_text())
    assert from_parquet == records and from_json == records
    assert explain.Explanations.from_json(from_parquet.to_json()) == records
    # types survive, not just equality under coercion
    keys = [a.key for a in from_parquet[0].attributions]
    assert [type(k) for k in keys] == [int, str, bytes, type(None), tuple, int, type(None)]
    times = [a.time for a in from_json[0].attributions]
    assert times[1] == dt.datetime(2024, 1, 1, tzinfo=dt.UTC) and times[1].tzinfo is not None
    assert times[2] == dt.date(2024, 1, 2) and not isinstance(times[2], dt.datetime)
    assert math.isnan(from_parquet[0].attributions[4].value)
    assert from_json[0].entity_id == b"\x02" and from_json[1].entity_id == 11
    assert from_json[0].units == {"day": kp.Unit("t", bucket="day")}
    # The Parquet file is ordinary: one row per record, readable without this package.
    table = pq.read_table(tmp_path / "records.parquet")
    assert table.num_rows == 3 and table["scope"].to_pylist() == ["local", "local", "global"]
    residuals = table["residual"].to_pylist()
    assert math.isnan(residuals[0]) and residuals[1:] == [None, None]  # a NaN attribution
    json.loads((tmp_path / "records.json").read_text())  # strict JSON: no NaN literals


def _both_ways(records: explain.Explanations) -> list[explain.Explanations]:
    return [
        explain.Explanations.read_parquet(records.parquet_bytes()),
        explain.Explanations.from_json(records.to_json()),
    ]


def test_nanosecond_times_and_pandas_nulls_keep_their_values():
    pd = pytest.importorskip("pandas")
    import pyarrow as pa

    exact = 1_704_067_200_123_456_789  # 2024-01-01T00:00:00.123456789Z
    inputs = [
        pd.Timestamp(exact, unit="ns", tz="UTC"),
        pd.Timestamp(exact, unit="ns"),  # no zone: read as UTC
        np.datetime64(exact, "ns"),
    ]
    for value in inputs:
        record = explain.Explanation("m", IDENTITY, (), as_of_time=value)
        for loaded in _both_ways(explain.Explanations([record])):
            assert loaded[0] == record
            assert loaded[0].as_of_time.cast(pa.int64()).as_py() == exact
    micro = pd.Timestamp("2024-01-01T00:00:00.123456Z")
    record = explain.Explanation(
        "m", IDENTITY, (), as_of_time=micro, sample_id=np.datetime64(1, "s")
    )
    assert record.as_of_time == micro.to_pydatetime()
    assert record.sample_id == dt.datetime(1970, 1, 1, 0, 0, 1)
    for null in (pd.NA, pd.NaT, np.datetime64("NaT")):
        record = explain.Explanation("m", IDENTITY, (), entity_id=null)
        assert record.entity_id is None
        assert all(loaded[0] == record for loaded in _both_ways(explain.Explanations([record])))


def test_empty_keys_and_labels_survive_parquet():
    attribution = explain.Attribution(1.0, key=(), label=(), time=())
    records = explain.Explanations([explain.Explanation("m", IDENTITY, [attribution])])
    for loaded in _both_ways(records):
        (got,) = loaded[0].attributions
        assert (got.key, got.label, got.time, got.path, got.keys) == ((), (), (), (), ())
        assert loaded == records


def test_records_take_only_contract_units_so_a_saved_artifact_always_loads():
    g8 = explain.EditGroup("one", (kp.DeleteRows("purchases", [1]),))
    with pytest.raises(TypeError, match="not contract Unit declarations"):
        explain.Explanation("m", IDENTITY, (), units={"one": g8})
    with pytest.raises(TypeError, match="not contract Unit declarations"):
        explain.Explanation("m", IDENTITY, (), units={"one": "day"})


def test_a_record_without_a_weights_hash_fails_a_weights_check(trained):
    artifact, model = trained
    record = explain.Explanation("m", explain.ModelIdentity.of(artifact), ())
    explain.Explanations([record]).check(artifact)
    with pytest.raises(ValueError, match="written for weights None"):
        explain.Explanations([record]).check(artifact, model.state_dict())


def test_a_tampered_residual_or_foreign_document_is_refused():
    record = explain.Explanation(
        "shap",
        IDENTITY,
        [explain.Attribution(0.25)],
        prediction=1.0,
        baseline_score=0.5,
        additive=True,
    )
    assert record.residual == 0.25
    document = json.loads(explain.Explanations([record]).to_json())
    document["records"][0]["prediction"] = 0.9
    with pytest.raises(ValueError, match="residual does not match"):
        explain.Explanations.from_json(json.dumps(document))
    with pytest.raises(ValueError, match="not an explanations document"):
        explain.Explanations.from_json('{"records": []}')
    with pytest.raises(ValueError, match="a global explanation names no anchor"):
        explain.Explanation("m", IDENTITY, [], scope="global", sample_id="s")
    with pytest.raises(TypeError, match="ModelIdentity"):
        explain.Explanation("m", {"artifact": "a"}, [])
    with pytest.raises(ValueError, match="is not that of units"):
        explain.Explanation("m", IDENTITY, [], units=WEEKS, units_fingerprint="sha256:x")


def test_weights_fingerprint_names_the_exact_weights():
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    state = model.state_dict()
    fingerprint = explain.weights_fingerprint(state)
    assert fingerprint == explain.weights_fingerprint({k: v.clone() for k, v in state.items()})
    assert fingerprint == explain.weights_fingerprint(dict(reversed(list(state.items()))))
    changed = {k: v.clone() for k, v in state.items()}
    changed["bias"][0] += 1e-7
    assert explain.weights_fingerprint(changed) != fingerprint
    half = {k: v.to(torch.bfloat16) for k, v in state.items()}
    assert explain.weights_fingerprint(half) != fingerprint


# -- end to end -----------------------------------------------------------------------


def test_kernel_shap_over_units_is_saved_with_the_artifact_and_reloads_in_another_process(
    trained, tmp_path
):
    artifact, model = trained
    server = _server(artifact)
    rows = shop.rows_for(USER, shop.TRAIN_AT)
    local = _unit_shap(server, rows, REQUEST, model)

    # Kernel SHAP over all coalitions equals the Shapley formula, and is complete.
    units = server.units(rows, REQUEST, units=WEEKS)
    assert len(units) >= 3
    adapter = explain.ModuleAdapter(model, ["active"])

    def value(kept):  # independent: one perturb call per coalition
        removed = [e for i in range(len(units)) if i not in kept for e in units[i].edits()]
        (batch,) = server.perturb(rows, REQUEST, [removed])
        return adapter.score(batch)[1, 0].item()

    exact = _exact_shapley(value, len(units))
    np.testing.assert_allclose([a.value for a in local.attributions], exact, atol=1e-6)
    assert abs(local.residual) < 1e-6
    assert local.units_fingerprint == replace(artifact.contract, units=WEEKS).units_fingerprint
    assert local.identity.weights == explain.weights_fingerprint(model.state_dict())
    assert local.identity.contract == artifact.contract.fingerprint

    overall = _ablation(artifact, model, users=range(1, 13))
    assert overall.scope == "global" and overall.residual is None
    assert {(a.table, a.column) for a in overall.attributions} == {
        ("users", "segment"),
        ("purchases", "amount"),
        ("purchases", "category"),
    }
    assert all(a.value >= 0 for a in overall.attributions)
    assert {r["baseline"] for r in overall.baselines} == {"Marginal"}

    records = explain.Explanations((local, overall))
    artifact.with_explanations(records).save(tmp_path / "explained")
    assert (tmp_path / "explained" / "explanations" / "records.parquet").is_file()

    # A fresh process loads the artifact with its explanations.
    code = (
        "import sys, kumo.pytorch as kp\n"
        "sys.stdout.write(kp.Artifact.load(sys.argv[1]).explanations.to_json())\n"
    )
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}"}
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "explained")],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    reloaded = explain.Explanations.from_json(result.stdout)
    assert reloaded == records
    assert kp.Artifact.load(tmp_path / "explained").explanations == records
    assert abs(reloaded[0].residual) < 1e-6

    # Every key resolves to a source row, by a plain lookup in the data.
    purchases = {row["purchase_id"]: row for row in shop.tables()["purchases"]}
    for attribution in reloaded[0].attributions:
        assert attribution.table == "purchases" and attribution.keys
        for key in attribution.keys:
            row = purchases[key]
            assert row["user_id"] == USER and row["at"] <= shop.TRAIN_AT
            week = dt.datetime.fromtimestamp(row["at"], dt.UTC)
            assert attribution.label <= week < attribution.label + dt.timedelta(days=7)


def test_explanations_in_the_artifact_are_checked_on_load(trained, tmp_path):
    artifact, model = trained
    identity = explain.ModelIdentity.of(artifact, model.state_dict())
    record = explain.Explanation(
        "m", identity, [explain.Attribution(1.0, table="users", column="segment")], scope="global"
    )
    plain = tmp_path / "plain"
    artifact.save(plain)
    assert kp.Artifact.load(plain).explanations is None  # older artifacts load as before

    saved = tmp_path / "saved"
    artifact.with_explanations([record]).save(saved)
    path = saved / "explanations" / "records.parquet"
    data = bytearray(path.read_bytes())

    tampered = explain.Explanations(
        [
            explain.Explanation(
                "m", identity, [explain.Attribution(2.0, table="users")], scope="global"
            )
        ]
    )
    tampered.write_parquet(path)
    with pytest.raises(ValueError, match="does not match the digest"):
        kp.Artifact.load(saved)
    path.write_bytes(bytes(data))
    assert kp.Artifact.load(saved).explanations == explain.Explanations([record])

    (saved / "explanations" / "extra.json").write_text("{}")
    with pytest.raises(ValueError, match="not recorded in manifest.json"):
        kp.Artifact.load(saved)
    (saved / "explanations" / "extra.json").unlink()
    path.unlink()
    with pytest.raises(FileNotFoundError, match="which its manifest records"):
        kp.Artifact.load(saved)

    # An unrecorded explanations folder beside an older artifact is refused too.
    (plain / "explanations").mkdir()
    (plain / "explanations" / "records.parquet").write_bytes(bytes(data))
    with pytest.raises(ValueError, match="not recorded in manifest.json"):
        kp.Artifact.load(plain)

    foreign = explain.Explanation("m", IDENTITY, [], scope="global")
    with pytest.raises(ValueError, match="written for artifact"):
        artifact.with_explanations([foreign])
    with pytest.raises(ValueError, match="written for weights"):
        explain.Explanations([record]).check(artifact, {"w": torch.zeros(1)})


def test_saving_without_a_background_or_explanations_over_an_artifact_that_had_them(
    trained, tmp_path
):
    artifact, model = trained
    identity = explain.ModelIdentity.of(artifact, model.state_dict())
    record = explain.Explanation(
        "m", identity, [explain.Attribution(1.0, table="users", column="segment")], scope="global"
    )
    training = shop.anchors(shop.TRAIN_AT, split="train")
    data = shop.dataset(shop.tables())
    with kp.prepare(artifact.contract, data, kp.InMemoryEngine(), inference=True) as plan:
        with plan.materialize(training, fitted=artifact.fitted_state) as task:
            background = task.background(3)
    saved = tmp_path / "saved"
    artifact.with_background(background).with_explanations([record]).save(saved)
    loaded = kp.Artifact.load(saved)
    assert loaded.background == background
    assert loaded.explanations == explain.Explanations([record])
    artifact.save(saved)
    loaded = kp.Artifact.load(saved)
    assert loaded.background is None and loaded.explanations is None
    assert loaded == artifact
    assert not (saved / "background.json").exists()
    assert not (saved / "explanations" / "records.parquet").exists()


def test_serving_returns_explanations_with_scores_within_a_budget(trained):
    artifact, model = trained
    server = _server(artifact)
    users = (3, 4)
    rows = {"users": [], "purchases": []}
    for user in users:
        for name, values in shop.rows_for(user, shop.TRAIN_AT).items():
            rows[name].extend(values)
    requests = [kp.SampleRequest(f"u{user}", user, shop.TRAIN_AT) for user in users]

    def explainer(server, rows, request, budget):
        return _unit_shap(server, rows, request, model, budget)

    plain = server.assemble(rows, requests)
    batches = server.assemble(rows, requests, batch_size=1, explain=explainer, explain_budget=64)
    assert "explanations" not in plain[0].metadata
    assert [len(b.metadata["explanations"]) for b in batches] == [1, 1]
    for batch, request in zip(batches, requests, strict=True):
        (record,) = batch.metadata["explanations"]
        assert record.sample_id == request.sample_id
        with torch.no_grad():
            score = model(batch).item()
        assert record.prediction == pytest.approx(score, abs=1e-6)
        assert abs(record.residual) < 1e-6
    torch.testing.assert_close(
        batches[0].inputs["recent"]["amount"]["values"][0],
        plain[0].inputs["recent"]["amount"]["values"][0],
    )

    def greedy(server, rows, request, budget):
        server.perturb(rows, request, [[]] * (budget + 1))

    with pytest.raises(ValueError, match="past its explain_budget"):
        server.assemble(rows, requests, explain=greedy, explain_budget=4)
    # The budget ends with the call.
    server.perturb(rows, requests[0], [[]] * 10)


def test_decoded_attributions_become_records(trained):
    artifact, model = trained
    server = _server(artifact)
    rows = shop.rows_for(USER, shop.TRAIN_AT)
    (batch,) = server.assemble(rows, [REQUEST], provenance=True)
    amounts = batch.inputs["recent"]["amount"]["values"]
    decoded = explain.decode(batch, {"recent.amount.values": torch.ones_like(amounts)})
    attributions = explain.Attribution.from_decoded(decoded)
    valid = int(batch.inputs["recent"]["valid"].sum())
    assert len(attributions) == valid
    purchases = {row["purchase_id"] for row in rows["purchases"]}
    for attribution in attributions:
        assert attribution.table == "purchases" and attribution.key in purchases
        assert attribution.input == "recent" and attribution.field == "amount"
        assert len(attribution.index) == 2
    record = explain.Explanation(
        "ones", explain.ModelIdentity.of(artifact), attributions, sample_id="u3"
    )
    assert explain.Explanations.from_json(explain.Explanations([record]).to_json())[0] == record


def test_column_scores_convert_to_the_platform_schema():
    kumoapi = pytest.importorskip("kumoapi.explain")
    scores = explain.Explanations([_awkward()[2], _awkward()[0]]).to_gradient_score()
    assert isinstance(scores, kumoapi.GraphGradientScore)
    assert scores["t"]["c"] == pytest.approx(0.1 + 0.5)
    assert set(scores.tables) == {"t"}

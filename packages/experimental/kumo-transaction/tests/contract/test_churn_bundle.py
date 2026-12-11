# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A pragma_like run keeps its exact fitted churn arm, and reuse keeps its run.

One tiny CPU run of the pragma_like recipe, shrunk to its smoke model, on a
generated lab book read through a columnar token cache, driven as the
reference run is: `train`, then `report --reuse-checkpoint`. The report must
leave the trained config, tokenizer state, and checkpoint as they were, and
write a churn bundle whose arm, loaded by a fresh scorer, replays the
evaluation at the parity gates. Runs of another composition get no bundle.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
import yaml
from tests.support.churn_run import churn_run_config

from tfm.cli.recipe import run_command
from tfm.config import load_recipe_config
from tfm.contracts.errors import SchemaError, UnsupportedCombinationError
from tfm.contracts.schema import LifelongItem
from tfm.data.adapters.pragmatiq import (
    events_table_from_records,
    load_events,
    load_pragmatiq_dataset,
    load_profiles,
    profiles_table_from_records,
)
from tfm.data.synthetic.lab_book import CHURN_ISSUED, lab_book_records
from tfm.evaluation.fraud.metrics import classification_metrics
from tfm.inference.churn_bundle import (
    CHURN_ARM,
    CHURN_BUNDLE_DIR,
    CHURN_GRANULARITY,
    CHURN_READOUT,
    CONTROL_MARGIN,
    EMBEDDING_ATOL,
    SCORE_ATOL,
    TOKEN_DIGESTS,
    ChurnBundleError,
    ChurnParityError,
    ChurnScorer,
    churn_bundle_problems,
    classifier_scores,
    read_churn_bundle,
    verify_churn_parity,
    write_churn_bundle,
)
from tfm.inference.kvt_run import (
    CHECKPOINT,
    CONFIG_BINDING,
    RESOLVED_CONFIG,
    TOKENIZER_BINDING,
    TOKENIZER_STATE,
    TOKENIZER_STATE_MANIFEST,
    AsOf,
    checkpoint_metadata,
)
from tfm.runtime.evaluate import ScoringExport
from tfm.runtime.scoring import export_churn_bundle

pytest.importorskip("xgboost")
pytest.importorskip("sklearn")

RECIPES = Path(__file__).parents[2] / "recipes"
TRAINED_FILES = (
    RESOLVED_CONFIG,
    TOKENIZER_STATE,
    TOKENIZER_STATE_MANIFEST,
    "tokenizer_manifest.json",
    CHECKPOINT,
)
BUNDLE_FILES = {"bundle.json", "featurizer.json", "classifier.ubj", "heldout.npz", "train.npz"}
ADDITIVE_RECORDS = (
    "recipe",
    "model",
    "readout",
    "inference_precision",
    "evaluation_layout",
    "environment",
)
"""What `bundle.json` gained after the first bundles of format version 1 were written."""


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _files(run: Path) -> dict[str, str]:
    return {path.name: _digest(path) for path in sorted(run.iterdir()) if path.is_file()}


def _book(root: Path, users: list[str]) -> Any:
    return load_pragmatiq_dataset(root, users=users, load_labels=False, attach_fraud_labels=False)


@pytest.fixture(scope="module")
def churn_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("churn")
    config_path, raw = churn_run_config(root)
    run = root / "run"
    run_command("train", config_path=config_path, run_dir=run, device="cpu")
    trained = {name: _digest(run / name) for name in TRAINED_FILES}
    run_command("report", config_path=config_path, run_dir=run, device="cpu", reuse_checkpoint=True)
    return {"run": run, "book": Path(raw["data"]["path"]), "raw": raw, "trained": trained}


@pytest.fixture(scope="module")
def scorer(churn_run: dict[str, Any]) -> ChurnScorer:
    return ChurnScorer.load(churn_run["run"], device="cpu")


def test_reuse_keeps_the_trained_config_state_and_checkpoint(churn_run: dict[str, Any]) -> None:
    run = churn_run["run"]
    assert {name: _digest(run / name) for name in TRAINED_FILES} == churn_run["trained"]
    metadata = checkpoint_metadata(run)
    assert metadata is not None
    assert metadata[CONFIG_BINDING] == _digest(run / RESOLVED_CONFIG)
    assert metadata[TOKENIZER_BINDING] == _digest(run / TOKENIZER_STATE)


def test_reuse_with_another_config_is_refused_before_anything_is_written(
    churn_run: dict[str, Any], tmp_path: Path
) -> None:
    run = churn_run["run"]
    raw = copy.deepcopy(churn_run["raw"])
    raw["evaluation"]["precision_at_k"] = 7
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    before = _files(run)
    with pytest.raises(SchemaError, match=r"evaluation\.precision_at_k"):
        run_command("report", config_path=changed, run_dir=run, device="cpu", reuse_checkpoint=True)
    assert _files(run) == before


def test_the_report_writes_and_records_the_churn_bundle(churn_run: dict[str, Any]) -> None:
    run = churn_run["run"]
    recorded = json.loads((run / "probe_manifest.json").read_text())["churn_bundle"]
    assert recorded["written"] is True and recorded["arm"] == CHURN_ARM
    assert {p.name for p in (run / CHURN_BUNDLE_DIR).iterdir()} == BUNDLE_FILES
    manifest = read_churn_bundle(run)
    assert manifest["model"] == CHURN_GRANULARITY and manifest["readout"] == CHURN_READOUT
    assert manifest["recipe"] and manifest["inference_precision"] == "fp32"
    checkpoint = manifest["checkpoint"]
    assert checkpoint["sha256"] == _digest(run / CHECKPOINT)
    assert checkpoint[CONFIG_BINDING] == _digest(run / RESOLVED_CONFIG)
    assert checkpoint[TOKENIZER_BINDING] == _digest(run / TOKENIZER_STATE)
    assert manifest["classifier"]["replay_max_abs_diff"] == 0.0
    assert manifest["label"]["as_of_times"] == [CHURN_ISSUED.isoformat()]
    heldout, train = manifest["heldout"], manifest["train"]
    assert recorded["heldout_rows"] == heldout["rows"]
    assert 0 < heldout["positive"] < heldout["rows"] and 0 < train["positive"] < train["rows"]
    layout = manifest["evaluation_layout"]
    assert layout["rows"] == heldout["rows"] and layout["minibatch_size"] > 0
    assert min(layout["events"], layout["tokens_per_event"], layout["profile_tokens"]) > 0
    environment = manifest["environment"]
    assert environment["device_type"] == "cpu" and environment["torch"] == torch.__version__
    assert manifest["profiles"]["as_of_range"] is not None
    bundle = run / CHURN_BUNDLE_DIR
    with np.load(bundle / "train.npz") as train_rows, np.load(bundle / "heldout.npz") as rows:
        assert len(train_rows["entity_ids"]) == train["rows"]
        assert len(rows["entity_ids"]) == heldout["rows"]
        assert len(set(rows[TOKEN_DIGESTS].tolist())) > 1
        assert not set(train_rows["entity_ids"].tolist()) & set(rows["entity_ids"].tolist())


def test_the_bundle_holds_the_arm_that_scored_the_evaluation(
    churn_run: dict[str, Any], scorer: ChurnScorer
) -> None:
    """The reported metric, the stored scores, and the loaded classifier are one fitted arm."""
    heldout = scorer.heldout()
    reported = json.loads((churn_run["run"] / "metrics.json").read_text())[CHURN_ARM]
    k = churn_run["raw"]["evaluation"]["precision_at_k"]
    assert classification_metrics(heldout["labels"], heldout["scores"], k=k) == pytest.approx(
        reported, nan_ok=True
    )
    replay = classifier_scores(scorer.classifier, heldout["raw_features"], heldout["embeddings"])
    np.testing.assert_array_equal(replay, heldout["scores"])
    assert len(scorer.feature_names) == heldout["raw_features"].shape[1]
    assert scorer.composition["model"] == CHURN_GRANULARITY
    assert scorer.composition["readout"] == CHURN_READOUT


def test_a_fresh_scorer_replays_every_held_out_row_in_the_stored_layout(
    churn_run: dict[str, Any], scorer: ChurnScorer, tmp_path: Path
) -> None:
    users = scorer.heldout_users(None)
    book = _book(churn_run["book"], users)
    parity = verify_churn_parity(scorer, book.events, book.profiles).require()
    assert parity.layout == "stored" and parity.n_rows == len(scorer.heldout()["entity_ids"])
    assert parity.token_mismatches == 0 and parity.history_length_mismatches == 0
    assert parity.raw_feature_max_abs_diff == 0.0 and parity.stored_x_score_max_abs_diff == 0.0
    assert parity.embedding_max_abs_diff <= EMBEDDING_ATOL
    assert parity.score_max_abs_diff <= SCORE_ATOL
    assert parity.control_min_embedding_max_abs_diff >= CONTROL_MARGIN * EMBEDDING_ATOL
    assert not parity.setting_mismatches and not parity.unverified
    saved = json.loads((parity.save(tmp_path / "parity") / "parity.json").read_text())
    assert saved["passed"] is True and saved["measured"]["score_max_abs_diff"] <= SCORE_ATOL
    assert len(saved["embedding_max_abs_diff_by_dimension"]) == scorer.n_embedding_features
    assert (tmp_path / "parity" / "parity_cases.csv").is_file()


def test_a_held_out_subset_is_gated_except_its_end_to_end_scores(
    churn_run: dict[str, Any], scorer: ChurnScorer
) -> None:
    users = scorer.heldout_users(16)
    book = _book(churn_run["book"], users)
    parity = verify_churn_parity(scorer, book.events, book.profiles).require()
    assert parity.layout == "other" and parity.n_rows == len(users)
    assert 0 < parity.n_positive < parity.n_rows
    assert parity.token_mismatches == 0 and parity.raw_feature_max_abs_diff == 0.0
    assert parity.embedding_max_abs_diff <= EMBEDDING_ATOL
    assert parity.rows_moved == int((parity.cases["score_abs_diff"] > SCORE_ATOL).sum())


def test_swapped_profiles_fail_parity(churn_run: dict[str, Any], scorer: ChurnScorer) -> None:
    users = scorer.heldout_users(16)
    book = _book(churn_run["book"], users)
    profiles = {profile.entity_id: profile for profile in book.profiles}
    a, b = next(
        (a, b)
        for a in users
        for b in users
        if a < b and profiles[a].attributes != profiles[b].attributes
    )
    profiles[a], profiles[b] = (
        dataclasses.replace(profiles[b], entity_id=a),
        dataclasses.replace(profiles[a], entity_id=b),
    )
    parity = verify_churn_parity(scorer, book.events, profiles, users=[a, b])
    assert not parity.passed and parity.token_mismatches == 2
    with pytest.raises(ChurnParityError, match="rows' tokens differ"):
        parity.require()


def test_a_full_window_read_without_its_latest_event_fails_the_replay(
    churn_run: dict[str, Any], scorer: ChurnScorer
) -> None:
    """A history extractor one event stale: each user's latest event is missing. Where the
    window was full, an older event refills it, so the history lengths still match; the
    frozen embedding gate must fail the replay all the same."""
    users = scorer.heldout_users(None)
    book = _book(churn_run["book"], users)
    heldout = scorer.heldout()
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    requests = [
        AsOf(str(user), epoch + timedelta(microseconds=int(as_of)))
        for user, as_of in zip(heldout["entity_ids"], heldout["as_of_us"], strict=True)
    ]
    full = scorer.histories(book.events, requests)
    latest = {(s.entity_id, s.events[-1].event_id) for s in full if s.events}
    stale = [e for e in book.events if (e.entity_id, e.event_id) not in latest]
    refilled = scorer.histories(stale, requests)
    window = churn_run["raw"]["data"]["sequence_length"]
    capped = [
        old.entity_id
        for old, new in zip(full, refilled, strict=True)
        if len(old.events) == len(new.events) == window
    ]
    assert capped, f"no held-out history fills the {window}-event window and refills"
    for old, new in zip(full, refilled, strict=True):
        if old.entity_id in capped:
            assert [e.event_id for e in new.events[1:]] == [e.event_id for e in old.events[:-1]]
    parity = verify_churn_parity(scorer, stale, book.profiles, users=capped)
    assert parity.history_length_mismatches == 0
    assert parity.embedding_max_abs_diff > EMBEDDING_ATOL
    with pytest.raises(ChurnParityError, match="an embedding component differs"):
        parity.require()


def test_the_score_does_not_read_the_user_id(
    churn_run: dict[str, Any], scorer: ChurnScorer
) -> None:
    source = scorer.heldout_users(2)[0]
    book = _book(churn_run["book"], [source])
    new = "u_rekeyed_00001"
    events = [dataclasses.replace(event, entity_id=new) for event in book.events]
    profile = dataclasses.replace(book.profiles[0], entity_id=new)
    own = scorer.score(book.events, book.profiles, [AsOf(source, CHURN_ISSUED)])
    rekeyed = scorer.score(events, [profile], [AsOf(new, CHURN_ISSUED)])
    np.testing.assert_array_equal(rekeyed.embeddings, own.embeddings)
    np.testing.assert_array_equal(rekeyed.raw_features, own.raw_features)
    assert rekeyed.scores["churn_score"].iloc[0] == own.scores["churn_score"].iloc[0]


def test_a_user_no_stage_saw_is_scored_from_its_own_rows(scorer: ChurnScorer) -> None:
    """Rows generated with another seed, under an id the run's book does not hold, read
    through the adapter's own record loaders; nothing after the as-of time is read."""
    records = lab_book_records(8, seed=1)
    new = "u_unseen_00001"
    request = AsOf(new, CHURN_ISSUED)
    for source in sorted({row["user_id"] for row in records["events"]}):
        rows = [{**row, "user_id": new} for row in records["events"] if row["user_id"] == source]
        events = load_events(events_table_from_records(rows))
        try:
            scorer.histories(events, [request])
        except SchemaError:
            continue
        profile_rows = [
            {**row, "user_id": new} for row in records["profiles"] if row["user_id"] == source
        ]
        break
    else:
        pytest.fail("No generated user has an event before the as-of time.")
    profiles = load_profiles(profiles_table_from_records(profile_rows))
    checked = scorer.check_input(events, profiles)
    assert checked["encoder_knows"].all() and checked["classifier_reads"].any()
    result = scorer.score(events, profiles, [request])
    score = float(result.scores["churn_score"].iloc[0])
    assert 0.0 <= score <= 1.0 and np.isfinite(result.embeddings).all()
    assert result.scores["history_length"].iloc[0] > 0

    after = CHURN_ISSUED + timedelta(days=1)
    later = dataclasses.replace(events[-1], event_id=f"{new}:later", event_timestamp=after)
    profile = profiles[0]
    key = profile.lifelong[0].key if profile.lifelong else "account_opened"
    milestone = LifelongItem(key=key, timestamp=after)
    future = scorer.score(
        [*events, later],
        [dataclasses.replace(profile, lifelong=(*profile.lifelong, milestone))],
        [request],
    )
    np.testing.assert_array_equal(future.embeddings, result.embeddings)
    np.testing.assert_array_equal(future.raw_features, result.raw_features)
    assert future.scores["churn_score"].iloc[0] == score


def test_a_bundle_written_before_the_additive_records_still_loads(
    churn_run: dict[str, Any], tmp_path: Path
) -> None:
    """The composition comes from the bound config; what nothing recorded is unverified."""
    copied = tmp_path / "run"
    shutil.copytree(churn_run["run"], copied)
    bundle = copied / CHURN_BUNDLE_DIR
    manifest = json.loads((bundle / "bundle.json").read_text())
    for key in ADDITIVE_RECORDS:
        del manifest[key]
    for key in ("as_of_range", "rows_with_profile_after_as_of"):
        del manifest["profiles"][key]
    with np.load(bundle / "heldout.npz") as data:
        rows = {name: data[name] for name in data.files if name != TOKEN_DIGESTS}
    np.savez(bundle / "heldout.npz", **rows)
    manifest["heldout"]["sha256"] = _digest(bundle / "heldout.npz")
    (bundle / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n")

    loaded = ChurnScorer.load(copied, device="cpu")
    assert loaded.composition["model"] == CHURN_GRANULARITY
    assert loaded.composition["readout"] == CHURN_READOUT
    assert loaded.recorded["inference_precision"] == "fp32"
    assert loaded.recorded_from["device_type"] == "environment.json"
    book = _book(churn_run["book"], loaded.heldout_users(None))
    parity = verify_churn_parity(loaded, book.events, book.profiles).require()
    assert parity.layout == "stored" and parity.token_mismatches is None
    assert parity.score_max_abs_diff <= SCORE_ATOL
    assert any("token digests" in item for item in parity.unverified)
    assert any("float32_matmul_precision" in item for item in parity.unverified)


def test_a_bundle_recording_another_readout_is_refused(
    churn_run: dict[str, Any], tmp_path: Path
) -> None:
    copied = tmp_path / "run"
    shutil.copytree(churn_run["run"], copied)
    path = copied / CHURN_BUNDLE_DIR / "bundle.json"
    manifest = json.loads(path.read_text())
    manifest["readout"] = "last_token"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    with pytest.raises(ChurnBundleError, match="readout 'last_token'"):
        ChurnScorer.load(copied, device="cpu")


def test_a_changed_bundle_file_is_refused(churn_run: dict[str, Any], tmp_path: Path) -> None:
    copied = tmp_path / "run"
    shutil.copytree(churn_run["run"], copied)
    classifier = copied / CHURN_BUNDLE_DIR / "classifier.ubj"
    classifier.write_bytes(classifier.read_bytes() + b"\0")
    with pytest.raises(ChurnBundleError, match="changed after the bundle was written"):
        ChurnScorer.load(copied, device="cpu")


@pytest.mark.parametrize("name", ["config.yaml", "config.scale.yaml"])
def test_blueprint_v2_records_no_churn_bundle(name: str, tmp_path: Path) -> None:
    config = load_recipe_config(RECIPES / "blueprint_v2" / name)
    problems = churn_bundle_problems(config)
    assert any("granularity" in problem for problem in problems)
    assert any("readout" in problem for problem in problems)
    recorded = export_churn_bundle(
        tmp_path,
        config,
        ScoringExport(arm=CHURN_ARM),
        {},
        [],
        recipe="blueprint_v2",
        device=torch.device("cpu"),
    )
    assert recorded["written"] is False and "'usr_token'" in recorded["reason"]
    assert not (tmp_path / CHURN_BUNDLE_DIR).exists()


def test_the_writer_refuses_another_composition(tmp_path: Path) -> None:
    config = load_recipe_config(RECIPES / "blueprint_v2" / "config.yaml")
    fitted = SimpleNamespace(
        eval_scores=np.zeros(0), featurizer=SimpleNamespace(history=()), n_embedding_features=0
    )
    with pytest.raises(UnsupportedCombinationError, match=r"model\.composition\.readout"):
        write_churn_bundle(
            tmp_path,
            config=config,
            recipe="blueprint_v2",
            device=torch.device("cpu"),
            fitted=cast(Any, fitted),
            metrics={},
            train_sequences=[],
            train_labels=np.zeros(0),
            eval_sequences=[],
            eval_labels=np.zeros(0),
            eval_batch=cast(Any, None),
            eval_vectors=np.zeros((0, 0)),
            profiles={},
        )
    assert not (tmp_path / CHURN_BUNDLE_DIR).exists()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score six-month churn with a finished pragma_like run's own evaluation arm.

A run of the churn composition (`churn_bundle_problems`: a pragmatiq book, the
key-value-time tokenizer, and the `profile_history` model read through its
`[USR]` slot, `usr_token`) evaluates `churn_6m`: each labelled user's history
and profile as of the label row's `eval_ts`, embedded by the frozen model, then
XGBoost on the last event's own fields, the profile, and the embedding
(`churn_6m_xgboost_raw_embedding`). Its evaluation writes that arm, exactly as
fitted, to `<run_dir>/churn_bundle/` (`write_churn_bundle`):

- `bundle.json`: the format version; the recipe, model, readout, and inference
  precision; the task, arm, label horizon, and score meaning; the SHA-256 of
  the checkpoint and of every bundle file; the tokenizer-state and
  resolved-config SHA-256 the checkpoint was trained with; the evaluation's
  batch layout and the device and builds it ran on; the history rules; and
  the users each stage saw.
- `featurizer.json` and `classifier.ubj`: the fitted raw-feature layout and
  the fitted XGBoost classifier.
- `heldout.npz`: every evaluation row in evaluation order: user, sequence id,
  as-of time, history length, label, the arm's score, its raw features, the
  embedding, and the SHA-256 of the tokens the model read.
- `train.npz`: the classifier's train rows: user, sequence id, as-of time,
  history length, and label.

`ChurnScorer.load` restores the run through `KVTRun.load`, which checks the
checkpoint's bindings, then the arm: every recorded SHA-256, and that the bound
config, the checkpoint, and the rebuilt model are the churn composition. It
trains and fits nothing. `ChurnScorer.score` embeds and scores users from their
events and profiles as of a time. `verify_churn_parity` scores held-out users
afresh from a book and compares with the evaluation's values.

The format is private to this package; the loader refuses any other
`CHURN_BUNDLE_VERSION`. A version-1 bundle written before `bundle.json`
recorded its composition, layout, and environment, and `heldout.npz` its token
digests, still loads: the composition comes from the bound config, the
settings from what the run recorded, and what nothing recorded is named as
unverified instead of being assumed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import platform
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from random import Random
from typing import Any, Literal, TypedDict, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import nn

from tfm.config import RecipeConfig
from tfm.contracts.errors import SchemaError, UnsupportedCombinationError
from tfm.contracts.kvt import KeyValueTimeBatch
from tfm.contracts.schema import EntityProfile, TransactionEvent, TransactionSequence, ensure_utc
from tfm.evaluation.tabular import FittedArm, TabularFeaturizer
from tfm.extras.capability import require_extra
from tfm.inference.kvt_run import (
    CHECKPOINT,
    CONFIG_BINDING,
    KVT_TOKENIZER,
    RESOLVED_CONFIG,
    TOKENIZER_BINDING,
    TOKENIZER_STATE,
    AsOf,
    KVTRun,
    checkpoint_bindings,
    checkpoint_metadata,
    sha256_file,
    token_cache_identity,
)
from tfm.layers.profile_history import ProfileHistoryModel
from tfm.pooling.usr_token import UsrTokenPool, UsrTokenPoolModule

CHURN_TASK = "churn_6m"
CHURN_ARM = f"{CHURN_TASK}_xgboost_raw_embedding"
CHURN_HORIZON_MONTHS = 6
CHURN_GRANULARITY = "profile_history"
CHURN_READOUT = "usr_token"
CHURN_BUNDLE_DIR = "churn_bundle"
CHURN_BUNDLE_FORMAT = "tfm.private.churn-bundle"
CHURN_BUNDLE_VERSION = 1
"""Changes whenever a reader of the previous version would misread a bundle."""

SCORE_LABEL = (
    "probability of churn in the six months after the as-of time, from the run's "
    f"{CHURN_ARM} classifier"
)
HISTORY_ORDERING = (
    "per user by (event time, event id); the last data.sequence_length events at or before "
    "the as-of time and no older than data.observation_window"
)
EMBEDDING_ATOL = 1e-5
"""Largest gap allowed in any embedding component on the evaluation's device and settings:
about 8 times the 1.2e-6 measured across batch sizes and row orders at fp32."""
SCORE_ATOL = 1e-6
"""Largest end-to-end score gap allowed when the held-out rows are re-embedded in the
evaluation's own batch layout (expected 0). In another layout, embedding noise can carry a
feature across a split, so scores are reported there, not gated."""
CONTROL_MARGIN = 10.0
"""Dropping its latest event must move each control row's embedding by this many times
`EMBEDDING_ATOL` (1e-4): about 80 times the 1.2e-6 re-embedding noise measured."""
CONTROL_ROWS = 8
"""Rows `verify_churn_parity` perturbs for its sensitivity control: the first compared rows
with two events or more."""
CHUNK_ROWS = 4096
"""Histories tokenized and embedded at once by `ChurnScorer.embed`."""

ENVIRONMENT_FILE = "environment.json"
TOKEN_DIGESTS = "token_sha256"
"""`heldout.npz`'s per-row SHA-256 of the tokens the evaluation's model read."""
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)
_HELDOUT_FILE = "heldout.npz"
_TRAIN_FILE = "train.npz"
_TOKEN_ARRAYS = ("key_ids", "value_ids", "positions")
_EVENT_ARRAYS = ("time_log", "elapsed_log")
_PROFILE_ARRAYS = ("prof_key_ids", "prof_value_ids", "prof_positions", "prof_time_log")
_SETTINGS = (
    "inference_precision",
    "minibatch_size",
    "prediction_device",
    "xgboost",
    "device_type",
    "device_name",
    "torch",
    "cuda",
    "cudnn",
    "float32_matmul_precision",
    "cuda_matmul_allow_tf32",
    "cudnn_allow_tf32",
)
"""What decides the evaluation's embeddings and scores to the last bit."""


class ChurnBundleError(SchemaError):
    """A churn bundle is missing, of another format version or composition, or altered."""


class ChurnParityError(RuntimeError):
    """A loaded churn bundle does not reproduce the evaluation's values."""


def _micros(moment: datetime) -> int:
    return (ensure_utc(moment) - _EPOCH) // _MICROSECOND


def _from_micros(value: int) -> datetime:
    return _EPOCH + timedelta(microseconds=int(value))


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_plain))


def _bundle_file(bundle: Path, name: Any) -> Path:
    """`bundle / name` for a file `bundle.json` names; refuse a name that leaves the bundle."""
    if not isinstance(name, str) or name in {"", ".", ".."} or Path(name).name != name:
        raise ChurnBundleError(f"bundle.json names {name!r}, which is not a file of the bundle.")
    return bundle / name


def _check_sha256(path: Path, expected: Any) -> None:
    if not path.is_file():
        raise ChurnBundleError(f"The churn bundle names {path}, which does not exist.")
    actual = sha256_file(path)
    if actual != expected:
        raise ChurnBundleError(
            f"{path} changed after the bundle was written (SHA-256 {actual}, recorded "
            f"{expected}); re-run the evaluation to write a new bundle."
        )


def churn_bundle_problems(config: RecipeConfig) -> list[str]:
    """Why a run of `config` gets no churn bundle; empty for the churn composition: a
    pragmatiq book, the key-value-time tokenizer, and the profile_history model read
    through its [USR] slot (pragma_like)."""
    composition = config.model.composition
    found = (
        ("data.adapter", config.data.adapter, "pragmatiq"),
        ("features.tokenizer", config.features.tokenizer, KVT_TOKENIZER),
        ("model.composition.granularity.type", composition.granularity.type, CHURN_GRANULARITY),
        ("model.composition.readout", composition.readout, CHURN_READOUT),
    )
    return [
        f"{key} is {value!r}, not {wanted!r}" for key, value, wanted in found if value != wanted
    ]


def _checkpoint_problems(metadata: Mapping[str, Any]) -> list[str]:
    """What `model.pt` records against the churn composition. A checkpoint that records
    no composition is judged by its bound config alone."""
    composition = metadata.get("composition")
    readout = composition.get("readout") if isinstance(composition, Mapping) else None
    found = (
        ("architecture", metadata.get("architecture"), CHURN_GRANULARITY),
        ("readout", readout, CHURN_READOUT),
    )
    return [
        f"{CHECKPOINT} records {key} {value!r}, not {wanted!r}"
        for key, value, wanted in found
        if value is not None and value != wanted
    ]


def _model_problems(model: nn.Module) -> list[str]:
    """The rebuilt model must be the profile_history model pooling its [USR] slot."""
    if not isinstance(model, ProfileHistoryModel):
        return [f"the rebuilt model is a {type(model).__name__}, not a ProfileHistoryModel"]
    if not isinstance(model.readout_spec, UsrTokenPool) or not isinstance(
        model.pool, UsrTokenPoolModule
    ):
        return [f"the rebuilt model pools with {type(model.pool).__name__}, not the [USR] slot"]
    return []


def _put(digest: Any, name: str, values: torch.Tensor) -> None:
    array = np.ascontiguousarray(values.numpy())
    digest.update(f"{name}|{array.dtype.str}|{array.shape}|".encode())
    digest.update(array.tobytes())


def _token_digests(batch: KeyValueTimeBatch) -> NDArray[np.str_]:
    """Per row, the SHA-256 of what the model reads, padding left out: each event's tokens
    and positions, the per-event times and arrays, and the profile prefix. A row's digest
    does not depend on the other rows of its batch."""
    events = batch.event_mask.bool().cpu()
    tokens = batch.token_mask.bool().cpu()
    profile = batch.prof_mask.bool().cpu()
    token_arrays = {name: getattr(batch, name).cpu() for name in _TOKEN_ARRAYS}
    event_arrays = {
        name: tensor.cpu() for name in _EVENT_ARRAYS if (tensor := getattr(batch, name)) is not None
    }
    event_arrays.update(
        {f"events.{name}": batch.events[name].cpu() for name in sorted(batch.events)}
    )
    profile_arrays = {name: getattr(batch, name).cpu() for name in _PROFILE_ARRAYS}
    out: list[str] = []
    for row in range(int(batch.key_ids.shape[0])):
        held = events[row]
        held_tokens = tokens[row][held]
        digest = hashlib.sha256()
        _put(digest, "tokens_per_event", held_tokens.sum(dim=1))
        for name, tensor in token_arrays.items():
            _put(digest, name, tensor[row][held][held_tokens])
        for name, tensor in event_arrays.items():
            _put(digest, name, tensor[row][held])
        for name, tensor in profile_arrays.items():
            _put(digest, name, tensor[row][profile[row]])
        out.append(digest.hexdigest())
    return np.asarray(out, dtype=np.str_)


def _widths(batch: KeyValueTimeBatch) -> dict[str, int]:
    """A collated batch's padded widths, which its rows decide together."""
    return {
        "events": int(batch.key_ids.shape[1]),
        "tokens_per_event": int(batch.key_ids.shape[2]),
        "profile_tokens": int(batch.prof_key_ids.shape[1]),
    }


def _environment(device: torch.device) -> dict[str, Any]:
    """The device and builds an fp32 embedding's last bits depend on."""
    cuda = device.type == "cuda"
    return {
        "device_type": device.type,
        "device_name": torch.cuda.get_device_name(device) if cuda else platform.machine(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }


class _Rows(TypedDict):
    """`_rows`' arrays, in the key order of `heldout.npz` and `train.npz`. `write_churn_bundle`
    passes each to `np.savez` by name: unpacked, a key could bind one of its parameters."""

    entity_ids: NDArray[np.str_]
    sequence_ids: NDArray[np.str_]
    as_of_us: NDArray[np.int64]
    history_lengths: NDArray[np.int64]
    labels: NDArray[np.float32]


def _rows(sequences: Sequence[TransactionSequence], labels: NDArray[np.floating]) -> _Rows:
    """Each row's identity, as-of time, history length, and label, as plain arrays."""
    return {
        "entity_ids": np.asarray([s.entity_id for s in sequences], dtype=np.str_),
        "sequence_ids": np.asarray(
            ["" if s.sequence_id is None else str(s.sequence_id) for s in sequences],
            dtype=np.str_,
        ),
        "as_of_us": np.asarray([_micros(s.cutoff_time) for s in sequences], dtype=np.int64),
        "history_lengths": np.asarray([len(s.events) for s in sequences], dtype=np.int64),
        "labels": np.asarray(labels, dtype=np.float32),
    }


def classifier_scores(
    classifier: Any, raw: NDArray[np.floating], embeddings: NDArray[np.floating]
) -> NDArray[np.float64]:
    """The arm's score per row: its raw features, then the embedding columns."""
    if not len(raw):
        return np.zeros(0, np.float64)
    features = np.concatenate(
        [np.asarray(raw, np.float32), np.asarray(embeddings, np.float32)], axis=1
    )
    return np.asarray(classifier.predict_proba(features)[:, 1], dtype=np.float64)


def _side(labels: NDArray[np.floating], users: Iterable[str]) -> dict[str, int]:
    return {
        "rows": int(len(labels)),
        "users": len(set(users)),
        "positive": int((np.asarray(labels) >= 0.5).sum()),
    }


def _profile_record(
    sequences: Sequence[TransactionSequence], profiles: Mapping[str, EntityProfile]
) -> dict[str, Any]:
    used = [profiles[s.entity_id] for s in sequences if s.entity_id in profiles]
    dates = sorted({profile.as_of for profile in used})
    return {
        "as_of_range": [dates[0].isoformat(), dates[-1].isoformat()] if dates else None,
        "rows_with_profile_after_as_of": sum(
            1
            for s in sequences
            if s.entity_id in profiles and profiles[s.entity_id].as_of > s.cutoff_time
        ),
    }


def write_churn_bundle(
    run_dir: str | Path,
    *,
    config: RecipeConfig,
    recipe: str,
    device: torch.device,
    fitted: FittedArm,
    metrics: Mapping[str, float],
    train_sequences: Sequence[TransactionSequence],
    train_labels: NDArray[np.floating],
    eval_sequences: Sequence[TransactionSequence],
    eval_labels: NDArray[np.floating],
    eval_batch: KeyValueTimeBatch,
    eval_vectors: NDArray[np.floating],
    profiles: Mapping[str, EntityProfile],
) -> Path:
    """Write `run_dir/churn_bundle` for the churn arm as fitted, replacing any earlier one whole.

    The sequences, labels, and vectors are the arm's train and evaluation rows,
    the evaluation rows row for row with `fitted.eval_scores`; `eval_batch` is
    the batch the evaluation embedded them from on `device`, and `profiles` are
    the profiles its raw features read. The classifier must reproduce its own
    evaluation scores from those rows exactly. Raise
    `UnsupportedCombinationError` naming why the run cannot be scored from a
    bundle, such as another composition (`churn_bundle_problems`).
    """
    import xgboost

    root = Path(run_dir)
    vectors = np.asarray(eval_vectors, np.float32)
    labels = np.asarray(eval_labels, np.float32)
    y_train = np.asarray(train_labels, np.float32)
    scores = np.asarray(fitted.eval_scores, np.float64)
    metadata = checkpoint_metadata(root)
    bindings = checkpoint_bindings(root)
    reasons = churn_bundle_problems(config)
    if metadata is None:
        reasons.append(f"the run has no {CHECKPOINT}")
    else:
        reasons.extend(_checkpoint_problems(metadata))
        if not bindings:
            reasons.append(
                f"the run has no {TOKENIZER_STATE}: it was set up before runs kept their "
                "tokenizer state"
            )
        elif any(metadata.get(key) != value for key, value in bindings.items()):
            reasons.append(
                f"{CHECKPOINT} was trained with another tokenizer state or config than the "
                "run holds"
            )
    if fitted.featurizer.history:
        reasons.append("the arm reads history aggregates; a churn bundle holds the raw arm")
    if vectors.ndim != 2 or vectors.shape[1] != fitted.n_embedding_features:
        reasons.append("the classifier's embedding columns do not match the evaluation vectors")
    if not (len(vectors) == len(eval_sequences) == len(labels) == len(scores)):
        reasons.append("the evaluation rows, labels, embeddings, and scores are not aligned")
    if not isinstance(eval_batch, KeyValueTimeBatch) or tuple(eval_batch.entity_ids) != tuple(
        s.entity_id for s in eval_sequences
    ):
        reasons.append("the evaluation batch does not hold the evaluation rows in their order")
    if len(train_sequences) != len(y_train):
        reasons.append("the train rows and labels are not aligned")
    shared = {s.entity_id for s in train_sequences} & {s.entity_id for s in eval_sequences}
    if shared:
        reasons.append(f"{len(shared)} users are on both the train and the evaluation side")
    if reasons:
        raise UnsupportedCombinationError("No churn bundle: " + "; ".join(reasons) + ".")

    raw = fitted.featurizer.transform(eval_sequences, profiles)
    replay = classifier_scores(fitted.model, raw, vectors)
    replay_gap = float(np.abs(replay - scores).max()) if len(scores) else 0.0
    if replay_gap != 0.0:
        raise UnsupportedCombinationError(
            "No churn bundle: the fitted classifier does not reproduce its evaluation scores "
            f"exactly from the evaluation rows (largest gap {replay_gap:.3g})."
        )
    digests = _token_digests(eval_batch)

    final = root / CHURN_BUNDLE_DIR
    partial = root / f".{CHURN_BUNDLE_DIR}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    featurizer_path = partial / "featurizer.json"
    featurizer_path.write_text(
        json.dumps(fitted.featurizer.to_dict(), indent=1) + "\n", encoding="utf-8"
    )
    classifier_path = partial / "classifier.ubj"
    fitted.model.save_model(str(classifier_path))
    heldout_path = partial / _HELDOUT_FILE
    heldout_rows = _rows(eval_sequences, labels)
    np.savez(
        heldout_path,
        entity_ids=heldout_rows["entity_ids"],
        sequence_ids=heldout_rows["sequence_ids"],
        as_of_us=heldout_rows["as_of_us"],
        history_lengths=heldout_rows["history_lengths"],
        labels=heldout_rows["labels"],
        scores=scores,
        raw_features=np.asarray(raw, np.float32),
        embeddings=vectors,
        token_sha256=digests,  # TOKEN_DIGESTS
    )
    train_path = partial / _TRAIN_FILE
    train_rows = _rows(train_sequences, y_train)
    np.savez(
        train_path,
        entity_ids=train_rows["entity_ids"],
        sequence_ids=train_rows["sequence_ids"],
        as_of_us=train_rows["as_of_us"],
        history_lengths=train_rows["history_lengths"],
        labels=train_rows["labels"],
    )

    data = config.data
    evaluation = config.evaluation
    composition = config.model.composition
    cache = None if data.token_cache is None else Path(data.token_cache).expanduser()
    as_of = sorted({_micros(s.cutoff_time) for s in (*train_sequences, *eval_sequences)})
    assert metadata is not None
    manifest = {
        "format": CHURN_BUNDLE_FORMAT,
        "format_version": CHURN_BUNDLE_VERSION,
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "recipe": recipe,
        "model": composition.granularity.type,
        "readout": composition.readout,
        "inference_precision": evaluation.inference_precision,
        "task": CHURN_TASK,
        "arm": CHURN_ARM,
        "score_label": SCORE_LABEL,
        "label": {
            "table": f"labels/{CHURN_TASK}.parquet",
            "as_of": "each label row's eval_ts: histories and profiles end there",
            "horizon_months": CHURN_HORIZON_MONTHS,
            "as_of_times": [_from_micros(t).isoformat() for t in as_of],
        },
        "checkpoint": {
            "path": CHECKPOINT,
            "sha256": sha256_file(root / CHECKPOINT),
            TOKENIZER_BINDING: bindings[TOKENIZER_BINDING],
            CONFIG_BINDING: bindings[CONFIG_BINDING],
            "metadata": _jsonable(
                {k: v for k, v in metadata.items() if k in {"vocab_size", "layout", "seed"}}
            ),
        },
        "tokenizer": {"name": KVT_TOKENIZER, "state": TOKENIZER_STATE},
        "config": config.model_dump_resolved(),
        "history": {
            "max_events": data.sequence_length,
            "max_tokens": data.max_tokens,
            "observation_window": data.observation_window,
            "amount_key": data.amount_field,
            "ordering": HISTORY_ORDERING,
        },
        "inference": {
            "precision": evaluation.inference_precision,
            "batch_size": evaluation.inference_batch_size,
        },
        "evaluation_layout": {
            "rows": len(eval_sequences),
            "order": f"{_HELDOUT_FILE}'s",
            "collate": "one collate_batch call over every evaluation row",
            "minibatch_size": evaluation.inference_batch_size,
            **_widths(eval_batch),
        },
        "environment": _environment(device),
        "profiles": {
            "encoder": (
                "the token cache's profiles.parquet" if cache is not None else "the book's profiles"
            ),
            "raw_features": "the book's profiles",
            "scoring": "ChurnScorer gives the encoder and the raw features the same profile",
            **_profile_record((*train_sequences, *eval_sequences), profiles),
        },
        "classifier": {
            "file": classifier_path.name,
            "sha256": sha256_file(classifier_path),
            "format": "xgboost-ubj",
            "xgboost_version": xgboost.__version__,
            "n_raw_features": len(fitted.featurizer.names),
            "n_embedding_features": fitted.n_embedding_features,
            "feature_order": "featurizer.json names, then embedding columns 0..n-1",
            "evaluation_device": evaluation.tabular_baselines.device,
            "tuned": _jsonable(fitted.tuned.as_dict()),
            "metrics": _jsonable(dict(metrics)),
            "replay_max_abs_diff": replay_gap,
        },
        "featurizer": {"file": featurizer_path.name, "sha256": sha256_file(featurizer_path)},
        "heldout": {
            "file": heldout_path.name,
            "sha256": sha256_file(heldout_path),
            "order": "the evaluation's row order",
            **_side(labels, (s.entity_id for s in eval_sequences)),
        },
        "train": {
            "file": train_path.name,
            "sha256": sha256_file(train_path),
            **_side(y_train, (s.entity_id for s in train_sequences)),
        },
        "populations": {
            "train_heldout_shared_users": 0,
            "train_cutoff": data.temporal_split.train_end,
            "token_cache": (
                token_cache_identity(cache) if cache is not None and cache.is_dir() else None
            ),
            "note": (
                "The classifier's train and held-out users are disjoint. Pretraining and the "
                "tokenizer fit read unlabelled events before data.temporal_split.train_end "
                "of every user they were given (the token cache's population when "
                "data.token_cache is set): held-out users are held out from the classifier, "
                "not from pretraining."
            ),
        },
        "versions": {"torch": torch.__version__, "xgboost": xgboost.__version__},
    }
    (partial / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    previous = root / f".{CHURN_BUNDLE_DIR}.previous"
    if previous.exists():
        shutil.rmtree(previous)
    if final.exists():
        final.rename(previous)
    partial.rename(final)
    if previous.exists():
        shutil.rmtree(previous)
    return final


def read_churn_bundle(run_dir: str | Path) -> dict[str, Any]:
    """`run_dir`'s churn `bundle.json`; refuse another format or version."""
    path = Path(run_dir).expanduser() / CHURN_BUNDLE_DIR / "bundle.json"
    if not path.is_file():
        raise ChurnBundleError(
            f"{path.parent} holds no churn bundle. A pragma_like run's evaluation writes one; "
            "see probe_manifest.json's churn_bundle entry for why a run has none."
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    found = (manifest.get("format"), manifest.get("format_version"))
    if found != (CHURN_BUNDLE_FORMAT, CHURN_BUNDLE_VERSION):
        raise ChurnBundleError(
            f"{path} is {found[0]!r} version {found[1]!r}; this tfm reads "
            f"{CHURN_BUNDLE_FORMAT!r} version {CHURN_BUNDLE_VERSION} only."
        )
    return manifest


def _recorded_settings(
    manifest: Mapping[str, Any], root: Path
) -> tuple[dict[str, Any], dict[str, str]]:
    """The evaluation's `_SETTINGS`, and where each was read: a setting nothing recorded
    is missing from the sources and `None`. A bundle written before `bundle.json` held its
    environment falls back on the run's `environment.json`, which the evaluation's setup
    wrote but nothing binds. A recorded `None`, such as cuDNN's on a CPU, is a value."""
    values: dict[str, Any] = dict.fromkeys(_SETTINGS)
    sources: dict[str, str] = {}

    def take(key: str, value: Any, source: str, *, recorded: bool = False) -> None:
        if key not in sources and (value is not None or recorded):
            values[key] = value
            sources[key] = source

    inference = manifest.get("inference") or {}
    layout = manifest.get("evaluation_layout") or {}
    classifier = manifest.get("classifier") or {}
    take("inference_precision", manifest.get("inference_precision"), "bundle.json")
    take("inference_precision", inference.get("precision"), "bundle.json")
    take("minibatch_size", layout.get("minibatch_size"), "bundle.json")
    take("minibatch_size", inference.get("batch_size"), "bundle.json")
    take("prediction_device", classifier.get("evaluation_device"), "bundle.json")
    take("xgboost", classifier.get("xgboost_version"), "bundle.json")
    for key, value in (manifest.get("environment") or {}).items():
        if key in values:
            take(key, value, "bundle.json", recorded=True)
    take("torch", (manifest.get("versions") or {}).get("torch"), "bundle.json")
    path = root / ENVIRONMENT_FILE
    if path.is_file():
        run = json.loads(path.read_text(encoding="utf-8"))
        device_type = str(run.get("device") or "").split(":")[0] or None
        take("device_type", device_type, ENVIRONMENT_FILE)
        if device_type == "cuda":
            take("device_name", run.get("gpu_name"), ENVIRONMENT_FILE)
        if "cuda" in run:
            take("cuda", run["cuda"], ENVIRONMENT_FILE, recorded=True)
    return values, sources


def _profile_map(
    profiles: Mapping[str, EntityProfile] | Iterable[EntityProfile],
) -> dict[str, EntityProfile]:
    if isinstance(profiles, Mapping):
        return dict(cast(Mapping[str, EntityProfile], profiles))
    out: dict[str, EntityProfile] = {}
    for profile in profiles:
        if profile.entity_id in out:
            raise SchemaError(f"Two profiles for {profile.entity_id!r}; give one per user.")
        out[profile.entity_id] = profile
    return out


@dataclass(frozen=True)
class ChurnScores:
    """Per request, in request order: `scores` and the same rows of each array.

    `scores` has `entity_id`, `as_of` (UTC), `history_length` (events the
    model read), and `churn_score`. `raw_features` are the classifier's raw
    columns (`ChurnScorer.feature_names`) and `embeddings` the model's.
    """

    scores: pd.DataFrame
    raw_features: NDArray[np.float32]
    embeddings: NDArray[np.float32]


class ChurnScorer:
    """A run's frozen model, fitted tokenizer, and fitted churn arm, from its churn bundle."""

    def __init__(
        self,
        *,
        run: KVTRun,
        manifest: Mapping[str, Any],
        featurizer: TabularFeaturizer,
        classifier: Any,
        prediction_device: str,
        recorded: Mapping[str, Any],
        recorded_from: Mapping[str, str],
    ) -> None:
        self.run = run
        self.manifest = dict(manifest)
        self.featurizer = featurizer
        self.classifier = classifier
        self.prediction_device = prediction_device
        self.recorded = dict(recorded)
        """The evaluation's settings (`_SETTINGS`)."""
        self.recorded_from = dict(recorded_from)
        """Where each recorded setting was read; a setting nothing recorded is absent."""

    @classmethod
    def load(
        cls,
        run_dir: str | Path,
        *,
        device: str | torch.device = "auto",
        precision: Literal["fp32", "bf16"] | None = None,
        batch_size: int | None = None,
        prediction_device: Literal["cpu", "cuda"] | None = None,
    ) -> ChurnScorer:
        """Read `run_dir`'s churn bundle and restore its run; nothing is trained or fitted.

        Refuse a bundle whose files changed, or a run that is not the churn
        composition by its bound config, its checkpoint's record, or the model
        rebuilt from them. `precision`, `batch_size`, and `prediction_device`
        (XGBoost's) default to the evaluation's, as `verify_churn_parity`
        requires for a replay.
        """
        require_extra("xgboost", "xgboost")
        import xgboost

        root = Path(run_dir).expanduser()
        manifest = read_churn_bundle(root)
        bundle = root / CHURN_BUNDLE_DIR
        wanted = {"model": CHURN_GRANULARITY, "readout": CHURN_READOUT}
        wrong = [
            f"{key} {manifest[key]!r}"
            for key in wanted
            if manifest.get(key) is not None and manifest[key] != wanted[key]
        ]
        if wrong:
            raise ChurnBundleError(
                f"{bundle / 'bundle.json'} records {', '.join(wrong)}; a churn bundle holds the "
                f"{CHURN_GRANULARITY} model's {CHURN_READOUT} readout."
            )
        for entry in (
            manifest["featurizer"],
            manifest["classifier"],
            manifest["heldout"],
            manifest["train"],
        ):
            _check_sha256(_bundle_file(bundle, entry["file"]), entry["sha256"])
        recorded, recorded_from = _recorded_settings(manifest, root)
        top = manifest.get("inference_precision")
        if top is not None and top != manifest["inference"]["precision"]:
            raise ChurnBundleError(
                f"bundle.json records inference_precision {top!r} and inference.precision "
                f"{manifest['inference']['precision']!r}."
            )
        run = KVTRun.load(
            root,
            device=device,
            precision=precision or recorded["inference_precision"],
            batch_size=batch_size or int(recorded["minibatch_size"]),
        )
        checkpoint = manifest["checkpoint"]
        found = {
            "checkpoint": run.checkpoint_sha256,
            TOKENIZER_BINDING: run.tokenizer_state.sha256,
            CONFIG_BINDING: sha256_file(root / RESOLVED_CONFIG),
        }
        recorded_files = {
            "checkpoint": checkpoint["sha256"],
            TOKENIZER_BINDING: checkpoint[TOKENIZER_BINDING],
            CONFIG_BINDING: checkpoint[CONFIG_BINDING],
        }
        changed = sorted(key for key in found if found[key] != recorded_files[key])
        if changed:
            raise ChurnBundleError(
                f"The run's {', '.join(changed)} differ from what its churn bundle recorded: "
                "the bundle belongs to another checkpoint, tokenizer state, or config."
            )
        problems = [
            *churn_bundle_problems(run.config),
            *_checkpoint_problems(run.checkpoint_metadata),
            *_model_problems(run.model),
        ]
        if problems:
            raise ChurnBundleError(
                "The run is not the churn composition: " + "; ".join(problems) + "."
            )
        featurizer = TabularFeaturizer.from_dict(
            json.loads(
                _bundle_file(bundle, manifest["featurizer"]["file"]).read_text(encoding="utf-8")
            )
        )
        classifier = xgboost.XGBClassifier()
        classifier.load_model(str(_bundle_file(bundle, manifest["classifier"]["file"])))
        predictor = prediction_device or str(recorded["prediction_device"] or "cpu")
        classifier.set_params(device=predictor)
        expected = manifest["classifier"]
        if featurizer.history or len(featurizer.names) != expected["n_raw_features"]:
            raise ChurnBundleError("featurizer.json does not match the classifier's raw columns.")
        n_features = getattr(classifier, "n_features_in_", None)
        width = expected["n_raw_features"] + expected["n_embedding_features"]
        if n_features is not None and int(n_features) != width:
            raise ChurnBundleError(
                f"classifier.ubj reads {n_features} columns; the bundle records {width}."
            )
        return cls(
            run=run,
            manifest=manifest,
            featurizer=featurizer,
            classifier=classifier,
            prediction_device=predictor,
            recorded=recorded,
            recorded_from=recorded_from,
        )

    @property
    def score_label(self) -> str:
        return str(self.manifest["score_label"])

    @property
    def feature_names(self) -> tuple[str, ...]:
        """The classifier's raw columns, in order; the embedding columns follow them."""
        return tuple(self.featurizer.names)

    @property
    def n_embedding_features(self) -> int:
        return int(self.manifest["classifier"]["n_embedding_features"])

    @property
    def composition(self) -> dict[str, Any]:
        """The model and readout, and what `load` checked them against."""
        composition = self.run.config.model.composition
        bundle = "bundle.json, " if self.manifest.get("readout") is not None else ""
        return {
            "recipe": self.manifest.get("recipe"),
            "model": composition.granularity.type,
            "readout": composition.readout,
            "checked": f"{bundle}{RESOLVED_CONFIG} (bound to {CHECKPOINT}), {CHECKPOINT}, "
            "and the rebuilt model",
        }

    def settings(self) -> dict[str, Any]:
        """This scorer's `_SETTINGS`, to compare with the evaluation's (`recorded`)."""
        import xgboost

        return {
            "inference_precision": self.run.precision,
            "minibatch_size": self.run.batch_size,
            "prediction_device": self.prediction_device,
            "xgboost": xgboost.__version__,
            **_environment(self.run.device),
        }

    def histories(
        self, events: Sequence[TransactionEvent], requests: Sequence[AsOf]
    ) -> list[TransactionSequence]:
        """`KVTRun.histories`: the run's history rules, one history per request."""
        return self.run.histories(events, requests)

    def embed(
        self, sequences: Sequence[TransactionSequence], profiles: Mapping[str, EntityProfile]
    ) -> NDArray[np.float32]:
        """The frozen model's embedding of each history with its user's profile, row for row."""
        parts = [
            self.run.embed(self.run.encode(sequences[start : start + CHUNK_ROWS], profiles))
            for start in range(0, len(sequences), CHUNK_ROWS)
        ]
        vectors = (
            np.concatenate(parts) if parts else np.zeros((0, self.n_embedding_features), np.float32)
        )
        if vectors.shape[1] != self.n_embedding_features:
            raise ChurnBundleError(
                f"The model embeds {vectors.shape[1]} columns; the classifier reads "
                f"{self.n_embedding_features}."
            )
        return vectors

    def score(
        self,
        events: Sequence[TransactionEvent],
        profiles: Mapping[str, EntityProfile] | Iterable[EntityProfile],
        requests: Sequence[AsOf],
    ) -> ChurnScores:
        """Embed and score every request from `events` and `profiles` as of its time.

        Each request's user needs an event within the run's observation window
        at or before its as-of time, and a profile; events and milestones after
        the as-of time are not read. The one profile per user feeds both the
        encoder and the raw features. Nothing is fitted.
        """
        requests = list(requests)
        by_user = _profile_map(profiles)
        sequences = self.histories(events, requests)
        embeddings = self.embed(sequences, by_user)
        raw = self.featurizer.transform(sequences, by_user)
        frame = pd.DataFrame(
            {
                "entity_id": [request.entity_id for request in requests],
                "as_of": pd.to_datetime([request.timestamp for request in requests], utc=True),
                "history_length": np.asarray([len(s.events) for s in sequences], np.int64),
                "churn_score": classifier_scores(self.classifier, raw, embeddings),
            }
        )
        return ChurnScores(scores=frame, raw_features=raw, embeddings=embeddings)

    def heldout(self) -> dict[str, NDArray[Any]]:
        """The evaluation's held-out rows and values (`heldout.npz`), checked against its hash."""
        entry = self.manifest["heldout"]
        path = _bundle_file(self.run.run_dir / CHURN_BUNDLE_DIR, entry["file"])
        _check_sha256(path, entry["sha256"])
        with np.load(path) as data:
            return {name: data[name] for name in data.files}

    def heldout_users(self, n: int | None = 64, *, seed: int = 0) -> list[str]:
        """Every held-out user (`n=None`), or up to `n`, half of them positive when there are
        enough; seeded. Sorted."""
        rows = self.heldout()
        users = [str(user) for user in rows["entity_ids"]]
        if n is None:
            return sorted(set(users))
        positive = sorted({u for u, y in zip(users, rows["labels"], strict=True) if y >= 0.5})
        negative = sorted(set(users) - set(positive))
        rng = Random(seed)
        rng.shuffle(positive)
        rng.shuffle(negative)
        take = min(len(positive), n // 2)
        chosen = positive[:take] + negative[: n - take]
        return sorted(chosen)

    def known_keys(self) -> frozenset[str]:
        """The field keys the run's fitted encoder has a token for."""
        return frozenset(self.run.tokenizer.field_names().values())

    def check_input(
        self,
        events: Sequence[TransactionEvent],
        profiles: Mapping[str, EntityProfile] | Iterable[EntityProfile],
    ) -> pd.DataFrame:
        """Every field key of `events` and `profiles`: whether the fitted encoder knows it,
        and whether the classifier's raw features read it.

        Raise `SchemaError` naming the keys the encoder does not know: `score`
        would read each as `[UNK]` without a warning. A value the run never saw
        is not checked; the run reads it as training did.
        """
        known = self.known_keys()
        layout = self.featurizer
        reads = {
            "event field": {*layout.numeric_keys, *layout.categorical_values, *layout.text_keys},
            "profile attribute": {*layout.profile_numeric, *layout.profile_values},
            "milestone": set(layout.lifelong_keys),
        }
        found: dict[tuple[str, str], None] = {}
        for event in events:
            for key in (*event.categorical, *event.numeric, *event.text):
                found[("event field", key)] = None
        for profile in _profile_map(profiles).values():
            for key in profile.attributes:
                found[("profile attribute", key)] = None
            for item in profile.lifelong:
                found[("milestone", item.key)] = None
        frame = pd.DataFrame(
            [
                {
                    "kind": kind,
                    "key": key,
                    "encoder_knows": key in known,
                    "classifier_reads": key in reads[kind],
                }
                for kind, key in sorted(found)
            ],
            columns=pd.Index(["kind", "key", "encoder_knows", "classifier_reads"]),
        )
        unknown = frame.loc[~frame["encoder_knows"].astype(bool)]
        if len(unknown):
            raise SchemaError(
                "The run's fitted encoder has no token for "
                + ", ".join(
                    f"{kind} {key!r}"
                    for kind, key in zip(unknown["kind"], unknown["key"], strict=True)
                )
                + f". Use the keys of the book the run was trained on ({sorted(known)[:12]} ...)."
            )
        return frame


@dataclass(frozen=True)
class ChurnParity:
    """`verify_churn_parity`'s measurements against the evaluation's values.

    Gated: equal history lengths, token digests, and raw features; the loaded
    classifier reproducing every stored score from the stored rows exactly;
    every embedding component within `EMBEDDING_ATOL`; in the evaluation's own
    batch layout (`layout == "stored"`), every end-to-end score within
    `SCORE_ATOL`; the sensitivity control, where dropping its latest event
    moves each control row's embedding by at least `CONTROL_MARGIN` times
    `EMBEDDING_ATOL`; and the evaluation's recorded settings. Settings or token
    digests the bundle does not record are listed in `unverified`, not assumed.

    `controls` has one line per control row: the user, the history length, the
    event dropped, the embedding's largest change, and the largest change from
    re-embedding the unchanged history in the control's own batch layout (noise).
    """

    n_rows: int
    n_positive: int
    layout: Literal["stored", "other"]
    layout_widths_recorded: bool
    history_length_mismatches: int
    token_mismatches: int | None
    raw_feature_max_abs_diff: float
    stored_x_rows: int
    stored_x_score_max_abs_diff: float
    embedding_max_abs_diff: float
    embedding_max_abs_diff_by_dimension: tuple[float, ...]
    embedding_min_cosine: float
    score_max_abs_diff: float
    rows_moved: int
    settings: Mapping[str, Any]
    recorded: Mapping[str, Any]
    recorded_from: Mapping[str, str]
    cases: pd.DataFrame
    controls: pd.DataFrame

    @property
    def control_rows(self) -> int:
        return len(self.controls)

    @property
    def control_min_embedding_max_abs_diff(self) -> float:
        """The control's smallest change; NaN with no control row or a NaN change."""
        gaps = self.controls["embedding_max_abs_diff"].to_numpy(np.float64)
        return float(gaps.min()) if len(gaps) else math.nan

    def _control_shortfall(self, threshold: float) -> str:
        gaps = self.controls["embedding_max_abs_diff"].to_numpy(np.float64)
        weakest = self.controls.iloc[int(np.argmin(np.where(np.isnan(gaps), -math.inf, gaps)))]
        short = int((~(gaps >= threshold)).sum())
        noise = float(self.controls["same_layout_noise"].max())
        return (
            f"the sensitivity control fell short in {short} of {self.control_rows} rows: without "
            f"its latest event ({weakest['dropped_event_id']} at {weakest['dropped_event_time']}), "
            f"user {weakest['entity_id']}'s {weakest['history_length']}-event history moved its "
            f"embedding by only {weakest['embedding_max_abs_diff']:.3g}, less than "
            f"{CONTROL_MARGIN:g} times the embedding gate ({threshold:g}); re-embedding the "
            f"unchanged histories in the same layout moved them by up to {noise:.3g}"
        )

    @property
    def setting_mismatches(self) -> dict[str, dict[str, Any]]:
        return {
            key: {"recorded": self.recorded.get(key), "found": self.settings.get(key)}
            for key in _SETTINGS
            if key in self.recorded_from and self.recorded.get(key) != self.settings.get(key)
        }

    @property
    def unverified(self) -> tuple[str, ...]:
        missing = [f"setting {key}" for key in _SETTINGS if key not in self.recorded_from]
        if self.token_mismatches is None:
            missing.append(f"token digests ({_HELDOUT_FILE} has no {TOKEN_DIGESTS})")
        if not self.layout_widths_recorded:
            missing.append("the evaluation batch's padded widths (bundle.json has none)")
        return tuple(missing)

    @property
    def failures(self) -> tuple[str, ...]:
        out: list[str] = []
        if self.n_rows == 0:
            out.append("no rows were compared")
        mismatches = self.setting_mismatches
        if mismatches:
            out.append(
                "not a replay: "
                + "; ".join(
                    f"{key} recorded {value['recorded']!r}, found {value['found']!r}"
                    for key, value in mismatches.items()
                )
            )
        if self.history_length_mismatches:
            out.append(f"{self.history_length_mismatches} history lengths differ")
        if self.token_mismatches:
            out.append(f"{self.token_mismatches} rows' tokens differ")
        if self.raw_feature_max_abs_diff != 0.0:
            out.append(f"raw features differ by up to {self.raw_feature_max_abs_diff:.3g}")
        if self.stored_x_score_max_abs_diff != 0.0:
            out.append(
                "the classifier scores the stored rows differently, by up to "
                f"{self.stored_x_score_max_abs_diff:.3g}"
            )
        if not self.embedding_max_abs_diff <= EMBEDDING_ATOL:
            out.append(
                f"an embedding component differs by {self.embedding_max_abs_diff:.3g} "
                f"(allowed {EMBEDDING_ATOL:g})"
            )
        if self.layout == "stored" and not self.score_max_abs_diff <= SCORE_ATOL:
            out.append(
                f"in the stored layout a score differs by {self.score_max_abs_diff:.3g} "
                f"(allowed {SCORE_ATOL:g})"
            )
        threshold = CONTROL_MARGIN * EMBEDDING_ATOL
        if self.control_rows == 0:
            out.append("no sensitivity control: no compared row has two events")
        elif not self.control_min_embedding_max_abs_diff >= threshold:
            out.append(self._control_shortfall(threshold))
        return tuple(out)

    @property
    def passed(self) -> bool:
        return not self.failures

    def require(self) -> ChurnParity:
        """`self` when it passed; otherwise raise `ChurnParityError` naming every failure."""
        if not self.passed:
            raise ChurnParityError(
                f"The loaded run and churn arm do not reproduce {self.n_rows} held-out rows: "
                + "; ".join(self.failures)
                + "."
            )
        return self

    def as_dict(self) -> dict[str, Any]:
        """Every measurement, gate, and setting, JSON-ready."""
        return {
            "passed": self.passed,
            "failures": list(self.failures),
            "unverified": list(self.unverified),
            "layout": self.layout,
            "n_rows": self.n_rows,
            "n_positive": self.n_positive,
            "gates": {
                "history_lengths": "equal",
                "token_digests": "equal",
                "raw_features": "equal, NaN on both sides counting as equal",
                "stored_x_scores": "equal",
                "embedding_max_abs_diff": EMBEDDING_ATOL,
                "score_max_abs_diff_in_stored_layout": SCORE_ATOL,
                "control_min_embedding_max_abs_diff": CONTROL_MARGIN * EMBEDDING_ATOL,
            },
            "measured": {
                "history_length_mismatches": self.history_length_mismatches,
                "token_mismatches": self.token_mismatches,
                "raw_feature_max_abs_diff": self.raw_feature_max_abs_diff,
                "stored_x_rows": self.stored_x_rows,
                "stored_x_score_max_abs_diff": self.stored_x_score_max_abs_diff,
                "embedding_max_abs_diff": self.embedding_max_abs_diff,
                "embedding_min_cosine": self.embedding_min_cosine,
                "score_max_abs_diff": self.score_max_abs_diff,
                "rows_moved_over_score_atol": self.rows_moved,
                "control_rows": self.control_rows,
                "control_min_embedding_max_abs_diff": self.control_min_embedding_max_abs_diff,
            },
            "settings": dict(self.settings),
            "recorded": dict(self.recorded),
            "recorded_from": dict(self.recorded_from),
            "setting_mismatches": self.setting_mismatches,
            "embedding_max_abs_diff_by_dimension": list(self.embedding_max_abs_diff_by_dimension),
        }

    def save(self, directory: str | Path) -> Path:
        """Write `parity.json` (`as_dict`), `parity_cases.csv` (one line per compared row), and
        `parity_controls.csv` (one line per control row) into `directory`; return it."""
        out = Path(directory).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        (out / "parity.json").write_text(
            json.dumps(self.as_dict(), indent=2, default=_plain) + "\n", encoding="utf-8"
        )
        self.cases.to_csv(out / "parity_cases.csv", index=False)
        self.controls.to_csv(out / "parity_controls.csv", index=False)
        return out


def _row_max_abs_diff(found: NDArray[np.floating], expected: NDArray[np.floating]) -> NDArray[Any]:
    """Per row, the largest gap; a value missing on one side only counts as infinite."""
    a = np.asarray(found, np.float64)
    b = np.asarray(expected, np.float64)
    if a.shape != b.shape:
        return np.full(len(a), math.inf)
    if not a.size:
        return np.zeros(len(a))
    gap = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
    return np.where(np.isnan(gap), math.inf, gap).max(axis=1)


def verify_churn_parity(
    scorer: ChurnScorer,
    events: Sequence[TransactionEvent],
    profiles: Mapping[str, EntityProfile] | Iterable[EntityProfile],
    *,
    users: Iterable[str] | None = None,
) -> ChurnParity:
    """Score held-out rows afresh from `events` and `profiles`; compare with the evaluation.

    Every held-out row of `users` (default: every held-out user with an event
    in `events`) is rebuilt as of its recorded time from `events` and
    `profiles`, such as `load_pragmatiq_dataset(root, users=...)`'s for the
    run's book, then tokenized in one batch, embedded, featurized, and scored
    by the loaded run and arm. With every held-out row, in the evaluation's
    order and minibatch size, that is the evaluation's own batch layout
    (`layout == "stored"`), where end-to-end scores are gated too.
    """
    expected = scorer.heldout()
    heldout_users = [str(user) for user in expected["entity_ids"]]
    present = {event.entity_id for event in events}
    if users is None:
        wanted = set(heldout_users) & present
    else:
        wanted = {str(user) for user in users}
        unknown = sorted(wanted - set(heldout_users))
        absent = sorted(wanted - present - set(unknown))
        if unknown or absent:
            raise SchemaError(
                f"{len(unknown)} requested users are not held out ({unknown[:5]}) and "
                f"{len(absent)} have no event in the events given ({absent[:5]})."
            )
    rows = [i for i, user in enumerate(heldout_users) if user in wanted]
    if not rows:
        raise SchemaError(
            "None of the bundle's held-out users has an event in the events given; load "
            "held-out users (ChurnScorer.heldout_users) from the run's book."
        )
    index = np.asarray(rows, np.int64)
    requests = [AsOf(heldout_users[i], _from_micros(int(expected["as_of_us"][i]))) for i in rows]
    by_user = _profile_map(profiles)
    sequences = scorer.histories(events, requests)
    batch = scorer.run.encode(sequences, by_user)
    vectors = scorer.run.embed(batch)
    raw = scorer.featurizer.transform(sequences, by_user)
    scores = classifier_scores(scorer.classifier, raw, vectors)

    recorded_layout = scorer.manifest.get("evaluation_layout") or {}
    widths = {key: recorded_layout.get(key) for key in _widths(batch)}
    widths_recorded = all(value is not None for value in widths.values())
    stored = (
        len(rows) == len(heldout_users)
        and scorer.run.batch_size == scorer.recorded["minibatch_size"]
        and (not widths_recorded or widths == _widths(batch))
    )

    digests = _token_digests(batch)
    tokens_equal: NDArray[np.bool_] | None = (
        digests == np.asarray(expected[TOKEN_DIGESTS])[index] if TOKEN_DIGESTS in expected else None
    )
    stored_x = classifier_scores(
        scorer.classifier, expected["raw_features"], expected["embeddings"]
    )
    stored_x_gap = np.abs(stored_x - np.asarray(expected["scores"], np.float64))
    recipe_scores = np.asarray(expected["scores"], np.float64)[index]
    recipe_vectors = np.asarray(expected["embeddings"], np.float32)[index]
    component_gap = np.abs(vectors.astype(np.float64) - recipe_vectors.astype(np.float64))
    component_gap = np.where(np.isnan(component_gap), math.inf, component_gap)
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(recipe_vectors, axis=1)
    cosine = np.einsum("ij,ij->i", vectors, recipe_vectors) / np.maximum(norms, 1e-12)
    score_gap = np.abs(scores - recipe_scores)
    lengths = np.asarray([len(s.events) for s in sequences], np.int64)
    recipe_lengths = np.asarray(expected["history_lengths"], np.int64)[index]
    raw_gap = _row_max_abs_diff(raw, expected["raw_features"][index])
    labels = np.asarray(expected["labels"], np.float32)[index]

    # The control: each chosen history without its latest event, which an off-by-one
    # as-of boundary would drop or add, embedded with the same profiles; and each unchanged,
    # embedded in the same batch layout, for the re-embedding noise in the control's change.
    chosen = [k for k, sequence in enumerate(sequences) if len(sequence.events) >= 2]
    chosen = chosen[:CONTROL_ROWS]
    kept = [sequences[k] for k in chosen]
    base = vectors[chosen].astype(np.float64)
    control = np.zeros(0)
    noise = np.zeros(0)
    if kept:
        changed = [dataclasses.replace(sequence, events=sequence.events[:-1]) for sequence in kept]
        moved = scorer.run.embed(scorer.run.encode(changed, by_user))
        again = scorer.run.embed(scorer.run.encode(kept, by_user))
        control = np.abs(moved.astype(np.float64) - base).max(axis=1)
        noise = np.abs(again.astype(np.float64) - base).max(axis=1)
    controls = pd.DataFrame(
        {
            "heldout_row": index[chosen],
            "entity_id": [sequence.entity_id for sequence in kept],
            "history_length": np.asarray([len(sequence.events) for sequence in kept], np.int64),
            "dropped_event_id": [sequence.events[-1].event_id for sequence in kept],
            "dropped_event_time": pd.to_datetime(
                [sequence.events[-1].event_timestamp for sequence in kept], utc=True
            ),
            "embedding_max_abs_diff": control,
            "same_layout_noise": noise,
        }
    )

    table = pd.DataFrame(
        {
            "heldout_row": index,
            "entity_id": [heldout_users[i] for i in rows],
            "as_of": pd.to_datetime([request.timestamp for request in requests], utc=True),
            "label": labels,
            "history_length": lengths,
            "evaluation_history_length": recipe_lengths,
            "tokens_equal": (
                tokens_equal if tokens_equal is not None else np.full(len(rows), None, object)
            ),
            "raw_feature_max_abs_diff": raw_gap,
            "embedding_max_abs_diff": component_gap.max(axis=1),
            "embedding_cosine": cosine,
            "evaluation_score": recipe_scores,
            "stored_x_score": stored_x[index],
            "churn_score": scores,
            "score_abs_diff": score_gap,
        }
    )
    return ChurnParity(
        n_rows=len(rows),
        n_positive=int((labels >= 0.5).sum()),
        layout="stored" if stored else "other",
        layout_widths_recorded=widths_recorded,
        history_length_mismatches=int((lengths != recipe_lengths).sum()),
        token_mismatches=None if tokens_equal is None else int((~tokens_equal).sum()),
        raw_feature_max_abs_diff=float(raw_gap.max()),
        stored_x_rows=len(stored_x),
        stored_x_score_max_abs_diff=float(stored_x_gap.max()) if len(stored_x) else 0.0,
        embedding_max_abs_diff=float(component_gap.max()),
        embedding_max_abs_diff_by_dimension=tuple(float(v) for v in component_gap.max(axis=0)),
        embedding_min_cosine=float(cosine.min()),
        score_max_abs_diff=float(score_gap.max()),
        rows_moved=int((score_gap > SCORE_ATOL).sum()),
        settings=scorer.settings(),
        recorded=scorer.recorded,
        recorded_from=scorer.recorded_from,
        cases=table,
        controls=controls,
    )


__all__ = [
    "CHURN_ARM",
    "CHURN_BUNDLE_DIR",
    "CHURN_BUNDLE_FORMAT",
    "CHURN_BUNDLE_VERSION",
    "CHURN_GRANULARITY",
    "CHURN_HORIZON_MONTHS",
    "CHURN_READOUT",
    "CHURN_TASK",
    "CONTROL_MARGIN",
    "EMBEDDING_ATOL",
    "SCORE_ATOL",
    "SCORE_LABEL",
    "TOKEN_DIGESTS",
    "ChurnBundleError",
    "ChurnParity",
    "ChurnParityError",
    "ChurnScorer",
    "ChurnScores",
    "churn_bundle_problems",
    "classifier_scores",
    "read_churn_bundle",
    "verify_churn_parity",
    "write_churn_bundle",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A finished key-value-time run, reloaded to embed users without training or fitting.

A key-value-time recipe (`pragma_like`) encodes each history with the
registered `key_value_time` tokenizer, fitted when the run prepared its data
or when its token cache was built (`tfm cache-tokens`). A run keeps three
files that its checkpoint binds together:

- `tokenizer_state.json`, the fitted state, written once at setup
  (`write_tokenizer_state`): byte for byte the token cache's `tokenizer.json`
  for a cached run, else `KeyValueTimeTokenizer.state_dict()`.
  `tokenizer_state_manifest.json` records its SHA-256 and where it came from.
- `resolved_config.yaml`, the config the model was built from.
- `model.pt`, whose metadata records the SHA-256 of both files when training
  ends (`checkpoint_bindings`).

`KVTRun.load` rebuilds the tokenizer and the model only when all three agree.
A run trained before runs kept their state has neither the state nor the
bindings. `KVTRun.load` restores such a run from the token cache it read only
when the caller opts in with `LegacyTokenCache`: that cache, and the SHA-256
its `tokenizer.json` had when the run read it, taken from a record made then.
The cache is also checked against the run's tokenizer manifest.

`KVTRun.histories` cuts each user's events at an as-of time by the recipe's
rules, through the history builder the run's probes use (`data.loader`):
events at or before the as-of time, inside `data.observation_window`, the last
`data.sequence_length` of them, and none of another user. `KVTRun.encode`
tokenizes histories with the profiles it is given, one for every user:
undated attributes always, a dated milestone only when it happened by the
history's as-of time. `KVTRun.embed` is the model's readout in eval mode with
no training mask (`extract_embeddings`). Nothing here fits a tokenizer or
trains a weight.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from torch import nn

from tfm.api.builders import recipe_model
from tfm.config import RecipeConfig
from tfm.contracts.errors import SchemaError, UnsupportedCombinationError
from tfm.contracts.kvt import KeyValueTimeBatch
from tfm.contracts.schema import EntityProfile, TransactionEvent, TransactionSequence, ensure_utc
from tfm.contracts.tokenizers import LAYOUT_KEY_VALUE_TIME
from tfm.data.collate import collate_batch
from tfm.data.native_history import build_sequences_at_label_cutoffs
from tfm.data.splits.temporal import parse_duration
from tfm.features.tokenizers.key_value_time import KeyValueTimeTokenizer
from tfm.inference.embedding import extract_embeddings
from tfm.training.device import resolve_device

CHECKPOINT = "model.pt"
RESOLVED_CONFIG = "resolved_config.yaml"
TOKENIZER_MANIFEST = "tokenizer_manifest.json"
TOKENIZER_STATE = "tokenizer_state.json"
"""The fitted key-value-time state a run encoded with (`KeyValueTimeTokenizer.state_dict`)."""
TOKENIZER_STATE_MANIFEST = "tokenizer_state_manifest.json"
"""The state's SHA-256, its settings, and, for a cached run, the cache's identity."""
KVT_TOKENIZER = KeyValueTimeTokenizer.name
"""The one tokenizer a run may be restored with: the registered `key_value_time`."""
KVT_CLASS = f"{KeyValueTimeTokenizer.__module__}:{KeyValueTimeTokenizer.__qualname__}"
"""How a token cache and a cached run's tokenizer manifest name that tokenizer."""
TOKENIZER_BINDING = "tokenizer_state_sha256"
CONFIG_BINDING = "resolved_config_sha256"
"""The `model.pt` metadata keys binding the checkpoint to the run's state and config."""
CACHE_IDENTITY_KEYS: tuple[str, ...] = (
    "format_version",
    "build_id",
    "tokenizer",
    "tokenizer_settings",
    "book",
    "population",
    "fit",
    "amount_field",
)
"""The token cache manifest entries that identify the build a run read."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _replace_file(path: Path, data: bytes) -> None:
    """Write `data` to `path` through a temporary file, so no reader sees a partial file."""
    partial = path.with_name(f".{path.name}.partial")
    partial.write_bytes(data)
    os.replace(partial, path)


def _same_path(a: str | Path, b: str | Path) -> bool:
    return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()


@dataclass(frozen=True)
class AsOf:
    """One history request: `entity_id`'s events at or before `timestamp`.

    `timestamp` must carry a time zone; it is kept in UTC.
    """

    entity_id: str
    timestamp: datetime

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise SchemaError(
                f"The as-of time {self.timestamp.isoformat()} for {self.entity_id!r} has no "
                "time zone; give it in UTC, for example datetime(2025, 1, 1, tzinfo=UTC)."
            )
        object.__setattr__(self, "timestamp", ensure_utc(self.timestamp))


@dataclass(frozen=True)
class LegacyTokenCache:
    """Opt-in restore of a run trained before runs kept their tokenizer state.

    `path` is the token cache the run read, and `tokenizer_sha256` the SHA-256
    its `tokenizer.json` had when the run read it, taken from a record made
    then (for example when the cache was built), not read from the cache now.
    """

    path: Path
    tokenizer_sha256: str


@dataclass(frozen=True)
class TokenizerState:
    """The fitted tokenizer state a run encoded with, and where it was read.

    `source` is `run` for the run's own state, bound to its checkpoint, and
    `legacy_token_cache` for a restore from the cache a run trained before
    runs kept their state read (`LegacyTokenCache`). `token_cache` identifies
    the cache the state came from (`token_cache_identity`), if one.
    """

    state: Mapping[str, Any]
    source: Literal["run", "legacy_token_cache"]
    path: Path
    sha256: str
    token_cache: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "tokenizer": KVT_TOKENIZER,
            "source": self.source,
            "path": str(self.path),
            "sha256": self.sha256,
            "token_cache": None if self.token_cache is None else dict(self.token_cache),
        }


def token_cache_identity(cache_dir: str | Path) -> dict[str, Any]:
    """A built token cache's identity: its manifest's build and input entries
    (`CACHE_IDENTITY_KEYS`) and the SHA-256 of its fitted state and its profiles."""
    root = Path(cache_dir).expanduser()
    manifest = _read_json(root / "manifest.json")
    profiles = root / "profiles.parquet"
    return {
        "path": str(root),
        **{key: manifest[key] for key in CACHE_IDENTITY_KEYS if key in manifest},
        "tokenizer_json_sha256": sha256_file(root / "tokenizer.json"),
        "profiles_sha256": sha256_file(profiles) if profiles.is_file() else None,
    }


def checkpoint_metadata(run_dir: str | Path) -> Mapping[str, Any] | None:
    """`model.pt`'s metadata when the run has one, else `None`. The weights stay mapped."""
    checkpoint = Path(run_dir) / CHECKPOINT
    if not checkpoint.is_file():
        return None
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    metadata = payload.get("metadata") if isinstance(payload, dict) else None
    return metadata if isinstance(metadata, dict) else {}


def write_tokenizer_state(run_dir: str | Path, tokenizer: object) -> dict[str, Any] | None:
    """Keep the fitted `key_value_time` state `tokenizer` encodes with in `run_dir`, once.

    A cached run's tokenizer (`CachedTokenizer`) reads its tokens from the
    cache; its state is copied byte for byte from the cache's `tokenizer.json`.
    A run that fitted its own tokenizer writes `state_dict()`. A run directory
    that already holds a state keeps it when it is the same and raises
    `SchemaError` when it is not: setup never replaces the state a model was
    trained with. A run directory whose checkpoint was trained before runs kept
    their state gets none either, so a reused legacy run stays as it was
    trained (restore it with `LegacyTokenCache`). Returns what
    `tokenizer_state_manifest.json` records, or `None` when nothing is written.
    """
    from tfm.data.token_cache.store import CachedTokenizer

    root = Path(run_dir)
    fitted: KeyValueTimeTokenizer
    if (
        isinstance(tokenizer, CachedTokenizer)
        and type(tokenizer.tokenizer) is KeyValueTimeTokenizer
    ):
        fitted = tokenizer.tokenizer
        cache_dir = Path(tokenizer.cache.path)
        data = (cache_dir / "tokenizer.json").read_bytes()
        provenance: dict[str, Any] = {
            "source": "token_cache",
            "token_cache": token_cache_identity(cache_dir),
        }
    elif type(tokenizer) is KeyValueTimeTokenizer and tokenizer.vocabulary.fitted:
        fitted = tokenizer
        text = json.dumps(tokenizer.state_dict(), indent=1, sort_keys=True) + "\n"
        data = text.encode("utf-8")
        provenance = {"source": "fitted", "token_cache": None}
    else:
        return None
    digest = hashlib.sha256(data).hexdigest()
    own, manifest_path = root / TOKENIZER_STATE, root / TOKENIZER_STATE_MANIFEST
    if own.is_file():
        kept = sha256_file(own)
        if kept != digest:
            raise SchemaError(
                f"{own} holds another fitted tokenizer state (SHA-256 {kept}) than this setup "
                f"fits or reads ({digest}); a trained run keeps the state it was trained with. "
                "Use a new --run-dir for other data or another token cache."
            )
        return _read_json(manifest_path) if manifest_path.is_file() else None
    metadata = checkpoint_metadata(root)
    if metadata is not None and TOKENIZER_BINDING not in metadata:
        return None
    _replace_file(own, data)
    manifest = {
        "file": TOKENIZER_STATE,
        "sha256": digest,
        "tokenizer": KVT_TOKENIZER,
        "vocab_size": fitted.vocab_size,
        "settings": _jsonable(fitted.settings()),
        **provenance,
        "profiles": "not part of the state: a run encodes the profiles its data stage "
        "reads, and inference the profiles it is given",
    }
    _replace_file(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest


def checkpoint_bindings(run_dir: str | Path) -> dict[str, str]:
    """What `model.pt` records of the files its model was trained with: the SHA-256 of the
    run's tokenizer state and of its resolved config. Empty for a run without a state."""
    root = Path(run_dir)
    own = root / TOKENIZER_STATE
    if not own.is_file():
        return {}
    return {
        TOKENIZER_BINDING: sha256_file(own),
        CONFIG_BINDING: sha256_file(root / RESOLVED_CONFIG),
    }


def read_tokenizer_state(
    run_dir: str | Path, *, legacy_token_cache: LegacyTokenCache | None = None
) -> TokenizerState:
    """The fitted state a run encoded with: its own, checked against its manifest, or,
    for a run trained before runs kept one, the `legacy_token_cache` restore."""
    root = Path(run_dir)
    own = root / TOKENIZER_STATE
    if own.is_file():
        if legacy_token_cache is not None:
            raise SchemaError(
                f"{root} holds its own {TOKENIZER_STATE}; a legacy token cache restore is only "
                "for a run trained before runs kept their tokenizer state."
            )
        manifest_path = root / TOKENIZER_STATE_MANIFEST
        if not manifest_path.is_file():
            raise SchemaError(f"{own} has no {TOKENIZER_STATE_MANIFEST} beside it.")
        manifest = _read_json(manifest_path)
        if manifest.get("tokenizer") != KVT_TOKENIZER:
            raise UnsupportedCombinationError(
                f"{manifest_path} names the tokenizer {manifest.get('tokenizer')!r}; only the "
                f"registered {KVT_TOKENIZER!r} tokenizer is restored."
            )
        digest = sha256_file(own)
        if digest != manifest.get("sha256"):
            raise SchemaError(
                f"{own} changed after the run wrote it (SHA-256 {digest}, recorded "
                f"{manifest.get('sha256')})."
            )
        return TokenizerState(
            state=_read_json(own),
            source="run",
            path=own,
            sha256=digest,
            token_cache=manifest.get("token_cache"),
        )
    if legacy_token_cache is None:
        raise SchemaError(
            f"{root} holds no {TOKENIZER_STATE}: it was trained before runs kept their "
            "tokenizer state. Restore it from the token cache it read only by opting in with "
            "legacy_token_cache=LegacyTokenCache(path, tokenizer_sha256), the SHA-256 that "
            "cache's tokenizer.json had when the run read it."
        )
    return _legacy_state(root, legacy_token_cache)


def _legacy_state(run_dir: Path, legacy: LegacyTokenCache) -> TokenizerState:
    cache_dir = Path(legacy.path).expanduser().resolve()
    state_path, manifest_path = cache_dir / "tokenizer.json", cache_dir / "manifest.json"
    if not state_path.is_file() or not manifest_path.is_file():
        raise SchemaError(f"{cache_dir} holds no tokenizer.json and manifest.json.")
    digest = sha256_file(state_path)
    if digest != legacy.tokenizer_sha256.strip().lower():
        raise SchemaError(
            f"{state_path} has SHA-256 {digest}, not the {legacy.tokenizer_sha256} it had when "
            "the run read it: the cache was rebuilt or edited since."
        )
    recorded_path = run_dir / TOKENIZER_MANIFEST
    if not recorded_path.is_file():
        raise SchemaError(f"{run_dir} has no {TOKENIZER_MANIFEST} to check the cache against.")
    recorded = _read_json(recorded_path)
    read = recorded.get("token_cache")
    if read is None or not _same_path(read, cache_dir):
        raise SchemaError(
            f"{recorded_path} records that the run read the token cache {read!r}, not {cache_dir}."
        )
    identity = token_cache_identity(cache_dir)
    named = (("the run", recorded.get("tokenizer")), ("the cache", identity.get("tokenizer")))
    for name, value in named:
        if value != KVT_CLASS:
            raise UnsupportedCombinationError(
                f"{name} names the tokenizer {value!r}; only the registered {KVT_TOKENIZER!r} "
                f"tokenizer ({KVT_CLASS}) is restored."
            )
    return TokenizerState(
        state=_read_json(state_path),
        source="legacy_token_cache",
        path=state_path,
        sha256=digest,
        token_cache=identity,
    )


def _check_run_tokenizer(run_dir: Path, tokenizer: KeyValueTimeTokenizer, *, strict: bool) -> None:
    """Refuse a rebuilt tokenizer whose vocabulary or settings differ from what the run
    recorded at setup. `strict` requires the run to have recorded both."""
    path = run_dir / TOKENIZER_MANIFEST
    if not path.is_file():
        if strict:
            raise SchemaError(f"{run_dir} has no {TOKENIZER_MANIFEST}.")
        return
    recorded = _read_json(path)
    problems = []
    if "vocab_size" in recorded:
        if int(recorded["vocab_size"]) != tokenizer.vocab_size:
            problems.append(f"vocab_size {tokenizer.vocab_size}, recorded {recorded['vocab_size']}")
    elif strict:
        problems.append("no vocab_size recorded")
    settings = recorded.get("tokenizer_settings")
    if settings is not None:
        if settings != _jsonable(tokenizer.settings()):
            problems.append("tokenizer_settings differ")
    elif strict:
        problems.append("no tokenizer_settings recorded")
    if problems:
        raise SchemaError(
            f"The rebuilt tokenizer does not match {path}: " + "; ".join(problems) + "."
        )


def _check_checkpoint(
    run_dir: Path,
    metadata: Mapping[str, Any],
    tokenizer: KeyValueTimeTokenizer,
    state: TokenizerState,
) -> None:
    """Refuse a checkpoint that is not a key-value-time recipe checkpoint, or that a run
    bundle does not bind to its tokenizer state and resolved config."""
    checkpoint = run_dir / CHECKPOINT
    if metadata.get("layout") != LAYOUT_KEY_VALUE_TIME or "vocab_size" not in metadata:
        raise UnsupportedCombinationError(
            f"{checkpoint} is not a key-value-time recipe checkpoint: its metadata records "
            f"layout {metadata.get('layout')!r} and vocab_size {metadata.get('vocab_size')!r}."
        )
    if int(metadata["vocab_size"]) != tokenizer.vocab_size:
        raise SchemaError(
            f"{checkpoint} was trained on a vocabulary of {metadata['vocab_size']}, and the "
            f"fitted state {state.path} has {tokenizer.vocab_size}."
        )
    if state.source != "run":
        return
    expected = {
        TOKENIZER_BINDING: state.sha256,
        CONFIG_BINDING: sha256_file(run_dir / RESOLVED_CONFIG),
    }
    for key, digest in expected.items():
        bound = metadata.get(key)
        if bound is None:
            raise SchemaError(
                f"{checkpoint} records no {key}, so nothing binds it to this run's "
                f"{TOKENIZER_STATE} and {RESOLVED_CONFIG}. A run trained before runs kept "
                "their tokenizer state is restored with legacy_token_cache."
            )
        if bound != digest:
            raise SchemaError(
                f"{checkpoint} was trained with {key} {bound}, and the run now holds {digest}: "
                "a later setup changed the file it was trained with."
            )


@dataclass
class KVTRun:
    """A finished key-value-time run's model and fitted tokenizer, ready to embed histories."""

    run_dir: Path
    config: RecipeConfig
    tokenizer: KeyValueTimeTokenizer
    tokenizer_state: TokenizerState
    model: nn.Module
    checkpoint_sha256: str
    checkpoint_metadata: Mapping[str, Any]
    device: torch.device
    precision: Literal["fp32", "bf16"]
    batch_size: int

    @classmethod
    def load(
        cls,
        run_dir: str | Path,
        *,
        device: str | torch.device = "auto",
        precision: Literal["fp32", "bf16"] | None = None,
        batch_size: int | None = None,
        legacy_token_cache: LegacyTokenCache | None = None,
    ) -> KVTRun:
        """Rebuild `run_dir`'s model from its config and checkpoint, and its tokenizer from
        its fitted state (`read_tokenizer_state`). Nothing is trained or fitted.

        `precision` and `batch_size` default to the run's own inference settings
        (`evaluation.inference_precision`, `evaluation.inference_batch_size`).
        """
        root = Path(run_dir).expanduser()
        config_path, checkpoint = root / RESOLVED_CONFIG, root / CHECKPOINT
        for path in (config_path, checkpoint):
            if not path.is_file():
                raise SchemaError(f"{root} is not a trained run: it has no {path.name}.")
        config = RecipeConfig.model_validate(
            yaml.safe_load(config_path.read_text(encoding="utf-8"))
        )
        if config.features.tokenizer != KVT_TOKENIZER:
            raise UnsupportedCombinationError(
                f"{config_path} sets features.tokenizer {config.features.tokenizer!r}; only "
                f"runs of the registered {KVT_TOKENIZER!r} tokenizer are restored."
            )
        state = read_tokenizer_state(root, legacy_token_cache=legacy_token_cache)
        tokenizer = KeyValueTimeTokenizer.from_state(state.state)
        _check_run_tokenizer(root, tokenizer, strict=state.source == "legacy_token_cache")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
            raise SchemaError(f"{checkpoint} holds no state_dict mapping.")
        metadata = payload.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        _check_checkpoint(root, metadata, tokenizer, state)
        model = recipe_model(config, tokenizer.vocab_size, tokenizer=cast(Any, tokenizer))
        model.load_state_dict(payload["state_dict"])
        model.eval()
        evaluation = config.evaluation
        return cls(
            run_dir=root,
            config=config,
            tokenizer=tokenizer,
            tokenizer_state=state,
            model=model,
            checkpoint_sha256=sha256_file(checkpoint),
            checkpoint_metadata=metadata,
            device=device if isinstance(device, torch.device) else resolve_device(str(device)),
            precision=precision or evaluation.inference_precision,
            batch_size=batch_size or evaluation.inference_batch_size,
        )

    def histories(
        self, events: Sequence[TransactionEvent], requests: Sequence[AsOf]
    ) -> list[TransactionSequence]:
        """One history per request, in request order, by the run's history rules.

        Raise `SchemaError` for a request without an event of its user inside
        `data.observation_window` at or before its as-of time: the run's probes
        built no such history, so nothing was evaluated on one.
        """
        requests = list(requests)
        owners = {event.entity_id for event in events}
        empty = [r for r in requests if r.entity_id not in owners]
        if not empty:
            pairs = build_sequences_at_label_cutoffs(
                list(events),
                requests,
                max_events=self.config.data.sequence_length,
                observation_window=parse_duration(self.config.data.observation_window),
                loader=self.config.data.loader,
            )
            kept = iter(row for _seq, row in pairs)
            current = next(kept, None)
            for request in requests:
                if current is request:
                    current = next(kept, None)
                else:
                    empty.append(request)
            if not empty:
                return [seq for seq, _row in pairs]
        first = empty[0]
        raise SchemaError(
            f"{len(empty)} of {len(requests)} requests have no event of their user within "
            f"data.observation_window ({self.config.data.observation_window}) at or before "
            f"their as-of time (first: {first.entity_id!r} at {first.timestamp.isoformat()}); "
            "the run built no such history, so it has no embedding to give."
        )

    def encode(
        self, sequences: Sequence[TransactionSequence], profiles: Mapping[str, EntityProfile]
    ) -> KeyValueTimeBatch:
        """`sequences` tokenized with the fitted state and exactly `profiles`, as the run's
        probes collate theirs. Every history's user needs its profile in `profiles`: the
        run never trained or evaluated on a history without one."""
        wrong = [key for key, profile in profiles.items() if profile.entity_id != key]
        if wrong:
            raise SchemaError(
                f"{len(wrong)} profiles are keyed by another user than their entity_id "
                f"(first: {wrong[0]!r} holds {profiles[wrong[0]].entity_id!r})."
            )
        missing = sorted({seq.entity_id for seq in sequences} - set(profiles))
        if missing:
            raise SchemaError(
                f"{len(missing)} users have no profile: {missing[:5]}"
                + (" ..." if len(missing) > 5 else "")
                + ". Give each user its profile as of the as-of time."
            )
        self.tokenizer.set_profiles(profiles)
        batch = collate_batch(
            list(sequences),
            cast(Any, self.tokenizer),
            max_tokens=self.config.data.max_tokens,
            amount_key=self.config.data.amount_field,
        )
        return cast(KeyValueTimeBatch, batch)

    def embed(self, batch: KeyValueTimeBatch) -> NDArray[np.float32]:
        """The model's embedding of each row, in eval mode and without the MLM mask."""
        return extract_embeddings(
            self.model,
            batch,
            device=self.device,
            minibatch_size=self.batch_size,
            precision=self.precision,
        ).vectors


__all__ = [
    "CHECKPOINT",
    "CONFIG_BINDING",
    "KVT_CLASS",
    "KVT_TOKENIZER",
    "RESOLVED_CONFIG",
    "TOKENIZER_BINDING",
    "TOKENIZER_STATE",
    "TOKENIZER_STATE_MANIFEST",
    "AsOf",
    "KVTRun",
    "LegacyTokenCache",
    "TokenizerState",
    "checkpoint_bindings",
    "checkpoint_metadata",
    "read_tokenizer_state",
    "sha256_file",
    "token_cache_identity",
    "write_tokenizer_state",
]

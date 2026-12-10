# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Versioned local training metadata stored in every completed bundle.

The spec records the query, model plan, snapshot identity, and effective table
generation settings needed to reconstruct a fitted ``Trainer``. The bundle
manifest integrity-covers the spec. Graph storage and source data remain
separate and must be supplied through a compatible prediction snapshot.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from kumo_core.io.filesystem import atomic_write_bytes
from kumoapi.model_plan import ModelPlan, TrainingTableGenerationPlan

#: Bundle metadata filename and schema version.
SPEC_FILE = 'training-spec.json'
SPEC_VERSION = 1

MANIFEST_FILE = 'publication-manifest.json'
SPEC_ROLE = 'training_spec'
PROVENANCE_ROLE = 'provenance'
SCORING_DEFAULTS_ROLE = 'scoring_defaults'
HOLDOUT_ROLE = 'holdout'
HOLDOUT_META_ROLE = 'holdout_meta'


@dataclass(frozen=True)
class TrainingSpec:
    r"""Metadata needed to restore a fitted local ``Trainer``.

    ``snapshot_id`` records the fit-time graph and data versions for
    provenance. The graph itself is not embedded in the model bundle;
    prediction receives its graph through an explicit snapshot.
    """

    spec_version: int
    predictive_query: str
    model_plan: Dict[str, Any]
    snapshot_id: str
    training_table_generation: Dict[str, Any]
    graph_config: Optional[Dict[str, Any]] = None
    timestamp_precision: str = 'seconds'
    history_semantics: str = 'window_end'
    feature_stats_cutoff: Optional[str] = None


def write_training_spec(
    bundle_dir: Path,
    *,
    predictive_query: str,
    model_plan: ModelPlan,
    snapshot_id: str,
    training_table_generation: TrainingTableGenerationPlan,
    graph_config: Optional[Dict[str, Any]] = None,
    timestamp_precision: str = 'seconds',
    history_semantics: str = 'window_end',
    feature_stats_cutoff: Optional[str] = None,
) -> None:
    r"""Write an integrity-covered training spec into a completed bundle."""
    from kumo_core.artifacts import add_bundle_file
    from kumo_core.io.json import to_json_dict
    from kumo_core.pquery import validate_history_semantics

    validate_history_semantics(history_semantics)
    spec = TrainingSpec(
        spec_version=SPEC_VERSION,
        predictive_query=predictive_query,
        model_plan=to_json_dict(model_plan),
        snapshot_id=snapshot_id,
        training_table_generation=to_json_dict(training_table_generation),
        graph_config=graph_config,
        timestamp_precision=timestamp_precision,
        history_semantics=history_semantics,
        feature_stats_cutoff=feature_stats_cutoff,
    )
    spec_path = bundle_dir / SPEC_FILE
    atomic_write_bytes(
        spec_path,
        (json.dumps(asdict(spec), indent=2, sort_keys=True) +
         '\n').encode('utf-8'),
    )
    add_bundle_file(bundle_dir, SPEC_ROLE, SPEC_FILE)


def read_training_spec(bundle_dir: Path) -> TrainingSpec:
    r"""Reads back what `write_training_spec` wrote.

    Raises:
        ValueError: If `bundle_dir` carries no `training-spec.json` (not
            published by this SDK) or `publication-manifest.json` (not a
            `kumo_core` bundle at all), or the spec version is one this SDK
            cannot read.
    """
    spec_path = bundle_dir / SPEC_FILE
    if not spec_path.is_file():
        raise ValueError(
            f"No {SPEC_FILE} in {bundle_dir}: it was not written by "
            "Trainer.fit(), so what it was trained from "
            "is not recorded and it cannot be loaded.")
    with open(spec_path, encoding='utf-8') as handle:
        data = json.load(handle)
    if data.get('spec_version') != SPEC_VERSION:
        raise ValueError(
            f"{bundle_dir} carries training-spec version "
            f"{data.get('spec_version')!r}, which this SDK reads only "
            f"version {SPEC_VERSION}.")
    from kumo_core.pquery import validate_history_semantics

    history_semantics = validate_history_semantics(
        data.get('history_semantics', 'window_end'))
    return TrainingSpec(
        spec_version=data['spec_version'],
        predictive_query=data['predictive_query'],
        model_plan=data['model_plan'],
        snapshot_id=data['snapshot_id'],
        training_table_generation=data['training_table_generation'],
        graph_config=data.get('graph_config'),
        timestamp_precision=data.get('timestamp_precision', 'seconds'),
        history_semantics=history_semantics,
        feature_stats_cutoff=data.get('feature_stats_cutoff'),
    )


def listed_file(bundle_dir: Path, role: str) -> Optional[Path]:
    try:
        manifest = json.loads(
            (bundle_dir / MANIFEST_FILE).read_text(encoding='utf-8'))
        entries = manifest.get('artifacts') or []
    except (OSError, ValueError, AttributeError):
        return None
    return next((bundle_dir / entry['relative_path']
                 for entry in entries if entry.get('role') == role), None)


def read_bundle_artifact_paths(
        bundle_dir: Path) -> Tuple[Dict[str, str], str]:
    r"""Rebuild the verified ``role -> path`` mapping and the bundle id."""
    from kumo_core.artifacts import verify_model_bundle

    bundle_id = verify_model_bundle(bundle_dir)
    manifest_path = bundle_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        raise ValueError(
            f"No {MANIFEST_FILE} in {bundle_dir}: it is not a Kumo model "
            "bundle.")
    with open(manifest_path, encoding='utf-8') as handle:
        manifest = json.load(handle)
    artifacts = manifest.get('artifacts') or []
    spec_entries = [
        entry for entry in artifacts if entry.get('role') == SPEC_ROLE
    ]
    if (len(spec_entries) != 1
            or spec_entries[0].get('relative_path') != SPEC_FILE):
        raise ValueError(
            f"The model bundle at {bundle_dir} does not declare exactly one "
            f"integrity-covered {SPEC_FILE} artifact. Fit and export the "
            "model again.")
    return {
        entry['role']: str(bundle_dir / entry['relative_path'])
        for entry in artifacts
        if entry['role'] not in (
            SPEC_ROLE,
            PROVENANCE_ROLE,
            SCORING_DEFAULTS_ROLE,
            HOLDOUT_ROLE,
            HOLDOUT_META_ROLE,
        )
    }, bundle_id

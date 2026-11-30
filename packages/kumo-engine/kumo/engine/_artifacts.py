# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable references to shared graph and training-table artifacts."""

import re
from dataclasses import dataclass
from typing import Any

from kumo.engine._manifest import SnapshotManifest, TrainingTableManifest
from kumo_core.io.artifact import ArtifactFile, relative_path
from kumo_core.model_plan import TrainingTableGenerationPlan


@dataclass(frozen=True)
class SnapshotArtifact:
    """A durable physical graph build, without machine-local paths.

    Args:
        id: Logical graph and data-version identity.
        build_id: Native physical index identity.
        location: Store-relative immutable export location.
        identity: Snapshot export checksum identity.
        manifest: Portable provenance captured at publication.
        graph_config: Portable schema for driver-side query metadata.
        data_version: Full source-data version, independent of physical paths.
    """

    id: str
    build_id: str
    location: str
    identity: str
    manifest: SnapshotManifest | None
    graph_config: dict[str, Any]
    data_version: str


@dataclass(frozen=True)
class TrainingTableArtifact:
    """Portable training rows bound to an exact graph build.

    Args:
        id: Standard training-table identity.
        snapshot: Physical graph build required by these rows.
        location: Store-relative portable export location.
        files: Published Parquet inventory and checksums.
        query: Predictive query that produced the rows.
        generation_plan: Effective generation settings.
        required_stages: Required training splits.
        manifest: Portable provenance captured at publication.
        tt_id: Producer-native training-table identity.
    """

    id: str
    snapshot: SnapshotArtifact
    location: str
    files: tuple[ArtifactFile, ...]
    query: str
    generation_plan: TrainingTableGenerationPlan
    required_stages: tuple[str, ...]
    manifest: TrainingTableManifest | None
    tt_id: str

    def __post_init__(self) -> None:
        """Reject incomplete or unsafe row inventories before transfer.

        Raises:
            ValueError: If files are absent, duplicated, unsafe, or lack checksums.
        """
        relative_path(self.location)
        if not self.files or len({entry.name for entry in self.files}) != len(
            self.files
        ):
            raise ValueError("Training-table inventory must be nonempty and unique")
        for entry in self.files:
            name = relative_path(entry.name)
            if (
                name.suffix != ".parquet"
                or entry.size < 0
                or re.fullmatch(r"[0-9a-f]{64}", entry.sha256) is None
            ):
                raise ValueError(
                    "Training-table inventory needs Parquet file checksums"
                )


Artifact = SnapshotArtifact | TrainingTableArtifact

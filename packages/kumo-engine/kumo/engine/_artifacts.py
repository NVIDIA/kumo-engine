# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable metadata describing shared graph and training-table exports."""

import re
from dataclasses import dataclass
from typing import Any

from kumo.engine._manifest import SnapshotManifest, TrainingTableManifest
from kumo_core.io.artifact import ArtifactFile, relative_path
from kumo_core.model_plan import TrainingTableGenerationPlan


@dataclass(frozen=True)
class SnapshotArtifact:
    """A checked reference to a published graph build, without machine-local paths.

    Args:
        id: Logical graph and data-version identity.
        build_id: Native physical index identity.
        location: Existing MLOps snapshot export path, relative to the store.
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
        snapshot: Published physical graph dependency, if stored. Rows-only MLOps
            publications require an explicit local snapshot when loaded.
        location: Existing MLOps training-table export path, relative to the store.
        files: Published Parquet inventory and checksums.
        query: Predictive query that produced the rows.
        generation_plan: Effective generation settings.
        required_stages: Required training splits.
        manifest: Portable provenance captured at publication.
        tt_id: Producer-native training-table identity.
    """

    id: str
    snapshot: SnapshotArtifact | None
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

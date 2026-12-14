# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process-wide scratch placement and optional remote artifact preparation.

Configure before starting work. Existing artifact objects retain their own
physical paths when the scratch setting changes.
"""

from pathlib import Path
from typing import Optional, Union

import kumo.settings
from kumo.engine._compute_cluster import (
    ComputeClusterConfig,
    configure_cluster,
)


def configure(
    *,
    scratch_dir: Optional[Union[str, Path]] = None,
    compute_cluster: ComputeClusterConfig | None = None,
) -> None:
    r"""Set scratch placement and optionally enable Ray preparation.

    Args:
        scratch_dir: where `Graph.snapshot()`'s DiskGraph ingest and
            `Trainer.fit`/`predict`'s training/prediction runs read and
            write their working data -- e.g. a local NVMe SSD mount, for
            faster ingest/training than the default `~/.cache/kumo-engine`
            (typically the boot disk). Must be a local filesystem path --
            DiskGraph and GNN training read and write it directly, so a
            remote URI (an `s3://`/`gs://` path, a Snowflake stage) isn't
            accepted here. `None` leaves the current setting unchanged.

        compute_cluster: Enable remote preparation and training sampling on an
            initialized Ray cluster.
            Equal repeated configuration is a no-op; conflicting settings fail.

    Raises:
        ValueError: Scratch is remote or cluster reconfiguration conflicts.
        RuntimeError: Ray is uninitialized or no remote CPU node is available.
    """
    kumo.settings.configure(scratch_dir=scratch_dir)
    if compute_cluster is not None:
        configure_cluster(compute_cluster)

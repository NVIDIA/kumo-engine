# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native metadata-only seed schedules shared with local runtime iteration."""

import json
from dataclasses import asdict

from ._c import SeedSchedule, SeedScheduleConfig
from ._exceptions import DiskgraphConfigError
from .sampling_options import InheritEngineSeed, SamplingOptions

__all__ = ["SeedSchedule", "SeedScheduleConfig", "make_seed_schedule"]


def make_seed_schedule(
    dataset_ref: str, options: SamplingOptions
) -> tuple[SeedSchedule, int]:
    """Build a native schedule without opening graph adjacency or features.

    Args:
        dataset_ref: Local runtime manifest and seed-sidecar locations.
        options: Stage, epoch, worker, and resolved random-seed settings.

    Returns:
        Native schedule and its worker-local sample or timestamp-bucket count.

    Raises:
        DiskgraphConfigError: If seed settings or stage metadata are invalid.
        DiskgraphDataError: If metadata or seed sidecars contain invalid data.
        DiskgraphSystemError: If required metadata or sidecars cannot be read.
    """
    if options.rnd_seed is InheritEngineSeed.DEFAULT:
        raise DiskgraphConfigError("seed scheduling requires a resolved rnd_seed")
    config = SeedScheduleConfig(
        stage_key=options.stage,
        ranges=[],
        num_workers=options.num_workers,
        worker_id=options.worker_id,
        shuffle=options.shuffle,
        rnd_seed=options.rnd_seed,
        epoch=options.epoch,
        batch_size=options.batch_size,
        drop_last=options.drop_last,
        selected_stage_node_ids=options.selected_stage_node_ids,
    )
    schedule = SeedSchedule.from_manifest(
        dataset_ref,
        config,
        rhs_type=options.rhs_seed_node_type,
        group_by_timestamp=options.group_by_timestamp,
        weighted_options=(
            json.dumps(asdict(options.weighted_seed_sampling))
            if options.weighted_seed_sampling is not None
            else None
        ),
    )
    return schedule, schedule.num_samples()

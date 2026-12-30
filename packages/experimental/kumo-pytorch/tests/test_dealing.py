# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Global dealing (scheme A): length-capped batches dealt to W ranks, in process."""

from __future__ import annotations

import io
from collections.abc import Generator, Iterator

import pytest

import kumo.settings
from kumo.pytorch.dealing import DealState, deal, share_of, steps

pytest.importorskip("diskgraph")

import torch  # noqa: E402

from kumo.pytorch.anchors import split_selection  # noqa: E402
from kumo.pytorch.api import Batch, prepare  # noqa: E402
from proto.workload import CONTRACTS, PASSES, Workload, build  # noqa: E402


def _fake(counts: list[int], rank: int, world: int, start: DealState | None = None) -> list[str]:
    """Deal chunks of the given batch counts; batch names are ``b<global index>``."""
    starts = [sum(counts[:c]) for c in range(len(counts))]

    def share(chunk: int, offset: int, skip: int) -> Generator[str, None, int]:
        assert offset == starts[chunk]
        names = [f"b{starts[chunk] + j}" for j in range(counts[chunk])]
        return (yield from share_of(names, offset, skip, rank=rank, world_size=world))  # type: ignore[arg-type]

    return list(
        deal(len(counts), rank=rank, world_size=world, share=share, padding=lambda: "pad", start=start)  # type: ignore[arg-type,return-value]
    )


def test_the_documented_example() -> None:
    # W = 2; chunks of 4, 3, 2 and 4 batches (length-capped batches doc, §3.3)
    assert _fake([4, 3, 2, 4], 0, 2) == ["b0", "b2", "b4", "b6", "b8", "b10", "b12"]
    assert _fake([4, 3, 2, 4], 1, 2) == ["b1", "b3", "b5", "b7", "b9", "b11", "pad"]


@pytest.mark.parametrize("world", [1, 2, 3, 7])
@pytest.mark.parametrize("counts", [[4, 3, 2, 4], [1], [5, 0, 2], [3, 3, 3, 3, 3, 1]])
def test_every_rank_takes_ceil_g_over_w_steps_and_resumes_anywhere(
    counts: list[int], world: int
) -> None:
    total = sum(counts)
    for rank in range(world):
        full = _fake(counts, rank, world)
        assert len(full) == steps(total, world)
        real = [name for name in full if name != "pad"]
        assert real == [f"b{g}" for g in range(rank, total, world)]
        # resume from every position the iterator reports
        share_starts = [sum(counts[:c]) for c in range(len(counts))]

        def iterate() -> Iterator[tuple[str, DealState]]:
            def share(chunk: int, offset: int, skip: int) -> Generator[str, None, int]:
                names = [f"b{share_starts[chunk] + j}" for j in range(counts[chunk])]
                return (yield from share_of(names, offset, skip, rank=rank, world_size=world))  # type: ignore[arg-type]

            it = deal(len(counts), rank=rank, world_size=world, share=share, padding=lambda: "pad")  # type: ignore[arg-type]
            for name in it:
                yield name, it.state()  # type: ignore[misc]

        for index, (_, state) in enumerate(iterate()):
            assert _fake(counts, rank, world, state) == full[index + 1 :]


def _blob(batch: Batch) -> bytes:
    buffer = io.BytesIO()
    torch.save(batch, buffer)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def workload(tmp_path_factory: pytest.TempPathFactory) -> Workload:
    return build(tmp_path_factory.mktemp("hm-xs"))


@pytest.fixture(autouse=True)
def isolated_kumo_scratch(workload: Workload, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kumo.settings, "_configured", workload.scratch)


@pytest.mark.parametrize("output_format", ["model", "inspectable"])
def test_a_token_capped_pass_deals_one_global_sequence(
    workload: Workload, output_format: str
) -> None:
    arguments = {
        **PASSES["sequence"],
        "split": "train",
        "epoch": 1,
        "seed": 3,
        "shuffle": True,
        "output_format": output_format,
    }
    with prepare(CONTRACTS["sequence"](), None, workload.engine()) as plan:
        task = plan.materialize(workload.anchors(), fit_split="train")
        # world size 1 equals today's single-rank pass (DiskGraph's own native path)
        native = list(
            task._anchor_batches(
                split_selection("train"),
                chunk=64 * 2,
                batch_size=64,
                epoch=1,
                seed=3,
                shuffle=True,
                rank=0,
                world_size=1,
                drop_last=None,
                output_format=output_format,  # type: ignore[arg-type]
            )
        )
        single = list(task.batches(**arguments))  # type: ignore[arg-type]
        assert len(native) == len(single) > 8
        assert [_blob(b) for b in single] == [_blob(b) for b in native]
        reference = [_blob(b) for b in single]
        for world in (2, 7):
            for rank in range(world):
                mine = list(task.batches(**arguments, rank=rank, world_size=world))  # type: ignore[arg-type]
                assert len(mine) == steps(len(reference), world)
                real = [b for b in mine if not bool(b.metadata["is_padding"].all())]
                assert [_blob(b) for b in real] == reference[rank::world]
                if len(real) < len(mine):
                    assert len(real) + 1 == len(mine)
                    assert bool(mine[-1].metadata["is_padding"].all())
                # mid-pass resume continues exactly
                first = task.batches(**arguments, rank=rank, world_size=world)  # type: ignore[arg-type]
                taken = [next(first) for _ in range(2)]
                resumed = task.batches(**arguments, rank=rank, world_size=world)  # type: ignore[arg-type]
                resumed.load_state_dict(first.state_dict())
                assert [_blob(b) for b in taken + list(resumed)] == [_blob(b) for b in mine]

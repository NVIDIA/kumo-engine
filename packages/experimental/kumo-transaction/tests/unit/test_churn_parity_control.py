# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The churn parity gates on fixed measurements: the sensitivity control's margin, and the
strict replay gates the margin must not relax. Needs no run, book, or device."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tfm.inference.churn_bundle import (
    CONTROL_MARGIN,
    CONTROL_ROWS,
    EMBEDDING_ATOL,
    SCORE_ATOL,
    ChurnParity,
    ChurnParityError,
)

MEASURED_WEAKEST = 4.56e-4
"""The weakest control change of the full pragma_like run, which a margin of 100 failed."""
NOISE = 1.25e-6
STRONG = [MEASURED_WEAKEST, 6e-4, 8e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2]


def _controls(gaps: list[float]) -> pd.DataFrame:
    n = len(gaps)
    return pd.DataFrame(
        {
            "heldout_row": np.arange(n, dtype=np.int64),
            "entity_id": [f"user-{k}" for k in range(n)],
            "history_length": np.full(n, 16, np.int64),
            "dropped_event_id": [f"event-{k}" for k in range(n)],
            "dropped_event_time": pd.to_datetime(
                [f"2024-12-{k + 1:02d}T12:00:00" for k in range(n)], utc=True
            ),
            "embedding_max_abs_diff": np.asarray(gaps, np.float64),
            "same_layout_noise": np.full(n, NOISE),
        }
    )


def _parity(gaps: list[float], **changes: Any) -> ChurnParity:
    fields: dict[str, Any] = {
        "n_rows": 64,
        "n_positive": 9,
        "layout": "stored",
        "layout_widths_recorded": True,
        "history_length_mismatches": 0,
        "token_mismatches": 0,
        "raw_feature_max_abs_diff": 0.0,
        "stored_x_rows": 64,
        "stored_x_score_max_abs_diff": 0.0,
        "embedding_max_abs_diff": NOISE,
        "embedding_max_abs_diff_by_dimension": (NOISE,),
        "embedding_min_cosine": 1.0,
        "score_max_abs_diff": 0.0,
        "rows_moved": 0,
        "settings": {},
        "recorded": {},
        "recorded_from": {},
        "cases": pd.DataFrame(),
        "controls": _controls(gaps),
    }
    fields.update(changes)
    return ChurnParity(**fields)


def test_the_replay_tolerances_stay_frozen() -> None:
    assert (EMBEDDING_ATOL, SCORE_ATOL, CONTROL_ROWS) == (1e-5, 1e-6, 8)
    assert CONTROL_MARGIN * EMBEDDING_ATOL == pytest.approx(1e-4)


def test_the_measured_weakest_control_passes() -> None:
    parity = _parity(STRONG)
    assert parity.require() is parity
    assert parity.control_rows == len(STRONG)
    assert parity.control_min_embedding_max_abs_diff == MEASURED_WEAKEST


@pytest.mark.parametrize("gap", [9.9e-5, 1e-5, 0.0, float("nan")])
def test_one_control_short_of_the_margin_fails_naming_its_user_and_event(gap: float) -> None:
    (failure,) = _parity([*STRONG[:5], gap, *STRONG[6:]]).failures
    assert "fell short in 1 of 8 rows" in failure
    assert "user user-5's 16-event history" in failure and "(event-5 at 2024-12-06" in failure
    assert f"by only {gap:.3g}," in failure and f"up to {NOISE:.3g}" in failure


def test_every_control_short_of_the_margin_fails_with_every_row_counted() -> None:
    """The original failure's shape: no control row reaches the margin."""
    parity = _parity([9e-5, 8e-5, 7e-5, 6e-5, 5e-5, 4e-5, 3e-5, 2e-5])
    (failure,) = parity.failures
    assert "fell short in 8 of 8 rows" in failure and "user user-7's" in failure
    with pytest.raises(ChurnParityError, match="sensitivity control fell short"):
        parity.require()


def test_no_control_row_fails() -> None:
    parity = _parity([])
    assert parity.control_rows == 0 and np.isnan(parity.control_min_embedding_max_abs_diff)
    assert parity.failures == ("no sensitivity control: no compared row has two events",)


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        ({"embedding_max_abs_diff": 1.1e-5}, "an embedding component differs"),
        ({"embedding_max_abs_diff": 9.9e-5}, "an embedding component differs"),
        ({"score_max_abs_diff": 2e-6}, "in the stored layout a score differs"),
        ({"history_length_mismatches": 1}, "history lengths differ"),
        ({"token_mismatches": 1}, "rows' tokens differ"),
        ({"raw_feature_max_abs_diff": 1e-7}, "raw features differ"),
        ({"stored_x_score_max_abs_diff": 1e-9}, "scores the stored rows differently"),
        ({"n_rows": 0}, "no rows were compared"),
        (
            {
                "settings": {"minibatch_size": 64},
                "recorded": {"minibatch_size": 32},
                "recorded_from": {"minibatch_size": "bundle.json"},
            },
            "not a replay",
        ),
    ],
)
def test_the_strict_replay_gates_still_fail_beside_a_passing_control(
    change: dict[str, Any], failure: str
) -> None:
    parity = _parity(STRONG, **change)
    assert [item for item in parity.failures if failure in item]
    assert not [item for item in parity.failures if "sensitivity control" in item]
    with pytest.raises(ChurnParityError):
        parity.require()


def test_save_writes_each_control_row_beside_the_report(tmp_path: Path) -> None:
    out = _parity(STRONG).save(tmp_path / "parity")
    controls = pd.read_csv(out / "parity_controls.csv")
    assert list(controls.columns) == list(_controls(STRONG).columns)
    assert controls["embedding_max_abs_diff"].min() == pytest.approx(MEASURED_WEAKEST)
    report = json.loads((out / "parity.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["gates"]["control_min_embedding_max_abs_diff"] == pytest.approx(1e-4)

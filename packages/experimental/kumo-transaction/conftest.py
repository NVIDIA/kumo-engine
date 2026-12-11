# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provide a fitted CPU churn bundle and local kernel for churn scoring and explanation notebook smoke tests."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

from tfm.runtime.lab import SMOKE_ENV

CHURN_NOTEBOOKS = {"07_score_churn.ipynb", "explain_masked_amount.ipynb"}
CHURN_RUN_ENV = "TFM_CHURN_SMOKE_RUN"
CHURN_KERNEL = "kumo-txfm"
_CHURN_RUN = pytest.StashKey[tuple[tempfile.TemporaryDirectory[str], pytest.MonkeyPatch]]()


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.path.name not in CHURN_NOTEBOOKS or os.environ.get(SMOKE_ENV, "") in ("", "0"):
        return
    from tests.support.churn_run import churn_run_config

    from tfm.cli.recipe import run_command

    tmp = tempfile.TemporaryDirectory(prefix="pragma-notebook-")
    patch = pytest.MonkeyPatch()
    item.stash[_CHURN_RUN] = (tmp, patch)
    root = Path(tmp.name)
    config_path, _ = churn_run_config(root)
    run = root / "run"
    run_command("train", config_path=config_path, run_dir=run, device="cpu")
    run_command("report", config_path=config_path, run_dir=run, device="cpu", reuse_checkpoint=True)
    kernel = root / "jupyter" / "kernels" / CHURN_KERNEL
    kernel.mkdir(parents=True)
    spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": f"{CHURN_KERNEL} (notebook test)",
        "language": "python",
    }
    (kernel / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
    patch.setenv("JUPYTER_PATH", str(root / "jupyter"), prepend=os.pathsep)
    patch.setenv(CHURN_RUN_ENV, str(run))
    patch.setenv("TFM_RUN_DIR", str(run))
    patch.setenv("TFM_DEVICE", "cpu")


def pytest_runtest_teardown(item: pytest.Item) -> None:
    state = item.stash.get(_CHURN_RUN, None)
    if state is not None:
        tmp, patch = state
        patch.undo()
        tmp.cleanup()

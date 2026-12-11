# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from threading import Event, current_thread, main_thread

import pytest

from tfm.diagnose import scalar_cost


def test_samples_transient_process_rss(monkeypatch: pytest.MonkeyPatch) -> None:
    sampled = Event()

    def rss() -> int:
        if current_thread() is main_thread():
            return 4096
        sampled.set()
        return 8192

    monkeypatch.setattr(scalar_cost, "_resident_bytes", rss)
    with scalar_cost.measure_scalar_cost() as costs:
        assert sampled.wait(timeout=5)
    assert costs["start_process_rss_bytes"] == 4096
    assert costs["sampled_peak_process_rss_bytes"] == 8192
    assert costs["rss_sample_interval_seconds"] == 0.01


def test_unavailable_rss_still_returns_elapsed_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scalar_cost, "_resident_bytes", lambda: None)
    with scalar_cost.measure_scalar_cost() as costs:
        pass
    assert costs["start_process_rss_bytes"] is None
    assert costs["sampled_peak_process_rss_bytes"] is None
    assert costs["rss_sample_interval_seconds"] is None
    assert isinstance(costs["runtime_seconds"], float) and costs["runtime_seconds"] >= 0

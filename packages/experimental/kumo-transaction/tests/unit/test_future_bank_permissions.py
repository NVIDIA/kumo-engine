# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Published source-derived labels remain private in an existing public directory."""

import sqlite3
import stat
from contextlib import closing

from tfm.data.native_future_cache import FutureTargetBank


def test_published_bank_is_private_and_can_be_reloaded(tmp_path):
    tmp_path.chmod(0o755)
    bank = FutureTargetBank(tmp_path, "fixture", categorical=False)
    bank.path.write_text("old artifact")
    bank.path.chmod(0o644)
    with closing(sqlite3.connect(":memory:")) as source:
        source.execute("CREATE TABLE future_cache (sample, cutoff, values_blob, valid_blob)")
        source.execute("INSERT INTO future_cache VALUES (?,?,?,?)", ("a", 1, b"1234", b"1"))
        source.commit()
        bank.save(source)
        assert stat.S_IMODE(bank.path.stat().st_mode) == 0o600
        assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o755
        with closing(sqlite3.connect(":memory:")) as target:
            target.execute("CREATE TABLE future_cache (sample, cutoff, values_blob, valid_blob)")
            assert bank.load(target, expected=1, width=1)
            assert target.execute("SELECT * FROM future_cache").fetchall() == [
                ("a", 1, b"1234", b"1")
            ]

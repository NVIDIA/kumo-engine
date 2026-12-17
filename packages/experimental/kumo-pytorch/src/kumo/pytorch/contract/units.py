# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explanation units: the groups of source rows an explanation treats as one player."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["BUCKETS", "Unit"]

BUCKETS = ("hour", "day", "week", "month")
"""Calendar buckets a `Unit` may group by, in UTC; weeks start on Monday."""


@dataclass(frozen=True)
class Unit:
    """A group of one table's rows that an explanation adds or removes as one.

    Set at most one of ``group_by``, ``bucket``, ``column`` and ``each_row``;
    with none, the unit is every row of ``table`` the sample may read.

    - ``group_by``: one unit per value of a column, such as a basket or session
      ID, or a foreign key for a related entity (merchant, device). Rows whose
      value is null form one unit.
    - ``bucket``: one unit per calendar bucket of the table's clock.
    - ``each_row``: one unit per row.
    - ``column``: the column across every row the sample may read; removing it
      sets the column to null in those rows. The only kind allowed on the
      sample's entity table.

    ``within`` names another unit on the same table. Its units are then split
    by that unit first, so a visit within a day that crosses midnight becomes
    two units, one per day.

    :param table: the table whose rows are grouped.
    :param group_by: a column of ``table``.
    :param bucket: ``"hour"``, ``"day"``, ``"week"`` or ``"month"``.
    :param column: a column of ``table`` other than its key or clock.
    :param each_row: one unit per row.
    :param within: the parent unit's name.
    """

    table: str
    group_by: str | None = None
    bucket: str | None = None
    column: str | None = None
    each_row: bool = False
    within: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.table, str) or not self.table:
            raise ValueError("Unit.table must be a table name")
        for name in ("group_by", "bucket", "column", "within"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"Unit.{name} must be a non-empty string or None")
        if not isinstance(self.each_row, bool):
            raise ValueError("Unit.each_row must be a bool")
        chosen = [
            name for name in ("group_by", "bucket", "column", "each_row") if getattr(self, name)
        ]
        if len(chosen) > 1:
            raise ValueError(f"Unit sets {' and '.join(chosen)}; set at most one")
        if self.bucket is not None and self.bucket not in BUCKETS:
            raise ValueError(f"Unit.bucket {self.bucket!r} must be one of {', '.join(BUCKETS)}")
        if self.column is not None and self.within is not None:
            raise ValueError("a column Unit cannot be within another unit")

    @property
    def kind(self) -> str:
        """``"table"``, ``"group"``, ``"bucket"``, ``"row"`` or ``"column"``."""

        if self.group_by is not None:
            return "group"
        if self.bucket is not None:
            return "bucket"
        if self.column is not None:
            return "column"
        return "row" if self.each_row else "table"

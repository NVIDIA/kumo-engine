# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The roster: which incarnation fills each feeder slot, by generation; rank 0 its one writer.

Each generation is its own record, ``jobs/<job_id>/roster/<generation>.json``, created
with a conditional create. Writing generation g + 1 succeeds once, so a stale leader
(one that read g or earlier) can never overwrite a newer leader's roster. The latest
roster is the highest generation present.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from kumo.pytorch.runtime.store import ArtifactStore

SlotState = Literal["launching", "ready", "suspect", "draining", "fenced"]


@dataclass(frozen=True)
class SlotRecord:
    slot: int
    incarnation: int
    state: SlotState
    handle: str = ""
    report: Mapping[str, object] = field(default_factory=dict)  # the feeder's ready report

    def to_json(self) -> dict[str, object]:
        return {
            "slot": self.slot,
            "incarnation": self.incarnation,
            "state": self.state,
            "handle": self.handle,
            "report": dict(self.report),
        }

    @staticmethod
    def from_json(value: Mapping[str, object]) -> SlotRecord:
        return SlotRecord(
            int(value["slot"]),  # type: ignore[arg-type]
            int(value["incarnation"]),  # type: ignore[arg-type]
            value["state"],  # type: ignore[arg-type]
            str(value.get("handle", "")),
            dict(value.get("report", {})),  # type: ignore[call-overload]
        )


@dataclass(frozen=True)
class Roster:
    job_id: str
    generation: int
    slots: tuple[SlotRecord, ...]
    failed: str = ""

    def slot(self, slot: int) -> SlotRecord | None:
        for record in self.slots:
            if record.slot == slot:
                return record
        return None

    def with_slot(self, record: SlotRecord) -> Roster:
        slots = tuple(record if r.slot == record.slot else r for r in self.slots)
        return replace(self, slots=slots)

    def to_json(self) -> str:
        return json.dumps(
            {
                "job_id": self.job_id,
                "generation": self.generation,
                "failed": self.failed,
                "slots": [record.to_json() for record in self.slots],
            },
            sort_keys=True,
        )

    @staticmethod
    def from_json(text: str) -> Roster:
        value = json.loads(text)
        return Roster(
            value["job_id"],
            int(value["generation"]),
            tuple(SlotRecord.from_json(record) for record in value["slots"]),
            value.get("failed", ""),
        )


class RosterStore:
    """Generations of one job's roster in an artifact store."""

    def __init__(self, store: ArtifactStore, job_id: str) -> None:
        self._store = store
        self.job_id = job_id

    def _path(self, generation: int) -> str:
        return f"jobs/{self.job_id}/roster/{generation:08d}.json"

    def latest(self) -> Roster | None:
        """The highest generation written; probes upward from a hint (generations are few)."""
        hint = self._store.get_text(f"jobs/{self.job_id}/roster/latest")
        generation = int(hint) if hint else 1
        found: Roster | None = None
        while (text := self._store.get_text(self._path(generation))) is not None:
            found = Roster.from_json(text)
            generation += 1
        if found is None and generation > 1:
            return self._scan_from(1)
        return found

    def _scan_from(self, generation: int) -> Roster | None:
        found = None
        while (text := self._store.get_text(self._path(generation))) is not None:
            found = Roster.from_json(text)
            generation += 1
        return found

    def write(self, roster: Roster) -> bool:
        """Create generation ``roster.generation``; False if a newer leader already has."""
        if not self._store.create_text(self._path(roster.generation), roster.to_json()):
            return False
        self._store.put_text(f"jobs/{self.job_id}/roster/latest", str(roster.generation))
        return True

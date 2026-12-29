# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source rows behind a batch's event inputs, returned only on request."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar


@dataclass(frozen=True)
class TokenProvenance:
    """The declared field each token of one token input encodes.

    ``field_slots`` has the shape of the input's ``value_ids``: the index into
    ``fields`` of the field a token encodes, ``-1`` for padding, separators
    and other tokens that encode no field, or `ALL_FIELDS` (``-2``) for a
    `Composite` token, which encodes every field in ``fields`` together. With
    the input's existing ``source_event_indices``, which give each token's
    ``row`` in `Provenance.events`, it names the source row and columns of
    every token.

    :param field_slots: per-token field index, laid out like ``value_ids``.
    :param fields: declared field names, in the input's field order.
    :param columns: for each field, its source column per event component, as
        ``{component: "table.column"}``; ``None`` for a derived or constant
        field.
    """

    ALL_FIELDS: ClassVar[int] = -2
    """The ``field_slots`` value of a token that encodes every field (`Composite`)."""

    field_slots: Any
    fields: tuple[str, ...]
    columns: tuple[Mapping[str, str | None], ...]


@dataclass(frozen=True)
class Provenance:
    """Source rows behind each event input, from ``provenance=True``.

    Found in ``Batch.metadata["provenance"]``, never in ``inputs``, so a model
    cannot read it. ``events`` maps each event input to an Arrow table with one
    row per event read for a sample:

    - ``sample``: the sample's index in the batch.
    - ``row``: the event's batch-wide row index in the input, the value used by
      ``source_event_indices``, ``owner`` and ``sequence.event_indices``;
      null for an excluded event.
    - ``position``: the event's position within its sample's history, in the
      input's declared order; null for an excluded event.
    - ``component``: the event declaration: its `SampleSpec.events` name, or
      its `SampleSpec.current_events` name for an input reading current events.
    - ``table``: the source table.
    - ``key``: the source primary key in its declared Arrow type, or, for a
      keyless table, the engine's row ID. Keyless IDs are stable for one index
      on one engine, not across engines. When the components an input
      declares key their tables with different types, keys are strings, with
      binary keys in hex, in every batch, whichever components it read.
    - ``time``: the event time, in ``Batch.metadata["timestamp_unit"]``
      (seconds when absent).
    - ``excluded``: true for an event the engine returned but the input left
      out under its ``max_events``/``keep`` limit or ``missing="skip_event"``,
      or whose every token a `Flatten` history dropped.

    Included events come first, ordered by ``row``. Events an engine never read,
    for example those beyond an `EventSpec` ``limit``, are not listed.
    ``tokens`` holds `TokenProvenance` for each token input over events.

    ``nodes`` maps each graph input to one Arrow table per node table, with a
    row per node in the order of ``inputs[name]["nodes"][table]``:

    - ``sample``: the sample that owns the node.
    - ``key``: the source primary key in its declared Arrow type, or the
      engine's row ID for a keyless table.
    - ``hop``: the sampling hop that discovered the node, ``0`` for a seed.
    - ``path``: the ``relation``/``direction`` (``forward`` or ``reverse``)
      steps from the seed to the node, one per hop.

    Hops are discovery hops, not shortest-path distances. A node reached by
    several edges in its hop takes the path of the first. The input's sampled
    edges link each node to its parent. Only ``topology="sampled"`` records
    discovery, so under ``"relations"`` ``hop`` and ``path`` are null.

    ``values`` maps each entity value an entity input reads, and every value a
    derived one is computed from, to an Arrow table with one row per sample
    describing the rows that define it, rather than listing them:

    - ``kind``: ``field``, ``aggregate``, ``compare``, ``derived`` or
      ``constant``.
    - ``table``, ``path``: the table read and the relations followed from the
      sample entity to reach it.
    - ``key``: the sample entity's primary key, in its declared Arrow type,
      where ``path`` starts.
    - ``column``, ``operation``: the column read and its reduction,
      comparison or derived operation.
    - ``filters``: the declared row filters, as text, plus the anchor-time
      test of an active interval (`Rows.active`).
    - ``distinct``: for an aggregate, whether traversal keeps one visit per
      destination row (`Rows.distinct`) rather than every visit.
    - ``group_by``: grouping keys, innermost first, for a grouped aggregate.
    - ``groups``: for a grouped aggregate, each `GroupBy` innermost first, with
      its ``keys`` and the named reductions in ``values`` (each a ``name``,
      ``operation`` and ``column``); ``column`` then names a value of the
      outermost one.
    - ``start``, ``stop``: the time window on ``window_column``, in
      ``Batch.metadata["timestamp_unit"]``; ``start`` is exclusive, ``stop``
      inclusive, and null means open. A bound beyond the int64 range is
      reported as the int64 window that selects the same timestamps: an open
      bound when every timestamp satisfies it, and ``start`` and ``stop`` both
      the int64 minimum when the window ends before every timestamp. Rows
      without a window use the table's clock up to the sample time, as row
      selection does. A field with a clock (its ``time_column``, or a joined
      table's) reads rows up to the sample time, and ``latest`` takes the
      latest on ``window_column``.
    - ``inputs``: the values a ``compare`` or ``derived`` value is computed from.
    - ``value``: a ``constant``'s value in its declared Arrow type, so a typed
      NULL is a null of that type; for every other kind, a column of Arrow
      type null.

    :param events: per event input, an Arrow table of source rows.
    :param tokens: per token input, the field each token encodes.
    :param nodes: per graph input and node table, an Arrow table of nodes.
    :param values: per entity value, an Arrow table of its defining query.
    """

    events: Mapping[str, Any] = field(default_factory=dict)
    tokens: Mapping[str, TokenProvenance] = field(default_factory=dict)
    nodes: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    values: Mapping[str, Any] = field(default_factory=dict)

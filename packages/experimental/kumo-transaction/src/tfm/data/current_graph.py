# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate only the rows and topology delivered to the schema-agnostic GNN."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, replace

import torch

from tfm.contracts.graph import CurrentGraphTargets, GraphBatch, utc_us
from tfm.contracts.table_source import TableSource
from tfm.data.graph import STATISTICS, FutureTargetTransform
from tfm.data.native_future_categories import CategoryVocabulary
from tfm.features.schema_agnostic import TEXT, TypedGraphSchema


@dataclass(frozen=True)
class CurrentCategories:
    vocabularies: tuple[CategoryVocabulary, ...]

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(len(v.categories) + 1 for v in self.vocabularies)

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(column for v in self.vocabularies for column in v.columns)


class CurrentGraphBuilder:
    """Stream train-only statistics, then reconstruct each delivered input batch.

    Typed value/presence pairs contain raw numeric values and fixed text-bank
    IDs. Categorical support uses those IDs only for declared categorical fields;
    the fitted target vocabulary never enters the encoder. Per-root BFS uses the
    delivered FK edges (including an inverse when hop trimming kept only one
    message direction). Terminals are deduplicated within each hop/role group.
    Shared batches use their actual union topology, bounded by the input depth.
    """

    def __init__(
        self,
        source: TableSource,
        schema: TypedGraphSchema,
        *,
        depth: int,
        partition_end_us: int,
        categorical_kl: bool,
    ) -> None:
        self.depth, self.partition_end_us = depth, partition_end_us
        self.tables = {t.name: t for t in source.tables if t.name in schema.fields}
        self.directed = tuple(schema.roles)
        self.inverse = {}
        for role in source.relationships:
            forward = role.parent, role.name, role.child
            backward = role.child, f"rev_{role.name}", role.parent
            if forward in schema.roles and backward in schema.roles:
                self.inverse[forward], self.inverse[backward] = backward, forward
        if set(self.inverse) != set(self.directed):
            raise ValueError("CurrentGraph typed roles differ from source FK declarations")
        self.targets = {
            name: tuple((f"raw:{alias}", i) for i, alias in enumerate(table.numeric))
            if source.future_numeric is None
            else tuple(
                (column, tuple(table.numeric).index(alias))
                for column, alias in source.future_numeric.get(name, {}).items()
            )
            for name, table in self.tables.items()
        }
        self.groups = tuple(
            (hop, role)
            for hop in range(1, depth + 1)
            for role in self.directed
            if not self.tables[role[2]].immutable
        )
        self.columns = tuple(
            f"{hop}/{parent}/{role}/{child}/{field}"
            for hop, (parent, role, child) in self.groups
            for field in (
                "count",
                *(f"{column}/{stat}" for column, _ in self.targets[child] for stat in STATISTICS),
            )
        )
        if not self.columns:
            raise ValueError("CurrentGraph requires a mutable input terminal table")
        self.categorical = {}
        for name, table in self.tables.items():
            fields = []
            if categorical_kl and not table.immutable:
                for i, alias in enumerate(table.categorical, len(table.numeric)):
                    if schema.fields[name][i][1] != TEXT:
                        raise ValueError(
                            "CurrentGraph categorical KL requires string, boolean or integer fields"
                        )
                    fields.append((alias, i))
            self.categorical[name] = tuple(fields)
        self.categorical_kl = categorical_kl
        self.categories: CurrentCategories | None = None

    @torch.inference_mode(False)
    @torch.no_grad()
    def raw(self, graph: GraphBatch) -> tuple[CurrentGraphTargets, list[dict[str, Counter[str]]]]:
        graph.assert_validated()
        if any(x.device.type != "cpu" for x in graph.node_features.values()):
            raise ValueError("Build CurrentGraph targets on CPU before device transfer")
        # Trimming may omit the outermost destination direction. Either message
        # direction still identifies the same sampled physical FK link.
        adjacency: dict[tuple[str, int], dict[tuple[str, str, str], set[int]]] = {}
        for parent, role, child in self.directed:
            edge = graph.edge_index[parent, role, child]
            for left, right in edge.t().tolist():
                adjacency.setdefault((parent, left), {}).setdefault(
                    (parent, role, child), set()
                ).add(right)
                inverse = self.inverse[parent, role, child]
                adjacency.setdefault((child, right), {}).setdefault(inverse, set()).add(left)
        values, masks, all_counts = [], [], []
        for root in graph.root_index.tolist():
            distances = {(graph.root_type, root): 0}
            queue = deque(distances)
            while queue:
                node = queue.popleft()
                distance = distances[node]
                if distance >= self.depth - 1:
                    continue
                for role, neighbors in adjacency.get(node, {}).items():
                    for index in neighbors:
                        child = role[2], index
                        if child not in distances:
                            distances[child] = distance + 1
                            queue.append(child)
            out, valid, counts = [], [], {}
            for hop, role in self.groups:
                parent, name, child = role
                terminal = sorted(
                    {
                        index
                        for node, distance in distances.items()
                        if node[0] == parent and distance == hop - 1
                        for index in adjacency.get(node, {}).get(role, ())
                    }
                )
                rows = graph.node_features[child][terminal]
                out.append(float(len(rows)))
                valid.append(True)
                for _column, i in self.targets[child]:
                    finite = rows[(rows[:, 2 * i + 1] > 0), 2 * i].double().tolist()
                    n = len(finite)
                    total = math.fsum(finite)
                    mean = total / n if n else 0.0
                    std = (
                        math.sqrt(math.fsum((x - mean) ** 2 for x in finite) / (n - 1))
                        if n > 1
                        else 0.0
                    )
                    out.extend(
                        (
                            float(n),
                            total,
                            mean,
                            min(finite, default=0.0),
                            max(finite, default=0.0),
                            std,
                        )
                    )
                    valid.extend((True, not len(rows) or n > 0, n > 0, n > 0, n > 0, n > 1))
                for alias, i in self.categorical[child]:
                    observed = rows[rows[:, 2 * i + 1] > 0, 2 * i]
                    counts[f"{hop}/{parent}/{name}/{child}/categorical:{alias}"] = Counter(
                        str(int(x)) for x in observed.tolist()
                    )
            values.append(out)
            masks.append(valid)
            all_counts.append(counts)
        return CurrentGraphTargets(
            graph.anchors,
            torch.tensor(values, dtype=torch.float64),
            torch.tensor(masks, dtype=torch.bool),
            self.columns,
            0,
            0,
            torch.tensor([utc_us(a.cutoff) for a in graph.anchors], dtype=torch.long),
            self.partition_end_us,
        ), all_counts

    @torch.inference_mode(False)
    @torch.no_grad()
    def fit(self, batches: Iterable[GraphBatch]) -> FutureTargetTransform:
        """Fit signed-log moments and category support from a training stream."""
        n = torch.zeros(len(self.columns), dtype=torch.float64)
        mean, m2 = torch.zeros_like(n), torch.zeros_like(n)
        support: dict[str, set[str]] = {}
        for graph in batches:
            raw, counts = self.raw(graph)
            x = torch.where(raw.valid, raw.values.sign() * raw.values.abs().log1p(), 0.0)
            size = raw.valid.sum(0)
            center = x.sum(0) / size.clamp_min(1)
            delta = center - mean
            total = n + size
            m2 += torch.where(raw.valid, (x - center).square(), 0.0).sum(
                0
            ) + delta.square() * n * size / total.clamp_min(1)
            mean += delta * size / total.clamp_min(1)
            n = total
            for row in counts:
                for group, categories in row.items():
                    support.setdefault(group, set()).update(categories)
        scale = (m2 / n.clamp_min(1)).sqrt()
        selected = ((n >= 2) & (scale > 1e-6)).nonzero().flatten()
        if not len(selected):
            raise ValueError("CurrentGraph has no nonconstant training targets")
        if self.categorical_kl:
            self.categories = CurrentCategories(
                tuple(
                    CategoryVocabulary(group, tuple(sorted(values)))
                    for group, values in sorted(support.items())
                    if len(values) > 1
                )
            )
            if not self.categories.vocabularies:
                raise ValueError(
                    "Categorical KL needs an input terminal group with multiple training categories"
                )
        return FutureTargetTransform(
            self.columns, tuple(selected.tolist()), mean[selected].float(), scale[selected].float()
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def normalized(
        self, graph: GraphBatch, transform: FutureTargetTransform
    ) -> CurrentGraphTargets:
        raw, counts = self.raw(graph)
        normalized = transform.apply(raw)
        assert isinstance(normalized, CurrentGraphTargets)
        if self.categories is None:
            return replace(normalized, values=normalized.values.float())
        values = torch.zeros((graph.batch_size, sum(self.categories.widths)))
        valid = torch.zeros_like(values, dtype=torch.bool)
        offset = 0
        for vocabulary in self.categories.vocabularies:
            width = len(vocabulary.categories) + 1
            slots = {value: i for i, value in enumerate(vocabulary.categories)}
            for i, row in enumerate(counts):
                categories = row.get(vocabulary.group, Counter())
                total = sum(categories.values())
                if total:
                    valid[i, offset : offset + width] = True
                    for value, count in categories.items():
                        values[i, offset + slots.get(value, width - 1)] += count / total
            offset += width
        return replace(
            normalized,
            values=torch.cat((normalized.values.float(), values), dim=1),
            valid=torch.cat((normalized.valid, valid), dim=1),
            columns=normalized.columns + self.categories.columns,
            categorical_groups=self.categories.widths,
        )

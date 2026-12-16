# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared row attention and relation-conditioned message passing."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tfm.compositions.gnn import GNNEncoder
from tfm.contracts.graph import GraphBatch
from tfm.features.schema_agnostic import DATE, NUMBER, TEXT, TypedGraphSchema

ROW_WIDTH = 64
GRAPH_WIDTH = 128
ROWS_PER_ATTENTION_CALL = 8192
MASKED_ROW_LOSS_WEIGHT = 0.25


class _RowEncoder(nn.Module):
    """Encode each row as a set of named, typed cells."""

    def __init__(self, text_width: int) -> None:
        super().__init__()
        self.header = nn.Linear(text_width, ROW_WIDTH, bias=False)
        self.text = nn.Linear(text_width, ROW_WIDTH, bias=False)
        self.number = nn.Sequential(
            nn.Linear(4, ROW_WIDTH), nn.GELU(), nn.Linear(ROW_WIDTH, ROW_WIDTH)
        )
        self.date = nn.Linear(4, ROW_WIDTH)
        self.missing = nn.Parameter(torch.zeros(3, ROW_WIDTH))
        self.masked = nn.Parameter(torch.zeros(ROW_WIDTH))
        self.normalize = nn.LayerNorm(ROW_WIDTH)
        self.transformer = nn.TransformerEncoderLayer(
            ROW_WIDTH,
            4,
            2 * ROW_WIDTH,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.numeric_decoder = nn.Linear(ROW_WIDTH, 4)
        self.date_decoder = nn.Linear(ROW_WIDTH, 4)
        self.text_decoder = nn.Linear(ROW_WIDTH, text_width, bias=False)

    def cells(
        self, raw: Tensor, present: Tensor, kinds: Tensor, semantic: Tensor
    ) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor]]:
        number = raw.masked_fill(kinds != NUMBER, 0).float()
        fraction, exponent = torch.frexp(number)
        numeric = torch.stack(
            (
                number.sign(),
                fraction.abs(),
                exponent.float().clamp(-127, 127) / 16,
                number.sign() * number.abs().log1p() / 10,
            ),
            dim=-1,
        )
        day = raw.masked_fill(kinds != DATE, 0).float()
        date = torch.stack(
            (
                day / 20_000,
                (2 * math.pi * day / 365.25).sin(),
                (2 * math.pi * day / 365.25).cos(),
                (2 * math.pi * day / 7).sin(),
            ),
            dim=-1,
        )
        text_ids = raw.masked_fill(kinds != TEXT, 0).long()
        unique, inverse = torch.unique(text_ids, return_inverse=True)
        text = self.text(semantic[unique])[inverse]
        values = torch.where(
            (kinds == NUMBER)[:, None],
            self.number(numeric),
            torch.where((kinds == DATE)[:, None], self.date(date), text),
        )
        return torch.where(present[:, :, None], values, self.missing[kinds]), (
            numeric,
            text_ids,
            date,
        )

    def forward(self, keys: Tensor, values: Tensor) -> Tensor:
        return torch.cat(
            [
                self.normalize(self.transformer(keys + rows).mean(dim=1))
                for rows in values.split(ROWS_PER_ATTENTION_CALL)
            ]
        )

    def reconstruction(
        self,
        keys: Tensor,
        values: Tensor,
        present: Tensor,
        kinds: Tensor,
        targets: tuple[Tensor, Tensor, Tensor],
    ) -> Tensor:
        mask = (torch.rand_like(present, dtype=torch.float32) < 0.30) & present
        tokens = self.transformer(keys + torch.where(mask[:, :, None], self.masked, values))
        numeric, text, date = targets
        numeric_loss = F.smooth_l1_loss(
            self.numeric_decoder(tokens).float(), numeric, reduction="none"
        ).mean(dim=-1)
        date_loss = F.smooth_l1_loss(
            self.date_decoder(tokens).float(), date, reduction="none"
        ).mean(dim=-1)
        text_loss = 1 - F.cosine_similarity(self.text_decoder(tokens).float(), text, dim=-1)
        loss = torch.where(
            kinds == NUMBER, numeric_loss, torch.where(kinds == DATE, date_loss, text_loss)
        )
        return torch.where(mask, loss, 0).sum() / mask.sum().clamp_min(1)


class _RelationLayer(nn.Module):
    """Mean within each directed role, then max across roles at each receiver."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Linear(ROW_WIDTH, GRAPH_WIDTH)
        self.update = nn.Sequential(
            nn.Linear(2 * GRAPH_WIDTH, GRAPH_WIDTH),
            nn.SiLU(),
            nn.Linear(GRAPH_WIDTH, GRAPH_WIDTH),
        )
        self.norm = nn.LayerNorm(GRAPH_WIDTH)

    def forward(
        self,
        states: Tensor,
        descriptors: Tensor,
        send: Tensor,
        bucket: Tensor,
        receive: Tensor,
        role: Tensor,
        count: Tensor,
    ) -> Tensor:
        neighbors = states[send]
        mean = neighbors.new_zeros((len(receive), GRAPH_WIDTH)).index_add_(0, bucket, neighbors)
        messages = mean / count[:, None].to(mean.dtype) * self.gate(descriptors)[role].tanh()
        pooled = states.new_zeros(states.shape)
        pooled.scatter_reduce_(
            0,
            receive[:, None].expand_as(messages),
            messages,
            reduce="amax",
            include_self=False,
        )
        return self.norm(states + self.update(torch.cat((states, pooled), dim=-1)))


class SchemaAgnosticGraphEncoder(nn.Module):
    """Encode typed rows and directed relations with weights shared across schemas."""

    semantic: Tensor
    empty_id: Tensor
    role_ids: Tensor

    def __init__(self, spec: GNNEncoder, schema: TypedGraphSchema) -> None:
        super().__init__()
        self.spec = spec
        self.hidden_size = spec.hidden_size
        semantic = schema.semantic
        if semantic.ndim != 2 or not semantic.is_floating_point() or not len(semantic):
            raise ValueError("Typed graph descriptors require a nonempty floating-point bank")
        if set(schema.fields) != set(dict(spec.node_widths)) or set(schema.roles) != set(
            spec.relations
        ):
            raise ValueError("Typed fields and directed roles must match the graph specification")
        descriptors = [schema.empty, *schema.roles.values()]
        for name, width in spec.node_widths:
            fields = schema.fields[name]
            if width != max(1, 2 * len(fields)) or any(
                kind not in {NUMBER, TEXT, DATE} for _, kind in fields
            ):
                raise ValueError(f"{name}: expected a value/presence pair per typed field")
            descriptors.extend(header for header, _ in fields)
        if any(not 0 <= index < len(semantic) for index in descriptors):
            raise ValueError("Typed descriptor IDs must index the semantic bank")
        self.rows = _RowEncoder(semantic.shape[1])
        self.lift = nn.Linear(ROW_WIDTH, GRAPH_WIDTH)
        self.rel_text = nn.Linear(semantic.shape[1], ROW_WIDTH, bias=False)
        self.layers = nn.ModuleList(_RelationLayer() for _ in range(spec.depth))
        self.output = nn.Linear(GRAPH_WIDTH, spec.hidden_size)
        self.register_buffer("semantic", semantic.detach(), persistent=False)
        self.register_buffer("empty_id", torch.tensor(schema.empty), persistent=False)
        self.register_buffer(
            "role_ids",
            torch.tensor([schema.roles[r] for r in spec.relations], dtype=torch.long),
            persistent=False,
        )
        for i, (name, _) in enumerate(spec.node_widths):
            self.register_buffer(
                f"headers_{i}",
                torch.tensor([header for header, _ in schema.fields[name]], dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                f"kinds_{i}",
                torch.tensor([kind for _, kind in schema.fields[name]], dtype=torch.long),
                persistent=False,
            )

    def forward(self, graph: GraphBatch) -> Tensor:
        return self.encode(graph)[0]

    def encode(
        self, graph: GraphBatch, *, reconstruct: bool = False
    ) -> tuple[Tensor, Tensor | None]:
        graph.assert_validated()
        if (
            graph.root_type != self.spec.root_type
            or set(graph.node_features) != set(dict(self.spec.node_widths))
            or set(graph.edge_index) != set(self.spec.relations)
            or any(graph.node_features[name].shape[1] != w for name, w in self.spec.node_widths)
        ):
            raise ValueError("Graph batch differs from the typed graph specification")
        semantic = self.semantic
        row_states, losses = [], []
        starts: dict[str, int] = {}
        offset = 0
        for i, (name, _) in enumerate(self.spec.node_widths):
            matrix = graph.node_features[name]
            starts[name] = offset
            offset += len(matrix)
            if not len(matrix):
                continue
            headers: Tensor = getattr(self, f"headers_{i}")
            if not headers.numel():
                row_states.append(self.rows.header(semantic[self.empty_id]).expand(len(matrix), -1))
                continue
            kinds: Tensor = getattr(self, f"kinds_{i}")
            raw, present = matrix[:, 0::2], matrix[:, 1::2].bool()
            keys = self.rows.header(semantic[headers])
            values, (numeric, text, date) = self.rows.cells(raw, present, kinds, semantic)
            row_states.append(self.rows(keys, values))
            if reconstruct:
                ids = torch.randperm(len(matrix), device=matrix.device)[:96]
                losses.append(
                    self.rows.reconstruction(
                        keys,
                        values[ids],
                        present[ids],
                        kinds,
                        (numeric[ids], semantic[text[ids]], date[ids]),
                    )
                )
        states = self.lift(torch.cat(row_states))
        edges = self.spec.relations
        if edges:
            send = torch.cat([graph.edge_index[e][0] + starts[e[0]] for e in edges])
            encoded = torch.cat(
                [
                    (graph.edge_index[e][1] + starts[e[2]]) * len(edges) + i
                    for i, e in enumerate(edges)
                ]
            )
            keys, bucket, count = torch.unique(encoded, return_inverse=True, return_counts=True)
            receive, role = keys // len(edges), keys % len(edges)
        else:
            send = bucket = count = receive = role = graph.root_index.new_empty(0)
        descriptions = self.rel_text(semantic[self.role_ids])
        for layer in self.layers:
            states = layer(states, descriptions, send, bucket, receive, role, count)
        root = self.output(states[graph.root_index + starts[graph.root_type]])
        return root, torch.stack(losses).mean() if losses else None

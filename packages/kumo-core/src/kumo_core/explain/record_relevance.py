# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit signed relevance rules on captured CPU operator values.

Native capture and complete-profile admission belong to the caller.
"""

from dataclasses import dataclass, replace
import math
import numpy as np

import torch
from torch import Tensor
from kumo_core.explain.ordered_affine import ordered_sum

EPSILON = 1e-6


def _finite(name: str, value: Tensor) -> Tensor:
    if (
        isinstance(value, Tensor)
        and value.layout == torch.strided
        and value.device.type == "cpu"
        and value.dtype in (torch.float32, torch.float64)
        and not value.is_neg()
    ):
        finite = (
            math.isfinite(value.item())
            if value.numel() == 1
            else bool(np.isfinite(value.detach().numpy()).all())
        )
    else:
        finite = bool(torch.isfinite(value).all())
    if not finite:
        raise ValueError(f"nonfinite {name}")
    return value


def _captured(name: str, value: Tensor) -> Tensor:
    if (
        not isinstance(value, Tensor)
        or value.layout != torch.strided
        or value.device.type != "cpu"
        or value.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError(f"{name} requires a dense CPU float32/float64 tensor")
    return _finite(name, value.detach().to(dtype=torch.float64))


@dataclass(frozen=True)
class AffineAllocation:
    """R-AFFINE allocations; B/E and defects retain output-coordinate order."""

    operator_id: str
    inputs: Tensor
    bias: Tensor
    stabilizer: Tensor
    denominator: Tensor
    reverse_coefficient: Tensor
    reconstruction_defect: Tensor
    propagated_defect: Tensor
    rule_id: str = "R-AFFINE"


@torch.no_grad()
def affine(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    output: Tensor,
    relevance: Tensor,
    *,
    operator_id: str,
) -> AffineAllocation:
    """Propagate one vector affine using its captured native output.

    Weight has shape [outputs, inputs]. Accumulate in coordinate order using
    float64, with signed epsilon and sign_plus(-0.0)=+1. An empty input vector
    represents a captured bias-only branch. Defects are diagnostics, not sinks.
    """
    if not isinstance(operator_id, str) or not operator_id.strip():
        raise ValueError("operator_id must identify the captured operator")
    x = _captured("input", x)
    weight = _captured("weight", weight)
    bias = _captured("bias", bias)
    output = _captured("output", output)
    relevance = _captured("relevance", relevance)
    if (
        x.ndim != 1
        or output.ndim != 1
        or output.numel() == 0
        or weight.shape != (output.numel(), x.numel())
        or bias.shape != output.shape
        or relevance.shape != output.shape
    ):
        raise ValueError("affine shapes must be [in], [out,in], and [out]")

    epsilon = torch.full_like(output, EPSILON)
    epsilon = torch.where(output < 0, -epsilon, epsilon)
    denominator = _finite("denominator", output + epsilon)
    if bool((denominator == 0).any()):
        raise ValueError("zero denominator")
    quotient = _finite("relevance quotient", relevance / denominator)
    coefficient = ordered_sum(weight, quotient)
    inputs = _finite("input relevance", x * coefficient)
    allocated_bias = _finite("bias relevance", bias * quotient)
    stabilizer = _finite("stabilizer relevance", epsilon * quotient)

    reconstructed = ordered_sum(weight, x, transpose=True)
    reconstructed = _finite("reconstruction", reconstructed + bias)
    defect = _finite("reconstruction defect", output - reconstructed)
    propagated_defect = _finite("propagated defect", defect * quotient)
    return AffineAllocation(
        operator_id,
        inputs,
        allocated_bias,
        stabilizer,
        denominator,
        coefficient,
        defect,
        propagated_defect,
    )


@torch.no_grad()
def scalar_identity(x: Tensor, output: Tensor, relevance: Tensor) -> Tensor:
    """Pass relevance through a captured scalar elementwise operation."""
    x = _captured("input", x)
    output = _captured("output", output)
    relevance = _captured("relevance", relevance)
    if x.shape != output.shape or x.shape != relevance.shape:
        raise ValueError("scalar identity requires matching coordinate shapes")
    return relevance.clone()


@torch.no_grad()
def layer_norm(
    x: Tensor,
    gamma: Tensor,
    beta: Tensor,
    scale: Tensor,
    output: Tensor,
    relevance: Tensor,
    *,
    operator_id: str,
    mode: str,
) -> AffineAllocation:
    """Reverse one node's whole observed-affine LayerNorm block.

    Scale is the captured positive standard deviation, shape [1]. The caller
    binds its same-pass provenance, native epsilon and population/feature axis.
    Its input dependence is held fixed; centering and beta remain in this block.
    """
    x = _captured("input", x)
    gamma = _captured("gamma", gamma)
    beta = _captured("beta", beta)
    scale = _captured("normalization scale", scale)
    if (
        mode != "node"
        or x.ndim != 1
        or x.numel() == 0
        or gamma.shape != x.shape
        or beta.shape != x.shape
        or scale.shape != (1,)
        or not bool((scale > 0).all())
    ):
        raise ValueError("LayerNorm requires one node vector and positive [1] scale")
    gain = _finite("normalization gain", gamma / scale)
    centering = torch.eye(x.numel(), dtype=torch.float64) - 1.0 / x.numel()
    weight = _finite("normalization weight", gain[:, None] * centering)
    block = affine(x, weight, beta, output, relevance, operator_id=operator_id)
    return replace(block, rule_id="R-LN")


@torch.no_grad()
def batch_norm(
    x: Tensor,
    gamma: Tensor,
    beta: Tensor,
    running_mean: Tensor,
    running_var: Tensor,
    native_epsilon: float,
    output: Tensor,
    relevance: Tensor,
    *,
    operator_id: str,
    training: bool,
    track_running_stats: bool,
) -> AffineAllocation:
    """Reverse fixed-stat evaluation BatchNorm as one diagonal affine.

    The entire offset beta-gain*running_mean is absorbed in B. Affine-disabled
    modules supply gamma=1 and beta=0. Buffer provenance belongs to the caller.
    """
    x = _captured("input", x)
    gamma = _captured("gamma", gamma)
    beta = _captured("beta", beta)
    mean = _captured("running mean", running_mean)
    variance = _captured("running variance", running_var)
    if training is not False or track_running_stats is not True:
        raise ValueError("BatchNorm requires fixed tracked statistics in eval mode")
    if (
        x.ndim != 1
        or x.numel() == 0
        or any(v.shape != x.shape for v in (gamma, beta, mean, variance))
    ):
        raise ValueError("BatchNorm requires matching channel vectors")
    if not isinstance(native_epsilon, (int, float)) or isinstance(native_epsilon, bool):
        raise ValueError("native epsilon must be a finite scalar")
    variance = _finite("native variance plus epsilon", variance + native_epsilon)
    if not bool((variance > 0).all()):
        raise ValueError("BatchNorm requires positive variance plus epsilon")
    gain = _finite("normalization gain", gamma / variance.sqrt())
    offset = _finite("normalization offset", beta - gain * mean)
    block = affine(
        x, torch.diag(gain), offset, output, relevance, operator_id=operator_id
    )
    return replace(block, rule_id="R-BN")


@dataclass(frozen=True)
class StdCapture:
    """Native raw moments and the rounded clamp/sqrt/mask for one channel."""

    p: Tensor
    m: Tensor
    q: Tensor
    s: Tensor
    v: Tensor
    sqrt: Tensor
    mask: Tensor
    semi_grad: bool = False


@dataclass(frozen=True)
class ReducerAllocation:
    """Occurrence messages and separate affine ledgers in reverse block order."""

    operator_id: str
    rule_id: str
    inputs: Tensor
    blocks: tuple[AffineAllocation, ...]


@torch.no_grad()
def reducer(
    kind: str,
    x: Tensor,
    output: Tensor,
    relevance: Tensor,
    *,
    operator_id: str,
    moments: StdCapture | None = None,
) -> ReducerAllocation:
    """Reverse one nonempty occurrence group/channel under a fixed rule.

    Outputs and relevance have shape [1]. Empty groups belong to the caller's
    constant path. Std means must be captured from the executed native path;
    square/subtraction/mask checks verify their native arithmetic before promotion.
    """
    if not isinstance(operator_id, str) or not operator_id.strip():
        raise ValueError("operator_id must identify the captured operator")
    native_x, native_output = x, output
    x = _captured("input", x)
    output = _captured("output", output)
    relevance = _captured("relevance", relevance)
    if x.ndim != 1 or x.numel() == 0 or output.shape != (1,) or relevance.shape != (1,):
        raise ValueError("reducer requires nonempty [occurrences] and [1] outputs")
    if kind not in ("sum", "mean", "min", "max", "max_ties", "std"):
        raise ValueError("unsupported reducer policy")
    if kind != "std" and moments is not None:
        raise ValueError("moments apply only to std")

    if kind in ("sum", "mean"):
        weight = torch.full(
            (1, x.numel()),
            1.0 if kind == "sum" else 1.0 / x.numel(),
            dtype=torch.float64,
        )
        block = affine(
            x,
            weight,
            torch.zeros_like(output),
            output,
            relevance,
            operator_id=operator_id,
        )
        block = replace(block, rule_id="R-SUM")
        return ReducerAllocation(operator_id, "R-SUM", block.inputs, (block,))

    if kind in ("min", "max", "max_ties"):
        extremum = x.min() if kind == "min" else x.max()
        if output[0] != extremum:
            raise ValueError("captured extremum does not match occurrences")
        winners = x == extremum
        count = int(winners.sum())
        if kind == "max_ties":
            if bool((x < 0).any()):
                raise ValueError(
                    "nonnegative max policy requires nonnegative occurrences"
                )
        elif count != 1:
            # Assign exact signed ties to the first captured input occurrence.
            first = int(torch.nonzero(winners, as_tuple=False)[0, 0])
            winners.zero_()
            winners[first] = True
            count = 1
        inputs = torch.zeros_like(x)
        inputs[winners] = relevance[0] / count
        return ReducerAllocation(
            operator_id,
            "R-TIE" if kind == "max_ties" else "R-EXT",
            _finite("input relevance", inputs),
            (),
        )

    if not isinstance(moments, StdCapture) or moments.semi_grad is not False:
        raise ValueError("std requires captured moments with semi_grad=False")
    for name in ("p", "m", "q", "s", "v", "sqrt"):
        value = getattr(moments, name)
        _captured(name, value)
        if value.dtype != native_x.dtype or value.shape != (
            native_x.shape if name == "p" else (1,)
        ):
            raise ValueError("std moments must retain native dtype and shapes")
    if native_output.dtype != native_x.dtype:
        raise ValueError("std output must retain native dtype")
    mask = moments.mask
    if (
        not isinstance(mask, Tensor)
        or mask.device.type != "cpu"
        or mask.dtype != torch.bool
        or mask.shape != (1,)
    ):
        raise ValueError("std requires the captured boolean mask")
    # These checks replay only elementwise native operations, never the means.
    import math

    if not (
        torch.equal(moments.p, native_x * native_x)
        and torch.equal(moments.s, moments.m * moments.m)
        and torch.equal(moments.v, moments.q - moments.s)
        and torch.equal(moments.sqrt, moments.v.clamp(min=1e-5).sqrt())
        and torch.equal(mask, moments.sqrt <= math.sqrt(1e-5))
        and torch.equal(native_output, moments.sqrt.masked_fill(mask, 0.0))
    ):
        raise ValueError("std capture fails native elementwise parity")

    incoming = scalar_identity(moments.v, native_output, relevance)
    subtraction = affine(
        torch.cat((moments.q, moments.s)),
        torch.tensor([[1.0, -1.0]], dtype=torch.float64),
        torch.zeros_like(output),
        moments.v,
        incoming,
        operator_id=f"{operator_id}/variance",
    )
    q_branch = reducer(
        "mean",
        moments.p,
        moments.q,
        subtraction.inputs[:1],
        operator_id=f"{operator_id}/q",
    )
    m_branch = reducer(
        "mean",
        native_x,
        moments.m,
        scalar_identity(moments.m, moments.s, subtraction.inputs[1:]),
        operator_id=f"{operator_id}/m",
    )
    inputs = scalar_identity(native_x, moments.p, q_branch.inputs) + m_branch.inputs
    return ReducerAllocation(
        operator_id,
        "R-STD",
        _finite("shared std input relevance", inputs),
        (subtraction, *q_branch.blocks, *m_branch.blocks),
    )


@dataclass(frozen=True)
class Terminal:
    """One captured terminal coordinate and its verified ownership receipt."""

    kind: str
    occurrence_id: str
    feature_index: int
    provenance: str
    owner: tuple[str, str, str, str] | None = None
    producer_id: str | None = None
    is_seed: bool = False


@dataclass(frozen=True)
class ReducerCapture:
    """One explicit occurrence-reducer policy and its native intermediates."""

    kind: str
    moments: StdCapture | None = None


@dataclass(frozen=True)
class LayerNormCapture:
    """Observed node-normalization parameters and same-pass scale."""

    gamma: Tensor
    beta: Tensor
    scale: Tensor
    mode: str


@dataclass(frozen=True)
class BatchNormCapture:
    """Observed fixed-stat normalization parameters, buffers and mode."""

    gamma: Tensor
    beta: Tensor
    running_mean: Tensor
    running_var: Tensor
    native_epsilon: float
    training: bool
    track_running_stats: bool


@dataclass(frozen=True)
class CapturedNode:
    """One declared vector block in forward capture order.

    Each input is a (producer ID, output coordinate) pair. Repeated pairs are
    distinct uses. Terminal metadata partitions every coordinate of the cut.
    """

    node_id: str
    kind: str
    output: Tensor
    inputs: tuple[tuple[str, int], ...] = ()
    terminals: tuple[Terminal, ...] = ()
    weight: Tensor | None = None
    bias: Tensor | None = None
    rule: ReducerCapture | LayerNormCapture | BatchNormCapture | None = None


@dataclass(frozen=True)
class GraphAllocation:
    """Disjoint terminal allocations and B/E, with internal messages diagnostic."""

    score: Tensor
    messages: dict[str, Tensor]
    blocks: tuple[AffineAllocation, ...]
    terminals: tuple[tuple[str, int, Terminal, Tensor], ...]
    owners: dict[tuple[str, str, str, str], Tensor]
    owner_absolute: dict[tuple[str, str, str, str], Tensor]
    seed_owner: tuple[str, str, str, str] | None
    signed_totals: dict[str, Tensor]
    absolute_totals: dict[str, Tensor]
    closure_discrepancy: Tensor


def _validate_terminal(terminal: Terminal) -> None:
    if not isinstance(terminal, Terminal):
        raise ValueError("terminal requires coordinate ownership metadata")
    if (
        terminal.kind not in ("record", "context", "constant")
        or not all(
            isinstance(v, str) and v.strip()
            for v in (terminal.occurrence_id, terminal.provenance)
        )
        or type(terminal.feature_index) is not int
        or terminal.feature_index < 0
        or type(terminal.is_seed) is not bool
    ):
        raise ValueError("invalid terminal identity or provenance")
    if terminal.kind == "record":
        if (
            not isinstance(terminal.owner, tuple)
            or len(terminal.owner) != 4
            or not all(isinstance(v, str) and v.strip() for v in terminal.owner)
            or terminal.owner[2] not in ("primary_key", "snapshot_row")
            or terminal.producer_id is not None
        ):
            raise ValueError("record requires a verified physical owner key")
    elif (
        terminal.owner is not None
        or terminal.is_seed
        or not isinstance(terminal.producer_id, str)
        or not terminal.producer_id.strip()
    ):
        raise ValueError("nonrecord terminal requires a disjoint producer identity")


@torch.no_grad()
def propagate_graph(
    nodes: tuple[CapturedNode, ...], *, endpoint: tuple[str, int]
) -> GraphAllocation:
    """Reverse a captured operator DAG and pool only its cut.

    Nodes execute in reverse capture order. Messages at each producer add in
    forward consumer order, then input-edge order. Every node is validated,
    including zero-message branches. This does not certify native capture or
    membership in a complete Engine profile.
    """
    values, native_values, seen_terminals, owner_seeds = {}, {}, set(), {}
    rule_types = {
        "reducer": ReducerCapture,
        "layer_norm": LayerNormCapture,
        "batch_norm": BatchNormCapture,
    }
    for node in nodes:
        if (
            not isinstance(node, CapturedNode)
            or not isinstance(node.node_id, str)
            or not node.node_id.strip()
            or node.node_id in values
            or node.kind not in ("terminal", "affine", "identity", "wire", *rule_types)
        ):
            raise ValueError("invalid, duplicate or unsupported captured node")
        output = _captured("node output", node.output).clone()
        if output.ndim != 1 or not output.numel():
            raise ValueError("node output must be a nonempty vector")
        for producer, index in node.inputs:
            if (
                producer not in values
                or type(index) is not int
                or not 0 <= index < values[producer].numel()
            ):
                raise ValueError("missing, unordered or invalid input route")
        if node.kind == "terminal":
            if node.inputs or len(node.terminals) != output.numel():
                raise ValueError("terminal cut must cover every coordinate once")
            for terminal in node.terminals:
                _validate_terminal(terminal)
                key = (terminal.kind, terminal.occurrence_id, terminal.feature_index)
                if key in seen_terminals:
                    raise ValueError("duplicate terminal occurrence coordinate")
                seen_terminals.add(key)
                if terminal.owner is not None:
                    if (
                        owner_seeds.setdefault(terminal.owner, terminal.is_seed)
                        != terminal.is_seed
                    ):
                        raise ValueError(
                            "inconsistent seed identity for physical owner"
                        )
        elif node.terminals:
            raise ValueError("internal nodes cannot also own terminal coordinates")
        if node.kind == "affine":
            if node.weight is None or node.bias is None:
                raise ValueError("affine requires captured weight and bias")
        elif node.weight is not None or node.bias is not None:
            raise ValueError("only affine nodes may contain affine parameters")
        if node.kind in rule_types:
            if not isinstance(node.rule, rule_types[node.kind]):
                raise ValueError("operator requires matching captured rule parameters")
        elif node.rule is not None:
            raise ValueError("unexpected captured rule parameters")
        values[node.node_id] = output
        native_values[node.node_id] = node.output.detach().clone()

    selected, coordinate = endpoint
    if (
        selected not in values
        or type(coordinate) is not int
        or not 0 <= coordinate < values[selected].numel()
    ):
        raise ValueError("invalid selected output coordinate")
    seeds = [owner for owner, is_seed in owner_seeds.items() if is_seed]
    if len(seeds) > 1:
        raise ValueError("selected prediction has multiple seed physical owners")
    score = values[selected][coordinate].clone()
    pending = {key: [] for key in values}
    pending[selected].append((len(nodes), 0, coordinate, score.item()))
    messages, blocks = {}, []
    for order in range(len(nodes) - 1, -1, -1):
        node = nodes[order]
        incoming_values = [0.0] * values[node.node_id].numel()
        for _, _, index, value in sorted(
            pending[node.node_id], key=lambda item: item[:2]
        ):
            total = incoming_values[index] + value
            if not math.isfinite(total):
                raise ValueError("nonfinite accumulated message")
            incoming_values[index] = total
        incoming = torch.tensor(incoming_values, dtype=torch.float64)
        messages[node.node_id] = incoming
        if node.kind == "terminal":
            continue
        inputs = (
            torch.stack([native_values[p][i] for p, i in node.inputs])
            if node.inputs
            else torch.empty(0, dtype=node.output.dtype)
        )
        output = native_values[node.node_id]
        if node.kind == "affine":
            block = affine(
                inputs,
                node.weight,
                node.bias,
                output,
                incoming,
                operator_id=node.node_id,
            )
            blocks.append(block)
            outgoing = block.inputs
        elif node.kind == "reducer":
            if any(native_values[p].dtype != output.dtype for p, _ in node.inputs):
                raise ValueError(
                    "reducer inputs and output must retain one native dtype"
                )
            allocation = reducer(
                node.rule.kind,
                inputs,
                output,
                incoming,
                operator_id=node.node_id,
                moments=node.rule.moments,
            )
            if any(
                block.operator_id in values and block.operator_id != node.node_id
                for block in allocation.blocks
            ):
                raise ValueError(
                    "internal reducer ledger identity collides with graph node"
                )
            blocks.extend(allocation.blocks)
            outgoing = allocation.inputs
        elif node.kind == "layer_norm":
            block = layer_norm(
                inputs,
                node.rule.gamma,
                node.rule.beta,
                node.rule.scale,
                output,
                incoming,
                operator_id=node.node_id,
                mode=node.rule.mode,
            )
            blocks.append(block)
            outgoing = block.inputs
        elif node.kind == "batch_norm":
            block = batch_norm(
                inputs,
                node.rule.gamma,
                node.rule.beta,
                node.rule.running_mean,
                node.rule.running_var,
                node.rule.native_epsilon,
                output,
                incoming,
                operator_id=node.node_id,
                training=node.rule.training,
                track_running_stats=node.rule.track_running_stats,
            )
            blocks.append(block)
            outgoing = block.inputs
        else:
            if node.kind == "wire" and not torch.equal(inputs, output):
                raise ValueError("wire route does not reproduce captured output")
            outgoing = scalar_identity(inputs, output, incoming)
        for edge, ((producer, index), value) in enumerate(
            zip(node.inputs, outgoing.tolist())
        ):
            pending[producer].append((order, edge, index, value))

    terminals, owners, owner_absolute = [], {}, {}
    categories = ("record", "context", "constant", "B", "E")
    totals = {key: 0.0 for key in categories}
    absolute = {key: 0.0 for key in categories}

    def add(category: str, value: float) -> None:
        total = totals[category] + value
        if not math.isfinite(total):
            raise ValueError("nonfinite category total")
        totals[category] = total
        mass = absolute[category] + abs(value)
        if not math.isfinite(mass):
            raise ValueError("nonfinite category absolute mass")
        absolute[category] = mass

    for node in nodes:
        for index, terminal in enumerate(node.terminals):
            value = messages[node.node_id][index].clone()
            terminals.append((node.node_id, index, terminal, value))
            scalar = value.item()
            add(terminal.kind, scalar)
            if terminal.owner is not None:
                owner = terminal.owner
                total = owners.get(owner, 0.0) + scalar
                if not math.isfinite(total):
                    raise ValueError("nonfinite owner total")
                owners[owner] = total
                mass = owner_absolute.get(owner, 0.0) + abs(scalar)
                if not math.isfinite(mass):
                    raise ValueError("nonfinite owner absolute mass")
                owner_absolute[owner] = mass
    for block in blocks:
        for category, entries in (("B", block.bias), ("E", block.stabilizer)):
            for value in entries.tolist():
                add(category, value)
    totals = {k: torch.tensor(v, dtype=torch.float64) for k, v in totals.items()}
    absolute = {k: torch.tensor(v, dtype=torch.float64) for k, v in absolute.items()}
    owners = {k: torch.tensor(v, dtype=torch.float64) for k, v in owners.items()}
    owner_absolute = {
        k: torch.tensor(v, dtype=torch.float64) for k, v in owner_absolute.items()
    }
    accounted = torch.tensor(0.0, dtype=torch.float64)
    for value in totals.values():
        accounted = _finite("accounted relevance", accounted + value)
    return GraphAllocation(
        score,
        messages,
        tuple(blocks),
        tuple(terminals),
        owners,
        owner_absolute,
        seeds[0] if seeds else None,
        totals,
        absolute,
        _finite("closure discrepancy", score - accounted),
    )

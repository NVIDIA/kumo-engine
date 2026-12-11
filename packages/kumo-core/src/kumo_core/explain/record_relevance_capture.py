# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original-pass native capture for explicit signed relevance graph fragments."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
import hashlib

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch_geometric.nn import MLP
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.norm import BatchNorm, LayerNorm

from kumo_core.modeling.heads.node_prediction import NodePredHead
from kumo_core.explain.record_relevance import (
    BatchNormCapture,
    CapturedNode,
    LayerNormCapture,
    Terminal,
    _captured,
)


def _copy(value):
    _captured("native value", value)
    return value.detach().clone()


def _same_tensor(left, right):
    """Compare captured tensor metadata and exact native bytes."""
    return (
        isinstance(left, torch.Tensor)
        and isinstance(right, torch.Tensor)
        and left.dtype == right.dtype
        and left.device == right.device
        and left.shape == right.shape
        and torch.equal(
            left.contiguous().reshape(-1).view(torch.uint8),
            right.contiguous().reshape(-1).view(torch.uint8),
        )
    )


def _validate_record_identity(snapshot_id, table_id, key_kind, keys, provenance):
    if (
        not all(
            isinstance(value, str) and value.strip()
            for value in (snapshot_id, table_id, provenance)
        )
        or key_kind not in ("primary_key", "snapshot_row")
        or not isinstance(keys, tuple)
        or not all(isinstance(key, str) and key.strip() for key in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("requires explicit unique source keys and provenance")


@dataclass(frozen=True)
class EncodedRecordTable:
    """Direct encoded snapshot rows with explicit, canonical physical keys.

    Values are the source records at this boundary. This does not establish
    raw-field ownership through an upstream encoder or multi-record producer.
    """

    snapshot_id: str
    table_id: str
    key_kind: str
    keys: tuple[str, ...]
    values: torch.Tensor
    provenance: str

    def __post_init__(self):
        _validate_record_identity(
            self.snapshot_id, self.table_id, self.key_kind, self.keys, self.provenance
        )
        values = _copy(self.values)
        if values.ndim != 2 or len(self.keys) != len(values):
            raise ValueError("source keys must identify every encoded snapshot row")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class NumericalRecordTable:
    """Static numerical source snapshot indexed by native source-row IDs."""

    snapshot_id: str
    table_id: str
    keys: tuple[str, ...]
    columns: tuple[str, ...]
    values: torch.Tensor
    provenance: str

    def __post_init__(self):
        # Reuse the source table's identity, shape, finiteness and copy checks.
        checked = EncodedRecordTable(
            self.snapshot_id,
            self.table_id,
            "primary_key",
            self.keys,
            self.values,
            self.provenance,
        )
        if (
            not isinstance(self.columns, tuple)
            or not self.columns
            or not all(isinstance(c, str) and c.strip() for c in self.columns)
            or len(set(self.columns)) != len(self.columns)
            or len(self.columns) != checked.values.shape[1]
            or checked.values.device.type != "cpu"
            or checked.values.dtype not in (torch.float32, torch.float64)
            or any(
                str(int(key)) != key or not -(2**63) <= int(key) < 2**63
                for key in self.keys
            )
        ):
            raise ValueError("requires CPU numerical columns and canonical int64 keys")
        object.__setattr__(self, "values", checked.values)


@dataclass(frozen=True)
class CategoricalRecordTable(NumericalRecordTable):
    """Static category-index snapshot, without a raw-label mapping claim."""

    def __post_init__(self):
        _validate_record_identity(
            self.snapshot_id, self.table_id, "primary_key", self.keys, self.provenance
        )
        if (
            not isinstance(self.values, torch.Tensor)
            or self.values.device.type != "cpu"
            or self.values.dtype != torch.int64
            or self.values.ndim != 2
            or len(self.values) != len(self.keys)
            or bool((self.values < -1).any())
            or not isinstance(self.columns, tuple)
            or not self.columns
            or not all(isinstance(c, str) and c.strip() for c in self.columns)
            or len(set(self.columns)) != len(self.columns)
            or len(self.columns) != self.values.shape[1]
            or any(
                str(int(key)) != key or not -(2**63) <= int(key) < 2**63
                for key in self.keys
            )
        ):
            raise ValueError("requires CPU category indices and canonical int64 keys")
        object.__setattr__(self, "values", self.values.detach().clone())


@dataclass(frozen=True)
class StaticTaskSeeds:
    """Verified physical keys indexed by dense rows of a static task stage."""

    snapshot_id: str
    stage_id: str
    table_id: str
    keys: tuple[str, ...]

    def __post_init__(self):
        if (
            not all(
                isinstance(value, str) and value.strip()
                for value in (self.snapshot_id, self.stage_id, self.table_id)
            )
            or not isinstance(self.keys, tuple)
            or not self.keys
            or any(
                not isinstance(key, str)
                or str(int(key)) != key
                or not -(2**63) <= int(key) < 2**63
                for key in self.keys
            )
        ):
            raise ValueError("requires verified static task stage physical keys")


def encode_sampled_records(encoder, source, node, *, task=None):
    """Bind complete static numerical/category-index sources to the encoded row cut.

    Source-row IDs, physical keys and feature bytes must agree before the
    row-local encoder runs. Encoding stays below the relevance boundary.
    Entity input IDs require a verified static task-stage binding.
    Synthetic task rows and time/rank-conditioned encoders require other adapters.
    """
    import numpy as np
    from torch_frame import TensorFrame
    from torch_geometric.data.storage import NodeStorage
    from torch_geometric.nn.module_dict import ModuleDict

    from kumo_core.encoders.fused.numerical import FusedNumericalEncoder
    from kumo_core.encoders.fused.categorical import FusedCategoricalEncoder
    from kumo_core.encoders.tensor_frame_encoder import TensorFrameEncoder
    from kumo_core.modeling import context

    sources = source if type(source) is tuple else (source,)
    if (
        not 1 <= len(sources) <= 2
        or any(
            type(item) not in (NumericalRecordTable, CategoricalRecordTable)
            for item in sources
        )
        or len({type(item) for item in sources}) != len(sources)
        or type(node) is not NodeStorage
    ):
        raise ValueError(
            "requires distinct static typed sources and native node storage"
        )
    # Reuse each source type's copy and validation before any row lookup.
    sources = tuple(
        type(item)(
            item.snapshot_id,
            item.table_id,
            item.keys,
            item.columns,
            item.values,
            item.provenance,
        )
        for item in sources
    )
    source = sources[0]
    identity = (source.snapshot_id, source.table_id, source.keys, source.provenance)
    columns = [column for item in sources for column in item.columns]
    if (
        node._key != source.table_id
        or any(
            (item.snapshot_id, item.table_id, item.keys, item.provenance) != identity
            for item in sources
        )
        or len(set(columns)) != len(columns)
    ):
        raise ValueError(
            "typed sources require identical physical rows and disjoint columns"
        )
    typed = {
        "categorical" if type(item) is CategoricalRecordTable else "numerical": item
        for item in sources
    }
    if (
        type(encoder) is not TensorFrameEncoder
        or encoder.name != source.table_id
        or encoder.enc_mode != "fuse"
        or encoder.exclude_cols
        or encoder.time_col is not None
        or encoder.rel_time_encoder is not None
        or encoder.use_seq_id
        or list(encoder.stype_encoder_dict) != list(typed)
        or context.is_explaining()
    ):
        raise ValueError("requires a complete static native encoder without exclusions")
    expected_dtypes = set()
    for stype, item in typed.items():
        categorical = stype == "categorical"
        fused_type = FusedCategoricalEncoder if categorical else FusedNumericalEncoder
        fused = encoder.stype_encoder_dict[stype]
        if (
            type(fused) is not fused_type
            or fused.enc_mode != "fuse"
            or tuple(fused.col_names) != item.columns
            or fused.exclude_cols
            or bool(fused.exclude_cols_mask.any())
            or (categorical and fused.should_run_hash)
        ):
            raise ValueError(
                "requires matching native columns and unhashed category indices"
            )
        if categorical and (
            type(fused.emb) is not torch.nn.EmbeddingBag
            or fused.emb.mode != "sum"
            or fused.emb.max_norm is not None
            or fused.emb.sparse
            or fused.emb.scale_grad_by_freq
            or fused.emb.include_last_offset
            or fused.emb.padding_idx != fused.zero_vector_index
        ):
            raise ValueError("requires the fixed native sum embedding encoder")
        expected_dtypes.add(
            fused.emb.weight.dtype if categorical else item.values.dtype
        )
    if len(expected_dtypes) != 1:
        raise ValueError("typed source encoders require one common output dtype")
    allowed = (
        TensorFrameEncoder,
        *[
            FusedCategoricalEncoder if stype == "categorical" else FusedNumericalEncoder
            for stype in typed
        ],
        *([torch.nn.EmbeddingBag] if "categorical" in typed else []),
        ModuleDict,
        torch.nn.Linear,
        torch.nn.Identity,
        torch.nn.ReLU,
        torch.nn.LeakyReLU,
        torch.nn.ELU,
        torch.nn.GELU,
    )
    global_hooks = torch.nn.modules.module
    if global_hooks._global_forward_pre_hooks or global_hooks._global_forward_hooks:
        raise ValueError("global hooks need separate encoder qualification")
    for module in encoder.modules():
        if (
            type(module) not in allowed
            or module.training
            or module._forward_pre_hooks
            or module._forward_hooks
            or getattr(module, "_compiled_call_impl", None) is not None
            or any(
                name in module.__dict__
                for name in dir(type(module))
                if callable(getattr(type(module), name, None))
            )
        ):
            raise ValueError("requires unchanged eval encoder methods without hooks")
    if any(name in node for name in ("time", "seed_time", "seq_id", "rank")):
        raise ValueError("task-row or temporal context requires a separate adapter")
    ids, batch, pkeys, frame = (
        node.get("n_id"),
        node.get("batch"),
        node.get("pkey"),
        node.get("tf"),
    )
    for value in (ids, batch):
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.int64
            or value.device.type != "cpu"
            or value.ndim != 1
        ):
            raise ValueError("requires native CPU int64 row IDs and batch membership")
    if (
        len(batch) != len(ids)
        or bool((batch != 0).any())
        or bool(((ids < 0) | (ids >= len(source.keys))).any())
        or node.num_nodes != len(ids)
    ):
        raise ValueError("invalid source-row index or single-sample membership")
    if pkeys is None and len(ids) == 0 and "input_id" not in node:
        keys = []
    elif isinstance(pkeys, torch.Tensor):
        if pkeys.dtype != torch.int64 or pkeys.device.type != "cpu" or pkeys.ndim != 1:
            raise ValueError("requires canonical integer physical keys")
        keys = pkeys.tolist()
    elif isinstance(pkeys, np.ndarray) and pkeys.ndim == 1:
        keys = pkeys.tolist()
    else:
        raise ValueError("requires native physical keys")
    if not all(type(key) is int or isinstance(key, np.integer) for key in keys):
        raise ValueError("requires canonical integer physical keys")
    occurrence_keys = tuple(str(int(key)) for key in keys)
    if occurrence_keys != tuple(source.keys[i] for i in ids.tolist()):
        raise ValueError("native physical keys disagree with source-row lookup")
    if "input_id" in node:
        stage_ids = node.input_id
        if (
            type(task) is not StaticTaskSeeds
            or task.snapshot_id != source.snapshot_id
            or task.table_id != source.table_id
            or not isinstance(stage_ids, torch.Tensor)
            or stage_ids.dtype != torch.int64
            or stage_ids.device.type != "cpu"
            or stage_ids.shape != (1,)
            or node.get("batch_size") != 1
            or not occurrence_keys
            or not 0 <= stage_ids.item() < len(task.keys)
            or task.keys[stage_ids.item()] != occurrence_keys[0]
        ):
            raise ValueError("entity seed disagrees with verified static task stage")
    elif task is not None:
        raise ValueError("static task binding requires native entity input ID")
    if (
        type(frame) is not TensorFrame
        or list(frame.feat_dict) != list(typed)
        or list(frame.col_names_dict) != list(typed)
        or any(
            tuple(frame.col_names_dict[stype]) != item.columns
            for stype, item in typed.items()
        )
    ):
        raise ValueError("requires the complete matching static feature frame")
    raw = {}
    for stype, item in typed.items():
        if not _same_tensor(frame.feat_dict[stype], item.values[ids]):
            raise ValueError("native sampled features disagree with source-row lookup")
        raw[stype] = frame.feat_dict[stype].detach().clone()
    state = {key: value.detach().clone() for key, value in encoder.state_dict().items()}
    if any(value.device.type != "cpu" for value in state.values()):
        raise ValueError("static source capture requires a CPU encoder")
    ids_before, batch_before = ids.clone(), batch.clone()
    with torch.no_grad():
        encoded = _copy(encoder(frame, batch))
    current = encoder.state_dict()
    if current.keys() != state.keys() or any(
        value.dtype != current[key].dtype
        or value.shape != current[key].shape
        or value.device != current[key].device
        or not torch.equal(
            value.contiguous().reshape(-1).view(torch.uint8),
            current[key].contiguous().reshape(-1).view(torch.uint8),
        )
        for key, value in state.items()
    ):
        raise ValueError("native encoder state changed")
    if (
        not torch.equal(ids, ids_before)
        or not torch.equal(batch, batch_before)
        or list(frame.feat_dict) != list(typed)
        or list(frame.col_names_dict) != list(typed)
        or any(
            not _same_tensor(value, frame.feat_dict[stype])
            or tuple(frame.col_names_dict[stype]) != typed[stype].columns
            for stype, value in raw.items()
        )
        or encoded.ndim != 2
        or len(encoded) != len(ids)
        or encoded.dtype not in expected_dtypes
        or encoded.device.type != "cpu"
    ):
        raise ValueError("native encoder changed the sample or encoded row layout")
    selected = {}
    for row, key in enumerate(occurrence_keys):
        original = selected.setdefault(key, row)
        if not torch.equal(
            encoded[row].contiguous().view(torch.uint8),
            encoded[original].contiguous().view(torch.uint8),
        ):
            raise ValueError("one static physical owner produced conflicting encodings")
    digest = hashlib.sha256()
    for key, value in state.items():
        digest.update(str((key, value.dtype, tuple(value.shape))).encode())
        digest.update(
            value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        )
    provenance = f"{source.provenance}; native static {'+'.join(typed)} encoder state:{digest.hexdigest()}"
    records = EncodedRecordTable(
        source.snapshot_id,
        source.table_id,
        "primary_key",
        tuple(selected),
        encoded[list(selected.values())],
        provenance,
    )
    return records, occurrence_keys, encoded


class _LayerNormValues(TorchDispatchMode):
    """Retain native LayerNorm outputs without reconstructing its moments."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self.enabled = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        if self.enabled and func == torch.ops.aten.native_layer_norm.default:
            self.calls.append(
                (_copy(args[0]), tuple(args[1]), tuple(_copy(v) for v in output))
            )
        return output


class BinaryHeadCapture:
    """Capture one eager CPU NodePredHead call and expose a graph fragment.

    Input routes belong to an upstream graph; hidden head rows are not physical
    record terminals. Whole-model profile admission remains the caller's task.
    """

    def __init__(self, head):
        self.head = head
        self.event_prefix = "head"
        self.output_width = 1
        self.handles = []
        self.events = []
        self.input = self.output = self.failure = None
        self._used = False
        self._closed = False
        self._native = _LayerNormValues()

    def __enter__(self):
        head = self.head
        if self._used:
            raise ValueError("head capture is single-use")
        self._used = True
        if (
            type(head) is not NodePredHead
            or head.pred_time_encoder is not None
            or head.prediction_time_encodings
            or head.param_keys
            or head.out_channels != 1
            or type(head.mlp) is not MLP
            or head.mlp.act_first
            or not head.mlp.plain_last
        ):
            raise ValueError("requires ordinary binary raw head with act_first=False")
        mlp = head.mlp
        if len(mlp.lins) != len(mlp.norms) + 1:
            raise ValueError("unsupported head layer inventory")
        supported = (
            NodePredHead,
            MLP,
            torch.nn.ModuleList,
            Linear,
            LayerNorm,
            BatchNorm,
            torch.nn.BatchNorm1d,
            torch.nn.Identity,
            torch.nn.ReLU,
            torch.nn.LeakyReLU,
            torch.nn.ELU,
            torch.nn.GELU,
        )
        for module in head.modules():
            if (
                type(module) not in supported
                or module.training
                or "forward" in vars(module)
                or getattr(module, "semi_grad", False)
                or module._forward_hooks
                or module._forward_pre_hooks
            ):
                raise ValueError(
                    "requires unmodified supported eval modules without hooks"
                )
            if isinstance(module, LayerNorm) and module.mode != "node":
                raise ValueError("only node LayerNorm is supported")
            if isinstance(module, torch.nn.BatchNorm1d) and (
                not module.track_running_stats
                or module.running_mean is None
                or module.running_var is None
            ):
                raise ValueError("requires fixed BatchNorm buffers")
        if any(type(lin) is not Linear for lin in mlp.lins):
            raise ValueError("unsupported head linear")
        if any(
            type(norm) not in (LayerNorm, BatchNorm, torch.nn.Identity)
            for norm in mlp.norms
        ):
            raise ValueError("unsupported head normalization")
        if mlp.act is not None and type(mlp.act) not in (
            torch.nn.ReLU,
            torch.nn.LeakyReLU,
            torch.nn.ELU,
            torch.nn.GELU,
        ):
            raise ValueError("unsupported head activation")
        self._state = {
            key: value.detach().clone() for key, value in head.state_dict().items()
        }
        self._sequence = []
        for lin, norm in zip(mlp.lins, mlp.norms):
            self._sequence.extend((lin, norm))
            if mlp.act is not None:
                self._sequence.append(mlp.act)
        self._sequence.append(mlp.lins[-1])
        return self._install_sequence()

    def _install_sequence(self, *, boundary=True):
        self._pending = None
        head = self.head
        try:
            if boundary:
                self.handles.append(
                    head.register_forward_pre_hook(
                        self._guard(self._start), with_kwargs=True
                    )
                )
                self.handles.append(
                    head.register_forward_hook(self._guard(self._finish))
                )
            for module in dict.fromkeys(self._sequence):
                self.handles.append(
                    module.register_forward_pre_hook(self._guard(self._before))
                )
                self.handles.append(
                    module.register_forward_hook(
                        self._guard(self._after), always_call=True
                    )
                )
        except Exception:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            raise
        return self

    def __exit__(self, *args):
        if self._native.enabled:
            self._native.__exit__(*args)
            self._native.enabled = False
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self._closed = True

    def _guard(self, function):
        def capture(*args):
            if self.failure is None:
                try:
                    function(*args)
                except Exception as error:
                    self.failure = str(error)
            return None

        return capture

    def _start(self, module, args, kwargs, *, allow_empty_rows=False):
        if self.input is not None:
            raise ValueError("capture requires exactly one head call")
        self.input = _copy(args[0] if args else kwargs["x"])
        if (
            self.input.ndim != 2
            or self.input.size(1) == 0
            or (self.input.size(0) == 0 and not allow_empty_rows)
        ):
            raise ValueError("head input must be a nonempty row/channel matrix")

    def _before(self, module, args):
        index = len(self.events)
        if (
            self._pending is not None
            or index >= len(self._sequence)
            or module is not self._sequence[index]
        ):
            raise ValueError("head execution order differs from declared blocks")
        value = _copy(args[0])
        prior = self.events[-1]["output"] if self.events else self.input
        if not torch.equal(value, prior):
            raise ValueError("unrecorded head input transformation")
        self._pending = value
        self._native.enabled = type(module) is LayerNorm
        if self._native.enabled:
            self._native.__enter__()

    def _after(self, module, args, output):
        if self._native.enabled:
            self._native.__exit__(None, None, None)
        self._native.enabled = False
        value, self._pending = self._pending, None
        output = _copy(output)
        if output.ndim != 2 or output.size(0) != self.input.size(0):
            raise ValueError("head changed row axes")
        event = {
            "id": f"{self.event_prefix}/event:{len(self.events)}",
            "input": value,
            "output": output,
        }
        if type(module) in (Linear, torch.nn.Linear):
            event.update(
                kind="affine",
                weight=_copy(module.weight),
                bias=(
                    _copy(module.bias)
                    if module.bias is not None
                    else output.new_zeros(output.size(1))
                ),
            )
        elif type(module) is LayerNorm:
            if len(self._native.calls) != 1:
                raise ValueError("missing or ambiguous native LayerNorm intermediates")
            native_input, shape, native = self._native.calls.pop()
            if (
                shape != (value.size(1),)
                or not torch.equal(native_input, value)
                or not torch.equal(native[0], output)
            ):
                raise ValueError("native LayerNorm axes or same-pass values disagree")
            event.update(
                kind="layer_norm",
                mode=module.mode,
                gamma=(
                    _copy(module.weight)
                    if module.weight is not None
                    else value.new_ones(value.size(1))
                ),
                beta=(
                    _copy(module.bias)
                    if module.bias is not None
                    else value.new_zeros(value.size(1))
                ),
                scale=1.0 / native[2].to(torch.float64),
                native_mean=native[1],
                native_inverse_std=native[2],
                native_epsilon=module.eps,
            )
        elif type(module) is BatchNorm:
            inner = module.module
            event.update(
                kind="batch_norm",
                gamma=(
                    _copy(inner.weight)
                    if inner.weight is not None
                    else value.new_ones(value.size(1))
                ),
                beta=(
                    _copy(inner.bias)
                    if inner.bias is not None
                    else value.new_zeros(value.size(1))
                ),
                running_mean=_copy(inner.running_mean),
                running_var=_copy(inner.running_var),
                native_epsilon=inner.eps,
                training=inner.training,
                track_running_stats=inner.track_running_stats,
            )
        else:
            event["kind"] = (
                "wire"
                if type(module) in (torch.nn.Identity, torch.nn.Dropout)
                else "identity"
            )
        self.events.append(event)

    def _finish(self, module, args, output):
        self.output = _copy(output)
        if (
            len(self.events) != len(self._sequence)
            or self._native.calls
            or self._pending is not None
        ):
            raise ValueError("incomplete native head capture")
        if self.output.shape != (
            self.input.size(0),
            self.output_width,
        ) or not torch.equal(self.output, self.events[-1]["output"]):
            raise ValueError("head endpoint differs from final raw affine")
        if any(module.training for module in self.head.modules()):
            raise ValueError("head mode changed during capture")
        state = self.head.state_dict()
        if state.keys() != self._state.keys() or any(
            not torch.equal(state[k], v) for k, v in self._state.items()
        ):
            raise ValueError("head state changed during capture")

    def graph_fragment(self, input_routes):
        """Return row-wise blocks connected to the caller's complete input cut."""
        if not self._closed or self.failure is not None or self.output is None:
            raise ValueError(self.failure or "head capture has not completed")
        if len(input_routes) != self.input.size(0) or any(
            len(row) != self.input.size(1) for row in input_routes
        ):
            raise ValueError("input routes must cover all head rows and channels")
        nodes = []
        routes = input_routes
        for event in self.events:
            next_routes = []
            for row, output in enumerate(event["output"]):
                rule = None
                if event["kind"] == "layer_norm":
                    rule = LayerNormCapture(
                        event["gamma"],
                        event["beta"],
                        event["scale"][row].reshape(1),
                        event["mode"],
                    )
                elif event["kind"] == "batch_norm":
                    rule = BatchNormCapture(
                        *(
                            event[key]
                            for key in (
                                "gamma",
                                "beta",
                                "running_mean",
                                "running_var",
                                "native_epsilon",
                                "training",
                                "track_running_stats",
                            )
                        )
                    )
                node_id = f"{event['id']}/row:{row}"
                nodes.append(
                    CapturedNode(
                        node_id,
                        event["kind"],
                        output.clone(),
                        tuple(routes[row]),
                        weight=event.get("weight"),
                        bias=event.get("bias"),
                        rule=rule,
                    )
                )
                next_routes.append(
                    tuple((node_id, index) for index in range(output.numel()))
                )
            routes = next_routes
        return tuple(nodes)


class _TransformRowCapture(BinaryHeadCapture):
    """Reuse row-wise event capture within a native heterogeneous transform."""

    def __init__(self, module, sequence, prefix, width):
        super().__init__(module)
        self._sequence = sequence
        self.event_prefix = prefix
        self.output_width = width

    def __enter__(self):
        self._state = {
            key: value.detach().clone() for key, value in self.head.state_dict().items()
        }
        return self._install_sequence(boundary=False)


class HeteroTransformCapture:
    """Capture per-table learned pre/root affines or post-processing blocks.

    Input rows remain contextual until connected to a complete upstream graph.
    Only normalization, activation, then eval dropout is admitted for post layers.
    """

    _guard = BinaryHeadCapture._guard

    def __init__(self, transform, *, prefix):
        self.transform, self.prefix = transform, prefix
        self.handles, self.rows = [], {}
        self.input = self.output = self.failure = None
        self._used = self._closed = False

    def __enter__(self):
        from torch_geometric.nn.module_dict import ModuleDict
        from kumo_core.modeling.gnn.hetero import HeteroLinear, HeteroPostLayer

        if self._used:
            raise ValueError("transform capture is single-use")
        self._used = True
        root = self.transform
        if (
            type(root) not in (HeteroLinear, HeteroPostLayer)
            or not isinstance(self.prefix, str)
            or not self.prefix.strip()
        ):
            raise ValueError("requires native heterogeneous transform and prefix")
        supported = (
            HeteroLinear,
            HeteroPostLayer,
            ModuleDict,
            torch.nn.ModuleList,
            torch.nn.Linear,
            LayerNorm,
            BatchNorm,
            torch.nn.BatchNorm1d,
            torch.nn.ReLU,
            torch.nn.LeakyReLU,
            torch.nn.ELU,
            torch.nn.GELU,
            torch.nn.Dropout,
        )
        for module in root.modules():
            if (
                type(module) not in supported
                or module.training
                or "forward" in vars(module)
                or module._forward_hooks
                or module._forward_pre_hooks
            ):
                raise ValueError(
                    "requires unmodified supported eval transform without hooks"
                )
            if type(module) is LayerNorm and module.mode != "node":
                raise ValueError("only node LayerNorm is supported")
            if type(module) is torch.nn.BatchNorm1d and (
                not module.track_running_stats
                or module.running_mean is None
                or module.running_var is None
            ):
                raise ValueError("requires fixed BatchNorm buffers")
        self._sequences = {}
        if type(root) is HeteroLinear:
            for key, module in root.lin_dict.items():
                if type(module) is not torch.nn.Linear:
                    raise ValueError("requires native per-table learned affine")
                self._sequences[key] = (module, [module], module.out_features)
        else:
            activations = (
                torch.nn.ReLU,
                torch.nn.LeakyReLU,
                torch.nn.ELU,
                torch.nn.GELU,
            )
            for key, modules in root.layer_dict.items():
                sequence = list(modules)
                kinds = [type(m) for m in sequence]
                if kinds and kinds[0] in (LayerNorm, BatchNorm):
                    kinds.pop(0)
                if kinds and kinds[0] in activations:
                    kinds.pop(0)
                if kinds != [torch.nn.Dropout]:
                    raise ValueError(
                        "requires normalization, activation, then eval dropout"
                    )
                self._sequences[key] = (modules, sequence, None)
        calls = [m for _, sequence, _ in self._sequences.values() for m in sequence]
        if len(set(calls)) != len(calls):
            raise ValueError("shared transform modules need separate call lineage")
        self._state = {k: v.detach().clone() for k, v in root.state_dict().items()}
        try:
            for key, (module, sequence, width) in self._sequences.items():
                child = _TransformRowCapture(
                    module, sequence, f"{self.prefix}/table:{key}", width
                )
                child.__enter__()
                self.rows[key] = child
            self.handles.append(
                root.register_forward_pre_hook(
                    self._guard(self._start), with_kwargs=True
                )
            )
            self.handles.append(root.register_forward_hook(self._guard(self._finish)))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for child in reversed(list(self.rows.values())):
            child.__exit__(*args)
        self._closed = True

    def _start(self, module, args, kwargs):
        if self.input is not None:
            raise ValueError("capture requires exactly one transform call")
        values = args[0] if args else kwargs["x_dict"]
        if not isinstance(values, dict) or any(k not in self.rows for k in values):
            raise ValueError("transform input keys differ from registered table routes")
        self.input = {key: _copy(value) for key, value in values.items()}
        for key, value in values.items():
            child = self.rows[key]
            child._start(child.head, (value,), {}, allow_empty_rows=True)
            if child.output_width is None:
                child.output_width = value.size(1)

    def _finish(self, module, args, output):
        if not isinstance(output, dict) or list(output) != list(self.input):
            raise ValueError("transform changed table membership or execution order")
        self.output = {key: _copy(value) for key, value in output.items()}
        for key, child in self.rows.items():
            if child.failure:
                raise ValueError(child.failure)
            if key in self.input:
                child._finish(child.head, (), output[key])
            elif child.events:
                raise ValueError("absent table executed a transform")
        if any(m.training for m in module.modules()):
            raise ValueError("transform mode changed during capture")
        state = module.state_dict()
        if state.keys() != self._state.keys() or any(
            not torch.equal(state[k], v) for k, v in self._state.items()
        ):
            raise ValueError("transform state changed during capture")

    def graph_fragment(self, input_routes):
        if not self._closed or self.failure is not None or self.output is None:
            raise ValueError(self.failure or "transform capture has not completed")
        if list(input_routes) != list(self.input):
            raise ValueError("routes must cover captured tables in execution order")
        return tuple(
            node
            for key, routes in input_routes.items()
            for node in self.rows[key].graph_fragment(routes)
        )


class _ReducerValues(TorchDispatchMode):
    """Retain same-pass raw std intermediates inside one aggregation call."""

    def __init__(self):
        super().__init__()
        self.enabled = False
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        observe = self.enabled and func in (
            torch.ops.aten.mul.Tensor,
            torch.ops.aten.sub.Tensor,
            torch.ops.aten.sqrt.default,
            torch.ops.aten.le.Scalar,
        )
        saved = (
            tuple(
                v.detach().clone() if isinstance(v, torch.Tensor) else v for v in args
            )
            if observe
            else ()
        )
        output = func(*args, **(kwargs or {}))
        if observe:
            self.calls.append((func, saved, output.detach().clone()))
        return output

    def moments(self, gathered):
        groups = [
            [call for call in self.calls if call[0] == op]
            for op in (
                torch.ops.aten.mul.Tensor,
                torch.ops.aten.sub.Tensor,
                torch.ops.aten.sqrt.default,
                torch.ops.aten.le.Scalar,
            )
        ]
        if tuple(map(len, groups)) != (2, 1, 1, 1):
            raise ValueError("missing or ambiguous native std intermediates")
        multiply, subtract, root, mask = groups
        if not (
            torch.equal(multiply[0][1][0], gathered)
            and torch.equal(multiply[0][1][1], gathered)
            and torch.equal(multiply[1][1][0], multiply[1][1][1])
            and torch.equal(subtract[0][1][1], multiply[1][2])
            and torch.equal(mask[0][1][0], root[0][2])
        ):
            raise ValueError("std intermediates differ from captured occurrence graph")
        return dict(
            p=multiply[0][2],
            m=multiply[1][1][0],
            q=subtract[0][1][0],
            s=multiply[1][2],
            v=subtract[0][2],
            sqrt=root[0][2],
            mask=mask[0][2],
        )


class FKRelationCapture:
    """Capture one eager CPU index-scatter FK relation and its joint projection.

    Routes refer to upstream carriers. This fragment does not establish their
    ownership or the containing model's complete-profile admission.
    """

    def __init__(self, relation, profile, *, prefix):
        self.relation, self.profile, self.prefix = relation, profile, prefix
        self.handles = []
        self.failure = self.output = None
        self.source = self.pooled = self.moments = None
        self._used = self._closed = False
        self._native = _ReducerValues()
        self._stage = 0

    def __enter__(self):
        from torch_geometric.nn.aggr import (
            MaxAggregation,
            MeanAggregation,
            MinAggregation,
            MultiAggregation,
            StdAggregation,
            SumAggregation,
            VarAggregation,
        )
        from torch_geometric.nn.aggr.fused import FusedAggregation
        from kumo_core.modeling.gnn.hetero import ForeignKeyToPrimaryKeyConv

        if self._used:
            raise ValueError("relation capture is single-use")
        self._used = True
        policies = {
            "P-NODE-SMM-RAW": ("sum", "mean", "max"),
            "P-NODE-SMMMS-RAW": ("sum", "mean", "min", "max", "std"),
            "P-NODE-SMM-RELU-TIES": ("sum", "mean", "max"),
        }
        if (
            self.profile not in policies
            or not isinstance(self.prefix, str)
            or not self.prefix.strip()
        ):
            raise ValueError("requires a core reducer profile and unique prefix")
        self.reducers = policies[self.profile]
        relation = self.relation
        kinds = {
            SumAggregation: "sum",
            MeanAggregation: "mean",
            MinAggregation: "min",
            MaxAggregation: "max",
            StdAggregation: "std",
        }
        if (
            type(relation) is not ForeignKeyToPrimaryKeyConv
            or type(relation.lin) is not torch.nn.Linear
            or type(relation.aggr) is not MultiAggregation
            or relation.aggr.mode != "cat"
            or tuple(kinds.get(type(v)) for v in relation.aggr.aggrs) != self.reducers
            or type(relation.aggr.fused_aggr) is not FusedAggregation
            or relation.aggr.is_fused_aggr != [True] * len(self.reducers)
            or relation.aggr.fused_out_index != list(range(len(self.reducers)))
            or relation.aggr.fused_aggr.semi_grad
            or any(getattr(v, "semi_grad", False) for v in relation.aggr.aggrs)
            or relation.bias != (relation.lin.bias is not None)
        ):
            raise ValueError(
                "requires unmodified fused mixed reducers and joint projection"
            )
        expected_fused = FusedAggregation(list(relation.aggr.aggrs))
        for name in (
            "aggr_names",
            "aggr_index",
            "need_degree",
            "reduce_ops",
            "lookup_ops",
            "semi_grad",
        ):
            if getattr(relation.aggr.fused_aggr, name) != getattr(expected_fused, name):
                raise ValueError("fused reducer mapping differs from declared order")
        supported = (
            ForeignKeyToPrimaryKeyConv,
            torch.nn.Linear,
            MultiAggregation,
            torch.nn.ModuleList,
            FusedAggregation,
            VarAggregation,
            *kinds,
        )
        for module in relation.modules():
            if (
                type(module) not in supported
                or module.training
                or "forward" in vars(module)
                or getattr(module, "semi_grad", False)
                or module._forward_hooks
                or module._forward_pre_hooks
            ):
                raise ValueError(
                    "requires unmodified supported eval modules without hooks"
                )
        return self._install(aggregation=True)

    def _install(self, *, aggregation):
        relation = self.relation
        self.weight = _copy(relation.lin.weight)
        self.bias = (
            _copy(relation.lin.bias)
            if relation.lin.bias is not None
            else self.weight.new_zeros(self.weight.size(0))
        )
        self._state = {k: v.detach().clone() for k, v in relation.state_dict().items()}
        try:
            self.handles.append(
                relation.register_forward_pre_hook(
                    self._guard(self._start), with_kwargs=True
                )
            )
            self.handles.append(
                relation.register_forward_hook(self._guard(self._finish))
            )
            if aggregation:
                self.handles.append(
                    relation.aggr.register_forward_pre_hook(
                        self._guard(self._aggr_start), with_kwargs=True
                    )
                )
                self.handles.append(
                    relation.aggr.register_forward_hook(
                        self._guard(self._aggr_finish), always_call=True
                    )
                )
            self.handles.append(
                relation.lin.register_forward_pre_hook(self._guard(self._linear_start))
            )
            self.handles.append(
                relation.lin.register_forward_hook(self._guard(self._linear_finish))
            )
        except Exception:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            raise
        return self

    def __exit__(self, *args):
        if self._native.enabled:
            self._native.__exit__(*args)
            self._native.enabled = False
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self._closed = True

    def _guard(self, function):
        def capture(*args):
            if self.failure is None:
                try:
                    function(*args)
                except Exception as error:
                    self.failure = str(error)
            return None

        return capture

    def _start(self, module, args, kwargs):
        if self.source is not None:
            raise ValueError("capture requires exactly one relation call")
        names = ("x_src", "x_dst", "edge_index", "deterministic")
        values = dict(zip(names, args))
        values.update(kwargs)
        if values.get("deterministic", False) is not False:
            raise ValueError(
                "pointer-based deterministic relation path is not qualified"
            )
        source, destination, edges = (values[k] for k in names[:3])
        self.source = _copy(source)
        self.destination = _copy(destination)
        if (
            source.ndim != 2
            or destination.ndim != 2
            or source.size(1) == 0
            or destination.size(1) == 0
            or source.dtype != destination.dtype
            or self.weight.dtype != source.dtype
            or self.weight.shape
            != (module.out_channels, source.size(1) * len(self.reducers))
            or not isinstance(edges, torch.Tensor)
            or edges.device.type != "cpu"
            or edges.dtype != torch.int64
            or edges.ndim != 2
            or edges.size(0) != 2
        ):
            raise ValueError("invalid native relation axes, dtype or edges")
        self.edge_index = edges.detach().clone()
        if edges.numel() and (
            bool((edges < 0).any())
            or int(edges[0].max()) >= source.size(0)
            or int(edges[1].max()) >= destination.size(0)
        ):
            raise ValueError("relation edge outside captured source/destination")
        self._originals = (source, destination, edges)
        self.gathered = self.source[self.edge_index[0]]

    def _aggr_start(self, module, args, kwargs):
        if self._stage != 0 or not self.edge_index.size(1):
            raise ValueError("unexpected aggregation call")
        if (
            len(args) != 1
            or set(kwargs) != {"index", "ptr", "dim_size", "dim"}
            or kwargs["ptr"] is not None
            or kwargs["dim_size"] != self.destination.size(0)
            or kwargs["dim"] != -2
            or not torch.equal(args[0], self.gathered)
            or not torch.equal(kwargs["index"], self.edge_index[1])
        ):
            raise ValueError(
                "aggregation occurrence routes differ from native relation"
            )
        self._stage = 1
        self._native.enabled = "std" in self.reducers
        if self._native.enabled:
            self._native.__enter__()

    def _aggr_finish(self, module, args, output):
        if self._native.enabled:
            self._native.__exit__(None, None, None)
        self._native.enabled = False
        self.pooled = _copy(output)
        if self.pooled.shape != (self.destination.size(0), self.weight.size(1)):
            raise ValueError("unexpected reducer concatenation axes")
        if "std" in self.reducers:
            self.moments = self._native.moments(self.gathered)
        self._stage = 2

    def _linear_start(self, module, args):
        if self._stage != 2 or not torch.equal(args[0], self.pooled):
            raise ValueError("joint projection does not consume captured reducers")
        self._stage = 3

    def _linear_finish(self, module, args, output):
        self._linear_output = _copy(output)
        self._stage = 4

    def _finish(self, module, args, output):
        self.output = _copy(output)
        if self.output.shape != (self.destination.size(0), self.weight.size(0)):
            raise ValueError("unexpected native relation output axes")
        if self.edge_index.size(1):
            if self._stage != 4 or not torch.equal(self.output, self._linear_output):
                raise ValueError("incomplete relation projection capture")
        elif self._stage != 0 or not torch.equal(
            self.output, self.bias.expand_as(self.output)
        ):
            raise ValueError("whole-empty relation differs from bias-only bypass")
        if any(m.training for m in module.modules()):
            raise ValueError("relation mode changed during capture")
        state = module.state_dict()
        if state.keys() != self._state.keys() or any(
            not torch.equal(state[k], v) for k, v in self._state.items()
        ):
            raise ValueError("relation state changed during capture")
        if any(
            not torch.equal(a, b)
            for a, b in zip(
                self._originals, (self.source, self.destination, self.edge_index)
            )
        ):
            raise ValueError("relation input changed during capture")

    def graph_fragment(self, input_routes):
        from kumo_core.explain.record_relevance import (
            ReducerCapture,
            StdCapture,
            Terminal,
        )

        if not self._closed or self.failure is not None or self.output is None:
            raise ValueError(self.failure or "relation capture has not completed")
        width = self.source.size(1)
        if len(input_routes) != self.source.size(0) or any(
            len(row) != width for row in input_routes
        ):
            raise ValueError("input routes must cover all source rows and channels")
        nodes = []
        for row, output in enumerate(self.output):
            prefix = f"{self.prefix}/row:{row}"
            selected = self.edge_index[1] == row
            occurrences = self.edge_index[0, selected].tolist()
            routes = []
            if self.pooled is not None:
                for index, kind in enumerate(self.reducers):
                    for channel in range(width):
                        name = f"{prefix}/{kind}/channel:{channel}"
                        value = (
                            self.pooled[row, index * width + channel].reshape(1).clone()
                        )
                        if not occurrences:
                            if bool((value != 0).any()):
                                raise ValueError(
                                    "core profile requires zero empty reducer output"
                                )
                            nodes.append(
                                CapturedNode(
                                    name,
                                    "terminal",
                                    value,
                                    terminals=(
                                        Terminal(
                                            "constant",
                                            name,
                                            0,
                                            "captured empty destination reducer",
                                            producer_id=name,
                                        ),
                                    ),
                                )
                            )
                        else:
                            moments = None
                            if kind == "std":
                                moments = StdCapture(
                                    **{
                                        key: (
                                            v[selected, channel].clone()
                                            if key == "p"
                                            else v[row, channel].reshape(1).clone()
                                        )
                                        for key, v in self.moments.items()
                                    }
                                )
                            policy = (
                                "max_ties"
                                if kind == "max"
                                and self.profile == "P-NODE-SMM-RELU-TIES"
                                else kind
                            )
                            nodes.append(
                                CapturedNode(
                                    name,
                                    "reducer",
                                    value,
                                    tuple(
                                        input_routes[n][channel] for n in occurrences
                                    ),
                                    rule=ReducerCapture(policy, moments),
                                )
                            )
                        routes.append((name, 0))
                name = f"{prefix}/pooled"
                nodes.append(
                    CapturedNode(name, "wire", self.pooled[row].clone(), tuple(routes))
                )
                routes = [(name, c) for c in range(self.weight.size(1))]
            nodes.append(
                CapturedNode(
                    f"{prefix}/projection",
                    "affine",
                    output.clone(),
                    tuple(routes),
                    weight=(
                        self.weight.clone()
                        if self.pooled is not None
                        else self.weight[:, :0].clone()
                    ),
                    bias=self.bias.clone(),
                )
            )
        return tuple(nodes)


class PKRelationCapture(FKRelationCapture):
    """Capture a unique-parent PK gather and its separate learned projection."""

    def __init__(self, relation, *, prefix):
        super().__init__(relation, None, prefix=prefix)
        self.reducers = ("gather",)

    def __enter__(self):
        from kumo_core.modeling.gnn.hetero import PrimaryKeyToForeignKeyConv

        if self._used:
            raise ValueError("relation capture is single-use")
        self._used = True
        relation = self.relation
        if (
            type(relation) is not PrimaryKeyToForeignKeyConv
            or type(relation.lin) is not torch.nn.Linear
            or relation.bias != (relation.lin.bias is not None)
            or not isinstance(self.prefix, str)
            or not self.prefix.strip()
        ):
            raise ValueError("requires native PK relation and unique prefix")
        for module in relation.modules():
            if (
                type(module) not in (PrimaryKeyToForeignKeyConv, torch.nn.Linear)
                or module.training
                or "forward" in vars(module)
                or module._forward_hooks
                or module._forward_pre_hooks
            ):
                raise ValueError("requires unmodified eval PK relation without hooks")
        return self._install(aggregation=False)

    def _start(self, module, args, kwargs):
        super()._start(module, args, kwargs)
        destinations = self.edge_index[1]
        if destinations.unique().numel() != destinations.numel():
            raise ValueError("PK gather requires at most one edge per destination")

    def _linear_start(self, module, args):
        if self._stage != 0 or not self.edge_index.size(1):
            raise ValueError("unexpected PK projection call")
        self.pooled = _copy(args[0])
        expected = self.source.new_zeros(self.destination.size(0), self.source.size(1))
        expected[self.edge_index[1]] = self.gathered
        if not torch.equal(self.pooled, expected):
            raise ValueError("PK gather differs from captured unique-parent routes")
        self._stage = 3

    def graph_fragment(self, input_routes):
        from kumo_core.explain.record_relevance import Terminal

        if not self._closed or self.failure is not None or self.output is None:
            raise ValueError(self.failure or "relation capture has not completed")
        width = self.source.size(1)
        if len(input_routes) != self.source.size(0) or any(
            len(row) != width for row in input_routes
        ):
            raise ValueError("input routes must cover all source rows and channels")
        nodes = []
        for row, output in enumerate(self.output):
            prefix = f"{self.prefix}/row:{row}"
            routes = ()
            if self.pooled is not None:
                parents = self.edge_index[0, self.edge_index[1] == row].tolist()
                name = f"{prefix}/pooled"
                value = self.pooled[row].clone()
                if parents:
                    nodes.append(
                        CapturedNode(
                            name, "wire", value, tuple(input_routes[parents[0]])
                        )
                    )
                else:
                    nodes.append(
                        CapturedNode(
                            name,
                            "terminal",
                            value,
                            terminals=tuple(
                                Terminal(
                                    "constant",
                                    name,
                                    channel,
                                    "captured empty destination gather",
                                    producer_id=name,
                                )
                                for channel in range(width)
                            ),
                        )
                    )
                routes = tuple((name, channel) for channel in range(width))
            nodes.append(
                CapturedNode(
                    f"{prefix}/projection",
                    "affine",
                    output.clone(),
                    routes,
                    weight=(
                        self.weight.clone()
                        if self.pooled is not None
                        else self.weight[:, :0].clone()
                    ),
                    bias=self.bias.clone(),
                )
            )
        return tuple(nodes)


class _AdditionValues(TorchDispatchMode):
    """Retain native additions outside the GNN's leaf execution boundaries."""

    def __init__(self, capture):
        super().__init__()
        self.capture = capture

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        capture = self.capture
        if capture.active and not capture.busy and capture.failure is None:
            if func == torch.ops.aten.add.Tensor:
                try:
                    if (kwargs or {}).get("alpha", 1) != 1:
                        raise ValueError("non-unit native addition coefficient")
                    capture.pending.append((args[0], args[1], output, _copy(output)))
                except Exception as error:
                    capture.failure = str(error)
        return output


class HeteroAdditionCapture:
    """Capture one eager GNN's relation sums and separate root adds."""

    _guard = BinaryHeadCapture._guard

    def __init__(
        self, model, *, prefix="gnn", _owned_hooks=None, _allow_trimming=False
    ):
        self.model, self.prefix = model, prefix
        self._owned_hooks = _owned_hooks or {}
        self._allow_trimming = _allow_trimming
        self.handles, self.pending, self.layers = [], [], []
        self.failure = None
        self.active = self.busy = self._closed = False
        self._entered = self._called = self._finished = False
        self._layer = 0
        self._relations = []
        self._phase = "relations"

    def __enter__(self):
        from kumo_core.modeling.gnn.hetero import (
            ForeignKeyToPrimaryKeyConv,
            HeteroGNN,
            HeteroIdentity,
            HeteroLinear,
            HeteroPostLayer,
            PrimaryKeyToForeignKeyConv,
        )

        if self._entered:
            raise ValueError("capture contexts cannot be reused")
        self._entered = True
        if type(self.model) is not HeteroGNN or not self.prefix:
            raise ValueError("requires native HeteroGNN and nonempty prefix")
        if any(m.training for m in self.model.modules()):
            raise ValueError("requires eval execution")
        if any(
            (dict(m._forward_pre_hooks), dict(m._forward_hooks))
            != self._owned_hooks.get(m, ({}, {}))
            for m in self.model.modules()
        ):
            raise ValueError("existing hooks need separate capture qualification")
        if any(p.device.type != "cpu" for p in self.model.parameters()):
            raise ValueError("requires eager CPU capture")
        count = self.model.num_mp_layers
        if not (
            len(self.model.hetero_convs)
            == len(self.model.root_skips)
            == len(self.model.post_convs)
            == count
        ):
            raise ValueError("incomplete native message-passing stages")
        if any("forward" in vars(m) for m in self.model.modules()):
            raise ValueError("overridden forward needs separate capture qualification")
        if any(type(m) is not HeteroLinear for m in self.model.lins) or any(
            type(m) is not HeteroPostLayer for m in self.model.post_lins
        ):
            raise ValueError("unsupported native pre-transform stage")
        self._state = {
            k: v.detach().clone() for k, v in self.model.state_dict().items()
        }
        try:
            for module in (*self.model.lins, *self.model.post_lins):
                self._install_boundary(module)
            for layer, relations in enumerate(self.model.hetero_convs):
                for edge, module in relations.items():
                    if type(module) not in (
                        ForeignKeyToPrimaryKeyConv,
                        PrimaryKeyToForeignKeyConv,
                    ):
                        raise ValueError("unsupported native relation module")
                    self._install_boundary(module)
                    self.handles.append(
                        module.register_forward_hook(
                            self._guard(
                                lambda m, args, out, i=layer, e=edge: self._relation(
                                    i, e, out
                                )
                            )
                        )
                    )
                root, post = self.model.root_skips[layer], self.model.post_convs[layer]
                if (
                    type(root) not in (HeteroLinear, HeteroIdentity)
                    or type(post) is not HeteroPostLayer
                ):
                    raise ValueError("unsupported root/post stage")
                self.handles.append(
                    root.register_forward_pre_hook(
                        self._guard(
                            lambda m, args, kwargs, i=layer: self._root_start(i)
                        ),
                        with_kwargs=True,
                    )
                )
                self._install_boundary(root)
                self.handles.append(
                    root.register_forward_hook(
                        self._guard(
                            lambda m, args, out, i=layer: self._root_finish(i, out)
                        )
                    )
                )
                self.handles.append(
                    post.register_forward_pre_hook(
                        self._guard(
                            lambda m, args, kwargs, i=layer: self._post_start(
                                i, args[0] if args else kwargs["x_dict"]
                            )
                        ),
                        with_kwargs=True,
                    )
                )
                self._install_boundary(post)
            self.handles.append(
                self.model.register_forward_pre_hook(
                    self._guard(self._start), with_kwargs=True
                )
            )
            self.handles.append(
                self.model.register_forward_hook(self._guard(self._finish))
            )
            self._mode = _AdditionValues(self)
            self._mode.__enter__()
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def _install_boundary(self, module):
        self.handles.append(
            module.register_forward_pre_hook(self._guard(self._busy_start))
        )
        self.handles.append(
            module.register_forward_hook(self._guard(self._busy_finish))
        )

    def _busy_start(self, module, args):
        if not self.active or self.busy:
            raise ValueError("unexpected nested or external module call")
        self.busy = True

    def _busy_finish(self, module, args, output):
        if not self.busy:
            raise ValueError("unmatched module boundary")
        self.busy = False

    def __exit__(self, *args):
        self.active = False
        if hasattr(self, "_mode"):
            self._mode.__exit__(*args)
            del self._mode
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self._closed = True

    def _start(self, module, args, kwargs):
        if self._called:
            raise ValueError("requires exactly one GNN call")
        self._called = True
        if any(m.training for m in self.model.modules()):
            raise ValueError("requires actual eval execution")
        counts = args[2:] if len(args) > 2 else ()
        if not self._allow_trimming and (
            any(v is not None for v in counts)
            or any(
                kwargs.get(k) is not None
                for k in ("num_sampled_nodes_dict", "num_sampled_edges_dict")
            )
        ):
            raise ValueError("sample trimming not qualified by addition capture")
        self._edges = list(args[1] if len(args) > 1 else kwargs["edge_index_dict"])
        self.active = True

    def _relation(self, layer, edge, output):
        if not self.active or layer != self._layer or self._phase != "relations":
            raise ValueError("relation executed outside its native layer")
        if output.ndim != 2:
            raise ValueError("requires matrix-valued relation output")
        self._relations.append((edge, output, _copy(output)))

    def _consume(self, left, right):
        if not self.pending:
            raise ValueError("missing native addition")
        a, b, output, value = self.pending.pop(0)
        right_matches = (
            (b is right)
            if isinstance(right, torch.Tensor)
            else (not isinstance(b, torch.Tensor) and b == right)
        )
        if a is not left or not right_matches:
            raise ValueError(
                "native addition operands/order differ from captured routes"
            )
        return output, value

    def _root_start(self, layer):
        if not self.active or layer != self._layer or self._phase != "relations":
            raise ValueError("root executed outside its native layer")
        if [e for e, _, _ in self._relations] != self._edges:
            raise ValueError(
                "relation membership/order differs from executed edge keys"
            )
        grouped = {}
        for edge, reference, value in self._relations:
            grouped.setdefault(edge[2], []).append((edge, reference, value))
        self._sums, self._groups = {}, grouped
        for key, members in grouped.items():
            reference, value = members[0][1:]
            if len(members) > 1:
                reference, value = self._consume(reference, 0)
                for _, operand, _ in members[1:]:
                    reference, value = self._consume(reference, operand)
            self._sums[key] = (reference, value)
        if self.pending:
            raise ValueError("unexpected relation-sum additions")
        self._phase = "root"

    def _root_finish(self, layer, output):
        if (
            layer != self._layer
            or self._phase != "root"
            or not isinstance(output, dict)
        ):
            raise ValueError("unexpected root output")
        self._roots = {key: (value, _copy(value)) for key, value in output.items()}
        if not set(self._groups) <= set(self._roots):
            raise ValueError("relation destination lacks root route")
        self._phase = "post"

    def _post_start(self, layer, output):
        if (
            layer != self._layer
            or self._phase != "post"
            or not isinstance(output, dict)
        ):
            raise ValueError("unexpected post-layer input")
        expected_order = [
            *self._groups,
            *(k for k in self._roots if k not in self._groups),
        ]
        if list(output) != expected_order:
            raise ValueError("post-layer table membership/order differs")
        tables = {}
        for key, (root, root_value) in self._roots.items():
            if root.ndim != 2:
                raise ValueError("requires matrix-valued root output")
            members = self._groups.get(key, [])
            if members:
                reference, total = self._sums[key]
                if any(v.shape != root.shape for _, _, v in members):
                    raise ValueError("relation/root shapes differ")
                reference, value = self._consume(reference, root)
            else:
                total, reference, value = None, root, root_value
            if output[key] is not reference:
                raise ValueError("post input does not use captured addition result")
            tables[key] = dict(
                prefix=f"{self.prefix}/layer:{layer}/table:{key}",
                relations=[
                    (f"rel:{i}", value) for i, (_, _, value) in enumerate(members)
                ],
                edges=[edge for edge, _, _ in members],
                relation_sum=total,
                root=root_value,
                output=value,
            )
        if self.pending:
            raise ValueError("unexpected root additions")
        self.layers.append({key: tables[key] for key in output})
        self._relations = []
        self._layer += 1
        self._phase = "relations"

    def _finish(self, module, args, output):
        self.active = False
        if self.busy or self.pending or self._layer != self.model.num_mp_layers:
            raise ValueError("incomplete native addition capture")
        if any(m.training for m in self.model.modules()):
            raise ValueError("module mode changed during capture")
        state = self.model.state_dict()
        if state.keys() != self._state.keys() or any(
            not torch.equal(state[k], v) for k, v in self._state.items()
        ):
            raise ValueError("GNN state changed during capture")
        self._finished = True

    def graph_fragment(self, layer, table, relation_routes, root_routes):
        """Connect captured conceptual sum/add blocks to caller-provided routes."""
        if (
            not self._closed
            or self.failure
            or not self._finished
            or self._layer != self.model.num_mp_layers
        ):
            raise ValueError(self.failure or "addition capture has not completed")
        case = self.layers[layer][table]
        rows, width = case["root"].shape
        if list(relation_routes) != [name for name, _ in case["relations"]]:
            raise ValueError("relation routes must preserve captured membership/order")
        for routes in (root_routes, *relation_routes.values()):
            if len(routes) != rows or any(len(row) != width for row in routes):
                raise ValueError("routes must cover every captured row/channel")
        nodes = []
        for row in range(rows):
            branches = [tuple(routes[row]) for routes in relation_routes.values()]
            if len(branches) > 1:
                name = f"{case['prefix']}/relation-sum/row:{row}"
                nodes.append(
                    CapturedNode(
                        name,
                        "affine",
                        case["relation_sum"][row].clone(),
                        tuple(route for branch in branches for route in branch),
                        weight=torch.eye(width, dtype=torch.float64).repeat(
                            1, len(branches)
                        ),
                        bias=torch.zeros(width, dtype=torch.float64),
                    )
                )
                routes = tuple((name, c) for c in range(width))
            elif branches:
                routes = branches[0]
            if branches:
                name = f"{case['prefix']}/root-add/row:{row}"
                nodes.append(
                    CapturedNode(
                        name,
                        "affine",
                        case["output"][row].clone(),
                        (*routes, *root_routes[row]),
                        weight=torch.eye(width, dtype=torch.float64).repeat(1, 2),
                        bias=torch.zeros(width, dtype=torch.float64),
                    )
                )
                routes = tuple((name, c) for c in range(width))
            else:
                routes = tuple(root_routes[row])
            nodes.append(
                CapturedNode(
                    f"{case['prefix']}/output/row:{row}",
                    "wire",
                    case["output"][row].clone(),
                    routes,
                )
            )
        return tuple(nodes)


class BinaryModelCapture:
    """Coordinate one eager GNN and selected binary raw-head call.

    Caller-supplied terminals bind the complete encoded cut. Physical ownership
    requires separate lineage evidence; tensor equality does not establish it.
    """

    def __init__(self, model, head, profile):
        self.model, self.head_module, self.profile = model, head, profile
        self.transforms, self.relations = {}, {}
        self.input = self.edges = self.output = self.prediction = self.failure = None
        self._entered = self._called = self._complete = self._closed = False
        self.num_sampled_nodes_dict = self.num_sampled_edges_dict = None
        self._count_signature = (None, None)
        self._upstream_hooks = {}
        self._executed_modules = ()
        self._stack = ExitStack()

    def _hooks(self):
        hooks = torch.nn.modules.module
        if hooks._global_forward_pre_hooks or hooks._global_forward_hooks:
            raise ValueError("global hooks need separate capture qualification")
        return {
            m: (dict(m._forward_pre_hooks), dict(m._forward_hooks))
            for root in (self.model, self.head_module)
            for m in root.modules()
        }

    def _check_hooks(self):
        if self._hooks() != self._owned_hooks:
            raise ValueError("capture hook inventory changed")
        if any(m.training for m in self._owned_hooks):
            raise ValueError("capture module mode changed")
        for root, original in self._states:
            current = root.state_dict()
            if current.keys() != original.keys() or any(
                (
                    not _same_tensor(current[k], v)
                    if isinstance(v, torch.Tensor)
                    else current[k] != v
                )
                for k, v in original.items()
            ):
                raise ValueError("capture model state changed")

        for item in self._executed_modules:
            if (
                item.training
                or getattr(item, "_compiled_call_impl", None) is not None
                or any(
                    name in vars(item)
                    for name in dir(type(item))
                    if callable(getattr(type(item), name, None))
                )
            ):
                raise ValueError("native module execution mode or methods changed")
        if any(
            (dict(item._forward_pre_hooks), dict(item._forward_hooks)) != hooks
            for item, hooks in self._upstream_hooks.items()
        ):
            raise ValueError("native upstream hook inventory changed")

    def __enter__(self):
        from kumo_core.modeling.gnn.hetero import (
            ForeignKeyToPrimaryKeyConv,
            HeteroGNN,
            HeteroLinear,
            HeteroPostLayer,
            PrimaryKeyToForeignKeyConv,
        )

        if self._entered:
            raise ValueError("model capture is single-use")
        self._entered = True
        if type(self.model) is not HeteroGNN:
            raise ValueError("requires native HeteroGNN")
        if self.profile not in (
            "P-NODE-SMM-RAW",
            "P-NODE-SMMMS-RAW",
            "P-NODE-SMM-RELU-TIES",
        ):
            raise ValueError("requires a core reducer profile")
        if any(pre or post for pre, post in self._hooks().values()):
            raise ValueError("requires modules without external hooks")
        if any(type(root) is not HeteroLinear for root in self.model.root_skips):
            raise ValueError("core capture requires learned root transforms")
        self._states = [
            (root, {k: v.detach().clone() for k, v in root.state_dict().items()})
            for root in (self.model, self.head_module)
        ]
        self._pre_layers = self.model.num_pre_mp_layers
        try:
            for name, module in self.model.named_modules():
                if type(module) in (HeteroLinear, HeteroPostLayer):
                    self.transforms[name] = self._stack.enter_context(
                        HeteroTransformCapture(module, prefix=name)
                    )
            for layer, relations in enumerate(self.model.hetero_convs):
                for index, (edge, module) in enumerate(relations.items()):
                    prefix = f"gnn/layer:{layer}/relation:{index}"
                    if type(module) is ForeignKeyToPrimaryKeyConv:
                        capture = FKRelationCapture(module, self.profile, prefix=prefix)
                    elif type(module) is PrimaryKeyToForeignKeyConv:
                        capture = PKRelationCapture(module, prefix=prefix)
                    else:
                        raise ValueError("unsupported native relation")
                    self.relations[layer, edge] = self._stack.enter_context(capture)
            self.head = self._stack.enter_context(BinaryHeadCapture(self.head_module))
            self._relu_construction = type(self.head_module.mlp.act) is torch.nn.ReLU
            for name, capture in self.transforms.items():
                if name.startswith(("post_lins.", "post_convs.")):
                    for _, sequence, _ in capture._sequences.values():
                        self._relu_construction &= [
                            type(module)
                            for module in sequence
                            if type(module)
                            in (
                                torch.nn.ReLU,
                                torch.nn.LeakyReLU,
                                torch.nn.ELU,
                                torch.nn.GELU,
                            )
                        ] == [torch.nn.ReLU]
            self.addition = self._stack.enter_context(
                HeteroAdditionCapture(
                    self.model, _owned_hooks=self._hooks(), _allow_trimming=True
                )
            )
            self._owned_hooks = self._hooks()
        except BaseException:
            self._stack.close()
            self._closed = True
            raise
        return self

    def run(
        self,
        inputs,
        edges,
        *,
        table,
        row,
        num_sampled_nodes_dict=None,
        num_sampled_edges_dict=None,
    ):
        """Execute the original model once with a fixed table and row selection."""
        self._prepare_run(
            inputs,
            edges,
            table=table,
            row=row,
            num_sampled_nodes_dict=num_sampled_nodes_dict,
            num_sampled_edges_dict=num_sampled_edges_dict,
        )
        with torch.no_grad():
            output = self.model(
                dict(inputs),
                dict(edges),
                self.num_sampled_nodes_dict,
                self.num_sampled_edges_dict,
            )
            self.output = {key: _copy(value) for key, value in output.items()}
            result = self.head_module(output[table][row : row + 1])
            self.prediction = _copy(result)
        self._finish_run(inputs, edges)
        return result

    def _prepare_run(
        self,
        inputs,
        edges,
        *,
        table,
        row,
        num_sampled_nodes_dict=None,
        num_sampled_edges_dict=None,
    ):
        """Validate and freeze the common direct/module capture boundary."""
        if not self._entered or self._closed or self._called:
            raise ValueError("requires one call inside the model capture context")
        self._called = True
        self._check_hooks()
        if (
            not isinstance(inputs, dict)
            or not isinstance(edges, dict)
            or table not in inputs
            or type(row) is not int
            or row < 0
            or row >= inputs[table].size(0)
        ):
            raise ValueError("requires a fixed valid encoded table and row")
        counts = (num_sampled_nodes_dict, num_sampled_edges_dict)
        if (counts[0] is None) != (counts[1] is None):
            raise ValueError("node and edge trimming counts must be supplied together")
        copied = []
        for supplied, values, axis, width in (
            (counts[0], inputs, 0, self.model.num_mp_layers + 1),
            (counts[1], edges, 1, self.model.num_mp_layers),
        ):
            if supplied is None:
                copied.append(None)
                continue
            if not isinstance(supplied, dict) or set(supplied) != set(values):
                raise ValueError("trimming counts must cover exactly the captured keys")
            for key, sizes in supplied.items():
                if (
                    not isinstance(sizes, list)
                    or not 1 <= len(sizes) <= width
                    or any(type(size) is not int or size < 0 for size in sizes)
                    or sum(sizes) != values[key].size(axis)
                ):
                    raise ValueError("invalid nonnegative complete hop counts")
            copied.append({key: list(supplied[key]) for key in values})
        self.num_sampled_nodes_dict, self.num_sampled_edges_dict = copied
        self._count_signature = tuple(
            (
                None
                if value is None
                else tuple((key, tuple(sizes)) for key, sizes in value.items())
            )
            for value in copied
        )
        if copied[0] is not None and row >= copied[0][table][0]:
            raise ValueError("selected row is outside the retained seed prefix")
        self.selected_table, self.selected_row = table, row
        self.input = {key: _copy(value) for key, value in inputs.items()}
        self.edges = {key: value.detach().clone() for key, value in edges.items()}

    def _finish_run(self, inputs, edges):
        """Check unchanged cut and completed native stages."""
        self._check_hooks()
        for observed, original in ((inputs, self.input), (edges, self.edges)):
            if list(observed) != list(original) or any(
                not _same_tensor(observed[key], original[key]) for key in original
            ):
                raise ValueError("native execution mutated captured inputs or edges")
        self._check_captures()
        self._complete = True

    def run_module(self, module, batch, *, row=0):
        """Capture one static native node-module common_step at its encoded cut.

        Physical source/encoder lineage remains a separate record_graph binding.
        The task placeholder supplies one seed's shape and is outside the cut.
        """
        if not self._entered or self._closed or self._called:
            raise ValueError("requires one call inside the model capture context")
        from kumo_core.encoders.tensor_frame_encoder import HeteroTensorFrameEncoder
        from kumo_core.train.node_gnn_module import NodeGNNLightningModule
        from kumo_core.types import TaskType
        from torch_geometric.data import HeteroData

        if (
            type(module) is not NodeGNNLightningModule
            or module.model is not self.model
            or module.head is not self.head_module
            or type(module.encoder) is not HeteroTensorFrameEncoder
            or module.task_type != TaskType.BINARY_CLASSIFICATION
            or type(batch) is not HeteroData
            or type(row) is not int
            or row != 0
        ):
            raise ValueError("requires one static binary native node-module seed")
        train, entity = module.train_table_name, module.entity_table_name
        if (
            train == entity
            or train not in batch.node_types
            or entity not in batch.node_types
            or batch[train].tf.num_rows != 1
            or batch[entity].get("batch_size") != 1
            or batch.collect("time", allow_empty=True)
            or any("seed_time" in batch[t] for t in batch.node_types)
        ):
            raise ValueError("requires a single static task placeholder and seed")
        executed = [
            module,
            *module.encoder.modules(),
            *self.model.modules(),
            *self.head_module.modules(),
        ]
        for item in executed:
            if (
                item.training
                or getattr(item, "_compiled_call_impl", None) is not None
                or any(
                    name in vars(item)
                    for name in dir(type(item))
                    if callable(getattr(type(item), name, None))
                )
            ):
                raise ValueError("requires unchanged eager eval module methods")
        if (
            module._forward_pre_hooks
            or module._forward_hooks
            or any(
                m._forward_pre_hooks or m._forward_hooks
                for m in module.encoder.modules()
            )
        ):
            raise ValueError("external node-module/encoder hooks are unsupported")
        self._check_hooks()
        self._states.append((module, deepcopy(module.state_dict())))
        self._executed_modules = tuple(executed)
        upstream = {
            item: (dict(item._forward_pre_hooks), dict(item._forward_hooks))
            for item in (module, *module.encoder.modules())
        }
        encoded, calls = {}, {"encoder": 0, "model": 0}
        inputs = edges = None

        def encoded_output(_, args, output):
            calls["encoder"] += 1
            if calls["encoder"] != 1 or not isinstance(output, dict):
                raise ValueError("requires exactly one native encoder call")
            encoded.update({key: _copy(value) for key, value in output.items()})
            if train not in encoded or encoded[train].size(0) != 1:
                raise ValueError("invalid encoded task placeholder")

        def model_input(_, args, kwargs):
            nonlocal inputs, edges
            calls["model"] += 1
            if calls != {"encoder": 1, "model": 1} or kwargs or len(args) != 4:
                raise ValueError("unexpected native node-module model call")
            inputs, edges, nodes, edge_counts = args
            expected = {k: v for k, v in encoded.items() if k != train}
            if list(inputs) != list(expected) or any(
                not _same_tensor(inputs[k], v) for k, v in expected.items()
            ):
                raise ValueError("model input differs from native encoded cut")
            self._prepare_run(
                inputs,
                edges,
                table=entity,
                row=row,
                num_sampled_nodes_dict=nodes,
                num_sampled_edges_dict=edge_counts,
            )

        def model_output(_, args, output):
            self.output = {key: _copy(value) for key, value in output.items()}

        handles = []
        try:
            handles.append(module.encoder.register_forward_hook(encoded_output))
            handles.append(
                self.model.register_forward_pre_hook(model_input, with_kwargs=True)
            )
            handles.append(self.model.register_forward_hook(model_output))
            self._owned_hooks = self._hooks()
            self._upstream_hooks = {
                item: (dict(item._forward_pre_hooks), dict(item._forward_hooks))
                for item in upstream
            }
            with torch.no_grad():
                result = module.common_step(batch)
            self.prediction = _copy(result)
            if self.prediction.shape != (1, 1) or not _same_tensor(
                result, self.head.output
            ):
                raise ValueError("native module did not return the binary raw head")
            self._finish_run(inputs, edges)
            self.module_receipt = dict(
                class_name=type(module).__name__,
                entrypoint="common_step",
                task_type=module.task_type.value,
                train_table_name=train,
                entity_table_name=entity,
                batch_size=1,
                selected_row=row,
                raw_shape=list(result.shape),
                calls={**calls, "head": 1},
                encoded_keys=list(self.input),
                task_shape=list(encoded[train].shape),
                encoder_state_unchanged=True,
                module_state_unchanged=True,
                raw_head_byte_parity=True,
            )
            return result
        except BaseException:
            self._complete = False
            raise
        finally:
            for handle in handles:
                handle.remove()
            self._owned_hooks = self._hooks()
            self._upstream_hooks = upstream

    def _check_captures(self):
        captures = [*self.transforms.values(), self.head, self.addition]
        captures.extend(
            c for c in self.relations.values() if c.output is not None or c.failure
        )
        for capture in captures:
            if capture.failure is not None:
                raise ValueError(capture.failure)
        if not self.addition._finished or self.head.output is None:
            raise ValueError("incomplete GNN or head capture")
        for (layer, edge), capture in self.relations.items():
            if (edge in self.edges) != (capture.output is not None):
                raise ValueError(
                    "relation execution differs from captured edge membership"
                )

        self._check_trimming()

    def _check_trimming(self):
        """Verify native prefix slices against counts and preceding captured values."""
        counts = (self.num_sampled_nodes_dict, self.num_sampled_edges_dict)
        signature = tuple(
            (
                None
                if value is None
                else tuple((key, tuple(sizes)) for key, sizes in value.items())
            )
            for value in counts
        )
        if signature != self._count_signature:
            raise ValueError("captured trimming counts changed")
        padded = [
            (
                None
                if value is None
                else {
                    key: sizes + [0] * (width - len(sizes))
                    for key, sizes in value.items()
                }
            )
            for value, width in zip(
                counts, (self.model.num_mp_layers + 1, self.model.num_mp_layers)
            )
        ]
        current = (
            self.transforms[f"post_lins.{self._pre_layers - 1}"].output
            if self._pre_layers
            else self.input
        )
        edges = self.edges
        for layer in range(self.model.num_mp_layers):
            destinations = {
                key: (
                    value[: len(value) - padded[0][key][-(layer + 1)]]
                    if padded[0] is not None
                    else value
                )
                for key, value in current.items()
            }
            if padded[1] is not None and layer > 0:
                edges = {
                    key: value[:, : value.size(1) - padded[1][key][-layer]]
                    for key, value in edges.items()
                }
            root = self.transforms[f"root_skips.{layer}"]
            if list(root.input) != list(destinations) or any(
                not _same_tensor(root.input[key], value)
                for key, value in destinations.items()
            ):
                raise ValueError("native root input differs from trimmed prefix")
            for edge, index in edges.items():
                relation = self.relations[layer, edge]
                if (
                    not _same_tensor(relation.source, current[edge[0]])
                    or not _same_tensor(relation.destination, destinations[edge[2]])
                    or not _same_tensor(relation.edge_index, index)
                ):
                    raise ValueError("native relation differs from trimmed prefixes")
            current = self.transforms[f"post_convs.{layer}"].output

    @property
    def endpoint(self):
        """Return the selected positive-class raw scalar's graph coordinate."""
        if not self._closed or not self._complete or self.failure:
            raise ValueError("model capture has not completed")
        self._check_captures()
        return (f"{self.head.events[-1]['id']}/row:0", 0)

    def graph(self, terminals_by_table):
        """Assemble all executed blocks from an exact, complete encoded cut."""
        self.endpoint
        if self.profile == "P-NODE-SMM-RELU-TIES" and (
            not self._relu_construction
            or any(bool((value < 0).any()) for value in self.input.values())
        ):
            raise ValueError(
                "tie profile requires ReLU construction and nonnegative encoded cut"
            )
        if not isinstance(terminals_by_table, dict) or list(terminals_by_table) != list(
            self.input
        ):
            raise ValueError("terminal tables must match captured input order")
        nodes, routes = [], {}
        for table, values in self.input.items():
            terminals = terminals_by_table[table]
            if len(terminals) != len(values):
                raise ValueError("terminal rows must cover the encoded cut")
            routes[table] = []
            for terminal, value in zip(terminals, values):
                if (
                    not isinstance(terminal, CapturedNode)
                    or terminal.kind != "terminal"
                    or terminal.inputs
                    or len(terminal.terminals) != value.numel()
                    or terminal.output.dtype != value.dtype
                    or terminal.output.device != value.device
                    or terminal.output.shape != value.shape
                    or not torch.equal(
                        terminal.output.contiguous().view(torch.uint8),
                        value.contiguous().view(torch.uint8),
                    )
                ):
                    raise ValueError("terminal does not match captured encoded row")
                nodes.append(terminal)
                routes[table].append(
                    tuple((terminal.node_id, c) for c in range(value.numel()))
                )

        def transform(name, incoming):
            capture = self.transforms[name]
            nodes.extend(capture.graph_fragment(incoming))
            return {
                table: [
                    tuple(
                        (f"{capture.rows[table].events[-1]['id']}/row:{row}", c)
                        for c in range(values.size(1))
                    )
                    for row in range(len(values))
                ]
                for table, values in capture.output.items()
            }

        for layer in range(self._pre_layers):
            routes = transform(f"lins.{layer}", routes)
            routes = transform(f"post_lins.{layer}", routes)
        for layer, tables in enumerate(self.addition.layers):
            relations = {}
            for edge in self.edges:
                capture = self.relations[layer, edge]
                nodes.extend(capture.graph_fragment(routes[edge[0]]))
                relations[edge] = [
                    tuple(
                        (f"{capture.prefix}/row:{row}/projection", c)
                        for c in range(capture.output.size(1))
                    )
                    for row in range(len(capture.output))
                ]
            roots = transform(
                f"root_skips.{layer}",
                {
                    table: rows[
                        : len(self.transforms[f"root_skips.{layer}"].input[table])
                    ]
                    for table, rows in routes.items()
                },
            )
            merged = {}
            for table, observed in tables.items():
                nodes.extend(
                    self.addition.graph_fragment(
                        layer,
                        table,
                        {
                            name: relations[edge]
                            for (name, _), edge in zip(
                                observed["relations"], observed["edges"]
                            )
                        },
                        roots[table],
                    )
                )
                merged[table] = [
                    tuple(
                        (f"{observed['prefix']}/output/row:{row}", c)
                        for c in range(observed["output"].size(1))
                    )
                    for row in range(len(observed["output"]))
                ]
            routes = transform(f"post_convs.{layer}", merged)
        nodes.extend(
            self.head.graph_fragment([routes[self.selected_table][self.selected_row]])
        )
        if len({node.node_id for node in nodes}) != len(nodes):
            raise ValueError("graph node IDs must be unique")
        return tuple(nodes)

    def record_graph(
        self, records_by_table, occurrence_keys, *, context_producers=None
    ):
        """Bind direct encoded-source records by key and preserve every occurrence.

        The source tables and fixed occurrence lists define the input sample;
        their lookup must reproduce the captured cut byte for byte. Context
        tables retain separate producer identities. General encoder lineage
        requires a separately qualified adapter.
        """
        self.endpoint
        context_producers = {} if context_producers is None else context_producers
        if (
            not isinstance(records_by_table, dict)
            or not isinstance(occurrence_keys, dict)
            or not isinstance(context_producers, dict)
            or set(records_by_table) != set(occurrence_keys)
            or set(records_by_table) & set(context_producers)
            or set(records_by_table) | set(context_producers) != set(self.input)
            or self.selected_table not in records_by_table
            or not all(
                isinstance(producer, str) and producer.strip()
                for producer in context_producers.values()
            )
        ):
            raise ValueError(
                "requires a complete disjoint record/context cut and record seed"
            )
        owners, source_values = {}, {}
        for table, source in records_by_table.items():
            keys = occurrence_keys[table]
            if (
                not isinstance(source, EncodedRecordTable)
                or not isinstance(keys, tuple)
                or not all(isinstance(key, str) and key.strip() for key in keys)
                or len(keys) != len(self.input[table])
            ):
                raise ValueError(
                    "requires one explicit source key per captured occurrence"
                )
            # Recheck public tensor storage at export, including unused source rows.
            _captured("encoded source table", source.values)
            if source.values.ndim != 2 or len(source.values) != len(source.keys):
                raise ValueError("encoded source table shape changed")
            index = {key: row for row, key in enumerate(source.keys)}
            for key, row in index.items():
                owner = (source.snapshot_id, source.table_id, source.key_kind, key)
                value = source.values[row]
                previous = source_values.setdefault(owner, value)
                if (
                    previous.shape != value.shape
                    or previous.dtype != value.dtype
                    or previous.device != value.device
                    or not torch.equal(
                        previous.contiguous().view(torch.uint8),
                        value.contiguous().view(torch.uint8),
                    )
                ):
                    raise ValueError(
                        "conflicting encoded source rows for one physical owner"
                    )
            owners[table] = []
            for key, captured in zip(keys, self.input[table]):
                if key not in index:
                    raise ValueError("captured occurrence has no source record")
                value = source.values[index[key]]
                if (
                    value.shape != captured.shape
                    or value.dtype != captured.dtype
                    or value.device != captured.device
                    or not torch.equal(
                        value.contiguous().view(torch.uint8),
                        captured.contiguous().view(torch.uint8),
                    )
                ):
                    raise ValueError(
                        "source lookup does not reproduce captured encoded row"
                    )
                owners[table].append(
                    (source.snapshot_id, source.table_id, source.key_kind, key)
                )
        seed = owners[self.selected_table][self.selected_row]
        cut = {}
        for table, values in self.input.items():
            cut[table] = []
            for row, value in enumerate(values):
                name = f"encoded/table:{table}/row:{row}"
                owner = owners[table][row] if table in owners else None
                cut[table].append(
                    CapturedNode(
                        name,
                        "terminal",
                        value.clone(),
                        terminals=tuple(
                            Terminal(
                                "record" if owner is not None else "context",
                                name,
                                coordinate,
                                (
                                    records_by_table[table].provenance
                                    if owner is not None
                                    else context_producers[table]
                                ),
                                owner=owner,
                                producer_id=(
                                    None
                                    if owner is not None
                                    else context_producers[table]
                                ),
                                is_seed=owner == seed,
                            )
                            for coordinate in range(value.numel())
                        ),
                    )
                )
        return self.graph(cut)

    def __exit__(self, exc_type, exc, traceback):
        completed = False
        try:
            if exc_type is None:
                self._check_hooks()
                if not self._complete:
                    raise ValueError("model capture has not completed")
                self._check_captures()
                completed = True
        finally:
            self._complete = False
            try:
                self._stack.__exit__(exc_type, exc, traceback)
            finally:
                self._closed = True
            self._complete = completed
        return False

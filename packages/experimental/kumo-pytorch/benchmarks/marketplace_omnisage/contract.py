# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact `kumo.pytorch.api` contracts for `marketplace` OmniSage Mode B + standalone Parquet sanity loader.

Two cleanly separated execution paths producing the identical `ModeBBatch` dataclass:
  1. **Production `kumo.pytorch` Contract Path** (verified against `origin/codex/omnisage-diskgraph`
     `99317d8a5` + `origin/proto/arch-04` `b7dd62f79`):
       - `marketplace_schema`, `marketplace_dataset`, `copurchase_neighborhood_spec`
       - 3 Mode B `DataLoaderSpec` contracts (`pair_dataloader_spec`, `feature_dataloader_spec`,
         `sequence_dataloader_spec`) + `product_graph_spec`
       - Anchor builders (`build_mode_b_anchors`) and `create_runtime_context` (local
         `DiskGraphEngine` OR disaggregated `Runtime` / `Cluster` from `--runtime-config`).
       - `KumoModeBDataLoader` streaming real DiskGraph batches via `api.prepare(...)`.
  2. **Standalone Parquet / DuckDB Fast-Sanity Fallback** (`ParquetModeBSanityLoader` +
     `make_synthetic_mode_b_batch`):
       - Used ONLY for standalone unit testing & local A10G development before the PR 3+4
         `kumo-pytorch` wheel is compiled into the active venv.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

# Match /mnt/localssd/marketplace-gen/schema.py exactly
DAY = 86_400
WINDOW_START = 1735689600  # 2025-01-01T00:00:00Z
WINDOW_DAYS = 365
WINDOW_END = WINDOW_START + WINDOW_DAYS * DAY
IMG_EMB_DIM = 512
TXT_EMB_DIM = 256
FUTURE_WINDOW_SECONDS = 7 * DAY


# ---------------------------------------------------------------------------
# Shared Mode B Batch Representation (produced by both Kumo and Sanity loaders)
# ---------------------------------------------------------------------------
@dataclass
class ModeBBatch:
    """Unified deduplicated Mode B training batch consumed by `MarketplaceOmniSage`."""

    root_ids: torch.Tensor  # (N_roots,) int64 global prod_id
    root_times: torch.Tensor  # (N_roots,) int64 UTC epoch seconds
    graph: dict[str, Any]  # exact kumo.pytorch model-format graph dict
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]  # source -> (q_root_idx, p_root_idx)
    features: torch.Tensor  # (B_feat,) int64 indices into root_ids
    history: torch.Tensor  # (B_seq, L) int64 indices into root_ids (-1 = pad)
    future: torch.Tensor  # (B_seq,) int64 indices into root_ids (-1 = missing)
    negatives: torch.Tensor  # (R_neg,) int64 indices into root_ids
    pair_is_padding: dict[str, torch.Tensor] | None = None
    feature_is_padding: torch.Tensor | None = None
    sequence_is_padding: torch.Tensor | None = None
    history_only_mask: torch.Tensor | None = None

    @property
    def num_roots(self) -> int:
        return int(self.root_ids.shape[0])

    def pin_memory(self) -> ModeBBatch:
        def _pin(x: Any) -> Any:
            if isinstance(x, torch.Tensor) and not x.is_cuda:
                return x.pin_memory()
            if isinstance(x, dict):
                return {k: _pin(v) for k, v in x.items()}
            if isinstance(x, tuple):
                return tuple(_pin(v) for v in x)
            return x

        return ModeBBatch(
            root_ids=_pin(self.root_ids),
            root_times=_pin(self.root_times),
            graph=_pin(self.graph),
            pairs=_pin(self.pairs),
            features=_pin(self.features),
            history=_pin(self.history),
            future=_pin(self.future),
            negatives=_pin(self.negatives),
            pair_is_padding=_pin(self.pair_is_padding),
            feature_is_padding=_pin(self.feature_is_padding),
            sequence_is_padding=_pin(self.sequence_is_padding),
            history_only_mask=_pin(self.history_only_mask),
        )

    def to(self, device: torch.device | str, *, non_blocking: bool = True) -> ModeBBatch:
        def _move(x: Any) -> Any:
            if isinstance(x, torch.Tensor):
                return x.to(device, non_blocking=non_blocking)
            if isinstance(x, dict):
                return {k: _move(v) for k, v in x.items()}
            if isinstance(x, tuple):
                return tuple(_move(v) for v in x)
            return x

        return ModeBBatch(
            root_ids=_move(self.root_ids),
            root_times=_move(self.root_times),
            graph=_move(self.graph),
            pairs=_move(self.pairs),
            features=_move(self.features),
            history=_move(self.history),
            future=_move(self.future),
            negatives=_move(self.negatives),
            pair_is_padding=_move(self.pair_is_padding),
            feature_is_padding=_move(self.feature_is_padding),
            sequence_is_padding=_move(self.sequence_is_padding),
            history_only_mask=_move(self.history_only_mask),
        )


def compute_history_only_mask(
    num_roots: int,
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]],
    features: torch.Tensor,
    future: torch.Tensor,
    negatives: torch.Tensor,
) -> torch.Tensor:
    """Identify roots appearing ONLY in user history (eligible for no-grad in Mode A)."""
    needs_grad = torch.zeros((num_roots,), dtype=torch.bool)
    for q_idx, p_idx in pairs.values():
        if q_idx.numel() > 0:
            needs_grad[q_idx] = True
            needs_grad[p_idx] = True
    if features.numel() > 0:
        needs_grad[features] = True
    valid_fut = future[future >= 0]
    if valid_fut.numel() > 0:
        needs_grad[valid_fut] = True
    if negatives.numel() > 0:
        needs_grad[negatives] = True
    return ~needs_grad


# ===========================================================================
# PATH 1: Production `kumo.pytorch.api` Contract (99317d8a5 + proto/arch-04)
# ===========================================================================
def kumo_omnisage_api_available() -> bool:
    """Return True iff `kumo.pytorch.api` exposes WalkSample, DrawNeighbors, DrawRows, and EventSource."""
    try:
        from kumo.pytorch import api

        return all(
            hasattr(api, sym)
            for sym in (
                "DataSchema",
                "WalkSample",
                "DrawNeighbors",
                "DrawRows",
                "CandidateSetSpec",
                "NeighborhoodSpec",
                "EventSource",
                "DiskGraphEngine",
            )
        )
    except Exception:
        return False


def _require_kumo_api():
    from kumo.pytorch import api

    missing = [
        sym
        for sym in ("DataSchema", "WalkSample", "DrawNeighbors", "DrawRows", "CandidateSetSpec", "EventSource")
        if not hasattr(api, sym)
    ]
    if missing:
        raise RuntimeError(
            f"Installed `kumo.pytorch.api` is missing OmniSage symbols {missing}. "
            "Install the PR 3+4 wheel (from `origin/codex/omnisage-diskgraph` + `proto/arch-04`), "
            "or run with `--loader parquet` for standalone local validation."
        )
    return api


def marketplace_schema(*, emb_dtype: str = "float32", slim_events: bool = False):
    """Exact `kumo.pytorch.api.DataSchema` matching `/mnt/localssd/marketplace-gen/schema.py`."""
    api = _require_kumo_api()
    i64 = api.DType("int64")
    i32 = api.DType("int32")
    i16 = api.DType("int16")
    i8 = api.DType("int8")
    f32 = api.DType("float32")
    text = api.DType("string")
    ts = api.DType("timestamp", unit="s", timezone="UTC")

    event_cols: dict[str, Any] = {
        "user_id": i64,
        "prod_id": i64,
        "ts": ts,
        "action_type": i8,
        "session_id": i64,
        "dwell_ms": i32,
        "price_shown": f32,
    }
    if not slim_events:
        event_cols.update(
            {
                "surface": text,
                "device": text,
                "referrer": text,
                "query_term": text,
                "query_cluster": i16,
            }
        )

    tables = (
        api.TableSpec(
            "categories",
            "category_id",
            {"category_id": i64, "parent_category_id": i64, "depth": i8, "name": text},
            time_column=api.NON_TEMPORAL,
        ),
        api.TableSpec(
            "merchants",
            "merchant_id",
            {"merchant_id": i64, "created_at": ts, "region": text, "tier": i8, "avg_rating": f32},
            time_column="created_at",
        ),
        api.TableSpec(
            "products",
            "prod_id",
            {
                "prod_id": i64,
                "created_at": ts,
                "merchant_id": i64,
                "category_id": i64,
                "price": f32,
                "tags": text,
                "img_emb": api.DType(emb_dtype, shape=(IMG_EMB_DIM,)),
                "txt_emb": api.DType(emb_dtype, shape=(TXT_EMB_DIM,)),
            },
            time_column="created_at",
        ),
        api.TableSpec(
            "users",
            "user_id",
            {"user_id": i64, "signup_at": ts, "region": text, "locale": text, "platform": text},
            time_column="signup_at",
        ),
        api.TableSpec(
            "orders",
            "order_id",
            {"order_id": i64, "ordered_at": ts, "user_id": i64, "channel": text, "subtotal": f32},
            time_column="ordered_at",
        ),
        api.TableSpec(
            "order_items",
            None,
            {"order_id": i64, "prod_id": i64, "ordered_at": ts, "qty": i16, "unit_price": f32},
            time_column="ordered_at",
        ),
        api.TableSpec(
            "copurchase",
            None,
            {"src_prod_id": i64, "dst_prod_id": i64, "at": ts, "co_count": i32},
            time_column="at",
        ),
        api.TableSpec("events", None, event_cols, time_column="ts"),
    )

    relations = (
        api.RelationSpec("copurchase_src", "products", "prod_id", "copurchase", "src_prod_id"),
        api.RelationSpec("copurchase_dst", "products", "prod_id", "copurchase", "dst_prod_id"),
        api.RelationSpec("user_events", "users", "user_id", "events", "user_id"),
        api.RelationSpec("product_events", "products", "prod_id", "events", "prod_id"),
        api.RelationSpec("user_orders", "users", "user_id", "orders", "user_id"),
        api.RelationSpec("order_items_order", "orders", "order_id", "order_items", "order_id"),
        api.RelationSpec("order_items_prod", "products", "prod_id", "order_items", "prod_id"),
        api.RelationSpec("merchant_products", "merchants", "merchant_id", "products", "merchant_id"),
        api.RelationSpec("category_products", "categories", "category_id", "products", "category_id"),
    )
    return api.DataSchema(tables=tables, relations=relations)


def marketplace_dataset(dataset_dir: str | Path, *, products_dir: str | Path | None = None):
    """Build `api.Dataset` pointing to local or `s3://` sharded Parquet directories."""
    api = _require_kumo_api()
    base = str(dataset_dir).rstrip("/")
    tables = ("categories", "merchants", "products", "users", "orders", "order_items", "copurchase", "events")
    sources = {}
    for name in tables:
        if name == "products" and products_dir is not None:
            tdir = Path(products_dir)
            files = sorted(tdir.glob("*.parquet"))
            sources[name] = api.Parquet(str(files[0]) if len(files) == 1 else str(tdir))
        elif base.startswith("s3://"):
            sources[name] = api.Parquet(f"{base}/{name}/")
        else:
            tdir = Path(base) / name
            files = sorted(tdir.glob("*.parquet"))
            sources[name] = api.Parquet(str(files[0]) if len(files) == 1 else str(tdir))
    return api.Dataset(sources)


def _cast_fixed_size_list_to_fp16(col: pa.ChunkedArray, dim: int) -> pa.Array:
    """Cast a FixedSizeList<float32>[dim] column to non-null FixedSizeList<float16>[dim]."""
    arr = col.combine_chunks()
    vals = arr.values.cast(pa.float16(), safe=False)
    list_type = pa.list_(pa.field("element", pa.float16(), nullable=False), dim)
    return pa.FixedSizeListArray.from_arrays(vals, type=list_type)


def _ensure_fp16_products_dir(dataset_dir: str | Path, scratch_dir: Path) -> Path | None:
    """Ensure local `products/*.parquet` physically stores `float16` embeddings for native v5 fp16 ingest.

    Returns `None` if source Parquet is already `float16` (or remote `s3://`), otherwise writes
    and caches fp16-cast `products/*.parquet` under `scratch_dir/products_fp16/`.
    """
    if str(dataset_dir).startswith("s3://"):
        return None
    src_dir = Path(dataset_dir) / "products"
    src_files = sorted(src_dir.glob("*.parquet"))
    if not src_files:
        return None
    schema0 = pq.read_schema(src_files[0])
    img_t = schema0.field("img_emb").type
    txt_t = schema0.field("txt_emb").type
    if pa.types.is_fixed_size_list(img_t) and pa.types.is_float16(img_t.value_type) and pa.types.is_fixed_size_list(txt_t) and pa.types.is_float16(txt_t.value_type):
        return None

    out_dir = scratch_dir / "products_fp16"
    done_marker = out_dir / ".fp16_ready"
    if done_marker.exists() and len(list(out_dir.glob("*.parquet"))) == len(src_files):
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    for pf in src_files:
        tbl = pq.read_table(pf)
        cols = {}
        for name in tbl.column_names:
            if name == "img_emb":
                cols[name] = _cast_fixed_size_list_to_fp16(tbl[name], IMG_EMB_DIM)
            elif name == "txt_emb":
                cols[name] = _cast_fixed_size_list_to_fp16(tbl[name], TXT_EMB_DIM)
            else:
                cols[name] = tbl[name]
        pq.write_table(pa.table(cols), out_dir / pf.name)
    done_marker.write_text("ok\n", encoding="utf-8")
    return out_dir


def _encode_fields(api, *names: str):
    return api.Fields(tuple(api.Encode(name, api.Raw()) for name in names))


def copurchase_neighborhood_spec(
    *,
    top_k: int = 50,
    restart: float = 0.25,
    walk_budget: int = 1024,
    include_degree: bool = True,
):
    """Point-in-time PPR `WalkSample` on `copurchase` + point-in-time degree `node_values`."""
    api = _require_kumo_api()
    walk = api.WalkSample("cp", ("copurchase",), {"products": int(top_k)}, float(restart), int(walk_budget))
    layers = (api.GraphLayer((walk,)),)
    if not include_degree:
        return api.NeighborhoodSpec(layers)
    node_values = {
        "products": {
            "src_degree": api.Aggregate(api.Rows(("copurchase_src",), api.TimeWindow("at", stop=0)), "count"),
            "dst_degree": api.Aggregate(api.Rows(("copurchase_dst",), api.TimeWindow("at", stop=0)), "count"),
        }
    }
    return api.NeighborhoodSpec(layers, node_values=node_values)


def pair_dataloader_spec(
    schema,
    *,
    batch_size: int = 512,
    top_k: int = 50,
    restart: float = 0.25,
    walk_budget: int = 1024,
    include_logged_candidates: bool = True,
):
    """Mode B Contract 1: Pairwise contrastive loader (`WalkSample` + `DrawNeighbors` + optional logged pairs)."""
    api = _require_kumo_api()
    hood = copurchase_neighborhood_spec(top_k=top_k, restart=restart, walk_budget=walk_budget, include_degree=True)
    prod_rep = api.Graph({"products": _encode_fields(api, "img_emb", "txt_emb", "src_degree", "dst_degree")})
    candidate_sets = {
        "cp_pos": api.CandidateSetSpec(
            api.EntitySpec("products"),
            values={"prod_id": api.Field("prod_id")},
            draw=api.DrawNeighbors("graph", ("cp.products",), count=1, weight="score"),
            neighborhoods={"graph": hood},
        )
    }
    inputs = {
        "query": api.Input(api.NeighborhoodSource("graph"), prod_rep, None),
        "cp_pos": api.Input(api.NeighborhoodSource("graph", candidates="cp_pos"), prod_rep, None),
    }
    if include_logged_candidates:
        candidate_sets["logged"] = api.CandidateSetSpec(
            api.EntitySpec("products"),
            values={"prod_id": api.Field("prod_id")},
            draw=None,
            neighborhoods={"graph": hood},
        )
        inputs["logged"] = api.Input(api.NeighborhoodSource("graph", candidates="logged"), prod_rep, None)

    return api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            api.EntitySpec("products"),
            neighborhoods={"graph": hood},
            candidate_sets=candidate_sets,
        ),
        api.BatchSpec(inputs=inputs, batching=api.Batching(max_samples=int(batch_size))),
    )


def feature_dataloader_spec(
    schema,
    *,
    batch_size: int = 512,
    top_k: int = 50,
    restart: float = 0.25,
    walk_budget: int = 1024,
):
    """Mode B Contract 2: Product feature-alignment graph hydration (`f_prod` + `g_img`/`g_txt`)."""
    api = _require_kumo_api()
    hood = copurchase_neighborhood_spec(top_k=top_k, restart=restart, walk_budget=walk_budget, include_degree=True)
    prod_rep = api.Graph({"products": _encode_fields(api, "img_emb", "txt_emb", "src_degree", "dst_degree")})
    return api.DataLoaderSpec(
        schema,
        api.SampleSpec(api.EntitySpec("products"), neighborhoods={"graph": hood}),
        api.BatchSpec(
            inputs={"graph": api.Input(api.NeighborhoodSource("graph"), prod_rep, None)},
            batching=api.Batching(max_samples=int(batch_size)),
        ),
    )


def sequence_dataloader_spec(
    schema,
    *,
    batch_size: int = 128,
    history_length: int = 64,
    future_window_seconds: int = FUTURE_WINDOW_SECONDS,
):
    """Mode B Contract 3: User causal sequence history (`EventSource`) + future target (`DrawRows`)."""
    api = _require_kumo_api()
    events = {
        "actions": api.EventSpec(
            api.Rows(("user_events",), api.TimeWindow("ts", stop=0)),
            {
                "prod_id": api.Field("prod_id"),
                "age": api.EventTimeDelta("seconds"),
                "action_type": api.Field("action_type"),
            },
        )
    }
    future_draw = api.DrawRows(
        api.Rows(("user_events",), api.TimeWindow("ts", start=0, stop=int(future_window_seconds) - 1)),
        "prod_id",
        count=1,
    )
    candidate_sets = {
        "future": api.CandidateSetSpec(
            api.EntitySpec("products"),
            values={"prod_id": api.Field("prod_id")},
            draw=future_draw,
        )
    }
    inputs = {
        "history": api.Input(
            api.EventSource(("actions",), max_events=int(history_length), keep="last", order="ascending"),
            _encode_fields(api, "prod_id", "age"),
            api.Padded(),
        ),
        "future": api.Input(api.CandidateSource("future"), _encode_fields(api, "prod_id"), api.Packed()),
    }
    return api.DataLoaderSpec(
        schema,
        api.SampleSpec(api.EntitySpec("users"), events=events, candidate_sets=candidate_sets),
        api.BatchSpec(inputs=inputs, batching=api.Batching(max_samples=int(batch_size))),
    )


def pair_select_spec(
    schema,
    *,
    batch_size: int = 512,
    top_k: int = 50,
    restart: float = 0.25,
    walk_budget: int = 4096,
):
    """Lightweight DiskGraph pair-selection spec (`WalkSample` + `DrawNeighbors`, no heavy embeddings)."""
    api = _require_kumo_api()
    hood = copurchase_neighborhood_spec(top_k=top_k, restart=restart, walk_budget=walk_budget, include_degree=False)
    candidate_sets = {
        "cp_pos": api.CandidateSetSpec(
            api.EntitySpec("products"),
            values={"prod_id": api.Field("prod_id")},
            draw=api.DrawNeighbors("graph", ("cp.products",), count=1, weight="score"),
        )
    }
    inputs = {
        "cp_pos": api.Input(api.CandidateSource("cp_pos"), _encode_fields(api, "prod_id"), api.Packed()),
    }
    return api.DataLoaderSpec(
        schema,
        api.SampleSpec(
            api.EntitySpec("products"),
            neighborhoods={"graph": hood},
            candidate_sets=candidate_sets,
        ),
        api.BatchSpec(inputs=inputs, batching=api.Batching(max_samples=int(batch_size))),
    )


def unpack_kumo_graph(graph: dict[str, Any]) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Normalize a raw `kumo.pytorch` model-format graph dict for `MarketplaceOmniSage`.

    Sums point-in-time `src_degree + dst_degree` into `degree`, verifies `graph["edges"]["cp.products"]`,
    and returns `(normalized_graph, candidate_offsets)`.
    """
    nodes = graph["nodes"]["products"]
    feats = dict(nodes["features"])
    if "degree" not in feats:
        src_deg = feats.pop("src_degree")["values"]
        dst_deg = feats.pop("dst_degree")["values"]
        feats["degree"] = {"values": src_deg + dst_deg}
    normalized = {
        "nodes": {"products": {**nodes, "features": feats}},
        "edges": graph["edges"],
    }
    offsets = graph.get("candidate_offsets")
    return normalized, offsets


def build_mode_b_anchors(
    dataset_dir: str | Path,
    out_dir: str | Path,
    *,
    num_pair_anchors: int = 8192,
    num_feature_anchors: int = 8192,
    num_user_anchors: int = 2048,
    seed: int = 2026,
) -> dict[str, Path]:
    """Materialize temporal point-in-time anchor Parquet files (`train`/`val`/`test`) for all 3 contracts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = Path(dataset_dir)

    prod_files = sorted((base / "products").glob("*.parquet"))
    user_files = sorted((base / "users").glob("*.parquet"))
    prod_tbl = pa.concat_tables([pq.read_table(p, columns=["prod_id", "created_at"]) for p in prod_files])
    user_tbl = pa.concat_tables([pq.read_table(p, columns=["user_id", "signup_at"]) for p in user_files])

    prod_ids = prod_tbl["prod_id"].to_numpy()
    prod_t = prod_tbl["created_at"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy()
    user_ids = user_tbl["user_id"].to_numpy()
    user_t = user_tbl["signup_at"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy()

    def _split_times(n: int) -> tuple[np.ndarray, list[str]]:
        # Train: days 30..300 (80%), Val: days 300..330 (10%), Test: days 330..358 (10%)
        n_tr = int(n * 0.80)
        n_va = int(n * 0.10)
        n_te = n - n_tr - n_va
        t_tr = rng.integers(WINDOW_START + 30 * DAY, WINDOW_START + 300 * DAY, size=n_tr, dtype=np.int64)
        t_va = rng.integers(WINDOW_START + 300 * DAY, WINDOW_START + 330 * DAY, size=n_va, dtype=np.int64)
        t_te = rng.integers(WINDOW_START + 330 * DAY, WINDOW_START + 358 * DAY, size=n_te, dtype=np.int64)
        return np.concatenate([t_tr, t_va, t_te]), (["train"] * n_tr + ["val"] * n_va + ["test"] * n_te)

    def _write_entity_anchors(
        filename: str,
        e_ids: np.ndarray,
        e_created: np.ndarray,
        n: int,
        include_logged: bool = False,
    ) -> Path:
        cutoffs, splits = _split_times(n)
        chosen = np.empty(n, dtype=np.int64)
        order = np.argsort(e_created)
        s_ids, s_t = e_ids[order], e_created[order]
        counts = np.searchsorted(s_t, cutoffs, side="right").clip(min=1)
        idx = (rng.random(n) * counts).astype(np.int64)
        chosen[:] = s_ids[idx]
        cols: dict[str, Any] = {
            "sid": np.arange(n, dtype=np.int64),
            "entity": chosen,
            "at": pa.array(cutoffs, type=pa.timestamp("s", tz="UTC")),
            "split": splits,
        }
        if include_logged:
            # Empty logged list placeholder (real logged engagement co-clicks can be populated from events)
            cols["logged"] = pa.array([[] for _ in range(n)], type=pa.list_(pa.struct([("prod_id", pa.int64())])))
        path = out / filename
        pq.write_table(pa.table(cols), path)
        return path

    return {
        "pair": _write_entity_anchors("pair_anchors.parquet", prod_ids, prod_t, num_pair_anchors, include_logged=True),
        "feature": _write_entity_anchors("feature_anchors.parquet", prod_ids, prod_t, num_feature_anchors),
        "sequence": _write_entity_anchors("sequence_anchors.parquet", user_ids, user_t, num_user_anchors),
    }


@contextmanager
def create_runtime_context(
    runtime_config_path: str | Path | None = None,
    *,
    num_threads: int = 8,
    seed: int = 42,
):
    """Enter either a disaggregated `proto/arch-04` `Runtime` or a local `DiskGraphEngine`."""
    api = _require_kumo_api()
    engine = api.DiskGraphEngine(num_threads=int(num_threads), random_seed=int(seed))
    if runtime_config_path is None:
        yield engine
        return

    cfg_data = json.loads(Path(runtime_config_path).read_text(encoding="utf-8"))
    try:
        from kumo.pytorch.runtime import Runtime
    except ImportError as exc:
        raise RuntimeError(
            "`--runtime-config` requires `kumo.pytorch.runtime` (`proto/arch-04` / PR 4)."
        ) from exc

    runtime = Runtime.from_config(cfg_data)
    with runtime:
        yield engine


def inspect_v5_index_stats(index_path: str | Path, dataset_dir: str | Path | None = None) -> dict[str, Any]:
    """Summarize exact byte sizes of a DiskGraph v5 split index vs. source Parquet."""
    idx = Path(index_path)
    total_bytes = 0
    edges_bytes = 0
    features_bytes = 0
    topo_offsets_bytes = 0
    feat_offsets_bytes = 0
    pk_bytes = 0
    other_bytes = 0
    per_table: dict[str, dict[str, int]] = {}
    for p in idx.rglob("*"):
        if not p.is_file():
            continue
        sz = p.stat().st_size
        total_bytes += sz
        name = p.name
        parts = p.relative_to(idx).parts
        if len(parts) >= 2 and parts[0] == "nodes":
            tbl = parts[1]
            tdict = per_table.setdefault(
                tbl, {"edges": 0, "features": 0, "topo_offsets": 0, "feat_offsets": 0, "pk": 0, "other": 0}
            )
        else:
            tdict = None
        if name == "edges.bin":
            edges_bytes += sz
            if tdict is not None:
                tdict["edges"] += sz
        elif name == "features.bin":
            features_bytes += sz
            if tdict is not None:
                tdict["features"] += sz
        elif name == "offsets.bin":
            topo_offsets_bytes += sz
            if tdict is not None:
                tdict["topo_offsets"] += sz
        elif name == "feature_offsets.bin":
            feat_offsets_bytes += sz
            if tdict is not None:
                tdict["feat_offsets"] += sz
        elif name.startswith("pk_"):
            pk_bytes += sz
            if tdict is not None:
                tdict["pk"] += sz
        else:
            other_bytes += sz
            if tdict is not None:
                tdict["other"] += sz

    parquet_bytes = None
    expansion_ratio = None
    if dataset_dir is not None and not str(dataset_dir).startswith("s3://"):
        base = Path(dataset_dir)
        parquet_bytes = sum(p.stat().st_size for p in base.rglob("*.parquet") if p.is_file())
        if parquet_bytes > 0:
            expansion_ratio = total_bytes / parquet_bytes

    return {
        "index_path": str(idx),
        "is_v5_split": feat_offsets_bytes > 0 and edges_bytes > 0 and features_bytes > 0,
        "total_bytes": total_bytes,
        "edges_bytes": edges_bytes,
        "features_bytes": features_bytes,
        "topo_offsets_bytes": topo_offsets_bytes,
        "feat_offsets_bytes": feat_offsets_bytes,
        "offsets_total_bytes": topo_offsets_bytes + feat_offsets_bytes,
        "pk_bytes": pk_bytes,
        "other_bytes": other_bytes,
        "parquet_bytes": parquet_bytes,
        "expansion_ratio": expansion_ratio,
        "per_table": per_table,
    }


def ensure_v5_split_index(
    dataset_dir: str | Path,
    scratch_dir: str | Path,
    *,
    emb_dtype: str = "float32",
    slim_events: bool = False,
    num_threads: int = 8,
    seed: int = 42,
) -> tuple[Path, dict[str, Any]]:
    """Ingest (or reuse cached) DiskGraph v5 split index under `scratch_dir/indexes/`."""
    import kumo.settings

    api = _require_kumo_api()
    scratch = Path(scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ["DISKGRAPH_INDEX_LAYOUT"] = "split"
    kumo.settings.configure(scratch_dir=scratch)

    schema = marketplace_schema(emb_dtype=emb_dtype, slim_events=slim_events)
    products_override = _ensure_fp16_products_dir(dataset_dir, scratch) if emb_dtype == "float16" else None
    dataset = marketplace_dataset(dataset_dir, products_dir=products_override)
    spec = feature_dataloader_spec(schema, batch_size=32, top_k=16, walk_budget=1024)

    t0 = time.perf_counter()
    engine = api.DiskGraphEngine(num_threads=int(num_threads), random_seed=int(seed))
    with api.prepare(spec, dataset, engine):
        idx_path = Path(engine.index)
    ingest_sec = time.perf_counter() - t0
    stats = inspect_v5_index_stats(idx_path, dataset_dir)
    stats["ingest_wall_sec"] = ingest_sec
    if not stats["is_v5_split"]:
        raise RuntimeError(f"Expected v5 split DiskGraph index at {idx_path}, got stats={stats}")
    return idx_path, stats


def build_kumo_mode_b_schedule(
    dataset_dir: str | Path,
    index_path: str | Path,
    cache_dir: str | Path,
    *,
    b_pair: int = 256,
    b_feat: int = 256,
    b_seq: int = 32,
    seq_len: int = 64,
    top_k: int = 50,
    r_neg: int = 256,
    b_walk: int = 4096,
    total_steps: int = 15,
    seed: int = 2026,
    num_threads: int = 8,
    emb_dtype: str = "float32",
    slim_events: bool = False,
) -> dict[str, Any]:
    """Build (or load cached) deterministic Mode B schedule using native DiskGraph v5 contracts.

    Phase 1 executes `pair_select_spec` (`WalkSample` + `DrawNeighbors`) and
    `sequence_dataloader_spec` (`EventSource` + `EventTimeDelta` + `DrawRows`) against the
    real DiskGraph v5 index, deduplicates `(prod_id, ts)` roots per step across all 3 Mode B
    families + random negatives, and writes a uniform-batch-size `scheduled_roots.parquet`
    anchor table so Phase 2 streams continuously across 1..N feeders with full prefetching.
    """
    api = _require_kumo_api()
    idx_path = Path(index_path)
    key_payload = json.dumps(
        {
            "dataset": str(Path(dataset_dir).resolve()),
            "index": idx_path.name,
            "b_pair": int(b_pair),
            "b_feat": int(b_feat),
            "b_seq": int(b_seq),
            "seq_len": int(seq_len),
            "top_k": int(top_k),
            "r_neg": int(r_neg),
            "b_walk": int(b_walk),
            "total_steps": int(total_steps),
            "seed": int(seed),
            "emb_dtype": emb_dtype,
            "slim_events": bool(slim_events),
        },
        sort_keys=True,
    )
    key_hash = hashlib.sha256(key_payload.encode()).hexdigest()[:16]
    sched_dir = Path(cache_dir) / f"mode_b_sched_{key_hash}"
    roots_parquet = sched_dir / "scheduled_roots.parquet"
    meta_pt = sched_dir / "schedule_meta.pt"
    if roots_parquet.exists() and meta_pt.exists():
        meta = torch.load(meta_pt, weights_only=False)
        meta["roots_parquet"] = str(roots_parquet)
        return meta

    sched_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    base = Path(dataset_dir)

    prod_tbl = pa.concat_tables(
        [pq.read_table(p, columns=["prod_id", "created_at"]) for p in sorted((base / "products").glob("*.parquet"))]
    )
    user_tbl = pa.concat_tables(
        [pq.read_table(p, columns=["user_id", "signup_at"]) for p in sorted((base / "users").glob("*.parquet"))]
    )
    prod_ids = prod_tbl["prod_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    prod_t = prod_tbl["created_at"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False)
    p_ord = np.argsort(prod_t)
    prod_ids_s, prod_t_s = prod_ids[p_ord], prod_t[p_ord]

    # Track products with at least one copurchase edge so pair anchors yield high-signal pairs
    cp_src_parts = [
        pq.read_table(p, columns=["src_prod_id", "at"])
        for p in sorted((base / "copurchase").glob("*.parquet"))
    ]
    cp_tbl = pa.concat_tables(cp_src_parts)
    cp_src = cp_tbl["src_prod_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    cp_at = cp_tbl["at"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False)
    # First copurchase time per product
    c_ord = np.argsort(cp_at)
    cp_src_s, cp_at_s = cp_src[c_ord], cp_at[c_ord]
    _, first_cp_idx = np.unique(cp_src_s, return_index=True)
    cp_prod_ids = cp_src_s[first_cp_idx]
    cp_prod_first_t = cp_at_s[first_cp_idx]
    cp_ord2 = np.argsort(cp_prod_first_t)
    cp_prod_ids, cp_prod_first_t = cp_prod_ids[cp_ord2], cp_prod_first_t[cp_ord2]

    user_ids = user_tbl["user_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    user_t = user_tbl["signup_at"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False)
    u_ord = np.argsort(user_t)
    user_ids_s, user_t_s = user_ids[u_ord], user_t[u_ord]

    # Pick step cutoffs across train window (days 90..300) so histories & copurchase graphs are populated
    cutoffs = rng.integers(WINDOW_START + 90 * DAY, WINDOW_START + 300 * DAY, size=total_steps, dtype=np.int64)

    # 1. Build pair & sequence anchor tables and run REAL DiskGraph v5 selection specs
    pair_over = max(int(b_pair * 1.5), b_pair + 32)
    pair_e, pair_t_list = [], []
    seq_e, seq_t_list = [], []
    for c in cutoffs:
        c_int = int(c)
        n_cp = max(1, int(np.searchsorted(cp_prod_first_t, c_int, side="right")))
        pair_e.append(cp_prod_ids[rng.integers(0, n_cp, size=pair_over)])
        pair_t_list.append(np.full(pair_over, c_int, dtype=np.int64))

        n_u = max(1, int(np.searchsorted(user_t_s, c_int - 14 * DAY, side="right")))
        seq_e.append(user_ids_s[rng.integers(0, n_u, size=b_seq)])
        seq_t_list.append(np.full(b_seq, c_int, dtype=np.int64))

    pair_anchor_path = sched_dir / "phase1_pair_anchors.parquet"
    seq_anchor_path = sched_dir / "phase1_seq_anchors.parquet"
    pair_e_all = np.concatenate(pair_e)
    pair_t_all = np.concatenate(pair_t_list)
    seq_e_all = np.concatenate(seq_e)
    seq_t_all = np.concatenate(seq_t_list)

    pq.write_table(
        pa.table(
            {
                "sid": np.arange(len(pair_e_all), dtype=np.int64),
                "entity": pair_e_all,
                "at": pa.array(pair_t_all, type=pa.timestamp("s", tz="UTC")),
            }
        ),
        pair_anchor_path,
    )
    pq.write_table(
        pa.table(
            {
                "sid": np.arange(len(seq_e_all), dtype=np.int64),
                "entity": seq_e_all,
                "at": pa.array(seq_t_all, type=pa.timestamp("s", tz="UTC")),
            }
        ),
        seq_anchor_path,
    )

    schema = marketplace_schema(emb_dtype=emb_dtype, slim_events=slim_events)
    engine = api.DiskGraphEngine.from_snapshot(
        SimpleNamespace(index_path=str(idx_path), id=None),
        num_threads=int(num_threads),
        random_seed=int(seed),
    )

    p_spec = pair_select_spec(schema, batch_size=pair_over, top_k=top_k, walk_budget=b_walk)
    s_spec = sequence_dataloader_spec(schema, batch_size=b_seq, history_length=seq_len)
    p_anchor = api.AnchorTable(api.Parquet(str(pair_anchor_path)), "entity", "at", sample_id="sid")
    s_anchor = api.AnchorTable(api.Parquet(str(seq_anchor_path)), "entity", "at", sample_id="sid")

    step_records: list[dict[str, Any]] = []
    with ExitStack() as stack:
        p_plan = stack.enter_context(api.prepare(p_spec, None, engine))
        p_task = stack.enter_context(p_plan.materialize(p_anchor))
        p_iter = iter(p_task.batches(batch_size=pair_over, output_format="model", shuffle=False))

        s_plan = stack.enter_context(api.prepare(s_spec, None, engine))
        s_task = stack.enter_context(s_plan.materialize(s_anchor))
        s_iter = iter(s_task.batches(batch_size=b_seq, output_format="model", shuffle=False))

        for step_idx in range(total_steps):
            c_int = int(cutoffs[step_idx])
            p_batch = next(p_iter)
            s_batch = next(s_iter)

            # Deduplicate (prod_id, ts) roots for this step
            lookup: dict[tuple[int, int], int] = {}

            def _idx(pid: int, ts_s: int = c_int) -> int:
                return lookup.setdefault((int(pid), int(ts_s)), len(lookup))

            # Pairs from DiskGraph DrawNeighbors on WalkSample(copurchase)
            q_list, pos_list = [], []
            for q_pk, cands in zip(
                p_batch.metadata["entity_ids"].tolist(),
                p_batch.metadata["candidate_entity_ids"]["cp_pos"],
                strict=True,
            ):
                if cands and len(q_list) < b_pair:
                    q_list.append(_idx(int(q_pk), c_int))
                    pos_list.append(_idx(int(cands[0]), c_int))

            # User history + future from DiskGraph EventSource + EventTimeDelta + DrawRows
            hist_in = s_batch.inputs["history"]
            h_pids = hist_in["prod_id"]["values"].numpy()
            h_ages = hist_in["age"]["values"].numpy()
            h_valid = hist_in["prod_id"]["valid"].numpy()
            b_seq_actual = h_pids.shape[0]
            history = np.full((b_seq_actual, seq_len), -1, dtype=np.int64)
            for row_i in range(b_seq_actual):
                valid_cols = np.flatnonzero(h_valid[row_i])
                for out_j, col_j in enumerate(valid_cols[:seq_len]):
                    ev_pid = int(h_pids[row_i, col_j])
                    ev_ts = max(WINDOW_START, c_int - max(0, int(round(float(h_ages[row_i, col_j])))))
                    history[row_i, out_j] = _idx(ev_pid, ev_ts)

            fut_cands = s_batch.metadata["candidate_entity_ids"]["future"]
            future = np.array(
                [_idx(int(c[0]), c_int) if c else -1 for c in fut_cands],
                dtype=np.int64,
            )

            # Active products for features and random negatives
            n_active = max(1, int(np.searchsorted(prod_t_s, c_int, side="right")))
            feat_pks = prod_ids_s[rng.integers(0, n_active, size=b_feat)]
            neg_pks = prod_ids_s[rng.integers(0, n_active, size=r_neg)]
            feat_idx = np.array([_idx(int(pk), c_int) for pk in feat_pks], dtype=np.int64)
            neg_idx = np.array([_idx(int(pk), c_int) for pk in neg_pks], dtype=np.int64)

            root_pairs = list(lookup.keys())
            n_real = len(root_pairs)
            step_records.append(
                {
                    "cutoff": c_int,
                    "root_pairs": root_pairs,
                    "n_real": n_real,
                    "pair_q": torch.tensor(q_list, dtype=torch.long),
                    "pair_p": torch.tensor(pos_list, dtype=torch.long),
                    "features": torch.from_numpy(feat_idx),
                    "history": torch.from_numpy(history),
                    "future": torch.from_numpy(future),
                    "negatives": torch.from_numpy(neg_idx),
                }
            )

    # Pad every step's root list to a uniform batch_size so Phase 2 streams continuously with prefetch!
    batch_size = max(r["n_real"] for r in step_records)
    all_root_ids: list[np.ndarray] = []
    all_root_ts: list[np.ndarray] = []
    compact_steps: list[dict[str, Any]] = []
    for r in step_records:
        c_int = r["cutoff"]
        r_ids = np.array([p for p, _ in r["root_pairs"]], dtype=np.int64)
        r_ts = np.array([t for _, t in r["root_pairs"]], dtype=np.int64)
        pad_n = batch_size - len(r_ids)
        if pad_n > 0:
            n_active = max(1, int(np.searchsorted(prod_t_s, c_int, side="right")))
            extra_pks = prod_ids_s[rng.integers(0, n_active, size=pad_n)]
            r_ids = np.concatenate([r_ids, extra_pks])
            r_ts = np.concatenate([r_ts, np.full(pad_n, c_int, dtype=np.int64)])
        all_root_ids.append(r_ids)
        all_root_ts.append(r_ts)

        pairs = {"cp": (r["pair_q"], r["pair_p"])}
        hist_only = compute_history_only_mask(
            batch_size, pairs, r["features"], r["future"], r["negatives"]
        )
        compact_steps.append(
            {
                "n_real": int(r["n_real"]),
                "root_ids": torch.from_numpy(r_ids.copy()),
                "root_times": torch.from_numpy(r_ts.copy()),
                "pairs": pairs,
                "features": r["features"],
                "history": r["history"],
                "future": r["future"],
                "negatives": r["negatives"],
                "history_only_mask": hist_only,
            }
        )

    flat_ids = np.concatenate(all_root_ids)
    flat_ts = np.concatenate(all_root_ts)
    pq.write_table(
        pa.table(
            {
                "sid": np.arange(len(flat_ids), dtype=np.int64),
                "entity": flat_ids,
                "at": pa.array(flat_ts, type=pa.timestamp("s", tz="UTC")),
                "split": ["train"] * len(flat_ids),
            }
        ),
        roots_parquet,
    )

    meta = {
        "batch_size": int(batch_size),
        "total_steps": int(total_steps),
        "mean_n_real": float(np.mean([r["n_real"] for r in step_records])),
        "mean_pairs": float(np.mean([len(r["pair_q"]) for r in step_records])),
        "mean_hist_events": float(np.mean([(r["history"] >= 0).sum().item() for r in step_records])),
        "mean_futures": float(np.mean([(r["future"] >= 0).sum().item() for r in step_records])),
        "schedule_build_sec": time.perf_counter() - t0,
        "roots_parquet": str(roots_parquet),
        "steps": compact_steps,
    }
    torch.save(meta, meta_pt)
    return meta


class KumoModeBDataLoader:
    """Real `kumo-pytorch` native DiskGraph v5 split Mode B streaming data loader.

    Supports both:
      - `runtime_mode="local"`: local `Runtime.local()` reading `index_path` directly.
      - `runtime_mode="subprocess"`: disaggregated `Cluster.subprocess(replicas=n_feeders)`
        where feeders own the v5 split index on `feeder_scratch_dir` and the trainer runs
        100% SSD-less (F6 remote snapshot schema resolution against a non-existent local path).
    """

    def __init__(
        self,
        *,
        dataset_dir: str | Path,
        index_path: str | Path,
        feeder_scratch_dir: str | Path,
        schedule_cache_dir: str | Path,
        b_pair: int = 256,
        b_feat: int = 256,
        b_seq: int = 32,
        seq_len: int = 64,
        top_k: int = 50,
        r_neg: int = 256,
        b_walk: int = 4096,
        total_steps: int = 15,
        seed: int = 2026,
        num_threads: int = 8,
        emb_dtype: str = "float32",
        slim_events: bool = False,
        runtime_mode: str = "local",
        n_feeders: int = 1,
        producers_per_feeder: int = 1,
        prefetch: str = "2Gi",
        channels: tuple[str, ...] = ("tcp",),
        ssd_less: bool = True,
        no_graph: bool = False,
        pin_memory: bool = True,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.index_path = Path(index_path)
        self.feeder_scratch_dir = Path(feeder_scratch_dir)
        self.schedule_cache_dir = Path(schedule_cache_dir)
        self.b_pair = int(b_pair)
        self.b_feat = int(b_feat)
        self.b_seq = int(b_seq)
        self.seq_len = int(seq_len)
        self.top_k = int(top_k)
        self.r_neg = int(r_neg)
        self.b_walk = int(b_walk)
        self.total_steps = int(total_steps)
        self.seed = int(seed)
        self.num_threads = int(num_threads)
        self.emb_dtype = emb_dtype
        self.slim_events = bool(slim_events)
        self.runtime_mode = runtime_mode.lower()
        self.n_feeders = int(n_feeders)
        self.producers_per_feeder = int(producers_per_feeder)
        self.prefetch = prefetch
        self.channels = tuple(channels)
        self.ssd_less = bool(ssd_less)
        self.no_graph = bool(no_graph)
        self.pin_memory = bool(pin_memory)

        self._stack = ExitStack()
        self._runtime: Any = None
        self._task: Any = None
        self._batch_iter: Iterator[Any] | None = None
        self._schedule: dict[str, Any] = {}
        self._nonexistent_index: Path | None = None
        self._trainer_empty_scratch: Path | None = None
        self._verified_alignment = False
        self._step_counter = 0

    @property
    def schedule_summary(self) -> dict[str, Any]:
        return {
            "batch_size": self._schedule.get("batch_size"),
            "total_steps": self._schedule.get("total_steps"),
            "mean_n_real": self._schedule.get("mean_n_real"),
            "mean_pairs": self._schedule.get("mean_pairs"),
            "mean_hist_events": self._schedule.get("mean_hist_events"),
            "mean_futures": self._schedule.get("mean_futures"),
            "schedule_build_sec": self._schedule.get("schedule_build_sec"),
        }

    def __enter__(self) -> KumoModeBDataLoader:
        import kumo.settings
        from kumo.pytorch.runtime import Cluster, Runtime

        api = _require_kumo_api()
        kumo.settings.configure(scratch_dir=self.feeder_scratch_dir)

        self._schedule = build_kumo_mode_b_schedule(
            self.dataset_dir,
            self.index_path,
            self.schedule_cache_dir,
            b_pair=self.b_pair,
            b_feat=self.b_feat,
            b_seq=self.b_seq,
            seq_len=self.seq_len,
            top_k=self.top_k,
            r_neg=self.r_neg,
            b_walk=self.b_walk,
            total_steps=self.total_steps,
            seed=self.seed,
            num_threads=self.num_threads,
            emb_dtype=self.emb_dtype,
            slim_events=self.slim_events,
        )
        batch_size = int(self._schedule["batch_size"])
        schema = marketplace_schema(emb_dtype=self.emb_dtype, slim_events=self.slim_events)
        spec = feature_dataloader_spec(schema, batch_size=batch_size, top_k=self.top_k, walk_budget=self.b_walk)
        roots_anchor = api.AnchorTable(
            api.Parquet(self._schedule["roots_parquet"]),
            "entity",
            "at",
            sample_id="sid",
            split="split",
        )

        if self.runtime_mode == "subprocess":
            # Feeders are spawned while scratch_dir points to feeder_scratch_dir (where v5 index lives).
            runtime = Runtime(
                cluster=Cluster.subprocess(replicas=self.n_feeders),
                producers_per_feeder=self.producers_per_feeder,
                prefetch=self.prefetch,
                channels=self.channels,
            )
            runtime.start()
            self._stack.callback(runtime.shutdown)
            self._runtime = runtime

            if self.ssd_less:
                # Switch trainer scratch to a non-existent path & pass non-existent local index path (F6!).
                tag = f"{os.getpid()}_{time.time_ns()}"
                self._trainer_empty_scratch = self.schedule_cache_dir / f"ssd_less_trainer_scratch_{tag}"
                self._nonexistent_index = (
                    self.schedule_cache_dir / f"ssd_less_missing_disk_{tag}" / "indexes" / self.index_path.name
                )
                kumo.settings.configure(scratch_dir=self._trainer_empty_scratch)
                snap_path = str(self._nonexistent_index)
            else:
                snap_path = str(self.index_path)

            self._stack.enter_context(runtime)
            engine = api.DiskGraphEngine.from_snapshot(
                SimpleNamespace(index_path=snap_path, id=None),
                num_threads=self.num_threads,
                random_seed=self.seed,
            )
            plan = self._stack.enter_context(api.prepare(spec, None, engine))
            self._task = self._stack.enter_context(plan.materialize(roots_anchor, fit_split="train"))
            if self.ssd_less:
                assert self._nonexistent_index is not None and not self._nonexistent_index.exists(), (
                    "F6 violation: trainer created/opened local index path"
                )
                assert self._trainer_empty_scratch is not None and not self._trainer_empty_scratch.exists(), (
                    "F6 violation: trainer created local scratch dir"
                )
        else:
            self._runtime = Runtime.local()
            self._stack.enter_context(self._runtime)
            engine = api.DiskGraphEngine.from_snapshot(
                SimpleNamespace(index_path=str(self.index_path), id=None),
                num_threads=self.num_threads,
                random_seed=self.seed,
            )
            plan = self._stack.enter_context(api.prepare(spec, None, engine))
            self._task = self._stack.enter_context(plan.materialize(roots_anchor, fit_split="train"))

        self._open_epoch_stream()
        return self

    def _open_epoch_stream(self) -> None:
        batch_size = int(self._schedule["batch_size"])
        self._batch_iter = iter(
            self._task.batches(
                split="train",
                batch_size=batch_size,
                output_format="model",
                shuffle=False,
            )
        )

    def next_raw_batch(self) -> tuple[Any, int]:
        """Pull next raw `kumo.pytorch` model Batch from local DiskGraph or remote feeders."""
        assert self._batch_iter is not None
        step_idx = self._step_counter % len(self._schedule["steps"])
        try:
            raw = next(self._batch_iter)
        except StopIteration:
            self._open_epoch_stream()
            raw = next(self._batch_iter)
        self._step_counter += 1
        return raw, step_idx

    def decode_raw_batch(self, raw_batch: Any, step_idx: int) -> ModeBBatch:
        """Collate a delivered `kumo.pytorch` Batch into `ModeBBatch` (timed as T_decode)."""
        graph, _ = unpack_kumo_graph(raw_batch.inputs["graph"])
        step_meta = self._schedule["steps"][step_idx]
        if not self._verified_alignment:
            n_real = step_meta["n_real"]
            got_ids = graph["nodes"]["products"]["ids"][:n_real]
            exp_ids = step_meta["root_ids"][:n_real]
            if not torch.equal(got_ids, exp_ids):
                raise AssertionError(
                    f"DiskGraph batch root IDs diverged from Mode B schedule at step {step_idx}!"
                )
            self._verified_alignment = True

        if self.no_graph:
            # Ablation toggle: strip copurchase walk edges while keeping identical node features & pairs
            graph = {
                "nodes": graph["nodes"],
                "edges": {
                    "cp.products": {
                        "index": torch.empty((2, 0), dtype=torch.long),
                        "score": torch.empty((0,), dtype=torch.float32),
                        "rank": torch.empty((0,), dtype=torch.long),
                    }
                },
            }

        batch = ModeBBatch(
            root_ids=step_meta["root_ids"],
            root_times=step_meta["root_times"],
            graph=graph,
            pairs=step_meta["pairs"],
            features=step_meta["features"],
            history=step_meta["history"],
            future=step_meta["future"],
            negatives=step_meta["negatives"],
            history_only_mask=step_meta["history_only_mask"],
        )
        return batch.pin_memory() if (self.pin_memory and torch.cuda.is_available()) else batch

    def get_runtime_stats(self) -> dict[str, Any]:
        """Return delivery stats (`F23` torch.load decode_seconds, bytes/batch, credits, F6 check)."""
        out: dict[str, Any] = {
            "runtime_mode": self.runtime_mode,
            "n_feeders": self.n_feeders if self.runtime_mode == "subprocess" else 0,
            "producers_per_feeder": self.producers_per_feeder if self.runtime_mode == "subprocess" else 0,
            "channels": list(self.channels) if self.runtime_mode == "subprocess" else ["local"],
            "ssd_less_verified": bool(
                self.runtime_mode == "subprocess"
                and self.ssd_less
                and self._nonexistent_index is not None
                and not self._nonexistent_index.exists()
                and self._trainer_empty_scratch is not None
                and not (self._trainer_empty_scratch / "indexes").exists()
            ),
        }
        if self._runtime is not None and hasattr(self._runtime, "stats"):
            st = self._runtime.stats
            pipes = st.pipes
            batches = int(pipes.batches)
            total_bytes = int(pipes.bytes)
            decode_s = float(pipes.decode_seconds)
            out.update(
                {
                    "wire_batches": batches,
                    "wire_total_bytes": total_bytes,
                    "wire_mb_per_batch": (total_bytes / max(batches, 1)) / 1e6 if batches else 0.0,
                    "wire_decode_total_sec": decode_s,
                    "wire_decode_ms_per_batch": (decode_s * 1e3 / max(batches, 1)) if batches else 0.0,
                    "credits_granted": int(st.credits),
                    "streams_opened": int(st.streams),
                }
            )
        return out

    def save_artifact(self, out_dir: str | Path) -> Path:
        """Persist this loader's `kumo.pytorch` Task `Artifact` (contract + fitted state) for `inference=True`."""
        if self._task is None:
            raise RuntimeError("KumoModeBDataLoader must be active inside `with loader:` before saving artifact")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._task.to_artifact().save(out)
        return out

    def close_stream(self) -> None:
        """Close active batch iterator so Stream.close() flushes PipeStats into Runtime.stats."""
        if self._batch_iter is not None and hasattr(self._batch_iter, "close"):
            try:
                self._batch_iter.close()
            except Exception:
                pass
        self._batch_iter = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close_stream()
        self._stack.close()
        import kumo.settings

        kumo.settings.configure(scratch_dir=self.feeder_scratch_dir)


# ===========================================================================
# PATH 2: Standalone Parquet/DuckDB Fast-Sanity Loader (Unit-Test / Dev Fallback)
# ===========================================================================
class ParquetModeBSanityLoader:
    """Direct PyArrow/NumPy Parquet sanity loader for `/mnt/localssd/marketplace-gen/data/{smoke,dev}`.

    Explicitly separated from the `kumo.pytorch` DiskGraph contract path above. Hydrates real
    CLIP `img_emb[512]`, `txt_emb[256]`, point-in-time `copurchase` top-k neighborhoods,
    chronological user `events` histories + 7-day future targets, and deduplicated Mode B roots.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        b_pair: int = 256,
        b_feat: int = 256,
        b_seq: int = 64,
        seq_len: int = 64,
        top_k: int = 50,
        r_neg: int = 256,
        max_products: int | None = None,
        seed: int = 2026,
        rank: int = 0,
        world_size: int = 1,
        emb_dtype: str = "float32",
        pin_memory: bool = True,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.b_pair = int(b_pair)
        self.b_feat = int(b_feat)
        self.b_seq = int(b_seq)
        self.seq_len = int(seq_len)
        self.top_k = int(top_k)
        self.r_neg = int(r_neg)
        self.emb_dtype = emb_dtype
        self.pin_memory = bool(pin_memory)
        self.rng = np.random.default_rng(seed + rank * 7919)
        self.rank = int(rank)
        self.world_size = int(world_size)

        self._load_tables(max_products=max_products)

    def _load_tables(self, *, max_products: int | None) -> None:
        # 1. Load products (img_emb[512], txt_emb[256], created_at, category_id)
        prod_files = sorted((self.dataset_dir / "products").glob("*.parquet"))
        if not prod_files:
            raise FileNotFoundError(f"No product parquet files found under {self.dataset_dir / 'products'}")
        ptables = []
        loaded = 0
        for pf in prod_files:
            t = pq.read_table(pf, columns=["prod_id", "created_at", "category_id", "img_emb", "txt_emb"])
            ptables.append(t)
            loaded += t.num_rows
            if max_products is not None and loaded >= max_products:
                break
        prod = pa.concat_tables(ptables)
        if max_products is not None and prod.num_rows > max_products:
            prod = prod.slice(0, max_products)

        self.prod_ids = prod["prod_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        self.n_products = len(self.prod_ids)
        self.prod_created_at = prod["created_at"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False)
        self.prod_cat = prod["category_id"].to_numpy(zero_copy_only=False).astype(np.int64)

        img_col = prod["img_emb"].combine_chunks()
        txt_col = prod["txt_emb"].combine_chunks()
        np_emb_dt = np.float16 if self.emb_dtype == "float16" else np.float32
        self.img_emb = img_col.values.to_numpy(zero_copy_only=False).astype(np_emb_dt).reshape(self.n_products, IMG_EMB_DIM)
        self.txt_emb = txt_col.values.to_numpy(zero_copy_only=False).astype(np_emb_dt).reshape(self.n_products, TXT_EMB_DIM)

        # Fast contiguous ID lookup via sorted prod_ids
        order = np.argsort(self.prod_ids)
        self._sorted_prod_ids = self.prod_ids[order]
        self._sorted_prod_pos = order.astype(np.int64)

        # 2. Load copurchase CSR (restricting to loaded products)
        cp_files = sorted((self.dataset_dir / "copurchase").glob("*.parquet"))
        src_list, dst_list, cnt_list = [], [], []
        for cf in cp_files[: len(ptables)]:
            ct = pq.read_table(cf, columns=["src_prod_id", "dst_prod_id", "co_count"])
            s = self._map_prod_ids(ct["src_prod_id"].to_numpy(zero_copy_only=False))
            d = self._map_prod_ids(ct["dst_prod_id"].to_numpy(zero_copy_only=False))
            ok = (s >= 0) & (d >= 0) & (s != d)
            if ok.any():
                c = ct["co_count"].to_numpy(zero_copy_only=False).astype(np.float32)[ok]
                src_list.append(s[ok])
                dst_list.append(d[ok])
                cnt_list.append(c)

        if src_list:
            all_s = np.concatenate(src_list)
            all_d = np.concatenate(dst_list)
            all_c = np.concatenate(cnt_list)
            # Symmetric undirected adjacency
            sym_s = np.concatenate([all_s, all_d])
            sym_d = np.concatenate([all_d, all_s])
            sym_w = np.concatenate([all_c, all_c])
            e_ord = np.lexsort((-sym_w, sym_s))
            sym_s, sym_d, sym_w = sym_s[e_ord], sym_d[e_ord], sym_w[e_ord]
            deg = np.bincount(sym_s, minlength=self.n_products).astype(np.int64)
            indptr = np.zeros(self.n_products + 1, dtype=np.int64)
            np.cumsum(deg, out=indptr[1:])
            self.cp_indptr = indptr
            self.cp_indices = sym_d.astype(np.int64)
            self.cp_weights = sym_w.astype(np.float32)
            self.prod_degree = deg
        else:
            self.cp_indptr = np.zeros(self.n_products + 1, dtype=np.int64)
            self.cp_indices = np.empty(0, dtype=np.int64)
            self.cp_weights = np.empty(0, dtype=np.float32)
            self.prod_degree = np.zeros(self.n_products, dtype=np.int64)

        self.non_isolated_prods = np.where(self.prod_degree > 0)[0]
        if len(self.non_isolated_prods) == 0:
            self.non_isolated_prods = np.arange(self.n_products, dtype=np.int64)

        # 3. Load chronological user event sequences (bounded to first shards matching loaded products)
        ev_files = sorted((self.dataset_dir / "events").glob("*.parquet"))
        u_list, p_list, t_list = [], [], []
        max_ev_rows = 2_000_000
        seen_ev = 0
        for ef in ev_files[: len(ptables)]:
            et = pq.read_table(ef, columns=["user_id", "prod_id", "ts"])
            if et.num_rows + seen_ev > max_ev_rows:
                et = et.slice(0, max(0, max_ev_rows - seen_ev))
            if et.num_rows == 0:
                break
            p_pos = self._map_prod_ids(et["prod_id"].to_numpy(zero_copy_only=False))
            ok = p_pos >= 0
            if ok.any():
                u_list.append(et["user_id"].to_numpy(zero_copy_only=False)[ok])
                p_list.append(p_pos[ok])
                t_list.append(et["ts"].cast(pa.timestamp("s", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False)[ok])
            seen_ev += et.num_rows
            if seen_ev >= max_ev_rows:
                break

        if u_list:
            ev_u = np.concatenate(u_list)
            ev_p = np.concatenate(p_list)
            ev_t = np.concatenate(t_list)
            ord_ut = np.lexsort((ev_t, ev_u))
            ev_u, ev_p, ev_t = ev_u[ord_ut], ev_p[ord_ut], ev_t[ord_ut]
            uniq_u, u_starts, u_counts = np.unique(ev_u, return_index=True, return_counts=True)
            valid_u = u_counts >= 3
            self.seq_user_starts = u_starts[valid_u]
            self.seq_user_counts = u_counts[valid_u]
            self.ev_prod = ev_p
            self.ev_ts = ev_t
        else:
            self.seq_user_starts = np.empty(0, dtype=np.int64)
            self.seq_user_counts = np.empty(0, dtype=np.int64)
            self.ev_prod = np.empty(0, dtype=np.int64)
            self.ev_ts = np.empty(0, dtype=np.int64)

    def _map_prod_ids(self, raw_ids: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self._sorted_prod_ids, raw_ids)
        in_bounds = idx < len(self._sorted_prod_ids)
        out = np.full(len(raw_ids), -1, dtype=np.int64)
        valid = np.zeros(len(raw_ids), dtype=bool)
        valid[in_bounds] = self._sorted_prod_ids[idx[in_bounds]] == raw_ids[in_bounds]
        out[valid] = self._sorted_prod_pos[idx[valid]]
        return out

    def sample_batch(self) -> ModeBBatch:
        """Assemble one deduplicated Mode B batch from real marketplace Parquet tensors."""
        rng = self.rng
        cutoff = int(rng.integers(WINDOW_START + 60 * DAY, WINDOW_START + 330 * DAY))

        # 1. Sample pair queries + copurchase positives
        q_pos = rng.choice(self.non_isolated_prods, size=self.b_pair, replace=True)
        p_pos = np.empty(self.b_pair, dtype=np.int64)
        for i, q in enumerate(q_pos):
            s0, s1 = int(self.cp_indptr[q]), int(self.cp_indptr[q + 1])
            if s1 > s0:
                pick = int(rng.integers(s0, min(s1, s0 + self.top_k)))
                p_pos[i] = self.cp_indices[pick]
            else:
                p_pos[i] = (q + 1) % self.n_products

        # 2. Sample feature roots & random negatives
        feat_pos = rng.integers(0, self.n_products, size=self.b_feat, dtype=np.int64)
        neg_pos = rng.integers(0, self.n_products, size=self.r_neg, dtype=np.int64)

        # 3. Sample chronological user histories & future targets
        hist_pos = np.full((self.b_seq, self.seq_len), -1, dtype=np.int64)
        fut_pos = np.full((self.b_seq,), -1, dtype=np.int64)
        if len(self.seq_user_starts) > 0:
            u_picks = rng.integers(0, len(self.seq_user_starts), size=self.b_seq)
            for row, ui in enumerate(u_picks):
                st = int(self.seq_user_starts[ui])
                cnt = int(self.seq_user_counts[ui])
                # Choose a split point inside the user's chronological timeline
                split_k = int(rng.integers(2, cnt))
                h_start = max(0, split_k - self.seq_len)
                h_slice = self.ev_prod[st + h_start : st + split_k]
                hist_pos[row, : len(h_slice)] = h_slice
                # Future target within 7 days after split timestamp
                t_cut = int(self.ev_ts[st + split_k - 1])
                fut_candidates = self.ev_prod[st + split_k : st + cnt]
                fut_times = self.ev_ts[st + split_k : st + cnt]
                in_win = fut_times <= t_cut + FUTURE_WINDOW_SECONDS
                if in_win.any():
                    fut_pos[row] = int(fut_candidates[in_win][0])
                elif len(fut_candidates) > 0:
                    fut_pos[row] = int(fut_candidates[0])

        # 4. Deduplicate all root positions in this batch
        valid_hist = hist_pos[hist_pos >= 0]
        valid_fut = fut_pos[fut_pos >= 0]
        all_root_pos = np.unique(np.concatenate([q_pos, p_pos, feat_pos, neg_pos, valid_hist, valid_fut]))
        n_roots = len(all_root_pos)

        def _to_root_idx(arr: np.ndarray) -> np.ndarray:
            return np.searchsorted(all_root_pos, arr).astype(np.int64)

        pair_q_idx = torch.from_numpy(_to_root_idx(q_pos))
        pair_p_idx = torch.from_numpy(_to_root_idx(p_pos))
        feat_idx = torch.from_numpy(_to_root_idx(feat_pos))
        neg_idx = torch.from_numpy(_to_root_idx(neg_pos))

        hist_idx = np.full_like(hist_pos, -1)
        h_mask = hist_pos >= 0
        hist_idx[h_mask] = _to_root_idx(hist_pos[h_mask])
        fut_idx = np.full_like(fut_pos, -1)
        f_mask = fut_pos >= 0
        fut_idx[f_mask] = _to_root_idx(fut_pos[f_mask])

        # 5. Hydrate top-k copurchase neighbors for each deduplicated root (already sorted descending by weight)
        e_src_list, e_dst_pos_list, e_score_list, e_rank_list = [], [], [], []
        for r_i, p_idx in enumerate(all_root_pos):
            s0 = int(self.cp_indptr[p_idx])
            s1 = min(int(self.cp_indptr[p_idx + 1]), s0 + self.top_k)
            if s1 > s0:
                k = s1 - s0
                e_src_list.append(np.full(k, r_i, dtype=np.int64))
                e_dst_pos_list.append(self.cp_indices[s0:s1])
                e_score_list.append(self.cp_weights[s0:s1])
                e_rank_list.append(np.arange(k, dtype=np.int64))

        if e_src_list:
            e_src = np.concatenate(e_src_list)
            e_dst_pos = np.concatenate(e_dst_pos_list)
            e_score = np.concatenate(e_score_list)
            e_rank = np.concatenate(e_rank_list)
            uniq_nbr_pos = np.setdiff1d(np.unique(e_dst_pos), all_root_pos, assume_unique=True)
            all_node_pos = np.concatenate([all_root_pos, uniq_nbr_pos])
            # Map destination product positions -> node indices [0..N_nodes)
            pos_ord = np.argsort(all_node_pos)
            sorted_pos = all_node_pos[pos_ord]
            e_dst_node = pos_ord[np.searchsorted(sorted_pos, e_dst_pos)].astype(np.int64)
            edge_index = torch.from_numpy(np.stack([e_src, e_dst_node], axis=0))
            edge_score = torch.from_numpy(e_score)
            edge_rank = torch.from_numpy(e_rank)
        else:
            all_node_pos = all_root_pos
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_score = torch.empty((0,), dtype=torch.float32)
            edge_rank = torch.empty((0,), dtype=torch.long)

        graph = {
            "nodes": {
                "products": {
                    "ids": torch.from_numpy(self.prod_ids[all_node_pos].copy()),
                    "features": {
                        "img_emb": {"values": torch.from_numpy(self.img_emb[all_node_pos].copy())},
                        "txt_emb": {"values": torch.from_numpy(self.txt_emb[all_node_pos].copy())},
                        "degree": {"values": torch.from_numpy(self.prod_degree[all_node_pos].copy())},
                    },
                }
            },
            "edges": {"cp.products": {"index": edge_index, "score": edge_score, "rank": edge_rank}},
        }

        pairs = {"cp": (pair_q_idx, pair_p_idx)}
        hist_t = torch.from_numpy(hist_idx)
        fut_t = torch.from_numpy(fut_idx)
        hist_only = compute_history_only_mask(n_roots, pairs, feat_idx, fut_t, neg_idx)

        batch = ModeBBatch(
            root_ids=torch.from_numpy(self.prod_ids[all_root_pos].copy()),
            root_times=torch.full((n_roots,), cutoff, dtype=torch.long),
            graph=graph,
            pairs=pairs,
            features=feat_idx,
            history=hist_t,
            future=fut_t,
            negatives=neg_idx,
            history_only_mask=hist_only,
        )
        return batch.pin_memory() if (self.pin_memory and torch.cuda.is_available()) else batch

    def __iter__(self) -> Iterator[ModeBBatch]:
        while True:
            yield self.sample_batch()


def make_synthetic_mode_b_batch(
    *,
    b_pair: int = 128,
    b_feat: int = 128,
    b_seq: int = 32,
    seq_len: int = 32,
    top_k: int = 16,
    r_neg: int = 128,
    n_roots: int = 512,
    empty_future: bool = False,
    padding_frac: float = 0.0,
    emb_dtype: str = "float32",
    include_rank: bool = True,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> ModeBBatch:
    """Zero-I/O synthetic Mode B batch for deterministic unit tests and GPU microbenchmarks."""
    g = torch.Generator().manual_seed(seed)
    n_nodes = n_roots + min(n_roots * 2, 1024)
    ids = torch.arange(10_000, 10_000 + n_nodes, dtype=torch.long)
    t_emb_dt = torch.float16 if emb_dtype == "float16" else torch.float32
    img = F.normalize(torch.randn(n_nodes, IMG_EMB_DIM, generator=g), dim=1).to(t_emb_dt)
    txt = F.normalize(torch.randn(n_nodes, TXT_EMB_DIM, generator=g), dim=1).to(t_emb_dt)
    deg = torch.randint(1, 500, (n_nodes,), generator=g)

    src = torch.arange(n_roots, dtype=torch.long).repeat_interleave(top_k)
    dst = torch.randint(0, n_nodes, (n_roots * top_k,), generator=g)
    # Generate per-root descending scores so 0-based `rank` matches exact descending score order.
    raw_score = torch.rand(n_roots, top_k, generator=g) * 10.0 + 0.1
    score_sorted, _ = torch.sort(raw_score, dim=1, descending=True)
    score = score_sorted.reshape(-1)
    rank = torch.arange(top_k, dtype=torch.long).repeat(n_roots)

    pair_q = torch.randint(0, n_roots, (b_pair,), generator=g)
    pair_p = (pair_q + torch.randint(1, max(2, n_roots - 1), (b_pair,), generator=g)) % n_roots
    features = torch.randint(0, n_roots, (b_feat,), generator=g)
    negatives = torch.randint(0, n_roots, (r_neg,), generator=g)

    history = torch.randint(0, n_roots, (b_seq, seq_len), generator=g)
    # Right-pad varying prefix lengths
    for i in range(b_seq):
        valid_len = max(2, seq_len - (i % max(1, seq_len // 2)))
        history[i, valid_len:] = -1
    future = (
        torch.full((b_seq,), -1, dtype=torch.long)
        if empty_future
        else torch.randint(0, n_roots, (b_seq,), generator=g)
    )

    pair_pad = None
    feat_pad = None
    seq_pad = None
    if padding_frac > 0.0:
        pair_pad = {"cp": torch.rand(b_pair, generator=g) < padding_frac}
        feat_pad = torch.rand(b_feat, generator=g) < padding_frac
        seq_pad = torch.rand(b_seq, generator=g) < padding_frac

    pairs = {"cp": (pair_q, pair_p)}
    hist_only = compute_history_only_mask(n_roots, pairs, features, future, negatives)
    cp_edge_dict: dict[str, torch.Tensor] = {"index": torch.stack([src, dst], dim=0), "score": score}
    if include_rank:
        cp_edge_dict["rank"] = rank
    graph = {
        "nodes": {
            "products": {
                "ids": ids,
                "features": {
                    "img_emb": {"values": img},
                    "txt_emb": {"values": txt},
                    "degree": {"values": deg},
                },
            }
        },
        "edges": {"cp.products": cp_edge_dict},
    }
    batch = ModeBBatch(
        root_ids=ids[:n_roots],
        root_times=torch.full((n_roots,), WINDOW_START + 180 * DAY, dtype=torch.long),
        graph=graph,
        pairs=pairs,
        features=features,
        history=history,
        future=future,
        negatives=negatives,
        pair_is_padding=pair_pad,
        feature_is_padding=feat_pad,
        sequence_is_padding=seq_pad,
        history_only_mask=hist_only,
    )
    return batch.to(device, non_blocking=False)

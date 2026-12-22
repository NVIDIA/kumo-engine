# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Derive graph schema from a DiskGraph index's ``index_metadata.json``.

The metadata file is written by ``diskgraph-ingest`` and always lives at
``{index_path}/index_metadata.json``.  This module extracts table names,
primary keys, foreign-key specs, and normalised edge types — everything
that ``compare_model_quality.py`` (and future callers) need without
hard-coding dataset-specific constants.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

INDEX_METADATA_FILENAME = "index_metadata.json"
INDEX_METADATA_V2_FILENAME = "index_metadata.v2.json"
_V2_SHARED_METADATA_FIELDS = (
    "index_build_id",
    "timestamp_unit",
    "required_features",
)

EdgeType = Tuple[str, str, str]


def _read_json_object(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in DiskGraph metadata {path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"DiskGraph metadata {path} must contain a JSON object, "
            f"got {type(data).__name__}"
        )
    return data


def _is_v2_stub(meta: dict[str, Any]) -> bool:
    return (
        meta.get("format_version") == 2
        and meta.get("metadata_file") == INDEX_METADATA_V2_FILENAME
    )


def _validate_and_load_index_metadata(
    index_path: str | Path,
) -> tuple[Path, dict[str, Any] | None]:
    """Validate ``index_metadata.json`` and ``index_metadata.v2.json`` pairing.

    Fails closed on orphan v2 files, missing v2 companions, malformed v2 stubs,
    or mismatches between shared stub/v2 fields (``index_build_id``,
    ``timestamp_unit``, ``required_features``).
    """
    root = Path(index_path)
    v1 = root / INDEX_METADATA_FILENAME
    v2 = root / INDEX_METADATA_V2_FILENAME

    try:
        v1_meta = _read_json_object(v1)
    except FileNotFoundError:
        if v2.is_file():
            raise ValueError(
                f"Orphan {INDEX_METADATA_V2_FILENAME} at {v2}: "
                f"missing matching v2 stub {v1}"
            ) from None
        return v1, None

    format_version = v1_meta.get("format_version")
    metadata_file = v1_meta.get("metadata_file")
    if not _is_v2_stub(v1_meta):
        if format_version == 2 or metadata_file is not None:
            raise ValueError(
                f"Malformed v2 metadata stub at {v1}: expected "
                f"format_version=2 and metadata_file={INDEX_METADATA_V2_FILENAME!r}, "
                f"got format_version={format_version!r}, "
                f"metadata_file={metadata_file!r}"
            )
        if v2.is_file():
            raise ValueError(
                f"Orphan {INDEX_METADATA_V2_FILENAME} at {v2}: "
                f"{v1} is not a matching v2 metadata stub"
            )
        return v1, v1_meta

    try:
        v2_meta = _read_json_object(v2)
    except FileNotFoundError:
        raise ValueError(
            f"v2 metadata stub at {v1} references missing companion {v2}"
        ) from None
    for field_name in _V2_SHARED_METADATA_FIELDS:
        stub_val = v1_meta.get(field_name)
        v2_val = v2_meta.get(field_name)
        if field_name == "required_features":
            if stub_val is not None and not isinstance(stub_val, list):
                raise ValueError(
                    f"Malformed 'required_features' in {v1}: expected list"
                )
            if v2_val is not None and not isinstance(v2_val, list):
                raise ValueError(
                    f"Malformed 'required_features' in {v2}: expected list"
                )
            stub_cmp = [] if stub_val is None else stub_val
            v2_cmp = [] if v2_val is None else v2_val
        else:
            stub_cmp = stub_val
            v2_cmp = v2_val
        if stub_cmp != v2_cmp:
            raise ValueError(
                f"Inconsistent DiskGraph v2 metadata between {v1} and {v2} "
                f"for {field_name!r}: stub has {stub_val!r}, v2 has {v2_val!r}"
            )
    return v2, v2_meta


def resolve_index_metadata_path(index_path: str | Path) -> Path:
    """Resolve the authoritative DiskGraph index metadata file under ``index_path``.

    Versioned DiskGraph indexes write full ``DatasetMetadata`` to
    ``index_metadata.v2.json`` and leave a fail-closed v2 stub in
    ``index_metadata.json``. Validates v2 stub/companion consistency and raises
    ``ValueError`` on missing companions, orphan v2 files, or field mismatches.
    """
    meta_path, _ = _validate_and_load_index_metadata(index_path)
    return meta_path


def read_index_metadata_dict(index_path: str | Path) -> dict[str, Any]:
    """Read and validate the authoritative DiskGraph index metadata JSON dict."""
    meta_path, meta = _validate_and_load_index_metadata(index_path)
    if meta is None:
        raise FileNotFoundError(
            f"No DiskGraph index metadata found at {meta_path}"
        )
    return meta


@dataclass
class DiskgraphSchema:
    """Graph schema derived from a diskgraph index."""

    table_names: List[str]
    """Sorted node-type names (e.g. ``["account", "card", ...]``)."""

    pkey_dict: Dict[str, str]
    """``{table_name: pk_column}``."""

    fk_specs: List[Tuple[str, str]]
    """``[("src.fk_col", "dst.pk_col"), ...]`` — one per forward FK edge."""

    raw_edge_types: List[EdgeType]
    """All raw edge types as stored in index metadata."""

    edge_types: List[EdgeType]
    """All edge types (forward + reverse) in short normalised form."""

    edge_type_remap: Dict[EdgeType, EdgeType]
    """``{raw_diskgraph_tuple: normalised_tuple}`` for edges that changed."""

    node_types: List[str] = field(default_factory=list)
    """Alias of *table_names* (for call-sites that expect this name)."""

    num_nodes_dict: dict[str, int] = field(default_factory=dict)
    """Physical node counts by table, including sparse node-ID ranges."""

    def get_foreign_keys(self, table_name: str) -> list[tuple[str, str]]:
        """Return forward foreign keys as column and destination-table pairs.

        Args:
            table_name: Source table whose outgoing foreign keys are requested.

        Returns:
            Parsed forward keys, excluding generated reverse edges and
            unrecognized relations.
            Unknown tables return an empty list.
        """
        foreign_keys = []
        for foreign_key, primary_key in self.fk_specs:
            source_table, column = foreign_key.rsplit(".", 1)
            if source_table == table_name:
                foreign_keys.append((column, primary_key.rsplit(".", 1)[0]))
        return foreign_keys


def _parse_fk_relation(
    name: str,
    src_type: str,
    dst_type: str,
) -> Tuple[Optional[str], Optional[str]]:
    """Extract FK / PK column names from a diskgraph relation name.

    Expected convention: ``{src_type}_{fk_col}_to_{dst_type}_{pk_col}``.

    Returns ``(fk_col, pk_col)`` on success, ``(None, None)`` on failure.
    """
    prefix = f"{src_type}_"
    sep = f"_to_{dst_type}_"

    if not name.startswith(prefix):
        return None, None

    rest = name[len(prefix):]
    idx = rest.find(sep)
    if idx < 0:
        return None, None

    fk_col = rest[:idx]
    pk_col = rest[idx + len(sep):]

    if not fk_col or not pk_col:
        return None, None

    return fk_col, pk_col


def normalize_diskgraph_edge_type(
    src_type: str,
    rel_name: str,
    dst_type: str,
) -> EdgeType:
    """Convert DiskGraph FK relation names to Kumo edge type names."""
    raw_et: EdgeType = (src_type, rel_name, dst_type)

    if rel_name.endswith("_reverse"):
        fwd_name = rel_name[:-len("_reverse")]
        fwd_src = dst_type
        fwd_dst = src_type
        fk_col, _pk_col = _parse_fk_relation(fwd_name, fwd_src, fwd_dst)
        if fk_col is not None:
            return (src_type, f"rev_{fk_col}", dst_type)
        return raw_et

    fk_col, pk_col = _parse_fk_relation(rel_name, src_type, dst_type)
    if fk_col is not None and pk_col is not None:
        return (src_type, fk_col, dst_type)
    return raw_et


def load_diskgraph_schema(index_path: str) -> DiskgraphSchema:
    """Read index metadata and derive a full :class:`DiskgraphSchema`.

    Parameters
    ----------
    index_path:
        Path to a diskgraph index directory (must contain
        ``index_metadata.v2.json`` or ``index_metadata.json``).

    Raises
    ------
    FileNotFoundError
        If neither metadata file exists.
    """
    meta = read_index_metadata_dict(index_path)

    # -- node types / primary keys -----------------------------------------
    table_names: List[str] = []
    pkey_dict: Dict[str, str] = {}
    num_nodes_dict: dict[str, int] = {}
    for nt in meta.get("node_types", []):
        name = nt["name"]
        table_names.append(name)
        max_id = nt.get("max_id")
        num_nodes_dict[name] = (
            max_id + 1 if isinstance(max_id, int) and max_id >= 0 else 0
        )
        pk_map = nt.get("primary_key_map")
        if pk_map:
            pkey_dict[name] = pk_map["column"]
    table_names.sort()

    # -- edge relations ----------------------------------------------------
    fk_specs: List[Tuple[str, str]] = []
    raw_edge_types: List[EdgeType] = []
    edge_types: List[EdgeType] = []
    edge_type_remap: Dict[EdgeType, EdgeType] = {}

    for rel in meta.get("edge_relations", []):
        rel_name: str = rel["name"]
        src_type: str = rel["src_type"]
        dst_type: str = rel["dst_type"]
        raw_et: EdgeType = (src_type, rel_name, dst_type)
        raw_edge_types.append(raw_et)

        if rel_name.endswith("_reverse"):
            # Reverse edge — derive short name from the forward name.
            fwd_name = rel_name[:-len("_reverse")]
            fwd_src = dst_type  # forward's src == reverse's dst
            fwd_dst = src_type  # forward's dst == reverse's src
            fk_col, _pk_col = _parse_fk_relation(fwd_name, fwd_src, fwd_dst)
            if fk_col is not None:
                norm_et: EdgeType = (src_type, f"rev_{fk_col}", dst_type)
            else:
                norm_et = raw_et
        else:
            # Forward edge — parse FK / PK columns.
            fk_col, pk_col = _parse_fk_relation(rel_name, src_type, dst_type)
            if fk_col is not None and pk_col is not None:
                fk_specs.append(
                    (f"{src_type}.{fk_col}", f"{dst_type}.{pk_col}"))
                norm_et = (src_type, fk_col, dst_type)
            else:
                norm_et = raw_et

        edge_types.append(norm_et)
        if raw_et != norm_et:
            edge_type_remap[raw_et] = norm_et

    return DiskgraphSchema(
        table_names=table_names,
        pkey_dict=pkey_dict,
        fk_specs=fk_specs,
        raw_edge_types=raw_edge_types,
        edge_types=edge_types,
        edge_type_remap=edge_type_remap,
        node_types=list(table_names),
        num_nodes_dict=num_nodes_dict,
    )

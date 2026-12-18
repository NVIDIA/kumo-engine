# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

AUDIT_ROLES = {
    "key": "key",
    "column": "column",
    "old_value": "old_value",
    "new_value": "new_value",
    "changed_at": "changed_at",
}


def snapshots_to_audit(snapshots, key, out_dir):
    ordered = sorted(snapshots, key=lambda item: item[1], reverse=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    newer_path, newer_time = ordered[0]
    newer = _read_snapshot(newer_path, key)
    time_type = pa.array([newer_time]).type
    seen = newer[key]
    base = pq.ParquetWriter(out_dir / "base.parquet", newer.schema)
    base.write_table(newer)
    audit_schema = _audit_schema(newer.schema.field(key).type, time_type)
    audit = pq.ParquetWriter(out_dir / "audit.parquet", audit_schema)
    base_rows, audit_rows, deleted_keys = newer.num_rows, 0, 0
    for older_path, older_time in ordered[1:]:
        older = _read_snapshot(older_path, key)
        if set(older.column_names) != set(newer.column_names):
            raise ValueError(
                f"snapshot {older_path} has columns {sorted(older.column_names)}, "
                f"but snapshot {newer_path} has columns {sorted(newer.column_names)}"
            )
        older = older.select(newer.column_names).cast(newer.schema)
        position = pc.index_in(newer[key], value_set=older[key])
        common = pc.is_valid(position)
        changes = _changes(
            older.take(pc.drop_null(position)),
            newer.filter(common),
            key,
            pa.scalar(newer_time, time_type),
        )
        audit.write_table(changes)
        audit_rows += changes.num_rows
        gone = older.filter(pc.invert(pc.is_in(older[key], value_set=newer[key])))
        back = pc.is_in(gone[key], value_set=seen)
        if pc.any(back).as_py():
            first = pc.filter(gone[key], back)[0].as_py()
            raise ValueError(
                f"key {first!r} is missing from snapshot {newer_path} but comes back in a "
                "newer snapshot; key deletes and inserts are not supported"
            )
        base.write_table(gone)
        base_rows += gone.num_rows
        deleted_keys += gone.num_rows
        seen = pa.chunked_array(seen.chunks + gone[key].chunks, seen.type)
        newer, newer_path, newer_time = older, older_path, older_time
    base.close()
    audit.close()
    return _result(out_dir, {
        "snapshots": len(ordered),
        "base_rows": base_rows,
        "audit_rows": audit_rows,
        "deleted_keys": deleted_keys,
    })


def scd2_to_audit(paths, key, valid_from, valid_to, out_dir, ignore_columns=()):
    table = pa.concat_tables([pq.read_table(path) for path in paths]).combine_chunks()
    versions = table.num_rows
    table = table.take(pc.sort_indices(table, [(key, "ascending"), (valid_from, "ascending")]))
    same_key, _, _ = _neighbours(table, key, valid_from, valid_to)
    starts = table[valid_from].combine_chunks()
    repeated = pc.and_(same_key, pc.equal(starts[1:], starts[:-1]))
    duplicates = pc.sum(repeated).as_py() or 0
    if duplicates:
        logger.warning(
            "%d SCD type 2 rows share a key and the same valid_from with a later row; "
            "the later row is kept", duplicates,
        )
        table = table.filter(pa.concat_arrays([pc.invert(repeated), pa.array([True])]))
    same_key, ends, next_starts = _neighbours(table, key, valid_from, valid_to)
    gap = pc.and_(same_key, pc.fill_null(pc.less(ends, next_starts), False))
    if pc.any(gap).as_py():
        first = pc.filter(table[key][:-1], gap)[0].as_py()
        raise ValueError(
            f"key {first!r} has a gap between two SCD type 2 versions; "
            "key deletes and inserts are not supported"
        )
    overlap = pc.and_(same_key, pc.or_kleene(pc.is_null(ends), pc.greater(ends, next_starts)))
    overlaps = pc.sum(overlap).as_py() or 0
    if overlaps:
        first = pc.filter(table[key][:-1], overlap)[0].as_py()
        logger.warning(
            "%d SCD type 2 versions overlap the next version of their key, first key %r; "
            "each change is taken at the valid_from of the next version", overlaps, first,
        )
    values = table.drop_columns([valid_from, valid_to, *ignore_columns])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last = pa.concat_arrays([pc.invert(same_key), pa.array([True])])
    base = values.filter(last)
    pq.write_table(base, out_dir / "base.parquet")
    changes = _changes(
        values.slice(0, values.num_rows - 1).filter(same_key),
        values.slice(1).filter(same_key),
        key,
        pc.filter(next_starts, same_key),
    )
    pq.write_table(changes, out_dir / "audit.parquet")
    return _result(out_dir, {
        "versions": versions,
        "base_rows": base.num_rows,
        "audit_rows": changes.num_rows,
        "overlaps": overlaps,
        "duplicates": duplicates,
    })


def _read_snapshot(path, key):
    table = pq.read_table(path).combine_chunks()
    if pc.count_distinct(table[key]).as_py() != table.num_rows:
        raise ValueError(f"snapshot {path} has a duplicate key in column {key!r}")
    return table


def _neighbours(table, key, valid_from, valid_to):
    keys = table[key].combine_chunks()
    same_key = pc.fill_null(pc.equal(keys[1:], keys[:-1]), False)
    ends = table[valid_to].combine_chunks()[:-1]
    next_starts = table[valid_from].combine_chunks()[1:]
    return same_key, ends, next_starts


def _changes(old, new, key, times):
    parts = []
    for name in new.column_names:
        if name == key:
            continue
        before, after = old[name], new[name]
        changed = pc.or_(
            pc.fill_null(pc.not_equal(before, after), False),
            pc.xor(pc.is_null(before), pc.is_null(after)),
        )
        count = pc.sum(changed).as_py() or 0
        if not count:
            continue
        at = pa.repeat(times, count) if isinstance(times, pa.Scalar) else pc.filter(times, changed)
        parts.append(pa.table({
            "key": pc.filter(new[key], changed),
            "column": pa.repeat(pa.scalar(name), count),
            "old_value": _text(pc.filter(before, changed)),
            "new_value": _text(pc.filter(after, changed)),
            "changed_at": at,
        }))
    schema = _audit_schema(new.schema.field(key).type, times.type)
    if not parts:
        return schema.empty_table()
    return pa.concat_tables([part.cast(schema) for part in parts])


def _text(values):
    if pa.types.is_timestamp(values.type):
        utc = values.cast(pa.timestamp(values.type.unit, tz="UTC"))
        return pc.strftime(utc, format="%Y-%m-%dT%H:%M:%SZ")
    return pc.cast(values, pa.string())


def _audit_schema(key_type, time_type):
    return pa.schema([
        ("key", key_type),
        ("column", pa.string()),
        ("old_value", pa.string()),
        ("new_value", pa.string()),
        ("changed_at", time_type),
    ])


def _result(out_dir, report):
    return {
        "base": str(out_dir / "base.parquet"),
        "audit_log": {"paths": [str(out_dir / "audit.parquet")], **AUDIT_ROLES},
        "report": report,
    }

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-fit column statistics over native point-in-time feature reads."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import diskgraph
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from kumo_core.pquery import NativeGraphTable

_NS_PER_TICK = {
    'nanoseconds': 1,
    'microseconds': 1000,
    'milliseconds': 1000000,
    'seconds': 1000000000,
    'hours': 3600000000000,
    'days': 86400000000000,
}


def normalize_feature_stats_cutoff(value: str | None) -> str | None:
    """An exclusive UTC instant; naive ISO timestamps are interpreted as UTC."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError('feature_stats_cutoff must be an ISO timestamp string')
    try:
        datetime.fromisoformat(value.replace('Z', '+00:00'))
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            raise ValueError('NaT')
        timestamp = (timestamp.tz_localize('UTC') if timestamp.tzinfo is None
                     else timestamp.tz_convert('UTC'))
        _ = timestamp.value  # Require the signed nanosecond range.
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(
            'feature_stats_cutoff must be a valid ISO timestamp') from error
    return timestamp.isoformat().replace('+00:00', 'Z')


class HistoricalFeatureStats:
    """One fitting boundary, independent of snapshot-wide ingest statistics.

    A table's canonical rows are counted once. Dated membership is creation
    strictly before the cutoff; undated membership must be known to be static.
    Native history resolves cell values at the final index tick before cutoff.
    This is not a training-split selector or per-example anchor weighting.
    """
    def __init__(self, index_path: str, cutoff: str) -> None:
        self.cutoff = normalize_feature_stats_cutoff(cutoff)
        metadata = json.loads(diskgraph.read_index_metadata(index_path))
        self.clock = metadata['timestamp_unit']
        try:
            self.ns_per_tick = _NS_PER_TICK[self.clock]
        except KeyError as error:
            raise ValueError(
                f'Unsupported index timestamp unit: {self.clock}') from error
        self.anchor = (pd.Timestamp(self.cutoff).value - 1) // self.ns_per_tick
        if self.anchor < -(1 << 63):
            raise ValueError('feature_stats_cutoff has no preceding index tick')
        self.node_counts = {
            node['name']:
            int(node['max_id']) + 1 if node.get('max_id') is not None else 0
            for node in metadata['node_types']
        }
        self.index_build_id = metadata.get('index_build_id')
        self.engine = diskgraph.SamplerEngine(index_path)
        self.row_counts: dict[str, int] = {}

    def provenance(self) -> dict[str, Any]:
        return {
            'cutoff':
            self.cutoff,
            'cutoff_exclusive':
            True,
            'anchor_time':
            self.anchor,
            'timestamp_unit':
            self.clock,
            'index_build_id':
            self.index_build_id,
            'row_counts':
            dict(self.row_counts),
            'population':
            'canonical_rows_created_before_cutoff; undated_tables_static',
        }

    def table_stats(self, table: NativeGraphTable,
                    feature_names: Sequence[str]) -> dict[str, Any]:
        """Native statistics over bounded Arrow batches; never edits the index."""
        columns = list(
            dict.fromkeys([
                *feature_names,
                *([table.primary_key] if table.primary_key else []),
                *([table.time_column] if table.time_column else [])
            ]))
        rows = 0
        specs = None
        with tempfile.TemporaryDirectory(
                prefix='kumo-feature-stats-') as directory:
            path = Path(directory) / 'features.parquet'
            writer = None
            try:
                for start in range(0, self.node_counts[table.name], 16384):
                    ids = list(
                        range(start,
                              min(start + 16384, self.node_counts[table.name])))
                    batches = [
                        event['batch'] for event in self.engine.fetch_features(
                            [{
                                'node_type': table.name,
                                'node_ids': ids,
                                'feature_names': columns,
                                'anchor_time': self.anchor,
                            }]) if event['type'] == 'feature'
                    ]
                    if not batches:
                        raise RuntimeError(
                            f'No native feature rows returned for {table.name}')
                    values = pa.Table.from_batches(batches)
                    if values.num_rows != len(ids):
                        raise RuntimeError(
                            f'Native feature row count mismatch for {table.name}'
                        )
                    if table.primary_key:
                        keys = values[table.primary_key].combine_chunks()
                        if keys.null_count:
                            raise ValueError(
                                f'Cannot fit statistics: null key in {table.name}'
                            )
                        keep = pa.array(
                            self.engine.canonical_node_mask(
                                table.name, ids, keys))
                    else:
                        keep = pa.array([True] * len(ids))
                    if table.time_column:
                        times = values[table.time_column]
                        if not (pa.types.is_timestamp(times.type)
                                or pa.types.is_date(times.type)):
                            raise ValueError(
                                f'Native creation time is not a timestamp or date: {table.name}'
                            )
                        if times.null_count:
                            raise ValueError(
                                f'Cannot fit statistics: null creation time in {table.name}'
                            )
                        limit = pa.scalar(
                            pd.Timestamp(self.cutoff).value,
                            type=pa.timestamp('ns'))
                        keep = pc.and_(keep, pc.less(times, limit))
                    selected = values.filter(keep).select(feature_names)
                    if selected.num_rows == 0:
                        continue
                    # Use physical types after native ingestion, rather than
                    # re-parsing source timestamp strings or multicategory lists.
                    current_specs = []
                    for name in feature_names:
                        column = table.column(name)
                        dtype = column.dtype
                        array = selected[name]
                        if pa.types.is_timestamp(array.type):
                            dtype = 'time'
                        elif pa.types.is_list(
                                array.type) or pa.types.is_large_list(
                                    array.type):
                            value_type = array.type.value_type
                            dtype = ('stringlist'
                                     if pa.types.is_string(value_type) else
                                     'intlist' if pa.types.is_integer(
                                         value_type) else 'floatlist')
                        elif column.stype == 'multicategorical' and column.multicategorical_delimiter:
                            array = pc.split_pattern(
                                array,
                                pattern=column.multicategorical_delimiter)
                            selected = selected.set_column(
                                selected.schema.get_field_index(name), name,
                                array)
                            dtype = 'stringlist'
                        current_specs.append({
                            'name': name,
                            'stype': column.stype,
                            'dtype': dtype
                        })
                    if writer is None:
                        specs = current_specs
                        writer = pq.ParquetWriter(path, selected.schema)
                    writer.write_table(selected)
                    rows += selected.num_rows
            finally:
                if writer is not None:
                    writer.close()
            if not rows:
                raise ValueError(
                    f'{table.name} has no rows before feature statistics cutoff {self.cutoff}'
                )
            full, _ = diskgraph.compute_col_stats_for_parquet(
                [str(path)],
                json.dumps(specs),
                f'{self.index_build_id}:before:{self.cutoff}',
                summary_stats_by_class=False,
                histograms=False,
                text_sample_stats=True,
                timestamp_unit=self.clock,
            )
        self.row_counts[table.name] = rows
        stats = json.loads(full)
        for name in feature_names:
            column = table.column(name)
            if column.stype == 'multicategorical' and column.multicategorical_delimiter:
                # Native Parquet statistics receive already-tokenized lists.
                # The separator is declared schema metadata, not a fitted value.
                key = f'{name}__kumo.multicategorical__MULTI_CATEGORIES_SEPARATOR__False'
                stats[key]['value'] = column.multicategorical_delimiter
        return stats

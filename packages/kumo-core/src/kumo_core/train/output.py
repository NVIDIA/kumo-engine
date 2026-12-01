# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import logging
import math
import os
import os.path as osp
import tempfile
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Final, Protocol, Self, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from kumoapi.train import TrainingStage
from numpy.typing import NDArray

from kumo_core.io import filesystem
from kumo_core.train.artifact_stats import FrameWriterStats
from kumo_core.train.io import (
    StreamingFrameWriter,
    makedirs,
    read_binary,
    write_binary,
)
from kumo_core.train.stats import (
    TargetHistogram,
    TargetHistogramAndStats,
    TargetHistogramAndStatsPair,
    parse_histogram_and_stats,
)
from kumo_core.types import PredictionArtifactType, TaskType


class StageTableStats(Protocol):
    target_distribution: Any


class SplitTableStatsReader(Protocol):
    def get_stage_table_stats(
        self,
        stage: TrainingStage,
    ) -> StageTableStats | None:
        ...


class TaskOutputContext(Protocol):
    task_type: TaskType

    def get_train_table_stats(
        self,
        *,
        after_split: bool,
    ) -> SplitTableStatsReader | None:
        ...


def _json_safe_float(value: Any) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _save_json(value: Any, path: str) -> None:
    payload = asdict(value) if hasattr(value, "__dataclass_fields__") else value
    write_binary(path, json.dumps(payload).encode("utf-8"))


_ONE_GB: Final[int] = 1024 * 1024 * 1024
_HOLDOUT_MAX_BYTES: int = _ONE_GB
_STREAMING_BUFFER_SIZE: Final[int] = 128 * 1024 * 1024
_ROW_GROUP_ROWS: Final[int] = 1024 * 1024
_MAX_NUM_SAMPLES: Final[int] = 10_000
_HISTOGRAM_BIN_PRECISION: Final[int] = 8
_EVAL_OUTPUT_FORMAT_VERSION: Final[int] = 1
_EVAL_OUTPUT_METADATA_FILE: Final[str] = 'metadata.json'
_EVAL_OUTPUT_DF_FILE: Final[str] = 'df.parquet'
_EVAL_OUTPUT_EMBEDDING_FILE: Final[str] = 'embedding.parquet'

logger = logging.getLogger(__name__)


def _normalize_mixed_type_class_column(df: pd.DataFrame) -> pd.DataFrame:
    if 'CLASS' not in df.columns or df['CLASS'].dtype != object:
        return df

    inferred_dtype = pd.api.types.infer_dtype(df['CLASS'], skipna=True)
    if not inferred_dtype.startswith('mixed'):
        return df

    df = df.copy(deep=False)
    df['CLASS'] = df['CLASS'].map(lambda value: None
                                  if pd.isna(value) else str(value))
    return df


@dataclass(repr=False)
class TargetPredictionHeatMap:
    r"""A dataclass that represents the label value vs prediction value
    heatmap, where target label value resides in the x-axis while the
    corresponding prediction value resides in the y-axis. It is expected that
    most of the target value, prediction value pair appear roughly in the
    straight line represented by `f(x) = x`.

    Args:
        cell_width (int): The width of each cell in the heatmap.
        label_bin_start (float): the left most value the heatmap.
        label_bin_end (float): the right most value of the heatmap.
        prediction_bin_start (float): the bottom most value of the heatmap.
        prediction_bin_end (float): the top most value of the heatmap.
        cells (List[Tuple[float, float]]): A list of cells in the heatmap
            represented by the bottom left corner of the cell, where at
            least one label prediction value pair resides in it.
        counts (List[int]): The number of label prediction pair in each cell.
        home_dir (str): The s3 home directory that stores heatmap artifact.
    """
    cell_width: float
    label_bin_start: float
    label_bin_end: float
    prediction_bin_start: float
    prediction_bin_end: float
    cells: list[tuple[float, float]]
    counts: list[int]
    home_dir: str

    def heatmap_path(self) -> str:
        return osp.join(self.home_dir, 'heatmap.json')

    def sampled_df_path(self) -> str:
        return osp.join(self.home_dir, 'sampled_df.parquet')

    def save(self) -> None:
        _save_json(self, self.heatmap_path())

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(\n'
                f'  cell_width={self.cell_width},\n'
                f'  label_bin_start={self.label_bin_start},\n'
                f'  label_bin_end={self.label_bin_end},\n'
                f'  prediction_bin_start={self.prediction_bin_start},\n'
                f'  prediction_bin_end={self.prediction_bin_end},\n'
                f'  cells={self.cells},\n'
                f'  counts={self.counts},\n'
                f'  home_dir={self.home_dir},\n'
                f')')


def _as_arrow(frame: pa.Table | pd.DataFrame) -> pa.Table:
    """Convert legacy formatter output once, preserving its row index."""
    if isinstance(frame, pa.Table):
        return frame
    return pa.Table.from_pandas(
        _normalize_mixed_type_class_column(frame), preserve_index=True
    )


@dataclass(frozen=True)
class _Chunk:
    source: pa.Table | str
    num_rows: int
    schema: pa.Schema
    range_index: bool

    @classmethod
    def of(
        cls, table: pa.Table, source: pa.Table | str, range_index: bool = False
    ) -> Self:
        return cls(source, table.num_rows, table.schema, range_index)

    def load(self, columns: list[str] | None = None) -> pa.Table:
        if isinstance(self.source, str):
            with pa.memory_map(self.source, 'r') as source:
                table = pa.ipc.open_file(source).read_all()
        else:
            table = self.source
        return table if columns is None else table.select(columns)


def _has_mixed_class(chunks: list[_Chunk]) -> bool:
    types = {
        chunk.schema.field('CLASS').type
        for chunk in chunks
        if 'CLASS' in chunk.schema.names
    }
    types.discard(pa.null())
    return len(types) > 1 and any(
        pa.types.is_string(dtype) or pa.types.is_large_string(dtype) for dtype in types
    )


def _with_string_class(schema: pa.Schema) -> pa.Schema:
    return schema.set(schema.get_field_index('CLASS'), pa.field('CLASS', pa.string()))


def _write_row_groups(
    writer: pq.ParquetWriter,
    tables: list[pa.Table],
) -> list[pa.Table]:
    r"""Writes full row groups of ``_ROW_GROUP_ROWS`` rows, the size
    ``DataFrame.to_parquet`` uses, and returns the remainder."""
    table = pa.concat_tables(tables)
    full = len(table) - len(table) % _ROW_GROUP_ROWS
    if full:
        writer.write_table(table.slice(0, full), row_group_size=_ROW_GROUP_ROWS)
    return [table.slice(full)]


class EvalFrames:
    """Arrow evaluation tables, optionally spooled to memory-mapped IPC files.

    Args:
        spool: Write appended tables to disk to bound evaluation memory.
    """

    def __init__(self, spool: bool = True) -> None:
        self._dir = (
            tempfile.TemporaryDirectory(prefix='kumo-eval-frames-') if spool else None
        )
        self._chunks: list[_Chunk] = []

    @classmethod
    def of(cls, frame: pa.Table | pd.DataFrame) -> Self:
        """Wrap rows without spooling, converting legacy pandas input once.

        Args:
            frame: Arrow table or output from a legacy pandas formatter.

        Returns:
            An in-memory Arrow chunk store containing the supplied rows.
        """
        frames = cls(spool=False)
        frames.append(frame)
        return frames

    @property
    def num_rows(self) -> int:
        """Return the total number of evaluation rows."""
        return sum(chunk.num_rows for chunk in self._chunks)

    def append(self, frame: pa.Table | pd.DataFrame) -> None:
        """Append rows, preserving order and any legacy pandas index.

        Args:
            frame: Arrow table or output from a legacy pandas formatter.

        Returns:
            None. Rows are retained as Arrow buffers or an IPC spool file.
        """
        range_index = isinstance(frame, pd.DataFrame) and isinstance(
            frame.index, pd.RangeIndex
        )
        table = _as_arrow(frame)
        source: pa.Table | str = table
        if self._dir is not None:
            source = osp.join(self._dir.name, f'{len(self._chunks):06d}.arrow')
            with (
                pa.OSFile(source, 'wb') as sink,
                pa.ipc.new_file(sink, table.schema) as writer,
            ):
                writer.write_table(table)
        self._chunks.append(_Chunk.of(table, source, range_index))

    def __iter__(self) -> Iterator[pa.Table]:
        """Yield Arrow chunks, retaining the spool for the iterator lifetime."""
        schema = self._schema(self._chunks)
        for chunk in self._chunks:
            yield chunk.load().cast(schema)

    @staticmethod
    def _schema(chunks: list[_Chunk]) -> pa.Schema:
        schemas = [chunk.schema for chunk in chunks]
        if _has_mixed_class(chunks):
            schemas = [_with_string_class(schema) for schema in schemas]
        return (
            pa.unify_schemas(schemas, promote_options='permissive')
            if schemas
            else pa.schema([])
        )

    def to_table(self) -> pa.Table:
        """Join chunks without converting rows to Python or pandas objects."""
        return pa.concat_tables(list(self)) if self._chunks else pa.table({})

    def column(self, name: str) -> pa.ChunkedArray:
        """Read one column without materializing other columns.

        Args:
            name: Column to read from each stored chunk.

        Returns:
            An Arrow column with consistent types across chunks.

        Raises:
            KeyError: If the column is absent.
        """
        dtype = self._schema(self._chunks).field(name).type
        return pa.chunked_array(
            [
                array
                for chunk in self._chunks
                for array in chunk.load([name])[name].cast(dtype).chunks
            ],
            type=dtype,
        )

    def sample(self, size: int) -> pa.Table:
        """Sample rows without replacement in NumPy random choice order.

        Args:
            size: Number of rows, between zero and ``num_rows``.

        Returns:
            An Arrow table containing the sampled rows and original index.

        Raises:
            ValueError: If size is negative or exceeds the row count.
        """
        schema = self._schema(self._chunks)
        if size == 0:
            return pa.Table.from_batches([], schema=schema)
        locs = np.random.choice(self.num_rows, size=size, replace=False)
        order = np.argsort(locs, kind='stable')
        sorted_locs = locs[order]
        parts, start = [], 0
        for chunk in self._chunks:
            lo = int(np.searchsorted(sorted_locs, start))
            hi = int(np.searchsorted(sorted_locs, start + chunk.num_rows))
            if hi > lo:
                parts.append(chunk.load().take(sorted_locs[lo:hi] - start).cast(schema))
            start += chunk.num_rows
        return pa.concat_tables(parts).take(np.argsort(order))

    def head_chunks(self, max_bytes: int) -> list[_Chunk]:
        """Return leading rows fitting the Arrow byte cap, including the index.

        Args:
            max_bytes: Nonnegative byte budget for retained Arrow data.

        Returns:
            Chunks with the largest final prefix fitting the remaining budget.

        Raises:
            ValueError: If the byte budget is negative.
        """
        if max_bytes < 0:
            raise ValueError('Evaluation byte budget must be nonnegative')
        chunks, used = [], 0
        for chunk in self._chunks:
            table = chunk.load()
            if used + table.nbytes > max_bytes:
                low, high = 0, table.num_rows
                while low < high:
                    middle = (low + high + 1) // 2
                    if table.slice(0, middle).nbytes <= max_bytes - used:
                        low = middle
                    else:
                        high = middle - 1
                head = table.slice(0, low)
                chunks.append(_Chunk.of(head, head, chunk.range_index))
                break
            chunks.append(chunk)
            used += table.nbytes
        return chunks

    def write_parquet(
        self,
        sink: Any,
        *,
        index: bool | None,
        chunks: list[_Chunk] | None = None,
    ) -> int:
        """Stream Arrow chunks to Parquet and return the written row count.

        Args:
            sink: File path or writable binary stream.
            index: Keep legacy pandas index columns if True; infer if None.
            chunks: Optional leading subset of stored chunks.

        Returns:
            Number of rows written, including zero for schema-only output.
        """
        chunks = self._chunks if chunks is None else chunks
        schema = self._schema(chunks)
        drop_index = index is False or (
            index is None and all(chunk.range_index for chunk in chunks)
        )
        index_columns: list[str] = []
        if drop_index and schema.pandas_metadata is not None:
            index_columns = [
                column
                for column in schema.pandas_metadata['index_columns']
                if isinstance(column, str)
            ]
        output_schema = schema
        if index_columns:
            metadata = dict(schema.metadata or {})
            pandas_metadata = schema.pandas_metadata
            pandas_metadata['index_columns'] = []
            pandas_metadata['columns'] = [
                column
                for column in pandas_metadata['columns']
                if column['field_name'] not in index_columns
            ]
            metadata[b'pandas'] = json.dumps(pandas_metadata).encode()
            output_schema = pa.schema(
                [field for field in schema if field.name not in index_columns],
                metadata=metadata,
            )
        pending: list[pa.Table] = []
        with pq.ParquetWriter(sink, output_schema) as writer:
            for chunk in chunks:
                table = chunk.load().cast(schema)
                if index_columns:
                    table = table.drop(index_columns).replace_schema_metadata(
                        output_schema.metadata
                    )
                pending.append(table)
                pending = _write_row_groups(writer, pending)
            if pending and len(rest := pa.concat_tables(pending)):
                writer.write_table(rest)
        return sum(chunk.num_rows for chunk in chunks)


class EvalOutput:
    r"""Information produced from performing validation or testing on a
    trained model.

    Args:
        metrics: Dictionary mapping metric name to metric value.
        df: Arrow prediction table (or legacy pandas input), with target and time
            (if exists), prediction outputs, and prediction probabilities. See
            formatting.py/format_prediction for more details.
        embedding: Arrow embedding table (or legacy pandas input) with metadata
            and embedding outputs. See formatting.py/format_embeddings for
            more details.
        counts: Exact counts of the test scores, the holdout baseline.
        frames: Arrow prediction chunks, optionally spooled, in place of ``df``.
    """

    def __init__(
        self,
        metrics: dict[str, float],
        df: pa.Table | pd.DataFrame | None = None,
        embedding: pa.Table | pd.DataFrame | None = None,
        counts: Any = None,
        *,
        frames: EvalFrames | None = None,
    ) -> None:
        self.metrics = metrics
        self.embedding = None if embedding is None else _as_arrow(embedding)
        self.counts = counts
        self._frames = EvalFrames.of(df) if df is not None else frames

    @property
    def frames(self) -> EvalFrames | None:
        """Return Arrow chunks without materializing the full evaluation."""
        return self._frames

    @property
    def df(self) -> pa.Table | None:
        """Return all prediction rows as an immutable Arrow table."""
        return None if self._frames is None else self._frames.to_table()

    def save_all(
        self,
        root_dir: str,
        stage: TrainingStage,
        task: TaskOutputContext,
    ) -> None:
        r"""Saves output files to a given directory.

        Args:
            root_dir: The root directory to save the output files.
            stage: The stage of the output files to save.
            task: TaskOutputContext object to fetch train table stats through.

        Example:
            >>> eval_output.save_all(
            ...    root_dir='./version_0',  # trainer.log_dir
            ...    stage=TrainingStage.TEST,
            ...    task=task,
            ... )
            >>> # Saves the following files:
            >>> # ./version_0/test_df.parquet
            >>> # ./version_0/test_target_prediction_heatmap/heatmap.json
            >>> # ./version_0/test_target_prediction_heatmap/sampled_df.parquet
            >>> # ./version_0/test_prediction_histogram_and_stats.json
            >>> # ./version_0/test_output.pt
        """
        self.save(root_dir=root_dir, stage=stage)
        self.save_prediction_heatmap(
            task=task,
            stage=stage,
            root_dir=root_dir,
        )
        self.save_prediction_histogram_and_stats(
            task=task,
            stage=stage,
            root_dir=root_dir,
        )
        if stage is TrainingStage.TEST:
            self.save_df(root_dir=root_dir, stage=stage)

    def save(self, root_dir: str, stage: TrainingStage) -> None:
        """Save metrics and frames without executable pickle content."""
        path = self.get_output_path(root_dir, stage)
        logger.info(f'Saving {stage.value} output to {path}')
        frames = self.frames
        metadata = {
            'format_version': _EVAL_OUTPUT_FORMAT_VERSION,
            'metrics': self.metrics,
            'has_df': frames is not None,
            'has_embedding': self.embedding is not None,
        }
        makedirs(osp.dirname(path), exist_ok=True)
        with (filesystem.open_file(path, 'wb') as handle,
              zipfile.ZipFile(handle, 'w', zipfile.ZIP_DEFLATED) as archive):
            archive.writestr(_EVAL_OUTPUT_METADATA_FILE, json.dumps(metadata))
            if frames is not None:
                with archive.open(_EVAL_OUTPUT_DF_FILE, 'w',
                                  force_zip64=True) as entry:
                    frames.write_parquet(entry, index=None)
            if self.embedding is not None:
                with archive.open(_EVAL_OUTPUT_EMBEDDING_FILE, 'w',
                                  force_zip64=True) as entry:
                    pq.write_table(self.embedding, entry)

    def save_df(
        self,
        root_dir: str,
        stage: TrainingStage,
        max_size: int | None = None,
    ) -> None:
        frames = self.frames
        if frames is None:
            return

        max_size = _HOLDOUT_MAX_BYTES if max_size is None else max_size
        path = self.get_df_path(root_dir, stage)
        makedirs(osp.dirname(path), exist_ok=True)
        with filesystem.open_file(path, 'wb') as handle:
            saved_rows = frames.write_parquet(
                handle,
                index=True,
                chunks=frames.head_chunks(max_size),
            )
        total_rows = frames.num_rows
        write_binary(
            self.get_df_meta_path(root_dir, stage),
            json.dumps({
                'total_rows': total_rows,
                'saved_rows': saved_rows,
                'truncated': saved_rows < total_rows,
            }).encode(),
        )

    @staticmethod
    def _generate_prediction_histogram_and_stats(
        label_distribution: TargetHistogramAndStats,
        prediction_df: pa.ChunkedArray,
    ) -> TargetHistogramAndStatsPair:
        label_histogram = label_distribution.histogram
        prediction_min_value = cast(float, pc.min(prediction_df).as_py())
        prediction_max_value = cast(float, pc.max(prediction_df).as_py())

        bin_width = label_histogram.bin_width
        if bin_width is None or bin_width <= 0:
            # Issue handled silenlty.
            raise ValueError(
                f'label value histogram `bin_width` should always be a '
                f'positive number for label vs prediction histogram to '
                f'work. However the value of `bin_width` is {bin_width}.'
            )

        # Make sure prediction score histogram bins and label histogram
        # bins are aligned by setting the bin width of the prediction
        # histogram to be the same as label histogram and setting the
        # minimum and maximum bin boundary for prediction histogram to be
        # in the format of `min_value` + k * `bin_width` and
        # `max_value` + l * `bin_width` where `min_value` is the minimum
        # bin boundary for label histogram and `max_value` is the maximum
        # bin boundary for label histogram and `k` and `l` are integer
        # values.
        min_value = label_histogram.bins[0]
        if min_value >= prediction_min_value:
            prediction_min_value_adjust = (
                min_value
                - math.ceil((min_value - prediction_min_value) / bin_width) * bin_width
            )
        else:
            prediction_min_value_adjust = (
                min_value
                + math.floor((prediction_min_value - min_value) / bin_width) * bin_width
            )

        max_value = label_histogram.bins[-1]
        if max_value >= prediction_max_value:
            prediction_max_value_adjust = (
                max_value
                - math.floor((max_value - prediction_max_value) / bin_width) * bin_width
            )
        else:
            prediction_max_value_adjust = (
                max_value
                + math.ceil((prediction_max_value - max_value) / bin_width) * bin_width
            )

        # Inlined from former ``PandasDataProcessingBackend.histogram``:
        # builds ``np.arange``-spaced bins, runs ``np.histogram`` over the
        # selected column, and rounds bin edges to ``HISTOGRAM_BIN_PRECISION``
        # to avoid float drift across many steps (matching the optimized
        # ``StatsManager.combine_numerical_distribution`` path).
        _hist_max = max(
            prediction_max_value_adjust, prediction_min_value_adjust + bin_width
        )
        _hist_bins = np.arange(
            prediction_min_value_adjust, _hist_max + bin_width, bin_width
        )
        _hist_counts: NDArray[np.int64] = np.zeros(len(_hist_bins) - 1, dtype=np.int64)
        for chunk in prediction_df.chunks:
            _hist_counts += np.histogram(
                chunk.to_numpy(zero_copy_only=False), bins=_hist_bins
            )[0]
        _hist_bin_edges = _hist_bins
        prediction_bins = [
            round(float(b), _HISTOGRAM_BIN_PRECISION) for b in _hist_bin_edges
        ]
        prediction_counts = _hist_counts.tolist()
        prediction_histogram = TargetHistogram(
            bin_width=_json_safe_float(bin_width),
            num_bins=len(prediction_counts),
            bins=[_json_safe_float(value) for value in prediction_bins],
            counts=[int(c) for c in prediction_counts],
        )

        # Adjust bins in `label_histogram` and `prediction_histogram` to
        # exactly match
        histogram_bin_start = min(label_histogram.bins[0], prediction_histogram.bins[0])
        histogram_bin_end = max(label_histogram.bins[-1], prediction_histogram.bins[-1])

        # Adjust `label_histogram`
        label_histogram_left_padding = [
            histogram_bin_start + bin_width * x
            for x in range(
                round((label_histogram.bins[0] - histogram_bin_start) / bin_width)
            )
        ]
        label_histogram_right_padding = [
            label_histogram.bins[-1] + bin_width * (x + 1)
            for x in range(
                round((histogram_bin_end - label_histogram.bins[-1]) / bin_width)
            )
        ]
        label_histogram.bins = (
            label_histogram_left_padding
            + label_histogram.bins
            + label_histogram_right_padding
        )
        label_histogram.counts = (
            [0] * len(label_histogram_left_padding)
            + label_histogram.counts
            + [0] * len(label_histogram_right_padding)
        )
        label_histogram.num_bins = len(label_histogram.counts)

        # Adjust `prediction_histogram`
        prediction_histogram.counts = (
            [0]
            * round((prediction_histogram.bins[0] - histogram_bin_start) / bin_width)
            + prediction_histogram.counts
            + [0]
            * round((histogram_bin_end - prediction_histogram.bins[-1]) / bin_width)
        )
        prediction_histogram.num_bins = len(prediction_histogram.counts)
        prediction_histogram.bins = label_histogram.bins

        prediction_mean_value = pc.mean(prediction_df).as_py()
        (
            prediction_percentile_25,
            prediction_median_value,
            prediction_percentile_75,
        ) = pc.quantile(prediction_df, q=[0.25, 0.5, 0.75]).to_pylist()

        prediction_distribution = TargetHistogramAndStats(
            target_mean=_json_safe_float(prediction_mean_value),
            target_min=_json_safe_float(prediction_min_value),
            target_percentile_25=_json_safe_float(prediction_percentile_25),
            target_median=_json_safe_float(prediction_median_value),
            target_percentile_75=_json_safe_float(prediction_percentile_75),
            target_max=_json_safe_float(prediction_max_value),
            histogram=prediction_histogram,
        )

        histogram_and_stats_pair = TargetHistogramAndStatsPair(
            label=label_distribution,
            prediction=prediction_distribution,
        )
        return histogram_and_stats_pair

    def save_prediction_histogram_and_stats(
        self,
        root_dir: str,
        stage: TrainingStage,
        task: TaskOutputContext,
    ) -> None:
        # Support label vs prediction histogram for regression and
        # forecasting tasks. Forecasting produces numerical predictions
        #  similar to regression.
        frames = self.frames
        if frames is None or task.task_type not in {
            TaskType.REGRESSION,
            TaskType.FORECASTING,
        }:
            return
        try:
            split_table_stats = task.get_train_table_stats(after_split=True)
            if split_table_stats is None:
                logger.debug(
                    f"Expect to have train table stats for {stage.value} set "
                    f"for label and prediction histogram generation.")
                return
            stage_table_stats = split_table_stats.get_stage_table_stats(stage)
            assert stage_table_stats is not None
            label_distribution = parse_histogram_and_stats(stage_table_stats)
            histogram_and_stats_pair = (
                self._generate_prediction_histogram_and_stats(
                    label_distribution,
                    prediction_df=frames.column('TARGET_PRED'),
                ))
            path = self.get_prediction_histogram_path(root_dir, stage)
            _save_json(histogram_and_stats_pair, path)
        except Exception:
            logger.exception(
                f"Failed to save {stage.value} set histogram output")

    @staticmethod
    def _generate_prediction_heatmap(
        df: pa.Table,
        target_col: str,
        prediction_col: str,
        cell_width: float,
        path: str,
    ) -> TargetPredictionHeatMap:
        # Calculate the boundary of the canvas used for heatmap plotting
        target_min_value = cast(float, pc.min(df[target_col]).as_py())
        target_max_value = cast(float, pc.max(df[target_col]).as_py())
        target_min_value_adjust = math.floor(target_min_value / cell_width) * cell_width
        target_max_value_adjust = max(
            target_min_value_adjust + cell_width,
            math.ceil(target_max_value / cell_width) * cell_width,
        )
        if target_max_value_adjust == target_max_value:
            target_max_value_adjust += cell_width

        prediction_min_value = cast(float, pc.min(df[prediction_col]).as_py())
        prediction_max_value = cast(float, pc.max(df[prediction_col]).as_py())
        prediction_min_value_adjust = (
            math.floor(prediction_min_value / cell_width) * cell_width
        )
        prediction_max_value_adjust = max(
            prediction_min_value_adjust + cell_width,
            math.ceil(prediction_max_value / cell_width) * cell_width,
        )
        if prediction_max_value_adjust == prediction_max_value:
            prediction_max_value_adjust += cell_width

        # Generate the mapping of non empty cells and counts. Note that we
        # use the bottom left corner of a cell in the heatmap to represent
        # a cell
        binned = pa.table(
            {
                name: pc.multiply(pc.floor(pc.divide(df[name], cell_width)), cell_width)
                for name in (target_col, prediction_col)
            }
        )
        grouped = binned.group_by(
            [target_col, prediction_col], use_threads=False
        ).aggregate([([], 'count_all')])
        grouped = grouped.take(
            pc.sort_indices(grouped, sort_keys=[('count_all', 'descending')])
        )
        cells = list(
            zip(grouped[target_col].to_pylist(), grouped[prediction_col].to_pylist())
        )
        counts = grouped['count_all'].to_pylist()

        heatmap = TargetPredictionHeatMap(
            cell_width=cell_width,
            label_bin_start=target_min_value_adjust,
            label_bin_end=target_max_value_adjust,
            prediction_bin_start=prediction_min_value_adjust,
            prediction_bin_end=prediction_max_value_adjust,
            cells=cells,
            counts=counts,
            home_dir=path,
        )
        return heatmap

    def save_prediction_heatmap(
        self,
        root_dir: str,
        stage: TrainingStage,
        task: TaskOutputContext,
    ) -> None:
        # Support label vs prediction histogram for regression and forecasting tasks
        # Forecasting produces numerical predictions similar to regression
        frames = self.frames
        if frames is None or task.task_type not in {
            TaskType.REGRESSION,
            TaskType.FORECASTING,
        }:
            return
        try:
            split_table_stats = task.get_train_table_stats(after_split=True)
            if split_table_stats is None:
                logger.debug(
                    f'Expect to have train table stats for {stage.value} set '
                    f'for label and prediction histogram generation.'
                )
                return

            stage_table_stats = split_table_stats.get_stage_table_stats(stage)
            assert stage_table_stats is not None
            label_distribution = parse_histogram_and_stats(stage_table_stats)
            label_histogram = label_distribution.histogram

            cell_width = label_histogram.bin_width
            if cell_width <= 0:
                logger.error(
                    f'Label value histogram `bin_width` should always be a '
                    f'positive number for label vs prediction heatmap to '
                    f'work. However the value of `bin_width` is {cell_width}. '
                    f'This could be caused by target values having a very '
                    f'small range. For extremely small range, it is expected '
                    f'for regression heatmap to be unavailable.'
                )
                return

            sampled_df = frames.sample(min(frames.num_rows, _MAX_NUM_SAMPLES))
            heatmap_dir = self.get_heatmap_dir_path(root_dir, stage)
            makedirs(heatmap_dir, exist_ok=True)
            sampled_df_path = osp.join(heatmap_dir, 'sampled_df.parquet')

            # Log the sampled data used for generating the heatmap of
            # label vs predictions
            with filesystem.open_file(sampled_df_path, 'wb') as handle:
                pq.write_table(sampled_df, handle)
            if sampled_df.num_rows == 0:
                return

            heatmap = self._generate_prediction_heatmap(
                df=sampled_df,
                target_col='TARGET',
                prediction_col='TARGET_PRED',
                cell_width=cell_width,
                path=heatmap_dir,
            )
            heatmap.save()
        except Exception as e:
            logger.error(
                f"Failed to save {stage.value} set heatmap output: {e}")

    @classmethod
    def load(cls, path: str) -> Self:
        """Load a versioned EvalOutput ZIP containing JSON and Parquet."""
        buffer = read_binary(path)
        with zipfile.ZipFile(io.BytesIO(buffer)) as archive:
            metadata = json.loads(archive.read(_EVAL_OUTPUT_METADATA_FILE))
            version = metadata.get('format_version')
            if version != _EVAL_OUTPUT_FORMAT_VERSION:
                raise ValueError(
                    f'Unsupported EvalOutput format version: {version}')
            df = cls._read_frame(
                archive,
                _EVAL_OUTPUT_DF_FILE,
                metadata['has_df'],
            )
            embedding = cls._read_frame(
                archive,
                _EVAL_OUTPUT_EMBEDDING_FILE,
                metadata['has_embedding'],
            )
        return cls(
            metrics=metadata['metrics'],
            df=df,
            embedding=embedding,
        )

    @staticmethod
    def _read_frame(
        archive: zipfile.ZipFile,
        name: str,
        present: bool,
    ) -> pa.Table | None:
        if not present:
            return None
        return pq.read_table(pa.BufferReader(archive.read(name)))

    @staticmethod
    def get_df_path(root_dir: str, stage: TrainingStage) -> str:
        return osp.join(root_dir, f'{stage.value}_df.parquet')

    @staticmethod
    def get_df_meta_path(root_dir: str, stage: TrainingStage) -> str:
        return osp.join(root_dir, f'{stage.value}_df_meta.json')

    @staticmethod
    def get_heatmap_dir_path(root_dir: str, stage: TrainingStage) -> str:
        return osp.join(root_dir, f'{stage.value}_target_prediction_heatmap')

    @staticmethod
    def get_prediction_histogram_path(
        root_dir: str,
        stage: TrainingStage,
    ) -> str:
        return osp.join(
            root_dir,
            f'{stage.value}_prediction_histogram_and_stats.json',
        )

    @staticmethod
    def get_output_path(root_dir: str, stage: TrainingStage) -> str:
        return osp.join(root_dir, f'{stage.value}_output.pt')


@dataclass
class PredOutput:
    """Arrow prediction and embedding tables ready for artifact output.

    Args:
        table: Prediction rows, excluding implementation-specific indexes.
        embedding: Optional embedding rows with their entity identifiers.
        max_size_per_file: Target logical byte size of each Parquet part.
            A single row exceeding the target is written as its own part.
    """

    table: pa.Table
    embedding: pa.Table | None = None
    max_size_per_file: int = _ONE_GB

    def save(self, folder: str, partition_id: int = 0) -> None:
        """Save Arrow tables as bounded Parquet parts for one partition.

        Args:
            folder: Output directory containing prediction and embedding artifacts.
            partition_id: Partition identifier included in each part filename.

        Returns:
            None. The tables are persisted without conversion to pandas.

        Raises:
            ValueError: If the configured file size is not positive.
        """
        with StreamingPredOutputWriter(
            folder,
            partition_id,
            max_size_per_file=self.max_size_per_file,
        ) as writer:
            writer.write(self)


class StreamingPredOutputWriter:
    """Write bounded Arrow prediction and embedding tables for one partition."""
    def __init__(
        self,
        folder: str,
        partition_id: int,
        *,
        max_size_per_file: int = _ONE_GB,
        max_buffer_size: int = _STREAMING_BUFFER_SIZE,
        output_extra_fields: dict[str, list[str]] | None = None,
        job_start_time: Any = None,
        upload_workers: int = 2,
        spool_root: str | os.PathLike[str] | None = None,
        write_predictions: bool = True,
        artifact_stats_sample_rows: Mapping[PredictionArtifactType, int]
        | None = None,
    ) -> None:
        if max_size_per_file <= 0 or max_buffer_size <= 0:
            raise ValueError("Parquet stream size limits must be positive")
        if upload_workers <= 0:
            raise ValueError("upload_workers must be positive")
        makedirs(folder, exist_ok=True)
        prediction_dir = osp.join(
            folder, PredictionArtifactType.PREDICTIONS.output_file_name)
        embedding_dir = osp.join(
            folder, PredictionArtifactType.EMBEDDINGS.output_file_name)
        self.cleanup_partition(folder, partition_id)
        self._folder = folder
        self._partition_id = partition_id
        self._closed = False
        self._prediction_writer: StreamingFrameWriter | None = None
        if write_predictions:
            makedirs(prediction_dir, exist_ok=True)
            self._prediction_writer = StreamingFrameWriter(
                osp.join(prediction_dir, f'part-{partition_id:05d}'),
                max_file_size=max_size_per_file,
                max_buffer_size=max_buffer_size,
                index=False,
                upload_workers=upload_workers,
                spool_root=spool_root,
                stats_sample_rows=(None if artifact_stats_sample_rows is None
                                   else artifact_stats_sample_rows.get(
                                       PredictionArtifactType.PREDICTIONS, 0)),
            )
        self._embedding_dir = embedding_dir
        self._embedding_prefix = osp.join(embedding_dir,
                                          f'part-{partition_id:05d}')
        self._max_size_per_file = max_size_per_file
        self._max_buffer_size = max_buffer_size
        self._output_extra_fields = output_extra_fields
        self._job_start_time = job_start_time
        self._upload_workers = upload_workers
        self._spool_root = spool_root
        self._collect_artifact_stats = artifact_stats_sample_rows is not None
        self._artifact_stats_sample_rows = dict(artifact_stats_sample_rows
                                                or {})
        self._embedding_writer: StreamingFrameWriter | None = None
        self.last_output: PredOutput | None = None

    @staticmethod
    def cleanup_partition(folder: str, partition_id: int) -> None:
        partition_prefix = f'part-{partition_id:05d}-'
        directories = (
            osp.join(folder,
                     PredictionArtifactType.PREDICTIONS.output_file_name),
            osp.join(folder,
                     PredictionArtifactType.EMBEDDINGS.output_file_name),
        )
        for directory in directories:
            if not filesystem.exists(directory):
                continue
            for path in filesystem.listdir(directory):
                name = osp.basename(path)
                final_part = (name.startswith(partition_prefix)
                              and name.endswith('.parquet'))
                local_publish_temp = (name.startswith(f'.{partition_prefix}')
                                      and name.endswith('.tmp'))
                if final_part or local_publish_temp:
                    filesystem.rm(path)

    def _finalize_schema(
        self,
        table: pa.Table,
        artifact_type: PredictionArtifactType,
    ) -> pa.Table:
        if self._output_extra_fields is None:
            return table
        requested = set(self._output_extra_fields.get(artifact_type.value, []))
        metadata_columns = {'ANCHOR_TIMESTAMP', 'JOB_TIMESTAMP'}
        keep = [
            name for name in table.column_names
            if name not in metadata_columns or name in requested
        ]
        table = table.select(keep)
        if ('JOB_TIMESTAMP' in requested
                and 'JOB_TIMESTAMP' not in table.column_names
                and self._job_start_time is not None):
            value = pd.Timestamp(self._job_start_time).tz_localize(None)
            column = pa.array(np.full(table.num_rows, value.to_datetime64()))
            if artifact_type is PredictionArtifactType.PREDICTIONS:
                column = column.cast(pa.timestamp('us'), safe=False)
            table = table.append_column('JOB_TIMESTAMP', column)
        missing = requested.difference(table.column_names)
        if missing:
            raise ValueError(
                f'Requested {artifact_type.value} metadata field(s) were not '
                f'produced: {", ".join(sorted(missing))}')
        return table

    @staticmethod
    def _normalize_timestamps(table: pa.Table) -> pa.Table:
        fields = []
        columns = []
        changed = False
        for field, column in zip(table.schema, table.columns):
            if pa.types.is_timestamp(field.type) and field.type.unit != 'us':
                field = pa.field(field.name, pa.timestamp('us'), field.nullable,
                                 field.metadata)
                column = column.cast(pa.timestamp('us'), safe=False)
                changed = True
            fields.append(field)
            columns.append(column)
        if not changed:
            return table
        return pa.Table.from_arrays(
            columns,
            schema=pa.schema(fields, metadata=table.schema.metadata),
        )

    def write(self, output: PredOutput) -> None:
        """Write Arrow prediction and optional embedding tables.

        Args:
            output: Formatted Arrow tables for this batch.

        Returns:
            None. Tables are queued for bounded Parquet serialization.

        Raises:
            ValueError: If unrequested predictions or missing metadata are found.
        """
        table = output.table
        if self._prediction_writer is not None:
            table = self._finalize_schema(table, PredictionArtifactType.PREDICTIONS)
            table = self._normalize_timestamps(table)
            self._prediction_writer.write(table)
        elif table.num_rows:
            raise ValueError(
                'Prediction rows were produced when predictions were not requested.')
        if output.embedding is not None:
            self.write_embedding(output.embedding)
        self.last_output = output

    def write_embedding(self, embedding: pa.Table) -> None:
        """Write an Arrow embedding table using the requested metadata schema.

        Args:
            embedding: Embedding rows and their entity identifiers.

        Returns:
            None. Rows are queued in the partition's embedding stream.

        Raises:
            ValueError: If requested embedding metadata is missing.
        """
        embedding = self._finalize_schema(embedding, PredictionArtifactType.EMBEDDINGS)
        if self._embedding_writer is None:
            makedirs(self._embedding_dir, exist_ok=True)
            self._embedding_writer = StreamingFrameWriter(
                self._embedding_prefix,
                max_file_size=self._max_size_per_file,
                max_buffer_size=self._max_buffer_size,
                index=False,
                upload_workers=self._upload_workers,
                spool_root=self._spool_root,
                stats_sample_rows=(None if not self._collect_artifact_stats else
                                   self._artifact_stats_sample_rows.get(
                                       PredictionArtifactType.EMBEDDINGS, 0)),
            )
        self._embedding_writer.write(embedding)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._prediction_writer is not None:
                self._prediction_writer.close()
            if self._embedding_writer is not None:
                self._embedding_writer.close()
        except Exception:
            try:
                self.abort()
            except Exception:
                logger.exception(
                    'Failed to abort prediction output after close failure')
            raise

    @property
    def artifact_stats(self) -> dict[PredictionArtifactType, FrameWriterStats]:
        if not self._closed:
            raise RuntimeError(
                "Prediction artifact stats require a closed writer")
        result = {}
        if self._prediction_writer is not None:
            result[PredictionArtifactType.PREDICTIONS] = (
                self._prediction_writer.stats)
        if self._embedding_writer is not None:
            result[PredictionArtifactType.EMBEDDINGS] = (
                self._embedding_writer.stats)
        return result

    def abort(self) -> None:
        self._closed = True
        try:
            if self._prediction_writer is not None:
                self._prediction_writer.abort()
        finally:
            if self._embedding_writer is not None:
                self._embedding_writer.abort()
            self.cleanup_partition(self._folder, self._partition_id)

    def __enter__(self) -> 'StreamingPredOutputWriter':
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

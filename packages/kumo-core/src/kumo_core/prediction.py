# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable DiskGraph batch-prediction table and task materialization."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from functools import reduce
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)
from uuid import uuid4

import diskgraph
import numpy as np
from pandas import Timestamp

from .link_candidates import candidate_row_filter
from .pquery import (
    NativeGraph,
    ValidatedNativeQuery,
    _temporal_target_time_range,
    to_api_graph,
)
from .prediction_options import resolve_prediction_time_options
from .task_dataset import (
    TaskDatasetMaterializeResult,
    TaskDatasetMaterializeSpec,
    write_flat_manifest,
    write_thin_manifest,
)
from .train.autoregression import FUTURE_LABELS_COL
from .training.runtime import DiskgraphTrainingRuntime
from .training.table import apply_reference_resolution
from .training.validation import require_single_anchor, validate_anchor_time
from .types.enums import PredictionArtifactType, TaskType

if TYPE_CHECKING:
    from .embedding_models import EmbeddingModelStore
    from .explain.local_sensitivity import OriginalCapture

logger = logging.getLogger(__name__)

COUNTS_FILE = '_prediction_counts.json'
COUNTS_DIR = '_prediction_counts'


@dataclass(frozen=True)
class PredictionTableRequest:
    query: ValidatedNativeQuery
    graph: NativeGraph
    timestamps: tuple[int, ...]
    index_path: str
    tt_id: str
    task_dataset: TaskDatasetMaterializeSpec
    compiler_options: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class GeneratedPredictionTable:
    staging_dir: str
    table_path: str
    row_count: int
    tt_id: str
    row_failures: Mapping[str, Any] | None = None
    skipped_rows_dir: str | None = None


@dataclass(frozen=True)
class PreparedCustomPredictionTable:
    """Connector-staged prediction rows ready for DiskGraph."""

    parquet_path: str
    time_column: str = "TIMESTAMP"

    def __post_init__(self) -> None:
        if not self.parquet_path:
            raise ValueError("custom prediction table requires a path")


def _validate_forecast_checkpoint(trainer: Any, task: Any) -> None:
    """Reject a checkpoint whose fitted forecast inputs differ from task."""
    if ((trainer.year_over_year_encoder is not None)
            != task.has_year_over_year_labels):
        raise ValueError("Forecast checkpoint year-over-year mismatch")
    fitted = (trainer.encoders.encoders.get(task.train_table.name)
              if trainer.encoders is not None else None)
    if fitted is None or any(
            value.column_name not in fitted
            for value in task.encoder_inputs.get(task.train_table.name, ())):
        raise ValueError("Forecast checkpoint lacks feature encoders")


def generate_prediction_table(
    request: PredictionTableRequest,
    *,
    runtime: Any | None = None,
) -> GeneratedPredictionTable:
    """Compile PQL in prediction mode and retain its TT-NG staging bundle."""

    runtime = runtime or diskgraph
    query = request.query
    options: dict[str, Any] = {
        "query": query.query,
        "timestamps": list(request.timestamps),
        "task_type": query.task_type,
        "input_timestamp_unit": "nanoseconds",
        "is_prediction": True,
        "target_stype": query.target_stype,
        "entity_time_col": request.graph.table(query.entity_table).time_column,
    }
    forecast_options = dict(request.compiler_options or {})
    allowed = {"lag_offsets_secs", "yoy_offsets_secs", "future_offsets_secs"}
    if (forecast_options.keys() - allowed
            or forecast_options and query.task_type != "forecasting"):
        raise ValueError(
            "prediction compiler_options require a forecasting query and "
            "only support forecast offsets")
    if query.query_type == "temporal" and request.timestamps:
        minimum, _, _ = _temporal_target_time_range(query, request.index_path)
        aggregation = query.query.get_all_target_aggregations()[0]
        table_name = str(aggregation.time_col).rsplit(".", 1)[0]
        for timestamp in request.timestamps:
            error = validate_anchor_time(Timestamp(timestamp, unit="ns"),
                                         minimum, table_name)
            if error is not None:
                raise ValueError(f"{error.title}. {error.message}")
    compiler = runtime.DiskGraphPlanCompiler(index_path=request.index_path)
    # Future targets belong to training only. Prediction retains the fitted
    # historical feature layout without asking the compiler for labels.
    forecast_options.pop("future_offsets_secs", None)
    options.update(forecast_options)
    if query.task_family == "link_prediction":
        options.update({
            "lp_prediction_mode": "LHS",
            "list_distinct_target_is_array": True,
        })
    plan_json = compiler.compile(**options)
    plan_json = apply_reference_resolution(
        plan_json,
        entity_node_type=query.entity_table,
        rhs_node_type=None,
        resolve_link_targets=False,
        is_static_link=False,
        rhs_is_temporal=False,
    )
    generated = runtime.execute_tt_gen(
        plan_json,
        request.index_path,
        request.tt_id,
    )
    staging_dir = generated.get("staging_dir")
    table_path = generated.get("tt_parquet_path")
    row_count = int(generated.get("row_count") or 0)
    if not isinstance(staging_dir, str) or not staging_dir:
        raise RuntimeError(
            "prediction execute_tt_gen result missing staging_dir")
    if not isinstance(table_path, str) or not table_path:
        raise RuntimeError(
            "prediction execute_tt_gen result missing tt_parquet_path")
    if row_count <= 0:
        raise RuntimeError("prediction query produced no rows")
    return GeneratedPredictionTable(
        staging_dir=staging_dir,
        table_path=table_path,
        row_count=row_count,
        tt_id=request.tt_id,
    )


def generate_custom_prediction_table(
    request: PredictionTableRequest,
    custom_table: PreparedCustomPredictionTable,
    *,
    runtime: Any | None = None,
) -> GeneratedPredictionTable:
    """Build the standard predict-stage bundle from caller-supplied rows."""
    if not isinstance(custom_table, PreparedCustomPredictionTable):
        raise TypeError(
            "custom_table must be PreparedCustomPredictionTable")
    if not Path(custom_table.parquet_path).exists():
        raise RuntimeError("custom prediction table parquet does not exist: "
                           f"{custom_table.parquet_path!r}")
    runtime = runtime or diskgraph
    entity = request.graph.table(request.query.entity_table)
    result = runtime.build_prediction_table_artifacts_for_existing_table(
        output_path=custom_table.parquet_path,
        input_timestamp_unit="nanoseconds",
        tt_id=request.tt_id,
        split_stats_config={
            "entity_table": request.query.entity_table,
            "entity_pk_column": entity.primary_key or "",
        },
        train_table_col_stats_config={
            "target_stype": request.query.target_stype,
            "time_col": custom_table.time_column,
        },
        index_path=request.index_path,
        target_entity_table=request.query.rhs_node_type,
        task_type=request.query.task_type,
    )
    if not isinstance(result, Mapping):
        raise RuntimeError(
            "custom prediction-table builder did not return a mapping")
    staging_dir = result.get("staging_dir")
    table_path = result.get("tt_parquet_path")
    row_count = int(result.get("row_count") or 0)
    if not isinstance(staging_dir, str) or not staging_dir:
        raise RuntimeError(
            "custom prediction-table builder result missing staging_dir")
    if not isinstance(table_path, str) or not table_path:
        raise RuntimeError(
            "custom prediction-table builder result missing tt_parquet_path")
    failures = result.get("row_failures")
    failures = failures if isinstance(failures, Mapping) else None
    if row_count <= 0 and not (failures or {}).get("skipped_rows"):
        raise RuntimeError("custom prediction table contains no rows")
    return GeneratedPredictionTable(
        staging_dir=staging_dir,
        table_path=table_path,
        row_count=row_count,
        tt_id=request.tt_id,
        row_failures=failures,
        skipped_rows_dir=result.get("skipped_rows_dir"),
    )


def table_anchor_range(table_path: str) -> tuple[int, int]:
    """First and last anchor of a prediction table, in nanoseconds.

    Reads the Parquet footer statistics, and a row group's anchor column
    only when its footer has none, so memory does not grow with the rows.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    first: int | None = None
    last: int | None = None
    for path in ds.dataset(table_path, format="parquet").files:
        table = pq.ParquetFile(path)
        column = table.schema_arrow.get_field_index("TIMESTAMP")
        if column < 0:
            raise ValueError("prediction table has no TIMESTAMP column")
        kind = table.schema_arrow.field(column).type
        for group in range(table.metadata.num_row_groups):
            if table.metadata.row_group(group).num_rows == 0:
                continue
            stats = table.metadata.row_group(group).column(column).statistics
            if stats is not None and stats.has_min_max:
                low = pa.scalar(stats.min_raw, kind)
                high = pa.scalar(stats.max_raw, kind)
            else:
                bounds = pc.min_max(
                    table.read_row_group(group, ["TIMESTAMP"]).column(0))
                low, high = bounds["min"], bounds["max"]
            if not low.is_valid:
                continue
            low = low.cast(pa.timestamp("ns")).value
            high = high.cast(pa.timestamp("ns")).value
            first = low if first is None else min(first, low)
            last = high if last is None else max(last, high)
    if first is None or last is None:
        raise ValueError("prediction table has no anchor times")
    return first, last


def link_prediction_anchor(timestamps: Sequence[int], table_path: str) -> int:
    """The one anchor of a temporal link-prediction table, in nanoseconds.

    A generated table carries its anchor in ``timestamps``; a custom table
    carries it in its own rows.
    """
    first, last = ((min(timestamps), max(timestamps))
                   if timestamps else table_anchor_range(table_path))
    require_single_anchor(first, last)
    return first


def materialize_prediction_task(
    request: PredictionTableRequest,
    generated: GeneratedPredictionTable,
    *,
    graph_index_id: str,
    runtime: Any | None = None,
) -> TaskDatasetMaterializeResult:
    """Ingest the retained prediction table and write a predict-only bundle."""

    runtime = runtime or diskgraph
    forecasting = (request.query.task_type == "forecasting"
                   and request.compiler_options is not None)
    anchors = request.timestamps
    if request.query.task_type == "temporal_link_prediction":
        anchors = (link_prediction_anchor(anchors, generated.table_path), )
    candidate_filter = candidate_row_filter(
        request.query.query,
        to_api_graph(request.graph),
        task_type=TaskType(request.query.task_type),
        index_path=request.index_path,
        runtime=runtime)
    ingested = runtime.execute_tt_ingest(
        staging_dir=generated.staging_dir,
        index_path=request.index_path,
        tt_id=request.tt_id,
        predict_stage_name="predict",
    )
    if not isinstance(ingested, Mapping):
        raise RuntimeError("prediction execute_tt_ingest returned no manifest")
    task_dataset = ingested.get("task_dataset")
    if not isinstance(task_dataset, Mapping):
        raise RuntimeError(
            "prediction execute_tt_ingest result missing task_dataset")
    stages = task_dataset.get("stages")
    predict = stages.get("predict") if isinstance(stages, Mapping) else None
    if not isinstance(predict, Mapping):
        raise RuntimeError("prediction task dataset missing predict stage")
    table_name = predict.get("table_name")
    row_count = predict.get("row_count")
    index_path = predict.get("index_path")
    if not isinstance(table_name, str) or not table_name:
        raise RuntimeError("prediction stage missing table_name")
    if not isinstance(row_count, int) or row_count < 0:
        raise RuntimeError("prediction stage has invalid row_count")
    if not isinstance(index_path, str) or not index_path:
        raise RuntimeError("prediction stage missing index_path")
    extension_path = task_dataset.get("tt_extension_path")
    if not isinstance(extension_path, str) or not extension_path:
        extension_path = os.path.join(
            request.index_path,
            "train_tables",
            request.tt_id,
        )

    feature_schema = request.task_dataset.feature_schema
    if forecasting:
        feature_schema = deepcopy(feature_schema)
        features = feature_schema["node_types"][
            request.task_dataset.train_table_name]
        features["feature_columns"] = [
            column for column in features["feature_columns"]
            if column != FUTURE_LABELS_COL
        ]
        features["column_specs"] = [
            column for column in features["column_specs"]
            if column["column_name"] != FUTURE_LABELS_COL
        ]
    spec = replace(
        request.task_dataset,
        tt_manifest_path=os.path.join(extension_path, "manifest.json"),
        train_table_name=(request.task_dataset.train_table_name
                          if forecasting else table_name),
        feature_schema=feature_schema,
    )
    stage_counts = {"predict": row_count}
    stage_table_refs = {
        "predict": {
            "table_name": table_name,
            "index_path": index_path,
            "storage_kind": "diskgraph_table",
        }
    }
    stage_seed_times = None
    if anchors:
        stage_seed_times = {"predict": [min(anchors), max(anchors)]}
    manifest_path = write_thin_manifest(
        spec,
        graph_index_id=graph_index_id,
        graph_index_path=request.index_path,
        stats={},
        stage_counts=stage_counts,
        stage_seed_times=stage_seed_times,
        stage_table_refs=stage_table_refs,
        has_time=True,
        has_weight=False,
        column_stats=False,
        predict_candidate_filter=candidate_filter,
    )
    bundle_dir = os.path.dirname(manifest_path)
    runtime_manifest_path = write_flat_manifest(
        spec,
        bundle_dir=bundle_dir,
        graph_index_path=request.index_path,
        stage_index_path=extension_path,
        stage_counts=stage_counts,
        stage_table_refs=stage_table_refs,
        has_time=True,
        has_weight=False,
    )
    return TaskDatasetMaterializeResult(
        manifest_path=manifest_path,
        runtime_manifest_path=runtime_manifest_path,
        bundle_dir=bundle_dir,
    )


__all__ = [
    "GeneratedPredictionTable",
    "PreparedCustomPredictionTable",
    "PredictionTableRequest",
    "generate_prediction_table",
    "generate_custom_prediction_table",
    "link_prediction_anchor",
    "materialize_prediction_task",
    "score_prediction",
    "table_anchor_range",
]


def _prediction_worker_entry(
    score_worker: Callable[..., Any],
    worker_id: int,
    error_sender: Any,
    worker_kwargs: Mapping[str, Any],
) -> None:
    r"""Run one scorer in an isolated process and report a short failure."""
    try:
        result = score_worker(worker_id=worker_id, **worker_kwargs)
    except BaseException as error:
        error_sender.send((type(error).__name__, str(error)[:4096]))
        raise
    else:
        error_sender.send(result)
    finally:
        error_sender.close()


def _run_prediction_workers(
    worker_count: int,
    score_worker: Callable[..., Any],
    worker_kwargs: Mapping[str, Any],
) -> list[Any]:
    r"""Run scorers in spawned sibling processes and wait for every worker.

    Each scorer creates a PyTorch DataLoader process pool. A spawned scorer
    starts with independent Python, CUDA, lock, and DataLoader state.
    """
    context = mp.get_context('spawn')
    workers = []
    try:
        for worker_id in range(worker_count):
            error_receiver, error_sender = context.Pipe(duplex=False)
            process = context.Process(
                target=_prediction_worker_entry,
                args=(score_worker, worker_id, error_sender, worker_kwargs),
                name=f'kumo-bp-{worker_id}',
            )
            try:
                process.start()
            except BaseException:
                error_sender.close()
                error_receiver.close()
                raise
            error_sender.close()
            workers.append((worker_id, process, error_receiver))
    except BaseException:
        for _, process, error_receiver in workers:
            if process.is_alive():
                process.terminate()
            process.join()
            process.close()
            error_receiver.close()
        raise

    failures = []
    results = []
    for worker_id, process, error_receiver in workers:
        process.join()
        try:
            report = error_receiver.recv() if error_receiver.poll() else None
        except EOFError:
            report = None
        error_receiver.close()
        results.append(report)
        exit_code = process.exitcode
        process.close()
        if exit_code:
            detail = (report[1] or report[0]) if report else (
                f'exited with code {exit_code}')
            error = RuntimeError(
                f'Prediction worker {worker_id} failed: {detail}')
            logger.error('%s', error)
            failures.append(error)
    if failures:
        raise failures[0]
    return results


def _prediction_worker_devices(
    num_workers: int,
    accelerator: str = 'auto',
) -> Tuple[Optional[int], ...]:
    r"""Assign concurrent scorers to distinct visible CUDA devices.

    ``None`` leaves Lightning's automatic non-CUDA selection in charge. A
    CUDA run with more workers than visible devices is rejected because every
    process loads its own checkpoint copy.
    """
    if num_workers == 1:
        return (None, )
    if accelerator in {'cpu', 'mps'}:
        return (None, ) * num_workers

    import torch

    count = torch.cuda.device_count()
    if count == 0:
        return (None, ) * num_workers
    if num_workers > count:
        raise ValueError(
            f'num_workers={num_workers} requires {num_workers} visible CUDA '
            f'devices, but only {count} are visible')
    return tuple(range(num_workers))


class _PredictionWorkerConfig(NamedTuple):
    worker_count: int
    devices: Tuple[Optional[int], ...]
    manifest_path: str
    bundle_dir: str
    model_dir: str
    run_id: str
    artifacts: FrozenSet[PredictionArtifactType]
    top_k: Optional[int]
    extra_fields: Optional[Dict[str, List[str]]]
    job_start_time: Optional[datetime]
    pred_time_col_name: Optional[str]
    output_dir: str
    attempt_id: str
    graph_snapshot_id: str
    source_config_sha256: str
    runtime_config_sha256: str
    binary_threshold: Optional[float]
    task_options: Optional[Dict[str, Optional[int]]]
    embedding_models: Optional[EmbeddingModelStore] = None
    ignore_time_col: bool = False
    accelerator: str = 'auto'
    count_edges: Optional[Dict[str, Tuple[float, ...]]] = None
    original_capture: OriginalCapture | None = None
    batch_size: int | None = None
    matmul_precision: str | None = None


def _original_capture_support(task: Any, trainer: Any) -> tuple[bool, bool]:
    """Whether the scorer supports gradients, and graph and walk evidence.

    Gradients differentiate a decoded scalar, so they require MSE regression.
    Binary walks explain the BCE class logit.
    """
    task_type = task.task_type.value
    if task_type == 'regression':
        from kumo_core.train.loss import MSELoss, loss_resolver
        supported = isinstance(loss_resolver(task.task_type, trainer.loss), MSELoss)
        return supported, supported
    if task_type == 'binary_classification':
        return False, trainer.loss in (None, 'binary_cross_entropy_loss')
    return False, False


def _score_prediction_shard(
    *,
    worker_id: int,
    config: _PredictionWorkerConfig,
    manifest: Any = None,
    encoders: Any = None,
    diskgraph_runtime: DiskgraphTrainingRuntime | None = None,
) -> Any:
    r"""Load and score one prediction-table shard in its worker process.

    An in-process caller passes the ``manifest`` and ``encoders`` it already
    loaded, so each is parsed and held once.
    """
    from kumo_core.task_dataset import DiskgraphTaskManifest
    from kumo_core.train.diskgraph_nested_trainer import DiskgraphNestedTrainer

    if manifest is None:
        manifest = DiskgraphTaskManifest.load(config.manifest_path)
    trainer = DiskgraphNestedTrainer.load_prediction(
        manifest=manifest,
        model_dir=config.model_dir,
        bundle_dir=config.bundle_dir,
        run_id=config.run_id,
        encoders=encoders,
        task_options=config.task_options,
        binary_threshold=config.binary_threshold,
        embedding_models=config.embedding_models,
        accelerator=config.accelerator,
        device=config.devices[worker_id],
        matmul_precision=config.matmul_precision,
        diskgraph_runtime=diskgraph_runtime,
    )
    task = trainer.task
    if manifest.task_type == "forecasting":
        _validate_forecast_checkpoint(trainer, task)
    from kumo_core.score_counts import Counts
    from kumo_core.train.artifact_stats import PredictionArtifactStatsCollector
    shard_attempt = f'{config.attempt_id}-{worker_id}'
    counts = (None if config.count_edges is None else Counts(
        dict(config.count_edges)))
    generation = (Path(config.output_dir) / '_attempts' /
                  f'runtime-{worker_id:05d}' / shard_attempt)
    collector = PredictionArtifactStatsCollector(
        str(generation),
        tuple(sorted(config.artifacts, key=lambda kind: kind.value)))
    local_options = {}
    unsupported_root = None
    capture = config.original_capture
    if capture is not None:
        gradients, evidence = _original_capture_support(task, trainer)
        if not evidence:
            if capture.on_unsupported != 'record':
                raise ValueError(
                    'Original scoring evidence requires scalar MSE regression '
                    'or BCE binary classification')
            unsupported_root = Path(capture.root)
            capture = None
        elif not gradients and capture.on_unsupported != 'record':
            from kumo_core.explain.local_sensitivity import (
                GRADIENTS_REQUIRE_MSE_REGRESSION,
            )
            raise ValueError(GRADIENTS_REQUIRE_MSE_REGRESSION)
    if capture is not None:
        from kumo_core.explain.local_sensitivity import bundle_fingerprints
        from kumo_core.train.diskgraph_nested_trainer import _edge_types_from_index_metadata
        local_options['local_sensitivity'] = {
            'root': capture.root,
            'scoring_graph': capture.scoring_graph,
            'walk_attribution': capture.walk_attribution,
            'on_unsupported': capture.on_unsupported,
            'provenance': {
                'run_id': config.run_id,
                'graph_snapshot_id': config.graph_snapshot_id,
                'source_config_sha256': config.source_config_sha256,
                'runtime_config_sha256': config.runtime_config_sha256,
                'model_reconstruction': {
                    'task': task.to_dict(),
                    'metadata': dict(manifest.metadata),
                    'feature_schema': dict(manifest.feature_schema),
                    'graph_runtime_metadata': {
                        'node_types': manifest.graph_runtime_metadata.get('node_types', []),
                        'edge_types': [{'src': src, 'rel': rel, 'dst': dst}
                                       for src, rel, dst in _edge_types_from_index_metadata(
                                           manifest.graph_runtime_metadata)],
                    },
                },
                **bundle_fingerprints(config.model_dir),
            },
        }
    trainer.predict(
        output_dir=str(generation),
        artifact_stats_collector=collector,
        task=task,
        return_predictions=(PredictionArtifactType.PREDICTIONS
                            in config.artifacts),
        return_embeddings=(PredictionArtifactType.EMBEDDINGS
                           in config.artifacts),
        top_k=config.top_k,
        output_extra_fields=config.extra_fields or None,
        job_start_time=config.job_start_time,
        pred_time_col_name=config.pred_time_col_name,
        ignore_time_col=config.ignore_time_col,
        partition_id=worker_id,
        total_partitions=config.worker_count,
        output_partition_ids=[worker_id],
        runtime_num_workers=config.worker_count,
        runtime_worker_id=worker_id,
        task_manifest=manifest,
        binary_labels=config.binary_threshold is not None,
        prediction_counts=counts,
        batch_size=config.batch_size,
        **local_options,
    )
    if unsupported_root is not None:
        marker = {
            'schema_version': 1, 'origin': 'original_forward',
            'complete': False, 'generation_closed': True, 'rows': 0,
            'status': 'unsupported',
            'reason': 'requires_mse_regression_or_bce_binary_classification',
            'status_counts': {'unsupported': manifest.stage_counts.get('predict', 0)},
        }
        # A retried shard may reuse only its identical, empty marker.
        try:
            unsupported_root.mkdir(parents=True)
        except FileExistsError:
            if (json.loads((unsupported_root / 'manifest.json').read_text()) != marker
                    or (unsupported_root / 'index.jsonl').read_bytes() != b''):
                raise
        else:
            (unsupported_root / 'index.jsonl').write_text('')
            (unsupported_root / 'manifest.json').write_text(json.dumps(marker))
    if counts is not None:
        from kumo_core.prediction_counts import save_counts

        path = Path(config.output_dir) / COUNTS_DIR / f'{shard_attempt}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        save_counts(counts, path)
    return _publish_scored_shard(
        collector, output_dir=config.output_dir, run_id=config.run_id,
        attempt_id=shard_attempt, graph_snapshot_id=config.graph_snapshot_id,
        source_config_sha256=config.source_config_sha256,
        runtime_config_sha256=config.runtime_config_sha256, worker_id=worker_id,
        worker_count=config.worker_count)


def score_prediction(
    *,
    materialized: Any,
    model_dir: str,
    run_id: str,
    scratch_dir: str,
    artifacts: FrozenSet[PredictionArtifactType],
    top_k: Optional[int] = None,
    extra_fields: Optional[Dict[str, List[str]]] = None,
    started: Optional[datetime] = None,
    num_workers: int = 1,
    output_dir: str | None = None,
    graph_snapshot_id: str,
    source_config_sha256: str,
    binary_threshold: float | None = None,
    task_options: Mapping[str, int | None] | None = None,
    embedding_models: EmbeddingModelStore | None = None,
    encoders: Any = None,
    accelerator: str = 'auto',
    count_edges: Mapping[str, Tuple[float, ...]] | None = None,
    original_capture: OriginalCapture | None = None,
    batch_size: int | None = None,
    matmul_precision: str | None = None,
    diskgraph_runtime: DiskgraphTrainingRuntime | None = None,
) -> Any:
    """Score partitions and publish bounded metadata using the hosted protocol.

    Rows stay in producer Parquet files. Workers return only small immutable
    manifest references; selection publishes after every scorer succeeds.
    ``encoders`` are the model's, if the caller already loaded them; only an
    in-process scorer reuses them. With ``count_edges``, scores are counted
    into ``COUNTS_FILE``. ``matmul_precision`` is the float32 matmul precision
    of every scorer's Lightning trainer; ``None`` keeps the default
    ``'medium'``. ``original_capture`` records evidence from this scoring
    pass; it requires CPU, one scorer, one seed per batch and predictions.
    ``diskgraph_runtime`` supplies caller-owned sampling for an in-process scorer;
    it cannot be transferred to spawned scorer processes.
    """
    from .prediction_options import validate_prediction_workers
    from .train.trainer import validate_matmul_precision
    validate_prediction_workers(num_workers)
    validate_matmul_precision(matmul_precision)
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError('batch_size must be a positive integer')
    if original_capture is not None and batch_size not in (None, 1):
        raise ValueError('Original scoring evidence requires one seed per batch')
    if original_capture is not None and (
            num_workers != 1 or accelerator != 'cpu'
            or PredictionArtifactType.PREDICTIONS not in artifacts):
        raise ValueError('Original scoring evidence requires CPU, one scorer, '
                         'and prediction output')
    if diskgraph_runtime is not None and num_workers != 1:
        raise ValueError("Cluster sampling requires prediction num_workers=1.")
    from .task_dataset import DiskgraphTaskManifest

    prediction_dir = Path(output_dir) if output_dir is not None else (
        Path(scratch_dir) / 'predict_output' / run_id)
    output_dir = str(prediction_dir)
    from kumo_core.train.artifact_manifest import (
        current_prediction_selection_ref,
        hash_prediction_config,
        load_current_prediction_selection_metadata,
        publish_prediction_selection,
    )
    if (prediction_dir / '_selected_artifacts.json').exists():
        selected = load_current_prediction_selection_metadata(output_dir)
        if (selected.job_id != run_id
                or selected.graph_snapshot_id != graph_snapshot_id
                or selected.source_config_sha256 != source_config_sha256
                or {item.artifact_type
                    for item in selected.artifacts} != set(artifacts)):
            raise ValueError(
                'Prediction output is already owned by another selection')
        return current_prediction_selection_ref(output_dir)
    runtime_config_sha256 = hash_prediction_config(
        str(Path(model_dir) / 'config.json'))
    manifest = DiskgraphTaskManifest.load(materialized.manifest_path)
    seed_count = manifest.stage_counts.get('predict')
    # Preserve the caller's existing no-output contract without launching a
    # scorer for an empty population or creating zero-sized partitions.
    if seed_count == 0:
        raise RuntimeError(
            'prediction was asked for output but wrote no parquet')
    worker_count = min(num_workers,
                       seed_count) if seed_count is not None else num_workers
    # Select per artifact, as hosted does, so the default output matches.
    selection = {
        artifact.value: (extra_fields or {}).get(artifact.value, [])
        for artifact in artifacts
    }
    time_options = resolve_prediction_time_options(manifest.task_type,
                                                   selection)
    attempt_id = uuid4().hex
    config = _PredictionWorkerConfig(
        worker_count=worker_count,
        devices=_prediction_worker_devices(worker_count, accelerator),
        manifest_path=materialized.manifest_path,
        bundle_dir=materialized.bundle_dir,
        model_dir=model_dir,
        run_id=run_id,
        artifacts=artifacts,
        top_k=top_k,
        extra_fields=selection,
        job_start_time=started if time_options.include_job_timestamp else None,
        pred_time_col_name=time_options.pred_time_col_name,
        ignore_time_col=time_options.ignore_time_col,
        output_dir=output_dir,
        attempt_id=attempt_id,
        graph_snapshot_id=graph_snapshot_id,
        source_config_sha256=source_config_sha256,
        runtime_config_sha256=runtime_config_sha256,
        binary_threshold=binary_threshold,
        task_options=(dict(task_options)
                      if task_options is not None else None),
        embedding_models=embedding_models,
        accelerator=accelerator,
        count_edges=None if count_edges is None else dict(count_edges),
        original_capture=original_capture,
        batch_size=batch_size,
        matmul_precision=matmul_precision,
    )
    if worker_count == 1:
        references = [
            _score_prediction_shard(worker_id=0, config=config,
                                    manifest=manifest, encoders=encoders,
                                    diskgraph_runtime=diskgraph_runtime)
        ]
    else:
        # Spawned scorers load their own copies.
        del manifest, encoders
        from .embedding_models import require_importable
        require_importable(embedding_models)
        references = _run_prediction_workers(worker_count,
                                             _score_prediction_shard,
                                             {'config': config})
    if count_edges is not None:
        _merge_counts(prediction_dir, attempt_id, worker_count)
    return publish_prediction_selection(
        references, job_id=run_id, selection_id=run_id,
        selection_attempt_id=attempt_id, canonical_output_root=output_dir,
        graph_snapshot_id=graph_snapshot_id,
        source_config_sha256=source_config_sha256, expected_shards=worker_count,
        expected_output_partitions=worker_count)


def _merge_counts(prediction_dir: Path, attempt_id: str,
                  worker_count: int) -> None:
    from kumo_core.prediction_counts import (
        ENTITIES,
        ITEMS,
        item_counts,
        save_counts,
        tally_dtype,
    )
    from kumo_core.score_counts import Counts

    parts = [
        prediction_dir / COUNTS_DIR / f'{attempt_id}-{worker_id}.json'
        for worker_id in range(worker_count)
    ]
    total = reduce(Counts.merge, (Counts.from_dict(json.loads(
        part.read_text())) for part in parts))
    items = [part.with_suffix('.npy') for part in parts
             if part.with_suffix('.npy').exists()]
    if items:
        tally = np.zeros(np.load(items[0], mmap_mode='r').shape,
                         tally_dtype(float(total.arrays[ENTITIES])))
        for part in items:
            np.add(tally, np.load(part, mmap_mode='r'), out=tally)
        total.arrays[ITEMS] = tally
        total = item_counts(total)
    save_counts(total, prediction_dir / COUNTS_FILE)


def _publish_scored_shard(
    collector: Any,
    *,
    output_dir: str,
    run_id: str,
    attempt_id: str,
    graph_snapshot_id: str,
    source_config_sha256: str,
    runtime_config_sha256: str,
    worker_id: int = 0,
    worker_count: int = 1,
) -> Any:
    """Publish a local scorer partition through the hosted ownership format."""
    from kumo_core.train.artifact_manifest import (
        PREDICTION_ARTIFACT_MANIFEST_VERSION,
        PredictionShardManifest,
        inventory_generation,
        prediction_shard_producer_abi,
        publish_shard_manifest,
    )
    from kumo_core.train.artifact_stats import PredictionArtifactStatsRequest

    # Each scorer owns one disjoint output partition; use writer statistics,
    # not estimated entity counts or a reread of the output.
    request = PredictionArtifactStatsRequest(
        attempt_id=attempt_id,
        job_id=run_id,
        runtime_config_sha256=runtime_config_sha256,
        output_dir=collector.output_dir,
        runtime_shard_id=worker_id,
        runtime_shard_count=worker_count,
        output_partition_start=worker_id,
        output_partition_stop=worker_id + 1,
        expected_artifact_types=collector.expected_artifact_types,
    )
    payload = collector.build_payload(request)
    if worker_count == 1 and not payload.written_partition_count:
        # The existing single-worker scorer also rejected missing Parquet.
        # Do not change hosted all-empty selection semantics here.
        raise RuntimeError(
            'prediction was asked for output but wrote no parquet')
    manifest = PredictionShardManifest(
        schema_version=PREDICTION_ARTIFACT_MANIFEST_VERSION,
        job_id=run_id,
        attempt_id=attempt_id,
        graph_snapshot_id=graph_snapshot_id,
        source_config_sha256=source_config_sha256,
        runtime_config_sha256=runtime_config_sha256,
        producer_abi=prediction_shard_producer_abi(worker_count),
        canonical_output_root=output_dir,
        generation_root=collector.output_dir,
        runtime_shard_id=worker_id,
        runtime_shard_count=worker_count,
        output_partition_start=worker_id,
        output_partition_stop=worker_id + 1,
        requested_artifacts=collector.expected_artifact_types,
        artifacts=inventory_generation(collector.output_dir,
                                       collector.expected_artifact_types,
                                       payload),
    )
    return publish_shard_manifest(manifest)


def publish_scored_output(collector: Any, **kwargs: Any) -> Any:
    """Publish one local scorer through the shared shard/selection protocol."""
    from kumo_core.train.artifact_manifest import publish_prediction_selection

    reference = _publish_scored_shard(collector, **kwargs)
    return publish_prediction_selection(
        [reference],
        job_id=kwargs["run_id"],
        selection_id=kwargs["run_id"],
        selection_attempt_id=kwargs["attempt_id"],
        canonical_output_root=kwargs["output_dir"],
        graph_snapshot_id=kwargs["graph_snapshot_id"],
        source_config_sha256=kwargs["source_config_sha256"],
        expected_shards=1,
        expected_output_partitions=1,
    )

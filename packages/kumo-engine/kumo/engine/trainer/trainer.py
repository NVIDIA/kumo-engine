# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Synchronous local model training, prediction, and bundle loading."""

import functools
import gc
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import time
import warnings
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import pandas as pd
from kumo_core.artifacts import PROVENANCE_FILE, bundle_task_options
from kumo_core.embedding_models import EmbeddingModelStore
from kumo_core.evaluation_counts import (
    at_k_summaries,
    baseline,
    class_names,
    evaluation_summaries,
)
from kumo_core.instrumentation import format_error
from kumo_core.model_plan import ModelPlan as CoreModelPlan
from kumo_core.model_plan import inferred_or_missing_type_to_none
from kumo_core.model_plan_conversion import public_model_plan_from_internal
from kumo_core.pquery import (
    build_generated_training_task_dataset,
    resolve_query_forecast,
)
from kumo_core.prediction_explanation_result import (
    PredictionExplanationOptions,
)
from kumo_core.resolved_task import check_prediction_plan
from kumo_core.summaries import Note, Scalar, Summary
from kumo_core.train.artifact_manifest import PredictionSelectionRef
from kumo_core.training.config import FitMode
from kumo_core.training.explain_aggregation import aggregate_subgraph_features
from kumo_core.training.workflow import TrainingWorkflowRequest
from kumo_core.types import ExplainMethod, PredictionArtifactType
from kumoapi.model_plan import ModelPlan, TrainingTableGenerationPlan
from kumoapi.plugin import (
    BUNDLE_ID_KEY,
    ModelAliasingSink,
    ModelFetchingSink,
    ModelPublishingSink,
    ModelRegistryLocation,
    PublishedModel,
    SourceConnector,
)
from kumoapi.train import TrainingStage
from kumoapi.typing import check_prediction_precision
from typing_extensions import Self

from kumo.engine import _deps as dependency
from kumo.engine._artifact_repository import ArtifactHandle
from kumo.engine._data_summaries import (
    snapshot_summaries,
    split_summaries,
    table_details,
    target_edges,
    training_table_details,
)
from kumo.engine._deps import Dependencies
from kumo.engine._embeddings import (
    no_encoder_inference_warnings,
    require_embedding_models,
    require_text_encoders,
    require_trained_embedding_models,
    with_text_encoders,
)
from kumo.engine._events import Event, EventEmitter, query_sha256
from kumo.engine._manifest import (
    FIT_ROLES,
    Dependency,
    ModelManifest,
    PredictionManifest,
    PredictionOutput,
    RunScoring,
    TrackingRef,
    artifact_summaries,
)
from kumo.engine._mlops import full_error, warn_failure
from kumo.engine._predictor import TRAINER_PREDICTOR
from kumo.engine._prep_cost import prep_summaries
from kumo.engine._scratch import new_run_id, trainer_scratch_dir
from kumo.engine._tracking import (
    RunSpec,
    TrackingSession,
    as_tracking,
    logged_names,
    system_metrics,
)
from kumo.engine.connector.base import Connector
from kumo.engine.connector.source_table import SourceTable
from kumo.engine.evidence import EvidenceConfig
from kumo.engine.explain._artifacts import explanation_trial
from kumo.engine.explain.results import (
    PredictionExplanations,
    TrainingExplanations,
)
from kumo.engine.graph import (
    GraphSnapshot,
    index_timestamp_precision,
    report_other_graph,
)
from kumo.engine.pquery.prediction_table import PredictionTable
from kumo.engine.pquery.training_table import TrainingTable
from kumo.engine.trainer import _run_manifest
from kumo.engine.trainer._provenance import (
    FitRecord,
    bundle_manifest,
    read_provenance,
    record_derivation,
)
from kumo.engine.trainer._run_spec import (
    FitContext,
    fit_spec,
    fitted_spec,
    registry_metrics,
)
from kumo.engine.trainer._scoring import (
    ScoringDefaults,
    normalized_scoring_defaults,
    read_scoring_defaults,
    write_scoring_defaults,
)
from kumo.engine.trainer._spec import (
    HOLDOUT_META_ROLE,
    HOLDOUT_ROLE,
    SPEC_FILE,
    listed_file,
    read_bundle_artifact_paths,
    read_training_spec,
    write_training_spec,
)
from kumo.engine.trainer.output_config import (
    SERVING_OPTION_PREFIX,
    SERVING_SNAPSHOT_KEY,
    ModelOutputConfig,
    PredictionOutputConfig,
    check_model_location,
)

if TYPE_CHECKING:
    from kumo.engine._explainability import ExplainabilityView
    from kumo.engine._explainability._prediction import (
        PredictionExplainabilityView,
    )
    from kumo.engine._monitoring import DriftReport, EvaluationResult

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    r"""Metrics and on-disk artifacts produced by :meth:`Trainer.fit`.

    `published_model` records the destination's assigned name, version and URI
    when `fit()` exports the bundle. It is `None` without an export.
    `registered_model` is the version a `kumo.MLOps` ``registry`` registered.
    A loaded model's is the registered version it was loaded from, and
    `registered_alias` is the alias it was registered with or loaded by.

    `holdout_path` is the published model's holdout Parquet file written by
    `fit()`, or `None` when it has none (no holdout task, or a model refit on
    the full data). The bundle carries a copy (`holdout.parquet`), so a model
    loaded with `Trainer.load` or `Trainer.load_from_connector` has it too;
    bundles from before this copy was added have none. The file is capped at
    1 GiB in memory; `holdout_truncated` is true when rows were dropped to fit,
    and `None` when the size record could not be read.
    `explanations` lazily reads retained training diagnostics. Restoring a model
    bundle alone leaves these diagnostics unavailable.
    """

    metrics: Dict[str, float]
    artifact_paths: Dict[str, str]
    bundle_dir: Path
    published_model: Optional[PublishedModel] = None
    holdout_path: Optional[Path] = None
    holdout_truncated: Optional[bool] = False
    bundle_id: Optional[str] = None
    registered_model: Optional[PublishedModel] = None
    registered_alias: Optional[str] = None
    scoring_defaults: ScoringDefaults = field(default_factory=ScoringDefaults)
    _trainer: Optional['Trainer'] = field(default=None, repr=False,
                                          compare=False)
    _summaries: Tuple[Summary, ...] = field(default=(), repr=False,
                                            compare=False)
    _tracking: Optional[TrackingRef] = field(default=None, repr=False,
                                             compare=False)
    explanations: TrainingExplanations = field(
        default_factory=TrainingExplanations.unavailable)

    @property
    def id(self) -> Optional[str]:
        """The bundle id."""
        return self.bundle_id

    @property
    def metric_history(self) -> Optional[Dict[str, Any]]:
        """Per-epoch metrics for every search trial, or ``None`` if absent.

        Reads the training progress record kept in the bundle. It needs no
        tracker and excludes refit epochs. A ``fit()`` result reads the file
        from the trainer scratch directory, so export and reload the model to
        keep the history after that directory is removed. Non-finite metric
        values read as ``None``.
        """
        path = self.artifact_paths.get('metric_history')
        return (None if path is None else json.loads(
            Path(path).read_text(encoding='utf-8'),
            parse_constant=lambda _: None))

    @property
    def manifest(self) -> Optional[ModelManifest]:
        """The bundle manifest, if any."""
        return read_provenance(self.bundle_dir)

    @property
    def snapshot_id(self) -> Optional[str]:
        """The id of the training snapshot."""
        if not (self.bundle_dir / SPEC_FILE).is_file():
            return None
        return read_training_spec(self.bundle_dir).snapshot_id

    @property
    def tracking(self) -> Optional[TrackingRef]:
        """The experiment tracker's run of the fit, if tracked."""
        manifest = self.manifest
        return self._tracking or (None if manifest is None else
                                  manifest.tracking)

    def visualize(self) -> 'ExplainabilityView':
        """The model's evaluation and explanation widget.

        Displayed in a notebook cell, it shows how the model scores on the
        holdout against simple baselines and the last-epoch training score, and
        which input columns it relies on. It reads the files this fit left
        on disk; a result restored from a bundle alone shows what the bundle
        holds. ``.html()`` returns the same widget as self-contained HTML.
        """
        from kumo.engine._explainability import ExplainabilityView

        return ExplainabilityView(self)

    def predict(self, *args: Any, **kwargs: Any) -> 'PredictionResult':
        """Score with this model, as :meth:`Trainer.predict`."""
        return self._model('predict').predict(*args, **kwargs)

    def export(self, config: Any) -> PublishedModel:
        """Publishes the bundle to a ``ModelOutputConfig`` or ``MLOps``."""
        from kumo.engine._mlops import MLOps

        if isinstance(config, MLOps):
            if config.registry is None:
                raise ValueError('export(cfg) registers at cfg.registry, '
                                 'which is not set.')
            tracker = as_tracking(config.tracking)
            if tracker is not None and tracker.register is not None:
                return cast(PublishedModel, _with_metrics(
                    tracker.register(self, config.registry),
                    registry_metrics(self)))
            config = _connector_registry(config, self.snapshot_id)
        _require_publisher(config)
        return _publish(self.bundle_dir, self.bundle_id,
                        registry_metrics(self), config)[0]

    def with_scoring_defaults(self,
                              defaults: ScoringDefaults) -> 'TrainingResult':
        """A copy of this model whose ``predict`` applies ``defaults``."""
        from kumo_core.artifacts import bundle_task_type

        if self._trainer is None:
            raise RuntimeError('This result has no model; use Trainer.load on '
                               'its bundle_dir.')
        defaults = normalized_scoring_defaults(
            defaults, bundle_task_type(self.artifact_paths))
        bundle_dir = trainer_scratch_dir(new_run_id()) / 'derived-model'
        shutil.copytree(self.bundle_dir, bundle_dir,
                        copy_function=_link_or_copy)
        write_scoring_defaults(bundle_dir, defaults)
        try:
            record_derivation(bundle_dir, self.bundle_dir, self.bundle_id)
        except Exception as error:
            warnings.warn(
                f"Could not record the parent model in _provenance.json: "
                f"{error}", UserWarning, stacklevel=2)
        result = Trainer._load_bundle(
            bundle_dir, self._trainer._embedding_models,
            accelerator=self._trainer._accelerator,
            matmul_precision=self._trainer._matmul_precision).result
        assert result is not None
        return result

    def evaluate(self, *args: Any, **kwargs: Any) -> 'EvaluationResult':
        """Evaluate a run of this model, as :meth:`Trainer.evaluate`."""
        return self._model('evaluate').evaluate(*args, **kwargs)

    def score_drift(self, *args: Any, **kwargs: Any) -> 'DriftReport':
        """Score drift of a run of this model, as :meth:`Trainer.score_drift`."""
        return self._model('score_drift').score_drift(*args, **kwargs)

    def _model(self, call: str) -> 'Trainer':
        trainer = self._trainer
        if trainer is None:
            raise RuntimeError(f'This result has no model to {call} with; '
                               'use Trainer.load on its bundle_dir.')
        current = trainer._training_result
        if current is None or current.bundle_dir != self.bundle_dir:
            trainer = Trainer._load_bundle(
                self.bundle_dir, trainer._embedding_models,
                accelerator=trainer._accelerator,
                matmul_precision=trainer._matmul_precision)
            self._trainer = trainer
        return trainer

    def holdout_df(self) -> pd.DataFrame:
        r"""Read the holdout predictions as a pandas DataFrame.

        Raises `FileNotFoundError` if no holdout was produced. Reads the whole
        file into memory; check `holdout_truncated` for dropped rows.
        """
        if self.holdout_path is None:
            raise FileNotFoundError(
                'No holdout dataframe was produced for this result')
        if self.holdout_truncated:
            logger.warning('Holdout dataframe was truncated to fit the size '
                           'cap; it does not contain every holdout row.')
        elif self.holdout_truncated is None:
            logger.warning('Holdout truncation is unknown; it may not contain '
                           'every holdout row.')
        return pd.read_parquet(self.holdout_path)


@dataclass(frozen=True)
class PredictionResult:
    r"""Durable prediction output. Rows stay on disk until ``frame`` is read.

    ``num_rows`` reads bounded producer metadata; ``files`` resolves selected
    Parquet files. Accessing ``frame`` explicitly collects the whole result
    into memory and is intended only for outputs that fit in memory.
    """

    selection: Optional[PredictionSelectionRef]
    artifact_type: PredictionArtifactType
    _tracking: Optional[TrackingRef] = field(default=None, compare=False,
                                             repr=False)
    _exported: Optional['_Export'] = field(default=None, compare=False,
                                           repr=False)

    explanations: PredictionExplanations = field(
        default_factory=PredictionExplanations.unavailable)

    _evidence_reason: Optional[str] = field(default=None, repr=False)
    _evidence_provenance: dict = field(default_factory=dict, repr=False)

    @property
    def evidence(self):
        """Portable evidence view; export explicitly before cleaning scratch."""
        from kumo.engine.evidence import PredictionEvidenceBundle
        return PredictionEvidenceBundle.from_result(
            self, provenance={
                **self._evidence_provenance, "original_evidence_unavailable_reason":
                self._evidence_reason
            })

    def visualize(self) -> 'PredictionExplainabilityView':
        """Display retained batch cohorts and subgraphs without running
        prediction."""
        from kumo.engine._explainability._prediction import (
            PredictionExplainabilityView,
        )

        manifest = (self.manifest if self.selection is not None
                    or self._exported is not None else None)
        run_id = self.selection.job_id if self.selection is not None else None
        return PredictionExplainabilityView(self.explanations, manifest, run_id)

    @property
    def tracking(self) -> Optional[TrackingRef]:
        return self._tracking

    @classmethod
    def load_from_connector(cls, connector: Connector, *,
                            path: str) -> 'PredictionResult':
        r"""Load a complete Parquet export, downloaded when first read."""
        import weakref

        from pyarrow.fs import FileType

        from kumo.engine._manifest import read_manifest
        from kumo.engine._mlops import on_root

        connector, path = on_root(connector, path)
        filesystem, root = _export_root(connector, path)
        if (filesystem.get_file_info(f'{root}/_SUCCESS').type
                == FileType.NotFound and filesystem.get_file_info(
                    f'{root}/predictions/_SUCCESS').type == FileType.File):
            root, path = f'{root}/predictions', f"{path.rstrip('/')}/predictions"
        _require_success(filesystem, root, path)
        local = _fetch_dir('fetched-predictions-')
        try:
            with filesystem.open_input_stream(
                    f'{root}/{PROVENANCE_FILE}') as reader:
                (local / PROVENANCE_FILE).write_bytes(reader.read())
        except OSError:
            pass
        manifest = read_manifest(local / PROVENANCE_FILE, PredictionManifest)
        here = str(_run_manifest.destination_record(connector,
                                                    path).location).rstrip('/')
        kind = next((PredictionArtifactType(record.artifact.upper())
                     for record in (manifest and manifest.outputs or [])
                     if str(record.destination.location).rstrip('/') == here),
                    PredictionArtifactType.EMBEDDINGS
                    if root.rsplit('/', 1)[-1] == 'embeddings' else
                    PredictionArtifactType.PREDICTIONS)
        exported = _Export(filesystem, root, local, kind)
        weakref.finalize(exported, shutil.rmtree, str(local), True)
        return cls(None, kind, _exported=exported)

    @property
    def id(self) -> Optional[str]:
        if self.selection is not None:
            return self.selection.job_id
        manifest = self.manifest
        return None if manifest is None else manifest.id

    @property
    def _manifest_path(self) -> Path:
        if self._exported is not None:
            return self._exported.local / PROVENANCE_FILE
        return Path(self.selection.pointer_path).parent / PROVENANCE_FILE

    @property
    def manifest(self) -> Optional[PredictionManifest]:
        from kumo.engine._manifest import read_manifest

        return read_manifest(self._manifest_path, PredictionManifest)

    @property
    def bundle_id(self) -> Optional[str]:
        manifest = self.manifest
        return None if manifest is None else manifest.parents.model.id

    @property
    def snapshot_id(self) -> Optional[str]:
        manifest = self.manifest
        return None if manifest is None else manifest.parents.snapshot.id

    @property
    def requested_rows(self) -> Optional[int]:
        r"""Entities asked for, from the run's manifest."""
        return self._table_count('requested_rows')

    @property
    def scored_rows(self) -> Optional[int]:
        r"""Entities scored, from the run's manifest."""
        return self._table_count('scored_rows')

    @property
    def skipped_rows(self) -> Optional[int]:
        r"""Requested entities that were not scored."""
        return self._table_count('skipped_rows')

    def _table_count(self, name: str) -> Optional[int]:
        manifest = self.manifest
        return None if manifest is None else getattr(
            manifest.prediction_table, name)

    @property
    def num_rows(self) -> int:
        if self._exported is not None:
            from pyarrow import parquet
            return sum(
                parquet.ParquetFile(path).metadata.num_rows
                for path in self.files)
        from kumo_core.train import artifact_manifest
        selected = artifact_manifest.load_prediction_selection(
            self.selection, validate_objects=False)
        return next(item.num_rows for item in selected.artifacts
                    if item.artifact_type is self.artifact_type)

    @property
    def files(self) -> tuple[str, ...]:
        from kumo_core.train import artifact_manifest
        if self._exported is not None:
            if self._exported.kind is not self.artifact_type:
                raise ValueError(
                    f'This export holds {self._exported.kind.value.lower()}')
            return self._exported.files()
        resolved = artifact_manifest.resolve_prediction_selection_artifact(
            self.selection, self.artifact_type)
        if resolved is None:
            raise ValueError(
                f'This prediction run did not generate {self.artifact_type.value.lower()}'
            )
        assert resolved.files is not None
        return resolved.files

    @property
    def frame(self) -> pd.DataFrame:
        return pd.concat((pd.read_parquet(path) for path in self.files),
                         ignore_index=True)

    def export(self, output_config: PredictionOutputConfig) -> None:
        if output_config.extra_fields:
            raise ValueError(
                'extra_fields are chosen at prediction time and cannot be '
                'applied to an existing result; pass them to '
                'Trainer.predict(output_config=...)')
        self._export(output_config, self.manifest)

    def _export(self, output_config: PredictionOutputConfig,
                sidecar: Optional[PredictionManifest] = None,
                records: Optional[List[PredictionOutput]] = None,
                written: Optional[List[PredictionOutput]] = None) -> None:
        output_config.writer()
        outputs = []
        for name, destination in output_config.destinations().items():
            kind = PredictionArtifactType(name.upper())
            files = replace(self, artifact_type=kind).files
            outputs.append((kind, destination, files))
        payload = _sidecar_bytes(sidecar)
        sidecars = None if payload is None else {PROVENANCE_FILE: payload}
        bundle_id = None if sidecar is None else sidecar.parents.model.id
        for index, (kind, destination, files) in enumerate(outputs):
            output_config._write(
                destination, list(files), export_id=None
                if self.id is None else f'{self.id}-{kind.value}',
                ids=(self.id, bundle_id), sidecars=sidecars)
            if records is not None and written is not None:
                written.append(records[index])


@dataclass(frozen=True)
class _Export:
    filesystem: Any
    root: str
    local: Path
    kind: PredictionArtifactType

    def files(self) -> tuple[str, ...]:
        parts = self.local / 'parts'
        if not parts.is_dir():
            partial = self.local / 'parts.partial'
            shutil.rmtree(partial, ignore_errors=True)
            fetch_parquet(self.filesystem, self.root, partial)
            partial.rename(parts)
        return tuple(sorted(map(str, parts.glob('*.parquet'))))


def _export_root(connector: Connector, path: str) -> tuple[Any, str]:
    from kumo.engine.connector import file_store

    store = file_store(connector, path)
    if store is None:
        raise TypeError(f'{path} is not a file destination of this '
                        f'connector')
    return store[0], store[1].rstrip('/')


def _require_success(filesystem: Any, root: str, path: str) -> None:
    from pyarrow.fs import FileType

    if filesystem.get_file_info(f'{root}/_SUCCESS').type == FileType.NotFound:
        raise FileNotFoundError(
            f'{path} has no _SUCCESS marker: the export is incomplete or '
            f'still running')


def _fetch_dir(prefix: str) -> Path:
    import tempfile

    from kumo.engine._scratch import get_scratch_dir

    scratch = get_scratch_dir()
    scratch.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=scratch))


def fetch_parquet(filesystem: Any, root: str, target: Path,
                  parts: Optional[Sequence[Any]] = None) -> None:
    r"""Download the Parquet files under ``root``, or ``parts``, into
    ``target``."""
    from kumo_core.sources.transfer import StagedFile, fetch_all
    from pyarrow.fs import FileSelector, FileType

    def fetch(staged: StagedFile, local: str) -> None:
        with filesystem.open_input_stream(staged.path) as reader, \
                open(local, 'wb') as writer:
            shutil.copyfileobj(reader, writer, 1 << 20)

    if parts is None:
        parts = [
            info for info in filesystem.get_file_info(FileSelector(root))
            if info.type == FileType.File and info.path.endswith('.parquet')
        ]
    fetch_all([StagedFile(info.path, info.size) for info in parts],
              str(target), fetch=fetch)


def _sidecar_bytes(manifest: Optional[PredictionManifest]) -> Optional[bytes]:
    from kumo.engine._manifest import manifest_bytes

    try:
        return None if manifest is None else manifest_bytes(manifest)
    except Exception as error:
        warnings.warn(f"Exporting without {PROVENANCE_FILE}: {error}",
                      UserWarning, stacklevel=4)
        return None


def _find_holdout(log_dir: str) -> tuple[Optional[Path], Optional[bool]]:
    from kumo_core.train.output import EvalOutput
    path = Path(EvalOutput.get_df_path(log_dir, TrainingStage.TEST))
    if not path.is_file():
        return None, False
    meta = Path(EvalOutput.get_df_meta_path(log_dir, TrainingStage.TEST))
    try:
        truncated = bool(json.loads(meta.read_text())['truncated'])
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning(
            'Holdout size record %s is missing or unreadable; '
            'truncation is unknown.', meta)
        truncated = None
    return path, truncated


HOLDOUT_FILE = 'holdout.parquet'
HOLDOUT_META_FILE = 'holdout-meta.json'


def _bundle_holdout(result: TrainingResult) -> None:
    from kumo_core.artifacts import add_bundle_file

    if result.holdout_path is None:
        return
    try:
        shutil.copyfile(result.holdout_path, result.bundle_dir / HOLDOUT_FILE)
        add_bundle_file(result.bundle_dir, HOLDOUT_ROLE, HOLDOUT_FILE)
        if result.holdout_truncated is not None:
            (result.bundle_dir / HOLDOUT_META_FILE).write_text(
                json.dumps({'truncated': result.holdout_truncated}))
            add_bundle_file(result.bundle_dir, HOLDOUT_META_ROLE,
                            HOLDOUT_META_FILE)
    except Exception as error:
        warnings.warn(
            f"Could not add the holdout to the model bundle: {error}; a "
            f"loaded copy of this model has no holdout_df().", UserWarning,
            stacklevel=4)


def _listed_holdout(bundle_dir: Path) -> tuple[Optional[Path], Optional[bool]]:
    path = listed_file(bundle_dir, HOLDOUT_ROLE)
    if path is None or not path.is_file():
        return None, False
    meta = listed_file(bundle_dir, HOLDOUT_META_ROLE)
    try:
        truncated = (None if meta is None else bool(
            json.loads(meta.read_text())['truncated']))
    except (OSError, ValueError, KeyError, TypeError):
        truncated = None
    return path, truncated


def _store_and_register(
    bundle_dir: Path,
    manifest: Optional[ModelManifest],
    settings: Any,
    *,
    session: Optional[TrackingSession] = None,
    snapshot: Any = None,
    metrics: Mapping[str, float] = {},
    warn: bool = True,
    stored: Optional[BaseException] = None,
) -> Tuple[Optional[PublishedModel], Optional[BaseException]]:
    if stored is None and settings is not None and settings.wants('model'):
        try:
            _store_model(bundle_dir, manifest, settings)
        except Exception as error:
            stored = error
    if stored is not None and warn:
        warn_failure(f'{stored}; the model is not registered', stored, 3)
    registered, error = (None, None) if session is None else session.log_model(
        bundle_dir, manifest, snapshot,
        None if stored or not _logs_models(settings) else settings.registry)
    registered = _with_metrics(registered, metrics)
    error = stored or error
    registry = None if stored else _connector_registry(
        settings, getattr(snapshot, 'id', None))
    if registry is None:
        return registered, error
    try:
        registered, alias_error = _publish(
            bundle_dir, None if manifest is None else manifest.id, metrics,
            registry, warn)
    except Exception as failure:
        if warn:
            warn_failure(
                f"Could not register the model: {full_error(failure)}",
                failure, 3)
        return registered, error or failure
    return registered, error or alias_error


def _fit_identity(snapshot: GraphSnapshot,
                  train_table: TrainingTable) -> Dict[str, Any]:
    try:
        return {
            'snapshot_id': snapshot.id,
            'query_sha256': query_sha256(train_table.query),
        }
    except Exception:
        return {}


def _store_model(bundle_dir: Path, manifest: Optional[ModelManifest],
                 settings: Any) -> None:
    from kumo_core.artifacts import PROVENANCE_FILE, add_bundle_file
    from kumo_core.object_store_sink import holds_bundle, upload_bundle
    from pyarrow.fs import FileSelector

    from kumo.engine.connector import file_store
    from kumo.engine.trainer._spec import PROVENANCE_ROLE

    if manifest is None:
        return
    try:
        if settings.locate(bundle_dir / PROVENANCE_FILE, ModelManifest,
                           f'models/{manifest.id}') is not None:
            add_bundle_file(bundle_dir, PROVENANCE_ROLE, PROVENANCE_FILE)
        filesystem, root = file_store(
            settings.root.connector,
            settings.root.location(f'models/{manifest.id}'))
        if holds_bundle(filesystem, root, str(bundle_dir)):
            return
        if filesystem.get_file_info(
                FileSelector(root, allow_not_found=True)):
            filesystem.delete_dir_contents(root, missing_dir_ok=True)
        upload_bundle(filesystem, root, str(bundle_dir))
    except Exception as error:
        raise RuntimeError(f"Could not store model {manifest.id} under the "
                           f"artifact root: {error}") from error


def _published_holdout(trainer: Any) -> tuple[Optional[Path], Optional[bool]]:
    published = trainer.published_fit_mode()
    if published is FitMode.refit_full:
        logger.info('The published model is refit on the full data, including '
                    'the test split, so it has no holdout predictions.')
        return None, False
    return _find_holdout(trainer.get_log_dir(fit_mode=published))


def _option_source(argument: Any, requested: Any, value: Any,
                   fallback: str) -> str:
    if value is None:
        return 'none'
    if argument is not None:
        return 'argument'
    return 'bundle' if requested is not None else fallback


def _collect_garbage(stage: str) -> None:
    # Lightning links each trainer to its data module and model in reference
    # cycles; free a finished run now rather than at a later collection.
    started = time.perf_counter()
    collected = gc.collect()
    logger.debug('%s: garbage collection collected %d objects in %.2fs', stage,
                 collected,
                 time.perf_counter() - started)


def _to_core_model_plan(model_plan: ModelPlan) -> CoreModelPlan:
    """Convert a public model plan to the internal workflow representation."""
    from kumo_core.model_plan_conversion import internal_model_plan_from_public

    return internal_model_plan_from_public(model_plan)


def _link_or_copy(source: str, destination: str) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _require_publisher(export_config: ModelOutputConfig) -> None:
    if not isinstance(export_config.connector.sink_backend,
                      ModelPublishingSink):
        raise NotImplementedError(
            f'{type(export_config.connector).__name__} cannot publish '
            f'models')
    check_model_location(export_config)


def _target_window(parsed: Any,
                   plan: Any) -> Optional[Tuple[int, int, int, str]]:
    aggregations = parsed.query.get_all_target_aggregations()
    if not aggregations or any(aggregation.aggr_time_range is None
                               for aggregation in aggregations):
        return None
    offset = parsed.query.get_combined_date_offset_range()
    start, end = int(offset.start or 0), int(offset.end)
    step = inferred_or_missing_type_to_none(
        getattr(plan, 'timeframe_step', None))
    return (start, end, end - start if step is None else int(step),
            str(getattr(offset.unit, 'value', offset.unit)))


def _unlogged(summaries: Sequence[Summary], metrics: Mapping[str, float],
              refit_full: bool = False) -> Tuple[Summary, ...]:
    logged = set(logged_names(metrics, refit_full))
    split = 'before_refit' if refit_full else 'test'
    summaries = (*(replace(summary, name=f'{split}/{summary.name}')
                   if isinstance(summary, Scalar) and summary.role == 'model'
                   else summary for summary in summaries),
                 *([Note('notes', _REFIT_FULL)] if refit_full else []))
    return tuple(summary for summary in summaries
                 if not (isinstance(summary, Scalar) and summary.name in logged))


_REFIT_FULL = ('The model was refit on all the data, the test split included, '
               'so no holdout metric describes it; `before_refit/*` describe '
               'the model before that refit.')
_UNBINNED = ('No holdout histograms: the training split statistics have no '
             'target bins.')


def _with_metrics(model: Optional[PublishedModel],
                  metrics: Mapping[str, float]) -> Optional[PublishedModel]:
    if model is None or model.metrics:
        return model
    return replace(model, metrics=dict(metrics))


def _connector_registry(
        settings: Any,
        snapshot_id: Optional[str] = None) -> Optional[ModelOutputConfig]:
    r"""The registry a connector tracker registers in."""
    from kumo.engine._mlops import snapshot_path

    if (settings is None or settings.registry is None
            or _logs_models(settings)):
        return None
    tracker = as_tracking(settings.tracking)
    connector = tracker.connector
    serving = None
    if (snapshot_id and settings.wants('snapshot')
            and dependency.reads(connector, settings.root.path)):
        serving = settings.root.uri(snapshot_path(snapshot_id))
    return ModelOutputConfig(
        connector, location=settings.registry,
        serving_snapshot=serving,
        serving_options=tracker.serving_options)


def _logs_models(settings: Any) -> bool:
    tracker = None if settings is None else as_tracking(settings.tracking)
    return tracker is not None and tracker.log_model is not None


def _preflight(output_config: PredictionOutputConfig) -> None:
    preflight = getattr(output_config.writer(), 'preflight_write_files', None)
    if callable(preflight):
        for destination in output_config.destinations().values():
            preflight(output_config.connector, destination,
                      write_mode=output_config.write_mode)


def _publish(bundle_dir: Path, bundle_id: Optional[str],
             metrics: Mapping[str, float], export_config: ModelOutputConfig,
             warn: bool = True
             ) -> Tuple[PublishedModel, Optional[BaseException]]:
    r"""The published model, and the error setting its alias, if any."""
    metadata = {}
    if (bundle_dir / SPEC_FILE).is_file():
        spec = read_training_spec(bundle_dir)
        metadata = {
            name: str(getattr(spec, name))
            for name in ('spec_version', 'predictive_query', 'snapshot_id')
        }
    metadata.update(registry_pointers(bundle_id))
    if export_config.serving_snapshot:
        from kumo.engine._mlops import snapshot_uri

        metadata[SERVING_SNAPSHOT_KEY] = str(
            snapshot_uri(export_config.serving_snapshot))
    for name, value in (export_config.serving_options or {}).items():
        metadata[SERVING_OPTION_PREFIX + name] = str(value)
    location = export_config.location
    alias = location.alias if location else None
    if alias:
        location = replace(location, alias=None)
    published = export_config.connector.sink_backend.publish_model(
        export_config.connector,
        str(bundle_dir),
        path=export_config.path,
        location=location,
        metadata=metadata,
        metrics=metrics,
    )
    if not alias:
        return published, None
    try:
        aliasing = export_config.connector.sink_backend
        if not isinstance(aliasing, ModelAliasingSink):
            raise NotImplementedError(
                f'{type(export_config.connector).__name__} cannot set '
                f'model aliases')
        aliasing.set_model_alias(
            cast(SourceConnector, export_config.connector),
            replace(location, version=published.version), alias)
    except Exception as error:
        if warn:
            warn_failure(
                f"Published {published.name} version "
                f"{published.version} without alias {alias}: "
                f"{full_error(error)}", error, 4)
        return published, error
    return published, None


def _warm_start_plan(
    public_plan: ModelPlan, warm_start: Optional['Trainer']
) -> Tuple[CoreModelPlan, ModelPlan, Optional[Dict[str, str]], Optional[str]]:
    from kumo_core.automl.runtime import inherit_warm_start_model_plan
    from kumo_core.io.json import load_json

    model_plan = _to_core_model_plan(public_plan)
    if warm_start is None:
        return model_plan, public_plan, None, None
    if warm_start._training_result is None:
        raise ValueError("warm_start requires a fitted or loaded Trainer")
    artifacts, bundle_id = read_bundle_artifact_paths(
        warm_start._training_result.bundle_dir)
    inherit_warm_start_model_plan(
        model_plan,
        load_json(artifacts['resolved_model_plan'], CoreModelPlan),
    )
    return (model_plan, public_model_plan_from_internal(model_plan),
            artifacts, bundle_id)


def _validate_model_plan(model_plan: CoreModelPlan,
                         workflow: TrainingWorkflowRequest,
                         train_table: TrainingTable) -> None:
    from kumo_core.pquery import (
        query_is_temporal,
        target_to_entity_paths,
        to_plan_graph,
    )
    from kumo_core.training.custom_table import contract
    from kumo_core.training.export import read_spec, stage_parts
    from kumo_core.training.workflow import resolve_model_plan
    from kumo_core.types import TaskType
    from kumoapi.pquery import QueryType
    from pyarrow import parquet

    parts = stage_parts(read_spec(str(train_table.staging_dir)))
    seed_part = next(part for paths in parts.values() for part in paths)
    seed_schema = parquet.read_schema(train_table.staging_dir / seed_part)
    entity_tables = [workflow.query.entity_table]
    if (workflow.query.rhs_node_type is not None
            and workflow.query.rhs_node_type not in entity_tables):
        entity_tables.append(workflow.query.rhs_node_type)
    resolve_model_plan(
        model_plan,
        workflow.search,
        training_table_generation_plan=train_table.generation_plan,
        task_type=TaskType(workflow.query.task_type),
        query_type=QueryType(workflow.query.query_type),
        has_train_table_time_col=query_is_temporal(workflow.query,
                                                   workflow.graph),
        entity_table_names=entity_tables,
        target_to_entity_paths=target_to_entity_paths(
            workflow.query, workflow.graph),
        has_train_table_weight_col=contract()['weight_output_column']
        in seed_schema.names,
        graph=to_plan_graph(workflow.graph),
    )


def _explain(best_trainer: Any, run_id: str) -> Optional[str]:
    failure = None
    try:
        producers = best_trainer.explain(
            explain_methods=[
                ExplainMethod.COLUMN_ANALYSIS,
                ExplainMethod.GRADIENT,
                ExplainMethod.SUBGRAPH_COLLECTOR,
            ],
            stage='test',
        )
        failure = next((producer.failure for producer in producers
                        if producer.failure is not None), None)
        aggregate_subgraph_features(
            str(Path(best_trainer.subgraph_collector_dir()) / 'test'),
            TrainingStage.TEST)
    except Exception as error:
        logger.exception(
            'Training succeeded, but post-training explanations '
            'failed for run %s. The trained model remains available.',
            run_id)
        return failure or f'{type(error).__name__}: {error}'
    if failure:
        logger.warning('Training succeeded, but post-training explanations '
                       'failed for run %s: %s. The trained model remains '
                       'available.', run_id, failure)
    return failure


def _stage_model_bundle(artifacts: Mapping[str, str], dest: Path) -> Path:
    from kumo_core.artifacts import stage_model_bundle
    return stage_model_bundle(artifacts, dest)


_F = TypeVar('_F', bound=Callable[..., Any])


def _requested_artifacts(
    output_config: Optional[PredictionOutputConfig]
) -> frozenset[PredictionArtifactType]:
    destinations = (output_config.destinations()
                    if output_config is not None else {})
    return frozenset(
        PredictionArtifactType(name.upper())
        for name in destinations) or frozenset(
            {PredictionArtifactType.PREDICTIONS})


def _reject_pairwise_candidates(artifacts: Mapping[str, str], query: Any,
                                graph: Any, task_type: Any) -> None:
    from kumo_core.io.json import load_json
    from kumo_core.link_candidates import PAIRWISE_CANDIDATES, candidate_query
    from kumo_core.pquery import to_api_graph
    from kumo_core.training.config import LinkPredModuleType, TrainerConfig

    if not task_type.is_link_pred or candidate_query(
            query, to_api_graph(graph), task_type) is None:
        return
    config = load_json(artifacts['trainer_config'], TrainerConfig)
    if config.module_kwargs.module is LinkPredModuleType.ID:
        raise ValueError(PAIRWISE_CANDIDATES)


def _offset_count(compiler_options: Mapping[str, Any],
                  name: str) -> Optional[int]:
    offsets = compiler_options.get(name)
    return len(offsets) if isinstance(offsets, (tuple, list)) else None


def _materialize_prediction(prediction_table: PredictionTable,
                            snapshot: GraphSnapshot, parsed: Any,
                            native_graph: Any, run_id: str, run_dir: Path,
                            task_options: Mapping[str, Any]) -> Tuple[Any, Any]:
    from kumo_core.prediction import (
        GeneratedPredictionTable,
        PredictionTableRequest,
        materialize_prediction_task,
    )

    ingest_tt_id = f'{prediction_table.tt_id}-{run_id}'
    compiler_options = prediction_table.compiler_options or {}
    lag_timesteps = _offset_count(compiler_options, 'lag_offsets_secs')
    if parsed.task_type == 'forecasting':
        check_prediction_plan(
            task_options, lag_timesteps=lag_timesteps,
            forecast_length=_offset_count(compiler_options,
                                          'future_offsets_secs'))
    with no_encoder_inference_warnings():
        task_dataset = build_generated_training_task_dataset(
            query=parsed,
            graph=native_graph,
            graph_index_path=str(snapshot.index_path),
            run_id=run_id,
            artifact_dir=str(run_dir),
            tt_id=ingest_tt_id,
            required_stages=prediction_table.required_stages,
            lag_timesteps=lag_timesteps,
            year_over_year='yoy_offsets_secs' in compiler_options,
        )
    request = PredictionTableRequest(
        query=parsed,
        graph=native_graph,
        timestamps=prediction_table.timestamps,
        index_path=str(snapshot.index_path),
        tt_id=ingest_tt_id,
        task_dataset=task_dataset,
        compiler_options=prediction_table.compiler_options,
    )
    generated = GeneratedPredictionTable(
        staging_dir=str(prediction_table.staging_dir),
        table_path=str(prediction_table.table_path),
        row_count=prediction_table.row_count,
        tt_id=ingest_tt_id,
    )
    materialized = materialize_prediction_task(request, generated,
                                               graph_index_id=snapshot.id)
    return materialized, request.timestamps


_UNACTIONABLE = (
    (r"The usage of `scatter\(reduce='\w+'\)` can be accelerated via the "
     r"'torch-scatter' package", UserWarning),
    (r'Your `IterableDataset` has `__len__`', UserWarning),
    (r'This process .* is multi-threaded, use of fork\(\) may lead to '
     r'deadlocks', DeprecationWarning),
)


def _without_unactionable_warnings(method: _F) -> _F:
    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tips = logging.getLogger('pytorch_lightning.utilities.rank_zero')
        tips.addFilter(_no_lightning_tip)
        try:
            with warnings.catch_warnings():
                for message, category in _UNACTIONABLE:
                    warnings.filterwarnings('ignore', message, category)
                return method(*args, **kwargs)
        finally:
            tips.removeFilter(_no_lightning_tip)

    return cast(_F, wrapper)


def _no_lightning_tip(record: logging.LogRecord) -> bool:
    return not str(record.msg).startswith('💡 Tip')


# Named runs (contract C10): lowercase so the derived scratch paths and
# train-table extension names stay portable.
_RUN_NAME = re.compile(r'[a-z0-9][a-z0-9-]{0,47}')


def _ingest_tt_id(run_id: str) -> str:
    """The train-table extension a fit ingests under the snapshot's index."""
    return f'tt-{run_id}'


#: ``torch.set_float32_matmul_precision`` values of ``matmul_precision``.
_MatmulPrecision = Literal['highest', 'high', 'medium']


def _check_matmul_precision(value: Any) -> None:
    """Raise ``ValueError`` unless ``value`` is ``None``, ``'highest'``,
    ``'high'`` or ``'medium'``."""
    if value is not None:
        from kumo_core.train.trainer import validate_matmul_precision
        validate_matmul_precision(value)


class UnsupportedAcceleratorError(ValueError):
    """This host cannot run the requested accelerator."""


@dataclass(frozen=True)
class _CaptureRequest:
    """Outputs requested from the original scoring pass, besides gradients."""

    scoring_graph: bool
    walk_attribution: Optional[Dict[str, Any]]
    on_unsupported: Literal['raise', 'record']
    relevant_walks: bool


@dataclass(frozen=True)
class _ExplanationRequest:
    """The explanation inputs of one prediction, normalized once.

    ``replay`` goes to the post-scoring explanations and ``capture`` to the
    original scoring pass. A capture skipped under ``on_unsupported='record'``
    leaves ``capture_state='unsupported'`` and its ``unavailable_reason``.
    """

    replay: Union[bool, PredictionExplanationOptions] = False
    capture: Optional[_CaptureRequest] = None
    capture_state: Literal['disabled', 'requested', 'unsupported'] = 'disabled'
    unavailable_reason: Optional[str] = None

    def without_capture(self, reason: str,
                        message: str) -> '_ExplanationRequest':
        """Record an unsupported capture, or raise under the raise policy."""
        assert self.capture is not None
        if self.capture.on_unsupported != 'record':
            raise ValueError(message)
        return replace(self, capture=None, capture_state='unsupported',
                       unavailable_reason=reason)


def _explanation_request(
    explanations: Any,
    relevant_walks: Any,
    local_sensitivity: Any,
    *,
    batch_size: Optional[int],
    num_workers: int,
    accelerator: str,
) -> _ExplanationRequest:
    """Validate the public inputs and derive replay and original capture.

    Gradients are requested by ``local_sensitivity`` or by any config. A config
    also enables replay, with default row limits unless ``explanations`` sets
    them. Runtime support is checked here, before any prediction work.
    """
    if not isinstance(explanations, (bool, PredictionExplanationOptions)):
        raise ValueError('explanations must be a boolean or '
                         'PredictionExplanationOptions')
    if relevant_walks is not None and not isinstance(relevant_walks,
                                                     EvidenceConfig):
        raise TypeError('relevant_walks must be EvidenceConfig or None')
    if type(local_sensitivity) is not bool:
        raise ValueError('local_sensitivity must be a boolean')
    if batch_size is not None and (type(batch_size) is not int
                                   or batch_size < 1):
        raise ValueError('batch_size must be a positive integer')
    replay = explanations or relevant_walks is not None
    if relevant_walks is not None:
        walks = relevant_walks.walk_attribution
        capture = _CaptureRequest(
            relevant_walks.scoring_graph,
            None if walks is None else walks.to_dict(),
            relevant_walks.on_unsupported, relevant_walks=True)
        batch_supported = batch_size == 1
        runtime = 'CPU, one scorer and an explicit batch_size=1'
    elif local_sensitivity:
        capture = _CaptureRequest(False, None, 'raise', relevant_walks=False)
        batch_supported = batch_size in (None, 1)
        runtime = 'CPU, one scorer and one seed per batch'
    else:
        return _ExplanationRequest(replay)
    request = _ExplanationRequest(replay, capture, 'requested')
    if not batch_supported or num_workers != 1 or accelerator != 'cpu':
        return request.without_capture(
            'unsupported_runtime',
            f"Original scoring evidence requires {runtime}; this call uses "
            f"accelerator={accelerator!r}, num_workers={num_workers} and "
            f"batch_size={batch_size}.")
    return request


def _qualify_capture_task(request: _ExplanationRequest,
                          task_type: Any) -> _ExplanationRequest:
    """Apply the capture's unsupported-evidence policy to the task type."""
    from kumo_core.explain.local_sensitivity import (
        GRADIENTS_REQUIRE_MSE_REGRESSION,
    )
    from kumo_core.types import TaskType

    capture = request.capture
    if capture is None:
        return request
    if task_type not in (TaskType.REGRESSION, TaskType.BINARY_CLASSIFICATION):
        return request.without_capture(
            'unsupported_task', 'Original scoring evidence requires scalar '
            f'regression or binary classification, not {task_type.value}.')
    if (task_type is TaskType.BINARY_CLASSIFICATION
            and capture.on_unsupported != 'record'):
        hint = (" For binary walk evidence, pass EvidenceConfig("
                "on_unsupported='record') to record gradients as "
                "unsupported." if capture.relevant_walks else '')
        raise ValueError(f'{GRADIENTS_REQUIRE_MSE_REGRESSION}.{hint}')
    return request


class Trainer:
    r"""Trains and runs a GNN model in-process.

    Args:
        model_plan: shared, backend-agnostic training config
            (`kumoapi.model_plan.ModelPlan`) -- identical to what the cloud
            pipeline consumes, which is what keeps ML behavior consistent
            between hosted and local training.
        embedding_models: the word-embedding models for text columns, by
            name. Defaults to the installed ones (``kumo-engine[text]``).
        accelerator: Lightning device selection: ``auto`` (default), ``cpu``,
            ``gpu``, or ``mps``. Applies to training and prediction.
            On native Windows, ``auto`` selects CPU.
        bias_options: Engine-local :class:`BiasOptions` switching off the
            additive biases of the GNN linears (``gnn``) or the node
            prediction head (``head``). ``None`` keeps the defaults, or
            inherits a warm start's actual flags; an explicit option that
            differs from a warm start raises ``ValueError``. Not part of the
            public ``ModelPlan``; non-default options are recorded in the
            bundle's ``training-spec.json``.
        run_name: makes the run ids deterministic (``None`` keeps random
            ids). It must match ``[a-z0-9][a-z0-9-]{0,47}``. The trainer's
            scratch directory is ``trainers/<run_name>``, the k-th call to
            ``fit`` (counting from 0) runs as ``<run_name>-fit-<k>``, and
            that run id also names the fit's train-table extension. ``fit``
            raises ``FileExistsError`` before any work if the run directory
            or the extension already exists, so each named run needs a fresh
            scratch directory. A run name alone does not guarantee reproducible
            models: input row order, model seed and deterministic algorithms
            also affect training. Prediction run ids stay random, and bundles
            do not record the name.
        matmul_precision: the float32 matrix-multiplication precision that
            fit and predict set with ``torch.set_float32_matmul_precision``
            whenever they build a Lightning trainer: ``'highest'``,
            ``'high'`` or ``'medium'``. ``None`` keeps Engine's default
            ``'medium'``, which lets backends compute float32 matmuls at
            reduced internal precision (for example bfloat16 on CPUs with
            AMX, TF32 on recent GPUs). As with the default, the setting stays
            in effect for the process afterwards. A chosen value is recorded
            in the fitted bundle's ``training-spec.json`` and in prediction
            manifests; a loaded trainer uses only the value passed to
            :meth:`load` or :meth:`load_from_connector`.
    """
    def __init__(
        self,
        model_plan: ModelPlan,
        embedding_models: Optional[EmbeddingModelStore] = None,
        *,
        accelerator: Literal['cpu', 'gpu', 'mps', 'auto'] = 'auto',
        bias_options: Optional[Any] = None,
        run_name: Optional[str] = None,
        matmul_precision: Optional[Literal['highest', 'high',
                                           'medium']] = None,
    ):
        if accelerator not in ('cpu', 'gpu', 'mps', 'auto'):
            raise ValueError(
                "accelerator must be one of 'cpu', 'gpu', 'mps', or 'auto'")
        if accelerator == 'auto' and platform.system() == 'Windows':
            accelerator = 'cpu'
        # Lightning maps 'gpu' to MPS on a Mac, and MPS kernels abort the
        # process before macOS 15.
        release = platform.mac_ver()[0]
        if accelerator in ('gpu', 'mps') and release and int(
                release.split('.')[0]) < 15:
            raise UnsupportedAcceleratorError(
                f'accelerator={accelerator!r} needs macOS 15 or later, but '
                f"this Mac runs macOS {release}. Use accelerator='cpu'.")
        _check_matmul_precision(matmul_precision)
        if bias_options is not None:
            from kumo_core.training.orchestration import BiasOptions
            if not isinstance(bias_options, BiasOptions):
                raise TypeError('bias_options must be BiasOptions or None')
        if run_name is not None:
            if not isinstance(run_name, str):
                raise TypeError('run_name must be a string or None')
            if _RUN_NAME.fullmatch(run_name) is None:
                raise ValueError(
                    'run_name must match [a-z0-9][a-z0-9-]{0,47} (lowercase '
                    f'letters, digits and dashes), got {run_name!r}')
        self._bias_options = bias_options
        self._matmul_precision: Optional[_MatmulPrecision] = matmul_precision
        self._accelerator = accelerator
        self._model_plan = model_plan
        self._embedding_models = (embedding_models if embedding_models
                                  is not None else EmbeddingModelStore())
        self._run_name = run_name
        self._fit_ordinal = 0
        self._id = new_run_id() if run_name is None else run_name
        self._training_result: Optional[TrainingResult] = None
        self._snapshot_id: Optional[str] = None
        self._graph_config: Optional[Dict[str, Any]] = None
        self._timestamp_precision = 'seconds'
        self._training_query: Optional[str] = None
        self._training_table_generation_plan: Optional[
            TrainingTableGenerationPlan] = None

    @property
    def model_plan(self) -> ModelPlan:
        """Training configuration used by the next fit call."""
        return self._model_plan

    @model_plan.setter
    def model_plan(self, model_plan: ModelPlan) -> None:
        self._model_plan = model_plan

    @property
    def bias_options(self) -> Optional[Any]:
        """The requested :class:`BiasOptions`, or ``None`` for the defaults.

        A loaded bundle restores its recorded non-default options. The
        trained modules' configs remain the record of what a bundle holds.
        """
        return self._bias_options

    @property
    def matmul_precision(self) -> Optional[str]:
        """The requested float32 matmul precision, or ``None`` for Engine's
        default ``'medium'``. A loaded trainer never adopts the bundle's."""
        return self._matmul_precision

    @property
    def run_name(self) -> Optional[str]:
        """The name that fixes this trainer's run ids, or ``None``."""
        return self._run_name

    @property
    def training_table_generation_plan(
            self) -> Optional[TrainingTableGenerationPlan]:
        """Effective table-generation settings saved by the last fit/load."""
        return self._training_table_generation_plan

    @property
    def scratch_dir(self) -> Path:
        return trainer_scratch_dir(self._id)

    @property
    def result(self) -> Optional[TrainingResult]:
        """The last fit's result, or the loaded bundle's."""
        return self._training_result

    def _fitted(self, method: str) -> TrainingResult:
        if self._training_result is None:
            raise RuntimeError(
                f"Trainer.{method}() requires a prior Trainer.fit() call on "
                "this same Trainer instance.")
        return self._training_result

    def export(self, config: Any) -> PublishedModel:
        """Publishes the model, as :meth:`TrainingResult.export`."""
        return self._fitted('export').export(config)

    @_without_unactionable_warnings
    def fit(
        self,
        train_table: TrainingTable,
        *,
        snapshot: GraphSnapshot,
        export_config: Optional[ModelOutputConfig] = None,
        scoring_defaults: Optional[ScoringDefaults] = None,
        warm_start: Optional[Self] = None,
        mlops: Optional[Any] = None,
        callbacks: Sequence[Callable[[Event], None]] = (),
    ) -> TrainingResult:
        r"""Train a model against `train_table`.

        The table supplies rows, labels, splits, and generation settings.
        ``snapshot`` independently supplies the graph data, topology, and
        feature schema. Fitting consumes the table without regenerating it.

        Unless ``model_plan.training_job.disable_explain`` is set, supported
        tasks also produce gradient scores, column analysis, and subgraph
        explanations under the selected trainer's ``explain_test/``,
        ``column_analysis/test/``, and ``subgraph_collector/test/``
        directories in this run. These diagnostics are not part of the
        published model bundle. Explanation failures are logged without
        discarding the successfully trained model.

        Args:
            train_table: a table produced by `PredictiveQuery.
                generate_training_table(snapshot)`.
            snapshot: graph data and features to train against.
            export_config: if given, publishes the trained model bundle.
            scoring_defaults: arguments ``predict`` applies when omitted.
            warm_start: a fitted trainer or one restored with ``load`` or
                ``load_from_connector``. Reuses its selected weights, optimizer
                state, fitted encoders, architecture and neighbor sampling;
                this trainer's training controls still apply. Task types must
                match. Forecasting warm starts are unsupported. Older bundles
                may contain an AutoML search space instead of the fitted
                architecture; they support prediction but are unreliable
                warm-start sources.
            mlops: a `kumo.MLOps`; with MLOps on (this or a `kumo.mlops`
                block), the bundle is also stored and the fit tracked.
            callbacks: called with each progress `Event`.

        Each call returns a new `TrainingResult`; `Trainer.result` holds the
        latest.
        """
        if export_config is not None:
            _require_publisher(export_config)
        from kumo.engine._mlops import raise_on_error, resolve

        settings = resolve(mlops)
        registry = _connector_registry(settings)
        if registry is not None:
            _require_publisher(registry)
        run_id = self._next_fit_run_id(snapshot)
        warn = settings is None or settings.on_error == 'warn'
        session = TrackingSession(
            None if settings is None else settings.tracking, warn=warn)
        events = EventEmitter(
            [*callbacks, session.on_event] if session.enabled else callbacks)
        deps = Dependencies(settings=settings)
        fit_start = time.monotonic()
        events.emit('fit_started', params=_fit_identity(snapshot, train_table))
        try:
            result = self._fit(train_table, snapshot=snapshot,
                               export_config=export_config,
                               scoring_defaults=scoring_defaults,
                               warm_start=warm_start, run_id=run_id,
                               events=events, tracking=session,
                               deps=deps, model_name=None if (
                                   settings is None or settings.registry is
                                   None) else settings.registry.model_name)
        except BaseException as error:
            events.emit('fit_ended', params={
                'status': 'failed',
                'error': format_error(error),
            })
            session.finish(None, error)
            raise
        events.emit('fit_ended', metrics={
            **result.metrics, 'seconds': time.monotonic() - fit_start
        }, params={'status': 'succeeded'})
        alias = None if settings is None or settings.registry is None else (
            settings.registry.alias)
        registered, error = _store_and_register(
            result.bundle_dir,
            bundle_manifest(result.bundle_dir, result.bundle_id), settings,
            session=session, snapshot=snapshot,
            metrics=registry_metrics(result), warn=warn,
            stored=(deps.errors or [None])[0])
        if registered is not None:
            result = replace(result, registered_model=registered,
                             registered_alias=alias)
            self._training_result = result
        session.finish(
            lambda: fitted_spec(
                cast(RunSpec, session.spec), result, (
                    *result._summaries,
                    *snapshot_summaries(Path(snapshot.index_path),
                                        snapshot.graph_config),
                    *([] if result.manifest is None else artifact_summaries(
                        result.manifest, FIT_ROLES,
                        {**table_details(Path(snapshot.index_path),
                                         snapshot.id),
                         **training_table_details(train_table)})),
                    *split_summaries(train_table.staging_dir),
                    *prep_summaries(snapshot.manifest,
                                    train_table.manifest))), error)
        if session.final is not None:
            result = replace(result, _tracking=session.final)
            self._training_result = result
        raise_on_error(settings, session.error or error,
                       'Trainer.fit (its model is in trainer.result)')
        return result

    def _next_fit_run_id(self, snapshot: GraphSnapshot) -> str:
        """The next fit's run id: random, or ``<run_name>-fit-<k>``.

        A named run never reuses its run directory or its train-table
        extension, so it can neither train on nor overwrite another run's
        data. The check runs before any work, and a refused call consumes no
        ordinal.
        """
        if self._run_name is None:
            return f'{self._id}-fit-{new_run_id()}'
        run_id = f'{self._id}-fit-{self._fit_ordinal}'
        run_dir = self.scratch_dir / 'runs' / run_id
        extension = Path(snapshot.index_path) / 'train_tables' / _ingest_tt_id(run_id)
        if extension.exists() or extension.is_symlink():
            raise FileExistsError(f'Named run {run_id!r} already exists at {extension}. '
                                  'Choose another run_name or a fresh snapshot index.')
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise FileExistsError(f'Named run {run_id!r} already exists at {run_dir}. '
                                  'Choose another run_name or a fresh scratch directory.') from error
        self._fit_ordinal += 1
        return run_id

    def _fit(
        self,
        train_table: TrainingTable,
        *,
        snapshot: GraphSnapshot,
        export_config: Optional[ModelOutputConfig],
        scoring_defaults: Optional[ScoringDefaults],
        warm_start: Optional[Self],
        run_id: str,
        events: EventEmitter,
        tracking: TrackingSession,
        deps: Dependencies,
        model_name: Optional[str] = None,
    ) -> TrainingResult:
        from kumo_core.artifacts import bundle_task_type
        from kumo_core.automl.runtime import validate_warm_start_task_type
        from kumo_core.io.json import to_json_dict
        from kumo_core.training.search import AutoMLSearchOptions
        from kumo_core.training.workflow import PreparedGraph
        from kumo_core.types import TaskType

        started_at = datetime.now(timezone.utc)
        run_dir = self.scratch_dir / 'runs' / run_id
        model_plan, effective_plan, warm_start_artifacts, warm_start_bundle_id = (
            _warm_start_plan(self._model_plan, warm_start))
        workflow = TrainingWorkflowRequest.from_spec(
            graph=snapshot.graph_config,
            predictive_query=train_table.query,
            prepared_graph=PreparedGraph(
                index_id=snapshot.id,
                index_path=str(snapshot.index_path),
            ),
            run_id=run_id,
            scratch_dir=str(self.scratch_dir),
            artifact_dir=str(run_dir),
            model_plan=model_plan,
            training_table_generation_plan=train_table.generation_plan,
            search=AutoMLSearchOptions(),
        )
        if scoring_defaults is not None:
            scoring_defaults = normalized_scoring_defaults(
                scoring_defaults, TaskType(workflow.query.task_type))
        if warm_start_artifacts is not None:
            validate_warm_start_task_type(
                TaskType(workflow.query.task_type),
                bundle_task_type(warm_start_artifacts),
            )
        _validate_model_plan(model_plan, workflow, train_table)
        if self._bias_options is not None:
            from kumo_core.training.orchestration import validate_bias_options
            validate_bias_options(self._bias_options, model_plan,
                                  TaskType(workflow.query.task_type))
        from kumo.engine._compute_cluster import compute_cluster

        cluster = compute_cluster()
        sampling_table = train_table
        if cluster is not None and train_table._ingested_path is None:
            sampling_table = cluster.ingest(train_table, snapshot, f'tt-{run_id}')
        materialized = self._materialize_training(workflow, sampling_table,
                                                  run_dir, effective_plan)
        tracking.start(lambda: fit_spec(FitContext(
            query=train_table.query,
            model_plan=to_json_dict(materialized.model_plan),
            started=started_at,
            snapshot_id=snapshot.id,
            task_type=materialized.task.task_type.value,
            model_name=model_name,
        )))
        threshold = None if scoring_defaults is None else (
            scoring_defaults.binary_classification_threshold)
        training_result, fit_mode, holdout_counts = self._train(
            materialized, workflow, train_table, run_dir, run_id,
            warm_start_artifacts, threshold, events,
            sampling_handle=sampling_table.artifact_handle
            if cluster is not None else None)
        _collect_garbage('fit')
        return self._finish_fit(
            training_result,
            predictive_query=train_table.query,
            snapshot_id=snapshot.id,
            timestamp_precision=index_timestamp_precision(snapshot.index_path),
            graph_config=snapshot.graph_config,
            training_table_generation=train_table.generation_plan,
            export_config=export_config,
            scoring_defaults=scoring_defaults,
            model_plan=effective_plan,
            provenance=FitRecord(
                train_table=train_table,
                warm_start=None if warm_start is None else bundle_manifest(
                    warm_start._training_result.bundle_dir,
                    warm_start_bundle_id),
                started_at=started_at, fit_mode=fit_mode,
                tracking=tracking.pointer(),
                holdout_truncated=training_result.holdout_truncated,
                holdout_counts=holdout_counts,
                holdout_window=_target_window(
                    workflow.query, workflow.training_table_generation_plan)),
            deps=deps,
        )

    def _materialize_training(self, workflow: TrainingWorkflowRequest,
                              train_table: TrainingTable, run_dir: Path,
                              effective_plan: ModelPlan) -> Any:
        from kumo_core.training.table import (
            TrainTableIngestResult,
            ingest_train_table,
        )
        from kumo_core.training.workflow import (
            materialize_ingested_training_task,
        )

        ingest_tt_id = _ingest_tt_id(workflow.run_id)
        lag_timesteps = inferred_or_missing_type_to_none(
            train_table.generation_plan.lag_timesteps)
        year_over_year = inferred_or_missing_type_to_none(
            train_table.generation_plan.year_over_year)
        with no_encoder_inference_warnings(
                effective_plan.column_processing.encoder_overrides or {}):
            task_dataset = build_generated_training_task_dataset(
                query=workflow.query,
                graph=workflow.graph,
                graph_index_path=workflow.prepared_graph.index_path,
                run_id=workflow.run_id,
                artifact_dir=str(run_dir),
                tt_id=ingest_tt_id,
                required_stages=train_table.required_stages,
                lag_timesteps=(None if lag_timesteps is None else
                               int(lag_timesteps)),
                year_over_year=bool(year_over_year),
            )
        require_embedding_models(
            self._embedding_models, task_dataset.feature_schema,
            effective_plan.column_processing.encoder_overrides)
        run_dir.mkdir(parents=True, exist_ok=True)
        if train_table._ingested_path is not None:
            ingested = TrainTableIngestResult(
                str(train_table._ingested_path),
                str(train_table._ingested_path / 'manifest.json'))
        else:
            ingested = ingest_train_table(
                staging_dir=str(train_table.staging_dir),
                index_path=workflow.prepared_graph.index_path,
                tt_id=ingest_tt_id,
            )
        materialized = materialize_ingested_training_task(
            workflow, task_dataset, ingested)
        if (materialized.task.split.stage_counts.get('test') == 0
                and not materialized.task.task_type.is_link_pred):
            raise ValueError('The test split is empty: shorten the query '
                             'window or add data.')
        return materialized

    def _train(
        self, materialized: Any, workflow: TrainingWorkflowRequest,
        train_table: TrainingTable, run_dir: Path, run_id: str,
        warm_start_artifacts: Optional[Mapping[str, str]],
        threshold: float | None, events: EventEmitter,
        sampling_handle: ArtifactHandle | None = None,
    ) -> Tuple[TrainingResult, Optional[str], Optional[Dict[str, Any]]]:
        from kumo_core.training.orchestration import (
            CallableTrainingOptions,
            ResolvedTrainingInput,
            run_callable_training,
        )
        from kumo_core.types import TaskType

        from kumo.engine._compute_cluster import compute_cluster
        from kumo.engine.trainer._runtime import local_training_bindings

        training_input = ResolvedTrainingInput(
            task=materialized.task,
            model_plan=materialized.model_plan,
            home_dir=str(run_dir),
            task_dataset_bundle_dir=materialized.bundle_dir,
            warm_start_artifacts=warm_start_artifacts,
        )
        edges = target_edges(train_table.staging_dir)
        unbinned = (TaskType(workflow.query.task_type).has_numerical_target
                    and len(edges) < 2)
        bindings = local_training_bindings(
            training_input, run_name=run_id,
            embedding_models=self._embedding_models,
            accelerator=self._accelerator, instrumentation=events)
        cluster = compute_cluster()
        if cluster is not None:
            from kumo_core.training.runtime import (
                LocalDiskgraphTrainingRuntime,
            )

            from kumo.engine._sampling import sampling_context

            bindings.runtime.diskgraph_runtime = LocalDiskgraphTrainingRuntime(
                functools.partial(sampling_context, cluster, sampling_handle))
        result = run_callable_training(
            training_input,
            bindings=bindings,
            options=CallableTrainingOptions(
                binary_classification_threshold=threshold,
                target_edges=edges, bias_options=self._bias_options,
                matmul_precision=self._matmul_precision),
        )
        explanation_root = explanation_trial(
            result.best_trainer.original_log_dir,
            refitted_trainval=result.best_trainer.refit_cfg.refitted_trainval,
        )
        explanation_failure = None
        if not result.explain_disabled:
            explanation_failure = _explain(result.best_trainer, run_id)
        holdout_path, holdout_truncated = _published_holdout(
            result.best_trainer)
        fit_mode = result.best_trainer.published_fit_mode()
        fit_mode = None if fit_mode is None else fit_mode.value
        training_result = TrainingResult(
            metrics=dict(result.metrics),
            artifact_paths=dict(result.artifact_paths),
            bundle_dir=run_dir / 'published-model',
            holdout_path=holdout_path,
            holdout_truncated=holdout_truncated,
            _summaries=_unlogged((
                *(() if result.published_counts is None else
                  evaluation_summaries(
                      TaskType(workflow.query.task_type),
                      result.published_counts, threshold,
                      class_names(result.best_trainer.target_encoder),
                      _target_window(
                          workflow.query,
                          workflow.training_table_generation_plan))),
                *at_k_summaries(result.metrics),
                *([Note('notes', _UNBINNED)] if unbinned else [])),
                result.metrics,
                refit_full=fit_mode == 'refit_full'),
            explanations=TrainingExplanations.from_trial(
                run_dir, explanation_root, disabled=result.explain_disabled,
                failure=explanation_failure),
        )
        holdout_counts = None if result.published_counts is None else (
            baseline(result.published_counts).to_dict())
        return training_result, fit_mode, holdout_counts

    def _finish_fit(
        self,
        training_result: TrainingResult,
        *,
        predictive_query: str,
        snapshot_id: str,
        timestamp_precision: str = 'seconds',
        training_table_generation: TrainingTableGenerationPlan,
        export_config: Optional[ModelOutputConfig],
        graph_config: Optional[Dict[str, Any]] = None,
        model_plan: Optional[ModelPlan] = None,
        provenance: Optional[FitRecord] = None,
        deps: Optional[Dependencies] = None,
        scoring_defaults: Optional[ScoringDefaults] = None,
    ) -> TrainingResult:
        """Commit durable fit outputs before making this trainer usable."""
        from kumo_core.artifacts import bundle_id_from_manifest

        effective_plan = model_plan if model_plan is not None else self._model_plan
        # Record the trained modules' actual flags; a requested option the
        # trained modules do not carry is a defect, never a silent fallback.
        effective_bias = _bundle_bias_options(
            training_result.artifact_paths.get('trainer_config'))
        if effective_bias is None:
            effective_bias = self._bias_options
        if (self._bias_options is not None and effective_bias is not None
                and effective_bias != self._bias_options):
            raise RuntimeError(
                f'Trained modules carry bias flags {effective_bias.to_dict()} '
                f'but {self._bias_options.to_dict()} were requested.')
        write_training_spec(
            training_result.bundle_dir,
            predictive_query=predictive_query,
            model_plan=effective_plan,
            snapshot_id=snapshot_id,
            training_table_generation=training_table_generation,
            graph_config=graph_config,
            timestamp_precision=timestamp_precision,
            bias_options=(None if effective_bias is None
                          or effective_bias.is_default else
                          effective_bias.to_dict()),
            matmul_precision=self._matmul_precision,
        )
        if scoring_defaults is not None:
            write_scoring_defaults(training_result.bundle_dir,
                                   scoring_defaults)
            training_result = replace(training_result,
                                      scoring_defaults=scoring_defaults)
        _bundle_holdout(training_result)
        try:
            training_result = replace(
                training_result,
                bundle_id=bundle_id_from_manifest(training_result.bundle_dir))
        except Exception as error:
            warnings.warn(f"Could not compute the bundle id: {error}",
                          UserWarning, stacklevel=3)
        if provenance is not None and training_result.bundle_id is not None:
            try:
                replace(provenance, dependencies=self._dependencies(
                    training_result, deps or Dependencies())).write(
                        training_result.bundle_dir, training_result.bundle_id)
            except Exception as error:
                warnings.warn(
                    f"Publishing the model bundle without _provenance.json: "
                    f"{error}", UserWarning, stacklevel=3)
        if export_config is not None:
            training_result = replace(
                training_result, published_model=_publish(
                    training_result.bundle_dir, training_result.bundle_id,
                    registry_metrics(training_result), export_config)[0])

        training_result = replace(training_result, _trainer=self)
        self._training_result = training_result
        self._snapshot_id = snapshot_id
        self._graph_config = graph_config
        self._timestamp_precision = timestamp_precision
        self._training_query = predictive_query
        self._training_table_generation_plan = training_table_generation

        return training_result

    def _dependencies(self, result: TrainingResult,
                      deps: Dependencies) -> List[Dependency]:
        from kumo.engine._version import __version__

        deps.add(dependency.predictor(TRAINER_PREDICTOR))
        text = require_text_encoders(deps, self._embedding_models,
                                     _encoders(result.bundle_dir))
        deps.add(
            dependency.package('kumo-engine', __version__,
                               ['text'] if text else []))
        return deps.records

    @_without_unactionable_warnings
    def predict(
        self,
        source: Union[GraphSnapshot, PredictionTable, None] = None,
        /,
        *,
        snapshot: Optional[GraphSnapshot] = None,
        entities: Optional[SourceTable] = None,
        prediction_time: Optional[datetime] = None,
        output_config: Optional[PredictionOutputConfig] = None,
        num_classes_to_return: Optional[int] = None,
        num_workers: int = 1,
        binary_classification_threshold: Optional[float] = None,
        prediction_table: Optional[PredictionTable] = None,
        mlops: Optional[Any] = None,
        explanations: bool | PredictionExplanationOptions = False,
        relevant_walks: Optional[EvidenceConfig] = None,
        local_sensitivity: bool = False,
        batch_size: Optional[int] = None,
    ) -> PredictionResult:
        r"""Score a snapshot and return durable file-backed results.

        Pass at most one of the following to choose what to score:

        - ``prediction_time``: the query's population at that time, as for
          :meth:`PredictiveQuery.generate_prediction_table`. A timezone-naive
          ``datetime`` is read as UTC, and a timezone-aware one raises
          ``ValueError``.
        - ``entities``: the rows to score (see
          :meth:`PredictionTable.from_source_table`), with these columns:

          - ``ENTITY1``: the key of each entity to score.
          - ``TIMESTAMP``: each row's anchor time (optional; required for
            temporal queries and for static queries whose entity table has a
            time column).

        - ``prediction_table``: a table generated beforehand.

        With none of the three, a temporal query scores its population at the
        latest timestamp among the tables aggregated in its target.

        The trainer must contain fitted state from :meth:`fit`, :meth:`load`,
        or :meth:`load_from_connector`. Without ``output_config``,
        predictions remain on local disk.

        ``num_workers`` controls scorer processes, not DataLoader workers.
        The default stays in-process; values above one spawn independent
        scorers over disjoint partitions, capped by the prediction population.
        CUDA execution requires one visible device per concurrent scorer.

        ``num_classes_to_return`` must be a positive integer when supplied.
        Link predictions require an explicit count of at most 500. Embeddings
        alone do not require a count.

        Binary classification always returns ``True_PROB``; ``TARGET_PRED``
        is set only with a threshold, else null. Multilabel classification
        defaults to 0.5. Both accept thresholds from 0 to 1; thresholds
        change predicted labels without changing class scores.

        Omitted arguments fall back to the bundle's :attr:`scoring_defaults`.

        ``explanations=True`` replays a bounded sample of these prediction
        inputs to generate column cohorts and sampled graphs when supported.
        The optional replay adds computation. Its failure leaves predictions
        available and is recorded on ``result.explanations``. Retain that
        object's ``run_root`` separately; exports do not include diagnostics.
        Pass ``PredictionExplanationOptions(cohort_rows=..., sample_rows=...)``
        to set independent row limits. Omitted limits retain the defaults.

        ``relevant_walks=EvidenceConfig(...)`` also captures evidence from the
        original scoring pass: signed and absolute numerical gradients, each
        sampled scoring graph unless ``scoring_graph=False``, and relevant
        walks when ``walk_attribution`` is set. It enables the explanations
        above, with default row limits unless ``explanations`` sets them; they
        still run once. Capture requires ``accelerator='cpu'``, one scorer and
        an explicit ``batch_size=1``. Gradients require scalar MSE regression;
        walks also support BCE binary classification. Unsupported evidence
        raises before scoring unless the config sets
        ``on_unsupported='record'``. Export the evidence with
        ``result.evidence.export(path)``.

        ``local_sensitivity=True`` alone captures only the numerical gradients,
        without a graph, walks or replay. It requires CPU, one scorer and one
        seed per batch. ``batch_size`` sets the scoring batch size of this
        call.

        With MLOps on, the run is stored under ``predictions/<id>/``.
        """
        from kumo_core.prediction_options import (
            validate_num_classes_to_return,
            validate_prediction_workers,
        )

        from kumo.engine._mlops import resolve

        settings = resolve(mlops)
        validate_prediction_workers(num_workers)
        validate_num_classes_to_return(num_classes_to_return)
        request = _explanation_request(
            explanations, relevant_walks, local_sensitivity,
            batch_size=batch_size, num_workers=num_workers,
            accelerator=self._accelerator)
        if source is not None and not isinstance(source, GraphSnapshot):
            if prediction_table is not None:
                raise TypeError('predict() got two prediction tables')
            source, prediction_table = None, source
        if source is not None and snapshot is not None:
            raise TypeError('predict() got two snapshots')
        snapshot = snapshot if snapshot is not None else source
        if snapshot is None:
            raise TypeError('predict() needs a snapshot')
        if prediction_table is not None and (entities is not None
                                             or prediction_time is not None):
            raise ValueError('A prediction table already holds its entities '
                             'and times; pass it or entities=/'
                             'prediction_time=, not both.')
        self._fitted('predict')
        check_prediction_precision(
            self._timestamp_precision,
            index_timestamp_precision(snapshot.index_path))
        table = (prediction_table
                 if prediction_table is not None else self._prediction_table(
                     snapshot, entities, prediction_time,
                     strict=(settings is not None
                             and settings.on_error == 'raise')))
        with system_metrics(None if settings is None else settings.tracking):
            return self._predict(
                table, snapshot=snapshot, output_config=output_config,
                num_classes_to_return=num_classes_to_return,
                num_workers=num_workers, binary_classification_threshold=(
                    binary_classification_threshold), settings=settings,
                request=request, batch_size=batch_size)

    def _prediction_table(self, snapshot: GraphSnapshot,
                          entities: Optional[SourceTable],
                          prediction_time: Optional[datetime],
                          strict: bool = False) -> PredictionTable:
        from kumo.engine.pquery.predictive_query import PredictiveQuery

        if self._training_query is None:
            raise RuntimeError(
                "Trainer.predict() requires a prior Trainer.fit() or "
                "Trainer.load() call on this same Trainer instance.")
        if entities is not None and prediction_time is not None:
            raise ValueError("Pass prediction_time or entities, not both; "
                             "put anchor times in the entities' TIMESTAMP.")
        trained = (self._snapshot_id or '').partition('@')[0]
        if trained and snapshot._graph_key != trained:
            report_other_graph(
                f"Snapshot {snapshot.id} was taken of graph "
                f"{snapshot._graph_key}, but this model was trained on a "
                f"snapshot of graph {trained}.", self._graph_config,
                snapshot.graph_config, stacklevel=3, strict=strict)
        query = PredictiveQuery._from_snapshot(snapshot, self._training_query)
        plan = self._training_table_generation_plan
        return (query.generate_prediction_table(
            snapshot, prediction_time=prediction_time, plan=plan)
                if entities is None else PredictionTable.from_source_table(
                    entities, pq=query, snapshot=snapshot, plan=plan))

    def _predict(
        self,
        prediction_table: PredictionTable,
        *,
        snapshot: GraphSnapshot,
        output_config: Optional[PredictionOutputConfig] = None,
        num_classes_to_return: Optional[int] = None,
        num_workers: int = 1,
        binary_classification_threshold: Optional[float] = None,
        settings: Optional[Any] = None,
        extra_fields: Sequence[str] = (),
        request: Optional[_ExplanationRequest] = None,
        batch_size: Optional[int] = None,
    ) -> PredictionResult:
        from kumo_core.explain.local_sensitivity import OriginalCapture
        from kumo_core.pquery import normalize_graph, parse_and_validate_query
        from kumo_core.prediction import score_prediction
        from kumo_core.prediction_options import (
            prediction_task_type,
            resolve_classification_threshold,
            resolve_num_classes_to_return,
        )
        from kumo_core.types import TaskType

        from kumo.engine._compute_cluster import compute_cluster
        from kumo.engine._sampling import prediction_runtime
        from kumo.engine.trainer._provenance import count_edges

        cluster = compute_cluster()
        if cluster is not None and num_workers != 1:
            raise ValueError("Cluster sampling requires prediction num_workers=1.")

        training_result = self._fitted('predict')
        request = request if request is not None else _ExplanationRequest()
        enabled = bool(request.replay)
        defaults = training_result.scoring_defaults
        arguments = binary_classification_threshold, num_classes_to_return
        if binary_classification_threshold is None:
            binary_classification_threshold = (
                defaults.binary_classification_threshold)
        graph_config = snapshot.graph_config
        task_type = TaskType(
            prediction_task_type(self._training_query, prediction_table.query,
                                 graph_config))
        threshold = (None if binary_classification_threshold is None
                     and task_type is TaskType.BINARY_CLASSIFICATION else
                     resolve_classification_threshold(
                         task_type, binary_classification_threshold))
        request = _qualify_capture_task(request, task_type)
        artifacts = _requested_artifacts(output_config)
        if (request.capture is not None
                and PredictionArtifactType.PREDICTIONS not in artifacts):
            request = request.without_capture(
                'unsupported_output',
                'Original scoring evidence requires prediction output')
        artifact_type = (PredictionArtifactType.PREDICTIONS
                         if PredictionArtifactType.PREDICTIONS in artifacts else
                         PredictionArtifactType.EMBEDDINGS)
        native_graph = normalize_graph(graph_config)
        parsed = parse_and_validate_query(prediction_table.query, native_graph)
        _reject_pairwise_candidates(training_result.artifact_paths,
                                    parsed.query, native_graph, task_type)
        if num_classes_to_return is None and parsed.query.top_k is None:
            num_classes_to_return = defaults.num_classes_to_return
        requested_classes = num_classes_to_return
        num_classes_to_return = resolve_num_classes_to_return(
            task_type,
            num_classes_to_return,
            top_k=parsed.query.top_k,
            has_predictions=PredictionArtifactType.PREDICTIONS in artifacts,
        )

        run_id = f'{self._id}-predict-{new_run_id()}'
        if output_config is not None:
            _preflight(output_config)
        task_options = bundle_task_options(training_result.artifact_paths)
        encoders = self._trained_encoders(training_result)
        started_at = datetime.now(timezone.utc)
        run_dir = self.scratch_dir / 'runs' / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        if self._training_table_generation_plan is not None:
            parsed = resolve_query_forecast(
                parsed, native_graph, self._training_table_generation_plan)
        materialized, timestamps = _materialize_prediction(
            prediction_table, snapshot, parsed, native_graph, run_id, run_dir,
            task_options)
        sampling_runtime = (
            None if cluster is None else prediction_runtime(
                cluster, snapshot, prediction_table, materialized)
        )
        model_dir = str(
            _stage_model_bundle(
                training_result.artifact_paths,
                run_dir / 'model_bundle',
            ))
        extra_fields = [
            *(f.value for f in (output_config.extra_fields
                                if output_config is not None else [])),
            *extra_fields
        ]
        source_identity = [
            snapshot.id, prediction_table.query, timestamps,
            sorted(kind.value for kind in artifacts), num_classes_to_return,
            threshold, extra_fields
        ]
        selection = score_prediction(
            materialized=materialized,
            model_dir=model_dir,
            run_id=run_id,
            scratch_dir=str(self.scratch_dir),
            artifacts=artifacts,
            top_k=num_classes_to_return,
            num_workers=num_workers,
            extra_fields=({
                kind.value: extra_fields
                for kind in artifacts
            } if extra_fields else None),
            started=datetime.now(timezone.utc),
            graph_snapshot_id=snapshot.id,
            source_config_sha256=hashlib.sha256(
                json.dumps(source_identity, sort_keys=True,
                           default=str).encode()).hexdigest(),
            binary_threshold=threshold,
            task_options=task_options,
            embedding_models=self._embedding_models,
            encoders=encoders,
            accelerator=self._accelerator,
            count_edges=count_edges(training_result.manifest, task_type),
            **({
                'batch_size': batch_size
            } if batch_size is not None else {}),
            **({
                'matmul_precision': self._matmul_precision
            } if self._matmul_precision is not None else {}),
            **({
                'original_capture':
                OriginalCapture(
                    root=str(run_dir / 'xai' / 'local'),
                    scoring_graph=request.capture.scoring_graph,
                    walk_attribution=request.capture.walk_attribution,
                    on_unsupported=request.capture.on_unsupported)
            } if request.capture is not None else {}),
            diskgraph_runtime=sampling_runtime,
        )

        result = PredictionResult(
            selection, artifact_type,
            explanations=PredictionExplanations.from_run(
                run_dir, original_capture=request.capture_state),
            _evidence_reason=request.unavailable_reason,
            _evidence_provenance=({'query': prediction_table.query,
                                   'snapshot_id': snapshot.id}
                                  if request.capture_state != 'disabled' else {}))
        manifest = _run_manifest.start(
            result=result, trainer=self, snapshot=snapshot,
            prediction_table=prediction_table, task_type=task_type,
            scoring=RunScoring(
                binary_classification_threshold=threshold,
                threshold_source=_option_source(
                    arguments[0], binary_classification_threshold, threshold,
                    'default'),
                num_classes_to_return=num_classes_to_return,
                count_source=_option_source(arguments[1], requested_classes,
                                            num_classes_to_return, 'query'),
                num_workers=num_workers,
                matmul_precision=self._matmul_precision,
            ), started_at=started_at.isoformat(timespec='seconds'))
        try:
            tracking = _run_manifest.finish(result, manifest, output_config,
                                            settings, training_result, snapshot)
        except BaseException:
            encoders = None
            _collect_garbage('predict')
            raise
        result = replace(result, _tracking=tracking)
        if enabled:
            _collect_garbage('predict')
        from kumo.engine.explain._prediction import explain_run

        try:
            explanation_result = explain_run(
                run_root=str(run_dir), run_id=run_id, task_type=task_type,
                materialized=materialized, model_dir=model_dir,
                explanations=request.replay, top_k=num_classes_to_return,
                binary_threshold=threshold, task_options=task_options,
                embedding_models=self._embedding_models, encoders=encoders,
                accelerator=self._accelerator,
                original_capture=request.capture_state,
                matmul_precision=self._matmul_precision)
        finally:
            del encoders
            _collect_garbage('predict')
        return replace(result, explanations=explanation_result)

    def _trained_encoders(self, training_result: TrainingResult) -> Any:
        from kumo_core.encoders.config import EncodersConfig
        from kumo_core.io.json import load_json

        path = training_result.artifact_paths.get('encoders')
        encoders = (load_json(path, EncodersConfig)
                    if path and Path(path).is_file() else None)
        require_trained_embedding_models(self._embedding_models, encoders)
        return encoders

    def evaluate(self, run: PredictionResult, *,
                 labels_snapshot: GraphSnapshot,
                 mlops: Optional[Any] = None) -> 'EvaluationResult':
        r"""Score a run against labels from a newer snapshot."""
        from kumo.engine._mlops import resolve
        from kumo.engine._monitoring import evaluate, track

        settings = resolve(mlops)
        started = datetime.now(timezone.utc)
        result, tables = evaluate(self, run, labels_snapshot)
        return track(result, run, settings, self, started, labels_snapshot,
                     tables=tables)

    def score_drift(
        self,
        run: PredictionResult,
        *,
        previous: Optional[PredictionResult] = None,
        snapshot: Optional[GraphSnapshot] = None,
        training_snapshot: Optional[GraphSnapshot] = None,
        mlops: Optional[Any] = None,
    ) -> 'DriftReport':
        r"""Compare a run's scores with the holdout and a previous run.

        Snapshot IDs in manifests resolve under the current scratch root,
        then the MLOps artifact root when supplied. After reconfiguring scratch,
        pass ``snapshot`` and ``training_snapshot`` handles to read their
        original local paths.

        Args:
            previous: An earlier run, for run-over-run statistics.
            snapshot: The snapshot the run scored; by default the one its
                manifest names.
            training_snapshot: The snapshot this model trained on.
            mlops: Tracks the report in ``run``'s prediction run.
        """
        from kumo.engine._mlops import resolve
        from kumo.engine._monitoring import score_drift, track

        settings = resolve(mlops)
        started = datetime.now(timezone.utc)
        report = score_drift(self, run, previous=previous,
                             snapshot=snapshot,
                             training_snapshot=training_snapshot,
                             root=None if settings is None else
                             settings.root)
        return track(report, run, settings, self, started,
                     previous=previous)

    @classmethod
    def load(
        cls,
        bundle_path: str | Path,
        embedding_models: Optional[EmbeddingModelStore] = None,
        *,
        accelerator: Literal['cpu', 'gpu', 'mps', 'auto'] = 'auto',
        matmul_precision: Optional[Literal['highest', 'high',
                                           'medium']] = None,
    ) -> Self:
        r"""Restore a trainer from an existing local model bundle.

        Its text columns need the same word-embedding models it was trained
        with, registered in ``embedding_models`` under any name or installed.
        ``accelerator`` selects the device for this instance, defaulting to
        ``auto`` independently of the model training device.
        On native Windows, ``auto`` selects CPU.
        ``matmul_precision`` is this instance's float32 matmul precision (see
        :class:`Trainer`); the precision a bundle was trained under is
        provenance and is not adopted.
        """
        _check_matmul_precision(matmul_precision)
        return cls._load_bundle(Path(bundle_path), embedding_models,
                                accelerator=accelerator,
                                matmul_precision=matmul_precision)

    @classmethod
    def load_from_connector(
        cls,
        model_registry: Connector,
        *,
        path: Optional[str] = None,
        location: Optional[ModelRegistryLocation] = None,
        embedding_models: Optional[EmbeddingModelStore] = None,
        accelerator: Literal['cpu', 'gpu', 'mps', 'auto'] = 'auto',
        matmul_precision: Optional[Literal['highest', 'high',
                                           'medium']] = None,
    ) -> Self:
        r"""Fetch a trusted publication, then restore its training state.

        Supply exactly one of ``path`` or ``location``, using the address
        used for publication. Path addresses are interpreted by the connector.
        The bundle must have been exported by a local SDK that saves trainer
        state. Legacy bundles require a new fit/export; queries are not guessed.
        Prediction requires a compatible query and an explicit graph snapshot;
        the bundle does not restore graph storage or source data.
        Hashes detect corruption, not publisher authentication. Load only models
        from trusted publishers; checkpoint deserialization happens at predict.
        ``accelerator`` selects the device for this instance (default: ``auto``).
        On native Windows, ``auto`` selects CPU.
        ``matmul_precision`` is this instance's float32 matmul precision, as
        for :meth:`load`.
        A `kumo.MLOps` ``model_registry`` reads ``path`` under its artifact
        root (``models/<id>``) and ``location`` in its tracker's registry.
        """
        from kumo.engine._mlops import MLOps, on_root

        _check_matmul_precision(matmul_precision)
        if isinstance(model_registry, MLOps) and location is not None:
            tracker = as_tracking(model_registry.tracking)
            load = None if tracker is None else tracker.load_model
            if path is not None or load is None:
                raise TypeError(
                    'Loading a registered model from a kumo.MLOps takes '
                    'location= and its tracking=MlflowTracking(...) or '
                    'SnowflakeTracking(connector, ...).')
            loaded = load(location, embedding_models=embedding_models,
                          accelerator=accelerator)
            loaded._matmul_precision = matmul_precision
            return loaded
        if path is not None:
            model_registry, path = on_root(model_registry, path)
        address = ModelOutputConfig(model_registry, path=path,
                                    location=location)
        bundle_dir = trainer_scratch_dir(new_run_id()) / 'fetched-model'
        sink = getattr(model_registry, 'sink_backend')
        if not isinstance(sink, ModelFetchingSink):
            raise TypeError(
                'model_registry.sink_backend must implement ModelFetchingSink')
        alias = None if location is None else location.alias
        if alias is not None and not isinstance(sink, ModelAliasingSink):
            raise NotImplementedError(
                f'{type(model_registry).__name__} cannot fetch models by '
                f'alias')
        published = sink.fetch_model(cast(SourceConnector, model_registry),
                                     str(bundle_dir), path=address.path,
                                     location=address.location)
        with dependency.assets_through(
                model_registry, bundle_dir, lambda reader, _: (
                    f'pass a {reader}(...) with an identity that reads it '
                    f'as Trainer.load_from_connector(model_registry, ...)')):
            trainer = cls._load_bundle(bundle_dir, embedding_models,
                                       accelerator=accelerator,
                                       matmul_precision=matmul_precision)
        warn_if_other_bundle(published.metadata, trainer)
        if location is not None:
            trainer._from_registry(published, alias)
        return trainer

    def _from_registry(self, model: PublishedModel,
                       alias: Optional[str]) -> None:
        result = self._fitted('predict')
        self._training_result = replace(
            result,
            registered_model=replace(model, metrics=registry_metrics(result)),
            registered_alias=alias)

    @classmethod
    def _load_bundle(
        cls,
        bundle_dir: Path,
        embedding_models: Optional[EmbeddingModelStore] = None,
        *,
        accelerator: Literal['cpu', 'gpu', 'mps', 'auto'] = 'auto',
        matmul_precision: Optional[Literal['highest', 'high',
                                           'medium']] = None,
    ) -> Self:
        bundle_dir = bundle_dir.resolve()
        paths, bundle_id = read_bundle_artifact_paths(bundle_dir)
        spec = read_training_spec(bundle_dir)
        from kumo_core.io.json import from_json_dict
        plan = from_json_dict(spec.model_plan, ModelPlan)
        metrics_path = bundle_dir / 'metrics.json'
        metrics = (json.loads(metrics_path.read_text(
            encoding='utf-8')) if metrics_path.is_file() else {})
        from kumo_core.training.orchestration import BiasOptions

        # Old bundles lack the key and restore the defaults.
        recorded = getattr(spec, 'bias_options', None)
        bias_options = (None if recorded is None else
                        BiasOptions.from_dict(recorded))
        actual = _bundle_bias_options(paths.get('trainer_config'))
        if actual is not None and actual != (bias_options or BiasOptions()):
            raise ValueError(
                f'{bundle_dir}: training-spec.json records bias options '
                f'{recorded} but model/config.json has {actual.to_dict()}.')
        # The recorded training precision is provenance, never adopted.
        trainer = cls(plan, embedding_models, accelerator=accelerator,
                      bias_options=bias_options,
                      matmul_precision=matmul_precision)
        trainer._snapshot_id = spec.snapshot_id
        trainer._graph_config = spec.graph_config
        trainer._timestamp_precision = spec.timestamp_precision
        trainer._training_query = spec.predictive_query
        trainer._training_table_generation_plan = from_json_dict(
            spec.training_table_generation, TrainingTableGenerationPlan)
        from kumo.engine._mlops import resolve

        trainer._embedding_models = with_text_encoders(
            trainer._embedding_models, _encoders(bundle_dir),
            Dependencies.of(read_provenance(bundle_dir), resolve()))
        holdout_path, holdout_truncated = _listed_holdout(bundle_dir)
        trainer._training_result = TrainingResult(
            metrics, paths, bundle_dir, holdout_path=holdout_path,
            holdout_truncated=holdout_truncated, bundle_id=bundle_id,
            scoring_defaults=read_scoring_defaults(bundle_dir, paths),
            _trainer=trainer)
        return trainer


def _bundle_bias_options(config_path: Optional[str]) -> Optional[Any]:
    """Actual bias flags of a bundle's trained modules, from their configs.

    Returns ``None`` when the trainer config is unavailable. Models and heads
    without a bias switch count as biased, the defaults.
    """
    if config_path is None or not Path(config_path).is_file():
        return None
    from kumo_core.training.orchestration import BiasOptions
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))

    def flag(part: Any, target: str) -> bool:
        if not isinstance(part, Mapping) or not str(part.get(
                '_target_', '')).endswith(target):
            return True
        return bool(part.get('bias', True))

    return BiasOptions(gnn=flag(config.get('model'), '.HeteroGNN'),
                       head=flag(config.get('head'), '.NodePredHead'))


def _encoders(bundle_dir: Path) -> Any:
    from kumo_core.encoders.config import EncodersConfig
    from kumo_core.io.json import load_json

    path = listed_file(bundle_dir, 'encoders')
    return (load_json(str(path), EncodersConfig)
            if path is not None and path.is_file() else None)


def warn_if_other_bundle(metadata: Optional[Mapping[str, Any]],
                         trainer: Trainer) -> None:
    recorded = (metadata or {}).get(BUNDLE_ID_KEY)
    current = None if trainer.result is None else trainer.result.id
    if recorded and current and recorded != current:
        warnings.warn(
            f"The registry records bundle {recorded} for this version, but "
            f"the fetched bundle is {current}.", UserWarning,
            stacklevel=3)


def registry_pointers(bundle_id: Optional[str]) -> Dict[str, str]:
    return {BUNDLE_ID_KEY: bundle_id} if bundle_id else {}

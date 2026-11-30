# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from kumo.engine import _provenance as provenance
from kumo.engine._artifacts import TrainingTableArtifact
from kumo.engine._manifest import (
    SourceTableEntry,
    TrainingTableManifest,
    TrainingTableParents,
    embedded,
    read_manifest,
    stamp,
    stub,
    write_manifest,
)
from kumo.engine._prep_cost import Start, build_cost, directory_bytes, start
from kumo.engine.connector.source_table import SourceTable
from kumo.engine.graph import GraphSnapshot
from kumo.engine.storage import ArtifactStore
from kumo_core.artifacts import PROVENANCE_FILE
from kumo_core.io.artifact import ArtifactFile
from kumo_core.model_plan import TrainingTableGenerationPlan
from kumo_core.training.table import TrainTableRequest
from kumoapi.model_plan import TrainingTableGenerationPlan as PublicGenerationPlan
from kumoapi.train import TrainingTableSpec
from pydantic import ConfigDict

if TYPE_CHECKING:
    from kumo.engine.pquery.predictive_query import PredictiveQuery
    from kumo.engine.trainer.output_config import TrainingTableOutputConfig

_RANDOM_SPLITS = ('RandomSplit', 'RandomLinkSplit')


@dataclass(frozen=True, init=False)
class TrainingTable:
    r"""An immutable training table materialized from a predictive query.

    Remote handles expose metadata immediately; `materialize_local()` restores
    caller-local files. `export()` runs on a worker for a remote handle.

    `Trainer.fit` consumes the locally materialized paths, `required_stages`, and
    `generation_plan` without regenerating the table. It independently builds
    task metadata from the graph snapshot selected for that fit. This keeps
    the physical rows, anchors, splits, and effective forecast settings owned
    by the generated table rather than by a graph-bound training plan.
    """

    __pydantic_config__ = ConfigDict(arbitrary_types_allowed=True)

    query: str
    _paths: tuple[Path, Path, Path] | None
    #: Split artifacts that must exist in the generated staging directory.
    required_stages: tuple[str, ...]
    #: Effective generation settings carried forward into ``Trainer.fit``.
    generation_plan: TrainingTableGenerationPlan
    id: Optional[str] = field(default=None, compare=False)

    _artifact: TrainingTableArtifact | None = field(default=None, repr=False)
    _artifact_store: ArtifactStore | None = field(
        default=None, compare=False, repr=False
    )

    def __init__(
        self,
        query: str,
        train_table_path: Path | None = None,
        manifest_path: Path | None = None,
        staging_dir: Path | None = None,
        required_stages: tuple[str, ...] = (),
        generation_plan: TrainingTableGenerationPlan | None = None,
        id: str | None = None,
        *,
        _paths: tuple[Path, Path, Path] | None = None,
        _artifact: TrainingTableArtifact | None = None,
        _artifact_store: ArtifactStore | None = None,
    ) -> None:
        """Create local training rows or an internal remote handle.

        Args:
            query: Predictive query that produced the rows.
            train_table_path: Local normalized row dataset.
            manifest_path: Local native table manifest.
            staging_dir: Local training artifacts directory.
            required_stages: Required split artifacts.
            generation_plan: Effective generation settings.
            id: Logical table identity.
            _paths: Stored paths used by dataclass replacement.
            _artifact: Internal durable publication metadata.
            _artifact_store: Shared storage for the publication.
        Raises:
            ValueError: If generation settings or an artifact location is absent.
        """
        if _paths is not None:
            train_table_path = train_table_path or _paths[0]
            manifest_path = manifest_path or _paths[1]
            staging_dir = staging_dir or _paths[2]
        paths = (train_table_path, manifest_path, staging_dir)
        if any(path is not None for path in paths):
            if train_table_path is None or manifest_path is None or staging_dir is None:
                raise ValueError("Provide all three local training-table paths")
            _paths = (train_table_path, manifest_path, staging_dir)
        if generation_plan is None or (
            _paths is None and (_artifact is None or _artifact_store is None)
        ):
            raise ValueError(
                "A training table requires settings and a local or shared location"
            )
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "_paths", _paths)
        object.__setattr__(self, "required_stages", required_stages)
        object.__setattr__(self, "generation_plan", generation_plan)
        object.__setattr__(self, "id", id)
        object.__setattr__(self, "_artifact", _artifact)
        object.__setattr__(self, "_artifact_store", _artifact_store)

    @classmethod
    def _from_artifact(
        cls, artifact: TrainingTableArtifact, store: ArtifactStore
    ) -> "TrainingTable":
        return cls(
            artifact.query,
            required_stages=artifact.required_stages,
            generation_plan=artifact.generation_plan,
            id=artifact.id,
            _artifact=artifact,
            _artifact_store=store,
        )

    def _local_paths(self) -> tuple[Path, Path, Path]:
        if self._paths is None:
            raise RuntimeError(
                "This training table is remote; call table.materialize_local() "
                "to obtain caller-local paths"
            )
        return self._paths

    @property
    def train_table_path(self) -> Path:
        """Local normalized rows; raises RuntimeError until materialized here."""
        return self._local_paths()[0]

    @property
    def manifest_path(self) -> Path:
        """Local native manifest; raises RuntimeError until materialized here."""
        return self._local_paths()[1]

    @property
    def staging_dir(self) -> Path:
        """Local artifact directory; raises RuntimeError until materialized here."""
        return self._local_paths()[2]

    def materialize_local(self) -> "TrainingTable":
        """Return rows and their graph in the caller's configured scratch directory.

        Returns:
            This object when already local, otherwise a verified local table.
        Raises:
            OSError: If shared storage cannot be read.
            ValueError: If row checksums or graph integrity validation fails.
        """
        if self._artifact is None or self._artifact_store is None:
            return self
        return self._artifact_store.restore_training_table(self._artifact)

    @property
    def tt_id(self) -> str:
        """The DiskGraph id of this table."""
        from kumo_core.training.export import read_spec

        if self._artifact is not None:
            return self._artifact.tt_id
        return read_spec(str(self.staging_dir))['tt_id']

    @property
    def manifest(self) -> Optional[TrainingTableManifest]:
        """The recorded manifest, if any."""
        if self._artifact is not None:
            return self._artifact.manifest
        return read_manifest(self.staging_dir / PROVENANCE_FILE,
                             TrainingTableManifest)

    def export(self, output_config: "TrainingTableOutputConfig") -> str:
        r"""Write the staged rows with a ``SPLIT`` column (``0`` train, ``1``
        validation, ``2`` test) for :meth:`from_source_table`. Returns the
        destination. Remote handles execute on the configured cluster.

        Args:
            output_config: Connector destination, accessible from the worker for
                remote tables.
        Returns:
            Exported connector location.
        Raises:
            RuntimeError: If a remote handle has no active cluster.
            ValueError: If the active cluster uses another artifact root.
            OSError: If export fails.
        """
        if self._artifact is not None:
            from kumo.engine.config import get_compute_cluster

            return get_compute_cluster()._export(self, output_config)
        import tempfile

        from kumo.engine._scratch import get_scratch_dir
        from kumo_core.training.export import (
            export_train_table,
            identity,
            read_spec,
        )

        connector = output_config.connector
        write_files = getattr(connector.sink_backend, "write_files", None)
        if not callable(write_files):
            raise NotImplementedError(
                f"{type(connector).__name__} cannot export a training table")
        export_id = identity(read_spec(str(self.staging_dir)))
        root = get_scratch_dir()
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as output:
            files = export_train_table(str(self.staging_dir), output)
            return write_files(connector, output_config.table_name, files,
                               output_config.write_mode, export_id=export_id,
                               **self._export_sidecars(connector,
                                                       output_config))

    def _export_sidecars(self, connector, output_config) -> Dict[str, Any]:
        from kumo.engine.connector import is_file_destination
        from kumo_core.sources import layout

        name = output_config.table_name
        if (not is_file_destination(connector, name)
                or layout.file_type(name.rstrip('/')) == layout.CSV):
            return {}
        sidecars = self._sidecars()
        return {'sidecars': sidecars} if sidecars else {}

    def _sidecars(self) -> Dict[str, bytes]:
        manifest = self.staging_dir / PROVENANCE_FILE
        try:
            if not manifest.is_file():
                return {}
            return {PROVENANCE_FILE: manifest.read_bytes()}
        except Exception as error:
            warnings.warn(
                f"Exporting without {PROVENANCE_FILE}: {error}",
                UserWarning, stacklevel=4)
            return {}

    @classmethod
    def load_from_connector(cls, connector: Any, *, path: str,
                            pquery: "PredictiveQuery",
                            snapshot: GraphSnapshot) -> "TrainingTable":
        r"""Load a table written by :meth:`export` against ``snapshot``.

        A folder must be a complete export (with ``_SUCCESS``); load other
        folders with :meth:`from_source_table`.
        """
        import shutil

        from kumo.engine._mlops import MLOps, on_root
        from kumo.engine.connector import FileConnector
        from kumo.engine.trainer.trainer import _fetch_dir, fetch_parquet
        from kumo_core.sources.object_store import _source_version

        location = (connector.root.uri(path.lstrip('/'))
                    if isinstance(connector, MLOps) else path)
        connector, path = on_root(connector, path)
        spec = TrainingTableSpec(split_col='SPLIT')
        stored = _stored_parts(connector, path)
        if stored is None:
            return cls.from_source_table(connector[path], spec, pq=pquery,
                                         snapshot=snapshot)
        filesystem, root, files = stored
        parts = [info for info in files if info.path.endswith('.parquet')]
        version = _source_version(root, parts)
        local = _fetch_dir('fetched-training-table-')
        try:
            fetch_parquet(filesystem, root, local / 'rows', parts)
            if _signature(_listed(filesystem, root)) != _signature(files):
                raise RuntimeError(f'Training table at {location} changed '
                                   f'while it was being loaded; retry.')
            return cls._from_rows(
                FileConnector(root_dir=str(local))['rows'], spec, pq=pquery,
                snapshot=snapshot, version=version,
                source=provenance.stored_table(
                    connector, location, version,
                    record_sources=_record_sources(snapshot)))
        finally:
            shutil.rmtree(local, ignore_errors=True)

    def _store(self, settings: Any) -> None:
        from kumo.engine.connector import file_store
        from pyarrow.fs import FileType

        path = settings.root.location(f'training_tables/{self.id}/')
        try:
            settings.locate(self.staging_dir / PROVENANCE_FILE,
                            TrainingTableManifest, f'training_tables/{self.id}')
            filesystem, root = file_store(settings.root.connector, path)
            if filesystem.get_file_info(
                    f'{root}/_SUCCESS').type is not FileType.File:
                self._upload(filesystem, f'{root}/')
        except Exception as error:
            raise RuntimeError(
                f"Could not store training table {self.id} under the "
                f"artifact root: {error}") from error

    def _upload(
        self, filesystem: Any, path: str,
        on_uploaded: Callable[[ArtifactFile], None] | None = None,
    ) -> None:
        import tempfile

        from kumo.engine._scratch import get_scratch_dir
        from kumo_core.artifact_export import export_selected_files
        from kumo_core.object_store_sink import _ArrowExportFiles
        from kumo_core.training.export import (
            identity,
            iter_export_parts,
            read_spec,
            stage_parts,
        )

        root = get_scratch_dir()
        root.mkdir(parents=True, exist_ok=True)
        spec = read_spec(str(self.staging_dir))
        part_count = sum(len(parts) for parts in stage_parts(spec).values())
        with tempfile.TemporaryDirectory(dir=root) as spill:
            export_selected_files(
                iter_export_parts(str(self.staging_dir), spill), path,
                fs=_ArrowExportFiles(filesystem, None),
                identity=identity(spec),
                copy_parquet=partial(_move_each, filesystem,
                                     on_uploaded=on_uploaded,
                                     worker_ceiling=min(32, max(1, part_count))),
                sidecars=self._sidecars())

    @classmethod
    def from_source_table(
        cls,
        source_table: SourceTable,
        spec: TrainingTableSpec,
        *,
        pq: "PredictiveQuery",
        snapshot: GraphSnapshot,
        plan: Optional[PublicGenerationPlan] = None,
        mlops: Optional[Any] = None,
    ) -> "TrainingTable":
        r"""Materialize caller-supplied labeled rows as a training table.

        The supplied table must contain the query's standard ``ENTITY1``,
        ``TARGET1`` and, for temporal tasks, ``TIMESTAMP`` columns. ``spec``
        may name a weight column and a manual split column. Without a manual
        split column, the supplied ``plan`` split (or the task's normal
        inferred split) assigns the caller's rows to stages.

        ``snapshot`` supplies the index used to validate and normalize the
        rows. The returned object retains only the materialized rows and
        generation metadata; :meth:`Trainer.fit` independently selects its
        graph through its own required ``snapshot=`` argument. With MLOps on
        (``mlops=`` or a ``kumo.mlops`` block), the table is also stored
        under the artifact root.

        Temporal link targets use the same creation-time and expiry checks
        as generated training rows.
        """
        return cls._from_rows(source_table, spec, pq=pq, snapshot=snapshot,
                              plan=plan, mlops=mlops)

    @classmethod
    def _from_rows(
        cls,
        source_table: SourceTable | Path,
        spec: TrainingTableSpec,
        *,
        pq: "PredictiveQuery",
        snapshot: GraphSnapshot,
        plan: Optional[PublicGenerationPlan] = None,
        mlops: Optional[Any] = None,
        version: Any = None,
        source: Optional[SourceTableEntry] = None,
    ) -> "TrainingTable":
        # Local imports keep the immutable descriptor cheap to import and
        # avoid pquery -> trainer -> pquery cycles.
        from kumo.engine._embeddings import no_encoder_inference_warnings
        from kumo.engine._scratch import new_run_id, train_table_scratch_dir
        from kumo.engine.connector._staging import stage_source_table
        from kumo.engine.pquery._custom_source import validate_training_source
        from kumo.engine.pquery.predictive_query import PredictiveQuery
        from kumo_core.io.json import from_json_dict
        from kumo_core.pquery import build_native_pquery_task_plan
        from kumo_core.training.table import (
            PreparedCustomTrainingTable,
            generate_custom_train_table,
        )
        from kumo_core.training.workflow import (
            PreparedGraph,
            TrainingWorkflowRequest,
        )
        from kumoapi.json_serde import to_json_dict

        if not isinstance(pq, PredictiveQuery):
            raise TypeError("pq must be a kumo.engine PredictiveQuery")
        if not isinstance(spec, TrainingTableSpec):
            raise TypeError("spec must be a TrainingTableSpec")
        pq._require_matching_snapshot(snapshot)

        public_plan = plan if plan is not None else PublicGenerationPlan()
        split_column = (spec.split_col or "").strip()
        if split_column:
            public_plan = replace(
                public_plan,
                split=(f"ManualSplit(col={split_column!r}, train_value=0, "
                       "val_value=1, test_value=2)"),
            )
        started = start()
        run_id = new_run_id()
        run_dir = train_table_scratch_dir(run_id)
        if isinstance(source_table, Path):
            if source is None:
                raise ValueError("Downloaded training rows require source provenance")
            rows_path = source_table
        else:
            rows_path, staged = stage_source_table(source_table,
                                                  run_dir / "source-table")
            version = version or staged
            source = source or provenance.source_table(
                source_table.connector, source_table.table_name, source_table.sql,
                version, record_sources=_record_sources(snapshot))
        generation_plan = from_json_dict(
            to_json_dict(public_plan),
            TrainingTableGenerationPlan,
        )
        workflow = TrainingWorkflowRequest.from_spec(
            graph=snapshot.graph_config,
            predictive_query=pq.query,
            prepared_graph=PreparedGraph(
                index_id=snapshot.id,
                index_path=str(snapshot.index_path),
            ),
            run_id=run_id,
            scratch_dir=str(run_dir),
            artifact_dir=str(run_dir),
            training_table_generation_plan=generation_plan,
        )
        validate_training_source(rows_path, workflow.query, workflow.graph,
                                 spec)
        with no_encoder_inference_warnings():
            task_plan = build_native_pquery_task_plan(
                query=workflow.query,
                graph=workflow.graph,
                training_table_generation_plan=generation_plan,
                run_id=workflow.run_id,
                graph_index_path=workflow.prepared_graph.index_path,
                scratch_dir=workflow.scratch_dir,
                artifact_dir=workflow.artifact_dir,
                graph_index_id=workflow.prepared_graph.index_id,
                supplied_rows=True,
            )
        generated = generate_custom_train_table(
            task_plan.train_table,
            PreparedCustomTrainingTable(
                parquet_path=str(rows_path),
                weight_column=spec.weight_col,
                timestamp_unit=spec.timestamp_unit,
            ),
        )
        if workflow.query.query_type == "temporal":
            from kumo_core.model_plan import inferred_or_missing_type_to_none
            value = inferred_or_missing_type_to_none(
                generation_plan.timeframe_step)
            offset = workflow.query.query.get_combined_date_offset_range()
            generation_plan = replace(
                generation_plan,
                timeframe_step=(int(value) if value is not None else
                                int(offset.end) - int(offset.start or 0)),
            )
        if workflow.query.task_type == "forecasting":
            generation_plan = replace(
                generation_plan,
                forecast_length=workflow.query.forecast_length,
                lag_timesteps=task_plan.train_table.lag_timesteps,
                year_over_year=("yoy_offsets_secs" in
                                (task_plan.train_table.compiler_options or {})),
            )
        table = cls(
            query=pq.query,
            train_table_path=Path(generated.train_table_path),
            manifest_path=Path(generated.manifest_path),
            staging_dir=Path(generated.staging_dir),
            required_stages=task_plan.task_dataset.required_stages,
            generation_plan=generation_plan,
        )
        return finish_generated(
            table, snapshot, task_plan.train_table, mlops,
            source_table=source, source_version=version, started=started)


def _stored_parts(connector: Any,
                  path: str) -> Optional[Tuple[Any, str, List[Any]]]:
    from kumo.engine.connector import file_store
    from kumo.engine.trainer.trainer import _require_success
    from pyarrow.fs import FileType

    store = file_store(connector, path)
    if store is None:
        return None
    filesystem, root = store[0], store[1].rstrip('/')
    if filesystem.get_file_info(root).type is not FileType.Directory:
        return None
    files = _listed(filesystem, root)
    _require_success(filesystem, root, path)
    if filesystem.type_name == 'local' or not any(
            info.path.endswith('.parquet') for info in files):
        return None
    return filesystem, root, files


def _listed(filesystem: Any, root: str) -> List[Any]:
    from pyarrow.fs import FileSelector, FileType

    return [
        info for info in filesystem.get_file_info(FileSelector(root))
        if info.type == FileType.File
    ]


def _signature(files: List[Any]) -> List[Tuple[str, int, Any]]:
    return sorted((info.path, info.size, info.mtime) for info in files
                  if info.path.endswith('.parquet')
                  or info.base_name == '_SUCCESS')


def _move_each(
    filesystem: Any, parts: Iterator[str], output: str,
    on_uploaded: Callable[[ArtifactFile], None] | None = None,
    worker_ceiling: int = 32,
) -> None:
    from kumo_core.object_store_sink import upload_file

    def move(part: str) -> None:
        destination = output + os.path.basename(part)
        if on_uploaded is None:
            upload_file(filesystem, part, destination)
        else:
            from kumo_core.io.artifact import upload_file as verified_upload

            on_uploaded(verified_upload(filesystem, Path(part), destination))
        os.remove(part)

    from kumo_core.sources.object_store import copies

    allocation = (nullcontext(1) if on_uploaded is None else
                  copies(range(worker_ceiling)))
    with allocation as workers, ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        for part in parts:
            pending.append(pool.submit(copy_context().run, move, part))
            if len(pending) >= workers + 1:
                pending.pop(0).result()
        for upload in pending:
            upload.result()


def _record_sources(snapshot: GraphSnapshot) -> bool:
    if snapshot.record_sources is not None:
        return snapshot.record_sources
    manifest = snapshot.manifest
    return manifest is not None and manifest.record_sources is True


def finish_generated(table: TrainingTable, snapshot: GraphSnapshot,
                     request: TrainTableRequest, mlops: Optional[Any], *,
                     source_table: Optional[SourceTableEntry] = None,
                     source_version: Any = None,
                     started: Optional[Start] = None) -> TrainingTable:
    from kumo.engine._mlops import resolve

    settings = resolve(mlops)
    seed = None
    if request.split_family in _RANDOM_SPLITS:
        seed = (request.split_config or {}).get('rnd_seed') or 0
    table = replace(table, id=_table_id(table, snapshot, seed, source_version,
                                        custom=source_table is not None))
    _record_manifest(table, snapshot, request, seed, source_table=source_table,
                     started=None if settings is None else started)
    if settings is not None and settings.wants('training_table'):
        from kumo.engine._mlops import raise_on_error

        try:
            table._store(settings)
        except Exception as error:
            raise_on_error(settings, error, 'Training table generation',
                           stacklevel=3)
    return table


def _table_id(table: TrainingTable, snapshot: GraphSnapshot,
              seed: Optional[int], source_version: Any, *,
              custom: bool) -> str:
    from kumo_core.io.json import to_json_dict

    if custom and source_version is None:
        from kumo.engine._scratch import new_run_id
        return f'tt-{new_run_id()}'
    build = provenance.environment()
    key = json.dumps([
        snapshot.id, table.query,
        to_json_dict(table.generation_plan), seed,
        None if source_version is None else str(source_version),
        build.kumo_engine, build.build_commit, build.diskgraph,
        build.diskgraph_build_commit
    ], sort_keys=True, default=str)
    return f'tt-{hashlib.sha256(key.encode()).hexdigest()[:32]}'


def _record_manifest(table: TrainingTable, snapshot: GraphSnapshot,
                     request: TrainTableRequest, seed: Optional[int], *,
                     source_table: Optional[SourceTableEntry] = None,
                     started: Optional[Start] = None) -> None:
    from kumo_core.io.json import to_json_dict

    path = table.staging_dir / PROVENANCE_FILE
    try:
        parent = snapshot.manifest
        write_manifest(
            path,
            TrainingTableManifest(
                id=table.id,
                parents=TrainingTableParents(
                    snapshot=embedded(parent) if parent is not None else
                    stub('snapshot', snapshot.id),
                    source_table=source_table),
                query=table.query,
                generation_plan=to_json_dict(table.generation_plan),
                task_type=request.task_type,
                split_seed=seed,
                build=None if started is None else build_cost(
                    table.id, started, directory_bytes(table.staging_dir)),
                **stamp(),
            ))
    except Exception as error:
        warnings.warn(
            f"Could not write the training-table manifest at {path}: "
            f"{error}", UserWarning, stacklevel=3)

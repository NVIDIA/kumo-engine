# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

from kumo_core.artifacts import PROVENANCE_FILE
from kumo_core.model_plan import TrainingTableGenerationPlan
from kumo_core.training.table import TrainTableRequest
from kumoapi.model_plan import \
    TrainingTableGenerationPlan as PublicGenerationPlan
from kumoapi.train import TrainingTableSpec
from pyarrow.fs import FileSystem

from kumo.engine import _provenance as provenance
from kumo.engine._artifact_repository import ArtifactHandle, ArtifactRepository
from kumo.engine._manifest import (
    PreparedTrainingTableBundle,
    SourceTableEntry,
    TrainingTableManifest,
    TrainingTableParents,
    embedded,
    manifest_bytes,
    read_manifest,
    stamp,
    stub,
    write_manifest,
)
from kumo.engine._prep_cost import Start, build_cost, directory_bytes, start
from kumo.engine.connector.source_table import SourceTable
from kumo.engine.graph import GraphSnapshot

if TYPE_CHECKING:
    from kumo.engine.pquery.predictive_query import PredictiveQuery
    from kumo.engine.trainer.output_config import TrainingTableOutputConfig

_RANDOM_SPLITS = ('RandomSplit', 'RandomLinkSplit')


@dataclass(frozen=True)
class TrainingTable:
    r"""An immutable training table materialized from a predictive query.

    `Trainer.fit` consumes the generated paths, `required_stages`, and
    `generation_plan` without regenerating the table. It independently builds
    task metadata from the graph snapshot selected for that fit. This keeps
    the physical rows, anchors, splits, and effective forecast settings owned
    by the generated table rather than by a graph-bound training plan.
    """

    query: str
    train_table_path: Path
    manifest_path: Path
    staging_dir: Path
    #: Split artifacts that must exist in the generated staging directory.
    required_stages: tuple[str, ...]
    #: Effective generation settings carried forward into ``Trainer.fit``.
    generation_plan: TrainingTableGenerationPlan
    id: Optional[str] = field(default=None, compare=False)
    history_semantics: str = 'window_end'

    _artifact_handle: ArtifactHandle | None = field(
        default=None, compare=False, repr=False)
    _ingested_path: Path | None = field(default=None, compare=False, repr=False)
    _stored_manifest: TrainingTableManifest | None = field(
        default=None, compare=False, repr=False)

    @property
    def artifact_handle(self) -> ArtifactHandle | None:
        """Pinned cluster reference to generated rows or an ingested extension."""
        return self._artifact_handle

    @property
    def tt_id(self) -> str:
        """The DiskGraph id of this table."""
        from kumo_core.training.export import read_spec

        return read_spec(str(self.staging_dir))['tt_id']

    @property
    def manifest(self) -> Optional[TrainingTableManifest]:
        """The recorded manifest, if any."""
        if self._stored_manifest is not None:
            return self._stored_manifest
        return read_manifest(self.staging_dir / PROVENANCE_FILE,
                             TrainingTableManifest)

    def export(self, output_config: "TrainingTableOutputConfig") -> str:
        r"""Write the staged rows with a ``SPLIT`` column (``0`` train, ``1``
        validation, ``2`` test) for :meth:`from_source_table`. Returns the
        destination."""
        import tempfile

        from kumo_core.training.export import (
            export_train_table,
            identity,
            read_spec,
        )

        from kumo.engine._scratch import get_scratch_dir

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
        from kumo_core.sources import layout

        from kumo.engine.connector import is_file_destination

        name = output_config.table_name
        if (not is_file_destination(connector, name)
                or layout.file_type(name.rstrip('/')) == layout.CSV):
            return {}
        sidecars = self._sidecars()
        return {'sidecars': sidecars} if sidecars else {}

    def _sidecars(self) -> Dict[str, bytes]:
        if self._stored_manifest is not None:
            return {PROVENANCE_FILE: manifest_bytes(self._stored_manifest)}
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
    def _from_export(
        cls,
        filesystem: FileSystem,
        root: str,
        manifest: TrainingTableManifest,
    ) -> "TrainingTable":
        """Restore prepared exported rows without graph validation or normalization.

        Args:
            filesystem: Filesystem holding the complete MLOps export.
            root: Export directory containing split-labeled Parquet parts.
            manifest: Saved row provenance including native preparation metadata.

        Returns:
            A local, un-ingested table preserving exported labels and splits.

        Raises:
            ValueError: Preparation metadata or the exported rows are invalid.
            OSError: A required export file cannot be read.
        """
        from kumo_core.io.json import from_json_dict
        from kumo_core.pquery import validate_history_semantics
        from kumo_core.training.export import restore_train_table

        from kumo.engine._scratch import new_run_id, train_table_scratch_dir

        metadata = manifest.prepared_bundle
        if (
            metadata is None
            or not manifest.query
            or manifest.generation_plan is None
        ):
            raise ValueError(
                "Training-table export lacks prepared bundle metadata; "
                "regenerate and export the training table."
            )
        history_semantics = validate_history_semantics(
            manifest.history_semantics or "window_end"
        )
        parts = sorted(
            info.path
            for info in _listed(filesystem, root)
            if info.path.endswith(".parquet")
        )
        directory = train_table_scratch_dir(new_run_id()) / "restored"
        restore_train_table(parts, filesystem, str(directory), metadata.files)
        write_manifest(directory / PROVENANCE_FILE, manifest)
        return cls(
            query=manifest.query,
            train_table_path=directory / "tt.parquet",
            manifest_path=directory / "manifest.json",
            staging_dir=directory,
            required_stages=tuple(metadata.required_stages),
            generation_plan=from_json_dict(
                manifest.generation_plan, TrainingTableGenerationPlan
            ),
            id=manifest.id,
            history_semantics=history_semantics,
            _stored_manifest=manifest,
        )

    @classmethod
    def load_from_connector(cls, connector: Any, *, path: str,
                            pquery: "PredictiveQuery",  # noqa: F821
                            snapshot: GraphSnapshot) -> "TrainingTable":
        r"""Load a table written by :meth:`export` against ``snapshot``.

        A folder must be a complete export (with ``_SUCCESS``); load other
        folders with :meth:`from_source_table`.
        """
        import shutil

        from kumo_core.sources.object_store import _source_version

        from kumo.engine._mlops import MLOps, on_root
        from kumo.engine.connector import FileConnector
        from kumo.engine.trainer.trainer import _fetch_dir, fetch_parquet

        location = (connector.root.uri(path.lstrip('/'))
                    if isinstance(connector, MLOps) else path)
        connector, path = on_root(connector, path)
        history_semantics = _read_exported_history_semantics(connector, path)
        spec = TrainingTableSpec(split_col='SPLIT')
        stored = _stored_parts(connector, path)
        if stored is None:
            return cls.from_source_table(
                connector[path],
                spec,
                pq=pquery,
                snapshot=snapshot,
                history_semantics=history_semantics,
            )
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
                    record_sources=_record_sources(snapshot)),
                history_semantics=history_semantics)
        finally:
            shutil.rmtree(local, ignore_errors=True)

    def _store(self, settings: Any) -> None:
        ArtifactRepository(settings).publish_tt_rows(self)

    def _upload(self, filesystem: Any, path: str) -> None:
        import tempfile

        from kumo_core.artifact_export import export_selected_files
        from kumo_core.object_store_sink import _ArrowExportFiles
        from kumo_core.training.export import (
            identity,
            iter_export_parts,
            read_spec,
        )

        from kumo.engine._scratch import get_scratch_dir

        root = get_scratch_dir()
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as spill:
            export_selected_files(
                iter_export_parts(str(self.staging_dir), spill), path,
                fs=_ArrowExportFiles(filesystem, None),
                identity=identity(read_spec(str(self.staging_dir))),
                copy_parquet=partial(_move_each, filesystem),
                sidecars=self._sidecars())

    @classmethod
    def from_source_table(
        cls,
        source_table: SourceTable,
        spec: TrainingTableSpec,
        *,
        pq: "PredictiveQuery",  # noqa: F821
        snapshot: GraphSnapshot,
        plan: Optional[PublicGenerationPlan] = None,
        mlops: Optional[Any] = None,
        history_semantics: str = 'window_end',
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
                              plan=plan, mlops=mlops,
                              history_semantics=history_semantics)

    @classmethod
    def _from_rows(
        cls,
        source_table: SourceTable,
        spec: TrainingTableSpec,
        *,
        pq: "PredictiveQuery",  # noqa: F821
        snapshot: GraphSnapshot,
        plan: Optional[PublicGenerationPlan] = None,
        mlops: Optional[Any] = None,
        version: Any = None,
        source: Optional[SourceTableEntry] = None,
        history_semantics: str = 'window_end',
    ) -> "TrainingTable":
        # Local imports keep the immutable descriptor cheap to import and
        # avoid pquery -> trainer -> pquery cycles.
        from kumo_core.io.json import from_json_dict
        from kumo_core.pquery import (
            build_native_pquery_task_plan,
            validate_history_semantics,
        )
        from kumo_core.training.table import (
            PreparedCustomTrainingTable,
            generate_custom_train_table,
        )
        from kumo_core.training.workflow import (
            PreparedGraph,
            TrainingWorkflowRequest,
        )
        from kumoapi.json_serde import to_json_dict

        from kumo.engine._embeddings import no_encoder_inference_warnings
        from kumo.engine._scratch import new_run_id, train_table_scratch_dir
        from kumo.engine.connector._staging import stage_source_table
        from kumo.engine.pquery._custom_source import validate_training_source
        from kumo.engine.pquery.predictive_query import PredictiveQuery

        if not isinstance(pq, PredictiveQuery):
            raise TypeError("pq must be a kumo.engine PredictiveQuery")
        if not isinstance(spec, TrainingTableSpec):
            raise TypeError("spec must be a TrainingTableSpec")
        history_semantics = validate_history_semantics(history_semantics)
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
            virtual_versions=(snapshot.versioned_tables() or None if callable(
                getattr(snapshot, 'versioned_tables', None)) else None),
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
                history_semantics=history_semantics,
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
            history_semantics=history_semantics,
        )
        return finish_generated(
            table, snapshot, task_plan.train_table, mlops,
            source_table=source, source_version=version, started=started)


def _read_exported_history_semantics(connector: Any, path: str) -> str:
    """Read validated ``history_semantics`` from an exported table's manifest."""
    from kumo_core.pquery import validate_history_semantics
    from pyarrow.fs import FileType

    from kumo.engine.connector import file_store

    store = file_store(connector, path)
    if store is None:
        return 'window_end'
    filesystem, root = store[0], store[1].rstrip('/')
    manifest_path = f'{root}/{PROVENANCE_FILE}'
    try:
        info = filesystem.get_file_info(manifest_path)
    except OSError:
        return 'window_end'
    if info.type is not FileType.File:
        return 'window_end'
    with filesystem.open_input_stream(manifest_path) as stream:
        payload = json.loads(stream.readall().decode('utf-8'))
    if not isinstance(payload, dict):
        return 'window_end'
    raw = payload.get('history_semantics')
    return validate_history_semantics('window_end' if raw is None else raw)


def _stored_parts(connector: Any,
                  path: str) -> Optional[Tuple[Any, str, List[Any]]]:
    from pyarrow.fs import FileType

    from kumo.engine.connector import file_store
    from kumo.engine.trainer.trainer import _require_success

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


def _move_each(filesystem: Any, parts: Iterator[str], output: str) -> None:
    from kumo_core.object_store_sink import upload_file

    def move(part: str) -> None:
        upload_file(filesystem, part, output + os.path.basename(part))
        os.remove(part)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = []
        for part in parts:
            pending.append(pool.submit(move, part))
            if len(pending) > 1:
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
                                        custom=source_table is not None,
                                        history_semantics=getattr(
                                            request, 'history_semantics',
                                            'window_end')))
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
              custom: bool,
              history_semantics: str = 'window_end') -> str:
    from kumo_core.io.json import to_json_dict

    if custom and source_version is None:
        from kumo.engine._scratch import new_run_id
        return f'tt-{new_run_id()}'
    build = provenance.environment()
    key_parts: List[Any] = [
        snapshot.id, table.query,
        to_json_dict(table.generation_plan), seed,
        None if source_version is None else str(source_version),
        build.kumo_engine, build.build_commit, build.diskgraph,
        build.diskgraph_build_commit
    ]
    if history_semantics != 'window_end':
        key_parts.append(history_semantics)
    key = json.dumps(key_parts, sort_keys=True, default=str)
    return f'tt-{hashlib.sha256(key.encode()).hexdigest()[:32]}'


def _record_manifest(table: TrainingTable, snapshot: GraphSnapshot,
                     request: TrainTableRequest, seed: Optional[int], *,
                     source_table: Optional[SourceTableEntry] = None,
                     started: Optional[Start] = None) -> None:
    from kumo_core.io.json import to_json_dict
    from kumo_core.pquery import validate_history_semantics
    from kumo_core.training.export import bundle_metadata

    path = table.staging_dir / PROVENANCE_FILE
    try:
        parent = snapshot.manifest
        history_semantics = validate_history_semantics(
            getattr(table, 'history_semantics', 'window_end'))
        write_manifest(
            path,
            TrainingTableManifest(
                id=table.id,
                prepared_bundle=PreparedTrainingTableBundle(
                    files=bundle_metadata(str(table.staging_dir)),
                    required_stages=list(table.required_stages)),
                parents=TrainingTableParents(
                    snapshot=embedded(parent) if parent is not None else
                    stub('snapshot', snapshot.id),
                    source_table=source_table),
                query=table.query,
                generation_plan=to_json_dict(table.generation_plan),
                task_type=request.task_type,
                split_seed=seed,
                history_semantics=history_semantics,
                build=None if started is None else build_cost(
                    table.id, started, directory_bytes(table.staging_dir)),
                **stamp(),
            ))
    except Exception as error:
        warnings.warn(
            f"Could not write the training-table manifest at {path}: "
            f"{error}", UserWarning, stacklevel=3)

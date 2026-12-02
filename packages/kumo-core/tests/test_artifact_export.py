# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The export rules both backends obey."""

from __future__ import annotations

import hashlib
import posixpath
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from kumo_core.artifact_export import (
    EXPORT_MARKER_NAME,
    MULTI_DIMENSIONAL_CSV,
    MultiDimensionalCsvError,
    export_marker,
    flatten_arrays_for_csv,
)


def test_the_marker_is_named_what_both_backends_look_for() -> None:
    assert EXPORT_MARKER_NAME == "_KUMO_EXPORT"


def test_the_marker_digests_the_identity_it_is_given() -> None:
    """A cloud-written directory and a local retry recognise each other only
    while both digest the identity the same way."""
    assert export_marker("job-1") == hashlib.sha256(b"job-1").hexdigest()


def test_two_identities_are_told_apart() -> None:
    assert export_marker("job-1") != export_marker("job-2")


def test_an_embedding_column_becomes_a_space_separated_string() -> None:
    frame = pd.DataFrame({
        "ENTITY": [1, 2],
        "EMBEDDING": [np.array([0.1, 0.2]),
                      np.array([0.3, 0.4])],
    })

    assert flatten_arrays_for_csv(frame)["EMBEDDING"].tolist() == [
        "0.1 0.2", "0.3 0.4"
    ]


def test_a_list_column_is_rendered_like_an_array_one() -> None:
    """A frame handed straight to an export carries lists where one read back
    from Parquet carries arrays; both land the same way."""
    frame = pd.DataFrame({"E": [1], "M": [[1, 2, 3]]})

    assert flatten_arrays_for_csv(frame)["M"].tolist() == ["1 2 3"]


def test_an_arrow_backed_list_column_is_rendered_too() -> None:
    """A list column is not object dtype, and would otherwise walk past this
    into PyArrow's ``Unsupported Type: list<item: double>``."""
    frame = pa.table({
        "E": pa.array([1]),
        "M": pa.array([[0.1, 0.2]]),
    }).to_pandas(types_mapper=pd.ArrowDtype)

    assert flatten_arrays_for_csv(frame)["M"].tolist() == ["0.1 0.2"]


@pytest.mark.parametrize(
    "value",
    [
        np.array([[1, 2], [3, 4]]),
        [[1, 2], [3]],
        [np.array([1]), np.array([2])],
    ],
)
def test_a_nested_array_is_refused_rather_than_flattened(value: object) -> None:
    frame = pd.DataFrame({"E": [1], "M": [value]})

    with pytest.raises(MultiDimensionalCsvError, match="multi-dimensional"):
        flatten_arrays_for_csv(frame)


def test_the_refusal_is_still_catchable_as_a_value_error() -> None:
    """Giving the refusal a type of its own is for callers that translate it;
    a caller that only wants "the frame was rejected" keeps working with no
    import, which is how the local sink and its suite read it."""
    assert issubclass(MultiDimensionalCsvError, ValueError)


def test_the_refusal_is_worded_once() -> None:
    assert "multi-dimensional array" in MULTI_DIMENSIONAL_CSV
    assert "Parquet" in MULTI_DIMENSIONAL_CSV


def test_the_callers_frame_is_left_alone() -> None:
    """The frame belongs to the caller: an export must not rewrite the job's
    own rows on its way out."""
    frame = pd.DataFrame({"M": [np.array([1, 2])]})

    flatten_arrays_for_csv(frame)

    assert isinstance(frame["M"][0], np.ndarray)


def test_a_frame_with_nothing_to_render_is_returned_as_it_stands() -> None:
    """No copy at all where no column needs one."""
    frame = pd.DataFrame({"A": [1, 2], "B": [1.5, 2.5]})

    assert flatten_arrays_for_csv(frame) is frame


def test_file_metadata_uses_hosted_batch_bound_and_preserves_source(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from kumo_core.artifact_export import (
        artifact_rows_per_batch,
        local_parquet_batches,
        prepared_artifact_file,
    )
    source = tmp_path / 'scores.parquet'
    table = pa.table({'ENTITY': np.arange(400000, dtype=np.int64)})
    pq.write_table(table, source)
    before = source.read_bytes()
    batches = list(local_parquet_batches(str(source)))
    assert len(batches) > 1
    assert max(batch.num_rows
               for batch in batches) <= artifact_rows_per_batch(8)
    scratch_root = tmp_path / 'private-export'
    scratch_root.mkdir()
    with prepared_artifact_file(str(source), {'JOB_TIMESTAMP': 'fixed'},
                                scratch_root=str(scratch_root)) as staged:
        assert Path(staged).resolve().is_relative_to(scratch_root.resolve())
        assert pq.ParquetFile(staged).metadata.num_rows == 400000
        assert pq.ParquetFile(staged).schema_arrow.names == [
            'ENTITY', 'JOB_TIMESTAMP'
        ]
    assert source.read_bytes() == before


def test_stamped_columns_keep_the_source_types(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from kumo_core.artifact_export import prepared_artifact_file

    source = tmp_path / 'scores.parquet'
    schema = pa.schema([('ENTITY', pa.int64()), ('TARGET_PRED', pa.bool_()),
                        ('ANCHOR', pa.timestamp('ns', tz='UTC'))])
    pq.write_table(pa.table([[1, 2], [None, None], [None, 0]], schema=schema),
                   source)
    with prepared_artifact_file(str(source), {'BUNDLE_ID': 'b'}) as staged:
        assert pq.read_schema(staged) == schema.append(
            pa.field('BUNDLE_ID', pa.string()))


def test_stamping_builds_arrow_columns_not_python_lists(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from kumo_core.artifact_export import prepared_artifact_file

    source = tmp_path / 'scores.parquet'
    pq.write_table(pa.table({'ENTITY': np.arange(200000, dtype=np.int64)}),
                   source)
    real_array = pa.array

    def guarded(values, *args, **kwargs):
        assert not isinstance(values, list) or len(values) < 1000
        return real_array(values, *args, **kwargs)

    monkeypatch.setattr(pa, 'array', guarded)
    extra = {'BUNDLE_ID': 'b', 'RANK': 7, 'FLAG': True}
    with prepared_artifact_file(str(source), extra) as staged:
        got = pq.read_table(staged)
    assert got.schema.types[1:] == [pa.string(), pa.int64(), pa.bool_()]
    assert got.num_rows == 200000
    assert got['BUNDLE_ID'].unique().to_pylist() == ['b']
    assert got['RANK'].unique().to_pylist() == [7]
    assert got['FLAG'].unique().to_pylist() == [True]


@pytest.mark.parametrize('existing_empty', [False, True])
def test_multipart_failure_and_failed_recopy_remain_retryable(
        tmp_path, monkeypatch, existing_empty):
    import pyarrow.parquet as pq
    from kumo_core.artifact_export import export_selected_files
    from kumo_core.object_store_sink import _ArrowExportFiles
    from pyarrow.fs import LocalFileSystem

    sources = []
    for index in range(2):
        path = tmp_path / f'part-{index}.parquet'
        pq.write_table(pa.table({'id': [index]}), path)
        sources.append(str(path))
    target = tmp_path / 'output'
    if existing_empty:
        target.mkdir()
    fs = _ArrowExportFiles(LocalFileSystem(), None)
    success = target / '_SUCCESS'

    def interrupted_copy(pairs, **kwargs):
        assert not success.exists()
        fs.copy_file(*pairs[0])
        raise RuntimeError('interrupted transfer')

    def export():
        return export_selected_files(sources,
                                     str(target) + '/', fs=fs, identity='job-1')

    for _ in range(2):
        with monkeypatch.context() as patch:
            patch.setattr(fs, 'copy_files_threaded', interrupted_copy)
            with pytest.raises(RuntimeError, match='interrupted transfer'):
                export()
        assert not success.exists()
        assert (target /
                EXPORT_MARKER_NAME).read_text() == export_marker('job-1')
        assert pq.read_table(target / 'part-0.parquet')['id'].to_pylist() == [0]
        export()
        assert success.exists()
        assert pq.read_table(target / 'part-1.parquet')['id'].to_pylist() == [1]

    def denied(path):
        raise PermissionError('delete denied')

    with monkeypatch.context() as patch:
        patch.setattr(fs, 'rm', denied)
        patch.setattr(
            fs, 'copy_files_threaded',
            lambda *a, **kw: pytest.fail('copy before marker removal'))
        with pytest.raises(PermissionError, match='delete denied'):
            export()
    assert success.exists()


def test_csv_retry_replaces_partially_uploaded_part(tmp_path, monkeypatch):
    from kumo_core.artifact_export import export_selected_files
    from kumo_core.object_store_sink import _ArrowExportFiles
    from pyarrow.fs import LocalFileSystem

    source = tmp_path / 'source.parquet'
    expected = pd.DataFrame({'id': [10, 20]})
    expected.to_parquet(source)
    target = tmp_path / 'output'
    fs = _ArrowExportFiles(LocalFileSystem(), None)

    def export():
        export_selected_files([str(source)],
                              str(target) + '/', fs=fs, identity='job-1',
                              file_type='csv')

    def interrupted(source, destination, **kwargs):
        Path(destination).write_bytes(Path(source).read_bytes()[:6])
        raise RuntimeError('partial upload')

    with monkeypatch.context() as patch:
        patch.setattr(fs, 'copy_file', interrupted)
        with pytest.raises(RuntimeError, match='partial upload'):
            export()
    assert (target / 'part-00000.csv').stat().st_size == 6
    assert not (target / '_SUCCESS').exists()
    export()
    pd.testing.assert_frame_equal(pd.read_csv(target / 'part-00000.csv'),
                                  expected)
    assert (target / '_SUCCESS').exists()



def test_sidecars_are_best_effort_and_precede_success(tmp_path):
    import pyarrow.parquet as pq
    from kumo_core.artifact_export import export_selected_files
    from kumo_core.object_store_sink import _ArrowExportFiles
    from pyarrow.fs import LocalFileSystem

    source = tmp_path / 'part-0.parquet'
    pq.write_table(pa.table({'id': [1]}), source)
    target = tmp_path / 'output'
    fs = _ArrowExportFiles(LocalFileSystem(), None)
    write_bytes, touch = fs.write_bytes, fs.touch

    def denied(path, value):
        if path.endswith('bad.json'):
            raise PermissionError('denied')
        write_bytes(path, value)

    def checked_touch(path):
        assert (target / 'meta.json').read_bytes() == b'{}'
        touch(path)

    fs.write_bytes, fs.touch = denied, checked_touch
    with pytest.warns(UserWarning, match='denied'):
        export_selected_files([str(source)], f'{target}/', fs=fs,
                              identity='job-1', sidecars={
                                  'meta.json': b'{}',
                                  'bad.json': b'{}'
                              })
    assert (target / '_SUCCESS').exists()


class _Bucket:
    """Object-store paths, ``bucket/key``, on a local directory."""
    def __init__(self, root):
        from pyarrow.fs import LocalFileSystem, SubTreeFileSystem

        root.mkdir(exist_ok=True)
        self.files = SubTreeFileSystem(str(root), LocalFileSystem())

    def holds_files(self, connector, path):
        return path.startswith('@stage')

    def filesystem(self, connector, path):
        return self.files, path.rstrip('/')


class _Gcs:
    """A local store listed as GCS lists one without folder objects: a
    folder shows only in a recursive listing, through the files below it."""
    type_name = 'gcs'

    def __init__(self, files):
        self._files = files

    def __getattr__(self, name):
        return getattr(self._files, name)

    def get_file_info(self, query):
        from pyarrow.fs import FileSelector

        infos = self._files.get_file_info(query)
        if isinstance(query, FileSelector):
            return [info for info in infos if info.is_file]
        return infos

    def open_output_stream(self, path, metadata=None):
        self._files.create_dir(posixpath.dirname(path), recursive=True)
        return self._files.open_output_stream(path)


def _sink(kind, root):
    from kumo_core.object_store_sink import (
        FilesystemSink,
        ObjectStoreSinkBackend,
    )

    store = _Bucket(root)
    if kind == 'stage':
        return FilesystemSink(store)
    files = _Gcs(store.files) if kind == 'gcs' else store.files

    class Sink(ObjectStoreSinkBackend):
        scheme = provider = 'test'

        def _destination(self, connector, coordinate):
            return files, coordinate

    return Sink()


def _stored(tmp_path):
    return sorted(path for path in (tmp_path / 'store').rglob('*')
                  if path.is_file())


def _exported(tmp_path, kind, name):
    import pyarrow.parquet as pq

    source = tmp_path / 'part-0.parquet'
    pq.write_table(pa.table({'id': [1]}), source)
    sink = _sink(kind, tmp_path / 'store')
    sink.write_files(None, name, [str(source)], export_id='first')
    return sink, [str(source)], sorted((tmp_path / 'store').rglob('*'))


@pytest.mark.parametrize('broken', ['marker', 'listing'])
def test_a_replace_it_cannot_plan_fails_before_anything_is_deleted(
        tmp_path, monkeypatch, broken):
    from kumo_core import object_store_sink
    from kumoapi.jobs import WriteMode
    from pyarrow.fs import FileInfo, FileType

    sink, files, before = _exported(tmp_path, 'bucket', 'bucket/out/')
    if broken == 'marker':

        def denied(storage, path):
            raise PermissionError(path)

        monkeypatch.setattr(object_store_sink._ArrowExportFiles, 'read_text',
                            denied)
        error, match = PermissionError, None
    else:
        # S3 lists a key such as `out//x` as the folder itself.
        entries = object_store_sink._entries
        monkeypatch.setattr(
            object_store_sink, '_entries', lambda filesystem, directory: [
                *entries(filesystem, directory),
                FileInfo(directory, FileType.Directory)
            ])
        error, match = OSError, 'not a path below it'
    with pytest.raises(error, match=match):
        sink.preflight_write_files(None, 'bucket/out/', WriteMode.OVERWRITE)
    with pytest.raises(error, match=match):
        sink.write_files(None, 'bucket/out/', files, export_id='second',
                         replace=True)
    assert sorted((tmp_path / 'store').rglob('*')) == before


def test_gcs_folders_without_folder_objects_count(tmp_path):
    """Admission and replacement see the same complete GCS listing."""
    from kumo_core.artifact_export import ArtifactDestinationConflict
    from kumoapi.jobs import WriteMode

    sink, files, _ = _exported(tmp_path, 'gcs', 'bucket/out/')
    bucket = tmp_path / 'store' / 'bucket'
    for path in ('other/date=1/part.parquet', 'out/stale/part.parquet'):
        (bucket / path).parent.mkdir(parents=True)
        (bucket / path).write_bytes(b'x')
    before = _stored(tmp_path)
    for mode in (None, WriteMode.OVERWRITE):
        with pytest.raises(ArtifactDestinationConflict, match="didn't write"):
            sink.preflight_write_files(None, 'bucket/other/', mode)
        with pytest.raises(ArtifactDestinationConflict, match="didn't write"):
            sink.write_files(None, 'bucket/other/', files, export_id='second',
                             replace=mode is WriteMode.OVERWRITE)
    assert _stored(tmp_path) == before

    sink.write_files(None, 'bucket/out/', files, export_id='second',
                     replace=True)
    assert not (bucket / 'out' / 'stale' / 'part.parquet').exists()
    assert (bucket / 'out' / EXPORT_MARKER_NAME).read_text() == export_marker(
        'second')


def test_a_clear_deletes_each_listed_entry_and_the_marker_last():
    from kumo_core.object_store_sink import _clear
    from pyarrow.fs import FileInfo, FileType

    class Listed:
        type_name = 's3'

        def __init__(self, *names):
            self.deleted = []
            self.entries = [
                FileInfo(f'bucket/out/{name}'.rstrip('/'),
                         FileType.Directory if name.endswith('/')
                         else FileType.File) for name in names
            ]

        def get_file_info(self, selector):
            return self.entries

        def delete_file(self, path):
            self.deleted.append(path)

        def delete_dir(self, path):
            self.deleted.append(f'{path}/')

    # S3 lists `x` as an object and as a prefix; GCS lists folder objects
    # and a nested marker recursively.
    store = Listed(EXPORT_MARKER_NAME, 'x/', 'x', 'a/', 'a/b/',
                   f'nested/{EXPORT_MARKER_NAME}', '_SUCCESS', 'part.parquet')
    _clear(store, 'bucket/out')
    assert store.deleted == [
        'bucket/out/_SUCCESS', f'bucket/out/nested/{EXPORT_MARKER_NAME}',
        'bucket/out/part.parquet', 'bucket/out/x', 'bucket/out/a/b/',
        'bucket/out/a/', 'bucket/out/x/', f'bucket/out/{EXPORT_MARKER_NAME}'
    ]


@pytest.mark.parametrize('kind, root', [('bucket', 'bucket/'),
                                        ('stage', '@stage/')])
def test_a_storage_root_is_never_replaced(tmp_path, kind, root):
    from kumo_core.artifact_export import ArtifactDestinationConflict
    from kumoapi.jobs import WriteMode

    sink, files, before = _exported(tmp_path, kind, root)
    with pytest.raises(ArtifactDestinationConflict, match='storage root'):
        sink.preflight_write_files(None, root, WriteMode.OVERWRITE)
    with pytest.raises(ArtifactDestinationConflict, match='storage root'):
        sink.write_files(None, root, files, export_id='second', replace=True)
    assert sorted((tmp_path / 'store').rglob('*')) == before


def test_a_failed_replace_stays_unpublished_and_can_be_retried(
        tmp_path, monkeypatch):
    from kumo_core import object_store_sink
    from pyarrow.fs import FileInfo, FileType

    sink, files, _ = _exported(tmp_path, 'bucket', 'bucket/out/')
    out = tmp_path / 'store' / 'bucket' / 'out'
    entries = object_store_sink._entries
    # A shard whose delete fails partway through the clear.
    monkeypatch.setattr(
        object_store_sink, '_entries', lambda filesystem, directory: [
            *entries(filesystem, directory),
            FileInfo(f'{directory}/lost.parquet', FileType.File)
        ])
    with pytest.raises(OSError):
        sink.write_files(None, 'bucket/out/', files, export_id='second',
                         replace=True)
    assert not (out / '_SUCCESS').exists()
    assert (out / EXPORT_MARKER_NAME).exists()
    monkeypatch.undo()
    sink.write_files(None, 'bucket/out/', files, export_id='second',
                     replace=True)
    assert (out / '_SUCCESS').exists()

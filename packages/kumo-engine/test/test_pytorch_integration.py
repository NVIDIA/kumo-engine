# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime
from decimal import Decimal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from kumo_core.sources.errors import SourceNotFoundError

from kumo.engine.connector.file import FileConnector
from kumo.engine.integrations.pytorch import stage_tables

api = pytest.importorskip('kumo.pytorch.api')

_UTC = pa.timestamp('ms', tz='UTC')


@pytest.fixture(autouse=True)
def scratch(tmp_path, monkeypatch):
    monkeypatch.setattr('kumo.settings._configured', tmp_path / 'scratch')
    return tmp_path / 'scratch'


def test_staged_tables_feed_a_kumo_pytorch_batch(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    pq.write_table(pa.table({'user_id': [1, 2]}), data / 'users.parquet')
    pq.write_table(
        pa.table({
            'purchase_id': [101, 102, 103, 201],
            'user_id': [1, 1, 1, 2],
            'at':
            pa.array([datetime(2024, 1, day) for day in (2, 8, 12, 6)], _UTC),
            'amount':
            pa.array([Decimal(v) for v in ('12.00', '30.50', '99.00', '18.25')],
                     pa.decimal128(12, 2)),
        }), data / 'purchases.parquet')
    pq.write_table(
        pa.table({
            'user_id': [1, 2],
            'at': pa.array([datetime(2024, 1, 10)] * 2, _UTC),
        }), data / 'requests.parquet')
    connector = FileConnector(root_dir=str(data))

    graph = stage_tables(
        {name: connector[name]
         for name in ('users', 'purchases')})
    requests = stage_tables({'requests': connector['requests']})

    purchases = graph.tables['purchases']
    amount = pq.read_table(purchases.path).schema.field('amount')
    assert amount.type == pa.decimal128(12, 2)
    assert purchases.version is not None

    schema = api.DataSchema(
        tables=(
            api.TableSpec(name='users', primary_key='user_id',
                          time_column=api.NON_TEMPORAL),
            api.TableSpec(name='purchases', primary_key='purchase_id',
                          time_column='at'),
        ),
        relations=(api.RelationSpec(name='user_purchases', left_table='users',
                                    left_key='user_id', right_table='purchases',
                                    right_key='user_id'), ),
    )
    past = api.Rows(path=('user_purchases', ),
                    time=api.TimeWindow(column='at', stop=0))
    sample = api.SampleSpec(
        entity=api.EntitySpec(table='users', entity_type='user'),
        events={
            'purchases':
            api.EventSpec(rows=past,
                          fields={'amount': api.Field(column='amount')})
        },
    )
    batch = api.BatchSpec(
        inputs={
            'history':
            api.Input(
                source=api.EventSource(events=('purchases', )),
                representation=api.Fields(fields=(
                    api.Encode(field='amount', encoding=api.ZScore()), )),
                layout=api.Padded(),
            ),
        },
        batching=api.Batching(max_samples=2),
    )
    contract = api.DataLoaderSpec(schema=schema, sample=sample, batch=batch)
    anchors = api.AnchorTable(source=requests.source('requests'),
                              entity_id='user_id', as_of_time='at')
    engine = api.DiskGraphEngine()
    with api.prepare(
            contract=contract, dataset=graph.dataset(),
            engine=engine) as plan, plan.materialize(anchors=anchors) as task:
        result = next(iter(task.batches(output_format='model')))

    # Purchases before January 10: two by user 1, one by user 2.
    assert result.inputs['history']['valid'].sum(dim=1).tolist() == [2, 1]


def test_stage_tables_leaves_nothing_when_a_table_fails(tmp_path, scratch):
    data = tmp_path / 'data'
    data.mkdir()
    pq.write_table(pa.table({'user_id': [1]}), data / 'users.parquet')
    connector = FileConnector(root_dir=str(data))

    with pytest.raises(SourceNotFoundError):
        stage_tables({name: connector[name] for name in ('users', 'missing')})

    assert list((scratch / 'staging' / 'pytorch').iterdir()) == []


def test_stage_tables_remote_passthrough_s3_zero_download(tmp_path, scratch,
                                                          monkeypatch):
    from pyarrow.fs import LocalFileSystem, SubTreeFileSystem
    from kumo_core.sources.object_store import ObjectStoreSourceReader
    from kumo_s3.backend import S3SourceBackend

    from kumo.engine.connector.s3 import S3Connector

    # Back a fake S3 bucket root with SubTreeFileSystem so ObjectStoreSourceReader
    # resolves realistic "<bucket>/<prefix>/..." paths with zero local downloads.
    bucket_root = tmp_path / 'fake_s3' / 'test-bucket' / 'warehouse'
    (bucket_root / 'orders').mkdir(parents=True)
    pq.write_table(pa.table({'order_id': [1, 2]}),
                   bucket_root / 'orders' / 'part-00000.parquet')
    pq.write_table(pa.table({'order_id': [3, 4]}),
                   bucket_root / 'orders' / 'part-00001.parquet')
    pq.write_table(pa.table({'user_id': [10, 20]}),
                   bucket_root / 'users.parquet')

    fake_s3_fs = SubTreeFileSystem(str(tmp_path / 'fake_s3'),
                                   LocalFileSystem())

    class _FakeS3Backend(S3SourceBackend):
        def _over(self, connector, bucket, root, region):
            del connector, bucket, region
            return ObjectStoreSourceReader(fake_s3_fs, root=root)

        def prepare_ingest(self, *args, **kwargs):
            raise AssertionError(
                'prepare_ingest must not run in remote_passthrough mode')

    connector = S3Connector(root_dir='s3://test-bucket/warehouse/')
    monkeypatch.setattr(connector, 'source_backend', _FakeS3Backend())

    staged = stage_tables(
        {'orders': connector['orders'], 'users': connector['users']},
        remote_passthrough=True,
    )

    assert staged.root is None
    assert not (scratch / 'staging' / 'pytorch').exists()

    orders = staged.tables['orders']
    users = staged.tables['users']
    assert orders.remote is True
    assert users.remote is True
    assert orders.path == 's3://test-bucket/warehouse/orders'
    assert orders.uris == (
        's3://test-bucket/warehouse/orders/part-00000.parquet',
        's3://test-bucket/warehouse/orders/part-00001.parquet',
    )
    assert orders.version is not None

    assert users.path == 's3://test-bucket/warehouse/users.parquet'
    assert users.uris == ('s3://test-bucket/warehouse/users.parquet', )

    # Handoff produces valid kumo.pytorch Parquet / Dataset descriptors.
    assert staged.source('orders') == api.Parquet(
        path='s3://test-bucket/warehouse/orders')
    dataset = staged.dataset()
    assert dataset.tables['orders'].path == 's3://test-bucket/warehouse/orders'
    assert dataset.tables['users'].path == (
        's3://test-bucket/warehouse/users.parquet')

    # remove() is a safe no-op for pure remote passthrough.
    staged.remove()


def test_stage_tables_remote_passthrough_gcs_and_mixed_local(tmp_path, scratch,
                                                             monkeypatch):
    from types import SimpleNamespace
    from kumoapi.source_table import FileType

    from kumo.engine.connector.gcs import GCSConnector

    local_data = tmp_path / 'local'
    local_data.mkdir()
    pq.write_table(pa.table({'id': [1, 2]}), local_data / 'anchors.parquet')
    file_connector = FileConnector(root_dir=str(local_data))

    class _FakeGCSBackend:
        def get_table_config(self, connector, table_name):
            del connector, table_name
            return SimpleNamespace(
                source_table=SimpleNamespace(file_type=FileType.PARQUET))

        def get_download_urls(self, connector, table_name):
            del connector
            return [
                f'gs://test-gcs-bucket/prefix/{table_name}/part-0.parquet',
                f'gs://test-gcs-bucket/prefix/{table_name}/part-1.parquet',
            ]

        def table_location(self, connector, table_name):
            del connector
            return f'gs://test-gcs-bucket/prefix/{table_name}'

        def get_data_version(self, connector, table_name):
            del connector, table_name
            return 'gcs-v1'

        def prepare_ingest(self, *args, **kwargs):
            raise AssertionError('prepare_ingest must not be called for remote GCS')

    gcs_connector = GCSConnector(root_dir='gs://test-gcs-bucket/prefix/')
    monkeypatch.setitem(gcs_connector.__dict__, 'source_backend',
                        _FakeGCSBackend())

    staged = stage_tables(
        {
            'events': gcs_connector['events'],
            'anchors': file_connector['anchors'],
        },
        remote_passthrough=True,
    )

    assert staged.root is not None
    assert staged.tables['events'].remote is True
    assert staged.tables['events'].path == 'gs://test-gcs-bucket/prefix/events'
    assert staged.tables['events'].version == 'gcs-v1'
    assert staged.tables['events'].uris == (
        'gs://test-gcs-bucket/prefix/events/part-0.parquet',
        'gs://test-gcs-bucket/prefix/events/part-1.parquet',
    )
    assert staged.tables['anchors'].remote is False
    assert staged.tables['anchors'].path.exists()
    staged.remove()
    assert not staged.root.exists()


def test_stage_tables_remote_passthrough_rejects_csv(monkeypatch):
    from types import SimpleNamespace
    from kumoapi.source_table import FileType

    from kumo.engine.connector.s3 import S3Connector

    class _FakeCSVBackend:
        def get_table_config(self, connector, table_name):
            del connector, table_name
            return SimpleNamespace(
                source_table=SimpleNamespace(file_type=FileType.CSV))

    s3_connector = S3Connector(root_dir='s3://test-bucket/raw/')
    monkeypatch.setitem(s3_connector.__dict__, 'source_backend',
                        _FakeCSVBackend())

    with pytest.raises(NotImplementedError, match='requires Parquet'):
        stage_tables({'events': s3_connector['events']},
                     remote_passthrough=True)

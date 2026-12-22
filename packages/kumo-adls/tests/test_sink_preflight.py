# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kumo_adls import native_output
from kumo_adls.session import CLOUDS
from kumo_adls.sink import ADLSSinkBackend
from kumo_core.sources.principals import Principal
from kumoapi.data_source import ADLSIdentityConfig
from kumoapi.jobs import WriteMode
from sources.identities import AMBIENT_ADLS_PRINCIPAL as AMBIENT_PRINCIPAL


@pytest.mark.parametrize('cloud', list(CLOUDS))
@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('full_uri', [False, True])
def test_supported_preflight_constructs_no_clients(monkeypatch, connector,
                                                   cloud, explicit, full_uri):
    suffix, _, authority = CLOUDS[cloud]
    monkeypatch.setenv('AZURE_AUTHORITY_HOST', 'https://' + authority)
    monkeypatch.setenv('AZURE_TENANT_ID', 'tenant')
    monkeypatch.setenv('AZURE_CLIENT_ID', 'client')
    monkeypatch.setenv('AZURE_FEDERATED_TOKEN_FILE', '/projected/token')
    principal = (
        Principal(
            "workload",
            ADLSIdentityConfig(tenant_id="tenant", client_id="client", cloud=cloud),
            None,
        )
        if explicit
        else AMBIENT_PRINCIPAL
    )
    backend = ADLSSinkBackend(principal)
    forbidden = Mock(
        side_effect=AssertionError('preflight constructed a client'))
    monkeypatch.setattr('kumo_adls.backend.source_access', forbidden)
    monkeypatch.setattr(native_output, 'AzureFileSystem', forbidden)
    monkeypatch.setattr(native_output, 'FileSystem',
                        SimpleNamespace(from_uri=forbidden))
    target = 'predictions.parquet'
    if full_uri:
        target = f'abfss://curated@companylake.{suffix}/orders/{target}'
    before = dict(os.environ)

    backend.preflight_write_files(connector(suffix=suffix), target,
                                  write_mode=WriteMode.OVERWRITE)

    forbidden.assert_not_called()
    assert dict(os.environ) == before


def test_preflight_refuses_other_files_and_lets_overwrite_replace_an_export(
        service, connector):
    from kumo_core.artifact_export import ArtifactDestinationConflict

    backend = ADLSSinkBackend(AMBIENT_PRINCIPAL)
    target = connector()
    backend.preflight_write_files(target, 'out/')
    service.files['curated/orders/out/part.parquet'] = b'data'
    service.directories.add('curated/orders/out')
    for mode in (None, WriteMode.OVERWRITE):
        with pytest.raises(ArtifactDestinationConflict, match="didn't write"):
            backend.preflight_write_files(target, 'out/', write_mode=mode)
    service.files['curated/orders/out/_KUMO_EXPORT'] = b'earlier'
    with pytest.raises(ArtifactDestinationConflict, match='already contains'):
        backend.preflight_write_files(target, 'out/')
    backend.preflight_write_files(target, 'out/',
                                  write_mode=WriteMode.OVERWRITE)
    with pytest.raises(NotImplementedError, match='OVERWRITE'):
        backend.preflight_write_files(target, 'out/',
                                      write_mode=WriteMode.APPEND)


def test_overwrite_deletes_only_the_exports_own_entries(
        service, connector, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from kumo_core.artifact_export import EXPORT_MARKER_NAME, export_marker

    source = tmp_path / 'part-0.parquet'
    pq.write_table(pa.table({'id': [1]}), source)
    backend = ADLSSinkBackend(AMBIENT_PRINCIPAL)
    # Glob characters in the folder name must not reach the sibling `out1`.
    for folder in ('out[1]', 'out1'):
        backend.write_files(connector(), f'{folder}/', [str(source)],
                            export_id=folder)
        service.files[f'curated/orders/{folder}/stale/part.parquet'] = b'x'
        service.directories.add(f'curated/orders/{folder}/stale')
    sibling = {
        name: data
        for name, data in service.files.items() if '/out1/' in name
    }

    backend.write_files(connector(), 'out[1]/', [str(source)],
                        export_id='again', replace=True)
    assert 'curated/orders/out[1]' in service.directories
    assert 'curated/orders/out[1]/stale/part.parquet' not in service.files
    assert service.files[f'curated/orders/out[1]/{EXPORT_MARKER_NAME}'] == (
        export_marker('again').encode())
    assert {
        name: data
        for name, data in service.files.items() if '/out1/' in name
    } == sibling


@pytest.mark.parametrize('mode', [None, WriteMode.OVERWRITE])
@pytest.mark.parametrize('path', ['out/', 'scores.parquet'])
def test_preflight_resolves_once_and_only_opens_storage_for_occupancy(
        service, connector, monkeypatch, mode, path):
    backend = ADLSSinkBackend(AMBIENT_PRINCIPAL)
    target = connector()
    resolve = Mock(wraps=backend._resolved)
    filesystem = Mock(wraps=backend._filesystem)
    monkeypatch.setattr(backend, '_resolved', resolve)
    monkeypatch.setattr(backend, '_filesystem', filesystem)

    backend.preflight_write_files(target, path, write_mode=mode)

    resolve.assert_called_once_with(target, path)
    assert filesystem.call_count == int(path.endswith('/'))

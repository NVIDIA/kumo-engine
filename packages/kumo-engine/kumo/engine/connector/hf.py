# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import cached_property
from typing import Literal, Optional, Union

from kumo.engine._local_schema import HFConnectorConfig, HFSourceTable
from kumo.engine.connector._extras import import_provider
from kumo.engine.connector.base import Connector


class HFConnector(Connector):
    """Hugging Face Hub datasets, models and buckets; ``kumo-engine[hf]``.

    Args:
        root_dir: e.g. ``hf://datasets/org/name@v1/data``; table names are
            relative to it. None: table names are full ``hf://`` URIs.
        token: None uses ``HF_TOKEN`` or a saved login, False is anonymous.
    """
    def __init__(self, *, root_dir: Optional[str] = None,
                 token: Optional[Union[str, bool]] = None) -> None:
        super().__init__()
        if root_dir is not None:
            root_dir = import_provider('kumo_hf.location',
                                       'hf').parse(root_dir).to_uri()
        self._config = HFConnectorConfig(root_dir=root_dir)
        self._token = token

        self._constructor_settings = {
            'root_dir': root_dir,
            'token': token,
        }

    @property
    def source_type(self) -> Literal['HF']:
        return 'HF'

    @property
    def config(self) -> HFConnectorConfig:
        return self._config

    @cached_property
    def source_backend(self):
        backend = import_provider('kumo_hf.backend', 'hf').HFSourceBackend
        return backend(root=self._config.root_dir, token=self._token)

    @cached_property
    def sink_backend(self):
        backend = import_provider('kumo_hf.sink', 'hf').HFSinkBackend
        return backend(root=self._config.root_dir, token=self._token)

    def source_table_for(self, table_name: str) -> HFSourceTable:
        table = self.source_backend.get_table_config(self, table_name)
        return HFSourceTable(uri=table.uri, file_type=table.file_type)

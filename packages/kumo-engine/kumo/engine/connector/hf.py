# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local Hugging Face Hub connector."""

from functools import cached_property
from typing import Literal, Optional, Union

from kumo.engine._local_schema import HFConnectorConfig, HFSourceTable
from kumo.engine.connector._extras import import_provider
from kumo.engine.connector.base import Connector


class HFConnector(Connector):
    """Read and write Hugging Face Hub repositories and buckets.

    Install ``kumo-engine[hf]``. Set ``root_dir`` to a dataset or model
    repository (optionally at a revision) or a bucket, with an optional
    prefix; table names are then relative paths below it. Leave it None to
    use full ``hf://`` URIs as table names.

    Args:
        root_dir: Optional root, for example
            ``hf://datasets/my-org/my-dataset/data`` or
            ``hf://buckets/my-org/my-bucket``.
        token: None uses ``huggingface_hub``'s own resolution (``HF_TOKEN``
            or a saved login), False reads anonymously, a string is an
            explicit token.
    """
    def __init__(self, *, root_dir: Optional[str] = None,
                 token: Optional[Union[str, bool]] = None) -> None:
        super().__init__()
        if root_dir is not None:
            root_dir = import_provider('kumo_hf.location',
                                       'hf').normalize_root(root_dir)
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

    def __repr__(self) -> str:
        return f'{type(self).__name__}(root_dir={self._config.root_dir!r})'

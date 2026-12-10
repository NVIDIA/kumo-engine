# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connector transport reconstructs settings without cached backends."""

import pickle
from pathlib import Path

import pytest

from kumo.engine.connector import (
    ADLSConnector,
    BigQueryConnector,
    DatabricksConnector,
    FileConnector,
    GCSConnector,
    HFConnector,
    S3Connector,
    S3Identity,
    SnowflakeConnector,
    SnowflakeIdentity,
)


@pytest.mark.parametrize(
    "provider",
    [
        "file",
        "s3",
        "gcs",
        "adls",
        "hf",
        "snowflake",
        "bigquery",
        "databricks",
    ],
)
def test_connector_pickle_reconstructs_without_cached_clients(
    provider: str, tmp_path: Path
) -> None:
    """Only constructor settings, including staging options, reach workers."""
    connectors = {
        "file": lambda: FileConnector(root_dir=str(tmp_path)),
        "s3": lambda: S3Connector(root_dir="s3://bucket/prefix", identity=S3Identity()),
        "gcs": lambda: GCSConnector(
            root_dir="gs://bucket/prefix", requester_pays_project="billing"
        ),
        "adls": lambda: ADLSConnector(),
        "hf": lambda: HFConnector(token="test-token"),
        "snowflake": lambda: SnowflakeConnector(
            warehouse="wh",
            database="db",
            schema_name="schema",
            identity=SnowflakeIdentity(
                account="acct", username="user", password="secret"
            ),
        ),
        "bigquery": lambda: BigQueryConnector(
            project_id="project-example",
            dataset_id="data",
            staging_uri="gs://bucket/stage",
            require_staged=True,
        ),
        "databricks": lambda: DatabricksConnector(
            catalog="cat",
            schema_name="schema",
            warehouse_id="wh",
            staging_volume_path="/Volumes/c/s/v",
            require_staged=True,
        ),
    }
    connector = connectors[provider]()
    # Deliberately unpicklable cached clients must never enter the wire payload.
    connector.__dict__["source_backend"] = lambda: None
    connector.__dict__["sink_backend"] = lambda: None
    connector.__dict__["_connection"] = lambda: None
    restored = pickle.loads(pickle.dumps(connector))
    assert restored.config == connector.config
    assert restored._principal == connector._principal
    assert "source_backend" not in restored.__dict__
    assert "sink_backend" not in restored.__dict__
    assert "_connection" not in restored.__dict__
    assert (
        restored._constructor_settings.keys() == connector._constructor_settings.keys()
    )
    if provider == "bigquery":
        assert restored.staging_uri == "gs://bucket/stage" and restored.require_staged
    if provider == "databricks":
        assert (
            restored.staging_volume_path == "/Volumes/c/s/v" and restored.require_staged
        )


def test_relative_file_root_survives_a_different_worker_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconstruction keeps the resolved source directory, independent of cwd."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    (first / "data").mkdir(parents=True)
    second.mkdir()
    monkeypatch.chdir(first)
    connector = FileConnector(root_dir="data")
    payload = pickle.dumps(connector)
    monkeypatch.chdir(second)
    restored = pickle.loads(payload)
    assert restored.config == connector.config
    assert restored._constructor_settings["root_dir"] == str(first / "data")

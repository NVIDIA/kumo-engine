# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Actor encoding retains tokenization state without trainer-local model files."""

import pickle
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pytest
from kumo_core.diskgraph.batch_encoder import RuntimeBatchEncoder
from kumo_core.embedding_models import GloVeVectors
from kumo_core.encoders.tensor_mapper import TextTensorMapper


@pytest.mark.parametrize("transport", ["pickle", "ray"])
def test_remote_encoder_preserves_vocabulary_without_embedding_files(
    transport: str,
) -> None:
    """A restored tokenizer works after leaving the trainer's vocabulary cache."""
    model = object.__new__(GloVeVectors)
    model.path = Path("/trainer-only/embedding")
    model.model, model.dim = "glove.6B", 50
    model._release = None
    mapper = TextTensorMapper(model)
    encoder = RuntimeBatchEncoder(
        "task",
        {"entities": {"text": mapper}},
        {},
        None,
        None,
        {},
        {},
        None,
        "s",
        True,
    )
    with (
        patch.object(
            GloVeVectors, "_read_vocabulary", return_value=pd.Index(["red", "shoe"])
        ),
        patch.object(GloVeVectors, "vectors", side_effect=AssertionError("no vectors")),
    ):
        payload = pickle.dumps(encoder)
    restored = pickle.loads(payload)
    restored = pickle.loads(pickle.dumps(restored))

    def tokenize(value: RuntimeBatchEncoder) -> tuple[list[int], list[int]]:
        """Encode without consulting the trainer's model directory or registry."""
        feature = value.mapper_bank["entities"]["text"](
            pa.array(["Red shoe", None, "shoe"])
        )
        return feature.values.tolist(), feature.offset.tolist()

    if transport == "ray":
        ray = pytest.importorskip("ray")
        ray.init(num_cpus=1, include_dashboard=False, object_store_memory=100 * 1024**2)
        try:
            actual = ray.get(ray.remote(tokenize).remote(restored))
        finally:
            ray.shutdown()
    else:
        actual = tokenize(restored)
    assert actual == ([0, 1, 1], [0, 2, 2, 3])

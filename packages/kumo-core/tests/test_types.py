# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from kumo_core.types import (
    PredictionArtifactType,
    TaskType,
    TaskTypeWithReason,
    TrainTableType,
)
from kumoapi.typing import Dtype, Stype


def test_portable_task_type_preserves_selected_training_semantics():
    assert TaskType.BINARY_CLASSIFICATION.is_node_pred
    assert TaskType.REGRESSION.has_numerical_target
    assert TaskType.STATIC_LINK_PREDICTION.is_link_pred
    assert TaskType.TEMPORAL_LINK_PREDICTION.is_ranking
    assert not TaskType.FORECASTING.supports_xai


def test_portable_task_type_with_reason_preserves_fields():
    result = TaskTypeWithReason(TaskType.REGRESSION, "numeric target")

    assert result.task_type is TaskType.REGRESSION
    assert result.reason == "numeric target"


def test_portable_train_table_and_artifact_types_preserve_values():
    assert TrainTableType.TEMPORAL_NODE_PRED.is_temporal
    assert TrainTableType.STATIC_LINK_PRED.is_link_pred
    assert (PredictionArtifactType.PREDICTIONS.output_file_name ==
            "predictions.parquet")


def test_portable_dtype_and_stype_preserve_training_facing_behavior():
    assert Dtype.int64.is_int()
    assert Dtype.floatlist.list_element_type() is Dtype.float
    assert Dtype.string.supports_cast_to_temporal()
    assert Stype.numerical.supports_dtype(Dtype.float32)
    assert Stype.sequence.supports_dtype(Dtype.floatlist)
    assert not Stype.sequence.supports_dtype(Dtype.stringlist)
    # `str` is the bare value now that `Stype` is kumoapi's. The old core copy
    # rendered `"kumo.timestamp"`; only `kumo/data/cache/exact_stats.py` read
    # that prefix, and it strips an optional one either way.
    assert str(Stype.timestamp) == "timestamp"
    assert Dtype.floatlist.title_case() == "FloatList"


def test_pyarrow_fixed_size_and_large_lists_infer_dtype_and_stype():
    import pyarrow as pa
    from kumo_core.stype_inference import infer_stype_from_dtype
    from kumo_core.types.conversions import (
        pyarrow_to_dtype,
        unsupported_pyarrow_composite,
    )

    for arrow_type in (
        pa.list_(pa.float16()),
        pa.large_list(pa.float16()),
        pa.list_(pa.float16(), 4),
        pa.list_(pa.float32(), 4),
        pa.list_(pa.float64(), 4),
        pa.large_list(pa.float32()),
        pa.large_list(pa.float64()),
    ):
        dtype = pyarrow_to_dtype(arrow_type)
        assert dtype is Dtype.floatlist
        assert infer_stype_from_dtype(dtype) is Stype.sequence
        assert not unsupported_pyarrow_composite(arrow_type)

    assert pyarrow_to_dtype(pa.list_(pa.int64(), 3)) is Dtype.intlist
    assert pyarrow_to_dtype(pa.large_list(pa.int32())) is Dtype.intlist
    assert pyarrow_to_dtype(pa.list_(pa.string(), 2)) is Dtype.stringlist
    assert pyarrow_to_dtype(pa.large_list(pa.large_string())) is Dtype.stringlist
    assert not unsupported_pyarrow_composite(pa.list_(pa.int64(), 3))
    assert not unsupported_pyarrow_composite(pa.list_(pa.string(), 2))

    nested_struct = pa.struct([("a", pa.int64())])
    assert unsupported_pyarrow_composite(pa.list_(nested_struct, 2))
    assert unsupported_pyarrow_composite(pa.large_list(nested_struct))

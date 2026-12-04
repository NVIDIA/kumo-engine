# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from abc import ABC, abstractmethod
from collections.abc import Sequence
from numbers import Integral
from typing import Generic, TypeVar

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from kumoapi.encoder import (
    Index,
    MaxLogNumerical,
    MinLogNumerical,
    MultiCategorical,
    Numerical,
)
from kumoapi.task import TaskType
from kumoapi.typing import ColStatType
from torch import Tensor
from torch.nn import Module
from torch_frame.data import MultiNestedTensor

from kumo_core.encoders.scaling import get_offset_and_scale
from kumo_core.encoders.tensor_mapper import (
    CategoricalTensorMapper,
    MultiCategoricalTensorMapper,
    TensorMapper,
)

T = TypeVar("T", Tensor, MultiNestedTensor)


class TargetEncoder(Module, Generic[T], ABC):
    """Target encoder that instantiates the correct target encoder based on
    the encoder config and attaches the tensor mapper.
    """

    def __init__(self) -> None:
        super().__init__()
        self.tensor_mapper: TensorMapper

    @abstractmethod
    def encode_tensor(self, tensor: T) -> Tensor:
        pass

    @abstractmethod
    def decode_tensor(self, tensor: Tensor) -> T:
        pass

    def decode(self, tensor: Tensor) -> pd.Series:
        return self.tensor_mapper.backward(self.decode_tensor(tensor))

    @classmethod
    def from_encoder(
        cls,
        task_type: TaskType,
        encoder: Index
        | MultiCategorical
        | Numerical
        | MaxLogNumerical
        | MinLogNumerical,
        *,
        target_dtype: pa.DataType | None = None,
    ) -> "TargetEncoder":
        """Build a target encoder using the physical target dtype for its vocabulary.

        Args:
            task_type: Prediction task selecting the target transformation.
            encoder: Fitted encoder configuration, including cached statistics.
            target_dtype: Physical Arrow target type, when a labeled table is present.

        Returns:
            A target encoder with a dtype-compatible vocabulary and strict lookup.

        Raises:
            ValueError: If the encoder is unsupported or category values cannot be
                converted losslessly to the physical target type.
        """
        from kumo_core.encoders.target.categorical import CategoricalTargetEncoder
        from kumo_core.encoders.target.multicategorical import (
            MultiCategoricalTargetEncoder,
        )
        from kumo_core.encoders.target.numerical import NumericalTargetEncoder

        if isinstance(encoder, Index):
            category_counts = encoder._stats[ColStatType.CATEGORY_COUNTS]
            typed_counts = _typed_target_counts(category_counts, target_dtype)
            result = CategoricalTargetEncoder(
                task_type,
                CategoricalTensorMapper(category_counts=typed_counts, strict=True),
            )
            if task_type == TaskType.BINARY_CLASSIFICATION:
                # Checkpoint weights use the original vocabulary's binary orientation.
                original_labels = pd.Index(
                    [
                        label
                        for label, _ in sorted(
                            category_counts, key=lambda pair: pair[1], reverse=True
                        )
                    ]
                )
                result.reverse = not original_labels.is_monotonic_increasing
            return result

        elif isinstance(encoder, MultiCategorical):
            category_counts = encoder._stats[ColStatType.MULTI_CATEGORY_COUNTS]
            mapper = MultiCategoricalTensorMapper(
                category_counts=_typed_target_counts(category_counts, target_dtype),
                sep=encoder._stats[ColStatType.MULTI_CATEGORIES_SEPARATOR],
                strict=True,
            )
            if target_dtype is not None:
                mapper._is_string_dtype = not (
                    pa.types.is_list(target_dtype)
                    or pa.types.is_large_list(target_dtype)
                    or pa.types.is_fixed_size_list(target_dtype)
                )
            return MultiCategoricalTargetEncoder(mapper)

        elif isinstance(encoder, Numerical):
            return NumericalTargetEncoder(*get_offset_and_scale(encoder))

        elif isinstance(encoder, MaxLogNumerical):
            return NumericalTargetEncoder(
                *get_offset_and_scale(encoder),
                log_transform=True,
            )

        elif isinstance(encoder, MinLogNumerical):
            return NumericalTargetEncoder(
                *get_offset_and_scale(encoder),
                log_transform=True,
            )

        raise ValueError(
            f"Unsupported encoder provided to 'TargetEncoder'. Got '{encoder}'."
        )


def _typed_target_counts(
    category_counts: Sequence[Sequence[object]],
    target_dtype: pa.DataType | None,
) -> Sequence[Sequence[object]]:
    """Cast vocabulary labels once, retaining their counts and original ordering."""
    if target_dtype is None:
        return category_counts
    if pa.types.is_dictionary(target_dtype):
        target_dtype = target_dtype.value_type
    if (
        pa.types.is_list(target_dtype)
        or pa.types.is_large_list(target_dtype)
        or pa.types.is_fixed_size_list(target_dtype)
    ):
        target_dtype = target_dtype.value_type
    try:
        values = [pair[0] for pair in category_counts]
        native_integers = pa.types.is_integer(target_dtype) and all(
            isinstance(value, Integral) and not isinstance(value, bool)
            for value in values
        )
        labels = pa.array(values, type=target_dtype if native_integers else None)
        labels = pc.cast(labels, target_dtype, safe=True)
    except (
        pa.ArrowInvalid,
        pa.ArrowNotImplementedError,
        pa.ArrowTypeError,
        OverflowError,
    ) as error:
        raise ValueError(
            f"Target vocabulary cannot be converted to {target_dtype}: {error}"
        ) from error
    return [
        [label, pair[1]] for label, pair in zip(labels.to_pylist(), category_counts)
    ]

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serializable actor-side configuration for the existing Python tensor encoder."""

from dataclasses import dataclass
from typing import cast

from diskgraph.runtime_batch import RuntimeBatch
from pandas import Index
from torch_geometric.data import HeteroData

from kumo_core.diskgraph.runtime_adapter import (
    FeatureSchema,
    MapperBank,
    runtime_batch_to_hetero,
)
from kumo_core.embedding_models import _VocabularyModel
from kumo_core.encoders.target.base import TargetEncoder
from kumo_core.encoders.tensor_mapper import TextTensorMapper


@dataclass(frozen=True)
class RuntimeBatchEncoder:
    """Encode task graphs without serializing a DataModule or Ray connection.

    Args:
        train_table_name: Task namespace for seeds and targets.
        mapper_bank: Fitted Python column mappers, read-only during sampling.
        feature_schema: Task graph feature schema.
        task_type: Target layout selected by the task.
        seed_node_type: Graph namespace of seed nodes.
        pk_col_dict: Primary-key columns used by the adapter.
        time_col_dict: Timestamp columns used by the adapter.
        target_encoder: Fitted target transformation, when applicable.
        index_np_time_unit: Unit of native index timestamps.
        bidirectional_output: Include reverse edges in the encoded graph.
    """

    train_table_name: str
    mapper_bank: MapperBank
    feature_schema: FeatureSchema
    task_type: str | None
    seed_node_type: str | None
    pk_col_dict: dict[str, str]
    time_col_dict: dict[str, str]
    target_encoder: TargetEncoder | None
    index_np_time_unit: str
    bidirectional_output: bool

    def __call__(
        self, batch: RuntimeBatch, *, attach_pkeys: bool = False
    ) -> HeteroData:
        """Apply the same tensor conversion as local sampling.

        Args:
            batch: Typed native sample, including raw feature columns.
            attach_pkeys: Include identities needed by evaluation output writers.

        Returns:
            Model-ready CPU graph with the requested identity metadata.
        """
        return runtime_batch_to_hetero(
            batch,
            train_table_name=self.train_table_name,
            mapper_bank=self.mapper_bank,
            feature_schema=self.feature_schema,
            task_type=self.task_type,
            seed_node_type=self.seed_node_type,
            pk_col_dict=self.pk_col_dict,
            time_col_dict=self.time_col_dict,
            target_encoder=self.target_encoder,
            index_np_time_unit=self.index_np_time_unit,
            bidirectional_output=self.bidirectional_output,
            attach_pkeys=attach_pkeys,
        )[0]

    def __getstate__(self) -> dict[str, object]:
        """Include built-in token vocabularies for actors without local model files.

        Returns:
            Fitted encoder state and token vocabularies, excluding vector weights.
        """
        state: dict[str, object] = dict(vars(self))
        models: dict[int, _VocabularyModel] = {}
        for columns in self.mapper_bank.values():
            for mapper in columns.values():
                if isinstance(mapper, TextTensorMapper):
                    model = mapper.model
                    if isinstance(model, _VocabularyModel):
                        models[id(model)] = model
        state["_text_vocabularies"] = tuple(
            (model, model.vocabulary()) for model in models.values()
        )
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore actor-local token caches before the first batch is encoded.

        Args:
            state: Fitted encoder state emitted by ``__getstate__``.
        """
        vocabularies = cast(
            tuple[tuple[_VocabularyModel, Index], ...],
            state.pop("_text_vocabularies", ()),
        )
        self.__dict__.update(state)
        for model, vocabulary in vocabularies:
            model._vocabulary = vocabulary

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original-pass evidence from real CPU scoring of saved and reloaded models.

Each model is trained once for walk attribution (ReLU, sum aggregation, no
normalization), copied, and reloaded. Two rows are scored with one scorer and
``batch_size=1``. Mocked routing is covered by
``test_prediction_relevant_walks.py``.
"""

import json
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from kumoapi.model_plan import ModelPlan
from kumoapi.typing import Stype

import kumo.engine as kumo
from kumo.engine import EvidenceConfig, WalkAttributionConfig
from kumo.engine._scratch import get_scratch_dir

WALKS = WalkAttributionConfig(top_k=10000, max_walks=100000)


@pytest.fixture(scope='module')
def scratch(tmp_path_factory):
    root = tmp_path_factory.mktemp('relevant-walks')
    previous = get_scratch_dir()
    kumo.configure(scratch_dir=root / 'scratch')
    try:
        yield root
    finally:
        kumo.configure(scratch_dir=previous)


def _reloaded(root, name, entities, events, query, numerical, loss, epochs,
              bias_options=None):
    """Fit one walk-compatible CPU model, then reload it from a copied bundle."""
    data = root / name
    data.mkdir()
    entities.to_parquet(data / 'entities.parquet')
    events.to_parquet(data / 'events.parquet')
    pd.DataFrame({'ENTITY1': [0, 1]}).to_parquet(data / 'score.parquet')
    connector = kumo.FileConnector(root_dir=str(data))
    entity = kumo.Table.from_source_table(connector['entities.parquet'],
                                          primary_key='id').infer_metadata()
    for column in numerical:
        entity = entity.with_column(column, stype=Stype.numerical)
    event = kumo.Table.from_source_table(connector['events.parquet'],
                                         primary_key='id').infer_metadata()
    event = event.with_column('entity_id', stype=Stype.ID).with_column(
        'units', stype=Stype.numerical)
    graph = kumo.Graph(
        tables={'entities': entity, 'events': event}, edges=[
            kumo.Edge(src_table='events', fkey='entity_id',
                      dst_table='entities')
        ])
    snapshot = graph.snapshot()
    plan = ModelPlan()
    plan.training_job.num_experiments = 1
    plan.training_job.disable_explain = True
    plan.training_job.refit_trainval = False
    plan.training_job.refit_full = False
    plan.training_job.manual_seed = 72
    if loss is not None:
        plan.optimization.loss = [loss]
    plan.optimization.max_epochs = epochs
    plan.optimization.max_steps_per_epoch = 2
    plan.optimization.batch_size = [16]
    plan.neighbor_sampling.num_neighbors = [[8]]
    plan.model_architecture.channels = [16]
    plan.model_architecture.activation = ['relu']
    plan.model_architecture.normalization = [None]
    plan.model_architecture.aggregation = [['sum']]
    table = kumo.PredictiveQuery(
        graph=graph, query=query).generate_training_table(snapshot)
    trainer = kumo.Trainer(plan, accelerator='cpu', bias_options=bias_options)
    fitted = trainer.fit(table, snapshot=snapshot)
    saved = root / f'{name}-model'
    shutil.copytree(fitted.bundle_dir, saved)
    trainer = kumo.Trainer.load(saved, accelerator='cpu')

    def predict(**kwargs):
        return trainer.predict(snapshot=snapshot,
                               entities=connector['score.parquet'], **kwargs)

    return SimpleNamespace(trainer=trainer, predict=predict)


def _regression(scratch, name, bias_options=None, loss='mse'):
    """The two-row regression fixture of the original native gate."""
    rng = np.random.default_rng(72)
    values = rng.uniform(1, 20, 64)
    entities = pd.DataFrame({'id': np.arange(64), 'quantity': values,
                             'target': 3 * values})
    events = pd.DataFrame({'id': np.arange(256),
                           'entity_id': np.tile(np.arange(64), 4),
                           'units': rng.uniform(1, 20, 256)})
    return _reloaded(scratch, name, entities, events,
                     'PREDICT entities.target FOR EACH entities.id',
                     ('quantity', 'target'), loss, epochs=1,
                     bias_options=bias_options)


@pytest.fixture(scope='module')
def regression(scratch):
    return _regression(scratch, 'regression')


@pytest.fixture(scope='module')
def binary(scratch):
    rng = np.random.default_rng(11)
    age = rng.uniform(18, 70, 128)
    entities = pd.DataFrame({'id': np.arange(128), 'age': age,
                             'churn': (age > 35) ^ (rng.random(128) < 0.05)})
    events = pd.DataFrame({'id': np.arange(512),
                           'entity_id': np.tile(np.arange(128), 4),
                           'units': rng.uniform(1, 20, 512)})
    return _reloaded(scratch, 'binary', entities, events,
                     'PREDICT entities.churn FOR EACH entities.id', ('age', ),
                     'binary_cross_entropy', epochs=2)


def _record(result):
    root = Path(result.explanations.run_root)
    return json.loads((root / 'xai' / 'manifest.json').read_text())


def test_relevant_walks_match_ordinary_prediction_and_replay(
        regression, tmp_path):
    ordinary = regression.predict(batch_size=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        explained = regression.predict(
            batch_size=1, relevant_walks=EvidenceConfig(walk_attribution=WALKS))

    # The replay restores a published checkpoint, as scoring does, without
    # warning about training callback state.
    assert not [
        warning for warning in caught
        if 'ckpt_path' in str(warning.message)
        or 'dirpath has changed' in str(warning.message)
    ]
    pd.testing.assert_frame_equal(ordinary.frame,
                                  explained.frame[ordinary.frame.columns],
                                  check_exact=False, rtol=1e-6, atol=1e-6)
    bundle = explained.evidence.export(tmp_path / 'evidence')
    originals = list(bundle.iter_numerical_evidence())
    assert len(originals) == 2
    output = pa.concat_tables([pq.read_table(path) for path in explained.files])
    assert output.schema.field('PREDICTION_ID').type == pa.string()
    assert output.schema.field('TASK_ROW_ID').type == pa.int64()
    assert output.schema.field('CUTOFF_NS').type == pa.int64()
    by_id = {row['prediction_id']: row for row in originals}
    for row in output.to_pylist():
        original = by_id[row['PREDICTION_ID']]
        assert row['ENTITY'] == original['entity']
        assert row['TASK_ROW_ID'] == original['task_row_id'][0]
        assert row['CUTOFF_NS'] is None and original['time_ns'] is None
    offline = bundle.attribute_walks(model=regression.trainer, config=WALKS,
                                     output=tmp_path / 'offline')
    for original, replay in zip(originals, offline.iter_rows(), strict=True):
        live = original['walk_attribution']
        assert live['schema'] == 'walk_attribution/v1'
        assert live['status'] in ('available', 'zero_signal'), live
        assert replay['status'] == live['status']
        assert replay['prediction_id'] == original['prediction_id']
        assert live['origin'] == 'original_forward_attribution'
        assert replay['origin'] == 'retained_graph_recomputation'
        assert replay['walks'] == live['walks']
        assert abs(live['accounting_error']) < 1e-5
        # The same capture records gradients without a separate request.
        assert original['status'] in ('available', 'zero_signal')
        graph = bundle.scoring_graph(original['prediction_id'])
        assert graph['origin'] == 'original_forward'
    # The existing explanations ran once afterwards, resampling separately.
    record = _record(explained)
    assert (record['enabled'], record['state'],
            record['original_capture']) == (True, 'complete', 'requested')
    assert explained.explanations.availability['samples'].available
    replayed = bundle.root / 'xai' / 'subgraph_collector' / 'pred'
    assert list(replayed.glob('subgraph_json/*.json'))


@pytest.mark.parametrize('method', [
    'hetero_lrp_gamma_reference_v1', 'hetero_gnn_lrp_weight_gamma_v1',
    'hetero_gnn_gi_degree_t_v1',
])
@pytest.mark.parametrize('policy', ['raise', 'record'])
def test_scalar_walk_selector_preserves_other_evidence(regression, method,
                                                       policy, tmp_path):
    config = EvidenceConfig(
        walk_attribution=WalkAttributionConfig(method=method, output_index=1),
        on_unsupported=policy)
    if policy == 'raise':
        with pytest.raises(ValueError, match='Output selector outside head shape'):
            regression.predict(batch_size=1, relevant_walks=config)
        return
    result = regression.predict(batch_size=1, relevant_walks=config)
    bundle = result.evidence.export(tmp_path / 'evidence')
    rows = list(bundle.iter_numerical_evidence())
    assert len(rows) == 2
    for row in rows:
        assert row['status'] in ('available', 'zero_signal')
        assert row['graph_status'] == 'available'
        assert row['walk_attribution']['status'] == 'unsupported'
        assert 'Output selector outside head shape' in row['walk_attribution']['reason']


def test_gradients_without_retained_graphs(regression, tmp_path):
    result = regression.predict(batch_size=1,
                                relevant_walks=EvidenceConfig(
                                    scoring_graph=False))

    local = Path(result.explanations.run_root) / 'xai' / 'local'
    assert not (local / 'samples').exists()
    bundle = result.evidence.export(tmp_path / 'evidence')
    assert not (bundle.root / 'xai' / 'local' / 'samples').exists()
    rows = list(bundle.iter_numerical_evidence())
    assert len(rows) == 2
    for row in rows:
        assert row['status'] in ('available', 'zero_signal')
        assert row['cells'] and row['sample_sha256'] is None
        availability = bundle.availability(row['prediction_id'])
        assert availability['scoring_graph'] == 'disabled'
    assert _record(result)['enabled'] is True
    assert result.explanations.availability['samples'].available


def test_standalone_gradients(regression):
    result = regression.predict(local_sensitivity=True)

    xai = result.explanations
    rows = xai.local_sensitivities()
    assert len(rows) == 2
    assert all(row['status'] in ('available', 'zero_signal') for row in rows)
    assert all(row['graph_status'] == 'disabled' for row in rows)
    assert not (Path(xai.run_root) / 'xai' / 'local' / 'samples').exists()
    assert {state.reason for state in xai.availability.values()} == {
        'disabled'}
    assert xai.local_sensitivity_manifest()['complete'] is True


def test_binary_walks_without_gradient_support(binary, tmp_path):
    with pytest.raises(ValueError, match='gradients require scalar MSE'):
        binary.predict(batch_size=1,
                       relevant_walks=EvidenceConfig(walk_attribution=WALKS))

    ordinary = binary.predict(batch_size=1)
    result = binary.predict(
        batch_size=1, relevant_walks=EvidenceConfig(walk_attribution=WALKS,
                                                    on_unsupported='record'))
    pd.testing.assert_frame_equal(ordinary.frame,
                                  result.frame[ordinary.frame.columns],
                                  check_exact=False, rtol=1e-6, atol=1e-6)
    bundle = result.evidence.export(tmp_path / 'evidence')
    rows = list(bundle.iter_numerical_evidence())
    assert len(rows) == 2
    for row in rows:
        assert row['status'] == 'unsupported'
        assert row['reason'] == (
            'Numerical gradients require scalar MSE regression')
        assert row['walk_attribution']['schema'] == 'walk_attribution/v2'
        assert row['walk_attribution']['status'] == 'available'
    assert bundle.manifest['evidence_complete'] is False
    offline = bundle.attribute_walks(model=binary.trainer, config=WALKS,
                                     output=tmp_path / 'offline')
    assert [row['status'] for row in offline.iter_rows()] == ['available'] * 2


def test_omitted_regression_loss_records_unsupported(scratch, tmp_path):
    model = _regression(scratch, 'default-loss', loss=None)
    ordinary = model.predict(batch_size=1)
    with pytest.raises(ValueError, match='unsupported|MSE'):
        model.predict(batch_size=1, relevant_walks=EvidenceConfig(
            walk_attribution=WALKS))
    result = model.predict(batch_size=1, relevant_walks=EvidenceConfig(
        walk_attribution=WALKS, on_unsupported='record'))
    pd.testing.assert_frame_equal(ordinary.frame, result.frame)
    bundle = result.evidence.export(tmp_path / 'evidence')
    assert not list(bundle.iter_numerical_evidence())
    assert bundle.manifest['evidence_complete'] is False
    manifest = result.explanations.local_sensitivity_manifest()
    assert manifest['status'] == 'unsupported'
    assert manifest['reason'] == 'requires_mse_regression_or_bce_binary_classification'


def test_degree_t_replay(scratch, tmp_path):
    bias = kumo.BiasOptions(gnn=False, head=False)
    model = _regression(scratch, 'degree-t', bias)
    method = WalkAttributionConfig(method='hetero_gnn_gi_degree_t_v1')
    ordinary = model.predict(batch_size=1)
    explained = model.predict(batch_size=1, relevant_walks=EvidenceConfig(
        walk_attribution=method))
    pd.testing.assert_frame_equal(ordinary.frame,
                                  explained.frame[ordinary.frame.columns],
                                  check_exact=False, rtol=1e-6, atol=1e-6)
    bundle = explained.evidence.export(tmp_path / 'evidence')
    live = {row['prediction_id']: row['walk_attribution']
            for row in bundle.iter_numerical_evidence()}
    replay = bundle.attribute_walks(model=model.trainer, config=method,
                                    output=tmp_path / 'offline')
    offline = {row['prediction_id']: row for row in replay.iter_rows()}
    assert len(live) == 2
    assert offline.keys() == live.keys()
    for key, row in live.items():
        assert row['status'] in ('available', 'zero_signal')
        assert offline[key]['status'] == row['status']
        assert offline[key]['walks'] == row['walks']


def test_evidence_and_visualization_share_result(regression, tmp_path,
                                                 monkeypatch):
    limits = kumo.PredictionExplanationOptions(cohort_rows=1, sample_rows=1)
    result = regression.predict(batch_size=1, relevant_walks=EvidenceConfig(),
                                explanations=limits)

    def unexpected_predict(*args, **kwargs):
        pytest.fail('Displaying evidence invoked prediction')

    monkeypatch.setattr(kumo.Trainer, 'predict', unexpected_predict)
    bundle = result.evidence.export(tmp_path / 'evidence')
    layers = bundle.manifest['native_provenance']['sampling_plan']['layers']
    assert layers[0]['default_fanout']['fanout'] == 8
    rows = list(bundle.iter_numerical_evidence())
    assert len({row['prediction_id'] for row in rows}) == 2
    for row in rows:
        graph = bundle.scoring_graph(row['prediction_id'])
        assert graph['origin'] == 'original_forward'
    assert result.explanations.coverage.cohort_rows_processed == 1
    assert result.explanations.coverage.sampled_graphs == 1
    view = result.visualize().data
    assert view['kind'] == 'prediction'
    assert dict(view['header']['identity'])['Batch'] == result.selection.job_id
    assert any(len(card.get('samples', [])) == 1
               for card in view['tabs'][0]['cards'])


@pytest.mark.parametrize('source_type', ['BIGQUERY', 'SNOWFLAKE', 'DATABRICKS'])
@pytest.mark.parametrize('append', [False, True])
def test_capture_preserves_warehouse_output_contract(
        regression, tmp_path, source_type, append):
    """Warehouse exports match ordinary schemas while retained IDs stay local."""
    from kumoapi.jobs import WriteMode
    from test_prediction_table_output import TableSink

    ordinary = regression.predict(batch_size=1)
    expected = list(ordinary.frame.columns)
    if append:
        expected += ['PREDICTION_ID', 'BUNDLE_ID']

    staged_paths = []

    class SchemaSink(TableSink):
        fail = False

        def write_files(self, connector, destination, files, write_mode, **kwargs):
            staged_paths.extend(Path(path) for path in files)
            if self.fail:
                raise RuntimeError('warehouse unavailable')
            if source_type == 'BIGQUERY':
                from kumo_bigquery.write import plan
                extra = kwargs.get('extra_columns')
                base = plan([Path(path) for path in ordinary.files], extra,
                            replace=True, ref=destination)
                plan([Path(path) for path in files], extra,
                     SimpleNamespace(schema=base.schema), replace=not append,
                     ref=destination)
            result = super().write_files(connector, destination, files,
                                         write_mode, **kwargs)
            assert list(self.tables[destination].columns) == expected
            return result

    sink = SchemaSink()
    output = kumo.PredictionOutputConfig(
        connector=SimpleNamespace(source_type=source_type, sink_backend=sink),
        path='PREDS', write_mode=WriteMode.APPEND if append else WriteMode.OVERWRITE)
    result = regression.predict(batch_size=1, relevant_walks=EvidenceConfig(
        walk_attribution=WALKS), output_config=output)
    retained = result.frame.copy()
    assert retained['PREDICTION_ID'].nunique() == 2
    if append:
        assert set(sink.tables['PREDS']['PREDICTION_ID']) == {result.id}
    pd.testing.assert_frame_equal(sink.tables['PREDS'][ordinary.frame.columns],
                                  ordinary.frame, check_exact=False, rtol=1e-6,
                                  atol=1e-6)
    result.export(output)
    assert all(not path.exists() for path in staged_paths)
    sink.fail = True
    with pytest.raises(RuntimeError, match='warehouse unavailable'):
        result.export(output)
    assert all(not path.exists() for path in staged_paths)
    pd.testing.assert_frame_equal(result.frame, retained)
    assert result.evidence.export(tmp_path / 'evidence').validate()['valid']
    source = Path(result.files[0])
    saved = tmp_path / 'saved.parquet'
    source.rename(saved)
    source.symlink_to(saved)
    sink.fail = False
    try:
        with pytest.raises(ValueError, match='symlink'):
            result.export(output)
    finally:
        source.unlink()
        saved.rename(source)
    files = kumo.PredictionOutputConfig(
        connector=kumo.FileConnector(root_dir=str(tmp_path)), path='files/')
    result.export(files)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / 'files'), retained)


def test_embeddings_only_capture_policy_preserves_requested_output(
        regression, tmp_path, monkeypatch):
    """Record unsupported capture while preserving embeddings; raise pre-score."""
    connector = kumo.FileConnector(root_dir=str(tmp_path))

    def output(name):
        return kumo.PredictionOutputConfig(
            connector=connector, output_paths={'embeddings': name + '/'})

    ordinary = regression.predict(batch_size=1, output_config=output('ordinary'))
    recorded = regression.predict(
        batch_size=1, output_config=output('record'), relevant_walks=EvidenceConfig(
            walk_attribution=WALKS, on_unsupported='record'))
    pd.testing.assert_frame_equal(recorded.frame, ordinary.frame)
    assert _record(recorded)['original_capture'] == 'unsupported'
    assert recorded.evidence.provenance[
        'original_evidence_unavailable_reason'] == 'unsupported_output'

    def forbid_score(**kwargs):
        pytest.fail('raise policy reached scoring')

    monkeypatch.setattr('kumo_core.prediction.score_prediction', forbid_score)
    with pytest.raises(ValueError, match='prediction output'):
        regression.predict(batch_size=1, output_config=output('raise'),
                           relevant_walks=EvidenceConfig(walk_attribution=WALKS))
    assert not (tmp_path / 'raise').exists()


def test_retained_multicategorical_round_trip(tmp_path):
    from decimal import Decimal

    import torch
    from kumo_core.explain.local_sensitivity import LocalSensitivity
    from kumo_core.explain.scoring_graph import reconstruct_batch
    from torch_frame import TensorFrame
    from torch_frame.data import MultiEmbeddingTensor, MultiNestedTensor
    from torch_geometric.data import HeteroData

    feature = MultiNestedTensor(
        num_rows=2, num_cols=2, values=torch.tensor([4, 7, 2]),
        offset=torch.tensor([0, 0, 2, 3, 3]))
    batch = HeteroData()
    batch.input_type = 'customer'
    customer = batch['customer']
    customer.num_nodes = 2
    customer.pkey = [Decimal('101.20'), Decimal('102.00')]
    embedding = MultiEmbeddingTensor.from_tensor_list([torch.ones(2, 3), torch.zeros(2, 1)])
    customer.tf = TensorFrame({'multicategorical': feature, 'embedding': embedding},
                              {'multicategorical': ['tags', 'categories'],
                               'embedding': ['sequence', 'single']},
                              num_rows=2)
    capture = LocalSensitivity(str(tmp_path), {})
    sample = capture._sample(batch, SimpleNamespace(train_table_name='task'))
    decoded = reconstruct_batch(json.loads(json.dumps(sample)))['customer']
    assert decoded.pkey == [{'__decimal__': '101.20'}, {'__decimal__': '102.00'}]
    vectors = decoded.tf.feat_dict['embedding']
    assert torch.equal(vectors.values, embedding.values)
    assert torch.equal(vectors.offset, embedding.offset)
    replay = decoded.tf.feat_dict['multicategorical']
    assert (replay.num_rows, replay.num_cols) == (2, 2)
    assert torch.equal(replay.values, feature.values)
    assert torch.equal(replay.offset, feature.offset)

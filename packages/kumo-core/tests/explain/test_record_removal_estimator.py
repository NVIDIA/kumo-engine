# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finite estimator parity, explicit failures, and independent native removals."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from kumo_core.explain import record_removal_estimator as estimator
from kumo_core.explain import removal_estimator_capture as capture

_spec = importlib.util.spec_from_file_location(
    'removal_fixtures', Path(__file__).with_name('test_removal_estimator_capture.py')
)
fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixtures)


def case(seed=71, *, aggr=('sum', 'mean', 'max'), post='ln_gelu'):
    profile = fixtures.profile(8, aggr, post, torch.float32)
    module = fixtures.make_module(8, aggr, post, torch.float32, seed)
    cut, owners, protected = fixtures.random_sample(8, torch.float32, seed)
    trace, original = capture.capture_original(module, cut, profile=profile)
    return module, cut, owners, protected, trace, original


@pytest.mark.parametrize('seed', [1, 71, 81])
@pytest.mark.parametrize('aggr', [('sum', 'mean', 'max'), ('sum', 'mean', 'min', 'max', 'var', 'std')])
def test_native_removal_accuracy_and_diagnostics_parity(seed, aggr):
    module, cut, owners, protected, trace, original = case(seed, aggr=aggr)
    ordinary = estimator.estimate(trace, owners, protected)
    detailed = estimator.estimate(trace, owners, protected, diagnostics=True)
    assert ordinary.diagnostics == {}
    assert detailed.diagnostics
    np.testing.assert_array_equal(ordinary.scores['raw_change'], detailed.scores['raw_change'])
    assert ordinary.owners == list(owners)
    exact = [fixtures.native_raw(module, fixtures.induced(cut, set(owners[o]))) - original for o in owners]
    # This is an approximation check on controlled fixtures, not a universal tolerance.
    np.testing.assert_allclose(ordinary.scores['raw_change'], exact, atol=0.02, rtol=0.02)


def test_affine_native_exact():
    module, cut, owners, protected, trace, original = case(post='identity', aggr=('sum', 'mean'))
    actual = estimator.estimate(trace, owners, protected)
    exact = [fixtures.native_raw(module, fixtures.induced(cut, set(owners[o]))) - original for o in owners]
    np.testing.assert_allclose(actual.scores['raw_change'], exact, atol=1e-6, rtol=1e-5)


def test_no_native_forward_or_exact_fallback(monkeypatch):
    _, _, owners, protected, trace, _ = case()
    def forbidden(*args, **kwargs):
        raise AssertionError('estimation must not execute a native model')
    monkeypatch.setattr(torch.nn.Module, '__call__', forbidden)
    assert estimator.estimate(trace, owners, protected).summary['all_finite']


def test_subset_is_independent_and_empty_is_valid():
    _, _, owners, protected, trace, _ = case()
    full = estimator.estimate(trace, owners, protected)
    keys = list(owners)[:2]
    subset = estimator.estimate(trace, {k: owners[k] for k in keys}, protected, complete=False)
    np.testing.assert_allclose(subset.scores['raw_change'], full.scores['raw_change'][:len(keys)], atol=1e-12, rtol=1e-12)
    empty = estimator.estimate(trace, {}, protected, complete=False)
    assert empty.owners == [] and empty.scores['raw_change'].size == 0
    full_diag = estimator.estimate(trace, owners, protected, diagnostics=True)
    subset_diag = estimator.estimate(trace, {k: owners[k] for k in keys}, protected, complete=False, diagnostics=True)
    assert 'tie_channels_distinct_records' not in subset_diag.diagnostics
    for key, values in full_diag.diagnostics.items():
        if np.issubdtype(values.dtype, np.integer):
            np.testing.assert_array_equal(subset_diag.diagnostics[key], values[:len(keys)])
        else:
            np.testing.assert_allclose(subset_diag.diagnostics[key], values[:len(keys)], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('malformation', ['missing', 'protected', 'outside', 'duplicate', 'empty', 'fractional', 'string', 'boolean', 'protected_fractional', 'torch_boolean', 'protected_outside'])
def test_bad_ownership_is_explicit(malformation):
    _, _, owners, protected, trace, _ = case()
    broken = dict(owners)
    if malformation == 'missing':
        broken.pop(next(iter(broken)))
    elif malformation == 'protected':
        broken['protected'] = protected
    elif malformation == 'outside':
        broken['bad'] = [('a', 100000)]
    elif malformation == 'duplicate':
        broken['duplicate'] = broken[next(iter(broken))]
    elif malformation in ('fractional', 'string', 'boolean', 'torch_boolean'):
        key = next(iter(broken))
        table, row = broken[key][0]
        broken[key] = [(table, {'fractional': row + 0.75, 'string': str(row), 'boolean': True, 'torch_boolean': torch.tensor(True)}[malformation])]
    elif malformation == 'protected_outside':
        protected = [('a', 99999)]
    elif malformation == 'protected_fractional':
        protected = [('a', 0.75)]
    else:
        broken['empty'] = []
    with pytest.raises(ValueError):
        estimator.estimate(trace, broken, protected)


def test_nonfinite_estimate_is_explicit(monkeypatch):
    _, _, owners, protected, trace, _ = case()
    monkeypatch.setattr(estimator, '_head_gauss2', lambda ht, post, d: torch.full((len(d),), float('nan'), dtype=torch.float64))
    with pytest.raises(FloatingPointError, match='nonfinite'):
        estimator.estimate(trace, owners, protected)


def test_invalid_input_and_architecture_still_refused():
    module, cut, _, _, _, _ = case()
    profile = fixtures.profile(8, ('sum', 'mean', 'max'), 'ln_gelu', torch.float32)
    module.model.train()
    with pytest.raises(capture.UnsupportedArchitecture):
        capture.capture_original(module, cut, profile=profile)
    module.model.eval()
    broken = {**cut, 'x_dict': {k: v.clone() for k, v in cut['x_dict'].items()}}
    broken['x_dict']['a'][0, 0] = float('nan')
    with pytest.raises(capture.UnsupportedArchitecture):
        capture.capture_original(module, broken, profile=profile)


def test_std_elision_retains_native_floor_and_finite_arithmetic():
    values = torch.tensor([[100.0], [100.01]], dtype=torch.float32)
    index = torch.tensor([0, 0])
    alive = torch.tensor([True, False])
    result = capture._spread('std', values.double(), values, index, 1, alive, alive,
                             torch.ones(1, 1), torch.zeros(2, 1), torch.zeros(2, 1))
    assert all(torch.isfinite(x).all() for x in result[:3])
    assert result[1].item() == result[2].item() == 0


def test_inferred_profile_with_linear_head():
    module, cut, owners, protected, _, _ = case()
    module.head = fixtures.NodePredHead(
        in_channels=8, out_channels=1, num_layers=1,
        act='gelu', norm='layer_norm', param_keys=[],
    ).eval()
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        trace, original = capture.capture_original(module, cut)
        actual = estimator.estimate(trace, owners, protected)
        exact = [fixtures.native_raw(module, fixtures.induced(cut, set(owners[o]))) - original for o in owners]
        np.testing.assert_allclose(actual.scores['raw_change'], exact, atol=0.02, rtol=0.02)
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize('batch_size', [0, -1])
def test_invalid_batch_size(batch_size):
    _, _, owners, protected, trace, _ = case()
    with pytest.raises(ValueError, match='batch_size'):
        estimator.estimate(trace, owners, protected, batch_size=batch_size)


@pytest.mark.parametrize('post', ['ln_elu', 'relu', 'leaky_relu', 'bn_gelu'])
def test_supported_post_blocks_have_identical_diagnostic_modes(post):
    _, _, owners, protected, trace, _ = case(post=post)
    default = estimator.estimate(trace, owners, protected)
    detailed = estimator.estimate(trace, owners, protected, diagnostics=True)
    np.testing.assert_array_equal(default.scores['raw_change'], detailed.scores['raw_change'])
    assert np.isfinite(default.scores['raw_change']).all()


@pytest.mark.parametrize('kind', ['max', 'min'])
@pytest.mark.parametrize('value', [0.0, -1.0, 1.0])
def test_empty_extrema_diagnostics_match_native_endpoints(kind, value):
    from torch_geometric.utils import scatter

    values = torch.tensor([[value]], dtype=torch.float64)
    index = torch.zeros(1, dtype=torch.long)
    original = scatter(values, index, dim=0, dim_size=1, reduce=kind)
    removed = scatter(values[:0], index[:0], dim=0, dim_size=1, reduce=kind)
    mirrored = values if kind == 'max' else -values
    keys = (*capture.DIAG_INT, *capture.reducer_diag_keys((kind,)))
    diagnostics = {key: torch.zeros(1, dtype=torch.long) for key in keys}
    capture._max_diag(
        diagnostics, index, index, 1, mirrored, mirrored,
        torch.full_like(mirrored, -torch.inf),
        torch.zeros_like(mirrored, dtype=torch.bool),
        torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool), kind,
    )
    assert diagnostics[f'{kind}_value_changes'].item() == int((original != removed).sum())
    assert diagnostics[f'{kind}_tied_winner_removed_same_value'].item() == 0

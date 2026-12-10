# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from kumo_hf import location


@pytest.mark.parametrize('root, canonical', [
    ('hf://datasets/org/shop/', 'hf://datasets/org/shop'),
    ('hf://org/model/bundles', 'hf://models/org/model/bundles'),
    ('hf://datasets/org/shop@refs/convert/parquet/default',
     'hf://datasets/org/shop@refs/convert/parquet/default'),
    ('hf://buckets/org/lake/events', 'hf://buckets/org/lake/events'),
])
def test_roots_take_the_hub_canonical_form(root, canonical):
    assert location.normalize_root(root) == canonical


@pytest.mark.parametrize('root', [
    's3://bucket/key', 'https://huggingface.co/datasets/org/shop',
    'hf://datasets/org', 'hf://buckets/org/lake@v1', 'hf://spaces/org/app',
    'hf://datasets/org/shop/../other'
])
def test_invalid_roots_fail_without_the_network(root):
    with pytest.raises(ValueError):
        location.normalize_root(root)


@pytest.mark.parametrize('name', ['', '/users', 'a//b', '../x', 'hf://x/y'])
def test_table_names_stay_below_the_root(name):
    with pytest.raises(ValueError):
        location.child(location.parse('hf://datasets/org/shop'), name)

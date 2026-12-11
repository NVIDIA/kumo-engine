# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from kumo_hf import location


@pytest.mark.parametrize('uri, canonical', [
    ('hf://datasets/org/shop/', 'hf://datasets/org/shop'),
    ('hf://org/model/bundles', 'hf://models/org/model/bundles'),
    ('hf://datasets/org/shop@refs/convert/parquet/default',
     'hf://datasets/org/shop@refs/convert/parquet/default'),
    ('hf://buckets/org/lake/events', 'hf://buckets/org/lake/events'),
])
def test_uris_take_the_hub_canonical_form(uri, canonical):
    assert location.parse(uri).to_uri() == canonical


@pytest.mark.parametrize('uri', [
    's3://bucket/key', 'hf://datasets/org', 'hf://spaces/org/app',
    'hf://datasets/org/shop/../other'
])
def test_other_uris_are_refused(uri):
    with pytest.raises(ValueError):
        location.parse(uri)


@pytest.mark.parametrize('name', ['', '/users', '../x', 'hf://x/y'])
def test_table_names_stay_below_the_root(name):
    with pytest.raises(ValueError):
        location.child(location.parse('hf://datasets/org/shop'), name)

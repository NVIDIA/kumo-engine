# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn

from tfm.attention.sdpa import SdpaAttention
from tfm.compositions.profile_history import ProfileHistory
from tfm.contracts.kvt import KeyValueTimeBatch
from tfm.diagnose.attnlrp import MaskedLogit, UsrCoordinate, _Rules, explain
from tfm.features.tokenizers.key_value_time import MASK
from tfm.layers.profile_history import ProfileHistoryModel
from tfm.position.time_rope import TimeRoPEModule


def test_linear_and_sum_separate_bias_and_near_zero_stabilizer() -> None:
    rules = _Rules(True, 0.1)
    x = torch.tensor([[2.0, 3.0]], requires_grad=True)
    y = rules.linear(x, torch.tensor([[2.0, -1.0]]), torch.tensor([0.5]))
    (r,) = torch.autograd.grad(y, x, torch.ones_like(y))
    torch.testing.assert_close(r, torch.tensor([[4.0, -3.0]]) / 1.6)
    assert float(rules.losses["bias"][0]) == pytest.approx(0.5 / 1.6)
    assert float(rules.losses["stabilizer"][0]) == pytest.approx(0.1 / 1.6)
    a = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(-1.0, requires_grad=True)
    ra, rb = torch.autograd.grad(rules.add(a, b), (a, b))
    assert (float(ra), float(rb)) == (10, -10)
    assert float(rules.losses["stabilizer"][-1]) == 1.0


def test_bilinear_splits_relevance_between_factors() -> None:
    rules = _Rules(True, 0.5)
    a = torch.tensor([[2.0, 3.0]], requires_grad=True)
    b = torch.tensor([[4.0], [-2.0]], requires_grad=True)
    # Dot product = 2, scaled output = 1, normalized R = 1 / 1.5.
    ra, rb = torch.autograd.grad(rules.matmul(a, b, 0.5), (a, b))
    expected = torch.tensor([[2.0, -1.5]]) / 1.5
    torch.testing.assert_close(ra, expected)
    torch.testing.assert_close(rb, expected.T)


@pytest.mark.parametrize("scores", [[1.0, 2.0], [-1000.0, 1000.0]])
def test_softmax_taylor_rule_and_saturation(scores: list[float]) -> None:
    rules = _Rules(True)
    x = torch.tensor([*scores, 10000.0], requires_grad=True)
    y = rules.softmax(x, torch.tensor([True, True, False]))
    relevance = torch.tensor([0.0, 1.0, 0.0])
    (found,) = torch.autograd.grad(y, x, relevance)
    probability_first = 0.0 if scores[0] == -1000 else 1.0 / (1.0 + torch.e)
    expected = torch.tensor([-scores[0] * probability_first, scores[1] * probability_first, 0.0])
    torch.testing.assert_close(found, expected)
    assert float(rules.losses["softmax_bias"][0]) == pytest.approx(1 - float(expected.sum()))
    assert y[2] == 0


def test_norm_centering_and_pointwise_identity() -> None:
    rules = _Rules(True, 0.25)
    norm = nn.LayerNorm(2, eps=0)
    x = torch.tensor([1.0, 3.0], requires_grad=True)
    norm.bias.data[:] = torch.tensor([0.5, -0.5])
    y = rules.norm(x, norm)
    (r,) = torch.autograd.grad(y[1], x)
    # sigma = 1. beta shifts second output to 0.5. Its linear map is [-1/2, 1/2].
    torch.testing.assert_close(r, torch.tensor([-0.5, 1.5]) / 0.75)
    (gelu_r,) = torch.autograd.grad(rules.gelu(x), x, torch.tensor([2.0, -3.0]))
    torch.testing.assert_close(gelu_r, torch.tensor([2.0, -3.0]))


def test_fixed_time_rotation_distributes_across_the_rotated_pair() -> None:
    rules = _Rules(True, 0.25)
    x = torch.tensor([[[[1.0, 2.0]]]], requires_grad=True)
    angle = torch.tensor([[torch.pi / 4]])
    y = rules.rotate(x, TimeRoPEModule(2), angle)
    (r,) = torch.autograd.grad(y[..., 1], x)
    c = 2**-0.5
    expected = x.detach() * c / (3 * c + 0.25)
    torch.testing.assert_close(r, expected)


def _batch() -> KeyValueTimeBatch:
    key = torch.tensor([[[7, 7, 8], [8, 7, 0], [0, 0, 0]], [[8, 7, 0], [8, 7, 8], [7, 8, 7]]])
    value = torch.tensor(
        [[[MASK, MASK, 10], [13, 12, 0], [0, 0, 0]], [[9, 10, 0], [9, 10, 11], [12, 9, 11]]]
    )
    profile = torch.tensor([[7, 0], [7, 8]])
    return KeyValueTimeBatch(
        key_ids=key,
        value_ids=value,
        positions=torch.zeros_like(key),
        event_mask=key.ne(0).any(-1).long(),
        token_mask=key.ne(0).long(),
        time_log=torch.tensor([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0]]),
        events={name: torch.ones(2, 3, dtype=torch.long) for name in ("hour", "dow", "dom")},
        prof_key_ids=profile,
        prof_value_ids=profile,
        prof_positions=torch.zeros_like(profile),
        prof_mask=profile.ne(0).long(),
        prof_time_log=profile.float(),
    )


def _reverse(b: KeyValueTimeBatch) -> KeyValueTimeBatch:
    return replace(
        b,
        **{k: v.flip(0) for k, v in vars(b).items() if isinstance(v, Tensor)},
        events={k: v.flip(0) for k, v in b.events.items()},
    )


@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("target", [MaskedLogit(0, 0, 11), UsrCoordinate(3)])
def test_three_stacks_isolate_occurrences_and_preserve_forward(
    varlen: bool, target: MaskedLogit | UsrCoordinate
) -> None:
    torch.manual_seed(19)
    model = ProfileHistoryModel(
        ProfileHistory(hidden_size=8, num_heads=2, vocab_size=16, varlen=varlen),
        attention=SdpaAttention(),
    ).eval()
    b = _batch()
    result = explain(model, b, target)
    assert abs(result.accounting["unexplained"]) < 2e-4
    assert result.relevance["profile_value"][0, 0] != 0
    assert result.relevance["event_value"][0, 1, 0] != 0
    assert result.relevance["evt"][0, :2].count_nonzero() == 2
    assert result.relevance["usr"].shape == (2,)
    assert all(values[1].count_nonzero() == 0 for values in result.relevance.values())
    assert result.relevance["event_position"][b.token_mask == 0].count_nonzero() == 0
    assert result.relevance["calendar"][b.event_mask == 0].count_nonzero() == 0
    assert result.relevance["evt"][b.event_mask == 0].count_nonzero() == 0
    assert result.relevance["profile_position"][b.prof_mask == 0].count_nonzero() == 0
    altered = _reverse(b)
    altered.value_ids[0].fill_(9)
    other = explain(model, altered, target, row=1)
    for name, values in result.relevance.items():
        torch.testing.assert_close(values, other.relevance[name].flip(0), atol=1e-5, rtol=0)
    altered.value_ids[1, 1, 0] = 14
    changed = explain(model, altered, target, row=1)
    assert not torch.allclose(
        result.relevance["event_value"][0], changed.relevance["event_value"][1]
    )
    assert all(parameter.grad is None for parameter in model.parameters())


def test_partial_mask_fails_before_forward() -> None:
    b = _batch()
    b.value_ids[0, 0, 1] = 9
    model = ProfileHistoryModel(ProfileHistory(vocab_size=16)).eval()
    with pytest.raises(ValueError, match="every visible value"):
        explain(model, b, MaskedLogit(0, 0, 9))


def test_gradient_baseline_matches_gradients_from_the_unmodified_model() -> None:
    torch.manual_seed(7)
    model = ProfileHistoryModel(ProfileHistory(vocab_size=16, hidden_size=8, num_heads=2)).eval()
    batch = _batch()
    activations: list[Tensor] = []
    with model.embed.register_forward_hook(lambda _m, _args, out: activations.append(out)):
        logits = model(batch, compute_loss=False).logits
    assert logits is not None
    gradients = torch.autograd.grad(logits[0, 0, 0, 11], activations)
    baseline = explain(model, batch, MaskedLogit(0, 0, 11), method="input_x_gradient")
    for name, activation, grad in zip(
        ["event_key", "event_value", "profile_key", "profile_value"],
        activations,
        gradients,
        strict=True,
    ):
        torch.testing.assert_close(baseline.relevance[name], (activation.detach() * grad).sum(-1))

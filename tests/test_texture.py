"""Small equation oracles for qco_v1. No paper-specific model weights are needed."""

import math

import pytest
import torch
from torch.nn import functional as F

from mstg.texture import (
    Descriptors,
    Enhancement,
    QCOTexture,
    RegionalTexture,
    distribution,
    horizontal_pairs,
    propagate,
    quantize,
    regions,
    similarities,
)


def test_cosine_mean_and_midpoint_counts():
    # Eq. 1. The three columns sum to (2,0), with cosines 1, 0, 0.
    x = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 1.0, -1.0]]])
    s, g = similarities(x)
    torch.testing.assert_close(g, torch.tensor([[2 / 3, 0.0]]))
    torch.testing.assert_close(s, torch.tensor([[1.0, 0.0, 0.0]]))
    # Released width 1/2. Each site is 1/4 from its sole active midpoint.
    levels, e = quantize(s, 2)
    torch.testing.assert_close(levels, torch.tensor([[0.25, 0.75]]))
    torch.testing.assert_close(e, torch.tensor([[[0.0, 0.75, 0.75], [0.75, 0.0, 0.0]]]))
    torch.testing.assert_close(distribution(e.sum(-1)), torch.tensor([[2 / 3, 1 / 3]]))


def test_support_and_derivatives():
    # The first bin is active just below .75, off at and above .75.
    s = torch.tensor([[0.0, 0.5, 0.749, 0.75, 0.751, 1.0]], requires_grad=True)
    _, e = quantize(s, 2)
    torch.testing.assert_close(e[0, 0], torch.tensor([0.75, 0.75, 0.501, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(e[0, :, 1], torch.tensor([0.75, 0.75]))
    # Holding endpoints fixed, the interior slope is -1 and the masked slope zero.
    grad = torch.autograd.grad(e[:, 0].sum(), s)[0]
    torch.testing.assert_close(grad[0, 1:-1], torch.tensor([-1.0, -1.0, 0.0, 0.0]))


def test_two_distributions_and_pair_order():
    # Equal center, mean and variance but different outer-bin masses.
    s = torch.tensor([[-1.0, 1.0] + [0.0] * 7, [-0.5, 0.5] * 4 + [0.0]])
    _, e = quantize(s, 4)
    p = distribution(e.sum(-1))
    # Outer weights .75 vs .875, zero goes to both inner levels.
    torch.testing.assert_close(p[0], torch.tensor([1.0, 7.0, 7.0, 1.0]) / 16)
    torch.testing.assert_close(p[1], torch.tensor([4.0, 1.0, 1.0, 4.0]) / 10)
    # Same histogram, different co-occurrence. Two rows, no wraparound.
    binary = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    _, e = quantize(binary, 2)
    torch.testing.assert_close(distribution(e.sum(-1)), torch.full((2, 2), 0.5))
    torch.testing.assert_close(
        horizontal_pairs(e, 2), torch.tensor([[[0.0, 1.0], [0.0, 0.0]], [[0.5, 0.0], [0.0, 0.5]]])
    )
    assert not horizontal_pairs(e, 1).count_nonzero()


def test_pair_contraction_matches_scalar_products():
    # Eq. 6 outer products summed over each of four edges, Eq. 7 joint normalization.
    w = torch.tensor([[[1.0, 0.7, 0.0, 0.0, 0.8, 1.0], [0.0, 0.7, 1.0, 1.0, 0.6, 0.0]]])
    expected = torch.zeros(2, 2)
    for a in range(2):
        for b in range(2):
            for k in (0, 1, 3, 4):
                expected[a, b] += w[0, a, k] * w[0, b, k + 1]
    torch.testing.assert_close(horizontal_pairs(w, 3)[0], expected / expected.sum())


def test_graph_and_spatial_reassignment():
    # Scores give columns (1/2,1/2) and (1/4,3/4). Eq. 11 gives 4 and 5.
    key = torch.tensor([[[0.0, math.log(3)]]])
    q = torch.tensor([[[0.0, 1.0]]])
    v = torch.tensor([[[2.0, 6.0]]])
    torch.testing.assert_close(propagate(key, q, v), torch.tensor([[[4.0, 5.0]]]))
    # Isolate Eq. 12. Exactly tied levels at every site share unit mass.
    m = Enhancement(2)
    m.features = torch.nn.Identity()
    m.describe.register_forward_pre_hook(lambda _, args: (args[0], args[1][:, :4]))
    m.reconstruct.register_forward_hook(lambda _, args, out: torch.arange(128.0).expand(1, 8, 128))
    torch.testing.assert_close(m(torch.ones(1, 8, 3, 4)), torch.full((1, 8, 3, 4), 63.5))


def test_spatial_reassignment_with_different_memberships():
    m = Enhancement(1)
    m.features = torch.nn.Identity()
    # Scores [1,0,0] select last, first, first bins. Endpoint distance is 1/256.
    m.describe.register_forward_pre_hook(lambda _, args: (args[0], args[1][:, :2]))
    m.reconstruct.register_forward_hook(lambda *args: torch.arange(128.0).expand(1, 4, 128))
    x = torch.tensor(
        [[[[2.0, 0.0, 0.0]], [[0.0, 1.0, -1.0]], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]]]
    )
    expected = torch.tensor([127.0 * 255 / 256, 0.0, 0.0]).expand_as(x)
    torch.testing.assert_close(m(x), expected)


@pytest.mark.parametrize("side", [1, 2, 3, 6])
def test_uneven_regions_and_reconstruction(side):
    # Every original position belongs to the region that nearest upsampling reads.
    x = torch.arange(2 * 8 * 11.0).reshape(2, 1, 8, 11)
    tiles, valid, width = regions(x, side)
    for r in range(len(tiles)):
        b, cell = divmod(r, side**2)
        expected = [
            x[b, 0, i, j]
            for i in range(8)
            for j in range(11)
            if (i * side // 8) * side + j * side // 11 == cell
        ]
        torch.testing.assert_close(tiles[r, 0, valid[r]], torch.stack(expected))
    # Padded values must not affect means, levels or counts.
    scores, means = similarities(tiles.masked_fill(~valid[:, None], -1e6), valid)
    torch.testing.assert_close(means[:, 0], (tiles[:, 0] * valid).sum(1) / valid.sum(1))
    levels, weights = quantize(scores, 8, valid)
    assert (levels >= 0).all() and not weights.transpose(1, 2)[~valid].count_nonzero()
    assert torch.isfinite(horizontal_pairs(weights, width)).all()
    branch = RegionalTexture(side, 1)
    # Eq. 13 arithmetic mean of 0..63 is 31.5 at each region plus its index.
    branch.transform.register_forward_hook(
        lambda _, args, out: (
            torch.arange(len(tiles))[:, None, None] + torch.arange(64.0).expand_as(out)
        )
    )
    result = branch(x.expand(-1, 4, -1, -1))
    for b in range(2):
        expected = torch.tensor(
            [
                [31.5 + b * side**2 + (i * side // 8) * side + j * side // 11 for j in range(11)]
                for i in range(8)
            ]
        )
        torch.testing.assert_close(result[b], expected.expand(2, -1, -1))


def test_flat_and_unresolved_ranges():
    # No distinguishable order. Unit mass per site split uniformly, also at tiny spans.
    scores = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0 - 1e-7, 1.0]], requires_grad=True)
    levels, e = quantize(scores, 128)
    torch.testing.assert_close(e, torch.full_like(e, 1 / 128))
    torch.testing.assert_close(distribution(e.sum(-1)), torch.full_like(levels, 1 / 128))
    (levels.sum() + e.sum()).backward()
    assert torch.isfinite(scores.grad).all()


def test_finite_differences():
    # Unique extrema, no support transitions or distance cusps within the perturbation.
    scores = torch.tensor(
        [[-0.8, -0.53, -0.11, 0.14, 0.33, 0.95]], dtype=torch.double, requires_grad=True
    )

    def statistical_path(s):
        l, e = quantize(s, 4)
        return l, distribution(e.sum(-1)), horizontal_pairs(e, 3), l[:, None] @ e

    assert torch.autograd.gradcheck(statistical_path, (scores,))
    args = tuple(torch.randn(1, 2, 3, dtype=torch.double, requires_grad=True) for _ in range(3))
    assert torch.autograd.gradcheck(propagate, args)


@pytest.mark.parametrize("value", [0.0, 1.0, 1e6, -1e6])
def test_constant_maps(value):
    m = QCOTexture(4, 8)
    inputs = [
        torch.full((1, 4 * k, 64 // k, 64 // k), value, requires_grad=True) for k in (2, 4, 8)
    ]
    y = m(inputs)
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in [*inputs, *m.parameters()])


def test_input_sampling_and_statistical_gradients():
    torch.manual_seed(13)
    m = QCOTexture(4, 8)
    inputs = [(torch.randn(1, 4 * k, 64 // k, 64 // k) * 1e6).requires_grad_() for k in (2, 4, 8)]
    with torch.no_grad():
        inputs[0][:, 0].zero_()
        inputs[0][:, 0, 0, 0] = 16.0
    assert (
        F.interpolate(inputs[0], size=(8, 8), mode="bilinear", align_corners=False)[0, 0, 0, 0] == 0
    )
    captured = []
    m.embed.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = m(inputs)
    assert captured[0][0, 0, 0, 0] == 1 and y.dtype == torch.float32
    assert y.shape == (1, 8, 8, 8) and torch.isfinite(y).all()
    y.square().mean().backward()
    for x in [*inputs, *m.parameters()]:
        assert torch.isfinite(x.grad).all() and x.grad.count_nonzero()
    # Count channels and every graph projection must participate, even with the local skip.
    for branch in [m.enhance, *m.scales]:
        assert branch.describe.encode[0].weight.grad[:, -1].count_nonzero()
    assert all(g.count_nonzero() for g in m.enhance.projections.weight.grad.chunk(3))


@pytest.mark.parametrize("axes", [1, 2])
def test_split_context_equals_literal_concatenation(axes):
    # Eqs. 5 and 8. Check both values and derivatives of the memory-saving factorization.
    torch.manual_seed(5)
    c = 8 * axes
    m = Descriptors(axes, c, 4).double()
    stats = torch.randn(2, axes + 1, 9, dtype=torch.double, requires_grad=True)
    mean = torch.randn(2, c, dtype=torch.double, requires_grad=True)
    embedding = m.encode[:-1](stats)
    explicit = torch.cat((embedding, mean.unsqueeze(-1).repeat(1, 1, 9)), dim=1)
    weight = torch.cat((m.encode[-1].weight, m.context.weight.unsqueeze(-1)), dim=1)
    expected = m.norm(F.conv1d(explicit, weight)).relu()
    actual = m(stats, mean)
    torch.testing.assert_close(actual, expected)
    args = [stats, mean, *m.parameters()]
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), args), torch.autograd.grad(expected.sum(), args)
    )


def test_flat_masks_do_not_invent_spatial_evidence():
    # On the 8x8 smoke grid some 6x6 cells contain only one valid column.
    tiles, mask, width = regions(torch.ones(1, 4, 8, 8), 6)
    s, _ = similarities(tiles, mask)
    _, e = quantize(s, 8, mask)
    p = horizontal_pairs(e, width)
    has_edge = mask.view(36, -1, width)[:, :, 1].any(-1)
    assert has_edge.any() and (~has_edge).any()
    assert not p[~has_edge].count_nonzero()
    torch.testing.assert_close(p[has_edge], torch.full_like(p[has_edge], 1 / 64))

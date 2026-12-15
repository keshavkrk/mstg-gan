import pytest
import torch
from torch.nn import functional as F

from mstg.models import FGDB, MSTG, Discriminator

small = {"width": 4, "texture": 8}


def test_offsets():
    m = FGDB(4, 8)
    x = torch.randn(2, 4, 16, 16, requires_grad=True)
    t = torch.randn(2, 8, 16, 16)
    assert m.offset(t).shape == (2, 18, 16, 16)
    assert m.gate(t).shape == x.shape
    expected = F.conv2d(x, m.dcn.weight, m.dcn.bias, padding=1)
    torch.testing.assert_close(m.dcn(x, m.offset(t)), expected)
    y = m(x, t)
    torch.testing.assert_close(y, x + m.gate(t).sigmoid() * expected)
    y.square().mean().backward()
    for p in (m.offset.weight, m.gate.weight, m.dcn.weight, x):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


@pytest.mark.parametrize("n", [64, 256])
def test_shapes(n):
    x = torch.randn(1, 3, n, n)
    m = MSTG(small).stg
    with torch.no_grad():
        f = m.encoder(x)
        assert [tuple(t.shape[1:]) for t in f] == [(4 * k, n // k, n // k) for k in (2, 4, 8)]
        assert m.fstmm(f).shape == (1, 8, n // 8, n // 8)
        assert len(m.dgg) == 6 and m.dgg(f[-1]).shape == f[-1].shape
        assert m(x).shape == x.shape
        assert Discriminator(4)(x).size(2) == n // 8 - 2


def test_shared():
    m = MSTG(small, True, True)
    x = torch.randn(1, 3, 64, 64, requires_grad=True)
    calls = []
    m.estimator.register_forward_hook(lambda *a: calls.append(1))
    ys, d = m(x, 5)
    assert len(calls) == 1 and len(ys) == 5
    assert (d >= 0).all() and (d <= 1).all()
    ys[0].retain_grad()
    ys[-1].mean().backward()
    assert ys[0].grad.abs().sum() > 0 and x.grad.abs().sum() > 0
    for level in m.stg.decoder:
        assert level.condition.net[-1].weight.grad.abs().sum() > 0
    assert len([k for k in m.state_dict() if "stem.weight" in k]) == 1
    assert m(x, 0)[0] == []


def test_transfer():
    x = torch.randn(1, 3, 64, 64)
    a, b = MSTG(small), MSTG(small, True)
    keys = b.stg.load_state_dict(a.stg.state_dict(), strict=False)
    assert all(".condition." in k for k in keys.missing_keys)
    torch.testing.assert_close(a(x, 1)[0][0], b(x, 1)[0][0], rtol=0, atol=0)
    d = b.estimator(x)
    F.mse_loss(d, torch.zeros_like(d)).backward()
    assert b.estimator[0].weight.grad.abs().sum() > 0

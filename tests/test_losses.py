from pathlib import Path

import pytest
import torch

from mstg.config import load
from mstg.features import Features, resources
from mstg.losses import landmarks, objective, points
from mstg.models import Discriminator


def test_losses():
    cfg = load(Path("configs/smoke.yaml"))
    feat = Features(cfg, [])
    y = [torch.rand(1, 3, 64, 64, requires_grad=True) for _ in range(2)]
    batch = {
        "input": torch.rand_like(y[0]),
        "targets": torch.rand(1, 2, 3, 64, 64),
        "angle": [30],
        "subject_id": ["s"],
    }
    disc = Discriminator(4).requires_grad_(False)
    weights = dict(cfg["loss"], landmark=0.1)
    loss, raw = objective(y, None, batch, disc, feat, cfg, weights)
    for k in weights:
        grad = torch.autograd.grad(raw[k], y[-1], retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert (
        torch.autograd.grad(raw["landmark"], y[0], allow_unused=True, retain_graph=True)[0] is None
    )
    loss.backward()
    assert all(p.grad is None for p in disc.parameters())
    with pytest.raises(FileNotFoundError):
        resources(Path("nonexistent"), ["identity"])


def test_points():
    h = torch.zeros(1, 2, 8, 8)
    h[:, :, 3, 7] = 1
    torch.testing.assert_close(points(h, 0.02)[0, 0], torch.tensor([1.0, 3 / 7]))
    p = h.clone().requires_grad_()
    z, coverage = landmarks(p, h * float("nan"), 0.05, 0.2)
    z.backward()
    assert z == 0 and coverage == 0 and p.grad.abs().sum() == 0

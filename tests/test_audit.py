"""Adversarial cases for the pre-training audit. No external downloads."""

from pathlib import Path

import pytest
import torch

from mstg.config import load
from mstg.engine import Engine, transfer
from mstg.losses import landmarks, objective
from mstg.models import FSTMM, MSTG, DilatedGate


def test_texture_border_and_branch_math():
    fst = FSTMM(1, 1, "local_stats")
    x = torch.arange(9.0).view(1, 1, 3, 3)
    features = [x.repeat(1, k, 1, 1) for k in (2, 4, 8)]
    with torch.no_grad():
        fst.project.weight.fill_(1 / 14)
        fst.project.bias.zero_()
    seen = []
    fst.refine.register_forward_pre_hook(lambda m, inputs: seen.append(inputs[0]))
    fst(features)
    stats = seen[0]
    # Top-left uses 0,1,3,4 without zero padding in the denominator.
    torch.testing.assert_close(stats[0, :, 0, 0], torch.tensor([0.0, 2.0, 2.5]))
    torch.testing.assert_close(stats[0, :, 1, 1], torch.tensor([4.0, 4.0, 60.0 / 9]))
    gate = DilatedGate(1, 2)
    torch.testing.assert_close(gate(x), gate.feature(x).relu() * gate.gate(x).sigmoid())


def test_five_corrections_use_same_condition_and_parameters():
    cfg = load(Path("configs/smoke.yaml"))
    model = MSTG(cfg["model"], True)
    base = MSTG(cfg["model"])
    transfer(model, base.stg.state_dict())
    x = torch.randn(1, 3, 64, 64)
    calls = []
    estimates = []
    model.stg.register_forward_pre_hook(lambda m, args: calls.append((id(m), args[0], args[1])))
    model.estimator.register_forward_hook(lambda m, args, y: estimates.append(y))
    assert [block.gate.dilation[0] for block in model.stg.dgg] == [1, 2, 4, 8, 4, 2]
    level_ids = set()
    for i, level in enumerate(model.stg.decoder):
        level_ids.add(id(level.condition))
        with torch.no_grad():
            # Observe a nonzero affine perturbation before both residual and sampling paths.
            level.condition.net[-1].bias.fill_((i + 1) * 0.01)
    assert len(level_ids) == 3
    seen = {j: [] for j in range(3)}
    for j, level in enumerate(model.stg.decoder):
        level.condition.register_forward_hook(lambda m, args, y, j=j: seen[j].append([args, y]))
        level.fgdb.register_forward_pre_hook(lambda m, args, j=j: seen[j][-1].append(args[0]))
    ys, d = model(x, 5)
    assert len(estimates) == 1 and estimates[0] is d
    assert len(calls) == 5 and len({entry[0] for entry in calls}) == 1
    for (_, previous, condition), source in zip(calls, [x, *ys[:-1]], strict=True):
        assert previous is source and condition is d
    for j, records in seen.items():
        assert len(records) == 5
        for (feature, condition), y, actual in records:
            assert actual is y and condition is d
            a = 0.01 * (j + 1)
            torch.testing.assert_close(actual, (1 + a) * feature + a)
    assert all(y.shape == x.shape and y.abs().max() <= 1 for y in ys)


def test_low_prediction_confidence_keeps_landmark_gradient():
    target = torch.zeros(1, 3, 8, 8, requires_grad=True)
    with torch.no_grad():
        target[0, 0, 1, 7] = 1
        target[0, 1, 0, 0] = 0.1
        target[0, 2, 4, 4] = float("nan")
    generated = torch.zeros_like(target, requires_grad=True)
    loss, coverage = landmarks(generated, target, 0.05, 0.2)
    loss.backward()
    assert coverage.item() == pytest.approx(1 / 3)
    assert torch.isfinite(generated.grad).all() and generated.grad[0, 0].norm() > 0
    assert generated.grad[0, 1:].abs().sum() == 0 and target.grad is None


def test_pose_negative_grad_and_frontal_guard():
    cfg = load(Path("configs/smoke.yaml"))
    e = Engine(cfg, "landmark")
    y = [torch.rand(1, 3, 64, 64, requires_grad=True) for _ in range(2)]
    # The first stage has a perfect positive. Only its role as the next
    # negative can supply a pose gradient to that independent tensor.
    b = {
        "input": torch.rand_like(y[0]),
        "targets": torch.stack([y[0].detach(), torch.rand_like(y[0])], 1),
        "subject_id": ["1"],
        "angle": [30],
    }
    _, raw = objective(y, None, b, e.d, e.features, cfg, e.weights)
    g = torch.autograd.grad(raw["pose"], y[0])[0]
    assert torch.isfinite(g).all() and g.norm() > 0
    b["angle"] = [45]
    with pytest.raises(ValueError, match="Frontal"):
        objective(y, None, b, e.d, e.features, cfg, e.weights)


def test_amp_overflow_backoff_cpu_simulation():
    e = Engine(load(Path("configs/smoke.yaml")), "estimator")
    e.scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
    p = e.g[0].weight
    start = p.clone()
    e.scaler.scale(p.sum()).backward()
    p.grad.flatten()[0] = float("inf")
    assert not torch.isfinite(e.step("G"))
    e.scaler.update()
    assert torch.equal(p, start) and e.scaler.get_scale() == 4.0
    e.scaler.scale(p.sum()).backward()
    assert e.step("G") > 0
    e.scaler.update()
    assert not torch.equal(p, start)


def test_qualification_cannot_start_training(tmp_path):
    from mstg.training import train

    cfg = load(Path("configs/qualification.yaml"))
    assert cfg["size"] == 256 and not cfg["smoke"] and cfg["fixture"]
    with pytest.raises(ValueError, match="restricted"):
        train(cfg, "single", tmp_path / "none", tmp_path, {})

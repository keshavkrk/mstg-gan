import random
from pathlib import Path

import numpy as np
import pytest
import torch

from mstg.attribution import common_parameters, diagnose, geometry, layer_report
from mstg.config import load
from mstg.engine import Engine
from mstg.losses import objective


def setup_case():
    cfg = load(Path("configs/smoke.yaml"))
    cfg["recompute"] = True
    e = Engine(cfg, "baseline")
    batch = {
        "input": torch.rand(1, 3, 64, 64),
        "targets": torch.rand(1, 5, 3, 64, 64),
        "angle": [75],
        "subject_id": ["fixture"],
    }
    return cfg, e, batch


@pytest.mark.parametrize("previous", [0.0, -1e-5, -0.25])
def test_rms_pose(previous):
    cfg, e, b = setup_case()
    y = torch.zeros_like(b["input"], requires_grad=True)
    x = torch.full_like(y, previous, requires_grad=True)
    b.update(input=x, targets=torch.full_like(b["targets"][:, :1], 0.5))
    trace = []
    _, terms = objective([y], None, b, e.d, e.features, cfg, cfg["loss"], pose_trace=trace)
    expected = 0.5 / (abs(previous) + 0.01)
    assert terms["pose"].item() == pytest.approx(expected, rel=1e-5)
    for r in layer_report(trace, cfg):
        assert r["positive_rms"] == pytest.approx(0.5)
        assert r["negative_rms"] == pytest.approx(abs(previous), abs=1e-6)
        assert r["denominator"] == pytest.approx(0.01 + abs(previous), abs=1e-6)
        assert r["positive_l2"] / (r["negative_l2"] + 0.01 * r["elements"] ** 0.5) == pytest.approx(
            expected, rel=1e-5
        )
    a, n = torch.autograd.grad(terms["pose"], (y, x))
    assert torch.isfinite(a).all() and torch.isfinite(n).all()
    assert a.sum() < 0
    assert n.sum() > 0 if previous else n.count_nonzero() == 0


def test_alignment():
    r = geometry(
        {
            "content": torch.tensor([1.0, 0.0]),
            "identity": torch.tensor([0.0, 3.0]),
            "pose": torch.tensor([-2.0, 0.0]),
        }
    )
    assert r["cosines"]["content_pose"] == -1
    assert r["cosines"]["identity_pose"] == 0
    assert r["combined"] == pytest.approx(10**0.5)
    assert sum(r["projection"].values()) == pytest.approx(1)
    with pytest.raises(FloatingPointError):
        geometry({"pose": torch.tensor([torch.inf])})


def test_diagnostic_isolation_and_live_negative():
    cfg, e, b = setup_case()
    e.g.register_buffer("sentinel", torch.tensor(3.0))
    params = common_parameters(e.g)
    opt = e.optim["G"]
    params[0].grad = torch.ones_like(params[0])
    opt.step()
    original_grad = params[0].grad.clone()
    before = {k: v.clone() for k, v in e.g.state_dict().items()}
    steps = opt.state[params[0]]["step"].item()
    cache = e.features.cache

    def callback(_):
        e.g.sentinel.add_(1)
        random.random()
        np.random.random()
        torch.rand(1)

    rng = torch.get_rng_state()
    py = random.getstate()
    np_state = np.random.get_state()
    r = diagnose(e.g, e.d, e.features, b, cfg, callback)
    assert torch.equal(torch.get_rng_state(), rng) and random.getstate() == py
    np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
    assert np.random.get_state()[2:] == np_state[2:]
    assert e.features.cache is cache and not cache and e.g.training and e.d.training
    assert opt.state[params[0]]["step"].item() == steps
    assert torch.equal(params[0].grad, original_grad)
    assert all(torch.equal(v, before[k]) for k, v in e.g.state_dict().items())
    ys, _ = e.g(b["input"], 5)
    loss, terms = objective(ys, None, b, e.d, e.features, cfg, cfg["loss"])
    g = torch.autograd.grad(loss, params)
    assert r["mean_gradient"] == pytest.approx(
        torch.cat([v.flatten() for v in g]).double().norm().item(), rel=0.003
    )
    for name in cfg["loss"]:
        assert sum(v["weighted_losses"][name] for v in r["stages"]) / 5 == pytest.approx(
            terms["weighted_" + name].item(), rel=0.0001
        )

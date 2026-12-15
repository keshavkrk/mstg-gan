from pathlib import Path

import torch

from mstg.config import load
from mstg.engine import Engine
from mstg.runtime import read, save


def batch(n=1):
    return {
        "input": torch.rand(n, 3, 64, 64),
        "targets": torch.rand(n, 1, 3, 64, 64),
        "subject_id": list(map(str, range(n))),
        "angle": torch.tensor([15] * n),
        "degradation": torch.rand(n, 4),
    }


def test_updates(tmp_path):
    cfg = load(Path("configs/smoke.yaml"))
    engine = Engine(cfg, "landmark")
    g = engine.g.stg.encoder.stem.weight
    d = engine.d[0].weight
    e = engine.g.estimator[0].weight
    g0, d0, e0 = [p.clone() for p in (g, d, e)]
    old = engine.step
    calls = []

    def check(k):
        calls.append(k)
        other = engine.d if k == "G" else engine.g
        assert all(p.grad is None for p in other.parameters())
        return old(k)

    engine.step = check
    b = batch()
    log = engine.train_window([b, batch(2)], 0)
    assert calls == ["D", "G"] and log["grad_G"] > 0 and log["grad_D"] > 0
    assert not torch.equal(g0, g) and not torch.equal(d0, d) and torch.equal(e0, e)
    save(tmp_path / "x.pt", engine.pack())
    fresh = Engine(cfg, "landmark")
    fresh.initialize(read(tmp_path / "x.pt"), resume=True)
    engine.train_window([b], 0)
    fresh.train_window([b], 0)
    for a, p in zip(engine.g.parameters(), fresh.g.parameters()):
        torch.testing.assert_close(a, p, atol=0, rtol=0)


def test_overfit():
    cfg = load(Path("configs/smoke.yaml"))
    engine = Engine(cfg, "single")
    b = batch()
    values = [engine.train_window([b], 0, content_only=True)["G"] for _ in range(10)]
    assert values[-1] < values[0]

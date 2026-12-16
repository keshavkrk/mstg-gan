"""Numerical checks for the isolated recursive gradient qualification, on smoke features."""

import json
from pathlib import Path

import pytest
import torch

from mstg.config import load
from mstg.features import Features
from mstg.losses import objective
from mstg.models import Discriminator
from scripts.gradient_report import CASES, GROUPS, LEVELS, summarize
from scripts.recursive_gradients import (
    MODES,
    matched,
    measure,
    original,
    report,
    stage_loss,
    stats,
    targets,
)


def test_small_gradients_and_invalid_values():
    # FP32 sum of squares would treat the small nonzero gradient as zero.
    s = stats([torch.tensor([0.0, 3e-30, 4e-30]), torch.zeros(2)])
    assert s["l2"] == pytest.approx(5e-30, abs=1e-36)
    assert s["nonzero"] == 2 and s["above_eps"] == 0 and s["zero_tensors"] == 1
    s = stats([torch.tensor([torch.nan, torch.inf, 1.0])])
    assert s["nonfinite"] == 2 and s["l2"] is None and s["nonzero"] == 1


def test_replay_and_weight_matching():
    cfg = load(Path("configs/smoke.yaml"))
    x = torch.randn(1, 3, 64, 64)
    shared = {}
    for mode in MODES:
        row = original(cfg, mode, x)
        assert len(row["signals"]) == 6 and len(row["earlier_over_later"]) == 5
        if mode == "qco_v1":
            assert row["normalization"]
            for values in row["normalization"].values():
                assert len(values) == 5
                assert all(v["in"] > 0 and v["out"] > 0 for v in values)
        net = matched(cfg, mode, shared)
        for name, p in net.stg.named_parameters():
            if not name.startswith("fstmm."):
                assert torch.equal(p, shared[name])
    aligned = original(cfg, "qco_v1", x, align=True)
    assert aligned["parameters"]["common"]["elements"] == row["parameters"]["common"]["elements"]
    assert aligned["signals"][0]["l2"] > 0


def test_report_flags_silent_and_nonfinite_groups(tmp_path):
    def save(key, value):
        (tmp_path / f"{key}.json").write_text(json.dumps(value))

    save("metadata", {"environment": {"device": "cpu"}, "seed": 42})
    signal = stats([torch.ones(1)])
    row = {
        "parameters": dict.fromkeys((*GROUPS, *LEVELS), signal),
        "signals": [signal] * 6,
        "earlier_over_later": [1.0] * 5,
        "loss": 1.0,
        "saturation": [{"min_tanh_slope": 1.0}] * 5,
        "normalization": {},
    }
    save("aligned_qco_v1", row)
    for mode in MODES:
        save("original_" + mode, row)
        save("paired_" + mode, dict.fromkeys(CASES, row) | {"saturation": row["saturation"]})
    assert not summarize(tmp_path)[1]
    row["parameters"]["encoder"] = stats([torch.zeros(2)])
    row["parameters"]["fstmm"] = stats([torch.tensor([torch.nan])])
    save("original_qco_v1", row)
    flags = summarize(tmp_path)[1]
    assert "Q replay inactive encoder" in flags and "Q replay nonfinite" in flags


@pytest.mark.parametrize("mode", MODES)
def test_stage_decomposition_matches_direct_objective(mode):
    cfg = load(Path("configs/smoke.yaml"))
    shared = {}
    matched(cfg, MODES[0], shared)
    model = matched(cfg, mode, shared)
    disc = Discriminator(cfg["disc"]).requires_grad_(False)
    features = Features(cfg, ["identity", "pose"])
    x = torch.randn(1, 3, 64, 64, requires_grad=True)
    batch = {
        "input": x,
        "targets": torch.randn(1, 5, 3, 64, 64),
        "subject_id": ["fixture"],
        "angle": [75],
    }
    rows = measure(model, batch, disc, features, cfg)
    for depth, label in [(1, "only1"), (2, "mean2"), (5, "mean5")]:
        ys, _ = model(x, depth)
        prefix = dict(batch, targets=batch["targets"][:, :depth])
        direct = objective(ys, None, prefix, disc, features, cfg, cfg["loss"])[0]
        leaves = targets(model, x, ys)
        grad = torch.autograd.grad(direct, tuple(leaves.values()))
        expected = report(leaves, grad, depth)
        assert rows[label]["loss"] == pytest.approx(direct.item(), rel=1e-5)
        for key, value in expected["parameters"].items():
            assert rows[label]["parameters"][key]["l2"] == pytest.approx(
                value["l2"], rel=2e-4, abs=1e-9
            )
        for a, b in zip(rows[label]["signals"], expected["signals"], strict=True):
            assert a["l2"] == pytest.approx(b["l2"], rel=2e-4, abs=1e-9)
    assert all(p.grad is None for p in model.parameters())
    # The final pose denominator must also differentiate the previous prediction directly.
    y1, y2 = [torch.randn_like(x, requires_grad=True) for _ in range(2)]
    last = stage_loss([y1, y2], batch, disc, features, cfg, 1)
    assert torch.autograd.grad(last, y1)[0].abs().sum() > 0

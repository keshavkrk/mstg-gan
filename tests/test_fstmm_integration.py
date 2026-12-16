"""Generator, checkpoint and compatibility checks specific to the FSTMM selection."""

from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from mstg.config import load
from mstg.engine import Engine, transfer
from mstg.models import FSTMM, MSTG
from mstg.runtime import read, save
from mstg.texture import QCOTexture
from mstg.training import _parent


def smoke():
    cfg = load(Path("configs/smoke.yaml"))
    cfg["model"]["mode"] = "qco_v1"
    return cfg


def test_configuration_and_legacy_fallback():
    cfg = load(Path("configs/qco_qualification.yaml"))
    assert cfg["benchmark_only"] and cfg["model"]["mode"] == "qco_v1"
    assert load(Path("configs/base.yaml"))["model"]["mode"] == "local_stats"
    opts = {"width": 4, "texture": 8}
    torch.manual_seed(17)
    old = MSTG(opts)
    torch.manual_seed(17)
    selected = MSTG(dict(opts, mode="local_stats"))
    assert isinstance(selected.stg.fstmm, FSTMM)
    torch.testing.assert_close(old.state_dict(), selected.state_dict(), rtol=0, atol=0)
    selected.load_state_dict(old.state_dict())
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        f = selected.stg.encoder(x)
        # Pre-milestone local_stats formula without dispatch through the new selector.
        fused = torch.cat(
            [F.interpolate(v, (8, 8), mode="bilinear", align_corners=False) for v in f], 1
        )
        legacy = old.stg.fstmm
        z = legacy.project(fused)
        mu = F.avg_pool2d(z, 3, 1, 1, count_include_pad=False)
        var = (F.avg_pool2d(z.square(), 3, 1, 1, count_include_pad=False) - mu.square()).clamp_min(
            0
        )
        expected = legacy.refine(torch.cat([z, mu, var], 1))
        torch.testing.assert_close(selected.stg.fstmm(f), expected, rtol=0, atol=0)
        torch.testing.assert_close(selected(x, 5)[0], old(x, 5)[0], rtol=0, atol=0)
    with pytest.raises(ValueError, match="texture mode"):
        MSTG(dict(opts, mode="qco_typo"))


def test_texture_drives_each_conditioned_decoder():
    torch.manual_seed(33)
    model = MSTG(smoke()["model"], condition=True)
    maps = []
    model.stg.fstmm.register_forward_hook(lambda m, args, y: maps.append(y))
    seen = []
    for i, block in enumerate(model.stg.decoder):
        # Perturb both identity initializations so a miswired path cannot pass on zeros.
        with torch.no_grad():
            block.fgdb.offset.weight.normal_(std=0.005)
            block.condition.net[-1].bias.fill_(0.01)

        def verify(m, args, out, index=i):
            x, texture, d = args
            assert texture is maps[-1]
            size = 8 << index
            assert x.shape == (1, 32 >> index, size, size) and d.shape == (1, 4)
            fd = 1.01 * x + 0.01
            t = F.interpolate(texture, size=(size, size), mode="bilinear", align_corners=False)
            layer = m.fgdb
            delta = F.conv2d(t, layer.offset.weight, layer.offset.bias, padding=1)
            gate = F.conv2d(t, layer.gate.weight, layer.gate.bias, padding=1).sigmoid()
            assert delta.shape == (1, 18, size, size) and delta.abs().sum() > 0
            assert gate.shape == x.shape and gate.std() > 0
            expected = fd + gate * layer.dcn(fd, delta)
            torch.testing.assert_close(out, m.up(expected))
            seen.append(index)

        block.register_forward_hook(verify)
    with torch.no_grad():
        model(torch.randn(1, 3, 64, 64), 5)
    assert len(maps) == 5 and seen == [0, 1, 2] * 5


def test_five_stage_recompute_matches_eager():
    torch.manual_seed(19)
    net = MSTG(smoke()["model"], True)
    assert isinstance(net.stg.fstmm, QCOTexture)
    inputs = torch.randn(1, 3, 64, 64, requires_grad=True)
    calls = []
    net.stg.fstmm.register_forward_pre_hook(lambda m, args: calls.append(id(m)))

    def run(recompute):
        net.recompute = recompute
        net.zero_grad(set_to_none=True)
        inputs.grad = None
        calls.clear()
        ys, _ = net(inputs, 5)
        assert calls == [id(net.stg.fstmm)] * 5
        ys[0].retain_grad()
        ys[-1].square().mean().backward()
        assert len(calls) == (10 if recompute else 5)
        grads = [inputs.grad, ys[0].grad]
        grads.extend(p.grad for p in net.stg.fstmm.parameters())
        for level in net.stg.decoder:
            grads.extend(
                [
                    level.condition.net[-1].weight.grad,
                    level.fgdb.offset.weight.grad,
                    level.fgdb.gate.weight.grad,
                ]
            )
        assert all(torch.isfinite(g).all() and g.count_nonzero() for g in grads)
        return [y.detach() for y in ys], grads

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


def test_accumulation_reload_and_architecture_guard(tmp_path):
    torch.manual_seed(29)
    cfg = smoke()
    cfg["recompute"] = True
    engine = Engine(cfg, "baseline")
    batch = {
        "input": torch.rand(1, 3, 64, 64),
        "targets": torch.rand(1, 1, 3, 64, 64),
        "degradation": torch.zeros(1, 4),
        "angle": torch.tensor([15]),
        "subject_id": ["1"],
    }
    weight = engine.g.stg.fstmm.enhance.projections.weight
    before = weight.detach().clone()
    engine.train_window([batch, batch], 0)
    assert not torch.equal(weight, before)
    path = tmp_path / "qco.pt"
    save(path, dict(engine.pack(), config=cfg, weights={}, manifest="fixture"))
    state = read(path)
    assert state["config"]["model"]["mode"] == "qco_v1"
    fresh = Engine(cfg, "baseline")
    fresh.initialize(state, resume=True)
    for e in [engine, fresh]:
        e.train_window([batch], 0)
    torch.testing.assert_close(engine.g.state_dict(), fresh.g.state_dict(), rtol=0, atol=0)
    conditioned = MSTG(cfg["model"], True)
    transfer(conditioned, state["generator"])
    legacy_cfg = load(Path("configs/smoke.yaml"))
    legacy = MSTG(legacy_cfg["model"])
    with pytest.raises(ValueError, match="architecture differs"):
        _parent(
            path, {"config": legacy_cfg, "weights": {}, "manifest": "fixture"}, "baseline", True
        )
    for dest, src in [(legacy, state["generator"]), (fresh.g, legacy.stg.state_dict())]:
        with pytest.raises(RuntimeError, match="fstmm"):
            dest.stg.load_state_dict(src)
        with pytest.raises(ValueError, match="transfer mismatch"):
            transfer(dest, src)
    corrupt = state["generator"].copy()
    del corrupt["fstmm.output.weight"]
    with pytest.raises(ValueError, match="transfer mismatch"):
        transfer(conditioned, corrupt)

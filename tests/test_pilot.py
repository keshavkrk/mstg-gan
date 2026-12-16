import json
from pathlib import Path

import pytest
import torch
from test_pipeline import manifest

from mstg import pilot as module
from mstg.config import load
from mstg.engine import Engine
from mstg.inference import Predictor
from mstg.pilot import pilot
from mstg.runtime import read
from mstg.training import _parent


def config(mode="qco_v1"):
    cfg = load(Path("configs/smoke.yaml"))
    cfg["model"]["mode"] = mode
    cfg["phases"]["single"]["content_epochs"] = 1
    return cfg


def test_panel_and_parent(tmp_path):
    cfg = config()
    cfg.update(recompute=True)
    path = manifest(tmp_path)
    stats = pilot(cfg, "single", path, tmp_path, {}, windows=1)
    assert stats["attempted"] == stats["G"] == stats["successful"] == 1 and stats["D"] == 0
    folder = tmp_path / "pilots/qco_v1/single"
    ckpt = folder / "latest.pt"
    assert not (tmp_path / "checkpoints").exists()
    for i in (0, 1):
        item = json.loads((folder / f"diagnostics-{i:06}.json").read_text())["records"][0]
        assert len(item["stages"]) == 5 and len(item["stages"][1]["layers"]) == 4
        assert item["phase_gradient"] > 0 and item["content_only"]
        assert "joint_coverage" in item["validation"]
        assert (folder / f"strips/{i:06}_000.png").exists()
    groups = json.loads((folder / "train.jsonl").read_text())["groups"]
    assert all(groups[k]["nonzero"] > 0 for k in ("encoder", "fstmm", "fgdb", "dgg", "decoder"))
    with pytest.raises(ValueError, match="production"):
        Predictor(ckpt)
    with pytest.raises(ValueError, match="production"):
        _parent(ckpt, stats, "single", True)
    stats = pilot(cfg, "two", path, tmp_path, {}, init=ckpt, windows=1)
    assert stats["D"] == 1 and stats["origin"]["phase"] == "single"
    with pytest.raises(ValueError, match="parent"):
        pilot(config("local_stats"), "two", path, tmp_path, {}, init=ckpt, windows=1)


def test_continuation_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "panel", lambda *a: None)
    m = manifest(tmp_path)
    cfg = config()
    args = (cfg, "baseline", m, tmp_path, {})
    pilot(*args, windows=2)
    with pytest.raises(ValueError, match="extend"):
        pilot(*args, windows=3, resume=True)
    with pytest.raises(ValueError, match="Incompatible"):
        pilot(*args, windows=2, resume=True, pilot_seed=1)
    result = pilot(*args, windows=3, resume=True, extend=True)
    assert result["successful"] == result["attempted"] == 3
    assert result["epoch"] == 1 and result["cursor"] == 0
    assert pilot(*args, windows=3, resume=True)["attempted"] == 3
    ref = tmp_path / "ref"
    pilot(cfg, "baseline", m, ref, {}, windows=3)
    ckpt = "pilots/qco_v1/baseline/latest.pt"
    a, b = read(tmp_path / ckpt), read(ref / ckpt)
    for k in ("generator", "discriminator", "optim", "schedulers"):
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


def test_skips_and_interruptions(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "panel", lambda *a: None)
    monkeypatch.setattr(Engine, "train_window", lambda *args: {"amp_skipped_G": 1.0})
    args = (config("local_stats"), "two", manifest(tmp_path), tmp_path, {})
    r = pilot(*args, windows=2)
    assert r["attempted"] == r["nonfinite"] == r["skipped"] == 2 and r["successful"] == 0

    def fail(*args):
        raise FloatingPointError("Nonfinite loss")

    monkeypatch.setattr(Engine, "train_window", fail)
    with pytest.raises(FloatingPointError):
        pilot(*args, windows=3, resume=True, extend=True)
    folder = tmp_path / "pilots/local_stats/two"
    r = json.loads((folder / "summary.json").read_text())
    assert r["attempted"] == 3 and r["failed"] == 1 and (folder / "failure.json").is_file()
    r = pilot(*args, windows=3, resume=True)
    assert r["attempted"] == 3 and r["interrupted"] == 1 and r["status"] == "review"


def test_common_initialization():
    # Real pilot constructs engines after resetting the trial seed.
    torch.manual_seed(42)
    a = Engine(config("local_stats"), "baseline")
    torch.manual_seed(42)
    b = Engine(config(), "baseline")
    for e in (a, b):
        module.align(e, 42)
    torch.testing.assert_close(a.d.state_dict(), b.d.state_dict(), rtol=0, atol=0)

    def shared(e):
        return {k: v for k, v in e.g.stg.state_dict().items() if not k.startswith("fstmm.")}

    torch.testing.assert_close(shared(a), shared(b), rtol=0, atol=0)

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mstg.config import load
from mstg.data import read_csv, save_csv
from mstg.evaluation import evaluate
from mstg.inference import Predictor
from mstg.runtime import read
from mstg.training import train


def manifest(tmp_path):
    rows = []
    for s, split in enumerate(("train", "val", "test")):
        for a in range(0, 76, 15):
            name = f"{s}_{a}.png"
            Image.new("RGB", (64, 64), (s * 100, a, 75)).save(tmp_path / name)
            rows.append(
                {
                    "subject_id": s,
                    "split": split,
                    "angle": a,
                    "image_path": name,
                    "source_path": name,
                    "sha256": name,
                }
            )
    m = tmp_path / "test.csv"
    save_csv(m, rows)
    return m


def test_interrupted_and_complete(tmp_path):
    cfg = load(Path("configs/smoke.yaml"))
    cfg["max_batches"] = 3
    cfg["validation_batches"] = 1
    m = manifest(tmp_path)
    initial = train(cfg, "single", m, tmp_path, {}, stop_after=1)
    saved = read(initial)
    assert not saved["complete"] and saved["cursor"] == 2
    expected = read(train(cfg, "single", m, tmp_path / "ref", {}))
    resumed = read(train(cfg, "single", m, tmp_path, {}))
    assert resumed["complete"] and resumed["step"] == 2
    for key in ("generator", "discriminator"):
        for k, v in expected[key].items():
            assert torch.equal(v, resumed[key][k])
    with pytest.raises(ValueError, match="configuration"):
        train(dict(cfg, seed=2), "single", m, tmp_path, {})
    cfg["max_batches"] = 1
    paths = []
    for phase in cfg["workflow"][1:]:
        path = train(cfg, phase, m, tmp_path, {})
        assert train(cfg, phase, m, tmp_path, {}) == path
        if phase in cfg["evaluate"]:
            paths.append(path)
    model = Predictor(path)
    im = Image.open(tmp_path / "2_75.png")
    _preview, stages, final, d = model.predict(im, 75, prepared=True)
    assert len(stages) == 5 and len(d) == 4 and final.size == (64, 64)
    assert np.asarray(final).dtype == np.uint8
    assert np.array_equal(model.predict(im, 0, prepared=True)[2], im)
    with pytest.raises(ValueError):
        model.predict(im, -15)
    evaluate(cfg, m, tmp_path, paths, {})
    rows = read_csv(tmp_path / "metrics/per_image.csv")
    assert len(rows) == 120
    assert rows[0]["seed"] == rows[30]["seed"]
    assert (tmp_path / "metrics/paired.csv").exists()


def test_singular_pose():
    from mstg.engine import Engine
    from mstg.losses import objective

    cfg = load(Path("configs/smoke.yaml"))
    eng = Engine(cfg, "baseline")
    y = torch.zeros(1, 3, 64, 64, requires_grad=True)
    b = {
        "input": torch.zeros_like(y),
        "angle": [30],
        "subject_id": ["0"],
        "targets": torch.ones(1, 2, 3, 64, 64),
    }
    loss, data = objective([y, y], None, b, eng.d, eng.features, cfg, cfg["loss"])
    loss.backward()
    assert data["pose"] <= 101 and torch.isfinite(y.grad).all()


def test_checkpoint_consistency(tmp_path, monkeypatch):
    from mstg import training
    from mstg.runtime import save

    cfg = load(Path("configs/smoke.yaml"))
    cfg.update(max_batches=1, validation_batches=1)
    m = manifest(tmp_path)

    def crash(path, state):
        if path.name == "best.pt":
            raise InterruptedError
        save(path, state)

    with monkeypatch.context() as patch:
        patch.setattr(training, "save", crash)
        with pytest.raises(InterruptedError):
            train(cfg, "single", m, tmp_path, {})
    best = train(cfg, "single", m, tmp_path, {})
    assert read(best)["best_step"] == 1
    for phase in ("two", "baseline", "robust", "estimator"):
        parent = train(cfg, phase, m, tmp_path, {})
    state = read(parent)
    save(parent, dict(state, manifest="different"))
    with pytest.raises(ValueError, match="manifest"):
        train(cfg, "warm", m, tmp_path, {})
    save(parent, state)
    save(parent.with_name("latest.pt"), dict(state, complete=False))
    with pytest.raises(ValueError, match="recover the estimator"):
        train(cfg, "warm", m, tmp_path, {})


def test_conditioned_resume_with_recomputation(tmp_path):
    cfg = load(Path("configs/cpu.yaml"))
    cfg.update(max_batches=3, validation_batches=1, epochs_override=2, decay=0.9)
    m = manifest(tmp_path)
    for phase in cfg["workflow"][:-1]:
        train(cfg, phase, m, tmp_path, {})
    initial = train(cfg, "landmark", m, tmp_path, {}, stop_after=3)
    midway = read(initial)
    assert midway["epoch"] == 1 and midway["cursor"] == 2
    train(cfg, "landmark", m, tmp_path, {})
    expected = read(initial)
    # Same parent and frozen estimator, independent uninterrupted continuation.
    ref = tmp_path / "reference"
    train(cfg, "landmark", m, ref, {}, init=tmp_path / "checkpoints/proposed/best.pt")
    actual = read(ref / "checkpoints/landmark/latest.pt")
    assert actual["schedulers"] == expected["schedulers"]
    for name in ("generator", "discriminator", "estimator"):
        for k, v in expected[name].items():
            assert torch.equal(actual[name][k], v)

import math
from pathlib import Path

from test_pipeline import manifest

from mstg.config import load
from mstg.training import batches
from scripts.workload import estimate, phase_counts, workload


def test_match_loader(tmp_path):
    cfg = load(Path("configs/a4000.yaml"))
    cfg.update(counts=[1, 1, 1], device="cpu", workers=0)
    m = manifest(tmp_path)
    for name in cfg["workflow"]:
        row = phase_counts(cfg, name)
        data = batches(m, cfg, name, "train", 0)
        assert row["examples_epoch"] == len(data.dataset)
        assert row["batches_epoch"] == len(data)
        assert row["windows_epoch"] == math.ceil(len(data) / cfg["accumulate"])
        assert row["validation_batches_epoch"] == len(batches(m, cfg, name, "val", 0)) * (
            1 if name == "estimator" else 2
        )


def test_workload_and_rates():
    for name, n in [("available472", 378), ("original927", 720)]:
        report = workload(name)
        assert report["core"]["epochs"] == 180 and report["optional"]["epochs"] == 80
        single, _, base, est, *_ = report["core"]["phases"]
        assert single["windows_epoch"] == math.ceil(n * 5 / 4)
        assert base["windows_epoch"] == n * 5 // 2
        assert est["windows_epoch"] == math.ceil(n * 6 / 64)
        rate = {"windows_s": 2, "content_windows_s": 4, "validation_s_epoch": 5, "checkpoint_s": 3}
        timing = estimate(single, {"single": rate})
        assert timing["training_s"] == single["windows_epoch"] * (29 / 2 + 1 / 4)
        assert timing["checkpoint_s_range"][0] == (single["latest_writes"] + 1) * 3
        assert timing["validation_s"] == 150

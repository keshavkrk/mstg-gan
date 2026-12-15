from pathlib import Path

import pytest
from PIL import Image

from mstg.config import load
from mstg.data import assign, inventory
from mstg.engine import Engine, transfer
from mstg.models import MSTG


def test_angle_folders_and_official(tmp_path):
    for subject in range(1, 4):
        for a in range(0, 76, 15):
            folder = tmp_path / str(subject) / str(a)
            folder.mkdir(parents=True)
            Image.new("RGB", (12, 12), (subject, a, 0)).save(folder / "frame.PNG")
    rows = inventory(tmp_path)
    ids = tmp_path / "ids.txt"
    ids.write_text("2")
    result = assign(rows, [1, 1, 1], 12, ids)
    assert {r["subject_id"] for r in result if r["split"] == "test"} == {"2"}
    ids.write_text("2 2")
    with pytest.raises(ValueError):
        assign(rows, [1, 1, 1], 12, ids)


def test_config_matrix():
    for p in Path("configs").glob("*.yaml"):
        cfg = load(p)
        assert set(cfg["workflow"]) <= cfg["phases"].keys()
        assert set(cfg["matrix"].values()) <= cfg["phases"].keys()
    cfg = load(Path("configs/ablation.yaml"))
    m = cfg["matrix"]
    specs = [cfg["phases"][m[f"M{i}"]] for i in range(1, 6)]
    assert [
        (bool(s.get("mixed")), bool(s.get("condition")), bool(s.get("landmark"))) for s in specs
    ] == [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
    ]
    assert specs[1]["epochs"] == specs[2]["epochs"]
    assert specs[3]["epochs"] == specs[4]["epochs"]
    assert specs[1]["epochs"] == specs[3]["epochs"]
    assert specs[1]["parent"] == specs[3]["parent"]
    assert specs[2]["parent"] == specs[4]["parent"]
    assert sum(cfg["phases"][p]["epochs"] for p in cfg["workflow"]) == 80


def test_warm_and_transfer():
    cfg = load(Path("configs/smoke.yaml"))
    warm = Engine(cfg, "warm")
    assert all(p.requires_grad == (".condition." in k) for k, p in warm.g.named_parameters())
    base = MSTG(cfg["model"]).stg.state_dict()
    transfer(warm.g, base)
    base.pop("encoder.stem.bias")
    with pytest.raises(ValueError):
        transfer(warm.g, base)

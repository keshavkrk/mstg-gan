import shutil
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from mstg.config import load
from mstg.crops import prepare
from mstg.data import assign, digest, read_csv, save_csv
from mstg.profiles import PROFILES, authorize, profile, select, summary, verify_portable


@pytest.mark.parametrize("key", PROFILES)
def test_split(key):
    cfg = select(load(Path("configs/a4000.yaml")), key)
    assert profile(cfg) == key and cfg["seed"] == 42
    counts = PROFILES[key]
    rows = [
        {"subject_id": str(i), "angle": a, "sha256": f"{i}_{a}", "source_path": f"{i}/{a}"}
        for i in range(sum(counts))
        for a in range(0, 76, 15)
    ]
    result = assign(rows, counts, 42)
    assert result == assign(rows, counts, 42)
    assert Counter(r["split"] for r in result) == dict(
        zip(("train", "val", "test"), [6 * c for c in counts])
    )
    assert len({(r["subject_id"], r["split"]) for r in result}) == sum(counts)
    with pytest.raises(ValueError):
        authorize(cfg, "run", None, False)
    if key == "fixture8":
        with pytest.raises(ValueError):
            authorize(cfg, "phase", "x", True)
    else:
        authorize(cfg, "run", "x", True)
        with pytest.raises(ValueError):
            authorize(cfg, "run", "x", False)


def test_moved_and_tampered(tmp_path):
    cfg = load(Path("configs/smoke.yaml"))
    root = tmp_path / "raw"
    for i in range(1, 9):
        d = root / str(i)
        d.mkdir(parents=True)
        for a in range(0, 76, 15):
            Image.new("RGB", (64, 64), (i, a, 0)).save(d / f"{a}.png")
    folder = tmp_path / "before"
    prepare(root, folder, cfg)
    m = prepare(root, folder, cfg, True)
    sha = summary(m, cfg)
    new = tmp_path / "new"
    shutil.copytree(folder, new)
    m = verify_portable(new, cfg, sha)
    rows = read_csv(m)
    src = new / rows[0]["image_path"]
    r = next(r for r in rows if r["split"] != rows[0]["split"])
    p = new / r["image_path"]
    with Image.open(src) as im:
        im.save(p, compress_level=0)
    with pytest.raises(ValueError, match="Changed crops"):
        verify_portable(new, cfg, sha)
    r["crop_hash"] = digest(p)
    save_csv(m, rows)
    with pytest.raises(ValueError, match="approved manifest"):
        verify_portable(new, cfg, sha)
    with pytest.raises(ValueError, match="decoded crop"):
        verify_portable(new, cfg, digest(m))
    r["image_path"] = "../escape"
    save_csv(m, rows)
    with pytest.raises(ValueError, match="Noncanonical"):
        verify_portable(new, cfg, digest(m))

    production = dict(cfg, fixture=False, counts=[5, 2, 1])
    out = tmp_path / "review"
    prepare(root, out, production)
    with pytest.raises(ValueError, match="pending"):
        prepare(root, out, production, True)
    review = read_csv(out / "review.csv")
    review[0]["action"] = "exclude"
    save_csv(out / "review.csv", review)
    with pytest.raises(ValueError, match="remaining"):
        prepare(root, out, production, True)
    assert (out / "remaining.json").exists() and not (out / "manifest.csv").exists()

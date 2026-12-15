import pytest
from PIL import Image

from mstg.crops import prepare, square
from mstg.data import read_csv


def test_review(tmp_path):
    root = tmp_path / "raw"
    for i in range(1, 9):
        d = root / str(i)
        d.mkdir(parents=True)
        for j in range(0, 76, 15):
            Image.new("RGB", (90, 70), (i, j, 0)).save(d / f"{j}.png")
    out = tmp_path / "work"
    cfg = {"size": 64, "counts": [6, 1, 1], "fixture": True, "seed": 42}
    assert prepare(root, out, cfg) is None
    assert (out / "review_000.png").exists()
    m = prepare(root, out, cfg, True)
    assert prepare(root, out, cfg) == m
    assert len(read_csv(m)) == 48
    assert Image.open(out / read_csv(m)[0]["image_path"]).size == (64, 64)
    with pytest.raises(ValueError):
        square(Image.new("RGB", (100, 40)), (101, 0, 10), 64)
    from mstg.data import digest, save_csv

    records = read_csv(m)
    # A self-consistent CSV/sidecar pair cannot supersede the reviewed split.
    for r in records:
        r["split"] = "train"
    save_csv(m, records)
    (out / "manifest.sha256").write_text(digest(m))
    with pytest.raises(ValueError, match="expected split"):
        prepare(root, out, cfg)

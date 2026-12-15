import numpy as np
import pytest
import torch
from PIL import Image

from mstg.data import save_csv
from mstg.loading import Pairs, cases, degrade, draw, loader, picture, tensor


def test_degradation():
    rng = np.random.default_rng(2)
    im = rng.integers(0, 256, (64, 64, 3), dtype="uint8")
    assert np.array_equal(im, degrade(im, [0] * 4, 7))
    assert np.array_equal(im, np.asarray(picture(tensor(im))))
    for _, _, d in cases([0.25, 0.5, 1]):
        assert np.array_equal(degrade(im, d, 1), degrade(im, d, 1))
    for _ in range(100):
        d = draw(rng, (0, 0, 1))
        assert (d >= 0).all() and (d <= 1).all() and np.count_nonzero(d) >= 2
    with pytest.raises(ValueError):
        degrade(im, [2] * 4, 1)


def test_pairs(tmp_path):
    rows = []
    for s in range(3):
        for a in range(0, 76, 15):
            p = f"{s}_{a}.png"
            Image.new("RGB", (64, 64), (a, 0, s)).save(tmp_path / p)
            rows.append(
                {
                    "subject_id": s,
                    "angle": a,
                    "split": "val",
                    "image_path": p,
                    "source_path": p,
                    "sha256": p,
                }
            )
    m = tmp_path / "m.csv"
    save_csv(m, rows)
    ds = Pairs(m, "val", 1, mixed=True)
    assert torch.equal(ds[3]["input"], Pairs(m, "val", 1, epoch=99, mixed=True)[3]["input"])
    batches = list(loader(ds, 2))
    assert len(batches) == 10
    for b in batches:
        a = b["angle"][0].item()
        assert b["angle"].eq(a).all()
        assert torch.allclose(
            b["targets"][0, :, 0, 0, 0], torch.arange(a - 15, -1, -15) / 127.5 - 1
        )
    assert len(Pairs(m, "val", 1, estimator=True)) == 18

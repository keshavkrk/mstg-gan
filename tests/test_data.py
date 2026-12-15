import pytest
from PIL import Image

from mstg.data import ANGLES, assign, inside, inventory, validate


@pytest.fixture
def raw(tmp_path):
    for i in range(1, 9):
        d = tmp_path / str(i)
        d.mkdir()
        for j, a in enumerate(ANGLES):
            name = [f"{a}.BMP", f"image{a}.JpEg", f"{a}.png"][j % 3]
            Image.new("RGB", (80, 70), (i * 20, a, 12)).save(d / name)
    return tmp_path


def test_manifest(raw):
    rows = inventory(raw)
    s = assign(rows, [6, 1, 1], 42)
    assert len(s) == 48 and s == assign(rows[::-1], [6, 1, 1], 42)[::-1]
    validate(s)
    s[0]["split"] = "other"
    with pytest.raises(ValueError, match="leakage"):
        validate(s)
    with pytest.raises(ValueError):
        inside(raw, "../bad")


def test_failures(raw):
    p = raw / "1/0.BMP"
    p.rename(raw / "1/other.txt")
    with pytest.raises(ValueError, match="Missing"):
        inventory(raw)
    p.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt"):
        inventory(raw)
    p.write_bytes((raw / "2/0.BMP").read_bytes())
    with pytest.raises(ValueError, match="Duplicate image"):
        inventory(raw)
    Image.new("RGB", (10, 10)).save(raw / "1/image0.png")
    with pytest.raises(ValueError, match="Duplicate angle"):
        inventory(raw)


def test_same_pixels_different_encoding(raw):
    with Image.open(raw / "1/0.BMP") as im:
        im.save(raw / "2/0.BMP", format="PNG")
    with pytest.raises(ValueError, match="Duplicate image across subjects"):
        inventory(raw)


def test_split_alias_and_repeated_crops(raw):
    rows = assign(inventory(raw), [6, 1, 1], 42)
    repeated = [dict(r, subject_id="01") if r["subject_id"] == "2" else r for r in rows]
    with pytest.raises(ValueError, match="aliased"):
        validate(repeated)
    rows[0]["crop_hash"] = rows[6]["crop_hash"] = "same"
    with pytest.raises(ValueError, match="Duplicate crop"):
        validate(rows)

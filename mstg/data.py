"""Strict TFD inventory and deterministic subject-level partitions."""

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ANGLES = tuple(range(0, 76, 15))
EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def fixture_ids() -> set[str]:
    return set(map(str, range(1, 9)))


def inside(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or Path(name).is_absolute():
        raise ValueError("Path outside dataset")
    return path


def inventory(root: Path, fixture=False) -> list[dict]:
    if not root.is_dir() or "noisepic" in {part.casefold() for part in root.resolve().parts}:
        raise ValueError("Select a paired TFD directory with subject folders")
    subjects = sorted(
        (d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")),
        key=lambda d: d.name,
    )
    if fixture:
        subjects = [d for d in subjects if d.name in fixture_ids()]
        if len(subjects) != 8:
            raise ValueError("Smoke requires subject folders 1 through 8")
    rows = []
    seen = set()
    pixels = {}
    for d in subjects:
        if not d.name.isdecimal() or int(d.name) in seen or d.is_symlink():
            raise ValueError(f"Expected unique numeric subject folders. Check {d.name}")
        seen.add(int(d.name))
        found = {}
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() not in EXTENSIONS or not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            m = re.fullmatch(r"(?:image)?(0|15|30|45|60|75)", p.stem, re.IGNORECASE)
            folder = p.parent.name if p.parent.parent == d else ""
            if p.parent == d and m:
                a = int(m[1])
            elif folder in map(str, ANGLES) and (not m or int(m[1]) == int(folder)):
                a = int(folder)
            else:
                raise ValueError(f"Unrecognized or conflicting angle {rel}")
            if a in found:
                raise ValueError(f"Duplicate angle {rel}")
            inside(root, rel)
            try:
                with Image.open(p) as im:
                    im.load()
                    w, h = im.size
                    mode = im.mode
                    # Different file formats or metadata can hide an identical RGB image.
                    key = (w, h, hashlib.sha256(im.convert("RGB").tobytes()).digest())
                    if pixels.setdefault(key, d.name) != d.name:
                        raise ValueError(f"Duplicate image across subjects at {rel}")
            except OSError as e:
                raise ValueError(f"Corrupt image {rel}") from e
            found[a] = {
                "subject_id": d.name,
                "angle": a,
                "source_path": rel,
                "width": w,
                "height": h,
                "mode": mode,
                "sha256": digest(p),
            }
        if set(found) != set(ANGLES):
            raise ValueError(f"Missing angles {sorted(set(ANGLES) - found.keys())} in {d.name}")
        rows.extend(found[a] for a in ANGLES)
    validate(rows)
    return rows


def validate(rows: list[dict]):
    groups = defaultdict(dict)
    hashes = set()
    aliases = {}
    crops = {}
    paths = set()
    if not rows:
        raise ValueError("Empty manifest")
    for r in rows:
        subj, a = str(r["subject_id"]), int(r["angle"])
        if not subj.isdecimal() or aliases.setdefault(int(subj), subj) != subj:
            raise ValueError("Invalid or aliased subject ID")
        if a in groups[subj]:
            raise ValueError("Duplicate view")
        groups[subj][a] = r.get("split", "")
        if r["sha256"] in hashes:
            raise ValueError(f"Duplicate image content at {r['source_path']}")
        hashes.add(r["sha256"])
        if "crop_hash" in r and crops.setdefault(r["crop_hash"], subj) != subj:
            raise ValueError("Duplicate crop across subjects")
        key = r.get("image_path", r["source_path"]).casefold()
        if key in paths:
            raise ValueError("Repeated image path")
        paths.add(key)
    for angles in groups.values():
        if set(angles) != set(ANGLES):
            raise ValueError("Incomplete manifest")
        if len(set(angles.values())) != 1:
            raise ValueError("Split leakage")
        if "split" in rows[0] and angles[0] not in {"train", "val", "test"}:
            raise ValueError("Invalid split name")


def assign(
    rows: list[dict], counts: list[int], seed: int, official: Path | None = None
) -> list[dict]:
    validate(rows)
    ids = sorted({r["subject_id"] for r in rows})
    train, val, test = counts
    if min(counts) < 1 or sum(counts) != len(ids):
        raise ValueError(
            f"{len(ids)} subjects, requested {counts}. Verify provenance and split sizes."
        )
    keep = official.read_text().split() if official else []
    if official and (len(set(keep)) != test or len(keep) != test or not set(keep) <= set(ids)):
        raise ValueError("Invalid official test IDs")
    rest = sorted(set(ids) - set(keep))
    random.Random(seed).shuffle(rest)
    parts = dict(zip(rest + keep, ["train"] * train + ["val"] * val + ["test"] * test, strict=True))
    return [dict(r, split=parts[r["subject_id"]], seed=seed) for r in rows]


def inspect(root: Path, out: Path, fixture=False):
    out.mkdir(exist_ok=True, parents=True)
    try:
        rows = inventory(root, fixture)
    except ValueError as exc:
        (out / "inventory_error.txt").write_text(str(exc), encoding="utf8")
        raise
    save_csv(out / "inventory.csv", rows)
    (out / "inventory_summary.json").write_text(
        json.dumps(
            {
                "subjects": len(rows) // 6,
                "images": len(rows),
                "inventory_sha256": digest(out / "inventory.csv"),
            }
        )
    )
    print(
        json.dumps(
            {
                "subjects": len(rows) // 6,
                "images": len(rows),
                "sizes": Counter(f"{r['width']}x{r['height']} {r['mode']}" for r in rows),
            }
        )
    )
    return rows

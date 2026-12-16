"""Review-first spatial alignment. Never rotate pitch or guess a primary face."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .data import assign, digest, inside, inspect, read_csv, save_csv, validate


def square(im: Image.Image, box: tuple[int, int, int], size: int) -> Image.Image:
    x, y, s = box
    if (
        s < 8
        or s > max(im.size) * 2
        or not (0 <= x + s / 2 < im.width and 0 <= y + s / 2 < im.height)
    ):
        raise ValueError("Crop center or size outside image")
    return (
        im.convert("RGB").crop((x, y, x + s, y + s)).resize((size, size), Image.Resampling.LANCZOS)
    )


def detect(im, detector):
    gray = cv2.equalizeHist(cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2GRAY))
    boxes, _, scores = detector.detectMultiScale3(
        gray, 1.1, 5, minSize=(40, 40), outputRejectLevels=True
    )
    if len(boxes) != 1:
        return None, "", "multiple" if len(boxes) else "undetected"
    x, y, w, h = map(int, boxes[0])
    side = round(max(w, h) * 1.4)
    return (x + (w - side) // 2, y + (h - side) // 2, side), round(float(scores[0]), 4), "detected"


def propose(root, rows):
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    review = []
    for start in range(0, len(rows), 6):
        anchors = []
        for r in rows[start : start + 6]:
            with Image.open(root / r["source_path"]) as im:
                box, score, reason = detect(im, detector)
                if box and r["angle"] <= 30:
                    anchors.append(box)
                if not box:
                    w, h = im.size
                    if anchors and reason == "undetected":
                        box = tuple(np.median(anchors, axis=0).astype(int))
                        reason += ":anchor"
                    else:
                        box = ((w - min(w, h)) // 2, (h - min(w, h)) // 2, min(w, h))
                        reason += ":center"
                review.append(
                    {
                        "source_path": r["source_path"],
                        "sha256": r["sha256"],
                        "x": box[0],
                        "y": box[1],
                        "side": box[2],
                        "score": score,
                        "reason": reason,
                        "action": "pending",
                    }
                )
    return review


def coords(r):
    return tuple(int(r[k]) for k in ("x", "y", "side"))


def prepare(root: Path, out: Path, cfg: dict, approve=False, preview=False):
    """Generate proposals, show source boxes + crops, require explicit review before use."""
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep output outside raw data")
    rows = inspect(root, out, cfg["fixture"])
    if len(rows) // 6 != cfg.get("source_subjects", sum(cfg["counts"])):
        raise ValueError(
            f"Found {len(rows) // 6} subjects but the requested split needs {sum(cfg['counts'])}. Verify the paired root and provenance before cropping."
        )
    path = out / "review.csv"
    if not path.exists():
        save_csv(path, propose(root, rows))
        preview = True
    review = read_csv(path)
    expected = {"source_path", "sha256", "x", "y", "side", "score", "reason", "action"}
    if any(set(c) != expected or None in c.values() for c in review):
        raise ValueError("Invalid review columns. Only edit box coordinates and action.")
    if [(r["source_path"], r["sha256"]) for r in rows] != [
        (r["source_path"], r["sha256"]) for r in review
    ]:
        raise ValueError("Review does not match inventory. Use a fresh output directory.")
    rejected = set()
    for r, c in zip(rows, review):
        if c["action"] not in ("pending", "accept", "manual", "exclude"):
            raise ValueError("Invalid review action")
        if c["action"] == "exclude":
            rejected.add(r["subject_id"])
        r.update(c)
    if preview or not approve and not (out / "approval.json").exists():
        for start in range(0, len(rows), 48):
            sheet = Image.new("RGB", (6 * 248, 8 * 120), "white")
            draw = ImageDraw.Draw(sheet)
            for i, r in enumerate(rows[start : start + 48]):
                x, y, s = coords(r)
                with Image.open(root / r["source_path"]) as im:
                    rgb = im.convert("RGB")
                    crop = square(rgb, (x, y, s), 112)
                    ImageDraw.Draw(rgb).rectangle((x, y, x + s, y + s), outline="red", width=4)
                    rgb.thumbnail((130, 100))
                    u, v = i % 6 * 248, i // 6 * 120
                    sheet.paste(rgb, (u, v))
                    sheet.paste(crop, (u + 132, v))
                    draw.text(
                        (u, v + 99), f"{r['subject_id']}/{r['angle']} {r['reason']}", fill="black"
                    )
            sheet.save(out / f"review_{start // 48:03}.png")
        print("Inspect review_*.png and edit review.csv before --approve-crops")
        return None
    record = out / "approval.json"
    signature = {
        "review": digest(path),
        "size": cfg["size"],
        "seed": cfg["seed"],
        "counts": cfg["counts"],
        "official": digest(Path(cfg["official"])) if cfg.get("official") else None,
    }
    if record.exists():
        if json.loads(record.read_text()) != signature:
            raise ValueError("Changed review/config. Use a new output directory.")
    elif not approve:
        raise ValueError("Review required")
    failed = [
        {"subject_id": r["subject_id"], "reason": r["reason"]}
        for r in rows
        if r["action"] == "exclude"
    ]
    if failed:
        save_csv(out / "excluded.csv", failed)
    kept = [r for r in rows if r["subject_id"] not in rejected]
    remaining = {"source": len(rows) // 6, "excluded": len(rejected), "remaining": len(kept) // 6}
    (out / "remaining.json").write_text(json.dumps(remaining))
    if remaining["remaining"] != sum(cfg["counts"]):
        raise ValueError(
            "Exclusions changed counts. Review remaining.json and approve a revised split."
        )
    if not cfg["fixture"] and any(r["action"] == "pending" for r in kept):
        raise ValueError("Resolve pending reviews before approval")
    result = assign(
        kept, cfg["counts"], cfg["seed"], Path(cfg["official"]) if cfg.get("official") else None
    )
    manifest = out / "manifest.csv"
    if record.exists():
        if digest(manifest) != (out / "manifest.sha256").read_text():
            raise ValueError("Manifest changed")
        saved = read_csv(manifest)
        validate(saved)
        if len(saved) != len(result):
            raise ValueError("Manifest subject count changed")
        for row, source in zip(saved, result, strict=True):
            source["image_path"] = f"crops/{source['subject_id']}/{source['angle']}.png"
            if source["action"] == "pending":
                source["action"] = "reviewed"
            if any(row.get(k) != str(v) for k, v in source.items()):
                raise ValueError("Manifest disagrees with reviewed sources or expected split")
        if any(digest(inside(out, r["image_path"])) != r["crop_hash"] for r in saved):
            raise ValueError("Changed crops")
        return manifest
    for r in result:
        r["image_path"] = f"crops/{r['subject_id']}/{r['angle']}.png"
        if r["action"] == "pending":
            r["action"] = "reviewed"
        p = inside(out, r["image_path"])
        p.parent.mkdir(exist_ok=True, parents=True)
        with Image.open(root / r["source_path"]) as im:
            square(im, coords(r), cfg["size"]).save(p)
        r["crop_hash"] = digest(p)
    validate(result)
    save_csv(manifest, result)
    (out / "manifest.sha256").write_text(digest(manifest))
    record.write_text(json.dumps(signature))
    return manifest

"""Dataset selection, portable approved manifests and checkpoint identity."""

import hashlib
import json
from pathlib import Path

from PIL import Image

from .data import assign, digest, inside, read_csv, validate

PROFILES = {"original927": [720, 80, 127], "available472": [378, 47, 47], "fixture8": [6, 1, 1]}


def profile(cfg):
    for name, counts in PROFILES.items():
        if cfg["counts"] == counts:
            return name
    return "reviewed-custom"


def select(cfg, dataset=None, texture=None, fgdb=None):
    if dataset:
        if cfg["fixture"] and dataset != "fixture8":
            raise ValueError("Do not repurpose fixture configurations")
        cfg["counts"] = PROFILES[dataset].copy()
        if dataset == "fixture8" and not cfg["fixture"]:
            cfg.update(fixture=True, benchmark_only=True)
    if texture:
        cfg["model"]["mode"] = texture
    if (fgdb or cfg.get("fgdb", "equation5")) != "equation5" or cfg.get(
        "fgdb", "equation5"
    ) != "equation5":
        raise ValueError("Only Eq. 5 FGDB is supported")
    if (profile(cfg) == "fixture8") != cfg["fixture"]:
        raise ValueError("The eight-subject dataset requires a restricted profile")
    return cfg


def contract(cfg, phase):
    return {
        "dataset": profile(cfg),
        "counts": cfg["counts"],
        "seed": cfg["seed"],
        "model": cfg["model"],
        "fgdb": cfg.get("fgdb", "equation5"),
        "condition": cfg["phases"][phase].get("condition", False),
        "size": cfg["size"],
        "fixture": cfg["fixture"],
        "smoke": cfg["smoke"],
        "training_profile": cfg["workflow"],
    }


def verify_portable(folder, cfg, approved):
    """Trust a lead-approved manifest digest supplied independently of the copied tree."""
    manifest = inside(folder, "manifest.csv")
    if not approved or digest(manifest) != approved.lower():
        raise ValueError("Expected the independently approved manifest SHA-256")
    rows = read_csv(manifest)
    validate(rows)
    expected = assign(
        rows, cfg["counts"], cfg["seed"], Path(cfg["official"]) if cfg.get("official") else None
    )
    if cfg["fixture"] and {r["subject_id"] for r in rows} != set(map(str, range(1, 9))):
        raise ValueError("Incorrect fixture IDs")
    pixels = {}
    for r, e in zip(rows, expected, strict=True):
        if r["split"] != e["split"] or r["seed"] != str(e["seed"]):
            raise ValueError("Unexpected split or seed")
        if r["action"] not in ("reviewed", "manual", "accept"):
            raise ValueError("Unapproved crop")
        if r["image_path"] != f"crops/{r['subject_id']}/{int(r['angle'])}.png":
            raise ValueError("Noncanonical crop path")
        path = inside(folder, r["image_path"])
        if digest(path) != r["crop_hash"]:
            raise ValueError("Changed crops")
        with Image.open(path) as im:
            if im.mode != "RGB" or im.size != (cfg["size"], cfg["size"]) or im.format != "PNG":
                raise ValueError("Expected a correctly sized RGB PNG")
            key = hashlib.sha256(im.tobytes()).digest()
            if pixels.setdefault(key, r["subject_id"]) != r["subject_id"]:
                raise ValueError("Duplicate decoded crop across subjects")
    return manifest


def summary(manifest, cfg):
    sha = digest(manifest)
    verify_portable(manifest.parent, cfg, sha)
    result = {
        "profile": profile(cfg),
        "subjects": cfg["counts"],
        "images": [6 * v for v in cfg["counts"]],
        "seed": cfg["seed"],
        "size": cfg["size"],
        "manifest": sha,
    }
    (manifest.parent / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return sha


def authorize(cfg, command, approved, allow):
    if command not in ("run", "phase"):
        return
    if cfg["fixture"] or sum(cfg["counts"]) <= 8:
        if not (
            cfg["device"] == "cpu"
            and cfg["max_batches"]
            and cfg.get("epochs_override") == 1
            and not cfg.get("benchmark_only")
        ):
            raise ValueError("Restricted fixture cannot start production")
    elif not (approved and allow):
        raise ValueError(
            "Full training requires --approved-manifest SHA256 and --authorize-training"
        )

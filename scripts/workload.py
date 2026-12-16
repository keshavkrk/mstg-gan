"""Count windows from length-bucketed batches. Timings require operator measurements."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from mstg.config import load
from mstg.data import ANGLES
from mstg.profiles import select


def phase_counts(cfg, name):
    spec = cfg["phases"][name]
    train, val, _ = cfg["counts"]
    epochs = cfg.get("epochs_override", spec["epochs"])
    batch = cfg.get("batch_override", spec["batch"])
    acc = cfg["accumulate"]
    angles = ANGLES if name == "estimator" else ANGLES[1:]
    freq = Counter(0 if name == "estimator" else min(a // 15, spec.get("cap", 5)) for a in angles)

    def batches(n):
        return sum(math.ceil(n * k / batch) for k in freq.values())

    count = batches(train)
    windows = math.ceil(count / acc)
    total = windows * epochs
    passes = 1 if name == "estimator" else 2
    return {
        "phase": name,
        "epochs": epochs,
        "batch": batch,
        "accumulation": acc,
        "examples_epoch": train * len(angles),
        "lengths_epoch": {l: train * k for l, k in freq.items()},
        "batches_epoch": count,
        "partial_batches": sum(train * k % batch != 0 for k in freq.values()),
        "last_window_batches": (count - 1) % acc + 1,
        "windows_epoch": windows,
        "windows": total,
        "content_only_windows": windows * spec.get("content_epochs", 0),
        "validation_passes_epoch": passes,
        "validation_batches_epoch": batches(val) * passes,
        "validation_images_epoch": val * len(angles) * passes,
        "latest_writes": total // cfg["save_every"] + epochs,
        "best_writes_range": [1, epochs],
    }


def estimate(row, rates):
    rate = rates[row["phase"]]
    content = row["content_only_windows"]
    train = (row["windows"] - content) / rate["windows_s"]
    if content:
        train += content / rate["content_windows_s"]
    val = row["epochs"] * rate["validation_s_epoch"]
    io = [(row["latest_writes"] + best) * rate["checkpoint_s"] for best in row["best_writes_range"]]
    return {
        "training_s": train,
        "validation_s": val,
        "checkpoint_s_range": io,
        "total_s_range": [train + val + t for t in io],
    }


def workload(profile, rates=None):
    result = {"profile": profile}
    for label, path in (("core", "a4000"), ("optional", "ablation")):
        cfg = select(load(Path(f"configs/{path}.yaml")), profile)
        rows = [phase_counts(cfg, name) for name in cfg["workflow"]]
        section = {
            "phases": rows,
            "epochs": sum(r["epochs"] for r in rows),
            "windows": sum(r["windows"] for r in rows),
        }
        if rates is not None and (label == "core" or label in rates):
            for r in rows:
                r.update(estimate(r, rates[label]))
            section["total_s_range"] = [sum(r["total_s_range"][i] for r in rows) for i in range(2)]
        result[label] = section
    if rates is not None:
        result["overhead_s"] = {
            k: rates[k]
            for k in ("qualification_s", "evaluation_s", "ablation_evaluation_s")
            if k in rates
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=["original927", "available472"], required=True)
    p.add_argument("--rates", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rates = json.loads(args.rates.read_text(encoding="utf-8-sig")) if args.rates else None
    if rates:
        for group in ("core", "optional"):
            for values in rates.get(group, {}).values():
                for key, val in values.items():
                    if not math.isfinite(val) or val < 0 or (key.endswith("windows_s") and not val):
                        p.error(f"Invalid rate {key}")
    result = json.dumps(workload(args.profile, rates), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(result)
    print(result)

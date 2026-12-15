from pathlib import Path

import yaml


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and k in a:
            merge(a[k], v)
        else:
            a[k] = v
    return a


def load(path: Path):
    data = yaml.safe_load(path.read_text(encoding="utf8"))
    if "extends" in data:
        data = merge(load(path.parent / data.pop("extends")), data)
    if data["size"] < 64 or data["size"] % 8:
        raise ValueError("Image size must be >=64, divisible by 8")
    if (
        data["fixture"]
        and not data["smoke"]
        and not data.get("benchmark_only")
        and not (
            data["device"] == "cpu" and data["max_batches"] and data.get("epochs_override") == 1
        )
    ):
        raise ValueError("Fixture is restricted to short development runs")
    if data["accumulate"] < 1 or data["cache"] < 0:
        raise ValueError("Invalid accumulation or cache")
    if not 0 < data["confidence"] <= 1 or not data["temperature"] > 0 or not data["epsilon"] > 0:
        raise ValueError("Invalid landmark threshold, temperature or pose stabilizer")
    if set(data["loss"]) != {"content", "identity", "pose", "adv"} or not all(
        x > 0 for x in (*data["loss"].values(), data["lm"], data["deg"])
    ):
        raise ValueError("All research loss coefficients must be present and positive")
    if (
        not data["layers"]
        or sorted(set(data["layers"])) != data["layers"]
        or len(data["layers"]) != len(data["pose_weights"])
        or not all(w > 0 for w in data["pose_weights"])
    ):
        raise ValueError("Expected sorted distinct VGG layers with positive weights")
    if not data["fixture"] and (data["max_batches"] or data["validation_batches"]):
        raise ValueError("Use benchmark for restricted full-model runs")
    if data["device"] == "cpu" and data["amp"]:
        raise ValueError("AMP requires CUDA")
    return data

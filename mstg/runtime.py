"""Reproducibility, checkpoint I/O and offline logging."""

import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

from .loading import picture


def seed(cfg):
    n = cfg["seed"]
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    torch.set_num_threads(cfg["threads"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def environment(device):
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        rev = None
    driver = None
    if device == "cuda":
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            driver = "unavailable"
    import hashlib

    code = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        code.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "vision": str(torchvision.__version__),
        "cuda": torch.version.cuda,
        "driver": driver,
        "total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / 2**20)
        if device == "cuda"
        else None,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "revision": rev,
        "source": code.hexdigest(),
    }


def save(path, state):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read(path):
    """Local trusted training checkpoints only. Contains Python and NumPy RNG states."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing {path}. Complete the parent phase first.")
    return torch.load(path, map_location="cpu", weights_only=False)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def memory(device):
    if device != "cuda":
        return {}
    return {
        "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
    }


def strip(path, images):
    tiles = [picture(t) for t in images]
    w, h = tiles[0].size
    canvas = Image.new("RGB", (len(tiles) * w, h))
    for j, t in enumerate(tiles):
        canvas.paste(t, (j * w, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


class Log:
    def __init__(self, path):
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(str(path / "events"))
        self.path = path
        self.start = time.monotonic()

    def record(self, step, data, show=True):
        record = dict(
            step=step,
            elapsed_s=round(time.monotonic() - self.start, 2),
            **{k: float(v) for k, v in data.items()},
        )
        for key, val in record.items():
            self.writer.add_scalar(key, val, step)
        with (self.path / "log.jsonl").open("a") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        if show:
            print(
                self.path.name,
                " ".join(
                    f"{k}={v:.5g}" for k, v in record.items() if not k.startswith("weighted_")
                ),
                flush=True,
            )

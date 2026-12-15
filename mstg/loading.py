"""RGB data, input-only synthetic degradation and deterministic length buckets."""

import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import inside, read_csv, validate

KINDS = ("blur", "noise", "resolution", "jpeg")


def sample_seed(*items) -> int:
    return int.from_bytes(hashlib.sha256(str(items).encode()).digest()[:8], "little") % (2**63)


def draw(rng, mix=(0.25, 0.40, 0.35)):
    mode = rng.choice(3, p=mix)
    d = np.zeros(4, dtype=np.float32)
    if mode:
        n = 1 if mode == 1 else rng.integers(2, 5)
        d[rng.choice(4, n, replace=False)] = rng.uniform(1e-6, 1, n)
    return d


def cases(levels):
    yield "clean", 0, np.zeros(4, np.float32)
    for level in levels:
        for name, v in zip((*KINDS, "mixed"), [*np.eye(4), np.ones(4)]):
            yield name, level, (level * v).astype(np.float32)


def degrade(rgb: np.ndarray, d, seed: int) -> np.ndarray:
    d = np.asarray(d)
    if d.shape != (4,) or not ((d >= 0) & (d <= 1)).all():
        raise ValueError("Expected four severities in [0,1]")
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB")
    b, n, r, c = map(float, d)
    x = rgb.copy()
    h, w = x.shape[:2]
    if b:
        x = cv2.GaussianBlur(x, (0, 0), 3 * b)
    if r:
        shape = tuple(max(1, round(k / (1 + 7 * r))) for k in (w, h))
        x = cv2.resize(
            cv2.resize(x, shape, interpolation=cv2.INTER_AREA),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
    if n:
        x = (
            np.clip(x + np.random.default_rng(seed).normal(0, 25 * n, x.shape), 0, 255)
            .round()
            .astype("uint8")
        )
    if c:
        ok, data = cv2.imencode(".jpg", x[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(95 - 75 * c)])
        if not ok:
            raise ValueError("JPEG encoding failed")
        x = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return x


def tensor(rgb):
    return torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float() / 127.5 - 1


def picture(t):
    return Image.fromarray(
        ((t.detach().float().cpu() + 1) * 127.5)
        .clamp(0, 255)
        .round()
        .byte()
        .permute(1, 2, 0)
        .numpy()
    )


class Pairs(Dataset):
    def __init__(
        self,
        manifest: Path,
        split: str,
        seed: int,
        epoch=0,
        cap=5,
        mixed=False,
        estimator=False,
        mix=(0.25, 0.4, 0.35),
    ):
        rows = read_csv(manifest)
        validate(rows)
        self.paths = {
            (r["subject_id"], int(r["angle"])): inside(manifest.parent, r["image_path"])
            for r in rows
            if r["split"] == split
        }
        self.keys = sorted(k for k in self.paths if estimator or k[1])
        if not self.keys:
            raise ValueError("Empty split")
        self.salt = (seed, split, epoch if split == "train" else 0)
        self.lengths = [0 if estimator else min(a // 15, cap) for _, a in self.keys]
        self.mix = mix if mixed else None

    def __len__(self):
        return len(self.keys)

    def image(self, key):
        with Image.open(self.paths[key]) as im:
            return np.array(im.convert("RGB"))

    def __getitem__(self, i):
        subject, a = self.keys[i]
        rgb = self.image((subject, a))
        seed = sample_seed(*self.salt, subject, a)
        d = draw(np.random.default_rng(seed), self.mix) if self.mix else np.zeros(4, np.float32)
        x = tensor(degrade(rgb, d, seed))
        targets = [tensor(self.image((subject, a - 15 * j))) for j in range(1, self.lengths[i] + 1)]
        return {
            "input": x,
            "clean_input": tensor(rgb),
            "angle": a,
            "subject_id": subject,
            "degradation": torch.tensor(d),
            "targets": torch.stack(targets) if targets else x.new_empty(0, *x.shape),
            "seed": seed,
        }


def loader(ds: Pairs, batch: int, workers=0, cuda=False, shuffle=True):
    groups = defaultdict(list)
    for i, l in enumerate(ds.lengths):
        groups[l].append(i)
    rng = np.random.default_rng(sample_seed(*ds.salt))
    batches = []
    for indices in groups.values():
        if shuffle:
            rng.shuffle(indices)
        batches.extend(indices[j : j + batch] for j in range(0, len(indices), batch))
    if shuffle:
        rng.shuffle(batches)
    return DataLoader(
        ds,
        batch_sampler=batches,
        num_workers=workers,
        pin_memory=cuda,
        generator=torch.Generator().manual_seed(sample_seed(*ds.salt)),
    )

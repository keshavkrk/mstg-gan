"""Paired evaluation only. No gallery, external matching or test-based selection."""

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

from .data import digest, save_csv
from .features import FILES, Features
from .inference import Predictor
from .loading import KINDS, Pairs, cases, degrade, picture, sample_seed, tensor
from .losses import points, reliable
from .models import resize
from .runtime import environment, memory, strip, sync


def pixel_metrics(y, t):
    a, b = [np.asarray(picture(x)) for x in (y, t)]
    mse = np.mean((a.astype(np.float64) - b) ** 2)
    hist = np.histogram2d(a.ravel(), b.ravel(), bins=64, range=[[0, 256], [0, 256]])[0]
    p = hist / hist.sum()
    denom = p.sum(1)[:, None] * p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log2(p[nz] / denom[nz])).sum()
    return {
        "psnr": 10 * np.log10(255**2 / mse) if mse else float("inf"),
        "ssim": structural_similarity(a, b, data_range=255, channel_axis=2),
        "mi": mi,
    }


class Metrics:
    def __init__(self, cfg):
        self.cfg = cfg
        if cfg["smoke"]:
            return
        import lpips
        import onnxruntime

        root = Path(cfg["weights"])
        self.features = Features(cfg, ["landmarks"]).to(cfg["device"])
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = cfg["threads"]
        self.cached = None
        self.arc = onnxruntime.InferenceSession(
            str(root / FILES["arc"]), sess_options=options, providers=["CPUExecutionProvider"]
        )
        # Suppress implicit torchvision download. Strictly populate every trunk slice before use.
        self.metric = lpips.LPIPS(net="alex", version="0.1", pnet_rand=True, verbose=False)
        state = torch.load(root / FILES["lpips"], map_location="cpu", weights_only=True)
        for part in self.metric.net.children():
            part.load_state_dict({k: state["features." + k] for k in part.state_dict()})
        self.metric.to(cfg["device"]).eval().requires_grad_(False)

    def embedding(self, x):
        pixels = resize(x, (112, 112)).contiguous().cpu().numpy()
        return torch.from_numpy(self.arc.run(None, {self.arc.get_inputs()[0].name: pixels})[0])

    @torch.no_grad()
    def __call__(self, y, t, key=None):
        result = pixel_metrics(y[0], t[0])
        if self.cfg["smoke"]:
            return result
        if key is None or self.cached is None or self.cached[0] != key:
            self.cached = key, self.embedding(t), self.features.heat(t)
        _, embedding, reference = self.cached
        cosine = F.cosine_similarity(self.embedding(y).double(), embedding.double()).clamp(-1, 1)
        heat = torch.cat((self.features.heat(y), reference))
        coords = points(heat, self.cfg["temperature"])
        valid = reliable(heat, self.cfg["confidence"])
        matched = valid.all(0)
        distances = (coords[0] - coords[1]).norm(dim=1)
        result.update(
            lpips=self.metric(y, t).item(),
            arc_deg=torch.rad2deg(cosine.acos()).item(),
            coverage=matched.float().mean().item(),
            joint_coverage=matched.float().mean().item(),
            generated_coverage=valid[0].float().mean().item(),
            target_coverage=valid[1].float().mean().item(),
            lmd=distances[matched].mean().item() if matched.any() else float("nan"),
        )
        return result


def summarize(rows, path, cfg):
    keys = (
        ("psnr", "ssim", "mi", "latency_ms")
        if cfg["smoke"]
        else (
            "psnr",
            "ssim",
            "mi",
            "latency_ms",
            "lpips",
            "arc_deg",
            "lmd",
            "coverage",
            "joint_coverage",
            "generated_coverage",
            "target_coverage",
        )
    )
    groups = defaultdict(list)
    for r in rows:
        groups[r["phase"], r["angle"], r["type"], r["level"]].append(r)
    table = []
    for (phase, angle, kind, level), rs in groups.items():
        for key in keys:
            values = np.array([r[key] for r in rs])
            valid = values[np.isfinite(values)]
            table.append(
                {
                    "phase": phase,
                    "angle": angle,
                    "type": kind,
                    "level": level,
                    "metric": key,
                    "count": len(valid),
                    "invalid": len(rs) - len(valid),
                    "mean": valid.mean() if len(valid) else "",
                    "std": valid.std() if len(valid) else "",
                }
            )
    save_csv(path / "aggregate.csv", table)
    paired = []
    by_case = defaultdict(dict)
    for r in rows:
        by_case[r["subject_id"], r["angle"], r["type"], r["level"]][r["phase"]] = r
    for left, right in [("M1", "M2"), ("M2", "M3"), ("M2", "M4"), ("M3", "M5")]:
        a, b = cfg["matrix"][left], cfg["matrix"][right]
        for clean in (True, False):
            for key in keys:
                diffs = defaultdict(list)
                for (s, _, kind, _), c in by_case.items():
                    if (kind == "clean") != clean or a not in c or b not in c:
                        continue
                    val = c[b][key] - c[a][key]
                    if np.isfinite(val):
                        diffs[s].append(val)
                if not diffs:
                    continue
                x = np.array([np.mean(v) for v in diffs.values()])
                rng = np.random.default_rng(cfg["seed"])
                ci = (
                    np.quantile(rng.choice(x, (cfg["bootstrap"], len(x))).mean(1), [0.025, 0.975])
                    if len(x) > 1
                    else ["", ""]
                )
                paired.append(
                    {
                        "delta": f"{right}-{left}",
                        "subset": "clean" if clean else "degraded",
                        "metric": key,
                        "subjects": len(x),
                        "mean": x.mean(),
                        "low": ci[0],
                        "high": ci[1],
                    }
                )
    if paired:
        save_csv(path / "paired.csv", paired)


@torch.inference_mode()
def evaluate(cfg, manifest, out, paths, hashes):
    device = cfg["device"]
    ds = Pairs(manifest, "test", cfg["seed"])
    folder = out / "metrics"
    folder.mkdir(exist_ok=True, parents=True)
    metrics = Metrics(cfg)
    rows = []
    report = {
        "config": cfg,
        "environment": environment(device),
        "manifest": digest(manifest),
        "weights": hashes,
        "models": {},
    }
    for path in paths:
        net = Predictor(path, device)
        if (
            net.manifest != report["manifest"]
            or net.weights != hashes
            or any(net.cfg[k] != cfg[k] for k in ("model", "size", "smoke", "counts", "seed"))
            or net.cfg.get("fgdb", "equation5") != cfg.get("fgdb", "equation5")
        ):
            raise ValueError("Incompatible evaluation manifest or feature profile")
        print("Evaluating", net.phase, flush=True)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        warmed = set()
        for i, (subject, a) in enumerate(ds.keys):
            rgb = ds.image((subject, a))
            target = tensor(ds.image((subject, 0)))[None].to(device)
            for name, level, d in cases(cfg["levels"]):
                seed = sample_seed(cfg["seed"], subject, a, name, level)
                x = tensor(degrade(rgb, d, seed))[None].to(device)
                if a not in warmed:
                    net.model(x, a // 15)
                    warmed.add(a)
                sync(device)
                start = time.perf_counter()
                ys, estimate = net.model(x, a // 15)
                sync(device)
                latency = (time.perf_counter() - start) * 1000
                if not torch.isfinite(ys[-1]).all():
                    raise FloatingPointError("Nonfinite prediction")
                row = dict(
                    phase=net.phase,
                    subject_id=subject,
                    angle=a,
                    stages=len(ys),
                    type=name,
                    level=level,
                    seed=seed,
                    **dict(zip(KINDS, d)),
                    latency_ms=latency,
                    **metrics(ys[-1], target, subject),
                )
                row.update(
                    {
                        "estimated_" + k: v
                        for k, v in zip(
                            KINDS, estimate[0].tolist() if estimate is not None else [""] * 4
                        )
                    }
                )
                rows.append(row)
                if i < 5 and name in ("clean", "mixed"):
                    strip(
                        folder / "comparisons" / f"{net.phase}_{a}_{name}_{level}.png",
                        [x[0], *[y[0] for y in ys], target[0]],
                    )
        report["models"][net.phase] = dict(
            checkpoint=digest(path),
            parameters=sum(p.numel() for p in net.model.parameters()),
            **memory(device),
        )
        save_csv(folder / "per_image.csv", rows)
        (folder / "run.json").write_text(json.dumps(report, indent=2))
        summarize(rows, folder, cfg)
    print("Saved", len(rows), "rows under", folder)

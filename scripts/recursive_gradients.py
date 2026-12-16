"""Bounded FP32 diagnostics only. No updates, training checkpoints or image exports."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import torch
from torch import nn

from mstg.config import load
from mstg.crops import prepare
from mstg.data import digest
from mstg.features import Features
from mstg.loading import Pairs
from mstg.losses import content, objective
from mstg.models import MSTG, Discriminator
from mstg.resources import verify
from mstg.runtime import environment

MODES = ("local_stats", "qco_v1")


def group(key):
    parts = key.split(".")
    if parts[0] == "decoder":
        return f"{parts[2]}{int(parts[1]) + 1}"
    return parts[0]


def norm(x):
    # FP32 norm reductions underflow for early-stage derivatives.
    return x.detach().double().norm().item()


def stats(grads):
    """Vector norm and coverage over individual gradient elements and tensors."""
    flat = torch.cat([g.detach().reshape(-1) for g in grads])
    finite = torch.isfinite(flat)
    bad = int((~finite).sum())
    return {
        "l2": None if bad else norm(flat),
        "elements": flat.numel(),
        "nonfinite": bad,
        "nonzero": int((finite & (flat != 0)).sum()),
        "above_eps": int((finite & (flat.abs() > 1e-8)).sum()),
        "tensors": len(grads),
        "zero_tensors": sum(int(g.count_nonzero() == 0) for g in grads),
    }


def ratio(a, b):
    return a / b if a is not None and b else None


def report(names, grads, depth):
    groups = defaultdict(list)
    for key, g in zip(names, grads, strict=True):
        groups[group(key)].append(g)
    signals = [stats(groups[k]) for k in ["input", *[f"y{i + 1}" for i in range(depth)]]]
    params = {k: v for k, v in groups.items() if k not in ("input", "y1", "y2", "y3", "y4", "y5")}
    for family in ("fgdb", "up", "condition"):
        members = [g for k, gs in groups.items() if k.startswith(family) for g in gs]
        if members:
            params[family] = members
    params["common"] = [
        g
        for key, g in zip(names, grads, strict=True)
        if key.startswith(("encoder.", "decoder.", "dgg.", "output.")) and ".condition." not in key
    ]
    return {
        "signals": signals,
        "earlier_over_later": [ratio(a["l2"], b["l2"]) for a, b in pairwise(signals)],
        "parameters": {k: stats(v) for k, v in params.items()},
    }


def targets(model, x, ys):
    return {
        "input": x,
        **{f"y{i + 1}": y for i, y in enumerate(ys)},
        **dict(model.stg.named_parameters()),
    }


def saturation(ys):
    return [
        {
            "max_abs": float(y.detach().abs().max()),
            "min_tanh_slope": float((1 - y.detach().square()).min()),
            "abs_ge_099": int((y.detach().abs() >= 0.99).sum()),
        }
        for y in ys
    ]


def original(cfg, mode, image, align=False):
    """Reproduce probe_fstmm.recursive initialization, recording all stage adjoints."""
    torch.manual_seed(cfg["seed"])
    net = MSTG(dict(cfg["model"], mode=mode), condition=True, recompute=True).to(image.device)
    if align:
        # Extra control: identical seeds alone do not match layers created after FSTMM.
        torch.manual_seed(cfg["seed"])
        ref = MSTG(dict(cfg["model"], mode="local_stats"), condition=True)
        with torch.no_grad():
            for key, p in net.named_parameters():
                if not key.startswith("stg.fstmm."):
                    p.copy_(ref.get_parameter(key))
        del ref
    x = image.clone().requires_grad_()
    traces = defaultdict(list)
    handles = []

    def observe(name):
        def hook(module, args, output):
            record = {}
            traces[name].append(record)
            for key, tensor in (("in", args[0]), ("out", output)):
                tensor.register_hook(lambda g, k=key: record.__setitem__(k, norm(g)))

        return hook

    for name, layer in net.stg.fstmm.named_modules():
        if isinstance(layer, nn.GroupNorm):
            handles.append(layer.register_forward_hook(observe(name)))
    ys, _ = net(x, 5)
    for h in handles:
        h.remove()
    for y in ys:
        y.retain_grad()
    loss = ys[-1].float().square().mean()
    loss.backward()
    leaves = targets(net, x, ys)
    result = report(leaves, [v.grad for v in leaves.values()], 5)
    result.update(loss=loss.item(), saturation=saturation(ys), normalization=traces)
    return result


def stage_loss(outputs, batch, disc, features, cfg, index):
    """Exact per-stage baseline loss. Keep the previous generated pose negative live."""
    previous = outputs[index - 1] if index else batch["input"]
    part = dict(
        batch,
        input=previous,
        angle=[int(a) - 15 * index for a in batch["angle"]],
        targets=batch["targets"][:, index : index + 1],
    )
    return objective([outputs[index]], None, part, disc, features, cfg, cfg["loss"])[0]


def measure(net, batch, disc, features, cfg):
    """One supervised trajectory. Sum vectors before taking norms for each prefix."""
    x = batch["input"].clone().requires_grad_()
    batch = dict(batch, input=x)
    ys, _ = net(x, 5)
    result = {"saturation": saturation(ys)}
    first = targets(net, x, ys[:1])
    loss = content(ys[0], batch["targets"][:, 0])
    result["warmup"] = report(
        first, torch.autograd.grad(loss, tuple(first.values()), retain_graph=True), 1
    )
    result["warmup"]["loss"] = loss.item()
    total = {}
    losses = []
    for i in range(5):
        leaves = targets(net, x, ys[: i + 1])
        loss = stage_loss(ys, batch, disc, features, cfg, i)
        losses.append(loss.item())
        grads = torch.autograd.grad(loss, tuple(leaves.values()), retain_graph=i < 4)
        row = report(leaves, grads, i + 1)
        row["loss"] = losses[-1]
        result[f"only{i + 1}"] = row
        for name, g in zip(leaves, grads, strict=True):
            if name in total:
                total[name].add_(g)
            else:
                total[name] = g.clone()
        if i in (1, 4):
            avg = report(leaves, [total[k] / (i + 1) for k in leaves], i + 1)
            avg["loss"] = sum(losses) / (i + 1)
            avg["mean_over_last"] = {
                k: ratio(v["l2"], row["parameters"][k]["l2"]) for k, v in avg["parameters"].items()
            }
            result[f"mean{i + 1}"] = avg
        print("Measured supervised stage", i + 1, flush=True)
    return result


def matched(cfg, mode, shared):
    """Hold every non-texture tensor fixed despite differing initialization RNG use."""
    torch.manual_seed(cfg["seed"])
    net = MSTG(dict(cfg["model"], mode=mode), recompute=True)
    with torch.no_grad():
        for key, p in net.stg.named_parameters():
            if not key.startswith("fstmm."):
                if mode == MODES[0]:
                    shared[key] = p.clone()
                else:
                    p.copy_(shared[key])
    return net.to(cfg["device"])


def run(args):
    cfg = load(Path("configs/qco_qualification.yaml"))
    cfg["device"] = device = args.device
    torch.set_num_threads(cfg["threads"])
    if args.out.resolve().is_relative_to(args.root.resolve()):
        raise ValueError("Write the diagnostic outside the raw input tree")
    if device == "cuda":
        torch.backends.cudnn.deterministic = True
    folder = args.data
    if not (folder / "approval.json").is_file():
        raise ValueError("Use a previously reviewed and approved fixture")
    manifest = prepare(args.root, folder, cfg)
    verified = verify(Path(cfg["weights"]))
    ds = Pairs(manifest, "train", cfg["seed"])
    item = ds[ds.lengths.index(5)]
    batch = {
        "input": item["input"][None].to(device),
        "targets": item["targets"][None].to(device),
        "angle": [75],
        "subject_id": [item["subject_id"]],
    }
    torch.manual_seed(cfg["seed"])
    image = torch.randn(1, 3, 256, 256).to(device)
    args.out.mkdir(parents=True, exist_ok=False)
    meta = {
        "environment": environment(device),
        "manifest": digest(manifest),
        "models": [dict(cfg["model"], mode=mode) for mode in MODES],
        "seed": cfg["seed"],
        "weights": cfg["loss"],
        "resource_hashes": verified,
        "epsilon": cfg["epsilon"],
        "pose_weights": cfg["pose_weights"],
        "size": cfg["size"],
        "probe": digest(Path(__file__)),
    }

    def write(name, data):
        (args.out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False))
        print(name, flush=True)

    write("metadata", meta)
    for mode in MODES:
        write("original_" + mode, original(cfg, mode, image))
    write("aligned_qco_v1", original(cfg, "qco_v1", image, align=True))
    torch.manual_seed(cfg["seed"])
    disc = Discriminator(cfg["disc"]).requires_grad_(False).to(device)
    features = Features(cfg, ["identity", "pose"]).to(device)
    shared = {}
    for mode in MODES:
        net = matched(cfg, mode, shared)
        write("paired_" + mode, measure(net, batch, disc, features, cfg))
        del net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())

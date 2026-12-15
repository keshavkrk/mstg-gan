"""Optional CPU production-size acceptance probe using only a reviewed eight-subject fixture."""

import argparse
import shutil
from pathlib import Path

import torch

from mstg.config import load
from mstg.crops import prepare
from mstg.engine import Engine
from mstg.evaluation import Metrics
from mstg.loading import Pairs, tensor
from mstg.losses import objective
from mstg.resources import verify
from mstg.runtime import seed
from mstg.training import batches


def check_gradients(engine, batch):
    """Check each term separately on a 15 degree training pair. No optimizer step."""
    engine.g.estimator.requires_grad_(True)
    engine.d.requires_grad_(False)
    ys, d = engine.g(batch["input"], 1)
    weights = dict(engine.weights, deg=engine.cfg["deg"])
    _, terms = objective(ys, d, batch, engine.d, engine.features, engine.cfg, weights)
    print(
        "Landmark coverage", {k: float(terms[k]) for k in ("target_coverage", "generated_coverage")}
    )
    for name in weights:
        parameter = engine.g.estimator[0].weight if name == "deg" else engine.g.stg.output[0].weight
        grad = torch.autograd.grad(terms[name], parameter, retain_graph=True)[0]
        norm = grad.norm().item()
        print(name, "parameter gradient norm", norm, flush=True)
        if not torch.isfinite(grad).all() or not norm > 0:
            raise ValueError(f"Check {name} supervision and target coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--review", type=Path, default=Path("outputs/integration/data/review.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/full-probe/data"))
    args = parser.parse_args()
    cfg = load(Path("configs/base.yaml"))
    cfg.update(device="cpu", workers=0, fixture=True, counts=[6, 1, 1])
    seed(cfg)
    verify(Path(cfg["weights"]))
    if args.out.resolve().is_relative_to(args.root.resolve()):
        raise ValueError("Keep outputs outside raw data")
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "review.csv"
    if not dest.exists():
        shutil.copyfile(args.review, dest)
    if dest.read_bytes() != args.review.read_bytes():
        raise ValueError("Select a fresh output")
    manifest = prepare(args.root, args.out, cfg, approve=True)
    engine = Engine(cfg, "landmark")
    batch = next(
        b for b in batches(manifest, cfg, "landmark", "train", 0) if b["targets"].size(1) == 5
    )
    print("One CPU update", tuple(batch["input"].shape), tuple(batch["targets"].shape), flush=True)
    metrics = engine.train_window([batch], 0)
    print(metrics, flush=True)
    if not all(torch.isfinite(torch.tensor(v)) for v in metrics.values()):
        raise ValueError("Nonfinite update")
    if any(p.grad is not None for p in engine.features.parameters()):
        raise ValueError("Frozen model changed")
    adjacent = next(
        b for b in batches(manifest, cfg, "landmark", "train", 0) if b["targets"].size(1) == 1
    )
    check_gradients(engine, adjacent)
    del engine
    ds = Pairs(manifest, "train", cfg["seed"])
    x = tensor(ds.image((ds.keys[0][0], 0)))[None]
    score = Metrics(cfg)
    print("Reference against itself", score(x, x))
    print("Reference after horizontal shift", score(x, torch.roll(x, 8, 3)))


if __name__ == "__main__":
    main()

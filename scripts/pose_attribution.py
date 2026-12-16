"""Matched, five-stage baseline attribution. Requires a previously approved fixture."""

import argparse
import json
from pathlib import Path

import torch

from mstg.attribution import diagnose, sequence
from mstg.config import load
from mstg.crops import prepare
from mstg.data import digest
from mstg.features import Features
from mstg.models import Discriminator
from mstg.resources import verify
from mstg.runtime import environment, memory
from scripts.recursive_gradients import MODES, matched


def run(args):
    cfg = load(Path("configs/qco_qualification.yaml"))
    cfg["device"] = args.device
    torch.set_num_threads(cfg["threads"])
    if args.device == "cuda":
        torch.backends.cudnn.deterministic = True
    if (
        args.out.resolve().is_relative_to(args.root.resolve())
        or not (args.data / "approval.json").is_file()
    ):
        raise ValueError("Require approved fixture and a separate output directory")
    path = prepare(args.root, args.data, cfg)
    weights = verify(Path(cfg["weights"]))
    batch = sequence(path, cfg, "train")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg["seed"])
    disc = Discriminator(cfg["disc"]).requires_grad_(False).to(args.device)
    features = Features(cfg, ["identity", "pose"]).to(args.device)
    shared = {}
    for mode in MODES:
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        cfg["model"]["mode"] = mode
        net = matched(cfg, mode, shared)
        # Reuse activations on CPU for the twenty separate backward passes.
        net.recompute = args.device == "cuda"

        def progress(record, mode=mode):
            print(mode, record["stage"], record["weighted_norms"], record["combined"], flush=True)
            with (args.out / "progress.jsonl").open("a") as fp:
                fp.write(json.dumps(dict(record, mode=mode), allow_nan=False) + "\n")

        result = diagnose(net, disc, features, batch, cfg, progress)
        result.update(
            environment=environment(args.device),
            manifest=digest(path),
            resources=weights,
            seed=cfg["seed"],
            model=cfg["model"],
            loss=cfg["loss"],
            epsilon=cfg["epsilon"],
            recompute=net.recompute,
            **memory(args.device),
        )
        (args.out / f"{mode}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        del net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    for name in ("root", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

"""Master CLI. Run python -m mstg --help from the project directory."""

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

from .config import load
from .crops import prepare
from .data import inspect
from .evaluation import Metrics, evaluate
from .features import Features
from .inference import Predictor
from .models import FGDB
from .resources import install, verify
from .runtime import environment, seed
from .training import benchmark, directory, train


def check(cfg, full=False, env_only=False):
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use Python 3.11")
    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check nvidia-smi and run setup.ps1 cuda.")
    print(json.dumps(environment(device)), flush=True)
    if cfg["smoke"]:
        print("OFFLINE SMOKE ONLY - analytical feature substitutes, pixel metrics only")
    if cfg["fixture"]:
        print("DEVELOPMENT FIXTURE - no research claims")
    x = torch.randn(1, 4, 12, 12, device=device, requires_grad=True)
    gate = FGDB(4, 4).to(device)
    with torch.autocast(device, enabled=cfg["amp"]):
        gate(x, x).square().mean().backward()
    if not torch.isfinite(gate.offset.weight.grad).all() or gate.offset.weight.grad.norm() == 0:
        raise RuntimeError("DCN backward failed. Reinstall the matched torch pair.")
    if cfg["smoke"] or env_only:
        return {}
    hashes = verify(Path(cfg["weights"]))
    if full:
        feat = Features(cfg, ["identity", "pose", "landmarks"]).to(device)
        im = torch.rand(1, 3, cfg["size"], cfg["size"], device=device, requires_grad=True)
        for name in ("identity", "pose", "heat"):
            z = getattr(feat, name)(im)
            if isinstance(z, list):
                z = z[-1]
            g = torch.autograd.grad(z.square().mean(), im)[0]
            if not torch.isfinite(g).all() or g.norm() == 0:
                raise RuntimeError(f"{name} gradient check failed")
            print(name, tuple(z.shape), "input gradient OK")
        if any(p.requires_grad or p.grad is not None for p in feat.parameters()):
            raise RuntimeError("Unfrozen feature network")
        result = Metrics(cfg)(im.detach(), im.detach() * 0.5)
        if not all(torch.isfinite(torch.tensor(result[k])) for k in ("lpips", "arc_deg")):
            raise RuntimeError("Invalid evaluation model output")
        print("Evaluation networks OK")
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "inspect",
            "prepare",
            "review",
            "env",
            "check",
            "weights",
            "run",
            "phase",
            "benchmark",
            "evaluate",
            "infer",
            "demo",
        ],
    )
    for flag in ("root", "out", "config", "checkpoint", "baseline", "image", "init-from"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--angle", type=int, default=75)
    parser.add_argument("--box", type=int, nargs=3, metavar=("LEFT", "TOP", "SIDE"))
    parser.add_argument("--name")
    parser.add_argument("--steps", type=int)
    for flag in ("approve-crops", "preview", "prepared", "resume", "repeat"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    cmd = args.action
    config = args.config or Path("configs/a4000.yaml")
    cfg = load(config)
    if cfg.get("benchmark_only") and cmd in ("run", "phase", "evaluate"):
        parser.error("Qualification data permits hardware checks and benchmarks only")
    if args.steps is not None and cmd != "benchmark":
        parser.error("--steps applies only to benchmark. It cannot limit a training run.")
    if args.resume and cmd not in ("phase", "run"):
        parser.error("--resume is for phase or run")
    if (args.init_from or args.repeat) and cmd != "phase":
        parser.error("--init-from and --repeat apply only to phase")
    seed(cfg)
    out = args.out or Path("outputs") / (
        "a4000" if config.stem in {"ablation", "evaluation", "inference"} else config.stem
    )
    device = cfg["device"]
    if cmd == "weights":
        return install(Path(cfg["weights"]))
    if cmd in ("env", "check"):
        print(check(cfg, cmd == "check", cmd == "env"))
        print("DCN forward and backward OK")
        return
    if cmd in ("infer", "demo"):
        path = args.checkpoint or directory(out, "landmark") / "best.pt"
        if not args.config:
            device = "cpu"
        if cmd == "demo":
            from .demo import build

            return build(path, args.baseline, device).launch(server_name="127.0.0.1", share=False)
        if args.image is None:
            parser.error("--image is required")
        net = Predictor(path, device)
        with Image.open(args.image) as im:
            preview, stages, final, d = net.predict(im, args.angle, args.box, args.prepared)
        folder = out / "inference"
        folder.mkdir(parents=True, exist_ok=True)
        preview.save(folder / "input.png")
        for i, img in enumerate(stages, 1):
            img.save(folder / f"stage_{i}.png")
        final.save(folder / "final.png")
        (folder / "result.json").write_text(
            json.dumps(
                {"angle": args.angle, "estimates": d, "stages": len(stages), "config": net.cfg}
            )
        )
        print(folder, len(stages), "steps", d)
        return
    if args.root is None:
        parser.error("--root must point to the paired subject directory")
    if out.resolve().is_relative_to(args.root.resolve()):
        parser.error("Output must be outside raw data")
    if cmd == "inspect":
        return inspect(args.root, out / "data", cfg["fixture"])
    if cmd == "review":
        from .review import editor

        return editor(args.root, out / "data").mainloop()
    if cmd == "phase" and args.name not in cfg["phases"]:
        parser.error("Use --name with " + ", ".join(cfg["phases"]))
    if args.resume and args.repeat:
        parser.error("Select only one of --resume and --repeat")
    if (
        cmd == "run"
        and args.resume
        and not any((directory(out, p) / "latest.pt").is_file() for p in cfg["workflow"])
    ):
        parser.error("No saved phase in this workflow. Check --out and --config.")
    if cmd != "prepare":
        hashes = check(cfg, cmd == "run")
    manifest = prepare(args.root, out / "data", cfg, args.approve_crops, args.preview)
    if manifest is None:
        if cmd != "prepare":
            raise ValueError("Review proposed crops then prepare --approve-crops")
        return
    print("Verified", manifest, flush=True)
    if cmd == "prepare":
        return
    if cmd == "benchmark":
        return benchmark(cfg, manifest, out, args.steps)
    if cmd == "phase":
        if args.repeat:
            import datetime

            path = directory(out, args.name)
            if path.exists():
                path.rename(
                    path.with_name(
                        path.name + "-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                    )
                )
        if args.resume and not (directory(out, args.name) / "latest.pt").exists():
            raise ValueError("No latest checkpoint")
        return train(cfg, args.name, manifest, out, hashes, args.init_from)
    if cmd == "run":
        for phase in cfg["workflow"]:
            train(cfg, phase, manifest, out, hashes)
    paths = (
        [args.checkpoint]
        if args.checkpoint
        else [directory(out, p) / "best.pt" for p in cfg["evaluate"]]
    )
    destination = out
    if args.checkpoint:
        destination = out / "individual" / args.checkpoint.parent.name
    elif len(cfg["evaluate"]) == 5:
        destination = out / "ablation"
    evaluate(cfg, manifest, destination, paths, hashes)


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError as e:
        print(torch.cuda.memory_summary(), file=sys.stderr)
        raise SystemExit(
            "CUDA OOM. Reduce batch or enable recomputation in a new run. Retest before AMP."
        ) from e
    except (ValueError, FileNotFoundError, RuntimeError, FloatingPointError) as exc:
        raise SystemExit(f"Stopped: {exc}") from exc

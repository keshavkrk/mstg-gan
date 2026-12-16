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
from .profiles import PROFILES, authorize, select, summary, verify_portable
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
        out = gate(x, x)
    with torch.no_grad():
        # Keep the tiny FP32 reference independent of cuDNN's TF32 convolution settings.
        normal = torch.nn.functional.conv2d(
            x.cpu(), gate.dcn.weight.cpu(), gate.dcn.bias.cpu(), padding=1
        ).to(device)
        torch.testing.assert_close(out, x + gate.gate(x).sigmoid() * normal, rtol=1e-4, atol=1e-5)
    out.square().mean().backward()
    for layer in (gate.offset, gate.gate, gate.dcn):
        g = layer.weight.grad
        if g is None or not torch.isfinite(g).all() or g.norm() == 0:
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


def arguments():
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
            "pilot",
            "verify-data",
            "evaluate",
            "infer",
            "demo",
        ],
    )
    for flag in ("root", "data", "out", "config", "checkpoint", "baseline", "image", "init-from"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--angle", type=int, default=75)
    parser.add_argument("--box", type=int, nargs=3, metavar=("LEFT", "TOP", "SIDE"))
    parser.add_argument("--name")
    parser.add_argument("--steps", type=int)
    for flag in ("approve-crops", "preview", "prepared", "resume", "repeat"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--texture", choices=["local_stats", "qco_v1"])
    parser.add_argument("--fgdb", choices=["equation5"])
    parser.add_argument("--approved-manifest")
    parser.add_argument("--authorize-training", action="store_true")
    parser.add_argument("--require-a4000", action="store_true")
    parser.add_argument("--pilot-phase", choices=["single", "two", "baseline"])
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument("--extend", action="store_true")
    for flag in ("windows", "diagnostic-every", "validation-subjects", "pilot-seed"):
        parser.add_argument("--" + flag, type=int)
    return parser


def main():
    parser = arguments()
    args = parser.parse_args()
    cmd = args.action
    config = args.config or Path("configs/a4000.yaml")
    cfg = select(load(config), args.profile, args.texture, args.fgdb)
    authorize(cfg, cmd, args.approved_manifest, args.authorize_training)
    if args.require_a4000 and (
        cfg["device"] != "cuda"
        or not torch.cuda.is_available()
        or "RTX A4000" not in torch.cuda.get_device_name()
        or torch.cuda.get_device_properties(0).total_memory < 14 * 2**30
    ):
        parser.error("Expected CUDA on an RTX A4000")
    if cmd == "pilot":
        if not all(
            [args.profile, args.texture, args.fgdb, args.pilot_phase, args.approved_manifest]
        ):
            parser.error(
                "Pilot requires --profile --texture --fgdb --pilot-phase --approved-manifest"
            )
        if sum(map(bool, (args.scratch, args.init_from, args.resume))) != 1 or (
            args.extend and not args.resume
        ):
            parser.error("Select --scratch, --init-from or --resume. Extension requires resume.")
    elif (
        args.scratch
        or args.extend
        or any(
            x is not None
            for x in (
                args.windows,
                args.diagnostic_every,
                args.validation_subjects,
                args.pilot_seed,
                args.pilot_phase,
            )
        )
    ):
        parser.error("Pilot options apply only to pilot")
    if (args.approve_crops or args.preview) and cmd != "prepare":
        parser.error("Crop approval and preview apply only to prepare")
    if cfg.get("benchmark_only") and cmd in ("run", "phase", "evaluate"):
        parser.error("Qualification data permits hardware checks and benchmarks only")
    if args.steps is not None and cmd != "benchmark":
        parser.error("--steps applies only to benchmark. It cannot limit a training run.")
    if args.resume and cmd not in ("phase", "run", "pilot"):
        parser.error("--resume is for phase or run")
    if (args.init_from and cmd not in ("pilot", "phase")) or (args.repeat and cmd != "phase"):
        parser.error("--init-from and --repeat apply only to phase")
    seed(cfg)
    out = args.out or Path("outputs") / (
        "a4000" if config.stem in {"ablation", "evaluation", "inference"} else config.stem
    )
    device = cfg["device"]
    if cmd == "weights":
        return install(Path(cfg["weights"]))
    if cmd in ("env", "check"):
        hashes = check(cfg, cmd == "check", cmd == "env")
        print(hashes)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{cmd}.json").write_text(
            json.dumps(
                dict(environment(device), weights=hashes, amp=cfg["amp"], dcn="pass"), indent=2
            )
        )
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
    if (args.root is None) == (args.data is None) or (
        args.data and cmd in ("inspect", "review", "prepare")
    ):
        parser.error("Use --root for raw data or --data for a prepared directory")
    if out.resolve().is_relative_to((args.root or args.data).resolve()):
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
    manifest = (
        verify_portable(args.data, cfg, args.approved_manifest)
        if args.data
        else prepare(args.root, out / "data", cfg, args.approve_crops, args.preview)
    )
    if manifest is None:
        if cmd != "prepare":
            raise ValueError("Review proposed crops then prepare --approve-crops")
        return
    print("Verified", manifest, flush=True)
    if not args.data:
        sha = summary(manifest, cfg)
        if args.approved_manifest and sha != args.approved_manifest.lower():
            raise ValueError("Manifest differs from approved SHA-256")
    if cmd in ("prepare", "verify-data"):
        return
    hashes = check(cfg, cmd == "run")
    if cmd == "pilot":
        from .pilot import pilot

        opts = {
            k: getattr(args, k)
            for k in ("windows", "diagnostic_every", "validation_subjects", "pilot_seed")
            if getattr(args, k) is not None
        }
        return pilot(
            cfg,
            args.pilot_phase,
            manifest,
            out,
            hashes,
            init=args.init_from,
            resume=args.resume,
            extend=args.extend,
            **opts,
        )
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
        return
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

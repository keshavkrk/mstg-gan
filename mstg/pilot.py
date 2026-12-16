"""Bounded execution only. A durable reservation consumes one attempt even on interruption."""

import itertools
import json
import math
import os
import time
from collections import defaultdict

import torch

from .attribution import diagnose, isolated, sequence
from .data import digest
from .engine import Engine
from .features import Features
from .losses import points, reliable
from .models import MSTG, Discriminator
from .profiles import contract
from .runtime import environment, memory, read, restore, rng, save, seed, strip, sync
from .training import batches


def write(path, record):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as fp:
        json.dump(record, fp, indent=2, allow_nan=False)
        fp.flush()
        os.fsync(fp.fileno())
    tmp.replace(path)


@torch.no_grad()
def align(engine, trial):
    """Use the seeded local_stats reference on every shared parameter, plus a fixed D."""
    cfg = engine.cfg
    if cfg["model"]["mode"] == "qco_v1":
        torch.manual_seed(trial)
        ref = MSTG(dict(cfg["model"], mode="local_stats")).stg
        shared = dict(ref.named_parameters())
        for name, p in engine.g.stg.named_parameters():
            if not name.startswith("fstmm."):
                p.copy_(shared[name])
    torch.manual_seed(trial)
    engine.d.load_state_dict(Discriminator(cfg["disc"]).state_dict())


@torch.no_grad()
def validation(engine, fan, batch, path):
    cfg = engine.cfg
    with isolated(engine.g, engine.d, fan):
        engine.g.eval()
        with torch.no_grad():
            outputs, _ = engine.g(batch["input"], 5)
            target = batch["targets"]
            errors = [(v - target[:, i]).square().mean().item() for i, v in enumerate(outputs)]
            heat = fan.heat(torch.cat([outputs[-1], target[:, -1]]))
            masks = reliable(heat, cfg["confidence"])
            both = masks.all(0)
            coords = points(heat, cfg["temperature"])
            distances = (coords[0] - coords[1]).norm(dim=1)
            strip(path, [batch["input"][0], *[v[0] for v in outputs], target[0, -1]])
    return {
        "stage_mse": errors,
        "target_coverage": masks[1].float().mean().item(),
        "generated_coverage": masks[0].float().mean().item(),
        "joint_coverage": both.float().mean().item(),
        "lmd": distances[both].mean().item() if both.any() else None,
    }


def panel(engine, fan, manifest, folder, step, count, epoch):
    cfg = engine.cfg
    records = []
    for i in range(count):
        batch = sequence(manifest, cfg, "val", i)
        result = diagnose(engine.g, engine.d, engine.features, batch, cfg)
        metric = validation(engine, fan, batch, folder / "strips" / f"{step:06}_{i:03}.png")
        cap = engine.spec.get("cap", 5)
        content = epoch < engine.spec.get("content_epochs", 0)
        result.update(
            validation=metric,
            cap=cap,
            content_only=content,
            phase_gradient=result["stages"][0]["weighted_norms"]["content"]
            if content
            else result["stages"][cap - 1]["prefix_mean_gradient"],
        )
        records.append(result)
    write(
        folder / f"diagnostics-{step:06}.json",
        {
            "attempted": step,
            "epoch": epoch,
            "probe": "clean validation 75 degrees, five-stage FP32 baseline and phase prefix",
            "records": records,
        },
    )


def gradient_groups(engine):
    """Read unscaled gradients at the real optimizer step, before zero_grad."""
    groups = defaultdict(list)
    for name, p in engine.g.stg.named_parameters():
        key = "fgdb" if ".fgdb." in name else name.split(".")[0]
        groups[key].append(p)
    report = {}
    for key, params in groups.items():
        values = [p.grad.detach().norm() for p in params if p.grad is not None]
        v = torch.stack(values).double() if values else torch.empty(0)
        report[key] = {
            "tensors": len(params),
            "missing": len(params) - len(v),
            "nonzero": int((v > 0).sum()),
            "nonfinite": int((~v.isfinite()).sum()),
            "norm": v.norm().item(),
        }
    return report


def pilot(
    cfg,
    phase,
    manifest,
    out,
    hashes,
    *,
    windows=100,
    diagnostic_every=50,
    validation_subjects=1,
    pilot_seed=42,
    init=None,
    resume=False,
    extend=False,
):
    if (
        phase not in ("single", "two", "baseline")
        or min(windows, diagnostic_every, validation_subjects) < 1
        or validation_subjects > cfg["counts"][1]
    ):
        raise ValueError("Invalid bounded pilot phase, budget or validation panel")
    if (extend and not resume) or (resume and init):
        raise ValueError("Resume and transfer are separate operations")
    cfg = dict(cfg, batch_override=1)
    mode = cfg["model"]["mode"]
    folder = out / "pilots" / mode / phase
    folder.mkdir(exist_ok=True, parents=True)
    latest = folder / "latest.pt"
    ledger = folder / "attempt.json"
    if not resume and any(folder.iterdir()):
        raise ValueError("Use --resume or a fresh pilot directory")
    signature = {
        "kind": "pilot",
        "phase": phase,
        "config": cfg,
        "contract": contract(cfg, phase),
        "weights": hashes,
        "manifest": digest(manifest),
        "pilot_seed": pilot_seed,
        "diagnostic_every": diagnostic_every,
        "validation_subjects": validation_subjects,
    }
    state = read(latest) if resume else None
    if state is not None:
        if any(state.get(k) != v for k, v in signature.items()):
            raise ValueError("Incompatible pilot resume")
        if windows != state["budget"] and not (extend and windows > state["budget"]):
            raise ValueError("Changing the total budget requires --extend to a higher value")
    trial = dict(cfg, seed=pilot_seed)
    seed(trial)
    engine = Engine(cfg, phase)
    fan = Features(cfg, ["landmarks"]).to(cfg["device"])
    counters = {
        "attempted": 0,
        "successful": 0,
        "skipped": 0,
        "failed": 0,
        "interrupted": 0,
        "epoch": 0,
        "cursor": 0,
        "G": 0,
        "D": 0,
        "nonfinite": 0,
        "clipping_events": 0,
        "train_seconds": 0.0,
        "samples": 0,
    }
    origin = {"policy": "matched scratch", "seed": pilot_seed}
    peaks = {}
    if state is not None:
        peaks = state.get("peaks", {})
        counters = state["counters"]
        origin = state["origin"]
        engine.initialize(state, resume=True)
        restore(state["rng"])
        reserved = json.loads(ledger.read_text())["attempted"]
        gap = reserved - counters["attempted"]
        if gap not in (0, 1) or reserved > windows:
            raise ValueError("Inconsistent pilot attempt ledger")
        counters["interrupted"] += gap
        counters["attempted"] = reserved
        del state
    else:
        if init:
            parent = read(init)
            expected = engine.spec.get("parent")
            if (
                not expected
                or any(
                    parent.get(k) != v
                    for k, v in dict(
                        signature, phase=expected, contract=contract(cfg, expected)
                    ).items()
                )
                or not parent.get("complete")
                or not parent["counters"]["successful"]
                or any(parent["counters"][k] for k in ("failed", "skipped", "interrupted"))
            ):
                raise ValueError("Expected matching completed pilot parent")
            engine.initialize(parent)
            origin = {
                "policy": "pilot transfer",
                "phase": expected,
                "sha256": digest(init),
                "attempted": parent["counters"]["attempted"],
                "origin": parent["origin"],
            }
            del parent
        else:
            align(engine, pilot_seed)
        seed(trial)
        write(ledger, {"attempted": 0})
    env = environment(cfg["device"])
    if cfg["device"] == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def update_peaks():
        for key, value in memory(cfg["device"]).items():
            peaks[key] = max(value, peaks.get(key, 0))

    def checkpoint(complete=False):
        update_peaks()
        save(
            latest,
            dict(
                **signature,
                **engine.pack(),
                origin=origin,
                counters=counters,
                environment=env,
                budget=windows,
                peaks=peaks,
                rng=rng(),
                complete=complete,
            ),
        )

    def report(status):
        update_peaks()
        secs = counters["train_seconds"]
        result = dict(
            **signature,
            origin=origin,
            environment=env,
            budget=windows,
            status=status,
            **counters,
            **peaks,
            clipping_configured=False,
            samples_s=counters["samples"] / secs if secs else None,
            successful_windows_s=counters["successful"] / secs if secs else None,
        )
        write(folder / "summary.json", result)
        return result

    groups = {}

    def observer(name):
        def record(opt, args, kwargs):
            counters[name] += 1
            if name == "G":
                groups.update(gradient_groups(engine))

        return record

    for name, opt in engine.optim.items():
        opt.register_step_post_hook(observer(name))
    checkpoint()
    active = False
    try:
        stream = None
        while True:
            step = counters["attempted"]
            epoch = counters["epoch"]
            if step % diagnostic_every == 0 or step == windows:
                dest = folder / f"diagnostics-{step:06}.json"
                if not dest.exists():
                    panel(engine, fan, manifest, folder, step, validation_subjects, epoch)
            if step == windows:
                break
            if stream is None:
                data = batches(manifest, trial, phase, "train", epoch)
                stream = itertools.islice(data, counters["cursor"], len(data))
            # Do not retry a failed window automatically, even after a process restart.
            step += 1
            write(ledger, {"attempted": step})
            counters["attempted"] = step
            active = True
            sync(cfg["device"])
            start = time.perf_counter()
            window = list(itertools.islice(stream, cfg["accumulate"]))
            before = counters["G"], counters["D"]
            groups.clear()
            metrics = engine.train_window(window, epoch)
            sync(cfg["device"])
            seconds = time.perf_counter() - start
            if not all(math.isfinite(v) for v in metrics.values()):
                raise FloatingPointError("Nonfinite pilot metrics")
            updated = (counters["G"] - before[0], counters["D"] - before[1])
            ok = updated == (1, int(epoch >= engine.spec.get("content_epochs", 0)))
            row = dict(
                attempted=step,
                epoch=epoch,
                updates=updated,
                seconds=seconds,
                stages=[b["targets"].size(1) for b in window],
                metrics=metrics,
                groups=groups,
                **memory(cfg["device"]),
            )
            with (folder / "train.jsonl").open("a") as fp:
                fp.write(json.dumps(row, allow_nan=False) + "\n")
            counters["successful" if ok else "skipped"] += 1
            counters["nonfinite"] += int(
                any(metrics.get(f"amp_skipped_{k}", 0) for k in ("G", "D"))
            )
            counters["train_seconds"] += seconds
            counters["samples"] += sum(len(b["input"]) for b in window)
            counters["cursor"] += len(window)
            if counters["cursor"] == len(data):
                for name, scheduler in engine.schedulers.items():
                    if name != "D" or epoch >= engine.spec.get("content_epochs", 0):
                        scheduler.step()
                counters.update(cursor=0, epoch=epoch + 1)
                stream = None
            active = False
            checkpoint()
            report("running")
            print("Pilot window", step, "of", windows, "updates", updated, flush=True)
        checkpoint(complete=True)
        return report("review" if counters["successful"] != windows else "complete")
    except (Exception, KeyboardInterrupt) as error:
        counters["failed"] += int(active)
        counters["nonfinite"] += int(
            "nonfinite" in str(error).lower() or "non-finite" in str(error).lower()
        )
        write(
            folder / "failure.json",
            {
                "attempted": counters["attempted"],
                "error": type(error).__name__,
                "during_window": active,
            },
        )
        report("stopped")
        raise

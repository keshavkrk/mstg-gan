"""Phase orchestration, validation and deterministic resume at optimizer boundaries."""

import itertools
import json
import math
import time

import numpy as np
import torch
import yaml

from .data import digest
from .engine import Engine, move
from .loading import KINDS, Pairs, loader
from .profiles import contract
from .runtime import Log, environment, memory, read, restore, rng, save, seed, sync


def batches(manifest, cfg, phase, split, epoch, mixed=None):
    p = cfg["phases"][phase]
    ds = Pairs(
        manifest,
        split,
        cfg["seed"],
        epoch,
        p.get("cap", 5),
        p.get("mixed", False) if mixed is None else mixed,
        phase == "estimator",
        cfg["mix"],
    )
    return loader(
        ds,
        cfg.get("batch_override", p["batch"]),
        cfg["workers"],
        cfg["device"] == "cuda",
        split == "train",
    )


@torch.no_grad()
def validate(engine, manifest):
    """Best generator minimizes equal clean/mixed final matched-target MSE on validation only."""
    cfg = engine.cfg
    engine.g.eval()
    stats = {}
    for mixed in [True] if engine.est else [False, True]:
        values = []
        data = batches(manifest, cfg, engine.phase, "val", 0, mixed)
        for cpu in itertools.islice(data, cfg["validation_batches"]):
            b = move(cpu, engine.device)
            if engine.est:
                err = engine.g(b["input"]) - b["degradation"]
                # E[d_i] for uniform single / uniform 2..4 active components.
                mean = (cfg["mix"][1] + 3 * cfg["mix"][2]) / 8
                values.append(torch.cat((err, b["degradation"] - mean), 1).cpu())
            else:
                ys, _ = engine.g(b["input"], b["targets"].size(1))
                values.append((ys[-1] - b["targets"][:, -1]).square().flatten(1).mean(1).cpu())
        errors = torch.cat(values)
        if engine.est:
            for j, name in enumerate(KINDS):
                stats[f"{name}_mae"] = float(errors[:, j].abs().mean())
                stats[f"{name}_rmse"] = float(errors[:, j].square().mean().sqrt())
                stats[f"{name}_mean_rmse"] = float(errors[:, j + 4].square().mean().sqrt())
            stats["val"] = float(errors[:, :4].square().mean())
        else:
            stats["mixed" if mixed else "clean"] = float(errors.mean())
    if not engine.est:
        stats["val"] = (stats["mixed"] + stats["clean"]) / 2
    if not np.isfinite(list(stats.values())).all():
        raise FloatingPointError("Nonfinite validation")
    return stats


def directory(out, phase):
    return out / "checkpoints" / phase


def dependencies(cfg, out, phase, init=None):
    p = cfg["phases"][phase]
    paths = {}
    if init or "parent" in p:
        paths["parent"] = init or directory(out, p["parent"]) / "best.pt"
    if p.get("condition") and not cfg["phases"].get(p.get("parent"), {}).get("condition"):
        paths["estimator"] = directory(out, "estimator") / "best.pt"
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Complete parent first: {path}")
    return paths


def _best_is_current(state, best, snapshot=None):
    """A best snapshot can predate the final epoch. Validate its run and selection."""
    if not best.is_file():
        return False
    if snapshot is None:
        snapshot = read(best)
    keys = ("phase", "manifest", "weights", "config", "parents", "best", "best_metrics")
    return (
        snapshot.get("kind", "production") == "production"
        and all(snapshot[k] == state[k] for k in keys)
        and snapshot["step"] == state.get("best_step", snapshot["step"])
    )


def _parent(path, signature, expected, explicit=False):
    parent = read(path)
    if parent["manifest"] != signature["manifest"] or parent["weights"] != signature["weights"]:
        raise ValueError("Parent uses different manifest or feature weights")
    previous = parent["config"]
    phase = parent.get("phase", expected)
    if parent.get("kind", "production") != "production" or parent.get(
        "contract", contract(previous, phase)
    ) != contract(previous, phase):
        raise ValueError("Invalid production checkpoint contract")
    if (
        previous["smoke"] != signature["config"]["smoke"]
        or previous["model"] != signature["config"]["model"]
        or any(previous[k] != signature["config"][k] for k in ("size", "fixture", "counts", "seed"))
        or previous.get("fgdb", "equation5") != signature["config"].get("fgdb", "equation5")
    ):
        raise ValueError("Parent feature profile or architecture differs")
    if not explicit:
        last = read(path.with_name("latest.pt"))
        if (
            parent["phase"] != expected
            or not last["complete"]
            or not _best_is_current(last, path, parent)
        ):
            raise ValueError(f"Complete or recover the {expected} phase first")
    return parent


def train(cfg, phase, manifest, out, hashes, init=None, stop_after=None):
    """Run one phase. Re-running resumes or skips only matching completed checkpoints."""
    if cfg.get("benchmark_only") or (
        sum(cfg["counts"]) <= 8
        and not (
            cfg["fixture"]
            and cfg["device"] == "cpu"
            and cfg["max_batches"]
            and (cfg["smoke"] or cfg.get("epochs_override") == 1)
        )
    ):
        raise ValueError("Qualification data is restricted to benchmarks")
    seed(cfg)
    folder = directory(out, phase)
    folder.mkdir(exist_ok=True, parents=True)
    latest, best = folder / "latest.pt", folder / "best.pt"
    parents = dependencies(cfg, out, phase, init)
    spec = cfg["phases"][phase]
    epochs = cfg.get("epochs_override", spec["epochs"])
    signature = {
        "phase": phase,
        "config": cfg,
        "manifest": digest(manifest),
        "weights": hashes,
        "parents": {k: digest(v) for k, v in parents.items()},
    }
    epoch = cursor = step = 0
    score = math.inf
    best_metrics = {}
    best_step = None
    env = environment(cfg["device"])
    if latest.exists():
        state = read(latest)
        if state.get("kind", "production") != "production" or state.get(
            "contract", contract(cfg, phase)
        ) != contract(cfg, phase):
            raise ValueError("Incompatible configuration or checkpoint type")
        if any(state[k] != v for k, v in signature.items()):
            raise ValueError(
                f"{phase}: configuration, weights, parents or data changed. Choose a fresh run."
            )
        best_step = state.get("best_step")
        if state["best_metrics"] and not _best_is_current(state, best):
            if best_step != state["step"]:
                raise ValueError(f"Missing or unrelated {best}. Restore its backup.")
            # Interrupted between the two atomic writes at a new validation best.
            save(best, state)
        if state["complete"]:
            print("Already complete", phase)
            return best
        epoch, cursor, step, score, best_metrics = (
            state[k] for k in ("epoch", "cursor", "step", "best", "best_metrics")
        )
        print("Resuming", phase, "epoch", epoch + 1, "batch offset", cursor)
    engine = Engine(cfg, phase)
    if latest.exists():
        engine.initialize(state, resume=True)
        restore(state["rng"])
        del state
    elif parents:
        base = _parent(parents["parent"], signature, spec.get("parent"), init is not None)
        estimator = (
            _parent(parents["estimator"], signature, "estimator")["estimator"]
            if "estimator" in parents
            else None
        )
        engine.initialize(base, estimator)
        del base, estimator
    (folder / "resolved.yaml").write_text(yaml.safe_dump(cfg))
    log = Log(folder)
    print("Phase", phase, "checkpoint", latest, flush=True)

    def persist(improved=False):
        payload = dict(
            kind="production",
            contract=contract(cfg, phase),
            **signature,
            **engine.pack(),
            epoch=epoch,
            cursor=cursor,
            step=step,
            best=score,
            best_step=best_step,
            best_metrics=best_metrics,
            environment=env,
            rng=rng(),
            complete=epoch >= epochs,
        )
        save(latest, payload)
        if improved:
            save(best, payload)

    try:
        while epoch < epochs:
            data = batches(manifest, cfg, phase, "train", epoch)
            count = min(len(data), cfg["max_batches"] or len(data))
            stream = itertools.islice(data, cursor, count)
            start = time.perf_counter()
            first = cursor
            while cursor < count:
                window = list(itertools.islice(stream, cfg["accumulate"]))
                sample = (
                    folder / "samples" / f"{step + 1:08}.png"
                    if step % cfg["sample_every"] == 0
                    else None
                )
                tick = time.perf_counter()
                metrics = engine.train_window(window, epoch, sample)
                sync(engine.device)
                cursor += len(window)
                step += 1
                rate = (time.perf_counter() - start) / (cursor - first)
                log.record(
                    step,
                    dict(
                        epoch=epoch + 1,
                        batch=cursor,
                        batches=count,
                        lr=engine.optim["G"].param_groups[0]["lr"],
                        seconds=time.perf_counter() - tick,
                        eta_train_s=rate * ((epochs - epoch) * count - cursor),
                        **metrics,
                        **memory(engine.device),
                    ),
                    step % cfg["log_every"] == 0 or cursor == count,
                )
                if step % cfg["save_every"] == 0 or step == stop_after:
                    persist()
                if step == stop_after:
                    return latest
            metrics = validate(engine, manifest)
            log.record(step, metrics)
            improved = metrics["val"] < score
            if improved:
                score, best_metrics = metrics["val"], metrics
                best_step = step
            for k, s in engine.schedulers.items():
                if k != "D" or epoch >= spec.get("content_epochs", 0):
                    s.step()
            epoch += 1
            cursor = 0
            persist(improved)
    finally:
        log.writer.close()
    return best


def benchmark(cfg, manifest, out, steps=None):
    """Untrained full objective dry run. Never writes training checkpoints."""
    seed(cfg)
    engine = Engine(cfg, "landmark")
    data = batches(manifest, cfg, "landmark", "train", 0)

    def stream():
        while True:
            yield from data

    it = stream()
    device = cfg["device"]
    steps = cfg["benchmark_steps"] if steps is None else steps
    if steps < 1:
        raise ValueError("Positive benchmark length required")
    stages = [0] * 5
    skipped = {"G": 0, "D": 0}
    warmup_skipped = skipped.copy()
    # Put one five-stage batch in the measured window even for a short smoke.
    # Swap it with the first measured batch, preserving the sampled distribution.
    order = data.batch_sampler
    index = (cfg["warmup_steps"] * cfg["accumulate"]) % len(order)
    longest = next(j for j, batch in enumerate(order) if data.dataset.lengths[batch[0]] == 5)
    order[index], order[longest] = order[longest], order[index]
    times = []
    for j in range(-cfg["warmup_steps"], steps):
        if j == 0 and device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sync(device)
        start = time.perf_counter()
        window = list(itertools.islice(it, cfg["accumulate"]))
        info = engine.train_window(window, 0)
        sync(device)
        if j < 0:
            for name in warmup_skipped:
                warmup_skipped[name] += int(info.get(f"amp_skipped_{name}", 0))
        if j >= 0:
            for name in skipped:
                skipped[name] += int(info.get(f"amp_skipped_{name}", 0))
            times.append(time.perf_counter() - start)
            for b in window:
                stages[b["targets"].size(1) - 1] += len(b["input"])
            if (j + 1) % 10 == 0:
                print(j + 1, steps, memory(device), flush=True)
    result = dict(
        environment=environment(device),
        config=cfg,
        steps=steps,
        measured_attempts=steps,
        warmup_attempts=cfg["warmup_steps"],
        warmup_skipped=warmup_skipped,
        successful_updates={k: steps - v for k, v in skipped.items()},
        stage_counts=stages,
        skipped_updates=skipped,
        manifest=digest(manifest),
        mean_s=float(np.mean(times)),
        samples_s=sum(stages) / sum(times),
        **memory(device),
    )
    print(json.dumps({k: v for k, v in result.items() if k != "config"}))
    out.mkdir(exist_ok=True, parents=True)
    for name in ("benchmark.json", f"benchmark-{steps}.json"):
        (out / name).write_text(json.dumps(result, indent=2))
    if any(skipped.values()) or any(warmup_skipped.values()):
        raise RuntimeError("AMP skipped measured updates. Do not qualify this precision profile.")

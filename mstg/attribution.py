"""Read-only stage attribution on the common baseline parameter set."""

import math
from collections import OrderedDict
from contextlib import contextmanager
from itertools import combinations

import torch

from .loading import Pairs
from .losses import objective
from .runtime import restore, rng


def sequence(manifest, cfg, split, index=0):
    ds = Pairs(manifest, split, cfg["seed"])
    indices = [j for j, length in enumerate(ds.lengths) if length == 5]
    item = ds[indices[index]]
    return {
        "input": item["input"][None].to(cfg["device"]),
        "targets": item["targets"][None].to(cfg["device"]),
        "angle": [75],
        "subject_id": [item["subject_id"]],
    }


def common_parameters(net):
    return [
        p
        for name, p in net.stg.named_parameters()
        if name.startswith(("encoder.", "decoder.", "dgg.", "output."))
        and ".condition." not in name
    ]


def layer_report(trace, cfg):
    rows = []
    for layer, w, (n, pos, neg, denom, ratio) in zip(
        cfg["layers"], cfg["pose_weights"], trace, strict=True
    ):
        pos, neg, denom, ratio = [v.item() for v in (pos, neg, denom, ratio)]
        scale = math.sqrt(n)
        if not math.isclose(
            ratio, (pos * scale) / (neg * scale + cfg["epsilon"] * scale), rel_tol=2e-6
        ):
            raise ArithmeticError("RMS/L2 conversion failed")
        rows.append(
            {
                "layer": layer,
                "elements": n,
                "weight": w,
                "positive_rms": pos,
                "negative_rms": neg,
                "denominator": denom,
                "ratio": ratio,
                "positive_l2": pos * scale,
                "negative_l2": neg * scale,
                "epsilon_l2": cfg["epsilon"] * scale,
            }
        )
    return rows


def geometry(vectors):
    """Gram matrix of signed, weighted derivatives. Reduce in FP64, one block at a time."""
    keys = list(vectors)
    mat = torch.stack(list(vectors.values()))
    gram = sum(chunk.double() @ chunk.double().T for chunk in mat.split(262144, dim=1)).cpu()
    if not torch.isfinite(gram).all():
        raise FloatingPointError("Nonfinite objective gradient")
    total = max(gram.sum().item(), 0.0)
    norms = gram.diag().sqrt().tolist()
    return {
        "weighted_norms": dict(zip(keys, norms, strict=True)),
        "combined": math.sqrt(total),
        "non_pose": math.sqrt(
            max(
                0.0,
                sum(
                    gram[i, j].item()
                    for i, a in enumerate(keys)
                    for j, b in enumerate(keys)
                    if "pose" not in (a, b)
                ),
            )
        ),
        "projection": {
            k: gram[i].sum().item() / total if total else None for i, k in enumerate(keys)
        },
        "cosines": {
            f"{keys[i]}_{keys[j]}": gram[i, j].item() / (norms[i] * norms[j])
            if norms[i] * norms[j]
            else None
            for i, j in combinations(range(len(keys)), 2)
        },
    }


@contextmanager
def isolated(net, disc, features):
    """Preserve PRNG streams, cache, modes and mutable buffers, even on failure."""
    state = rng()
    models = (net, disc, features)
    modes = [(m, m.training) for root in models for m in root.modules()]
    buffers = [(v, v.clone()) for root in models for v in root.buffers()]
    cache = features.cache
    try:
        features.cache = OrderedDict()
        features.eval()
        disc.eval()
        with torch.enable_grad():
            yield
    finally:
        features.cache = cache
        for m, training in modes:
            m.training = training
        with torch.no_grad():
            for v, old in buffers:
                if not torch.equal(v, old):
                    v.copy_(old)
        restore(state)


def diagnose(net, disc, features, batch, cfg, progress=None):
    with isolated(net, disc, features):
        return _measure(net, disc, features, batch, cfg, progress)


def _measure(net, disc, features, batch, cfg, progress):
    """Differentiate the four real baseline terms separately without changing .grad or weights."""
    params = common_parameters(net)
    outputs, _ = net(batch["input"], 5)
    stages = []
    total_gradient = None
    for i, y in enumerate(outputs):
        part = dict(
            batch,
            input=outputs[i - 1] if i else batch["input"],
            angle=[75 - 15 * i],
            targets=batch["targets"][:, i : i + 1],
        )
        trace = []
        loss, terms = objective([y], None, part, disc, features, cfg, cfg["loss"], pose_trace=trace)
        vectors = {}
        for name in cfg["loss"]:
            grads = torch.autograd.grad(terms["weighted_" + name], params, retain_graph=True)
            vectors[name] = torch.cat([g.flatten() for g in grads])
            if total_gradient is None:
                total_gradient = torch.zeros_like(vectors[name])
            total_gradient.add_(vectors[name])
            del grads
        record = {
            "stage": i + 1,
            "loss": loss.item(),
            "layers": layer_report(trace, cfg),
            "raw_losses": {name: terms[name].item() for name in vectors},
            "weighted_losses": {name: terms["weighted_" + name].item() for name in vectors},
            **geometry(vectors),
        }
        record["raw_norms"] = {
            name: v / cfg["loss"][name] for name, v in record["weighted_norms"].items()
        }
        stages.append(record)
        record["prefix_mean_gradient"] = total_gradient.double().norm().item() / (i + 1)
        record["finite_components"] = {k: v.numel() for k, v in vectors.items()}
        record["nonfinite_components"] = 0  # geometry fails closed on any nonfinite dot product
        del loss, terms, trace, vectors
        if progress:
            progress(record)
    return {
        "mode": cfg["model"]["mode"],
        "parameters": sum(p.numel() for p in params),
        "stages": stages,
        "mean_gradient": total_gradient.double().norm().item() / len(stages),
        "stage2_over_others": stages[1]["combined"]
        / max(1e-30, sum(s["combined"] for s in stages if s["stage"] != 2)),
    }

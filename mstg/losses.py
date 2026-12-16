"""FP32 objectives with stage averaging, frozen target paths and live prediction paths."""

import torch
from torch.nn import functional as F


def content(pred, target):
    return sum(F.mse_loss(F.avg_pool2d(pred, k), F.avg_pool2d(target, k)) for k in (1, 2, 4))


def bce(logits, real):
    return F.binary_cross_entropy_with_logits(
        logits.float(), torch.full_like(logits, float(real)).float()
    )


def points(heat, temp):
    """Soft-argmax coordinates in [0,1] across each axis."""
    h, w = heat.shape[-2:]
    prob = (heat.float().flatten(2) / temp).softmax(-1).view_as(heat)
    x = (prob.sum(-2) * torch.linspace(0, 1, w, device=heat.device)).sum(-1)
    y = (prob.sum(-1) * torch.linspace(0, 1, h, device=heat.device)).sum(-1)
    return torch.stack((x, y), -1)


def reliable(heat, threshold):
    """Reliability mask for monitoring or detached targets, never a generated loss weight."""
    flat = heat.detach().flatten(2)
    return torch.isfinite(flat).all(-1) & (flat.amax(-1) >= threshold)


def landmarks(pred, target, temp, threshold):
    target = target.detach()
    confidence = target.flatten(2).amax(-1)
    valid = reliable(target, threshold)
    weights = torch.where(valid, confidence.clamp(0, 1), 0)
    delta = points(pred, temp) - points(torch.where(valid[:, :, None, None], target, 0.0), temp)
    loss = (delta.abs().sum(-1) * weights).sum() / weights.sum().clamp_min(1e-8)
    return loss, (weights > 0).float().mean()


def objective(outputs, d, batch, disc, features, cfg, weights, *, pose_trace=None):
    """All images are matched in stage-major order. The negative stays differentiable."""
    steps = len(outputs)
    y = torch.cat(outputs).float()
    t = batch["targets"].transpose(0, 1).flatten(0, 1)
    terms = {"content": content(y, t)}
    details = {}
    if len(weights) > 1:
        keys = [
            (s, int(a) - 15 * j)
            for j in range(1, steps + 1)
            for s, a in zip(batch["subject_id"], batch["angle"])
        ]
        emb = features.target("identity", t, keys)
        terms["identity"] = (1 - F.cosine_similarity(features.identity(y), emb)).mean()
        positive = features.target("pose", t, keys)
        anchor = features.pose(y)
        previous = features.pose(batch["input"])
        ratios = []
        distances = []
        for a, p, n, w in zip(anchor, positive, previous, cfg["pose_weights"], strict=True):
            negative = torch.cat([n, a[: -len(n)]])
            scale = a[0].numel() ** 0.5
            denom = (a - negative).flatten(1).norm(dim=1) / scale
            distances.append(denom.detach().mean())
            positive_rms = (a - p).flatten(1).norm(dim=1) / scale
            stabilized = denom + cfg["epsilon"]
            ratio = positive_rms / stabilized
            ratios.append(w * ratio.mean())
            if pose_trace is not None:
                pose_trace.append((a[0].numel(), positive_rms, denom, stabilized, ratio))
        terms["pose"] = sum(ratios)
        details["pose_distance"] = torch.stack(distances).mean()
        terms["adv"] = bce(disc(y), True)
        if "landmark" in weights:
            if not all(int(a) == 15 * steps for a in batch["angle"]):
                raise ValueError("Frontal supervision only")
            target = features.target("heat", batch["targets"][:, -1], keys[-len(outputs[-1]) :])
            generated = features.heat(outputs[-1].float())
            loss, coverage = landmarks(generated, target, cfg["temperature"], cfg["confidence"])
            terms["landmark"] = loss
            details["coverage"] = coverage
            details["target_coverage"] = coverage
            details["generated_coverage"] = reliable(generated, cfg["confidence"]).float().mean()
            details["joint_coverage"] = (
                (reliable(generated, cfg["confidence"]) & reliable(target, cfg["confidence"]))
                .float()
                .mean()
            )
            details["landmark_skipped"] = (coverage == 0).float()
        if "deg" in weights:
            terms["deg"] = F.mse_loss(d.float(), batch["degradation"])
    weighted = {f"weighted_{k}": weights[k] * v for k, v in terms.items()}
    return sum(weighted.values()), {**terms, **weighted, **details}

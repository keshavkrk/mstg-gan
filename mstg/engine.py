"""Alternating GAN updates. A window contains only CPU batches between the D and G passes."""

from pathlib import Path

import torch
from torch.nn import functional as F

from .features import Features
from .losses import bce, objective
from .models import MSTG, Discriminator, Estimator
from .runtime import strip


def move(batch, device):
    return {
        k: (v.to(device, non_blocking=True) if k in ("input", "targets", "degradation") else v)
        for k, v in batch.items()
    }


def transfer(model, state):
    keys = model.stg.load_state_dict(state, strict=False)
    expected = {k for k in model.stg.state_dict() if ".condition." in k}
    if keys.unexpected_keys or (keys.missing_keys and set(keys.missing_keys) != expected):
        raise ValueError(f"Unexpected transfer mismatch: {keys}")


class Engine:
    def __init__(self, cfg: dict, phase: str):
        self.cfg = cfg
        self.phase = phase
        p = self.spec = cfg["phases"][phase]
        self.device = device = cfg["device"]
        self.est = phase == "estimator"
        self.d = None
        self.weights = cfg["loss"].copy()
        if self.est:
            self.g = Estimator().to(device)
        else:
            self.g = MSTG(cfg["model"], p.get("condition", False), cfg["recompute"]).to(device)
            self.d = Discriminator(cfg["disc"]).to(device)
            if p.get("warm"):
                for k, v in self.g.named_parameters():
                    v.requires_grad_(".condition." in k)
            if self.g.estimator is not None:
                self.g.estimator.requires_grad_(bool(p.get("joint")))
            names = ["identity", "pose"]
            if p.get("landmark"):
                names.append("landmarks")
                self.weights["landmark"] = cfg["lm"]
            if p.get("joint"):
                self.weights["deg"] = cfg["deg"]
            self.features = Features(cfg, names).to(device)
        self.optim = {}
        params = [
            v
            for k, v in self.g.named_parameters()
            if v.requires_grad and not k.startswith("estimator.")
        ]
        groups = [{"params": params}]
        if p.get("joint"):
            groups.append({"params": self.g.estimator.parameters(), "lr": cfg["lr"] * 0.1})
        for name, parameters in [
            ("G", groups),
            ("D", self.d.parameters() if self.d is not None else None),
        ]:
            if parameters is not None:
                self.optim[name] = torch.optim.Adam(
                    parameters, lr=cfg["lr"], betas=tuple(cfg["betas"])
                )
        self.schedulers = {
            k: torch.optim.lr_scheduler.ExponentialLR(opt, cfg["decay"])
            for k, opt in self.optim.items()
        }
        self.scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])

    def pack(self):
        return {
            "generator": None if self.est else self.g.stg.state_dict(),
            "discriminator": None if self.est else self.d.state_dict(),
            "estimator": self.g.state_dict()
            if self.est
            else self.g.estimator.state_dict()
            if self.g.estimator is not None
            else None,
            "optim": {k: v.state_dict() for k, v in self.optim.items()},
            "schedulers": {k: v.state_dict() for k, v in self.schedulers.items()},
            "scaler": self.scaler.state_dict(),
        }

    def initialize(self, state, estimator=None, resume=False):
        if self.est:
            self.g.load_state_dict(state["estimator"])
        else:
            if resume:
                self.g.stg.load_state_dict(state["generator"])
            else:
                transfer(self.g, state["generator"])
            self.d.load_state_dict(state["discriminator"])
            if self.g.estimator is not None:
                self.g.estimator.load_state_dict(
                    state["estimator"] if estimator is None else estimator
                )
        if resume:
            for k, v in self.optim.items():
                v.load_state_dict(state["optim"][k])
                self.schedulers[k].load_state_dict(state["schedulers"][k])
            self.scaler.load_state_dict(state["scaler"])

    def autocast(self):
        return torch.autocast(self.device, enabled=self.cfg["amp"])

    def step(self, name):
        opt = self.optim[name]
        self.scaler.unscale_(opt)
        params = [p for group in opt.param_groups for p in group["params"] if p.grad is not None]
        if not params:
            raise RuntimeError(f"No gradients for {name}")
        # Do not multiply overflowing gradients by inf/inf. AMP must reach
        # scaler.step and update so it can skip the affected optimizer and back off.
        norm = torch.nn.utils.get_total_norm(
            [p.grad for p in params], error_if_nonfinite=not self.scaler.is_enabled()
        )
        if (
            self.scaler.is_enabled()
            and not torch.isfinite(norm)
            and all(torch.isfinite(p.grad).all() for p in params)
        ):
            raise FloatingPointError(f"{name} gradient norm overflow")
        self.scaler.step(opt)
        opt.zero_grad(set_to_none=True)
        return norm.detach()

    def train_window(self, batches, epoch, sample: Path | None = None, content_only=False):
        self.g.train()
        if not self.est and self.g.estimator is not None and not self.spec.get("joint"):
            self.g.estimator.eval()
        gan = not self.est and not content_only and epoch >= self.spec.get("content_epochs", 0)
        total = sum(len(b["input"]) for b in batches)
        log = {}
        if gan:
            self.d.train().requires_grad_(True)
            for cpu in batches:
                b = move(cpu, self.device)
                with torch.no_grad(), self.autocast():
                    ys, _ = self.g(b["input"], b["targets"].size(1))
                real = b["targets"].transpose(0, 1).flatten(0, 1)
                fake = torch.cat(ys).detach()
                with self.autocast():
                    d_loss = 0.5 * (bce(self.d(real), True) + bce(self.d(fake), False))
                part = d_loss * len(cpu["input"]) / total
                if not torch.isfinite(part):
                    raise FloatingPointError("Nonfinite discriminator loss")
                self.scaler.scale(part).backward()
                log["D"] = log.get("D", 0) + part.detach()
            log["grad_D"] = self.step("D")
            self.d.requires_grad_(False)
            del fake, real, ys
        for i, cpu in enumerate(batches):
            b = move(cpu, self.device)
            with self.autocast():
                if self.est:
                    estimate = self.g(b["input"])
                else:
                    ys, estimate = self.g(b["input"], b["targets"].size(1))
            if self.est:
                loss = F.mse_loss(estimate.float(), b["degradation"])
                terms = {"deg": loss}
            else:
                weights = self.weights if gan else {"content": 1.0}
                loss, terms = objective(ys, estimate, b, self.d, self.features, self.cfg, weights)
                if sample and i == 0:
                    strip(sample, [b["input"][0], *[x[0] for x in ys], b["targets"][0, -1]])
            fraction = len(cpu["input"]) / total
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite generator or estimator loss")
            self.scaler.scale(loss * fraction).backward()
            for k, v in dict(terms, G=loss).items():
                log[k] = log.get(k, 0) + v.detach() * fraction
        log["grad_G"] = self.step("G")
        self.scaler.update()
        if self.scaler.is_enabled():
            log["amp_scale"] = self.scaler.get_scale()
            for name in ("D", "G"):
                key = f"grad_{name}"
                if key in log:
                    skipped = not torch.isfinite(log[key])
                    log[f"amp_skipped_{name}"] = int(skipped)
                    if skipped:
                        del log[key]
        return {k: float(v) for k, v in log.items()}

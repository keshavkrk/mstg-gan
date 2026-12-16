"""Synthetic FSTMM comparison and optional five-stage generator check. No training."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from mstg.config import load
from mstg.models import FSTMM, MSTG
from mstg.texture import QCOTexture


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def check_gradients(tensors):
    for name, tensor in tensors:
        grad = tensor.grad
        if grad is None or not torch.isfinite(grad).all() or not grad.count_nonzero():
            raise RuntimeError(f"Missing, zero or nonfinite gradient at {name}")


def saved_bytes(module, inputs):
    """Count unique non-input, non-parameter storages saved for one backward."""
    excluded = {x.untyped_storage().data_ptr() for x in [*inputs, *module.parameters()]}
    saved = {}

    def record(x):
        s = x.untyped_storage()
        if s.data_ptr() not in excluded:
            saved[s.data_ptr()] = s.nbytes()
        return x

    with torch.autograd.graph.saved_tensors_hooks(record, lambda x: x):
        module(inputs)
    return sum(saved.values())


def compare(device, repeat):
    torch.manual_seed(42)
    inputs = [
        torch.rand(1, 32 * k, 256 // k, 256 // k, device=device, requires_grad=True)
        for k in (2, 4, 8)
    ]
    target = torch.randn(1, 64, 32, 32, device=device)
    for mode, branch in (
        ("local_stats", FSTMM(32, 64, "local_stats")),
        ("qco_v1", QCOTexture(32, 64)),
    ):
        branch.to(device)
        times = []
        for i in range(3 + repeat):
            branch.zero_grad(set_to_none=True)
            for x in inputs:
                x.grad = None
            sync(device)
            start = perf_counter()
            y = branch(inputs)
            sync(device)
            mid = perf_counter()
            y.backward(target)
            sync(device)
            end = perf_counter()
            if y.shape != target.shape or not torch.isfinite(y).all():
                raise RuntimeError("Invalid texture")
            check_gradients([*enumerate(inputs), *branch.named_parameters()])
            if i >= 3:
                times.append(((mid - start) * 1000, (end - mid) * 1000))
        print(
            json.dumps(
                {
                    "mode": mode,
                    "parameters": sum(p.numel() for p in branch.parameters()),
                    "saved_bytes": saved_bytes(branch, inputs),
                    "input_grad_norms": [x.grad.norm().item() for x in inputs],
                    "median_ms": [median(v) for v in zip(*times)],
                    "forward_backward_ms": times,
                }
            ),
            flush=True,
        )


def recursive(device, amp):
    cfg = load(Path("configs/qco_qualification.yaml"))
    torch.manual_seed(42)
    image = torch.randn(1, 3, 256, 256, device=device)
    for mode in ("local_stats", "qco_v1"):
        torch.manual_seed(42)
        net = MSTG(dict(cfg["model"], mode=mode), condition=True, recompute=True).to(device)
        x = image.clone().requires_grad_()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sync(device)
        start = perf_counter()
        with torch.autocast(device, enabled=amp):
            outputs, _ = net(x, 5)
            # FP32 isolates the full recursive path. In half precision test
            # stage-wise supervision with loss scaling, as in the training engine.
            supervised = outputs if amp else outputs[-1:]
            loss = torch.stack([y.float().square().mean() for y in supervised]).mean()
        outputs[0].retain_grad()
        scale = 1024 if amp else 1
        (loss * scale).backward()
        sync(device)
        elapsed = perf_counter() - start
        if len(outputs) != 5 or any(
            y.shape != x.shape or not torch.isfinite(y).all() for y in outputs
        ):
            raise RuntimeError("Invalid generator output")
        check_gradients([("input", x), ("stage1", outputs[0]), *net.stg.fstmm.named_parameters()])
        print(
            json.dumps(
                {
                    "recursive": mode,
                    "stages": len(outputs),
                    "loss": loss.item(),
                    "elapsed_s": elapsed,
                    "supervised_stages": len(supervised),
                    "loss_scale": scale,
                    "input_grad_norm": x.grad.double().norm().item() / scale,
                    "stage1_grad_norm": outputs[0].grad.double().norm().item() / scale,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
                    if device == "cuda"
                    else None,
                }
            ),
            flush=True,
        )
        del outputs, supervised, loss, net, x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--recursive", action="store_true", help="Also run both full generators")
    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast in recursion only")
    args = parser.parse_args()
    if args.repeat < 1 or (args.amp and (args.device != "cuda" or not args.recursive)):
        parser.error("Use positive repeats and request AMP only with CUDA recursion")
    torch.set_num_threads(4)
    print(
        torch.__version__,
        torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "threads",
        torch.get_num_threads(),
        "recursive AMP",
        args.amp,
        flush=True,
    )
    compare(args.device, args.repeat)
    if args.recursive:
        recursive(args.device, args.amp)

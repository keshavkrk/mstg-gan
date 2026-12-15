"""Local-only feature adapters. The smoke profile uses analytical test functions."""

from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.vgg import cfgs, make_layers

from .data import digest
from .models import resize

FILES = {
    "identity": "sphere20a_20171020.pth",
    "pose": "vgg19-dcbb9e9d.pth",
    "landmarks": "2DFAN4-cd938726ad.zip",
    "arc": "w600k_r50.onnx",
    "lpips": "alexnet-owt-7be5be79.pth",
}


def resources(folder: Path, names):
    paths = {k: folder / FILES[k] for k in names}
    missing = [p.name for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {', '.join(missing)} in {folder}. Follow GPU_HANDOVER.md")
    return {k: digest(p) for k, p in paths.items()}


class Sphere20(nn.Module):
    """sphere20a embedding, excluding the training classifier."""

    depths = (1, 2, 4, 1)

    def __init__(self, path):
        super().__init__()
        channels = 3
        for i, blocks in enumerate(self.depths, 1):
            width = 32 * 2**i
            for j in range(1, 2 * blocks + 2):
                self.add_module(
                    f"conv{i}_{j}", nn.Conv2d(channels, width, 3, 2 if j == 1 else 1, 1)
                )
                self.add_module(f"relu{i}_{j}", nn.PReLU(width))
                channels = width
        self.fc5 = nn.Linear(512 * 7 * 6, 512)
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc6.")})

    def layer(self, x, i, j):
        return getattr(self, f"relu{i}_{j}")(getattr(self, f"conv{i}_{j}")(x))

    def forward(self, x):
        x = resize(x, (112, 96)).flip(1) * (127.5 / 128)
        for i, blocks in enumerate(self.depths, 1):
            x = self.layer(x, i, 1)
            for j in range(2, 2 * blocks + 1, 2):
                x = x + self.layer(self.layer(x, i, j), i, j + 1)
        return self.fc5(x.flatten(1))


class Pose(nn.Module):
    def __init__(self, path, layers):
        super().__init__()
        self.indices = layers
        self.net = make_layers(cfgs["E"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.net.load_state_dict({k[9:]: v for k, v in state.items() if k.startswith("features.")})
        self.net = self.net[: max(layers) + 1]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, x):
        x = ((x + 1) * 0.5 - self.mean) / self.std
        result = []
        for j, module in enumerate(self.net):
            x = module(x)
            if j in self.indices:
                result.append(x)
        return result


class Features(nn.Module):
    def __init__(self, cfg, names):
        super().__init__()
        self.smoke = cfg["smoke"]
        self.cache = OrderedDict()
        self.capacity = cfg["cache"]
        self.layers = cfg["layers"]
        if not self.smoke:
            root = Path(cfg["weights"])
            if "identity" in names:
                self.sphere = Sphere20(root / FILES["identity"])
            if "pose" in names:
                self.vgg = Pose(root / FILES["pose"], self.layers)
            if "landmarks" in names:
                self.fan = torch.jit.load(str(root / FILES["landmarks"]), map_location="cpu")
        self.eval().requires_grad_(False)

    def identity(self, x):
        if self.smoke:
            return F.adaptive_avg_pool2d(x, 4).flatten(1)
        return self.sphere(x)

    def pose(self, x):
        if self.smoke:
            return [F.avg_pool2d(x, 2**j) for j in range(len(self.layers))]
        return self.vgg(x)

    def heat(self, x):
        if self.smoke:
            return F.avg_pool2d((x + 1) / 2, 4)
        heat = self.fan(resize((x + 1) / 2, (256, 256)))
        if isinstance(heat, (list, tuple)):
            heat = heat[-1]
        if heat.ndim != 4 or heat.size(1) != 68:
            raise ValueError("Expected B x 68 FAN heatmaps")
        return heat

    @torch.no_grad()
    def target(self, kind, x, keys):
        """Bounded CPU cache scoped to this run, feature network and immutable manifest."""
        chunks = []
        for k, im in zip(keys, x, strict=True):
            key = (kind, k)
            if key not in self.cache:
                result = getattr(self, kind)(im[None])
                self.cache[key] = [
                    t.cpu() for t in (result if isinstance(result, list) else [result])
                ]
            self.cache.move_to_end(key)
            chunks.append(self.cache[key])
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        result = [torch.cat(ts).to(x.device) for ts in zip(*chunks)]
        return result if kind == "pose" else result[0]

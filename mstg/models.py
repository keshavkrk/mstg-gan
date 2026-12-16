"""Shared STG core and optional internal conditioning."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.ops import DeformConv2d

from .texture import QCOTexture


def conv(i, o, stride=1, d=1):
    return nn.Conv2d(i, o, 3, stride, padding=d, dilation=d)


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(conv(c, c), nn.ReLU(), conv(c, c))

    def forward(self, x):
        return x + self.net(x)


def group(c):
    return [Residual(c) for _ in range(3)]


class Encoder(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.stem = conv(3, w)
        self.levels = nn.ModuleList(
            nn.Sequential(*group(c), conv(c, 2 * c, 2), nn.ReLU()) for c in (w, 2 * w, 4 * w)
        )

    def forward(self, x):
        if x.ndim != 4 or x.size(1) != 3 or any(n % 8 for n in x.shape[-2:]):
            raise ValueError("Expected BCHW RGB with both dimensions divisible by 8")
        features = []
        x = self.stem(x)
        for level in self.levels:
            x = level(x)
            features.append(x)
        return features


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class FSTMM(nn.Module):
    """Section III.B fusion with the plan's local_stats approximation."""

    def __init__(self, w, t, mode):
        super().__init__()
        if mode != "local_stats":
            raise ValueError("Unknown texture mode")
        self.project = nn.Conv2d(14 * w, t, 1)
        self.refine = nn.Sequential(conv(3 * t, t), nn.ReLU(), conv(t, t))

    def forward(self, features):
        size = features[-1].shape[-2:]
        z = self.project(torch.cat([resize(x, size) for x in features], 1))
        with torch.autocast(z.device.type, enabled=False):
            z = z.float()
            mean = F.avg_pool2d(z, 3, 1, 1, count_include_pad=False)
            var = (
                F.avg_pool2d(z.square(), 3, 1, 1, count_include_pad=False) - mean.square()
            ).clamp_min(0)
        return self.refine(torch.cat([z, mean, var], 1))


class DilatedGate(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.feature = conv(c, c, d=d)
        self.gate = conv(c, c, d=d)

    def forward(self, x):
        return self.feature(x).relu() * self.gate(x).sigmoid()


class FGDB(nn.Module):
    """Equation 5 with deformable sampling and a texture gate in FP32."""

    def __init__(self, c, t):
        super().__init__()
        self.offset = conv(t, 18)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.gate = conv(t, c)
        self.dcn = DeformConv2d(c, c, 3, padding=1)

    def forward(self, x, texture):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            texture = resize(texture.float(), x.shape[-2:])
            return x + self.gate(texture).sigmoid() * self.dcn(x, self.offset(texture))


class Condition(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 2 * c))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, d):
        if d is None or d.shape != (len(x), 4):
            raise ValueError("Expected B x 4 estimates")
        gamma, beta = self.net(d)[:, :, None, None].chunk(2, 1)
        return (1 + gamma) * x + beta


class DecoderLevel(nn.Module):
    def __init__(self, c, t, condition):
        super().__init__()
        self.condition = Condition(c) if condition else None
        self.fgdb = FGDB(c, t)
        self.up = nn.Sequential(*group(c), nn.ConvTranspose2d(c, c // 2, 4, 2, 1), nn.ReLU())

    def forward(self, x, texture, d):
        if self.condition is not None:
            x = self.condition(x, d)
        return self.up(self.fgdb(x, texture))


class STG(nn.Module):
    def __init__(
        self,
        width=32,
        texture=64,
        mode="local_stats",
        dilations=(1, 2, 4, 8, 4, 2),
        condition=False,
    ):
        super().__init__()
        w = width
        if len(dilations) != 6:
            raise ValueError("Six DGG blocks required")
        self.encoder = Encoder(w)
        self.fstmm = QCOTexture(w, texture) if mode == "qco_v1" else FSTMM(w, texture, mode)
        self.dgg = nn.Sequential(*(DilatedGate(8 * w, d) for d in dilations))
        self.decoder = nn.ModuleList(
            DecoderLevel(c, texture, condition) for c in (8 * w, 4 * w, 2 * w)
        )
        self.output = nn.Sequential(conv(w, 3), nn.Tanh())

    def forward(self, x, d=None):
        features = self.encoder(x)
        texture = self.fstmm(features)
        x = self.dgg(features[-1])
        for level in self.decoder:
            x = level(x, texture, d)
        return self.output(x)


class Estimator(nn.Sequential):
    def __init__(self):
        super().__init__(
            conv(3, 32, 2),
            nn.ReLU(),
            conv(32, 64, 2),
            nn.ReLU(),
            conv(64, 128, 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 4),
            nn.Sigmoid(),
        )


class MSTG(nn.Module):
    def __init__(self, model: dict, condition=False, recompute=False):
        super().__init__()
        self.stg = STG(**model, condition=condition)
        self.estimator = Estimator() if condition else None
        self.recompute = recompute

    def forward(self, x: Tensor, steps: int) -> tuple[list[Tensor], Tensor | None]:
        if not 0 <= steps <= 5:
            raise ValueError("Supported stage count is 0 through 5")
        d = self.estimator(x) if self.estimator is not None else None
        outputs = []
        for _ in range(steps):
            if self.recompute and self.training:
                x = checkpoint(self.stg, x, d, use_reentrant=False)
            else:
                x = self.stg(x, d)
            outputs.append(x)
        return outputs, d


class Discriminator(nn.Sequential):
    def __init__(self, width=64):
        layers = []
        c = 3
        for j, (o, stride) in enumerate(
            zip((width, 2 * width, 4 * width, 8 * width, 1), (2, 2, 2, 1, 1))
        ):
            layers.append(nn.Conv2d(c, o, 4, stride, 1))
            if 0 < j < 4:
                layers.append(nn.InstanceNorm2d(o))
            if j < 4:
                layers.append(nn.LeakyReLU(0.2))
            c = o
        super().__init__(*layers)

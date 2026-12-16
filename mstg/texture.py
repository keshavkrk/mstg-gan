"""Zhu-style statistical texture branch. See docs/fstmm_implementation.md for conventions."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def similarities(x: Tensor, valid: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Eq. 1 over B,C,P features. Only real sites participate in the regional mean."""
    if valid is None:
        g = x.mean(-1)
    else:
        g = (x * valid[:, None]).sum(-1) / valid.sum(-1, keepdim=True)
    directions = F.normalize(x, dim=1, eps=1e-6)
    axis = F.normalize(g, dim=1, eps=1e-6)
    return (directions * axis.unsqueeze(-1)).sum(1), g


def quantize(scores: Tensor, bins: int, valid: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Return B,N midpoints and B,N,P weights using Zhu's released support convention."""
    if valid is None:
        lo, hi = (scores.amin(-1, keepdim=True), scores.amax(-1, keepdim=True))
    else:
        lo = scores.masked_fill(~valid, torch.inf).amin(-1, keepdim=True)
        hi = scores.masked_fill(~valid, -torch.inf).amax(-1, keepdim=True)
    step = (hi - lo) / bins
    index = torch.arange(bins, device=scores.device, dtype=scores.dtype)
    levels = lo + (index + 0.5) * step
    distance = (levels.unsqueeze(-1) - scores.unsqueeze(1)).abs()
    support = step.unsqueeze(-1)
    weights = torch.where(distance < support, 1 - distance, 0.0)
    # Indistinguishable midpoints share one unit of mass per site.
    weights = torch.where(support <= torch.finfo(scores.dtype).eps, 1.0 / bins, weights)
    if valid is not None:
        weights = weights * valid[:, None]
    return levels, weights


def distribution(counts: Tensor) -> Tensor:
    """Normalize per sample across the final axis. Empty pair sets stay zero."""
    return counts / counts.sum(-1, keepdim=True).clamp_min(1e-6)


def horizontal_pairs(weights: Tensor, width: int) -> Tensor:
    """Eqs. 6–7. Contract sites directly, excluding row and regional boundaries."""
    grid = weights.unflatten(-1, (-1, width))
    left = grid[..., :-1].flatten(2)
    right = grid[..., 1:].flatten(2)
    counts = left.bmm(right.transpose(1, 2))
    return distribution(counts.flatten(1)).view_as(counts)


def _axis(length: int, side: int, device: torch.device) -> tuple[Tensor, Tensor]:
    # Invert nearest-neighbor upsampling so each pixel has exactly one region.
    boundaries = (torch.arange(side + 1, device=device) * length + side - 1) // side
    offsets = torch.arange((length + side - 1) // side, device=device)
    sites = boundaries[:-1, None] + offsets
    return sites.clamp_max(length - 1), sites < boundaries[1:, None]


def regions(x: Tensor, side: int) -> tuple[Tensor, Tensor, int]:
    """Tile B,C,H,W into B*side²,C,P plus a validity mask for uneven tile sizes."""
    b, c, h, w = x.shape
    if side > min(h, w):
        raise ValueError("Pyramid needs at least one site per region")
    rows, rv = _axis(h, side, x.device)
    cols, cv = _axis(w, side, x.device)
    idx = rows[:, None, :, None] * w + cols[None, :, None, :]
    valid = rv[:, None, :, None] & cv[None, :, None, :]
    tiles = x.flatten(2).index_select(2, idx.flatten()).view(b, c, side**2, -1)
    return (
        tiles.transpose(1, 2).reshape(b * side**2, c, -1),
        valid.reshape(side**2, -1).repeat(b, 1),
        cols.size(1),
    )


class Descriptors(nn.Module):
    """Learned encoding of level coordinates, mass and mean (Eqs. 5, 8)."""

    def __init__(self, axes: int, channels: int, t: int):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv1d(axes + 1, t, 1, bias=False),
            nn.LeakyReLU(),
            nn.Conv1d(t, 2 * t, 1, bias=False),
            nn.ReLU(),
            nn.Conv1d(2 * t, 2 * t, 1, bias=False),
        )
        self.context = nn.Linear(channels, 2 * t, bias=False)
        self.norm = nn.GroupNorm(1, 2 * t)

    def forward(self, statistics: Tensor, mean: Tensor) -> Tensor:
        # Split the linear map on [embedding, mean] to avoid repeating the mean.
        tokens = self.encode(statistics) + self.context(mean).unsqueeze(-1)
        return self.norm(tokens).relu()


def propagate(key: Tensor, query: Tensor, value: Tensor) -> Tensor:
    """Eqs. 10–11 with columns as receiving levels."""
    graph = (key.transpose(1, 2) @ query).softmax(dim=1)
    return value @ graph


class Enhancement(nn.Module):
    """Global 128-level graph and spatial reassignment."""

    def __init__(self, t: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4 * t, 4 * t, 3, padding=1, bias=False),
            nn.GroupNorm(1, 4 * t),
            nn.LeakyReLU(),
            nn.Conv2d(4 * t, 2 * t, 1, bias=False),
        )
        self.describe = Descriptors(1, 2 * t, t)
        self.projections = nn.Conv1d(2 * t, 6 * t, 1, bias=False)
        self.reconstruct = nn.Sequential(
            nn.Conv1d(2 * t, 4 * t, 1, bias=False), nn.GroupNorm(1, 4 * t), nn.ReLU()
        )

    def forward(self, x: Tensor) -> Tensor:
        scores, mean = similarities(self.features(x).flatten(2))
        levels, weights = quantize(scores, 128)
        histogram = distribution(weights.sum(-1))
        nodes = self.describe(torch.stack((levels, histogram), dim=1), mean)
        mixed = propagate(*self.projections(nodes).chunk(3, dim=1))
        return (self.reconstruct(mixed) @ weights).view_as(x)


class RegionalTexture(nn.Module):
    """One PTFEM scale, with eight levels per axis and 64 ordered pairs."""

    def __init__(self, side: int, t: int):
        super().__init__()
        self.side = side
        self.describe = Descriptors(2, 4 * t, t)
        self.transform = nn.Sequential(
            nn.Conv1d(2 * t, 2 * t, 1, bias=False), nn.GroupNorm(1, 2 * t)
        )

    def forward(self, x: Tensor) -> Tensor:
        tiles, valid, width = regions(x, self.side)
        scores, mean = similarities(tiles, valid)
        levels, weights = quantize(scores, 8, valid)
        pairs = horizontal_pairs(weights, width)
        first = levels.unsqueeze(-1).expand_as(pairs)
        stats = torch.stack((first, first.transpose(1, 2), pairs), dim=1).flatten(2)
        codes = self.transform(self.describe(stats, mean)).mean(-1)
        grid = codes.view(len(x), self.side, self.side, -1).permute(0, 3, 1, 2)
        return F.interpolate(grid, size=x.shape[-2:], mode="nearest")


class QCOTexture(nn.Module):
    """qco_v1. Fuse three encoder grids, TEM and four PTFEM scales into FGDB guidance."""

    def __init__(self, w: int, t: int):
        super().__init__()
        self.width = w
        self.embed = nn.Sequential(
            nn.Conv2d(14 * w, 4 * t, 1, bias=False), nn.GroupNorm(1, 4 * t), nn.ReLU()
        )
        self.enhance = Enhancement(t)
        self.reduce = nn.Conv2d(8 * t, 4 * t, 1, bias=False)
        self.scales = nn.ModuleList(RegionalTexture(s, t) for s in (1, 2, 3, 6))
        self.merge = nn.Sequential(
            nn.Conv2d(8 * t, 4 * t, 1, bias=False), nn.GroupNorm(1, 4 * t), nn.ReLU()
        )
        self.output = nn.Conv2d(12 * t, t, 1)

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        if len(features) != 3:
            raise ValueError("Expected three encoder feature maps")
        b, _, h, w = features[-1].shape
        for i, x in enumerate(features):
            scale = 4 >> i
            if x.shape != (b, self.width * (2 << i), h * scale, w * scale):
                raise ValueError(f"Invalid encoder level {i + 1} for QCO")
        # Keep projections and all support decisions in FP32 under autocast.
        with torch.autocast(features[-1].device.type, enabled=False):
            maps = [F.avg_pool2d(x.float(), 4 >> i) for i, x in enumerate(features[:2])]
            base = self.embed(torch.cat([*maps, features[-1].float()], dim=1))
            local = torch.cat((base, self.enhance(base)), dim=1)
            shared = self.reduce(local)
            context = self.merge(torch.cat([layer(shared) for layer in self.scales], dim=1))
            return self.output(torch.cat((local, context), dim=1))

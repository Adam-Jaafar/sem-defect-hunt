"""Steerable oriented line-operator filter bank (inspired by ATHENA Day 25 ShapeNet).

Implements zero-DC, unit-energy 2nd-derivative-of-Gaussian line kernels
K_{theta, sigma, length} for crack, grain-boundary, and interconnect bridge contrast.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AnalyticLineBank(nn.Module):
    """Parameter-efficient steerable oriented line filter bank."""

    def __init__(self, n_angles: int = 8, kernel_size: int = 17, learnable: bool = False) -> None:
        super().__init__()
        self.n_angles = n_angles
        self.kernel_size = kernel_size
        combos = [(i, s, l) for i in range(n_angles) for s in (0.75, 1.35) for l in (2.3, 4.3)]
        self.register_buffer("angle_index", torch.tensor([c[0] for c in combos], dtype=torch.long))
        self.register_buffer("base_angle", torch.arange(n_angles, dtype=torch.float32) * (math.pi / n_angles))
        self.angle_offset = nn.Parameter(torch.zeros(n_angles), requires_grad=learnable)
        self.raw_sigma = nn.Parameter(
            torch.tensor([self._inv_sigmoid(c[1], 0.45, 2.4) for c in combos], dtype=torch.float32),
            requires_grad=learnable,
        )
        self.raw_length = nn.Parameter(
            torch.tensor([self._inv_sigmoid(c[2], 1.5, 6.0) for c in combos], dtype=torch.float32),
            requires_grad=learnable,
        )
        half = kernel_size // 2
        yy, xx = torch.meshgrid(
            torch.arange(-half, half + 1, dtype=torch.float32),
            torch.arange(-half, half + 1, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer("xx", xx)
        self.register_buffer("yy", yy)

    @staticmethod
    def _inv_sigmoid(value: float, lo: float, hi: float) -> float:
        p = (value - lo) / (hi - lo)
        return math.log(p / (1.0 - p))

    def parameters_physical(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        angles = self.base_angle + (math.pi / (2.0 * self.n_angles)) * torch.tanh(self.angle_offset)
        sigma = 0.45 + 1.95 * torch.sigmoid(self.raw_sigma)
        length = 1.5 + 4.5 * torch.sigmoid(self.raw_length)
        return angles[self.angle_index], sigma, length

    def kernels(self) -> torch.Tensor:
        """Return (N_filters, 1, K, K) zero-DC unit-L2 oriented line kernels."""
        theta, sigma, length = self.parameters_physical()
        t = theta[:, None, None]
        s2 = (sigma[:, None, None]) ** 2
        l2 = (length[:, None, None]) ** 2
        u = self.xx[None] * torch.cos(t) + self.yy[None] * torch.sin(t)
        v = -self.xx[None] * torch.sin(t) + self.yy[None] * torch.cos(t)
        env = torch.exp(-(u * u) / (2.0 * l2) - (v * v) / (2.0 * s2))
        k = (1.0 - (v * v) / s2) * env
        # Remove finite-support DC bias weighted by localized envelope, then unit-normalize.
        k = k - (k.sum(dim=(-2, -1), keepdim=True) / (env.sum(dim=(-2, -1), keepdim=True) + 1e-8)) * env
        norm = torch.sqrt((k * k).sum(dim=(-2, -1), keepdim=True) + 1e-12)
        return (k / norm).unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply bank to (B, 1, H, W) tensor and return max absolute oriented response map."""
        resp = F.conv2d(x, self.kernels(), padding=self.kernel_size // 2)
        return resp.abs().amax(dim=1, keepdim=True)


def compute_line_response_map(gray: np.ndarray) -> np.ndarray:
    """Compute normalized steerable line-energy map for an SEM grayscale array."""
    norm = (gray.astype(np.float32) - float(np.mean(gray))) / (float(np.std(gray)) + 1e-6)
    tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0)
    bank = AnalyticLineBank(n_angles=8, kernel_size=17, learnable=False)
    with torch.no_grad():
        out = bank(tensor).squeeze(0).squeeze(0).numpy()
    return out

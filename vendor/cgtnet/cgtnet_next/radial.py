"""Smooth radial features for periodic CGTNet messages."""

from __future__ import annotations

import math

import torch
from torch import nn


class C3Envelope(nn.Module):
    """Compact seventh-order cutoff with zero derivatives through order three."""

    def __init__(self, cutoff: float) -> None:
        super().__init__()
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        self.cutoff = float(cutoff)

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        x = distance / self.cutoff
        polynomial = 1 - 35 * x**4 + 84 * x**5 - 70 * x**6 + 20 * x**7
        return torch.where((x >= 0) & (x < 1), polynomial, torch.zeros_like(x))


class BesselBasis(nn.Module):
    """Sine Bessel basis multiplied by a C3 cutoff envelope."""

    def __init__(self, num_radial: int, cutoff: float) -> None:
        super().__init__()
        if num_radial <= 0:
            raise ValueError("num_radial must be positive")
        self.num_radial = int(num_radial)
        self.cutoff = float(cutoff)
        self.envelope = C3Envelope(cutoff)
        self.register_buffer(
            "frequencies",
            torch.arange(1, self.num_radial + 1, dtype=torch.float64) * math.pi / cutoff,
            persistent=True,
        )

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        frequencies = self.frequencies.to(device=distance.device, dtype=distance.dtype)
        argument = distance.unsqueeze(-1) * frequencies
        safe_distance = distance.unsqueeze(-1)
        limit = frequencies.expand_as(argument)
        raw = torch.where(
            safe_distance.abs() > torch.finfo(distance.dtype).eps,
            torch.sin(argument) / safe_distance.clamp_min(torch.finfo(distance.dtype).tiny),
            limit,
        )
        normalization = math.sqrt(2.0 / self.cutoff)
        return normalization * raw * self.envelope(distance).unsqueeze(-1)

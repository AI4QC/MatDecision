"""Lightweight polar-vector sidecar used by CGTNet-E.

The block carries explicit l=1 channels.  Every learned coefficient is a scalar
function of invariant inputs, so the final axis transforms exactly as a polar
vector under the full O(3) group (rotations and reflections).
"""

from __future__ import annotations

import torch
from torch import nn
from torch_scatter import scatter


class EquivariantSidecarBlock(nn.Module):
    """Exchange scalar information with an O(3)-equivariant vector stream."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        vector_dim: int,
        radial_dim: int,
        vector_layer_scale_init: float = 1e-2,
        fold_scale_init: float = 0.0,
    ) -> None:
        super().__init__()
        if vector_dim <= 0:
            raise ValueError("vector_dim must be positive")
        if vector_layer_scale_init < 0:
            raise ValueError("vector_layer_scale_init cannot be negative")
        if fold_scale_init < 0:
            raise ValueError("fold_scale_init cannot be negative")
        self.vector_dim = int(vector_dim)
        self.scalar_norm = nn.LayerNorm(hidden_dim)
        self.source_direction = nn.Linear(hidden_dim, vector_dim, bias=False)
        self.radial_direction = nn.Linear(radial_dim, vector_dim, bias=False)
        self.source_transport = nn.Linear(hidden_dim, vector_dim, bias=False)
        self.radial_transport = nn.Linear(radial_dim, vector_dim, bias=True)
        self.vector_scale = nn.Parameter(
            torch.full((vector_dim,), float(vector_layer_scale_init))
        )
        self.invariant_fold = nn.Sequential(
            nn.LayerNorm(vector_dim),
            nn.Linear(vector_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # A zero gate makes CGTNet-E an exact functional extension of R at
        # initialization while allowing the invariant fold to turn on quickly.
        self.fold_scale = nn.Parameter(
            torch.full((hidden_dim,), float(fold_scale_init))
        )

    def forward(
        self,
        scalar_features: torch.Tensor,
        vector_features: torch.Tensor,
        edge_index: torch.Tensor,
        radial_features: torch.Tensor,
        unit_vectors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if vector_features.shape != (
            scalar_features.shape[0],
            self.vector_dim,
            3,
        ):
            raise ValueError("vector_features must have shape (N, vector_dim, 3)")
        source, target = edge_index
        normalized = self.scalar_norm(scalar_features)
        if source.numel():
            direction_coefficients = (
                self.source_direction(normalized[source])
                * self.radial_direction(radial_features)
            )
            transport_gate = torch.sigmoid(
                self.source_transport(normalized[source])
                + self.radial_transport(radial_features)
            )
            messages = direction_coefficients.unsqueeze(-1) * unit_vectors.unsqueeze(1)
            messages = messages + transport_gate.unsqueeze(-1) * vector_features[source]
            aggregate = scatter(
                messages,
                target,
                dim=0,
                dim_size=scalar_features.shape[0],
                reduce="mean",
            )
            vector_features = vector_features + self.vector_scale.view(1, -1, 1) * aggregate

        invariant_features = vector_features.square().sum(dim=-1)
        scalar_update = self.invariant_fold(invariant_features)
        scalar_features = scalar_features + self.fold_scale * scalar_update
        return scalar_features, vector_features

"""Property-token conditioning for the multi-task CGTNet-X backbone."""

from __future__ import annotations

import torch
from torch import nn


class TaskFiLM(nn.Module):
    """Apply a task-specific affine modulation to invariant node scalars."""

    def __init__(self, num_tasks: int, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.parameters_embedding = nn.Embedding(num_tasks, hidden_dim * 2)
        nn.init.zeros_(self.parameters_embedding.weight)

    def forward(
        self, node_features: torch.Tensor, node_task_id: torch.Tensor
    ) -> torch.Tensor:
        scale, shift = self.parameters_embedding(node_task_id).chunk(2, dim=-1)
        return node_features * (1.0 + scale) + shift


class TaskRadialFiLM(nn.Module):
    """Let each target property emphasize different radial length scales."""

    def __init__(self, num_tasks: int, radial_dim: int) -> None:
        super().__init__()
        self.parameters_embedding = nn.Embedding(num_tasks, radial_dim * 2)
        nn.init.zeros_(self.parameters_embedding.weight)

    def forward(
        self, radial_features: torch.Tensor, edge_task_id: torch.Tensor
    ) -> torch.Tensor:
        scale, shift = self.parameters_embedding(edge_task_id).chunk(2, dim=-1)
        return radial_features * (1.0 + scale) + shift


class TaskAdapter(nn.Module):
    """Low-rank task expert that is exactly neutral at initialization."""

    def __init__(self, num_tasks: int, hidden_dim: int, adapter_dim: int) -> None:
        super().__init__()
        if adapter_dim <= 0:
            raise ValueError("adapter_dim must be positive")
        self.norm = nn.LayerNorm(hidden_dim)
        self.down = nn.Linear(hidden_dim, adapter_dim, bias=False)
        self.up_weight = nn.Parameter(
            torch.zeros(num_tasks, adapter_dim, hidden_dim)
        )

    def forward(
        self, node_features: torch.Tensor, node_task_id: torch.Tensor
    ) -> torch.Tensor:
        latent = torch.nn.functional.silu(self.down(self.norm(node_features)))
        selected_up = self.up_weight[node_task_id]
        update = torch.bmm(latent.unsqueeze(1), selected_up).squeeze(1)
        return node_features + update

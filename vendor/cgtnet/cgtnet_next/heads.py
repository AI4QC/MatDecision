"""Intensive graph-level property heads."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch_geometric.utils import softmax
from torch_scatter import scatter


class TaskAttentionPool(nn.Module):
    """Task-query attention over atoms, initialized as an exact mean pool."""

    def __init__(self, hidden_dim: int, num_tasks: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.task_query = nn.Embedding(num_tasks, hidden_dim)
        nn.init.zeros_(self.task_query.weight)

    def forward(
        self,
        node_features: torch.Tensor,
        batch: torch.Tensor,
        task_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_graphs = int(task_index.numel())
        if node_features.shape[0] != batch.numel():
            raise ValueError("batch must contain one graph index per node")
        if batch.numel() and int(batch.max()) >= num_graphs:
            raise ValueError("task_id must contain one entry per graph")
        node_task = task_index[batch]
        logits = (
            self.node_norm(node_features) * self.task_query(node_task)
        ).sum(dim=-1) / math.sqrt(self.hidden_dim)
        weights = softmax(logits, batch, num_nodes=num_graphs)
        pooled = scatter(
            weights.unsqueeze(-1) * node_features,
            batch,
            dim=0,
            dim_size=num_graphs,
            reduce="sum",
        )
        return pooled, weights


class TaskReadout(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_tasks: int,
        *,
        max_atomic_number: int = 118,
        composition_residual: bool = True,
    ) -> None:
        super().__init__()
        self.num_tasks = int(num_tasks)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(num_tasks)
            ]
        )
        self.atom_reference = (
            nn.Embedding(max_atomic_number + 1, num_tasks, padding_idx=0)
            if composition_residual
            else None
        )
        if self.atom_reference is not None:
            nn.init.zeros_(self.atom_reference.weight)

    def forward(
        self,
        node_features: torch.Tensor,
        atomic_numbers: torch.Tensor,
        batch: torch.Tensor,
        task_index: torch.Tensor,
    ) -> torch.Tensor:
        num_graphs = int(task_index.numel())
        pooled = scatter(
            node_features,
            batch,
            dim=0,
            dim_size=num_graphs,
            reduce="mean",
        )
        return self.predict_from_pooled(
            pooled, atomic_numbers, batch, task_index
        )

    def predict_from_pooled(
        self,
        pooled: torch.Tensor,
        atomic_numbers: torch.Tensor,
        batch: torch.Tensor,
        task_index: torch.Tensor,
    ) -> torch.Tensor:
        """Apply property heads to an externally pooled crystal embedding."""

        num_graphs = int(task_index.numel())
        if pooled.shape[0] != num_graphs:
            raise ValueError("pooled must contain one embedding per graph")
        all_predictions = torch.cat([head(pooled) for head in self.heads], dim=-1)
        prediction = all_predictions.gather(1, task_index.view(-1, 1)).squeeze(1)
        if self.atom_reference is not None:
            composition = scatter(
                self.atom_reference(atomic_numbers),
                batch,
                dim=0,
                dim_size=num_graphs,
                reduce="mean",
            )
            prediction = prediction + composition.gather(
                1, task_index.view(-1, 1)
            ).squeeze(1)
        return prediction

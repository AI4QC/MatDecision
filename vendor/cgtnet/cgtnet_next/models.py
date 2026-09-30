"""Preserved CGTNet-R/E/X model family."""

from __future__ import annotations

import torch
from torch import nn

from .blocks.conditioning import TaskAdapter, TaskFiLM, TaskRadialFiLM
from .blocks.equivariant import EquivariantSidecarBlock
from .blocks.scalar import ScalarAttentionBlock
from .geometry import GeometryOutput, edge_geometry
from .heads import TaskAttentionPool, TaskReadout
from .radial import BesselBasis


class CGTNetR(nn.Module):
    """PBC-correct invariant CGTNet baseline (R = repaired/radial)."""

    variant = "CGTNet-R"

    def __init__(
        self,
        *,
        num_tasks: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        num_radial: int = 32,
        cutoff: float = 6.0,
        ffn_multiplier: int = 2,
        dropout: float = 0.0,
        layer_scale_init: float = 1e-2,
        composition_residual: bool = True,
        max_atomic_number: int = 118,
    ) -> None:
        super().__init__()
        if num_tasks <= 0:
            raise ValueError("num_tasks must be positive")
        self.num_tasks = int(num_tasks)
        self.hidden_dim = int(hidden_dim)
        self.cutoff = float(cutoff)
        self.element_embedding = nn.Embedding(
            max_atomic_number + 1, hidden_dim, padding_idx=0
        )
        self.radial = BesselBasis(num_radial=num_radial, cutoff=cutoff)
        self.blocks = nn.ModuleList(
            [
                ScalarAttentionBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    radial_dim=num_radial,
                    ffn_multiplier=ffn_multiplier,
                    dropout=dropout,
                    layer_scale_init=layer_scale_init,
                )
                for _ in range(num_layers)
            ]
        )
        self.readout = TaskReadout(
            hidden_dim,
            num_tasks,
            max_atomic_number=max_atomic_number,
            composition_residual=composition_residual,
        )

    def geometry(self, data) -> GeometryOutput:
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(
                data.atomic_numbers.shape[0],
                dtype=torch.long,
                device=data.atomic_numbers.device,
            )
        return edge_geometry(
            data.frac_coords,
            data.cell,
            data.edge_index,
            data.cell_offsets,
            batch,
        )

    def encode(self, data) -> tuple[torch.Tensor, GeometryOutput]:
        geometry = self.geometry(data)
        node_features = self.element_embedding(data.atomic_numbers.long())
        radial_features = self.radial(geometry.distance)
        for block in self.blocks:
            node_features = block(
                node_features, geometry.edge_index, radial_features
            )
        return node_features, geometry

    def forward(self, data) -> torch.Tensor:
        node_features, _ = self.encode(data)
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(
                data.atomic_numbers.shape[0],
                dtype=torch.long,
                device=data.atomic_numbers.device,
            )
        task_index = data.task_id.long().view(-1)
        return self.readout(
            node_features,
            data.atomic_numbers.long(),
            batch,
            task_index,
        )


class CGTNetE(CGTNetR):
    """CGTNet-R with explicit O(3)-equivariant l=1 vector channels."""

    variant = "CGTNet-E"

    def __init__(
        self,
        *,
        vector_dim: int = 32,
        vector_layer_scale_init: float = 1e-2,
        equivariant_fusion_init: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.vector_dim = int(vector_dim)
        radial_dim = self.radial.num_radial
        self.equivariant_blocks = nn.ModuleList(
            [
                EquivariantSidecarBlock(
                    hidden_dim=self.hidden_dim,
                    vector_dim=self.vector_dim,
                    radial_dim=radial_dim,
                    vector_layer_scale_init=vector_layer_scale_init,
                    fold_scale_init=equivariant_fusion_init,
                )
                for _ in self.blocks
            ]
        )

    def encode_equivariant(
        self, data
    ) -> tuple[torch.Tensor, torch.Tensor, GeometryOutput]:
        geometry = self.geometry(data)
        scalar_features = self.element_embedding(data.atomic_numbers.long())
        vector_features = scalar_features.new_zeros(
            (scalar_features.shape[0], self.vector_dim, 3)
        )
        radial_features = self.radial(geometry.distance)
        for scalar_block, equivariant_block in zip(
            self.blocks, self.equivariant_blocks, strict=True
        ):
            scalar_features = scalar_block(
                scalar_features, geometry.edge_index, radial_features
            )
            scalar_features, vector_features = equivariant_block(
                scalar_features,
                vector_features,
                geometry.edge_index,
                radial_features,
                geometry.unit_vec,
            )
        return scalar_features, vector_features, geometry

    def encode(self, data) -> tuple[torch.Tensor, GeometryOutput]:
        scalar_features, _, geometry = self.encode_equivariant(data)
        return scalar_features, geometry


class CGTNetX(CGTNetE):
    """Property-conditioned, shared-backbone extension of CGTNet-E."""

    variant = "CGTNet-X"

    def __init__(
        self,
        *,
        radial_conditioning: bool = False,
        task_adapter_dim: int = 0,
        **kwargs,
    ) -> None:
        if task_adapter_dim < 0:
            raise ValueError("task_adapter_dim cannot be negative")
        super().__init__(**kwargs)
        self.radial_conditioning = bool(radial_conditioning)
        self.task_adapter_dim = int(task_adapter_dim)
        self.task_films = nn.ModuleList(
            [TaskFiLM(self.num_tasks, self.hidden_dim) for _ in self.blocks]
        )
        self.radial_films = nn.ModuleList(
            [
                TaskRadialFiLM(self.num_tasks, self.radial.num_radial)
                for _ in self.blocks
            ]
            if self.radial_conditioning
            else []
        )
        self.task_adapters = nn.ModuleList(
            [
                TaskAdapter(
                    self.num_tasks, self.hidden_dim, self.task_adapter_dim
                )
                for _ in self.blocks
            ]
            if self.task_adapter_dim
            else []
        )
        self.crystal_pool = TaskAttentionPool(self.hidden_dim, self.num_tasks)

    @staticmethod
    def _node_batch(data) -> torch.Tensor:
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(
                data.atomic_numbers.shape[0],
                dtype=torch.long,
                device=data.atomic_numbers.device,
            )
        return batch

    def encode_conditioned(
        self, data
    ) -> tuple[torch.Tensor, torch.Tensor, GeometryOutput]:
        geometry = self.geometry(data)
        batch = self._node_batch(data)
        task_index = data.task_id.long().view(-1)
        if batch.numel() and int(batch.max()) >= task_index.numel():
            raise ValueError("task_id must contain one entry per graph")
        node_task = task_index[batch]
        scalar_features = self.element_embedding(data.atomic_numbers.long())
        vector_features = scalar_features.new_zeros(
            (scalar_features.shape[0], self.vector_dim, 3)
        )
        radial_features = self.radial(geometry.distance)
        edge_task = node_task[geometry.edge_index[1]]
        for layer_index, (task_film, scalar_block, equivariant_block) in enumerate(
            zip(self.task_films, self.blocks, self.equivariant_blocks, strict=True)
        ):
            scalar_features = task_film(scalar_features, node_task)
            layer_radial = (
                self.radial_films[layer_index](radial_features, edge_task)
                if self.radial_conditioning
                else radial_features
            )
            scalar_features = scalar_block(
                scalar_features, geometry.edge_index, layer_radial
            )
            scalar_features, vector_features = equivariant_block(
                scalar_features,
                vector_features,
                geometry.edge_index,
                layer_radial,
                geometry.unit_vec,
            )
            if self.task_adapter_dim:
                scalar_features = self.task_adapters[layer_index](
                    scalar_features, node_task
                )
        return scalar_features, vector_features, geometry

    def encode_equivariant(
        self, data
    ) -> tuple[torch.Tensor, torch.Tensor, GeometryOutput]:
        return self.encode_conditioned(data)

    def encode(self, data) -> tuple[torch.Tensor, GeometryOutput]:
        scalar_features, _, geometry = self.encode_conditioned(data)
        return scalar_features, geometry

    def pool_nodes(
        self,
        node_features: torch.Tensor,
        batch: torch.Tensor,
        task_index: torch.Tensor,
        *,
        return_attention: bool = False,
    ):
        pooled, attention = self.crystal_pool(
            node_features, batch, task_index.long().view(-1)
        )
        if return_attention:
            return pooled, attention
        return pooled

    def forward(self, data) -> torch.Tensor:
        node_features, _, _ = self.encode_conditioned(data)
        batch = self._node_batch(data)
        task_index = data.task_id.long().view(-1)
        pooled = self.pool_nodes(node_features, batch, task_index)
        return self.readout.predict_from_pooled(
            pooled,
            data.atomic_numbers.long(),
            batch,
            task_index,
        )

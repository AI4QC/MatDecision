"""Invariant edge-conditioned Transformer block for CGTNet-R."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax
from torch_scatter import scatter


class SwiGLU(nn.Module):
    def __init__(self, hidden_dim: int, multiplier: int, dropout: float) -> None:
        super().__init__()
        inner_dim = hidden_dim * multiplier
        self.input = nn.Linear(hidden_dim, inner_dim * 2)
        self.output = nn.Linear(inner_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gate, values = self.input(inputs).chunk(2, dim=-1)
        return self.output(self.dropout(F.silu(gate) * values))


class ScalarAttentionBlock(nn.Module):
    """Pre-norm scalar attention whose only geometric input is invariant RBF."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        radial_dim: int,
        ffn_multiplier: int = 2,
        dropout: float = 0.0,
        layer_scale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if layer_scale_init < 0:
            raise ValueError("layer_scale_init cannot be negative")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.radial_bias = nn.Linear(radial_dim, num_heads, bias=False)
        self.radial_value = nn.Linear(radial_dim, hidden_dim, bias=False)
        self.attention_output = nn.Linear(hidden_dim, hidden_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = SwiGLU(hidden_dim, ffn_multiplier, dropout)
        self.attention_scale = nn.Parameter(
            torch.full((hidden_dim,), float(layer_scale_init))
        )
        self.ffn_scale = nn.Parameter(
            torch.full((hidden_dim,), float(layer_scale_init))
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        radial_features: torch.Tensor,
    ) -> torch.Tensor:
        source, target = edge_index
        normalized = self.norm_attention(node_features)
        if source.numel():
            query = self.query(normalized).view(-1, self.num_heads, self.head_dim)
            key = self.key(normalized).view(-1, self.num_heads, self.head_dim)
            value = self.value(normalized).view(-1, self.num_heads, self.head_dim)
            logits = (query[target] * key[source]).sum(dim=-1) / math.sqrt(self.head_dim)
            logits = logits + self.radial_bias(radial_features)
            weights = softmax(logits, target, num_nodes=node_features.shape[0])
            edge_value = self.radial_value(radial_features).view(
                -1, self.num_heads, self.head_dim
            )
            messages = weights.unsqueeze(-1) * (value[source] + edge_value)
            aggregate = scatter(
                messages,
                target,
                dim=0,
                dim_size=node_features.shape[0],
                reduce="sum",
            ).reshape(-1, self.hidden_dim)
            attention_update = self.attention_output(aggregate)
            node_features = node_features + self.attention_scale * self.attention_dropout(
                attention_update
            )
        node_features = node_features + self.ffn_scale * self.ffn(
            self.norm_ffn(node_features)
        )
        return node_features

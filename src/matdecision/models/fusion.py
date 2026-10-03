"""Polymorphic fusion strategies; legacy state-dict paths are preserved."""

from __future__ import annotations
import torch
from torch import nn
from matdecision.core.interfaces import Predictor, FusionStrategy, ComponentBinding


class QueryPool(nn.Module):
    def __init__(self, graph_dim, text_dim, num_queries=8, num_heads=4):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(num_queries, graph_dim) * 0.02)
        self.attention = nn.MultiheadAttention(
            graph_dim, num_heads, batch_first=True, dropout=0
        )
        self.project = nn.Sequential(
            nn.LayerNorm(graph_dim), nn.Linear(graph_dim, text_dim)
        )

    def forward(self, nodes, batch):
        from torch_geometric.utils import to_dense_batch

        dense, valid = to_dense_batch(nodes, batch)
        queries = self.queries.unsqueeze(0).expand(dense.shape[0], -1, -1)
        pooled, _ = self.attention(
            queries, dense, dense, key_padding_mask=~valid, need_weights=False
        )
        return self.project(pooled)


class PureStrategy(FusionStrategy):
    def __init__(self, **kwargs):
        pass

    def initialize(self, owner, **dimensions):
        if owner.gnn is not None:
            raise ValueError("Pure model must not load a GNN")

    def forward(self, owner, batch):
        return owner.decision(batch["tokens"])


class ConcatenationStrategy(FusionStrategy):
    needs_graph = True

    def __init__(self, **kwargs):
        pass

    def initialize(self, owner, *, num_classes, fusion_dim, **kwargs):
        owner.text_projection = nn.Sequential(
            nn.LayerNorm(owner.decision.hidden_size),
            nn.Linear(owner.decision.hidden_size, fusion_dim),
            nn.SiLU(),
        )
        owner.graph_projection = nn.Sequential(
            nn.LayerNorm(owner.gnn.hidden_size),
            nn.Linear(owner.gnn.hidden_size, fusion_dim),
            nn.SiLU(),
        )
        owner.head = nn.Linear(2 * fusion_dim, num_classes)

    def forward(self, owner, batch):
        _, graph = owner.gnn(batch["graph"])
        text = owner.decision.hidden(batch["tokens"]).float()
        return owner.head(
            torch.cat(
                [owner.text_projection(text), owner.graph_projection(graph)], dim=-1
            )
        ).float()


class GraphTokenStrategy(FusionStrategy):
    needs_graph = True

    def __init__(self, graph_tokens=8, **kwargs):
        if graph_tokens < 1:
            raise ValueError("graph_tokens must be positive")
        self.context_tokens = graph_tokens

    def initialize(self, owner, **kwargs):
        owner.projector = QueryPool(
            owner.gnn.hidden_size, owner.decision.hidden_size, self.context_tokens
        )

    def forward(self, owner, batch):
        nodes, _ = owner.gnn(batch["graph"])
        tokens = owner.projector(nodes, batch["graph"].batch)
        return owner.decision(batch["tokens"], graph_tokens=tokens)


class MaterialDecision(Predictor):
    """Stable public constructor; behavior is delegated to a registered strategy."""

    def __init__(
        self,
        decision,
        mode="pure",
        gnn=None,
        num_classes=2,
        graph_tokens=8,
        fusion_dim=128,
    ):
        super().__init__()
        from matdecision.core.config import ensure_builtins
        from matdecision.core.registry import FUSIONS

        ensure_builtins()
        self.strategy = FUSIONS.create(mode, graph_tokens=graph_tokens)
        if not isinstance(self.strategy, FusionStrategy):
            raise TypeError("Fusion factory must return FusionStrategy")
        if self.strategy.needs_graph and gnn is None:
            raise ValueError("This fusion strategy requires a graph encoder")
        self.decision, self.mode, self.gnn = decision, mode, gnn
        self.strategy.initialize(self, num_classes=num_classes, fusion_dim=fusion_dim)

    def train(self, mode=True):
        super().train(mode)
        for module in (self.decision, self.gnn):
            if module is not None and not any(
                p.requires_grad for p in module.parameters()
            ):
                module.eval()
        return self

    def forward(self, batch):
        return self.strategy.forward(self, batch)

    def input_processors(self, config, task):
        from matdecision.data.processors import TextInput, graph_input

        inputs = {
            "tokens": TextInput(
                self.decision, config, task, self.strategy.context_tokens
            )
        }
        if self.strategy.needs_graph:
            inputs["graph"] = graph_input(config)
        return inputs

    def component_bindings(self, config):
        result = [
            ComponentBinding(
                "decision",
                "decision",
                self.decision,
                config.get("decision_checkpoint"),
                match_representation=True,
                source_modes=("pure",),
            )
        ]
        if self.gnn is not None:
            options = config.get("graph", {})
            test_random = (
                options.get("allow_random_for_tests", False) and self.decision.test_only
            )
            result.append(
                ComponentBinding(
                    "gnn",
                    "graph",
                    self.gnn,
                    options.get("checkpoint"),
                    required=not test_random,
                    source_modes=("gnn",),
                )
            )
        return result

    def extra_registrations(self, config):
        from matdecision.core.config import representation_spec

        result = {
            "FUSIONS": self.mode,
            "REPRESENTATIONS": representation_spec(config)["name"],
        }
        if self.strategy.needs_graph:
            result["GRAPH_BUILDERS"] = config.get("graph", {}).get(
                "builder", "periodic"
            )
        return result

    def parameter_groups(self, settings):
        from matdecision.optimization import component_parameter_groups

        return component_parameter_groups(
            self, settings, {"decision.": "lr", "gnn.": "graph_lr"}
        )

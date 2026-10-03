from __future__ import annotations
import sys
from pathlib import Path
from torch import nn
from torch_geometric.nn import global_mean_pool
from matdecision.core.interfaces import GraphEncoder, Predictor, ComponentBinding


class CGTNetAdapter(GraphEncoder):
    """Use the preserved CGTNet-R encode path; discard its regression readout."""

    def __init__(self, config):
        super().__init__()
        source = Path(__file__).resolve().parents[3] / "vendor" / "cgtnet"
        if not source.is_dir():
            raise RuntimeError(
                "Use an editable installation in the full repository (vendor/cgtnet required)"
            )
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        from cgtnet_next.models import CGTNetR

        options = {
            k: v
            for k, v in config.items()
            if k
            in {
                "hidden_dim",
                "num_layers",
                "num_heads",
                "num_radial",
                "cutoff",
                "dropout",
            }
        }
        self.encoder = CGTNetR(num_tasks=1, **options)
        del self.encoder.readout
        self.hidden_size = self.encoder.hidden_dim

    def identity(self, config):
        defaults = dict(
            hidden_dim=128,
            num_layers=4,
            num_heads=4,
            num_radial=32,
            cutoff=6.0,
            dropout=0.0,
        )
        return dict(
            encoder=config.get("encoder", "cgtnet_r"),
            **{key: config.get(key, value) for key, value in defaults.items()},
        )

    def forward(self, graph):
        nodes, _ = self.encoder.encode(graph)
        return nodes, global_mean_pool(nodes, graph.batch, size=graph.num_graphs)


class GNNClassifier(Predictor):
    def __init__(self, gnn, num_classes):
        super().__init__()
        self.gnn = gnn
        self.head = nn.Sequential(
            nn.LayerNorm(gnn.hidden_size), nn.Linear(gnn.hidden_size, num_classes)
        )

    def forward(self, batch):
        _, graph = self.gnn(batch["graph"])
        return self.head(graph).float()

    def input_processors(self, config, task):
        from matdecision.data.processors import graph_input

        return {"graph": graph_input(config)}

    def component_bindings(self, config):
        return (ComponentBinding("gnn", "graph", self.gnn),)

    def extra_registrations(self, config):
        return {"GRAPH_BUILDERS": config.get("graph", {}).get("builder", "periodic")}

    def parameter_groups(self, settings):
        from matdecision.optimization import component_parameter_groups

        return component_parameter_groups(self, settings, {"gnn.": "graph_lr"})


def load_graph_encoder(config):
    from matdecision.core.config import ensure_builtins
    from matdecision.core.registry import GRAPH_ENCODERS

    ensure_builtins()
    name = config.get("encoder", "cgtnet_r")
    encoder = GRAPH_ENCODERS.create(name, config)
    if not isinstance(encoder, GraphEncoder):
        raise TypeError("Graph factory must return GraphEncoder")
    encoder.registry_identity = ("GRAPH_ENCODERS", name)
    return encoder

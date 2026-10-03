from __future__ import annotations
import numpy as np
import torch
from torch_geometric.data import Data, Batch
from .representations import structure_from_row


def crystal_graph(row, cutoff=6.0, max_edges=200000):
    """All neighbors within cutoff, including nonzero self images; no tie-breaking truncation."""
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    s = structure_from_row(row)
    center, neighbor, offsets, distances = s.get_neighbor_list(
        cutoff, numerical_tol=1e-8, exclude_self=True
    )
    if len(center) > max_edges:
        raise ValueError(
            f"Graph exceeds {max_edges} edges; change explicit graph budget"
        )
    if np.any(distances < 1e-8):
        raise ValueError("Overlapping sites")
    return Data(
        atomic_numbers=torch.tensor([site.specie.Z for site in s], dtype=torch.long),
        frac_coords=torch.tensor(s.frac_coords, dtype=torch.float32),
        cell=torch.tensor(s.lattice.matrix, dtype=torch.float32).unsqueeze(0),
        edge_index=torch.tensor(np.stack([neighbor, center]), dtype=torch.long),
        cell_offsets=torch.tensor(np.rint(offsets), dtype=torch.long),
        num_nodes=len(s),
    )


def graph_batch(rows, **kw):
    return Batch.from_data_list([crystal_graph(r, **kw) for r in rows])


class PeriodicGraphBuilder:
    version = "periodic-cutoff-all-neighbors-v1"

    def __init__(self, config):
        self.config = dict(config)

    def __call__(self, rows):
        config = self.config
        graph = graph_batch(
            rows,
            cutoff=config.get("cutoff", 6.0),
            max_edges=config.get("max_edges", 200000),
        )
        if graph.num_nodes > config.get(
            "max_batch_nodes", 20000
        ) or graph.num_edges > config.get("max_batch_edges", 400000):
            raise ValueError("Graph batch exceeds configured budget; lower microbatch")
        return graph

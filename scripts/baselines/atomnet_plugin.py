"""Adapter for the pinned upstream AtomNet Simply graph encoder."""
import hashlib
import json
from pathlib import Path

import torch
from torch_geometric.nn import global_mean_pool
from matdecision.core.interfaces import GraphEncoder
from matdecision.core.registry import GRAPH_BUILDERS, GRAPH_ENCODERS
from matdecision.data.graphs import PeriodicGraphBuilder
from atomnet_vendor.atomnet import AtomNet

MATDECISION_API_VERSION = 1
_ROOT = Path(__file__).parent / 'atomnet_vendor'


class AtomNetGraphBuilder:
    version = 'atomnet-simply-pbc-v1'
    deterministic_cpu = True

    def __init__(self, config):
        options = dict(config)
        if options.get('cuda_graph_padding') or options.get('prepared_cache'):
            raise ValueError('AtomNet adapter does not accept CGTNet padding/cache')
        if options.get('cutoff', 5.0) != 5.0:
            raise ValueError('Pinned AtomNet Simply requires radius 5.0')
        options['cutoff'] = 5.0
        self.builder = PeriodicGraphBuilder(options)
        raw = json.loads((_ROOT / 'atom_features.json').read_text())
        self.features = torch.tensor([[0.0]*116] + [raw[str(i)] for i in range(1,119)], dtype=torch.float32)
        raw = json.loads((_ROOT / 'electronegativity.json').read_text())
        self.eneg = torch.tensor([0.0] + raw, dtype=torch.float32)

    def __call__(self, rows):
        g = self.builder(rows)
        z = g.atomic_numbers
        if (z < 1).any() or (z >= len(self.eneg)).any():
            raise ValueError('Element missing from upstream electronegativity table')
        src, dst = g.edge_index.long()
        vec = g.frac_coords[src] + g.cell_offsets.to(g.frac_coords.dtype) - g.frac_coords[dst]
        cart = -torch.bmm(vec.unsqueeze(1),g.cell[g.batch[dst]]).squeeze(1)
        dist = torch.linalg.vector_norm(cart,dim=-1)
        mask = (dist > 0.01) & (dist <= 5.0)
        g.edge_index = g.edge_index[:,mask]
        src,dst = g.edge_index.long()
        g.cart_dist = dist[mask]
        g.cart_dir = torch.nn.functional.normalize(cart[mask],p=2,dim=-1)
        g.eneg = (self.eneg[z[src]]-self.eneg[z[dst]]).abs().unsqueeze(-1)
        g.x = self.features[z]
        if not g.edge_index.shape[1]: raise ValueError('AtomNet graph has no edges')
        return g


class AtomNetEncoder(GraphEncoder):
    def __init__(self, config):
        super().__init__()
        self.encoder=AtomNet(dim_in=256,dim_rbf=64,num_layers=4,radius=5.0,
                             invariant=False,use_envelope=True,atom_init='atom_features(116d)_update01')
        del self.encoder.head
        self.hidden_size=256

    def identity(self, config):
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(_ROOT.glob('*.py'))}
        for name in ('atom_features.json','electronegativity.json'):
            files[name]=hashlib.sha256((_ROOT/name).read_bytes()).hexdigest()
        return {'encoder':'atomnet_simply','upstream_commit':'aa274b88a04c7071554a6aaf4b3b72fac0edb630','files_sha256':files}

    def forward(self, graph):
        g=graph.clone()
        g=self.encoder.encoder(g)
        for layer in self.encoder.layers:g=layer(g)
        return g.x,global_mean_pool(g.x,g.batch,size=g.num_graphs)


GRAPH_ENCODERS.register('atomnet_simply', AtomNetEncoder, version=1)
GRAPH_BUILDERS.register('atomnet_periodic', AtomNetGraphBuilder, version=1)

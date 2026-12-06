"""ALIGNN adapter using the pinned upstream graph and convolution implementation."""
import hashlib
from pathlib import Path

import dgl
import torch
from jarvis.core.atoms import Atoms
from torch_geometric.data import Batch, Data
from torch_geometric.nn import global_mean_pool
from alignn.graphs import Graph
from alignn.models.alignn import ALIGNN, ALIGNNConfig
from matdecision.core.interfaces import GraphEncoder
from matdecision.core.registry import GRAPH_BUILDERS, GRAPH_ENCODERS
from matdecision.data.representations import structure_from_row

MATDECISION_API_VERSION = 1

class LineGraphData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'line_edge_index':
            return self.edge_index.shape[1]
        return super().__inc__(key, value, *args, **kwargs)

class ALIGNNGraphBuilder:
    version = 'alignn-official-knn-v1'
    deterministic_cpu = True
    def __init__(self, config):
        if config.get('prepared_cache') or config.get('cuda_graph_padding'):
            raise ValueError('ALIGNN requires its own graph cache and topology')
        self.max_nodes = config.get('max_batch_nodes', 20000)
        self.max_edges = config.get('max_batch_edges', 400000)
    def __call__(self, rows):
        graphs = []
        for row in rows:
            s = structure_from_row(row)
            atoms = Atoms(lattice_mat=s.lattice.matrix, coords=s.frac_coords,
                          elements=[site.specie.symbol for site in s], cartesian=False)
            g, lg = Graph.atom_dgl_multigraph(atoms=atoms, cutoff=8.0,
                max_neighbors=12, atom_features='cgcnn', compute_line_graph=True,
                use_canonize=True)
            src, dst = g.edges(order='eid')
            lsrc, ldst = lg.edges(order='eid')
            graphs.append(LineGraphData(edge_index=torch.stack((src, dst)),
                line_edge_index=torch.stack((lsrc, ldst)),
                atom_features=g.ndata['atom_features'], bond_vectors=g.edata['r'],
                bond_cosines=lg.edata['h'], num_nodes=g.num_nodes()))
        batch = Batch.from_data_list(graphs)
        if batch.num_nodes > self.max_nodes or batch.num_edges > self.max_edges:
            raise ValueError('ALIGNN graph batch exceeds configured budget')
        return batch

class ALIGNNEncoder(GraphEncoder):
    def __init__(self, config):
        super().__init__()
        self.encoder = ALIGNN(ALIGNNConfig(name='alignn'))
        del self.encoder.fc
        self.hidden_size = 256
    def identity(self, config):
        root = Path(__file__).parent / 'alignn'
        files = ('graphs.py', 'models/alignn.py', 'models/utils.py')
        return {'encoder':'alignn', 'upstream_commit':'f2366daa3413d28a825b46e34d001b5549b05a40',
                'files_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}}
    def forward(self, graph):
        src, dst = graph.edge_index
        lsrc, ldst = graph.line_edge_index
        g = dgl.graph((src, dst), num_nodes=graph.num_nodes, device=src.device)
        lg = dgl.graph((lsrc, ldst), num_nodes=src.numel(), device=src.device)
        x = self.encoder.atom_embedding(graph.atom_features)
        y = self.encoder.edge_embedding(torch.linalg.vector_norm(graph.bond_vectors, dim=1))
        z = self.encoder.angle_embedding(graph.bond_cosines)
        for layer in self.encoder.alignn_layers:
            x, y, z = layer(g, lg, x, y, z)
        for layer in self.encoder.gcn_layers:
            x, y = layer(g, x, y)
        return x, global_mean_pool(x, graph.batch, size=graph.num_graphs)

GRAPH_ENCODERS.register('alignn_official', ALIGNNEncoder, version=1)
GRAPH_BUILDERS.register('alignn_knn', ALIGNNGraphBuilder, version=1)

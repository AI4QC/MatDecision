"""Pinned Aviary Roost composition predictor as a versioned local plugin."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from pymatgen.core import Composition
from matdecision.core.interfaces import Predictor
from matdecision.core.registry import MODELS

MATDECISION_API_VERSION = 1


class RoostInputs:
    deterministic_cpu = True

    def __call__(self, rows):
        weights, elements, source, neighbor, crystal = [], [], [], [], []
        offset = 0
        for index, row in enumerate(rows):
            comp = Composition(row['composition'])
            if not comp.valid:raise ValueError('Roost requires a valid elemental composition')
            comp = comp.fractional_composition
            count = len(comp)
            for element, weight in comp.items():
                if not 1 <= element.Z <= 118 or weight <= 0:raise ValueError('Invalid elemental composition')
                weights.append([float(weight)]);elements.append(element.Z);crystal.append(index)
            for i in range(count):
                for j in range(count):source.append(offset+i);neighbor.append(offset+j)
            offset += count
        return {'weights':torch.tensor(weights,dtype=torch.float32),
                'elements':torch.tensor(elements,dtype=torch.long),
                'source':torch.tensor(source,dtype=torch.long),
                'neighbor':torch.tensor(neighbor,dtype=torch.long),
                'crystal':torch.tensor(crystal,dtype=torch.long)}


class RoostPredictor(Predictor):
    def __init__(self, config, task):
        super().__init__()
        if task.output_dim != 2:raise ValueError('Roost adapter currently supports binary classification')
        deps=Path(__file__).resolve().parents[3]/'vendor'/'roost-deps'
        if deps.is_dir() and str(deps) not in sys.path:sys.path.insert(0,str(deps))
        from aviary.roost.model import Roost
        settings=config.get('roost',{})
        self.model=Roost(robust=False,n_targets=[task.output_dim],task_dict={'label':'classification'},
                         device='cpu',elem_embedding=settings.get('element_embedding','matscholar200'))

    def input_processors(self, config, task):return {'composition':RoostInputs()}

    def forward(self, batch):
        b=batch['composition']
        return self.model(b['weights'],b['elements'],b['source'],b['neighbor'],b['crystal'])[0].float()


def make_roost(config,task):return RoostPredictor(config,task)


def register():
    if 'phase2_roost' not in MODELS.names():MODELS.register('phase2_roost',make_roost,version=1)
    elif MODELS.resolve('phase2_roost') is not make_roost:raise ValueError('Conflicting Roost registration')


register()

import copy
import numpy as np
import pytest
from pymatgen.core import Structure
from matdecision.data.contracts import gap_bin, validate_split, validate_rows, group_split
from matdecision.data.representations import represent
from matdecision.data.graphs import graph_batch
from matdecision.prepare import official_split


@pytest.mark.parametrize('value,label', [(None,None),('na',None),(float('nan'),None),(-1,None),(0,0),(1e-8,1),(.99,1),(1,2),(2.999,2),(3,3),(True,None)])
def test_gap_boundaries(value,label):
    assert gap_bin(value)==label


def test_group_leakage():
    rows=[dict(id=str(i),group=str(i//2)) for i in range(60)]
    split=group_split(rows)
    assert validate_split(rows,split)==split['split_hash']
    bad=copy.deepcopy(split)
    bad['test'].append(bad['train'].pop())
    with pytest.raises(ValueError,match='Group leakage'):
        validate_split(rows,bad)


def test_official_test_preserved():
    rows=[dict(id=str(i),group=str(i)) for i in range(60)]
    outer=dict(train=[str(i) for i in range(50)],test=[str(i) for i in range(50,60)])
    split=official_split(rows,outer,17)
    assert split['test']==outer['test']
    assert set(split['train']+split['val']+split['cal'])==set(outer['train'])


def test_representation_whitelist(row):
    before=represent(row)
    row.update(label=1,id='secret-label-id',description='band gap 0 eV',band_gap=0)
    assert represent(row)==before
    s=Structure.from_dict(row['structure'])
    row['structure']=Structure(s.lattice,list(reversed(s.species)),s.frac_coords[::-1]).as_dict()
    assert represent(row)==before


def test_bad_labels(row,task):
    row['label']=None
    with pytest.raises(ValueError,match='Invalid label'):
        validate_rows([row],task)


def test_periodic_self_images():
    from pymatgen.core import Lattice
    s=Structure(Lattice.cubic(2),['Si'],[[0,0,0]])
    g=graph_batch([dict(structure=s.as_dict())],cutoff=2.01)
    assert g.num_edges==6
    assert not np.any(np.all(g.cell_offsets.numpy()==0,axis=1))

import pytest
import torch
from pymatgen.core import Structure, Lattice
from matdecision.io import write_rows, write_json
from matdecision.data.contracts import validate_split


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


@pytest.fixture
def task():
    return dict(id="test", target_kind="classification", question="Metal?", classes=["no", "yes"])


@pytest.fixture
def row():
    s = Structure(Lattice.cubic(4), ["Na", "Cl"], [[0,0,0], [.5,.5,.5]])
    return dict(id="x", group="g", label=0, structure=s.as_dict())


@pytest.fixture
def dataset(tmp_path, row, task):
    rows=[]
    for i in range(24):
        s=Structure.from_dict(row["structure"])
        s.scale_lattice(50+i*2)
        rows.append(dict(id=str(i), group=str(i), label=i%2, structure=s.as_dict()))
    split={part:[str(i) for i in values] for part,values in dict(train=range(12), val=range(12,16), cal=range(16,20), test=range(20,24)).items()}
    split["protocol"]="synthetic_test_only"
    split["split_hash"]=validate_split(rows,split)
    root=tmp_path/'data'
    write_rows(root/'rows.jsonl',rows)
    write_json(root/'task.json',task)
    write_json(root/'split.json',split)
    return root


def tiny_config(dataset, mode="pure"):
    return dict(data_dir=str(dataset),mode=mode,seed=17,device="cpu",representation="composition",max_tokens=512,decision=dict(family="tiny_test",hidden_size=16, frozen=mode=="f2"),graph=dict(hidden_dim=16,num_layers=1,num_heads=4,num_radial=8,cutoff=4.5,dropout=0.0,allow_random_for_tests=True,frozen=True),graph_tokens=4,fusion_dim=16,train=dict(batch_size=4,accumulation=2,epochs=2,lr=0.005,patience=2))

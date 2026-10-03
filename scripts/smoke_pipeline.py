"""Offline CPU end-to-end checks using synthetic crystals and tiny random decision weights."""
import argparse
from pathlib import Path
from pymatgen.core import Structure, Lattice
from matdecision.io import write_json, write_rows
from matdecision.data.contracts import validate_split
from matdecision.train import run
from matdecision.evaluate import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default='artifacts/smoke')
    args=p.parse_args()
    root=Path(args.output)
    if root.exists():
        raise FileExistsError(root)
    task=dict(id='synthetic_only',target_kind='classification',question='Synthetic class?',classes=['class zero','class one'])
    rows=[]
    for i in range(24):
        s=Structure(Lattice.cubic(3+i*.07),['Na','Cl'],[[0,0,0],[.5,.5,.5]])
        rows.append(dict(id=str(i),group=str(i),label=i%2,structure=s.as_dict()))
    split={part:[str(i) for i in values] for part,values in dict(train=range(12),val=range(12,16),cal=range(16,20),test=range(20,24)).items()}
    split.update(protocol='synthetic_test_only',split_hash=validate_split(rows,split))
    write_rows(root/'data/rows.jsonl',rows)
    write_json(root/'data/task.json',task)
    write_json(root/'data/split.json',split)
    for mode in ['pure','gnn','f1','f2']:
        config=dict(data_dir=str(root/'data'),mode=mode,seed=17,device='cpu',representation='composition',max_tokens=512,decision=dict(family='tiny_test',hidden_size=16),graph=dict(hidden_dim=16,num_layers=1,num_heads=4,num_radial=8,cutoff=4.5,dropout=0.0,frozen=True),graph_tokens=4,fusion_dim=16,train=dict(batch_size=4,accumulation=2,epochs=2,lr=.005,patience=2))
        if mode in ['f1','f2']:
            config['graph']['checkpoint']=str(root/'gnn/best.pt')
            config['decision_checkpoint']=str(root/'pure/best.pt')
            config['freeze_decision']=True
        run(config,root/mode)
        evaluate(root/mode/'best.pt',root/(mode+'-evaluation'))
    print(f'Completed synthetic correctness checks: {root}. These are not material benchmark results.')


if __name__=='__main__':
    main()

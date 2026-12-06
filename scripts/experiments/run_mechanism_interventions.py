"""Evaluate F1 graph ablations without modifying samples, splits or trained weights."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from matdecision.runtime import Collator, compatible, load_checkpoint, load_dataset, to_device
from matdecision.io import digest, file_hash


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--variant', choices=('zero_graph_embedding', 'mismatched_graph'), required=True)
    p.add_argument('--max-samples', type=int, default=0)
    a = p.parse_args(); output = Path(a.output); output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model, saved = load_checkpoint(a.checkpoint, 'cuda', plugins=('matdecision.extensions.geometry_probe',))
    config = saved['config']; parts, task, metadata = load_dataset(config)
    compatible(saved['metadata'], metadata, representation=True)
    rows = parts['test']; ids = [str(x['id']) for x in rows]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError('Test IDs must be unique and at least two')
    shuffled = list(range(len(rows))); random.Random(20261106).shuffle(shuffled)
    donors = {shuffled[i]: shuffled[(i + 1) % len(shuffled)] for i in range(len(shuffled))}
    assert len(set(donors.values())) == len(rows) and all(k != v for k,v in donors.items())
    selected = rows[:a.max_samples] if a.max_samples else rows
    reference_file = Path(a.checkpoint).parent / 'evaluation' / 'test_predictions.jsonl'
    reference = {}
    for line in reference_file.read_text().splitlines():
        item = json.loads(line); reference[str(item['id'])] = item
    if set(reference) != set(ids): raise ValueError('Reference predictions do not match test IDs')
    identity = dict(checkpoint_sha256=file_hash(a.checkpoint), metadata=metadata,
                    reference_sha256=file_hash(reference_file), variant=a.variant,
                    test_ids_sha256=digest(ids), donor_seed=20261106, max_samples=a.max_samples)
    state_path=output/'progress.json';records=[]
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['identity'] != identity: raise ValueError('Resume identity mismatch')
        records=state['records']
        if [x['id'] for x in records] != ids[:len(records)]: raise ValueError('Resume IDs mismatch')
    if (output/'summary.json').exists():
        print('already_complete', flush=True); return
    collate = Collator(model, config, task); model.eval(); checkpoint_at=time.monotonic()
    for offset in range(len(records), len(selected), 8):
        subset=selected[offset:offset+8]; batch=collate(subset)
        with torch.inference_mode():
            baseline=model(to_device(batch,'cuda')).float().cpu()
            expected=torch.tensor([reference[str(x['id'])]['logits'] for x in subset])
            if not torch.allclose(baseline,expected,atol=0.1,rtol=0.05):
                raise ValueError('Baseline logits do not match original saved predictions')
            if a.variant=='mismatched_graph':
                replacement=[rows[donors[i]] for i in range(offset,offset+len(subset))]
                batch['graph']=collate.processors['graph'](replacement)
                donor_ids=[str(x['id']) for x in replacement]
                logits=model(to_device(batch,'cuda')).float().cpu()
            else:
                donor_ids=[None]*len(subset)
                handle=model.gnn.register_forward_hook(lambda module,args,out:(out[0],torch.zeros_like(out[1])))
                try: logits=model(to_device(batch,'cuda')).float().cpu()
                finally: handle.remove()
        if not torch.isfinite(logits).all(): raise ValueError('Non-finite ablation logits')
        for row,donor,z in zip(subset,donor_ids,logits.tolist(),strict=True):
            ident=str(row['id']); old=reference[ident]
            records.append(dict(id=ident,label=old['label'],donor_id=donor,
                                reference_prediction=old['predicted_class'],
                                prediction=max(range(len(z)),key=z.__getitem__),logits=z))
        if time.monotonic()-checkpoint_at>=60:
            atomic_json(state_path,dict(identity=identity,records=records));checkpoint_at=time.monotonic()
    atomic_json(state_path,dict(identity=identity,records=records))
    target=output/'predictions.jsonl';tmp=target.with_suffix('.tmp')
    with tmp.open('w') as f:
        for row in records:f.write(json.dumps(row,allow_nan=False)+'\n')
    os.replace(tmp,target)
    summary=dict(status='complete',identity=identity,samples=len(records),
                 accuracy=sum(x['prediction']==x['label'] for x in records)/len(records),
                 reference_accuracy=sum(x['reference_prediction']==x['label'] for x in records)/len(records),
                 predictions_sha256=file_hash(target))
    atomic_json(output/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__ == '__main__': main()

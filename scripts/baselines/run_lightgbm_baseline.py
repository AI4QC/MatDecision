#!/usr/bin/env python3
"""Composition-fraction LightGBM baseline with frozen splits and resumable state."""
from __future__ import annotations
import argparse, hashlib, json, math, os, tempfile, time, uuid
from pathlib import Path
import lightgbm as lgb
import numpy as np
from pymatgen.core import Composition
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path=Path(path)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,path)


def descriptor(formula):
    comp=Composition(formula)
    if not comp.valid:raise ValueError(f'Invalid composition {formula}')
    elements=comp.get_el_amt_dict(); total=sum(elements.values())
    if not math.isfinite(total) or total<=0:raise ValueError('Invalid composition amount')
    values=np.zeros(118,dtype=np.float32)
    for element,amount in comp.items():
        if not 1<=element.Z<=118 or amount<=0:raise ValueError('Invalid element or amount')
        values[element.Z-1]=amount/total
    return values


def checkpoint_callback(output,binding,interval):
    last=time.monotonic();first=True
    def cb(env):
        nonlocal last,first
        if first or time.monotonic()-last>=interval:
            count=env.iteration+1
            target=output/f'checkpoint-{count:05d}.txt';temp=output/f'.checkpoint-{count:05d}.tmp'
            env.model.save_model(str(temp),num_iteration=count);os.replace(temp,target)
            atomic(output/'training-state.json',{'binding':binding,'iteration':count,'model':target.name,'model_sha256':sha(target),'checkpoint_interval_seconds':interval})
            first=False;last=time.monotonic()
    cb.order=20
    return cb


def run(data_dir, output, seed, rounds, interval, resume):
    data=Path(data_dir).resolve();out=Path(output).absolute()
    binding={'data_dir':str(data),'seed':seed,'rounds':rounds,'source_sha256':{name:sha(data/name) for name in ('rows.jsonl','split.json','task.json','audit.json')},'code_sha256':sha(__file__),'lightgbm_version':lgb.__version__}
    if out.exists() and (not resume or (out/'completed.json').exists()):raise FileExistsError('Output exists; explicit resume with state required')
    out.mkdir(parents=True,exist_ok=True)
    state=out/'training-state.json';start=0;initial=None
    if resume:
        saved=json.loads(state.read_text())
        if saved['binding']!=binding:raise ValueError('Resume binding differs')
        initial=out/saved['model']
        if sha(initial)!=saved['model_sha256']:raise ValueError('Checkpoint hash mismatch')
        start=saved['iteration']
        previous=[out/name for name in ('model.txt','metrics.json','val_predictions.jsonl','cal_predictions.jsonl','test_predictions.jsonl') if (out/name).exists()]
        if previous:
            retained=out/'postprocess-attempts'/uuid.uuid4().hex
            retained.mkdir(parents=True)
            for path in previous:path.rename(retained/path.name)
    rows=[json.loads(x) for x in (data/'rows.jsonl').read_text().splitlines()];by_id={r['id']:r for r in rows}
    split=json.loads((data/'split.json').read_text());parts=('train','val','cal','test')
    if len(by_id)!=len(rows) or set().union(*(set(split[x]) for x in parts))!=set(by_id) or sum(len(split[x]) for x in parts)!=len(by_id):raise ValueError('Invalid split coverage')
    ordered=list(by_id);matrix=np.stack([descriptor(by_id[k]['composition']) for k in ordered]);index={v:i for i,v in enumerate(ordered)}
    def values(part):
        ids=split[part];return ids,matrix[[index[v] for v in ids]],np.array([by_id[v]['label'] for v in ids],dtype=int)
    ids_train,xtrain,ytrain=values('train')
    train=lgb.Dataset(xtrain,label=ytrain,free_raw_data=False)
    params={'objective':'binary','metric':'binary_logloss','learning_rate':0.05,'num_leaves':31,'verbosity':-1,'num_threads':2,'seed':seed,'deterministic':True,'force_col_wise':True,'feature_fraction':1.0,'bagging_fraction':1.0}
    if start>=rounds:
        model=lgb.Booster(model_file=str(initial))
    else:
        model=lgb.train(params,train,num_boost_round=rounds-start,init_model=str(initial) if initial else None,callbacks=[checkpoint_callback(out,binding,interval)],keep_training_booster=True)
    final=out/'model.txt';tmp=out/'.model.tmp';model.save_model(str(tmp));os.replace(tmp,final)
    ids_cal,xcal,ycal=values('cal');raw_cal=np.clip(model.predict(xcal,num_threads=2),1e-12,1-1e-12)
    loss=lambda log_t:log_loss(ycal,expit(logit(raw_cal)/math.exp(log_t)),labels=[0,1])
    fit=minimize_scalar(loss,bounds=(-5,5),method='bounded')
    if not fit.success:raise ValueError('Calibration failed')
    temperature=math.exp(float(fit.x));metrics={}
    for part in ('val','cal','test'):
        ids,x,y=values(part);raw=np.clip(model.predict(x,num_threads=2),1e-12,1-1e-12);cal=expit(logit(raw)/temperature)
        metrics[part]={'accuracy':float(accuracy_score(y,cal>=0.5)),'roc_auc':float(roc_auc_score(y,raw)),'nll':float(log_loss(y,cal,labels=[0,1])),'n':len(ids)}
        with (out/f'{part}_predictions.jsonl').open('x') as f:
            for key,label,p,q in zip(ids,y,raw,cal,strict=True):f.write(json.dumps({'id':key,'label':int(label),'probability':float(p),'calibrated_probability':float(q)})+'\n')
    if any(sha(data/name)!=value for name,value in binding['source_sha256'].items()):raise ValueError('Input changed during run')
    atomic(out/'metrics.json',metrics)
    artifacts={name:sha(out/name) for name in ('model.txt','metrics.json','val_predictions.jsonl','cal_predictions.jsonl','test_predictions.jsonl')}
    atomic(out/'completed.json',{'status':'complete','completed':True,'binding':binding,'algorithm':'LightGBM 4.6.0, 118 elemental fractions, 500 boosting rounds',
                                'selection_scope':'fixed exploratory model after fold-0 development; not blind','calibration':'temperature fitted only on cal',
                                'temperature':temperature,'artifacts_sha256':artifacts,'checkpoint_interval_seconds':interval,'resumed':resume,'slurm_job_id':os.environ.get('SLURM_JOB_ID')})
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--rounds',type=int,default=500);p.add_argument('--checkpoint-interval',type=float,default=3600);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.rounds<=0 or a.checkpoint_interval<=0:raise ValueError('Invalid rounds or checkpoint interval')
    print(json.dumps(run(a.data,a.output,a.seed,a.rounds,a.checkpoint_interval,a.resume),indent=2))
if __name__=='__main__':main()

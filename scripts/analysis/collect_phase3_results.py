#!/usr/bin/env python3
"""Extract run-level scalar metrics without modifying source artifacts."""
import csv,json,os,re,hashlib,sys
from pathlib import Path
# MATDECISION_PHASE3_ROOT: root of the Phase 3 raw-data copy.
R=Path(os.environ.get('MATDECISION_PHASE3_ROOT','raw-data/phase3'))
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
folders=['outputs','outputs-f1-padding-fix','outputs-matched-20261105','multiseed-20261106/outputs','lowdata-20261106/outputs','lowdata-generation-fix-20261108/outputs','atomnet-20261106/outputs','alignn-20261106/outputs']
rows=[]; missing=[]
for folder in folders:
 for d in sorted((R/folder).glob('*')):
  if not d.is_dir() or not (d/'full_run.json').exists():continue
  try:
   run=json.loads((d/'run.json').read_text());cfg=run['config'];full=json.loads((d/'full_run.json').read_text()); ev=json.loads((d/'evaluation/metrics.json').read_text());bench=json.loads((d/'benchmark.json').read_text());task=ev['task'];meta=ev['metadata']
   if not full.get('completed') or full.get('status')!='complete':raise ValueError('not complete')
   raw=ev['metrics']['test']['raw']; cal=ev['metrics']['test']['calibrated']
   row=dict(run=d.name,source=folder,task=task['id'],target=task.get('source_target',''),split_hash=meta.get('split_hash',''),rows_sha256=meta.get('rows_sha256',''),protocol=meta.get('protocol',''),representation=str(cfg.get('representation','')),mode=cfg['mode'],decision_family=cfg.get('decision',{}).get('family',''),graph_encoder=cfg.get('graph',{}).get('encoder',''),seed=cfg.get('seed',17),train_n=full.get('dataset_counts',{}).get('train'),test_n=full.get('dataset_counts',{}).get('test'),batch_size=cfg.get('train',{}).get('batch_size'),accumulation=cfg.get('train',{}).get('accumulation'),data_dir=cfg.get('data_dir',''),run_path=str(d),status=full['status'])
   for name in ('accuracy','balanced_accuracy','macro_f1','roc_auc','pr_auc','nll','brier','ece'):
    row['raw_'+name]=raw.get(name);row['cal_'+name]=cal.get(name)
   for name in ('p50_ms','p95_ms','mean_ms','materials_per_second','scope','measurement_scope','warmup','n_samples'):
    row['bench_'+name]=bench.get(name)
   row['checkpoint_sha256']=full.get('checkpoint_sha256');rows.append(row)
  except Exception as e:missing.append({'path':str(d),'error':repr(e)})
fields=sorted({k for x in rows for k in x});
with (out/'model_runs.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
(out/'collection_status.json').write_text(json.dumps({'complete_rows':len(rows),'errors':missing,'folders':folders},indent=2)+'\n')
print('collected',len(rows),'errors',len(missing));print(json.dumps(missing[:8]))

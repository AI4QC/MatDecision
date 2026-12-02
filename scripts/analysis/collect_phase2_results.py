#!/usr/bin/env python3
"""Read-only collection of the complete Phase 2 result ledger and audit inputs."""
from __future__ import annotations
import argparse,hashlib,io,json,tarfile,datetime,re
from pathlib import Path

GPU_SOURCES=('phase2-formal-20261028-r1','phase2-spillage-formal-20261028-r1','phase2-roost-formal-20261028-r1')

def read(path):return json.loads(Path(path).read_text())
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def collect(base,output,verify_checkpoints=False):
 base=Path(base).resolve();output=Path(output).resolve()
 if output.exists():raise FileExistsError(output)
 output.parent.mkdir(parents=True,exist_ok=True);files={};runs=[];dataset_paths={};checkpoint_checks=[]
 def add(path):
  p=Path(path).resolve()
  if not p.is_file():raise FileNotFoundError(p)
  key=str(p)
  if key not in files:files[key]={'archive_path':'files/'+hashlib.sha256(key.encode()).hexdigest()[:20]+'/'+p.name,'sha256':sha(p),'bytes':p.stat().st_size}
  return key
 def dataset(path):
  path=Path(path).resolve()
  if str(path) not in dataset_paths:dataset_paths[str(path)]={name:add(path/name) for name in ['rows.jsonl','task.json','split.json','audit.json']}
  return str(path)
 active=read(base/'runs/phase2-gz-approved-20261028-r1/submission-journal.json')['jobs']
 for source in GPU_SOURCES:
  root=base/'runs'/source;plan=read(root/'plan.json');journal=read(root/'submission-journal.json')
  add(root/'plan.json');add(root/'submission-journal.json')
  for job in plan['jobs']:
   if job['kind']!='train':continue
   key=source+'/'+job['key'];folder=Path(job['output']);receipt=read(folder/'full_run.json')
   if receipt.get('status')!='complete' or receipt.get('completed') is not True or receipt.get('test_only') is not False:raise ValueError('Incomplete/non-formal run: '+key)
   config_path=Path(receipt['config_path']);config=read(config_path);assert sha(config_path)==receipt['config_sha256']
   data=dataset(config['data_dir'])
   for name,h in receipt['protected_data_sha256'].items():assert files[dataset_paths[data][name]]['sha256']==h,(key,name)
   artifacts={}
   for name,h in receipt['artifacts_sha256'].items():
    f=folder/name
    if name.endswith('.pt'):
     if not f.is_file():raise FileNotFoundError(f)
     actual=sha(f) if verify_checkpoints else None
     if actual is not None and actual!=h:raise ValueError('Checkpoint hash mismatch: '+key)
     checkpoint_checks.append({'key':key,'path':str(f),'recorded_sha256':h,'actual_sha256':actual,'bytes':f.stat().st_size,'verified':actual is not None});continue
    target=add(f)
    if files[target]['sha256']!=h:raise ValueError('Changed output artifact: '+str(f))
    artifacts[name]=target
   artifacts['full_run.json']=add(folder/'full_run.json')
   actual_id=str(receipt['hardware']['slurm_job_id']);record=active.get(key,journal['jobs'][job['key']]);assert str(record['job_id'])==actual_id,(key,actual_id,record)
   runs.append({'key':key,'provider':'gpu','source':source,'output_path':str(folder),'receipt_path':str(folder/'full_run.json'),'config_path':add(config_path),'original_config_path':add(job['config']),'dataset':data,'artifacts':artifacts,'job_id':actual_id})
   if len(runs)%20==0:print('collected',len(runs),'GPU runs',flush=True)
 root=base/'lightgbm-results-20261028';add(root/'plan.json');journal=read(root/'submission-journal.json');add(root/'submission-journal.json')
 # CPU source paths in the original receipt remain unchanged; verify against the shared copy by hashes.
 for job in read(root/'plan.json')['jobs']:
  key=job['key'];folder=root/'outputs'/key;receipt=read(folder/'completed.json');assert receipt.get('completed') and receipt.get('status')=='complete'
  match=re.fullmatch(r'(expt_is_metal|glass)-f([0-4])-s(17|42|2026)',key);assert match,key;task,fold,seed=match.groups()
  data=dataset(base/'selection-outer-folds-20261028/outer-folds'/task/f'fold_{fold}'/task/'full')
  for name,h in receipt['binding']['source_sha256'].items():assert files[dataset_paths[data][name]]['sha256']==h,(key,name)
  artifacts={}
  for name,h in receipt['artifacts_sha256'].items():
   target=add(folder/name);assert files[target]['sha256']==h,(key,name);artifacts[name]=target
  artifacts['completed.json']=add(folder/'completed.json');id=str(receipt['slurm_job_id']);assert str(journal['jobs'][key]['job_id'])==id
  runs.append({'key':'lightgbm/'+key,'provider':'lightgbm','source':'lightgbm-results-20261028','output_path':str(folder),'receipt_path':str(folder/'completed.json'),'dataset':data,'artifacts':artifacts,'job_id':id,'task':task,'fold':int(fold),'seed':int(seed)})
 assert len(runs)==183 and len({x['key'] for x in runs})==183
 for name in ['gate.json','policy.json','launch-verification.json','recipe-and-data-verification.json','cache-recovery/recovery.json']:
  add(base/'runs/phase2-gz-approved-20261028-r1'/name)
 manifest={'schema_version':1,'scope':'All 183 submitted formal training runs; excludes development screens and unsubmitted experiments','created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'remote_base':str(base),'runs':runs,'datasets':dataset_paths,'files':files,'checkpoint_checks':checkpoint_checks,'source_read_only':True,'checkpoint_binary_included':False}
 with tarfile.open(output,'w:gz',compresslevel=1) as archive:
  for name,item in sorted(files.items()):archive.add(name,arcname=item['archive_path'],recursive=False)
  payload=(json.dumps(manifest,indent=2)+'\n').encode();info=tarfile.TarInfo('snapshot.json');info.size=len(payload);archive.addfile(info,io.BytesIO(payload))
 for name,item in files.items():
  if sha(name)!=item['sha256']:raise ValueError('Source changed during collection: '+name)
 output.with_suffix(output.suffix+'.sha256').write_text(sha(output)+'  '+output.name+'\n');print(json.dumps({'runs':len(runs),'datasets':len(dataset_paths),'files':len(files),'checkpoint_bytes':sum(x['bytes'] for x in checkpoint_checks),'checkpoints_verified':sum(x['verified'] for x in checkpoint_checks),'archive':str(output),'bytes':output.stat().st_size}),flush=True)
 return manifest
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--output',required=True);p.add_argument('--verify-checkpoints',action='store_true');a=p.parse_args();collect(a.base,a.output,a.verify_checkpoints)

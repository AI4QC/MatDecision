"""Frozen-parent feature cache and representative GPU acceptance profile.

A measured fresh baseline is saved alongside every cache. Historical reference
drift is reported; it is never hidden by relaxing a numeric acceptance test.
"""
import argparse,copy,concurrent.futures,hashlib,json,time
from pathlib import Path
import torch
from matdecision.runtime import load_checkpoint,load_dataset,Collator,to_device
from phase3_controls.views import canonical_composition_row,composition_cell_features
from phase3_gpu_profile import GPUTrace

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--limit',type=int,default=0);p.add_argument('--profile-seconds',type=int,default=0);p.add_argument('--partition',action='append');p.add_argument('--resume-auto',action='store_true');p.add_argument('--plugin',action='append');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=a.resume_auto)
 if (a.output/'COMPLETE.json').exists():print('already_complete');return
 identity={'checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),'batch_size':a.batch_size,'limit':a.limit,'partitions':a.partition,'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'plugins':a.plugin}
 identity_path=a.output/'identity.json'
 if identity_path.exists() and json.load(open(identity_path))!=identity:raise ValueError('Resume identity mismatch')
 identity_path.write_text(json.dumps(identity))
 torch.set_num_threads(2);model,saved=load_checkpoint(a.checkpoint,'cuda',plugins=tuple(a.plugin or ['matdecision.extensions.geometry_probe']));model.eval();model.requires_grad_(False)
 for attr in ['decision','gnn','text_projection','graph_projection','head']:
  if not hasattr(model,attr):raise TypeError('Feature extraction requires the registered concatenation interface')
 config=saved['config'];graph_parent,_=load_checkpoint(config['graph']['checkpoint'],'cuda',plugins=tuple(a.plugin or ['matdecision.extensions.geometry_probe']));graph_parent.eval();graph_parent.requires_grad_(False)
 for key,value in model.gnn.state_dict().items():torch.testing.assert_close(value,graph_parent.gnn.state_dict()[key],atol=0,rtol=0)
 parts,task,metadata=load_dataset(config);collate=Collator(model,config,task)
 from matdecision.data.processors import graph_input
 canonical_config=copy.deepcopy(config);canonical_config['graph'].pop('prepared_cache',None);canonical_builder=graph_input(canonical_config)
 def prepare(rs):
  batch=collate(rs);canonical=canonical_builder([canonical_composition_row(r) for r in rs]);return rs,batch,canonical
 def encode(item):
  rs,b,canonical=item;b=to_device(b,'cuda',non_blocking=True)
  with torch.inference_mode():
   hidden=model.decision.hidden(b['tokens']);text=hidden.float();text_logits=model.decision.score(hidden).float();_,graph=model.gnn(b['graph']);graph=graph[:len(rs)]
   _,no_geometry=model.gnn(to_device(canonical,'cuda',non_blocking=True));no_geometry=no_geometry[:len(rs)]
   base=model.head(torch.cat([model.text_projection(text),model.graph_projection(graph)],-1)).float()
   graph_logits=graph_parent(b).float()
  return text,graph,no_geometry,base,text_logits,graph_logits
 coverage=[]
 for partition in (a.partition or ['train','val','cal','test']):
  if (a.output/f'{partition}.pt').exists():continue
  rows=parts[partition]
  if a.limit:
   import collections,random
   grouped=collections.defaultdict(list)
   for r in rows:grouped[r['group']].append(r)
   eligible=[g for g in grouped.values() if len({r.get('exact_structure_audit',r['id']) for r in g})>1];random.Random(17).shuffle(eligible)
   rows=[]
   for group in eligible:
    rows.extend(sorted(group,key=lambda r:r['id']))
    if len(rows)>=a.limit:break
   if not rows:raise ValueError('No donor-eligible smoke groups')
  chunks=[rows[i:i+a.batch_size] for i in range(0,len(rows),a.batch_size)]
  # Small smoke profile can precache input-only CPU work; separately reported.
  prepared_at=time.monotonic()
  with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
   prepared=list(pool.map(prepare,chunks))
  prep_seconds=time.monotonic()-prepared_at
  progress=a.output/f'{partition}-progress.pt';outputs=[]
  if progress.exists():
   state=torch.load(progress,map_location='cuda',weights_only=False)
   if state['identity']!=identity:raise ValueError('Resume identity changed')
   outputs=state['outputs']
  trace=GPUTrace();torch.cuda.synchronize();trace.start();started=time.monotonic();checkpoint_at=started
  for item in prepared[len(outputs):]:
   outputs.append(encode(item))
   if time.monotonic()-checkpoint_at>=3600:
    tmp=progress.with_suffix('.tmp');torch.save(dict(identity=identity,outputs=[tuple(t.cpu() for t in chunk) for chunk in outputs]),tmp);tmp.replace(progress);checkpoint_at=time.monotonic()
  torch.cuda.synchronize();elapsed=time.monotonic()-started;gpu=trace.finish()
  text,graph,canonical,base,text_logits,graph_logits=[torch.cat([x[j] for x in outputs]).cpu() for j in range(6)]
  # Validate the actual deployed fusion path on one batch, without mutating weights.
  with torch.inference_mode():actual=model(to_device(prepared[0][1],'cuda')).cpu().float()
  torch.testing.assert_close(actual,base[:len(prepared[0][0])],atol=1e-4,rtol=1e-4)
  record=dict(schema_version=1,ids=[r['id'] for r in rows],labels=torch.tensor([r['label'] for r in rows]),groups=[r['group'] for r in rows],text=text,graph=graph,canonical_graph=canonical,base_logits=base,text_logits=text_logits,graph_logits=graph_logits,composition_cell=torch.tensor([composition_cell_features(r) for r in rows]),partition=partition,metadata=metadata,config=config)
  temp=a.output/f'{partition}.tmp';torch.save(record,temp);temp.replace(a.output/f'{partition}.pt')
  cover=dict(partition=partition,n=len(rows),input_preparation_seconds=prep_seconds,gpu_encoding_seconds=elapsed,encoding_materials_per_second=len(rows)/elapsed,gpu=gpu)
  if a.profile_seconds:
   trace=GPUTrace();trace.start();started=time.monotonic();iterations=0
   while time.monotonic()-started<a.profile_seconds:
    for item in prepared:
     encode(item);iterations+=len(item[0])
   torch.cuda.synchronize();steady_seconds=time.monotonic()-started;cover['steady_profile']=dict(materials=iterations,seconds=steady_seconds,materials_per_second=iterations/steady_seconds,gpu=trace.finish(),scope='fixed real smoke rows repeatedly encoded only for hardware measurement; not additional scientific predictions')
  coverage.append(cover);print('feature_partition',partition,len(rows),flush=True)
 # Source fusion head is retained to evaluate zero/mismatched/canonical inputs without retraining.
 head={name:getattr(model,name).cpu() for name in ['text_projection','graph_projection','head']}
 temp=a.output/'frozen_head.tmp';torch.save(dict(schema_version=1,modules=head,metadata=metadata,checkpoint_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()),temp);temp.replace(a.output/'frozen_head.pt')
 temp=a.output/'COMPLETE.tmp';temp.write_text(json.dumps(dict(status='complete',checkpoint=a.checkpoint,limit=a.limit,coverage=coverage,checkpoint_interval_seconds=3600,source='frozen_parent_feature_extraction'),indent=2));temp.replace(a.output/'COMPLETE.json')
if __name__=='__main__':main()

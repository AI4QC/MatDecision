"""CPU-efficient controls on immutable frozen-parent features.

Every arm uses the same label-independent donor-eligible subset. Validation
selects heads/ensemble weights; calibration fits temperature; test is held out.
"""
from __future__ import annotations
import argparse,copy,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize_scalar

class ConcatHead(nn.Module):
 def __init__(self,modules):
  super().__init__();self.modules_map=nn.ModuleDict(modules)
 def forward(self,text,graph):
  m=self.modules_map
  return m['head'](torch.cat([m['text_projection'](text),m['graph_projection'](graph)],-1))

def donor_indices(data,donors):
 index={ident:i for i,ident in enumerate(data['ids'])};selected=[];other=[]
 for i,ident in enumerate(data['ids']):
  donor=donors.get(ident)
  if donor in index:selected.append(i);other.append(index[donor])
 if not selected:raise ValueError('No eligible same-composition donors')
 return torch.tensor(selected),torch.tensor(other)

def parameter_count(module):return sum(p.numel() for p in module.parameters() if p.requires_grad)
def matched_text_head(text_width,target):
 def count(h):return 2*text_width+(text_width+3)*h+2
 width=min(range(1,1025),key=lambda h:abs(count(h)-target))
 if abs(count(width)-target)/target<=.01:
  return nn.Sequential(nn.LayerNorm(text_width),nn.Linear(text_width,width),nn.SiLU(),nn.Linear(width,2))
 def count2(h,k):return 2*text_width+(text_width+1)*h+(h+3)*k+2
 h,k=min(((h,k) for h in range(1,513) for k in range(1,257)),key=lambda x:abs(count2(*x)-target))
 model=nn.Sequential(nn.LayerNorm(text_width),nn.Linear(text_width,h),nn.SiLU(),nn.Linear(h,k),nn.SiLU(),nn.Linear(k,2))
 if abs(parameter_count(model)-target)/target>.01:raise ValueError('Cannot match parameter budget within 1%')
 return model

def atomic_save(path,state):
 temp=path.with_suffix('.tmp');torch.save(state,temp);temp.replace(path)
def probabilities(z):
 z=np.asarray(z,float);z=z-z.max(1,keepdims=True);e=np.exp(z);return e/e.sum(1,keepdims=True)
def reset(module):
 if hasattr(module,'reset_parameters'):module.reset_parameters()

def train_head(model,data,output,seed,resume):
 torch.manual_seed(seed);np.random.seed(seed);optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01)
 latest=output/'training-state.pt';best=None;best_loss=float('inf');stalled=0;start=0;history=[]
 if resume and latest.exists():
  state=torch.load(latest,map_location='cpu',weights_only=False);model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);torch.random.set_rng_state(state['torch_rng']);best=state['best'];best_loss=state['best_loss'];stalled=state['stalled'];start=state['epoch']+1;history=state['history']
 if stalled>=10:start=100
 checkpoint_at=time.monotonic()
 for epoch in range(start,100):
  model.train();x,y=data['train'];order=torch.randperm(len(y));losses=[]
  for ix in order.split(256):
   optimizer.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(x[ix]),y[ix]);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();losses.append(float(loss.detach()))
  model.eval()
  with torch.inference_mode():val=float(nn.functional.cross_entropy(model(data['val'][0]),data['val'][1]))
  history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),val_loss=val))
  if val<best_loss:best_loss=val;best=copy.deepcopy(model.state_dict());stalled=0
  else:stalled+=1
  if time.monotonic()-checkpoint_at>=3600 or stalled>=10 or epoch==99:
   atomic_save(latest,dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.random.get_rng_state(),best=best,best_loss=best_loss,stalled=stalled,history=history));checkpoint_at=time.monotonic()
  if stalled>=10:break
 model.load_state_dict(best);model.eval();atomic_save(output/'best-head.pt',dict(state=best,history=history,seed=seed));return model

def main():
 p=argparse.ArgumentParser();p.add_argument('--features',type=Path,required=True);p.add_argument('--donors',type=Path,required=True);p.add_argument('--task',required=True);p.add_argument('--arm',required=True,choices=['real_reference','same_composition_graph','canonical_composition_graph','zero_graph_embedding','retrain_real_subset','retrain_same_composition','retrain_canonical_composition','capacity_matched_text_head','graph_plus_composition_cell','equal_probability_ensemble','validation_weighted_probability_ensemble']);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=17);p.add_argument('--resume-auto',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=a.resume_auto)
 torch.set_num_threads(6);torch.manual_seed(a.seed);parts={k:torch.load(a.features/f'{k}.pt',map_location='cpu',weights_only=False) for k in ['train','val','cal','test']};frozen=torch.load(a.features/'frozen_head.pt',map_location='cpu',weights_only=False);source=ConcatHead(frozen['modules']).eval();source.requires_grad_(False)
 if any(d.get('schema_version',1)!=1 for d in list(parts.values())+[frozen]):raise ValueError('Unsupported frozen feature schema')
 with open(a.donors) as f:donor_rows=[r for r in csv.DictReader(f) if r['task']==a.task and r['donor_id'] and r.get('atom_count_matched')=='True']
 donors={r['id']:r['donor_id'] for r in donor_rows};subsets={k:donor_indices(d,donors) for k,d in parts.items()};features={};ys={};metadata=[]
 for k,d in parts.items():
  ix,other=subsets[k];t=d['text'][ix].float();g=d['graph'][ix].float();ys[k]=d['labels'][ix]
  graph_arms={'same_composition_graph':d['graph'][other].float(),'retrain_same_composition':d['graph'][other].float(),'canonical_composition_graph':d['canonical_graph'][ix].float(),'retrain_canonical_composition':d['canonical_graph'][ix].float(),'zero_graph_embedding':torch.zeros_like(g)}
  features[k]=(t,graph_arms.get(a.arm,g))
  metadata.append(dict(partition=k,n=len(ix),ids_sha256=hashlib.sha256('\n'.join(d['ids'][i] for i in ix).encode()).hexdigest(),groups=len({d['groups'][i] for i in ix})))
 identity=dict(arm=a.arm,seed=a.seed,source_checkpoint_sha256=frozen['checkpoint_sha256'],subsets=metadata,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 identity_path=a.output/'identity.json'
 if identity_path.exists() and json.load(open(identity_path))!=identity:raise ValueError('Resume identity mismatch')
 identity_path.write_text(json.dumps(identity))
 if (a.output/'summary.json').exists():print('already_complete');return
 trained=a.arm.startswith('retrain_') or a.arm in ['capacity_matched_text_head','graph_plus_composition_cell']
 target=sum(p.numel() for p in source.parameters())
 if trained:
  if a.arm.startswith('retrain_'):
   class FlatConcat(nn.Module):
    def __init__(self,model,width):super().__init__();self.model=model;self.width=width
    def forward(self,x):return self.model(x[:,:self.width],x[:,self.width:])
   fresh=copy.deepcopy(source).requires_grad_(True);fresh.apply(reset);model=FlatConcat(fresh,features['train'][0].shape[1]);inputs={k:torch.cat(features[k],1) for k in parts}
  elif a.arm=='capacity_matched_text_head':model=matched_text_head(features['train'][0].shape[1],target);inputs={k:features[k][0] for k in parts}
  else:
   desc={k:d['composition_cell'][subsets[k][0]].float() for k,d in parts.items()};mu=desc['train'].mean(0);sd=desc['train'].std(0).clamp_min(1e-6);inputs={k:torch.cat([features[k][1],(desc[k]-mu)/sd],1) for k in parts};width=inputs['train'].shape[1];model=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.SiLU(),nn.Linear(128,2))
  model=train_head(model,{k:(inputs[k],ys[k]) for k in parts},a.output,a.seed,a.resume_auto)
  with torch.inference_mode():logits={k:model(inputs[k]).numpy() for k in parts}
 else:
  with torch.inference_mode():logits={k:source(*features[k]).numpy() for k in parts}
 if a.arm.endswith('probability_ensemble'):
  # Separate parent logits are required; never substitute a fusion head's output.
  if not all('text_logits' in d and 'graph_logits' in d for d in parts.values()):raise ValueError('Feature extraction must include independent parent logits for ensembles')
  parent={k:(probabilities(d['text_logits'][subsets[k][0]].numpy()),probabilities(d['graph_logits'][subsets[k][0]].numpy())) for k,d in parts.items()}
  weights=[.5] if a.arm=='equal_probability_ensemble' else np.linspace(0,1,101)
  weight=max(weights,key=lambda w:roc_auc_score(ys['val'],w*parent['val'][0][:,1]+(1-w)*parent['val'][1][:,1]))
  logits={k:np.log(np.clip(weight*v[0]+(1-weight)*v[1],1e-15,1)) for k,v in parent.items()};(a.output/'ensemble_weight.json').write_text(json.dumps(dict(text_weight=float(weight),selection_partition='fixed_equal' if a.arm=='equal_probability_ensemble' else 'val',metric='raw_AUROC')))
 cal_y=ys['cal'].numpy();fit=minimize_scalar(lambda logt:-np.log(np.clip(probabilities(logits['cal']/np.exp(logt))[np.arange(len(cal_y)),cal_y],1e-15,1)).mean(),bounds=(-5,5),method='bounded');temperature=float(np.exp(fit.x))
 raw=probabilities(logits['test']);cal=probabilities(logits['test']/temperature);test_y=ys['test'].numpy();test=parts['test'];ix,_=subsets['test']
 with open(a.output/'test_predictions.jsonl','w') as f:
  for j,i in enumerate(ix.tolist()):f.write(json.dumps(dict(id=test['ids'][i],label=int(test_y[j]),logits=logits['test'][j].tolist(),probabilities=raw[j].tolist(),calibrated_probabilities=cal[j].tolist(),protocol='new_paired_donor_eligible_subset_v1'))+'\n')
 result=dict(status='complete',arm=a.arm,seed=a.seed,temperature=temperature,n_test=len(test_y),raw_accuracy=float((raw.argmax(1)==test_y).mean()),raw_roc_auc=float(roc_auc_score(test_y,raw[:,1])),subsets=metadata,source_checkpoint_sha256=frozen['checkpoint_sha256'],trainable_parameters=parameter_count(model) if trained else 0,capacity_target_parameters=target,calibration_partition='cal',training_partition='train' if trained else None,checkpoint_interval_seconds=3600,all_arms_same_eligible_subset=True,donor_rule='same_composition_and_same_atom_count',canonical_graph_scope='artificial_common_geometry_preserving_species_and_atom_count')
 temp=a.output/'summary.tmp';temp.write_text(json.dumps(result,indent=2));temp.replace(a.output/'summary.json');print(json.dumps(result),flush=True)
if __name__=='__main__':main()

"""CPU-only graph preparation; no model weights and no CUDA allocation."""
import argparse,concurrent.futures,hashlib,inspect,json,sys,time
from pathlib import Path
import torch
from matdecision.runtime import load_config
from matdecision.core.registry import GRAPH_BUILDERS
from matdecision.runtime import load_dataset
from phase3_controls.graph_cache import structure_key,builder_options
from phase3_controls.views import canonical_composition_row

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=0);p.add_argument('--canonical',action='store_true');a=p.parse_args();torch.set_num_threads(2);cfg=load_config(a.config);parts,task,metadata=load_dataset(cfg);g=dict(cfg['graph']);name=g.get('upstream_builder',g.get('builder','periodic'));g['builder']=name;g.pop('control_prepared_cache',None);g.pop('prepared_cache',None);g.pop('cuda_graph_padding',None);g.pop('segmented_reductions',None);g['cache_bytes']=0;builder=GRAPH_BUILDERS.create(name,g);a.output.parent.mkdir(parents=True,exist_ok=True)
 rows=[r for part in parts.values() for r in part];rows=rows[:a.limit] if a.limit else rows;graphs={};started=time.monotonic();last=started
 for i,row in enumerate(rows):
  for entry in ([row,canonical_composition_row(row)] if a.canonical else [row]):
   key=structure_key(entry)
   if key not in graphs:graphs[key]=builder([entry]).to_data_list()[0]
  if i%100==0:print('prepared_graph',i,len(rows),flush=True)
  if time.monotonic()-last>=3600:
   torch.save(dict(status='intermediate_not_complete',graphs=graphs),a.output.with_suffix('.progress.pt'));last=time.monotonic()
 payload=dict(schema_version=1,builder_options=builder_options(g),upstream_builder=name,upstream_source_sha256=hashlib.sha256(inspect.getsource(type(builder)).encode()).hexdigest(),graphs=graphs,metadata=metadata,canonical=a.canonical,limit=a.limit)
 a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(a.output)
 receipt=dict(status='complete',path=str(a.output),sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),graphs=len(graphs),rows=len(rows),elapsed_seconds=time.monotonic()-started,upstream_builder=name,cuda_initialized=torch.cuda.is_initialized())
 a.output.with_suffix('.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()

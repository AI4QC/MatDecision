"""Build Phase 3 geometry_c0_v1, geometry_c1_v1, and geometry_c2_v1 text datasets."""

import argparse,concurrent.futures,hashlib,json,sys
from pathlib import Path
import numpy as np
from pymatgen.core import Structure
from phase3_controls.views import cell_text,RandomCoordinates,GeometryDescriptors

def prepare(path):
 out={k:{} for k in ['geometry_c0_v1','geometry_c1_v1','geometry_c2_v1','geometry_random_coordinates_v1','geometry_c3_v1']};rnd=RandomCoordinates();desc=GeometryDescriptors()
 for i,line in enumerate(open(path/'rows.jsonl')):
  row=json.loads(line);s=Structure.from_dict(row['structure']);key=hashlib.sha256(json.dumps(row['structure'],sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest();c1=cell_text(s);atoms=sorted((site.specie.Z,*np.mod(site.frac_coords,1)) for site in s)
  values={'geometry_c0_v1':'\n'.join(c1.split('\n')[:2]),'geometry_c1_v1':c1,'geometry_c2_v1':c1+'\nFractional coordinates (atomic number, x, y, z):\n'+'\n'.join(f'{z} {u:.8f} {v:.8f} {w:.8f}' for z,u,v,w in atoms),'geometry_random_coordinates_v1':rnd.from_structure(s),'geometry_c3_v1':desc.from_structure(s)}
  for k,v in values.items():out[k][key]=v
  if i%2000==0:print(path.name,i,flush=True)
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 data={k:{} for k in ['geometry_c0_v1','geometry_c1_v1','geometry_c2_v1','geometry_random_coordinates_v1','geometry_c3_v1']}
 with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
  for result in pool.map(prepare,[a.raw/'data/real-composition-grouped-v1'/task for task in ['jarvis_mbj','jarvis_spillage']]):
   for k,v in result.items():data[k].update(v)
 a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(dict(schema_version=1,views=data,view_versions={'geometry_c3_v1':GeometryDescriptors.version,'geometry_random_coordinates_v1':RandomCoordinates.version},source='structural_fields_only_no_labels',random_seed=20261110),separators=(',',':')));tmp.replace(a.output);receipt=dict(path=str(a.output),sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),n_structures=len(data['geometry_c3_v1']));a.output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2));print(receipt,flush=True)
if __name__=='__main__':main()

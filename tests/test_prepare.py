import gzip
import json
import sys
from matdecision.prepare import main, assign_groups
from matdecision.io import write_json, read_json, read_rows
from matdecision.data.contracts import validate_split
from pymatgen.core import Structure, Lattice


def test_matbench_import_official_ids_and_split(tmp_path,monkeypatch):
    # Composition-only data exercises raw row ordering and native boolean labels.
    raw=dict(columns=['composition','is_metal'],data=[[f'{el}O',bool(i%2)] for i,el in enumerate(['Li','Na','K','Rb','Cs','Mg','Ca','Sr','Ba','Al','Ga','In','Si','Ge','Sn','Ti','Zr','Hf','V','Nb','Ta','Cr','Mo','W','Mn','Fe','Co','Ni','Cu','Zn'])])
    source=tmp_path/'raw.json.gz'
    with gzip.open(source,'wt') as f: json.dump(raw,f)
    task=dict(id='test',target_kind='classification',question='Metal?',classes=['no','yes'],source_dataset='matbench_expt_is_metal',source_target='is_metal')
    write_json(tmp_path/'task.json',task)
    monkeypatch.setattr(sys,'argv',['prepare','--format','matbench','--source',str(source),'--task',str(tmp_path/'task.json'),'--output',str(tmp_path/'prepared')])
    main()
    rows=read_rows(tmp_path/'prepared/rows.jsonl')
    assert rows[0]['id']=='mb-expt-is-metal-01'
    assert rows[-1]['id']=='mb-expt-is-metal-30'
    assert rows[0]['label']==0 and rows[1]['label']==1
    validate_split(rows,read_json(tmp_path/'prepared/split.json'))
    assert read_json(tmp_path/'prepared/split.json')['protocol']=='custom_group_holdout'


def test_structure_match_groups_translation_and_supercell():
    s=Structure(Lattice.cubic(4),['Na','Cl'],[[0,0,0],[.5,.5,.5]])
    t=s.copy();t.translate_sites(range(2),[.2,.3,.4],to_unit_cell=True)
    u=s.copy();u.make_supercell([2,1,1])
    rows=[dict(id=str(i),structure=x.as_dict()) for i,x in enumerate([s,t,u])]
    assign_groups(rows,'structure-match')
    assert len({r['group'] for r in rows})==1

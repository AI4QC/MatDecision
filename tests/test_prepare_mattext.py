"""Data integrity contracts; runs with unittest without the training stack."""
import copy
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/prepare_mattext.py'


class RecordingBackend:
    provenance = {'backend': 'test-double'}

    def __init__(self):
        self.inputs = []

    def convert(self, geometry, representations, decimal_places):
        self.inputs.append(copy.deepcopy(geometry))
        return {name: json.dumps(geometry, sort_keys=True) for name in representations}


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.exists(), 'MatText exporter has not been implemented')
        spec = importlib.util.spec_from_file_location('prepare_mattext', SCRIPT)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'input.jsonl.gz'
        self.out = self.root / 'export'
        self.rows = [dict(id='secret-material-id', split='test', target=1,
                         formula='SECRET_LABEL_TEXT', task='example',
                         atoms=dict(lattice_mat=[[4,0,0],[0,4,0],[0,0,4]],
                                    elements=['Na','Cl'], coords=[[0,0,0],[.5,.5,.5]],
                                    cartesian=False, property='SECRET_EXTRA_FIELD'))]
        self.backend = RecordingBackend()
        self.write()

    def write(self):
        with gzip.open(self.source, 'wt') as f:
            for row in self.rows:
                f.write(json.dumps(row) + '\n')

    def run_export(self, **kwargs):
        return self.m.export_dataset(self.source, self.out, ['composition','cif_p1'],
                                     backend=self.backend, **kwargs)

    def test_preserves_identity_but_only_geometry_reaches_backend(self):
        original = self.source.read_bytes()
        self.run_export()
        row = json.loads((self.out/'rows.jsonl').read_text())
        self.assertEqual((row['id'],row['split'],row['label']),('secret-material-id','test',1))
        self.assertEqual(row['n_sites'],2)
        self.assertNotIn('SECRET', json.dumps(self.backend.inputs))
        self.assertNotIn('secret-material-id', json.dumps(row['texts']))
        self.assertEqual(self.source.read_bytes(),original)
        manifest = json.loads((self.out/'manifest.json').read_text())
        self.assertEqual(manifest['input']['sha256'],hashlib.sha256(original).hexdigest())
        self.assertEqual(manifest['output']['sha256'],hashlib.sha256((self.out/'rows.jsonl').read_bytes()).hexdigest())
        self.assertEqual(manifest['counts_by_split'],{'test':1})
        self.assertFalse(manifest['tokenization_audited'])

    def test_duplicate_id_aborts_without_publishing_partial_output(self):
        self.rows.append(dict(self.rows[0],split='train')); self.write()
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            self.run_export()
        self.assertFalse(self.out.exists())

    def test_none_conversion_aborts_instead_of_silently_dropping_sample(self):
        self.backend.convert = lambda *args: {'composition':'NaCl','cif_p1':None}
        with self.assertRaisesRegex(ValueError,'cif_p1'):
            self.run_export()
        self.assertFalse(self.out.exists())

    def test_existing_output_is_never_overwritten(self):
        self.out.mkdir(); (self.out/'user-data').write_text('preserve')
        with self.assertRaises(FileExistsError):
            self.run_export()
        self.assertEqual((self.out/'user-data').read_text(),'preserve')

    def test_split_file_must_cover_all_ids_exactly_once(self):
        self.rows[0].pop('split'); self.write()
        split = self.root/'split.json'
        split.write_text(json.dumps({'train':['secret-material-id'], 'test':['missing']}))
        with self.assertRaisesRegex(ValueError,'split'):
            self.run_export(split_path=split)
        self.assertFalse(self.out.exists())
        split.write_text(json.dumps({'train':['secret-material-id'], 'test':[]}))
        self.run_export(split_path=split)
        self.assertEqual(json.loads((self.out/'rows.jsonl').read_text())['split'],'train')

    def test_split_file_cannot_override_embedded_split(self):
        split=self.root/'split.json';split.write_text(json.dumps({'train':['secret-material-id']}))
        with self.assertRaisesRegex(ValueError,'split'):
            self.run_export(split_path=split)

    def test_geometry_validation_rejects_nonfinite_and_wrong_atom_count(self):
        for coords in [[[float('nan'),0,0],[.5,.5,.5]], [[0,0,0]]]:
            with self.subTest(coords=coords):
                self.rows[0]['atoms']['coords']=coords;self.write()
                with self.assertRaises(ValueError):self.run_export()
                self.assertFalse(self.out.exists())

    def test_pymatgen_dictionary_is_sanitized_and_disorder_rejected(self):
        self.rows[0].pop('atoms')
        self.rows[0]['structure']={'lattice':{'matrix':[[4,0,0],[0,4,0],[0,0,4]]},
            'sites':[{'species':[{'element':'Na','occu':1}], 'abc':[0,0,0],
                      'properties':{'target':'SECRET'}}]}
        self.write();self.run_export()
        self.assertEqual(self.backend.inputs[0]['elements'],['Na'])
        self.assertNotIn('SECRET',json.dumps(self.backend.inputs))
        self.out=self.root/'disordered'
        self.rows[0]['structure']['sites'][0]['species'][0]['occu']=.5;self.write()
        with self.assertRaisesRegex(ValueError,'ordered'):self.run_export()

    def test_conflicting_labels_are_rejected(self):
        self.rows[0]['label']=0;self.write()
        with self.assertRaisesRegex(ValueError,'label'):self.run_export()

    def test_output_and_text_hashes_are_deterministic(self):
        self.run_export(); first=(self.out/'rows.jsonl').read_bytes()
        self.out=self.root/'second';self.run_export()
        self.assertEqual(first,(self.out/'rows.jsonl').read_bytes())
        row=json.loads(first)
        for name,text in row['texts'].items():
            self.assertEqual(row['text_sha256'][name],hashlib.sha256(text.encode()).hexdigest())

    def test_unimplemented_representation_fails_before_conversion(self):
        with self.assertRaisesRegex(ValueError,'representation'):
            self.m.export_dataset(self.source,self.out,['unknown'],backend=self.backend)
        self.assertEqual(self.backend.inputs,[])

    @unittest.skipUnless(os.environ.get('MATTEXT_INTEGRATION')=='1','optional real upstream integration')
    def test_published_jarvis_smoke_reproduces_and_preserves_periodic_geometry(self):
        import numpy as np
        from pymatgen.core import Structure
        from scipy.optimize import linear_sum_assignment
        fixture=SCRIPT.parents[1]/'docs/research/evidence/2026-10-30/mattext-smoke'
        manifest=json.loads((fixture/'cache/manifest.json').read_text())
        result=self.m.export_dataset(fixture/'input.jsonl',self.out,
            manifest['representations'],backend=self.m.MatTextBackend())
        self.assertEqual(result['output']['sha256'],manifest['output']['sha256'])
        self.assertEqual(self.m.file_hash(fixture/'cache/rows.jsonl'),manifest['output']['sha256'])
        self.assertEqual(result['input']['sha256'],manifest['input']['sha256'])
        originals=[json.loads(line) for line in (fixture/'input.jsonl').read_text().splitlines()]
        converted=[json.loads(line) for line in (self.out/'rows.jsonl').read_text().splitlines()]
        self.assertEqual(len(originals),6)
        self.assertEqual(len(originals),len(converted))
        for raw,row in zip(originals,converted):
            g=self.m.geometry_from_row(raw)
            original=Structure(g['lattice'],g['elements'],g['coords'],coords_are_cartesian=g['cartesian'])
            restored=Structure.from_str(row['texts']['cif_p1'],fmt='cif',primitive=False)
            self.assertEqual((raw['id'],raw['split'],raw['target']),
                             (row['id'],row['split'],row['label']))
            self.assertEqual(original.composition,restored.composition)
            self.assertEqual(len(original),len(restored))
            np.testing.assert_allclose(original.lattice.abc,restored.lattice.abc,atol=1e-7,rtol=0)
            np.testing.assert_allclose(original.lattice.angles,restored.lattice.angles,atol=1e-7,rtol=0)
            for species in original.composition:
                a=[site.frac_coords for site in original if site.specie==species]
                b=[site.frac_coords for site in restored if site.specie==species]
                distances=original.lattice.get_all_distances(a,b)
                i,j=linear_sum_assignment(distances)
                self.assertLess(float(distances[i,j].max()),1e-5)

    @unittest.skipUnless(os.environ.get('MATTEXT_INTEGRATION')=='1','optional real upstream integration')
    def test_real_crystal_text_precision_can_hide_small_displacements(self):
        backend=self.m.MatTextBackend()
        geometry=self.m.geometry_from_row(self.rows[0])
        geometry['cartesian']=False
        geometry['coords'][1]=[.1231,.5,.5]
        names=['crystal_text_llm','cif_p1']
        first=backend.convert(geometry,names,8)
        geometry['coords'][1][0]=.1241
        second=backend.convert(geometry,names,8)
        self.assertEqual(first['crystal_text_llm'],second['crystal_text_llm'])
        self.assertNotEqual(first['cif_p1'],second['cif_p1'])

    @unittest.skipUnless(os.environ.get('MATTEXT_INTEGRATION')=='1','optional real upstream integration')
    def test_real_pinned_mattext_conversion_and_cif_roundtrip(self):
        from pymatgen.core import Structure
        backend=self.m.MatTextBackend()
        self.m.export_dataset(self.source,self.out,
                              ['composition','atom_sequences','atom_sequences_plusplus','cif_p1','crystal_text_llm'],
                              backend=backend)
        row=json.loads((self.out/'rows.jsonl').read_text())
        structure=Structure.from_str(row['texts']['cif_p1'],fmt='cif')
        self.assertEqual(len(structure),2)
        self.assertAlmostEqual(structure.volume,64)
        self.assertAlmostEqual(structure.get_distance(0,1),3**.5*2,places=6)
        self.assertEqual(row['texts']['composition'],'ClNa')
        manifest=json.loads((self.out/'manifest.json').read_text())
        self.assertEqual(manifest['backend']['mattext']['commit'],self.m.MATTEXT_COMMIT)
        self.assertEqual(manifest['precision']['crystal_text_llm']['fractional_coordinate_decimals'],2)


if __name__ == '__main__':
    unittest.main()

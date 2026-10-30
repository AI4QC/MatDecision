"""Export auditable MatText representations without loading training models.

Input: JSONL(.gz), either released JARVIS atoms/target/split records or native
structure/label records plus a split.json. Output is a representation cache,
not a replacement for the original structures or a ready training dataset.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

MATTEXT_COMMIT = '2a594a4c69237da2daccab04e0515cf8cdcd715d'
XTAL2TXT_COMMIT = 'c6cf9593596ce99f054f1ebbdc4346d7dbec99fb'
REPRESENTATIONS = ('composition', 'atom_sequences', 'atom_sequences_plusplus',
                   'cif_p1', 'crystal_text_llm')
PARTITIONS = ('train', 'val', 'cal', 'test')


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def geometry_from_row(row):
    """Drop all metadata and site properties before any upstream conversion."""
    if ('atoms' in row) == ('structure' in row):
        raise ValueError('Exactly one of atoms or structure is required')
    if 'atoms' in row:
        a = row['atoms']
        geometry = dict(lattice=a['lattice_mat'], elements=a['elements'],
                        coords=a['coords'], cartesian=a['cartesian'])
    else:
        s = row['structure']
        elements, coords = [], []
        for site in s['sites']:
            species = site['species']
            if len(species) != 1 or species[0].get('occu', 1) != 1:
                raise ValueError('Only fully ordered sites are supported')
            elements.append(species[0]['element'])
            coords.append(site['abc'])
        geometry = dict(lattice=s['lattice']['matrix'], elements=elements,
                        coords=coords, cartesian=False)
    if type(geometry['cartesian']) is not bool:
        raise ValueError('cartesian must explicitly be boolean')
    elements, coords, lattice = (geometry[k] for k in ('elements', 'coords', 'lattice'))
    if not elements or any(not isinstance(e, str) or not e for e in elements):
        raise ValueError('Empty or invalid elements')
    if len(coords) != len(elements) or len(lattice) != 3:
        raise ValueError('Invalid coordinate or lattice shape')
    for vector in list(coords) + list(lattice):
        if len(vector) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector):
            raise ValueError('Nonfinite coordinates or invalid vector shape')
    a, b, c = lattice
    determinant = (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
                   + a[2]*(b[0]*c[1]-b[1]*c[0]))
    if abs(determinant) < 1e-8:
        raise ValueError('Singular lattice')
    return geometry


def package_provenance(name, expected_commit):
    dist = metadata.distribution(name)
    raw = dist.read_text('direct_url.json')
    origin = json.loads(raw) if raw else {}
    commit = origin.get('vcs_info', {}).get('commit_id')
    if commit != expected_commit:
        raise ValueError(f'{name} must be installed from pinned git commit {expected_commit}; '
                         'see docs/MATTEXT.zh-CN.md')
    return {'version': dist.version, 'commit': commit, 'url': origin.get('url')}


class MatTextBackend:
    def __init__(self):
        self.provenance = {
            'mattext': package_provenance('mattext', MATTEXT_COMMIT),
            'xtal2txt': package_provenance('xtal2txt', XTAL2TXT_COMMIT),
            'python': sys.version.split()[0],
            'installed_versions': dict(sorted((d.metadata['Name'], d.version)
                                             for d in metadata.distributions())),
        }
        from mattext.representations import TextRep
        from pymatgen.core import Structure
        self.text_rep = TextRep
        self.structure = Structure

    def convert(self, geometry, representations, decimal_places):
        structure = self.structure(geometry['lattice'], geometry['elements'], geometry['coords'],
                                   coords_are_cartesian=geometry['cartesian'])
        rep = self.text_rep.from_input(structure, enable_logging=True)
        return rep.get_requested_text_reps(list(representations),
                                          decimal_places=decimal_places, strict=True)


def split_assignments(path):
    split = json.loads(Path(path).read_text())
    assignments = {}
    if not any(part in split for part in PARTITIONS):
        raise ValueError('split file has no recognized partitions')
    for part in PARTITIONS:
        ids = split.get(part, [])
        if not isinstance(ids, list):
            raise ValueError(f'split {part} must be a list of IDs')
        for key in ids:
            if not isinstance(key, str) or not key or key in assignments:
                raise ValueError('Invalid or duplicate ID in split file')
            assignments[key] = part
    return assignments


def precision_metadata(names, decimals):
    descriptions = {
        'composition': {'coordinates': False},
        'atom_sequences': {'coordinates': False, 'preserves_site_order': True},
        'atom_sequences_plusplus': {'coordinates': False, 'lattice_length_decimals': decimals,
                                    'lattice_angles': 'integer truncation in upstream'},
        'cif_p1': {'fractional_coordinate_decimals_requested': decimals,
                   'note': 'Upstream CIF writer then regex rounding; verify roundtrip before training'},
        'crystal_text_llm': {'fractional_coordinate_decimals': 2, 'lattice_length_decimals': 1,
                             'lattice_angles': 'integer truncation in upstream',
                             'ignores_decimal_places_argument': True},
    }
    return {name: descriptions[name] for name in names}


def export_dataset(input_path, output_dir, representations, *, backend=None,
                   split_path=None, decimal_places=8):
    input_path, output_dir = Path(input_path), Path(output_dir)
    names = list(representations)
    if not names or len(set(names)) != len(names) or any(n not in REPRESENTATIONS for n in names):
        raise ValueError(f'Unsupported or duplicate representation; choose from {REPRESENTATIONS}')
    if type(decimal_places) is not int or not 1 <= decimal_places <= 8:
        raise ValueError('decimal_places must be between 1 and 8')
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f'Output already exists; not overwritten: {output_dir}')
    input_sha = file_hash(input_path)
    split_sha = file_hash(split_path) if split_path else None
    assignments = split_assignments(split_path) if split_path else None
    backend = backend if backend is not None else MatTextBackend()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.mattext-export-', dir=output_dir.parent))
    seen, counts = set(), Counter()
    chars = {name: {'min': None, 'max': 0, 'total': 0} for name in names}
    try:
        opener = gzip.open if input_path.suffix == '.gz' else open
        with opener(input_path, 'rt', encoding='utf-8') as source, (temporary/'rows.jsonl').open('w', encoding='utf-8', newline='\n') as target:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row.get('id')
                if not isinstance(key, str) or not key:
                    raise ValueError(f'Invalid ID at line {line_number}')
                if key in seen:
                    raise ValueError(f'Duplicate ID at line {line_number}: {key}')
                seen.add(key)
                embedded = row.get('split')
                part = assignments.get(key) if assignments is not None else embedded
                if part not in PARTITIONS or (embedded is not None and embedded != part):
                    raise ValueError(f'Missing or conflicting split for {key}')
                if 'label' in row and 'target' in row and row['label'] != row['target']:
                    raise ValueError(f'Conflicting label/target for {key}')
                label = row.get('label', row.get('target'))
                if label is None or isinstance(label, (list, dict)):
                    raise ValueError(f'Missing or invalid label for {key}')
                canonical(label)  # reject NaN/infinity without changing label semantics
                geometry = geometry_from_row(row)
                try:
                    texts = backend.convert(geometry, names, decimal_places)
                except Exception as error:
                    raise ValueError(f'MatText conversion failed for {key}: {error}') from error
                if not isinstance(texts, dict) or set(texts) != set(names):
                    raise ValueError(f'MatText returned unexpected representations for {key}')
                for name, text in texts.items():
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f'MatText representation {name} failed for {key}; no sample dropped')
                    n = len(text); stat = chars[name]
                    stat['min'] = n if stat['min'] is None else min(n, stat['min'])
                    stat['max'] = max(n, stat['max']); stat['total'] += n
                record = dict(id=key, split=part, label=label, source_line=line_number,
                              n_sites=len(geometry['elements']), geometry_sha256=digest(canonical(geometry)),
                              texts=texts, text_sha256={n: digest(t) for n, t in texts.items()})
                for field in ('task', 'group', 'protocol_variant'):
                    if field in row:
                        record[field] = row[field]
                target.write(canonical(record) + '\n')
                counts[part] += 1
        if not seen:
            raise ValueError('Empty input dataset')
        if assignments is not None and seen != set(assignments):
            raise ValueError('Input IDs and split file IDs differ')
        if input_sha != file_hash(input_path) or (split_path and split_sha != file_hash(split_path)):
            raise ValueError('Source changed during export')
        manifest = dict(schema_version=1, kind='mattext-representation-cache',
                        input={'filename': input_path.name, 'sha256': input_sha},
                        split_file={'filename': Path(split_path).name, 'sha256': split_sha} if split_path else None,
                        backend=backend.provenance, representations=names,
                        precision=precision_metadata(names, decimal_places),
                        counts_by_split=dict(sorted(counts.items())), total_rows=len(seen),
                        character_lengths=chars, tokenization_audited=False, texts_truncated=False,
                        geometry_roundtrip_audited=False,
                        output={'filename': 'rows.jsonl', 'sha256': file_hash(temporary/'rows.jsonl')})
        (temporary/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        # Exclusive reservation prevents replacing an output created concurrently.
        output_dir.mkdir()
        # A directory without manifest.json is incomplete and must not be consumed.
        for name in ('rows.jsonl', 'manifest.json'):
            (temporary/name).replace(output_dir/name)
        return manifest
    finally:
        shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--splits', type=Path)
    parser.add_argument('--representations', nargs='+', choices=REPRESENTATIONS,
                        default=['composition', 'atom_sequences_plusplus', 'cif_p1'])
    parser.add_argument('--decimal-places', type=int, default=8)
    args = parser.parse_args()
    try:
        result = export_dataset(args.input, args.output, args.representations,
                                split_path=args.splits, decimal_places=args.decimal_places)
    except (ValueError, KeyError, OSError, ImportError, metadata.PackageNotFoundError) as error:
        parser.exit(2, f'error: {error}\n')
    print(json.dumps({'output': str(args.output), 'rows': result['total_rows'],
                      'sha256': result['output']['sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

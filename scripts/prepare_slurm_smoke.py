"""Prepare a small, real Matbench subset for engineering tests, not a leaderboard run."""
import argparse
import gzip
import json
import random
from pathlib import Path
from pymatgen.core import Structure
from matdecision.io import file_hash, read_json, write_json, write_rows
from matdecision.data.contracts import group_split, validate_rows
from matdecision.data.representations import structure_from_row
from matdecision.prepare import assign_groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--samples', type=int, default=128)
    args = p.parse_args()
    root = Path(args.output)
    if root.exists():
        raise FileExistsError(root)
    source = Path('data/raw/matbench/matbench_mp_is_metal.json.gz')
    expected = next(r['sha256'] for r in read_json('data/manifest.json')['files'] if r['path'] == str(source))
    actual = file_hash(source)
    if actual != expected:
        raise ValueError('Source hash mismatch')
    with gzip.open(source, 'rt') as f:
        raw = json.load(f)
    task = read_json('configs/tasks/mb_mp_is_metal.json')
    order = list(range(len(raw['data'])))
    random.Random(17).shuffle(order)
    rows, groups, counts = [], set(), [0, 0]
    width = len(str(len(raw['data'])))
    for i in order:
        item = dict(zip(raw['columns'], raw['data'][i], strict=True))
        label = int(item['is_metal'])
        if counts[label] >= args.samples//2:
            continue
        row = dict(id=f'mb-mp-is-metal-{i+1:0{width}d}', label=label, structure=item['structure'])
        s = structure_from_row(row)
        if len(s) > 24:
            continue
        group = s.composition.reduced_formula
        if group in groups:
            continue
        groups.add(group)
        row['group'] = group
        rows.append(row)
        counts[label] += 1
        if len(rows) == args.samples:
            break
    if len(rows) != args.samples:
        raise ValueError('Insufficient eligible samples')
    validate_rows(rows, task)
    split = group_split(rows, seed=17)
    split['protocol'] = 'engineering_smoke_real_subset_NOT_official_benchmark'
    write_rows(root/'rows.jsonl', rows)
    write_json(root/'task.json', task)
    write_json(root/'split.json', split)
    write_json(root/'audit.json', dict(source_sha256=actual, source_count=len(raw['data']), sampled_ids=[r['id'] for r in rows], samples=len(rows), class_counts=counts, max_atoms=24, selection='seed 17 shuffled source rows, balanced labels, unique reduced composition, at most 24 atoms', benchmark_eligible=False))
    print(dict(output=str(root), partitions={k:len(split[k]) for k in ['train','val','cal','test']}, counts=counts), flush=True)


if __name__ == '__main__':
    main()

"""Bind pinned JARVIS classification protocols to structures, without training.

Requires the raw files listed in data/phase2_manifest.json. Original benchmark
labels/splits remain unchanged. A separately named ID-disjoint variant removes
overlaps from earlier partitions, giving priority to test, then validation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gc
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import zipfile

from manage_data import ROOT, sha256, target, valid

COMMIT = "57afc55f94c8a6f4562f73a3173968cd4b2f83b1"
THRESHOLDS = {
    "mbj_bandgap": 0.01,
    "spillage": 0.1,
    "magmom_oszicar": 0.05,
    "slme": 10.0,
    "optb88vdw_bandgap": 0.01,
}
SNAPSHOTS = ["8-18-2021", "12-12-2022", "9-24-2025"]
OUTPUT_PREFIX = "data/prepared/phase2/jarvis/"


def read_zip(path: Path):
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.endswith(".json")]
        if len(members) != 1:
            raise ValueError(f"Expected one JSON member: {path.name}")
        return json.loads(archive.read(members[0]))


def atoms_hash(atoms: dict) -> str:
    return hashlib.sha256(json.dumps(atoms, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_rows(relative: str, records) -> dict:
    path = target(ROOT, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as binary:
            temporary = Path(binary.name)
            with gzip.GzipFile(fileobj=binary, filename="", mode="wb", mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as stream:
                    for record in records:
                        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        digest = sha256(temporary)
        if path.exists():
            if sha256(path) != digest:
                raise ValueError(f"Existing prepared file differs; not overwritten: {relative}")
        else:
            with path.open("xb") as output, temporary.open("rb") as source:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
        return {"path": relative, "group": "prepared", "bytes": path.stat().st_size,
                "sha256": digest, "required": False, "url": None,
                "origin": "derived_pinned_jarvis_protocol", "rebuild_command": "python scripts/prepare_phase2_data.py"}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    manifest_path = ROOT / "data/phase2_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    files = [r for r in manifest["files"] if not r["path"].startswith(OUTPUT_PREFIX)]
    lookup = {r["path"]: r for r in files}
    raw_paths = [f"data/raw/jarvis/jdft_3d-{date}.json.zip" for date in SNAPSHOTS]
    protocols = {}
    for prop in THRESHOLDS:
        relative = f"data/raw/jarvis/benchmarks/{COMMIT}/dft_3d_{prop}.json.zip"
        raw_paths.append(relative)
        protocols[prop] = read_zip(target(ROOT, relative))
    for relative in raw_paths:
        if not valid(target(ROOT, relative), lookup[relative]):
            raise ValueError(f"Raw source does not match pinned manifest: {relative}")

    tasks = {}
    for prop, protocol in protocols.items():
        splits = {k: set(protocol[k]) for k in ("train", "val", "test")}
        overlaps = {f"{a}_{b}": sorted(splits[a] & splits[b]) for a, b in
                    [("train", "val"), ("train", "test"), ("val", "test")]}
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            for jid in splits[a] & splits[b]:
                if int(protocol[a][jid]) != int(protocol[b][jid]):
                    raise ValueError(f"Conflicting official labels: {prop} {jid}")
        tasks[prop] = {
            "official_counts": {k: len(v) for k, v in splits.items()},
            "unique_material_ids": len(set.union(*splits.values())),
            "official_cross_partition_ids": overlaps,
            "label_rule": f"class 1 iff raw {prop} > {THRESHOLDS[prop]}; labels are copied from the benchmark",
            "threshold_source": f"https://github.com/usnistgov/jarvis_leaderboard/blob/{COMMIT}/jarvis_leaderboard/contributions/alignn_model/transform_from_figshare.py",
        }

    snapshots = {}
    baseline_atoms = {}
    selected = None
    for date in SNAPSHOTS:
        rows = read_zip(ROOT / f"data/raw/jarvis/jdft_3d-{date}.json.zip")
        by_id = {}
        duplicate_ids = Counter()
        for row in rows:
            jid = row["jid"]
            if jid in by_id:
                duplicate_ids[jid] += 1
                if atoms_hash(row["atoms"]) != atoms_hash(by_id[jid]["atoms"]):
                    raise ValueError(f"Ambiguous structure within snapshot: {date} {jid}")
            by_id[jid] = row
        atom_digests = {jid: atoms_hash(row["atoms"]) for jid, row in by_id.items()}
        changes = sum(atom_digests[jid] != h for jid, h in baseline_atoms.items() if jid in atom_digests)
        if not baseline_atoms:
            baseline_atoms = atom_digests
        snapshot = {"raw_rows": len(rows), "unique_ids": len(by_id), "duplicate_extra_rows": sum(duplicate_ids.values()),
                    "duplicate_ids": dict(duplicate_ids), "atoms_hash_changes_vs_2021": changes, "tasks": {}}
        for prop, protocol in protocols.items():
            missing, invalid, mismatch = set(), set(), set()
            for split in ("train", "val", "test"):
                for jid, label in protocol[split].items():
                    if jid not in by_id:
                        missing.add(jid)
                        continue
                    value = by_id[jid].get(prop)
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        invalid.add(jid)
                        continue
                    if not math.isfinite(value):
                        invalid.add(jid)
                    elif int(value > THRESHOLDS[prop]) != int(label):
                        mismatch.add(jid)
            snapshot["tasks"][prop] = {"missing_ids": sorted(missing), "nonfinite_ids": sorted(invalid), "label_mismatches": sorted(mismatch)}
            if missing or invalid or mismatch:
                raise ValueError(f"Snapshot binding failed: {date} {prop}")
        snapshots[date] = snapshot
        if date == "12-12-2022":
            selected = {jid: {"formula": row["formula"], "atoms": row["atoms"]} for jid, row in by_id.items()}
        del rows, by_id, atom_digests
        gc.collect()

    for prop, protocol in protocols.items():
        for variant in ("official", "id_disjoint"):
            held_test, held_val = set(protocol["test"]), set(protocol["val"])
            counts, removed = Counter(), defaultdict(list)
            material_sets = defaultdict(set)

            def records():
                for split in ("train", "val", "test"):
                    for jid, label in protocol[split].items():
                        drop = variant == "id_disjoint" and (
                            (split == "train" and jid in held_test | held_val)
                            or (split == "val" and jid in held_test))
                        if drop:
                            removed[split].append(jid)
                            continue
                        row = selected[jid]
                        # Restrict model inputs to geometry/composition; no computed properties.
                        atoms = {k: row["atoms"][k] for k in ("lattice_mat", "coords", "elements", "cartesian")}
                        coords, lattice = atoms["coords"], atoms["lattice_mat"]
                        if len(coords) != len(atoms["elements"]) or not coords:
                            raise ValueError(f"Invalid atom count: {jid}")
                        if len(lattice) != 3 or any(len(v) != 3 for v in lattice + coords):
                            raise ValueError(f"Invalid coordinate dimensions: {jid}")
                        if not all(math.isfinite(float(v)) for xyz in lattice + coords for v in xyz):
                            raise ValueError(f"Nonfinite coordinates: {jid}")
                        if int(label) not in (0, 1):
                            raise ValueError(f"Invalid label: {jid}")
                        counts[split] += 1
                        material_sets[split].add(jid)
                        yield {"id": jid, "task": prop, "split": split, "protocol_variant": variant,
                               "formula": row["formula"], "atoms": atoms, "target": int(label)}

            relative = f"{OUTPUT_PREFIX}{prop}/{variant}.jsonl.gz"
            files.append(write_rows(relative, records()))
            if variant == "id_disjoint":
                for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
                    if material_sets[a] & material_sets[b]:
                        raise ValueError(f"Disjoint variant overlaps: {prop}")
                if material_sets["test"] != held_test:
                    raise ValueError(f"Test IDs changed: {prop}")
            tasks[prop][variant] = {"path": relative, "counts": dict(counts), "removed_ids": dict(removed)}
            print(relative, dict(counts), flush=True)

    audit = {
        "schema_version": 1, "prepared_on": "2026-10-26", "status": "passed",
        "selected_structure_snapshot": "jdft_3d-12-12-2022.json.zip",
        "benchmark_commit": COMMIT, "snapshots": snapshots, "tasks": tasks,
        "source_sha256": {r: lookup[r]["sha256"] for r in raw_paths},
        "input_fields": ["formula", "atoms.lattice_mat", "atoms.coords", "atoms.elements", "atoms.cartesian"],
        "id_disjoint_rule": "Preserve test; remove test IDs from val; remove all original val/test IDs from train. Do not claim this is composition/structure OOD.",
        "scope": "Data integrity and explicit snapshot binding, not trained-model evaluation. Does not establish undocumented structures used by every historical leaderboard submission. Inner training/calibration partitions are to be frozen before experiments.",
    }
    (ROOT / "data/metadata/phase2_data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    manifest["files"] = sorted(files, key=lambda r: r["path"])
    manifest["summary"] = {"files": len(files), "bytes": sum(r["bytes"] for r in files)}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("Manifest:", manifest["summary"], flush=True)


if __name__ == "__main__":
    main()

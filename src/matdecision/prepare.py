"""Normalize local datasets and freeze leakage-checked splits; no downloads or jobs."""

from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import zipfile
from sklearn.model_selection import GroupShuffleSplit
from matdecision.io import read_json, write_json, write_rows, file_hash
from matdecision.data.contracts import validate_rows, validate_split


def load_source(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            files = [n for n in z.namelist() if n.endswith(".json")]
            if len(files) != 1:
                raise ValueError("Expected exactly one JSON file in archive")
            return json.loads(z.read(files[0]))
    return read_json(path)


def assign_groups(rows, mode):
    from matdecision.core.config import ensure_builtins
    from matdecision.core.registry import GROUPERS

    ensure_builtins()
    GROUPERS.create(mode, rows)


def official_split(rows, specification, seed):
    """Keep official outer test (and val if supplied); take calibration only from train."""
    by_id = {r["id"]: r for r in rows}
    out = {"protocol": "official_outer_with_grouped_inner", "seed": seed}
    remaining = list(specification["train"])
    out["test"] = list(specification["test"])
    if "val" in specification:
        out["val"] = list(specification["val"])
    for offset, part in enumerate(["cal"] + ([] if "val" in out else ["val"])):
        groups = [by_id[x]["group"] for x in remaining]
        a, b = next(
            GroupShuffleSplit(
                n_splits=1,
                test_size=0.1 if offset == 0 else 1 / 9,
                random_state=seed + offset,
            ).split(remaining, groups=groups)
        )
        out[part] = [remaining[i] for i in b]
        remaining = [remaining[i] for i in a]
    out["train"] = remaining
    out["split_hash"] = validate_split(rows, out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--format", required=True, help="Registered source importer")
    p.add_argument(
        "--task",
        required=True,
        help="Task JSON: id, question, ordered classes, source_target",
    )
    p.add_argument("--output", required=True)
    p.add_argument("--group-mode", default="composition", help="Registered grouper")
    p.add_argument(
        "--split-strategy",
        help="Registered splitter; defaults to group_holdout or official_inner",
    )
    p.add_argument(
        "--plugin", action="append", default=[], help="Explicit local extension module"
    )
    p.add_argument(
        "--official-splits",
        help="Official Matbench validation JSON or explicit train/val/test ID object",
    )
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--expected-sha256")
    args = p.parse_args()
    from matdecision.core.config import ensure_builtins, load_plugins
    from matdecision.core.registry import SOURCES, SPLITTERS
    from matdecision.core.interfaces import SourceImporter, ImportResult

    ensure_builtins()
    load_plugins(args.plugin)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    source_hash = file_hash(args.source)
    if args.expected_sha256 and source_hash != args.expected_sha256:
        raise ValueError("Source hash mismatch")
    task = read_json(args.task)
    raw = load_source(args.source)
    importer = SOURCES.create(args.format)
    if not isinstance(importer, SourceImporter):
        raise TypeError("Source factory must return SourceImporter")
    if args.official_splits and not importer.supports_official_splits:
        raise ValueError(
            "This source does not support historical official splits; snapshot labels cannot replace official labels"
        )
    imported = importer.load(raw, task)
    if not isinstance(imported, ImportResult):
        raise TypeError("SourceImporter.load must return ImportResult")
    rows, excluded = imported.rows, imported.excluded
    from matdecision.data.representations import structure_from_row

    for row in rows:
        if "structure" in row:
            structure_from_row(row)
    assign_groups(rows, args.group_mode)
    counts = validate_rows(rows, task)
    if args.official_splits:
        if not args.expected_sha256:
            raise ValueError(
                "Official protocol requires --expected-sha256 from the data manifest"
            )
        spec = read_json(args.official_splits)
        if "splits" in spec:
            spec = spec["splits"][task["source_dataset"]][f"fold_{args.fold}"]
        split = SPLITTERS.create(
            args.split_strategy or "official_inner",
            rows,
            specification=spec,
            seed=args.seed,
        )
    else:
        split = SPLITTERS.create(
            args.split_strategy or "group_holdout", rows, seed=args.seed
        )
    split["split_hash"] = validate_split(rows, split)
    output.mkdir(parents=True)
    write_rows(output / "rows.jsonl", rows)
    write_json(output / "task.json", task)
    write_json(output / "split.json", split)
    write_json(
        output / "audit.json",
        dict(
            source_sha256=source_hash,
            rows_sha256=file_hash(output / "rows.jsonl"),
            class_counts=counts,
            excluded=excluded,
            group_mode=args.group_mode,
            matcher_tolerances=dict(ltol=0.2, stol=0.3, angle_tol=5),
            official_splits_sha256=file_hash(args.official_splits)
            if args.official_splits
            else None,
            split_hash=split["split_hash"],
        ),
    )
    print(f"Prepared {len(rows)} rows: {output}")


if __name__ == "__main__":
    main()

"""Prepare a leakage-safe, graph-cached view of the frozen benchmark."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .data import (
    CachedStructure,
    assign_union_chemsys_splits,
    build_neighbor_graph,
    parse_cif,
    read_compressed_cif,
    write_graph_cache,
)
from .manifest import BenchmarkManifest, sha256_file


@dataclass(frozen=True)
class PrepareReport:
    n_task_rows: int
    n_effective_rows: int
    n_unique_structures: int
    n_disordered: int
    n_failed: int
    excluded_material_pks: list[int]
    failed_material_pks: list[int]
    split_counts: dict[str, dict[str, int]]
    cutoff: float
    max_neighbors: int
    split_seed: int
    samples_sha256: str
    graphs_sha256: str


def _load_task_rows(manifest: BenchmarkManifest) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    excluded = set(manifest.excluded_material_pks)
    for task_index, task in enumerate(manifest.tasks):
        table = pq.read_table(task.path)
        for row in table.to_pylist():
            if int(row["material_pk"]) in excluded:
                continue
            row["task_id"] = task.id
            row["task_index"] = task_index
            row["source_split"] = row.pop("split")
            rows.append(row)
    return rows


def prepare_benchmark(
    manifest: BenchmarkManifest,
    output_dir: str | Path,
    *,
    cutoff: float = 6.0,
    max_neighbors: int = 50,
    split_seed: int = 20260830,
    disorder: str = "majority",
) -> PrepareReport:
    """Build a single structure cache and a global chemical-system split.

    The source Parquet files are never modified.  Their task-local split is
    retained as ``source_split`` for reproducibility, while ``split`` is the
    strict union split used whenever a backbone is shared across tasks.
    """

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = _load_task_rows(manifest)
    split_by_system = assign_union_chemsys_splits(rows, seed=split_seed)
    for row in rows:
        row["split"] = split_by_system[str(row["chemical_system"])]

    references: dict[int, tuple[int, int]] = {}
    for row in rows:
        pk = int(row["material_pk"])
        reference = (int(row["blob_offset"]), int(row["blob_length"]))
        previous = references.setdefault(pk, reference)
        if previous != reference:
            raise ValueError(f"material_pk {pk} has inconsistent blob references")

    structures: list[CachedStructure] = []
    failed: list[int] = []
    for pk, (offset, length) in sorted(references.items(), key=lambda item: item[1][0]):
        try:
            cif = read_compressed_cif(manifest.blob_path, offset, length)
            parsed = parse_cif(cif, disorder=disorder)
            graph = build_neighbor_graph(
                parsed, cutoff=cutoff, max_neighbors=max_neighbors
            )
        except Exception:
            failed.append(pk)
            continue
        structures.append(
            CachedStructure(
                material_pk=pk,
                lattice=parsed.lattice,
                frac_coords=parsed.frac_coords,
                atomic_numbers=parsed.atomic_numbers,
                edge_index=graph.edge_index,
                cell_offsets=graph.cell_offsets,
                disordered=parsed.disordered,
            )
        )

    failed_set = set(failed)
    effective_rows = [row for row in rows if int(row["material_pk"]) not in failed_set]
    effective_rows.sort(key=lambda row: (int(row["task_index"]), int(row["material_pk"])))
    samples_path = output / "samples.parquet"
    graphs_path = output / "graphs.npz"
    pq.write_table(
        pa.Table.from_pylist(effective_rows),
        samples_path,
        compression="zstd",
        use_dictionary=["task_id", "split", "source_split", "chemical_system"],
    )
    write_graph_cache(graphs_path, structures)

    split_counts: dict[str, dict[str, int]] = {}
    counters: dict[str, Counter[str]] = defaultdict(Counter)
    for row in effective_rows:
        counters[str(row["task_id"])][str(row["split"])] += 1
    for task in manifest.tasks:
        split_counts[task.id] = {
            split: int(counters[task.id].get(split, 0))
            for split in ("train", "val", "test")
        }
    report = PrepareReport(
        n_task_rows=len(rows),
        n_effective_rows=len(effective_rows),
        n_unique_structures=len(structures),
        n_disordered=sum(item.disordered for item in structures),
        n_failed=len(failed),
        excluded_material_pks=list(manifest.excluded_material_pks),
        failed_material_pks=sorted(failed),
        split_counts=split_counts,
        cutoff=float(cutoff),
        max_neighbors=int(max_neighbors),
        split_seed=int(split_seed),
        samples_sha256=sha256_file(samples_path),
        graphs_sha256=sha256_file(graphs_path),
    )
    (output / "PREPARE_REPORT.json").write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True), encoding="utf-8"
    )
    return report

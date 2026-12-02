"""Immutable data contracts for the CGTNet small-data benchmark."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


REQUIRED_COLUMNS = frozenset(
    {
        "material_pk",
        "target",
        "n_observations",
        "value_spread",
        "split",
        "formula",
        "chemical_system",
        "is_experimental",
        "n_atoms",
        "blob_offset",
        "blob_length",
    }
)
VALID_SPLITS = frozenset({"train", "val", "test"})
VALID_TRANSFORMS = frozenset({"identity", "log1p"})


class DataContractError(ValueError):
    """Raised when a benchmark input differs from its frozen contract."""


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TaskSpec:
    id: str
    path: Path
    sha256: str
    unit: str
    target_transform: str
    expected_rows: int
    expected_splits: dict[str, int]


@dataclass(frozen=True)
class BenchmarkManifest:
    path: Path
    data_root: Path
    blob_path: Path
    blob_sha256: str
    tasks: tuple[TaskSpec, ...]
    excluded_material_pks: tuple[int, ...]

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(task.id for task in self.tasks)


@dataclass(frozen=True)
class TaskAudit:
    rows: int
    unique_materials: int
    split_counts: dict[str, int]
    sha256: str


@dataclass(frozen=True)
class BenchmarkAudit:
    tasks: dict[str, TaskAudit]
    blob_sha256: str


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise DataContractError(f"{context} is missing {key!r}")
    return mapping[key]


def load_benchmark_manifest(path: str | Path, data_root: str | Path) -> BenchmarkManifest:
    manifest_path = Path(path).resolve()
    root = Path(data_root).resolve()
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataContractError(f"cannot read manifest {manifest_path}: {exc}") from exc
    if payload.get("schema_version") != 1:
        raise DataContractError("unsupported manifest schema_version")
    raw_tasks = payload.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise DataContractError("manifest tasks must be a non-empty list")

    tasks: list[TaskSpec] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_tasks):
        context = f"tasks[{index}]"
        if not isinstance(raw, dict):
            raise DataContractError(f"{context} must be an object")
        task_id = str(_require(raw, "id", context))
        if task_id in seen:
            raise DataContractError(f"duplicate task id {task_id!r}")
        seen.add(task_id)
        transform = str(_require(raw, "target_transform", context))
        if transform not in VALID_TRANSFORMS:
            raise DataContractError(f"unsupported target transform {transform!r}")
        expected_splits = {
            str(key): int(value)
            for key, value in dict(_require(raw, "expected_splits", context)).items()
        }
        if set(expected_splits) != VALID_SPLITS:
            raise DataContractError(f"{context} must define train, val, and test counts")
        tasks.append(
            TaskSpec(
                id=task_id,
                path=(root / str(_require(raw, "dataset", context))).resolve(),
                sha256=str(_require(raw, "sha256", context)),
                unit=str(_require(raw, "unit", context)),
                target_transform=transform,
                expected_rows=int(_require(raw, "expected_rows", context)),
                expected_splits=expected_splits,
            )
        )

    excluded = tuple(sorted({int(pk) for pk in payload.get("excluded_material_pks", [])}))
    return BenchmarkManifest(
        path=manifest_path,
        data_root=root,
        blob_path=(root / str(_require(payload, "blob", "manifest"))).resolve(),
        blob_sha256=str(_require(payload, "blob_sha256", "manifest")),
        tasks=tuple(tasks),
        excluded_material_pks=excluded,
    )


def audit_dataset_files(manifest: BenchmarkManifest) -> BenchmarkAudit:
    audits: dict[str, TaskAudit] = {}
    for task in manifest.tasks:
        if not task.path.is_file():
            raise DataContractError(f"dataset does not exist: {task.path}")
        digest = sha256_file(task.path)
        if digest != task.sha256:
            raise DataContractError(
                f"SHA-256 mismatch for {task.id}: expected {task.sha256}, got {digest}"
            )
        parquet = pq.ParquetFile(task.path)
        columns = set(parquet.schema_arrow.names)
        missing = sorted(REQUIRED_COLUMNS - columns)
        if missing:
            raise DataContractError(f"{task.id} missing columns: {', '.join(missing)}")
        table = pq.read_table(task.path, columns=["material_pk", "split"])
        material_pks = table.column("material_pk").to_pylist()
        unique_materials = len(set(material_pks))
        if unique_materials != len(material_pks):
            raise DataContractError(f"{task.id} contains duplicate material_pk rows")
        split_counts = dict(Counter(table.column("split").to_pylist()))
        unknown = sorted(set(split_counts) - VALID_SPLITS)
        if unknown:
            raise DataContractError(f"{task.id} contains unknown splits: {unknown}")
        normalized_counts = {split: int(split_counts.get(split, 0)) for split in sorted(VALID_SPLITS)}
        if table.num_rows != task.expected_rows:
            raise DataContractError(
                f"{task.id} row count changed: expected {task.expected_rows}, got {table.num_rows}"
            )
        if normalized_counts != task.expected_splits:
            raise DataContractError(
                f"{task.id} split counts changed: expected {task.expected_splits}, "
                f"got {normalized_counts}"
            )
        audits[task.id] = TaskAudit(
            rows=table.num_rows,
            unique_materials=unique_materials,
            split_counts=normalized_counts,
            sha256=digest,
        )

    if not manifest.blob_path.is_file():
        raise DataContractError(f"structure blob does not exist: {manifest.blob_path}")
    blob_digest = sha256_file(manifest.blob_path)
    if blob_digest != manifest.blob_sha256:
        raise DataContractError(
            f"structure blob SHA-256 mismatch: expected {manifest.blob_sha256}, got {blob_digest}"
        )
    return BenchmarkAudit(tasks=audits, blob_sha256=blob_digest)

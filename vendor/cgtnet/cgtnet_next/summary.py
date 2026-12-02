"""Aggregate staged CGTNet runs without conflating regression metrics.

The formal benchmark layout is::

    ROOT/cgtnet-r/seed-17/val_metrics.json
    ROOT/cgtnet-e/seed-17/val_metrics.json
    ROOT/cgtnet-x/seed-17/val_metrics.json

``test_metrics.json`` is optional as a set: either every discovered run has
one, or none does.  This all-or-none rule prevents selective test reporting.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence


MOHS = "mohs_hardness__experiment"
EPC = "electron_phonon_coupling__other"
PHONON = "phonon_log_average_frequency__other"
BARRIER = "migration_barrier__BVSE_3D_Li"

TASKS = (MOHS, EPC, PHONON, BARRIER)
TASK_LABELS = {
    MOHS: "Mohs hardness",
    EPC: "Electron-phonon coupling",
    PHONON: "Phonon log-average frequency",
    BARRIER: "Li migration barrier (BVSE 3D)",
}
COHORTS = {
    "mohs": (MOHS,),
    "epc_plus_phonon": (EPC, PHONON),
    "barrier": (BARRIER,),
}
COHORT_LABELS = {
    "mohs": "Mohs",
    "epc_plus_phonon": "EPC + phonon",
    "barrier": "Barrier",
}
METRIC_DIRECTIONS = {
    "mae": "lower_is_better",
    "nmae": "lower_is_better",
    "r2": "higher_is_better",
}
TASK_METRICS = ("mae", "r2", "nmae")


def _variant_code(name: str) -> str | None:
    normalized = name.strip().lower().replace("_", "-")
    aliases = {
        "r": "r",
        "cgtnet-r": "r",
        "e": "e",
        "cgtnet-e": "e",
        "x": "x",
        "cgtnet-x": "x",
        "comp": "comp",
        "cgtnet-comp": "comp",
    }
    return aliases.get(normalized)


def _variant_sort_key(name: str) -> tuple[int, str]:
    order = {"comp": 0, "r": 1, "e": 2, "x": 3}
    code = _variant_code(name)
    return order.get(code or "", 99), name


def _seed_sort_key(name: str) -> tuple[int, int | str]:
    suffix = name.removeprefix("seed-")
    try:
        return 0, int(suffix)
    except ValueError:
        return 1, suffix


def _load_task_metrics(path: Path) -> dict[str, dict[str, float]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read metrics from {path}: {error}") from error
    if not isinstance(payload, Mapping):
        raise ValueError(f"metrics file must contain a JSON object: {path}")

    missing = [task for task in TASKS if task not in payload]
    if missing:
        raise ValueError(f"missing required tasks in {path}: {', '.join(missing)}")

    result: dict[str, dict[str, float]] = {}
    for task in TASKS:
        raw_task = payload[task]
        if not isinstance(raw_task, Mapping):
            raise ValueError(f"task {task!r} must map to an object in {path}")
        result[task] = {}
        for metric in TASK_METRICS:
            if metric not in raw_task:
                raise ValueError(f"missing metric {metric!r} for task {task!r} in {path}")
            try:
                value = float(raw_task[metric])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"metric {metric!r} for task {task!r} is not numeric in {path}"
                ) from error
            if not math.isfinite(value):
                raise ValueError(
                    f"metric {metric!r} for task {task!r} is not finite in {path}"
                )
            if metric in {"mae", "nmae"} and value < 0:
                raise ValueError(
                    f"metric {metric!r} for task {task!r} is negative in {path}"
                )
            result[task][metric] = value
    return result


def _summary_stat(values_by_seed: Mapping[str, float]) -> dict[str, Any]:
    values = [float(value) for value in values_by_seed.values()]
    if not values:
        raise ValueError("cannot summarize an empty seed set")
    return {
        "mean": statistics.fmean(values),
        # A one-run sample has no defined sample standard deviation.  Null is
        # more honest than silently reporting zero variability.
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "n_seeds": len(values),
        "values_by_seed": dict(values_by_seed),
    }


def _aggregate_variant(seed_paths: Mapping[str, Path]) -> dict[str, Any]:
    loaded = {
        seed: _load_task_metrics(path)
        for seed, path in sorted(seed_paths.items(), key=lambda item: _seed_sort_key(item[0]))
    }
    tasks: dict[str, dict[str, dict[str, Any]]] = {}
    for task in TASKS:
        tasks[task] = {}
        for metric in TASK_METRICS:
            values = {seed: rows[task][metric] for seed, rows in loaded.items()}
            tasks[task][metric] = _summary_stat(values)

    cohorts: dict[str, dict[str, dict[str, Any]]] = {}
    for cohort, members in COHORTS.items():
        values = {
            seed: statistics.fmean(rows[task]["nmae"] for task in members)
            for seed, rows in loaded.items()
        }
        cohorts[cohort] = {"nmae": _summary_stat(values)}

    macro_r2 = {
        seed: statistics.fmean(rows[task]["r2"] for task in TASKS)
        for seed, rows in loaded.items()
    }
    return {
        "seeds": list(loaded),
        "tasks": tasks,
        "cohorts": cohorts,
        "macro": {"r2": _summary_stat(macro_r2)},
    }


def _improvement_percent(current: float, baseline: float, direction: str) -> float | None:
    if baseline == 0.0:
        return None
    if direction == "lower_is_better":
        return 100.0 * (baseline - current) / abs(baseline)
    if direction == "higher_is_better":
        return 100.0 * (current - baseline) / abs(baseline)
    raise ValueError(f"unknown metric direction: {direction}")


def _attach_baseline_comparisons(
    variants: Mapping[str, dict[str, Any]], baseline_name: str
) -> None:
    baseline = variants[baseline_name]
    for variant_name, variant in variants.items():
        is_baseline = variant_name == baseline_name
        for task in TASKS:
            for metric in TASK_METRICS:
                stat = variant["tasks"][task][metric]
                baseline_stat = baseline["tasks"][task][metric]
                stat["improvement_percent_vs_r"] = (
                    0.0
                    if is_baseline
                    else _improvement_percent(
                        stat["mean"],
                        baseline_stat["mean"],
                        METRIC_DIRECTIONS[metric],
                    )
                )
        for cohort in COHORTS:
            stat = variant["cohorts"][cohort]["nmae"]
            baseline_stat = baseline["cohorts"][cohort]["nmae"]
            stat["improvement_percent_vs_r"] = (
                0.0
                if is_baseline
                else _improvement_percent(
                    stat["mean"],
                    baseline_stat["mean"],
                    METRIC_DIRECTIONS["nmae"],
                )
            )
        stat = variant["macro"]["r2"]
        baseline_stat = baseline["macro"]["r2"]
        stat["improvement_percent_vs_r"] = (
            0.0
            if is_baseline
            else _improvement_percent(
                stat["mean"],
                baseline_stat["mean"],
                METRIC_DIRECTIONS["r2"],
            )
        )


def _discover_val_runs(root: Path) -> dict[str, dict[str, Path]]:
    runs: dict[str, dict[str, Path]] = {}
    for path in sorted(root.glob("*/seed-*/val_metrics.json")):
        variant = path.parent.parent.name
        seed = path.parent.name
        runs.setdefault(variant, {})[seed] = path
    if not runs:
        raise ValueError(f"no variant/seed-*/val_metrics.json runs found under {root}")

    baselines = [name for name in runs if _variant_code(name) == "r"]
    if len(baselines) != 1:
        raise ValueError("exactly one CGTNet-R variant is required for relative comparisons")
    baseline_seeds = set(runs[baselines[0]])
    for variant, seed_paths in runs.items():
        if set(seed_paths) != baseline_seeds:
            raise ValueError(
                f"seed set for {variant!r} does not match CGTNet-R: "
                f"{sorted(seed_paths)} != {sorted(baseline_seeds)}"
            )
    return runs


def summarize_runs(root: str | Path) -> dict[str, Any]:
    """Summarize a complete formal validation root into JSON-safe data."""

    source_root = Path(root).resolve()
    if not source_root.is_dir():
        raise ValueError(f"summary root is not a directory: {source_root}")
    val_runs = _discover_val_runs(source_root)
    baseline_name = next(name for name in val_runs if _variant_code(name) == "r")

    all_val_paths = [path for seed_paths in val_runs.values() for path in seed_paths.values()]
    test_paths = [path.with_name("test_metrics.json") for path in all_val_paths]
    test_presence = [path.is_file() for path in test_paths]
    if any(test_presence) and not all(test_presence):
        raise ValueError("test_metrics.json must be present for all runs or no runs")

    split_paths: dict[str, dict[str, dict[str, Path]]] = {"val": val_runs}
    if all(test_presence):
        split_paths["test"] = {
            variant: {
                seed: path.with_name("test_metrics.json")
                for seed, path in seed_paths.items()
            }
            for variant, seed_paths in val_runs.items()
        }

    splits: dict[str, Any] = {}
    for split, variant_paths in split_paths.items():
        variants = {
            variant: _aggregate_variant(seed_paths)
            for variant, seed_paths in sorted(
                variant_paths.items(), key=lambda item: _variant_sort_key(item[0])
            )
        }
        _attach_baseline_comparisons(variants, baseline_name)
        splits[split] = {
            "baseline_variant": baseline_name,
            "variants": variants,
        }

    return {
        "schema_version": 1,
        "source_root": str(source_root),
        "metric_directions": dict(METRIC_DIRECTIONS),
        "relative_to_r": {
            "field": "improvement_percent_vs_r",
            "semantics": "positive_is_better",
            "lower_is_better_formula": "100 * (R - variant) / abs(R)",
            "higher_is_better_formula": "100 * (variant - R) / abs(R)",
        },
        "cohort_definitions": {name: list(tasks) for name, tasks in COHORTS.items()},
        "splits": splits,
    }


def _format_stat(stat: Mapping[str, Any]) -> str:
    mean = float(stat["mean"])
    sample_sd = stat["sample_sd"]
    spread = "n/a" if sample_sd is None else f"{float(sample_sd):.4f}"
    return f"{mean:.4f} ± {spread}"


def _format_percent(value: float | None) -> str:
    return "n/a" if value is None else f"{float(value):+.2f}%"


def render_markdown(summary: Mapping[str, Any]) -> str:
    """Render the structured result as separate, direction-aware tables."""

    lines = [
        "# CGTNet staged benchmark summary",
        "",
        f"Source: `{summary['source_root']}`",
        "",
        "统计口径：所有数值均为跨 seed 的 mean ± sample SD；单 seed 的 sample SD 记为 n/a。",
        "",
        "- MAE / nMAE：越低越好。",
        "- R²：越高越好。",
        "- 两类方向分别报告，不会合并成单一分数。`vs R` 为方向一致的改善百分比，正值表示优于 CGTNet-R。",
        "",
    ]
    splits = summary["splits"]
    split_labels = {"val": "Validation", "test": "Test"}
    for split, split_payload in splits.items():
        variants = split_payload["variants"]
        lines.extend(
            [
                f"## {split_labels.get(split, split.title())} (`{split}`)",
                "",
                "### 每任务 MAE、R² 与 nMAE",
                "",
                "| Variant | Task | MAE ↓ | MAE vs R | R² ↑ | R² vs R | nMAE ↓ | nMAE vs R |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for variant, variant_payload in variants.items():
            for task in TASKS:
                metrics = variant_payload["tasks"][task]
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            variant,
                            TASK_LABELS[task],
                            _format_stat(metrics["mae"]),
                            _format_percent(metrics["mae"]["improvement_percent_vs_r"]),
                            _format_stat(metrics["r2"]),
                            _format_percent(metrics["r2"]["improvement_percent_vs_r"]),
                            _format_stat(metrics["nmae"]),
                            _format_percent(metrics["nmae"]["improvement_percent_vs_r"]),
                        ]
                    )
                    + " |"
                )

        lines.extend(
            [
                "",
                "### 三证据 cohort nMAE",
                "",
                "EPC 与 phonon 先在同一 seed 内取平均，再跨 seed 汇总，因此只算一份耦合证据。",
                "",
                "| Variant | Cohort | nMAE ↓ | nMAE vs R |",
                "|---|---|---:|---:|",
            ]
        )
        for variant, variant_payload in variants.items():
            for cohort in COHORTS:
                stat = variant_payload["cohorts"][cohort]["nmae"]
                lines.append(
                    f"| {variant} | {COHORT_LABELS[cohort]} | {_format_stat(stat)} | "
                    f"{_format_percent(stat['improvement_percent_vs_r'])} |"
                )

        lines.extend(
            [
                "",
                "### Macro R²",
                "",
                "每个 seed 内先对四个任务的 R² 等权平均，再跨 seed 汇总。",
                "",
                "| Variant | Macro R² ↑ | Macro R² vs R |",
                "|---|---:|---:|",
            ]
        )
        for variant, variant_payload in variants.items():
            stat = variant_payload["macro"]["r2"]
            lines.append(
                f"| {variant} | {_format_stat(stat)} | "
                f"{_format_percent(stat['improvement_percent_vs_r'])} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_summary(
    root: str | Path,
    json_out: str | Path,
    markdown_out: str | Path,
) -> dict[str, Any]:
    """Build both audited outputs and return the structured representation."""

    summary = summarize_runs(root)
    json_path = Path(json_out).resolve()
    markdown_path = Path(markdown_out).resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cgtnet_next.summary",
        description="Aggregate formal CGTNet-R/E/X MAE, R2 and nMAE across seeds",
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    write_summary(args.root, args.json_out, args.markdown_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Regression metrics reported after conversion to physical target units."""

from __future__ import annotations

import math
from typing import Mapping

import torch

from .dataset import TaskTargetScaler


def cohort_macro_metric(
    task_metrics: Mapping[str, Mapping[str, float | int]],
    cohorts: tuple[tuple[str, ...], ...],
    *,
    metric: str = "nmae",
) -> float:
    """Average a metric over evidence cohorts rather than raw task count.

    Closely paired targets can share nearly every crystal (as do electron-
    phonon coupling and phonon log-average frequency here).  Averaging within
    each declared cohort first prevents such a pair from counting as two
    independent pieces of evidence in the portfolio score.
    """

    if not cohorts or any(not cohort for cohort in cohorts):
        raise ValueError("cohorts must be non-empty")
    flattened = [task for cohort in cohorts for task in cohort]
    if len(flattened) != len(set(flattened)):
        raise ValueError("a task cannot occur in more than one cohort")
    missing = sorted(task for task in flattened if task not in task_metrics)
    if missing:
        raise ValueError(f"missing task metrics: {', '.join(missing)}")

    cohort_values: list[float] = []
    for cohort in cohorts:
        values: list[float] = []
        for task in cohort:
            if metric not in task_metrics[task]:
                raise ValueError(f"missing metric {metric!r} for task {task!r}")
            value = float(task_metrics[task][metric])
            if not math.isfinite(value):
                raise ValueError(f"metric {metric!r} for task {task!r} is not finite")
            values.append(value)
        cohort_values.append(sum(values) / len(values))
    return sum(cohort_values) / len(cohort_values)


def _flat_double(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to(device="cpu", dtype=torch.float64).reshape(-1)


def regression_metrics(
    target: torch.Tensor,
    prediction: torch.Tensor,
    *,
    train_mad: float,
) -> dict[str, float | int]:
    """Compute physical-unit regression metrics using a train-only MAD scale."""

    target = _flat_double(target)
    prediction = _flat_double(prediction)
    if target.shape != prediction.shape:
        raise ValueError("target and prediction must have the same shape")
    if target.numel() == 0:
        raise ValueError("metrics require non-empty inputs")
    if not torch.isfinite(target).all() or not torch.isfinite(prediction).all():
        raise ValueError("metrics require finite inputs")
    if not math.isfinite(train_mad) or train_mad <= 0:
        raise ValueError("train_mad must be finite and positive")

    residual = prediction - target
    absolute_error = residual.abs()
    sum_squares = residual.square().sum()
    centered_sum_squares = (target - target.mean()).square().sum()
    r2 = (
        float(1.0 - sum_squares / centered_sum_squares)
        if float(centered_sum_squares) > 0.0
        else math.nan
    )
    mae = float(absolute_error.mean())
    return {
        "mae": mae,
        "rmse": float(residual.square().mean().sqrt()),
        "r2": r2,
        "medae": float(absolute_error.median()),
        "nmae": mae / float(train_mad),
        "n": int(target.numel()),
    }


def per_task_regression_metrics(
    normalized_prediction: torch.Tensor,
    physical_target: torch.Tensor,
    task_index: torch.Tensor,
    scaler: TaskTargetScaler,
) -> dict[str, Mapping[str, float | int]]:
    """Denormalize predictions and compute each task plus unweighted macro means."""

    normalized_prediction = normalized_prediction.reshape(-1)
    physical_target = physical_target.reshape(-1)
    task_index = task_index.long().reshape(-1)
    if not (
        normalized_prediction.shape == physical_target.shape == task_index.shape
    ):
        raise ValueError("prediction, target, and task_index must have the same shape")
    physical_prediction = scaler.denormalize(normalized_prediction, task_index)

    result: dict[str, Mapping[str, float | int]] = {}
    task_results: list[dict[str, float | int]] = []
    for index, name in enumerate(scaler.task_ids):
        keep = task_index == index
        if not bool(keep.any()):
            continue
        metrics = regression_metrics(
            physical_target[keep],
            physical_prediction[keep],
            train_mad=scaler.stats[index].mad,
        )
        result[name] = metrics
        task_results.append(metrics)
    if not task_results:
        raise ValueError("no predictions correspond to fitted tasks")

    macro: dict[str, float | int] = {}
    for metric in ("mae", "rmse", "r2", "medae", "nmae"):
        values = [float(item[metric]) for item in task_results]
        finite = [value for value in values if math.isfinite(value)]
        macro[metric] = sum(finite) / len(finite) if finite else math.nan
    macro["n"] = sum(int(item["n"]) for item in task_results)
    result["macro"] = macro
    return result

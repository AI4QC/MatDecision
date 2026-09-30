"""Leakage-safe train/validation loop for the CGTNet model family."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import EdgeBudgetBatchSampler, TaskTargetScaler, make_graph_loader
from .metrics import cohort_macro_metric, per_task_regression_metrics


def task_balanced_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    task_index: torch.Tensor,
    *,
    beta: float,
) -> torch.Tensor:
    """Average within tasks first so dataset size does not set task weight."""

    prediction = prediction.reshape(-1)
    target = target.reshape(-1)
    task_index = task_index.long().reshape(-1)
    if not (prediction.shape == target.shape == task_index.shape):
        raise ValueError("prediction, target, and task_index must have the same shape")
    if prediction.numel() == 0:
        raise ValueError("task-balanced loss requires non-empty inputs")
    if beta <= 0:
        raise ValueError("beta must be positive")
    point_loss = F.smooth_l1_loss(
        prediction, target, reduction="none", beta=beta
    )
    task_losses = [
        point_loss[task_index == task].mean()
        for task in torch.unique(task_index, sorted=True)
    ]
    return torch.stack(task_losses).mean()


@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int = 300
    min_epochs: int = 1
    patience: int = 30
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    huber_delta: float = 1.0
    min_delta: float = 0.0
    max_grad_norm: float | None = 5.0
    max_graphs: int = 32
    max_edges: int = 120_000
    num_workers: int = 0
    device: str = "auto"
    seed: int = 17
    selection_cohorts: tuple[tuple[str, ...], ...] | None = None
    lr_reduce_patience: int = 5
    lr_reduce_factor: float = 0.5
    min_learning_rate: float = 1e-6

    def __post_init__(self) -> None:
        if self.max_epochs <= 0 or self.min_epochs <= 0 or self.patience <= 0:
            raise ValueError("epoch limits and patience must be positive")
        if self.min_epochs > self.max_epochs:
            raise ValueError("min_epochs cannot exceed max_epochs")
        if self.learning_rate < 0 or self.weight_decay < 0:
            raise ValueError("learning_rate and weight_decay cannot be negative")
        if self.huber_delta <= 0 or self.max_graphs <= 0 or self.max_edges <= 0:
            raise ValueError("huber_delta and batch budgets must be positive")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive when specified")
        if self.lr_reduce_patience < 0:
            raise ValueError("lr_reduce_patience cannot be negative")
        if not 0.0 < self.lr_reduce_factor < 1.0:
            raise ValueError("lr_reduce_factor must lie between zero and one")
        if self.min_learning_rate < 0:
            raise ValueError("min_learning_rate cannot be negative")


@dataclass(frozen=True)
class TrainingResult:
    checkpoint_path: Path
    best_epoch: int
    best_val_loss: float
    best_selection_score: float
    epochs_ran: int
    history: tuple[Mapping[str, float | int], ...]


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return resolved


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_inputs(train_dataset, val_dataset, scaler: TaskTargetScaler) -> None:
    if getattr(train_dataset, "split", None) != "train":
        raise ValueError("fit_model requires a training split")
    if getattr(val_dataset, "split", None) != "val":
        raise ValueError("fit_model requires a validation split; test data are forbidden")
    if tuple(train_dataset.task_ids) != tuple(val_dataset.task_ids):
        raise ValueError("training and validation datasets must use identical task_ids")
    if tuple(train_dataset.task_ids) != tuple(scaler.task_ids):
        raise ValueError("target scaler task_ids do not match the datasets")


def _batch_loss(
    model: nn.Module,
    batch,
    scaler: TaskTargetScaler,
    *,
    huber_delta: float,
) -> torch.Tensor:
    prediction = model(batch).reshape(-1)
    physical_target = batch.y.reshape(-1).to(dtype=prediction.dtype)
    task_index = batch.task_id.long().reshape(-1)
    if prediction.shape != physical_target.shape:
        raise ValueError("model must return one scalar prediction per graph")
    normalized_target = scaler.normalize(physical_target, task_index)
    return task_balanced_smooth_l1(
        prediction,
        normalized_target,
        task_index,
        beta=huber_delta,
    )


def _run_epoch(
    model: nn.Module,
    loader,
    scaler: TaskTargetScaler,
    device: torch.device,
    *,
    huber_delta: float,
    optimizer: torch.optim.Optimizer | None,
    max_grad_norm: float | None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_graphs = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            batch = batch.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = _batch_loss(model, batch, scaler, huber_delta=huber_delta)
            if training:
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            n_graphs = int(batch.y.numel())
            total_loss += float(loss.detach()) * n_graphs
            total_graphs += n_graphs
    if total_graphs == 0:
        raise ValueError("cannot run an epoch on an empty dataset")
    return total_loss / total_graphs


def _atomic_checkpoint(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def fit_model(
    model: nn.Module,
    train_dataset,
    val_dataset,
    scaler: TaskTargetScaler,
    checkpoint_path: str | Path,
    config: TrainingConfig,
) -> TrainingResult:
    """Fit on train, select on validation, and never accept a test dataset."""

    _validate_inputs(train_dataset, val_dataset, scaler)
    _seed_everything(config.seed)
    device = _resolve_device(config.device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.lr_reduce_factor,
        patience=config.lr_reduce_patience,
        min_lr=config.min_learning_rate,
    )
    train_loader = make_graph_loader(
        train_dataset,
        max_graphs=config.max_graphs,
        max_edges=config.max_edges,
        shuffle=True,
        seed=config.seed,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = make_graph_loader(
        val_dataset,
        max_graphs=config.max_graphs,
        max_edges=config.max_edges,
        shuffle=False,
        seed=config.seed,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )
    train_sampler = train_loader.batch_sampler
    checkpoint = Path(checkpoint_path)
    best_val_loss = float("inf")
    best_selection_score = float("inf")
    best_epoch = -1
    stale_epochs = 0
    history: list[Mapping[str, float | int]] = []

    for epoch in range(config.max_epochs):
        if isinstance(train_sampler, EdgeBudgetBatchSampler):
            train_sampler.set_epoch(epoch)
        train_loss = _run_epoch(
            model,
            train_loader,
            scaler,
            device,
            huber_delta=config.huber_delta,
            optimizer=optimizer,
            max_grad_norm=config.max_grad_norm,
        )
        val_loss = _run_epoch(
            model,
            val_loader,
            scaler,
            device,
            huber_delta=config.huber_delta,
            optimizer=None,
            max_grad_norm=None,
        )
        val_metrics = evaluate_model(
            model,
            val_dataset,
            scaler,
            device=str(device),
            max_graphs=config.max_graphs,
            max_edges=config.max_edges,
            num_workers=config.num_workers,
        )
        val_macro_nmae = float(val_metrics["macro"]["nmae"])
        if config.selection_cohorts is None:
            selection_name = "macro_nmae"
            selection_score = val_macro_nmae
        else:
            selection_name = "cohort_macro_nmae"
            selection_score = cohort_macro_metric(
                val_metrics,
                tuple(tuple(cohort) for cohort in config.selection_cohorts),
                metric="nmae",
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_nmae": val_macro_nmae,
                "selection_score": selection_score,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if selection_score < best_selection_score - config.min_delta:
            best_val_loss = val_loss
            best_selection_score = selection_score
            best_epoch = epoch
            stale_epochs = 0
            _atomic_checkpoint(
                checkpoint,
                {
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "selection_name": selection_name,
                    "selection_score": best_selection_score,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "task_ids": list(scaler.task_ids),
                    "target_scaler": scaler.state_dict(),
                    "training_config": asdict(config),
                },
            )
        else:
            stale_epochs += 1
            if (
                stale_epochs >= config.patience
                and epoch + 1 >= config.min_epochs
            ):
                break
        scheduler.step(selection_score)

    if best_epoch < 0:
        raise RuntimeError("training completed without a finite validation checkpoint")
    best_payload = torch.load(checkpoint, map_location=device)
    model.load_state_dict(best_payload["model_state_dict"])
    return TrainingResult(
        checkpoint_path=checkpoint,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_selection_score=best_selection_score,
        epochs_ran=len(history),
        history=tuple(history),
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataset,
    scaler: TaskTargetScaler,
    *,
    device: str = "auto",
    max_graphs: int = 32,
    max_edges: int = 120_000,
    num_workers: int = 0,
) -> dict[str, Mapping[str, float | int]]:
    """Evaluate a frozen model on an explicitly supplied split in physical units."""

    if tuple(dataset.task_ids) != tuple(scaler.task_ids):
        raise ValueError("target scaler task_ids do not match the evaluation dataset")
    resolved_device = _resolve_device(device)
    model.to(resolved_device)
    model.eval()
    loader = make_graph_loader(
        dataset,
        max_graphs=max_graphs,
        max_edges=max_edges,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=resolved_device.type == "cuda",
    )
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    tasks: list[torch.Tensor] = []
    for batch in loader:
        batch = batch.to(resolved_device)
        predictions.append(model(batch).reshape(-1).cpu())
        targets.append(batch.y.reshape(-1).cpu())
        tasks.append(batch.task_id.long().reshape(-1).cpu())
    if not predictions:
        raise ValueError("cannot evaluate an empty dataset")
    return per_task_regression_metrics(
        torch.cat(predictions),
        torch.cat(targets),
        torch.cat(tasks),
        scaler,
    )

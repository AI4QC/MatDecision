"""Reproducible orchestration for leakage-safe CGTNet experiments.

Training and final evaluation are intentionally separate entry points.  The
training path constructs only the train and validation views; a test view can
only be requested explicitly through :func:`evaluate_checkpoint`.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .baselines import CGTNetComp
from .dataset import PreparedCrystalDataset, TaskTargetScaler
from .models import CGTNetE, CGTNetR, CGTNetX
from .training import (
    TrainingConfig,
    TrainingResult,
    evaluate_model,
    fit_model,
)


MODEL_VARIANTS = frozenset({"comp", "r", "e", "x"})


@dataclass(frozen=True)
class ModelConfig:
    """Serializable architecture settings shared by CGTNet-Comp/R/E/X."""

    variant: str
    hidden_dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    num_radial: int = 32
    cutoff: float = 6.0
    ffn_multiplier: int = 2
    dropout: float = 0.0
    composition_residual: bool = True
    max_atomic_number: int = 118
    vector_dim: int = 32
    layer_scale_init: float = 1e-2
    vector_layer_scale_init: float = 1e-2
    equivariant_fusion_init: float = 0.0
    radial_conditioning: bool = False
    task_adapter_dim: int = 0

    def __post_init__(self) -> None:
        normalized_variant = self.variant.lower()
        object.__setattr__(self, "variant", normalized_variant)
        if normalized_variant not in MODEL_VARIANTS:
            raise ValueError(
                f"variant must be one of {sorted(MODEL_VARIANTS)}, got {self.variant!r}"
            )
        integer_fields = {
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_radial": self.num_radial,
            "ffn_multiplier": self.ffn_multiplier,
            "max_atomic_number": self.max_atomic_number,
            "vector_dim": self.vector_dim,
        }
        invalid = [name for name, value in integer_fields.items() if int(value) <= 0]
        if invalid:
            raise ValueError(f"model dimensions must be positive: {', '.join(invalid)}")
        if self.task_adapter_dim < 0:
            raise ValueError("task_adapter_dim cannot be negative")
        if normalized_variant != "comp" and self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.cutoff <= 0:
            raise ValueError("cutoff must be positive")
        if (
            self.layer_scale_init < 0
            or self.vector_layer_scale_init < 0
            or self.equivariant_fusion_init < 0
        ):
            raise ValueError("layer scale initializers cannot be negative")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ModelConfig":
        return cls(**dict(payload))


def build_model(config: ModelConfig, num_tasks: int) -> nn.Module:
    """Construct exactly one preserved benchmark variant."""

    if num_tasks <= 0:
        raise ValueError("num_tasks must be positive")
    common = {
        "num_tasks": int(num_tasks),
        "hidden_dim": config.hidden_dim,
        "max_atomic_number": config.max_atomic_number,
        "composition_residual": config.composition_residual,
    }
    if config.variant == "comp":
        return CGTNetComp(**common)

    structural = {
        **common,
        "num_layers": config.num_layers,
        "num_heads": config.num_heads,
        "num_radial": config.num_radial,
        "cutoff": config.cutoff,
        "ffn_multiplier": config.ffn_multiplier,
        "dropout": config.dropout,
        "layer_scale_init": config.layer_scale_init,
    }
    if config.variant == "r":
        return CGTNetR(**structural)
    equivariant = {
        **structural,
        "vector_dim": config.vector_dim,
        "vector_layer_scale_init": config.vector_layer_scale_init,
        "equivariant_fusion_init": config.equivariant_fusion_init,
    }
    if config.variant == "e":
        return CGTNetE(**equivariant)
    if config.variant == "x":
        return CGTNetX(
            **equivariant,
            radial_conditioning=config.radial_conditioning,
            task_adapter_dim=config.task_adapter_dim,
        )
    raise AssertionError(f"unhandled validated model variant: {config.variant}")


@dataclass(frozen=True)
class ExperimentResult:
    output_dir: Path
    checkpoint_path: Path
    resolved_config_path: Path
    scaler_path: Path
    history_path: Path
    val_metrics_path: Path
    training_result: TrainingResult
    val_metrics: Mapping[str, Mapping[str, float | int]]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def run_training(
    *,
    samples_path: str | Path,
    graphs_path: str | Path,
    output_dir: str | Path,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    task_ids: Sequence[str] | None = None,
) -> ExperimentResult:
    """Train with train-only statistics and validation-only model selection."""

    samples = Path(samples_path).resolve()
    graphs = Path(graphs_path).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Deliberately no test dataset is constructed in this function.
    train_dataset = PreparedCrystalDataset(
        samples,
        graphs,
        split="train",
        task_ids=task_ids,
    )
    val_dataset = PreparedCrystalDataset(
        samples,
        graphs,
        split="val",
        task_ids=train_dataset.task_ids,
    )
    scaler = TaskTargetScaler.fit(train_dataset)

    # fit_model also seeds its loop, but initialization must be deterministic.
    _seed_everything(training_config.seed)
    model = build_model(model_config, num_tasks=len(train_dataset.task_ids))

    resolved_config_path = output / "resolved_config.json"
    scaler_path = output / "scaler.json"
    history_path = output / "history.json"
    val_metrics_path = output / "val_metrics.json"
    checkpoint_path = output / "best-val.pt"
    resolved_config = {
        "schema_version": 1,
        "samples_path": str(samples),
        "graphs_path": str(graphs),
        "output_dir": str(output),
        "task_ids": list(train_dataset.task_ids),
        "num_tasks": len(train_dataset.task_ids),
        "model": asdict(model_config),
        "training": asdict(training_config),
    }
    _write_json(resolved_config_path, resolved_config)
    _write_json(scaler_path, scaler.state_dict())

    training_result = fit_model(
        model,
        train_dataset,
        val_dataset,
        scaler,
        checkpoint_path,
        training_config,
    )
    _write_json(history_path, list(training_result.history))
    val_metrics = evaluate_model(
        model,
        val_dataset,
        scaler,
        device=training_config.device,
        max_graphs=training_config.max_graphs,
        max_edges=training_config.max_edges,
        num_workers=training_config.num_workers,
    )
    _write_json(val_metrics_path, val_metrics)
    return ExperimentResult(
        output_dir=output,
        checkpoint_path=checkpoint_path,
        resolved_config_path=resolved_config_path,
        scaler_path=scaler_path,
        history_path=history_path,
        val_metrics_path=val_metrics_path,
        training_result=training_result,
        val_metrics=val_metrics,
    )


def evaluate_checkpoint(
    *,
    checkpoint_path: str | Path,
    samples_path: str | Path,
    graphs_path: str | Path,
    split: str,
    metrics_path: str | Path,
    device: str = "auto",
    max_graphs: int = 32,
    max_edges: int = 120_000,
    num_workers: int = 0,
) -> dict[str, Mapping[str, float | int]]:
    """Rebuild and evaluate a frozen checkpoint on an explicit val/test split."""

    if split not in {"val", "test"}:
        raise ValueError("evaluation split must be val or test")
    checkpoint = Path(checkpoint_path).resolve()
    run_dir = checkpoint.parent
    resolved = _read_json(run_dir / "resolved_config.json")
    scaler = TaskTargetScaler.from_state_dict(_read_json(run_dir / "scaler.json"))
    configured_task_ids = tuple(str(item) for item in resolved["task_ids"])
    if configured_task_ids != scaler.task_ids:
        raise ValueError("resolved task_ids do not match the saved target scaler")

    dataset = PreparedCrystalDataset(
        Path(samples_path).resolve(),
        Path(graphs_path).resolve(),
        split=split,
        task_ids=scaler.task_ids,
    )
    raw_model_config = resolved.get("model")
    if not isinstance(raw_model_config, Mapping):
        raise ValueError("resolved configuration has no valid model settings")
    raw_training_config = resolved.get("training")
    seed = (
        int(raw_training_config.get("seed", 17))
        if isinstance(raw_training_config, Mapping)
        else 17
    )
    _seed_everything(seed)
    model = build_model(ModelConfig.from_mapping(raw_model_config), len(scaler.task_ids))

    payload = torch.load(checkpoint, map_location="cpu")
    checkpoint_task_ids = tuple(str(item) for item in payload.get("task_ids", ()))
    if checkpoint_task_ids != scaler.task_ids:
        raise ValueError("checkpoint task_ids do not match the saved target scaler")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    metrics = evaluate_model(
        model,
        dataset,
        scaler,
        device=device,
        max_graphs=max_graphs,
        max_edges=max_edges,
        num_workers=num_workers,
    )
    _write_json(Path(metrics_path).resolve(), metrics)
    return metrics

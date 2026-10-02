"""Local extension example: a numeric regressor with its own task and dataset provider.

This demonstrates extension mechanics only; it is not a validated materials model.
Load explicitly via config plugins: [examples.extension_demo] or CLI --plugin.
"""

from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from matdecision.core import (
    Predictor,
    TaskAdapter,
    DatasetProvider,
    DatasetBundle,
    registry,
)
from matdecision.io import read_json, read_rows, digest, file_hash
from matdecision.data.contracts import validate_split

MATDECISION_API_VERSION = 1


class NumericRegression(TaskAdapter):
    loss_name = "mse"

    @property
    def output_dim(self):
        return 1

    def validate(self):
        if not self.spec.get("id"):
            raise ValueError("Task ID required")

    def validate_label(self, label):
        if (
            isinstance(label, bool)
            or not isinstance(label, (int, float))
            or not math.isfinite(label)
        ):
            raise ValueError("A finite numeric target is required")

    def targets(self, rows):
        for row in rows:
            self.validate_label(row["label"])
        return torch.tensor([[r["label"]] for r in rows], dtype=torch.float32)

    def loss(self, outputs, targets, reduction="mean"):
        return nn.functional.mse_loss(outputs, targets, reduction=reduction)

    def postprocess(self, outputs, calibrator):
        return calibrator.transform(outputs)

    def metrics(self, labels, predictions):
        residual = np.asarray(predictions).reshape(-1) - np.asarray(labels).reshape(-1)
        return {
            "mae": float(np.abs(residual).mean()),
            "mse": float((residual**2).mean()),
        }

    def prediction_records(self, ids, outputs, calibrator, labels=None):
        predictions = self.postprocess(outputs, calibrator).reshape(-1)
        rows = [
            dict(id=key, prediction=float(value))
            for key, value in zip(ids, predictions, strict=True)
        ]
        if labels is not None:
            for row, label in zip(rows, labels, strict=True):
                row["label"] = float(np.asarray(label).reshape(-1)[0])
        return rows


class NumericPredictor(Predictor):
    def __init__(self, feature_dim, output_dim):
        super().__init__()
        self.head = nn.Linear(feature_dim, output_dim)

    def input_processors(self, config, task):
        return {
            "features": lambda rows: torch.tensor(
                [r["features"] for r in rows], dtype=torch.float32
            )
        }

    def forward(self, batch):
        return self.head(batch["features"])

    @property
    def test_only(self):
        return True


class NumericDataset(DatasetProvider):
    def load(self, config):
        root = Path(config["data_dir"])
        rows, task, split = (
            read_rows(root / "rows.jsonl"),
            read_json(root / "task.json"),
            read_json(root / "split.json"),
        )
        lookup = {row["id"]: row for row in rows}
        partitions = {
            part: [lookup[key] for key in split[part]]
            for part in ("train", "val", "cal", "test")
        }
        metadata = dict(
            rows_sha256=file_hash(root / "rows.jsonl"),
            split_hash=validate_split(rows, split),
            task_hash=digest(task),
            representation="numeric_features",
            representation_version="1",
        )
        return DatasetBundle(partitions, task, metadata)


registry.TASKS.register("example_regression", NumericRegression)
registry.MODELS.register(
    "example_numeric",
    lambda config, task: NumericPredictor(
        config.get("feature_dim", 2), task.output_dim
    ),
)
registry.DATASETS.register("example_numeric_jsonl", NumericDataset)

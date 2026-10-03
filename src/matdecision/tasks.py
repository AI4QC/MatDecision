"""Task semantics, independent of model family and execution engine."""

from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from matdecision.core.interfaces import TaskAdapter
from matdecision.metrics import probabilities, classification_metrics


class ClassificationTask(TaskAdapter):
    loss_name = "nll"
    default_calibrator = "temperature"
    supports_decision = True

    @property
    def output_dim(self):
        return len(self.spec["classes"])

    def validate(self):
        classes = self.spec.get("classes", [])
        if (
            not 2 <= len(classes) <= 26
            or not all(isinstance(c, str) and c.strip() for c in classes)
            or len(set(classes)) != len(classes)
        ):
            raise ValueError("Require 2..26 distinct, ordered class names")
        if (
            not isinstance(self.spec.get("question"), str)
            or not self.spec["question"].strip()
        ):
            raise ValueError("Empty question")

    def validate_label(self, label):
        if type(label) is not int or not 0 <= label < self.output_dim:
            raise ValueError(f"Invalid label: {label!r}")

    def validate_training(self, rows):
        super().validate_training(rows)
        if {r["label"] for r in rows} != set(range(self.output_dim)):
            raise ValueError("Training partition must contain every class")

    def targets(self, rows):
        for row in rows:
            self.validate_label(row["label"])
        return torch.tensor([r["label"] for r in rows], dtype=torch.long)

    def loss(self, outputs, targets, reduction="mean"):
        if outputs.ndim != 2 or outputs.shape[1] != self.output_dim:
            raise ValueError("Classification output dimension does not match task")
        return F.cross_entropy(outputs, targets, reduction=reduction)

    def postprocess(self, outputs, calibrator):
        return probabilities(calibrator.transform(outputs))

    def metrics(self, labels, predictions):
        return classification_metrics(labels, predictions)

    def prediction_records(self, ids, outputs, calibrator, labels=None):
        raw = probabilities(outputs)
        calibrated = self.postprocess(outputs, calibrator)
        records = []
        for i, (key, z, p, q) in enumerate(
            zip(ids, outputs, raw, calibrated, strict=True)
        ):
            record = dict(
                id=key,
                classes=self.spec["classes"],
                logits=list(z),
                # Same field meanings with or without labels: raw vs calibrated.
                probabilities=p.tolist(),
                calibrated_probabilities=q.tolist(),
                prediction=self.spec["classes"][int(q.argmax())],
            )
            from matdecision.calibrate import IdentityCalibrator

            state = calibrator.state_dict()
            if isinstance(calibrator, IdentityCalibrator):
                record["temperature"] = 1.0
            if "temperature" in state:
                record["temperature"] = state["temperature"]
            if labels is not None:
                record.update(
                    label=labels[i],
                    predicted_class=int(q.argmax()),
                    entropy=float(-np.sum(q * np.log(np.clip(q, 1e-15, 1)))),
                    one_minus_max_probability=float(1 - q.max()),
                )
            records.append(record)
        return records

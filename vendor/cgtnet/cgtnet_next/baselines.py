"""Leakage-resistant baselines for the CGTNet small-data benchmark.

``DummyMedian`` is deliberately fitted from explicit target/task arrays, so a
caller can pass only its training partition.  ``CGTNetComp`` is a learnable
composition baseline: its forward path reads element identities, graph
membership, and the requested property only.  It has no access to coordinates,
cells, neighbor lists, or structure-derived scalar features.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from .heads import TaskReadout


class DummyMedian:
    """Per-task median predictor fitted on caller-provided training targets.

    The class intentionally has no dataset-aware ``fit`` method: split
    selection remains an explicit responsibility of the benchmark runner.
    Statistics can be serialized with :meth:`to_dict` and restored with
    :meth:`from_dict` without pickling executable code.
    """

    def __init__(self, num_tasks: int | None = None) -> None:
        if num_tasks is not None and int(num_tasks) <= 0:
            raise ValueError("num_tasks must be positive")
        self.num_tasks = None if num_tasks is None else int(num_tasks)
        self.medians: dict[int, float] = {}
        self.counts: dict[int, int] = {}

    @staticmethod
    def _median(values: torch.Tensor) -> float:
        ordered = values.sort().values
        middle = ordered.numel() // 2
        if ordered.numel() % 2:
            return float(ordered[middle])
        return float((ordered[middle - 1] + ordered[middle]) / 2)

    def fit(
        self,
        targets: Sequence[float] | torch.Tensor,
        task_ids: Sequence[int] | torch.Tensor,
    ) -> "DummyMedian":
        target_tensor = torch.as_tensor(targets, dtype=torch.float64).detach().cpu()
        task_tensor = torch.as_tensor(task_ids, dtype=torch.long).detach().cpu()
        if target_tensor.ndim != 1 or task_tensor.ndim != 1:
            raise ValueError("targets and task_ids must be one-dimensional")
        if target_tensor.numel() != task_tensor.numel():
            raise ValueError("targets and task_ids must have the same length")
        if target_tensor.numel() == 0:
            raise ValueError("at least one training target is required")
        if not torch.isfinite(target_tensor).all():
            raise ValueError("training targets must be finite")
        if (task_tensor < 0).any():
            raise ValueError("task_ids must be non-negative")

        inferred_tasks = int(task_tensor.max()) + 1
        if self.num_tasks is None:
            self.num_tasks = inferred_tasks
        if inferred_tasks > self.num_tasks:
            raise ValueError(
                f"task id {inferred_tasks - 1} is outside num_tasks={self.num_tasks}"
            )

        medians: dict[int, float] = {}
        counts: dict[int, int] = {}
        for task_id in range(self.num_tasks):
            task_targets = target_tensor[task_tensor == task_id]
            if task_targets.numel() == 0:
                raise ValueError(f"no training targets for task {task_id}")
            medians[task_id] = self._median(task_targets)
            counts[task_id] = int(task_targets.numel())
        self.medians = medians
        self.counts = counts
        return self

    def predict(self, task_ids: Sequence[int] | torch.Tensor) -> torch.Tensor:
        if self.num_tasks is None or len(self.medians) != self.num_tasks:
            raise RuntimeError("DummyMedian must be fitted before prediction")
        input_is_tensor = isinstance(task_ids, torch.Tensor)
        device = task_ids.device if input_is_tensor else None
        task_tensor = torch.as_tensor(task_ids, dtype=torch.long, device=device)
        if task_tensor.ndim != 1:
            raise ValueError("task_ids must be one-dimensional")
        if task_tensor.numel() and (
            (task_tensor < 0).any() or (task_tensor >= self.num_tasks).any()
        ):
            raise ValueError("prediction contains an unknown task id")
        lookup = torch.tensor(
            [self.medians[index] for index in range(self.num_tasks)],
            dtype=torch.get_default_dtype(),
            device=device,
        )
        return lookup[task_tensor]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable fitted statistics."""

        if self.num_tasks is None or len(self.medians) != self.num_tasks:
            raise RuntimeError("DummyMedian must be fitted before serialization")
        return {
            "type": "per_task_median",
            "num_tasks": self.num_tasks,
            "medians": {str(key): value for key, value in self.medians.items()},
            "counts": {str(key): value for key, value in self.counts.items()},
        }

    @classmethod
    def from_dict(cls, statistics: Mapping[str, Any]) -> "DummyMedian":
        """Restore statistics produced by :meth:`to_dict`."""

        if statistics.get("type") != "per_task_median":
            raise ValueError("statistics are not a per-task median baseline")
        baseline = cls(num_tasks=int(statistics["num_tasks"]))
        try:
            baseline.medians = {
                int(key): float(value)
                for key, value in statistics["medians"].items()
            }
            baseline.counts = {
                int(key): int(value)
                for key, value in statistics["counts"].items()
            }
        except (AttributeError, TypeError, ValueError, KeyError) as error:
            raise ValueError("invalid median baseline statistics") from error
        expected = set(range(baseline.num_tasks))
        if set(baseline.medians) != expected or set(baseline.counts) != expected:
            raise ValueError("statistics must contain every configured task")
        if any(count <= 0 for count in baseline.counts.values()):
            raise ValueError("statistics counts must be positive")
        if not all(torch.isfinite(torch.tensor(value)) for value in baseline.medians.values()):
            raise ValueError("statistics medians must be finite")
        return baseline


class CGTNetComp(nn.Module):
    """Intensive element-composition baseline with property-specific heads.

    Only ``atomic_numbers``, PyG's node-to-graph ``batch`` vector, and the
    graph-level ``task_id`` are read in :meth:`forward`.  Mean pooling makes the
    result invariant to atom ordering and proportional formula/supercell
    expansion.
    """

    def __init__(
        self,
        num_tasks: int,
        *,
        hidden_dim: int = 128,
        max_atomic_number: int = 118,
        composition_residual: bool = True,
    ) -> None:
        super().__init__()
        if num_tasks <= 0:
            raise ValueError("num_tasks must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if max_atomic_number <= 0:
            raise ValueError("max_atomic_number must be positive")
        self.element_embedding = nn.Embedding(
            max_atomic_number + 1,
            hidden_dim,
            padding_idx=0,
        )
        self.element_encoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.readout = TaskReadout(
            hidden_dim,
            num_tasks,
            max_atomic_number=max_atomic_number,
            composition_residual=composition_residual,
        )

    def forward(self, data: Any) -> torch.Tensor:
        atomic_numbers = data.atomic_numbers
        batch = data.batch
        task_id = data.task_id
        node_features = self.element_encoder(
            self.element_embedding(atomic_numbers)
        )
        return self.readout(node_features, atomic_numbers, batch, task_id)

"""PyG datasets and train-only target scaling for prepared CGTNet caches."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Sampler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


VALID_SPLITS = frozenset({"train", "val", "test"})
_GRAPH_ARRAYS = frozenset(
    {
        "material_pk",
        "lattice",
        "atom_ptr",
        "frac_coords",
        "atomic_numbers",
        "edge_ptr",
        "edge_index",
        "cell_offsets",
        "disordered",
    }
)


class _PreparedGraphStore:
    """In-memory view of a compressed, pickle-free graph cache.

    ``np.load`` lazily inflates individual members of an ``npz`` archive.  We
    materialize each array once here so random minibatch access does not
    repeatedly decompress the multi-million-edge arrays.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as archive:
            missing = sorted(_GRAPH_ARRAYS - set(archive.files))
            if missing:
                raise ValueError(f"graph cache is missing arrays: {', '.join(missing)}")
            self.arrays = {name: archive[name] for name in _GRAPH_ARRAYS}

        material_pks = self.arrays["material_pk"].astype(np.int64, copy=False)
        if material_pks.ndim != 1 or len(set(material_pks.tolist())) != len(material_pks):
            raise ValueError("graph cache material_pk values must be unique")
        if self.arrays["lattice"].shape != (len(material_pks), 3, 3):
            raise ValueError("graph cache lattice array has an invalid shape")
        atom_ptr = self.arrays["atom_ptr"]
        edge_ptr = self.arrays["edge_ptr"]
        if atom_ptr.shape != (len(material_pks) + 1,) or edge_ptr.shape != (
            len(material_pks) + 1,
        ):
            raise ValueError("graph cache pointer arrays have an invalid shape")
        if np.any(np.diff(atom_ptr) < 0) or np.any(np.diff(edge_ptr) < 0):
            raise ValueError("graph cache pointer arrays must be monotonic")
        if int(atom_ptr[-1]) != len(self.arrays["atomic_numbers"]):
            raise ValueError("graph cache atom pointer is inconsistent")
        if int(edge_ptr[-1]) != self.arrays["edge_index"].shape[1]:
            raise ValueError("graph cache edge pointer is inconsistent")
        self.index_by_pk = {int(pk): index for index, pk in enumerate(material_pks)}

    def edge_count(self, material_pk: int) -> int:
        index = self.index_by_pk[int(material_pk)]
        start, end = self.arrays["edge_ptr"][index : index + 2]
        return int(end - start)

    def data(self, material_pk: int, task_id: int, target: float) -> Data:
        index = self.index_by_pk[int(material_pk)]
        atom_start, atom_end = self.arrays["atom_ptr"][index : index + 2]
        edge_start, edge_end = self.arrays["edge_ptr"][index : index + 2]
        n_atoms = int(atom_end - atom_start)
        return Data(
            atomic_numbers=torch.from_numpy(
                self.arrays["atomic_numbers"][atom_start:atom_end]
                .astype(np.int64, copy=True)
            ),
            frac_coords=torch.from_numpy(
                self.arrays["frac_coords"][atom_start:atom_end]
                .astype(np.float32, copy=True)
            ),
            cell=torch.from_numpy(
                self.arrays["lattice"][index].astype(np.float32, copy=True)
            ).unsqueeze(0),
            edge_index=torch.from_numpy(
                self.arrays["edge_index"][:, edge_start:edge_end]
                .astype(np.int64, copy=True)
            ),
            cell_offsets=torch.from_numpy(
                self.arrays["cell_offsets"][edge_start:edge_end]
                .astype(np.int64, copy=True)
            ),
            task_id=torch.tensor([task_id], dtype=torch.long),
            y=torch.tensor([target], dtype=torch.float32),
            material_pk=torch.tensor([material_pk], dtype=torch.long),
            disordered=torch.tensor(
                [bool(self.arrays["disordered"][index])], dtype=torch.bool
            ),
            num_nodes=n_atoms,
        )


class PreparedCrystalDataset(torch.utils.data.Dataset[Data]):
    """A split- and task-filtered view of ``samples.parquet`` and ``graphs.npz``.

    Targets remain in physical units.  Normalization is deliberately performed
    by a :class:`TaskTargetScaler` fitted from the training view only.
    """

    def __init__(
        self,
        samples_path: str | Path,
        graphs_path: str | Path,
        *,
        split: str,
        task_ids: Sequence[str] | None = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}")
        self.samples_path = Path(samples_path)
        self.graphs_path = Path(graphs_path)
        self.split = split

        table = pq.read_table(
            self.samples_path,
            columns=["material_pk", "target", "task_id", "task_index", "split"],
        )
        rows = table.to_pylist()
        available_order: dict[str, int] = {}
        for row in rows:
            name = str(row["task_id"])
            source_index = int(row["task_index"])
            available_order[name] = min(source_index, available_order.get(name, source_index))
        available = tuple(
            sorted(available_order, key=lambda name: (available_order[name], name))
        )
        if task_ids is None:
            selected = available
        else:
            selected = tuple(str(task_id) for task_id in task_ids)
            if len(set(selected)) != len(selected):
                raise ValueError("task_ids must not contain duplicates")
            unknown = sorted(set(selected) - set(available))
            if unknown:
                raise ValueError(f"unknown task ids: {', '.join(unknown)}")
        if not selected:
            raise ValueError("at least one task must be selected")

        task_index_by_name = {name: index for index, name in enumerate(selected)}
        filtered = [
            row
            for row in rows
            if str(row["split"]) == split and str(row["task_id"]) in task_index_by_name
        ]
        if not filtered:
            raise ValueError(f"no rows remain for split={split!r} and selected tasks")

        self.task_ids = selected
        self.material_pks = torch.tensor(
            [int(row["material_pk"]) for row in filtered], dtype=torch.long
        )
        self.targets = torch.tensor(
            [float(row["target"]) for row in filtered], dtype=torch.float32
        )
        self.task_indices = torch.tensor(
            [task_index_by_name[str(row["task_id"])] for row in filtered],
            dtype=torch.long,
        )
        self.task_names = tuple(str(row["task_id"]) for row in filtered)
        self._graphs = _PreparedGraphStore(self.graphs_path)
        missing_graphs = sorted(
            {int(pk) for pk in self.material_pks.tolist()} - set(self._graphs.index_by_pk)
        )
        if missing_graphs:
            preview = ", ".join(str(pk) for pk in missing_graphs[:5])
            raise ValueError(f"samples reference missing graph material_pk values: {preview}")

    def __len__(self) -> int:
        return int(self.targets.numel())

    def __getitem__(self, index: int) -> Data:
        index = int(index)
        return self._graphs.data(
            int(self.material_pks[index]),
            int(self.task_indices[index]),
            float(self.targets[index]),
        )

    def edge_count(self, index: int) -> int:
        return self._graphs.edge_count(int(self.material_pks[int(index)]))


@dataclass(frozen=True)
class TaskStatistics:
    count: int
    mean: float
    std: float
    mad: float


@dataclass(frozen=True)
class TaskTargetScaler:
    """Per-task normalization statistics estimated exclusively on training rows."""

    task_ids: tuple[str, ...]
    stats: tuple[TaskStatistics, ...]
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        if not self.task_ids or len(self.task_ids) != len(self.stats):
            raise ValueError("task_ids and stats must be non-empty and have equal length")
        if any(stat.count <= 0 for stat in self.stats):
            raise ValueError("every task must have at least one training target")
        if any(stat.std < 0 or stat.mad < 0 for stat in self.stats):
            raise ValueError("target standard deviations and MAD values cannot be negative")

    @classmethod
    def fit(cls, dataset: PreparedCrystalDataset) -> "TaskTargetScaler":
        if getattr(dataset, "split", None) != "train":
            raise ValueError("target statistics may only be fit from the training split")
        stats: list[TaskStatistics] = []
        for task_index in range(len(dataset.task_ids)):
            values = dataset.targets[dataset.task_indices == task_index].double()
            if values.numel() == 0:
                raise ValueError(f"training split has no rows for task {dataset.task_ids[task_index]!r}")
            mean = values.mean()
            stats.append(
                TaskStatistics(
                    count=int(values.numel()),
                    mean=float(mean),
                    std=float(values.std(unbiased=False)),
                    mad=float((values - mean).abs().mean()),
                )
            )
        return cls(task_ids=tuple(dataset.task_ids), stats=tuple(stats))

    def _values(
        self, task_index: torch.Tensor, *, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices = task_index.long()
        if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= len(self.stats)):
            raise ValueError("task index is outside the fitted scaler")
        means = torch.tensor(
            [stat.mean for stat in self.stats], dtype=dtype, device=device
        )[indices]
        scales = torch.tensor(
            [stat.std if stat.std > self.epsilon else 1.0 for stat in self.stats],
            dtype=dtype,
            device=device,
        )[indices]
        return means, scales

    def normalize(self, target: torch.Tensor, task_index: torch.Tensor) -> torch.Tensor:
        if target.shape != task_index.shape:
            raise ValueError("target and task_index must have the same shape")
        means, scales = self._values(
            task_index, dtype=target.dtype, device=target.device
        )
        return (target - means) / scales

    def denormalize(
        self, normalized_target: torch.Tensor, task_index: torch.Tensor
    ) -> torch.Tensor:
        if normalized_target.shape != task_index.shape:
            raise ValueError("normalized_target and task_index must have the same shape")
        means, scales = self._values(
            task_index,
            dtype=normalized_target.dtype,
            device=normalized_target.device,
        )
        return normalized_target * scales + means

    def state_dict(self) -> dict[str, object]:
        return {
            "task_ids": list(self.task_ids),
            "stats": [asdict(stat) for stat in self.stats],
            "epsilon": self.epsilon,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, object]) -> "TaskTargetScaler":
        raw_stats = state["stats"]
        if not isinstance(raw_stats, Sequence):
            raise ValueError("target scaler state has invalid stats")
        return cls(
            task_ids=tuple(str(item) for item in state["task_ids"]),  # type: ignore[index]
            stats=tuple(TaskStatistics(**dict(item)) for item in raw_stats),  # type: ignore[arg-type]
            epsilon=float(state.get("epsilon", 1e-12)),
        )


class EdgeBudgetBatchSampler(Sampler[list[int]]):
    """Pack graphs without exceeding graph count or total edge budgets."""

    def __init__(
        self,
        dataset,
        *,
        max_graphs: int,
        max_edges: int,
        shuffle: bool,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if max_graphs <= 0 or max_edges <= 0:
            raise ValueError("max_graphs and max_edges must be positive")
        self.dataset = dataset
        self.max_graphs = int(max_graphs)
        self.max_edges = int(max_edges)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _indices(self) -> list[int]:
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            generator = np.random.default_rng(self.seed + self.epoch)
            generator.shuffle(indices)
        return indices

    def _batches(self, indices: Sequence[int]) -> Iterator[list[int]]:
        batch: list[int] = []
        edge_count = 0
        for index in indices:
            item_edges = int(self.dataset.edge_count(index))
            would_overflow = batch and (
                len(batch) >= self.max_graphs
                or edge_count + item_edges > self.max_edges
            )
            if would_overflow:
                yield batch
                batch = []
                edge_count = 0
            batch.append(index)
            edge_count += item_edges
            if len(batch) == self.max_graphs:
                yield batch
                batch = []
                edge_count = 0
        if batch and not self.drop_last:
            yield batch

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches(self._indices())

    def __len__(self) -> int:
        return sum(1 for _ in self._batches(self._indices()))


def make_graph_loader(
    dataset,
    *,
    max_graphs: int,
    max_edges: int,
    shuffle: bool,
    seed: int = 0,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    sampler = EdgeBudgetBatchSampler(
        dataset,
        max_graphs=max_graphs,
        max_edges=max_edges,
        shuffle=shuffle,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

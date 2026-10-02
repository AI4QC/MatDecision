"""Public extension contracts; concrete model names do not belong in the engine."""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable
import torch
from torch import nn

Config = Mapping[str, Any]
Row = Mapping[str, Any]
Batch = dict[str, Any]


@runtime_checkable
class InputProcessor(Protocol):
    def __call__(self, rows: Sequence[Row]) -> Any: ...


@runtime_checkable
class Representation(Protocol):
    version: str

    def __call__(self, row: Row) -> str: ...


@runtime_checkable
class GraphBuilder(Protocol):
    version: str

    def __call__(self, rows: Sequence[Row]) -> Any: ...


class SerializableComponent(nn.Module):
    """Full state by default; external frozen backbones explicitly override this."""

    def portable_keys(self) -> set[str]:
        return set(self.state_dict())

    def identity(self, config: Config) -> dict:
        return {
            key: value
            for key, value in config.items()
            if key not in {"checkpoint", "frozen", "allow_random_for_tests"}
        }


class DecisionEncoder(SerializableComponent, ABC):
    hidden_size: int
    test_only: bool = False

    @abstractmethod
    def tokenize(
        self, states: Sequence[str], task: Config, max_tokens: int
    ) -> Batch: ...

    @abstractmethod
    def hidden(
        self, tokens: Batch, graph_tokens: torch.Tensor | None = None
    ) -> torch.Tensor: ...

    @abstractmethod
    def score(self, hidden: torch.Tensor) -> torch.Tensor: ...

    def forward(self, tokens, graph_tokens=None):
        return self.score(self.hidden(tokens, graph_tokens))


class GraphEncoder(SerializableComponent, ABC):
    hidden_size: int

    @abstractmethod
    def forward(self, graph: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Return invariant node features [N,D] and pooled features [B,D]."""


@dataclass(frozen=True)
class ComponentBinding:
    attribute: str
    config_key: str
    module: SerializableComponent
    checkpoint: str | None = None
    required: bool = False
    match_representation: bool = False
    source_modes: tuple[str, ...] = ()


class Predictor(nn.Module, ABC):
    """Raw output is [batch, task.output_dim]; its semantics belong to TaskAdapter."""

    @abstractmethod
    def forward(self, batch: Batch) -> torch.Tensor: ...

    @abstractmethod
    def input_processors(
        self, config: Config, task: "TaskAdapter"
    ) -> Mapping[str, InputProcessor]: ...

    def component_bindings(self, config: Config) -> Sequence[ComponentBinding]:
        return ()

    def parameter_groups(self, settings: Config) -> list[dict]:
        params = [p for p in self.parameters() if p.requires_grad]
        rate = settings.get("lr", 2e-5)
        return [dict(params=params, lr=rate, base_lr=rate)] if params else []

    def extra_registrations(self, config: Config) -> Mapping[str, str]:
        """Registry namespace -> implementation name for input/fusion dependencies."""
        return {}

    @property
    def test_only(self) -> bool:
        return any(
            getattr(module, "test_only", False)
            for name, module in self.named_modules()
            if name
        )

    def portable_keys(self) -> set[str]:
        keys = set(self.state_dict())
        for name, module in self.named_modules():
            if isinstance(module, SerializableComponent):
                omitted = set(module.state_dict()) - module.portable_keys()
                prefix = name + "." if name else ""
                keys.difference_update(prefix + key for key in omitted)
        return keys


class FusionStrategy(ABC):
    context_tokens: int = 0
    needs_graph: bool = False

    @abstractmethod
    def initialize(self, owner: Predictor, **dimensions) -> None: ...

    @abstractmethod
    def forward(self, owner: Predictor, batch: Batch) -> torch.Tensor: ...


class Calibrator(ABC):
    @abstractmethod
    def fit(self, outputs, targets) -> None: ...
    @abstractmethod
    def transform(self, outputs): ...
    @abstractmethod
    def state_dict(self) -> dict: ...
    @abstractmethod
    def load_state_dict(self, state: Config) -> None: ...


class TaskAdapter(ABC):
    loss_name = "loss"
    default_calibrator = "identity"
    supports_decision = False

    def __init__(self, spec: Config):
        self.spec = dict(spec)
        self.validate()

    @property
    @abstractmethod
    def output_dim(self) -> int: ...
    @abstractmethod
    def validate(self) -> None: ...
    @abstractmethod
    def validate_label(self, label) -> None: ...
    @abstractmethod
    def targets(self, rows: Sequence[Row]) -> torch.Tensor: ...
    @abstractmethod
    def loss(
        self, outputs: torch.Tensor, targets: torch.Tensor, reduction="mean"
    ) -> torch.Tensor: ...
    @abstractmethod
    def postprocess(self, outputs, calibrator: Calibrator): ...
    @abstractmethod
    def metrics(self, labels, predictions) -> dict: ...
    @abstractmethod
    def prediction_records(
        self, ids, outputs, calibrator: Calibrator, labels=None
    ) -> list[dict]: ...

    def validate_training(self, rows: Sequence[Row]) -> None:
        for row in rows:
            self.validate_label(row["label"])


@dataclass
class DatasetBundle:
    partitions: dict[str, list[dict]]
    task: dict
    metadata: dict


class DatasetProvider(ABC):
    @abstractmethod
    def load(self, config: Config) -> DatasetBundle: ...


class CheckpointStore(ABC):
    @abstractmethod
    def read(self, path) -> dict: ...
    @abstractmethod
    def write(self, path, payload: dict) -> None: ...


@dataclass
class ImportResult:
    rows: list[dict]
    excluded: list[dict]


class SourceImporter(ABC):
    supports_official_splits = False

    @abstractmethod
    def load(self, raw: Any, task: Config) -> ImportResult: ...

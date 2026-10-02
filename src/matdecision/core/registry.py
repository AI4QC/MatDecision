"""Explicit, versioned extension registries. Registration never loads remote code."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Registration(Generic[T]):
    factory: Callable[..., T]
    version: int


class Registry(Generic[T]):
    def __init__(self, kind: str):
        self.kind = kind
        self._entries: dict[str, Registration[T]] = {}

    def register(self, name: str, factory=None, *, version: int = 1):
        def install(value):
            if (
                not isinstance(name, str)
                or not name
                or type(version) is not int
                or version < 1
            ):
                raise ValueError(f"Invalid {self.kind} registration")
            if name in self._entries:
                raise ValueError(f"Duplicate {self.kind}: {name}")
            if not callable(value):
                raise TypeError(f"{self.kind} factory must be callable")
            self._entries[name] = Registration(value, version)
            return value

        return install(factory) if factory is not None else install

    def resolve(self, name: str):
        try:
            return self._entries[name].factory
        except KeyError:
            raise ValueError(
                f"Unknown {self.kind} {name!r}; available: {', '.join(self.names())}"
            ) from None

    def create(self, name: str, *args, **kwargs) -> T:
        return self.resolve(name)(*args, **kwargs)

    def version(self, name: str) -> int:
        self.resolve(name)
        return self._entries[name].version

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))


MODELS = Registry("model")
DECISION_ENCODERS = Registry("decision encoder")
GRAPH_ENCODERS = Registry("graph encoder")
GRAPH_BUILDERS = Registry("graph builder")
REPRESENTATIONS = Registry("representation")
FUSIONS = Registry("fusion strategy")
TASKS = Registry("task")
DATASETS = Registry("dataset provider")
CALIBRATORS = Registry("calibrator")
OPTIMIZERS = Registry("optimizer")
SCHEDULES = Registry("learning-rate schedule")
CHECKPOINT_STORES = Registry("checkpoint store")
SOURCES = Registry("source importer")
GROUPERS = Registry("structure grouper")
SPLITTERS = Registry("splitter")

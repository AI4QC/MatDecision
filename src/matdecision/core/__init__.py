"""Stable extension API; concrete built-ins are registered lazily."""

from .config import API_VERSION
from .interfaces import (
    Calibrator,
    CheckpointStore,
    ComponentBinding,
    DatasetBundle,
    DatasetProvider,
    DecisionEncoder,
    FusionStrategy,
    GraphBuilder,
    GraphEncoder,
    ImportResult,
    InputProcessor,
    Predictor,
    Representation,
    SerializableComponent,
    SourceImporter,
    TaskAdapter,
)
from . import registry

__all__ = [
    "API_VERSION",
    "Calibrator",
    "CheckpointStore",
    "ComponentBinding",
    "DatasetBundle",
    "DatasetProvider",
    "DecisionEncoder",
    "FusionStrategy",
    "GraphBuilder",
    "GraphEncoder",
    "ImportResult",
    "InputProcessor",
    "Predictor",
    "Representation",
    "SerializableComponent",
    "SourceImporter",
    "TaskAdapter",
    "registry",
]

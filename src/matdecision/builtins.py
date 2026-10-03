"""The only wiring point for built-ins; third-party plugins register independently."""

from functools import lru_cache
from matdecision.core import registry as r


@lru_cache(maxsize=1)
def register_builtins():
    from matdecision.tasks import ClassificationTask
    from matdecision.calibrate import IdentityCalibrator, TemperatureCalibrator
    from matdecision.data.representations import MaterialRepresentation
    from matdecision.data.providers import JsonlDatasetProvider
    from matdecision.models.decision_backbone import _load_tiny, _load_this_that
    from matdecision.models.factories import pure_model, graph_model, fusion_model
    from matdecision.models.fusion import (
        PureStrategy,
        ConcatenationStrategy,
        GraphTokenStrategy,
    )
    from matdecision.checkpoints import TorchCheckpointStore
    from matdecision.optimization import WarmupConstant
    import torch

    r.TASKS.register("classification", ClassificationTask)
    r.DECISION_ENCODERS.register("tiny_test", _load_tiny)
    r.DECISION_ENCODERS.register("this_that", _load_this_that)
    r.GRAPH_ENCODERS.register("cgtnet_r", _cgtnet)
    r.GRAPH_BUILDERS.register("periodic", _periodic)
    for name in ("composition", "compact", "coordinates"):
        r.REPRESENTATIONS.register(
            name, lambda options, mode=name: MaterialRepresentation(mode)
        )
    r.FUSIONS.register("pure", PureStrategy)
    r.FUSIONS.register("f1", ConcatenationStrategy)
    r.FUSIONS.register("f2", GraphTokenStrategy)
    r.MODELS.register("pure", pure_model)
    r.MODELS.register("gnn", graph_model)
    r.MODELS.register("f1", fusion_model)
    r.MODELS.register("f2", fusion_model)
    r.DATASETS.register("jsonl", JsonlDatasetProvider)
    r.CALIBRATORS.register("identity", lambda config: IdentityCalibrator())
    r.CALIBRATORS.register("temperature", lambda config: TemperatureCalibrator())
    r.OPTIMIZERS.register(
        "adamw",
        lambda groups, settings: torch.optim.AdamW(
            groups, weight_decay=settings.get("weight_decay", 0.01)
        ),
    )
    r.SCHEDULES.register("warmup_constant", WarmupConstant)
    r.CHECKPOINT_STORES.register("torch", TorchCheckpointStore)
    # Source/split implementations are lazy to keep prediction independent of import tooling.
    r.SOURCES.register("matbench", _matbench)
    r.SOURCES.register("jarvis", _jarvis)
    r.GROUPERS.register("composition", _composition_groups)
    r.GROUPERS.register("structure-match", _structure_groups)
    r.SPLITTERS.register("group_holdout", _group_split)
    r.SPLITTERS.register("official_inner", _official_split)


def _cgtnet(config):
    from matdecision.models.gnn import CGTNetAdapter

    return CGTNetAdapter(config)


def _periodic(config):
    from matdecision.data.graphs import PeriodicGraphBuilder

    return PeriodicGraphBuilder(config)


def _matbench():
    from matdecision.data.sources import MatbenchImporter

    return MatbenchImporter()


def _jarvis():
    from matdecision.data.sources import JarvisSnapshotImporter

    return JarvisSnapshotImporter()


def _composition_groups(rows):
    from matdecision.data.sources import composition_groups

    return composition_groups(rows)


def _structure_groups(rows):
    from matdecision.data.sources import structure_groups

    return structure_groups(rows)


def _group_split(rows, seed=17, **kwargs):
    from matdecision.data.contracts import group_split

    return group_split(rows, seed, **kwargs)


def _official_split(rows, specification, seed):
    from matdecision.prepare import official_split

    return official_split(rows, specification, seed)

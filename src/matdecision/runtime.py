"""Public orchestration facade. Built-ins and plugins share the same interfaces."""

from __future__ import annotations
import random
from pathlib import Path
from collections.abc import Mapping
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from matdecision.core.config import normalize_config, task_adapter
from matdecision.numerics import configure_numerics
from matdecision.core.registry import MODELS, DATASETS
from matdecision.core.interfaces import Predictor, DatasetProvider, DatasetBundle
from matdecision.checkpoints import (
    compatible,
    portable_state,
    save_checkpoint,
    load_checkpoint,
    initialize_components,
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path):
    return normalize_config(yaml.safe_load(Path(path).read_text()), import_plugins=True)


def load_dataset(config):
    config = normalize_config(config)
    provider = DATASETS.create(config["dataset"]["provider"])
    if not isinstance(provider, DatasetProvider):
        raise TypeError("Dataset factory must return DatasetProvider")
    bundle = provider.load(config)
    if not isinstance(bundle, DatasetBundle):
        raise TypeError("DatasetProvider.load must return DatasetBundle")
    from matdecision.data.contracts import PARTITIONS, validate_split
    from matdecision.io import digest

    rows = [row for part in PARTITIONS for row in bundle.partitions[part]]
    split = {
        part: [row["id"] for row in bundle.partitions[part]] for part in PARTITIONS
    }
    actual = validate_split(rows, split)
    if bundle.metadata.get("split_hash") != actual or bundle.metadata.get(
        "task_hash"
    ) != digest(bundle.task):
        raise ValueError("Dataset provider metadata does not match its partitions/task")
    if not bundle.metadata.get("rows_sha256"):
        raise ValueError("Dataset provider must supply a source content hash")
    adapter = task_adapter(bundle.task)
    for row in rows:
        adapter.validate_label(row["label"])
    adapter.validate_training(bundle.partitions["train"])
    return bundle.partitions, bundle.task, bundle.metadata


def build_model(config, task, metadata=None, initialize_sources=True):
    config = normalize_config(config)
    configure_numerics(config)
    adapter = task_adapter(task)
    model = MODELS.create(config["mode"], config, adapter)
    if not isinstance(model, Predictor):
        raise TypeError("Model factory must return Predictor")
    if initialize_sources:
        initialize_components(model, config, metadata)
    # Component names in the config are generic; legacy freeze_decision remains supported.
    frozen = set(config.get("freeze_components", []))
    if config.get("freeze_decision", False):
        frozen.add("decision")
    bindings = {b.attribute: b for b in model.component_bindings(config)}
    if frozen - bindings.keys():
        raise ValueError(
            f"Unknown components requested for freezing: {sorted(frozen - bindings.keys())}"
        )
    for name in frozen:
        bindings[name].module.requires_grad_(False)
    return model


class Collator:
    def __init__(self, model, config, task):
        self.task = task_adapter(task)
        self.processors = dict(model.input_processors(config, self.task))
        if {"ids", "labels"} & self.processors.keys():
            raise ValueError("Input processors cannot overwrite reserved IDs/labels")
        if not all(callable(processor) for processor in self.processors.values()):
            raise TypeError("Each input processor must be callable")

    def __call__(self, rows):
        if not rows:
            raise ValueError("Empty batch")
        batch = {"ids": [r["id"] for r in rows]}
        labelled = ["label" in row for row in rows]
        if any(labelled) and not all(labelled):
            raise ValueError("A batch cannot mix labelled and unlabelled materials")
        if all(labelled):
            batch["labels"] = self.task.targets(rows)
        for name, processor in self.processors.items():
            batch[name] = processor(rows)
        return batch


def loader(rows, model, config, task, shuffle=False):
    return DataLoader(
        rows,
        batch_size=config.get("train", {}).get("batch_size", 2),
        shuffle=shuffle,
        num_workers=0,
        collate_fn=Collator(model, config, task),
    )


def to_device(value, device):
    if isinstance(value, Mapping):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(to_device(item, device) for item in value)
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    return value.to(device) if hasattr(value, "to") else value


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


@torch.no_grad()
def infer(model, data_loader, device):
    model.eval()
    ids, labels, outputs = [], [], []
    for batch in data_loader:
        batch = to_device(batch, device)
        output = model(batch)
        if (
            not isinstance(output, torch.Tensor)
            or output.ndim != 2
            or output.shape[0] != len(batch["ids"])
        ):
            raise ValueError("Predictor must return Tensor[batch, output_dim]")
        if not torch.isfinite(output).all():
            raise ValueError("Non-finite model output")
        outputs.extend(output.cpu().float().tolist())
        ids.extend(batch["ids"])
        if "labels" in batch:
            labels.extend(batch["labels"].cpu().tolist())
    if not outputs:
        raise ValueError("Empty inference input")
    return ids, labels, outputs


__all__ = [
    "seed_everything",
    "load_config",
    "load_dataset",
    "build_model",
    "portable_state",
    "save_checkpoint",
    "load_checkpoint",
    "compatible",
    "Collator",
    "loader",
    "to_device",
    "sync",
    "infer",
]

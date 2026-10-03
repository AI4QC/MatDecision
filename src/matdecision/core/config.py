"""Versioned config normalization, explicit local plugins, registry identity checks."""

from __future__ import annotations
import copy
import importlib
import re
from collections.abc import Mapping
from . import registry as r

API_VERSION = 1
CONFIG_VERSION = 2
DEFAULT_TARGET_KIND = "classification"


def load_plugins(modules=()):
    """Only call for modules explicitly provided by the caller, never from a checkpoint."""
    if isinstance(modules, str):
        raise ValueError("plugins must be a list of module names")
    for name in modules:
        if not isinstance(name, str) or not re.fullmatch(
            r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", name
        ):
            raise ValueError(f"Invalid plugin module: {name!r}")
        module = importlib.import_module(name)
        if getattr(module, "MATDECISION_API_VERSION", None) != API_VERSION:
            raise ValueError(
                f"Plugin {name} does not declare compatible API version {API_VERSION}"
            )


def ensure_builtins():
    from matdecision.builtins import register_builtins

    register_builtins()


def normalize_config(config, *, import_plugins=False):
    ensure_builtins()
    if not isinstance(config, Mapping):
        raise TypeError("Configuration must be a mapping")
    c = copy.deepcopy(dict(config))
    version = c.get("schema_version", 1)
    if type(version) is not int or version not in (1, CONFIG_VERSION):
        raise ValueError(f"Unsupported config schema version: {version}")
    if import_plugins:
        load_plugins(c.get("plugins", []))
    c["schema_version"] = CONFIG_VERSION
    c.setdefault("numerics", {}).setdefault("deterministic", True)
    r.MODELS.resolve(c["mode"])
    c.setdefault("dataset", {}).setdefault("provider", "jsonl")
    c.setdefault("checkpoint", {}).setdefault("store", "torch")
    c.setdefault("train", {}).setdefault("optimizer", "adamw")
    c["train"].setdefault("schedule", "warmup_constant")
    return c


def task_adapter(spec):
    ensure_builtins()
    adapter = r.TASKS.create(spec.get("target_kind", DEFAULT_TARGET_KIND), spec)
    from .interfaces import TaskAdapter

    if not isinstance(adapter, TaskAdapter):
        raise TypeError("Task factory must return TaskAdapter")
    return adapter


def representation_spec(config):
    spec = config.get("representation", "compact")
    return {"name": spec} if isinstance(spec, str) else dict(spec)


def representation(config):
    ensure_builtins()
    spec = representation_spec(config)
    result = r.REPRESENTATIONS.create(spec["name"], spec)
    from .interfaces import Representation

    if not isinstance(result, Representation):
        raise TypeError("Representation must expose version and __call__")
    return result


def registry_manifest(config, task, model):
    """Capture only declared/used components, allowing independent plugin namespaces."""
    selected = {
        "model": (r.MODELS, config["mode"]),
        "task": (r.TASKS, task.get("target_kind", DEFAULT_TARGET_KIND)),
        "dataset": (r.DATASETS, config.get("dataset", {}).get("provider", "jsonl")),
        "checkpoint": (
            r.CHECKPOINT_STORES,
            config.get("checkpoint", {}).get("store", "torch"),
        ),
    }
    for binding in model.component_bindings(config):
        if hasattr(binding.module, "registry_identity"):
            kind, name = binding.module.registry_identity
            selected[kind] = (getattr(r, kind), name)
    for namespace, name in model.extra_registrations(config).items():
        selected[namespace] = (getattr(r, namespace), name)
    for key, (registry, name) in list(selected.items()):
        selected[key] = {"name": name, "version": registry.version(name)}
    return selected

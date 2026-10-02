"""Versioned checkpoint I/O with component-owned state and legacy v1 migration."""

from __future__ import annotations
import copy
import os
import tempfile
from pathlib import Path
import torch
from matdecision.core.interfaces import CheckpointStore
from matdecision.core.config import (
    ensure_builtins,
    normalize_config,
    registry_manifest,
    load_plugins,
)
from matdecision.core.registry import CHECKPOINT_STORES

FORMAT_VERSION = 2


class TorchCheckpointStore(CheckpointStore):
    def read(self, path):
        return torch.load(path, map_location="cpu", weights_only=True)

    def write(self, path, payload):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=".checkpoint-", suffix=".pt"
        )
        os.close(fd)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)


def checkpoint_store(name="torch"):
    ensure_builtins()
    store = CHECKPOINT_STORES.create(name)
    if not isinstance(store, CheckpointStore):
        raise TypeError("Checkpoint factory must return CheckpointStore")
    return store


def read_checkpoint(path, store="torch"):
    saved = checkpoint_store(store).read(path)
    version = saved.get("format_version", 1)
    if type(version) is not int or version not in (1, FORMAT_VERSION):
        raise ValueError(f"Unsupported checkpoint format version: {version}")
    for key in ("config", "task", "metadata", "state"):
        if not isinstance(saved.get(key), dict):
            raise ValueError(f"Missing/invalid checkpoint field: {key}")
    return saved


def compatible(saved, current, representation=False):
    keys = ["rows_sha256", "split_hash", "task_hash"]
    if representation:
        keys += ["representation", "representation_version"]
    if current is None or any(saved.get(k) != current.get(k) for k in keys):
        raise ValueError("Checkpoint dataset, task, split or representation mismatch")


def portable_state(model, config=None):
    state = model.state_dict()
    keys = model.portable_keys()
    if not keys.issubset(state):
        raise ValueError("Component declared nonexistent checkpoint keys")
    return {
        key: value.detach().cpu().clone() for key, value in state.items() if key in keys
    }


def save_checkpoint(path, model, config, task, metadata, **extra):
    config = normalize_config(config)
    if {
        "format_version",
        "config",
        "task",
        "metadata",
        "state",
        "interfaces",
    } & extra.keys():
        raise ValueError("Reserved checkpoint field in extra metadata")
    payload = dict(
        format_version=FORMAT_VERSION,
        config=copy.deepcopy(config),
        task=copy.deepcopy(task),
        metadata=copy.deepcopy(metadata),
        state=portable_state(model),
        interfaces=registry_manifest(config, task, model),
        **extra,
    )
    checkpoint_store(config["checkpoint"]["store"]).write(path, payload)


def load_checkpoint(path, device="cpu", *, plugins=(), store="torch"):
    ensure_builtins()
    load_plugins(plugins)
    saved = read_checkpoint(path, store)
    # Never import Python modules listed inside a checkpoint. The caller opts in.
    config = normalize_config(saved["config"], import_plugins=False)
    from matdecision.runtime import build_model

    model = build_model(config, saved["task"], initialize_sources=False)
    if saved.get("format_version", 1) == FORMAT_VERSION:
        expected_interfaces = registry_manifest(config, saved["task"], model)
        if saved.get("interfaces") != expected_interfaces:
            raise ValueError(
                "Checkpoint component API versions or identities do not match"
            )
    expected = model.portable_keys()
    if set(saved["state"]) != expected:
        raise ValueError("Checkpoint keys do not match declared model architecture")
    # Missing frozen external-backbone keys are intentional; all portable keys were checked.
    result = model.load_state_dict(saved["state"], strict=False)
    if result.unexpected_keys:
        raise ValueError(result.unexpected_keys)
    return model.to(device), saved


def initialize_components(model, config, metadata):
    """Warm-start rules belong to bindings, not to the runtime's model-name branches."""
    for binding in model.component_bindings(config):
        if not binding.checkpoint:
            if binding.required:
                raise ValueError(
                    f"{binding.attribute} requires a checkpoint trained on this exact split"
                )
            continue
        saved = read_checkpoint(
            binding.checkpoint, config.get("checkpoint", {}).get("store", "torch")
        )
        compatible(saved["metadata"], metadata, binding.match_representation)
        if binding.source_modes and saved["config"]["mode"] not in binding.source_modes:
            raise ValueError(f"Incompatible source model for {binding.attribute}")
        if saved.get("format_version", 1) == FORMAT_VERSION and hasattr(
            binding.module, "registry_identity"
        ):
            from matdecision.core import registry

            namespace, name = binding.module.registry_identity
            expected = dict(
                name=name, version=getattr(registry, namespace).version(name)
            )
            if saved.get("interfaces", {}).get(namespace) != expected:
                raise ValueError(f"Incompatible component API for {binding.attribute}")
        old = saved["config"].get(binding.config_key, {})
        new = config.get(binding.config_key, {})
        if binding.module.identity(old) != binding.module.identity(new):
            raise ValueError(f"{binding.attribute} architecture/configuration mismatch")
        prefix = binding.attribute + "."
        state = {
            key[len(prefix) :]: value
            for key, value in saved["state"].items()
            if key.startswith(prefix)
        }
        if set(state) != binding.module.portable_keys():
            raise ValueError(f"Incomplete warm-start state for {binding.attribute}")
        binding.module.load_state_dict(state, strict=False)

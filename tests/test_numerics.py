"""Numerical compatibility policy without changing input data or parameters."""

import os
import pytest
import torch
from matdecision.numerics import configure_numerics, numerical_state
from matdecision.runtime import build_model
from conftest import tiny_config


@pytest.fixture(autouse=True)
def restore_policy():
    old = numerical_state()
    yield
    torch.use_deterministic_algorithms(old["deterministic"], warn_only=old["warn_only"])
    torch.backends.cudnn.benchmark = old["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = old["cudnn_deterministic"]
    torch.backends.cuda.matmul.allow_tf32 = old["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = old["cudnn_tf32"]
    if old["cublas_workspace_config"] is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = old["cublas_workspace_config"]


def test_legacy_config_enables_deterministic_execution(dataset, task, monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    torch.use_deterministic_algorithms(False)
    config = tiny_config(dataset)
    build_model(config, task)
    assert "numerics" not in config  # migration does not mutate caller-owned config
    state = numerical_state()
    assert state["deterministic"] and not state["warn_only"]
    assert not state["matmul_tf32"] and not state["cudnn_benchmark"]
    assert state["cublas_workspace_config"] == ":4096:8"


def test_invalid_policy_fails_instead_of_silent_fallback(monkeypatch):
    with pytest.raises(ValueError, match="boolean"):
        configure_numerics({"numerics": {"deterministic": "false"}})
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "invalid")
    with pytest.raises(ValueError, match="CUBLAS"):
        configure_numerics({})


def test_explicit_legacy_kernel_opt_out():
    configure_numerics({"numerics": {"deterministic": False}})
    assert not torch.are_deterministic_algorithms_enabled()

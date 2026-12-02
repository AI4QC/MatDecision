"""Process-wide numerical policy shared by training and restored-model inference."""

import os
import torch


POLICY_VERSION = 1


def configure_numerics(config):
    """Select deterministic kernels before constructing/moving a model.

    Seeds do not control CUDA scatter-add ordering. Its small FP32 differences
    can change rounded BF16 graph tokens and amplify through a frozen decoder.
    This policy changes execution kernels, never inputs, weights, or tolerances.
    PyTorch will raise for unsupported deterministic operations (no warn-only).
    """
    enabled = config.get("numerics", {}).get("deterministic", True)
    if type(enabled) is not bool:
        raise ValueError("numerics.deterministic must be a boolean")
    if enabled:
        workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if workspace not in {":4096:8", ":16:8"}:
            raise ValueError(
                "Deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8"
            )
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(enabled, warn_only=False)


def numerical_state():
    return dict(
        policy_version=POLICY_VERSION,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
    )

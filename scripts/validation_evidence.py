"""Evidence helpers independent of either the current or archived model package."""

import hashlib
import json
from pathlib import Path
import torch


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def source_hash(root):
    root = Path(root)
    return digest(
        {
            str(p.relative_to(root)): file_hash(p)
            for p in sorted((root / "src").rglob("*.py"))
        }
    )


def batch_hashes(batches):
    def canonical(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous()
            return {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "bytes": value.reshape(-1).view(torch.uint8).numpy().tobytes().hex(),
            }
        if isinstance(value, dict):
            return {k: canonical(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [canonical(v) for v in value]
        if hasattr(value, "to_dict"):
            return canonical(value.to_dict())
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"Unsupported input evidence type: {type(value)}")

    return [digest(canonical(batch)) for batch in batches]


def protected_inputs(source, data_dir, evaluation):
    paths = {Path(source) / "best.pt"}
    paths.update(p for p in Path(data_dir).rglob("*") if p.is_file())
    paths.update(
        Path(evaluation) / f"{part}_predictions.jsonl" for part in ("cal", "test")
    )
    return {str(p): file_hash(p) for p in sorted(paths)}


def assert_unchanged(manifest):
    for path, expected in manifest.items():
        if file_hash(path) != expected:
            raise AssertionError(f"Protected input changed: {path}")

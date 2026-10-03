"""Run archived source unchanged under the same explicit numerical policy.

Invoked in a separate process by validate_checkpoint_compatibility. It refuses
archives whose complete Python source hash differs from the checkpoint's
training provenance. Old data, checkpoints and predictions are never rewritten.
"""

import argparse
import json
from pathlib import Path
import runpy
import torch
from validation_evidence import source_hash, batch_hashes, file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--legacy-root", required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    from matdecision import runtime
    from matdecision.io import write_json

    root = Path(args.legacy_root).resolve()
    if not Path(runtime.__file__).resolve().is_relative_to(root / "src"):
        raise RuntimeError(
            "Legacy process did not import the requested archived package"
        )
    saved = torch.load(
        Path(args.source) / "best.pt", map_location="cpu", weights_only=True
    )
    fingerprint = source_hash(root)
    if fingerprint != saved["metadata"].get("source_hash"):
        raise ValueError(
            "Archived source does not match checkpoint training provenance"
        )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    # Only the numerical harness is shared; model, input and checkpoint code are archived.
    policy_path = Path(__file__).resolve().parents[1] / "src/matdecision/numerics.py"
    policy = runpy.run_path(str(policy_path))
    policy["configure_numerics"]({"numerics": {"deterministic": True}})
    torch.set_num_threads(2)
    runtime.seed_everything(17)
    model, saved = runtime.load_checkpoint(Path(args.source) / "best.pt", args.device)
    parts, task, metadata = runtime.load_dataset(saved["config"])
    runtime.compatible(saved["metadata"], metadata, representation=True)
    report = dict(
        source_hash=fingerprint,
        policy_sha256=file_hash(policy_path),
        numerics=policy["numerical_state"](),
        partitions={},
    )
    for part in ("cal", "test"):
        batches = runtime.loader(parts[part], model, saved["config"], task)
        hashes = batch_hashes(batches)
        ids, labels, values = runtime.infer(model, batches, args.device)
        repeated = runtime.infer(model, batches, args.device)
        if (ids, labels, values) != repeated:
            raise AssertionError(
                "Archived implementation is not repeatable under deterministic policy"
            )
        report["partitions"][part] = dict(
            ids=ids,
            labels=labels,
            logits=values,
            batch_hashes=hashes,
            repeat_max_absolute_error=0.0,
        )
    write_json(output / "reference.json", report)
    print(
        json.dumps({"legacy_source_hash": fingerprint, "repeatable": True}), flush=True
    )


if __name__ == "__main__":
    main()

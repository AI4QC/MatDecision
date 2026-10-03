"""Strict checkpoint compatibility, repeatability and immutable-input validation.

By default compare historical predictions. --legacy-root additionally executes
hash-verified archived source under the identical deterministic policy and uses
that reproducible result as the strict compatibility oracle. Historical errors
remain reported, never overwritten or relabelled as passing.
"""

import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from matdecision.io import read_json, read_rows, write_json
from matdecision.numerics import numerical_state
from matdecision.runtime import (
    infer,
    load_checkpoint,
    load_dataset,
    loader,
    save_checkpoint,
    compatible,
    to_device,
    portable_state,
    seed_everything,
)
from matdecision.core.config import task_adapter
from validation_evidence import (
    protected_inputs,
    assert_unchanged,
    batch_hashes,
    source_hash,
    file_hash,
)


def validate(source, output, device="cuda", evaluation=None, legacy_root=None):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    evaluation = Path(evaluation) if evaluation else source / "evaluation"
    saved = torch.load(source / "best.pt", map_location="cpu", weights_only=True)
    protected = protected_inputs(source, saved["config"]["data_dir"], evaluation)
    output.mkdir(parents=True)
    write_json(output / "inputs-before.json", protected)
    report = dict(
        source=str(source), passed=False, historical_predictions={}, partitions={}
    )
    try:
        reference = None
        if legacy_root:
            environment = dict(
                os.environ,
                PYTHONPATH=str(Path(legacy_root).resolve() / "src"),
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
            )
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("export_legacy_reference.py")),
                    "--source",
                    str(source),
                    "--output",
                    str(output / "legacy"),
                    "--legacy-root",
                    str(legacy_root),
                    "--device",
                    device,
                ],
                env=environment,
                check=True,
            )
            reference = read_json(output / "legacy/reference.json")
        torch.set_num_threads(2)
        model, saved = load_checkpoint(source / "best.pt", device)
        partitions, task, metadata = load_dataset(saved["config"])
        compatible(saved["metadata"], metadata, representation=True)
        root = Path(__file__).resolve().parents[1]
        if reference:
            assert reference["numerics"] == numerical_state(), (
                "Numerical policies differ"
            )
            assert reference["policy_sha256"] == file_hash(
                root / "src/matdecision/numerics.py"
            )
        results, values_by_part = {}, {}
        for part in ("cal", "test"):
            batches = loader(partitions[part], model, saved["config"], task)
            ids, labels, values = infer(model, batches, device)
            historical = read_rows(evaluation / f"{part}_predictions.jsonl")
            assert ids == [row["id"] for row in historical], "Historical IDs changed"
            assert labels == [row["label"] for row in historical], (
                "Historical labels changed"
            )
            historical_values = np.asarray([row["logits"] for row in historical])
            report["historical_predictions"][part] = dict(
                max_absolute_error=float(
                    np.max(np.abs(np.asarray(values) - historical_values))
                ),
                within_original_tolerance=bool(
                    np.allclose(values, historical_values, rtol=1e-4, atol=1e-5)
                ),
            )
            expected = historical_values
            if reference:
                old = reference["partitions"][part]
                assert ids == old["ids"] and labels == old["labels"]
                assert batch_hashes(batches) == old["batch_hashes"], (
                    "Token/graph/label input tensors changed"
                )
                expected = np.asarray(old["logits"])
            np.testing.assert_allclose(values, expected, rtol=1e-4, atol=1e-5)
            repeated = infer(model, batches, device)
            assert (ids, labels, values) == repeated, "Repeated inference changed"
            values_by_part[part] = (ids, labels, values)
            results[part] = dict(
                samples=len(ids),
                legacy_max_absolute_error=float(
                    np.max(np.abs(np.asarray(values) - expected))
                ),
                repeat_max_absolute_error=0.0,
                input_batches_identical=True if reference else None,
            )
        if reference:
            # Exercise the selected CUDA kernels in backward without changing weights.
            before_state = portable_state(model)
            seed_everything(17)
            model.train()
            model.zero_grad(set_to_none=True)
            batch = to_device(
                next(iter(loader(partitions["train"], model, saved["config"], task))),
                device,
            )
            loss = task_adapter(task).loss(model(batch), batch["labels"])
            if not torch.isfinite(loss):
                raise AssertionError("Non-finite backward smoke loss")
            loss.backward()
            gradients = [
                p.grad
                for p in model.parameters()
                if p.requires_grad and p.grad is not None
            ]
            if (
                not gradients
                or not all(torch.isfinite(g).all() for g in gradients)
                or not any(torch.count_nonzero(g) for g in gradients)
            ):
                raise AssertionError("Backward smoke requires finite nonzero gradients")
            after_state = portable_state(model)
            assert before_state.keys() == after_state.keys()
            assert all(
                torch.equal(before_state[k], after_state[k]) for k in before_state
            ), "Backward smoke changed saved model state"
            report["backward_smoke"] = dict(
                passed=True,
                loss=float(loss.detach()),
                gradient_tensors=len(gradients),
                weights_unchanged=True,
                optimizer_steps=0,
            )
            model.zero_grad(set_to_none=True)
            del before_state, after_state, loss, gradients, batch
        save_checkpoint(
            output / "v2.pt", model, saved["config"], task, saved["metadata"]
        )
        del model
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        restored, new = load_checkpoint(output / "v2.pt", device)
        for part in ("cal", "test"):
            ids, labels, values = infer(
                restored,
                loader(partitions[part], restored, saved["config"], task),
                device,
            )
            assert ids == values_by_part[part][0] and labels == values_by_part[part][1]
            np.testing.assert_allclose(
                values, values_by_part[part][2], rtol=1e-4, atol=1e-5
            )
            results[part]["roundtrip_max_absolute_error"] = float(
                np.max(np.abs(np.asarray(values) - np.asarray(values_by_part[part][2])))
            )
        report.update(
            old_format=saved.get("format_version", 1),
            new_format=new["format_version"],
            gpu=torch.cuda.get_device_name()
            if str(device).startswith("cuda")
            else None,
            partitions=results,
            oracle="hash_verified_legacy_source_same_numerical_policy"
            if reference
            else "historical_predictions",
            legacy_source_hash=reference["source_hash"] if reference else None,
            current_source_hash=source_hash(root),
            numerics=numerical_state(),
            protected_file_count=len(protected),
        )
        assert_unchanged(protected)
        report.update(inputs_unchanged=True, passed=True)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(output / "compatibility.json", report)
        assert_unchanged(protected)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--evaluation")
    parser.add_argument("--legacy-root")
    args = parser.parse_args()
    validate(args.source, args.output, args.device, args.evaluation, args.legacy_root)

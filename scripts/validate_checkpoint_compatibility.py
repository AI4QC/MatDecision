"""Compare pre-refactor predictions and v1 -> v2 checkpoint round trips on a selected device."""

import argparse
import gc
from pathlib import Path

import numpy as np
import torch

from matdecision.io import read_rows, write_json
from matdecision.runtime import (
    infer,
    load_checkpoint,
    load_dataset,
    loader,
    save_checkpoint,
)


def validate(source, output, device="cuda", evaluation=None):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    evaluation = Path(evaluation) if evaluation else source / "evaluation"
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    model, saved = load_checkpoint(source / "best.pt", device)
    partitions, task, _ = load_dataset(saved["config"])
    results, reference = {}, {}
    for part in ("cal", "test"):
        ids, _, values = infer(
            model, loader(partitions[part], model, saved["config"], task), device
        )
        original = read_rows(evaluation / f"{part}_predictions.jsonl")
        assert ids == [row["id"] for row in original], "Prediction IDs changed"
        expected = np.asarray([row["logits"] for row in original])
        np.testing.assert_allclose(values, expected, rtol=1e-4, atol=1e-5)
        reference[part] = (ids, values)
        results[part] = dict(
            samples=len(ids),
            legacy_max_absolute_error=float(
                np.max(np.abs(np.asarray(values) - expected))
            ),
        )
    save_checkpoint(output / "v2.pt", model, saved["config"], task, saved["metadata"])
    del model
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    restored, new = load_checkpoint(output / "v2.pt", device)
    for part in ("cal", "test"):
        ids, _, values = infer(
            restored, loader(partitions[part], restored, saved["config"], task), device
        )
        assert ids == reference[part][0]
        np.testing.assert_allclose(values, reference[part][1], rtol=1e-4, atol=1e-5)
        results[part]["roundtrip_max_absolute_error"] = float(
            np.max(np.abs(np.asarray(values) - np.asarray(reference[part][1])))
        )
    report = dict(
        source=str(source),
        old_format=saved.get("format_version", 1),
        new_format=new["format_version"],
        gpu=torch.cuda.get_device_name() if str(device).startswith("cuda") else None,
        partitions=results,
        passed=True,
    )
    write_json(output / "compatibility.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--evaluation")
    args = parser.parse_args()
    validate(args.source, args.output, args.device, args.evaluation)

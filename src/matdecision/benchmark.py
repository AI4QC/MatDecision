"""Measure batch-one end-to-end latency, including representation, graphs and tokenization."""

import argparse
import time
import numpy as np
import torch
from matdecision.runtime import (
    load_checkpoint,
    load_dataset,
    compatible,
    Collator,
    to_device,
    sync,
)
from matdecision.io import write_json
from matdecision.core.config import task_adapter
from matdecision.calibrate import make_calibrator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--plugin", action="append", default=[])
    p.add_argument("--checkpoint-store", default="torch")
    args = p.parse_args()
    from pathlib import Path

    if Path(args.output).exists():
        raise FileExistsError(args.output)
    model, saved = load_checkpoint(
        args.checkpoint, args.device, plugins=args.plugin, store=args.checkpoint_store
    )
    partitions, task, metadata = load_dataset(saved["config"])
    compatible(saved["metadata"], metadata, representation=True)
    rows = partitions["test"]
    if not 0 < args.samples <= len(rows) or args.warmup < 0:
        raise ValueError(
            "Require enough distinct held-out samples and nonnegative warmup"
        )
    rows = sorted(rows, key=lambda r: r["id"])[: args.samples]
    objective = task_adapter(task)
    _, identity = make_calibrator({"calibration": "identity"}, objective)
    collate = Collator(model, saved["config"], task)
    model.eval()
    times = []
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
    with torch.no_grad():
        for i in range(args.warmup + args.samples):
            row = rows[i % len(rows)]
            sync(args.device)
            start = time.perf_counter()
            logits = model(to_device(collate([row]), args.device))
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite benchmark output")
            _ = objective.postprocess(logits.float().cpu().numpy(), identity)
            sync(args.device)
            elapsed = time.perf_counter() - start
            if i >= args.warmup:
                times.append(elapsed)
    write_json(
        args.output,
        dict(
            scope="batch-one, preprocessing+tokenization+graph+forward+output transfer+task postprocessing; excludes model loading",
            metadata=metadata,
            sample_ids=[r["id"] for r in rows],
            samples=len(times),
            warmup=args.warmup,
            p50_ms=float(np.percentile(times, 50) * 1000),
            p95_ms=float(np.percentile(times, 95) * 1000),
            materials_per_second=float(1 / np.mean(times)),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device)
            if args.device.startswith("cuda")
            else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device)
            if args.device.startswith("cuda")
            else None,
        ),
    )


if __name__ == "__main__":
    main()

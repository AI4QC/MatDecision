"""Fit a registered calibrator only on cal; evaluate the selected checkpoint on test."""

from __future__ import annotations
import argparse
from pathlib import Path
from matdecision.runtime import load_checkpoint, load_dataset, loader, infer, compatible
from matdecision.core.config import task_adapter
from matdecision.core.registry import CALIBRATORS
from matdecision.io import write_json, write_rows, file_hash
from matdecision.calibrate import make_calibrator


def evaluate(
    checkpoint, output, device="cpu", data_dir=None, *, plugins=(), store="torch"
):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    model, saved = load_checkpoint(checkpoint, device, plugins=plugins, store=store)
    config = saved["config"]
    if data_dir is not None:
        config = dict(config, data_dir=data_dir)
    partitions, task, metadata = load_dataset(config)
    compatible(saved["metadata"], metadata, representation=True)
    objective = task_adapter(task)
    cal_ids, cal_y, cal_z = infer(
        model, loader(partitions["cal"], model, config, task), device
    )
    name, calibrator = make_calibrator(config, objective)
    calibrator.fit(cal_z, cal_y)
    state = calibrator.state_dict()
    output.mkdir(parents=True)
    calibration = dict(
        format_version=2,
        calibrator=dict(name=name, version=CALIBRATORS.version(name), state=state),
        fitted_partition="cal",
        checkpoint_sha256=file_hash(checkpoint),
        metadata=metadata,
        n_calibration=len(cal_ids),
    )
    # Preserve the legacy top-level scalar for existing report consumers.
    if "temperature" in state:
        calibration["temperature"] = state["temperature"]
    write_json(output / "calibration.json", calibration)
    _, identity = make_calibrator({"calibration": "identity"}, objective)
    summary = {}
    for part in ("cal", "test"):
        ids, y, z = (
            (cal_ids, cal_y, cal_z)
            if part == "cal"
            else infer(model, loader(partitions[part], model, config, task), device)
        )
        summary[part] = dict(
            raw=objective.metrics(y, objective.postprocess(z, identity)),
            calibrated=objective.metrics(y, objective.postprocess(z, calibrator)),
        )
        write_rows(
            output / f"{part}_predictions.jsonl",
            objective.prediction_records(ids, z, calibrator, labels=y),
        )
    report = dict(
        task=task,
        metadata=metadata,
        calibrator=calibration["calibrator"],
        metrics=summary,
    )
    if "temperature" in state:
        report["temperature"] = state["temperature"]
    write_json(output / "metrics.json", report)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir")
    parser.add_argument("--plugin", action="append", default=[])
    parser.add_argument("--checkpoint-store", default="torch")
    args = parser.parse_args()
    evaluate(
        args.checkpoint,
        args.output,
        args.device,
        args.data_dir,
        plugins=args.plugin,
        store=args.checkpoint_store,
    )


if __name__ == "__main__":
    main()

"""Predict new materials using the saved task and representation; labels are optional."""

import argparse
from pathlib import Path
from matdecision.runtime import load_checkpoint, loader, infer
from matdecision.io import read_json, read_rows, write_rows, file_hash
from matdecision.core.config import task_adapter
from matdecision.calibrate import make_calibrator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--calibration")
    p.add_argument("--device", default="cpu")
    p.add_argument("--plugin", action="append", default=[])
    p.add_argument("--checkpoint-store", default="torch")
    args = p.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    model, saved = load_checkpoint(
        args.checkpoint, args.device, plugins=args.plugin, store=args.checkpoint_store
    )
    rows = read_rows(args.input)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate material IDs")
    objective = task_adapter(saved["task"])
    calibration = None
    if args.calibration:
        cal = read_json(args.calibration)
        if cal["checkpoint_sha256"] != file_hash(args.checkpoint):
            raise ValueError("Calibration belongs to a different checkpoint")
        calibration = cal
    ids, _, z = infer(
        model, loader(rows, model, saved["config"], saved["task"]), args.device
    )
    _, calibrator = make_calibrator({"calibration": "identity"}, objective, calibration)
    write_rows(args.output, objective.prediction_records(ids, z, calibrator))


if __name__ == "__main__":
    main()

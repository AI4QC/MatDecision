#!/usr/bin/env python3
"""Collect completed Exp 1 (open-gen) and Exp 2 (qwen-f1) control results."""

from __future__ import annotations

import csv
import json
import os
import statistics
from pathlib import Path

# MATDECISION_CONTROLS_ROOT: output root of the control experiments.
BASE = Path(os.environ.get("MATDECISION_CONTROLS_ROOT", "raw-data/controls"))


def main():
    f1_rows = []
    for p in sorted((BASE / "qwen-f1/outputs").glob("*/full_run.json")):
        d = json.loads(p.read_text())
        m_raw = d["metrics"]["raw"]
        m_cal = d["metrics"]["calibrated"]
        b = json.loads((p.parent / "benchmark.json").read_text())
        f1_rows.append(
            dict(
                run=p.parent.name,
                raw_acc=m_raw["accuracy"],
                raw_auroc=m_raw["roc_auc"],
                cal_nll=m_cal["nll"],
                cal_brier=m_cal["brier"],
                cal_ece=m_cal["ece"],
                p50_ms=b["p50_ms"],
            )
        )
    if f1_rows:
        with (BASE / "qwen_f1_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(f1_rows[0].keys()))
            w.writeheader()
            w.writerows(f1_rows)
        print(f"Collected {len(f1_rows)} qwen-f1 runs.")

    og_rows = []
    for p in sorted((BASE / "open-gen/outputs").glob("*/full_run.json")):
        d = json.loads(p.read_text())
        m_cal = d["metrics"]["calibrated"]
        ps = d["metrics"]["parse_stats"]
        b = d["benchmark"]
        og_rows.append(
            dict(
                run=p.parent.name,
                task=d["task"],
                mode=d["mode"],
                seed=d["seed"],
                raw_auroc=d["metrics"]["raw"]["roc_auc"],
                raw_acc=d["metrics"]["raw"]["accuracy"],
                cal_nll=m_cal["nll"],
                cal_brier=m_cal["brier"],
                cal_ece=m_cal["ece"],
                strict_parse_rate=ps["strict_parse_rate"],
                unparseable_rate=ps["unparseable_rate"],
                mean_tokens=ps["mean_generated_tokens"],
                p50_ms=b["p50_ms"],
                p95_ms=b["p95_ms"],
            )
        )
    if og_rows:
        with (BASE / "open_gen_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(og_rows[0].keys()))
            w.writeheader()
            w.writerows(og_rows)
        print(f"Collected {len(og_rows)} open-gen runs.")


if __name__ == "__main__":
    main()

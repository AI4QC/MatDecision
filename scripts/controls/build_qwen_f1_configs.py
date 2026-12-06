#!/usr/bin/env python3
"""Generate and verify 18 F1 configs for Qwen3.5-2B classifier + {CGTNet-R, AtomNet, ALIGNN}."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

# Raw-data roots are set by environment variables (relative defaults, no absolute paths):
#   MATDECISION_PHASE3_ROOT    Phase 3 raw-data copy (run outputs, configs, data, models)
#   MATDECISION_CONTROLS_ROOT  output root of the control experiments
ROOT = Path(os.environ.get("MATDECISION_PHASE3_ROOT", "raw-data/phase3"))
OUT_ROOT = Path(os.environ.get("MATDECISION_CONTROLS_ROOT", "raw-data/controls")) / "qwen-f1/configs"
VERIFY_SCRIPT = Path(__file__).resolve().parent / "verify_qwen_f1_parents.py"

TASKS = ("jarvis_mbj", "jarvis_spillage")
SEEDS = (17, 42, 2026)
GNNS = ("cgtnet_r", "atomnet", "alignn")


def qwen_clf_checkpoint(task: str, seed: int) -> Path:
    if seed == 17:
        return ROOT / "outputs" / f"qwen_classifier-{task}-c1-r3" / "best.pt"
    return ROOT / "multiseed-20261106/outputs" / f"qwen_classifier-{task}-c1-r3-seed{seed}" / "best.pt"


def template_f1_config(gnn: str, task: str, seed: int) -> Path:
    if gnn == "cgtnet_r":
        if seed == 17:
            return ROOT / "configs-r3" / f"f1-{task}-c1-r3.json"
        return ROOT / "multiseed-20261106/configs" / f"f1-{task}-c1-r3-seed{seed}.json"
    if gnn == "atomnet":
        return ROOT / "atomnet-20261106/configs" / f"f1-atomnet-{task}-seed{seed}.json"
    if gnn == "alignn":
        return ROOT / "alignn-20261106/configs" / f"f1-alignn-{task}-seed{seed}.json"
    raise ValueError(gnn)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    names = []
    for task in TASKS:
        for gnn in GNNS:
            for seed in SEEDS:
                base = json.loads(template_f1_config(gnn, task, seed).read_text())
                q_cp = qwen_clf_checkpoint(task, seed)
                q_report = json.loads((q_cp.parent / "full_run.json").read_text())
                q_cfg = json.loads(Path(q_report["config_path"]).read_text())

                cfg = copy.deepcopy(base)
                cfg["decision"] = copy.deepcopy(q_cfg["decision"])
                cfg["decision_checkpoint"] = str(q_cp)
                plugins = list(cfg.get("plugins", []))
                if "matdecision.extensions.qwen_controls" not in plugins:
                    plugins.append("matdecision.extensions.qwen_controls")
                cfg["plugins"] = plugins

                name = f"f1-qwen_clf-{gnn}-{task}-seed{seed}"
                out_path = OUT_ROOT / f"{name}.json"
                out_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")

                res = subprocess.run(
                    [sys.executable, str(VERIFY_SCRIPT), str(out_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert "parent-check-ok" in res.stdout, (name, res.stdout, res.stderr)
                names.append(name)
                print(f"OK {name}")

    print(f"Generated and verified {len(names)} configs.")


if __name__ == "__main__":
    main()

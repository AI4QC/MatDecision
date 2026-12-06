#!/usr/bin/env python3
"""Verify parent checkpoints (complete status & best.pt SHA-256) for all 18 Qwen+GNN F1 configs."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def verify_config(cfg_path: Path):
    c = json.loads(cfg_path.read_text())
    assert c.get("mode") == "f1", cfg_path
    for cp in (Path(c["decision_checkpoint"]), Path(c["graph"]["checkpoint"])):
        report = json.loads((cp.parent / "full_run.json").read_text())
        assert report.get("status") == "complete" and report.get("completed") is True, cp
        h = hashlib.sha256()
        with cp.open("rb") as f:
            for b in iter(lambda: f.read(1048576), b""):
                h.update(b)
        assert h.hexdigest() == report["artifacts_sha256"]["best.pt"], cp


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        verify_config(Path(arg))
    print("parent-check-ok", flush=True)

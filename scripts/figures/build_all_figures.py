#!/usr/bin/env python3
"""Unified CLI to build Main Figures (1-5) and Supplementary Figures (S1-S6).

Examples:
  # Rebuild all figures using USER_COLORS in scripts/figures/style.py:
  python scripts/figures/build_all_figures.py

  # Rebuild only main figures (fast):
  python scripts/figures/build_all_figures.py --target main

  # Override any of the 5 colors on the fly without editing code:
  python scripts/figures/build_all_figures.py \
      --c1 "#005B93" --c2 "#0A5A3C" --c3 "#D6564C" --c4 "#9861B0" --grey "#7D7F82"
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PY = sys.executable
DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MatDecision main and/or supplementary figures.")
    parser.add_argument(
        "--target",
        choices=("all", "main", "si"),
        default="all",
        help="Which figure deck(s) to build (default: all).",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Also re-extract source CSVs and tables before rendering figures.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Also export individual fig*.{pdf,png,svg} into scratch/paper_figures_build/ and sync Overleaf PDFs.",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="Skip final validate_figures.py check.",
    )
    parser.add_argument("--c1", help="Priority 1 hex color (overrides USER_COLORS['COLOR_1'])")
    parser.add_argument("--c2", help="Priority 2 hex color (overrides USER_COLORS['COLOR_2'])")
    parser.add_argument("--c3", help="Priority 3 hex color (overrides USER_COLORS['COLOR_3'])")
    parser.add_argument("--c4", help="Priority 4 hex color (overrides USER_COLORS['COLOR_4'])")
    parser.add_argument("--grey", help="Neutral grey hex color (overrides USER_COLORS['COLOR_GREY'])")
    parser.add_argument("--bar-weight", type=float, help="Bar fill tint weight in (0, 1], default 0.80")
    args = parser.parse_args()

    env = os.environ.copy()
    overrides = {
        "MATDEC_COLOR_1": args.c1,
        "MATDEC_COLOR_2": args.c2,
        "MATDEC_COLOR_3": args.c3,
        "MATDEC_COLOR_4": args.c4,
        "MATDEC_COLOR_GREY": args.grey,
        "MATDEC_BAR_WEIGHT": str(args.bar_weight) if args.bar_weight is not None else None,
    }
    for k, v in overrides.items():
        if v is not None:
            env[k] = v

    steps: list[list[str]] = []
    analysis_dir = DIR.parent / "analysis"
    if args.refresh_data:
        steps.extend(
            [
                [PY, str(analysis_dir / "build_main_figure_data.py")],
                [PY, str(analysis_dir / "build_si_figure_data.py")],
                [PY, str(analysis_dir / "build_manuscript_tables.py")],
            ]
        )
    if args.target in ("all", "main"):
        for fig_script in (
            "plot_fig1_framework.py",
            "plot_fig2_pure_decision.py",
            "plot_fig3_graph_fusion.py",
            "plot_fig4_efficiency.py",
            "plot_fig5_probability.py",
        ):
            steps.append([PY, str(DIR / fig_script)])
    if args.target in ("all", "si"):
        for si_script in ("plot_si_figs_s1_to_s3.py", "plot_si_figs_s4_to_s6.py"):
            steps.append([PY, str(DIR / si_script)])
    if not args.skip_validate and args.target == "all":
        steps.append([PY, str(DIR / "validate_figures.py")])

    for cmd in steps:
        rel_name = Path(cmd[1]).name
        print(f"\n>>> Running {rel_name} {' '.join(cmd[2:])}".rstrip())
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()

"""Shared figure style for the MatDecision paper (APS two-column print sizes)."""

import matplotlib as mpl

MM = 1 / 25.4  # inches per millimetre
COLUMN_MM, FULL_MM = 86.0, 178.0

# Semantic colours, fixed across figures (match assets/logo).
COLORS = {
    "decision": "#2B2D6E",  # pure decision models
    "fusion": "#14A3A3",  # F1 / F2
    "gnn": "#6B6F76",  # graph networks
    "baseline": "#B8BBC0",  # cheap baselines
    "reference": "#000000",  # public leaderboard lines
    "ink": "#1E1F24",
    "muted": "#6B6F76",
    "panel": "#F4F5F8",
}

FONT_SIZES = {"label": 8, "title": 7.5, "body": 6.5, "small": 5.5}


def apply():
    mpl.rcParams.update(
        {
            "font.family": ["Helvetica", "Arial", "DejaVu Sans"],  # per-glyph fallback
            "font.size": FONT_SIZES["body"],
            "axes.linewidth": 0.6,
            "lines.linewidth": 0.8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )

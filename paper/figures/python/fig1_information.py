"""Figure 1: which structural information each input carries, and which model reads it.

Rows follow the 2026-10-30 plan (C0/C1/C2, docs/plans/...complementarity.zh-CN.md §5.1),
the historical `compact` text used by all phase-1/2 decision and F1 runs
(src/matdecision/data/representations.py), and the periodic graph
(src/matdecision/data/graphs.py). Run from the repository root:
    python3 paper/figures/python/fig1_information.py
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
import figure_style as fs  # noqa: E402

C, FS = fs.COLORS, fs.FONT_SIZES
WIDTH_MM, HEIGHT_MM = fs.FULL_MM, 58.0
OUT = ROOT / "paper/figures/F1"

COLUMNS = [
    "Element\nfractions",
    "Atoms\nper cell",
    "Lattice\nlengths,\nangles",
    "Volume\nper atom,\ndensity",
    "Per-atom\nspecies,\ncoordinates",
    "Neighbour\ndistances",
]
# 2 = explicit in the input, 1 = derivable from it, 0 = absent.
ROWS = [
    ("C0 text", "planned", "decision", [2, 2, 0, 0, 0, 0]),
    ("C1 text", "planned", "decision", [2, 2, 2, 2, 0, 0]),
    ("C2 text", "planned", "decision", [2, 2, 2, 2, 2, 1]),
    ("compact text", "phase 1–2 runs", "decision", [2, 0, 2, 2, 0, 0]),
    ("Periodic graph", "phase 1–2 runs", "gnn", [1, 1, 2, 1, 2, 2]),
]


def box(ax, x, y, w, h, edge, dashed=False, lw=0.8, face="white"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", linewidth=lw,
        edgecolor=edge, facecolor=face, linestyle=(0, (3, 2)) if dashed else "-"))


def arrow(ax, start, end, color, dashed=False):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=6, linewidth=0.8, color=color,
        linestyle=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))


def text(ax, x, y, s, size="body", color=None, **kw):
    ax.text(x, y, s, fontsize=FS[size], color=color or C["ink"], **kw)


def mark(ax, x, y, level, color):
    r = 1.55
    if level == 2:
        ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=color, linewidth=0.6))
    elif level == 1:
        ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=color, linewidth=0.6))
        ax.add_patch(Wedge((x, y), r, 90, 270, facecolor=color, edgecolor="none"))
    else:
        ax.plot([x - 0.9, x + 0.9], [y, y], color=C["baseline"], lw=0.8)


def main():
    fs.apply()
    fig = plt.figure(figsize=(WIDTH_MM * fs.MM, HEIGHT_MM * fs.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH_MM)
    ax.set_ylim(0, HEIGHT_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    # a: information matrix
    text(ax, 1.5, HEIGHT_MM - 3.5, "a", "label", fontweight="bold", va="center")
    x0, dx, y0, dy = 37.0, 13.2, 40.0, 7.4
    for j, name in enumerate(COLUMNS):
        text(ax, x0 + j * dx, y0 + 4.2, name, "small", ha="center", va="bottom", linespacing=1.1)
    for i, (name, status, kind, levels) in enumerate(ROWS):
        y = y0 - i * dy
        color = C["decision"] if kind == "decision" else C["gnn"]
        if name == "compact text":
            ax.add_patch(Rectangle((2.0, y - 3.4), x0 + 5.5 * dx + 5.5 - 2.0, 6.8,
                                   facecolor=C["panel"], edgecolor="none", zorder=0))
        if i == 3:
            ax.plot([2.0, x0 + 5.5 * dx + 5.5], [y + 3.8, y + 3.8], color=C["baseline"], lw=0.5)
        text(ax, 4.0, y + 0.9, name, "body", color, va="center", fontweight="bold")
        text(ax, 4.0, y - 1.9, status, "small", C["muted"], va="center")
        for j, level in enumerate(levels):
            mark(ax, x0 + j * dx, y, level, color)

    ly = 3.5
    for k, (level, label) in enumerate(((2, "in the input"), (1, "derivable"), (0, "absent"))):
        mark(ax, 6.0 + 26 * k, ly, level, C["muted"])
        text(ax, 8.6 + 26 * k, ly, label, "small", C["muted"], va="center")

    # b: who reads what; F1 sits between the two inputs so arrows do not cross.
    bx = 122.0
    text(ax, bx - 3.0, HEIGHT_MM - 3.5, "b", "label", fontweight="bold", va="center")
    text(ax, bx + 1.5, HEIGHT_MM - 3.5, "Core comparison: C2 text  vs  C1 text + graph",
         "small", C["ink"], va="center", fontstyle="italic")
    ty, gy = 41.0, 13.0
    box(ax, bx, ty - 5, 18, 10, C["decision"])
    text(ax, bx + 9, ty + 1.6, "Text", ha="center", va="center", fontweight="bold")
    text(ax, bx + 9, ty - 2.2, "C0 / C1 / C2", "small", C["muted"], ha="center", va="center")
    box(ax, bx, gy - 5, 18, 10, C["gnn"])
    text(ax, bx + 9, gy + 1.6, "Graph", ha="center", va="center", fontweight="bold")
    text(ax, bx + 9, gy - 2.2, "periodic, 6 Å", "small", C["muted"], ha="center", va="center")

    mx, mw, mh = bx + 27, 27, 7.5
    models = (
        (ty + 7.5, "Decision LM (D0)", C["decision"], False),
        (ty - 2.0, "Plain LLM, head / label", C["muted"], True),
        (gy + 13.5, "F1: C1 text + graph", C["fusion"], False),
        (gy - 1.0, "GNN (CGTNet-R)", C["gnn"], False),
    )
    for y, label, color, dashed in models:
        box(ax, mx, y - mh / 2, mw, mh, color, dashed=dashed)
        text(ax, mx + mw / 2, y, label, "small", color, ha="center", va="center", fontweight="bold")
    arrow(ax, (bx + 18, ty + 2.0), (mx, ty + 7.5), C["decision"])
    arrow(ax, (bx + 18, ty - 1.0), (mx, ty - 2.0), C["muted"], dashed=True)
    arrow(ax, (bx + 18, ty - 4.0), (mx, gy + 14.5), C["fusion"])
    arrow(ax, (bx + 18, gy + 4.0), (mx, gy + 12.5), C["fusion"])
    arrow(ax, (bx + 18, gy - 1.0), (mx, gy - 1.0), C["gnn"])

    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"F1_information.{suffix}", dpi=600 if suffix == "png" else None)
    print(OUT / "F1_information.pdf")


if __name__ == "__main__":
    main()

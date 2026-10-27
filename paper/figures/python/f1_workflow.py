"""F1: MatDecision workflow diagram. Drawn in millimetre coordinates at print size.

The text-state excerpt is produced by the repository's own representation code for an
illustrative rock-salt NaCl cell (not a dataset record). Run from the repository root:
    python3 paper/figures/python/f1_workflow.py
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from pymatgen.core import Lattice, Structure  # noqa: E402
from matdecision.data.representations import _represent_material  # noqa: E402
import figure_style as fs  # noqa: E402

C, FS = fs.COLORS, fs.FONT_SIZES
WIDTH_MM, HEIGHT_MM = fs.FULL_MM, 84.0
OUT = ROOT / "paper/figures/F1"

QUESTION = "Is this crystal metallic according to the Materials Project DFT classification?"
CLASSES = ["nonmetal", "metal"]


def example_state():
    cell = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    return _represent_material({"structure": cell.as_dict()}, "compact")


def prompt_lines(state, width=46):
    # Same layout as decision_backbone.encode_prompt; long lines are cut for display.
    lines = ["Context:", *state.splitlines(), "", f"Question: {QUESTION}", "Options:"]
    lines += [f"({chr(65 + i)}) {c}" for i, c in enumerate(CLASSES)] + ["Answer: ("]
    return [l if len(l) <= width else l[: width - 1] + "…" for l in lines]


def box(ax, x, y, w, h, edge, face="white", dashed=False, lw=0.8, radius=1.6):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
            linewidth=lw, edgecolor=edge, facecolor=face,
            linestyle=(0, (3, 2)) if dashed else "-",
        )
    )


def arrow(ax, start, end, color, dashed=False, rad=0.0, lw=0.9):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=6, linewidth=lw, color=color,
            linestyle=(0, (3, 2)) if dashed else "-", connectionstyle=f"arc3,rad={rad}",
            shrinkA=0, shrinkB=0,
        )
    )


def tag(ax, x, y, text, color):
    ax.text(
        x, y, text, ha="center", va="center", fontsize=FS["small"], color="white",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.8", fc=color, ec="none"),
    )


def text(ax, x, y, s, size="body", color=None, **kw):
    ax.text(x, y, s, fontsize=FS[size], color=color or C["ink"], **kw)


def draw_crystal(ax, x0, y0, edge):
    """Oblique projection of the conventional rock-salt cell."""
    project = lambda p: (x0 + edge * (p[0] + 0.38 * p[1]), y0 + edge * (p[2] + 0.30 * p[1]))
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    for a in corners:
        for b in corners:
            if sum(abs(u - v) for u, v in zip(a, b)) == 1 and a < b:
                (xa, ya), (xb, yb) = project(a), project(b)
                ax.plot([xa, xb], [ya, yb], color=C["muted"], lw=0.5, zorder=1)
    sites = [(i / 2, j / 2, k / 2) for i in range(3) for j in range(3) for k in range(3)]
    for p in sorted(sites, key=lambda p: -p[1]):
        chlorine = round(2 * sum(p)) % 2 == 1
        x, y = project(p)
        ax.add_patch(
            Circle(
                (x, y), 1.55 if chlorine else 1.0, zorder=3, linewidth=0.4,
                facecolor="#C9E9E9" if chlorine else C["decision"], edgecolor=C["ink"],
            )
        )


def draw_graph(ax, x0, y0, step):
    """Periodic graph icon: one cell, its edges and faded periodic images."""
    cell = [(i, j) for i in range(3) for j in range(3)]
    images = [(i, j) for i in range(-1, 4) for j in range(-1, 4) if (i, j) not in cell]
    xy = lambda p: (x0 + step * p[0], y0 + step * p[1])
    for group, alpha in ((images, 0.25), (cell, 1.0)):
        for p in group:
            for q in ((p[0] + 1, p[1]), (p[0], p[1] + 1)):
                if q in cell or q in images:
                    (xa, ya), (xb, yb) = xy(p), xy(q)
                    ax.plot([xa, xb], [ya, yb], color=C["gnn"], lw=0.6, alpha=alpha, zorder=1)
    for group, alpha in ((images, 0.3), (cell, 1.0)):
        for p in group:
            chlorine = (p[0] + p[1]) % 2 == 1
            ax.add_patch(
                Circle(
                    xy(p), 1.25 if chlorine else 0.85, alpha=alpha, zorder=3, linewidth=0.4,
                    facecolor="#C9E9E9" if chlorine else C["decision"], edgecolor=C["ink"],
                )
            )
    lo, hi = xy((-0.5, -0.5)), xy((2.5, 2.5))
    ax.add_patch(
        Rectangle(lo, hi[0] - lo[0], hi[1] - lo[1], fill=False, lw=0.6,
                  edgecolor=C["ink"], linestyle=(0, (2, 1.5)), zorder=2)
    )
    centre = xy((1, 1))
    ax.add_patch(Circle(centre, 1.6 * step, fill=False, lw=0.6, edgecolor=C["fusion"], zorder=4))


def main():
    fs.apply()
    fig = plt.figure(figsize=(WIDTH_MM * fs.MM, HEIGHT_MM * fs.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH_MM)
    ax.set_ylim(0, HEIGHT_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    top = HEIGHT_MM - 3.5
    for x, label in ((2, "Input"), (30, "Representation"), (78, "Encoders"),
                     (118.5, "Readouts"), (150.5, "Probabilities and use")):
        text(ax, x, top, label, "title", fontweight="bold", va="center")

    # Input
    draw_crystal(ax, 4.0, 40.0, 13.0)
    text(ax, 14, 33.5, "Crystal structure", ha="center", va="center")
    text(ax, 14, 30.0, "NaCl, rock salt (illustrative)", "small", C["muted"], ha="center", va="center")
    for k, (name, face, r) in enumerate((("Na", C["decision"], 1.0), ("Cl", "#C9E9E9", 1.4))):
        ax.add_patch(Circle((7.5 + 9 * k, 25.5), r, facecolor=face, edgecolor=C["ink"], linewidth=0.4))
        text(ax, 9.6 + 9 * k, 25.5, name, "small", va="center")
    text(ax, 14, 17.0, "Composition-only\ntasks: formula", "small", C["muted"],
         ha="center", va="center", linespacing=1.2)

    # Text state
    tx, ty, tw, th = 30, 41, 44, 34
    box(ax, tx, ty, tw, th, C["decision"], C["panel"])
    for i, line in enumerate(prompt_lines(example_state())):
        ax.text(tx + 1.5, ty + th - 3.0 - i * 2.42, line, fontsize=4.4, family="monospace",
                color=C["ink"], va="center")
    text(ax, tx + tw / 2, ty - 2.6, "Text state; no labels or IDs", "small", C["muted"],
         ha="center", va="center")

    # Crystal graph
    gx, gy, gw, gh = 30, 5, 44, 31
    box(ax, gx, gy, gw, gh, C["gnn"], C["panel"])
    draw_graph(ax, gx + 9.5, gy + 9.0, 4.4)
    text(ax, gx + 31.0, gy + 21.0, "Periodic\ncrystal graph", ha="center", va="center", linespacing=1.2)
    text(ax, gx + 31.0, gy + 11.5, "cutoff 6 Å,\nall periodic\nneighbours", "small", C["muted"],
         ha="center", va="center", linespacing=1.2)

    # Encoders
    lx, ly, lw_, lh = 80, 47, 34, 25
    box(ax, lx, ly, lw_, lh, C["decision"], lw=1.1)
    text(ax, lx + lw_ / 2, ly + lh - 4.5, "Decision LM", "title", C["decision"],
         ha="center", va="center", fontweight="bold")
    text(ax, lx + lw_ / 2, ly + lh - 8.3, "THIS/THAT 1.0, LoRA", "small", C["muted"],
         ha="center", va="center")
    box(ax, lx + 4.5, ly + lh - 14.6, lw_ - 9, 4.0, C["muted"], dashed=True, lw=0.5, radius=1.0)
    text(ax, lx + lw_ / 2, ly + lh - 12.6, "+ 8 decision models", "small", C["muted"],
         ha="center", va="center")
    # token strip: optional graph tokens (F2) + prompt tokens, read at the answer slot
    strip_y = ly + 4.0
    for k in range(3):
        ax.add_patch(Rectangle((lx + 2.5 + 2.4 * k, strip_y), 2.0, 2.6, facecolor=C["fusion"],
                               edgecolor="none"))
    for k in range(8):
        ax.add_patch(Rectangle((lx + 10.5 + 2.4 * k, strip_y), 2.0, 2.6, facecolor=C["decision"],
                               edgecolor="none", alpha=0.35 if k < 7 else 1.0))
    text(ax, lx + 5.9, strip_y + 4.4, "graph", "small", C["fusion"], ha="center", va="center")
    text(ax, lx + 17.0, strip_y - 2.0, "prompt tokens", "small", C["muted"], ha="center", va="center")
    text(ax, lx + 29.0, strip_y - 2.0, "answer", "small", C["decision"], ha="center", va="center")

    nx, ny, nw, nh = 80, 7, 34, 23
    box(ax, nx, ny, nw, nh, C["gnn"], lw=1.1)
    text(ax, nx + nw / 2, ny + nh - 5.0, "GNN encoder", "title", C["gnn"],
         ha="center", va="center", fontweight="bold")
    text(ax, nx + nw / 2, ny + nh - 9.0, "CGTNet-R (invariant)", "small", C["muted"],
         ha="center", va="center")
    box(ax, nx + 4.5, ny + 5.6, nw - 9, 4.0, C["muted"], dashed=True, lw=0.5, radius=1.0)
    text(ax, nx + nw / 2, ny + 7.6, "+ ALIGNN, AtomNet, Roost", "small", C["muted"],
         ha="center", va="center")
    text(ax, nx + nw / 2, ny + 2.6, "node features → mean pool", "small", C["muted"],
         ha="center", va="center")

    arrow(ax, (tx + tw, ty + th / 2), (lx, ly + lh / 2 + 3), C["decision"])
    arrow(ax, (gx + gw, gy + gh / 2), (nx, ny + nh / 2), C["gnn"])
    # F2: QueryPool over node features -> 8 graph tokens prepended to the prompt
    arrow(ax, (nx + 7.0, ny + nh), (lx + 7.0, strip_y), C["fusion"])
    tag(ax, nx + 7.0, 38.5, "F2", C["fusion"])
    text(ax, nx + 10.5, 38.5, "QueryPool →\n8 graph tokens", "small", C["fusion"], va="center",
         linespacing=1.1)

    # Readouts
    rx, rw = 118.5, 27
    readouts = (
        ("pure / F2", C["decision"], 55, "Candidate-token\nreadout (A)/(B)"),
        ("F1", C["fusion"], 33, "Concat h ⊕ g →\nlinear head"),
        ("GNN", C["gnn"], 11, "Linear head\non pooled g"),
    )
    for name, color, y, body in readouts:
        box(ax, rx, y, rw, 13, color)
        tag(ax, rx + 5.0, y + 13, name, color)
        text(ax, rx + rw / 2, y + 6.0, body, "small", ha="center", va="center", linespacing=1.2)
    arrow(ax, (lx + lw_, ly + lh - 9.5), (rx, 61.5), C["decision"])
    text(ax, lx + lw_ + 1.2, 64.0, "h", "body", C["decision"], fontstyle="italic")
    arrow(ax, (lx + lw_, ly + 8), (rx, 42.0), C["fusion"])
    arrow(ax, (nx + nw, ny + nh - 5), (rx, 37.0), C["fusion"])
    arrow(ax, (nx + nw, ny + 7), (rx, 17.5), C["gnn"])
    text(ax, nx + nw + 1.2, ny + 2.0, "g", "body", C["gnn"], fontstyle="italic")

    # Probabilities and use
    px, pw = 150.5, 26
    box(ax, px, 40, pw, 31, C["ink"])
    text(ax, px + pw / 2, 67.0, "Class probabilities", ha="center", va="center")
    for k, (value, color) in enumerate(((0.82, C["decision"]), (0.18, C["baseline"]))):
        y = 60.0 - 4.2 * k
        ax.add_patch(Rectangle((px + 12.0, y - 1.2), 12 * value, 2.4, facecolor=color, edgecolor="none"))
        text(ax, px + 2.0, y, CLASSES[k], "small", va="center")
    text(ax, px + pw / 2, 51.0, "(schematic values)", "small", C["muted"], ha="center", va="center")
    ax.plot([px + 2, px + pw - 2], [48.2, 48.2], color=C["baseline"], lw=0.5)
    text(ax, px + pw / 2, 44.2, "Temperature fitted\non cal split only", "small",
         ha="center", va="center", linespacing=1.2)
    for y in (61.5, 39.5, 17.5):
        arrow(ax, (rx + rw, y), (px, min(max(y, 46), 64)), C["ink"], lw=0.7)

    box(ax, px, 5, pw, 29, C["ink"])
    text(ax, px + pw / 2, 29.8, "Screening", ha="center", va="center")
    cx, cy, cw, ch = px + 5.0, 15.0, 17, 10
    ax.plot([cx, cx, cx + cw], [cy + ch, cy, cy], color=C["ink"], lw=0.5)
    cov = [i / 20 for i in range(1, 21)]
    ax.plot([cx + cw * c for c in cov], [cy + ch * 0.75 * c ** 2.2 for c in cov],
            color=C["fusion"], lw=0.9)
    text(ax, cx + cw / 2, cy - 2.2, "coverage", "small", C["muted"], ha="center", va="center")
    text(ax, cx - 1.6, cy + ch / 2, "risk", "small", C["muted"], ha="center", va="center", rotation=90)
    box(ax, px + 3.0, 6.3, pw - 6, 4.0, C["muted"], dashed=True, lw=0.5, radius=1.0)
    text(ax, px + pw / 2, 8.3, "+ conformal sets", "small", C["muted"], ha="center", va="center")
    arrow(ax, (px + pw / 2, 40), (px + pw / 2, 34), C["ink"], lw=0.7)

    # Legend: implemented vs planned
    ax.plot([118.5, 124.5], [2.2, 2.2], color=C["ink"], lw=0.8)
    text(ax, 125.5, 2.2, "implemented", "small", va="center")
    ax.plot([140.0, 146.0], [2.2, 2.2], color=C["ink"], lw=0.8, linestyle=(0, (3, 2)))
    text(ax, 147.0, 2.2, "planned (phase 2)", "small", va="center")

    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"F1_workflow.{suffix}", dpi=600 if suffix == "png" else None)
    print(OUT / "F1_workflow.pdf")


if __name__ == "__main__":
    main()

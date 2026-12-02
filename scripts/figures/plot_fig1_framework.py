"""Figure 1: Single-pass decision and frozen crystal-graph fusion framework."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
import pandas as pd

from style import (
    DECISION_BLUE,
    DECISION_SKY,
    DECISION_SLATE,
    FUSION_CORAL,
    FUSION_RED,
    GNN_GREEN,
    GNN_SAGE,
    GNN_TEAL,
    INK,
    LLM_VIOLET,
    NEUTRAL_SLATE,
    OUT_BUILD,
    ROOT,
    SRC_DATA,
    W2_CM,
    apply_style,
    ensure_out_dirs,
    init_mpl,
    ps,
    soft_fill,
)
from fig1_icons import ensure_fig1_icons
from pptx_export import EditableFigureBridge

init_mpl()

WIDTH_MM = W2_CM * 10.0  # 183.0 mm
HEIGHT_MM = 74.0         # 7.40 cm (compact height)
ICON_DIR = ROOT / "figures" / "assets" / "fig1_icons"

CAPTION_NOTES = (
    "Figure 1: System architecture for materials property classification and screening. "
    "(a) A structured prompt pairs a chemical formula or unit-cell description with a binary property query and candidate labels (illustrated for NaCl metallicity, Yes | No, across Matbench Expt-is-metal, N = 4,921, and Glass, N = 5,680), while a 3D crystal graph G = (V, E) encodes periodic unit-cell sites, bonds, and bond angles when atomic coordinates are available (JARVIS MBJ, test N = 3,639, and JARVIS Spillage, test N = 2,287). "
    "(b) Unlike a generative decoding control (top dashed box) that decodes tokens sequentially until a stop symbol, a decision encoder (JevEmbed 0.6B, THIS-THAT 1.0 at 2B, or Decider 4B v3) maps the prompt representation h_dec to direct class logits in one forward pass. When 3D structures are available, a crystal GNN (AtomNet, ALIGNN, or CGTNet-R) extracts h_graph, and graph fusion (THIS-THAT + GNN) classifies concatenated embeddings (h_dec + h_graph) with both encoders kept frozen. "
    "(c) Post-hoc temperature scaling (z / T) converts raw probabilities P_raw into calibrated probabilities P_cal for standalone (dashed arrow) and fused (solid arrow) outputs, evaluated across accuracy (AUROC and paired CI), efficiency (per-material latency and training GPU h), and confidence (ECE and classification error on the 80% most confident candidates, Risk@80%)."
)


def _card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 0.75,
    ls: str = "-",
    radius: float = 1.8,
    zorder: float = 2.0,
) -> None:
    """Draw a rounded card container."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(box)


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = INK,
    lw: float = 0.90,
    ls: str = "-",
    zorder: float = 6.0,
    head_len: float = 3.1,
    head_w: float = 1.85,
) -> None:
    """Draw a clean straight vector flow arrow inside an axis."""
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle=f"-|>,head_length={head_len},head_width={head_w}",
        connectionstyle="arc3,rad=0.0",
        color=color,
        linewidth=lw,
        linestyle=ls,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _circle_cm(
    ax: plt.Axes,
    cx: float,
    cy: float,
    r_cm: float,
    w_cm: float,
    h_cm: float,
    facecolor,
    edgecolor,
    lw: float = 0.65,
    zorder: float = 6.0,
    sheen: bool = False,
) -> None:
    """Draw a geometrically true circle in 0..100 axis coordinates with optional highlight."""
    rx = 100.0 * r_cm / w_cm
    ry = 100.0 * r_cm / h_cm
    circ = Ellipse(
        (cx, cy),
        width=2.0 * rx,
        height=2.0 * ry,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(circ)
    if sheen:
        hl = Ellipse(
            (cx - 0.28 * rx, cy + 0.28 * ry),
            width=0.68 * rx,
            height=0.68 * ry,
            facecolor="#FFFFFF",
            edgecolor="none",
            alpha=0.52,
            zorder=zorder + 0.2,
        )
        ax.add_patch(hl)


def _draw_plus_node(
    ax: plt.Axes,
    cx: float,
    cy: float,
    r_cm: float,
    w_cm: float,
    h_cm: float,
    edgecolor,
    lw: float = 0.85,
) -> None:
    """Draw a crisp concat (+) node."""
    rx = 100.0 * r_cm / w_cm
    ry = 100.0 * r_cm / h_cm
    _circle_cm(ax, cx, cy, r_cm, w_cm, h_cm, "#FFFFFF", edgecolor, lw=lw, zorder=7.0, sheen=False)
    ax.add_line(Line2D([cx - rx * 0.50, cx + rx * 0.50], [cy, cy], color=edgecolor, lw=lw, zorder=8.0))
    ax.add_line(Line2D([cx, cx], [cy - ry * 0.50, cy + ry * 0.50], color=edgecolor, lw=lw, zorder=8.0))


def _draw_cross_badge(
    ax: plt.Axes,
    cx: float,
    cy: float,
    r_cm: float,
    w_cm: float,
    h_cm: float,
    color,
) -> None:
    """Draw a vector contrast (x) mark without glyph dependency."""
    rx = 100.0 * r_cm / w_cm
    ry = 100.0 * r_cm / h_cm
    _circle_cm(
        ax, cx, cy, r_cm, w_cm, h_cm, soft_fill(color, 0.16), ps.deep(color), lw=0.70, zorder=7.0
    )
    dx, dy = rx * 0.44, ry * 0.44
    ax.add_line(Line2D([cx - dx, cx + dx], [cy - dy, cy + dy], color=ps.deep(color), lw=0.85, zorder=8.0))
    ax.add_line(Line2D([cx - dx, cx + dx], [cy + dy, cy - dy], color=ps.deep(color), lw=0.85, zorder=8.0))


def _draw_unit_cell(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    w_cm: float,
    h_cm: float,
) -> None:
    """Draw a 3D crystal unit-cell wireframe with shaded atomic spheres in PRIS colors."""
    fx, fy = x0 + 0.08 * w, y0 + 0.08 * h
    fw, fh = 0.62 * w, 0.62 * h
    dx, dy = 0.25 * w, 0.22 * h

    f_pts = [(fx, fy), (fx + fw, fy), (fx + fw, fy + fh), (fx, fy + fh)]
    b_pts = [(px + dx, py + dy) for px, py in f_pts]

    back_hidden_col = soft_fill(NEUTRAL_SLATE, 0.52)
    back_vis_col = soft_fill(NEUTRAL_SLATE, 0.78)
    for i in range(4):
        j = (i + 1) % 4
        hidden = i in (0, 3)
        ax.add_line(
            Line2D(
                [b_pts[i][0], b_pts[j][0]],
                [b_pts[i][1], b_pts[j][1]],
                color=back_hidden_col if hidden else back_vis_col,
                lw=0.60 if hidden else 0.70,
                ls="--" if hidden else "-",
                zorder=3.0,
            )
        )
        ax.add_line(
            Line2D(
                [f_pts[i][0], b_pts[i][0]],
                [f_pts[i][1], b_pts[i][1]],
                color=back_hidden_col if i == 0 else INK,
                lw=0.60 if i == 0 else 0.72,
                ls="--" if i == 0 else "-",
                zorder=3.2,
            )
        )
        ax.add_line(
            Line2D(
                [f_pts[i][0], f_pts[j][0]],
                [f_pts[i][1], f_pts[j][1]],
                color=INK,
                lw=0.80,
                zorder=4.0,
            )
        )

    center = (fx + 0.5 * fw + 0.45 * dx, fy + 0.5 * fh + 0.45 * dy)
    for target in (f_pts[0], f_pts[1], f_pts[3], b_pts[2]):
        ax.add_line(
            Line2D(
                [center[0], target[0]],
                [center[1], target[1]],
                color=soft_fill(NEUTRAL_SLATE, 0.48),
                lw=0.60,
                zorder=3.5,
            )
        )

    atoms = [
        (b_pts[0][0], b_pts[0][1], 0.078, soft_fill(DECISION_BLUE, 0.55)),
        (b_pts[2][0], b_pts[2][1], 0.086, DECISION_BLUE),
        (f_pts[0][0], f_pts[0][1], 0.086, DECISION_BLUE),
        (f_pts[1][0], f_pts[1][1], 0.086, GNN_GREEN),
        (f_pts[3][0], f_pts[3][1], 0.086, GNN_GREEN),
        (center[0], center[1], 0.104, GNN_GREEN),
    ]
    for ax_x, ax_y, r_cm, col in atoms:
        _circle_cm(ax, ax_x, ax_y, r_cm, w_cm, h_cm, col, ps.deep(col), lw=0.55, zorder=6.0, sheen=True)


def _draw_crystal_graph(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    w_cm: float,
    h_cm: float,
) -> None:
    """Draw a periodic crystal graph G = (V, E) with edges and a bond-angle arc."""
    pts = [
        (x0 + 0.15 * w, y0 + 0.45 * h),
        (x0 + 0.48 * w, y0 + 0.78 * h),
        (x0 + 0.46 * w, y0 + 0.22 * h),
        (x0 + 0.85 * w, y0 + 0.62 * h),
        (x0 + 0.82 * w, y0 + 0.18 * h),
    ]
    for i, j in [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4)]:
        ax.add_line(
            Line2D(
                [pts[i][0], pts[j][0]],
                [pts[i][1], pts[j][1]],
                color=ps.deep(GNN_GREEN),
                lw=0.85,
                zorder=4.0,
            )
        )
    ax.add_line(
        Line2D([pts[3][0], pts[4][0]], [pts[3][1], pts[4][1]], color=soft_fill(GNN_GREEN, 0.60), lw=0.75, ls="--", zorder=3.8)
    )
    arc = Arc(
        pts[0],
        width=0.38 * w,
        height=0.54 * h,
        angle=0.0,
        theta1=-38.0,
        theta2=48.0,
        color=ps.deep(DECISION_BLUE),
        linewidth=1.0,
        zorder=5.0,
    )
    ax.add_patch(arc)

    node_cols = [DECISION_BLUE, GNN_GREEN, DECISION_BLUE, GNN_GREEN, soft_fill(DECISION_BLUE, 0.55)]
    for (px, py), col in zip(pts, node_cols):
        _circle_cm(ax, px, py, 0.090, w_cm, h_cm, col, ps.deep(col), lw=0.55, zorder=6.0, sheen=True)


def _draw_barcode(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    colors: Sequence[str],
    edgecolor,
    lw: float = 0.75,
) -> None:
    """Draw a segmented vector feature-embedding barcode."""
    _card(ax, x, y, w, h, "#FFFFFF", edgecolor, lw=lw, radius=0.8, zorder=4.0)
    n = len(colors)
    pad_x = 0.16 * w
    pad_y = 0.06 * h
    inner_h = h - 2.0 * pad_y
    gap = 0.025 * h
    seg_h = (inner_h - (n - 1) * gap) / n
    for idx, col in enumerate(colors):
        sy = y + h - pad_y - (idx + 1) * seg_h - idx * gap
        _card(ax, x + pad_x, sy, w - 2.0 * pad_x, seg_h, col, "none", lw=0.0, radius=0.3, zorder=5.0)


def _icon_dims_cm(icon_name: str, max_w_cm: float, max_h_cm: float) -> Tuple[Path, float, float]:
    """Compute exact 1:1 aspect-preserving physical icon dimensions in cm."""
    path = ICON_DIR / f"{icon_name}.png"
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w_cm / iw, max_h_cm / ih)
    return path, iw * scale, ih * scale


def _place_icon(
    ax: plt.Axes,
    bridge: EditableFigureBridge,
    icon_name: str,
    cx: float,
    cy: float,
    max_w_cm: float,
    max_h_cm: float,
    w_cm: float,
    h_cm: float,
    *,
    zorder: float = 5.0,
) -> Path:
    """Fit a transparent PNG badge icon into axis data space at exact 1:1 pixel aspect."""
    path, w_ic, h_ic = _icon_dims_cm(icon_name, max_w_cm, max_h_cm)
    dx = 100.0 * w_ic / w_cm
    dy = 100.0 * h_ic / h_cm
    bridge.add_axes_image(ax, path, cx - 0.5 * dx, cx + 0.5 * dx, cy - 0.5 * dy, cy + 0.5 * dy, zorder=zorder)
    return path


def _place_centered_icon_title(
    ax: plt.Axes,
    bridge: EditableFigureBridge,
    icon_name: str,
    box_cx: float,
    cy: float,
    title: str,
    max_w_cm: float,
    max_h_cm: float,
    w_cm: float,
    h_cm: float,
    *,
    fontsize: float = 8.0,
    color=INK,
    gap_cm: float = 0.15,
    zorder: float = 5.2,
) -> None:
    """Horizontally center an (icon + title) pair around ``box_cx`` in 0..100 axis coordinates."""
    path, w_ic, h_ic = _icon_dims_cm(icon_name, max_w_cm, max_h_cm)
    probe = ax.text(0.0, 0.0, title, fontsize=fontsize, fontfamily="Arial", alpha=0.0)
    bridge.fig.canvas.draw()
    renderer = bridge.fig.canvas.get_renderer()
    bb = probe.get_window_extent(renderer=renderer)
    probe.remove()
    w_txt_cm = (bb.width / bridge.fig.dpi) * 2.54

    total_w_cm = w_ic + gap_cm + w_txt_cm
    x_left_cm = (box_cx / 100.0) * w_cm - 0.5 * total_w_cm
    ic_cx = 100.0 * (x_left_cm + 0.5 * w_ic) / w_cm
    txt_x = 100.0 * (x_left_cm + w_ic + gap_cm) / w_cm
    dx = 100.0 * w_ic / w_cm
    dy = 100.0 * h_ic / h_cm
    bridge.add_axes_image(ax, path, ic_cx - 0.5 * dx, ic_cx + 0.5 * dx, cy - 0.5 * dy, cy + 0.5 * dy, zorder=zorder)
    bridge.add_axes_text(
        ax,
        txt_x,
        cy,
        title,
        fontsize=fontsize,
        color=color,
        ha="left",
        va="center",
        use_data=True,
    )


def build_figure1(
    save_individual: bool = True,
    target_prs=None,
    x_off_mm: float = 0.0,
    y_off_mm: float = 0.0,
    slide_header: Optional[str] = None,
) -> Tuple[plt.Figure, EditableFigureBridge, float, float]:
    """Build compact Figure 1 (183 x 74 mm) with centered modules, larger PRIS icons, and unshaded eval cards."""
    apply_style(dense=False)
    ensure_out_dirs(include_build=save_individual)
    ensure_fig1_icons()

    part = pd.read_csv(SRC_DATA / "si_fs1_partitions.csv").set_index("task")
    n_metal = int(part.loc["expt_is_metal", "total_n"])
    n_glass = int(part.loc["glass", "total_n"])
    n_mbj = int(part.loc["jarvis_mbj", "test_n"])
    n_sp = int(part.loc["jarvis_spillage", "test_n"])
    caption_notes = (
        CAPTION_NOTES.replace("N = 4,921", f"N = {n_metal:,}")
        .replace("N = 5,680", f"N = {n_glass:,}")
        .replace("N = 3,639", f"N = {n_mbj:,}")
        .replace("N = 2,287", f"N = {n_sp:,}")
    )

    w_cm = WIDTH_MM / 10.0   # 18.30 cm
    h_cm = HEIGHT_MM / 10.0  # 7.40 cm
    fig = ps.new_figure(w_cm, h_cm)
    bridge = EditableFigureBridge(fig, WIDTH_MM, HEIGHT_MM)

    ytop = 0.48
    panel_h = 6.68
    x_a, w_a = 0.36, 4.76
    x_b, w_b = 5.62, 7.82
    x_c, w_c = 13.94, 4.00

    ax_a = ps.add_axes_cm(fig, x_a, ytop, w_a, panel_h)
    ax_b = ps.add_axes_cm(fig, x_b, ytop, w_b, panel_h)
    ax_c = ps.add_axes_cm(fig, x_c, ytop, w_c, panel_h)

    for ax in (ax_a, ax_b, ax_c):
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(0.0, 100.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("off")

    labels = ps.panel_labels(
        fig,
        [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")],
        pad_x_cm=0.14,
        pad_y_cm=0.06,
    )
    bridge.track_panel_labels(labels)

    # ==================================================================
    # Panel a: Dual-branch material inputs
    # ==================================================================
    bridge.add_axes_text(
        ax_a, 1.0, 96.2, "Dual-branch material inputs",
        fontsize=8.5, color=INK, ha="left", va="center", use_data=True,
    )
    ax_a.add_line(Line2D([1.0, 98.5], [91.6, 91.6], color=INK, lw=0.60, zorder=3.0))

    # Top card: Structured prompt (concrete prompt example, centered)
    _card(
        ax_a, 1.5, 48.0, 97.0, 39.8,
        soft_fill(DECISION_BLUE, 0.12), ps.deep(DECISION_BLUE), lw=0.80, radius=2.0,
    )
    _place_centered_icon_title(
        ax_a,
        bridge,
        "icon_prompt",
        50.0,
        80.2,
        "Structured prompt",
        0.54,
        0.58,
        w_a,
        panel_h,
        fontsize=8.0,
        color=ps.deep(DECISION_BLUE),
        gap_cm=0.15,
    )

    _card(ax_a, 5.8, 64.2, 88.4, 9.2, "#FFFFFF", ps.deep(DECISION_BLUE), lw=0.60, radius=1.2, zorder=4.0)
    bridge.add_axes_text(
        ax_a, 50.0, 68.8, "Input: NaCl (formula / cell)",
        fontsize=7.0, color=INK, ha="center", va="center", use_data=True,
    )

    _card(
        ax_a, 5.8, 52.0, 88.4, 9.2,
        soft_fill(DECISION_BLUE, 0.20), ps.deep(DECISION_BLUE), lw=0.60, radius=1.2, zorder=4.0,
    )
    bridge.add_axes_text(
        ax_a, 50.0, 56.6, "Query: Metallic?  →  [ Yes | No ]",
        fontsize=7.0, color=ps.deep(DECISION_BLUE), ha="center", va="center", use_data=True,
    )

    # Bottom card: Crystal graph G = (V, E) (compact, centered, no C1 count row)
    _card(
        ax_a, 1.5, 2.5, 97.0, 41.5,
        soft_fill(GNN_GREEN, 0.12), ps.deep(GNN_GREEN), lw=0.80, radius=2.0,
    )
    _place_centered_icon_title(
        ax_a,
        bridge,
        "icon_crystal_graph",
        50.0,
        36.8,
        "Crystal graph G = (V, E)",
        0.68,
        0.50,
        w_a,
        panel_h,
        fontsize=7.5,
        color=ps.deep(GNN_GREEN),
        gap_cm=0.14,
    )
    _card(ax_a, 5.8, 6.0, 88.4, 23.8, "#FFFFFF", ps.deep(GNN_GREEN), lw=0.55, radius=1.4, zorder=2.5)
    _draw_unit_cell(ax_a, 8.6, 7.2, 33.8, 21.2, w_a, panel_h)
    _arrow(ax_a, 44.8, 17.8, 53.6, 17.8, color=ps.deep(GNN_GREEN), lw=0.95)
    _draw_crystal_graph(ax_a, 56.2, 7.2, 35.0, 21.2, w_a, panel_h)

    # ==================================================================
    # Panel b: Single-pass decision & frozen graph fusion
    # ==================================================================
    bridge.add_axes_text(
        ax_b, 1.0, 96.2, "Single-pass decision & frozen graph fusion",
        fontsize=8.5, color=INK, ha="left", va="center", use_data=True,
    )
    ax_b.add_line(Line2D([1.0, 98.5], [91.6, 91.6], color=INK, lw=0.60, zorder=3.0))

    # Tier 1: Generative LLM contrast strip (aligned top y = 87.8)
    _card(
        ax_b, 1.5, 75.5, 97.0, 12.3,
        soft_fill(LLM_VIOLET, 0.10), ps.deep(LLM_VIOLET), lw=0.70, ls="--", radius=1.6,
    )
    _place_centered_icon_title(
        ax_b,
        bridge,
        "icon_llm_badge",
        28.5,
        81.65,
        "Generative decoding",
        0.42,
        0.52,
        w_b,
        panel_h,
        fontsize=7.5,
        color=ps.deep(LLM_VIOLET),
        gap_cm=0.14,
    )
    tok_xs = [57.5, 69.0, 80.5]
    for idx, tx in enumerate(tok_xs):
        _card(ax_b, tx, 77.9, 7.2, 7.5, "#FFFFFF", ps.deep(LLM_VIOLET), lw=0.65, radius=0.8, zorder=4.0)
        ax_b.add_line(Line2D([tx + 1.5, tx + 5.7], [82.9, 82.9], color=LLM_VIOLET, lw=1.05, zorder=5.0))
        ax_b.add_line(Line2D([tx + 1.5, tx + 4.5], [80.4, 80.4], color=soft_fill(LLM_VIOLET, 0.55), lw=0.90, zorder=5.0))
        if idx < 2:
            _arrow(ax_b, tx + 7.6, 81.65, tx + 11.0, 81.65, color=ps.deep(LLM_VIOLET), lw=0.80, head_len=2.5, head_w=1.55)
    _arrow(ax_b, 88.1, 81.65, 91.1, 81.65, color=ps.deep(LLM_VIOLET), lw=0.80, head_len=2.5, head_w=1.55)
    _draw_cross_badge(ax_b, 93.9, 81.65, 0.17, w_b, panel_h, FUSION_RED)

    # Tier 2 Left: Decision encoder (y = 43.8..71.2, h = 27.4)
    _card(
        ax_b, 1.5, 43.8, 47.4, 27.4,
        soft_fill(DECISION_BLUE, 0.12), ps.deep(DECISION_BLUE), lw=0.85, radius=2.0,
    )
    _place_centered_icon_title(
        ax_b,
        bridge,
        "icon_decision_encoder",
        25.2,
        64.0,
        "Decision encoder",
        0.78,
        0.62,
        w_b,
        panel_h,
        fontsize=8.0,
        color=ps.deep(DECISION_BLUE),
        gap_cm=0.14,
    )
    bridge.add_axes_text(
        ax_b, 25.2, 54.0, "JevEmbed 0.6B · Decider 4B v3",
        fontsize=7.0, color=INK, ha="center", va="center", use_data=True,
    )
    bridge.add_axes_text(
        ax_b, 25.2, 48.0, "THIS-THAT 1.0 (2B)",
        fontsize=7.0, color=ps.deep(DECISION_BLUE), ha="center", va="center", use_data=True,
    )

    # h_dec barcode centered at x = 55.2
    _arrow(ax_b, 49.3, 56.2, 52.4, 56.2, color=ps.deep(DECISION_BLUE), lw=0.95, head_len=2.6, head_w=1.6)
    h_dec_cols = [
        soft_fill(DECISION_BLUE, 0.45),
        DECISION_BLUE,
        ps.deep(DECISION_BLUE),
        DECISION_BLUE,
        soft_fill(DECISION_BLUE, 0.55),
        ps.deep(DECISION_BLUE),
    ]
    _draw_barcode(ax_b, 52.8, 46.2, 4.8, 19.6, h_dec_cols, ps.deep(DECISION_BLUE), lw=0.75)
    bridge.add_subscript_axes_text(
        ax_b, 55.2, 70.0, "h", "dec",
        base_pt=8.0, sub_pt=7.0, color=ps.deep(DECISION_BLUE), base_italic=True, ha="center", va="center", use_data=True,
    )

    # Tier 2 Right: Direct logits (EXACT SAME y = 43.8..71.2, h = 27.4 as Decision encoder!)
    _arrow(ax_b, 58.0, 56.2, 68.0, 56.2, color=ps.deep(DECISION_BLUE), lw=0.95)
    _card(
        ax_b, 68.4, 43.8, 30.1, 27.4,
        soft_fill(DECISION_BLUE, 0.12), ps.deep(DECISION_BLUE), lw=0.85, radius=2.0,
    )
    bridge.add_axes_text(
        ax_b, 83.45, 65.8, "Direct logits",
        fontsize=8.0, color=ps.deep(DECISION_BLUE), ha="center", va="center", use_data=True,
    )
    _place_icon(ax_b, bridge, "icon_direct_logits", 83.45, 56.2, 0.96, 0.62, w_b, panel_h, zorder=5.2)
    bridge.add_axes_text(
        ax_b, 83.45, 47.4, "One forward pass",
        fontsize=7.0, color=INK, ha="center", va="center", use_data=True,
    )

    # Restored center corridor badge: Frozen encoders (connecting upper & lower encoders cleanly without crossing text)
    ax_b.add_line(
        Line2D([21.5, 21.5], [41.4, 43.8], color=NEUTRAL_SLATE, lw=0.80, ls="--", zorder=3.0)
    )
    ax_b.add_line(
        Line2D([21.5, 21.5], [29.9, 32.3], color=NEUTRAL_SLATE, lw=0.80, ls="--", zorder=3.0)
    )
    _card(
        ax_b, 5.5, 32.3, 32.0, 9.1,
        "#FFFFFF", ps.deep(NEUTRAL_SLATE), lw=0.70, radius=1.5, zorder=5.0,
    )
    _place_centered_icon_title(
        ax_b,
        bridge,
        "icon_frozen_lock",
        21.5,
        36.85,
        "Frozen encoders",
        0.36,
        0.46,
        w_b,
        panel_h,
        fontsize=7.0,
        color=ps.deep(NEUTRAL_SLATE),
        gap_cm=0.11,
        zorder=6.0,
    )

    # Tier 3 Left: Crystal GNN (y = 2.5..29.9, h = 27.4)
    _card(
        ax_b, 1.5, 2.5, 39.8, 27.4,
        soft_fill(GNN_GREEN, 0.12), ps.deep(GNN_GREEN), lw=0.85, radius=2.0,
    )
    _place_centered_icon_title(
        ax_b,
        bridge,
        "icon_gnn_encoder",
        21.4,
        22.8,
        "Crystal GNN",
        0.68,
        0.60,
        w_b,
        panel_h,
        fontsize=8.0,
        color=ps.deep(GNN_GREEN),
        gap_cm=0.13,
    )
    bridge.add_axes_text(
        ax_b, 21.4, 12.8, "AtomNet · ALIGNN",
        fontsize=7.0, color=INK, ha="center", va="center", use_data=True,
    )
    bridge.add_axes_text(
        ax_b, 21.4, 6.8, "CGTNet-R",
        fontsize=7.0, color=ps.deep(GNN_GREEN), ha="center", va="center", use_data=True,
    )

    # h_graph barcode centered at x = 46.8
    _arrow(ax_b, 41.7, 17.8, 44.1, 17.8, color=ps.deep(GNN_GREEN), lw=0.95, head_len=2.5, head_w=1.55)
    h_gnn_cols = [
        soft_fill(GNN_GREEN, 0.50),
        GNN_GREEN,
        ps.deep(GNN_GREEN),
        GNN_GREEN,
        soft_fill(GNN_GREEN, 0.58),
        GNN_GREEN,
    ]
    _draw_barcode(ax_b, 44.5, 9.4, 4.6, 17.2, h_gnn_cols, ps.deep(GNN_GREEN), lw=0.75)
    bridge.add_subscript_axes_text(
        ax_b, 46.8, 4.6, "h", "graph",
        base_pt=8.0, sub_pt=7.0, color=ps.deep(GNN_GREEN), base_italic=True, ha="center", va="center", use_data=True,
    )

    # (+) concat hub centered at x = 55.2 directly below h_dec
    _draw_plus_node(ax_b, 55.2, 17.8, 0.19, w_b, panel_h, ps.deep(FUSION_RED), lw=0.90)
    _arrow(ax_b, 49.5, 17.8, 52.4, 17.8, color=ps.deep(GNN_GREEN), lw=0.95, head_len=2.5, head_w=1.55)
    _arrow(ax_b, 55.2, 45.8, 55.2, 21.4, color=ps.deep(DECISION_BLUE), lw=0.95)

    # Concatenated dual-color barcode [h_dec | h_graph]
    _arrow(ax_b, 58.0, 17.8, 60.2, 17.8, color=ps.deep(FUSION_RED), lw=1.00, head_len=2.5, head_w=1.55)
    concat_cols = [
        soft_fill(DECISION_BLUE, 0.50),
        DECISION_BLUE,
        ps.deep(DECISION_BLUE),
        soft_fill(GNN_GREEN, 0.55),
        GNN_GREEN,
        ps.deep(GNN_GREEN),
    ]
    _draw_barcode(ax_b, 60.6, 8.0, 4.6, 19.6, concat_cols, ps.deep(FUSION_RED), lw=0.85)

    # Tier 3 Right: Graph fusion (EXACT SAME x = 68.4, w = 30.1 as Direct logits & y = 2.5..29.9 as Crystal GNN!)
    _arrow(ax_b, 65.6, 17.8, 68.0, 17.8, color=ps.deep(FUSION_RED), lw=1.00, head_len=2.5, head_w=1.55)
    _card(
        ax_b, 68.4, 2.5, 30.1, 27.4,
        soft_fill(FUSION_RED, 0.12), ps.deep(FUSION_RED), lw=0.85, radius=2.0,
    )
    bridge.add_axes_text(
        ax_b, 83.45, 24.6, "Graph fusion",
        fontsize=8.0, color=ps.deep(FUSION_RED), ha="center", va="center", use_data=True,
    )
    _place_icon(ax_b, bridge, "icon_linear_fusion", 83.45, 14.9, 1.06, 0.62, w_b, panel_h, zorder=5.2)
    bridge.add_axes_text(
        ax_b, 83.45, 6.2, "THIS-THAT + GNN",
        fontsize=7.0, color=INK, ha="center", va="center", use_data=True,
    )

    # ==================================================================
    # Panel c: Calibration & screening
    # ==================================================================
    bridge.add_axes_text(
        ax_c, 1.0, 96.2, "Calibration & screening",
        fontsize=8.5, color=INK, ha="left", va="center", use_data=True,
    )
    ax_c.add_line(Line2D([1.0, 98.5], [91.6, 91.6], color=INK, lw=0.60, zorder=3.0))

    # Top card: Calibration (z / T) (compressed height y = 62.2..87.8, h = 25.6, unified DECISION_BLUE tint)
    _card(
        ax_c, 1.5, 62.2, 97.0, 25.6,
        soft_fill(DECISION_BLUE, 0.12), ps.deep(DECISION_BLUE), lw=0.80, radius=2.0,
    )
    _place_centered_icon_title(
        ax_c,
        bridge,
        "icon_temp_scale",
        50.0,
        82.0,
        "Calibration (z / T)",
        0.46,
        0.46,
        w_c,
        panel_h,
        fontsize=8.0,
        color=ps.deep(DECISION_BLUE),
        gap_cm=0.14,
    )

    ax_c.add_line(Line2D([9.0, 35.0], [69.4, 69.4], color=INK, lw=0.60, zorder=4.0))
    ax_c.add_patch(Rectangle((12.5, 69.4), 7.2, 7.6, facecolor=soft_fill(DECISION_BLUE, 0.80), edgecolor="none", lw=0.0, zorder=4.5))
    ax_c.add_patch(Rectangle((23.5, 69.4), 7.2, 1.9, facecolor=soft_fill(DECISION_BLUE, 0.45), edgecolor="none", lw=0.0, zorder=4.5))
    bridge.add_subscript_axes_text(
        ax_c, 22.0, 65.4, "P", "raw",
        base_pt=7.5, sub_pt=7.0, color=ps.deep(DECISION_BLUE), base_italic=True, ha="center", va="center", use_data=True,
    )

    _arrow(ax_c, 39.0, 73.0, 61.0, 73.0, color=ps.deep(DECISION_BLUE), lw=0.95)

    ax_c.add_line(Line2D([65.0, 91.0], [69.4, 69.4], color=INK, lw=0.60, zorder=4.0))
    ax_c.add_patch(Rectangle((68.5, 69.4), 7.2, 6.0, facecolor=soft_fill(GNN_GREEN, 0.80), edgecolor="none", lw=0.0, zorder=4.5))
    ax_c.add_patch(Rectangle((79.5, 69.4), 7.2, 3.6, facecolor=soft_fill(GNN_GREEN, 0.45), edgecolor="none", lw=0.0, zorder=4.5))
    bridge.add_subscript_axes_text(
        ax_c, 78.0, 65.4, "P", "cal",
        base_pt=7.5, sub_pt=7.0, color=ps.deep(GNN_GREEN), base_italic=True, ha="center", va="center", use_data=True,
    )

    _arrow(ax_c, 50.0, 61.4, 50.0, 56.4, color=INK, lw=0.95)

    # Three stacked UNSHADED evaluation cards (Accuracy = 1, Efficiency = 2, Confidence = 3)
    eval_specs = [
        (39.3, "Accuracy", "AUROC & paired CI", DECISION_BLUE, "roc"),
        (20.9, "Efficiency", "Latency & GPU·h", GNN_GREEN, "pareto"),
        (2.5, "Confidence", "ECE & Risk@80%", FUSION_RED, "risk"),
    ]
    for cy, title_txt, sub_txt, accent_col, icon_kind in eval_specs:
        _card(
            ax_c, 1.5, cy, 97.0, 15.8,
            "#FFFFFF", INK, lw=0.60, radius=1.4, zorder=2.5,
        )
        # Original-style left colored accent bar
        _card(
            ax_c, 2.0, cy + 0.9, 2.3, 14.0,
            accent_col, "none", lw=0.0, radius=0.6, zorder=3.2,
        )
        ix0, iy0, iw, ih = 7.4, cy + 2.5, 20.6, 10.8
        _card(
            ax_c, ix0 - 0.6, iy0 - 0.5, iw + 1.2, ih + 1.0,
            "#FFFFFF", ps.deep(NEUTRAL_SLATE), lw=0.45, radius=0.7, zorder=3.5,
        )
        ax_c.add_line(
            Line2D(
                [ix0 + 1.2, ix0 + 1.2, ix0 + iw - 1.0],
                [iy0 + ih - 0.8, iy0 + 1.0, iy0 + 1.0],
                color=INK, lw=0.60, zorder=4.2,
            )
        )
        if icon_kind == "roc":
            ax_c.add_line(
                Line2D(
                    [ix0 + 1.2, ix0 + iw - 1.2], [iy0 + 1.0, iy0 + ih - 0.9],
                    color=soft_fill(NEUTRAL_SLATE, 0.55), lw=0.45, ls="--", zorder=4.3,
                )
            )
            ax_c.add_line(
                Line2D(
                    [ix0 + 1.2, ix0 + 4.8, ix0 + 11.0, ix0 + iw - 1.2],
                    [iy0 + 1.0, iy0 + 6.2, iy0 + 8.6, iy0 + ih - 0.9],
                    color=DECISION_BLUE, lw=0.85, zorder=4.6,
                )
            )
            ax_c.add_line(
                Line2D(
                    [ix0 + 1.2, ix0 + 3.4, ix0 + 8.2, ix0 + iw - 1.2],
                    [iy0 + 1.0, iy0 + 7.9, iy0 + 9.4, iy0 + ih - 0.9],
                    color=GNN_GREEN, lw=0.95, zorder=4.8,
                )
            )
        elif icon_kind == "pareto":
            _circle_cm(ax_c, ix0 + 5.0, iy0 + 3.6, 0.052, w_c, panel_h, DECISION_BLUE, ps.deep(DECISION_BLUE), lw=0.45, zorder=5.0)
            _circle_cm(ax_c, ix0 + 10.5, iy0 + 6.2, 0.068, w_c, panel_h, GNN_GREEN, ps.deep(GNN_GREEN), lw=0.45, zorder=5.0)
            _circle_cm(ax_c, ix0 + 15.4, iy0 + 8.4, 0.078, w_c, panel_h, FUSION_RED, ps.deep(FUSION_RED), lw=0.45, zorder=5.2)
            ax_c.add_line(
                Line2D(
                    [ix0 + 5.0, ix0 + 10.5, ix0 + 15.4],
                    [iy0 + 3.6, iy0 + 6.2, iy0 + 8.4],
                    color=soft_fill(NEUTRAL_SLATE, 0.55), lw=0.50, ls="--", zorder=4.5,
                )
            )
        else:
            ax_c.add_line(
                Line2D(
                    [ix0 + 2.2, ix0 + 8.8, ix0 + 17.2],
                    [iy0 + 3.4, iy0 + 5.8, iy0 + 9.0],
                    color=DECISION_BLUE, lw=0.85, zorder=4.6,
                )
            )
            ax_c.add_line(
                Line2D(
                    [ix0 + 2.2, ix0 + 8.8, ix0 + 17.2],
                    [iy0 + 2.0, iy0 + 3.8, iy0 + 7.5],
                    color=GNN_GREEN, lw=0.95, zorder=4.8,
                )
            )
            ax_c.add_line(
                Line2D(
                    [ix0 + 13.5, ix0 + 13.5], [iy0 + 1.0, iy0 + ih - 0.9],
                    color=NEUTRAL_SLATE, lw=0.45, ls=":", zorder=4.3,
                )
            )

        bridge.add_axes_text(
            ax_c, 64.0, cy + 10.6, title_txt,
            fontsize=7.8, color=ps.deep(accent_col), ha="center", va="center", use_data=True,
        )
        bridge.add_axes_text(
            ax_c, 64.0, cy + 4.8, sub_txt,
            fontsize=7.0, color=INK, ha="center", va="center", use_data=True,
        )

    # ==================================================================
    # Inter-panel flow arrows in the 5.0 mm gutters
    # ==================================================================
    def _fig_xy(x_cm: float, y_panel_data: float) -> Tuple[float, float]:
        y_top_cm = ytop + (1.0 - y_panel_data / 100.0) * panel_h
        return x_cm / w_cm, 1.0 - (y_top_cm / h_cm)

    def _fig_arrow(p0: Tuple[float, float], p1: Tuple[float, float], color: str, lw: float = 1.05, ls: str = "-") -> None:
        arr = FancyArrowPatch(
            p0,
            p1,
            transform=fig.transFigure,
            arrowstyle="-|>,head_length=3.6,head_width=2.0",
            color=color,
            linewidth=lw,
            linestyle=ls,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=9.0,
        )
        fig.add_artist(arr)

    gx_ab0, gx_ab1 = x_a + w_a + 0.04, x_b - 0.04
    _fig_arrow(_fig_xy(gx_ab0, 57.5), _fig_xy(gx_ab1, 57.5), ps.deep(DECISION_BLUE), lw=1.10)
    _fig_arrow(_fig_xy(gx_ab0, 17.8), _fig_xy(gx_ab1, 17.8), ps.deep(GNN_GREEN), lw=1.10)

    gx_bc0, gx_bc1 = x_b + w_b + 0.04, x_c - 0.04
    gx_lane_b = gx_bc0 + 0.12
    gx_lane_r = gx_bc0 + 0.24

    b0 = _fig_xy(gx_bc0, 57.5)
    b1 = _fig_xy(gx_lane_b, 57.5)
    b2 = _fig_xy(gx_lane_b, 77.5)
    b3 = _fig_xy(gx_bc1, 77.5)
    fig.add_artist(
        Line2D(
            [b0[0], b1[0], b2[0]],
            [b0[1], b1[1], b2[1]],
            transform=fig.transFigure,
            color=ps.deep(DECISION_BLUE),
            lw=0.95,
            ls="--",
            solid_joinstyle="round",
            zorder=8.4,
        )
    )
    _fig_arrow(b2, b3, ps.deep(DECISION_BLUE), lw=0.95, ls="--")

    r0 = _fig_xy(gx_bc0, 17.8)
    r1 = _fig_xy(gx_lane_r, 17.8)
    r2 = _fig_xy(gx_lane_r, 68.8)
    r3 = _fig_xy(gx_bc1, 68.8)
    fig.add_artist(
        Line2D(
            [r0[0], r1[0], r2[0]],
            [r0[1], r1[1], r2[1]],
            transform=fig.transFigure,
            color=ps.deep(FUSION_RED),
            lw=1.10,
            solid_joinstyle="round",
            zorder=8.6,
        )
    )
    _fig_arrow(r2, r3, ps.deep(FUSION_RED), lw=1.10)

    panel_exemptions = [
        {
            "panels": ["a", "b", "c"],
            "checks": ["panel-width"],
            "reason": "Pipeline schematic panels carry intentionally unequal widths proportional to workflow stages.",
        }
    ]
    if save_individual:
        OUT_BUILD.mkdir(parents=True, exist_ok=True)
        problems = ps.report_text_problems(
            fig,
            panel_letters=["a", "b", "c"],
            floor=ps.FONT["floor"],
            inset_floor=ps.FONT["inset_tick"],
        )
        ps.check_alignment(
            fig,
            axes=[ax_a, ax_b, ax_c],
            panel_ids=["a", "b", "c"],
            row_groups=[["a", "b", "c"]],
            exemptions=panel_exemptions,
            require_panel_labels=True,
            tolerance_pt=1.5,
            json_out=OUT_BUILD / "fig1.alignment.json",
        )
        ps.save_figure(
            fig,
            OUT_BUILD / "fig1",
            formats=("pdf", "svg", "png"),
            png_dpi=400,
            title="Figure 1: Single-pass decision and frozen graph fusion",
        )
        audit = ps.audit_exported(OUT_BUILD / "fig1.pdf", min_pt=6.0, overlay=True, strict=False, quiet=False)
        print("FIG1 PROBLEMS:", problems, "AUDIT:", audit)
    else:
        ps.check_alignment(
            fig,
            axes=[ax_a, ax_b, ax_c],
            panel_ids=["a", "b", "c"],
            row_groups=[["a", "b", "c"]],
            exemptions=panel_exemptions,
            require_panel_labels=True,
            tolerance_pt=1.5,
        )

    if target_prs is not None:
        bridge.add_editable_slide(
            target_prs,
            caption_notes,
            x_off_mm=x_off_mm,
            y_off_mm=y_off_mm,
            slide_header=slide_header,
        )
    return fig, bridge, WIDTH_MM, HEIGHT_MM


if __name__ == "__main__":
    f, _, _, _ = build_figure1(save_individual=True)
    plt.close(f)

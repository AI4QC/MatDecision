"""Shared publication style locking the strict 5-color priority palette (C1..C4 + Grey)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
SRC_DATA = ROOT / "figures" / "source_data"
OUT_PDF = ROOT / "figures" / "pdf"
OUT_PPTX = ROOT / "figures" / "pptx"
OUT_SVG = ROOT / "figures" / "svg"
OUT_PNG = ROOT / "figures" / "png"
OUT_BUILD = ROOT / "scratch" / "paper_figures_build"

SKILL_SCRIPTS = Path("/Users/hiuyuting/.gemini/config/skills/paper-figures/scripts")
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

import paper_style as ps  # noqa: E402

# House page geometry: double-column width 18.3 cm = 183.0 mm
FULL_MM = ps.W2_CM * 10.0
W2_CM = ps.W2_CM
W1_CM = ps.W1_CM
CM = ps.CM

# =============================================================================
# USER COLOR CONFIGURATION (Priority 1 -> 2 -> 3 -> 4 + Neutral Grey)
# -----------------------------------------------------------------------------
# How to customize colors:
#   Option A (Edit here): Change the 5 hex strings in USER_COLORS below.
#   Option B (CLI flags): Pass --c1 / --c2 / --c3 / --c4 / --grey to
#       run_all_main_figures.py, build_combined_deck.py, or build_si_deck.py.
#   Option C (Env vars):  Export MATDEC_COLOR_1 .. MATDEC_COLOR_4, MATDEC_COLOR_GREY.
#
# Priority rule: Every figure and subfigure with k chromatic series uses
# exact prefix {COLOR_1, ..., COLOR_k}, plus COLOR_GREY for reference baselines.
# =============================================================================
USER_COLORS: Dict[str, str] = {
    "COLOR_1": "#306778",     # Priority 1 (default: Deep Blue)
    "COLOR_2": "#F37C61",     # Priority 2 (default: Forest Teal-Green)
    "COLOR_3": "#89BDC9",     # Priority 3 (default: Coral Red)
    "COLOR_4": "#E3BC9E",     # Priority 4 (default: Amethyst Violet)
    "COLOR_GREY": "#6EA7A4",  # Neutral Grey (baselines & reference elements)
}
BAR_FILL_WEIGHT: float = float(os.environ.get("MATDEC_BAR_WEIGHT", "0.80"))

def _resolve_color(key: str) -> str:
    """Resolve a palette color from MATDEC_<key> env var or USER_COLORS[key]."""
    raw = os.environ.get(f"MATDEC_{key}", USER_COLORS[key]).strip()
    if len(raw) in (3, 6) and all(ch in "0123456789abcdefABCDEF" for ch in raw):
        raw = f"#{raw}"
    mcolors.to_rgb(raw)  # Validate color string early with a clear ValueError if invalid
    return mcolors.to_hex(raw).upper()


COLOR_1: str = _resolve_color("COLOR_1")
COLOR_2: str = _resolve_color("COLOR_2")
COLOR_3: str = _resolve_color("COLOR_3")
COLOR_4: str = _resolve_color("COLOR_4")
COLOR_GREY: str = _resolve_color("COLOR_GREY")

CHROMATIC_PRIORITY: Tuple[str, str, str, str] = (COLOR_1, COLOR_2, COLOR_3, COLOR_4)

# Confusion-matrix single-color opacity ramp (0% value = 100% transparent / #FFFFFF,
# 100% value = 0% transparent / solid CM_BASE_COLOR). Tracks COLOR_1 automatically.
CM_BASE_COLOR: str = os.environ.get("MATDEC_CM_COLOR", COLOR_1).strip()
if len(CM_BASE_COLOR) in (3, 6) and all(ch in "0123456789abcdefABCDEF" for ch in CM_BASE_COLOR):
    CM_BASE_COLOR = f"#{CM_BASE_COLOR}"
mcolors.to_rgb(CM_BASE_COLOR)
CM_BASE_COLOR = mcolors.to_hex(CM_BASE_COLOR).upper()


def cm_alpha_hex(base_color: str, pct: float) -> str:
    """Map value pct in [0, 100] to base_color with opacity = pct/100 over white (#FFFFFF)."""
    alpha = max(0.0, min(1.0, float(pct) / 100.0))
    r, g, b = mcolors.to_rgb(base_color)
    comp = ((1.0 - alpha) + alpha * r, (1.0 - alpha) + alpha * g, (1.0 - alpha) + alpha * b)
    return mcolors.to_hex(comp)


def current_palette() -> Dict[str, str]:
    """Return active 5-color palette mapping."""
    return {
        "COLOR_1": COLOR_1,
        "COLOR_2": COLOR_2,
        "COLOR_3": COLOR_3,
        "COLOR_4": COLOR_4,
        "COLOR_GREY": COLOR_GREY,
    }

# Role aliases mapped strictly to the 5 colors (zero secondary sub-shades)
DECISION_BLUE = COLOR_1
DECISION_SLATE = COLOR_1
DECISION_SKY = COLOR_1
GNN_GREEN = COLOR_2
GNN_TEAL = COLOR_2
GNN_SAGE = COLOR_2
FUSION_RED = COLOR_3
FUSION_ROSE = COLOR_3
FUSION_CORAL = COLOR_3
LLM_VIOLET = COLOR_4
LLM_PLUM = COLOR_4

NEUTRAL_SLATE = COLOR_GREY
BASELINE_DARK = COLOR_GREY
BASELINE_GREY = COLOR_GREY

# Priority 1 -> 2 -> 3 -> 4 assignments for multi-series panels
SPLIT_TRAIN = COLOR_1
SPLIT_VAL = COLOR_2
SPLIT_CAL = COLOR_3
SPLIT_TEST = COLOR_4

TASK_MBJ = COLOR_1
TASK_SPILL = COLOR_2

INK = ps.INK
INK_2 = ps.INK_2
TEXT_2 = ps.TEXT_2
TEXT_3 = ps.TEXT_3
RULE = ps.RULE
REF_GREY = ps.REF
LEGEND_FRAME = ps.LEGEND_FRAME
ZEBRA = ps.ZEBRA

# Semantic aliases for paired reference comparisons (Priority 1 & Priority 2)
REF_TEXT_COLOR = COLOR_1
REF_GNN_COLOR = COLOR_2

FONT_SIZES: Dict[str, float] = {
    "panel": ps.FONT["panel"],               # 10.0 pt
    "axis_label": ps.FONT["label"],          # 9.0 pt
    "title": ps.FONT["base"],                # 8.5 pt
    "legend": ps.FONT["legend"],             # 8.0 pt
    "legend_dense": ps.FONT["legend_dense"], # 7.5 pt
    "tick": ps.FONT["tick"],                 # 8.0 pt
    "annotation": ps.FONT["annotation"],     # 7.5 pt
    "body": ps.FONT["floor"],                # 7.0 pt
    "small": ps.FONT["inset_label"],         # 7.0 pt
    "inset_tick": ps.FONT["inset_tick"],     # 6.5 pt
    "micro": ps.FONT["floor"],               # 7.0 pt
}

# Canonical 4-family + Grey styles (distinguished within a family by marker & linestyle)
MODEL_STYLE: Dict[str, Dict[str, Any]] = {
    "Decider 4B v3": {
        "color": COLOR_1,
        "marker": "s",
        "ls": "-",
        "lw": 1.40,
        "ms": 4.8,
        "zorder": 6,
    },
    "THIS-THAT 1.0": {
        "color": COLOR_2,
        "marker": "o",
        "ls": "-",
        "lw": 1.35,
        "ms": 4.8,
        "zorder": 6,
    },
    "JevEmbed 0.6B": {
        "color": COLOR_3,
        "marker": "^",
        "ls": "--",
        "lw": 1.30,
        "ms": 4.8,
        "zorder": 5,
    },
    "THIS-THAT 1.0 (C1)": {
        "color": COLOR_1,
        "marker": "o",
        "ls": "-",
        "lw": 1.40,
        "ms": 4.8,
        "zorder": 6,
    },
    "THIS-THAT C1": {
        "color": COLOR_1,
        "marker": "o",
        "ls": "-",
        "lw": 1.40,
        "ms": 4.8,
        "zorder": 6,
    },
    "Qwen generation C1": {
        "color": COLOR_4,
        "marker": "^",
        "ls": "--",
        "lw": 1.20,
        "ms": 4.6,
        "zorder": 4,
    },
    "Qwen 1-tok. C1": {
        "color": COLOR_4,
        "marker": "^",
        "ls": "--",
        "lw": 1.20,
        "ms": 4.6,
        "zorder": 4,
    },
    "Qwen unconst. gen. C1": {
        "color": COLOR_4,
        "marker": "^",
        "ls": "-.",
        "lw": 1.20,
        "ms": 4.6,
        "zorder": 4,
    },
    "Qwen gen. (unconstr.)": {
        "color": COLOR_4,
        "marker": "^",
        "ls": "-.",
        "lw": 1.20,
        "ms": 4.6,
        "zorder": 4,
    },
    "Qwen classifier C1": {
        "color": COLOR_4,
        "marker": "v",
        "ls": ":",
        "lw": 1.20,
        "ms": 4.6,
        "zorder": 4,
    },
    "Roost": {
        "color": COLOR_GREY,
        "marker": "d",
        "ls": "--",
        "lw": 1.15,
        "ms": 4.4,
        "zorder": 3,
    },
    "LightGBM": {
        "color": COLOR_GREY,
        "marker": "+",
        "ls": ":",
        "lw": 1.20,
        "ms": 5.2,
        "zorder": 3,
    },
    "AtomNet": {
        "color": COLOR_2,
        "marker": "D",
        "ls": "-",
        "lw": 1.25,
        "ms": 4.6,
        "zorder": 5,
    },
    "ALIGNN": {
        "color": COLOR_2,
        "marker": "s",
        "ls": "--",
        "lw": 1.20,
        "ms": 4.5,
        "zorder": 4,
    },
    "CGTNet-R": {
        "color": COLOR_2,
        "marker": "o",
        "ls": ":",
        "lw": 1.20,
        "ms": 4.5,
        "zorder": 4,
    },
    "THIS-THAT + AtomNet": {
        "color": COLOR_3,
        "marker": "D",
        "ls": "-",
        "lw": 1.45,
        "ms": 5.0,
        "zorder": 8,
    },
    "THIS-THAT + ALIGNN": {
        "color": COLOR_3,
        "marker": "s",
        "ls": "--",
        "lw": 1.35,
        "ms": 4.7,
        "zorder": 7,
    },
    "THIS-THAT + CGTNet-R": {
        "color": COLOR_3,
        "marker": "o",
        "ls": ":",
        "lw": 1.30,
        "ms": 4.7,
        "zorder": 7,
    },
    "Qwen clf. + AtomNet": {
        "color": COLOR_4,
        "marker": "D",
        "ls": "-.",
        "lw": 1.25,
        "ms": 4.5,
        "zorder": 5,
    },
    "Qwen clf. + ALIGNN": {
        "color": COLOR_4,
        "marker": "s",
        "ls": "-.",
        "lw": 1.25,
        "ms": 4.5,
        "zorder": 5,
    },
    "Qwen clf. + CGTNet-R": {
        "color": COLOR_4,
        "marker": "o",
        "ls": "-.",
        "lw": 1.25,
        "ms": 4.5,
        "zorder": 5,
    },
}

MODEL_ORDER: List[str] = list(MODEL_STYLE.keys())


def mm_to_in(mm: float) -> float:
    """Convert millimetres to inches."""
    return mm / 25.4


def cm_to_mm(cm: float) -> float:
    """Convert centimetres to millimetres."""
    return cm * 10.0


def pick_fontfamily(_text: str = "") -> List[str]:
    """Return the locked house sans-serif font stack."""
    return ["Arial"]


def apply_style(dense: bool = False) -> None:
    """Apply strict paper-figures Arial house rcParams."""
    ps.apply_style(dense=dense, strict=True)
    mpl.rcParams["axes.unicode_minus"] = True
    mpl.rcParams["image.composite_image"] = False
    mpl.rcParams["legend.fancybox"] = False


def ensure_out_dirs(include_build: bool = True) -> None:
    """Create consolidated deliverable directories and optional scratch build directory."""
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    OUT_PPTX.mkdir(parents=True, exist_ok=True)
    if include_build:
        OUT_BUILD.mkdir(parents=True, exist_ok=True)


def clean_ax(ax: plt.Axes) -> None:
    """Apply house open-spine axis styling with zero gridlines above bar bases."""
    ps.clean_axes(ax)
    ax.spines["left"].set_zorder(6)
    ax.spines["bottom"].set_zorder(6)


def style_bars(
    bars,
    colors: str | Sequence[str],
    *,
    opaque: bool = True,
    weight: float = BAR_FILL_WEIGHT,
) -> None:
    """Apply clean borderless bar fills with zero coloured outline."""
    if isinstance(colors, str):
        color_list = [colors] * len(bars)
    else:
        color_list = list(colors)
    for bar, colour in zip(bars, color_list):
        bar.set_alpha(None)
        face = ps.light(colour, weight) if opaque else mcolors.to_rgba(colour, ps.BAR["face_alpha"])
        bar.set_facecolor(face)
        bar.set_edgecolor("none")
        bar.set_linewidth(0.0)


def soft_fill(color: str, weight: float = 0.55) -> str:
    """Return lightened solid pastel RGB hex for bar/box fills."""
    return mcolors.to_hex(ps.light(color, weight))


def auto_contrast_text(fill_color: str, light_text: str = "#FFFFFF", dark_text: Optional[str] = None) -> str:
    """Return crisp light or dark label color maximizing WCAG contrast against fill_color."""
    dk = INK if dark_text is None else dark_text

    def _rel_lum(c: str) -> float:
        rgb = mcolors.to_rgb(c)
        lin = [(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    lum_bg = _rel_lum(fill_color)
    lum_w = _rel_lum(light_text)
    lum_d = _rel_lum(dk)
    ratio_w = (max(lum_bg, lum_w) + 0.05) / (min(lum_bg, lum_w) + 0.05)
    ratio_d = (max(lum_bg, lum_d) + 0.05) / (min(lum_bg, lum_d) + 0.05)
    return light_text if ratio_w >= ratio_d else dk


def add_dataset_tag(
    ax: plt.Axes,
    label: str,
    x: float = 0.02,
    y: float = 0.96,
    ha: str = "left",
    va: str = "top",
    fontsize: Optional[float] = None,
) -> plt.Text:
    """Place an internal dataset tag without bolding or an axes title."""
    fs = FONT_SIZES["legend"] if fontsize is None else fontsize
    return ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fs,
        fontfamily="Arial",
        color=INK,
        zorder=15,
    )


def add_panel_header(
    bridge,
    ax: plt.Axes,
    text: str,
    *,
    pad_y_cm: float = 0.14,
    fontsize: float = FONT_SIZES["title"],
    x_axes: float = 0.0,
) -> plt.Text:
    """Align panel header baseline with bold panel letters placed ``pad_y_cm`` above top spine."""
    h_cm = ax.get_position().height * (ax.figure.get_size_inches()[1] / CM)
    return bridge.add_axes_text(
        ax,
        x_axes,
        1.0 + pad_y_cm / h_cm,
        text,
        fontsize=fontsize,
        color=INK,
        ha="left",
        va="bottom",
        use_data=False,
    )


def build_category_legend_handles() -> List[Patch]:
    """Return legend swatches matching the house role palette."""
    return [
        Patch(facecolor=soft_fill(COLOR_1, 0.80), edgecolor="none", linewidth=0.0, label="Decision"),
        Patch(facecolor=soft_fill(COLOR_2, 0.80), edgecolor="none", linewidth=0.0, label="Standalone GNN"),
        Patch(facecolor=soft_fill(COLOR_3, 0.80), edgecolor="none", linewidth=0.0, label="Fusion"),
    ]


def style_legend(leg) -> None:
    """Apply transparent fill and crisp square axis-weight ink border to a framed legend."""
    frame = leg.get_frame()
    frame.set_boxstyle("square", pad=0.26)
    frame.set_facecolor("none")
    frame.set_edgecolor(INK)
    frame.set_linewidth(ps.LINE["axes"])
    frame.set_linestyle("-")
    frame.set_alpha(1.0)
    title = leg.get_title()
    if title is not None and title.get_text():
        title.set_fontfamily("Arial")
        title.set_fontweight("normal")
        title.set_color(INK)


def save_and_audit(
    fig: plt.Figure,
    stem: str,
    *,
    panel_items: Sequence[Tuple[plt.Axes, str]],
    row_groups: Optional[Sequence[Sequence[str]]] = None,
    column_groups: Optional[Sequence[Sequence[str]]] = None,
    exclude_axes: Sequence[plt.Axes] = (),
    min_pt: float = 6.0,
    out_dir: Path = OUT_BUILD,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """Run text, alignment, export, PDF glyph-floor, and collision audits into scratch build dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_letters = [lbl for _, lbl in panel_items]
    text_problems = ps.report_text_problems(
        fig,
        panel_letters=panel_letters,
        floor=ps.FONT["floor"],
        inset_floor=ps.FONT["inset_tick"],
    )
    axis_map = {lbl: ax for ax, lbl in panel_items}
    align_report = ps.check_alignment(
        fig,
        axes=axis_map,
        row_groups=list(row_groups) if row_groups else None,
        column_groups=list(column_groups) if column_groups else None,
        exclude_axes=list(exclude_axes),
        tolerance_pt=1.5,
        require_panel_labels=True,
        strict=False,
        json_out=out_dir / f"{stem}.alignment.json",
    )
    saved = ps.save_figure(
        fig,
        out_dir / stem,
        formats=("pdf", "svg", "png"),
        png_dpi=ps.EXPORT["png_dpi"],
        title=title or stem,
    )
    pdf_path = out_dir / f"{stem}.pdf"
    export_audit = ps.audit_exported(
        pdf_path,
        min_pt=min_pt,
        overlay=True,
        strict=False,
        quiet=False,
    )
    return {
        "stem": stem,
        "text_problems": text_problems,
        "alignment": align_report,
        "saved": [str(p) for p in saved],
        "export_audit": export_audit,
    }


def init_mpl() -> None:
    """Headless matplotlib safeguard for CLI verification."""
    os.environ.setdefault("MPLBACKEND", "Agg")

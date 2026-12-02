"""Figure 2: Single-pass pure decision discrimination across composition and structure tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from style import (
    CM_BASE_COLOR,
    COLOR_1,
    COLOR_2,
    COLOR_3,
    INK,
    MODEL_STYLE,
    OUT_BUILD,
    SRC_DATA,
    W2_CM,
    add_panel_header,
    apply_style,
    auto_contrast_text,
    clean_ax,
    cm_alpha_hex,
    ensure_out_dirs,
    init_mpl,
    ps,
    style_legend,
)
from pptx_export import EditableFigureBridge

init_mpl()

WIDTH_MM = W2_CM * 10.0  # 183.0 mm
HEIGHT_MM = 184.0        # 18.4 cm

CAPTION_NOTES = (
    "Figure 2: Receiver operating characteristic (ROC) curves and row-normalized confusion matrices. "
    "Five-fold composition benchmarks on (a) Matbench Expt-is-metal (N = 4,921) and (b) Glass (N = 5,680) plot pooled out-of-fold test curves for Decider 4B v3, THIS-THAT 1.0, JevEmbed 0.6B, Roost, and a single deterministic LightGBM run. "
    "Composition-cluster holdouts on (c) JARVIS MBJ (N = 3,639, 2,824 clusters) and (d) JARVIS Spillage (N = 2,287, 1,951 clusters) compare THIS-THAT C1 against classification-head and label-generation readouts of 2B Qwen. "
    "Shaded bands show +/-1 sigma over three seeds, and in-panel legends list three-seed mean AUROC alongside enlarged 2x2 row-normalized confusion matrices. Insets in (a) and (c) zoom into FPR <= 0.25, TPR >= 0.70."
)

PANEL_SPECS: List[Dict] = [
    {
        "key": "a",
        "title": "Matbench Expt-is-metal (N = 4,921)",
        "roc_file": "fig2_a_roc.csv",
        "cm_file": "fig2_a_cm.csv",
        "models": ["Decider 4B v3", "THIS-THAT 1.0", "JevEmbed 0.6B", "LightGBM", "Roost"],
        "legend_labels": {
            "Decider 4B v3": "Decider 4B v3",
            "THIS-THAT 1.0": "THIS-THAT 1.0",
            "JevEmbed 0.6B": "JevEmbed 0.6B",
            "LightGBM": "LightGBM",
            "Roost": "Roost",
        },
        "cm_header": "Decider (89.8%)",
        "class_labels": ["NM", "M"],
        "has_zoom": True,
        "cm_palette": "ac",
    },
    {
        "key": "b",
        "title": "Matbench Glass (N = 5,680)",
        "roc_file": "fig2_b_roc.csv",
        "cm_file": "fig2_b_cm.csv",
        "models": ["Decider 4B v3", "THIS-THAT 1.0", "JevEmbed 0.6B", "LightGBM", "Roost"],
        "legend_labels": {
            "Decider 4B v3": "Decider 4B v3",
            "THIS-THAT 1.0": "THIS-THAT 1.0",
            "JevEmbed 0.6B": "JevEmbed 0.6B",
            "LightGBM": "LightGBM",
            "Roost": "Roost",
        },
        "cm_header": "Decider (83.1%)",
        "class_labels": ["Non-G", "Glass"],
        "has_zoom": False,
        "cm_palette": "bd",
    },
    {
        "key": "c",
        "title": "JARVIS MBJ (N = 3,639)",
        "roc_file": "fig2_c_roc.csv",
        "cm_file": "fig2_c_cm.csv",
        "models": ["THIS-THAT C1", "Qwen generation C1", "Qwen classifier C1"],
        "colors": {
            "THIS-THAT C1": COLOR_1,
            "Qwen generation C1": COLOR_2,
            "Qwen classifier C1": COLOR_3,
        },
        "legend_labels": {
            "THIS-THAT C1": "THIS-THAT C1",
            "Qwen generation C1": "Qwen gen. C1",
            "Qwen classifier C1": "Qwen clf. C1",
        },
        "cm_header": "THIS-THAT (90.0%)",
        "class_labels": ["≤0.01", ">0.01"],
        "has_zoom": True,
        "cm_palette": "ac",
    },
    {
        "key": "d",
        "title": "JARVIS Spillage (N = 2,287)",
        "roc_file": "fig2_d_roc.csv",
        "cm_file": "fig2_d_cm.csv",
        "models": ["THIS-THAT C1", "Qwen generation C1", "Qwen classifier C1"],
        "colors": {
            "THIS-THAT C1": COLOR_1,
            "Qwen generation C1": COLOR_2,
            "Qwen classifier C1": COLOR_3,
        },
        "legend_labels": {
            "THIS-THAT C1": "THIS-THAT C1",
            "Qwen generation C1": "Qwen gen. C1",
            "Qwen classifier C1": "Qwen clf. C1",
        },
        "cm_header": "THIS-THAT (77.2%)",
        "class_labels": ["≤0.1", ">0.1"],
        "has_zoom": False,
        "cm_palette": "bd",
    },
]


def _draw_cm_inset(
    ax_cm: plt.Axes,
    cm_df: pd.DataFrame,
    header_text: str,
    class_labels: List[str],
    base_color: str,
    bridge: EditableFigureBridge,
) -> None:
    """Draw a clean enlarged 2x2 row-normalized confusion matrix sub-axis.

    Uses a linear single-color opacity ramp over white: 0% -> 100% transparent (#FFFFFF),
    100% -> 0% transparent (solid ``base_color``).
    """
    mat = np.zeros((2, 2), dtype=float)
    for _, row in cm_df.iterrows():
        mat[int(row["true_class"]), int(row["pred_class"])] = float(row["row_norm_pct_mean"])

    rgb_grid = np.zeros((2, 2, 3), dtype=float)
    cell_hex: Dict[Tuple[int, int], str] = {}
    for i in range(2):
        for j in range(2):
            fill_hex = cm_alpha_hex(base_color, mat[i, j])
            cell_hex[(i, j)] = fill_hex
            rgb_grid[i, j] = mcolors.to_rgb(fill_hex)

    ax_cm.imshow(rgb_grid, aspect="equal")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_xticklabels(class_labels, fontsize=7.0, color=INK)
    ax_cm.set_yticks([0, 1])
    ax_cm.set_yticklabels(class_labels, fontsize=7.0, color=INK)
    ax_cm.tick_params(axis="both", length=0, pad=2.0)
    for spine in ax_cm.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(ps.LINE["axes"])
        spine.set_edgecolor(INK)

    for i in range(2):
        for j in range(2):
            val = mat[i, j]
            txt_col = auto_contrast_text(cell_hex[(i, j)])
            bridge.add_axes_text(
                ax_cm,
                j,
                i,
                f"{val:.1f}%",
                fontsize=7.0,
                color=txt_col,
                ha="center",
                va="center",
                use_data=True,
            )

    bridge.add_axes_text(
        ax_cm,
        0.5,
        1.10,
        header_text,
        fontsize=7.0,
        color=INK,
        ha="center",
        va="bottom",
        use_data=False,
    )
    bridge.add_axes_text(
        ax_cm,
        0.5,
        -0.25,
        "Predicted",
        fontsize=7.0,
        color=INK,
        ha="center",
        va="top",
        use_data=False,
    )


def _plot_roc_panel(
    ax: plt.Axes,
    spec: Dict,
    bridge: EditableFigureBridge,
    *,
    show_ylabel: bool,
    exclude_axes: List[plt.Axes],
) -> None:
    """Plot ROC curves, optional low-FPR inset, in-panel AUROC legend box, and enlarged CM inset."""
    roc_df = pd.read_csv(SRC_DATA / spec["roc_file"])
    cm_df = pd.read_csv(SRC_DATA / spec["cm_file"])

    clean_ax(ax)

    panel_handles: List[Line2D] = []
    col_map = spec.get("colors", {})
    for m in spec["models"]:
        sub = roc_df[roc_df["model"] == m].sort_values("fpr")
        st = MODEL_STYLE[m]
        col = str(col_map.get(m, st["color"]))
        fpr = sub["fpr"].to_numpy(dtype=float)
        tpr = sub["tpr_mean"].to_numpy(dtype=float)
        sd = sub["tpr_sd"].to_numpy(dtype=float)
        auc_m = float(sub["auroc_mean"].iloc[0])

        ax.plot(
            fpr,
            tpr,
            color=col,
            ls=st["ls"],
            lw=st["lw"],
            alpha=0.90,
            zorder=st["zorder"],
        )
        if np.any(sd > 0.0):
            ax.fill_between(
                fpr,
                np.clip(tpr - sd, 0.0, 1.0),
                np.clip(tpr + sd, 0.0, 1.0),
                color=col,
                alpha=0.10,
                lw=0.0,
                zorder=st["zorder"] - 1,
            )
        disp = spec["legend_labels"][m]
        panel_handles.append(
            Line2D(
                [0],
                [0],
                color=col,
                ls=str(st["ls"]),
                lw=1.35,
                label=f"{disp}: {auc_m:.4f}",
            )
        )

    ax.set_xlim(-0.015, 1.015)
    ax.set_ylim(-0.015, 1.015)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("False positive rate", fontsize=9.0, labelpad=3.0)
    if show_ylabel:
        ax.set_ylabel("True positive rate", fontsize=9.0, labelpad=3.0)

    # Panel descriptor cleanly aligned with panel letter above top axis spine
    add_panel_header(bridge, ax, spec["title"], pad_y_cm=0.14)

    # Zoom inset cleanly tucked in upper-left ROC wedge in a, c
    if spec["has_zoom"]:
        ax_in = ax.inset_axes([0.24, 0.56, 0.29, 0.28])
        exclude_axes.append(ax_in)
        for m in spec["models"]:
            sub = roc_df[roc_df["model"] == m].sort_values("fpr")
            sub_in = sub[(sub["fpr"] <= 0.26) & (sub["tpr_mean"] >= 0.66)]
            st = MODEL_STYLE[m]
            col = str(col_map.get(m, st["color"]))
            fpr = sub_in["fpr"].to_numpy(dtype=float)
            tpr = sub_in["tpr_mean"].to_numpy(dtype=float)
            sd = sub_in["tpr_sd"].to_numpy(dtype=float)
            ax_in.plot(fpr, tpr, color=col, ls=st["ls"], lw=st["lw"] * 0.9, zorder=st["zorder"])
            if np.any(sd > 0.0):
                ax_in.fill_between(
                    fpr,
                    np.clip(tpr - sd, 0.70, 1.0),
                    np.clip(tpr + sd, 0.70, 1.0),
                    color=col,
                    alpha=0.10,
                    lw=0.0,
                    zorder=st["zorder"] - 1,
                )
        ax_in.set_xlim(0.0, 0.25)
        ax_in.set_ylim(0.70, 1.00)
        ax_in.set_xticks([0.0, 0.1, 0.2])
        ax_in.set_yticks([0.70, 0.85, 1.00])
        ps.style_inset(ax_in)
        for side in ("left", "bottom"):
            ax_in.spines[side].set_color(INK)
            ax_in.spines[side].set_linewidth(ps.LINE["axes"])
        ax_in.tick_params(axis="both", colors=INK, width=ps.LINE["axes"], pad=5.0)
        bridge.add_axes_text(
            ax_in,
            0.96,
            0.06,
            "FPR ≤ 0.25",
            fontsize=6.5,
            color=INK,
            ha="right",
            va="bottom",
            use_data=False,
        )

    # Framed in-panel legend carrying model + AUROC with transparent fill & axis-weight solid frame
    leg = ax.legend(
        handles=panel_handles,
        loc="lower left",
        bbox_to_anchor=(0.075, 0.065),
        fontsize=7.0,
        handlelength=1.45,
        handletextpad=0.40,
        labelspacing=0.32,
        borderpad=0.42,
        frameon=True,
    )
    style_legend(leg)

    # Enlarged 2x2 confusion matrix sub-axis cleanly lifted above bottom spine
    ax_cm = ax.inset_axes([0.645, 0.155, 0.315, 0.315])
    exclude_axes.append(ax_cm)
    _draw_cm_inset(ax_cm, cm_df, spec["cm_header"], spec["class_labels"], CM_BASE_COLOR, bridge)


def build_figure2(save_individual: bool = True):
    """Build Figure 2 (2x2 ROC and confusion-matrix benchmark summary)."""
    apply_style(dense=False)
    ensure_out_dirs(include_build=save_individual)

    w_cm = WIDTH_MM / 10.0
    h_cm = HEIGHT_MM / 10.0
    fig = ps.new_figure(w_cm, h_cm)
    bridge = EditableFigureBridge(fig, WIDTH_MM, HEIGHT_MM)

    col0_x, col1_x, col_w = 1.68, 10.52, 7.36
    row1_ytop, row2_ytop, row_h = 0.90, 9.95, 6.90

    ax_a = ps.add_axes_cm(fig, col0_x, row1_ytop, col_w, row_h)
    ax_b = ps.add_axes_cm(fig, col1_x, row1_ytop, col_w, row_h)
    ax_c = ps.add_axes_cm(fig, col0_x, row2_ytop, col_w, row_h)
    ax_d = ps.add_axes_cm(fig, col1_x, row2_ytop, col_w, row_h)
    main_axes = {"a": ax_a, "b": ax_b, "c": ax_c, "d": ax_d}
    exclude_axes: List[plt.Axes] = []

    for spec in PANEL_SPECS:
        _plot_roc_panel(
            main_axes[spec["key"]],
            spec,
            bridge,
            show_ylabel=spec["key"] in ("a", "c"),
            exclude_axes=exclude_axes,
        )

    labels = ps.panel_labels(
        fig,
        [(ax_a, "a"), (ax_b, "b", (-0.12, 0.0)), (ax_c, "c"), (ax_d, "d", (-0.12, 0.0))],
        pad_x_cm=0.24,
        pad_y_cm=0.14,
    )
    bridge.track_panel_labels(labels)

    if save_individual:
        OUT_BUILD.mkdir(parents=True, exist_ok=True)
        problems = ps.report_text_problems(
            fig,
            panel_letters=["a", "b", "c", "d"],
            floor=ps.FONT["floor"],
            inset_floor=ps.FONT["inset_tick"],
        )
        ps.check_alignment(
            fig,
            axes=[ax_a, ax_b, ax_c, ax_d],
            panel_ids=["a", "b", "c", "d"],
            row_groups=[["a", "b"], ["c", "d"]],
            column_groups=[["a", "c"], ["b", "d"]],
            exclude_axes=exclude_axes,
            require_panel_labels=True,
            tolerance_pt=1.5,
            json_out=OUT_BUILD / "fig2.alignment.json",
        )
        ps.save_figure(
            fig,
            OUT_BUILD / "fig2",
            formats=("pdf", "svg", "png"),
            png_dpi=400,
            title="Figure 2: Pure decision ROC and confusion matrices",
        )
        audit = ps.audit_exported(OUT_BUILD / "fig2.pdf", min_pt=6.0, overlay=True, strict=False, quiet=False)
        print("FIG2 PROBLEMS:", problems, "AUDIT:", audit)
    else:
        ps.check_alignment(
            fig,
            axes=[ax_a, ax_b, ax_c, ax_d],
            panel_ids=["a", "b", "c", "d"],
            row_groups=[["a", "b"], ["c", "d"]],
            column_groups=[["a", "c"], ["b", "d"]],
            exclude_axes=exclude_axes,
            require_panel_labels=True,
            tolerance_pt=1.5,
        )

    return fig, bridge, CAPTION_NOTES, WIDTH_MM, HEIGHT_MM


if __name__ == "__main__":
    f, _, _, _, _ = build_figure2(save_individual=True)
    plt.close(f)

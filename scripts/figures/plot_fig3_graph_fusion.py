"""Figure 3: Crystal-graph fusion discrimination and cluster-bootstrap gains."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from style import (
    COLOR_1,
    COLOR_2,
    COLOR_3,
    COLOR_GREY,
    INK,
    OUT_BUILD,
    REF_GREY,
    SRC_DATA,
    TEXT_2,
    W2_CM,
    add_panel_header,
    apply_style,
    clean_ax,
    ensure_out_dirs,
    init_mpl,
    ps,
    soft_fill,
    style_bars,
    style_legend,
)
from pptx_export import EditableFigureBridge

init_mpl()

WIDTH_MM = W2_CM * 10.0  # 183.0 mm
HEIGHT_MM = 162.0        # 16.2 cm

CAPTION_NOTES = (
    "Figure 3: Crystal-graph fusion test discrimination and paired bootstrap intervals. "
    "Top panels plot test AUROC on (a) JARVIS MBJ (N = 3,639) and (b) JARVIS Spillage (N = 2,287) for standalone crystal GNNs (teal bars, color 1), frozen THIS-THAT 1.0 fusions (coral bars, color 2), and frozen Qwen classifier fusions (light-blue bars, color 3) with +/-1 sigma error bars, per-seed dots, peak stars, and dashed gray THIS-THAT C1 baseline bands. "
    "Bottom panels plot pooled paired delta AUROC and 95% confidence intervals from 2,000 composition-cluster bootstrap resamples: (c) THIS-THAT + GNN minus THIS-THAT C1 (teal) and minus Qwen clf. + GNN (coral); (d) THIS-THAT + GNN (teal) and Qwen clf. + GNN (coral) minus the matched standalone GNN. Open markers indicate intervals spanning zero."
)

BACKBONES = ["CGTNet-R", "AtomNet", "ALIGNN"]
BB_MARKERS = {"CGTNet-R": "o", "AtomNet": "D", "ALIGNN": "s"}
SEED_OFFSETS = [-0.042, 0.0, 0.042]


def _plot_abs_panel(
    ax: plt.Axes,
    dataset: str,
    header: str,
    ylim: Tuple[float, float],
    winner_backbone: str,
    df_abs: pd.DataFrame,
    df_seeds: pd.DataFrame,
    bridge: EditableFigureBridge,
    *,
    show_ylabel: bool,
) -> None:
    clean_ax(ax)
    sub_abs = df_abs[df_abs["dataset"] == dataset].set_index("model")
    sub_seeds = df_seeds[df_seeds["dataset"] == dataset]

    tt_mean = float(sub_abs.loc["THIS-THAT C1", "raw_roc_auc_mean"])
    tt_sd = float(sub_abs.loc["THIS-THAT C1", "raw_roc_auc_sd"])
    ax.axhspan(tt_mean - tt_sd, tt_mean + tt_sd, color=COLOR_GREY, alpha=0.14, lw=0.0, zorder=1)
    ax.axhline(tt_mean, color=COLOR_GREY, ls="--", lw=1.20, zorder=2)

    xs = np.arange(len(BACKBONES), dtype=float)
    width = 0.23
    offsets = (-0.28, 0.0, 0.28)

    gnn_cols = [COLOR_1] * len(BACKBONES)
    fus_cols = [COLOR_2] * len(BACKBONES)
    qfus_cols = [COLOR_3] * len(BACKBONES)
    gnn_means, gnn_sds = [], []
    fus_means, fus_sds = [], []
    qfus_means, qfus_sds = [], []
    for bb in BACKBONES:
        gnn_means.append(float(sub_abs.loc[bb, "raw_roc_auc_mean"]))
        gnn_sds.append(float(sub_abs.loc[bb, "raw_roc_auc_sd"]))
        fus_name = f"THIS-THAT + {bb}"
        fus_means.append(float(sub_abs.loc[fus_name, "raw_roc_auc_mean"]))
        fus_sds.append(float(sub_abs.loc[fus_name, "raw_roc_auc_sd"]))
        qfus_name = f"Qwen clf. + {bb}"
        qfus_means.append(float(sub_abs.loc[qfus_name, "raw_roc_auc_mean"]))
        qfus_sds.append(float(sub_abs.loc[qfus_name, "raw_roc_auc_sd"]))

    y0 = ylim[0]
    bars_g = ax.bar(xs + offsets[0], [v - y0 for v in gnn_means], bottom=y0, width=width, zorder=3)
    style_bars(bars_g, gnn_cols, opaque=True)
    bars_f = ax.bar(xs + offsets[1], [v - y0 for v in fus_means], bottom=y0, width=width, zorder=3)
    style_bars(bars_f, fus_cols, opaque=True)
    bars_q = ax.bar(xs + offsets[2], [v - y0 for v in qfus_means], bottom=y0, width=width, zorder=3)
    style_bars(bars_q, qfus_cols, opaque=True)

    for off, means, sds in (
        (offsets[0], gnn_means, gnn_sds),
        (offsets[1], fus_means, fus_sds),
        (offsets[2], qfus_means, qfus_sds),
    ):
        ax.errorbar(
            xs + off,
            means,
            yerr=sds,
            fmt="none",
            ecolor=INK,
            elinewidth=0.75,
            capsize=1.8,
            capthick=0.70,
            zorder=5,
        )

    for idx_bb, bb in enumerate(BACKBONES):
        for off, m_name in (
            (offsets[0], bb),
            (offsets[1], f"THIS-THAT + {bb}"),
            (offsets[2], f"Qwen clf. + {bb}"),
        ):
            rows_s = sub_seeds[sub_seeds["model"] == m_name].sort_values("seed")
            vals_s = rows_s["raw_roc_auc"].to_numpy(dtype=float)
            s_xs = (xs[idx_bb] + off) + np.array(SEED_OFFSETS[: len(vals_s)])
            ax.scatter(
                s_xs,
                vals_s,
                s=11,
                color="#FFFFFF",
                edgecolors=INK,
                linewidths=0.60,
                alpha=0.92,
                zorder=6,
            )

    yrange = ylim[1] - ylim[0]
    for idx_bb, bb in enumerate(BACKBONES):
        series_specs = [
            (offsets[0], bb, gnn_means[idx_bb], gnn_sds[idx_bb], gnn_cols[idx_bb], False, 0.025 * yrange),
            (offsets[1], f"THIS-THAT + {bb}", fus_means[idx_bb], fus_sds[idx_bb], fus_cols[idx_bb], bb == winner_backbone, 0.075 * yrange if bb == winner_backbone else 0.055 * yrange),
            (offsets[2], f"Qwen clf. + {bb}", qfus_means[idx_bb], qfus_sds[idx_bb], qfus_cols[idx_bb], False, 0.015 * yrange),
        ]
        for off, m_name, m_val, sd_val, col, is_star, lbl_gap in series_specs:
            top_y = max(m_val + sd_val, float(sub_seeds[sub_seeds["model"] == m_name]["raw_roc_auc"].max()))
            if is_star:
                ax.plot(
                    xs[idx_bb] + off,
                    top_y + 0.036 * yrange,
                    marker="*",
                    markersize=6.8,
                    mfc=COLOR_2,
                    mec=ps.deep(COLOR_2),
                    mew=0.45,
                    ls="none",
                    zorder=8,
                )
            if dataset == "jarvis_mbj" and m_name == "Qwen clf. + CGTNet-R":
                lbl_y = max(top_y + lbl_gap, tt_mean + 0.045 * yrange)
            else:
                lbl_y = top_y + lbl_gap
            bridge.add_axes_text(
                ax,
                xs[idx_bb] + off,
                lbl_y,
                f"{m_val:.3f}",
                fontsize=7.0,
                color=ps.deep(col),
                ha="center",
                va="bottom",
                use_data=True,
            )

    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(*ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels(BACKBONES, fontsize=8.0)
    if show_ylabel:
        ax.set_ylabel("Test AUROC", fontsize=9.0, labelpad=3.0)
    add_panel_header(bridge, ax, header, pad_y_cm=0.14)


def _plot_forest_panel(
    ax: plt.Axes,
    series_specs: List[Tuple[str, str, str, float]],
    header: str,
    xlim: Tuple[float, float],
    df_for: pd.DataFrame,
    bridge: EditableFigureBridge,
    *,
    show_yticklabels: bool,
    legend_loc: str,
) -> None:
    clean_ax(ax)
    order = [
        ("jarvis_mbj", "CGTNet-R"),
        ("jarvis_mbj", "AtomNet"),
        ("jarvis_mbj", "ALIGNN"),
        ("jarvis_spillage", "CGTNet-R"),
        ("jarvis_spillage", "AtomNet"),
        ("jarvis_spillage", "ALIGNN"),
    ]
    y_positions = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    y_labels = ["CGTNet-R", "AtomNet", "ALIGNN", "CGTNet-R", "AtomNet", "ALIGNN"]

    ax.axvline(0.0, color=REF_GREY, ls="--", lw=0.95, zorder=1)
    ax.axhline(2.5, color=REF_GREY, ls=":", lw=0.70, zorder=1)

    leg_handles: List[Line2D] = []
    for fam, lbl, col, dy in series_specs:
        sub = df_for[df_for["family"] == fam]
        for (ds, bb), y_base in zip(order, y_positions):
            y = y_base + dy
            row = sub[(sub["dataset"] == ds) & (sub["backbone"] == bb)].iloc[0]
            mean = float(row["delta_auc"])
            lo = float(row["delta_auc_lo"])
            hi = float(row["delta_auc_hi"])
            excl = bool(row["excludes_zero"])

            ax.errorbar(
                mean,
                y,
                xerr=[[mean - lo], [hi - mean]],
                fmt="none",
                ecolor=col,
                elinewidth=1.25,
                capsize=2.1,
                capthick=0.95,
                zorder=4,
            )
            mfc = col if excl else "#FFFFFF"
            mec = ps.deep(col) if excl else col
            mew = 0.55 if excl else 1.15
            ax.plot(
                mean,
                y,
                marker=BB_MARKERS[bb],
                markersize=4.5,
                mfc=mfc,
                mec=mec,
                mew=mew,
                ls="none",
                zorder=6,
            )
            val_txt = f"+{mean:.4f}" if excl else f"+{mean:.4f} (ns)"
            bridge.add_axes_text(
                ax,
                hi + 0.0014,
                y,
                val_txt,
                fontsize=7.0,
                color=ps.deep(col) if excl else TEXT_2,
                ha="left",
                va="center",
                use_data=True,
            )
        leg_handles.append(
            Line2D([0], [0], color=col, marker="o", mfc=col, mec=ps.deep(col), mew=0.55, ms=4.2, lw=1.25, label=lbl)
        )

    leg = ax.legend(
        handles=leg_handles,
        loc=legend_loc,
        fontsize=7.0,
        handlelength=1.1,
        handletextpad=0.35,
        labelspacing=0.25,
        borderpad=0.30,
        frameon=True,
    )
    style_legend(leg)

    ax.set_xlim(*xlim)
    ax.set_ylim(-0.65, 5.65)
    ax.set_yticks(y_positions)
    if show_yticklabels:
        ax.set_yticklabels(y_labels, fontsize=8.0)
        for grp_txt, grp_y in [("MBJ", 4.0), ("Spillage", 1.0)]:
            ax.text(
                -0.24,
                grp_y,
                grp_txt,
                transform=ax.get_yaxis_transform(),
                fontsize=8.5,
                fontfamily="Arial",
                color=INK,
                ha="center",
                va="center",
                rotation=90,
                rotation_mode="anchor",
            )
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("Paired ΔAUROC (95% CI)", fontsize=9.0, labelpad=3.0)
    add_panel_header(bridge, ax, header, pad_y_cm=0.14)


def build_figure3(save_individual: bool = True):
    """Build Figure 3 (2x2 crystal-graph fusion discrimination & bootstrap intervals)."""
    apply_style(dense=False)
    ensure_out_dirs(include_build=save_individual)

    df_abs = pd.read_csv(SRC_DATA / "fig3_ab_abs.csv")
    df_seeds = pd.read_csv(SRC_DATA / "fig3_ab_seeds.csv")
    df_for = pd.read_csv(SRC_DATA / "fig3_cd_forest.csv")

    w_cm = WIDTH_MM / 10.0
    h_cm = HEIGHT_MM / 10.0
    fig = ps.new_figure(w_cm, h_cm)
    bridge = EditableFigureBridge(fig, WIDTH_MM, HEIGHT_MM)

    col0_x, col1_x, col_w = 2.35, 11.05, 6.75
    row1_ytop, row1_h = 1.55, 5.40
    row2_ytop, row2_h = 8.65, 5.40

    ax_a = ps.add_axes_cm(fig, col0_x, row1_ytop, col_w, row1_h)
    ax_b = ps.add_axes_cm(fig, col1_x, row1_ytop, col_w, row1_h)
    ax_c = ps.add_axes_cm(fig, col0_x, row2_ytop, col_w, row2_h)
    ax_d = ps.add_axes_cm(fig, col1_x, row2_ytop, col_w, row2_h)

    _plot_abs_panel(
        ax_a,
        "jarvis_mbj",
        "JARVIS MBJ (N = 3,639)",
        (0.925, 0.992),
        "AtomNet",
        df_abs,
        df_seeds,
        bridge,
        show_ylabel=True,
    )
    _plot_abs_panel(
        ax_b,
        "jarvis_spillage",
        "JARVIS Spillage (N = 2,287)",
        (0.765, 0.892),
        "ALIGNN",
        df_abs,
        df_seeds,
        bridge,
        show_ylabel=False,
    )
    _plot_forest_panel(
        ax_c,
        [
            ("fusion_vs_text", "Vs THIS-THAT C1", COLOR_1, 0.16),
            ("tt_fusion_vs_qwen_fusion", "Vs Qwen clf. + GNN", COLOR_2, -0.16),
        ],
        "Fusion vs. text baselines",
        (-0.007, 0.058),
        df_for,
        bridge,
        show_yticklabels=True,
        legend_loc="upper right",
    )
    _plot_forest_panel(
        ax_d,
        [
            ("fusion_vs_graph", "THIS-THAT + GNN", COLOR_1, 0.16),
            ("qwen_fusion_vs_graph", "Qwen clf. + GNN", COLOR_2, -0.16),
        ],
        "Fusion vs. standalone GNN",
        (-0.005, 0.088),
        df_for,
        bridge,
        show_yticklabels=False,
        legend_loc="upper right",
    )

    labels = ps.panel_labels(
        fig,
        [(ax_a, "a", (-0.28, 0.0)), (ax_b, "b", (-0.12, 0.0)), (ax_c, "c", (-0.28, 0.0)), (ax_d, "d", (-0.12, 0.0))],
        pad_x_cm=0.22,
        pad_y_cm=0.14,
    )
    bridge.track_panel_labels(labels)

    top_handles = [
        Patch(facecolor=soft_fill(COLOR_1, 0.80), edgecolor="none", linewidth=0.0, label="Standalone GNN"),
        Patch(facecolor=soft_fill(COLOR_2, 0.80), edgecolor="none", linewidth=0.0, label="THIS-THAT + GNN"),
        Patch(facecolor=soft_fill(COLOR_3, 0.80), edgecolor="none", linewidth=0.0, label="Qwen clf. + GNN"),
        Line2D([0], [0], color=COLOR_GREY, ls="--", lw=1.25, label="THIS-THAT C1"),
    ]
    top_leg = fig.legend(
        handles=top_handles,
        loc="upper center",
        bbox_to_anchor=(0.546, 0.985),
        ncol=4,
        columnspacing=1.1,
        handlelength=1.3,
        handletextpad=0.35,
        fontsize=7.5,
        frameon=True,
    )
    style_legend(top_leg)

    bot_handles = [
        Line2D([0], [0], color=COLOR_1, marker="o", mfc=COLOR_1, mec=ps.deep(COLOR_1), mew=0.55, ms=4.8, ls="none", label="CGTNet-R"),
        Line2D([0], [0], color=COLOR_1, marker="D", mfc=COLOR_1, mec=ps.deep(COLOR_1), mew=0.55, ms=4.6, ls="none", label="AtomNet"),
        Line2D([0], [0], color=COLOR_1, marker="s", mfc=COLOR_1, mec=ps.deep(COLOR_1), mew=0.55, ms=4.6, ls="none", label="ALIGNN"),
        Line2D([0], [0], color=COLOR_1, marker="o", mfc="#FFFFFF", mec=COLOR_1, mew=1.25, ms=4.8, ls="none", label="95% CI spans 0"),
    ]
    bot_leg = fig.legend(
        handles=bot_handles,
        loc="lower center",
        bbox_to_anchor=(0.546, 0.010),
        ncol=4,
        columnspacing=1.3,
        handlelength=1.0,
        handletextpad=0.35,
        fontsize=7.5,
        frameon=True,
    )
    style_legend(bot_leg)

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
            require_panel_labels=True,
            tolerance_pt=1.5,
            json_out=OUT_BUILD / "fig3.alignment.json",
        )
        ps.save_figure(
            fig,
            OUT_BUILD / "fig3",
            formats=("pdf", "svg", "png"),
            png_dpi=400,
            title="Figure 3: Crystal-graph fusion discrimination",
        )
        audit = ps.audit_exported(OUT_BUILD / "fig3.pdf", min_pt=6.0, overlay=True, strict=False, quiet=False)
        print("FIG3 PROBLEMS:", problems, "AUDIT:", audit)
    else:
        ps.check_alignment(
            fig,
            axes=[ax_a, ax_b, ax_c, ax_d],
            panel_ids=["a", "b", "c", "d"],
            row_groups=[["a", "b"], ["c", "d"]],
            column_groups=[["a", "c"], ["b", "d"]],
            require_panel_labels=True,
            tolerance_pt=1.5,
        )

    return fig, bridge, CAPTION_NOTES, WIDTH_MM, HEIGHT_MM


if __name__ == "__main__":
    f, _, _, _, _ = build_figure3(save_individual=True)
    plt.close(f)

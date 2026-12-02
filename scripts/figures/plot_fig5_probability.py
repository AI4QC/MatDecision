"""Figure 5: Probability calibration, proper-score improvements, and selective risk."""

from __future__ import annotations

from typing import List, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

from style import (
    COLOR_4,
    DECISION_BLUE,
    FUSION_RED,
    GNN_GREEN,
    INK,
    MODEL_STYLE,
    OUT_BUILD,
    REF_GNN_COLOR,
    REF_GREY,
    REF_TEXT_COLOR,
    SRC_DATA,
    TEXT_2,
    W2_CM,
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
HEIGHT_MM = 194.0        # 19.4 cm

CAPTION_NOTES = (
    "Figure 5: Temperature-calibrated proper-score shifts, selective risk, and reliability. "
    "Horizontal bars in (a) calibrated negative log-likelihood (delta NLL_cal) and (b) summed two-class Brier score (delta Brier_cal on [0, 2]) show shifts for all six THIS-THAT 1.0 fusions relative to THIS-THAT C1 (teal) and matched standalone GNNs (coral), with percentage reductions at bar tips. "
    "Panels (c, d) plot calibrated risk-coverage curves over [0.20, 1.00] including Qwen clf. + AtomNet / + ALIGNN (sand dash-dotted) with framed Risk@80% legends at upper left (full curves in Supplemental Fig. S3). "
    "Panels (e, f) plot calibrated 15-bin reliability curves against the dashed y = x diagonal with framed ECE15 legends at lower right."
)


def _plot_proper_deltas(
    ax: plt.Axes,
    col_text: str,
    col_graph: str,
    pct_text: str,
    pct_graph: str,
    xlabel: str,
    header: str,
    xlim: Tuple[float, float],
    df_del: pd.DataFrame,
    bridge: EditableFigureBridge,
    *,
    show_yticklabels: bool,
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
    ys = [7.5, 6.0, 4.5, 3.0, 1.5, 0.0]
    y_labels = ["CGTNet-R", "AtomNet", "ALIGNN", "CGTNet-R", "AtomNet", "ALIGNN"]

    ax.plot([0.0, 0.0], [-0.85, 8.20], color=REF_GREY, ls="--", lw=0.85, zorder=1)
    ax.axhline(3.75, color=REF_GREY, ls=":", lw=0.70, zorder=1)

    vals_t, pcts_t, vals_g, pcts_g = [], [], [], []
    for ds, bb in order:
        row = df_del[(df_del["dataset"] == ds) & (df_del["gnn"] == bb)].iloc[0]
        vals_t.append(float(row[col_text]))
        pcts_t.append(float(row[pct_text]))
        vals_g.append(float(row[col_graph]))
        pcts_g.append(float(row[pct_graph]))

    bar_h = 0.42
    y_arr = [y + 0.31 for y in ys]
    y_arr_g = [y - 0.31 for y in ys]

    bars_t = ax.barh(y_arr, vals_t, height=bar_h, zorder=3)
    style_bars(bars_t, REF_TEXT_COLOR, opaque=True)
    bars_g = ax.barh(y_arr_g, vals_g, height=bar_h, zorder=3)
    style_bars(bars_g, REF_GNN_COLOR, opaque=True)

    pad = 0.015 * (xlim[1] - xlim[0])
    for yt, vt, pt_val, yg, vg, pg_val in zip(y_arr, vals_t, pcts_t, y_arr_g, vals_g, pcts_g):
        bridge.add_axes_text(
            ax, vt - pad, yt, f"-{pt_val:.1f}%", fontsize=7.0, color=ps.deep(REF_TEXT_COLOR),
            ha="right", va="center", use_data=True,
        )
        bridge.add_axes_text(
            ax, vg - pad, yg, f"-{pg_val:.1f}%", fontsize=7.0, color=ps.deep(REF_GNN_COLOR),
            ha="right", va="center", use_data=True,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(-0.85, 9.55)
    ax.set_yticks(ys)
    ax.set_yticklabels(y_labels if show_yticklabels else [], fontsize=8.0)
    if show_yticklabels:
        for grp_txt, grp_y in [("MBJ", 6.0), ("Spillage", 1.5)]:
            ax.text(
                -0.275,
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
    ax.set_xlabel(xlabel, fontsize=9.0, labelpad=3.0)
    bridge.add_axes_text(
        ax, 0.035, 0.955, header, fontsize=8.0, color=INK, ha="left", va="top", use_data=False
    )


def _role_color_single_rep(model_name: str) -> str:
    """Use unified canonical family hues when each panel shows one representative per family."""
    if model_name.startswith("Qwen"):
        return COLOR_4
    if model_name.startswith("THIS-THAT + "):
        return FUSION_RED
    if model_name.startswith("THIS-THAT"):
        return DECISION_BLUE
    return GNN_GREEN


def _plot_risk_panel(
    ax: plt.Axes,
    dataset: str,
    models: List[str],
    header: str,
    ylim: Tuple[float, float],
    df_risk: pd.DataFrame,
    df_ops: pd.DataFrame,
    bridge: EditableFigureBridge,
    *,
    show_ylabel: bool,
) -> None:
    clean_ax(ax)
    sub_r = df_risk[df_risk["dataset"] == dataset]
    sub_o = df_ops[(df_ops["dataset"] == dataset) & (df_ops["phase"] == "calibrated")].set_index("model")

    ax.axvline(0.80, color=REF_GREY, ls="--", lw=0.90, zorder=1)
    bridge.add_axes_text(ax, 0.725, 0.860, "80% cov.", fontsize=7.0, color=TEXT_2, ha="right", va="top", use_data=False)

    op_handles: List[Line2D] = []
    for m in models:
        st = MODEL_STYLE[m]
        col = _role_color_single_rep(m)
        curve = sub_r[sub_r["model"] == m].sort_values("coverage")
        cov = curve["coverage"].to_numpy(dtype=float)
        rsk = curve["risk"].to_numpy(dtype=float)
        ax.plot(cov, rsk, color=col, ls=st["ls"], lw=st["lw"], zorder=st["zorder"])

        op_row = sub_o.loc[m]
        op_cov = float(op_row["risk80_actual_coverage_mean"])
        op_rsk = float(op_row["risk80_mean"])
        ax.plot(
            [op_cov],
            [op_rsk],
            marker=st["marker"],
            markersize=st["ms"],
            mfc=col,
            mec=ps.deep(col),
            mew=0.65,
            ls="none",
            zorder=st["zorder"] + 2,
        )
        short = m.replace("THIS-THAT + ", "+ ").replace("Qwen clf. + ", "Q-clf + ")
        op_handles.append(
            Line2D(
                [0],
                [0],
                color=col,
                ls=str(st["ls"]),
                lw=1.30,
                marker=str(st["marker"]),
                markersize=float(st["ms"]) * 0.85,
                mfc=col,
                mec=ps.deep(col),
                mew=0.60,
                label=f"{short}: {op_rsk * 100.0:.2f}%",
            )
        )

    bridge.add_axes_text(ax, 0.035, 0.960, header, fontsize=8.0, color=INK, ha="left", va="top", use_data=False)
    leg = ax.legend(
        handles=op_handles,
        loc="upper left",
        bbox_to_anchor=(0.035, 0.865),
        title="Risk at 80% coverage",
        title_fontsize=7.5,
        fontsize=7.0,
        handlelength=1.45,
        handletextpad=0.40,
        labelspacing=0.28,
        borderpad=0.35,
        frameon=True,
    )
    style_legend(leg)

    ax.set_xlim(0.18, 1.02)
    ax.set_ylim(*ylim)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Coverage", fontsize=9.0, labelpad=3.0)
    if show_ylabel:
        ax.set_ylabel("Selective risk", fontsize=9.0, labelpad=3.0)


def _plot_reliability_panel(
    ax: plt.Axes,
    dataset: str,
    models: List[str],
    header: str,
    df_rel: pd.DataFrame,
    df_ops: pd.DataFrame,
    bridge: EditableFigureBridge,
    *,
    show_ylabel: bool,
) -> None:
    clean_ax(ax)
    ax.plot([0.42, 1.00], [0.42, 1.00], color=REF_GREY, ls="--", lw=0.90, zorder=1, label="Ideal (y = x)")
    sub_rel = df_rel[(df_rel["dataset"] == dataset) & (df_rel["phase"] == "calibrated")]
    sub_o = df_ops[(df_ops["dataset"] == dataset) & (df_ops["phase"] == "calibrated")].set_index("model")

    ece_handles: List[Line2D] = []
    for m in models:
        st = MODEL_STYLE[m]
        col = _role_color_single_rep(m)
        pts = sub_rel[sub_rel["model"] == m].sort_values("confidence")
        conf = pts["confidence"].to_numpy(dtype=float)
        acc = pts["accuracy"].to_numpy(dtype=float)
        ax.plot(
            conf,
            acc,
            color=col,
            ls=st["ls"],
            lw=st["lw"],
            marker=st["marker"],
            markersize=st["ms"] * 0.85,
            mfc=col,
            mec=ps.deep(col),
            mew=0.60,
            zorder=st["zorder"],
            label=m,
        )
        ece = float(sub_o.loc[m, "ece15_mean"])
        short = m.replace("THIS-THAT + ", "+ ").replace("Qwen clf. + ", "Q-clf + ")
        ece_handles.append(
            Line2D(
                [0],
                [0],
                color=col,
                ls=str(st["ls"]),
                lw=1.30,
                marker=str(st["marker"]),
                markersize=float(st["ms"]) * 0.85,
                mfc=col,
                mec=ps.deep(col),
                mew=0.60,
                label=f"{short}: {ece:.4f}",
            )
        )

    bridge.add_axes_text(ax, 0.035, 0.960, header, fontsize=8.0, color=INK, ha="left", va="top", use_data=False)
    leg = ax.legend(
        handles=ece_handles,
        loc="lower right",
        bbox_to_anchor=(0.975, 0.045),
        title="Calibrated ECE15",
        title_fontsize=7.5,
        fontsize=7.0,
        handlelength=1.45,
        handletextpad=0.40,
        labelspacing=0.28,
        borderpad=0.35,
        frameon=True,
    )
    style_legend(leg)

    ax.set_xlim(0.42, 1.02)
    ax.set_ylim(0.42, 1.05)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Mean predicted confidence", fontsize=9.0, labelpad=3.0)
    if show_ylabel:
        ax.set_ylabel("Empirical accuracy", fontsize=9.0, labelpad=3.0)


def build_figure5(save_individual: bool = True):
    """Build Figure 5 (3x2 probability proper-score deltas, risk-coverage, reliability)."""
    apply_style(dense=False)
    ensure_out_dirs(include_build=save_individual)

    df_del = pd.read_csv(SRC_DATA / "fig5_ab_deltas.csv")
    df_risk = pd.read_csv(SRC_DATA / "fig5_c_risk.csv")
    df_ops = pd.read_csv(SRC_DATA / "fig5_c_ops.csv")
    df_rel = pd.read_csv(SRC_DATA / "fig5_d_rel.csv")

    w_cm = WIDTH_MM / 10.0
    h_cm = HEIGHT_MM / 10.0
    fig = ps.new_figure(w_cm, h_cm)
    bridge = EditableFigureBridge(fig, WIDTH_MM, HEIGHT_MM)

    col0_x, col1_x, col_w = 2.40, 11.05, 6.75
    r1_ytop, r1_h = 1.85, 4.75
    r2_ytop, r2_h = 7.95, 4.45
    r3_ytop, r3_h = 13.75, 4.45

    ax_a = ps.add_axes_cm(fig, col0_x, r1_ytop, col_w, r1_h)
    ax_b = ps.add_axes_cm(fig, col1_x, r1_ytop, col_w, r1_h)
    ax_c1 = ps.add_axes_cm(fig, col0_x, r2_ytop, col_w, r2_h)
    ax_c2 = ps.add_axes_cm(fig, col1_x, r2_ytop, col_w, r2_h)
    ax_d1 = ps.add_axes_cm(fig, col0_x, r3_ytop, col_w, r3_h)
    ax_d2 = ps.add_axes_cm(fig, col1_x, r3_ytop, col_w, r3_h)

    _plot_proper_deltas(
        ax_a,
        "cal_nll_delta_text",
        "cal_nll_delta_graph",
        "cal_nll_relative_reduction_vs_text_percent",
        "cal_nll_relative_reduction_vs_graph_percent",
        "Calibrated ΔNLL",
        "Negative log-likelihood change",
        (-0.088, 0.008),
        df_del,
        bridge,
        show_yticklabels=True,
    )
    _plot_proper_deltas(
        ax_b,
        "cal_brier_delta_text",
        "cal_brier_delta_graph",
        "cal_brier_relative_reduction_vs_text_percent",
        "cal_brier_relative_reduction_vs_graph_percent",
        "Calibrated ΔBrier",
        "Brier score change",
        (-0.055, 0.005),
        df_del,
        bridge,
        show_yticklabels=False,
    )

    _plot_risk_panel(
        ax_c1,
        "jarvis_mbj",
        ["THIS-THAT C1", "AtomNet", "THIS-THAT + AtomNet", "Qwen clf. + AtomNet"],
        "JARVIS MBJ (N = 3,639)",
        (-0.002, 0.130),
        df_risk,
        df_ops,
        bridge,
        show_ylabel=True,
    )
    _plot_risk_panel(
        ax_c2,
        "jarvis_spillage",
        ["THIS-THAT C1", "ALIGNN", "THIS-THAT + ALIGNN", "Qwen clf. + ALIGNN"],
        "JARVIS Spillage (N = 2,287)",
        (-0.005, 0.288),
        df_risk,
        df_ops,
        bridge,
        show_ylabel=False,
    )

    _plot_reliability_panel(
        ax_d1,
        "jarvis_mbj",
        ["THIS-THAT C1", "AtomNet", "THIS-THAT + AtomNet"],
        "JARVIS MBJ reliability",
        df_rel,
        df_ops,
        bridge,
        show_ylabel=True,
    )
    _plot_reliability_panel(
        ax_d2,
        "jarvis_spillage",
        ["THIS-THAT C1", "ALIGNN", "THIS-THAT + ALIGNN"],
        "JARVIS Spillage reliability",
        df_rel,
        df_ops,
        bridge,
        show_ylabel=False,
    )

    labels = ps.panel_labels(
        fig,
        [
            (ax_a, "a", (-0.36, 0.0)),
            (ax_b, "b", (-0.42, 0.0)),
            (ax_c1, "c", (-0.36, 0.0)),
            (ax_c2, "d", (-0.42, 0.0)),
            (ax_d1, "e", (-0.36, 0.0)),
            (ax_d2, "f", (-0.42, 0.0)),
        ],
        pad_x_cm=0.22,
        pad_y_cm=0.10,
    )
    bridge.track_panel_labels(labels)

    r1_handles = [
        Patch(facecolor=soft_fill(REF_TEXT_COLOR, 0.80), edgecolor="none", linewidth=0.0, label="Vs THIS-THAT C1"),
        Patch(facecolor=soft_fill(REF_GNN_COLOR, 0.80), edgecolor="none", linewidth=0.0, label="Vs standalone GNN"),
    ]
    top_leg = fig.legend(
        handles=r1_handles,
        loc="upper center",
        bbox_to_anchor=(0.546, 0.982),
        ncol=2,
        columnspacing=1.5,
        handlelength=1.4,
        handletextpad=0.45,
        fontsize=8.0,
        frameon=True,
    )
    style_legend(top_leg)

    if save_individual:
        OUT_BUILD.mkdir(parents=True, exist_ok=True)
        problems = ps.report_text_problems(
            fig,
            panel_letters=["a", "b", "c", "d", "e", "f"],
            floor=ps.FONT["floor"],
            inset_floor=ps.FONT["inset_tick"],
        )
        ps.check_alignment(
            fig,
            axes=[ax_a, ax_b, ax_c1, ax_c2, ax_d1, ax_d2],
            panel_ids=["a", "b", "c", "d", "e", "f"],
            row_groups=[["a", "b"], ["c", "d"], ["e", "f"]],
            column_groups=[["a", "c", "e"], ["b", "d", "f"]],
            require_panel_labels=True,
            tolerance_pt=1.5,
            json_out=OUT_BUILD / "fig5.alignment.json",
        )
        ps.save_figure(
            fig,
            OUT_BUILD / "fig5",
            formats=("pdf", "svg", "png"),
            png_dpi=400,
            title="Figure 5: Probability quality and selective risk",
        )
        audit = ps.audit_exported(OUT_BUILD / "fig5.pdf", min_pt=6.0, overlay=True, strict=False, quiet=False)
        print("FIG5 PROBLEMS:", problems, "AUDIT:", audit)
    else:
        ps.check_alignment(
            fig,
            axes=[ax_a, ax_b, ax_c1, ax_c2, ax_d1, ax_d2],
            panel_ids=["a", "b", "c", "d", "e", "f"],
            row_groups=[["a", "b"], ["c", "d"], ["e", "f"]],
            column_groups=[["a", "c", "e"], ["b", "d", "f"]],
            require_panel_labels=True,
            tolerance_pt=1.5,
        )

    return fig, bridge, CAPTION_NOTES, WIDTH_MM, HEIGHT_MM


if __name__ == "__main__":
    f, _, _, _, _ = build_figure5(save_individual=True)
    plt.close(f)

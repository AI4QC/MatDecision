"""Figure 4: Accuracy-latency-cost tradeoffs on composition and unbroken structure axes."""

from __future__ import annotations

from typing import Dict, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

from style import (
    BASELINE_DARK,
    COLOR_3,
    COLOR_4,
    DECISION_BLUE,
    DECISION_SLATE,
    FUSION_RED,
    GNN_SAGE,
    INK,
    MODEL_STYLE,
    OUT_BUILD,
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
)
from pptx_export import EditableFigureBridge, TrackedText

init_mpl()

WIDTH_MM = W2_CM * 10.0  # 183.0 mm
HEIGHT_MM = 172.0        # 17.2 cm

CAPTION_NOTES = (
    "Figure 4: Test AUROC versus median batch-one latency p50 (ms). "
    "On five-fold composition splits for (a) Expt-is-metal (N = 4,921) and (b) Glass (N = 5,680), bubble area scales with single-run training cost in GPU hours, dotted gray lines mark CPU LightGBM, and dashed arrows trace THIS-THAT 1.0 to JevEmbed 0.6B. "
    "Structure holdouts on (c) JARVIS MBJ (N = 3,639) and (d) JARVIS Spillage (N = 2,287) plot 13 configurations on a continuous [0, 255] ms axis with +/-1 sigma bars and peak stars: standalone GNNs, THIS-THAT C1, THIS-THAT + GNN (filled), Qwen clf. + GNN (open), Qwen 1-tok. C1 / Qwen clf. C1, and unconstrained LoRA generation (open triangle); right-edge labels note off-scale zero-shot CoT and thinking latencies (Supplemental Table S5)."
)


def _plot_comp_panel(
    ax: plt.Axes,
    task: str,
    header: str,
    ylim: Tuple[float, float],
    cost_note: str,
    df_comp: pd.DataFrame,
    bridge: EditableFigureBridge,
    *,
    show_ylabel: bool,
    show_size_legend: bool,
) -> None:
    clean_ax(ax)
    sub = df_comp[df_comp["task"] == task].set_index("model")

    # CPU LightGBM baseline (NaN latency -> horizontal dotted reference)
    lgb_auc = float(sub.loc["LightGBM", "raw_roc_auc_mean"])
    ax.axhline(lgb_auc, color=BASELINE_DARK, ls=":", lw=1.25, zorder=2)

    lat_models = ["Decider 4B v3", "THIS-THAT 1.0", "JevEmbed 0.6B", "Roost"]
    for m in lat_models:
        row = sub.loc[m]
        st = MODEL_STYLE[m]
        x = float(row["latency_p50_ms_mean"])
        y = float(row["raw_roc_auc_mean"])
        sd = float(row["raw_roc_auc_sd"])
        area = float(row["area_pt2"])

        ax.scatter(
            [x],
            [y],
            s=[area],
            color=soft_fill(st["color"], 0.80),
            edgecolors=ps.deep(st["color"]),
            linewidths=0.90,
            alpha=0.92,
            zorder=st["zorder"],
        )
        ax.errorbar(
            [x],
            [y],
            yerr=[sd],
            fmt="none",
            ecolor=INK,
            elinewidth=0.80,
            capsize=2.0,
            capthick=0.75,
            zorder=st["zorder"] + 1,
        )

    # Crisp arrow from THIS-THAT 1.0 -> JevEmbed 0.6B using proper mutation_scale
    x_tt = float(sub.loc["THIS-THAT 1.0", "latency_p50_ms_mean"])
    y_tt = float(sub.loc["THIS-THAT 1.0", "raw_roc_auc_mean"])
    x_jv = float(sub.loc["JevEmbed 0.6B", "latency_p50_ms_mean"])
    y_jv = float(sub.loc["JevEmbed 0.6B", "raw_roc_auc_mean"])
    ax.annotate(
        "",
        xy=(x_jv + 7.5, y_jv + 0.0014),
        xytext=(x_tt - 7.5, y_tt - 0.0014),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=9.5, color=INK, lw=1.0, ls="--"),
        zorder=7,
    )

    if task == "expt_is_metal":
        bridge.add_axes_text(ax, 82.0, lgb_auc + 0.0012, f"LightGBM ({lgb_auc:.4f})", fontsize=7.0, color=BASELINE_DARK, ha="center", va="bottom", use_data=True)
        bridge.add_axes_text(ax, float(sub.loc["Roost", "latency_p50_ms_mean"]) + 9.0, float(sub.loc["Roost", "raw_roc_auc_mean"]) - 0.0032, "Roost", fontsize=7.5, color=INK, ha="left", va="top", use_data=True)
        bridge.add_axes_text(ax, x_jv, y_jv - 0.0052, "JevEmbed 0.6B", fontsize=7.5, color=ps.deep(MODEL_STYLE["JevEmbed 0.6B"]["color"]), ha="center", va="top", use_data=True)
        bridge.add_axes_text(ax, x_tt + 10.0, y_tt, "THIS-THAT 1.0", fontsize=7.5, color=ps.deep(MODEL_STYLE["THIS-THAT 1.0"]["color"]), ha="left", va="center", use_data=True)
        bridge.add_axes_text(ax, float(sub.loc["Decider 4B v3", "latency_p50_ms_mean"]) - 4.0, float(sub.loc["Decider 4B v3", "raw_roc_auc_mean"]) + 0.0034, "Decider 4B v3", fontsize=7.5, color=ps.deep(MODEL_STYLE["Decider 4B v3"]["color"]), ha="center", va="bottom", use_data=True)
        bridge.add_axes_text(ax, 128.0, 0.9455, cost_note, fontsize=7.0, color=INK, ha="left", va="center", use_data=True)
    else:
        bridge.add_axes_text(ax, 132.0, lgb_auc + 0.0024, f"LightGBM ({lgb_auc:.4f})", fontsize=7.0, color=BASELINE_DARK, ha="center", va="bottom", use_data=True)
        bridge.add_axes_text(ax, float(sub.loc["Roost", "latency_p50_ms_mean"]) + 9.0, float(sub.loc["Roost", "raw_roc_auc_mean"]) + 0.0035, "Roost", fontsize=7.5, color=INK, ha="left", va="bottom", use_data=True)
        bridge.add_axes_text(ax, x_jv + 18.0, y_jv - 0.0085, "JevEmbed 0.6B", fontsize=7.5, color=ps.deep(MODEL_STYLE["JevEmbed 0.6B"]["color"]), ha="center", va="top", use_data=True)
        bridge.add_axes_text(ax, x_tt, y_tt + 0.0095, "THIS-THAT 1.0", fontsize=7.5, color=ps.deep(MODEL_STYLE["THIS-THAT 1.0"]["color"]), ha="center", va="bottom", use_data=True)
        bridge.add_axes_text(ax, float(sub.loc["Decider 4B v3", "latency_p50_ms_mean"]) - 4.0, float(sub.loc["Decider 4B v3", "raw_roc_auc_mean"]) + 0.0110, "Decider 4B v3", fontsize=7.5, color=ps.deep(MODEL_STYLE["Decider 4B v3"]["color"]), ha="center", va="bottom", use_data=True)
        bridge.add_axes_text(ax, 132.0, 0.8615, cost_note, fontsize=7.0, color=INK, ha="left", va="center", use_data=True)

    if show_size_legend:
        for idx_s, (gpu_h, area_s) in enumerate([(0.05, 85.0), (0.15, 220.0), (0.30, 420.0)]):
            bx = 14.0 + idx_s * 18.0
            by = 0.8465
            ax.scatter(
                [bx],
                [by],
                s=[area_s],
                facecolors="none",
                edgecolors=INK,
                linewidths=0.75,
                zorder=4,
            )
            bridge.add_axes_text(ax, bx, 0.8580, f"{gpu_h:.2f}", fontsize=7.0, color=INK, ha="center", va="bottom", use_data=True)
        bridge.add_axes_text(ax, 33.5, 0.8690, "GPU hours", fontsize=7.0, color=INK, ha="center", va="bottom", use_data=True)
        ax.add_patch(
            Rectangle(
                (4.5, 0.8375),
                62.5,
                0.0395,
                facecolor="none",
                edgecolor=ps.INK,
                linewidth=ps.LINE["axes"],
                zorder=3,
            )
        )

    ax.set_xlim(0.0, 222.0)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_xlabel("Median batch-one latency p50 (ms)", fontsize=9.0, labelpad=3.0)
    if show_ylabel:
        ax.set_ylabel("Test AUROC", fontsize=9.0, labelpad=3.0)
    add_panel_header(bridge, ax, header, pad_y_cm=0.14)


def _plot_struct_panel(
    ax: plt.Axes,
    dataset: str,
    header: str,
    ylim: Tuple[float, float],
    star_model: str,
    label_offsets: Dict[str, Tuple[float, float, str]],
    df_struct: pd.DataFrame,
    df_offscale: pd.DataFrame,
    bridge: EditableFigureBridge,
    *,
    show_ylabel: bool,
) -> None:
    clean_ax(ax)
    sub = df_struct[df_struct["dataset"] == dataset].set_index("model")

    for m, row in sub.iterrows():
        st = MODEL_STYLE[m]
        x = float(row["bench_p50_ms_mean"])
        xsd = float(row["bench_p50_ms_sd"])
        y = float(row["raw_roc_auc_mean"])
        ysd = float(row["raw_roc_auc_sd"])
        is_open_qfus = m.startswith("Qwen clf. + ")
        is_open_unconstr = m == "Qwen gen. (unconstr.)"
        col = COLOR_3 if is_open_qfus else (COLOR_4 if is_open_unconstr else st["color"])

        ax.errorbar(
            [x],
            [y],
            xerr=[xsd],
            yerr=[ysd],
            fmt="none",
            ecolor=col,
            elinewidth=0.85,
            capsize=1.8,
            capthick=0.70,
            zorder=st["zorder"],
        )
        mfc = "#FFFFFF" if (is_open_qfus or is_open_unconstr) else col
        mec = ps.deep(col)
        mew = 1.05 if (is_open_qfus or is_open_unconstr) else 0.70
        ax.plot(
            [x],
            [y],
            marker=st["marker"],
            markersize=st["ms"] + (0.6 if m == star_model else 0.0),
            mfc=mfc,
            mec=mec,
            mew=mew,
            ls="none",
            zorder=st["zorder"] + 1,
        )
        if m == star_model:
            dy_star = 0.0028 if dataset == "jarvis_mbj" else 0.0065
            ax.plot(
                [x],
                [y + dy_star],
                marker="*",
                markersize=7.2,
                mfc=FUSION_RED,
                mec=ps.deep(FUSION_RED),
                mew=0.45,
                ls="none",
                zorder=10,
            )

        lx, ly, ha = label_offsets[m]
        short = (
            m.replace("THIS-THAT + ", "+ ")
            .replace("Qwen clf. + ", "Q-clf+ ")
            .replace("Qwen gen. (unconstr.)", "Qwen unc.")
            .replace(" generation ", " gen. ")
            .replace(" classifier ", " clf. ")
        )
        txt_col = ps.deep(col)
        txt = ps.direct_label(
            ax,
            (x, y),
            short,
            (lx, ly),
            color=txt_col,
            ha=ha,
            va="center",
            size=7.0,
            leader=True,
        )
        bridge.items.append(TrackedText(txt, short, 7.0, txt_col, False, False, ha))

    # Right-edge off-scale callout for zero-shot CoT / thinking
    off_sub = df_offscale[df_offscale["task"] == dataset].set_index("mode")
    cot_s = float(off_sub.loc["free_cot", "p50_ms_mean"]) / 1000.0
    thk_s = float(off_sub.loc["free_thinking", "p50_ms_mean"]) / 1000.0
    off_txt = f"CoT {cot_s:.1f}s / Think {thk_s:.1f}s →"
    y_off = ylim[0] + 0.03 * (ylim[1] - ylim[0])
    bridge.add_axes_text(
        ax,
        251.0,
        y_off,
        off_txt,
        fontsize=7.0,
        color=ps.deep(COLOR_4),
        ha="right",
        va="bottom",
        use_data=True,
    )

    ax.set_xlim(0.0, 255.0)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_xlabel("Median batch-one latency p50 (ms)", fontsize=9.0, labelpad=3.0)
    if show_ylabel:
        ax.set_ylabel("Test AUROC", fontsize=9.0, labelpad=3.0)
    add_panel_header(bridge, ax, header, pad_y_cm=0.14)


def build_figure4(save_individual: bool = True):
    """Build Figure 4 (2x2 unbroken latency-accuracy-cost tradeoffs)."""
    apply_style(dense=False)
    ensure_out_dirs(include_build=save_individual)

    df_comp = pd.read_csv(SRC_DATA / "fig4_ab_comp.csv")
    df_struct = pd.read_csv(SRC_DATA / "fig4_cd_struct.csv")
    df_offscale = pd.read_csv(SRC_DATA / "fig4_cd_offscale.csv")

    w_cm = WIDTH_MM / 10.0
    h_cm = HEIGHT_MM / 10.0
    fig = ps.new_figure(w_cm, h_cm)
    bridge = EditableFigureBridge(fig, WIDTH_MM, HEIGHT_MM)

    col0_x, col1_x, col_w = 1.78, 10.58, 7.28
    row1_ytop, row1_h = 0.90, 6.25
    row2_ytop, row2_h = 9.25, 6.25

    ax_a = ps.add_axes_cm(fig, col0_x, row1_ytop, col_w, row1_h)
    ax_b = ps.add_axes_cm(fig, col1_x, row1_ytop, col_w, row1_h)
    ax_c = ps.add_axes_cm(fig, col0_x, row2_ytop, col_w, row2_h)
    ax_d = ps.add_axes_cm(fig, col1_x, row2_ytop, col_w, row2_h)

    _plot_comp_panel(
        ax_a,
        "expt_is_metal",
        "Matbench Expt-is-metal (N = 4,921)",
        (0.935, 0.968),
        "−38% p50\n−27.4% GPU·h",
        df_comp,
        bridge,
        show_ylabel=True,
        show_size_legend=False,
    )
    _plot_comp_panel(
        ax_b,
        "glass",
        "Matbench Glass (N = 5,680)",
        (0.835, 0.942),
        "−38% p50\n−38.0% GPU·h",
        df_comp,
        bridge,
        show_ylabel=False,
        show_size_legend=True,
    )

    mbj_offsets = {
        "AtomNet": (15.0, 0.9670, "left"),
        "ALIGNN": (40.0, 0.9525, "left"),
        "CGTNet-R": (15.0, 0.9300, "left"),
        "THIS-THAT C1": (84.0, 0.9755, "right"),
        "Qwen 1-tok. C1": (92.0, 0.9385, "right"),
        "Qwen classifier C1": (118.0, 0.9375, "left"),
        "THIS-THAT + AtomNet": (122.0, 0.9795, "left"),
        "THIS-THAT + ALIGNN": (154.0, 0.9735, "left"),
        "THIS-THAT + CGTNet-R": (154.0, 0.9660, "left"),
        "Qwen clf. + AtomNet": (154.0, 0.9585, "left"),
        "Qwen clf. + ALIGNN": (154.0, 0.9510, "left"),
        "Qwen clf. + CGTNet-R": (148.0, 0.9410, "left"),
        "Qwen gen. (unconstr.)": (225.0, 0.9720, "center"),
    }
    _plot_struct_panel(
        ax_c,
        "jarvis_mbj",
        "JARVIS MBJ (N = 3,639)",
        (0.924, 0.985),
        "THIS-THAT + AtomNet",
        mbj_offsets,
        df_struct,
        df_offscale,
        bridge,
        show_ylabel=True,
    )

    sp_offsets = {
        "ALIGNN": (15.0, 0.8545, "left"),
        "CGTNet-R": (15.0, 0.8065, "left"),
        "AtomNet": (15.0, 0.7885, "left"),
        "THIS-THAT C1": (84.0, 0.8640, "right"),
        "Qwen classifier C1": (68.0, 0.8220, "right"),
        "Qwen 1-tok. C1": (98.0, 0.7880, "center"),
        "THIS-THAT + ALIGNN": (156.0, 0.8720, "left"),
        "Qwen clf. + ALIGNN": (156.0, 0.8630, "left"),
        "THIS-THAT + AtomNet": (156.0, 0.8540, "left"),
        "THIS-THAT + CGTNet-R": (156.0, 0.8450, "left"),
        "Qwen clf. + AtomNet": (156.0, 0.8360, "left"),
        "Qwen clf. + CGTNet-R": (156.0, 0.8230, "left"),
        "Qwen gen. (unconstr.)": (205.0, 0.7880, "center"),
    }
    _plot_struct_panel(
        ax_d,
        "jarvis_spillage",
        "JARVIS Spillage (N = 2,287)",
        (0.768, 0.878),
        "THIS-THAT + ALIGNN",
        sp_offsets,
        df_struct,
        df_offscale,
        bridge,
        show_ylabel=False,
    )

    labels = ps.panel_labels(
        fig,
        [(ax_a, "a"), (ax_b, "b", (-0.10, 0.0)), (ax_c, "c"), (ax_d, "d", (-0.10, 0.0))],
        pad_x_cm=0.22,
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
            require_panel_labels=True,
            tolerance_pt=1.5,
            json_out=OUT_BUILD / "fig4.alignment.json",
        )
        ps.save_figure(
            fig,
            OUT_BUILD / "fig4",
            formats=("pdf", "svg", "png"),
            png_dpi=400,
            title="Figure 4: Efficiency-accuracy tradeoffs",
        )
        audit = ps.audit_exported(OUT_BUILD / "fig4.pdf", min_pt=6.0, overlay=True, strict=False, quiet=False)
        print("FIG4 PROBLEMS:", problems, "AUDIT:", audit)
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
    f, _, _, _, _ = build_figure4(save_individual=True)
    plt.close(f)

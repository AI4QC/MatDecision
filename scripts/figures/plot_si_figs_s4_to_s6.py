"""Supplementary Figures S4-S6 refactored to strict house paper-figures standards."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from style import (
    COLOR_1,
    COLOR_2,
    COLOR_3,
    COLOR_4,
    DECISION_BLUE,
    DECISION_SLATE,
    DECISION_SKY,
    FUSION_RED,
    GNN_GREEN,
    INK,
    LLM_PLUM,
    LLM_VIOLET,
    MODEL_STYLE,
    NEUTRAL_SLATE,
    OUT_BUILD,
    REF_GREY,
    SRC_DATA,
    TASK_MBJ,
    TASK_SPILL,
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

FULL_MM = W2_CM * 10.0  # 183.0 mm
SI_DIMS_MM: Dict[int, Tuple[float, float]] = {
    4: (FULL_MM, 116.0),
    5: (FULL_MM, 194.0),
    6: (FULL_MM, 190.0),
}


def _save_and_check_si(
    fig: plt.Figure,
    stem: str,
    panel_items: List[Tuple[plt.Axes, str]],
    *,
    all_axes: Optional[List[plt.Axes]] = None,
    all_ids: Optional[List[str]] = None,
    row_groups: Optional[List[List[str]]] = None,
    column_groups: Optional[List[List[str]]] = None,
    exemptions: Optional[List[Dict]] = None,
    save_individual: bool = False,
) -> None:
    axes_arg = all_axes if all_axes is not None else [ax for ax, _ in panel_items]
    ids_arg = all_ids if all_ids is not None else [lbl for _, lbl in panel_items]
    if save_individual:
        OUT_BUILD.mkdir(parents=True, exist_ok=True)
        problems = ps.report_text_problems(
            fig,
            panel_letters=[lbl for _, lbl in panel_items],
            floor=ps.FONT["floor"],
            inset_floor=ps.FONT["inset_tick"],
        )
        ps.check_alignment(
            fig,
            axes=axes_arg,
            panel_ids=ids_arg,
            row_groups=row_groups,
            column_groups=column_groups,
            exemptions=exemptions or [],
            require_panel_labels=True,
            tolerance_pt=1.5,
            json_out=OUT_BUILD / f"{stem}.alignment.json",
        )
        ps.save_figure(
            fig,
            OUT_BUILD / stem,
            formats=("pdf", "svg", "png"),
            png_dpi=400,
            title=stem,
        )
        audit = ps.audit_exported(OUT_BUILD / f"{stem}.pdf", min_pt=6.0, overlay=True, strict=False, quiet=False)
        print(f"{stem.upper()} PROBLEMS:", problems, "AUDIT:", audit)
    else:
        ps.check_alignment(
            fig,
            axes=axes_arg,
            panel_ids=ids_arg,
            row_groups=row_groups,
            column_groups=column_groups,
            exemptions=exemptions or [],
            require_panel_labels=True,
            tolerance_pt=1.5,
        )


# =============================================================================
# FS4: Low-Data Scaling & Earlier Connector Choice (183 x 116 mm)
# =============================================================================
def build_fs4(save_individual: bool = False):
    apply_style(dense=False)
    ensure_out_dirs(include_build=save_individual)

    w_mm, h_mm = SI_DIMS_MM[4]
    fig = ps.new_figure(w_mm / 10.0, h_mm / 10.0)
    bridge = EditableFigureBridge(fig, w_mm, h_mm)

    df_ld = pd.read_csv(SRC_DATA / "si_fs4_lowdata.csv")
    df_early = pd.read_csv(SRC_DATA / "si_fs4_early.csv")

    ld_models = [
        "THIS-THAT C1",
        "THIS-THAT + CGTNet-R",
        "CGTNet-R",
        "Qwen classifier C1",
        "Qwen generation C1",
    ]

    ld_colors = {
        "THIS-THAT C1": DECISION_BLUE,
        "THIS-THAT + CGTNet-R": FUSION_RED,
        "CGTNet-R": GNN_GREEN,
        "Qwen classifier C1": LLM_PLUM,
        "Qwen generation C1": LLM_VIOLET,
    }

    ax_a = ps.add_axes_cm(fig, 1.55, 2.05, 4.35, 7.80)
    ax_b = ps.add_axes_cm(fig, 6.75, 2.05, 4.35, 7.80)
    ax_c = ps.add_axes_cm(fig, 13.75, 2.05, 4.15, 7.80)

    for idx, (ax, ds, header, ylim) in enumerate(
        [
            (ax_a, "jarvis_mbj", "JARVIS MBJ: Low-data", (0.34, 1.02)),
            (ax_b, "jarvis_spillage", "JARVIS Spillage: Low-data", (0.37, 0.89)),
        ]
    ):
        clean_ax(ax)
        sub = df_ld[df_ld["dataset"] == ds]
        for m in ld_models:
            st = MODEL_STYLE[m]
            col = ld_colors[m]
            ms = sub[sub["model_display"] == m].sort_values("training_percent")
            xs = ms["training_percent"].to_numpy(dtype=float)
            ys = ms["raw_roc_auc_mean"].to_numpy(dtype=float)
            sds = ms["raw_roc_auc_sd"].to_numpy(dtype=float)
            if np.any(xs <= 0):
                raise ValueError("strictly positive training fractions required for log axis")
            ax.errorbar(
                xs,
                ys,
                yerr=sds,
                color=col,
                ls=str(st["ls"]),
                marker=str(st["marker"]),
                ms=4.5,
                mfc=col,
                mec=ps.deep(col),
                mew=0.55,
                lw=1.35 if "+" in m else 1.15,
                elinewidth=0.80,
                capsize=2.0,
                alpha=0.92,
                zorder=5 if "+" in m else 4,
            )
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1%", "10%", "100%"], fontsize=8.0)
        ax.minorticks_off()
        ax.set_xlim(0.75, 135)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Training fraction", fontsize=8.5, labelpad=2.5)
        if idx == 0:
            ax.set_ylabel("AUROC", fontsize=9.0, labelpad=2.5)
        add_panel_header(bridge, ax, header, pad_y_cm=0.14)

    ld_handles = [
        Line2D(
            [0],
            [0],
            color=ld_colors[m],
            ls=str(MODEL_STYLE[m]["ls"]),
            marker=str(MODEL_STYLE[m]["marker"]),
            mfc=ld_colors[m],
            mec=ps.deep(ld_colors[m]),
            mew=0.55,
            ms=4.0,
            lw=1.25,
            label=m.replace("THIS-THAT + ", "+ ").replace(" C1", ""),
        )
        for m in ld_models
    ]
    top_leg = fig.legend(
        handles=ld_handles,
        loc="upper center",
        bbox_to_anchor=(0.35, 0.988),
        ncol=5,
        fontsize=7.5,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.75,
        frameon=True,
    )
    style_legend(top_leg)

    clean_ax(ax_c)
    order_keys = ["D8", "D0", "D7", "GNN", "F2-D0", "F1-D8", "F1-D0", "F1-D7"]
    disp_labels = [
        "JevEmbed (D8)",
        "THIS-THAT (D0)",
        "Decider 4B (D7)",
        "CGTNet-R",
        "F2 Token (D0)",
        "F1 Concat (D8)",
        "F1 Concat (D0)",
        "F1 Concat (D7)",
    ]
    y = np.arange(len(order_keys), dtype=float)
    h = 0.31
    x0_bar = 0.72

    mbj_e = df_early[df_early["task"] == "jarvis_mbj"].set_index("model")
    sp_e = df_early[df_early["task"] == "jarvis_spillage"].set_index("model")

    mbj_vals = [float(mbj_e.loc[k, "raw_roc_auc_mean"]) for k in order_keys]
    sp_vals = [float(sp_e.loc[k, "raw_roc_auc_mean"]) for k in order_keys]
    bars_m = ax_c.barh(y + 0.175, [v - x0_bar for v in mbj_vals], left=x0_bar, height=h, label="MBJ", zorder=3)
    style_bars(bars_m, TASK_MBJ, opaque=True)
    bars_s = ax_c.barh(y - 0.175, [v - x0_bar for v in sp_vals], left=x0_bar, height=h, label="Spillage", zorder=3)
    style_bars(bars_s, TASK_SPILL, opaque=True)

    # Vector star right of F1 Concat (D0) bar tip (matching Color 1 MBJ bar)
    idx_star = order_keys.index("F1-D0")
    ax_c.plot(
        mbj_vals[idx_star] + 0.015,
        y[idx_star] + 0.175,
        marker="*",
        ms=6.5,
        mfc=COLOR_1,
        mec=ps.deep(COLOR_1),
        mew=0.45,
        ls="none",
        zorder=8,
    )

    ax_c.set_yticks(y)
    ax_c.set_yticklabels(disp_labels, fontsize=7.5)
    ax_c.set_xlim(x0_bar, 1.01)
    ax_c.set_ylim(-0.6, len(order_keys) - 0.3)
    ax_c.set_xticks([0.75, 0.85, 0.95])
    ax_c.set_xlabel("AUROC (Early split)", fontsize=8.5, labelpad=2.5)
    leg_c = ax_c.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.08),
        ncol=2,
        fontsize=7.5,
        handlelength=1.0,
        columnspacing=0.7,
        frameon=True,
    )
    style_legend(leg_c)
    add_panel_header(bridge, ax_c, "Early split & F1 vs F2", pad_y_cm=0.14)

    labels = ps.panel_labels(fig, [(ax_a, "a"), (ax_b, "b", (-0.12, 0.0)), (ax_c, "c")], pad_x_cm=0.20, pad_y_cm=0.14)
    bridge.track_panel_labels(labels)

    _save_and_check_si(
        fig,
        "fig_s4",
        [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")],
        row_groups=[["a", "b", "c"]],
        exemptions=[{"panels": ["a", "b", "c"], "checks": ["panel-width", "horizontal-gutter"], "reason": "Panel c carries horizontal model tick labels."}],
        save_individual=save_individual,
    )

    notes = (
        "Supplementary Figure S4 | Low-data scaling curves and earlier connector comparisons. "
        "a, b, Three-seed mean AUROC (+/-1 sigma) at 1%, 10%, and 100% training fractions on JARVIS MBJ and Spillage. "
        "c, Earlier single-split comparison (MBJ blue, Spillage green) across standalone decision models, CGTNet-R, graph-token injection (F2), and frozen concatenation (F1, blue star)."
    )
    return fig, bridge, notes, w_mm, h_mm


# =============================================================================
# FS5: Input View Ablations, Token Audit, and Convergence (183 x 194 mm)
# =============================================================================
def build_fs5(save_individual: bool = False):
    apply_style(dense=True)
    ensure_out_dirs(include_build=save_individual)

    w_mm, h_mm = SI_DIMS_MM[5]
    fig = ps.new_figure(w_mm / 10.0, h_mm / 10.0)
    bridge = EditableFigureBridge(fig, w_mm, h_mm)

    df_info = pd.read_csv(SRC_DATA / "si_fs5_info.csv")
    df_tok = pd.read_csv(SRC_DATA / "si_fs5_tokens.csv")
    df_curv = pd.read_csv(SRC_DATA / "si_fs5_curves.csv")

    fam_col = {
        "THIS-THAT": COLOR_1,
        "Qwen gen": COLOR_2,
        "Qwen clf": COLOR_3,
    }

    col0_x, col1_x, col_w = 3.25, 11.45, 6.42
    r1_ytop, r1_h = 2.00, 4.55
    r2_ytop, r2_h = 8.00, 4.55
    r3_ytop, r3_h = 14.00, 4.55

    ax_a1 = ps.add_axes_cm(fig, col0_x, r1_ytop, col_w, r1_h)
    ax_a2 = ps.add_axes_cm(fig, col1_x, r1_ytop, col_w, r1_h)
    ax_b1 = ps.add_axes_cm(fig, col0_x, r2_ytop, col_w, r2_h)
    ax_b2 = ps.add_axes_cm(fig, col1_x, r2_ytop, col_w, r2_h)
    ax_c1 = ps.add_axes_cm(fig, col0_x, r3_ytop, col_w, r3_h)
    ax_c2 = ps.add_axes_cm(fig, col1_x, r3_ytop, col_w, r3_h)

    for col_idx, (ax, ds, header, xlim) in enumerate(
        [
            (ax_a1, "jarvis_mbj", "JARVIS MBJ: View contrasts", (-0.012, 0.018)),
            (ax_a2, "jarvis_spillage", "JARVIS Spillage: View contrasts", (-0.038, 0.048)),
        ]
    ):
        clean_ax(ax)
        ax.axvline(0.0, color=REF_GREY, ls="--", lw=0.85, zorder=1)
        sub = df_info[df_info["dataset"] == ds].reset_index(drop=True)
        y = np.arange(len(sub), dtype=float)[::-1]
        ylabels = []
        for idx, r in sub.iterrows():
            yi = float(y[idx])
            fdisp = str(r["family_display"])
            col = fam_col[fdisp]
            est, lo, hi = float(r["delta_auc"]), float(r["delta_auc_lo"]), float(r["delta_auc_hi"])
            excl = bool(r["excludes_zero"])
            ax.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="none", ecolor=col, elinewidth=1.25, capsize=2.0, capthick=0.85, zorder=4)
            ax.plot(
                est,
                yi,
                marker="o",
                ms=4.3,
                mfc=col if excl else "#FFFFFF",
                mec=ps.deep(col) if excl else col,
                mew=1.05,
                ls="none",
                zorder=6,
            )
            ylabels.append(f"{fdisp} / {r['contrast']}")
        ax.set_yticks(y)
        ax.set_yticklabels(ylabels if col_idx == 0 else [], fontsize=7.0)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, len(sub) - 0.4)
        ax.set_xlabel("Paired ΔAUROC (95% CI)", fontsize=8.5, labelpad=2.5)
        add_panel_header(bridge, ax, header, pad_y_cm=0.14)

    views_order = ["c0", "c1", "c2", "random", "c3"]
    view_labels = ["C0 (Comp.)", "C1 (Cell)", "C2 (Coords)", "Random C2", "C3 (Audit)"]
    tok_fams = [
        ("this_that", "THIS-THAT", COLOR_1, 0.22),
        ("qwen35_generation", "Qwen gen", COLOR_2, 0.0),
        ("qwen35_classifier", "Qwen clf", COLOR_3, -0.22),
    ]
    for col_idx, (ax, ds_key, header) in enumerate(
        [
            (ax_b1, "phase2_jarvis_mbj", "JARVIS MBJ: Token audit"),
            (ax_b2, "phase2_jarvis_spillage", "JARVIS Spillage: Token audit"),
        ]
    ):
        clean_ax(ax)
        sub = df_tok[df_tok["dataset"] == ds_key]
        agg_tok = (
            sub.groupby(["family", "view"], as_index=False)
            .agg(t_min=("min_tokens", "min"), t_med=("median_tokens", "median"), t_max=("max_tokens", "max"))
            .set_index(["family", "view"])
        )
        y = np.arange(len(views_order), dtype=float)[::-1]
        for fk, flab, col, dy in tok_fams:
            for idx, vw in enumerate(views_order):
                rec = agg_tok.loc[(fk, vw)]
                yi = float(y[idx]) + dy
                ax.plot([float(rec["t_min"]), float(rec["t_max"])], [yi, yi], color=col, lw=1.30, alpha=0.88, zorder=3)
                ax.plot(float(rec["t_med"]), yi, marker="o", ms=3.8, mfc=col, mec=ps.deep(col), mew=0.55, ls="none", zorder=5)

        bridge.add_axes_text(
            ax, 0.97, 0.94, "0% over-budget",
            fontsize=7.0, color=INK, ha="right", va="top", use_data=False,
        )
        ax.set_yticks(y)
        ax.set_yticklabels(view_labels if col_idx == 0 else [], fontsize=7.5)
        ax.set_xlim(0.0, 2650.0)
        ax.set_ylim(-0.6, len(views_order) - 0.4)
        ax.set_xlabel("Prompt length (min-median-max tokens)", fontsize=8.5, labelpad=2.5)
        add_panel_header(bridge, ax, header, pad_y_cm=0.14)

    view_styles = [
        ("C0", COLOR_1, "--", "C0 (Comp.)"),
        ("C1", COLOR_2, "-", "C1 (Lattice)"),
        ("C2", COLOR_3, ":", "C2 (Coords)"),
    ]
    for col_idx, (ax, ds, header) in enumerate(
        [
            (ax_c1, "jarvis_mbj", "JARVIS MBJ: THIS-THAT convergence"),
            (ax_c2, "jarvis_spillage", "JARVIS Spillage: THIS-THAT convergence"),
        ]
    ):
        clean_ax(ax)
        sub = df_curv[(df_curv["dataset"] == ds) & (df_curv["family"] == "this_that")]
        for vw, col, ls, lab in view_styles:
            vs = sub[sub["view"] == vw].sort_values("epoch")
            ep = vs["epoch"].to_numpy(dtype=float) + 1.0
            ym = vs["val_nll_mean"].to_numpy(dtype=float)
            ysd = vs["val_nll_sd"].fillna(0.0).to_numpy(dtype=float)
            ax.plot(ep, ym, color=col, ls=ls, lw=1.40, label=lab, zorder=4)
            ax.fill_between(ep, ym - ysd, ym + ysd, color=col, alpha=0.14, lw=0.0, zorder=2)
            best_ep = float(vs["best_val_epoch_mean"].iloc[0]) + 1.0
            idx_b = int(np.argmin(np.abs(ep - best_ep)))
            ax.plot(ep[idx_b], ym[idx_b], marker="*", ms=6.2, mfc=col, mec=ps.deep(col), mew=0.50, ls="none", zorder=6)

        max_ep = int(max(sub["epoch"].max() + 1, 5))
        ax.set_xticks(list(range(1, max_ep + 1, 2)))
        ax.set_xlabel("Training epoch (star: mean best val.)", fontsize=8.5, labelpad=2.5)
        if col_idx == 0:
            ax.set_ylim(0.20, 1.72)
            ax.set_ylabel("Validation NLL", fontsize=8.5, labelpad=2.5)
            leg_c1 = ax.legend(loc="upper right", fontsize=7.5, frameon=True)
            style_legend(leg_c1)
        add_panel_header(bridge, ax, header, pad_y_cm=0.14)

    labels = ps.panel_labels(fig, [(ax_a1, "a"), (ax_b1, "b"), (ax_c1, "c")], pad_x_cm=0.18, pad_y_cm=0.14)
    bridge.track_panel_labels(labels)

    top_handles = [
        Line2D([0], [0], color=COLOR_1, marker="o", mfc=COLOR_1, mec=ps.deep(COLOR_1), ms=4.5, lw=1.3, label="THIS-THAT"),
        Line2D([0], [0], color=COLOR_2, marker="o", mfc=COLOR_2, mec=ps.deep(COLOR_2), ms=4.5, lw=1.3, label="Qwen generation"),
        Line2D([0], [0], color=COLOR_3, marker="o", mfc=COLOR_3, mec=ps.deep(COLOR_3), ms=4.5, lw=1.3, label="Qwen classifier"),
        Line2D([0], [0], color="none", marker="o", mfc="#FFFFFF", mec=INK, ms=4.5, ls="none", label="CI spans 0"),
    ]
    top_leg = fig.legend(
        handles=top_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.990),
        ncol=4,
        fontsize=7.5,
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=1.0,
        frameon=True,
    )
    style_legend(top_leg)

    _save_and_check_si(
        fig,
        "fig_s5",
        [(ax_a1, "a"), (ax_b1, "b"), (ax_c1, "c")],
        all_axes=[ax_a1, ax_a2, ax_b1, ax_b2, ax_c1, ax_c2],
        all_ids=["a", "a2", "b", "b2", "c", "c2"],
        row_groups=[["a", "a2"], ["b", "b2"], ["c", "c2"]],
        column_groups=[["a", "b", "c"], ["a2", "b2", "c2"]],
        exemptions=[{"panels": ["a2", "b2", "c2"], "checks": ["panel-label"], "reason": "Spillage subpanels share row labels."}],
        save_individual=save_individual,
    )

    notes = (
        "Supplementary Figure S5 | Prompt-view ablations, token-length bounds, and validation loss curves. "
        "a, Cluster-bootstrap delta AUROC (C1-C0, C2-C0, C2-C1) for THIS-THAT 1.0 (blue), Qwen generation (green), and Qwen classifier (coral red). "
        "b, Minimum-to-maximum token spans and median circles over 443,115 audited prompts (0% over-budget). "
        "c, Three-seed validation NLL curves (+/-1 sigma) across five epochs for THIS-THAT C0 (blue), C1 (green), and C2 (coral red)."
    )
    return fig, bridge, notes, w_mm, h_mm


# =============================================================================
# FS6: Synthetic Probes, Interventions, & Polymorph Diagnostics (183 x 182 mm)
# =============================================================================
def build_fs6(save_individual: bool = False):
    apply_style(dense=False)
    ensure_out_dirs(include_build=save_individual)

    w_mm, h_mm = SI_DIMS_MM[6]
    fig = ps.new_figure(w_mm / 10.0, h_mm / 10.0)
    bridge = EditableFigureBridge(fig, w_mm, h_mm)

    df_syn = pd.read_csv(SRC_DATA / "si_fs6_synth.csv")
    df_mech = pd.read_csv(SRC_DATA / "si_fs6_mech.csv")
    df_pairs = pd.read_csv(SRC_DATA / "si_fs6_pairs.csv")
    df_cov = pd.read_csv(SRC_DATA / "si_fs6_cov.csv")

    col0_x, col1_x, col_w = 2.85, 11.20, 6.65
    r1_ytop, r1_h = 1.45, 6.35
    r2_ytop, r2_h = 10.45, 6.35

    ax_a = ps.add_axes_cm(fig, col0_x, r1_ytop, col_w, r1_h)
    ax_b = ps.add_axes_cm(fig, col1_x, r1_ytop, col_w, r1_h)
    ax_c = ps.add_axes_cm(fig, col0_x, r2_ytop, col_w, r2_h)
    ax_d = ps.add_axes_cm(fig, col1_x, r2_ytop, col_w, r2_h)

    # Panel a: Synthetic geometry probe
    clean_ax(ax_a)
    syn_styles = [
        ("THIS-THAT C0 matched", COLOR_1, "o", "-", "THIS-THAT C0"),
        ("THIS-THAT C2", COLOR_1, "s", "--", "THIS-THAT C2"),
        ("CGTNet", COLOR_2, "D", ":", "CGTNet-R"),
        ("THIS-THAT C0 + CGTNet", COLOR_3, "o", "-", "C0 + CGTNet-R"),
        ("Qwen generation C2", COLOR_4, "^", "--", "Qwen gen C2"),
        ("Qwen classifier C2", COLOR_4, "v", ":", "Qwen clf C2"),
    ]
    for m_key, col, mk, ls, lab in syn_styles:
        ms = df_syn[df_syn["model"] == m_key].sort_values("alpha")
        ax_a.errorbar(
            ms["alpha"].to_numpy(dtype=float),
            ms["raw_roc_auc_mean"].to_numpy(dtype=float),
            yerr=ms["raw_roc_auc_sd"].to_numpy(dtype=float),
            color=col,
            marker=mk,
            ls=ls,
            ms=4.3,
            mfc=col,
            mec=ps.deep(col),
            mew=0.50,
            lw=1.35 if "CGTNet" in m_key else 1.15,
            capsize=1.8,
            label=lab,
            zorder=5 if "CGTNet" in m_key else 4,
        )
    ax_a.axhline(0.50, color=REF_GREY, ls=":", lw=0.85, zorder=1)
    ax_a.set_xticks([0.0, 0.5, 1.0])
    ax_a.set_xticklabels(["0.0\n(Geom.)", "0.5\n(Mixed)", "1.0\n(Comp.)"], fontsize=7.5)
    ax_a.set_xlim(-0.08, 1.08)
    ax_a.set_ylim(0.32, 1.04)
    ax_a.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("AUROC", fontsize=8.5, labelpad=2.5)
    ax_a.set_xlabel("Composition weight α", fontsize=8.5, labelpad=2.5)
    style_legend(ax_a.legend(loc="lower right", fontsize=7.0, ncol=2, frameon=True, columnspacing=0.6))
    add_panel_header(bridge, ax_a, "Synthetic geometry probe", pad_y_cm=0.14)

    # Panel b: 30 graph interventions
    clean_ax(ax_b)
    ax_b.axvline(0.0, color=REF_GREY, ls="--", lw=0.85, zorder=1)
    ds_order = ["alpha_0", "alpha_0p5", "alpha_1", "jarvis_mbj", "jarvis_spillage"]
    ds_disp = ["a = 0.0", "a = 0.5", "a = 1.0", "MBJ", "Spillage"]
    y_b = np.arange(len(ds_order), dtype=float)[::-1]

    for idx, ds in enumerate(ds_order):
        yi = float(y_b[idx])
        for interv, col, dy in [
            ("mismatched_graph", COLOR_1, 0.17),
            ("zero_graph_embedding", COLOR_2, -0.17),
        ]:
            sub = df_mech[(df_mech["dataset"] == ds) & (df_mech["intervention"] == interv)]
            vals = sub["accuracy_difference"].to_numpy(dtype=float)
            bar_m = ax_b.barh(yi + dy, float(np.mean(vals)), height=0.26, zorder=2)
            style_bars(bar_m, col, opaque=True)
            for _, mr in sub.iterrows():
                is_strict = mr["protocol"] == "strict_original_baseline"
                ax_b.plot(
                    float(mr["accuracy_difference"]),
                    yi + dy,
                    marker="o" if is_strict else "D",
                    ms=4.2 if is_strict else 4.8,
                    mfc=col if is_strict else "#FFFFFF",
                    mec=ps.deep(col) if is_strict else col,
                    mew=1.05,
                    ls="none",
                    zorder=5,
                )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(ds_disp, fontsize=8.0)
    ax_b.set_xlim(-0.56, 0.05)
    ax_b.set_ylim(-0.6, len(ds_order) - 0.4)
    ax_b.set_xlabel("ΔAccuracy under graph intervention", fontsize=8.5, labelpad=2.5)
    b_handles = [
        Line2D([0], [0], marker="o", mfc=COLOR_1, mec=ps.deep(COLOR_1), ms=4.3, ls="none", label="Mismatch (strict)"),
        Line2D([0], [0], marker="o", mfc=COLOR_2, mec=ps.deep(COLOR_2), ms=4.3, ls="none", label="Zero emb. (strict)"),
        Line2D([0], [0], marker="D", mfc="#FFFFFF", mec=COLOR_2, ms=4.5, ls="none", label="Zero emb. (seed 42 diag.)"),
    ]
    style_legend(ax_b.legend(loc="lower left", handles=b_handles, fontsize=7.0, frameon=True))
    add_panel_header(bridge, ax_b, "30 graph interventions", pad_y_cm=0.14)

    # Panel c: Strict polymorph pair ranking
    clean_ax(ax_c)
    ax_c.axvline(0.50, color=REF_GREY, ls="--", lw=0.85, zorder=1)
    p_models = [
        "THIS-THAT C1",
        "Qwen classifier C1",
        "Qwen generation C1",
        "CGTNet-R",
        "AtomNet",
        "ALIGNN",
        "THIS-THAT + CGTNet-R",
        "THIS-THAT + AtomNet",
        "THIS-THAT + ALIGNN",
    ]
    p_short = [m.replace("THIS-THAT + ", "+ ").replace(" C1", "") for m in p_models]
    y_c = np.arange(len(p_models), dtype=float)[::-1]
    mbj_p = df_pairs[df_pairs["dataset"] == "jarvis_mbj"].set_index("model_display")
    sp_p = df_pairs[df_pairs["dataset"] == "jarvis_spillage"].set_index("model_display")

    for idx, m in enumerate(p_models):
        yi = float(y_c[idx])
        for sub_p, col, mk, dy, lab in [
            (mbj_p, TASK_MBJ, "o", 0.16, "MBJ (74 pairs)"),
            (sp_p, TASK_SPILL, "s", -0.16, "Spillage (66 pairs)"),
        ]:
            rm, rsd = float(sub_p.loc[m, "pair_ranking_mean"]), float(sub_p.loc[m, "pair_ranking_seed_sd"])
            ax_c.errorbar(
                rm,
                yi + dy,
                xerr=rsd,
                fmt=mk,
                ms=3.9,
                mfc=col,
                mec=ps.deep(col),
                mew=0.50,
                ecolor=col,
                elinewidth=0.85,
                capsize=1.6,
                label=lab if idx == 0 else None,
                zorder=5,
            )

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(p_short, fontsize=7.5)
    ax_c.set_xlim(0.35, 0.80)
    ax_c.set_ylim(-0.6, len(p_models) - 0.2)
    ax_c.set_xlabel("Pair ranking accuracy", fontsize=8.5, labelpad=2.5)
    leg_c6 = ax_c.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.08),
        ncol=2,
        fontsize=7.0,
        handlelength=1.0,
        columnspacing=0.6,
        frameon=True,
    )
    style_legend(leg_c6)
    add_panel_header(bridge, ax_c, "Polymorph pair ranking", pad_y_cm=0.14)

    # Panel d: Donor coverage
    clean_ax(ax_d)
    parts = ["train", "val", "cal", "test"]
    x_d = np.arange(len(parts), dtype=float)
    w_bar = 0.175
    cov_mbj = df_cov[df_cov["task"] == "jarvis_mbj"].set_index("partition")
    cov_sp = df_cov[df_cov["task"] == "jarvis_spillage"].set_index("partition")

    mbj_any = [100.0 * float(cov_mbj.loc[p, "any_donor"]) / float(cov_mbj.loc[p, "n"]) for p in parts]
    mbj_strict = [100.0 * float(cov_mbj.loc[p, "same_atom_coverage"]) for p in parts]
    sp_any = [100.0 * float(cov_sp.loc[p, "any_donor"]) / float(cov_sp.loc[p, "n"]) for p in parts]
    sp_strict = [100.0 * float(cov_sp.loc[p, "same_atom_coverage"]) for p in parts]

    b1 = ax_d.bar(x_d - 1.56 * w_bar, mbj_any, width=w_bar, label="MBJ any comp.", zorder=3)
    style_bars(b1, COLOR_1, opaque=True)
    b2 = ax_d.bar(x_d - 0.52 * w_bar, mbj_strict, width=w_bar, label="MBJ same-atom", zorder=3)
    style_bars(b2, COLOR_2, opaque=True)
    b3 = ax_d.bar(x_d + 0.52 * w_bar, sp_any, width=w_bar, label="Spill. any comp.", zorder=3)
    style_bars(b3, COLOR_3, opaque=True)
    b4 = ax_d.bar(x_d + 1.56 * w_bar, sp_strict, width=w_bar, label="Spill. same-atom", zorder=3)
    style_bars(b4, COLOR_4, opaque=True)

    from pptx_export import TrackedText

    t_mbj = ps.direct_label(
        ax_d,
        (3 - 0.52 * w_bar, mbj_strict[3]),
        f"{mbj_strict[3]:.1f}%",
        (3 - 0.52 * w_bar, 42.5),
        color=ps.deep(COLOR_2),
        ha="center",
        va="bottom",
        size=7.0,
        leader=True,
    )
    t_sp = ps.direct_label(
        ax_d,
        (3 + 1.56 * w_bar, sp_strict[3]),
        f"{sp_strict[3]:.1f}%",
        (3 + 2.5 * w_bar, 29.8),
        color=ps.deep(COLOR_4),
        ha="center",
        va="bottom",
        size=7.0,
        leader=True,
    )
    bridge.items.append(TrackedText(t_mbj, f"{mbj_strict[3]:.1f}%", 7.0, ps.deep(COLOR_2), False, False, "center"))
    bridge.items.append(TrackedText(t_sp, f"{sp_strict[3]:.1f}%", 7.0, ps.deep(COLOR_4), False, False, "center"))

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(["Train", "Val", "Cal", "Test"], fontsize=8.0)
    ax_d.set_xlim(-0.55, 3.85)
    ax_d.set_ylim(0, 52)
    ax_d.set_ylabel("Donor coverage (%)", fontsize=8.5, labelpad=2.5)
    ax_d.set_xlabel("Dataset partition", fontsize=8.5, labelpad=2.5)
    style_legend(ax_d.legend(loc="upper left", ncol=2, fontsize=7.0, frameon=True, columnspacing=0.6, handlelength=1.0))
    add_panel_header(bridge, ax_d, "Same-composition donor coverage", pad_y_cm=0.14)

    labels = ps.panel_labels(fig, [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")], pad_x_cm=0.18, pad_y_cm=0.14)
    bridge.track_panel_labels(labels)

    _save_and_check_si(
        fig,
        "fig_s6",
        [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")],
        row_groups=[["a", "b"], ["c", "d"]],
        column_groups=[["a", "c"], ["b", "d"]],
        save_individual=save_individual,
    )

    notes = (
        "Supplementary Figure S6 | Synthetic geometry probes, graph perturbations, and polymorph diagnostics. "
        "a, Three-seed mean AUROC (+/-1 sigma) over composition weight alpha following priority 1-4 (blue THIS-THAT, green CGTNet-R, coral-red fusion, violet Qwen). b, Fractional accuracy shifts (delta Acc.) for 30 mismatched-graph (blue) and zero-embedding (green) perturbations; open diamond marks paired seed-42 MBJ zero-graph run. "
        "c, Pair-ranking accuracy on opposite-label test polymorph pairs (74 MBJ blue circles, 66 Spillage green squares). "
        "d, Percentage of split entries sharing formula or both formula and unit-cell atom count following priority 1-4 (blue, green, coral red, violet)."
    )
    return fig, bridge, notes, w_mm, h_mm


if __name__ == "__main__":
    for fn in (build_fs4, build_fs5, build_fs6):
        f, _, _, _, _ = fn(save_individual=True)
        plt.close(f)

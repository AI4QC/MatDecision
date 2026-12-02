"""Supplementary Figures S1-S3 refactored to strict house paper-figures standards."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

from style import (
    COLOR_1,
    COLOR_2,
    COLOR_3,
    COLOR_4,
    COLOR_GREY,
    DECISION_BLUE,
    DECISION_SKY,
    DECISION_SLATE,
    FUSION_RED,
    GNN_GREEN,
    INK,
    LLM_PLUM,
    LLM_VIOLET,
    MODEL_STYLE,
    NEUTRAL_SLATE,
    OUT_BUILD,
    REF_GREY,
    SPLIT_CAL,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    SRC_DATA,
    TEXT_2,
    W2_CM,
    ZEBRA,
    add_panel_header,
    apply_style,
    clean_ax,
    ensure_out_dirs,
    init_mpl,
    ps,
    soft_fill,
    style_legend,
)
from pptx_export import EditableFigureBridge

init_mpl()

FULL_MM = W2_CM * 10.0  # 183.0 mm
SI_DIMS_MM: Dict[int, Tuple[float, float]] = {
    1: (FULL_MM, 114.0),
    2: (FULL_MM, 214.0),
    3: (FULL_MM, 205.0),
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
# FS1: Dataset Partitions and Input Views (183 x 114 mm)
# =============================================================================
def build_fs1(save_individual: bool = False):
    apply_style(dense=False)
    ensure_out_dirs(include_build=save_individual)

    w_mm, h_mm = SI_DIMS_MM[1]
    fig = ps.new_figure(w_mm / 10.0, h_mm / 10.0)
    bridge = EditableFigureBridge(fig, w_mm, h_mm)

    df_part = pd.read_csv(SRC_DATA / "si_fs1_partitions.csv")
    df_tok = pd.read_csv(SRC_DATA / "si_fs1_views.csv")

    ax_a = ps.add_axes_cm(fig, 2.55, 1.55, 6.45, 8.15)
    ax_b = ps.add_axes_cm(fig, 9.85, 1.55, 8.05, 8.15)

    clean_ax(ax_a)
    y = np.arange(len(df_part), dtype=float)[::-1]
    left = np.zeros(len(df_part), dtype=float)
    split_specs = [
        ("train_n", "Train", SPLIT_TRAIN),
        ("val_n", "Val", SPLIT_VAL),
        ("cal_n", "Cal", SPLIT_CAL),
        ("test_n", "Test", SPLIT_TEST),
    ]
    for col, lab, color in split_specs:
        vals = df_part[col].to_numpy(dtype=float)
        ax_a.barh(
            y,
            vals,
            left=left,
            height=0.52,
            color=soft_fill(color, 0.80),
            edgecolor="none",
            linewidth=0.0,
            label=lab,
            zorder=3,
        )
        left += vals

    for idx, (_, r) in enumerate(df_part.iterrows()):
        yi = float(y[idx])
        tot = int(r["total_n"])
        cl_txt = f" ({int(r['clusters_test']):,} cl.)" if pd.notna(r["clusters_test"]) else " (5-fold)"
        bridge.add_axes_text(
            ax_a, tot + 450.0, yi, f"{tot:,}{cl_txt}",
            fontsize=7.0, color=INK, ha="left", va="center", use_data=True,
        )

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(df_part["display"].tolist(), fontsize=8.0)
    ax_a.set_xlim(0, 32500)
    ax_a.set_ylim(-0.6, len(df_part) - 0.1)
    ax_a.set_xticks([0, 5000, 10000, 15000, 20000, 25000])
    ax_a.set_xticklabels(["0", "5k", "10k", "15k", "20k", "25k"], fontsize=8.0)
    ax_a.set_xlabel("Materials count", fontsize=9.0, labelpad=3.0)
    leg = ax_a.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=4,
        fontsize=7.5,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.7,
        frameon=True,
    )
    style_legend(leg)
    add_panel_header(bridge, ax_a, "Benchmark partitions", pad_y_cm=0.14)

    # Panel b: Open-canvas C0/C1/C2 view hierarchy cards
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 100)
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    ax_b.axis("off")

    tok_med = df_tok[df_tok["view"].isin(["c0", "c1", "c2"])].groupby("view")["median_tokens"].agg(["min", "max"])
    cards = [
        ("c0", 69.0, 28.0, "View C0: Composition + atom count", "Element fractions (by Z) + unit-cell atom count", COLOR_1, 0.12),
        ("c1", 36.0, 28.0, "View C1: Composition + unit cell", "Adds lattice lengths, angles, volume/atom, density", COLOR_2, 0.12),
        ("c2", 3.0, 28.0, "View C2: C1 + fractional coords", "Adds atomic numbers and fractional site coordinates", COLOR_3, 0.12),
    ]
    for vw, yb, hb, hdr, desc, col, fill_wt in cards:
        tmin = int(round(float(tok_med.loc[vw, "min"])))
        tmax = int(round(float(tok_med.loc[vw, "max"])))
        edge_col = ps.deep(col)
        hdr_col = ps.deep(col)
        patch = FancyBboxPatch(
            (1.0, yb), 98.0, hb,
            boxstyle="round,pad=0.0,rounding_size=2.2",
            facecolor=soft_fill(col, fill_wt),
            edgecolor=edge_col,
            linewidth=0.75,
            zorder=2,
        )
        ax_b.add_patch(patch)
        bridge.add_axes_text(ax_b, 4.5, yb + hb - 6.5, hdr, fontsize=8.0, color=hdr_col, ha="left", va="center", use_data=True)
        bridge.add_axes_text(ax_b, 4.5, yb + hb - 14.5, desc, fontsize=7.0, color=INK, ha="left", va="center", use_data=True)
        bridge.add_axes_text(ax_b, 4.5, yb + 5.5, f"Median prompt budget: {tmin}-{tmax} tokens", fontsize=7.0, color=INK if vw == "c2" else TEXT_2, ha="left", va="center", use_data=True)

    add_panel_header(bridge, ax_b, "Structured prompt hierarchy", pad_y_cm=0.14)

    labels = ps.panel_labels(fig, [(ax_a, "a"), (ax_b, "b", (-0.34, 0.0))], pad_x_cm=0.16, pad_y_cm=0.14)
    bridge.track_panel_labels(labels)

    _save_and_check_si(
        fig,
        "fig_s1",
        [(ax_a, "a"), (ax_b, "b")],
        row_groups=[["a", "b"]],
        exemptions=[{"panels": ["a", "b"], "checks": ["panel-width"], "reason": "Bar chart paired with prompt schematic."}],
        save_individual=save_individual,
    )

    notes = (
        "Supplementary Figure S1 | Dataset split counts and nested prompt templates. "
        "In a, stacked horizontal bars show training (blue), validation (green), calibration (coral red), and test (violet) sample counts across five-fold composition splits and composition-cluster structure splits, with total sizes and cluster counts at bar ends. "
        "b, Nested text views from stoichiometry only (C0, blue) to unit-cell geometry (C1, green) and fractional coordinates (C2, coral red) with median token ranges."
    )
    return fig, bridge, notes, w_mm, h_mm


# =============================================================================
# FS2: All 54 Paired Cluster-Bootstrap Contrasts (183 x 214 mm)
# =============================================================================
def _plot_fs2_block(
    ax: plt.Axes,
    df_sub: pd.DataFrame,
    seeds_df: pd.DataFrame,
    fam_colors: Dict[str, str],
    xlim: Tuple[float, float],
    header: str,
    bridge: EditableFigureBridge,
) -> None:
    clean_ax(ax)
    ax.axvline(0.0, color=REF_GREY, ls="--", lw=0.85, zorder=1)

    n_rows = len(df_sub)
    ys = np.arange(n_rows, dtype=float)[::-1]
    labels: List[str] = []
    seed_dy = [-0.14, 0.0, 0.14]

    for idx, (_, row) in enumerate(df_sub.iterrows()):
        yi = float(ys[idx])
        col = fam_colors.get(str(row["family"]), INK)
        est = float(row["delta_auc"])
        lo = float(row["delta_auc_lo"])
        hi = float(row["delta_auc_hi"])
        excl = bool(row["excludes_zero_auc"])
        indep = str(row.get("contains_independent_diagnostic", "")) == "True"

        ax.errorbar(
            est,
            yi,
            xerr=[[est - lo], [hi - est]],
            fmt="none",
            ecolor=col,
            elinewidth=1.20,
            capsize=2.0,
            capthick=0.85,
            zorder=4,
        )
        mk = "D" if indep else "o"
        ax.plot(
            est,
            yi,
            marker=mk,
            markersize=4.4,
            mfc=col if (excl and not indep) else "#FFFFFF",
            mec=ps.deep(col) if excl else col,
            mew=1.05,
            ls="none",
            zorder=6,
        )
        s_rows = seeds_df[
            (seeds_df["dataset"] == row["dataset"])
            & (seeds_df["family"] == row["family"])
            & (seeds_df["contrast"] == row["contrast"])
        ].sort_values("seed")
        for s_idx, (_, sr) in enumerate(s_rows.iterrows()):
            ax.plot(
                float(sr["delta_auc"]),
                yi + seed_dy[s_idx % len(seed_dy)],
                marker="o",
                markersize=2.4,
                mfc=soft_fill(col, 0.6),
                mec=ps.deep(col),
                mew=0.4,
                alpha=0.75,
                ls="none",
                zorder=5,
            )
        labels.append(str(row["row_label"]))

    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, n_rows - 0.4)
    ax.set_xlabel("Paired ΔAUROC (95% CI)", fontsize=8.5, labelpad=2.5)
    add_panel_header(bridge, ax, header, pad_y_cm=0.12)


def build_fs2(save_individual: bool = False):
    apply_style(dense=True)
    ensure_out_dirs(include_build=save_individual)

    w_mm, h_mm = SI_DIMS_MM[2]
    fig = ps.new_figure(w_mm / 10.0, h_mm / 10.0)
    bridge = EditableFigureBridge(fig, w_mm, h_mm)

    pi = pd.read_csv(SRC_DATA / "si_fs2_paired78.csv")
    pooled = pi[pi["seed"] == "pooled"].copy()
    seeds = pi[pi["seed"] != "pooled"].copy()

    def short_label(r: pd.Series) -> str:
        fam = str(r["family"])
        c = (
            str(r["contrast_display"])
            .replace("THIS-THAT C2", "TT C2")
            .replace("THIS-THAT C1", "TT C1")
            .replace("THIS-THAT C0", "TT C0")
            .replace("Mismatch graph", "Mismatch")
            .replace("Zero graph", "Zero")
            .replace("Qwen classifier", "Q-clf")
            .replace("Qwen generation", "Q-gen")
            .replace("THIS-THAT", "TT")
        )
        if fam == "information_d0":
            return f"TT: {c}"
        if fam == "information_qwen_classifier":
            return f"Q-clf: {c}"
        if fam == "information_qwen_generation":
            return f"Q-gen: {c}"
        if fam.startswith("mechanism"):
            c = c.replace("C0+CGTNet-R ", "").replace("+CGTNet-R ", "")
            tag = " (*)" if str(r.get("contains_independent_diagnostic", "")) == "True" else ""
            return f"{c}{tag}"
        return c

    pooled["row_label"] = pooled.apply(short_label, axis=1)

    fine_fams = [
        "fusion_vs_text",
        "fusion_vs_graph",
        "tt_fusion_vs_qwen_fusion",
        "qwen_fusion_vs_text",
        "qwen_fusion_vs_graph",
        "information_d0",
        "information_qwen_classifier",
        "information_qwen_generation",
    ]
    is_lora_unc = (pooled["family"] == "open_gen_vs_tt") & pooled["contrast"].str.contains("lora_unconstrained")
    is_zs_open = (pooled["family"] == "open_gen_vs_tt") & (~pooled["contrast"].str.contains("lora_unconstrained"))

    p_a = pooled[(pooled["dataset"] == "jarvis_mbj") & (pooled["family"].isin(fine_fams) | is_lora_unc)].copy()
    p_b = pooled[(pooled["dataset"] == "jarvis_spillage") & (pooled["family"].isin(fine_fams) | is_lora_unc)].copy()

    p_c_real = pooled[
        pooled["dataset"].isin(["jarvis_mbj", "jarvis_spillage"])
        & pooled["family"].str.startswith("mechanism")
    ].copy()
    p_c_real["row_label"] = p_c_real["dataset"].map({"jarvis_mbj": "MBJ", "jarvis_spillage": "Spill."}) + " / " + p_c_real["row_label"]
    p_c_zs = pooled[is_zs_open].copy()
    p_c_zs["row_label"] = p_c_zs["dataset"].map({"jarvis_mbj": "MBJ", "jarvis_spillage": "Spill."}) + " / " + p_c_zs["row_label"]
    p_c_a0 = pooled[pooled["dataset"] == "alpha_0"].copy()
    p_c_a0["row_label"] = "a=0 / " + p_c_a0["row_label"]
    p_c = pd.concat([p_c_real, p_c_zs, p_c_a0], ignore_index=True)

    p_d = pooled[pooled["dataset"].isin(["alpha_0p5", "alpha_1"])].copy()
    p_d["row_label"] = p_d["dataset"].map({"alpha_0p5": "a=0.5", "alpha_1": "a=1.0"}) + " / " + p_d["row_label"]

    assert len(p_a) + len(p_b) + len(p_c) + len(p_d) == 78

    col0_x, col1_x, col_w = 4.25, 13.15, 4.75
    r1_ytop, r1_h = 1.65, 8.85
    r2_ytop, r2_h = 12.10, 6.65

    ax_a = ps.add_axes_cm(fig, col0_x, r1_ytop, col_w, r1_h)
    ax_b = ps.add_axes_cm(fig, col1_x, r1_ytop, col_w, r1_h)
    ax_c = ps.add_axes_cm(fig, col0_x, r2_ytop, col_w, r2_h)
    ax_d = ps.add_axes_cm(fig, col1_x, r2_ytop, col_w, r2_h)

    fam_top = {
        "fusion_vs_text": COLOR_1,
        "tt_fusion_vs_qwen_fusion": COLOR_1,
        "fusion_vs_graph": COLOR_2,
        "qwen_fusion_vs_graph": COLOR_2,
        "qwen_fusion_vs_text": COLOR_3,
        "information_d0": COLOR_3,
        "information_qwen_classifier": COLOR_4,
        "information_qwen_generation": COLOR_4,
        "open_gen_vs_tt": COLOR_4,
    }
    fam_bot = {
        "mechanism_vs_reference": COLOR_1,
        "mechanism_mismatched_vs_zero": COLOR_1,
        "open_gen_vs_tt": COLOR_4,
        "fusion_vs_graph": COLOR_2,
        "text_vs_graph": COLOR_3,
        "c2_vs_c0": COLOR_3,
    }

    _plot_fs2_block(ax_a, p_a, seeds, fam_top, (-0.025, 0.044), "JARVIS MBJ (25 contrasts)", bridge)
    _plot_fs2_block(ax_b, p_b, seeds, fam_top, (-0.090, 0.072), "JARVIS Spillage (25 contrasts)", bridge)
    _plot_fs2_block(ax_c, p_c, seeds, fam_bot, (-0.54, 0.62), "Interventions, CoT & alpha=0 (16)", bridge)
    _plot_fs2_block(ax_d, p_d, seeds, fam_bot, (-0.53, 0.05), "Synthetic alpha = 0.5 & 1.0 (12)", bridge)

    labels = ps.panel_labels(fig, [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")], pad_x_cm=0.18, pad_y_cm=0.12)
    bridge.track_panel_labels(labels)

    top_handles = [
        Patch(facecolor=soft_fill(COLOR_1, 0.80), edgecolor="none", linewidth=0.0, label="Fusion - Text"),
        Patch(facecolor=soft_fill(COLOR_2, 0.80), edgecolor="none", linewidth=0.0, label="Fusion - GNN"),
        Patch(facecolor=soft_fill(COLOR_3, 0.80), edgecolor="none", linewidth=0.0, label="TT view"),
        Patch(facecolor=soft_fill(COLOR_4, 0.80), edgecolor="none", linewidth=0.0, label="Qwen view"),
        Line2D([0], [0], marker="o", mfc="#FFFFFF", mec=INK, ms=4.5, ls="none", label="CI spans 0"),
    ]
    top_leg = fig.legend(
        handles=top_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.992),
        ncol=5,
        fontsize=7.5,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.9,
        frameon=True,
    )
    style_legend(top_leg)

    bot_handles = [
        Patch(facecolor=soft_fill(COLOR_1, 0.80), edgecolor="none", linewidth=0.0, label="Graph intervention"),
        Patch(facecolor=soft_fill(COLOR_2, 0.80), edgecolor="none", linewidth=0.0, label="Fusion - GNN"),
        Patch(facecolor=soft_fill(COLOR_3, 0.80), edgecolor="none", linewidth=0.0, label="Text / view probe"),
    ]
    bot_leg = fig.legend(
        handles=bot_handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.008),
        ncol=3,
        fontsize=7.5,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=1.0,
        frameon=True,
    )
    style_legend(bot_leg)

    _save_and_check_si(
        fig,
        "fig_s2",
        [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")],
        row_groups=[["a", "b"], ["c", "d"]],
        column_groups=[["a", "c"], ["b", "d"]],
        save_individual=save_individual,
    )

    notes = (
        "Supplementary Figure S2 | Pooled paired delta AUROC for all 78 cluster-bootstrap contrasts. "
        "Error bars give 95% intervals from 2,000 composition-cluster resamples for a, JARVIS MBJ (25 fine-scale contrasts), b, JARVIS Spillage (25 fine-scale contrasts), c, graph interventions, zero-shot CoT/thinking controls, and alpha = 0 probes (16 contrasts; open diamond (*) marks paired seed-42 zero-graph run), and d, alpha = 0.5 and alpha = 1.0 probes (12 contrasts). Open circles span zero."
    )
    return fig, bridge, notes, w_mm, h_mm


# =============================================================================
# FS3: Complete 13-System ECE15, Reliability, Full Risk-Coverage (183 x 205 mm)
# =============================================================================
def build_fs3(save_individual: bool = False):
    apply_style(dense=True)
    ensure_out_dirs(include_build=save_individual)

    w_mm, h_mm = SI_DIMS_MM[3]
    fig = ps.new_figure(w_mm / 10.0, h_mm / 10.0)
    bridge = EditableFigureBridge(fig, w_mm, h_mm)

    df_ece = pd.read_csv(SRC_DATA / "si_fs3_ece.csv")
    df_rel = pd.read_csv(SRC_DATA / "si_fs3_rel.csv")
    df_risk = pd.read_csv(SRC_DATA / "si_fs3_risk.csv")

    models_order = [
        "THIS-THAT C1",
        "Qwen classifier C1",
        "Qwen 1-tok. C1",
        "Qwen unconst. gen. C1",
        "CGTNet-R",
        "AtomNet",
        "ALIGNN",
        "THIS-THAT + CGTNet-R",
        "THIS-THAT + AtomNet",
        "THIS-THAT + ALIGNN",
        "Qwen clf. + CGTNet-R",
        "Qwen clf. + AtomNet",
        "Qwen clf. + ALIGNN",
    ]
    short_names = [
        m.replace("THIS-THAT + ", "+ ")
        .replace("Qwen clf. + ", "Q-clf+ ")
        .replace("Qwen unconst. gen.", "Qwen unc.")
        .replace(" C1", "")
        for m in models_order
    ]

    col0_x, col1_x, col_w = 3.05, 11.20, 6.62
    r1_ytop, r1_h = 2.65, 4.55
    r2_ytop, r2_h = 8.70, 4.55
    r3_ytop, r3_h = 14.75, 4.55

    ax_a1 = ps.add_axes_cm(fig, col0_x, r1_ytop, col_w, r1_h)
    ax_a2 = ps.add_axes_cm(fig, col1_x, r1_ytop, col_w, r1_h)
    ax_b1 = ps.add_axes_cm(fig, col0_x, r2_ytop, col_w, r2_h)
    ax_b2 = ps.add_axes_cm(fig, col1_x, r2_ytop, col_w, r2_h)
    ax_c1 = ps.add_axes_cm(fig, col0_x, r3_ytop, col_w, r3_h)
    ax_c2 = ps.add_axes_cm(fig, col1_x, r3_ytop, col_w, r3_h)

    for col_idx, (ax, ds, header, xlim) in enumerate(
        [
            (ax_a1, "jarvis_mbj", "JARVIS MBJ: ECE15", (0.0, 0.072)),
            (ax_a2, "jarvis_spillage", "JARVIS Spillage: ECE15", (0.0, 0.115)),
        ]
    ):
        clean_ax(ax)
        sub_r = df_ece[(df_ece["dataset"] == ds) & (df_ece["phase"] == "raw")].set_index("model")
        sub_c = df_ece[(df_ece["dataset"] == ds) & (df_ece["phase"] == "calibrated")].set_index("model")
        y = np.arange(len(models_order), dtype=float)[::-1]

        for idx, m in enumerate(models_order):
            yi = float(y[idx])
            st = MODEL_STYLE[m]
            col = str(st["color"])
            r_val = float(sub_r.loc[m, "ece15_mean"])
            c_val = float(sub_c.loc[m, "ece15_mean"])
            c_sd = float(sub_c.loc[m, "ece15_seed_sd"])

            ax.plot([r_val, c_val], [yi, yi], color=REF_GREY, lw=0.95, zorder=2)
            ax.plot(r_val, yi, marker="o", ms=4.0, mfc="#FFFFFF", mec=col, mew=0.95, zorder=4)
            ax.errorbar(
                c_val,
                yi,
                xerr=c_sd,
                fmt=str(st["marker"]),
                ms=4.3,
                mfc=col,
                mec=ps.deep(col),
                mew=0.55,
                ecolor=col,
                elinewidth=0.90,
                capsize=1.8,
                zorder=5,
            )
            if ds == "jarvis_spillage" and m in ("THIS-THAT + CGTNet-R", "THIS-THAT + AtomNet"):
                bridge.add_axes_text(
                    ax,
                    max(r_val, c_val + c_sd) + 0.004,
                    yi,
                    f"cal {c_val:.3f}*",
                    fontsize=7.0,
                    color=ps.deep(FUSION_RED),
                    ha="left",
                    va="center",
                    use_data=True,
                )

        ax.set_yticks(y)
        ax.set_yticklabels(short_names if col_idx == 0 else [], fontsize=7.5)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, len(models_order) - 0.4)
        ax.set_xlabel("15-bin ECE (open: raw, filled: cal.)", fontsize=8.5, labelpad=2.5)
        add_panel_header(bridge, ax, header, pad_y_cm=0.14)

    for col_idx, (ax, ds, header) in enumerate(
        [
            (ax_b1, "jarvis_mbj", "JARVIS MBJ: Calibrated reliability"),
            (ax_b2, "jarvis_spillage", "JARVIS Spillage: Calibrated reliability"),
        ]
    ):
        clean_ax(ax)
        ax.plot([0.42, 1.00], [0.42, 1.00], color=REF_GREY, ls="--", lw=0.85, zorder=1)
        sub = df_rel[(df_rel["dataset"] == ds) & (df_rel["phase"] == "calibrated")]
        for m in models_order:
            st = MODEL_STYLE[m]
            ms = sub[sub["model"] == m].sort_values("confidence")
            ax.plot(
                ms["confidence"].to_numpy(dtype=float),
                ms["accuracy"].to_numpy(dtype=float),
                color=str(st["color"]),
                ls=str(st["ls"]),
                marker=str(st["marker"]),
                ms=3.4,
                lw=1.20 if "+" in m else 0.95,
                alpha=0.90 if "+" in m else 0.78,
                zorder=4 if "+" in m else 3,
            )
        ax.set_xlim(0.42, 1.02)
        ax.set_ylim(0.42, 1.02)
        ax.set_xticks([0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Predicted confidence", fontsize=8.5, labelpad=2.5)
        if col_idx == 0:
            ax.set_ylabel("Empirical accuracy", fontsize=8.5, labelpad=2.5)
        add_panel_header(bridge, ax, header, pad_y_cm=0.14)

    for col_idx, (ax, ds, header, ylim) in enumerate(
        [
            (ax_c1, "jarvis_mbj", "JARVIS MBJ: Full risk-coverage", (0.0, 0.135)),
            (ax_c2, "jarvis_spillage", "JARVIS Spillage: Full risk-coverage", (0.0, 0.275)),
        ]
    ):
        clean_ax(ax)
        ax.axvspan(0.05, 0.20, color=ZEBRA[0], alpha=0.85, lw=0.0, zorder=0)
        ax.axvline(0.20, color=REF_GREY, ls=":", lw=0.85, zorder=1)
        ax.axvline(0.80, color=REF_GREY, ls="--", lw=0.85, zorder=1)
        bridge.add_axes_text(ax, 0.22, ylim[1] * 0.92, "Main >= 0.20", fontsize=7.0, color=TEXT_2, ha="left", va="top", use_data=True)
        bridge.add_axes_text(ax, 0.78, ylim[1] * 0.92, "80%", fontsize=7.0, color=TEXT_2, ha="right", va="top", use_data=True)

        sub = df_risk[df_risk["dataset"] == ds]
        for m in models_order:
            st = MODEL_STYLE[m]
            ms = sub[sub["model"] == m].sort_values("coverage")
            ax.plot(
                ms["coverage"].to_numpy(dtype=float),
                ms["risk"].to_numpy(dtype=float),
                color=str(st["color"]),
                ls=str(st["ls"]),
                lw=1.25 if "+" in m else 0.95,
                alpha=0.90 if "+" in m else 0.78,
                zorder=4 if "+" in m else 3,
            )
        ax.set_xlim(0.05, 1.01)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Coverage", fontsize=8.5, labelpad=2.5)
        if col_idx == 0:
            ax.set_ylabel("Selective risk", fontsize=8.5, labelpad=2.5)
        add_panel_header(bridge, ax, header, pad_y_cm=0.14)

    labels = ps.panel_labels(fig, [(ax_a1, "a"), (ax_b1, "b"), (ax_c1, "c")], pad_x_cm=0.18, pad_y_cm=0.14)
    bridge.track_panel_labels(labels)

    leg_handles = [
        Line2D(
            [0], [0], color=str(MODEL_STYLE[m]["color"]), ls=str(MODEL_STYLE[m]["ls"]),
            marker=str(MODEL_STYLE[m]["marker"]), ms=4.0, lw=1.25, label=sn,
        )
        for m, sn in zip(models_order, short_names)
    ]
    top_leg = fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.992),
        ncol=5,
        fontsize=6.8,
        handlelength=1.2,
        handletextpad=0.30,
        columnspacing=0.75,
        frameon=True,
    )
    style_legend(top_leg)

    _save_and_check_si(
        fig,
        "fig_s3",
        [(ax_a1, "a"), (ax_b1, "b"), (ax_c1, "c")],
        all_axes=[ax_a1, ax_a2, ax_b1, ax_b2, ax_c1, ax_c2],
        all_ids=["a", "a2", "b", "b2", "c", "c2"],
        row_groups=[["a", "a2"], ["b", "b2"], ["c", "c2"]],
        column_groups=[["a", "b", "c"], ["a2", "b2", "c2"]],
        exemptions=[{"panels": ["a2", "b2", "c2"], "checks": ["panel-label"], "reason": "Spillage subpanels share row labels."}],
        save_individual=save_individual,
    )

    notes = (
        "Supplementary Figure S3 | Calibration diagnostics for all 13 structure-task configurations. "
        "a, Raw (open circles) and temperature-calibrated (filled symbols +/-1 sigma) ECE15 on JARVIS MBJ and Spillage; asterisks mark +CGTNet-R (0.022) and +AtomNet (0.023) on Spillage. "
        "b, Calibrated 15-bin reliability curves against the y = x diagonal. "
        "c, Full [0.05, 1.00] calibrated risk-coverage curves highlighting the <0.20 band in gray."
    )
    return fig, bridge, notes, w_mm, h_mm


if __name__ == "__main__":
    for fn in (build_fs1, build_fs2, build_fs3):
        f, _, _, _, _ = fn(save_individual=True)
        plt.close(f)

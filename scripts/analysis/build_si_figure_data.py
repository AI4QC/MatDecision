#!/usr/bin/env python3
"""Prepare and verify decoupled source CSVs under figures/source_data/ for Table 1 and SI FS1-FS6.

Reads read-only evidence tables under sources/ and verified fig2_*_cm.csv files,
runs strict numerical and schema assertions, and writes clean CSVs for Table 1,
Tables S1-S7, and Supplementary Figures FS1-FS6.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "sources"
CONTROLS = ROOT / "scratch" / "reviewer_controls_20261202"
OUT_DIR = ROOT / "figures" / "source_data"


def norm_model(name: str) -> str:
    """Normalize source model identifier to manuscript display name."""
    mapping = {
        "CGTNet": "CGTNet-R",
        "THIS-THAT + CGTNet": "THIS-THAT + CGTNet-R",
        "THIS-THAT C0 + CGTNet": "THIS-THAT C0 + CGTNet-R",
        "D0": "THIS-THAT 1.0",
        "D7": "Decider 4B v3",
        "D8": "JevEmbed 0.6B",
        "d0": "THIS-THAT C1",
        "f1": "THIS-THAT + CGTNet-R",
        "gnn": "CGTNet-R",
        "qwen_classifier": "Qwen classifier C1",
        "qwen_generation": "Qwen generation C1",
        "lora_unconstrained": "Qwen unconst. gen. C1",
        "Qwen classifier + CGTNet": "Qwen clf. + CGTNet-R",
        "Qwen classifier + AtomNet": "Qwen clf. + AtomNet",
        "Qwen classifier + ALIGNN": "Qwen clf. + ALIGNN",
    }
    return mapping.get(name, name)


def build_table1_source() -> None:
    """Export unified 28-row Table 1 source CSV with full 4-decimal means and SDs."""
    p2 = pd.read_csv(SOURCES / "phase2-current-summary.csv")
    p3 = pd.read_csv(SOURCES / "phase3-main-model-summary.csv")
    prob3 = pd.read_csv(SOURCES / "pr5-20261117" / "p0-extracts" / "main-probability-summary.csv")
    pub = pd.read_csv(SOURCES / "published-three-objective-summary.csv")

    prob3_cal = prob3[prob3["phase"] == "calibrated"].set_index(["dataset", "model"])

    rows = []
    # Phase 2 composition tasks (5 models each, ordered cleanly)
    comp_order = ["D7", "D0", "D8", "Roost", "LightGBM"]
    for task, disp_task, n_tot in [
        ("expt_is_metal", "Expt-is-metal (5-fold CV, N=4,921)", 4921),
        ("glass", "Glass (5-fold CV, N=5,680)", 5680),
    ]:
        sub = p2[p2["task"] == task].set_index("model")
        for m_key in comp_order:
            r = sub.loc[m_key]
            m_disp = norm_model(m_key)
            fam = "Typed Decision" if m_key in ("D0", "D7", "D8") else "Composition Baseline"
            rows.append(
                {
                    "stage": "Phase 2 Composition",
                    "task_key": task,
                    "task_display": disp_task,
                    "n_samples": n_tot,
                    "model": m_disp,
                    "source_model": m_key,
                    "family": fam,
                    "n_seeds": int(r["seeds"]),
                    "n_folds": int(r["folds"]),
                    "accuracy_mean": float(r["raw_accuracy_mean"]),
                    "accuracy_sd": float(r["raw_accuracy_sd"]) if pd.notna(r["raw_accuracy_sd"]) else np.nan,
                    "auroc_mean": float(r["raw_roc_auc_mean"]),
                    "auroc_sd": float(r["raw_roc_auc_sd"]) if pd.notna(r["raw_roc_auc_sd"]) else np.nan,
                    "balanced_acc_mean": float(r["raw_balanced_accuracy_mean"]),
                    "balanced_acc_sd": float(r["raw_balanced_accuracy_sd"]) if pd.notna(r["raw_balanced_accuracy_sd"]) else np.nan,
                    "macro_f1_mean": float(r["raw_macro_f1_mean"]),
                    "macro_f1_sd": float(r["raw_macro_f1_sd"]) if pd.notna(r["raw_macro_f1_sd"]) else np.nan,
                    "pr_auc_mean": float(r["raw_pr_auc_mean"]),
                    "pr_auc_sd": float(r["raw_pr_auc_sd"]) if pd.notna(r["raw_pr_auc_sd"]) else np.nan,
                    "p50_ms_mean": float(r["latency_p50_ms_mean"]) if pd.notna(r["latency_p50_ms_mean"]) else np.nan,
                    "p50_ms_sd": float(r["latency_p50_ms_sd"]) if pd.notna(r["latency_p50_ms_sd"]) else np.nan,
                    "materials_per_s_mean": np.nan,
                    "materials_per_s_sd": np.nan,
                    "training_gpu_hours_mean": float(r["training_gpu_hours_mean"]) if pd.notna(r["training_gpu_hours_mean"]) else np.nan,
                    "training_gpu_hours_sd": float(r["training_gpu_hours_sd"]) if pd.notna(r["training_gpu_hours_sd"]) else np.nan,
                    "cal_nll_mean": float(r["cal_nll_mean"]),
                    "cal_nll_sd": float(r["cal_nll_sd"]) if pd.notna(r["cal_nll_sd"]) else np.nan,
                    "cal_brier_mean": float(r["cal_brier_mean"]),
                    "cal_brier_sd": float(r["cal_brier_sd"]) if pd.notna(r["cal_brier_sd"]) else np.nan,
                    "cal_ece_mean": float(r["cal_ece_mean"]),
                    "cal_ece_sd": float(r["cal_ece_sd"]) if pd.notna(r["cal_ece_sd"]) else np.nan,
                    "cal_aurc_mean": float(r["cal_aurc_mean"]),
                    "cal_aurc_sd": float(r["cal_aurc_sd"]) if pd.notna(r["cal_aurc_sd"]) else np.nan,
                    "cal_risk80_mean": float(r["cal_risk80_mean"]),
                    "cal_risk80_sd": float(r["cal_risk80_sd"]) if pd.notna(r["cal_risk80_sd"]) else np.nan,
                    "gpu_note": "CPU_ONLY" if m_key == "LightGBM" else "SINGLE_48GB_GPU",
                }
            )

    # Phase 3 structure tasks (13 models each: 9 original + lora_unconstrained + 3 Qwen clf + GNN)
    struct_order = [
        "THIS-THAT C1",
        "Qwen classifier C1",
        "Qwen generation C1",
        "lora_unconstrained",
        "CGTNet",
        "AtomNet",
        "ALIGNN",
        "THIS-THAT + CGTNet",
        "THIS-THAT + AtomNet",
        "THIS-THAT + ALIGNN",
        "Qwen classifier + CGTNet",
        "Qwen classifier + AtomNet",
        "Qwen classifier + ALIGNN",
    ]
    runs_df = pd.read_csv(SOURCES / "phase3-model-runs.csv").set_index("run")
    og_runs = pd.read_csv(CONTROLS / "exp1_open_gen_runs.csv")
    q_runs = pd.read_csv(CONTROLS / "exp2_qwen_f1_runs.csv")

    for ds, disp_ds in [
        ("jarvis_mbj", "JARVIS MBJ (Cluster split, N=3,639)"),
        ("jarvis_spillage", "JARVIS Spillage (Cluster split, N=2,287)"),
    ]:
        sub = p3[p3["dataset"] == ds].set_index("model")
        test_n_ds = int(sub.iloc[0]["test_n"])
        for m_key in struct_order:
            m_disp = norm_model(m_key)
            if m_key == "lora_unconstrained":
                r_sub = og_runs[(og_runs["task"] == ds) & (og_runs["mode"] == "lora_unconstrained")]
                assert len(r_sub) == 3
                og_raw = [
                    json.loads((CONTROLS / "results" / "open-gen" / "outputs" / rn / "full_run.json").read_text())["metrics"]["raw"]
                    for rn in r_sub["run"]
                ]
                rows.append(
                    {
                        "stage": "Phase 3 Structure",
                        "task_key": ds,
                        "task_display": disp_ds,
                        "n_samples": test_n_ds,
                        "model": m_disp,
                        "source_model": m_key,
                        "family": "Standard LLM",
                        "n_seeds": 3,
                        "n_folds": 1,
                        "accuracy_mean": float(r_sub["raw_acc"].mean()),
                        "accuracy_sd": float(r_sub["raw_acc"].std(ddof=1)),
                        "auroc_mean": float(r_sub["raw_auroc"].mean()),
                        "auroc_sd": float(r_sub["raw_auroc"].std(ddof=1)),
                        "balanced_acc_mean": float(np.mean([m["balanced_accuracy"] for m in og_raw])),
                        "balanced_acc_sd": float(np.std([m["balanced_accuracy"] for m in og_raw], ddof=1)),
                        "macro_f1_mean": float(np.mean([m["macro_f1"] for m in og_raw])),
                        "macro_f1_sd": float(np.std([m["macro_f1"] for m in og_raw], ddof=1)),
                        "pr_auc_mean": float(np.mean([m["pr_auc"] for m in og_raw])),
                        "pr_auc_sd": float(np.std([m["pr_auc"] for m in og_raw], ddof=1)),
                        "p50_ms_mean": float(r_sub["p50_ms"].mean()),
                        "p50_ms_sd": float(r_sub["p50_ms"].std(ddof=1)),
                        "materials_per_s_mean": float(r_sub["materials_per_second"].mean()),
                        "materials_per_s_sd": float(r_sub["materials_per_second"].std(ddof=1)),
                        "training_gpu_hours_mean": np.nan,
                        "training_gpu_hours_sd": np.nan,
                        "cal_nll_mean": float(r_sub["cal_nll"].mean()),
                        "cal_nll_sd": float(r_sub["cal_nll"].std(ddof=1)),
                        "cal_brier_mean": float(r_sub["cal_brier"].mean()),
                        "cal_brier_sd": float(r_sub["cal_brier"].std(ddof=1)),
                        "cal_ece_mean": float(r_sub["cal_ece"].mean()),
                        "cal_ece_sd": float(r_sub["cal_ece"].std(ddof=1)),
                        "cal_aurc_mean": float(r_sub["cal_aurc"].mean()),
                        "cal_aurc_sd": float(r_sub["cal_aurc"].std(ddof=1)),
                        "cal_risk80_mean": float(r_sub["cal_risk80"].mean()),
                        "cal_risk80_sd": float(r_sub["cal_risk80"].std(ddof=1)),
                        "gpu_note": "RTX_4090_D",
                    }
                )
                continue
            if m_key.startswith("Qwen classifier +"):
                bb_key = {"Qwen classifier + CGTNet": "cgtnet_r", "Qwen classifier + AtomNet": "atomnet", "Qwen classifier + ALIGNN": "alignn"}[m_key]
                r_sub = q_runs[(q_runs["task"] == ds) & (q_runs["gnn"] == bb_key)]
                assert len(r_sub) == 3
                rows.append(
                    {
                        "stage": "Phase 3 Structure",
                        "task_key": ds,
                        "task_display": disp_ds,
                        "n_samples": test_n_ds,
                        "model": m_disp,
                        "source_model": m_key,
                        "family": "LLM + GNN Fusion",
                        "n_seeds": 3,
                        "n_folds": 1,
                        "accuracy_mean": float(r_sub["raw_acc"].mean()),
                        "accuracy_sd": float(r_sub["raw_acc"].std(ddof=1)),
                        "auroc_mean": float(r_sub["raw_auroc"].mean()),
                        "auroc_sd": float(r_sub["raw_auroc"].std(ddof=1)),
                        "balanced_acc_mean": float(r_sub["raw_bal_acc"].mean()),
                        "balanced_acc_sd": float(r_sub["raw_bal_acc"].std(ddof=1)),
                        "macro_f1_mean": float(r_sub["raw_macro_f1"].mean()),
                        "macro_f1_sd": float(r_sub["raw_macro_f1"].std(ddof=1)),
                        "pr_auc_mean": float(r_sub["raw_pr_auc"].mean()),
                        "pr_auc_sd": float(r_sub["raw_pr_auc"].std(ddof=1)),
                        "p50_ms_mean": float(r_sub["p50_ms"].mean()),
                        "p50_ms_sd": float(r_sub["p50_ms"].std(ddof=1)),
                        "materials_per_s_mean": float(r_sub["materials_per_second"].mean()),
                        "materials_per_s_sd": float(r_sub["materials_per_second"].std(ddof=1)),
                        "training_gpu_hours_mean": np.nan,
                        "training_gpu_hours_sd": np.nan,
                        "cal_nll_mean": float(r_sub["cal_nll"].mean()),
                        "cal_nll_sd": float(r_sub["cal_nll"].std(ddof=1)),
                        "cal_brier_mean": float(r_sub["cal_brier"].mean()),
                        "cal_brier_sd": float(r_sub["cal_brier"].std(ddof=1)),
                        "cal_ece_mean": float(r_sub["cal_ece"].mean()),
                        "cal_ece_sd": float(r_sub["cal_ece"].std(ddof=1)),
                        "cal_aurc_mean": float(r_sub["cal_aurc"].mean()),
                        "cal_aurc_sd": float(r_sub["cal_aurc"].std(ddof=1)),
                        "cal_risk80_mean": float(r_sub["cal_risk80"].mean()),
                        "cal_risk80_sd": float(r_sub["cal_risk80"].std(ddof=1)),
                        "gpu_note": "RTX_4090_D",
                    }
                )
                continue

            r = sub.loc[m_key]
            pr = prob3_cal.loc[(ds, m_key)]
            m_disp = "Qwen 1-tok. C1" if m_key == "Qwen generation C1" else norm_model(m_key)
            if m_key == "THIS-THAT C1":
                fam = "Typed Decision"
            elif "Qwen" in m_key:
                fam = "Standard LLM"
            elif "+" in m_key:
                fam = "Decision + GNN Fusion"
            else:
                fam = "Crystal GNN"

            run_list = [x.strip() for x in str(r["run_names"]).split(";") if x.strip()]
            r_sub = runs_df.loc[run_list]
            bacc_m, bacc_s = float(r_sub["raw_balanced_accuracy"].mean()), float(r_sub["raw_balanced_accuracy"].std(ddof=1))
            mf1_m, mf1_s = float(r_sub["raw_macro_f1"].mean()), float(r_sub["raw_macro_f1"].std(ddof=1))
            prauc_m, prauc_s = float(r_sub["raw_pr_auc"].mean()), float(r_sub["raw_pr_auc"].std(ddof=1))
            mixed_gpu = "RTX 4090;" in str(r["benchmark_gpu_by_seed"])

            rows.append(
                {
                    "stage": "Phase 3 Structure",
                    "task_key": ds,
                    "task_display": disp_ds,
                    "n_samples": int(r["test_n"]),
                    "model": m_disp,
                    "source_model": m_key,
                    "family": fam,
                    "n_seeds": int(r["n_seeds"]),
                    "n_folds": 1,
                    "accuracy_mean": float(r["raw_accuracy_mean"]),
                    "accuracy_sd": float(r["raw_accuracy_sd"]),
                    "auroc_mean": float(r["raw_roc_auc_mean"]),
                    "auroc_sd": float(r["raw_roc_auc_sd"]),
                    "balanced_acc_mean": bacc_m,
                    "balanced_acc_sd": bacc_s,
                    "macro_f1_mean": mf1_m,
                    "macro_f1_sd": mf1_s,
                    "pr_auc_mean": prauc_m,
                    "pr_auc_sd": prauc_s,
                    "p50_ms_mean": float(r["bench_p50_ms_mean"]),
                    "p50_ms_sd": float(r["bench_p50_ms_sd"]),
                    "materials_per_s_mean": float(r["bench_materials_per_second_mean"]),
                    "materials_per_s_sd": float(r["bench_materials_per_second_sd"]),
                    "training_gpu_hours_mean": np.nan,
                    "training_gpu_hours_sd": np.nan,
                    "cal_nll_mean": float(r["cal_nll_mean"]),
                    "cal_nll_sd": float(r["cal_nll_sd"]),
                    "cal_brier_mean": float(r["cal_brier_mean"]),
                    "cal_brier_sd": float(r["cal_brier_sd"]),
                    "cal_ece_mean": float(r["cal_ece_mean"]),
                    "cal_ece_sd": float(r["cal_ece_sd"]),
                    "cal_aurc_mean": float(pr["tie_aware_aurc_mean"]),
                    "cal_aurc_sd": float(pr["tie_aware_aurc_seed_sd"]),
                    "cal_risk80_mean": float(pr["risk80_mean"]),
                    "cal_risk80_sd": float(pr["risk80_seed_sd"]),
                    "gpu_note": "MIXED_SEED17_RTX4090" if mixed_gpu else "RTX_4090_D",
                }
            )

    df_t1 = pd.DataFrame(rows)
    assert len(df_t1) == 36, f"Expected 36 Table 1 rows, got {len(df_t1)}"

    # Verify exact parity against published-three-objective-summary.csv across original 28 rows
    pub_idx = pub.copy()
    pub_idx["norm_model"] = pub_idx["model"].map(norm_model)
    pub_idx = pub_idx.set_index(["task", "norm_model"])
    max_diff = 0.0
    for _, row in df_t1.iterrows():
        if (row["task_key"], row["model"]) not in pub_idx.index:
            continue
        ref = pub_idx.loc[(row["task_key"], row["model"])]
        max_diff = max(max_diff, abs(float(row["auroc_mean"]) - float(ref["auroc"])))
        max_diff = max(max_diff, abs(float(row["accuracy_mean"]) - float(ref["accuracy"])))
        max_diff = max(max_diff, abs(float(row["cal_nll_mean"]) - float(ref["cal_nll"])))
    assert max_diff < 1e-9, f"Table 1 parity mismatch vs published summary: {max_diff}"

    df_t1.to_csv(OUT_DIR / "table1_main.csv", index=False)
    print(f"[OK] Exported Table 1 CSV (36 rows, max_diff vs published={max_diff:.2e})")


def build_fs1_sources() -> None:
    """Export FS1 dataset partition statistics and prompt view token statistics."""
    cov = pd.read_csv(SOURCES / "p0-extracts" / "same_composition_coverage.csv")
    # Verify exact totals: MBJ=18,166, Spillage=11,375
    assert int(cov[cov["task"] == "jarvis_mbj"]["n"].sum()) == 18166
    assert int(cov[cov["task"] == "jarvis_spillage"]["n"].sum()) == 11375

    # Read verified class balance from fig2 CM files
    cm_a = pd.read_csv(OUT_DIR / "fig2_a_cm.csv")
    cm_b = pd.read_csv(OUT_DIR / "fig2_b_cm.csv")
    cm_c = pd.read_csv(OUT_DIR / "fig2_c_cm.csv")
    cm_d = pd.read_csv(OUT_DIR / "fig2_d_cm.csv")
    pos_metal = int(round(cm_a[cm_a["true_class"] == 1]["count_mean"].sum()))
    neg_metal = int(round(cm_a[cm_a["true_class"] == 0]["count_mean"].sum()))
    pos_glass = int(round(cm_b[cm_b["true_class"] == 1]["count_mean"].sum()))
    neg_glass = int(round(cm_b[cm_b["true_class"] == 0]["count_mean"].sum()))
    pos_mbj_test = int(round(cm_c[cm_c["true_class"] == 1]["count_mean"].sum()))
    pos_spill_test = int(round(cm_d[cm_d["true_class"] == 1]["count_mean"].sum()))
    assert pos_metal + neg_metal == 4921
    assert pos_glass + neg_glass == 5680

    part_rows = [
        {
            "task": "expt_is_metal",
            "display": "Expt-is-metal",
            "stage": "Composition (5-fold CV)",
            "train_n": 3937,
            "val_n": 0,
            "cal_n": 197,
            "test_n": 984,
            "total_n": 4921,
            "pos_frac_note": f"{pos_metal}/{4921} ({100*pos_metal/4921:.1f}% pos)",
            "clusters_test": np.nan,
        },
        {
            "task": "glass",
            "display": "Glass",
            "stage": "Composition (5-fold CV)",
            "train_n": 4544,
            "val_n": 0,
            "cal_n": 228,
            "test_n": 1136,
            "total_n": 5680,
            "pos_frac_note": f"{pos_glass}/{5680} ({100*pos_glass/5680:.1f}% pos)",
            "clusters_test": np.nan,
        },
    ]
    for ds, disp, c_test, p_test in [
        ("jarvis_mbj", "JARVIS MBJ", 2824, pos_mbj_test),
        ("jarvis_spillage", "JARVIS Spillage", 1951, pos_spill_test),
    ]:
        sub = cov[cov["task"] == ds].set_index("partition")
        tot = int(sub["n"].sum())
        t_n = int(sub.loc["test", "n"])
        part_rows.append(
            {
                "task": ds,
                "display": disp,
                "stage": "Structure (Cluster Holdout)",
                "train_n": int(sub.loc["train", "n"]),
                "val_n": int(sub.loc["val", "n"]),
                "cal_n": int(sub.loc["cal", "n"]),
                "test_n": t_n,
                "total_n": tot,
                "pos_frac_note": f"test {p_test}/{t_n} ({100*p_test/t_n:.1f}% pos)",
                "clusters_test": c_test,
            }
        )
    pd.DataFrame(part_rows).to_csv(OUT_DIR / "si_fs1_partitions.csv", index=False)

    tb = pd.read_csv(SOURCES / "p0-extracts" / "token_budget_summary.csv")
    assert int(tb["over_budget"].sum()) == 0
    tb.to_csv(OUT_DIR / "si_fs1_views.csv", index=False)
    print("[OK] Exported FS1 CSVs (4 task partition summaries, 120 token-view audit rows)")


def build_fs2_sources() -> None:
    """Export FS2 78-contrast paired intervals CSV plus S2B/S2C control tables."""
    pi = pd.read_csv(SOURCES / "p0-extracts" / "paired_intervals.csv").copy()
    assert len(pi) == 216
    assert len(pi[pi["seed"] == "pooled"]) == 54
    pi["contrast_display"] = (
        pi["contrast"]
        .str.replace("CGTNet-R", "CGTNet", regex=False)
        .str.replace("THIS-THAT + CGTNet", "+__CGTR__", regex=False)
        .str.replace("THIS-THAT C0 + CGTNet", "C0+__CGTR__", regex=False)
        .str.replace("THIS-THAT + AtomNet", "+AtomNet", regex=False)
        .str.replace("THIS-THAT + ALIGNN", "+ALIGNN", regex=False)
        .str.replace("THIS-THAT C1", "THIS-THAT", regex=False)
        .str.replace("THIS-THAT C0 matched", "THIS-THAT C0", regex=False)
        .str.replace("CGTNet", "CGTNet-R", regex=False)
        .str.replace("__CGTR__", "CGTNet-R", regex=False)
        .str.replace("mismatched_graph", "Mismatch graph", regex=False)
        .str.replace("zero_graph_embedding", "Zero graph", regex=False)
        .str.replace("reference", "Ref.", regex=False)
    )
    pi["excludes_zero_auc"] = (pi["delta_auc_lo"] > 0.0) | (pi["delta_auc_hi"] < 0.0)
    pi["excludes_zero_acc"] = (pi["delta_accuracy_lo"] > 0.0) | (pi["delta_accuracy_hi"] < 0.0)
    pi.to_csv(OUT_DIR / "si_fs2_paired54.csv", index=False)

    # Append 24 new pooled contrasts from exp2_paired_bootstrap_summary.csv -> 78 total pooled contrasts
    pb = pd.read_csv(CONTROLS / "exp2_paired_bootstrap_summary.csv")
    assert len(pb) == 24
    new_rows = []
    for _, r in pb.iterrows():
        c = str(r["contrast"])
        if c.startswith("THIS-THAT + ") and "Qwen clf +" in c:
            fam = "tt_fusion_vs_qwen_fusion"
        elif c.startswith("Qwen clf + ") and "Qwen clf C1" in c:
            fam = "qwen_fusion_vs_text"
        elif c.startswith("Qwen clf + "):
            fam = "qwen_fusion_vs_graph"
        else:
            fam = "open_gen_vs_tt"
        disp = (
            c.replace("THIS-THAT + ", "+")
            .replace("Qwen clf + ", "Q-clf+")
            .replace("Qwen clf C1", "Q-clf")
            .replace("THIS-THAT C1(s17)", "TT(s17)")
            .replace("THIS-THAT C1", "TT")
            .replace("lora_unconstrained", "LoRA unc.")
            .replace("free_cot(s17)", "CoT(s17)")
            .replace("free_thinking(s17)", "Think(s17)")
            .replace("CGTNet", "CGTNet-R")
        )
        new_rows.append(
            {
                "dataset": r["task"],
                "family": fam,
                "seed": "pooled",
                "contrast": c,
                "n": 3639 if r["task"] == "jarvis_mbj" else 2287,
                "n_groups": int(r["n_groups"]),
                "delta_auc": float(r["delta_auc"]),
                "delta_auc_lo": float(r["delta_auc_lo"]),
                "delta_auc_hi": float(r["delta_auc_hi"]),
                "delta_accuracy": float(r["delta_acc"]),
                "delta_accuracy_lo": float(r["delta_acc_lo"]),
                "delta_accuracy_hi": float(r["delta_acc_hi"]),
                "delta_p_true": np.nan,
                "mean_tv": np.nan,
                "seeds_negative": np.nan,
                "contains_independent_diagnostic": False,
                "contrast_display": disp,
                "excludes_zero_auc": bool((r["delta_auc_lo"] > 0.0) or (r["delta_auc_hi"] < 0.0)),
                "excludes_zero_acc": bool((r["delta_acc_lo"] > 0.0) or (r["delta_acc_hi"] < 0.0)),
                "delta_nll": float(r["delta_nll"]),
                "delta_nll_lo": float(r["delta_nll_lo"]),
                "delta_nll_hi": float(r["delta_nll_hi"]),
                "delta_brier": float(r["delta_brier"]),
                "delta_brier_lo": float(r["delta_brier_lo"]),
                "delta_brier_hi": float(r["delta_brier_hi"]),
            }
        )
    pi78 = pd.concat([pi, pd.DataFrame(new_rows)], ignore_index=True)
    assert len(pi78[pi78["seed"] == "pooled"]) == 78
    pi78.to_csv(OUT_DIR / "si_fs2_paired78.csv", index=False)

    # Export S2B fold-0 sensitivity & S2C open-gen summary
    f0 = pd.read_csv(CONTROLS / "phase2_fold0_vs_folds1to4_summary.csv")
    f0.to_csv(OUT_DIR / "si_s2b_fold0_sensitivity.csv", index=False)
    og_sum = pd.read_csv(CONTROLS / "exp1_open_gen_summary.csv")
    og_sum.to_csv(OUT_DIR / "si_s2c_opengen.csv", index=False)
    print("[OK] Exported FS2 CSV (78 pooled contrasts) + S2B/S2C control CSVs")


def _compute_curve_and_bins_from_preds(pred_files: list[Path], is_open_gen: bool, temps: list[float] | None, phase: str) -> tuple[list[dict], list[dict]]:
    """Compute 15-bin reliability (non-empty bins) and 96-pt [0.05..1.00] risk-coverage averaged across seeds."""
    req_grid = [round(0.05 + 0.01 * k, 2) for k in range(96)]
    bin_sums_conf = {b: 0.0 for b in range(15)}
    bin_sums_acc = {b: 0.0 for b in range(15)}
    bin_counts = {b: 0 for b in range(15)}
    seed_rc = []

    for idx_f, fp in enumerate(pred_files):
        preds = [json.loads(line) for line in fp.open()]
        t_val = temps[idx_f] if temps is not None else 1.0
        items = []
        for p in preds:
            if is_open_gen:
                y = int(p["target"])
                l0, l1 = float(p["logits"][0]), float(p["logits"][1])
                scale = t_val if phase == "calibrated" else 1.0
                c0, c1 = l0 / scale, l1 / scale
                mc = max(c0, c1)
                e0, e1 = np.exp(c0 - mc), np.exp(c1 - mc)
                p1 = float(e1 / (e0 + e1))
            else:
                y = int(p["label"])
                key = "calibrated_probabilities" if phase == "calibrated" else "probabilities"
                p1 = float(p[key][1])
            conf = p1 if p1 >= 0.5 else (1.0 - p1)
            pred_cls = 1 if p1 >= 0.5 else 0
            acc_v = 1.0 if pred_cls == y else 0.0
            b_idx = min(14, int(conf * 15.0))
            bin_sums_conf[b_idx] += conf
            bin_sums_acc[b_idx] += acc_v
            bin_counts[b_idx] += 1
            items.append((conf, 1.0 - acc_v))

        items.sort(key=lambda t: -t[0])
        n_tot = len(items)
        blocks = []
        i = 0
        while i < n_tot:
            j = i + 1
            while j < n_tot and items[j][0] == items[i][0]:
                j += 1
            blocks.append((j / n_tot, sum(t[1] for t in items[:j]) / j))
            i = j
        rc_map = {}
        for req in req_grid:
            cov_v, rsk_v = next((c, r) for (c, r) in blocks if c >= req - 1e-12)
            rc_map[req] = (cov_v, rsk_v)
        seed_rc.append(rc_map)

    rel_rows = []
    for b in range(15):
        if bin_counts[b] > 0:
            rel_rows.append(
                {
                    "bin": b,
                    "confidence": bin_sums_conf[b] / bin_counts[b],
                    "accuracy": bin_sums_acc[b] / bin_counts[b],
                }
            )
    risk_rows = []
    for req in req_grid:
        risk_rows.append(
            {
                "requested": req,
                "coverage": float(np.mean([sc[req][0] for sc in seed_curves])) if False else float(np.mean([sc[req][0] for sc in seed_rc])),
                "risk": float(np.mean([sc[req][1] for sc in seed_rc])),
            }
        )
    return rel_rows, risk_rows


def build_fs3_sources() -> None:
    """Export FS3 52-row raw/cal ECE15 summary, reliability, and risk curves (13 structure configs)."""
    prob = pd.read_csv(SOURCES / "pr5-20261117" / "p0-extracts" / "main-probability-summary.csv").copy()
    assert len(prob) == 36
    prob["source_model"] = prob["model"]
    prob["model"] = prob["source_model"].map(lambda m: "Qwen 1-tok. C1" if m == "Qwen generation C1" else norm_model(m))

    rel = pd.read_csv(SOURCES / "p0-extracts" / "reliability_plot_source.csv").copy()
    assert len(rel) == 288
    rel["source_model"] = rel["model"]
    rel["model"] = rel["source_model"].map(lambda m: "Qwen 1-tok. C1" if m == "Qwen generation C1" else norm_model(m))

    risk = pd.read_csv(SOURCES / "p0-extracts" / "risk_plot_source.csv").copy()
    assert len(risk) == 1728
    risk["source_model"] = risk["model"]
    risk["model"] = risk["source_model"].map(lambda m: "Qwen 1-tok. C1" if m == "Qwen generation C1" else norm_model(m))

    og_runs = pd.read_csv(CONTROLS / "exp1_open_gen_runs.csv")
    q_runs = pd.read_csv(CONTROLS / "exp2_qwen_f1_runs.csv")

    extra_ece, extra_rel, extra_risk = [], [], []
    for ds in ["jarvis_mbj", "jarvis_spillage"]:
        # 1) lora_unconstrained
        sub_og = og_runs[(og_runs["task"] == ds) & (og_runs["mode"] == "lora_unconstrained")].sort_values("seed")
        p_files = [CONTROLS / "results" / "open-gen" / "outputs" / r / "test_predictions.jsonl" for r in sub_og["run"]]
        temps = [float(t) for t in sub_og["temperature"]]
        raw_metrics, cal_metrics = [], []
        for r_name in sub_og["run"]:
            fj = json.loads((CONTROLS / "results" / "open-gen" / "outputs" / r_name / "full_run.json").read_text())
            raw_metrics.append(fj["metrics"]["raw"])
            cal_metrics.append(fj["metrics"]["calibrated"])
        for ph, mlist in [("raw", raw_metrics), ("calibrated", cal_metrics)]:
            extra_ece.append(
                {
                    "dataset": ds,
                    "model": "Qwen unconst. gen. C1",
                    "phase": ph,
                    "n_seeds": 3,
                    "test_n_per_seed": 3639 if ds == "jarvis_mbj" else 2287,
                    "run_names": ";".join(sub_og["run"].tolist()),
                    "aggregation": "arithmetic_mean_of_per_run_metrics_not_probability_ensemble",
                    "accuracy_mean": float(np.mean([m["accuracy"] for m in mlist])),
                    "accuracy_seed_sd": float(np.std([m["accuracy"] for m in mlist], ddof=1)),
                    "ece15_mean": float(np.mean([m["ece"] for m in mlist])),
                    "ece15_seed_sd": float(np.std([m["ece"] for m in mlist], ddof=1)),
                    "nll_mean": float(np.mean([m["nll"] for m in mlist])),
                    "nll_seed_sd": float(np.std([m["nll"] for m in mlist], ddof=1)),
                    "brier_mean": float(np.mean([m["brier"] for m in mlist])),
                    "brier_seed_sd": float(np.std([m["brier"] for m in mlist], ddof=1)),
                    "tie_aware_aurc_mean": float(np.mean([m["aurc"] for m in mlist])),
                    "tie_aware_aurc_seed_sd": float(np.std([m["aurc"] for m in mlist], ddof=1)),
                    "risk80_mean": float(np.mean([m["risk80"] for m in mlist])),
                    "risk80_seed_sd": float(np.std([m["risk80"] for m in mlist], ddof=1)),
                    "risk80_actual_coverage_mean": 0.80,
                    "risk80_actual_coverage_seed_sd": 0.0,
                    "source_model": "lora_unconstrained",
                }
            )
            rel_rows, risk_rows = _compute_curve_and_bins_from_preds(p_files, True, temps, ph)
            for rr in rel_rows:
                extra_rel.append({"dataset": ds, "model": "Qwen unconst. gen. C1", "phase": ph, **rr, "source_model": "lora_unconstrained"})
            if ph == "calibrated":
                for kr in risk_rows:
                    extra_risk.append({"dataset": ds, "model": "Qwen unconst. gen. C1", **kr, "source_model": "lora_unconstrained"})

        # 2) 3 Qwen clf. + GNN configs
        for bb_key, src_m in [
            ("cgtnet_r", "Qwen classifier + CGTNet"),
            ("atomnet", "Qwen classifier + AtomNet"),
            ("alignn", "Qwen classifier + ALIGNN"),
        ]:
            m_disp = norm_model(src_m)
            sub_q = q_runs[(q_runs["task"] == ds) & (q_runs["gnn"] == bb_key)].sort_values("seed")
            p_files = [CONTROLS / "results" / "qwen-f1" / "outputs" / r / "evaluation" / "test_predictions.jsonl" for r in sub_q["run"]]
            raw_metrics, cal_metrics = [], []
            for r_name in sub_q["run"]:
                fj = json.loads((CONTROLS / "results" / "qwen-f1" / "outputs" / r_name / "full_run.json").read_text())
                raw_metrics.append(fj["metrics"]["test"]["raw"])
                cal_metrics.append(fj["metrics"]["test"]["calibrated"])
            for ph, mlist in [("raw", raw_metrics), ("calibrated", cal_metrics)]:
                aurcs = []
                r80s = []
                cov80s = []
                for m in mlist:
                    rc = m["risk_coverage"]
                    r80_pt = next((x for x in rc if x["coverage"] >= 0.80 - 1e-12), rc[-1])
                    r80s.append(float(r80_pt["risk"]))
                    cov80s.append(float(r80_pt["coverage"]))
                    area = 0.0
                    prev_c = 0.0
                    for x in rc:
                        area += (x["coverage"] - prev_c) * x["risk"]
                        prev_c = x["coverage"]
                    aurcs.append(float(area))
                extra_ece.append(
                    {
                        "dataset": ds,
                        "model": m_disp,
                        "phase": ph,
                        "n_seeds": 3,
                        "test_n_per_seed": 3639 if ds == "jarvis_mbj" else 2287,
                        "run_names": ";".join(sub_q["run"].tolist()),
                        "aggregation": "arithmetic_mean_of_per_run_metrics_not_probability_ensemble",
                        "accuracy_mean": float(np.mean([m["accuracy"] for m in mlist])),
                        "accuracy_seed_sd": float(np.std([m["accuracy"] for m in mlist], ddof=1)),
                        "ece15_mean": float(np.mean([m["ece"] for m in mlist])),
                        "ece15_seed_sd": float(np.std([m["ece"] for m in mlist], ddof=1)),
                        "nll_mean": float(np.mean([m["nll"] for m in mlist])),
                        "nll_seed_sd": float(np.std([m["nll"] for m in mlist], ddof=1)),
                        "brier_mean": float(np.mean([m["brier"] for m in mlist])),
                        "brier_seed_sd": float(np.std([m["brier"] for m in mlist], ddof=1)),
                        "tie_aware_aurc_mean": float(np.mean(aurcs)),
                        "tie_aware_aurc_seed_sd": float(np.std(aurcs, ddof=1)),
                        "risk80_mean": float(np.mean(r80s)),
                        "risk80_seed_sd": float(np.std(r80s, ddof=1)),
                        "risk80_actual_coverage_mean": float(np.mean(cov80s)),
                        "risk80_actual_coverage_seed_sd": float(np.std(cov80s, ddof=1)),
                        "source_model": src_m,
                    }
                )
                rel_rows, risk_rows = _compute_curve_and_bins_from_preds(p_files, False, None, ph)
                for rr in rel_rows:
                    extra_rel.append({"dataset": ds, "model": m_disp, "phase": ph, **rr, "source_model": src_m})
                if ph == "calibrated":
                    for kr in risk_rows:
                        extra_risk.append({"dataset": ds, "model": m_disp, **kr, "source_model": src_m})

    prob_all = pd.concat([prob, pd.DataFrame(extra_ece)], ignore_index=True)
    assert len(prob_all) == 52, f"Expected 52 rows in si_fs3_ece.csv, got {len(prob_all)}"
    prob_all.to_csv(OUT_DIR / "si_fs3_ece.csv", index=False)

    rel_all = pd.concat([rel, pd.DataFrame(extra_rel)], ignore_index=True)
    rel_all.to_csv(OUT_DIR / "si_fs3_rel.csv", index=False)

    risk_all = pd.concat([risk, pd.DataFrame(extra_risk)], ignore_index=True)
    assert len(risk_all) == 2496, f"Expected 2496 rows in si_fs3_risk.csv, got {len(risk_all)}"
    risk_all.to_csv(OUT_DIR / "si_fs3_risk.csv", index=False)
    print(f"[OK] Exported FS3 CSVs ({len(prob_all)} prob summary, {len(rel_all)} rel bins, {len(risk_all)} risk pts)")


def build_fs4_sources() -> None:
    """Export FS4 low-data (1%, 10%, 100%) learning curves and earlier structure protocol."""
    ld = pd.read_csv(SOURCES / "phase3-lowdata-summary.csv").copy()
    assert len(ld) == 20
    ld["model_display"] = ld["model"].map(norm_model)

    p3 = pd.read_csv(SOURCES / "phase3-main-model-summary.csv").copy()
    keep_100 = {
        "THIS-THAT C1": "d0",
        "THIS-THAT + CGTNet": "f1",
        "CGTNet": "gnn",
        "Qwen classifier C1": "qwen_classifier",
        "Qwen generation C1": "qwen_generation",
    }
    sub100 = p3[p3["model"].isin(keep_100)].copy()
    sub100["training_percent"] = 100
    sub100["source_key"] = sub100["model"].map(keep_100)
    sub100["model_display"] = sub100["model"].map(norm_model)

    cols = [
        "training_percent",
        "dataset",
        "model_display",
        "train_n",
        "test_n",
        "raw_roc_auc_mean",
        "raw_roc_auc_sd",
        "raw_accuracy_mean",
        "raw_accuracy_sd",
    ]
    df_ld = pd.concat([ld[cols], sub100[cols]], ignore_index=True).sort_values(
        ["dataset", "model_display", "training_percent"]
    )
    assert len(df_ld) == 30
    df_ld.to_csv(OUT_DIR / "si_fs4_lowdata.csv", index=False)

    p2_perf = pd.read_csv(SOURCES / "phase2-performance.csv")
    early = p2_perf[p2_perf["task"].isin(["jarvis_mbj", "jarvis_spillage"])].copy()
    assert len(early) == 16
    early_disp = {
        "D0": "THIS-THAT 1.0 (D0)",
        "D7": "Decider 4B v3 (D7)",
        "D8": "JevEmbed 0.6B (D8)",
        "GNN": "CGTNet-R (GNN)",
        "F1-D0": "F1 Concat (D0)",
        "F1-D7": "F1 Concat (D7)",
        "F1-D8": "F1 Concat (D8)",
        "F2-D0": "F2 Token Inj. (D0)",
    }
    early["model_display"] = early["model"].map(early_disp)
    early.to_csv(OUT_DIR / "si_fs4_early.csv", index=False)
    print("[OK] Exported FS4 CSVs (30 low-data pts, 16 early-protocol rows)")


def build_fs5_sources() -> None:
    """Export FS5 C0/C1/C2 intervals, token budgets, and epoch-wise validation NLL curves."""
    inf = pd.read_csv(SOURCES / "p0-information_interval_summary.csv").copy()
    assert len(inf) == 18
    fam_disp = {
        "information_d0": "THIS-THAT",
        "information_qwen_classifier": "Qwen clf",
        "information_qwen_generation": "Qwen gen",
    }
    inf["family_display"] = inf["family"].map(fam_disp)
    inf["excludes_zero"] = (inf["delta_auc_lo"] > 0.0) | (inf["delta_auc_hi"] < 0.0)
    inf.to_csv(OUT_DIR / "si_fs5_info.csv", index=False)

    tb = pd.read_csv(SOURCES / "p0-extracts" / "token_budget_summary.csv").copy()
    assert len(tb) == 120
    assert int(tb["over_budget"].sum()) == 0
    tb.to_csv(OUT_DIR / "si_fs5_tokens.csv", index=False)

    tc = pd.read_csv(SOURCES / "p0-extracts" / "training_curves.csv")
    tc_sub = tc[
        tc["task"].isin(["phase2_jarvis_mbj", "phase2_jarvis_spillage"])
        & (tc["mode"] == "pure")
    ].copy()
    tc_sub["dataset"] = tc_sub["task"].str.replace("phase2_", "", regex=False)
    tc_sub["view"] = tc_sub["representation"].str.extract(r"geometry_(c\d)_v1")[0].str.upper()
    agg = (
        tc_sub.groupby(["dataset", "family", "view", "epoch"], as_index=False)
        .agg(
            val_nll_mean=("val_nll", "mean"),
            val_nll_sd=("val_nll", "std"),
            train_loss_mean=("train_loss", "mean"),
            best_val_epoch_mean=("best_val_epoch", "mean"),
            n_seeds=("seed", "nunique"),
        )
    )
    agg.to_csv(OUT_DIR / "si_fs5_curves.csv", index=False)
    print(f"[OK] Exported FS5 CSVs (18 info CIs, 120 token rows, {len(agg)} curve pts)")


def build_fs6_sources() -> None:
    """Export FS6 synthetic alpha probes, 30 mechanism runs, strict pairs, and donor coverage."""
    syn = pd.read_csv(SOURCES / "phase3-synthetic-summary.csv").copy()
    assert len(syn) == 18
    alpha_map = {"alpha_0": 0.0, "alpha_0p5": 0.5, "alpha_1": 1.0}
    syn["alpha"] = syn["dataset"].map(alpha_map)
    syn["model_display"] = syn["model"].map(norm_model)
    syn.to_csv(OUT_DIR / "si_fs6_synth.csv", index=False)

    mech = pd.read_csv(SOURCES / "phase3-mechanism-results.csv").copy()
    assert len(mech) == 30
    parsed = []
    pat = re.compile(r"^f1-(.+)-c\d-r3-seed(\d+)-(mismatched_graph|zero_graph_embedding)$")
    for _, r in mech.iterrows():
        m = pat.match(str(r["name"]))
        assert m, f"Unexpected mechanism run name: {r['name']}"
        ds_raw, sd_str, interv = m.groups()
        parsed.append(
            {
                "name": r["name"],
                "dataset": ds_raw,
                "seed": int(sd_str),
                "intervention": interv,
                "protocol": r["protocol"],
                "samples": int(r["samples"]),
                "accuracy": float(r["accuracy"]),
                "reference_accuracy": float(r["reference_accuracy"]),
                "accuracy_difference": float(r["accuracy_difference"]),
            }
        )
    df_mech = pd.DataFrame(parsed)
    assert int((df_mech["protocol"] == "strict_original_baseline").sum()) == 29
    df_mech.to_csv(OUT_DIR / "si_fs6_mech.csv", index=False)

    pairs = pd.read_csv(
        SOURCES / "pr5-20261117" / "p0-extracts" / "main-strict-same-atom-pairs.csv"
    ).copy()
    assert len(pairs) == 18
    pairs["model_display"] = pairs["model"].map(norm_model)
    pairs.to_csv(OUT_DIR / "si_fs6_pairs.csv", index=False)

    cov = pd.read_csv(SOURCES / "p0-extracts" / "same_composition_coverage.csv").copy()
    assert len(cov) == 8
    cov.to_csv(OUT_DIR / "si_fs6_cov.csv", index=False)
    print("[OK] Exported FS6 CSVs (18 synthetic, 30 mechanism, 18 strict-pair, 8 coverage rows)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_table1_source()
    build_fs1_sources()
    build_fs2_sources()
    build_fs3_sources()
    build_fs4_sources()
    build_fs5_sources()
    build_fs6_sources()
    print("[DONE] Table 1 and all SI FS1-FS6 decoupled source_data CSVs verified and ready.")


if __name__ == "__main__":
    main()

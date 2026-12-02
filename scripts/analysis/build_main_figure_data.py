#!/usr/bin/env python3
"""Prepare and verify decoupled source CSVs under figures/source_data/ for Figures 2-5.

Reads raw/published evidence tables under sources/ (read-only) and existing
extracted ROC/CM tables under figures/source_data/fig2_*.csv, performs strict
schema and numerical parity assertions, and writes clean CSVs for Figs. 3-5.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "sources"
CONTROLS = ROOT / "scratch" / "reviewer_controls_20261202"
OUT_DIR = ROOT / "figures" / "source_data"


def normalize_phase3_model(name: str) -> str:
    """Normalize source model key to manuscript display name."""
    mapping = {
        "CGTNet": "CGTNet-R",
        "THIS-THAT + CGTNet": "THIS-THAT + CGTNet-R",
        "Qwen generation C1": "Qwen 1-tok. C1",
        "Qwen clf + CGTNet": "Qwen clf. + CGTNet-R",
        "Qwen clf + AtomNet": "Qwen clf. + AtomNet",
        "Qwen clf + ALIGNN": "Qwen clf. + ALIGNN",
        "Qwen classifier + CGTNet": "Qwen clf. + CGTNet-R",
        "Qwen classifier + AtomNet": "Qwen clf. + AtomNet",
        "Qwen classifier + ALIGNN": "Qwen clf. + ALIGNN",
    }
    return mapping.get(name, name)


def verify_fig2_sources() -> None:
    """Verify existing Fig. 2 ROC and CM extracted CSVs against manifest."""
    manifest_path = OUT_DIR / "fig2_extract_manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_rows = {
        "fig2_a_roc.csv": 1005,
        "fig2_b_roc.csv": 1005,
        "fig2_c_roc.csv": 603,
        "fig2_d_roc.csv": 603,
        "fig2_a_cm.csv": 4,
        "fig2_b_cm.csv": 4,
        "fig2_c_cm.csv": 4,
        "fig2_d_cm.csv": 4,
    }
    for rel_path, meta in manifest["files"].items():
        full_path = ROOT / rel_path
        assert full_path.exists(), f"Missing extracted file {full_path}"
        digest = hashlib.sha256(full_path.read_bytes()).hexdigest()
        assert digest == meta["sha256"], f"SHA mismatch on {rel_path}"
        df = pd.read_csv(full_path)
        assert len(df) == meta["rows"] == expected_rows[full_path.name], (
            f"Row count mismatch on {rel_path}: {len(df)}"
        )
    print(
        f"[OK] Verified Fig. 2 ROC/CM CSVs (max diff vs published: "
        f"{manifest['max_abs_diff_vs_published_summaries']:.3e})"
    )


def build_fig3_sources() -> None:
    """Export Fig. 3a-b summary + 3-seed micro-dots and Fig. 3c-d forest intervals."""
    df_sum = pd.read_csv(SOURCES / "phase3-main-model-summary.csv")
    keep_models = [
        "THIS-THAT C1",
        "CGTNet",
        "THIS-THAT + CGTNet",
        "AtomNet",
        "THIS-THAT + AtomNet",
        "ALIGNN",
        "THIS-THAT + ALIGNN",
    ]
    sub = df_sum[df_sum["model"].isin(keep_models)].copy()
    assert len(sub) == 14, f"Expected 14 rows for fig3_ab_abs, got {len(sub)}"
    sub["source_model"] = sub["model"]
    sub["model"] = sub["source_model"].map(normalize_phase3_model)
    cols_ab = [
        "dataset",
        "model",
        "source_model",
        "raw_roc_auc_mean",
        "raw_roc_auc_sd",
        "raw_accuracy_mean",
        "raw_accuracy_sd",
        "run_names",
    ]
    sub = sub[cols_ab].reset_index(drop=True)

    # Append 6 Qwen clf. + GNN summary rows & 18 seed rows from exp2_qwen_f1_summary/runs
    q_sum = pd.read_csv(CONTROLS / "exp2_qwen_f1_summary.csv")
    q_runs = pd.read_csv(CONTROLS / "exp2_qwen_f1_runs.csv")
    q_fus_sum = q_sum[q_sum["model"].str.startswith("Qwen classifier +")].copy()
    assert len(q_fus_sum) == 6
    gnn_map = {"cgtnet": "CGTNet-R", "atomnet": "AtomNet", "alignn": "ALIGNN"}
    q_abs_rows = []
    q_seed_rows = []
    for _, qr in q_fus_sum.iterrows():
        m_disp = normalize_phase3_model(str(qr["model"]))
        bb_key = {"Qwen clf. + CGTNet-R": "cgtnet_r", "Qwen clf. + AtomNet": "atomnet", "Qwen clf. + ALIGNN": "alignn"}[m_disp]
        r_sub = q_runs[(q_runs["task"] == qr["task"]) & (q_runs["gnn"] == bb_key)].sort_values("seed")
        assert len(r_sub) == 3
        q_abs_rows.append(
            {
                "dataset": qr["task"],
                "model": m_disp,
                "source_model": str(qr["model"]),
                "raw_roc_auc_mean": float(qr["auroc_mean"]),
                "raw_roc_auc_sd": float(qr["auroc_sd"]),
                "raw_accuracy_mean": float(qr["acc_mean"]),
                "raw_accuracy_sd": float(qr["acc_sd"]),
                "run_names": ";".join(r_sub["run"].tolist()),
            }
        )
        for _, rr in r_sub.iterrows():
            q_seed_rows.append(
                {
                    "dataset": rr["task"],
                    "model": m_disp,
                    "source_model": str(qr["model"]),
                    "run": rr["run"],
                    "seed": int(rr["seed"]),
                    "raw_roc_auc": float(rr["raw_auroc"]),
                    "raw_accuracy": float(rr["raw_acc"]),
                }
            )
    sub = pd.concat([sub, pd.DataFrame(q_abs_rows)], ignore_index=True)
    assert len(sub) == 20, f"Expected 20 rows for fig3_ab_abs, got {len(sub)}"
    sub.to_csv(OUT_DIR / "fig3_ab_abs.csv", index=False)

    # 3-seed individual run dots joined via run_names
    df_runs = pd.read_csv(SOURCES / "phase3-model-runs.csv").set_index("run")
    seed_rows = []
    max_diff = 0.0
    for _, row in sub[~sub["model"].str.startswith("Qwen clf.")].iterrows():
        runs = [r.strip() for r in str(row["run_names"]).split(";") if r.strip()]
        assert len(runs) == 3, f"Expected 3 runs for {row['dataset']} {row['model']}"
        aucs = []
        for r in runs:
            assert r in df_runs.index, f"Missing run {r} in phase3-model-runs.csv"
            rec = df_runs.loc[r]
            aucs.append(float(rec["raw_roc_auc"]))
            seed_rows.append(
                {
                    "dataset": row["dataset"],
                    "model": row["model"],
                    "source_model": row["source_model"],
                    "run": r,
                    "seed": int(rec["seed"]),
                    "raw_roc_auc": float(rec["raw_roc_auc"]),
                    "raw_accuracy": float(rec["raw_accuracy"]),
                }
            )
        diff = abs(float(np.mean(aucs)) - float(row["raw_roc_auc_mean"]))
        max_diff = max(max_diff, diff)
    assert max_diff < 1e-12, f"3-seed mean parity failed: max_diff={max_diff}"
    df_seeds = pd.DataFrame(seed_rows + q_seed_rows)
    assert len(df_seeds) == 60, f"Expected 60 seed rows, got {len(df_seeds)}"

    # Verify all 18 (6 configs x 3 seeds) have fusion > text and fusion > graph
    for ds in ["jarvis_mbj", "jarvis_spillage"]:
        text_seeds = df_seeds[(df_seeds["dataset"] == ds) & (df_seeds["model"] == "THIS-THAT C1")].set_index("seed")
        for bb in ["CGTNet-R", "AtomNet", "ALIGNN"]:
            gnn_seeds = df_seeds[(df_seeds["dataset"] == ds) & (df_seeds["model"] == bb)].set_index("seed")
            fus_seeds = df_seeds[
                (df_seeds["dataset"] == ds) & (df_seeds["model"] == f"THIS-THAT + {bb}")
            ].set_index("seed")
            for sd in [17, 42, 2026]:
                assert fus_seeds.loc[sd, "raw_roc_auc"] > text_seeds.loc[sd, "raw_roc_auc"]
                assert fus_seeds.loc[sd, "raw_roc_auc"] > gnn_seeds.loc[sd, "raw_roc_auc"]
    df_seeds.to_csv(OUT_DIR / "fig3_ab_seeds.csv", index=False)

    # Fig. 3c-d forest plot source (24 rows = 12 existing + 6 vs_qwen_fusion + 6 qwen_vs_gnn)
    df_for = pd.read_csv(SOURCES / "p0-fusion_interval_summary.csv")
    fsub = df_for[
        df_for["dataset"].isin(["jarvis_mbj", "jarvis_spillage"])
        & (df_for["seed"] == "pooled")
    ].copy()
    assert len(fsub) == 12, f"Expected 12 pooled interval rows, got {len(fsub)}"

    def parse_backbone(contrast: str) -> str:
        for key, disp in [("CGTNet", "CGTNet-R"), ("AtomNet", "AtomNet"), ("ALIGNN", "ALIGNN")]:
            if key in contrast:
                return disp
        raise ValueError(f"Cannot parse backbone from contrast={contrast}")

    fsub["backbone"] = fsub["contrast"].map(parse_backbone)
    fsub["excludes_zero"] = (fsub["delta_auc_lo"] > 0.0) | (fsub["delta_auc_hi"] < 0.0)
    assert int(fsub["excludes_zero"].sum()) == 11, (
        f"Expected 11/12 CIs excluding zero, got {fsub['excludes_zero'].sum()}"
    )
    zero_span = fsub[~fsub["excludes_zero"]]
    assert len(zero_span) == 1
    assert zero_span.iloc[0]["dataset"] == "jarvis_spillage"
    assert zero_span.iloc[0]["family"] == "fusion_vs_text"
    assert zero_span.iloc[0]["backbone"] == "CGTNet-R"

    cols_cd = [
        "dataset",
        "family",
        "backbone",
        "contrast",
        "delta_auc",
        "delta_auc_lo",
        "delta_auc_hi",
        "delta_accuracy",
        "seeds_negative",
        "excludes_zero",
    ]
    fsub = fsub[cols_cd].reset_index(drop=True)

    # Append 6 THIS-THAT + GNN vs Qwen clf + GNN and 6 Qwen clf + GNN vs GNN from exp2_paired_bootstrap_summary.csv
    pb = pd.read_csv(CONTROLS / "exp2_paired_bootstrap_summary.csv")
    extra_rows = []
    for _, pr in pb.iterrows():
        c = str(pr["contrast"])
        if c.startswith("THIS-THAT + ") and "Qwen clf +" in c:
            fam = "tt_fusion_vs_qwen_fusion"
        elif c.startswith("Qwen clf + ") and (" - CGTNet" in c or " - AtomNet" in c or " - ALIGNN" in c):
            fam = "qwen_fusion_vs_graph"
        else:
            continue
        extra_rows.append(
            {
                "dataset": pr["task"],
                "family": fam,
                "backbone": parse_backbone(c),
                "contrast": c,
                "delta_auc": float(pr["delta_auc"]),
                "delta_auc_lo": float(pr["delta_auc_lo"]),
                "delta_auc_hi": float(pr["delta_auc_hi"]),
                "delta_accuracy": float(pr["delta_acc"]),
                "seeds_negative": np.nan,
                "excludes_zero": bool((pr["delta_auc_lo"] > 0.0) or (pr["delta_auc_hi"] < 0.0)),
            }
        )
    fsub = pd.concat([fsub, pd.DataFrame(extra_rows)], ignore_index=True)
    assert len(fsub) == 24, f"Expected 24 rows in fig3_cd_forest.csv, got {len(fsub)}"
    fsub.to_csv(OUT_DIR / "fig3_cd_forest.csv", index=False)
    print(f"[OK] Exported Fig. 3 CSVs (20 abs, 60 seed dots [max_diff={max_diff:.2e}], 24 forest CIs)")


def build_fig4_sources() -> None:
    """Export Fig. 4a-b Phase 2 composition efficiency and Fig. 4c-d Phase 3 structure Pareto."""
    df_p2 = pd.read_csv(SOURCES / "phase2-current-summary.csv")
    df_pub = pd.read_csv(SOURCES / "published-three-objective-summary.csv")

    key_map = {
        "D7": "Decider 4B v3",
        "D0": "THIS-THAT 1.0",
        "D8": "JevEmbed 0.6B",
        "Roost": "Roost",
        "LightGBM": "LightGBM",
    }
    sub_p2 = df_p2[df_p2["task"].isin(["expt_is_metal", "glass"]) & df_p2["model"].isin(key_map)].copy()
    assert len(sub_p2) == 10, f"Expected 10 Phase 2 rows, got {len(sub_p2)}"
    sub_p2["source_model"] = sub_p2["model"]
    sub_p2["model"] = sub_p2["source_model"].map(key_map)
    sub_p2["area_pt2"] = np.where(
        sub_p2["training_gpu_hours_mean"].notna(),
        35.0 + 1400.0 * sub_p2["training_gpu_hours_mean"],
        np.nan,
    )

    # Assert LightGBM latency & GPU·h are NaN, never 0
    lgb = sub_p2[sub_p2["model"] == "LightGBM"]
    assert lgb["latency_p50_ms_mean"].isna().all()
    assert lgb["training_gpu_hours_mean"].isna().all()

    # Cross-check parity against published-three-objective-summary.csv
    pub_p2 = df_pub[df_pub["panel"] == "composition_phase2"].set_index(["task", "model"])
    max_diff = 0.0
    for _, r in sub_p2.iterrows():
        ref = pub_p2.loc[(r["task"], r["model"])]
        max_diff = max(max_diff, abs(float(r["raw_roc_auc_mean"]) - float(ref["auroc"])))
        if pd.notna(r["latency_p50_ms_mean"]):
            max_diff = max(max_diff, abs(float(r["latency_p50_ms_mean"]) - float(ref["p50_ms"])))
            max_diff = max(max_diff, abs(float(r["training_gpu_hours_mean"]) - float(ref["training_gpu_hours"])))
    assert max_diff < 1e-9, f"Fig 4ab parity mismatch: {max_diff}"

    cols_4ab = [
        "task",
        "model",
        "source_model",
        "raw_roc_auc_mean",
        "raw_roc_auc_sd",
        "raw_accuracy_mean",
        "raw_accuracy_sd",
        "latency_p50_ms_mean",
        "latency_p50_ms_sd",
        "training_gpu_hours_mean",
        "training_gpu_hours_sd",
        "area_pt2",
    ]
    sub_p2[cols_4ab].reset_index(drop=True).to_csv(OUT_DIR / "fig4_ab_comp.csv", index=False)

    # Phase 3 9-system structure table
    df_p3 = pd.read_csv(SOURCES / "phase3-main-model-summary.csv").copy()
    assert len(df_p3) == 18, f"Expected 18 Phase 3 rows, got {len(df_p3)}"
    df_p3["source_model"] = df_p3["model"]
    df_p3["model"] = df_p3["source_model"].map(normalize_phase3_model)
    df_p3["mixed_gpu_rtx4090"] = df_p3["benchmark_gpu_by_seed"].astype(str).str.contains("RTX 4090;")
    assert int(df_p3["mixed_gpu_rtx4090"].sum()) == 2
    assert set(df_p3[df_p3["mixed_gpu_rtx4090"]]["model"]) == {"CGTNet-R"}

    cols_4cd = [
        "dataset",
        "model",
        "source_model",
        "raw_roc_auc_mean",
        "raw_roc_auc_sd",
        "raw_accuracy_mean",
        "bench_p50_ms_mean",
        "bench_p50_ms_sd",
        "bench_materials_per_second_mean",
        "mixed_gpu_rtx4090",
    ]
    # Append Qwen gen. (unconstr.) and 3 Qwen clf. + GNN configs (total 13 x 2 = 26 rows)
    og_sum = pd.read_csv(CONTROLS / "exp1_open_gen_summary.csv")
    og_runs = pd.read_csv(CONTROLS / "exp1_open_gen_runs.csv")
    q_sum = pd.read_csv(CONTROLS / "exp2_qwen_f1_summary.csv")
    q_runs = pd.read_csv(CONTROLS / "exp2_qwen_f1_runs.csv")

    extra_4cd = []
    for ds in ["jarvis_mbj", "jarvis_spillage"]:
        row_lora = og_sum[(og_sum["task"] == ds) & (og_sum["mode"] == "lora_unconstrained")].iloc[0]
        tput_lora = float(og_runs[(og_runs["task"] == ds) & (og_runs["mode"] == "lora_unconstrained")]["materials_per_second"].mean())
        extra_4cd.append(
            {
                "dataset": ds,
                "model": "Qwen gen. (unconstr.)",
                "source_model": "lora_unconstrained",
                "raw_roc_auc_mean": float(row_lora["auroc_mean"]),
                "raw_roc_auc_sd": float(row_lora["auroc_sd"]),
                "raw_accuracy_mean": float(row_lora["acc_mean"]),
                "bench_p50_ms_mean": float(row_lora["p50_ms_mean"]),
                "bench_p50_ms_sd": float(row_lora["p50_ms_sd"]),
                "bench_materials_per_second_mean": tput_lora,
                "mixed_gpu_rtx4090": False,
            }
        )
        for bb_key, bb_disp in [("cgtnet_r", "CGTNet-R"), ("atomnet", "AtomNet"), ("alignn", "ALIGNN")]:
            src_m = f"Qwen classifier + {bb_disp.replace('-R', '')}"
            row_qf = q_sum[(q_sum["task"] == ds) & (q_sum["model"] == src_m)].iloc[0]
            tput_qf = float(q_runs[(q_runs["task"] == ds) & (q_runs["gnn"] == bb_key)]["materials_per_second"].mean())
            extra_4cd.append(
                {
                    "dataset": ds,
                    "model": f"Qwen clf. + {bb_disp}",
                    "source_model": src_m,
                    "raw_roc_auc_mean": float(row_qf["auroc_mean"]),
                    "raw_roc_auc_sd": float(row_qf["auroc_sd"]),
                    "raw_accuracy_mean": float(row_qf["acc_mean"]),
                    "bench_p50_ms_mean": float(row_qf["p50_ms_mean"]),
                    "bench_p50_ms_sd": float(row_qf["p50_ms_sd"]),
                    "bench_materials_per_second_mean": tput_qf,
                    "mixed_gpu_rtx4090": False,
                }
            )

    df_4cd = pd.concat([df_p3[cols_4cd], pd.DataFrame(extra_4cd)], ignore_index=True)
    assert len(df_4cd) == 26, f"Expected 26 rows in fig4_cd_struct.csv, got {len(df_4cd)}"
    df_4cd.to_csv(OUT_DIR / "fig4_cd_struct.csv", index=False)

    offscale = og_sum[og_sum["mode"].isin(["free_cot", "free_thinking"])].copy()
    assert len(offscale) == 4
    offscale.to_csv(OUT_DIR / "fig4_cd_offscale.csv", index=False)
    print(f"[OK] Exported Fig. 4 CSVs (10 comp [max_diff={max_diff:.2e}], 26 struct, 4 off-scale)")


def build_fig5_sources() -> None:
    """Export Fig. 5a-b proper score deltas, Fig. 5c risk-coverage + ops, Fig. 5d reliability."""
    df_gains = pd.read_csv(SOURCES / "published-fusion-joint-gains.csv").copy()
    assert len(df_gains) == 6
    df_gains["source_gnn"] = df_gains["gnn"]
    df_gains["gnn"] = df_gains["gnn"].map(lambda g: "CGTNet-R" if g == "CGTNet" else g)
    for col in [
        "cal_nll_delta_text",
        "cal_nll_delta_graph",
        "cal_brier_delta_text",
        "cal_brier_delta_graph",
    ]:
        assert (df_gains[col] < 0.0).all(), f"Expected all < 0 in {col}"
    df_gains.to_csv(OUT_DIR / "fig5_ab_deltas.csv", index=False)

    triads = {
        "jarvis_mbj": ["THIS-THAT C1", "AtomNet", "THIS-THAT + AtomNet"],
        "jarvis_spillage": ["THIS-THAT C1", "ALIGNN", "THIS-THAT + ALIGNN"],
    }

    # Risk-coverage curves (calibrated only, NO phase column in risk_plot_source.csv)
    df_risk = pd.read_csv(SOURCES / "p0-extracts" / "risk_plot_source.csv")
    assert "phase" not in df_risk.columns
    mask_r = pd.Series(False, index=df_risk.index)
    for ds, mods in triads.items():
        mask_r |= (df_risk["dataset"] == ds) & (df_risk["model"].isin(mods))
    sub_risk = df_risk[mask_r & (df_risk["coverage"] >= 0.20)].copy().reset_index(drop=True)
    assert len(sub_risk) > 400

    # Add Qwen clf. + AtomNet (MBJ) & Qwen clf. + ALIGNN (Spillage) risk-coverage curves & ops
    q_runs = pd.read_csv(CONTROLS / "exp2_qwen_f1_runs.csv")
    q_sum = pd.read_csv(CONTROLS / "exp2_qwen_f1_summary.csv")
    req_grid = sorted(sub_risk["requested"].unique())
    q_risk_rows = []
    q_ops_rows = []
    for ds, bb_key, m_disp in [
        ("jarvis_mbj", "atomnet", "Qwen clf. + AtomNet"),
        ("jarvis_spillage", "alignn", "Qwen clf. + ALIGNN"),
    ]:
        r_sub = q_runs[(q_runs["task"] == ds) & (q_runs["gnn"] == bb_key)].sort_values("seed")
        assert len(r_sub) == 3
        seed_curves = []
        actual_cov80s = []
        for _, rr in r_sub.iterrows():
            fj = json.loads((CONTROLS / "results" / "qwen-f1" / "outputs" / rr["run"] / "full_run.json").read_text())
            rc = fj["metrics"]["test"]["calibrated"]["risk_coverage"]
            # Evaluate tie-aware risk-coverage directly at each requested grid point from test_predictions.jsonl
            preds = [json.loads(line) for line in (CONTROLS / "results" / "qwen-f1" / "outputs" / rr["run"] / "evaluation" / "test_predictions.jsonl").open()]
            items = []
            for p in preds:
                prob = float(p["calibrated_probabilities"][1])
                conf = prob if prob >= 0.5 else (1.0 - prob)
                err = 1.0 if (1 if prob >= 0.5 else 0) != int(p["label"]) else 0.0
                items.append((conf, err))
            items.sort(key=lambda t: -t[0])
            n_tot = len(items)
            # Group ties
            blocks = []
            i = 0
            while i < n_tot:
                j = i + 1
                while j < n_tot and items[j][0] == items[i][0]:
                    j += 1
                blocks.append((j / n_tot, sum(t[1] for t in items[:j]) / j))
                i = j
            curve_map = {}
            for req in req_grid:
                cov_v, rsk_v = next((c, r) for (c, r) in blocks if c >= req - 1e-12)
                curve_map[req] = (cov_v, rsk_v)
            seed_curves.append(curve_map)
            actual_cov80s.append(curve_map[0.80][0])

        for req in req_grid:
            q_risk_rows.append(
                {
                    "dataset": ds,
                    "model": m_disp,
                    "requested": req,
                    "coverage": float(np.mean([sc[req][0] for sc in seed_curves])),
                    "risk": float(np.mean([sc[req][1] for sc in seed_curves])),
                }
            )
        bb_src = {"atomnet": "AtomNet", "alignn": "ALIGNN"}[bb_key]
        qs = q_sum[(q_sum["task"] == ds) & (q_sum["model"] == f"Qwen classifier + {bb_src}")].iloc[0]
        q_ops_rows.append(
            {
                "dataset": ds,
                "model": m_disp,
                "phase": "calibrated",
                "ece15_mean": float(qs["cal_ece_mean"]),
                "ece15_seed_sd": float(qs["cal_ece_sd"]),
                "nll_mean": float(qs["cal_nll_mean"]),
                "nll_seed_sd": float(qs["cal_nll_sd"]),
                "brier_mean": float(qs["cal_brier_mean"]),
                "brier_seed_sd": float(qs["cal_brier_sd"]),
                "tie_aware_aurc_mean": float(r_sub["cal_aurc"].mean()),
                "tie_aware_aurc_seed_sd": float(r_sub["cal_aurc"].std(ddof=1)),
                "risk80_mean": float(qs["cal_risk80_mean"]),
                "risk80_seed_sd": float(r_sub["cal_risk80"].std(ddof=1)),
                "risk80_actual_coverage_mean": float(np.mean(actual_cov80s)),
            }
        )

    sub_risk = pd.concat([sub_risk, pd.DataFrame(q_risk_rows)], ignore_index=True)
    sub_risk.to_csv(OUT_DIR / "fig5_c_risk.csv", index=False)

    # Operating points (Risk@80%, AURC, ECE15) from main-probability-summary.csv
    df_prob = pd.read_csv(SOURCES / "pr5-20261117" / "p0-extracts" / "main-probability-summary.csv")
    mask_p = pd.Series(False, index=df_prob.index)
    for ds, mods in triads.items():
        mask_p |= (df_prob["dataset"] == ds) & (df_prob["model"].isin(mods))
    sub_ops = df_prob[mask_p & (df_prob["phase"] == "calibrated")].copy()
    assert len(sub_ops) == 6
    cols_ops = [
        "dataset",
        "model",
        "phase",
        "ece15_mean",
        "ece15_seed_sd",
        "nll_mean",
        "nll_seed_sd",
        "brier_mean",
        "brier_seed_sd",
        "tie_aware_aurc_mean",
        "tie_aware_aurc_seed_sd",
        "risk80_mean",
        "risk80_seed_sd",
        "risk80_actual_coverage_mean",
    ]
    sub_ops = pd.concat([sub_ops[cols_ops], pd.DataFrame(q_ops_rows)], ignore_index=True)
    assert len(sub_ops) == 8
    sub_ops.to_csv(OUT_DIR / "fig5_c_ops.csv", index=False)

    # Reliability curves (raw + calibrated)
    df_rel = pd.read_csv(SOURCES / "p0-extracts" / "reliability_plot_source.csv")
    mask_rel = pd.Series(False, index=df_rel.index)
    for ds, mods in triads.items():
        mask_rel |= (df_rel["dataset"] == ds) & (df_rel["model"].isin(mods))
    sub_rel = df_rel[mask_rel].copy().reset_index(drop=True)
    assert len(sub_rel) == 96, f"Expected 96 reliability rows (2x3x2x8 bins), got {len(sub_rel)}"
    sub_rel.to_csv(OUT_DIR / "fig5_d_rel.csv", index=False)
    print(
        f"[OK] Exported Fig. 5 CSVs (6 deltas, {len(sub_risk)} risk pts, 6 ops, {len(sub_rel)} rel bins)"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_fig2_sources()
    build_fig3_sources()
    build_fig4_sources()
    build_fig5_sources()
    print("[DONE] All Figs. 2-5 decoupled source_data CSVs verified and ready.")


if __name__ == "__main__":
    main()

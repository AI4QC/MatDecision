#!/usr/bin/env python3
"""Generate Main Table 1 (Markdown + APS LaTeX) and Supplementary Tables S1-S7 (Markdown).

Reads ONLY verified CSVs/JSONs under figures/source_data/ and sources/.
Outputs:
  - exports/main-table-1.md
  - exports/si-tables.md
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "sources"
SRC = ROOT / "figures" / "source_data"
EXPORTS = ROOT / "exports"


def norm_model_tbl(m: str) -> str:
    return {"D0": "THIS-THAT 1.0", "D7": "Decider 4B v3", "D8": "JevEmbed 0.6B"}.get(m, m)


def fmt_msd(m: float, sd: float, digits: int = 4, pct: bool = False, n_seeds: int = 3) -> str:
    if pd.isna(m):
        return "—"
    scale = 100.0 if pct else 1.0
    if pd.isna(sd) or n_seeds <= 1:
        return f"{m * scale:.{digits}f}"
    return f"{m * scale:.{digits}f} ± {sd * scale:.{digits}f}"


def build_main_table1() -> None:
    df = pd.read_csv(SRC / "table1_main.csv")
    assert len(df) == 36

    lines = [
        "# Table 1 — Main Three-Objective Performance Summary",
        "",
        "> Programmatically generated from `figures/source_data/table1_main.csv` (anchored to `sources/published-three-objective-summary.csv`, `sources/phase2-current-summary.csv`, `sources/phase3-main-model-summary.csv`, and `sources/pr5-20261117/p0-extracts/main-probability-summary.csv`).",
        "",
        "## 1. Publication Markdown Table",
        "",
        "| Task & Split Protocol | Model | Family | Accuracy (% ± SD) | AUROC (mean ± SD) | Latency `p50` (ms) / Adapt (`GPU·h`) | Calibrated `NLL / Brier / ECE15` | `Risk@80%` |",
        "|---|---|---|---|---|---|---|---|",
    ]

    winners = {
        ("expt_is_metal", "Decider 4B v3"),
        ("glass", "LightGBM"),
        ("jarvis_mbj", "THIS-THAT + AtomNet"),
        ("jarvis_spillage", "THIS-THAT + ALIGNN"),
    }
    prev_task = None
    for _, r in df.iterrows():
        t_cell = f"**{r['task_display']}**" if r["task_display"] != prev_task else ""
        prev_task = r["task_display"]
        ns = int(r["n_seeds"])

        acc_str = fmt_msd(r["accuracy_mean"], r["accuracy_sd"], digits=2, pct=True, n_seeds=ns)
        auc_str = fmt_msd(r["auroc_mean"], r["auroc_sd"], digits=4, pct=False, n_seeds=ns)

        if r["gpu_note"] == "CPU_ONLY":
            eff_str = "— $^a$"
        elif pd.notna(r["training_gpu_hours_mean"]):
            eff_str = f"{r['p50_ms_mean']:.2f} ± {r['p50_ms_sd']:.2f} ms / {r['training_gpu_hours_mean']:.4f} h"
        else:
            foot = " $^b$" if r["gpu_note"] == "MIXED_SEED17_RTX4090" else ""
            eff_str = f"{r['p50_ms_mean']:.2f} ± {r['p50_ms_sd']:.2f} ms ({r['materials_per_s_mean']:.1f}/s){foot}"

        prob_str = f"{r['cal_nll_mean']:.4f} / {r['cal_brier_mean']:.4f} / {r['cal_ece_mean']:.4f}"
        risk_str = fmt_msd(r["cal_risk80_mean"], r["cal_risk80_sd"], digits=4, pct=False, n_seeds=ns)

        m_disp = f"**{r['model']}**" if (r["task_key"], r["model"]) in winners else r["model"]
        lines.append(
            f"| {t_cell} | {m_disp} | {r['family']} | {acc_str} | {auc_str} | {eff_str} | {prob_str} | {risk_str} |"
        )

    lines.extend(
        [
            "",
            "**Footnotes:**",
            "- $^a$ `LightGBM` is a deterministic CPU gradient-boosted tree baseline using `matminer` composition features (`1` seed across `5` folds); GPU inference latency and GPU adaptation hours are not applicable and left blank rather than zero-filled.",
            "- $^b$ Phase 3 structure inference latency was benchmarked on a single `NVIDIA GeForce RTX 4090 D` (`48 GB` budget, warmup `20` steps), except standalone `CGTNet-R`, which averages one `RTX 4090` run (`seed 17`) with two `RTX 4090 D` runs (`seeds 42, 2026`). Phase 2 and Phase 3 latencies are measured under distinct stage protocols and are compared strictly within stage.",
            "- **Metric polarity:** `Accuracy`, `AUROC`, and `Throughput (mat./s)` — *The higher the better*; `Latency p50`, `Adapt (GPU·h)`, `NLL`, `Brier`, `ECE15`, and `Risk@80%` — *The lower the better*.",
            "- Classification accuracy and AUROC are evaluated on raw model outputs; `NLL`, two-class `Brier`, `15`-bin `ECE15`, and `Risk@80%` (error rate at $\\ge 80\\%$ retained coverage) are evaluated after held-out single-parameter temperature scaling (arithmetic mean across runs, not probability ensembles).",
            "",
            "---",
            "",
            "## 2. APS / *PRX Intelligence* `revtex4-2` LaTeX Source",
            "",
            "```latex",
            "\\begin{table*}[t]",
            "\\caption{Test accuracy, area under the ROC curve (AUROC), latency $p_{50}$, and calibrated probability metrics. For composition tasks, test metrics are averaged over out-of-fold partitions per seed with single-run training GPU hours in parentheses beside $p_{50}$. Metrics for structure tasks are evaluated on fixed composition-cluster holdouts (inference throughputs in Supplemental Table~S5). Values are three-seed means $\pm 1\\sigma$ (except the single deterministic LightGBM run). Boldface indicates the highest mean AUROC per task. Temperature scaling on the calibration split precedes evaluation of negative log-likelihood (NLL), two-class Brier score (range $0$--$2$), 15-bin expected calibration error ($\\mathrm{ECE}_{15}$, seed spreads in Supplemental Table~S4), and $\\mathrm{Risk@80\\%}$ (error rate on the 80\\% highest-confidence test predictions).}",
            "\\label{tab:main_three_objective}",
            "\\begin{ruledtabular}",
            "\\begin{tabular}{llcccccc}",
            "Task & Model & Accuracy (\\%) & AUROC & Latency $p_{50}$ (ms) / Adapt & $\\text{NLL}_{\\text{cal}}$ & $\\text{Brier}_{\\text{cal}}$ & $\\text{ECE}_{15}$ / $\\text{Risk@80\\%}$ \\\\",
            "\\hline",
        ]
    )

    prev_task = None
    for _, r in df.iterrows():
        if prev_task is not None and r["task_display"] != prev_task:
            lines.append("\\hline")
        t_tex = r["task_key"].replace("_", "\\_") if r["task_display"] != prev_task else ""
        prev_task = r["task_display"]

        ns = int(r["n_seeds"])
        acc_tex = fmt_msd(r["accuracy_mean"], r["accuracy_sd"], digits=2, pct=True, n_seeds=ns).replace("±", "$\\pm$")
        auc_tex = fmt_msd(r["auroc_mean"], r["auroc_sd"], digits=4, pct=False, n_seeds=ns).replace("±", "$\\pm$")
        if r["gpu_note"] == "CPU_ONLY":
            eff_tex = "---\\footnotemark[1]"
        elif pd.notna(r["training_gpu_hours_mean"]):
            eff_tex = f"{r['p50_ms_mean']:.1f} / {r['training_gpu_hours_mean']:.3f}\\,h"
        else:
            mark = "\\footnotemark[2]" if r["gpu_note"] == "MIXED_SEED17_RTX4090" else ""
            eff_tex = f"{r['p50_ms_mean']:.1f}{mark} ({r['materials_per_s_mean']:.1f}/s)"

        lines.append(
            f"{t_tex} & {r['model']} & {acc_tex} & {auc_tex} & {eff_tex} & "
            f"{r['cal_nll_mean']:.4f} & {r['cal_brier_mean']:.4f} & "
            f"{r['cal_ece_mean']:.4f} / {r['cal_risk80_mean']:.4f} \\\\"
        )

    lines.extend(
        [
            "\\end{tabular}",
            "\\end{ruledtabular}",
            "\\footnotetext[1]{CPU gradient-boosted tree baseline; GPU latency and adaptation GPU$\\cdot$h not applicable.}",
            "\\footnotetext[2]{Standalone CGTNet-R mixes seed 17 (RTX 4090) with seeds 42 and 2026 (RTX 4090 D); all other Phase 3 runs use RTX 4090 D.}",
            "\\end{table*}",
            "```",
            "",
        ]
    )

    (EXPORTS / "main-table-1.md").write_text("\n".join(lines), encoding="utf-8")
    print("[OK] Wrote exports/main-table-1.md")


def build_si_tables() -> None:
    t1 = pd.read_csv(SRC / "table1_main.csv")
    parts = pd.read_csv(SRC / "si_fs1_partitions.csv")
    pi = pd.read_csv(SRC / "si_fs2_paired54.csv")
    prob36 = pd.read_csv(SRC / "si_fs3_ece.csv")
    mech = pd.read_csv(SRC / "si_fs6_mech.csv")
    pairs = pd.read_csv(SRC / "si_fs6_pairs.csv")
    runs = pd.read_csv(SOURCES / "phase3-model-runs.csv")
    mcards = json.loads((SOURCES / "model-card-provenance-20261117.json").read_text(encoding="utf-8"))
    sidx = json.loads((SOURCES / "source-index.json").read_text(encoding="utf-8"))
    f2_man = json.loads((SRC / "fig2_extract_manifest.json").read_text(encoding="utf-8"))

    out = [
        "# Supplementary Tables S1–S7",
        "",
        "> Programmatically generated from verified local tables under `sources/` and `figures/source_data/`. Zero manual transcription. **Metric polarity:** `Accuracy`, `Balanced Acc.`, `Macro-F1`, `AUROC`, `PR-AUC`, `Pair Ranking Accuracy`, `Throughput`, and positive fusion/view `ΔAUROC / ΔAcc.` — *The higher the better*; `Latency (p50/p95)`, `Adapt (GPU·h)`, `ECE15`, `NLL`, `Brier`, `AURC`, and `Risk@80%` — *The lower the better*.",
        "",
        "---",
        "",
        "## Supplementary Table S1 — Dataset Partitions, Model Backbones, Training Budgets, and Provenance",
        "",
        "### S1A. Dataset Partitions and Evaluation Protocols",
        "",
        "| Task | Stage & Split Protocol | Train | Val | Cal | Test | Total | Class Balance / Test Clusters |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in parts.iterrows():
        cl = f", `{int(r['clusters_test'])}` clusters" if pd.notna(r["clusters_test"]) else ""
        out.append(
            f"| `{r['display']}` | {r['stage']} | {int(r['train_n']):,} | {int(r['val_n']):,} | "
            f"{int(r['cal_n']):,} | {int(r['test_n']):,} | **{int(r['total_n']):,}** | {r['pos_frac_note']}{cl} |"
        )

    # Summarize recorded batch_size & accumulation per (decision_family, graph_encoder, mode) from phase3-model-runs.csv
    main_runs = runs[runs["task"].isin(["phase2_jarvis_mbj", "phase2_jarvis_spillage"])].copy()
    main_runs["graph_encoder"] = main_runs["graph_encoder"].fillna("—")
    cfg_grp = (
        main_runs.groupby(["decision_family", "graph_encoder", "mode"], as_index=False)
        .agg(
            batch_sizes=("batch_size", lambda s: ",".join(sorted({str(int(x)) for x in s}))),
            accum=("accumulation", lambda s: ",".join(sorted({str(int(x)) for x in s}))),
            warmup=("bench_warmup", lambda s: ",".join(sorted({str(int(x)) for x in s.dropna()}))),
            n_runs=("run", "count"),
        )
    )
    out.extend(
        [
            "",
            "### S1B. Phase 3 Recorded Batch, Accumulation, and Warmup Configurations (`phase3-model-runs.csv`)",
            "",
            "| Decision / LLM Family | Crystal GNN Encoder | Mode | Batch Size | Grad. Accum. | Benchmark Warmup | Completed Runs (MBJ+Spill) |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for _, r in cfg_grp.iterrows():
        out.append(
            f"| `{r['decision_family']}` | `{r['graph_encoder']}` | `{r['mode']}` | `{r['batch_sizes']}` | "
            f"`{r['accum']}` | `{r['warmup']}` | {int(r['n_runs'])} |"
        )

    out.extend(
        [
            "",
            "### S1C. Upstream Model-Card Provenance Boundary (`model-card-provenance-20261117.json`)",
            "",
            "| Model Key | Upstream URL | Access Date | Card SHA-256 | Provenance Scope Note |",
            "|---|---|---|---|---|",
        ]
    )
    for rec in mcards["records"]:
        out.append(
            f"| `{rec['model']}` | {rec['url']} | `{rec['access_date']}` | `{rec['sha256'][:16]}...` | {rec['read_scope']} |"
        )

    # Table S2: Extended Classification & Class-Imbalance Metrics
    out.extend(
        [
            "",
            "---",
            "",
            "## Supplementary Table S2 — Extended Classification and Class-Imbalance Metrics (All 36 Main Configurations)",
            "",
            "| Task | Model | Accuracy (% ± SD) | Balanced Acc. (% ± SD) | Macro-F1 (mean ± SD) | AUROC (mean ± SD) | PR-AUC (mean ± SD) |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for _, r in t1.iterrows():
        ns = int(r["n_seeds"])
        out.append(
            f"| `{r['task_key']}` | {r['model']} | {fmt_msd(r['accuracy_mean'], r['accuracy_sd'], 2, True, ns)} | "
            f"{fmt_msd(r['balanced_acc_mean'], r['balanced_acc_sd'], 2, True, ns)} | "
            f"{fmt_msd(r['macro_f1_mean'], r['macro_f1_sd'], 4, False, ns)} | "
            f"{fmt_msd(r['auroc_mean'], r['auroc_sd'], 4, False, ns)} | "
            f"{fmt_msd(r['pr_auc_mean'], r['pr_auc_sd'], 4, False, ns)} |"
        )

    f0_df = pd.read_csv(SRC / "si_s2b_fold0_sensitivity.csv")
    out.extend(
        [
            "",
            "### S2B. Phase 2 Untouched Four-Fold Sensitivity Audit (Excluding Exploratory `fold 0`)",
            "",
            "| Task | Model | Split Scope | AUROC | Accuracy (%) | Cal. NLL | Cal. Brier | Cal. ECE15 |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for _, r in f0_df.iterrows():
        out.append(
            f"| `{r['task']}` | {norm_model_tbl(str(r['model']))} | {r['split']} | {r['auroc']} | {r['accuracy_pct']} | {r['cal_nll']} | {r['cal_brier']} | {r['cal_ece']} |"
        )

    og_df = pd.read_csv(SRC / "si_s2c_opengen.csv")
    out.extend(
        [
            "",
            "### S2C. Unconstrained Autoregressive Decoding & Zero-Shot Reasoning Controls (`open-gen`)",
            "",
            "| Task | Mode | Seeds | Accuracy (% ± SD) | AUROC | Strict Parse | Unparseable | Mean Tokens | `p50` (ms) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for _, r in og_df.iterrows():
        ns = int(r["n_seeds"])
        out.append(
            f"| `{r['task']}` | `{r['mode']}` | {ns} | {fmt_msd(r['acc_mean'], r['acc_sd'], 2, True, ns)} | "
            f"{fmt_msd(r['auroc_mean'], r['auroc_sd'], 4, False, ns)} | {100.0*r['strict_parse_rate']:.1f}% | "
            f"{100.0*r['unparseable_rate']:.1f}% | {r['mean_tokens']:.1f} | {r['p50_ms_mean']:.1f} |"
        )

    # Table S3: All 78 Pooled Paired Statistical Contrasts
    pi78 = pd.read_csv(SRC / "si_fs2_paired78.csv")
    pooled78 = pi78[pi78["seed"] == "pooled"].copy()
    assert len(pooled78) == 78
    out.extend(
        [
            "",
            "---",
            "",
            "## Supplementary Table S3 — Complete 78 Pooled Cluster-Bootstrap Paired Contrasts (`si_fs2_paired78.csv`)",
            "",
            "> Conditional on existing splits across `2,000` composition/cell-cluster bootstrap draws (exploratory, unadjusted for multiplicity).",
            "",
            "| Dataset | Family | Contrast (`A - B`) | $N$ (Clusters) | $\\Delta\\text{AUROC}$ `[95% CI]` | $\\Delta\\text{Acc.}$ `[95% CI]` | $\\Delta p_{\\text{true}}$ | Mean TV | Neg. Seeds (Acc.) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for _, r in pooled78.iterrows():
        d_auc = (
            f"{r['delta_auc']:+.4f} [{r['delta_auc_lo']:+.4f}, {r['delta_auc_hi']:+.4f}]"
            if pd.notna(r["delta_auc"])
            else "—"
        )
        d_acc = f"{r['delta_accuracy']:+.4f} [{r['delta_accuracy_lo']:+.4f}, {r['delta_accuracy_hi']:+.4f}]"
        d_pt = f"{r['delta_p_true']:+.4f}" if pd.notna(r["delta_p_true"]) else "—"
        mtv = f"{r['mean_tv']:.4f}" if pd.notna(r["mean_tv"]) else "—"
        sneg = str(int(r["seeds_negative"])) if pd.notna(r["seeds_negative"]) else "—"
        diag = " *(indep. diag.)*" if str(r.get("contains_independent_diagnostic", "")) == "True" else ""
        out.append(
            f"| `{r['dataset']}` | `{r['family']}` | {r['contrast_display']}{diag} | "
            f"{int(r['n'])} ({int(r['n_groups'])}) | {d_auc} | {d_acc} | {d_pt} | {mtv} | {sneg} |"
        )

    # Table S4: Full 52-Row Raw & Calibrated Probability Table
    out.extend(
        [
            "",
            "---",
            "",
            "## Supplementary Table S4 — Complete Pre- (`raw`) and Post-Temperature-Scaling (`calibrated`) Probability Metrics (52 Rows)",
            "",
            "| Dataset | Model | Phase | `ECE15` (mean ± SD) | `NLL` (mean ± SD) | `Brier` (mean ± SD) | `AURC` (mean ± SD) | `Risk@80%` (mean ± SD) | Actual Cov.@80% |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for _, r in prob36.iterrows():
        out.append(
            f"| `{r['dataset']}` | {r['model']} | `{r['phase']}` | "
            f"{fmt_msd(r['ece15_mean'], r['ece15_seed_sd'], 4)} | "
            f"{fmt_msd(r['nll_mean'], r['nll_seed_sd'], 4)} | "
            f"{fmt_msd(r['brier_mean'], r['brier_seed_sd'], 4)} | "
            f"{fmt_msd(r['tie_aware_aurc_mean'], r['tie_aware_aurc_seed_sd'], 4)} | "
            f"{fmt_msd(r['risk80_mean'], r['risk80_seed_sd'], 4)} | "
            f"{r['risk80_actual_coverage_mean']:.4f} |"
        )

    # Table S5: Hardware, Timing Scope, Latency p50/p95, Throughput & GPU·h
    p2_curr = pd.read_csv(SOURCES / "phase2-current-summary.csv")
    p3_main = pd.read_csv(SOURCES / "phase3-main-model-summary.csv")
    out.extend(
        [
            "",
            "---",
            "",
            "## Supplementary Table S5 — Recorded Inference Timing, Throughput, Adaptation Cost, and Hardware Conditions",
            "",
            "- **Phase 3 Benchmark Measurement Scope (`phase3-model-runs.csv`):** Batch-one end-to-end representation + tokenization + graph construction + device transfer + forward pass + output transfer + calibrated task postprocessing (`20` warmup iterations excluded; model/dataset disk loading excluded).",
            "",
            "| Stage & Task | Model | Recorded Hardware | `p50` Latency (ms ± SD) | `p95` Latency (ms) | Throughput (mat./s ± SD) | Single-Run Adapt (`GPU·h` ± SD) |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for task in ["expt_is_metal", "glass"]:
        sub = p2_curr[p2_curr["task"] == task]
        for _, r in sub.iterrows():
            m_name = {"D0": "THIS-THAT 1.0", "D7": "Decider 4B v3", "D8": "JevEmbed 0.6B"}.get(r["model"], r["model"])
            hw = "CPU (deterministic)" if m_name == "LightGBM" else "Single 48 GB GPU"
            p50 = fmt_msd(r["latency_p50_ms_mean"], r["latency_p50_ms_sd"], 2)
            p95 = f"{r['latency_p95_ms_mean']:.2f}" if pd.notna(r["latency_p95_ms_mean"]) else "—"
            gpuh = fmt_msd(r["training_gpu_hours_mean"], r["training_gpu_hours_sd"], 4)
            out.append(f"| Phase 2 `{task}` | {m_name} | {hw} | {p50} | {p95} | — | {gpuh} |")

    for _, r in p3_main.iterrows():
        m_name = {"CGTNet": "CGTNet-R", "THIS-THAT + CGTNet": "THIS-THAT + CGTNet-R"}.get(r["model"], r["model"])
        r_list = [x.strip() for x in str(r["run_names"]).split(";") if x.strip()]
        p95_m = float(runs.set_index("run").loc[r_list, "bench_p95_ms"].mean())
        hw = (
            "seed 17: RTX 4090; seeds 42,2026: RTX 4090 D"
            if "RTX 4090;" in str(r["benchmark_gpu_by_seed"])
            else "3 seeds: NVIDIA RTX 4090 D"
        )
        p50 = fmt_msd(r["bench_p50_ms_mean"], r["bench_p50_ms_sd"], 2)
        tput = fmt_msd(r["bench_materials_per_second_mean"], r["bench_materials_per_second_sd"], 2)
        out.append(f"| Phase 3 `{r['dataset']}` | {m_name} | {hw} | {p50} | {p95_m:.2f} | {tput} | — |")

    # Table S6: 30 Mechanism Interventions + 18 Strict Same-Atom Pair Rankings
    out.extend(
        [
            "",
            "---",
            "",
            "## Supplementary Table S6 — Counterfactual Graph Interventions (30 Runs) and Strict Polymorph Pair Rankings (18 Configs)",
            "",
            "### S6A. 30 Inference-Time Counterfactual Graph Interventions (`THIS-THAT + CGTNet-R`)",
            "",
            "| Run Name | Dataset | Seed | Intervention | Baseline Protocol | $N$ | Ref. Acc. | Intervened Acc. | $\\Delta\\text{Accuracy}$ |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for _, r in mech.iterrows():
        out.append(
            f"| `{r['name']}` | `{r['dataset']}` | {int(r['seed'])} | `{r['intervention']}` | "
            f"`{r['protocol']}` | {int(r['samples'])} | {r['reference_accuracy']:.4f} | "
            f"{r['accuracy']:.4f} | **{r['accuracy_difference']:+.4f}** |"
        )

    out.extend(
        [
            "",
            "### S6B. Strict Same-Composition, Same-Atom-Count Opposite-Label Pair Ranking (`main-strict-same-atom-pairs.csv`)",
            "",
            "| Dataset | Model | Overlapping Pairs / Seed | Opposite-Label Groups | Pair Ranking Accuracy (mean ± SD) |",
            "|---|---|---|---|---|",
        ]
    )
    for _, r in pairs.iterrows():
        out.append(
            f"| `{r['dataset']}` | {r['model_display']} | {int(r['n_pairs_per_seed'])} | "
            f"{int(r['n_groups_with_opposite_labels'])} | {fmt_msd(r['pair_ranking_mean'], r['pair_ranking_seed_sd'], 4)} |"
        )

    # Table S7: Provenance, Split Hashes, and SHA-256 Checksum Index
    out.extend(
        [
            "",
            "---",
            "",
            "## Supplementary Table S7 — Dataset Split Hashes and Source Artifact SHA-256 Index",
            "",
            "### S7A. Phase 3 Dataset Snapshot & Split Hashes (`253` Completed Runs Across 7 Tasks)",
            "",
            "| Task | Completed Runs | Train $N$ | Test $N$ | `split_hash` (prefix) | `rows_sha256` (prefix) |",
            "|---|---|---|---|---|---|",
        ]
    )
    snap = (
        runs.groupby("task", as_index=False)
        .agg(
            n_runs=("run", "count"),
            train_n=("train_n", lambda s: ",".join(sorted({str(int(x)) for x in s}))),
            test_n=("test_n", lambda s: ",".join(sorted({str(int(x)) for x in s}))),
            split_h=("split_hash", lambda s: "; ".join(sorted({str(x)[:16] for x in s}))),
            rows_h=("rows_sha256", lambda s: "; ".join(sorted({str(x)[:16] for x in s}))),
        )
    )
    for _, r in snap.iterrows():
        out.append(
            f"| `{r['task']}` | {int(r['n_runs'])} | `{r['train_n']}` | `{r['test_n']}` | "
            f"`{r['split_h']}...` | `{r['rows_h']}...` |"
        )

    out.extend(
        [
            "",
            "### S7B. Primary Evidence & Extracted Source SHA-256 Registry",
            "",
            "| Local Path | Bytes | SHA-256 Checksum |",
            "|---|---|---|",
        ]
    )
    tracked_files = [rec["file"] for rec in sidx["records"]] + [
        "sources/phase2-current-summary.csv",
        "sources/phase3-model-runs.csv",
        "sources/p0-extracts/paired_intervals.csv",
        "sources/p0-extracts/reliability_plot_source.csv",
        "sources/p0-extracts/risk_plot_source.csv",
        "sources/p0-extracts/same_composition_coverage.csv",
        "sources/p0-extracts/token_budget_summary.csv",
        "sources/p0-extracts/training_curves.csv",
    ] + list(f2_man["files"].keys())

    seen = set()
    for rel in tracked_files:
        if rel in seen:
            continue
        seen.add(rel)
        fp = ROOT / rel
        if fp.exists():
            b = fp.read_bytes()
            sha = hashlib.sha256(b).hexdigest()
            out.append(f"| `{rel}` | {len(b):,} | `{sha}` |")

    out.append("")
    (EXPORTS / "si-tables.md").write_text("\n".join(out), encoding="utf-8")
    print("[OK] Wrote exports/si-tables.md (Tables S1-S7)")


def export_overleaf_csvs() -> None:
    """Export LaTeX-ready CSV tables directly to scratch/overleaf/tables/."""
    import csv

    ov_dir = ROOT / "scratch" / "overleaf" / "tables"
    ov_dir.mkdir(parents=True, exist_ok=True)
    t1 = pd.read_csv(SRC / "table1_main.csv")

    def _pm(m: float, s: float, d: int, pct: bool = False, ns: int = 3) -> str:
        if pd.isna(m):
            return "---"
        sc = 100.0 if pct else 1.0
        if pd.isna(s) or ns <= 1:
            return f"${m * sc:.{d}f}$"
        return f"${m * sc:.{d}f} \\pm {s * sc:.{d}f}$"

    def _p50(m: float) -> str:
        if m >= 100.0:
            return f"${m:.0f}$"
        if m >= 10.0:
            return f"${m:.1f}$"
        return f"${m:.2f}$"

    def _tput(v: float) -> str:
        return f"${v:.0f}$" if v >= 100.0 else f"${v:.2f}$" if v < 10.0 else f"${v:.1f}$"

    # 1) table1.csv (36 rows)
    winners = {
        ("expt_is_metal", "Decider 4B v3"),
        ("glass", "LightGBM"),
        ("jarvis_mbj", "THIS-THAT + AtomNet"),
        ("jarvis_spillage", "THIS-THAT + ALIGNN"),
    }
    task_short = {
        "expt_is_metal": "Expt-is-metal (5-fold)",
        "glass": "Glass (5-fold)",
        "jarvis_mbj": "JARVIS MBJ (cluster)",
        "jarvis_spillage": "JARVIS Spillage (cluster)",
    }
    t1_rows = []
    prev_t = None
    for _, r in t1.iterrows():
        tk = str(r["task_key"])
        t_cell = task_short[tk] if tk != prev_t else ""
        prev_t = tk
        ns = int(r["n_seeds"])
        is_w = (tk, str(r["model"])) in winners
        m_cell = f"\\textbf{{{r['model']}}}" if is_w else str(r["model"])
        acc_c = _pm(r["accuracy_mean"], r["accuracy_sd"], 1, True, ns)
        auc_c = (
            f"$\\mathbf{{{r['auroc_mean']:.3f}}} \\pm {r['auroc_sd']:.3f}$"
            if (is_w and ns > 1)
            else (f"$\\mathbf{{{r['auroc_mean']:.3f}}}$" if is_w else _pm(r["auroc_mean"], r["auroc_sd"], 3, False, ns))
        )
        if r["gpu_note"] == "CPU_ONLY":
            lat_c = "---\\footnotemark[1]"
        elif pd.notna(r["training_gpu_hours_mean"]):
            lat_c = f"{{{_p50(r['p50_ms_mean'])} (${r['training_gpu_hours_mean']:.3f}$\\,h)}}"
        else:
            ft = "\\footnotemark[2]" if r["gpu_note"] == "MIXED_SEED17_RTX4090" else ""
            lat_c = f"{_p50(r['p50_ms_mean'])}{ft} ({_tput(r['materials_per_s_mean'])}/s)"
        prob_c = f"${r['cal_nll_mean']:.3f}$ / ${r['cal_brier_mean']:.3f}$ / ${r['cal_ece_mean']:.3f}$"
        r80_c = _pm(r["cal_risk80_mean"], r["cal_risk80_sd"], 3, False, ns)
        t1_rows.append([t_cell, m_cell, acc_c, auc_c, lat_c, prob_c, r80_c])

    def _write_raw_csv(path: Path, header: list[str], rows_list: list[list[str]]) -> None:
        lines = [",".join(header)] + [",".join(str(x) for x in row) for row in rows_list]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _write_raw_csv(ov_dir / "table1.csv", ["task", "model", "acc", "auroc", "latency", "prob", "risk80"], t1_rows)

    # 2) table_s2.csv (36 rows)
    s2_rows = []
    prev_t = None
    for _, r in t1.iterrows():
        tk = str(r["task_key"])
        t_cell = task_short[tk] if tk != prev_t else ""
        prev_t = tk
        ns = int(r["n_seeds"])
        s2_rows.append([
            t_cell,
            str(r["model"]),
            _pm(r["accuracy_mean"], r["accuracy_sd"], 2, True, ns),
            _pm(r["auroc_mean"], r["auroc_sd"], 4, False, ns),
            _pm(r["balanced_acc_mean"], r["balanced_acc_sd"], 2, True, ns),
            _pm(r["macro_f1_mean"], r["macro_f1_sd"], 4, False, ns),
            _pm(r["pr_auc_mean"], r["pr_auc_sd"], 4, False, ns),
        ])
    _write_raw_csv(ov_dir / "table_s2.csv", ["task", "model", "acc", "auroc", "bacc", "mf1", "prauc"], s2_rows)

    # 3) table_s2b.csv (Phase 2 folds 1-4 sensitivity)
    f0_df = pd.read_csv(SRC / "si_s2b_fold0_sensitivity.csv")
    task_disp_s2b = {"expt_is_metal": "Expt-is-metal", "glass": "Glass"}
    s2b_rows = []
    prev_t2b = None
    for _, r in f0_df.iterrows():
        pm_tok = r"\pm"
        tk = str(r["task"])
        t_cell = task_disp_s2b.get(tk, tk.replace("_", "\\_")) if tk != prev_t2b else ""
        prev_t2b = tk
        sp_cell = str(r["split"]).replace("0-4", "0--4").replace("1-4", "1--4")
        s2b_rows.append([
            t_cell,
            norm_model_tbl(str(r["model"])),
            sp_cell,
            f"${str(r['auroc']).replace('±', pm_tok)}$",
            f"${str(r['accuracy_pct']).replace('±', pm_tok)}$",
            f"${str(r['cal_nll']).replace('±', pm_tok)}$",
            f"${str(r['cal_brier']).replace('±', pm_tok)}$",
            f"${str(r['cal_ece']).replace('±', pm_tok)}$",
        ])
    _write_raw_csv(ov_dir / "table_s2b.csv", ["task", "model", "split", "auroc", "acc", "cnll", "cbrier", "cece"], s2b_rows)

    # 4) table_s3.csv (78 pooled contrasts, sorted cleanly by dataset) + table_s3a (48) / table_s3b (30) / table_s3c (24 controls NLL/Brier)
    pi78 = pd.read_csv(SRC / "si_fs2_paired78.csv")
    pooled78 = pi78[pi78["seed"] == "pooled"].copy()
    ds_order_s3 = {"alpha_0": 0, "alpha_0p5": 1, "alpha_1": 2, "jarvis_mbj": 3, "jarvis_spillage": 4}
    pooled78["_ord"] = pooled78["dataset"].map(lambda x: ds_order_s3.get(str(x), 99))
    pooled78 = pooled78.sort_values("_ord", kind="mergesort").drop(columns=["_ord"]).reset_index(drop=True)
    ds_disp = {
        "jarvis_mbj": "JARVIS MBJ",
        "jarvis_spillage": "JARVIS Spillage",
        "alpha_0": "$\\alpha=0.0$",
        "alpha_0p5": "$\\alpha=0.5$",
        "alpha_1": "$\\alpha=1.0$",
    }
    s3_rows = []
    prev_ds3 = None
    for _, r in pooled78.iterrows():
        ds_raw = str(r["dataset"])
        ds_c = ds_disp.get(ds_raw, ds_raw.replace("_", "\\_")) if ds_raw != prev_ds3 else ""
        prev_ds3 = ds_raw
        fam_c = str(r["family"]).replace("_", "\\_")
        c_str = str(r["contrast_display"]).replace(" - ", " $-$ ").replace("_", "\\_")
        if str(r.get("contains_independent_diagnostic", "")) == "True":
            c_str += "$^{\\dagger}$"
        n_c = f"{{{int(r['n']):,} ({int(r['n_groups']):,})}}"
        d_auc = f"{{${r['delta_auc']:+.4f}$ $[{r['delta_auc_lo']:+.4f}, {r['delta_auc_hi']:+.4f}]$}}" if pd.notna(r["delta_auc"]) else "---"
        d_acc = f"{{${r['delta_accuracy']:+.4f}$ $[{r['delta_accuracy_lo']:+.4f}, {r['delta_accuracy_hi']:+.4f}]$}}"
        d_pt = f"${r['delta_p_true']:+.4f}$" if pd.notna(r["delta_p_true"]) else "---"
        mtv = f"${r['mean_tv']:.4f}$" if pd.notna(r["mean_tv"]) else "---"
        s3_rows.append([ds_c, fam_c, c_str, n_c, d_auc, d_acc, d_pt, mtv])
    s3_hdr = ["dataset", "family", "contrast", "nclust", "dauc", "dacc", "dptrue", "mtv"]
    _write_raw_csv(ov_dir / "table_s3.csv", s3_hdr, s3_rows)
    _write_raw_csv(ov_dir / "table_s3a.csv", s3_hdr, s3_rows[:48])
    _write_raw_csv(ov_dir / "table_s3b.csv", s3_hdr, s3_rows[48:])

    # 4b) table_s3c.csv (24 control contrasts: ΔNLL_cal and ΔBrier_cal)
    ctrl24 = pooled78[pooled78["delta_nll"].notna()].copy()
    s3c_rows = []
    prev_ds3c = None
    for _, r in ctrl24.iterrows():
        ds_raw = str(r["dataset"])
        ds_c = ds_disp.get(ds_raw, ds_raw.replace("_", "\\_")) if ds_raw != prev_ds3c else ""
        prev_ds3c = ds_raw
        fam_c = str(r["family"]).replace("_", "\\_")
        c_str = str(r["contrast_display"]).replace(" - ", " $-$ ").replace("_", "\\_")
        n_c = f"{{{int(r['n']):,} ({int(r['n_groups']):,})}}"
        d_nll = f"{{${r['delta_nll']:+.4f}$ $[{r['delta_nll_lo']:+.4f}, {r['delta_nll_hi']:+.4f}]$}}"
        d_bri = f"{{${r['delta_brier']:+.4f}$ $[{r['delta_brier_lo']:+.4f}, {r['delta_brier_hi']:+.4f}]$}}"
        s3c_rows.append([ds_c, fam_c, c_str, n_c, d_nll, d_bri])
    _write_raw_csv(ov_dir / "table_s3c.csv", ["dataset", "family", "contrast", "nclust", "dnll", "dbrier"], s3c_rows)

    # 5) table_s4.csv (52 rows, sorted by dataset)
    prob52 = pd.read_csv(SRC / "si_fs3_ece.csv").copy()
    ds_order_s4 = {"jarvis_mbj": 0, "jarvis_spillage": 1}
    prob52["_ord"] = prob52["dataset"].map(lambda x: ds_order_s4.get(str(x), 99))
    prob52 = prob52.sort_values("_ord", kind="mergesort").drop(columns=["_ord"]).reset_index(drop=True)
    s4_rows = []
    prev_ds = None
    ds_map4 = {"jarvis_mbj": "JARVIS MBJ", "jarvis_spillage": "JARVIS Spillage"}
    for _, r in prob52.iterrows():
        ds = str(r["dataset"])
        d_c = ds_map4[ds] if ds != prev_ds else ""
        prev_ds = ds
        s4_rows.append([
            d_c,
            str(r["model"]),
            str(r["phase"]),
            _pm(r["nll_mean"], r["nll_seed_sd"], 4),
            _pm(r["brier_mean"], r["brier_seed_sd"], 4),
            _pm(r["ece15_mean"], r["ece15_seed_sd"], 4),
            _pm(r["tie_aware_aurc_mean"], r["tie_aware_aurc_seed_sd"], 4),
            _pm(r["risk80_mean"], r["risk80_seed_sd"], 4),
        ])
    _write_raw_csv(ov_dir / "table_s4.csv", ["dataset", "model", "phase", "nll", "brier", "ece15", "aurc", "risk80"], s4_rows)

    # 6) table_s5.csv (Phase 2 + Phase 3 + open-gen)
    p2_curr = pd.read_csv(SOURCES / "phase2-current-summary.csv")
    og_df = pd.read_csv(SRC / "si_s2c_opengen.csv")
    og_runs = pd.read_csv(ROOT / "scratch" / "reviewer_controls_20261202" / "exp1_open_gen_runs.csv")
    s5_rows = []
    for task, t_lbl in [("expt_is_metal", "Expt-is-metal"), ("glass", "Glass")]:
        sub = p2_curr[p2_curr["task"] == task]
        prev_l = None
        for _, r in sub.iterrows():
            t_c = t_lbl if t_lbl != prev_l else ""
            prev_l = t_lbl
            m_name = norm_model_tbl(str(r["model"]))
            hw = "CPU (deterministic)" if m_name == "LightGBM" else "{Single 48\\,GB GPU}"
            p50 = _pm(r["latency_p50_ms_mean"], r["latency_p50_ms_sd"], 2) if pd.notna(r["latency_p50_ms_mean"]) else "---"
            p95 = f"${r['latency_p95_ms_mean']:.2f}$" if pd.notna(r["latency_p95_ms_mean"]) else "---"
            gpuh = _pm(r["training_gpu_hours_mean"], r["training_gpu_hours_sd"], 4) if pd.notna(r["training_gpu_hours_mean"]) else "---"
            s5_rows.append([t_c, m_name, hw, p50, p95, "---", gpuh])
    for ds, t_lbl in [("jarvis_mbj", "JARVIS MBJ"), ("jarvis_spillage", "JARVIS Spillage")]:
        sub = t1[t1["task_key"] == ds]
        prev_l = None
        for _, r in sub.iterrows():
            t_c = t_lbl if t_lbl != prev_l else ""
            prev_l = t_lbl
            hw = "{seed 17: RTX 4090; 42,2026: 4090 D}" if r["gpu_note"] == "MIXED_SEED17_RTX4090" else "{3 seeds: RTX 4090 D}"
            s5_rows.append([
                t_c,
                str(r["model"]),
                hw,
                _pm(r["p50_ms_mean"], r["p50_ms_sd"], 2),
                "---",
                _pm(r["materials_per_s_mean"], r["materials_per_s_sd"], 2),
                "---",
            ])
        for mode in ("free_cot", "free_thinking"):
            og_r = og_df[(og_df["task"] == ds) & (og_df["mode"] == mode)].iloc[0]
            og_sub = og_runs[(og_runs["task"] == ds) & (og_runs["mode"] == mode)].iloc[0]
            s5_rows.append([
                "",
                f"Qwen {mode.replace('_', ' ')} (s17)",
                "{seed 17: RTX 4090 D}",
                f"${og_r['p50_ms_mean']:.1f}$",
                f"${og_sub['p95_ms']:.1f}$",
                f"${og_sub['materials_per_second']:.3f}$",
                "---",
            ])
    _write_raw_csv(ov_dir / "table_s5.csv", ["task", "model", "hardware", "p50", "p95", "throughput", "gpuh"], s5_rows)

    print(f"[OK] Exported Overleaf CSVs to {ov_dir} (table1={len(t1_rows)}, s2={len(s2_rows)}, s3={len(s3_rows)}, s4={len(s4_rows)}, s5={len(s5_rows)})")


def main() -> None:
    build_main_table1()
    build_si_tables()
    export_overleaf_csvs()


if __name__ == "__main__":
    main()

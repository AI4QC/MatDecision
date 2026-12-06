#!/usr/bin/env python3
"""Pure-stdlib local analysis of Exp 1 (open-gen) and Exp 2 (Qwen classifier + GNN F1) controls."""

from __future__ import annotations

import csv
import json
import math
import os
import random
import statistics
from pathlib import Path

# MATDECISION_CONTROLS_LOCAL: local copy of the control results (results/, ref_predictions/).
# MATDECISION_SOURCES: directory holding phase3-main-model-summary.csv and p0-extracts/.
BASE = Path(os.environ.get("MATDECISION_CONTROLS_LOCAL", "artifacts/controls"))
RES = BASE / "results"
REF = BASE / "ref_predictions"
SRC = Path(os.environ.get("MATDECISION_SOURCES", "artifacts/sources"))


def aurc_and_risk80(rc: list[dict]) -> tuple[float, float]:
    r80 = next((x["risk"] for x in rc if x["coverage"] >= 0.80 - 1e-12), rc[-1]["risk"])
    area = 0.0
    prev_c = 0.0
    for x in rc:
        dc = x["coverage"] - prev_c
        area += dc * x["risk"]
        prev_c = x["coverage"]
    return float(area), float(r80)


def roc_auc_exact(y: list[int], scores: list[float]) -> float:
    """Exact tie-aware Mann-Whitney U AUROC."""
    n = len(y)
    order = sorted(range(n), key=lambda i: scores[i])
    rank_sum_pos = 0.0
    n_pos = 0
    i = 0
    while i < n:
        j = i + 1
        s_i = scores[order[i]]
        while j < n and scores[order[j]] == s_i:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if y[order[k]] == 1:
                rank_sum_pos += avg_rank
                n_pos += 1
        i = j
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_risk80_from_preds(y: list[int], p_cal: list[float]) -> float:
    n = len(y)
    items = []
    for yi, p in zip(y, p_cal):
        conf = p if p >= 0.5 else (1.0 - p)
        pred = 1 if p >= 0.5 else 0
        items.append((-conf, 1.0 if pred != yi else 0.0))
    items.sort(key=lambda t: t[0])
    idx = max(0, math.ceil(0.80 * n) - 1)
    return sum(t[1] for t in items[: idx + 1]) / (idx + 1)


def load_groups(task: str) -> tuple[dict[str, str], dict[str, int]]:
    groups, labels = {}, {}
    with (REF / f"{task}_test_groups.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            groups[r["id"]] = r["group"]
            labels[r["id"]] = int(r["label"])
    return groups, labels


def load_pred_map(path: Path, temperature: float | None = None, is_open_gen: bool = False) -> dict[str, dict]:
    out = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            rid = r["id"]
            if is_open_gen:
                y = int(r["target"])
                pred = int(r["pred_used"])
                l0, l1 = float(r["logits"][0]), float(r["logits"][1])
                m0 = max(l0, l1)
                e0, e1 = math.exp(l0 - m0), math.exp(l1 - m0)
                p1_raw = e1 / (e0 + e1)
                c0, c1 = l0 / temperature, l1 / temperature
                mc = max(c0, c1)
                ec0, ec1 = math.exp(c0 - mc), math.exp(c1 - mc)
                p1_cal = ec1 / (ec0 + ec1)
            else:
                y = int(r["label"])
                probs = r["probabilities"]
                pred = 1 if probs[1] >= probs[0] else 0
                p1_raw = float(probs[1])
                p1_cal = float(r["calibrated_probabilities"][1])
            p1c = max(1e-15, min(1.0 - 1e-15, p1_cal))
            nll = -(y * math.log(p1c) + (1 - y) * math.log(1.0 - p1c))
            brier = 2.0 * ((p1_cal - y) ** 2)
            out[rid] = dict(y=y, pred=pred, p1=p1_raw, cal_p1=p1_cal, nll=nll, brier=brier)
    return out


def collect_exp1():
    og_runs = []
    for p in sorted((RES / "open-gen/outputs").glob("*/full_run.json")):
        d = json.loads(p.read_text())
        mr = d["metrics"]["raw"]
        mc = d["metrics"]["calibrated"]
        ps = d["metrics"]["parse_stats"]
        b = d["benchmark"]
        og_runs.append(
            dict(
                run=p.parent.name,
                task=d["task"],
                mode=d["mode"],
                seed=d["seed"],
                raw_acc=mr["accuracy"],
                raw_auroc=mr["roc_auc"],
                cal_nll=mc["nll"],
                cal_brier=mc["brier"],
                cal_ece=mc["ece"],
                cal_risk80=mc["risk80"],
                cal_aurc=mc["aurc"],
                strict_parse_rate=ps["strict_parse_rate"],
                unparseable_rate=ps["unparseable_rate"],
                mean_tokens=ps["mean_generated_tokens"],
                p50_tokens=ps["p50_generated_tokens"],
                p95_tokens=ps["p95_generated_tokens"],
                p50_ms=b["p50_ms"],
                p95_ms=b["p95_ms"],
                materials_per_second=b["materials_per_second"],
                temperature=d["metrics"]["temperature"],
            )
        )
    with (BASE / "exp1_open_gen_runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(og_runs[0].keys()))
        w.writeheader()
        w.writerows(og_runs)

    ref_sum = {}
    with (SRC / "phase3-main-model-summary.csv").open() as f:
        for r in csv.DictReader(f):
            ref_sum[(r["dataset"], r["model"])] = r
    risk80_ref = {}
    with (SRC / "p0-extracts/risk_plot_source.csv").open() as f:
        for r in csv.DictReader(f):
            if abs(float(r["requested"]) - 0.80) < 1e-9:
                risk80_ref[(r["dataset"], r["model"])] = float(r["risk"])

    grouped = {}
    for r in og_runs:
        grouped.setdefault((r["task"], r["mode"]), []).append(r)

    summary_rows = []
    for task in ("jarvis_mbj", "jarvis_spillage"):
        for ref_m in ("THIS-THAT C1", "Qwen generation C1"):
            rr = ref_sum[(task, ref_m)]
            summary_rows.append(
                dict(
                    task=task,
                    mode=f"ref_{ref_m}",
                    n_seeds=int(rr["n_seeds"]),
                    acc_mean=float(rr["raw_accuracy_mean"]),
                    acc_sd=float(rr["raw_accuracy_sd"]),
                    auroc_mean=float(rr["raw_roc_auc_mean"]),
                    auroc_sd=float(rr["raw_roc_auc_sd"]),
                    cal_nll_mean=float(rr["cal_nll_mean"]),
                    cal_nll_sd=float(rr["cal_nll_sd"]),
                    cal_brier_mean=float(rr["cal_brier_mean"]),
                    cal_ece_mean=float(rr["cal_ece_mean"]),
                    cal_risk80_mean=risk80_ref[(task, ref_m)],
                    strict_parse_rate=1.0,
                    unparseable_rate=0.0,
                    mean_tokens=1.0,
                    p50_ms_mean=float(rr["bench_p50_ms_mean"]),
                    p50_ms_sd=float(rr["bench_p50_ms_sd"]),
                )
            )
        for mode in ("lora_unconstrained", "free_cot", "free_thinking"):
            rs = grouped[(task, mode)]
            def m(k): return statistics.mean(x[k] for x in rs)
            def s(k): return statistics.stdev(x[k] for x in rs) if len(rs) > 1 else 0.0
            summary_rows.append(
                dict(
                    task=task,
                    mode=mode,
                    n_seeds=len(rs),
                    acc_mean=m("raw_acc"),
                    acc_sd=s("raw_acc"),
                    auroc_mean=m("raw_auroc"),
                    auroc_sd=s("raw_auroc"),
                    cal_nll_mean=m("cal_nll"),
                    cal_nll_sd=s("cal_nll"),
                    cal_brier_mean=m("cal_brier"),
                    cal_ece_mean=m("cal_ece"),
                    cal_risk80_mean=m("cal_risk80"),
                    strict_parse_rate=m("strict_parse_rate"),
                    unparseable_rate=m("unparseable_rate"),
                    mean_tokens=m("mean_tokens"),
                    p50_ms_mean=m("p50_ms"),
                    p50_ms_sd=s("p50_ms"),
                )
            )
    with (BASE / "exp1_open_gen_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    return og_runs, summary_rows


def collect_exp2():
    f1_runs = []
    for p in sorted((RES / "qwen-f1/outputs").glob("*/full_run.json")):
        d = json.loads(p.read_text())
        b = json.loads((p.parent / "benchmark.json").read_text())
        mr = d["metrics"]["test"]["raw"]
        mc = d["metrics"]["test"]["calibrated"]
        aurc, r80 = aurc_and_risk80(mc["risk_coverage"])
        parts = p.parent.name.split("-")
        gnn, task, seed = parts[2], parts[3], int(parts[4].replace("seed", ""))
        f1_runs.append(
            dict(
                run=p.parent.name,
                task=task,
                gnn=gnn,
                seed=seed,
                raw_acc=mr["accuracy"],
                raw_auroc=mr["roc_auc"],
                raw_pr_auc=mr["pr_auc"],
                raw_bal_acc=mr["balanced_accuracy"],
                raw_macro_f1=mr["macro_f1"],
                cal_nll=mc["nll"],
                cal_brier=mc["brier"],
                cal_ece=mc["ece"],
                cal_risk80=r80,
                cal_aurc=aurc,
                p50_ms=b["p50_ms"],
                p95_ms=b["p95_ms"],
                materials_per_second=b["materials_per_second"],
                gpu_hours=d["training_profile"]["gpu_hours"],
            )
        )
    with (BASE / "exp2_qwen_f1_runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(f1_runs[0].keys()))
        w.writeheader()
        w.writerows(f1_runs)

    ref_sum = {}
    with (SRC / "phase3-main-model-summary.csv").open() as f:
        for r in csv.DictReader(f):
            ref_sum[(r["dataset"], r["model"])] = r
    risk80_ref = {}
    with (SRC / "p0-extracts/risk_plot_source.csv").open() as f:
        for r in csv.DictReader(f):
            if abs(float(r["requested"]) - 0.80) < 1e-9:
                risk80_ref[(r["dataset"], r["model"])] = float(r["risk"])

    grouped = {}
    for r in f1_runs:
        grouped.setdefault((r["task"], r["gnn"]), []).append(r)

    summary_rows = []
    gnn_map = {"cgtnet_r": "CGTNet", "atomnet": "AtomNet", "alignn": "ALIGNN"}
    for task in ("jarvis_mbj", "jarvis_spillage"):
        for ref_m in ("THIS-THAT C1", "Qwen classifier C1", "CGTNet", "AtomNet", "ALIGNN", "THIS-THAT + CGTNet", "THIS-THAT + AtomNet", "THIS-THAT + ALIGNN"):
            rr = ref_sum[(task, ref_m)]
            summary_rows.append(
                dict(
                    task=task,
                    model=ref_m,
                    n_seeds=int(rr["n_seeds"]),
                    acc_mean=float(rr["raw_accuracy_mean"]),
                    acc_sd=float(rr["raw_accuracy_sd"]),
                    auroc_mean=float(rr["raw_roc_auc_mean"]),
                    auroc_sd=float(rr["raw_roc_auc_sd"]),
                    cal_nll_mean=float(rr["cal_nll_mean"]),
                    cal_nll_sd=float(rr["cal_nll_sd"]),
                    cal_brier_mean=float(rr["cal_brier_mean"]),
                    cal_brier_sd=float(rr["cal_brier_sd"]),
                    cal_ece_mean=float(rr["cal_ece_mean"]),
                    cal_ece_sd=float(rr["cal_ece_sd"]),
                    cal_risk80_mean=risk80_ref[(task, ref_m)],
                    p50_ms_mean=float(rr["bench_p50_ms_mean"]),
                    p50_ms_sd=float(rr["bench_p50_ms_sd"]),
                )
            )
        for gnn in ("cgtnet_r", "atomnet", "alignn"):
            rs = grouped[(task, gnn)]
            def m(k): return statistics.mean(x[k] for x in rs)
            def s(k): return statistics.stdev(x[k] for x in rs)
            summary_rows.append(
                dict(
                    task=task,
                    model=f"Qwen classifier + {gnn_map[gnn]}",
                    n_seeds=len(rs),
                    acc_mean=m("raw_acc"),
                    acc_sd=s("raw_acc"),
                    auroc_mean=m("raw_auroc"),
                    auroc_sd=s("raw_auroc"),
                    cal_nll_mean=m("cal_nll"),
                    cal_nll_sd=s("cal_nll"),
                    cal_brier_mean=m("cal_brier"),
                    cal_brier_sd=s("cal_brier"),
                    cal_ece_mean=m("cal_ece"),
                    cal_ece_sd=s("cal_ece"),
                    cal_risk80_mean=m("cal_risk80"),
                    p50_ms_mean=m("p50_ms"),
                    p50_ms_sd=s("p50_ms"),
                )
            )
    with (BASE / "exp2_qwen_f1_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    return f1_runs, summary_rows


def paired_cluster_bootstrap(task: str, runs_a: list[Path], runs_b: list[Path], n_boot: int = 2000, seed: int = 20261109, is_open_gen_b: bool = False, temps_b: list[float] | None = None):
    groups_map, labels_map = load_groups(task)
    ids = sorted(labels_map.keys())
    y_base = [labels_map[i] for i in ids]
    grp_to_idx: dict[str, list[int]] = {}
    for idx, i in enumerate(ids):
        grp_to_idx.setdefault(groups_map[i], []).append(idx)
    cluster_indices = [grp_to_idx[g] for g in sorted(grp_to_idx.keys())]

    def load_stack(paths, open_gen=False, temps=None):
        accs, p1s, cal_p1s, nlls, briers = [], [], [], [], []
        for idx_p, p in enumerate(paths):
            t = temps[idx_p] if temps is not None else None
            pm = load_pred_map(p, temperature=t, is_open_gen=open_gen)
            accs.append([1.0 if pm[i]["pred"] == labels_map[i] else 0.0 for i in ids])
            p1s.append([pm[i]["p1"] for i in ids])
            cal_p1s.append([pm[i]["cal_p1"] for i in ids])
            nlls.append([pm[i]["nll"] for i in ids])
            briers.append([pm[i]["brier"] for i in ids])
        return accs, p1s, cal_p1s, nlls, briers

    acc_a, p1_a, cal_a, nll_a, bri_a = load_stack(runs_a)
    acc_b, p1_b, cal_b, nll_b, bri_b = load_stack(runs_b, open_gen=is_open_gen_b, temps=temps_b)
    n_seeds = len(runs_a)
    n_items = len(ids)

    # Precompute per-cluster sums for fast O(n_clusters) bootstrap of acc, nll, brier
    # and cluster-level (y, p1) slices for AUROC
    d_acc_i = [sum(acc_a[s][i] - acc_b[s][i] for s in range(n_seeds)) / n_seeds for i in range(n_items)]
    d_nll_i = [sum(nll_a[s][i] - nll_b[s][i] for s in range(n_seeds)) / n_seeds for i in range(n_items)]
    d_bri_i = [sum(bri_a[s][i] - bri_b[s][i] for s in range(n_seeds)) / n_seeds for i in range(n_items)]

    d_acc_pt = sum(d_acc_i) / n_items
    d_nll_pt = sum(d_nll_i) / n_items
    d_bri_pt = sum(d_bri_i) / n_items
    d_auc_pt = statistics.mean(roc_auc_exact(y_base, p1_a[s]) - roc_auc_exact(y_base, p1_b[s]) for s in range(n_seeds))
    d_r80_pt = statistics.mean(compute_risk80_from_preds(y_base, cal_a[s]) - compute_risk80_from_preds(y_base, cal_b[s]) for s in range(n_seeds))

    cl_len = [len(c) for c in cluster_indices]
    cl_acc = [sum(d_acc_i[i] for i in c) for c in cluster_indices]
    cl_nll = [sum(d_nll_i[i] for i in c) for c in cluster_indices]
    cl_bri = [sum(d_bri_i[i] for i in c) for c in cluster_indices]

    rng = random.Random(seed)
    n_c = len(cluster_indices)
    boot_acc, boot_auc, boot_nll, boot_bri = [], [], [], []
    for _ in range(n_boot):
        sampled = [rng.randrange(n_c) for _ in range(n_c)]
        tot_n = sum(cl_len[c] for c in sampled)
        boot_acc.append(sum(cl_acc[c] for c in sampled) / tot_n)
        boot_nll.append(sum(cl_nll[c] for c in sampled) / tot_n)
        boot_bri.append(sum(cl_bri[c] for c in sampled) / tot_n)
        idx = [i for c in sampled for i in cluster_indices[c]]
        yb = [y_base[i] for i in idx]
        boot_auc.append(statistics.mean(
            roc_auc_exact(yb, [p1_a[s][i] for i in idx]) - roc_auc_exact(yb, [p1_b[s][i] for i in idx])
            for s in range(n_seeds)
        ))

    def ci(arr):
        s_arr = sorted(arr)
        lo = s_arr[int(0.025 * len(s_arr))]
        hi = s_arr[min(len(s_arr) - 1, int(0.975 * len(s_arr)))]
        return float(lo), float(hi)

    return {
        "n_groups": n_c,
        "delta_acc": d_acc_pt,
        "delta_acc_lo": ci(boot_acc)[0],
        "delta_acc_hi": ci(boot_acc)[1],
        "delta_auc": d_auc_pt,
        "delta_auc_lo": ci(boot_auc)[0],
        "delta_auc_hi": ci(boot_auc)[1],
        "delta_nll": d_nll_pt,
        "delta_nll_lo": ci(boot_nll)[0],
        "delta_nll_hi": ci(boot_nll)[1],
        "delta_brier": d_bri_pt,
        "delta_brier_lo": ci(boot_bri)[0],
        "delta_brier_hi": ci(boot_bri)[1],
        "delta_risk80": d_r80_pt,
    }


def main():
    og_runs, og_sum = collect_exp1()
    f1_runs, f1_sum = collect_exp2()

    run_names_map = {}
    with (SRC / "phase3-main-model-summary.csv").open() as f:
        for r in csv.DictReader(f):
            run_names_map[(r["dataset"], r["model"])] = [REF / f"{x.strip()}.jsonl" for x in r["run_names"].split(";")]

    boot_rows = []
    gnn_map = {"cgtnet_r": "CGTNet", "atomnet": "AtomNet", "alignn": "ALIGNN"}
    for task in ("jarvis_mbj", "jarvis_spillage"):
        for gnn, ref_gnn in gnn_map.items():
            qwen_f1_paths = [RES / f"qwen-f1/outputs/f1-qwen_clf-{gnn}-{task}-seed{s}/evaluation/test_predictions.jsonl" for s in (17, 42, 2026)]
            tt_f1_paths = run_names_map[(task, f"THIS-THAT + {ref_gnn}")]
            qwen_txt_paths = run_names_map[(task, "Qwen classifier C1")]
            gnn_paths = run_names_map[(task, ref_gnn)]

            for label, pa, pb in (
                (f"THIS-THAT + {ref_gnn} - Qwen clf + {ref_gnn}", tt_f1_paths, qwen_f1_paths),
                (f"Qwen clf + {ref_gnn} - Qwen clf C1", qwen_f1_paths, qwen_txt_paths),
                (f"Qwen clf + {ref_gnn} - {ref_gnn}", qwen_f1_paths, gnn_paths),
            ):
                res = paired_cluster_bootstrap(task, pa, pb)
                boot_rows.append(dict(task=task, contrast=label, **res))

        tt_paths = run_names_map[(task, "THIS-THAT C1")]
        lora_paths = [RES / f"open-gen/outputs/{task}-lora_unconstrained-seed{s}/test_predictions.jsonl" for s in (17, 42, 2026)]
        lora_temps = [json.loads((p.parent / "full_run.json").read_text())["metrics"]["temperature"] for p in lora_paths]
        res_lora = paired_cluster_bootstrap(task, tt_paths, lora_paths, is_open_gen_b=True, temps_b=lora_temps)
        boot_rows.append(dict(task=task, contrast="THIS-THAT C1 - lora_unconstrained", **res_lora))

        for mode in ("free_cot", "free_thinking"):
            p17 = RES / f"open-gen/outputs/{task}-{mode}-seed17/test_predictions.jsonl"
            t17 = json.loads((p17.parent / "full_run.json").read_text())["metrics"]["temperature"]
            res_m = paired_cluster_bootstrap(task, [tt_paths[0]], [p17], is_open_gen_b=True, temps_b=[t17])
            boot_rows.append(dict(task=task, contrast=f"THIS-THAT C1(s17) - {mode}(s17)", **res_m))

    with (BASE / "exp2_paired_bootstrap_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        w.writeheader()
        w.writerows(boot_rows)

    print("Wrote all 5 CSVs cleanly.")
    print("\n--- EXP 1 SUMMARY ---")
    for r in og_sum:
        print(f"{r['task']:15s} | {r['mode']:22s} | n={r['n_seeds']} | Acc={r['acc_mean']:.4f} | AUROC={r['auroc_mean']:.4f} | NLL={r['cal_nll_mean']:.4f} | Brier={r['cal_brier_mean']:.4f} | ECE={r['cal_ece_mean']:.4f} | R80={r['cal_risk80_mean']:.4f} | strict={r['strict_parse_rate']:.3f} | unparse={r['unparseable_rate']:.3f} | tok={r['mean_tokens']:.1f} | p50={r['p50_ms_mean']:.1f}ms")
    print("\n--- PAIRED BOOTSTRAP HIGHLIGHTS ---")
    for r in boot_rows:
        print(f"{r['task']:15s} | {r['contrast']:40s} | dAUC={r['delta_auc']:+.4f} [{r['delta_auc_lo']:+.4f}, {r['delta_auc_hi']:+.4f}] | dAcc={r['delta_acc']:+.4f} [{r['delta_acc_lo']:+.4f}, {r['delta_acc_hi']:+.4f}] | dNLL={r['delta_nll']:+.4f} [{r['delta_nll_lo']:+.4f}, {r['delta_nll_hi']:+.4f}] | dR80={r['delta_risk80']:+.4f}")


if __name__ == "__main__":
    main()

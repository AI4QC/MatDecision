import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paired_bootstrap", ROOT / "scripts/analysis/paired_bootstrap.py")
pb = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pb  # dataclasses look the module up while executing it
spec.loader.exec_module(pb)


def preds(labels, p1, ids=None):
    p1 = np.asarray(p1, dtype=float)
    ids = ids or [f"m{i}" for i in range(len(labels))]
    return pb.Predictions(ids, np.asarray(labels), np.c_[1 - p1, p1])


def test_weighted_auc_matches_sklearn_with_ties_and_repeats():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200), 1)  # many ties
    u, inv = np.unique(s, return_inverse=True)
    assert pb.weighted_auc(inv, len(u), y, np.ones(200)) == pytest.approx(roc_auc_score(y, s))
    w = rng.integers(0, 4, 200).astype(float)
    rep = np.repeat(np.arange(200), w.astype(int))
    assert pb.weighted_auc(inv, len(u), y, w) == pytest.approx(roc_auc_score(y[rep], s[rep]))


def test_identical_predictions_give_zero_interval():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    a = pb.Sample(preds(y, rng.random(300)))
    rows = pb.compare([("17", a, a), ("42", a, a)], 200, np.random.default_rng(0))
    for r in rows:
        assert r["delta_accuracy"] == 0 and r["delta_accuracy_lo"] <= 0 <= r["delta_accuracy_hi"]
    assert rows[0]["mcnemar_p"] == 1.0 and rows[0]["mean_tv"] == 0


def test_known_accuracy_gap_is_covered():
    n = 1000
    y = np.ones(n, dtype=int)
    b_p = np.where(np.arange(n) < 800, 0.9, 0.1)  # B correct on 80%
    a = pb.Sample(preds(y, np.full(n, 0.9)))
    b = pb.Sample(preds(y, b_p))
    r = pb.compare([("17", a, b)], 500, np.random.default_rng(0))[0]
    assert r["delta_accuracy"] == pytest.approx(0.2)
    assert r["delta_accuracy_lo"] < 0.2 < r["delta_accuracy_hi"]
    assert r["delta_accuracy_lo"] > 0.15
    assert (r["a_only_correct"], r["b_only_correct"]) == (200, 0)
    assert r["mcnemar_p"] < 1e-10


def test_group_resampling_widens_interval_for_correlated_groups():
    # Each group of 10 materials is either all right or all wrong for A, so the
    # effective sample size is the number of groups, not the number of materials.
    n, size = 1000, 10
    groups = np.arange(n) // size
    y = np.ones(n, dtype=int)
    a_right = np.random.default_rng(4).random(n // size)[groups] < 0.6
    a = pb.Sample(preds(y, np.where(a_right, 0.9, 0.1)))
    b = pb.Sample(preds(y, np.full(n, 0.6)))
    width = {}
    for name, g in (("sample", None), ("group", groups)):
        r = pb.compare([("17", a, b)], 400, np.random.default_rng(0), g)[0]
        width[name] = r["delta_accuracy_hi"] - r["delta_accuracy_lo"]
        assert r["n_groups"] == (n if g is None else n // size)
    assert width["group"] > 2 * width["sample"]


def test_parse_records_maps_string_labels_and_logits():
    p = pb.parse_records([
        dict(id="a", classes=["no", "yes"], label="yes", logits=[0.0, 2.0]),
        dict(id="b", classes=["no", "yes"], label=0, probabilities=[0.7, 0.3]),
    ])
    assert p.labels.tolist() == [1, 0]
    assert p.probs[0, 1] > 0.8


def write_csv(path, rows):
    with open(path, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_preds(path, labels, p1, order):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as h:
        for i in order:
            h.write(json.dumps(dict(id=f"m{i}", classes=["no", "yes"], label=int(labels[i]),
                                    probabilities=[1 - p1[i], p1[i]])) + "\n")
    return path


@pytest.fixture
def report(tmp_path):
    rng = np.random.default_rng(3)
    n = 120
    y = rng.integers(0, 2, n)
    runs, mech = [], []
    pr = {}
    data = tmp_path / "raw" / "data"
    data.mkdir(parents=True)
    with open(data / "rows.jsonl", "w") as h:  # 40 groups of 3 materials
        for i in range(n):
            h.write(json.dumps(dict(id=f"m{i}", group=f"g{i // 3}", label=int(y[i]))) + "\n")
    for seed in ("17", "42"):
        for model, noise in (("d0", 0.45), ("f1", 0.3), ("gnn", 0.4)):
            name = f"{model}-jarvis_x-s{seed}"
            p1 = np.clip(y + rng.normal(0, noise, n), 0.01, 0.99)
            pr[name] = p1
            order = rng.permutation(n)  # rows stored in different orders
            write_preds(tmp_path / "raw" / name / "evaluation/test_predictions.jsonl", y, p1, order)
            acc = float(((p1 > 0.5) == y).mean())
            runs.append(dict(run=name, raw_accuracy=acc, shared_run_path=f"/SHARED/{name}",
                             shared_data_dir="/SHARED/data"))
        for iv in ("mismatched_graph", "zero_graph_embedding"):
            name = f"f1-jarvis_x-c1-r3-seed{seed}-{iv}"
            p1 = np.clip(y + rng.normal(0, 0.5, n), 0.01, 0.99)
            path = write_preds(tmp_path / "raw" / "mech" / name / "predictions.jsonl", y, p1, range(n))
            mech.append(dict(name=name, protocol="strict_original_baseline", accuracy=float(((p1 > 0.5) == y).mean()),
                             reference_accuracy=next(r for r in runs if r["run"] == f"f1-jarvis_x-s{seed}")["raw_accuracy"],
                             predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             shared_predictions_path=f"/SHARED/mech/{name}/predictions.jsonl"))
    rep = tmp_path / "report"
    rep.mkdir()
    write_csv(rep / "model_runs.csv", runs)
    write_csv(rep / "mechanism_results.csv", mech)
    summary = [dict(dataset="jarvis_x", model=m, seeds="17;42", run_names=f"{k}-jarvis_x-s17;{k}-jarvis_x-s42")
               for m, k in (("THIS-THAT C1", "d0"), ("THIS-THAT + CGTNet", "f1"), ("CGTNet", "gnn"))]
    write_csv(rep / "main_model_summary.csv", summary)
    write_csv(rep / "synthetic_summary.csv", [dict(dataset="none", model="none", seeds="17", run_names="none")])
    write_csv(rep / "information_paired_seeds.csv",
              [dict(dataset="jarvis_x", family="d0", contrast="F - D", seed=s, run_high=f"f1-jarvis_x-s{s}",
                    run_low=f"d0-jarvis_x-s{s}") for s in ("17", "42")])
    return rep, tmp_path, pr, y


def test_end_to_end_gate_and_contrasts(report):
    rep, tmp, pr, y = report
    out = tmp / "out.csv"
    rows = pb.run(rep, out, [("/SHARED", str(tmp / "raw"))], n_boot=100)
    fams = {(r["family"], r["seed"]) for r in rows}
    assert ("fusion_vs_text", "pooled") in fams and ("mechanism_mismatched_vs_zero", "42") in fams
    r = next(r for r in rows if r["family"] == "fusion_vs_text" and r["seed"] == "17")
    assert (r["n"], r["n_groups"]) == (120, 40)
    expected = ((pr["f1-jarvis_x-s17"] > 0.5) == y).mean() - ((pr["d0-jarvis_x-s17"] > 0.5) == y).mean()
    assert r["delta_accuracy"] == pytest.approx(expected)
    mech = [r for r in rows if r["family"] == "mechanism_vs_reference" and r["seed"] != "pooled"]
    assert mech and all(r["reference_matches_saved_run"] for r in mech)
    gate = json.loads((tmp / "out_gate.json").read_text())
    assert all(f["accuracy_ok"] for f in gate["files"])
    with pytest.raises(FileExistsError):
        pb.run(rep, out, [("/SHARED", str(tmp / "raw"))], n_boot=10)


def test_gate_rejects_accuracy_mismatch(report):
    rep, tmp, _, _ = report
    rows = list(csv.DictReader(open(rep / "model_runs.csv")))
    rows[0]["raw_accuracy"] = "0.123"
    write_csv(rep / "model_runs.csv", rows)
    with pytest.raises(ValueError, match="recomputed accuracy"):
        pb.run(rep, tmp / "bad.csv", [("/SHARED", str(tmp / "raw"))], n_boot=10)

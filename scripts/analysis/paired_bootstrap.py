"""Paired, per-sample comparisons for the phase-3 report.

Reads the saved test predictions behind ``reports/phase3_20261109`` and, for
each contrast (fusion vs text, fusion vs graph, mechanism intervention vs its
reference, mismatched vs zeroed graph, C0/C1/C2), reports per seed:

* accuracy, AUROC and mean true-class probability differences (A - B) with
  bootstrap 95% intervals that resample the split's structure/composition
  groups (``--resample group``, default; read from ``rows.jsonl`` in each
  run's data directory), because materials in one group are not independent;
* exact McNemar p-value on the discordant pairs;
* mean total variation between the two probability vectors.

A ``pooled`` row averages the per-seed differences; its interval resamples the
same test groups jointly for all seeds (the seeds share one test split), so
it reflects test-sample uncertainty given these three trained seeds.
``seed_sd`` is reported separately and is not folded into that interval.

Every run's recomputed accuracy must equal the value recorded in the report
CSVs; otherwise the script stops. Only numpy is required (scipy optional).

The ``shared_*`` path columns in the report CSVs are relative to the root of
the raw-data copy (run outputs, input data and mechanism results). Point the
script at that root with ``--path-prefix =ROOT/``::

    python scripts/analysis/paired_bootstrap.py \
        --report-dir reports/phase3_20261109 \
        --path-prefix =/path/to/raw-data/ \
        --output reports/phase3_20261109/paired_intervals.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ACC_TOL = 1e-6


# ---------------------------------------------------------------- loading
@dataclass
class Predictions:
    ids: list
    labels: np.ndarray  # int class index
    probs: np.ndarray  # (n, k) raw probabilities

    def aligned(self, order):
        index = {key: i for i, key in enumerate(self.ids)}
        if set(index) != set(order) or len(index) != len(self.ids):
            raise ValueError("Prediction files cover different or duplicated ids")
        rows = [index[key] for key in order]
        return Predictions(list(order), self.labels[rows], self.probs[rows])


def _softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def parse_records(records) -> Predictions:
    ids, labels, probs = [], [], []
    for r in records:
        if "label" not in r:
            raise ValueError(f"Record {r.get('id')} has no label")
        classes = r.get("classes")
        label = r["label"]
        if isinstance(label, str):
            if not classes or label not in classes:
                raise ValueError(f"Cannot map label {label!r} to a class index")
            label = classes.index(label)
        if "probabilities" in r:
            p = r["probabilities"]
        elif "raw_probabilities" in r:
            p = r["raw_probabilities"]
        elif "logits" in r:
            p = _softmax([r["logits"]])[0]
        else:
            raise ValueError(f"Record {r.get('id')} has no probabilities or logits")
        ids.append(r["id"])
        labels.append(int(label))
        probs.append(p)
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid probability matrix")
    return Predictions(ids, np.asarray(labels, dtype=int), p)


def read_jsonl(path: Path) -> Predictions:
    with open(path) as handle:
        return parse_records(json.loads(line) for line in handle if line.strip())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- statistics
def weighted_auc(inverse, n_unique, y, w):
    """AUROC with ties counted as 1/2, using integer bootstrap weights."""
    pos = np.bincount(inverse, w * y, n_unique)
    neg = np.bincount(inverse, w * (1 - y), n_unique)
    below = np.cumsum(neg) - neg
    denom = pos.sum() * neg.sum()
    return float((pos * (below + 0.5 * neg)).sum() / denom) if denom else math.nan


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest

        return float(binomtest(min(b, c), n, 0.5).pvalue)
    except ImportError:  # two-sided exact binomial
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
        return float(min(1.0, 2 * tail))


class Sample:
    """Per-sample quantities for one run on a fixed id order."""

    def __init__(self, pred: Predictions):
        self.pred = pred
        y, p = pred.labels, pred.probs
        self.correct = (p.argmax(1) == y).astype(np.float64)
        self.p_true = p[np.arange(len(y)), y]
        self.binary = p.shape[1] == 2
        if self.binary:
            self.u, self.inv = np.unique(p[:, 1], return_inverse=True)

    def auc(self, w):
        if not self.binary:
            return math.nan
        return weighted_auc(self.inv, len(self.u), self.pred.labels, w)


def stats(a: Sample, b: Sample, w):
    n = w.sum()
    return np.array(
        [
            (w * (a.correct - b.correct)).sum() / n,
            a.auc(w) - b.auc(w),
            (w * (a.p_true - b.p_true)).sum() / n,
        ]
    )


METRICS = ("accuracy", "auc", "p_true")


def bootstrap_weights(groups, n_boot, rng):
    """Resample whole groups with replacement; each sample inherits its group's count."""
    n_groups = int(groups.max()) + 1
    return [np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[groups].astype(np.float64)
            for _ in range(n_boot)]


def summarize(point, draws):
    with warnings.catch_warnings():  # AUROC is undefined when a resample has one class
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return {f"delta_{m}": point[i] for i, m in enumerate(METRICS)} | {
        f"delta_{m}_lo": lo[i] for i, m in enumerate(METRICS)
    } | {f"delta_{m}_hi": hi[i] for i, m in enumerate(METRICS)}


def compare(pairs, n_boot, rng, groups=None):
    """pairs: list of (seed, Sample A, Sample B) on one shared id order.

    groups: integer group code per sample (0..G-1); None resamples single samples.
    """
    n = len(pairs[0][1].correct)
    groups = np.arange(n) if groups is None else np.asarray(groups)
    ones = np.ones(n)
    weights = bootstrap_weights(groups, n_boot, rng)
    rows, seed_points, seed_draws = [], [], []
    for seed, a, b in pairs:
        point = stats(a, b, ones)
        draws = np.array([stats(a, b, w) for w in weights])
        disc_a = int(((a.correct == 1) & (b.correct == 0)).sum())
        disc_b = int(((a.correct == 0) & (b.correct == 1)).sum())
        tv = float(0.5 * np.abs(a.pred.probs - b.pred.probs).sum(1).mean())
        rows.append(
            dict(
                seed=seed,
                n=n,
                n_groups=int(groups.max()) + 1,
                acc_a=a.correct.mean(),
                acc_b=b.correct.mean(),
                a_only_correct=disc_a,
                b_only_correct=disc_b,
                mcnemar_p=mcnemar_exact(disc_a, disc_b),
                mean_tv=tv,
                **summarize(point, draws),
            )
        )
        seed_points.append(point)
        seed_draws.append(draws)
    if len(pairs) > 1:
        point = np.mean(seed_points, axis=0)
        draws = np.mean(seed_draws, axis=0)  # same resample indices across seeds
        rows.append(
            dict(
                seed="pooled",
                n=n,
                n_groups=int(groups.max()) + 1,
                acc_a=np.mean([r["acc_a"] for r in rows]),
                acc_b=np.mean([r["acc_b"] for r in rows]),
                mean_tv=np.mean([r["mean_tv"] for r in rows]),
                seed_sd_accuracy=float(np.std([p[0] for p in seed_points], ddof=1)),
                seeds_negative=sum(p[0] < 0 for p in seed_points),
                **summarize(point, draws),
            )
        )
    return rows


# ---------------------------------------------------------------- contrasts
def read_csv(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def remap(path: str, prefixes):
    for old, new in prefixes:
        if path.startswith(old):
            return new + path[len(old):]
    return path


def build_contrasts(report: Path):
    """Return contrasts as dicts with dataset, family, label, list of (seed, run_a, run_b)."""
    groups = {}
    for name in ("main_model_summary.csv", "synthetic_summary.csv"):
        for r in read_csv(report / name):
            seeds = r["seeds"].split(";")
            runs = r["run_names"].split(";")
            groups[(r["dataset"], r["model"])] = dict(zip(seeds, runs, strict=True))
    contrasts = []

    def add(dataset, family, a, b):
        ga, gb = groups.get((dataset, a)), groups.get((dataset, b))
        if ga and gb:
            seeds = [s for s in ga if s in gb]
            contrasts.append(
                dict(dataset=dataset, family=family, label=f"{a} - {b}",
                     pairs=[(s, ("run", ga[s]), ("run", gb[s])) for s in seeds])
            )

    datasets = sorted({d for d, _ in groups})
    for d in datasets:
        for graph in ("CGTNet", "AtomNet", "ALIGNN"):
            add(d, "fusion_vs_text", f"THIS-THAT + {graph}", "THIS-THAT C1")
            add(d, "fusion_vs_graph", f"THIS-THAT + {graph}", graph)
        add(d, "fusion_vs_graph", "THIS-THAT C0 + CGTNet", "CGTNet")
        add(d, "text_vs_graph", "THIS-THAT C2", "CGTNet")
        add(d, "c2_vs_c0", "THIS-THAT C2", "THIS-THAT C0 matched")

    # C0/C1/C2 information contrasts, exactly as paired in the report.
    info = {}
    for r in read_csv(report / "information_paired_seeds.csv"):
        key = (r["dataset"], r["family"], r["contrast"])
        info.setdefault(key, []).append((r["seed"], ("run", r["run_high"]), ("run", r["run_low"])))
    for (d, fam, con), pairs in sorted(info.items()):
        contrasts.append(dict(dataset=d, family=f"information_{fam}", label=con, pairs=pairs))

    # Mechanism interventions on the F1 run of the same dataset and seed.
    mech = {}
    for r in read_csv(report / "mechanism_results.csv"):
        # e.g. f1-jarvis_mbj-c1-r3-seed17-mismatched_graph
        stem, rest = r["name"].split("-seed", 1)
        seed, intervention = rest.split("-", 1)
        dataset = stem.split("-")[1]
        mech.setdefault(dataset, {}).setdefault(seed, {})[intervention] = r["name"]
    fusion_label = {d: ("THIS-THAT + CGTNet" if d.startswith("jarvis") else "THIS-THAT C0 + CGTNet") for d in mech}
    for d, by_seed in sorted(mech.items()):
        ref = groups.get((d, fusion_label[d]), {})
        for intervention in ("mismatched_graph", "zero_graph_embedding"):
            pairs = [(s, ("mech", v[intervention]), ("run", ref[s])) for s, v in sorted(by_seed.items())
                     if intervention in v and s in ref]
            if pairs:
                contrasts.append(dict(dataset=d, family="mechanism_vs_reference",
                                      label=f"{intervention} - reference", pairs=pairs))
        pairs = [(s, ("mech", v["mismatched_graph"]), ("mech", v["zero_graph_embedding"]))
                 for s, v in sorted(by_seed.items()) if {"mismatched_graph", "zero_graph_embedding"} <= set(v)]
        if pairs:
            contrasts.append(dict(dataset=d, family="mechanism_mismatched_vs_zero",
                                  label="mismatched_graph - zero_graph_embedding", pairs=pairs))
    return contrasts


class Store:
    """Loads each prediction file once and checks it against the report CSVs."""

    def __init__(self, report: Path, prefixes, verify_hash=True):
        self.runs = {r["run"]: r for r in read_csv(report / "model_runs.csv")}
        self.mech = {r["name"]: r for r in read_csv(report / "mechanism_results.csv")}
        self.prefixes = prefixes
        self.verify_hash = verify_hash
        self.cache = {}
        self.group_cache = {}
        self.gate = []

    def rows_path(self, name):
        return Path(remap(self.runs[name]["shared_data_dir"], self.prefixes)) / "rows.jsonl"

    def groups(self, name):
        """id -> structure/composition group, from the run's data directory."""
        path = self.rows_path(name)
        if path not in self.group_cache:
            with open(path) as handle:
                rows = (json.loads(line) for line in handle if line.strip())
                self.group_cache[path] = {r["id"]: r["group"] for r in rows}
        return self.group_cache[path]

    def path(self, key):
        kind, name = key
        if kind == "run":
            row = self.runs[name]
            return Path(remap(row["shared_run_path"], self.prefixes)) / "evaluation" / "test_predictions.jsonl"
        return Path(remap(self.mech[name]["shared_predictions_path"], self.prefixes))

    def load(self, key):
        if key in self.cache:
            return self.cache[key]
        kind, name = key
        path = self.path(key)
        pred = read_jsonl(path)
        acc = float((pred.probs.argmax(1) == pred.labels).mean())
        if kind == "run":
            expected = float(self.runs[name]["raw_accuracy"])
            digest_ok = None
        else:
            row = self.mech[name]
            expected = float(row["accuracy"])
            digest_ok = (sha256(path) == row["predictions_sha256"]) if self.verify_hash and row.get("predictions_sha256") else None
            if digest_ok is False:
                raise ValueError(f"SHA-256 mismatch for {path}")
        ok = abs(acc - expected) <= ACC_TOL
        self.gate.append(dict(kind=kind, name=name, path=str(path), n=len(pred.ids),
                              recomputed_accuracy=acc, reported_accuracy=expected,
                              accuracy_ok=ok, sha256_ok=digest_ok))
        if not ok:
            raise ValueError(f"{name}: recomputed accuracy {acc:.6f} != reported {expected:.6f}")
        self.cache[key] = pred
        return pred


def run(report: Path, output: Path, prefixes, n_boot=2000, seed=0, verify_hash=True, only=None, resample="group"):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    store = Store(report, prefixes, verify_hash)
    rng = np.random.default_rng(seed)
    rows, data_run = [], {}
    for contrast in build_contrasts(report):
        if only and contrast["dataset"] not in only:
            continue
        loaded = [(s, store.load(a), store.load(b)) for s, a, b in contrast["pairs"]]
        order = loaded[0][1].ids
        pairs = []
        for s, a, b in loaded:
            a, b = a.aligned(order), b.aligned(order)
            if not np.array_equal(a.labels, b.labels):
                raise ValueError(f"Label mismatch in {contrast['label']} seed {s}")
            pairs.append((s, Sample(a), Sample(b)))
        codes = None
        if resample == "group":
            # Plain runs carry the data directory; mechanism rows do not, so a contrast
            # between two interventions reuses the reference run of the same dataset.
            plain = [k[1] for _, a_key, b_key in contrast["pairs"] for k in (a_key, b_key) if k[0] == "run"]
            if plain:
                data_run[contrast["dataset"]] = plain[0]
            name = data_run[contrast["dataset"]]
            by_id = store.groups(name)
            missing = [key for key in order if key not in by_id]
            if missing:
                raise ValueError(f"{len(missing)} test ids have no group in {store.rows_path(name)}")
            _, codes = np.unique([by_id[key] for key in order], return_inverse=True)
        extra = {}
        if contrast["family"] == "mechanism_vs_reference":
            # The intervention was scored against its own no-intervention rerun; flag
            # seeds where that rerun's accuracy differs from the saved F1 predictions.
            for s, a_key, b_key in contrast["pairs"]:
                m = store.mech[a_key[1]]
                ref_ok = abs(float(m["reference_accuracy"]) - float(store.runs[b_key[1]]["raw_accuracy"])) <= ACC_TOL
                extra[s] = dict(mechanism_protocol=m["protocol"], reference_matches_saved_run=ref_ok)
        for r in compare(pairs, n_boot, rng, codes):
            rows.append(dict(dataset=contrast["dataset"], family=contrast["family"],
                             contrast=contrast["label"], **r, **extra.get(r["seed"], {})))
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    gate_path = output.with_name(output.stem + "_gate.json")
    gate_path.write_text(json.dumps(dict(n_boot=n_boot, seed=seed, resample=resample, accuracy_tolerance=ACC_TOL,
                                         files=store.gate), indent=2))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report-dir", default="reports/phase3_20261109", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--path-prefix", action="append", default=[],
                        help="OLD=NEW remap for shared paths, e.g. when files were copied locally")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resample", choices=("group", "sample"), default="group",
                        help="bootstrap unit: split groups (default) or single materials")
    parser.add_argument("--dataset", action="append", help="limit to these datasets")
    parser.add_argument("--no-hash", action="store_true", help="skip SHA-256 checks of mechanism files")
    parser.add_argument("--list-files", action="store_true", help="print required files and whether they exist")
    args = parser.parse_args()
    prefixes = [tuple(p.split("=", 1)) for p in args.path_prefix]
    if args.list_files:
        store = Store(args.report_dir, prefixes)
        keys = {k for c in build_contrasts(args.report_dir) for _, a, b in c["pairs"] for k in (a, b)}
        paths = {store.path(k) for k in keys} | {store.rows_path(k[1]) for k in keys if k[0] == "run"}
        missing = 0
        for p in sorted(paths):
            missing += not p.exists()
            print(("ok      " if p.exists() else "MISSING ") + str(p))
        print(f"{len(paths)} files, {missing} missing")
        return
    rows = run(args.report_dir, args.output, prefixes, args.n_boot, args.seed, not args.no_hash, args.dataset,
               args.resample)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()

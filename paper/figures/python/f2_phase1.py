"""F2: phase-1 results on Matbench mp_is_metal (official 5 outer folds x 3 model seeds).

Every value is read from the committed result anchor; nothing is typed in by hand.
Run from the repository root:
    python3 paper/figures/python/f2_phase1.py
"""

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
import figure_style as fs  # noqa: E402

SOURCE = ROOT / "docs/research/evidence/2026-10-26/phase1_result_anchor.json"
OUT = ROOT / "paper/figures/F2"
C, FS = fs.COLORS, fs.FONT_SIZES
WIDTH_MM, HEIGHT_MM = fs.FULL_MM, 50.0

MODELS = ["gnn", "pure", "f1", "f2"]  # cheapest first
LABELS = {"gnn": "CGTNet-R", "pure": "Decision LM", "f1": "F1 concat", "f2": "F2 tokens"}
COLOR = {"gnn": C["gnn"], "pure": C["decision"], "f1": C["fusion"], "f2": "#7FCFCF"}
SEED_MARKERS = ["o", "s", "^"]  # one marker per model seed, shared by all panels
DELTAS = [("pure_minus_gnn", "LM − GNN"), ("f1_minus_pure", "F1 − LM"), ("f2_minus_pure", "F2 − LM")]
# Full-path training totals in the anchor (fusion totals include both parent models).
TRAIN_COST = {"gnn": "gnn", "pure": "pure", "f1": "f1_complete_parent_plus_fusion_path",
              "f2": "f2_complete_parent_plus_fusion_path"}


def axes_mm(fig, x, y, w, h):
    return fig.add_axes([x / WIDTH_MM, y / HEIGHT_MM, w / WIDTH_MM, h / HEIGHT_MM])


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=FS["small"], width=0.5, length=2)


def panel_label(ax, letter):
    ax.text(-0.30, 1.04, letter, transform=ax.transAxes, fontsize=FS["label"],
            fontweight="bold", va="bottom", ha="left")


def seed_points(ax, data, metric, scale, ylabel, seeds):
    for i, m in enumerate(MODELS):
        values = [scale * v for v in data["models"][m]["oof_metrics"]["raw"][metric]["values"]]
        mean = scale * data["models"][m]["oof_metrics"]["raw"][metric]["mean"]
        ax.plot([i - 0.28, i + 0.28], [mean, mean], color=COLOR[m], lw=1.2, zorder=2)
        for k, v in enumerate(values):
            ax.scatter(i + (k - 1) * 0.13, v, marker=SEED_MARKERS[k], s=7, color=COLOR[m],
                       edgecolor="white", linewidth=0.3, zorder=3)
    ax.set_xticks(range(len(MODELS)), [LABELS[m] for m in MODELS], rotation=40, ha="right",
                  rotation_mode="anchor")
    ax.set_xlim(-0.6, len(MODELS) - 0.4)
    ax.set_ylabel(ylabel, fontsize=FS["body"])
    style(ax)


def main():
    fs.apply()
    data = json.loads(SOURCE.read_text())
    seeds = data["model_seeds"]
    fig = plt.figure(figsize=(WIDTH_MM * fs.MM, HEIGHT_MM * fs.MM))

    a = axes_mm(fig, 11, 15, 25, 30)
    seed_points(a, data, "accuracy", 100, "OOF accuracy (%)", seeds)
    panel_label(a, "a")

    b = axes_mm(fig, 49, 15, 25, 30)
    seed_points(b, data, "roc_auc", 1, "OOF ROC-AUC", seeds)
    panel_label(b, "b")

    c = axes_mm(fig, 86, 15, 21, 30)
    for i, (key, label) in enumerate(DELTAS):
        entry = data["paired_accuracy_delta_pp"][key]
        color = C["decision"] if key.startswith("pure") else C["fusion"]
        c.bar(i, entry["mean"], width=0.6, color=color, alpha=0.25, edgecolor="none")
        for k, v in enumerate(entry["values"]):
            c.scatter(i + (k - 1) * 0.15, v, marker=SEED_MARKERS[k], s=7, color=color,
                      edgecolor="white", linewidth=0.3, zorder=3)
    c.axhline(0, color=C["ink"], lw=0.5)
    c.set_xticks(range(len(DELTAS)), [label for _, label in DELTAS], rotation=40, ha="right",
                 rotation_mode="anchor")
    c.set_xlim(-0.6, len(DELTAS) - 0.4)
    c.set_ylabel("Paired Δ accuracy (pp)", fontsize=FS["body"])
    style(c)
    panel_label(c, "c")

    rows = list(reversed(MODELS))  # top row = most expensive
    d = axes_mm(fig, 126, 15, 22, 30)
    for r, m in enumerate(rows):
        for k, v in enumerate(data["models"][m]["p50_ms_by_seed"]):
            d.scatter(v, r + (k - 1) * 0.16, marker=SEED_MARKERS[k], s=7, color=COLOR[m],
                      edgecolor="white", linewidth=0.3, zorder=3)
    d.set_xscale("log")
    d.set_xlim(5, 300)
    d.set_ylim(-0.6, len(rows) - 0.4)
    d.set_yticks(range(len(rows)), [LABELS[m] for m in rows])
    d.set_xlabel("p50 latency (ms)", fontsize=FS["body"])
    style(d)
    panel_label(d, "d")

    e = axes_mm(fig, 152, 15, 22, 30)
    cost = data["training_cost_gpu_hours"]
    for r, m in enumerate(rows):
        own = cost[m]
        parents = (cost["pure"] + cost["gnn"]) if m in ("f1", "f2") else 0.0
        assert abs(parents + own - cost[TRAIN_COST[m]]) < 1e-6  # anchor's full-path total
        if parents:
            e.barh(r, parents, height=0.55, color=C["baseline"], edgecolor="none")
        e.barh(r, own, left=parents, height=0.55, color=COLOR[m], edgecolor="none")
        e.text(parents + own + 8, r, f"{parents + own:.0f}", va="center", fontsize=FS["small"])
    e.set_xlim(0, 430)
    e.set_ylim(-0.6, len(rows) - 0.4)
    e.set_yticks(range(len(rows)), [])
    e.set_xlabel("Training GPU·h", fontsize=FS["body"])
    style(e)
    panel_label(e, "e")
    e.text(0.12, 1.04, "grey = parent models", transform=e.transAxes, fontsize=FS["small"],
           color=C["muted"], va="bottom")

    # Seed key shared by a–d.
    for k, seed in enumerate(seeds):
        x = 12 + 15 * k
        ax_key = fig.add_axes([0, 0, 1, 1], facecolor="none")
        ax_key.set_xlim(0, WIDTH_MM)
        ax_key.set_ylim(0, HEIGHT_MM)
        ax_key.axis("off")
        ax_key.scatter(x, 2.2, marker=SEED_MARKERS[k], s=7, color=C["muted"])
        ax_key.text(x + 1.5, 2.2, f"seed {seed}", fontsize=FS["small"], va="center", color=C["muted"])

    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"F2_phase1.{suffix}", dpi=600 if suffix == "png" else None)
    print(OUT / "F2_phase1.pdf")


if __name__ == "__main__":
    main()

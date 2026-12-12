<p align="center">
  <img src="assets/logo/matdecision-logo.png" alt="MatDecision logo" width="560">
</p>

# MatDecision

**Semantic decision models fused with crystal graphs for materials property prediction.**

[![arXiv](https://img.shields.io/badge/arXiv-2612.11173-b31b1b.svg)](https://arxiv.org/abs/2612.11173)

Paper: [Semantic Decision Models Fused with Crystal Graphs for Materials Property Prediction](https://arxiv.org/abs/2612.11173) (arXiv:2612.11173).

MatDecision is the code and result tables for the paper. It tests compact **semantic decision models** (0.6B–4B parameters) as materials property classifiers. A decision model reads a text prompt describing the material, plus a property question with candidate labels. It returns class probabilities in a single forward pass, without generating any text. The paper fuses this text branch with **3D crystal graph neural networks (GNNs)** and evaluates every model on accuracy, inference cost and temperature-calibrated probability quality.

## Approach

**Tasks.** Four binary classification tasks:

| Task | Source | Input | Protocol |
|---|---|---|---|
| Expt-is-metal | Matbench v0.1 (4,921 compositions) | composition | five-fold cross-validation |
| Glass | Matbench v0.1 (5,680 compositions) | composition | five-fold cross-validation |
| JARVIS MBJ (band gap > 0.01 eV) | JARVIS-DFT, 2022-12-12 snapshot (18,166 crystals) | 3D crystal | one fixed split grouped by reduced formula |
| JARVIS Spillage (spillage > 0.1) | JARVIS-DFT, 2022-12-12 snapshot (11,375 crystals) | 3D crystal | one fixed split grouped by reduced formula |

Each task has separate train, validation, calibration and test partitions. Grouping the crystal splits by reduced formula keeps polymorphs in the same partition. Entry IDs, labels and source metadata never enter the model input.

**Text views.** The language-model prompt describes the material at one of three levels of detail:

| View | Content |
|---|---|
| C0 | Normalised element fractions, ordered by atomic number (composition tasks) |
| C1 | C0 + unit-cell lengths and angles, volume per atom and mass density (default for crystal tasks) |
| C2 | C1 + atomic number and wrapped fractional coordinates of every site (input-view ablation) |

On crystal tasks, every view also gives the total number of atoms in the unit cell.

**Models.**
- **Decision models:** JevEmbed 0.6B, [THIS-THAT 1.0 (2B)](https://huggingface.co/flock-io/this-that-model-1.0) and Decider 4B v3, fine-tuned with LoRA. THIS-THAT and Decider project the final hidden state onto the candidate-label token embeddings and apply a restricted softmax. JevEmbed scores each class by cosine similarity between the prompt and the label embedding.
- **Crystal GNNs:** CGTNet-R (periodic cutoff 6.0 Å), AtomNet and ALIGNN, trained from scratch.
- **Frozen fusion:** the fine-tuned THIS-THAT model and a GNN trained on the same split and seed are both frozen. Each branch embedding passes through LayerNorm, a linear layer and SiLU into 128 dimensions. A linear head classifies the concatenated embeddings.
- **Baselines:** Roost and LightGBM on composition tasks. On crystal tasks, three parameter-matched Qwen3.5-2B baselines: a linear-head classifier (Qwen-clf), constrained single-token scoring (Qwen-tok) and LoRA free-text generation (Qwen-gen). Qwen-clf is also fused with each GNN.

**What is in this package.** `matdecision` implements THIS-THAT, CGTNet-R and their fusion: mode `pure` for the decision model, `gnn` for the GNN, and `f1` for frozen concatenation fusion. AtomNet and ALIGNN plug in through [`scripts/baselines/`](scripts/baselines/), which also holds the Roost and LightGBM runners. The package also includes a graph-token fusion mode (`f2`) that the paper does not use. Some code for the Qwen baselines is not in the repository yet; [`scripts/README.md`](scripts/README.md) lists what is missing.

**Evaluation.**
- **Classification:** accuracy and AUROC.
- **Probability quality:** NLL, Brier score and 15-bin ECE, measured after post-hoc temperature scaling fitted on the held-out calibration split.
- **Selective screening:** Risk@80%, the error rate on the 80% most confident predictions, and AURC, the area under the risk–coverage curve.
- **Cost:** median batch-1 latency (p50), throughput and single-GPU fine-tuning time.
- **Statistics:** paired comparisons use 2,000 composition-cluster bootstrap resamples. All results are averaged over seeds 17, 42 and 2026.

## Key results

Three-seed means, from Table I of the paper.

**Composition tasks** (five-fold cross-validation, view C0):

| Model | Expt-is-metal AUROC | Glass AUROC | Latency p50 (ms) |
|---|---:|---:|---:|
| Decider 4B v3 | 0.961 | 0.886 | 193 |
| THIS-THAT 1.0 (2B) | 0.954 | 0.881 | 144 |
| JevEmbed 0.6B | 0.944 | 0.854 | 89.7 |
| Roost | 0.957 | 0.901 | 14.0 |
| LightGBM | 0.958 | 0.931 | CPU |

The latency column shows Expt-is-metal values.

**Crystal tasks** (grouped holdout, view C1):

| Model | MBJ AUROC | MBJ NLL | MBJ Risk@80% | Spillage AUROC | Spillage NLL | Spillage Risk@80% | MBJ materials / s |
|---|---:|---:|---:|---:|---:|---:|---:|
| THIS-THAT | 0.962 | 0.252 | 0.046 | 0.830 | 0.446 | 0.178 | 10.4 |
| Qwen-clf | 0.943 | 0.307 | 0.070 | 0.825 | 0.452 | 0.176 | 10.2 |
| Qwen-gen | 0.961 | 0.253 | 0.048 | 0.814 | 0.459 | 0.188 | 4.26 |
| CGTNet-R | 0.937 | 0.314 | 0.070 | 0.814 | 0.460 | 0.179 | 114 |
| AtomNet | 0.959 | 0.259 | 0.047 | 0.797 | 0.476 | 0.191 | 112 |
| ALIGNN | 0.950 | 0.278 | 0.057 | 0.834 | 0.439 | 0.172 | 29.4 |
| THIS-THAT + CGTNet-R | 0.963 | 0.245 | 0.043 | 0.836 | 0.443 | 0.170 | 9.15 |
| THIS-THAT + AtomNet | **0.970** | **0.222** | **0.034** | 0.836 | 0.440 | 0.167 | 9.61 |
| THIS-THAT + ALIGNN | 0.969 | 0.225 | 0.035 | **0.855** | **0.416** | **0.149** | 7.69 |

- **Decision models without text generation.** On composition tasks, the decision models match dedicated predictors on Expt-is-metal. On Glass, LightGBM and Roost stay ahead. Going from THIS-THAT (2B) to JevEmbed (0.6B) cuts median latency by about 38% and fine-tuning time by 27–38%. On crystal tasks, THIS-THAT matches or beats the parameter-matched Qwen baselines without autoregressive decoding.
- **Frozen fusion helps every combination.** All six THIS-THAT + GNN models beat both of their unimodal parts in mean accuracy and AUROC. The paired 95% intervals against each standalone GNN all lie above zero. Against standalone THIS-THAT, five of the six intervals exclude zero.
- **Better probabilities and screening.** Against text alone, fusion lowers calibrated NLL by up to 12% and Brier score by up to 13%. On the 80% most confident MBJ crystals, AtomNet fusion lowers the error rate from 4.6% to 3.4%.
- **Geometry needs a graph.** Adding unit-cell parameters (C0 → C1) raises THIS-THAT AUROC on MBJ by 0.010. Adding atomic coordinates as text (C1 → C2) gives no further gain. On synthetic crystals with purely geometric labels, text-only models stay near chance, while the GNN and the fused model reach 0.99 AUROC.

The CSV tables behind these results, including per-seed runs, input-view ablations, low-data curves, synthetic-geometry experiments, graph perturbation tests, Qwen controls and the paired bootstrap intervals, are in [`reports/`](reports/README.md).

## Installation

Requires Python 3.11 or newer. For CUDA 12.4:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install torch-scatter -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
python -m pip install -e '.[llm,test]'
```

Pinned environments are in `requirements-tested-cuda124.txt` and `requirements-tested-cpu.txt`. To check the installation:

```bash
python -m pytest -q
python scripts/smoke_pipeline.py --output artifacts/smoke
```

The smoke test runs `pure`, `gnn`, `f1` and `f2` end to end on synthetic crystals with a tiny random backbone. It only checks that the code runs; its metrics are meaningless.

## Data

Git holds only the data manifests ([`data/manifest.json`](data/manifest.json) and [`data/releases/latest.json`](data/releases/latest.json)): source URLs, sizes and SHA-256 hashes. Processed datasets, splits, per-material predictions and intervention outputs are hosted in the [latest GitHub Release](https://github.com/AI4QC/MatDecision/releases/latest):
- processed datasets and train/val/cal/test splits for the composition and 3D crystal benchmarks, synthetic geometry benchmarks and low-data splits (`matdecision-phase2-data-2026-10-26.tar.gz`, `matdecision-phase3-data-2026-12-12.tar.gz`);
- per-material calibration and test predictions for all 253 main runs (`matdecision-phase3-predictions-2026-12-12.tar.gz`);
- inference-time graph intervention outputs for all 30 interventions (`matdecision-phase3-mechanism-2026-12-12.tar.gz`);
- supplementary control experiment splits and predictions (`matdecision-controls-2026-12-12.tar.gz`, covering `outer-folds`, `qwen-f1` and `open-gen`);
- combined checksums (`SHA256SUMS`).

To download, verify and unpack the release archives at the repository root:

```bash
BASE="https://github.com/AI4QC/MatDecision/releases/latest/download"
for f in \
  SHA256SUMS \
  matdecision-phase2-data-2026-10-26.tar.gz \
  matdecision-phase3-data-2026-12-12.tar.gz \
  matdecision-phase3-predictions-2026-12-12.tar.gz \
  matdecision-phase3-mechanism-2026-12-12.tar.gz \
  matdecision-controls-2026-12-12.tar.gz; do
  curl -fLO "${BASE}/${f}"
done
sha256sum -c SHA256SUMS
for f in matdecision-*.tar.gz; do tar -xzf "$f"; done

# Verify paired bootstrap intervals directly against the unpacked predictions
python scripts/analysis/paired_bootstrap.py \
  --report-dir reports/phase3_20261109 \
  --path-prefix =raw-data/phase3/
```

To restore raw upstream datasets directly from their original sources instead:

```bash
python scripts/manage_data.py fetch            # download raw data from upstream sources
python scripts/manage_data.py verify --all     # check every file against the manifest
```

`fetch --group matbench` or `fetch --group jarvis` restores only that subset. Downloads use pinned URLs and checksums and never overwrite a file that fails its checksum. [`data/README.md`](data/README.md) has the full inventory and release archive table.

## Usage

Run all commands from the repository root.

**1. Prepare a task.** This converts a source dataset into JSONL rows, a task definition and a train/val/cal/test split.

```bash
python -m matdecision.prepare \
  --format jarvis --source data/raw/jarvis/jdft_3d-9-24-2025.json.zip \
  --task configs/tasks/jv_mbj_gap_bins.json \
  --output artifacts/datasets/jv_mbj_gap_bins
```

For Matbench, use `--format matbench` together with `--official-splits`, `--fold` and `--group-mode structure-match`. This keeps the official outer test fold and takes the validation and calibration splits from inside the official training set. Task templates are in [`configs/tasks/`](configs/tasks/).

**2. Train.** Train the decision model and the GNN on the same split. Then train the fusion models, which load both checkpoints.

```bash
python -m matdecision.train --config configs/experiments/d1_pure_decision.yaml --output outputs/d1
python -m matdecision.train --config configs/experiments/b2_cgtnet.yaml       --output outputs/b2
python -m matdecision.train --config configs/experiments/f1_concat.yaml       --output outputs/f1
python -m matdecision.train --config configs/experiments/f2_graph_tokens.yaml --output outputs/f2
```

Each run writes `best.pt` and `run.json`. `run.json` records the configuration, code revision, data and split hashes, and environment. Each run needs a new output directory; existing results are never overwritten.

**3. Evaluate, predict and benchmark.**

```bash
python -m matdecision.evaluate --checkpoint outputs/d1/best.pt --device cuda:0 --output outputs/d1-eval
python -m matdecision.predict  --checkpoint outputs/d1/best.pt \
  --calibration outputs/d1-eval/calibration.json \
  --input new_materials.jsonl --output outputs/predictions.jsonl --device cuda:0
python -m matdecision.benchmark --checkpoint outputs/d1/best.pt --device cuda:0 --samples 1000 \
  --output outputs/d1-latency.json
```

`evaluate` fits the temperature on the calibration split only. Predictions contain both raw and calibrated class probabilities.

[`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) documents the input formats, split rules and checkpoint contents.

## Extending

Models, graph encoders, representations, fusion strategies, data sources, splitters and calibrators are registered through public interfaces in [`src/matdecision/core/`](src/matdecision/core/).
- [`examples/extension_demo.py`](examples/extension_demo.py) adds a new component without modifying the package.
- [`docs/INTERFACES.md`](docs/INTERFACES.md) describes the interfaces and checkpoint compatibility.
- [`docs/MATTEXT.md`](docs/MATTEXT.md) covers exporting MatText text representations.

## Repository layout

```text
src/matdecision/   package: data preparation, models, training, calibration, evaluation
configs/           experiment, task and data-source configurations
scripts/           data management, baselines, experiments, controls and analysis
tests/             unit and integration tests
vendor/cgtnet/     vendored CGTNet source used by the graph adapter
data/              data manifests and audits (raw data is not in Git)
reports/           result tables: composition tasks, crystal tasks, controls and statistics (CSV)
docs/              implementation and interface notes; docs/research/evidence holds benchmark records
```

## Citation

If you use MatDecision, please cite:

```bibtex
@misc{ting2026semanticdecisionmodelsfused,
  title         = {Semantic Decision Models Fused with Crystal Graphs for Materials Property Prediction},
  author        = {Hiuyu Ting and Zhilong Song and Lixue Cheng},
  year          = {2026},
  eprint        = {2612.11173},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  url           = {https://arxiv.org/abs/2612.11173}
}
```

## License

The code in this repository, including `vendor/cgtnet/`, is released under the [MIT License](LICENSE). Datasets, papers and model weights keep their own licenses.

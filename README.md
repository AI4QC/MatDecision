<p align="center">
  <img src="assets/logo/matdecision-logo.png" alt="MatDecision logo" width="560">
</p>

# MatDecision

**Decision-tuned language models and crystal graph neural networks for materials property classification.**

[![arXiv](https://img.shields.io/badge/arXiv-2612.11173-b31b1b.svg)](https://arxiv.org/abs/2612.11173)

Paper: [Semantic Decision Models Fused with Crystal Graphs for Materials Property Prediction](https://arxiv.org/abs/2612.11173) (arXiv:2612.11173).

MatDecision asks what each model contributes when a language model and a graph neural network (GNN) are combined to classify crystals. A decision-tuned language model reads a text description of the material and returns a probability for each class. A periodic GNN reads the crystal graph. The project controls how much structural information the text carries and fuses the two models in different ways. This separates the contributions of **composition**, **lattice** and **atomic geometry**. Accuracy, calibrated uncertainty and inference cost are reported side by side.

## Approach

**Text inputs as an information ladder.** The same crystal is written at three levels of detail:

| Level | Information in the text (Phase 3) | Closest built-in representation |
|---|---|---|
| C0 | Element fractions and number of atoms | `composition`: element fractions only |
| C1 | C0 + lattice parameters and density | `compact`: element fractions, lattice lengths and angles, volume per atom, density |
| C2 | C1 + fractional coordinates of every atom | `coordinates`: `compact` + fractional coordinates of every atom |

The Phase 3 results below used the text formats `geometry_c0_v1`, `geometry_c1_v1` and `geometry_c2_v1` (the `representation` column of [`model_runs.csv`](reports/phase3_20261109/model_runs.csv)). This package ships the closely related `composition`, `compact` and `coordinates` representations; they are not byte-identical to the Phase 3 formats, and in particular `composition` does not include the number of atoms. Identifiers, labels and source text never enter the model input.

**Models.**

| Mode | Model | Description |
|---|---|---|
| `pure` | Decision model | [THIS-THAT](https://huggingface.co/flock-io/this-that-model-1.0), zero-shot or LoRA fine-tuned. Class probabilities come from the candidate-answer tokens through a restricted softmax, keeping the pretrained decision readout instead of a new random head. |
| `gnn` | CGTNet-R | Periodic crystal graph network over all periodic neighbours within the cutoff. |
| `f1` | Concatenation fusion | Concatenates the hidden states of the decision model and the GNN, then classifies them. |
| `f2` | Graph-token fusion | Pools the GNN node embeddings into 8 graph tokens, projects them to the language-model width and prepends them to the text. |

**Evaluation.** Each run reports:
- accuracy and AUROC;
- temperature-scaled probabilities, fitted only on a held-out calibration split, with ECE, NLL and Brier score;
- batch-1 latency and throughput, covering text generation, tokenisation, graph construction and the forward pass.

Splits are grouped by composition or by structure matching, so near-duplicates do not cross between train and test.

## Key results

Phase 3 compares the models on two JARVIS-DFT binary tasks: MBJ band gap and spin–orbit spillage. All language-model inputs use the C1 format. AtomNet, ALIGNN and the Qwen baselines are not part of this package; they were run on the same data split (identical split and row hashes in the CSVs). Values are means over three training seeds on one fixed test split. NLL is computed after temperature scaling, and throughput is measured on the MBJ task at batch size 1.

| Model | MBJ AUROC | MBJ NLL | Spillage AUROC | Spillage NLL | Materials / s |
|---|---:|---:|---:|---:|---:|
| THIS-THAT | 0.962 | 0.252 | 0.830 | 0.446 | 10.4 |
| CGTNet | 0.937 | 0.314 | 0.814 | 0.460 | 113.5 |
| AtomNet | 0.959 | 0.259 | 0.797 | 0.476 | 111.5 |
| ALIGNN | 0.950 | 0.278 | 0.834 | 0.439 | 29.4 |
| THIS-THAT + CGTNet | 0.963 | 0.245 | 0.836 | 0.443 | 9.2 |
| THIS-THAT + AtomNet | 0.970 | 0.222 | 0.836 | 0.440 | 9.6 |
| THIS-THAT + ALIGNN | 0.969 | 0.225 | 0.855 | 0.416 | 7.7 |

- **Lattice helps; coordinates as text do not.** On MBJ, adding lattice information (C0 → C1) raises the decision model's AUROC by 0.010. Adding atomic coordinates as text (C1 → C2) gives no further gain.
- **Fusion helps.** On both tasks, every fused model has higher AUROC and lower NLL than either of its components.
- **Fusion costs speed.** A standalone GNN is 3–11 times faster than the decision model. The fused models are about as slow as the decision model alone.

The full results are in [`reports/phase3_20261109/`](reports/phase3_20261109/README.md):
- full tables and per-seed results;
- low-data and synthetic-geometry experiments;
- 30 mechanism interventions, such as replacing a material's graph with the graph of another material that has the same composition;
- Qwen-based language-model baselines.

The seed standard deviations reflect training variance on a single split. They are not confidence intervals.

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

Git holds only the data manifests ([`data/manifest.json`](data/manifest.json)): source URLs, sizes and SHA-256 hashes. The data files themselves are release attachments:
- all 13 Matbench v0.1 tasks;
- JARVIS-DFT snapshots;
- Matbench Discovery files;
- optional graph caches.

To restore and verify the data:

```bash
python scripts/manage_data.py fetch            # download raw data from upstream sources
python scripts/manage_data.py verify --all     # check every file against the manifest
```

`fetch --group matbench` or `fetch --group jarvis` restores only that subset. Downloads use pinned URLs and checksums and never overwrite a file that fails its checksum. [`data/README.md`](data/README.md) has the full inventory and the release attachments.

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
reports/           result tables: Phase 2, Phase 3, controls and statistics (CSV)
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

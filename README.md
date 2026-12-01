English | [中文](README.zh-CN.md)

<p align="center">
  <img src="assets/logo/matdecision-logo.png" alt="MatDecision logo" width="560">
</p>

# MatDecision

MatDecision studies whether open-weight decision models, alone or fused with graph neural networks (GNNs), can classify crystal properties accurately and efficiently while giving reliable uncertainty. Experiments run pure decision models first, then GNN feature concatenation and graph-token fusion.

**Status (2026-11-10): the Phase 2 cross-model, cross-task results and the Phase 3 LLM/GNN/fusion comparison have been released. Current work uses these results to write the paper, focused on decision models for materials property prediction and their accuracy, efficiency and uncertainty.** See the [Phase 2 report](reports/phase2_20261030/phase2_report.pdf) and [Phase 3 report](reports/phase3_20261109/README.md).

For running and extending the code, see the [implementation notes](docs/IMPLEMENTATION.zh-CN.md) (Chinese). Check your environment with `python -m pytest -q` and `python scripts/smoke_pipeline.py` first. These tests do not produce materials benchmark scores.

## Research questions

For property prediction on user-owned data, the project tests three linked questions: can open decision models handle materials classification at low adaptation cost; does the geometric representation from a GNN improve accuracy further; and once calibrated, can class probabilities support reliable risk screening?

| Stage | Approach | What it tests |
|---|---|---|
| A | Pure decision model, zero-shot then fine-tuned | Accuracy against public benchmarks and conventional classifiers; latency and adaptation cost |
| B | GNN vector concatenation, then graph-token fusion | Gain from geometric information under the same splits and compute budget |
| C | Probability calibration, out-of-distribution tests, more properties | Probability reliability, risk screening and cross-task transfer |

Class probabilities are a starting point for uncertainty and need calibration and validation; GNNs can also output probabilities and uncertainty estimates. The goal is to improve accuracy, efficiency and reliability together; actual gains are whatever the experiments show.

## GNN baselines and public scores

Public accuracy is quoted from existing reliable records (**the official per-task best scores for all 13 Matbench tasks and the official JARVIS classification records**, checked 2026-09-30). Local experiments add same-hardware efficiency, probability calibration and new tasks.

| Local baseline | Role |
|---|---|
| CGCNN | Official leading classifier on Matbench metallicity |
| ALIGNN | JARVIS classification baseline and second fusion backbone |
| CGTNet-R | Shares the backbone with F1/F2, isolating the gain from fusion itself |
| AtomNet (Simply) | Recent strong GNN baseline in the formal results |

Matbench metallicity and the official JARVIS OPT and MBJ binary tasks come first, followed by the larger in-house snapshot and the four-bin MBJ task. See the [score and source snapshot](docs/research/evidence/2026-09-30/gnn_benchmark_records.json) and the [Matbench best-score CSV](docs/research/evidence/2026-09-30/matbench_official_best.csv).

## Getting the code and data

```bash
git clone https://github.com/AI4QC/matdicision.git
cd matdicision
```

The data bundle contains all 13 Matbench v0.1 tasks, a JARVIS DFT snapshot, 5 Matbench Discovery data files, and existing graph caches and fold splits for 9 structure tasks: 82 data and cache files, about 1.87 GiB unpacked. Sources, relative paths, sizes and SHA-256 hashes are in the [data manifest](data/manifest.json).

The full data ships as two attachments on the [data release](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.09.29); Git keeps the manifests and sources. Run the commands below from the root of a fresh clone. Access to a private repository requires `gh` to be logged in with an authorized GitHub account.

```bash
mkdir -p artifacts/downloads
gh release download data-v2026.09.29 --repo AI4QC/matdicision \
  --dir artifacts/downloads \
  --pattern 'matdecision-*-data-2026-09-29.tar.gz' --pattern SHA256SUMS
(cd artifacts/downloads && sha256sum -c SHA256SUMS)
tar --keep-old-files -xzf artifacts/downloads/matdecision-raw-data-2026-09-29.tar.gz
tar --keep-old-files -xzf artifacts/downloads/matdecision-prepared-data-2026-09-29.tar.gz
python scripts/manage_data.py verify --all
```

Data are plain file copies with no dependence on directories outside the project, symlinks or hard links. Existing raw files are unmodified. Four previously missing composition tasks were restored from the sources the official registry points to and checked against the official SHA-256. If the data are already in place, just run the verification; there is no need to unpack again.

Raw data can also be restored from upstream:

```bash
python scripts/manage_data.py fetch
# or restore only the groups needed for the first round:
python scripts/manage_data.py fetch --group matbench
python scripts/manage_data.py fetch --group jarvis
```

Restoration downloads from pinned URLs with checksums and never overwrites a mismatching existing file. Graph caches are optional accelerators shipped with the release above; their source parameters and fold information are kept. The existing in-fold validation sets do not replace the independent calibration set a formal study needs. See the [data notes](data/README.md).

Phase 2 data bundle: the [bundle notes](data/PHASE2_DATA.zh-CN.md) (Chinese) list all 100 data/cache files with official protocols, structure bindings and restore steps; attachments are on [data-v2026.10.26](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.10.26). MatText text-representation export is described in the [MatText notes](docs/MATTEXT.zh-CN.md) (Chinese).

## Layout

```text
configs/data/          data source configuration
data/manifest.json     data sources, sizes and SHA-256
data/metadata/         data registries and audit records
data/raw/              raw data copies (not in Git)
data/prepared/         graph caches and existing folds (not in Git)
docs/                  implementation and interface notes
docs/research/evidence/ benchmark records and result evidence
scripts/               data checks, download, validation and analysis
vendor/cgtnet/         reference source for the GNN adapter
```

`src/matdecision` provides entry points for classification data preparation, training, calibration, prediction and timing; `configs/experiments` holds the four model paths. The `vendor/cgtnet` source snapshot is accessed through a read-only adapter, and training dependencies are kept separate from the MatText preprocessing environment. First-round metallicity training and F1/F2 fusion have complete results; Phase 2 cross-task results and open items are in the [2026-10-30 progress review](docs/research/evidence/2026-10-30/progress-review.json). The code in this repository (including `vendor/cgtnet/`) is released under the [MIT License](LICENSE). Third-party data, papers and model weights keep their own sources and licenses.

Models, tasks, data and calibration plug in through public interfaces and registries; see the [interface and compatibility notes](docs/INTERFACES.zh-CN.md) (Chinese) and the [standalone extension example](examples/extension_demo.py). Old configs and v1 checkpoints remain readable; new checkpoints are written as v2 and check component API versions.

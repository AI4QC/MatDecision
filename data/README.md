# Data directory

## Latest GitHub Release archives

Processed datasets, splits, per-material predictions, inference-time graph intervention outputs and control-experiment artifacts are distributed in the [latest GitHub Release](https://github.com/AI4QC/MatDecision/releases/latest) (indexed in [releases/latest.json](releases/latest.json) with [SHA256SUMS](https://github.com/AI4QC/MatDecision/releases/latest/download/SHA256SUMS)):

| Archive | Unpacks into | Contents |
|---|---|---|
| [`matdecision-phase2-data-2026-10-26.tar.gz`](https://github.com/AI4QC/MatDecision/releases/latest/download/matdecision-phase2-data-2026-10-26.tar.gz) | `data/` | Processed Matbench composition datasets, JARVIS snapshots and splits |
| [`matdecision-phase3-data-2026-12-12.tar.gz`](https://github.com/AI4QC/MatDecision/releases/latest/download/matdecision-phase3-data-2026-12-12.tar.gz) | `raw-data/phase3/` | All 18 processed datasets and splits (`rows.jsonl`, `split.json`, `task.json`) for `reports/phase3_20261109/model_runs.csv` |
| [`matdecision-phase3-predictions-2026-12-12.tar.gz`](https://github.com/AI4QC/MatDecision/releases/latest/download/matdecision-phase3-predictions-2026-12-12.tar.gz) | `raw-data/phase3/` | Per-material calibration and test predictions for all 253 main runs |
| [`matdecision-phase3-mechanism-2026-12-12.tar.gz`](https://github.com/AI4QC/MatDecision/releases/latest/download/matdecision-phase3-mechanism-2026-12-12.tar.gz) | `raw-data/phase3/` | Inference-time graph intervention summaries and predictions (30 interventions) |
| [`matdecision-controls-2026-12-12.tar.gz`](https://github.com/AI4QC/MatDecision/releases/latest/download/matdecision-controls-2026-12-12.tar.gz) | `raw-data/controls/` | Supplementary controls: 5-fold outer splits (`outer-folds/`), 18 `qwen-f1` runs and 10 `open-gen` runs |

**2026-10-26 next-stage delivery:** 100 data/cache files, including the complete Matbench, three JARVIS snapshots, five official classification protocols, and two sets of structure-bound data: one that keeps the official splits and one that removes cross-split duplicate IDs. Attachments are in the [latest GitHub Release](https://github.com/AI4QC/MatDecision/releases/latest); see the [data delivery notes](PHASE2_DATA.md) and the [full manifest](phase2_manifest.json). The first-stage data description below remains valid.

All manifest paths are relative to the repository root. [sources.yaml](../configs/data/sources.yaml) defines the data entry points, and [manifest.json](manifest.json) records the source URL, size and SHA-256 of every file.

| Content | Raw/cache files | Repository location | Used in |
|---|---:|---|---|
| All Matbench v0.1 tasks | 13 | `data/raw/matbench/` | First-batch metallicity and later multi-property experiments |
| JARVIS DFT 2025-09-24 snapshot | 1 | `data/raw/jarvis/` | First-batch band gap and later JARVIS properties |
| Matbench Discovery/WBM/MP snapshots | 5 | `data/raw/matbench_discovery/` | Separate follow-up discovery benchmark |
| Graphs, 5-fold tables and reports for 9 structure tasks | 63 | `data/prepared/` | Optional cache; check the protocol before reuse |

The 9 existing Matbench structure datasets, JARVIS, Discovery and the graph caches were copied from existing data sources, and the binary copies were verified file by file. The four composition tasks of Matbench, `expt_gap`, `expt_is_metal`, `glass` and `steels`, were filled in from the official files that the [matminer dataset registry](https://github.com/hackingmaterials/matminer/blob/main/matminer/datasets/dataset_metadata.json) points to; all 13 Matbench archives match the SHA-256 values in the registry. A snapshot of the registry is in [metadata/matminer_matbench_registry.json](metadata/matminer_matbench_registry.json). The data follow the licence and citation requirements of their respective upstream sources.

Paths in the preparation reports have been converted to repository-relative paths; the original report hashes are recorded in the manifest's `source_sha256`, and the current report hashes in `sha256`. NPZ and Parquet files keep their original content. The graph caches do not constitute a completed leakage audit; formal experiments will still set up independent calibration and cross-task isolation as planned.

```bash
python scripts/manage_data.py verify           # raw data
python scripts/manage_data.py verify --all     # including graph caches
python scripts/manage_data.py status --group prepared
```

The script resolves the repository root relative to its own location and does not depend on the caller's current working directory. By default, `fetch` restores the raw data from upstream; it does not try to download model weights or start training.

All raw data and graph caches are also stored as attachments in the [latest GitHub Release](https://github.com/AI4QC/MatDecision/releases/latest). Unpack the archives at the repository root. Download, archive verification and unpacking commands are in the [project README](../README.md). The SHA-256 of each archive is published with the Release in `SHA256SUMS`; after unpacking, run the per-file verification above.

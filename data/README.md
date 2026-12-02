English | [中文](README.zh-CN.md)

# Data directory

**2026-10-26 next-stage delivery:** 100 data/cache files, including the complete Matbench, three JARVIS snapshots, five official classification protocols, and two sets of structure-bound data: one that keeps the official splits and one that removes cross-split duplicate IDs. Attachments are in [data-v2026.10.26](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.10.26); see the [data delivery notes](PHASE2_DATA.md) and the [full manifest](phase2_manifest.json). The first-stage data description below remains valid.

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

All raw data and graph caches are also stored as two attachments in the [data Release](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.09.29). The attachments contain only data files listed in the manifest, under `data/raw/` and `data/prepared/` respectively; unpack them at the repository root. Download, archive verification and unpacking commands are in the [project README](../README.md). The SHA-256 of each archive is published with the Release in `SHA256SUMS`; after unpacking, run the per-file verification above.

English | [中文](PHASE2_DATA.zh-CN.md)

# Next-stage data delivery: 2026-10-26

Delivery version: [`data-v2026.10.26`](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.10.26). The data are delivered as GitHub Release attachments; Git holds the manifest, audits and restore scripts. No model training was started.

The full manifest for this delivery covers **100 data and cache files, totalling 2,200,207,983 bytes (about 2.05GiB)**. The existing 82 files keep their original content; 8 raw protocol/snapshot files and 10 JARVIS bound-data files are new. All paths are relative to the repository root and do not depend on external directories or symbolic links.

## What has been prepared

| Content | Files/tasks | Purpose |
|---|---|---|
| Matbench v0.1 | All 13 raw tasks; full official five-fold protocol added | Covers this round's metallicity and glass-forming-ability experiments and later continuous-property tasks |
| JARVIS raw snapshots | 2021-08-18, 2022-12-12, 2025-09-24 | Historical versions kept; IDs, structures and labels checked for all five classification tasks |
| JARVIS official classification | MBJ, spillage, `magmom_oszicar`, SLME, OPT | Fixed official train/val/test IDs and native 0/1 labels |
| JARVIS bound data | `official` and `id_disjoint` for each task, 10 JSONL.gz in total | Structure, composition, label and split correspond directly; all use the explicitly pinned 2022 structure snapshot |
| Existing auxiliary data | 5 Discovery files; 63 cache files for 9 structure tasks | Earlier delivery fully reused; old graph caches do not automatically become this round's formal splits |

Manifest: [phase2_manifest.json](phase2_manifest.json). JARVIS audit: [phase2_data_audit.json](metadata/phase2_data_audit.json). Matbench five-fold check: [phase2_matbench_split_audit.json](metadata/phase2_matbench_split_audit.json). Release attachments and hashes: [release manifest](releases/data-v2026.10.26.json).

## Official protocols and duplicate IDs

Upstream official labels and splits are kept in full. "Official record count" in the table is the sum of records across the three splits and is not necessarily equal to the number of unique materials.

| Task | Official train / val / test | Unique material IDs | `id_disjoint` train / val / test | Where removed and why |
|---|---|---:|---|---|
| MBJ | 14,535 / 1,817 / 1,815 | 18,166 | 14,534 / 1,817 / 1,815 | `JVASP-96735` in train also belongs to test |
| spillage | 9,101 / 1,137 / 1,137 | 11,375 | Same as official | No cross-split ID overlap |
| Magnetic moment | 41,766 / 5,222 / 5,222 | 52,209 | 41,765 / 5,222 / 5,222 | `JVASP-113961` in train also belongs to val |
| SLME | 7,250 / 906 / 906 | 9,061 | 7,249 / 906 / 906 | `JVASP-96735` in train also belongs to val |
| OPT | 44,569 / 5,572 / 5,572 | 55,711 | 44,567 / 5,572 / 5,572 | `JVASP-113961` and `JVASP-116461` in train also belong to test |

All overlapping IDs have consistent labels. `id_disjoint` keeps the test set, with priority test, val, train, removing duplicates from the earlier training split; it does not modify the raw files, does not pass this version off as the official original, and does not claim to achieve composition or structure OOD.

All three historical snapshots cover every ID of the five tasks above; for IDs shared with the older snapshots, the content hashes of `atoms` agree. The 2021 snapshot itself has 5 duplicate IDs and 11 extra rows, and the duplicates have identical structures; the 2022 and 2025 snapshots both have unique IDs. Binding uses the 2022 snapshot, pinning the input to an explicit, recoverable version. This check does not prove that every historical leaderboard model used exactly the same input file.

The official labels agree item by item with the [upstream threshold record](https://github.com/usnistgov/jarvis_leaderboard/blob/57afc55f94c8a6f4562f73a3173968cd4b2f83b1/jarvis_leaderboard/contributions/alignn_model/transform_from_figshare.py): class 1 is `>0.01` for MBJ/OPT, `>0.1` for spillage, `>0.05` for `magmom_oszicar`, and `>10` for SLME. Only the label semantics are verified here; the bound files copy the official labels directly. The magnetic-moment field and its unit must not be mixed with `magmom_outcar`; the spillage threshold labels must not be treated as equivalent to a strict topological classification.

## Data format and training boundary

JARVIS bound files are at `data/prepared/phase2/jarvis/<property>/<variant>.jsonl.gz`. Each line contains `id`, `task`, `split`, `protocol_variant`, `formula`, `atoms`, `target`. Model inputs use only the composition and the lattice, coordinates, elements and coordinate type; no other computed properties are carried as input features.

The Matbench archive source files keep the original row order, labels and structures; the official five-fold file is at `data/raw/matbench/protocols/matbench_v0.1_validation.json`. All 13 tasks pass the checks on per-fold counts, train/test disjointness, and outer test sets covering each record exactly once. Formal import must follow Matbench's row-order-to-ID mapping and must not re-sort by composition.

This delivery goes as far as the raw data, the official outer protocols and explicit structure binding. Inner train/val/cal splits, composition-grouped OOD, cross-task deduplication and model-specific feature caches will be frozen as planned before experiments start; the existing graph caches do not replace this work.

## Verification and restore

Run the full verification at the repository root:

```bash
python scripts/manage_data.py verify --manifest data/phase2_manifest.json --all
```

Collaborators who already have the old data only need to add the new attachment; a new workspace needs to download three data attachments. The new bundle and a `SHA256SUMS` covering all three bundles are in `data-v2026.10.26`; the two old bundles, whose content is unchanged, are reused directly from `data-v2026.09.29`. The SHA-256 values returned by GitHub were checked one by one, avoiding duplicate storage.

```bash
mkdir -p artifacts/downloads/phase2
gh release download data-v2026.10.26 --repo AI4QC/matdicision \
  --dir artifacts/downloads/phase2 --pattern '*.tar.gz' --pattern SHA256SUMS
gh release download data-v2026.09.29 --repo AI4QC/matdicision \
  --dir artifacts/downloads/phase2 --pattern 'matdecision-*-data-2026-09-29.tar.gz'
(cd artifacts/downloads/phase2 && sha256sum -c SHA256SUMS)
# Empty data directory of a fresh clone:
tar --keep-old-files -xzf artifacts/downloads/phase2/matdecision-raw-data-2026-09-29.tar.gz
tar --keep-old-files -xzf artifacts/downloads/phase2/matdecision-prepared-data-2026-09-29.tar.gz
tar --keep-old-files -xzf artifacts/downloads/phase2/matdecision-phase2-data-2026-10-26.tar.gz
python scripts/manage_data.py verify --manifest data/phase2_manifest.json --all
```

A workspace that already has the old bundles does not need to download the old attachments again; it only adds and unpacks the third attachment. If the new data are already present, verify first to avoid unpacking twice. The three attachments cover the old raw, old prepared and new phase2 content respectively, and their data members do not overlap. `--keep-old-files` refuses to overwrite existing files.

Alternatively, restore the required raw data from the pinned upstream sources and then generate the JARVIS bound files:

```bash
python scripts/manage_data.py fetch --manifest data/phase2_manifest.json --group matbench
python scripts/manage_data.py fetch --manifest data/phase2_manifest.json --group jarvis
python scripts/prepare_phase2_data.py
python scripts/manage_data.py verify --manifest data/phase2_manifest.json
```

The old Discovery data and graph caches are optional extensions; the full `--all` verification needs the two old attachments. The binding script uses fixed gzip metadata, so repeated runs should produce identical bytes; if an existing bound file differs from the regenerated content, the script reports an error and keeps the original file.

## Sources, versions and licences

- Matbench: existing [registry snapshot](metadata/matminer_matbench_registry.json); the official protocol is pinned to commit `936176db18ca4cd7b38cbd957c017a5bac770c6b`. Each data task keeps its original upstream source and citation requirements.
- JARVIS raw structures: [Figshare dataset](https://doi.org/10.6084/m9.figshare.6815699.v11), which the record marks as CC BY 4.0; file IDs, MD5 and SHA-256 are in the full manifest.
- JARVIS classification protocols: [pinned benchmark directory](https://github.com/usnistgov/jarvis_leaderboard/tree/57afc55f94c8a6f4562f73a3173968cd4b2f83b1/jarvis_leaderboard/benchmarks/AI/SinglePropertyClass). The raw ZIP bytes are unchanged.

The new data files and preparation script contain no model weights, credentials or absolute machine paths. The earlier data Release is unchanged; this new Release provides the new attachment, full checksums and the entry point for obtaining the two old attachments.

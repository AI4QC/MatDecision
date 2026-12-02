# Reports & Quantitative Results

All quantitative benchmark outputs, statistical summaries, manuscript tables,
and figure source data for MatDecision.

## Directory Structure

- `phase2_20261030/` — Phase 2 composition-only cross-validation results (`Matbench Expt-is-metal`, `Matbench Glass`), including `phase2_performance.csv`, `phase2_current_summary.csv`, and `phase2_fold0_sensitivity.csv`.
- `phase3_20261109/` — Phase 3 crystal-structure results (`JARVIS MBJ`, `JARVIS Spillage`), information ladder (`C0`–`C2`), low-data, synthetic geometry, and mechanism interventions (`model_runs.csv`, `main_model_summary.csv`, etc.).
- `reviewer_controls/` — Additional control experiments (`open_generation_*`, `qwen_f1_*`, paired bootstrap, and `control_manifest.json`).
- `statistics/` — Paired cluster bootstrap intervals, calibration reliability bins, selective-risk curves, token-budget summaries, training curves, and same-composition coverage (`paired_bootstrap_intervals.csv`, `selective_risk_curves.csv`, etc.).
- `manuscript_tables/` — Publication CSV tables (`table1_main.csv`, `table_s1a.csv`–`table_s7b.csv`).
- `figure_source_data/` — Per-panel source CSVs backing Main Figures 2–5 and Supplemental Figures S1–S6.
- `figures/` — Publication figure exports: individual SVGs (`svg/`), individual PNGs (`png/`), and combined PDF decks (`main.pdf`, `si.pdf`, `all.pdf`).
- `CHECKSUMS.txt` — Deterministic `BLAKE2b` (64-byte) and `MD5` (32-char) digests + byte sizes for every file in `data/` and `reports/`. Verify integrity with:
  ```bash
  python scripts/analysis/generate_data_checksums.py --verify
  ```

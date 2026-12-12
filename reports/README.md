# Results

Result tables (CSV) behind the paper [arXiv:2612.11173](https://arxiv.org/abs/2612.11173). The directory names keep the original experiment dates.

- [`phase2_20261030/`](phase2_20261030/README.md): decision models (THIS-THAT, Decider, JevEmbed) on the composition tasks Expt-is-metal and Glass (`phase2_performance.csv`), and the fold-0 model-selection sensitivity check against Roost and LightGBM (`phase2_fold0_sensitivity.csv`).
- [`phase3_20261109/`](phase3_20261109/README.md): crystal-task results on JARVIS MBJ and Spillage: decision models, GNNs and fusion, the C0/C1/C2 input-view ablation, low-data and synthetic-geometry experiments, and mechanism interventions.
- `controls/`: additional control experiments.
  - `open_generation_runs.csv`, `open_generation_summary.csv`: open-ended autoregressive generation on MBJ and spillage, with parse rates and output lengths, next to the restricted-probability reference models.
  - `qwen_f1_runs.csv`, `qwen_f1_summary.csv`, `qwen_f1_paired_bootstrap.csv`: F1 fusion of the Qwen classifier with CGTNet-R, AtomNet and ALIGNN, with paired bootstrap contrasts.
  - `control_manifest.json`: SHA-256 hashes of the composition-task outer-fold and screening inputs.
- `statistics/`: derived statistics on the crystal-task predictions.
  - `paired_bootstrap_intervals.csv`, `fusion_interval_summary.csv`, `information_interval_summary.csv`: paired group-bootstrap intervals and McNemar tests for the fusion and C0/C1/C2 contrasts.
  - `reliability_bins.csv`, `selective_risk_curves.csv`: calibration reliability bins and selective-risk curves.
  - `token_budget_summary.csv`: token lengths of each text view per model family and partition.
  - `training_curves.csv`: per-epoch training and validation losses.
  - `same_composition_coverage.csv`: coverage of same-composition donor structures for the graph-swap intervention.
- `CHECKSUMS.txt`: SHA-256 digests for every file in `data/` and `reports/`. Verify with:

  ```bash
  python scripts/analysis/generate_data_checksums.py --verify
  # or: sha256sum -c reports/CHECKSUMS.txt (macOS: shasum -a 256 -c reports/CHECKSUMS.txt)
  ```

The three-objective summary and the fusion joint-gain table are in [`docs/research/evidence/2026-11-10/`](../docs/research/evidence/2026-11-10/).

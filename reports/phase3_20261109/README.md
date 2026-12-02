# Phase 3: model and mechanism comparison

Result tables for the two JARVIS-DFT binary tasks (MBJ band gap and spillage): decision models, GNNs and their fusion, the C0/C1/C2 information ladder, low-data and synthetic-geometry experiments, and 30 mechanism controls.

## Files

- `main_model_summary.csv`: mean and standard deviation over three seeds for the 9 model types on the two real tasks, including the hardware used for the speed tests.
- `model_runs.csv`: per-run metrics for the 253 completed runs, with the corresponding data and split hashes.
- `information_summary.csv`, `information_paired_seeds.csv`: C0/C1/C2 differences in accuracy and AUROC under the same split, the same seeds and matched batches; summary and per-seed tables respectively.
- `lowdata_summary.csv`, `synthetic_summary.csv`: model comparisons at reduced training fractions and on the synthetic tasks.
- `mechanism_summary.csv`, `mechanism_results.csv`: three-seed summary of the interventions and the 30 individual results.

The `shared_*` columns in `model_runs.csv` and `mechanism_results.csv` are paths relative to the root of the raw-data copy (per-sample predictions, metrics and benchmark files); [`scripts/analysis/paired_bootstrap.py`](../../scripts/analysis/paired_bootstrap.py) resolves them with `--path-prefix`.

## Definitions and limitations

- Values are means ± standard deviations over 3 training seeds. All seeds share one test split, so the standard deviations are not intervals across splits or over the population.
- Text inputs: C0 = element fractions and number of atoms; C1 = C0 plus lattice and density; C2 = C1 plus fractional coordinates. Contrasts match the data split, seed and batch; the differences cannot be read directly as causal contributions.
- Accuracy and AUROC are computed before calibration; ECE, Brier and NLL after temperature calibration. Good calibration is not validated epistemic or out-of-distribution uncertainty.
- Speed: end-to-end p50 for a single sample, 1000 samples per measurement after 20 warm-up passes, excluding model and dataset loading. The CGTNet seed-17 benchmark ran on an RTX 4090 and the other main-table results on an RTX 4090 D, so latencies are not a strict same-hardware comparison; shared load may also affect them.
- Mechanism baselines:
  - Recomputing MBJ seed 17 without intervention changes 1 of 3639 predicted classes, with a maximum logit difference of 0.11465. The original baseline check uses `allclose(atol=0.1, rtol=0.05)`; passing it does not mean value-by-value identity.
  - The MBJ seed-42 `zero_graph_embedding` item uses a separately validated paired diagnostic baseline and is not equivalent to the original baseline protocol.
  - Mismatched-graph and zero-embedding interventions may produce out-of-distribution inputs, and batch sensitivity does not yet explain all of the drift.

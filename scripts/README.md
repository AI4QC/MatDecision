# Scripts Directory

Organized scripts for reproducing the MatDecision benchmarks, baselines,
reviewer controls, statistical analyses, and publication figures.

## Layout

- `baselines/` — External baseline runners and `matdecision` encoder plugins:
  - `run_lightgbm_baseline.py`: 118-element fraction LightGBM baseline with temperature scaling.
  - `run_roost_baseline.py`: Aviary Roost stoichiometry network baseline.
  - `alignn_plugin.py`: ALIGNN crystal-graph encoder adapter.
  - `atomnet_plugin.py`: AtomNet periodic-graph encoder adapter.
- `experiments/` — Phase 3 geometry ladder & mechanism intervention scripts:
  - `prepare_geometry_text.py`, `prepare_geometry_graphs.py`: Phase 3 `geometry_c0/c1/c2_v1` text & graph prep.
  - `extract_cached_features.py`, `control_plugin.py`, `run_cached_controls.py`: Cached feature & control interventions.
  - `run_mechanism_interventions.py`: 30 mechanism & same-composition graph-swap interventions.
- `controls/` — Post-review control experiments (open-ended generation & Qwen+GNN F1 fusion):
  - `run_open_generation_control.py`, `build_qwen_f1_configs.py`, `verify_qwen_f1_parents.py`, `collect_control_runs.py`, `analyze_control_results.py`.
- `analysis/` — Result aggregation, bootstrap intervals, source-data extraction, and checksums:
  - `paired_bootstrap.py`, `collect_phase2_results.py`, `collect_phase3_results.py`, `build_main_figure_data.py`, `build_si_figure_data.py`, `build_manuscript_tables.py`, `generate_data_checksums.py`.
- `figures/` — Publication figure plotting and validation (`style.py`, `plot_fig1_framework.py`–`plot_fig5_probability.py`, `plot_si_figs_s1_to_s3.py`, `plot_si_figs_s4_to_s6.py`, `build_all_figures.py`, `validate_figures.py`).
- `slurm/` — Slurm batch templates for cluster validation and control runs.
- Top-level `scripts/*.py` — Core `matdecision` data, MatText, checkpoint, and smoke-test utilities.

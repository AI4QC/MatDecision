# Scripts

Scripts for data preparation, baselines, experiments, control runs and result analysis.

- Top-level `scripts/*.py`: data management (`manage_data.py`, `prepare_phase2_data.py`), MatText export, checkpoint compatibility and validation, and the smoke test.
- `baselines/`: external baselines and `matdecision` encoder plugins.
  - `run_lightgbm_baseline.py`: element-fraction LightGBM baseline with temperature scaling.
  - `run_roost_baseline.py`: Aviary Roost composition baseline.
  - `alignn_plugin.py`, `atomnet_plugin.py`: ALIGNN and AtomNet graph-encoder adapters.
- `experiments/`: Phase 3 information ladder and mechanism interventions.
  - `prepare_geometry_text.py`, `prepare_geometry_graphs.py`: build the `geometry_c0_v1`/`c1_v1`/`c2_v1` text views and graph caches.
  - `extract_cached_features.py`, `control_plugin.py`, `run_cached_controls.py`: frozen-feature caches and input controls.
  - `run_mechanism_interventions.py`: graph-ablation and same-composition graph-swap interventions.
- `controls/`: open-ended generation and Qwen classifier + GNN F1 control experiments (`run_open_generation_control.py`, `build_qwen_f1_configs.py`, `verify_qwen_f1_parents.py`, `collect_control_runs.py`, `analyze_control_results.py`).
- `analysis/`: result collection, paired bootstrap and checksums (`collect_phase2_results.py`, `collect_phase3_results.py`, `paired_bootstrap.py`, `generate_data_checksums.py`).
- `slurm/`: Slurm job templates, submitted from the repository root.

## Paths

Scripts that read raw run outputs take their locations from environment variables instead of fixed paths:

| Variable | Meaning | Default |
|---|---|---|
| `MATDECISION_PHASE3_ROOT` | Phase 3 raw-data copy (run outputs, configs, data, model weights) | `raw-data/phase3` |
| `MATDECISION_CONTROLS_ROOT` | Output root of the control experiments | `raw-data/controls` |
| `MATDECISION_QWEN_MODEL_DIR` | Local Qwen3.5-2B weights | `$MATDECISION_PHASE3_ROOT/models/qwen3.5-2b-full` |
| `MATDECISION_CONTROLS_LOCAL`, `MATDECISION_SOURCES` | Local inputs of `analyze_control_results.py` | `artifacts/controls`, `artifacts/sources` |

## Not yet included

Some experiment scripts depend on code that is not in this repository yet:

- the `phase3_controls` package (text views, random coordinates, geometry descriptors, graph cache), imported by `prepare_geometry_text.py`, `prepare_geometry_graphs.py`, `extract_cached_features.py` and `control_plugin.py`;
- the Qwen decision-model families (`qwen35_classifier`, `qwen35_generation`) used in Phase 3;
- `scripts/experiments/run_full.py`, called by `slurm/qwen_f1_train.sbatch`.

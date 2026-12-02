# Phase 3: model and mechanism comparison

- `phase3_explorer.html`: offline interactive page with the summary data embedded; filter, plot and export the current selection.
- `phase3_report.pdf`: report (in Chinese) covering the real tasks, low-data and synthetic experiments, the paired C0/C1/C2 comparisons and all 30 mechanism controls.
- `main_model_summary.csv`: mean and standard deviation over three seeds for the 9 model types on the two real tasks, including the hardware used for the speed tests.
- `model_runs.csv`: per-run metrics for the 253 completed runs, with the corresponding data and split hashes.
- `information_summary.csv`, `information_paired_seeds.csv`: C0/C1/C2 differences in accuracy and AUROC under the same split, the same seeds and matched batches; summary and per-seed tables respectively.
- `lowdata_summary.csv`, `synthetic_summary.csv`: model comparisons at reduced training fractions and on the synthetic tasks.
- `mechanism_summary.csv`, `mechanism_results.csv`: three-seed summary of the interventions and the 30 individual results.

The `shared_*` columns in `model_runs.csv` and `mechanism_results.csv` are paths relative to the root of the raw-data copy; [`scripts/analysis/paired_bootstrap.py`](../../scripts/analysis/paired_bootstrap.py) resolves them with `--path-prefix`.

All three seeds use the same test split, so the standard deviations are not intervals across splits or over the population. In the model comparison, the CGTNet seed-17 benchmark ran on an RTX 4090 and the other two seeds on an RTX 4090 D, so latencies in the main table are not a strict same-hardware comparison. The MBJ seed-42 `zero_graph_embedding` item uses a separately validated paired diagnostic baseline and is not at the same level of evidence as the items that passed the original baseline gate; MBJ seed 17 shows baseline drift. Details and limitations are on the last page of the PDF.

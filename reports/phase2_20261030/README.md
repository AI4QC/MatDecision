# Phase 2: cross-model, cross-task results

`phase2_performance.csv` summarises 22 model results on four binary classification tasks: `jarvis_mbj`, `jarvis_spillage`, `expt_is_metal` and `glass`. Models are three pure decision models, D0 (THIS-THAT 1.0), D7 (Decider 4B v3) and D8 (JevEmbed 0.6B), a standalone GNN, and decision model + GNN fusion (F1-D0, F1-D7, F1-D8, F2-D0).

Each row reports accuracy, AUROC, balanced accuracy, macro-F1, PR-AUC, NLL, Brier, ECE and risk–coverage metrics, both before (`raw_*`) and after (`cal_*`) temperature calibration, plus single-sample latency (`latency_*`).

## Definitions and limitations

- Values are means ± sample standard deviations over three seeds. For the composition tasks (`expt_is_metal`, `glass`), each seed is first averaged with equal weight over the five official outer test folds; the structure tasks use a single fixed test split.
- `expt_is_metal` uses the Materials Project version (4,921 samples). Model selection used fold 0, so these results are exploratory.
- `phase2_fold0_sensitivity.csv` checks that choice: for `expt_is_metal` and `glass`, D0, D7, D8, LightGBM and Roost are scored on all five folds, on fold 0 only, and on the untouched folds 1–4.
- The standalone GNN was run only on the two JARVIS structure tasks; it has no results on `expt_is_metal` or `glass`.
- Latency: batch size 1 after 20 warm-up passes, including input representation, device transfer, the forward pass and calibration post-processing. `expt_is_metal` timed all 984–985 test samples per fold; the other tasks timed the first 200 test samples in sorted order.
- All tasks are binary. Probability calibration describes confidence quality; it does not demonstrate out-of-domain uncertainty or prediction-interval coverage. No significance tests were run.

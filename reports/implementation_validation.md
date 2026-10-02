# Implementation validation — 2026-10-02

Branch: `feat/decision-gnn-training`.
Base revision: `9aac03a342a6b79769cb081302afd0e21aca020b`.
Subsequent real-weight GPU validation is recorded separately in [Slurm validation](slurm_validation_2026-10-02.md); the limitations below describe the original CPU-only run.

Scope: classification pipelines for pure THIS/THAT, standalone CGTNet-R, F1 concatenation, and F2 graph tokens. This report covers local code correctness, not material benchmark performance.

## Evidence

- `.venv/bin/python -m pytest -q`: **33 passed in 12.66 s**.
- `.venv/bin/python scripts/smoke_pipeline.py --output artifacts/smoke-local`: completed all four synthetic CPU train → save → reload → calibrate → evaluate pipelines. F1/F2 loaded the trained pure and GNN checkpoints from the same synthetic split.
- `python -m matdecision.predict` with the smoke F2 checkpoint and its saved calibration: completed; 24 output records.
- `python -m matdecision.benchmark` with the smoke F2 checkpoint, CPU, 4 distinct held-out samples and 2 warmups: completed. The latency file is a CLI check, not a 4090 or 1,000-material benchmark.
- `pip check`: no broken requirements.
- `git diff --check`: passed.
- Recomputed SHA-256 for all **19** entries in `vendor/cgtnet/source_manifest.json`: **zero mismatches**.

The tests cover label boundaries, known-group split leakage, preserving outer official test IDs, Matbench raw import/ID formatting, StructureMatcher translation/supercell groups, model-input field whitelisting, periodic images, graph symmetries, padding, candidate-score mapping, frozen-backbone connector gradients, save/reload equality, calibration, metric definitions, split-matched warm starts, zero-shot and bounded pilot execution.

A separate test instantiates the real Transformers Qwen3.5 hybrid linear/full-attention architecture with **tiny random weights**, and checks LoRA gradients, frozen-backbone input gradients and padding behavior. It does not load the published 1.88B checkpoint.

## Handoff and limits

See [运行交接](../docs/IMPLEMENTATION.zh-CN.md) and `configs/experiments/`.
The CPU environment snapshot is `requirements-tested-cpu.txt`.
Synthetic artifacts remain ignored under `artifacts/smoke-local/`.

Not performed: complete pretrained-weight/tokenizer parity, full material dataset preparation, historical official JARVIS structure/label import, CUDA/BF16/4090 profiling, formal five-fold/multi-seed training, convergence or material-property accuracy claims, candidate-order sensitivity evaluation, cross-task experiments, comparison against additional GNN families or MatterChat. No server jobs were submitted and no branch was pushed.

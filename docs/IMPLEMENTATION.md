English | [中文](IMPLEMENTATION.zh-CN.md)

# Model Implementation and Run Handover

The goal of this release is first-round **classification** code: the pure THIS/THAT decision model, a standalone CGTNet-R, F1 hidden-vector concatenation, and F2 graph-token fusion. Formal server training and five-fold, three-seed results are not products of local code testing. Continuous property regression is not part of this version's interface.

## Implementation scope

- `pure`: composition / compact crystal description / full fractional coordinates → hidden state at the final answer position of THIS/THAT → output weights of the candidate A/B/… tokens → restricted softmax. It uses the original readout of the released weights and does not substitute a randomly initialised classification head for the pretrained decision model. Supports zero-shot (epochs=0) and LoRA.
- `gnn`: reuses the `encode` of CGTNet-R in `vendor/cgtnet` as is, followed by mean pooling and a standalone classification head. The reference regression readout is not used for classification; the reference source code is unmodified.
- `f1`: each side's representation goes through its own LayerNorm / projection, then they are concatenated and trained with a new classification head; by default the adapted pure model and this fold's GNN are frozen. The forward pass currently runs batch by batch; no offline embedding-cache speed-up is claimed to be implemented.
- `f2`: QueryPool performs attention pooling over the node set to produce 8 graph tokens, which are projected to the language hidden dimension and prepended to the input. The attention mask and answer position are adjusted accordingly. By default both side models are frozen and the connector is trained; setting `freeze_decision: false` continues training the configured LoRA.
- Training selects the checkpoint by validation NLL; the standalone `evaluate` command fits the temperature on cal only, then exports raw and calibrated probabilities for cal/test. Metrics include ACC, balanced accuracy, macro-F1, ROC-AUC, PR-AUC, NLL, Brier, ECE, the confusion matrix, and risk–coverage computed with confidence ties grouped together. When a class is missing, AUC is null.
- One question per row; labels are not written into the prompt; material IDs are used only for alignment. An over-long prompt raises an error directly; there is no silent truncation.

## Environment

Do an editable install inside the full repository; the GNN adapter needs the in-repo vendor directory. A standalone wheel that works outside the repository is currently not provided.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Example for a target server with CUDA 12.4; choose a combination officially supported by PyTorch for your actual driver.
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install torch-scatter -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
python -m pip install -e '.[llm,test]'
python -m pip check
```

Local verification used PyTorch 2.6.0+cpu, torch-scatter 2.1.2+pt26cpu, Transformers 5.18.0 and PEFT 0.21.2. For CPU use the corresponding `cpu` wheel index; the CPU lock must not be copied as is onto a GPU server. The exact CPU package list is in `requirements-tested-cpu.txt`. If the system lacks venv/ensurepip, prepare a working Python environment first; do not modify the cluster's system Python.

The model is pinned to `flock-io/this-that-model-1.0` revision `3d927195c4f9845efe66c5715883a7a0f42b1239`. The loader does not allow floating revisions and does not enable remote code. The first real run downloads the weights and tokenizer from Hugging Face; local tests do not download the full weights. For 1.2, copy a separate config and use the corresponding revision from the repository identity snapshot; report its results separately.

LoRA targets cover the actual linear modules of both regular attention and linear attention, and module existence is verified at runtime. Only candidate logits are computed; full-vocabulary logits are not generated. The checkpoint saves the LoRA, the candidate readout weights, the full GNN and the connector; the frozen language weights are restored via the pinned revision. Offline servers need this revision cached in advance. A checkpoint can be reloaded for prediction / used for fusion initialisation; **this version does not support seamlessly resuming training with optimizer/RNG state restored**, so do not treat a restarted training run as an exact resume.

## Data contract and preparation

Each data directory contains `task.json`, `rows.jsonl` and `split.json`. One material per row:

```json
{"id":"sample-1","group":"audited-structure-group","label":0,"structure":{"@module":"pymatgen.core.structure","@class":"Structure","lattice":{},"sites":[]}}
```

The example above only illustrates the fields; `structure` must be a complete, valid `Structure.as_dict()`. When only the composition is available, use `"composition":"NaCl"` instead, delete structure, and use the pure + composition representation; fusion does not construct a pseudo crystal graph. Neither id nor group enters the model input. Training rows must have an integer label; missing / invalid labels are rejected. When predicting new materials, label/group may be absent.

`task.json` contains id, target_kind=classification, question, and classes ordered by integer label. Existing task templates are in `configs/tasks/`. The four split fields train/val/cal/test are all ID lists and must be non-empty, disjoint and cover all rows; the same group may not span sets. The model, data rows, split, task and representation version all have identity records, and fusion initialisation checks that the three data identities match.

After restoring the data from the repository Release or via `scripts/manage_data.py`, the first round can start by building a development split with **custom composition grouping**:

```bash
python -m matdecision.prepare \
  --format matbench \
  --source data/raw/matbench/matbench_mp_is_metal.json.gz \
  --task configs/tasks/mb_mp_is_metal.json \
  --output artifacts/datasets/mb_mp_is_metal/fold0
```

Note: this default split is custom_group_holdout, **not the official Matbench five folds**. Formal comparisons must provide a fixed version of the official `matbench_v0.1_validation.json` and add:

```text
--official-splits PATH_TO_OFFICIAL_VALIDATION_JSON
--fold 0
--expected-sha256 SOURCE_HASH_FROM_DATA_MANIFEST
--group-mode structure-match
```

The program reads the official train/test IDs, keeps the external test set unchanged, and carves val/cal out of the official train set by group. Material IDs are generated following the original row order and zero-padding rules of the official Matbench loader. StructureMatcher uses ltol=0.2, stol=0.3, angle_tol=5, with primitive-cell reduction and scale matching; the parameters are written to the audit. If an identified duplicate structure spans official outer folds, the program raises an error; you must not move official test samples yourself and then continue to call the results official. The default composition grouping is more conservative and can be used for composition-generalisation experiments, but it is not equivalent to the official protocol. Structure-matching cost should be counted as preparation cost; matched groups are also not a mathematical proof over all possible structural equivalence relations.

The new JARVIS snapshot supports `jv_opt_gap_zero` and `jv_mbj_gap_bins`:

```bash
python -m matdecision.prepare \
  --format jarvis --source data/raw/jarvis/jdft_3d-9-24-2025.json.zip \
  --task configs/tasks/jv_mbj_gap_bins.json \
  --output artifacts/datasets/jv_mbj_gap_bins
```

Missing, non-finite and negative band gaps are listed as excluded; zero band gap is kept as a separate class, and the 1/3 eV boundaries do not overlap. **Automatic import of the historical official JARVIS classification labels and their matching structure versions is still not implemented**: the current snapshot importer explicitly rejects official mode. Only after the historical structures / IDs / labels have been checked can an official dataset following the same JSONL + split contract be provided; re-thresholding the snapshot must not be used as a substitute for the original official labels.

Graphs use all periodic neighbours within the cutoff, including non-zero periodic self-images; there is no neighbour truncation that depends on atom index order. Exceeding the per-graph / per-batch node or edge budget raises an error. Existing NPZ graph caches are not yet reused directly, to avoid mixing in unverified neighbour protocols.

## Training order and commands

Run all commands from the repository root. Paths in configs are relative to the current directory; when moving to another machine, first adjust `data_dir` and the checkpoint paths. output must be a new directory; existing results will not be overwritten.

```bash
# Stage A: pure decision model (default single-GPU LoRA)
python -m matdecision.train --config configs/experiments/d1_pure_decision.yaml --output outputs/d1
# Standalone GNN on the same split
python -m matdecision.train --config configs/experiments/b2_cgtnet.yaml --output outputs/b2
# Run fusion after the previous two have finished
python -m matdecision.train --config configs/experiments/f1_concat.yaml --output outputs/f1
python -m matdecision.train --config configs/experiments/f2_graph_tokens.yaml --output outputs/f2
```

The default training entry point is single-process, single-device, and never submits jobs automatically. When first connecting real weights, copy the config and set `train.max_steps` to e.g. 2/200 to check a complete optimizer step and GPU memory first; outputs of these trial runs must not be passed off as converged results. `epochs: 0` saves the zero-shot model without optimising on train labels. train.batch_size is the number of materials; accumulated gradients are normalised by the actual number of samples, including a final incomplete batch.

F1/F2 point to `outputs/b2/best.pt` and `outputs/d1/best.pt`. Mismatches in model dimensions, GNN cutoff, task or split raise an error. For five folds / multiple seeds, prepare separate data directories and configs, and point the two source checkpoints to the corresponding runs; this version does not automatically batch-submit five-fold jobs.

Artifacts: best.pt, run.json, history.json, first_step_gradients.json, training_profile.json. run.json records the config, class order, trainable parameter names, code revision, dirty status, source-content hash, data / split hashes and the environment. The training profile records training + validation + saving time, the number of optimizer steps, and the actual peak GPU allocated/reserved memory; it excludes weight loading, final calibration and testing.

## Final evaluation, new-material prediction and speed

```bash
# Run after the configuration is fixed; do not repeatedly select hyperparameters based on test
python -m matdecision.evaluate --checkpoint outputs/d1/best.pt --device cuda:0 --output outputs/d1-evaluation
# Run the other models the same way, each with its own checkpoint/output directory
python -m matdecision.predict --checkpoint outputs/d1/best.pt \
  --calibration outputs/d1-evaluation/calibration.json \
  --input new_materials.jsonl --output outputs/new_predictions.jsonl --device cuda:0
python -m matdecision.benchmark --checkpoint outputs/d1/best.pt \
  --device cuda:0 --samples 1000 --output outputs/d1-latency.json
```

The evaluate temperature is fitted on cal only and is bound to the checkpoint SHA-256. Brier is the mean over samples of the per-sample sum of squared errors across all classes; for binary classification its value is twice the single-column positive-class Brier. ECE uses 15 equal-width confidence bins. The per-sample output fields of evaluate and predict have the same meaning: `probabilities` are the raw probabilities, `calibrated_probabilities` are the calibrated probabilities, and `prediction` is the class with the highest calibrated probability. The reported entropy / 1−max(p) are only classification uncertainty scores still to be validated; they are not regression error bars, and they do not decompose epistemic/aleatoric uncertainty.

benchmark measures batch=1, covering text generation, tokenisation, graph construction, the model forward pass and transferring probabilities back to the CPU; after warm-up it times different test samples, synchronises CUDA, and reports p50/p95 and throughput. It requires at least the specified number of distinct samples and does not repeat one material to reach 1000. There is currently no comparison against a cached pipeline, nor a same-machine comparison with a dedicated GNN ensemble / MatterChat, so it cannot be claimed to be faster than them.

## Local verification and items not yet verified

```bash
python -m pytest -q
python scripts/smoke_pipeline.py --output artifacts/smoke
```

The smoke test uses artificial crystals and a `tiny_test` random backbone and only verifies the program; the synthetic labels and groups are deliberately assigned for testing and do not represent real structure deduplication or a scientific data split. It runs pure/gnn/f1/f2 in turn, loads checkpoints from the same split, reloads for evaluation and performs standalone calibration. The metrics of these random models must not be aggregated into research results.

Tests cover label boundaries, known group leakage, preservation of the official test set, the input whitelist, periodic self-images, padding, probability normalisation, F2 gradients passing through the frozen backbone, rotation / periodic translation / atom permutation / equivalent supercells, save and reload, temperature fitting and metric definitions. In addition, the real Qwen3.5 hybrid-attention classes from Transformers with a tiny random config are used to verify LoRA, padding and input-embedding gradients, without downloading the 1.88B weights.

Supplementary Slurm tests have verified loading of the real weights / tokenizer, BF16 and the reference CUDA compute path, as well as complete training steps, save and restore, calibration and training GPU memory on a small real subset. Still to be verified: value-by-value alignment with the upstream interface, optimised kernels, a full audit of the real data, 24 GiB cards, long-input / large-graph stress, convergence quality, five folds / multiple seeds, sensitivity to prompt / candidate order, cross-task overlap, and the validity of calibration under external distributions. This version has no implementation of Laya/Kev, ALIGNN/CGCNN/AtomNet, LightGBM, conformal prediction or regression; these remain baselines and extensions in the follow-up research plan.

## Upstream references

- [THIS/THAT prompt, pinned source revision](https://github.com/FLock-io/this-that-model/blob/6af11c63c8bb260aa4bed2b7717f33f25decd16e/thisthat/prompt.py): single-question state_first format; this implementation instead raises an explicit error when the length is exceeded.
- [THIS/THAT torch backend, same revision](https://github.com/FLock-io/this-that-model/blob/6af11c63c8bb260aa4bed2b7717f33f25decd16e/thisthat/backends/torch_backend.py): answer-position hidden state multiplied by candidate output weights; this implementation keeps Tensor gradients.
- [Pinned weight config](https://huggingface.co/flock-io/this-that-model-1.0/blob/3d927195c4f9845efe66c5715883a7a0f42b1239/config.json): Qwen3.5 hybrid backbone and config identity.
- [Matbench data_ops](https://github.com/materialsproject/matbench/blob/main/matbench/data_ops.py): original row order and format of the official IDs. At runtime the SHA-256 of the official validation file is recorded separately.

The upstream THIS/THAT code / weights are used under their MIT licence; the CGTNet reference code follows the source licences and manifest inside vendor. The scope of third-party licences has not been altered.

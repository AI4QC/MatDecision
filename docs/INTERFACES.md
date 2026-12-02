English | [中文](INTERFACES.zh-CN.md)

# Interfaces, Extensions and Compatibility Conventions

This round moves model- and task-specific decisions into component implementations. Training, evaluation, prediction and timing call components through public interfaces; new implementations are plugged in via registries, without adding model-name branches to the main loop. The current public interface API is 1, the config schema is 2, and the checkpoint write format is 2.

## Extension boundaries

Public base classes and protocols live in `src/matdecision/core/interfaces.py`; registries live in `core/registry.py`. Built-in implementations are assembled only in `builtins.py`. Registering an implementation under an existing name raises an error rather than silently overwriting it.

| Extension point | Contract / registry | Implementation responsibilities |
|---|---|---|
| Full model | `Predictor` / `MODELS` | forward, input processors, optional component bindings and optimizer parameter groups |
| Decision backbone | `DecisionEncoder` / `DECISION_ENCODERS` | tokenize, hidden, score, hidden_size; not required to expose tokenizer/backbone attributes |
| Graph backbone | `GraphEncoder` / `GRAPH_ENCODERS` | returns node features `[N,D]` and graph features `[B,D]` |
| Fusion | `FusionStrategy` / `FUSIONS` | initialise the fusion module, forward, declare graph inputs and context length |
| Text representation | `Representation` / `REPRESENTATIONS` | convert a single sample to a string, representation version |
| Graph construction | `GraphBuilder` / `GRAPH_BUILDERS` | convert a list of samples to a graph object, builder version |
| Input batching | `InputProcessor` | mapping from model-declared fields to processors; must not overwrite ids/labels |
| Learning task | `TaskAdapter` / `TASKS` | labels, output dimension, target encoding, loss, post-processing, metrics, prediction records |
| Dataset | `DatasetProvider` / `DATASETS` | provide train/val/cal/test, task, content and split fingerprints |
| Raw data import | `SourceImporter` / `SOURCES` | convert raw records to unified rows, declare whether official splits are supported |
| Grouping / splitting | `GROUPERS` / `SPLITTERS` | leakage-preventing grouping, generate splits; public validation still runs |
| Calibration | `Calibrator` / `CALIBRATORS` | fit, transform, state saving and restoring |
| Optimizer / learning-rate schedule | `OPTIMIZERS` / `SCHEDULES` | build an optimizer from parameter groups and config; schedules provide step(index) |
| Checkpoint storage | `CheckpointStore` / `CHECKPOINT_STORES` | read/write; the default PyTorch backend replaces files atomically |

Factory signatures are defined by `builtins.py`: models `(config, task_adapter)`; decision encoders `(config, classes)`; graph encoders, graph builders, representations and calibrators `(config)`; tasks `(task_spec)`; datasets, importers and stores `()`; optimizers `(parameter_groups, train_settings)`; learning-rate schedules `(optimizer, total_steps, train_settings)`. Groupers modify rows; splitters take rows and seed (official splits additionally receive specification).

## Numerical and data contracts

- Models return a finite `Tensor[B, task.output_dim]`. Classification outputs are logits; other semantics are defined by the task adapter.
- `targets(rows)` is responsible for label encoding. `infer()` returns a list of already-encoded labels; the validation loss does not encode them again.
- `loss(..., reduction="sum")` must return the sum of per-sample losses; the default mean must correspond to the per-sample mean. Multi-output tasks should first aggregate within each sample, so that gradient accumulation is correctly normalised by the number of samples.
- Every data provider must supply four non-empty, mutually exclusive and complete splits, plus group, per-row content hashes, split_hash and task_hash. The public pipeline validates splits and labels; custom providers are responsible for the authenticity of content fingerprints and for validating their own input fields.
- The default JSONL provider still checks material composition/structure. Custom numeric or other modalities can supply their own DatasetProvider.
- Graph encoders are responsible for satisfying the invariances they declare. The built-in F2 additionally requires graph objects to expose a node-to-sample `batch` index. Custom graph objects should implement `.to(device)`; generic containers can be handled by recursive device transfer.
- Optimizer parameter groups must cover all trainable parameters exactly once, with no duplicates or omissions. The model is responsible for partitioning parameter groups; the optimizer factory is responsible for the algorithm.

## Local plugins

A plugin declares `MATDECISION_API_VERSION = 1` and registers its implementations. Training configs load it explicitly via `plugins: [your_package.extension]`; evaluation, prediction and timing load it explicitly via `--plugin your_package.extension`. A plugin must be a user-trusted module that is installed or on the Python search path; importing it executes Python code.

For a complete example see `examples/extension_demo.py`: a standalone NumericPredictor, NumericRegression and NumericDataset plugged into the same training and evaluation pipeline. `tests/test_interfaces.py` constructs samples and actually trains, saves, loads and evaluates; there are also integration tests for a standalone decision encoder, a non-PyG graph object, SGD, and custom calibrator and store implementations. The numeric regression example only verifies the extension mechanism; it does not represent a completed materials-property regression model or a formal research evaluation.

Key fields of the example config:

```yaml
schema_version: 2
plugins: [examples.extension_demo]
mode: example_numeric
dataset:
  provider: example_numeric_jsonl
data_dir: /path/to/numeric_dataset
feature_dim: 2
device: cpu
train:
  epochs: 2
  batch_size: 4
  lr: 0.01
```

The corresponding task.json uses `{"id":"numeric","target_kind":"example_regression"}`; each line of rows.jsonl contains a string id, group, features of two numbers, and a continuous label; split.json still uses train/val/cal/test. Run from the repository root:

```bash
python -m matdecision.train --config extension.yaml --output outputs/extension
python -m matdecision.evaluate --checkpoint outputs/extension/best.pt --plugin examples.extension_demo --output outputs/extension-eval
```

## Compatibility boundaries

- Old configs (no schema_version, or schema 1) automatically get default selectors filled in and are normalised to schema 2; the old modes pure/gnn/f1/f2 and CLI arguments remain available.
- The runtime's checkpoint helper-function exports, the MaterialDecision construction entry point, the original weight parameter paths, freeze_decision and the original classification prediction fields are retained.
- Old checkpoint v1 can be read; new writes use v2, recording the registry names and API versions of the components actually used. Unrecognised future versions or inconsistent component versions raise an explicit error.
- New calibration files store the calibrator name, version and state; old temperature scalar files can still be read, and the default classification report keeps the temperature field.
- The plugins field in a checkpoint does not trigger module imports; the caller must load them explicitly. For custom stores, specify `--checkpoint-store` explicitly when reading.
- `ComponentBinding` declares the warm-start source, whether it is required, the component config and representation matching rules; components declare their own portable_keys. Missing required parameters or mismatched data splits raise an error. External frozen pretrained weights are still restored from a fixed revision and are not duplicated into the checkpoint.
- Compatibility here is a commitment for the tested interfaces and formats; it does not guarantee numerically identical results after arbitrary future third-party library upgrades. Implementations that break a contract should bump the registry API version and provide a migration; do not reuse an old version number to hide changes.

The entry point for real-weight compatibility checks is `scripts/validate_checkpoint_compatibility.py`, with the Slurm wrapper `scripts/slurm/checkpoint_compatibility.sbatch`. Each model uses 1 GPU on its own, compares against the old predictions, then runs a v1 → v2 save/load comparison; old outputs are not overwritten.

## Deterministic numerics policy (2026-10-03)

The unified entry points now enable `numerics.deterministic: true` by default; old configs and old checkpoints that lack this field also use this default. The policy is applied at training initialisation and in build_model (including checkpoint restoration): it uses PyTorch deterministic algorithms, forbids the warn-only fallback, disables TF32/cuDNN benchmark, and requires `CUBLAS_WORKSPACE_CONFIG=:4096:8` or `:16:8`. The Slurm wrappers set this environment variable before the process starts; unsupported deterministic operators raise an explicit error. The training run.json records the actual numerics settings.

This is a **process-level** execution policy, not a model parameter; a caller switching it within the same process affects subsequent PyTorch operations. Explicitly setting it to false lifts the deterministic-algorithm requirement, but does not automatically revert other backend settings already applied, and does not guarantee consistent results across runs. New plugins must also follow this convention; if a different numerics policy is needed, use a separate process. Bitwise consistency across hardware and PyTorch/CUDA versions is outside the scope of this commitment. Deterministic kernels may affect speed; performance needs to be re-measured.

Reason: the original CGTNet's CUDA scatter-add has reduction-order fluctuations; tiny FP32 differences, after being projected by the F2 connector and cast to BF16, can change the final logits significantly. This is reproducible even with consecutive inference runs of the same old code and old checkpoint, so a single historical random output cannot serve as a bitwise-stable reference. No changes were made to vendor source code, data, weights, labels, representations, graph edges or tolerances.

Two modes of compatibility check:

```bash
# Strict comparison against existing historical predictions; a mismatch still fails.
python scripts/validate_checkpoint_compatibility.py --source outputs/old-run --output outputs/check-history

# Run, in isolation, the old source code whose hash matches the checkpoint's training-source hash, then do a fair deterministic comparison.
python scripts/validate_checkpoint_compatibility.py --source outputs/old-run --output outputs/check-source --legacy-root /path/to/archived-repository
```

The second mode does not modify the old source code or historical predictions; it reads the original model code in a separate process and applies only the same numerics policy. Validation includes: hash equality of the actual input batches (tokens, graph edges, labels, etc.) between the original and new versions, exact agreement of repeated inference on each side, a strict error check on original vs. new logits, a v1→v2 reload, and SHA-256 equality of input files before and after the run. Tolerances remain rtol=1e-4, atol=1e-5. Historical prediction deviations are saved separately in `historical_predictions`; earlier failures are not rewritten as passes; `passed` applies only to the oracle and check scope declared in the report.

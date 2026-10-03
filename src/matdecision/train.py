"""Single-process training. No scheduler submission or implicit multi-GPU launch."""

from __future__ import annotations
import argparse
import importlib.metadata
import math
from pathlib import Path
import subprocess
import time
import torch
from matdecision.core.config import normalize_config, task_adapter
from matdecision.optimization import make_optimizer, make_schedule
from matdecision.numerics import configure_numerics, numerical_state
from matdecision.io import write_json, digest, file_hash
from matdecision.runtime import (
    seed_everything,
    load_config,
    load_dataset,
    build_model,
    loader,
    to_device,
    save_checkpoint,
    load_checkpoint,
    infer,
    sync,
)


def run(config, output):
    config = normalize_config(config, import_plugins=True)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite run: {output}")
    configure_numerics(config)
    seed_everything(config.get("seed", 17))
    torch.set_num_threads(config.get("cpu_threads", 2))
    device = config.get("device", "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    partitions, task, metadata = load_dataset(config)
    objective = task_adapter(task)
    model = build_model(config, task, metadata).to(device)
    settings = config.get("train", {})
    epochs, accumulation = settings.get("epochs", 5), settings.get("accumulation", 1)
    if settings.get("max_steps") is not None and settings["max_steps"] < 1:
        raise ValueError("max_steps must be positive")
    if epochs < 0 or accumulation < 1 or settings.get("batch_size", 2) < 1:
        raise ValueError("Invalid training schedule")
    params = [p for p in model.parameters() if p.requires_grad]
    if epochs and not params:
        raise ValueError(
            "No trainable parameters; enable LoRA or use epochs: 0 for zero-shot"
        )
    output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True
            ).strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision, dirty = None, None
    source_hash = digest(
        {
            str(p.relative_to(root)): file_hash(p)
            for p in sorted((root / "src").rglob("*.py"))
        }
    )
    metadata.update(
        code_revision=revision,
        working_tree_dirty=dirty,
        source_hash=source_hash,
        vendor_manifest_sha256=file_hash(root / "vendor/cgtnet/source_manifest.json"),
    )
    write_json(
        output / "run.json",
        dict(
            config=config,
            task=task,
            metadata=metadata,
            trainable_parameters=sum(p.numel() for p in params),
            trainable_names=[n for n, p in model.named_parameters() if p.requires_grad],
            total_parameters=sum(p.numel() for p in model.parameters()),
            hardware=dict(
                device=device,
                gpu=torch.cuda.get_device_name(device)
                if str(device).startswith("cuda")
                else None,
            ),
            packages={
                n: importlib.metadata.version(n)
                for n in [
                    "torch",
                    "numpy",
                    "scikit-learn",
                    "pymatgen",
                    "torch-geometric",
                ]
            },
            test_only=model.test_only,
            numerics=numerical_state(),
        ),
    )
    train_loader = loader(partitions["train"], model, config, task, shuffle=True)
    val_loader = loader(partitions["val"], model, config, task)
    best, stalled, history, steps = float("inf"), 0, [], 0
    first_step_gradients = None
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    start = time.perf_counter()
    if epochs == 0:
        save_checkpoint(output / "best.pt", model, config, task, metadata, epoch=-1)
    else:
        optimizer = make_optimizer(model, settings)
        total_steps = epochs * math.ceil(len(train_loader) / accumulation)
        total_steps = min(total_steps, settings.get("max_steps", total_steps))
        schedule = make_schedule(optimizer, total_steps, settings)
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            train_loss, examples, accumulated = 0.0, 0, 0
            for index, batch in enumerate(train_loader):
                batch = to_device(batch, device)
                loss = objective.loss(model(batch), batch["labels"], reduction="sum")
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                loss.backward()
                count = len(batch["ids"])
                train_loss += loss.detach().item()
                examples += count
                accumulated += count
                if (index + 1) % accumulation == 0 or index + 1 == len(train_loader):
                    for param in params:
                        if param.grad is not None:
                            param.grad.div_(accumulated)
                    if steps == 0:
                        first_step_gradients = {}
                        for name, parameter in model.named_parameters():
                            if parameter.requires_grad:
                                gradient = parameter.grad
                                first_step_gradients[name] = dict(
                                    present=gradient is not None,
                                    finite=bool(torch.isfinite(gradient).all())
                                    if gradient is not None
                                    else None,
                                    norm=float(gradient.float().norm())
                                    if gradient is not None
                                    else None,
                                )
                        write_json(
                            output / "first_step_gradients.json", first_step_gradients
                        )
                    norm = torch.nn.utils.clip_grad_norm_(
                        params, settings.get("clip_norm", 1.0), error_if_nonfinite=True
                    )
                    if steps == 0 and (not torch.isfinite(norm) or norm == 0):
                        raise RuntimeError("No finite nonzero training gradient")
                    schedule.step(steps)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accumulated = 0
                    steps += 1
                    if settings.get("max_steps") and steps >= settings["max_steps"]:
                        break
            _, y, z = infer(model, val_loader, device)
            # infer returns already-encoded targets; do not encode vector targets twice.
            validation_targets = torch.as_tensor(y)
            validation_loss = objective.loss(torch.tensor(z), validation_targets).item()
            entry = dict(
                epoch=epoch,
                train_loss=train_loss / examples,
                val_loss=validation_loss,
                optimizer_steps=steps,
            )
            entry.update(
                {
                    f"train_{objective.loss_name}": train_loss / examples,
                    f"val_{objective.loss_name}": validation_loss,
                }
            )
            history.append(entry)
            write_json(output / "history.json", history)
            print(history[-1], flush=True)
            if validation_loss < best:
                best, stalled = validation_loss, 0
                save_checkpoint(
                    output / "best.pt", model, config, task, metadata, epoch=epoch
                )
            else:
                stalled += 1
            if stalled >= settings.get("patience", 2) or (
                settings.get("max_steps") and steps >= settings["max_steps"]
            ):
                break
    sync(device)
    elapsed = time.perf_counter() - start
    write_json(
        output / "training_profile.json",
        dict(
            elapsed_seconds=elapsed,
            scope="training, validation and checkpoint writes; excludes model loading and final calibration/test",
            optimizer_steps=steps,
            gpu_hours=elapsed / 3600 if str(device).startswith("cuda") else None,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
            if str(device).startswith("cuda")
            else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device)
            if str(device).startswith("cuda")
            else None,
        ),
    )
    # Reload is exercised before handoff; final calibration/test are separate explicit commands.
    del model, params
    if epochs:
        del optimizer, schedule
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    restored, saved = load_checkpoint(
        output / "best.pt", device, store=config["checkpoint"]["store"]
    )
    return restored, saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    run(load_config(args.config), args.output)


if __name__ == "__main__":
    main()

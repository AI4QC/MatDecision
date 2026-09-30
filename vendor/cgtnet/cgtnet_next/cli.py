"""Command-line interface for CGTNet model inspection, training and evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from .experiment import ModelConfig, build_model, evaluate_checkpoint, run_training
from .training import TrainingConfig


def _selection_cohorts(
    values: Sequence[str] | None,
) -> tuple[tuple[str, ...], ...] | None:
    if values is None:
        return None
    cohorts: list[tuple[str, ...]] = []
    for value in values:
        tasks = tuple(part.strip() for part in value.split(",") if part.strip())
        if not tasks:
            raise ValueError("selection cohorts cannot be empty")
        cohorts.append(tasks)
    return tuple(cohorts)


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--variant", required=True, choices=("comp", "r", "e", "x"))
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-radial", type=int, default=32)
    parser.add_argument("--cutoff", type=float, default=6.0)
    parser.add_argument("--ffn-multiplier", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--composition-residual",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-atomic-number", type=int, default=118)
    parser.add_argument("--vector-dim", type=int, default=32)
    parser.add_argument("--layer-scale-init", type=float, default=1e-2)
    parser.add_argument("--vector-layer-scale-init", type=float, default=1e-2)
    parser.add_argument("--equivariant-fusion-init", type=float, default=0.0)
    parser.add_argument(
        "--radial-conditioning",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--task-adapter-dim", type=int, default=0)


def _model_config(args: argparse.Namespace) -> ModelConfig:
    return ModelConfig(
        variant=args.variant,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_radial=args.num_radial,
        cutoff=args.cutoff,
        ffn_multiplier=args.ffn_multiplier,
        dropout=args.dropout,
        composition_residual=args.composition_residual,
        max_atomic_number=args.max_atomic_number,
        vector_dim=args.vector_dim,
        layer_scale_init=args.layer_scale_init,
        vector_layer_scale_init=args.vector_layer_scale_init,
        equivariant_fusion_init=args.equivariant_fusion_init,
        radial_conditioning=args.radial_conditioning,
        task_adapter_dim=args.task_adapter_dim,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cgtnet-next",
        description="Reproducible CGTNet-Comp/R/E/X benchmark runner",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    info = commands.add_parser("model-info", help="print resolved model metadata")
    _add_model_arguments(info)
    info.add_argument("--num-tasks", type=int, required=True)

    train = commands.add_parser("train", help="fit using train and val only")
    train.add_argument("--samples", type=Path, required=True)
    train.add_argument("--graphs", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--task-id", action="append", dest="task_ids")
    _add_model_arguments(train)
    train.add_argument("--max-epochs", type=int, default=300)
    train.add_argument("--min-epochs", type=int, default=1)
    train.add_argument("--patience", type=int, default=30)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--weight-decay", type=float, default=1e-5)
    train.add_argument("--huber-delta", type=float, default=1.0)
    train.add_argument("--min-delta", type=float, default=0.0)
    train.add_argument("--max-grad-norm", type=float, default=5.0)
    train.add_argument("--max-graphs", type=int, default=32)
    train.add_argument("--max-edges", type=int, default=120_000)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--device", default="auto")
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--lr-reduce-patience", type=int, default=5)
    train.add_argument("--lr-reduce-factor", type=float, default=0.5)
    train.add_argument("--min-learning-rate", type=float, default=1e-6)
    train.add_argument(
        "--selection-cohort",
        action="append",
        dest="selection_cohorts",
        help="comma-separated task ids; repeat once per independent evidence cohort",
    )

    evaluate = commands.add_parser(
        "evaluate", help="evaluate a frozen checkpoint on val or test"
    )
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--samples", type=Path, required=True)
    evaluate.add_argument("--graphs", type=Path, required=True)
    evaluate.add_argument("--split", choices=("val", "test"), required=True)
    evaluate.add_argument("--metrics-out", type=Path, required=True)
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--max-graphs", type=int, default=32)
    evaluate.add_argument("--max-edges", type=int, default=120_000)
    evaluate.add_argument("--num-workers", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "model-info":
        config = _model_config(args)
        model = build_model(config, args.num_tasks)
        payload = {
            "variant": config.variant,
            "model_class": type(model).__name__,
            "num_tasks": args.num_tasks,
            "trainable_parameters": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            "model": asdict(config),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    if args.command == "train":
        training_config = TrainingConfig(
            max_epochs=args.max_epochs,
            min_epochs=args.min_epochs,
            patience=args.patience,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            huber_delta=args.huber_delta,
            min_delta=args.min_delta,
            max_grad_norm=args.max_grad_norm,
            max_graphs=args.max_graphs,
            max_edges=args.max_edges,
            num_workers=args.num_workers,
            device=args.device,
            seed=args.seed,
            selection_cohorts=_selection_cohorts(args.selection_cohorts),
            lr_reduce_patience=args.lr_reduce_patience,
            lr_reduce_factor=args.lr_reduce_factor,
            min_learning_rate=args.min_learning_rate,
        )
        result = run_training(
            samples_path=args.samples,
            graphs_path=args.graphs,
            output_dir=args.output_dir,
            model_config=_model_config(args),
            training_config=training_config,
            task_ids=args.task_ids,
        )
        print(
            json.dumps(
                {
                    "output_dir": str(result.output_dir),
                    "checkpoint": str(result.checkpoint_path),
                    "best_epoch": result.training_result.best_epoch,
                    "best_val_loss": result.training_result.best_val_loss,
                    "best_selection_score": result.training_result.best_selection_score,
                    "val_metrics": result.val_metrics,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "evaluate":
        metrics = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            samples_path=args.samples,
            graphs_path=args.graphs,
            split=args.split,
            metrics_path=args.metrics_out,
            device=args.device,
            max_graphs=args.max_graphs,
            max_edges=args.max_edges,
            num_workers=args.num_workers,
        )
        print(json.dumps(metrics, indent=2, sort_keys=True))
        return 0
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

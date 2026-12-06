#!/usr/bin/env bash
#SBATCH --job-name=qwen-f1-control
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=artifacts/slurm/%x-%j.out
#SBATCH --error=artifacts/slurm/%x-%j.err
# Qwen classifier + GNN F1 control. Usage: sbatch qwen_f1_train.sbatch CONFIG_NAME
# Configs come from scripts/controls/build_qwen_f1_configs.py.
# Requires MATDECISION_CONTROLS_ROOT (output root); ALIGNN runs also need the ALIGNN/DGL stack on PYTHONPATH.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
name=${1:?config name required}
outroot="${MATDECISION_CONTROLS_ROOT:?set MATDECISION_CONTROLS_ROOT}/qwen-f1"
export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/triton-${USER}-${SLURM_JOB_ID}"
mkdir -p "$TRITON_CACHE_DIR"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export DGLBACKEND=pytorch
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled CUBLAS_WORKSPACE_CONFIG=:4096:8

.venv-gpu/bin/python scripts/controls/verify_qwen_f1_parents.py "$outroot/configs/$name.json"
.venv-gpu/bin/python scripts/experiments/run_full.py \
  --config "$outroot/configs/$name.json" \
  --output "$outroot/outputs/$name" \
  --benchmark-samples 1000 \
  --checkpoint-interval-seconds 3600 \
  --resume-auto

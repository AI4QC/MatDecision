#!/usr/bin/env bash
#SBATCH --job-name=open-gen-control
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=artifacts/slurm/%x-%j.out
#SBATCH --error=artifacts/slurm/%x-%j.err
# Open-ended generation control. Usage: sbatch open_generation_eval.sbatch TASK MODE SEED
# Requires MATDECISION_PHASE3_ROOT (Phase 3 raw-data copy) and MATDECISION_CONTROLS_ROOT (output root).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
task=${1:?task required}
mode=${2:?mode required}
seed=${3:?seed required}
outroot="${MATDECISION_CONTROLS_ROOT:?set MATDECISION_CONTROLS_ROOT}/open-gen"
: "${MATDECISION_PHASE3_ROOT:?set MATDECISION_PHASE3_ROOT}"
export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/triton-${USER}-${SLURM_JOB_ID}"
mkdir -p "$TRITON_CACHE_DIR"
export PYTHONPATH="$PWD/src:$PWD" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled CUBLAS_WORKSPACE_CONFIG=:4096:8

.venv-gpu/bin/python -u scripts/controls/run_open_generation_control.py \
  --task "$task" \
  --mode "$mode" \
  --seed "$seed" \
  --output "$outroot/outputs/${task}-${mode}-seed${seed}"

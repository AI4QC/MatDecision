#!/usr/bin/env bash
#SBATCH --job-name=matdecision-api
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=artifacts/slurm/%x-%j.out
#SBATCH --error=artifacts/slurm/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source_run="${1:?source required}"
output_run="${2:?output required}"
shift 2
.venv-gpu/bin/python -u scripts/validate_checkpoint_compatibility.py --source "$source_run" --output "$output_run" "$@"

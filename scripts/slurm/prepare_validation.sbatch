#!/usr/bin/env bash
#SBATCH --job-name=matdecision-prepare
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=12
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/slurm/%x-%j.out
#SBATCH --error=artifacts/slurm/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=2
.venv/bin/python -u scripts/prepare_slurm_smoke.py --output "${1:?output required}"

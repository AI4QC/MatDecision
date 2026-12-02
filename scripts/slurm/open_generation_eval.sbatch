#!/bin/bash
#SBATCH --job-name=open-gen-control
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=0
#SBATCH --output=/HOME/shared/matdicision/phase3/reviewer-controls-20261202/logs/%x-%j.out
#SBATCH --error=/HOME/shared/matdicision/phase3/reviewer-controls-20261202/logs/%x-%j.err
set -euo pipefail
source /etc/profile.d/lmod.sh
module use /opt/modulefiles/x86_64
module load compiler/gcc/13.2
saved_ld_library_path=${LD_LIBRARY_PATH:-}
module load nvidia/nvhpc/25.1
export LD_LIBRARY_PATH="$saved_ld_library_path"
export CC=/opt/apps/x86_64/gcc/13.2/bin/gcc
export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/triton-${USER}-${SLURM_JOB_ID}"
mkdir -p "$TRITON_CACHE_DIR"

task=$1
mode=$2
seed=$3
root=/HOME/shared/matdicision/phase3/geometry-comparison-20261101-hk
outroot=/HOME/shared/matdicision/phase3/reviewer-controls-20261202/open-gen
export CPATH=$root/acceleration/conda-py312/include/python3.12:${CPATH:-}
cd "$root/gpu-runtime-atomnet"
export PYTHONPATH="$PWD/src:$PWD" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HOME=/HOME/sshusers/ting-hiuyu/matdecision/releases/20261021-05dd487/artifacts/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled CUBLAS_WORKSPACE_CONFIG=:4096:8

$root/acceleration/conda-py312/bin/python /HOME/shared/matdicision/phase3/reviewer-controls-20261202/scripts/run_open_gen_control.py \
  --task "$task" \
  --mode "$mode" \
  --seed "$seed" \
  --output "$outroot/outputs/${task}-${mode}-seed${seed}"

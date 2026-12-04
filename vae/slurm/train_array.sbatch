#!/bin/bash
# Train and encode: 3 arms x 5 seeds = 15 array tasks. Task i runs arm ARMS[i / 5] with seed i % 5.
# Submit from the vae_retrain folder on IDUN:
#   mkdir -p runs.ign/logs && sbatch slurm/train_array.sbatch
# Timing test (2 full epochs, one task per arm, on the 20-minute P100 partition):
#   sbatch --partition=short --constraint=p100 --time=00:20:00 --array=0,5 \
#          --export=ALL,OUT_ROOT=runs.ign/test_idun,MAX_EPOCHS=2 slurm/train_array.sbatch
#SBATCH --job-name=vae_retrain
#SBATCH --account=share-ie-idi
#SBATCH --partition=GPUQ
#SBATCH --gres=gpu:1
#SBATCH --constraint=v100|a100|h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-14
#SBATCH --output=runs.ign/logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

ARMS=(paper repo paper_literal)
ARM=${ARMS[$((SLURM_ARRAY_TASK_ID / 5))]}
SEED=$((SLURM_ARRAY_TASK_ID % 5))
OUT_ROOT=${OUT_ROOT:-runs.ign}
EXTRA=()
if [ -n "${MAX_EPOCHS:-}" ]; then EXTRA+=(--max-epochs "$MAX_EPOCHS"); fi

# Deterministic cuBLAS kernels; the authors' Trainer runs with deterministic="warn".
export CUBLAS_WORKSPACE_CONFIG=:4096:8

module purge
echo "task $SLURM_ARRAY_TASK_ID: arm=$ARM seed=$SEED host=$(hostname) start=$(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
env/bin/python scripts/train_encode.py --arm "$ARM" --seed "$SEED" \
    --out "$OUT_ROOT/$ARM/seed$SEED" ${EXTRA[@]+"${EXTRA[@]}"}
echo "end=$(date -Is)"

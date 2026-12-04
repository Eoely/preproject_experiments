#!/bin/bash
# Runs eps_rho_grid.ipynb on one IDUN GPU. From fugw/:
#
#   sbatch grid.sbatch <run-name> [papermill arguments]
#   e.g. sbatch grid.sbatch fsaverage5_pial -p MESH fsaverage5
#
# The executed notebook goes to runs/<run-name>.ipynb. The notebook writes its numbers to results/ one fit at a
# time and skips fits already there, so resubmitting a run that stopped finishes the rest.
#SBATCH --job-name=fugw-grid
#SBATCH --account=share-ie-idi
#SBATCH --partition=GPUQ
#SBATCH --gres=gpu:1
# P100s are left out because they are much slower; fsaverage5 needs about 6 GB, so any of these fits. V100s need
# the CUDA 12 torch from the README: the default CUDA 13 build has no kernels for them.
#SBATCH --constraint="v100|a100|h100|h200"
# Two cores are enough (the fits run on the GPU, the geodesics on one core) and fit into the gaps on busy GPU nodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
RUN=$1
shift

module purge
module load Python/3.13.5-GCCcore-14.3.0
source ../.venv/bin/activate  # the venv is shared by every experiment folder

echo "job $SLURM_JOB_ID on $(hostname), run $RUN, papermill arguments: $*"
echo "code $(git rev-parse --short HEAD), uncommitted changes:"
git status --short
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
pip freeze
# Fails here, before the geodesics, if torch can't see the GPU (it would quietly fit on the CPU for days)
# or has no kernels for it
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; torch.ones(1, device='cuda').sum().item()"

mkdir -p runs
papermill eps_rho_grid.ipynb "runs/$RUN.ipynb" "$@"

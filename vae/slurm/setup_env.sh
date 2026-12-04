#!/bin/bash
# Create the training environment on IDUN (run once, on a login node, from the vae_retrain
# folder). Installing packages is file management, not computation, so the login node is fine.
# Following the IDUN Anaconda docs: use the module, create the env with --prefix, and do not
# run `conda init`. We call the env's python by path instead of activating it.
set -euo pipefail
ENV="${ENV:-$PWD/env}"
module purge
module load Anaconda3/2024.02-1
if [ ! -x "$ENV/bin/python" ]; then
  conda create --yes --override-channels -c conda-forge --prefix "$ENV" python=3.12
fi
"$ENV/bin/python" -m pip install --no-cache-dir -r slurm/requirements-train.txt
"$ENV/bin/python" -c "import torch, lightning, skorch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'lightning', lightning.__version__)"

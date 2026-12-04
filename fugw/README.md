# fugw: FUGW on a shuffled copy of the same mesh

Tests of FUGW ([Thual et al. 2022](https://arxiv.org/abs/2206.09398)) on fsaverage meshes, where
the right answer is known.

## Setup

The venv is shared by every experiment folder, so it lives in the repo root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

nilearn downloads the meshes into `~/nilearn_data` the first time they are used (fsaverage5 comes with it).

## Tests

From `fugw/`:

```bash
../.venv/bin/jupyter lab shuffled_self_test.ipynb   # fsaverage3 against a shuffled copy of itself, with plots
../.venv/bin/python shuffled_self_test.py           # the same test, printing only the numbers
../.venv/bin/jupyter lab eps_rho_grid.ipynb         # the same test for 4 values of ε and 3 of ρ, beside Fig. 4
```

`eps_rho_grid.ipynb` can also run headless with papermill, which replaces the settings in its first code cell:

```bash
../.venv/bin/papermill eps_rho_grid.ipynb runs/fsaverage3_pial_mac.ipynb
```

It writes one row per fit to `results/<mesh>_<surface>_<BCD steps>x<Sinkhorn iterations>_<cpu|gpu>.csv` and
skips fits already there, so a run that stopped can be started again. Geodesic distances are saved in
`geodesics/` (420 MB per fsaverage5 surface, not in git).

## IDUN

Once, on a login node:

```bash
git clone git@github.com:Eoely/preproject_experiments.git ~/preproject_experiments && cd ~/preproject_experiments
module load Python/3.13.5-GCCcore-14.3.0
python -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "from nilearn import datasets; datasets.fetch_surf_fsaverage('fsaverage3')"  # compute nodes may be offline
mkdir -p fugw/logs
```

The default torch build (CUDA 13) has no kernels for IDUN's V100s, which usually have the shortest queue, so
torch comes from the CUDA 12.6 builds, whose newest version is 2.14.1 (the Mac has 2.15.0). `grid.sbatch` asks for
a V100, A100, H100 or H200, and stops before doing any work if torch can't run on the GPU it got.

Runs, from `fugw/` and in this order (YAML needs `1.0e-5`; it reads `1e-5` as a string):

```bash
# 1. fsaverage3 on the GPU: compare results/fsaverage3_pial_10x400_gpu.csv with the _cpu one from the Mac
sbatch --time=00:30:00 grid.sbatch fsaverage3_pial
# 2. one short fsaverage5 fit: saves the pial geodesics and shows the speed and GPU memory
sbatch --time=01:00:00 grid.sbatch fsaverage5_pial_test -p MESH fsaverage5 \
    -y "{EPSILONS: [1.0e-4], RHOS: [1], SOLVER_PARAMS: {nits_bcd: 1, nits_uot: 400}}"
# 3. the real runs, which can go in parallel once step 2 has saved the pial geodesics
sbatch grid.sbatch fsaverage5_pial -p MESH fsaverage5
sbatch grid.sbatch fsaverage5_white -p MESH fsaverage5 -p SURFACE white
sbatch grid.sbatch fsaverage5_pial_100steps -p MESH fsaverage5 \
    -y "{EPSILONS: [1.0e-5], SOLVER_PARAMS: {nits_bcd: 100, nits_uot: 400}}"
```

Each job writes its log to `logs/` and the executed notebook to `runs/<run-name>.ipynb`.

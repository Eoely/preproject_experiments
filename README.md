# Preproject experiments

Code and results for the experiments in Chapter 5, "Experiments and Results", of our master's thesis pre-project
(Department of Computer Science, NTNU, December 2026). Each folder is one experiment, with its own README that
gives the setup and the steps to rerun it.

| Folder | Report section | What it does |
|---|---|---|
| [`vae/`](vae/) | 5.2 Reproduction and Test: Mouse–Human Similarity in a VAE Latent Space | Reruns the cortical analyses of Jaroszynski et al. (2026) on the VAE embeddings the authors released, then retrains the VAE (three readings of its settings, five seeds each) to see whether the results hold |
| [`fugw/`](fugw/) | 5.3 Test: Getting to Know FUGW | Matches an fsaverage mesh with a shuffled copy of itself, where the right answer is known, to see what FUGW's ε and ρ do and what a fit costs |
| [`msm/`](msm/) | 5.4 Reproduction: Eichert's MSM Registration, Direct from Macaque to Human | Registers the macaque myelin map directly to the human one with MSM, using the settings of Eichert et al. (2020), and scores the result on their tract maps |

## Setup

`fugw/` and `msm/` share one Python venv in the repo root, built from `requirements.txt` (see `fugw/README.md`).
`msm/` also needs the MSM binary in `msm/bin/` (see `msm/README.md`). `vae/` uses its own conda environments
and a training environment on NTNU's IDUN cluster (see `vae/README.md`).

Large or rebuildable files (downloads, geodesic distances, model inputs and training runs) are not in git. Each
folder's scripts download or rebuild them.

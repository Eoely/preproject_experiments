# Reproducing and retraining the mouse-human VAE (Jaroszynski et al. 2026)

Jaroszynski et al. (eBioMedicine 2026, "Translating brain anatomy and disease from mouse to human
in latent gene expression space") ship the latent embeddings of one trained model in
`dl_mouse_human/data/mouse_human/vae_emb/`. This folder reruns the paper's cortical analyses on
those embeddings (the reproduction). It then asks whether the results depend on that one trained
model: we retrain the model ourselves from the same mouse input and an equivalent human input,
encode both species, and rerun the same analyses on every embedding set (the test).

Preproject report: Section 5.2, where the reproduction and the test share one section, and Appendix A
for the full results and implementation details.

## Reproduction and test

The two questions of the report's VAE section use the same scripts and inputs, so they share this folder:

| Question (report, Section 5.2) | Answered by | Numbers |
|---|---|---|
| Q1, the reproduction: do the paper's cortical results follow from the embeddings the authors released? | `surface.py` on the released embeddings | `Released` against `Paper` in `results/summary.md` |
| Q2, the test: do they still hold when the model is trained again? | `train_encode.py` (3 arms x 5 seeds), `surface.py` on every run and on the genes, `compare.py` | The arm and `Genes only` columns of `results/summary.md`; criteria R1 and T1 below |

Our first reproduction ran on scripts kept outside this repository. `scripts/surface.py` and
`scripts/human_expression.py` are copies of them, and on the released embeddings `surface.py`
reproduces that reproduction's results exactly.

## What is reused and what is new

| Component | Source | Status here |
|---|---|---|
| VAE model, loss, data module, class weights | `dl_mouse_human` `exps/e3_vae/exp/` at commit `540c846` | Reused unchanged (`vendor/e3_vae_540c846/`, see its `PROVENANCE.md`) |
| Mouse ISH expression matrix (51,219 voxels x 2,835 genes, Region67 labels) | Shipped in `dl_mouse_human` (`exps/e4_cortical_layers/analysis/mouse_gene_expression_p56labels.csv`) | Reused. Same rows, order and labels as the shipped mouse embeddings (checked by `prepare_data.py`). Its PCA gives the paper's explained variance (39.7 % / 11.7 %). |
| Human AHBA matrix (72,626 left-hemisphere 2 mm voxels x 2,834 genes) | Our abagen 0.1.3 rebuild, following the paper's Methods (`scripts/human_expression.py`, a copy of `existing_repos/tools/vae_human_expression.py`) | Reused from our first reproduction. HKDC1 is missing, so both species use 2,834 genes. |
| Training driver | `scripts/train_encode.py` | New. Replays `main.py`'s training with the authors' classes and checks itself (see below). |
| Surface analyses (Fig. 3, 4d, 4g, 5a) | `existing_repos/tools/vae_surface.py`, our first reproduction | Copied to `scripts/surface.py`, with the embedding folder as a parameter. On the shipped embeddings it reproduces the first reproduction's `results.json` exactly (checked: 0 differences). |
| Similarity-matrix agreement, raw-gene baseline | `scripts/compare.py`, the `genes` mode of `surface.py` | New |

## Design

* **Three arms**, because the code and the paper disagree on the model (`vendor/e3_vae_540c846/PROVENANCE.md`):
  * `paper` (`configs/arm_paper.yaml`): the hyperparameters reported in the paper's Methods,
    written into the config keys the code reads. This gives `LitNet_w`: class-weighted, KL 0.001,
    encoder 2 x 200, decoder 2 x 100, classifier 3 x 150, dropout 0.1, 150 epochs. In this code
    the paper's "max learning rate 1e-5" has no effect (AdamW runs at its default lr, 1e-3, which the run logs confirm),
    and the class weights come out as N / count².
  * `repo` (`configs/arm_repo.yaml`): the defaults committed at `540c846`, unchanged. This gives
    `LitNet`: unweighted, training KL 0.01, 3 x 500 layers, dropout 0, 200 epochs.
  * `paper_literal` (`configs/arm_paper_literal.yaml`): the `paper` arm, but with the two settings
    above as the paper's text reads them: AdamW at a constant lr of 1e-5, and class weights
    N / count (inverse frequency). The authors' classes are still unchanged: the lr goes in through
    `optimizer.init_args`, and the weights are passed to `LitNet_w`. Another reading of "max learning
    rate" would be the code's unattached OneCycle schedule peaking at 1e-5; we did not run that.
    This arm shows whether the code-vs-paper discrepancy changes the results.
* **Five seeds per arm** (0-4), so results can be judged against the run-to-run spread.
* **Two encodings per run**: the sampled `z`, which is what the authors shipped, and the
  deterministic `mu`. `z` is the main one. `mu` shows how much the sampling noise matters.
* **Baseline**: the 2,834 genes themselves as features, with no model.
* **Comparison columns** for every number: paper / shipped embeddings / our runs (mean and range) / genes.

**Names in the report and figures** (code name in brackets): Paper, as coded (`paper`); Repo defaults
(`repo`); Paper, as written (`paper_literal`); Released = the authors' published embeddings (`shipped`);
Genes only = the gene baseline (`genes`).

## Deviations from the authors' procedure

| What | Why |
|---|---|
| 2,834 input genes instead of 2,835 (HKDC1 dropped) | Missing from our human matrix. Dropped exactly as the authors' `GeneDataset` drops genes missing from the human file: the column is removed and nothing is rescaled. |
| `in_channels` set to 2,834 (`main.py:51` forces 2,835) | Follows from the line above. |
| Encoding by a direct forward pass in eval mode | The same computation as their `predict_step`. It lets us save `mu` as well as `z`. Checked to be independent of batch size. |
| `CSVLogger` added, progress bar off, `CUBLAS_WORKSPACE_CONFIG=:4096:8` on IDUN | Logging and determinism only. |
| `paper_literal` arm only: lr 1e-5 and weights N / count, set from outside the authors' code | Chosen on purpose, see Design. |
| Unknown to us: batch size, train/val seed and human input of the authors' run | The paper does not report them. We keep the config's batch size of 64. |

## Checks built into `train_encode.py`

* The 80/20 split is replayed from the seed and compared element by element with the split the
  authors' `MouseHumanDataModule` drew. This also proves that our mouse array equals their `GeneDataset`'s.
* For the class-weighted arms, the weights are checked against their formula: N / count² (the
  code's `GetWeights`) for `paper`, N / count for `paper_literal`.
* The checkpoint is reloaded with `LitNet.load_from_checkpoint`, as `main.py` does, and must give
  outputs identical to the trained model.
* Encoding a batch of 64 and a batch of 4,096 must agree (max abs difference < 1e-4).

## How to run

The scripts expect the authors' repository (`https://git.fmrib.ox.ac.uk/neuroecologylab/dl_mouse_human`)
at `../existing_repos/dl_mouse_human`, next to this folder.

The local steps run in two conda environments. `dl_mouse_human` has Python 3.12 with torch 2.5.1,
lightning 2.6.6, omegaconf 2.3.1, neuromaps 0.0.7, nilearn 0.14.1, nibabel 5.4.2, scikit-learn 1.9.1,
scipy 1.17.1, pandas 2.3.3, numpy 1.26.4 and matplotlib 3.11.2. `abagen013` has Python 3.10 with abagen 0.1.3,
pandas 1.5.3, numpy 1.23.5 and nibabel 4.0.2. The IDUN training environment is pinned in
`slurm/requirements-train.txt`.

```bash
# 0. Human expression matrix (locally, abagen 0.1.3 env: Python 3.10, pandas 1.5)
conda run -n abagen013 python scripts/human_expression.py

# 1. Inputs (locally, dl_mouse_human conda env; about 1 min)
conda run -n dl_mouse_human python scripts/prepare_data.py

# 2. Copy to IDUN and build the training env (once)
rsync -azL --exclude runs.ign --exclude env --exclude results ./ login-node:/cluster/work/$USER/vae_retrain/
ssh login-node 'cd /cluster/work/$USER/vae_retrain && bash slurm/setup_env.sh'

# 3. Train and encode, 3 arms x 5 seeds (IDUN, GPUQ, account share-ie-idi)
ssh login-node 'cd /cluster/work/$USER/vae_retrain && mkdir -p runs.ign/logs && sbatch slurm/train_array.sbatch'
rsync -az --exclude '*.ckpt' login-node:/cluster/work/$USER/vae_retrain/runs.ign/ runs.ign/

# 4. Analyses (locally): fetches the runs, runs surface.py on every embedding set,
#    then compare.py and summarize.py. Edit the IDUN path in the script for another user.
bash scripts/run_analyses.sh
```

## Success criteria (agreed 2026-11-23, before any R1, R2 or T1 result of a fully trained model had been computed)

> **Report scope (decided 2026-11-23, after the results):** the report (preproject Section 5.2) leaves out the
> Alzheimer's analysis (paper Fig. 5a), criterion R2 and the constant-plaque control. They concern disease
> translation, which is outside the project's scope. They were computed as pre-registered and stay recorded here
> (`results/summary.md`, `results/summary.json`, panels b-c of `results/figures/fig1_reproduction`).

The paper reports one trained model and no run-to-run variability, so it supplies tests,
significance levels and reference values, but no tolerance. Every anchor below is taken from
the paper. Where a tolerance is needed, it is our own seed spread, never a number we chose.

**Reproduction: the paper's claims, under the paper's own tests.**

| ID | Claim (paper) | Test (paper) | Reproduced when |
|---|---|---|---|
| R1 | Translated mouse cortical gene PC2 correlates with human gene PC1, r = 0.9, p < 0.001 (p. 14) | Spin test, neuromaps `alexander_bloch` nulls (p. 8), 1000 permutations, two-sided, p < 0.05 (p. 9) | \|r\| is significant under this test in every seed of the arm |
| R2 | Translated APP-PS1 plaque map correlates with human AD cortical atrophy, r = 0.22, p < 0.001 (p. 15) | Same test, cortical data (p. 8) | r > 0 and significant in every seed of the arm |

For R1 and R2 we also report, without a pass threshold: the seed mean and range next to the
paper's and the shipped value; whether the paper's value lies inside our seed range; and, for
R2, the control from our first reproduction (uniform and shuffled plaque weights).

**Descriptive comparisons** (the paper reports no numbers to test against):

* Training: maximum logged train/validation accuracy vs the paper's 0.87 / 0.70 over 150 epochs (p. 5).
  The code logs validation accuracy as micro-averaged, while the paper says macro, so we report both.
* Fig. 3/4a-c seed translations: top human regions and share of the target kept, vs the shipped embeddings.
* Fig. 4d difference maps: per-vertex correlation with the shipped embeddings' maps.

**Test: does retraining give the same similarity structure?** (our question, not the paper's)

| ID | Question | Measure | Holds when |
|---|---|---|---|
| T1 | Are our similarity matrices as close to the shipped one as to each other? | Pearson r over all 51,219 x 72,626 entries (`compare.py`), ours vs shipped, against seed vs seed within the arm | Each run's r with the shipped matrix lies within the range of the arm's seed-vs-seed r (10 pairs) |
| T2 | Does the VAE add anything over raw genes? | R1, R2 and T1 for the gene baseline | Reported, no threshold |

## Folder layout

```
README.md                   this file
vendor/e3_vae_540c846/      authors' code, unchanged, with PROVENANCE.md
configs/arm_{paper,repo,paper_literal}.yaml
scripts/human_expression.py human AHBA matrix (abagen 0.1.3), read by prepare_data.py
scripts/prepare_data.py     inputs -> data.ign/
scripts/train_encode.py     train + encode one (arm, seed)
scripts/surface.py          Fig. 3, 4d, 4g, 5a analyses for one embedding set
scripts/compare.py          similarity-matrix agreement between embedding sets
scripts/summarize.py        collects everything and evaluates R1, R2, T1
scripts/export_figure_data.py  copies the per-epoch logs and Fig. 4g surface maps the notebook needs into results/
results/figures.ipynb       the report figures, built from results/ only; writes results/figures/*.pdf|png
slurm/                      IDUN env setup and the training array job
results/                    small outputs that go into the report (committed)
data.ign/, runs.ign/, env/  large or rebuildable, git-ignored
```

## Status

- [x] Inputs prepared and checked (`data.ign/manifest.json`)
- [x] Smoke tests of both arms pass locally (MPS)
- [x] `surface.py` copy reproduces the first reproduction exactly
- [x] `compare.py` self-check passes (factored vs explicit r agree to 1e-14)
- [x] IDUN env built (torch 2.5.1+cu124, lightning 2.6.6, Python 3.12.16)
- [x] IDUN timing test: 2 epochs per arm on a P100, all built-in checks pass, about 18 s per epoch
- [x] Criteria agreed; third arm `paper_literal` added (decisions of 2026-11-23)
- [x] Smoke tests of all three arms pass locally
- [x] Training array, 15 runs (IDUN job 26311655): all completed on V100s, 28-56 min each, all built-in checks passed.
  Checkpoints are kept on IDUN in `/cluster/work/tristana/vae_retrain/runs.ign/`.
- [x] Analyses and summary: `results/summary.md` (tables), `results/summary.json`, `results/similarity_agreement.json`
- [x] Figures: `results/figures.ipynb` -> `results/figures/fig1`-`fig7` (run `scripts/export_figure_data.py` first)
- [x] Report: Section 5.2 of the preproject (`preproject/chapters/05_preliminary_work.tex`, label `sec:vae`) and
  Appendix A ("VAE Reproduction and Test", label `app:vae-results`; "VAE Retraining", label `app:vae`).
  The report uses copies of the figures in `preproject/figures/vae_*.pdf|png`;
  re-copy them after re-rendering: fig7 -> vae_retrained (main text); fig2 -> vae_similarity_matrix,
  fig3 -> vae_similarity_agreement, fig4 -> vae_seed_selectivity, fig5 -> vae_training, fig6 -> vae_pc2_maps
  (appendix); fig1 -> vae_reproduction is no longer used by the report.
  The main text uses only Paper, as coded (the paper's settings as the code applies them); the other two
  readings are summarised under "Code and paper" and shown in full in Appendix A ("VAE Reproduction and Test").

## Outcome in one paragraph

See `results/summary.md` for the numbers. R1 (Fig. 4g) holds in all three arms, but the raw-gene
baseline reaches it too (|r| = 0.94). R2 (Fig. 5a) does not hold in any arm: r > 0 in all 15 runs,
significant in 3/5, 3/5 and 4/5 seeds. In every model, shipped included, uniform plaque weights
give the same r (difference at most 0.017), so the correlation does not come from the plaque pattern.
T1 holds only for the `paper` arm: the shipped similarity matrix is as close to our `paper` runs as
those runs are to each other. That is consistent with the shipped model having been trained with the
paper's hyperparameters through the code as written. Seed-to-seed agreement within that arm is
only r = 0.68, and single-region translations vary widely between seeds (Fig. 3 table).

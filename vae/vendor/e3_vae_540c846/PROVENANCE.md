# Provenance of the vendored code

The files in this folder are the authors' VAE experiment code, copied byte for byte from
`https://git.fmrib.ox.ac.uk/neuroecologylab/dl_mouse_human`. Nothing in them has been changed.

| | |
|---|---|
| Source path | `exps/e3_vae/exp/` (and `LICENSE` from the repository root) |
| Commit | `540c846` (2025-03-27, "added mouse and human embeddings and mouse csv analysis mask") |
| Why this commit | It is the commit that added the embeddings shipped in `data/mouse_human/vae_emb/`. The e3_vae files here are identical to the first implementation commit `5ba545b` (2024-01-22). They first changed on 2025-09-17 (`0fb84da`, KL annealing), so this is the only code version that can have produced the shipped embeddings. |
| Licence | CC BY 4.0 (`LICENSE`). The repository README says CC-BY-NC. We use the code non-commercially and with attribution, which satisfies both. |

SHA-256 of the copied files:

```
bf22866042ffe2ff257a09e1182b8d18c74fc3fd0cfdc2bfe368bdb7fb41b8ad  model.py
c57f58fb271fba8ae50f99d3500e40fe249716b3b7dca99eee12cb39e9eeeef1  dataset.py
d39fa049da75bc4e579d752f0d6a1dfebc5fd959530d8a04194778f4e543d37c  main.py
1f2087614e6fc1cf8e05fa4c4adbf4a087d6313e282e2ed6b04c5e30b8896c23  utils.py
ebf868ee8a2e756a960d2f0db0a75e4b0510402614ff0eb8641ebdc48271c0d4  config.yaml
95b4e040b17fd09f5cf1fa52c7922c170c0ed420212e8ed5d87ae23d084e5e28  LICENSE
```

## How we use it

`scripts/train_encode.py` imports `LitNet`, `LitNet_w`, `MouseHumanDataModule` and `GetWeights`
from here and replays the training part of `main.py`. We do not run `main.py` itself, for two
reasons:

1. It forces `in_channels = 2835` (line 51). Our human matrix has 2834 of the 2835 genes
   (HKDC1 is missing), so the model has to be built with 2834 inputs.
2. Its encode step reads CSV files that the repository does not ship.

## Behaviour of this code that differs from the paper's Methods

These are properties of the code. We keep them as they are, because the aim is to rerun the
authors' method, not an idealised version of it.

| Code (file:line) | Paper (eBioMedicine 2026) |
|---|---|
| `config.yaml`: `weights: false`, which selects `LitNet`. That class trains with a hardcoded KL weight of 0.01 (`model.py:507`), uses 0.001 in the validation loss (`model.py:548`), and has no class weights. | KL coefficient 0.001 with class-weighted cross-entropy. This matches `LitNet_w` (`weights: true`, `model.py:20`, `model.py:207`). |
| `GetWeights` computes `N / (counts * bincount)` = N / count² (`dataset.py:60-61`), because `n_classes` holds the per-class counts. | "w is the weight taken as the inverse of the frequency of the class" |
| `configure_optimizers` returns before building the OneCycle scheduler, because `automatic_optimization` is True (`model.py:314`). AdamW therefore runs at its default lr of 1e-3, and `onecycle_lr_scheduler.max_lr` has no effect. | "a max learning rate of 10^-5" |
| `EarlyStopping` is created but never passed to the Trainer (`main.py:62`, `main.py:77`). | Early stopping after 3 epochs without improvement, during tuning |
| Reconstruction term: Gaussian log-likelihood with a learned scale (`model.py:132-140`) | Mean squared error |
| `nn.InstanceNorm1d` is applied to 2-D `(batch, features)` input (`model.py:49`). PyTorch treats that as one unbatched `(channels, length)` sample, so each voxel's hidden activations are standardised over the layer's units, i.e. a layer norm without affine parameters. We checked this numerically. PyTorch warns "input's size at dim=0 does not match num_features". | "instance normalisation" |
| The classifier reads the encoder's last hidden layer, not the latent sample (`model.py:180`). | The classifier is trained "in the latent space" |
| `predict_step` returns the sampled `z`, not `mu` (`model.py:294-298`). | "Using the latent sampled vectors" (consistent) |
| Validation accuracy is micro-averaged (`model.py:91`, `model.py:383`). `LitNet`'s training accuracy is also micro (`model.py:379`). | "multi-class macro-average accuracy" |
| `config.yaml`: 3 x 500 encoder, decoder and classifier layers, dropout 0, 200 epochs | Encoder 2 x 200, decoder 2 x 100, classifier 3 x 150, dropout 0.1, 150 epochs |
| `config.yaml`: `human_voxel_data_path` points at a sample-level file (`..._samples_pipeline_abagen_...`) | The shipped human embeddings are of 2 mm voxels, so the run that made them used settings that were never committed. |

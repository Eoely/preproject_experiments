"""Copy of existing_repos/tools/vae_human_expression.py (sha256 f1c420b5...6a082), the script
that built the human matrix for our first reproduction. Changed only so that it runs from this
folder: it finds the authors' repository at ../existing_repos/dl_mouse_human, like the other
scripts here. The output location is unchanged, and prepare_data.py reads it from there.

Original description follows.

Regenerate the human voxel-wise expression matrix that dl_mouse_human needs but
does not ship (Human_2mm_voxel_expression_matrix.csv in its notebooks).

The script that made the original is not in the repo, so this follows the paper's
Methods: abagen 0.1.3 with the defaults of get_interpolated_map (reannotated probes,
intensity-based filtering at 50%, differential-stability probe selection, corrected
MNI coordinates, bidirectional mirroring, scaled robust sigmoid normalisation of
samples then genes) and inverse-distance weighting over the 10 nearest samples.

abagen's own loop allocates a full volume per gene, which for 2835 genes needs more
memory than this machine has. The sample preprocessing below is abagen's; only the
interpolation is redone, with the same tree and weights, at the voxels the VAE
embeddings cover (left half of the 129-region atlas, C order) and for the 2835
mouse-human orthologues only.

Writes the unscaled matrix; prepare_data.py and surface.py apply the paper's scaling on load.

abagen 0.1.3 breaks on pandas 2, so this runs in its own env (Python 3.10,
pandas 1.5) rather than in dl_mouse_human (this copy):
    conda run -n abagen013 python scripts/human_expression.py
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from abagen import allen, matching
from nibabel.affines import apply_affine

HERE = Path(__file__).resolve().parent.parent  # the vae folder
REPO = HERE.parent / "existing_repos" / "dl_mouse_human"
DATA = REPO / "data" / "mouse_human"
MOUSE_EXPR = REPO / "exps" / "e4_cortical_layers" / "analysis" / "mouse_gene_expression_p56labels.csv"
ABAGEN_DATA = DATA / "data.ign" / "abagen-data"
OUT = DATA / "data.ign" / "human_expression_regenerated"

N_NEIGHBORS = 10  # get_interpolated_map default
CHUNK = 4096


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    genes = [c for c in pd.read_csv(MOUSE_EXPR, index_col=0, nrows=0).columns
             if not c.startswith("Region")]

    expression, coords = allen.get_samples_in_mask(mask=None, lr_mirror="bidirectional",
                                                   data_dir=str(ABAGEN_DATA), verbose=1)
    print("samples x genes after abagen preprocessing:", expression.shape, flush=True)
    # The paper reports 15,627 genes after filtering and has all 2835 orthologues among
    # them; the 0.1.3 defaults give a slightly different set, so keep what is there.
    missing = sorted(set(genes) - set(expression.columns))
    if len(missing) > 0.01 * len(genes):
        sys.exit(f"{len(missing)} orthologues missing from the abagen output, e.g. {missing[:5]}")
    print("orthologues missing from the abagen output:", missing, flush=True)
    genes = [g for g in genes if g not in missing]
    samples = expression[genes].to_numpy()

    atlas = nib.load(DATA / "full_atlas_129_regions_resampled_2mm.nii.gz")
    voxels = np.argwhere(atlas.get_fdata()[:50] > 0)
    xyz = apply_affine(atlas.affine, voxels)

    tree = matching.AtlasTree(np.asarray(expression.index), coords=np.asarray(coords))
    dist, idx = tree.tree.query(xyz, k=N_NEIGHBORS)
    weights = allen._get_weights(dist)
    weights /= weights.sum(axis=1, keepdims=True)

    dense = np.empty((len(xyz), len(genes)), dtype=np.float32)
    for start in range(0, len(xyz), CHUNK):
        rows = slice(start, start + CHUNK)
        dense[rows] = np.einsum("vk,vkg->vg", weights[rows], samples[idx[rows]])

    np.save(OUT / "expression_2mm_left.npy", dense)
    (OUT / "genes.txt").write_text("\n".join(genes) + "\n")
    print("wrote", OUT, dense.shape, "nearest-sample distance (mm): median %.1f, max %.1f"
          % (np.median(dist[:, 0]), dist[:, 0].max()))


if __name__ == "__main__":
    main()

"""Copy of existing_repos/tools/vae_surface.py (sha256 6032d6b2...2413b), the script behind our
first reproduction, changed only so that the same analyses can be run on any embedding set:

  --features DIR    folder with mouse_voxel_encoding.csv and human_voxel_2mm_encoding.csv
                    (the shipped vae_emb/ folder, or a run's encoding/ or encoding_mu/)
  --features genes  baseline: the 2834 shared genes as features instead of 50 latents,
                    processed exactly like the latents (z-score per feature and species,
                    then correlate voxels across features)
  --out DIR         where results.json, maps/ and figures go
  --no-figures      skip the surface renderings (the numbers are unaffected)

Also new: the per-voxel seed translations and the Fig. 4d difference maps are saved to
maps/ so runs can be compared map by map. All computations are otherwise unchanged; run on
the shipped embeddings, this copy reproduces runs/vae_surface/results.json.

Original description follows.

Recreate the cortical-surface results of Jaroszynski et al. 2026 (mouse -> human
translation in VAE latent space) from the data shipped in dl_mouse_human.

The repo ships the trained model's voxel-wise latent embeddings for both species
and the mouse expression matrix, but neither the checkpoint nor the human
expression matrix. The latter is only needed for the human half of Fig. 4g and is
rebuilt from the Allen data by vae_human_expression.py, which has to run first:

  seeds  Fig. 3 / 4a-c  seed translations on fsaverage5
  diff   Fig. 4d        the six difference maps
  pca    Fig. 4g        translated mouse cortical gene PCs vs human gene PC1, spin test
  ad     Fig. 5a        translated APP-PS1 plaque map vs human AD atrophy, spin test

The notebooks build the full mouse x human similarity matrix (51k x 73k, 30 GB as
float64). It is a correlation over the 50 latent dimensions, so it factorises as
M @ H.T with row-standardised latents and every translation here goes through the
two factors instead; nothing is approximated.

The AD step is run twice. `notebook` indexes the mouse plaque volume exactly as
Figure5.ipynb does, which reads the (x, y, z) NIfTI array against a mask defined
on the (z, y, x) MINC template. `aligned` transposes the volume onto the template
grid and keeps the weights in the same voxel order as the similarity rows. Both are
then compared against a constant and a shuffled plaque map, to show how much of the
correlation with human atrophy comes from the plaque pattern.

Run in the dl_mouse_human conda env (this copy):
    conda run -n dl_mouse_human python scripts/surface.py --features DIR --out DIR            # all steps
    conda run -n dl_mouse_human python scripts/surface.py --features genes --out DIR seeds ad
"""
import json
import sys
import warnings
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from neuromaps import nulls, transforms  # noqa: E402
from neuromaps import stats as nm_stats  # noqa: E402
from neuromaps.datasets import fetch_annotation, fetch_atlas  # noqa: E402
from nilearn import datasets, plotting, surface  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

HERE = Path(__file__).resolve().parent.parent  # the vae folder
REPO = HERE.parent / "existing_repos" / "dl_mouse_human"
DATA = REPO / "data" / "mouse_human"
MOUSE_EXPR = REPO / "exps" / "e4_cortical_layers" / "analysis" / "mouse_gene_expression_p56labels.csv"
HUMAN_EXPR = DATA / "data.ign" / "human_expression_regenerated" / "expression_2mm_left.npy"
PREPARED = HERE / "data.ign"  # from prepare_data.py; used by the gene baseline
OUT = None  # set from --out in main()
FIGURES = True  # cleared by --no-figures

STEPS = ("seeds", "diff", "pca", "ad")
N_PERM, SPIN_SEED = 1000, 123  # as in the notebooks
N_SHUFFLE = 100
SEED_THRESHOLD = 0.6  # the paper's cutoff on min-max scaled seed translations

# Positions in reordered_mouse.csv, as hard-coded in Figure4/Figure5.ipynb.
MOUSE_ISOCORTEX = list(range(18, 37))
MOUSE_HIPPOCAMPUS = [14, 15, 16]
# Labels of the 129-region AHBA atlas, likewise.
HUMAN_CORTEX = [*range(1, 6), *range(51, 90), 93, 94, 95, 106, *range(108, 113)]
HUMAN_HIPPOCAMPUS = [90, 91, 92]

# Mouse seed -> its expected counterpart in the human atlas. The cortical seeds the paper
# shows come first (Fig. 3b, then Fig. 4a-c), then two more of the homologue pairs in
# Figure3.ipynb, where the targets are taken from; the frontal pole pair is the one drawn
# in Fig. 3b. The paper's other Fig. 3 seeds are not on the cortical surface.
SEED_TARGETS = {
    "Visual areas": ["occipital pole", "cuneus", "lingual gyrus", "fusiform gyrus, occipital part",
                     "inferior occipital gyrus", "superior occipital gyrus"],
    "Frontal pole, cerebral cortex": ["frontal pole"],
    "Primary motor area": ["precentral gyrus"],
    "Primary somatosensory area": ["postcentral gyrus"],
    "Primary auditory area": ["transverse temporal gyrus TTG"],
    "Anterior cingulate area": ["cingulate gyrus, rostral part", "cingulate gyrus, caudal part"],
    "Orbital area": ["medial orbital gyrus", "anterior intermediate orbital gyrus",
                     "posterior intermediate orbital gyrus", "lateral intermediate orbital gyrus"],
}
ASSOCIATION = ["Taenia tecta", "Cortical amygdalar area", "Piriform-amygdalar area", "Subiculum",
               "Entorhinal area", "Dorsal auditory area", "Ventral auditory area",
               "Secondary motor area", "Supplemental somatosensory area",
               "Posterior parietal association areas", "Temporal association areas",
               "Frontal pole, cerebral cortex", "Orbital area"]
PRIMARY = ["Primary motor area", "Primary auditory area", "Primary somatosensory area",
           "Visual areas", "Main olfactory bulb"]
# The six rows of Fig. 4d, top to bottom, with the colourbar limits printed there.
DIFFERENCES = {
    "Primary somatosensory - primary motor": (
        ["Primary somatosensory area"], ["Primary motor area"], (-0.068, 0.18)),
    "Primary auditory - primary somatosensory": (
        ["Primary auditory area"], ["Primary somatosensory area"], (-0.28, 0.083)),
    "Temporal association - primary auditory": (
        ["Temporal association areas"], ["Primary auditory area"], (-0.079, 0.2)),
    "Secondary motor - primary motor": (
        ["Secondary motor area"], ["Primary motor area"], (-0.092, 0.064)),
    "Supplemental somatosensory - primary somatosensory": (
        ["Supplemental somatosensory area"], ["Primary somatosensory area"], (-0.11, 0.096)),
    "Primary - association": (PRIMARY, ASSOCIATION, (-0.11, 0.11)),
}

PAPER = {"pca_r": 0.9, "ad_whole_brain_r": 0.10, "ad_cortex_r": 0.22}

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0d366b", "#3987e5", "#f0efec", "#e34948", "#7a1616"])
SEED_COLOUR, FIRST_COLOUR, SECOND_COLOUR, TARGET_COLOUR = "#1c5cab", "#e34948", "#3987e5", "#eb6834"
SURFACE, INK, MUTED_INK, SILHOUETTE = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"


class Row(NamedTuple):
    title: str
    human: np.ndarray  # one value per fsaverage5 left-hemisphere vertex
    mouse: tuple = ()  # layers for the mouse panel: (value per mouse voxel, cmap, vmin, vmax)
    note: str = ""     # caption under the mouse panel
    outline: np.ndarray = None  # vertices of a region to outline on the human maps


def row_standardise(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def minmax(x):
    return (x - np.nanmin(x)) / (np.nanmax(x) - np.nanmin(x))


class Space:
    """Latent embeddings of both species plus the grids they live on."""

    def __init__(self, features):
        if features == "genes":
            expr = pd.read_csv(MOUSE_EXPR, index_col=0)
            genes = list(pd.read_csv(PREPARED / "genes_shared.csv").columns)
            mouse_x = expr[genes].to_numpy(dtype=float)
            mouse_region = expr["Region67"].to_numpy()
            del expr
            human_x = np.load(PREPARED / "human_expression_scaled.npy").astype(float)
            human_region = np.load(PREPARED / "human_region.npy")
        else:
            human = pd.read_csv(Path(features) / "human_voxel_2mm_encoding.csv")
            mouse = pd.read_csv(Path(features) / "mouse_voxel_encoding.csv")
            human_x, human_region = human.drop(columns="Region").to_numpy(), human["Region"].to_numpy()
            mouse_x, mouse_region = mouse.drop(columns="Region").to_numpy(), mouse["Region"].to_numpy()
            del human, mouse
        # Compute_Similarity.ipynb: z-score each latent dimension per species, then
        # correlate voxels across the 50 dimensions.
        self.h = row_standardise(stats.zscore(human_x))
        self.m = row_standardise(stats.zscore(mouse_x))
        del human_x, mouse_x
        self.mouse_region = mouse_region
        self.mouse_order = pd.read_csv(DATA / "reordered_mouse.csv")["Region"].to_numpy()

        self.atlas = nib.load(DATA / "full_atlas_129_regions_resampled_2mm.nii.gz")
        half = self.atlas.get_fdata()[:50]
        self.human_label = half[half > 0].astype(int)
        self.human_names = pd.read_csv(DATA / "atlas_ahba.csv").set_index("id")["Long label"]
        assert np.array_equal(self.human_label, human_region.astype(int))

        self.mouse_mask = pd.read_csv(DATA / "mouse_analysis_mask.csv")["x"].to_numpy().astype(bool)
        assert self.mouse_mask.sum() == len(self.m)
        self.mouse_shape = nib.load(DATA / "DSURQE_CCFv3_average_200um.mnc").shape  # (z, y, x)

    def translate(self, weights, mouse_rows=slice(None), human_cols=slice(None)):
        """weights @ similarity[mouse_rows][:, human_cols]."""
        return self.h[human_cols] @ (self.m[mouse_rows].T @ weights)

    def mouse_rows(self, positions):
        return np.isin(self.mouse_region, self.mouse_order[positions])

    def mirror(self, half_map):
        """Fill the left half of the atlas grid and mirror it (mirror_brain in the notebooks)."""
        vol = self.atlas.get_fdata().copy()
        half = vol[:50]
        half[half > 0] = half_map
        vol[50:] = np.flip(half[1:49], axis=0)
        return nib.Nifti1Image(vol, self.atlas.affine)

    def seed_translation(self, regions):
        missing = set(regions) - set(self.mouse_region)
        assert not missing, missing
        return minmax(self.translate(np.isin(self.mouse_region, regions).astype(float)))

    def human_voxels(self, names):
        """Voxels of the named atlas regions (the atlas labels carry stray spaces)."""
        ids = self.human_names.index[self.human_names.str.strip().isin(names)]
        assert len(ids) == len(names), names
        return np.isin(self.human_label, ids)

    def top_view(self, values):
        """A per-voxel mouse map averaged through the depth of the brain: rows run
        back to front, columns left to right, NaN where no voxel carries a value."""
        vol = np.full(self.mouse_mask.shape, np.nan)
        vol[self.mouse_mask] = values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # columns with no value at all
            return np.nanmean(vol.reshape(self.mouse_shape), axis=0)

    def region_layer(self, regions, colour):
        inside = np.where(np.isin(self.mouse_region, regions), 1.0, np.nan)
        return inside, ListedColormap([colour]), 0, 1


def to_fsaverage5(img, mask_img=None):
    """plot_human_surf in the notebooks: 8 mm ball around each left pial vertex."""
    mesh = datasets.fetch_surf_fsaverage("fsaverage5")["pial_left"]
    return surface.vol_to_surf(img, mesh, radius=8, interpolation="linear", kind="ball", n_samples=160,
                               mask_img=mask_img)


def to_fsaverage10k(img, name):
    """Registration-fusion projection used for the spin tests; also written to disk."""
    gii = transforms.mni152_to_fsaverage(img, "10k")
    for hemi, g in zip("LR", gii):
        nib.save(g, OUT / "maps" / f"{name}_fsaverage10k_{hemi}.func.gii")
    return gii


def spin_test(reference, other, spins):
    rotated = nulls.alexander_bloch(reference, atlas="fsaverage", density="10k", spins=spins)
    r, p = nm_stats.compare_images(reference, other, nulls=rotated)
    return float(r), float(p)


def plot_maps(space, rows, path, cmap, symmetric, label, floor=None, legend=()):
    """One row per map: its mouse input seen from above, then the human left hemisphere
    from the outer and the inner side, on inflated fsaverage5."""
    if not FIGURES:
        return
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    # fsaverage5 and neuromaps' fsaverage 10k share vertices, so its medial wall mask applies.
    cortex = nib.load(fetch_atlas("fsaverage", "10k")["medial"][0]).agg_data().astype(bool)
    height = 2.1 * len(rows) + 0.75
    fig = plt.figure(figsize=(7.6, height), facecolor=SURFACE)
    grid = fig.add_gridspec(len(rows), 4, width_ratios=[0.5, 1, 1, 0.035], wspace=0.0, hspace=0.18,
                            left=0.03, right=0.89, top=1 - 1.0 / height, bottom=0.0)
    for j, header in enumerate(("Mouse input\nseen from above, nose up", "Human cortex\nouter side",
                                "Human cortex\ninner side")):
        slot = grid[0, j].get_position(fig)
        fig.text((slot.x0 + slot.x1) / 2, 1 - 0.12 / height, header, fontsize=8, color=MUTED_INK,
                 ha="center", va="top", linespacing=1.4)
    if legend:
        fig.legend(handles=[Patch(color=c, label=text) for c, text in legend], loc="upper left",
                   bbox_to_anchor=(0.02, 1 - 0.5 / height), ncol=len(legend), frameon=False,
                   fontsize=7, labelcolor=MUTED_INK, handlelength=1, handleheight=1, borderpad=0)

    silhouette = space.top_view(np.ones(len(space.m)))
    for i, row in enumerate(rows):
        ax = fig.add_subplot(grid[i, 0])
        ax.set_axis_off()
        if row.mouse:
            ax.imshow(silhouette, cmap=ListedColormap([SILHOUETTE]), origin="lower", interpolation="nearest")
            for layer, layer_cmap, layer_min, layer_max in row.mouse:
                ax.imshow(space.top_view(layer), cmap=layer_cmap, vmin=layer_min, vmax=layer_max,
                          origin="lower", interpolation="nearest")
            ax.set_anchor("N")  # leaves the foot of the cell for the caption
            ax.text(0.5, -0.03, row.note, transform=ax.transAxes, fontsize=6.5, color=MUTED_INK,
                    ha="center", va="top", linespacing=1.3)
        else:
            ax.text(0.5, 0.5, row.note, transform=ax.transAxes, fontsize=7, color=MUTED_INK,
                    ha="center", va="center", linespacing=1.4)

        values = np.where(cortex, row.human, np.nan)
        lim = np.nanmax(np.abs(values))
        low = np.nanmin(values) if floor is None else floor
        vmin, vmax = (-lim, lim) if symmetric else (low, np.nanmax(values))
        for j, view in enumerate(("lateral", "medial"), start=1):
            ax = fig.add_subplot(grid[i, j], projection="3d")
            plotting.plot_surf(fs["infl_left"], values, hemi="left", view=view, cmap=cmap,
                               vmin=vmin, vmax=vmax, bg_map=fs["sulc_left"], bg_on_data=True,
                               colorbar=False, axes=ax, figure=fig)
            if row.outline is not None:
                plotting.plot_surf_contours(fs["infl_left"], row.outline.astype(int), hemi="left", levels=[1],
                                            colors=[TARGET_COLOUR], axes=ax, figure=fig)
            ax.set_facecolor(fig.get_facecolor())
            ax.set_box_aspect(None, zoom=1.45)
        slot = grid[i, 3].get_position(fig)
        cax = fig.add_axes([slot.x0 + 0.02, slot.y0 + 0.2 * slot.height, slot.width, 0.6 * slot.height])
        bar = fig.colorbar(ScalarMappable(Normalize(vmin, vmax), cmap), cax=cax)
        bar.ax.tick_params(labelsize=7, colors=MUTED_INK, length=2)
        bar.outline.set_visible(False)
        bar.set_label(label, fontsize=7, color=MUTED_INK)
        top = grid[i, 0].get_position(fig).y1
        fig.text(0.03, top + 0.004, row.title, fontsize=9, color=INK, va="bottom")
    fig.savefig(path, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_seeds(space):
    brain = nib.Nifti1Image((space.atlas.get_fdata() > 0).astype(np.uint8), space.atlas.affine)
    human_cx = np.isin(space.human_label, HUMAN_CORTEX)
    mesh = datasets.fetch_surf_fsaverage("fsaverage5")["pial_left"]
    rows, out, saved = [], {}, {}
    for seed, target_names in SEED_TARGETS.items():
        translated = space.seed_translation([seed])
        saved[seed] = translated
        # As in the paper: drop voxels under the cutoff, then put what is left on the surface.
        # Non-brain voxels are left out of the ball so they do not dilute it.
        kept = np.where(translated >= SEED_THRESHOLD, translated, 0.0)
        # A vertex belongs to the target when most brain voxels within 3 mm of it do.
        target = space.human_voxels(target_names)
        nearby = surface.vol_to_surf(space.mirror(target.astype(float)), mesh, radius=3, kind="ball",
                                     n_samples=160, mask_img=brain)
        rows.append(Row(f"Mouse {seed.lower()}", to_fsaverage5(space.mirror(kept), brain),
                        (space.region_layer([seed], SEED_COLOUR),), outline=np.nan_to_num(nearby) > 0.5))
        # Where the translation peaks, by human atlas region, as a check on the picture.
        means = pd.Series(translated).groupby(space.human_label).mean().nlargest(3)
        out[seed] = {"top_human_regions": [space.human_names[i].strip() for i in means.index],
                     "human_target": target_names,
                     "share_of_target_voxels_kept": float((translated[target] >= SEED_THRESHOLD).mean()),
                     "share_of_cortex_voxels_kept": float((translated[human_cx] >= SEED_THRESHOLD).mean())}
    np.savez(OUT / "maps" / "seed_translations_voxel.npz", **saved)  # min-max scaled, per human voxel
    plot_maps(space, rows, OUT / "fig3_seed_translations.png", SEQUENTIAL, False,
              f"similarity after {SEED_THRESHOLD} cutoff", floor=0,
              legend=((TARGET_COLOUR, "outline: expected human counterpart"),))
    return out


def run_diff(space):
    def mean_surface(regions):
        return np.mean([to_fsaverage5(space.mirror(space.seed_translation([r]))) for r in regions], axis=0)

    rows, ranges, saved = [], {}, {}
    for title, (a, b, paper_range) in DIFFERENCES.items():
        diff = mean_surface(a) - mean_surface(b)
        saved[title] = diff
        rows.append(Row(title, diff, (space.region_layer(b, SECOND_COLOUR), space.region_layer(a, FIRST_COLOUR))))
        ranges[title] = {"range": [float(diff.min()), float(diff.max())], "paper_range": list(paper_range)}
    np.savez(OUT / "maps" / "diff_maps_fsaverage5.npz", **saved)
    plot_maps(space, rows, OUT / "fig4d_difference_maps.png", DIVERGING, True, "difference in similarity",
              legend=((FIRST_COLOUR, "first-named mouse region(s)"), (SECOND_COLOUR, "second-named")))
    return ranges


def region_variance(x, labels):
    """Percent variance on the first two PCs of the region-mean matrix, as the paper quotes it."""
    means = pd.DataFrame(x).groupby(labels).mean().to_numpy()
    return (100 * PCA(n_components=2, svd_solver="full").fit(means).explained_variance_ratio_).round(1).tolist()


def run_pca(space, spins):
    expr = pd.read_csv(MOUSE_EXPR, index_col=0)
    assert np.array_equal(expr["Region67"].to_numpy(), space.mouse_region)
    mouse = expr.loc[:, ~expr.columns.str.startswith("Region")].to_numpy()
    del expr
    mouse_cx = space.mouse_rows(MOUSE_ISOCORTEX)
    mouse_pcs = PCA(n_components=2, svd_solver="full").fit_transform(mouse[mouse_cx])

    # Scaled as in the paper: z-score across genes per voxel, then de-mean each gene.
    human = stats.zscore(np.load(HUMAN_EXPR).astype(float), axis=1)
    human -= human.mean(axis=0)
    human_cx = np.isin(space.human_label, HUMAN_CORTEX)
    human_pc1 = PCA(n_components=1, svd_solver="full").fit_transform(human[human_cx])[:, 0]

    def cortex_surface(values, name):
        half = np.zeros(len(space.human_label))
        half[human_cx] = values
        img = space.mirror(half)
        nib.save(img, OUT / "maps" / f"{name}.nii.gz")
        return to_fsaverage10k(img, name)

    def display(gii, sign=1.0):
        left = gii[0].agg_data().astype(float)
        left[left == 0] = np.nan  # vertices that sample no cortical voxel
        return sign * stats.zscore(left, nan_policy="omit")

    human_surface = cortex_surface(human_pc1, "human_cortex_pc1")
    published_pc1 = fetch_annotation(source="abagen", desc="genepc1", space="fsaverage", den="10k")
    r_published, p_published = spin_test(published_pc1, human_surface, spins)
    out = {
        "explained_variance_region_level": {
            "mouse": region_variance(mouse, space.mouse_region), "paper_mouse": [39.7, 11.7],
            "human": region_variance(human, space.human_label), "paper_human": [42.6, 17.4]},
        "mouse_pc2_score_range": [float(mouse_pcs[:, 1].min()), float(mouse_pcs[:, 1].max())],
        "paper_mouse_map_colourbar": [-17.2, 17.2],
        "human_pc1_vs_neuromaps_abagen_pc1": {"r": r_published, "p_spin": p_published, "paper_r": 0.70},
        "paper_r": PAPER["pca_r"],
    }
    measured = "measured in humans,\nno mouse input"
    rows = [Row("Human cortical gene PC1 (regenerated AHBA matrix)", display(human_surface), note=measured)]
    scale = np.abs(mouse_pcs).max()
    for k in range(2):
        translated = space.translate(mouse_pcs[:, k], mouse_cx, human_cx)
        gii = cortex_surface(translated, f"translated_mouse_cortex_pc{k + 1}")
        r, p = spin_test(human_surface, gii, spins)
        r_proxy, p_proxy = spin_test(published_pc1, gii, spins)
        out[f"translated_mouse_pc{k + 1}_vs_human_pc1"] = {
            "surface_r": r, "p_spin": p, "volume_r": float(np.corrcoef(human_pc1, translated)[0, 1]),
            "vs_neuromaps_abagen_pc1": {"r": r_proxy, "p_spin": p_proxy}}
        # PCA sign is arbitrary; orient each row, and its mouse input, like the human map.
        scores = np.full(len(space.m), np.nan)
        scores[mouse_cx] = np.sign(r) * mouse_pcs[:, k]
        rows.append(Row(f"Translated mouse cortical gene PC{k + 1}  (r = {r:+.2f})", display(gii, np.sign(r)),
                        ((scores, DIVERGING, -scale, scale),), "PC score in mouse cortex\nred high, blue low"))
    plot_maps(space, rows, OUT / "fig4g_gene_pc.png", DIVERGING, True, "z-score")
    return out


def run_ad(space, spins):
    plaque = nib.load(DATA / "AD" / "resliced_AD_map_AAP_PSI_13mo.nii.gz").get_fdata()
    flat = {"notebook": plaque.flatten(), "aligned": plaque.transpose(2, 1, 0).flatten()}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # nilearn warns about the NaN background
        atrophy = transforms.mni152_to_mni152(str(DATA / "AD" / "0004_T_NC_vs_AD.nii"),
                                              target=space.atlas, method="linear").get_fdata()
    atrophy = np.nan_to_num(atrophy)[:50]
    real = stats.zscore(atrophy[space.atlas.get_fdata()[:50] > 0])

    human_cx = np.isin(space.human_label, HUMAN_CORTEX + HUMAN_HIPPOCAMPUS)
    cx_positions = MOUSE_HIPPOCAMPUS + MOUSE_ISOCORTEX
    mouse_cx = space.mouse_rows(cx_positions)

    def cortex_volume(values):
        half = np.zeros(len(space.human_label))
        half[human_cx] = values
        return space.mirror(half)

    def cortex_translation(weights):
        return cortex_volume(stats.zscore(space.translate(weights, mouse_cx, human_cx)))

    def scaled(img):
        return nib.Nifti1Image(minmax(img.get_fdata()), img.affine)

    def scaled_surface(img, name):
        nib.save(img, OUT / "maps" / f"{name}.nii.gz")
        return to_fsaverage10k(scaled(img), name)

    real_surface = scaled_surface(cortex_volume(real[human_cx]), "ad_human_atrophy_cortex")
    rows = [Row("Human AD atrophy, cortex (Lee et al. 2020)", stats.zscore(real_surface[0].agg_data()),
                note="measured in humans,\nno mouse input")]
    out = {"paper_whole_brain_r": PAPER["ad_whole_brain_r"], "paper_cortex_r": PAPER["ad_cortex_r"]}

    for variant, values in flat.items():
        whole = stats.zscore(space.translate(values[space.mouse_mask]))
        if variant == "notebook":
            # Figure5.ipynb cell 12: full-volume values at masked-voxel indices, listed
            # region by region, against similarity rows in ascending voxel order.
            listed = np.concatenate([np.flatnonzero(space.mouse_region == r)
                                     for r in space.mouse_order[np.sort(cx_positions)]])
            weights = values[listed]
        else:
            weights = values[space.mouse_mask][mouse_cx]

        whole_surface = scaled_surface(space.mirror(whole), f"ad_translated_whole_brain_{variant}")
        cortex_surface = scaled_surface(cortex_translation(weights), f"ad_translated_cortex_{variant}")
        r_whole, p_whole = spin_test(real_surface, whole_surface, spins)
        r_cortex, p_cortex = spin_test(real_surface, cortex_surface, spins)
        positive = real > 0  # the notebook's volumetric comparison keeps these voxels only
        out[variant] = {
            "volume_whole_brain_r": float(np.corrcoef(real, whole)[0, 1]),
            "volume_whole_brain_r_where_atrophy_positive": float(np.corrcoef(real[positive], whole[positive])[0, 1]),
            "surface_whole_brain_translation": {"r": r_whole, "p_spin": p_whole},
            "surface_cortex_translation": {"r": r_cortex, "p_spin": p_cortex},
        }
        used = np.full(len(space.m), np.nan)  # the plaque value each cortex voxel ends up with
        used[mouse_cx] = weights
        rows.append(Row(f"Translated mouse APP-PS1 plaque, cortex only, {variant}  (r = {r_cortex:+.2f})",
                        stats.zscore(cortex_surface[0].agg_data()), ((used, SEQUENTIAL, 0, 255),),
                        "plaque density as read\ndarker = more"))

    # Control: the same comparison with the plaque pattern removed from the mouse side,
    # either flattened to a constant or shuffled across the mouse cortex voxels.
    def control_r(weights):
        surf = transforms.mni152_to_fsaverage(scaled(cortex_translation(weights)), "10k")
        return float(nm_stats.compare_images(real_surface, surf))

    rng = np.random.default_rng(0)
    aligned = flat["aligned"][space.mouse_mask][mouse_cx]
    shuffled = [control_r(rng.permutation(aligned)) for _ in range(N_SHUFFLE)]
    uniform_whole = stats.zscore(space.translate(np.ones(len(space.m))))
    out["controls"] = {
        "surface_cortex_r_uniform_weights": control_r(np.ones(len(aligned))),
        "surface_cortex_r_shuffled_plaque": {"mean": float(np.mean(shuffled)), "sd": float(np.std(shuffled)),
                                             "n": N_SHUFFLE},
        "volume_whole_brain_r_uniform_weights": float(np.corrcoef(real, uniform_whole)[0, 1]),
        "plaque_in_mouse_cortex": {"mean": float(aligned.mean()), "sd": float(aligned.std()), "scale_max": 255},
    }
    plot_maps(space, rows, OUT / "fig5a_ad.png", DIVERGING, True, "z-score")
    return out


def main():
    global OUT, FIGURES
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help='embedding folder, or "genes"')
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("steps", nargs="*", default=list(STEPS))
    args = ap.parse_args()
    assert set(args.steps) <= set(STEPS), args.steps
    OUT, FIGURES, steps = args.out.resolve(), not args.no_figures, args.steps

    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    space = Space(args.features)
    results_path = OUT / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    spins = None
    if {"pca", "ad"} & set(steps):
        spins = nulls.alexander_bloch(None, atlas="fsaverage", density="10k",
                                      n_perm=N_PERM, seed=SPIN_SEED)
    for step in steps:
        print(f"[{step}]", flush=True)
        if step == "seeds":
            results[step] = run_seeds(space)
        elif step == "diff":
            results[step] = run_diff(space)
        elif step == "pca":
            results[step] = run_pca(space, spins)
        elif step == "ad":
            results[step] = run_ad(space, spins)
    results_path.write_text(json.dumps(results, indent=2))
    print(json.dumps({s: results[s] for s in steps}, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

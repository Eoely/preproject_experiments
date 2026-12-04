"""Assemble the inputs for retraining into data.ign/ and record what they are.

Inputs (not copied into this folder, see README):
  mouse  dl_mouse_human/exps/e4_cortical_layers/analysis/mouse_gene_expression_p56labels.csv
         51,219 voxels x 2,835 genes plus label columns, already scaled by the authors.
         Same rows, order and Region67 labels as the shipped mouse embeddings.
  human  dl_mouse_human/data/mouse_human/data.ign/human_expression_regenerated/
         expression_2mm_left.npy + genes.txt, from scripts/human_expression.py
         (72,626 left-hemisphere 2 mm voxels x 2,834 genes, unscaled; HKDC1 is missing).

Outputs in data.ign/:
  mouse_expression.csv       symlink to the mouse CSV (read by the authors' GeneDataset)
  genes_shared.csv           header-only CSV of the 2,834 shared genes in mouse column order.
                             The authors' GeneDataset keeps the mouse columns found in this
                             header, which is how it drops HKDC1.
  human_expression_scaled.npy  float32, genes in the same order, scaled as in the paper:
                             z-score across genes per voxel, then de-mean each gene.
  human_region.npy           atlas label of each human voxel (left half, C order)
  manifest.json              shapes, gene list, checksums

Run in the dl_mouse_human env:
  conda run -n dl_mouse_human python scripts/prepare_data.py [--repo PATH]
"""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
DEFAULT_REPO = HERE.parent / "existing_repos" / "dl_mouse_human"


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--out", type=Path, default=HERE / "data.ign")
    args = ap.parse_args()
    repo, out = args.repo.resolve(), args.out
    out.mkdir(parents=True, exist_ok=True)

    mouse_csv = repo / "exps" / "e4_cortical_layers" / "analysis" / "mouse_gene_expression_p56labels.csv"
    human_dir = repo / "data" / "mouse_human" / "data.ign" / "human_expression_regenerated"
    data = repo / "data" / "mouse_human"

    # Gene lists. The mouse CSV's first column is an unnamed row index.
    mouse_cols = pd.read_csv(mouse_csv, index_col=0, nrows=0).columns
    mouse_genes = [c for c in mouse_cols if not c.startswith("Region")]
    human_genes = (human_dir / "genes.txt").read_text().split()
    assert len(mouse_genes) == len(set(mouse_genes)) == 2835
    assert len(human_genes) == len(set(human_genes))
    shared = [g for g in mouse_genes if g in set(human_genes)]
    missing = sorted(set(mouse_genes) - set(human_genes))
    assert set(human_genes) <= set(mouse_genes)
    assert missing == ["HKDC1"], missing
    # vae_human_expression.py writes genes in mouse column order; the alignment below does
    # not rely on that, but check it so a reordering upstream would be noticed.
    assert human_genes == shared

    link = out / "mouse_expression.csv"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(mouse_csv)
    pd.DataFrame(columns=shared).to_csv(out / "genes_shared.csv", index=False)

    # Human: align columns by name, then the paper's scaling (p. 4): "z-score across all genes
    # for each voxel, and subtracting the mean across voxels for each gene" (population SD,
    # as in sklearn's StandardScaler used for the mouse data).
    raw = np.load(human_dir / "expression_2mm_left.npy").astype(np.float64)
    col = {g: i for i, g in enumerate(human_genes)}
    raw = raw[:, [col[g] for g in shared]]
    assert np.isfinite(raw).all()
    scaled = (raw - raw.mean(axis=1, keepdims=True)) / raw.std(axis=1, keepdims=True)
    scaled -= scaled.mean(axis=0, keepdims=True)
    np.save(out / "human_expression_scaled.npy", scaled.astype(np.float32))

    # Human voxel order: left half of the 129-region atlas in C order, as used by
    # vae_human_expression.py (np.argwhere) and vae_surface.py (boolean mask). Check it
    # against the Region column of the shipped human embeddings.
    atlas = nib.load(data / "full_atlas_129_regions_resampled_2mm.nii.gz").get_fdata()
    half = atlas[:50]
    region = half[half > 0].astype(int)
    shipped = pd.read_csv(data / "vae_emb" / "human_voxel_2mm_encoding.csv", usecols=["Region"])
    assert len(region) == len(scaled) == len(shipped)
    assert np.array_equal(region, shipped["Region"].to_numpy().astype(int))
    np.save(out / "human_region.npy", region)

    # Mouse: check the label column against the shipped mouse embeddings.
    labels = pd.read_csv(mouse_csv, usecols=["Region67"])["Region67"].to_numpy()
    shipped_m = pd.read_csv(data / "vae_emb" / "mouse_voxel_encoding.csv", usecols=["Region"])
    assert np.array_equal(labels, shipped_m["Region"].to_numpy())

    manifest = {
        "mouse_csv": str(mouse_csv),
        "mouse_csv_sha256": sha256(mouse_csv),
        "mouse_voxels": int(len(labels)),
        "mouse_regions": int(pd.Series(labels).nunique()),
        "human_npy": str(human_dir / "expression_2mm_left.npy"),
        "human_npy_sha256": sha256(human_dir / "expression_2mm_left.npy"),
        "human_voxels": int(len(region)),
        "genes_shared": len(shared),
        "genes_missing_in_human": missing,
        "human_scaled_row_mean_absmax": float(np.abs(scaled.mean(axis=1)).max()),
        "human_scaled_col_mean_absmax": float(np.abs(scaled.mean(axis=0)).max()),
        "outputs_sha256": {p: sha256(out / p) for p in
                           ["genes_shared.csv", "human_expression_scaled.npy", "human_region.npy"]},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

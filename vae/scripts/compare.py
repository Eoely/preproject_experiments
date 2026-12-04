"""How alike are the mouse x human similarity matrices of different embedding sets?

Each embedding set is normalised as in Compute_Similarity.ipynb and surface.py: z-score every
feature per species, then standardise each voxel's feature vector to mean 0 and norm 1. The
similarity matrix is then S = M @ H.T (51,219 mouse x 72,626 human voxels, the Pearson
correlation across features). It has 3.7e9 entries, but the Pearson correlation between two
such matrices needs only feature x feature products:

    sum(S)     = (1'M)(H'1)                (a scalar)
    sum(S*S)   = sum((M'M) * (H'H))
    sum(S1*S2) = sum((M1'M2) * (H1'H2))

so nothing is approximated. The same is done for the region-level matrix (mean similarity
between each mouse Region67 region and each human atlas region), which is
(G_m M)(G_h H)' with G the row-averaging matrices.

The script first checks the identities against an explicit computation on a random subsample.

Usage:
  python scripts/compare.py --out results/similarity_agreement.json \
      shipped=../existing_repos/dl_mouse_human/data/mouse_human/vae_emb \
      paper_s0=runs.ign/paper/seed0/encoding ... genes=genes
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent.parent
REPO = HERE.parent / "existing_repos" / "dl_mouse_human"
MOUSE_EXPR = REPO / "exps" / "e4_cortical_layers" / "analysis" / "mouse_gene_expression_p56labels.csv"
PREPARED = HERE / "data.ign"


def row_standardise(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def load(source):
    """Normalised factors (M, H) and region labels, as surface.Space builds them."""
    if source == "genes":
        expr = pd.read_csv(MOUSE_EXPR, index_col=0)
        genes = list(pd.read_csv(PREPARED / "genes_shared.csv").columns)
        m, m_reg = expr[genes].to_numpy(dtype=float), expr["Region67"].to_numpy()
        del expr
        h = np.load(PREPARED / "human_expression_scaled.npy").astype(float)
        h_reg = np.load(PREPARED / "human_region.npy")
    else:
        mouse = pd.read_csv(Path(source) / "mouse_voxel_encoding.csv")
        human = pd.read_csv(Path(source) / "human_voxel_2mm_encoding.csv")
        m, m_reg = mouse.drop(columns="Region").to_numpy(dtype=float), mouse["Region"].to_numpy()
        h, h_reg = human.drop(columns="Region").to_numpy(dtype=float), human["Region"].to_numpy().astype(int)
    return row_standardise(stats.zscore(m)), row_standardise(stats.zscore(h)), m_reg, h_reg


def moments(m, h):
    n = m.shape[0] * h.shape[0]
    total = m.sum(axis=0) @ h.sum(axis=0)
    square = np.sum((m.T @ m) * (h.T @ h))
    return n, total, square


def corr_factored(f1, f2):
    """Pearson correlation between f1[0] @ f1[1].T and f2[0] @ f2[1].T over all entries."""
    (m1, h1), (m2, h2) = f1, f2
    n, s1, q1 = moments(m1, h1)
    _, s2, q2 = moments(m2, h2)
    cross = np.sum((m1.T @ m2) * (h1.T @ h2))
    mean1, mean2 = s1 / n, s2 / n
    cov = cross / n - mean1 * mean2
    return float(cov / np.sqrt((q1 / n - mean1 ** 2) * (q2 / n - mean2 ** 2)))


def averaging(labels, order):
    g = (labels[None, :] == order[:, None]).astype(float)
    return g / g.sum(axis=1, keepdims=True)


def self_check(factors, rng):
    names = list(factors)
    a, b = names[0], names[-1]
    rows = rng.choice(factors[a][0].shape[0], 1500, replace=False)
    cols = rng.choice(factors[a][1].shape[0], 2000, replace=False)
    sub = {k: (factors[k][0][rows], factors[k][1][cols]) for k in (a, b)}
    explicit = np.corrcoef((sub[a][0] @ sub[a][1].T).ravel(), (sub[b][0] @ sub[b][1].T).ravel())[0, 1]
    factored = corr_factored(sub[a], sub[b])
    assert abs(explicit - factored) < 1e-9, (explicit, factored)
    return {"pair": [a, b], "explicit": float(explicit), "factored": factored}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("sets", nargs="+", help="name=folder, or name=genes")
    args = ap.parse_args()
    sources = dict(s.split("=", 1) for s in args.sets)
    if len(sources) != len(args.sets):
        sys.exit("duplicate set names")

    factors, regions, region_mats = {}, None, {}
    for name, source in sources.items():
        m, h, m_reg, h_reg = load(source)
        if regions is None:
            regions = (m_reg, h_reg, np.unique(m_reg), np.unique(h_reg))
            g_m, g_h = averaging(m_reg, regions[2]), averaging(h_reg, regions[3])
        assert np.array_equal(m_reg, regions[0]) and np.array_equal(h_reg, regions[1]), name
        factors[name] = (m, h)
        region_mats[name] = (g_m @ m) @ (g_h @ h).T
        print("loaded", name, m.shape, h.shape, flush=True)

    check = self_check(factors, np.random.default_rng(0))
    names = list(factors)
    voxel = np.eye(len(names))
    region = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            voxel[i, j] = voxel[j, i] = corr_factored(factors[names[i]], factors[names[j]])
            region[i, j] = region[j, i] = np.corrcoef(region_mats[names[i]].ravel(),
                                                      region_mats[names[j]].ravel())[0, 1]
    result = {
        "sets": sources,
        "voxel_level_r": pd.DataFrame(voxel, names, names).round(6).to_dict(),
        "region_level_r": pd.DataFrame(region, names, names).round(6).to_dict(),
        "n_mouse_voxels": int(len(regions[0])), "n_human_voxels": int(len(regions[1])),
        "n_mouse_regions": int(len(regions[2])), "n_human_regions": int(len(regions[3])),
        "self_check": check,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(pd.DataFrame(voxel, names, names).round(3).to_string())


if __name__ == "__main__":
    main()

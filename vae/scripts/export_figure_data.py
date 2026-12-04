"""Copy the small pieces of run output that results/figures.ipynb needs into results/, so the
notebook runs from the committed folder alone (runs.ign/ is git-ignored).

Writes
  results/training_curves.csv          per run and epoch: logged train and validation accuracy
  results/maps_fig4g_fsaverage10k_L.npz  left-hemisphere fsaverage 10k values (as written by
                                       surface.py) of the human cortical gene PC1 and of the
                                       translated mouse PC2 for shipped, genes and every run

Usage: python scripts/export_figure_data.py
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
RUNS, ANALYSIS, RESULTS = HERE / "runs.ign", HERE / "runs.ign" / "analysis", HERE / "results"
ARMS, SEEDS = ["paper", "repo", "paper_literal"], range(5)


def gii(name, map_name):
    return nib.load(ANALYSIS / name / "maps" / f"{map_name}_fsaverage10k_L.func.gii").agg_data().astype(np.float32)


def main():
    rows = []
    for arm in ARMS:
        for s in SEEDS:
            logs = list((RUNS / arm / f"seed{s}" / "csv").glob("version_*/metrics.csv"))
            assert len(logs) == 1, logs
            per_epoch = pd.read_csv(logs[0]).groupby("epoch")[["hp/train_acc", "hp/val_acc"]].max()
            for epoch, r in per_epoch.iterrows():
                rows.append({"arm": arm, "seed": s, "epoch": int(epoch),
                             "train_acc": r["hp/train_acc"], "val_acc": r["hp/val_acc"]})
    pd.DataFrame(rows).to_csv(RESULTS / "training_curves.csv", index=False)

    maps = {"human_pc1": gii("shipped", "human_cortex_pc1")}
    names = ["shipped", "genes"] + [f"{a}_s{s}" for a in ARMS for s in SEEDS]
    for name in names:
        # Every set must carry the same human map (it does not depend on the embeddings).
        assert np.array_equal(gii(name, "human_cortex_pc1"), maps["human_pc1"]), name
        maps[name] = gii(name, "translated_mouse_cortex_pc2")
    np.savez_compressed(RESULTS / "maps_fig4g_fsaverage10k_L.npz", **maps)
    print("wrote", RESULTS / "training_curves.csv", len(rows), "rows;",
          RESULTS / "maps_fig4g_fsaverage10k_L.npz", len(maps), "maps")


if __name__ == "__main__":
    main()

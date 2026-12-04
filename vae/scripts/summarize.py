"""Collect training metrics, surface results and similarity agreement into one table.

Reads
  runs.ign/{arm}/seed{s}/metrics.json            from train_encode.py
  runs.ign/analysis/{name}/results.json, maps/  from surface.py, for name in
      shipped, genes, {arm}_s{seed} (z encoding), {arm}_s{seed}_mu (mu encoding)
  results/similarity_agreement.json             from compare.py
and writes results/summary.json. Criteria R1, R2 and T1 are those in
README.md; they are evaluated here exactly as written there.

Usage: python scripts/summarize.py [--arms paper repo] [--seeds 0 1 2 3 4]
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent.parent
RUNS = HERE / "runs.ign"
ANALYSIS = RUNS / "analysis"
RESULTS = HERE / "results"
ALPHA = 0.05  # paper, p. 9: "two-sided tests with a threshold of p < 0.05"
PAPER = {"train_acc_max": 0.87, "val_acc_max": 0.70, "pca_r": 0.9, "ad_cortex_r": 0.22}


def load_json(path):
    return json.loads(Path(path).read_text())


def surface_numbers(res):
    pc2 = res["pca"]["translated_mouse_pc2_vs_human_pc1"]
    ad = res["ad"]["aligned"]["surface_cortex_translation"]
    ad_nb = res["ad"]["notebook"]["surface_cortex_translation"]
    return {
        "pca_pc2_r": pc2["surface_r"], "pca_pc2_p": pc2["p_spin"],
        "ad_cortex_r": ad["r"], "ad_cortex_p": ad["p_spin"],
        "ad_cortex_notebook_r": ad_nb["r"], "ad_cortex_notebook_p": ad_nb["p_spin"],
        "ad_uniform_weights_r": res["ad"]["controls"]["surface_cortex_r_uniform_weights"],
        "ad_shuffled_mean_r": res["ad"]["controls"]["surface_cortex_r_shuffled_plaque"]["mean"],
        "seeds": {k: {"top3": v["top_human_regions"], "target_kept": v["share_of_target_voxels_kept"],
                      "cortex_kept": v["share_of_cortex_voxels_kept"]} for k, v in res["seeds"].items()},
    }


def gii_left(folder, name):
    return nib.load(folder / "maps" / f"{name}_fsaverage10k_L.func.gii").agg_data().astype(float)


def map_agreement(name, ref="shipped"):
    """Correlation of this set's maps with the reference set's maps, map by map."""
    a, b = ANALYSIS / name, ANALYSIS / ref
    out = {}
    da, db = np.load(a / "maps" / "diff_maps_fsaverage5.npz"), np.load(b / "maps" / "diff_maps_fsaverage5.npz")
    out["fig4d_diff_maps"] = {k: float(np.corrcoef(da[k], db[k])[0, 1]) for k in db.files}
    sa, sb = np.load(a / "maps" / "seed_translations_voxel.npz"), np.load(b / "maps" / "seed_translations_voxel.npz")
    out["fig3_seed_translations"] = {k: float(np.corrcoef(sa[k], sb[k])[0, 1]) for k in sb.files}
    for key, gii in (("fig4g_translated_pc2", "translated_mouse_cortex_pc2"),
                     ("fig5a_translated_ad_cortex", "ad_translated_cortex_aligned")):
        x, y = gii_left(a, gii), gii_left(b, gii)
        keep = (x != 0) & (y != 0)  # vertices that sample cortex in both
        out[key] = float(np.corrcoef(x[keep], y[keep])[0, 1])
    return out


def spread(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["paper", "repo", "paper_literal"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    summary = {"paper": PAPER, "alpha": ALPHA,
               "shipped": surface_numbers(load_json(ANALYSIS / "shipped" / "results.json")),
               "genes": surface_numbers(load_json(ANALYSIS / "genes" / "results.json")),
               "genes_maps_vs_shipped": map_agreement("genes"),
               "arms": {}}
    agreement = load_json(RESULTS / "similarity_agreement.json")
    vox = agreement["voxel_level_r"]
    reg = agreement["region_level_r"]

    for arm in args.arms:
        runs = {}
        for s in args.seeds:
            name = f"{arm}_s{s}"
            m = load_json(RUNS / arm / f"seed{s}" / "metrics.json")
            assert m["arm"] == arm and m["seed"] == s and not m["smoke"] and m["max_epochs_override"] is None
            runs[name] = {
                "training": {"logged": m["logged"], "final_model_eval_mode": m["final_model_eval_mode"],
                             "epochs_run": m["epochs_run"], "gpu": m["environment"]["gpu"]},
                "z": surface_numbers(load_json(ANALYSIS / name / "results.json")),
                "mu": surface_numbers(load_json(ANALYSIS / f"{name}_mu" / "results.json")),
                "maps_vs_shipped": map_agreement(name),
                "similarity_vs_shipped": {"voxel_r": vox[name]["shipped"], "region_r": reg[name]["shipped"],
                                          "voxel_r_mu": vox[f"{name}_mu"]["shipped"],
                                          "voxel_r_z_vs_own_mu": vox[name][f"{name}_mu"]},
            }
        names = list(runs)
        seed_pairs = [vox[a][b] for i, a in enumerate(names) for b in names[i + 1:]]
        seed_pairs_region = [reg[a][b] for i, a in enumerate(names) for b in names[i + 1:]]
        z = {k: [r["z"][k] for r in runs.values()] for k in ("pca_pc2_r", "pca_pc2_p", "ad_cortex_r", "ad_cortex_p")}

        criteria = {
            "R1": {"per_seed_significant": [p < ALPHA for p in z["pca_pc2_p"]],
                   "holds": all(p < ALPHA for p in z["pca_pc2_p"]),
                   "abs_r": spread(np.abs(z["pca_pc2_r"])), "paper_r": PAPER["pca_r"],
                   "paper_r_inside_seed_range": bool(min(np.abs(z["pca_pc2_r"])) <= PAPER["pca_r"]
                                                     <= max(np.abs(z["pca_pc2_r"])))},
            "R2": {"per_seed_positive_and_significant": [r > 0 and p < ALPHA
                                                         for r, p in zip(z["ad_cortex_r"], z["ad_cortex_p"])],
                   "holds": all(r > 0 and p < ALPHA for r, p in zip(z["ad_cortex_r"], z["ad_cortex_p"])),
                   "r": spread(z["ad_cortex_r"]), "paper_r": PAPER["ad_cortex_r"],
                   "paper_r_inside_seed_range": bool(min(z["ad_cortex_r"]) <= PAPER["ad_cortex_r"]
                                                     <= max(z["ad_cortex_r"]))},
            "T1": {"vs_shipped": {n: vox[n]["shipped"] for n in names},
                   "seed_vs_seed": spread(seed_pairs),
                   "holds_per_seed": [min(seed_pairs) <= vox[n]["shipped"] <= max(seed_pairs) for n in names],
                   "holds": all(min(seed_pairs) <= vox[n]["shipped"] <= max(seed_pairs) for n in names),
                   "region_level": {"vs_shipped": spread([reg[n]["shipped"] for n in names]),
                                    "seed_vs_seed": spread(seed_pairs_region)}},
        }
        summary["arms"][arm] = {"runs": runs, "criteria": criteria}

    summary["T2_genes"] = {"voxel_r_vs_shipped": vox["genes"]["shipped"],
                           "region_r_vs_shipped": reg["genes"]["shipped"],
                           "pca_pc2": [summary["genes"]["pca_pc2_r"], summary["genes"]["pca_pc2_p"]],
                           "ad_cortex": [summary["genes"]["ad_cortex_r"], summary["genes"]["ad_cortex_p"]]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_markdown(summary, vox, reg)
    print(json.dumps({arm: v["criteria"] for arm, v in summary["arms"].items()}, indent=2))
    print("T2", json.dumps(summary["T2_genes"]))


def fmt(values, digits=2):
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.{digits}f} [{v.min():.{digits}f}, {v.max():.{digits}f}]"


DISPLAY = {"paper": "Paper, as coded", "repo": "Repo defaults", "paper_literal": "Paper, as written"}


def write_markdown(summary, vox, reg):
    """results/summary.md: the tables for the report, generated from the JSON (no hand-copied numbers)."""
    arms = summary["arms"]
    name = {a: f"{DISPLAY.get(a, a)} (`{a}`)" for a in arms}
    sh, ge = summary["shipped"], summary["genes"]
    nseed = {a: len(A["runs"]) for a, A in arms.items()}
    head = "| | Paper | Released | " + " | ".join(name[a] for a in arms) + " | Genes only |"
    rule = "|---|---|---|" + "---|" * len(arms) + "---|"

    def runs(arm, key, part="z"):
        return [r[part][key] for r in arms[arm]["runs"].values()]

    def sig(arm, rkey, pkey, positive=False):
        ok = [(r > 0 or not positive) and p < ALPHA for r, p in zip(runs(arm, rkey), runs(arm, pkey))]
        return f"{sum(ok)}/{len(ok)}"

    L = ["# Results",
         "",
         "Generated by `scripts/summarize.py` from `summary.json` and `similarity_agreement.json`. Do not edit by hand.",
         "Names: Released = the authors' published embeddings (`shipped` in the code); Genes only = the 2,834 genes",
         "as features, no model (`genes`); arms as in README.md, with their code names in brackets.",
         "Arm columns: mean [min, max] over the seeds. Encodings: the sampled `z` (the `mu` results are in",
         "`summary.json`; the two agree to r >= 0.9998 because the posterior standard deviation collapsed to ~0.01).",
         "p-values: spin test, `alexander_bloch`, 1000 permutations (smallest possible p = 0.001).",
         "",
         "## Criteria (README.md)",
         "",
         "| Arm | R1: Fig. 4g significant in every seed | R2: Fig. 5a positive and significant in every seed | T1: vs released within seed-vs-seed range |",
         "|---|---|---|---|"]
    for a, A in arms.items():
        c = A["criteria"]
        L.append(f"| {name[a]} | {'holds' if c['R1']['holds'] else 'does not hold'} ({sum(c['R1']['per_seed_significant'])}/{nseed[a]}) "
                 f"| {'holds' if c['R2']['holds'] else 'does not hold'} ({sum(c['R2']['per_seed_positive_and_significant'])}/{nseed[a]}) "
                 f"| {'holds' if c['T1']['holds'] else 'does not hold'} ({sum(c['T1']['holds_per_seed'])}/{nseed[a]}) |")

    L += ["", "## The paper's results", "", head, rule]
    L.append("| Fig. 4g: \\|r\\|, translated mouse PC2 vs human PC1 | 0.90 (p < 0.001) "
             f"| {abs(sh['pca_pc2_r']):.2f} (p = {sh['pca_pc2_p']:.3f}) | "
             + " | ".join(f"{fmt(np.abs(runs(a, 'pca_pc2_r')))}, p < 0.05 in {sig(a, 'pca_pc2_r', 'pca_pc2_p')}" for a in arms)
             + f" | {abs(ge['pca_pc2_r']):.2f} (p = {ge['pca_pc2_p']:.3f}) |")
    L.append("| Fig. 5a: r, translated plaque vs AD atrophy, cortex | 0.22 (p < 0.001) "
             f"| {sh['ad_cortex_r']:.2f} (p = {sh['ad_cortex_p']:.3f}) | "
             + " | ".join(f"{fmt(runs(a, 'ad_cortex_r'))}, r > 0 and p < 0.05 in {sig(a, 'ad_cortex_r', 'ad_cortex_p', True)}" for a in arms)
             + f" | {ge['ad_cortex_r']:.2f} (p = {ge['ad_cortex_p']:.3f}) |")
    L.append("| Fig. 5a with the notebook's indexing | | "
             f"{sh['ad_cortex_notebook_r']:.2f} (p = {sh['ad_cortex_notebook_p']:.3f}) | "
             + " | ".join(f"{fmt(runs(a, 'ad_cortex_notebook_r'))}, in {sig(a, 'ad_cortex_notebook_r', 'ad_cortex_notebook_p', True)}" for a in arms)
             + f" | {ge['ad_cortex_notebook_r']:.2f} (p = {ge['ad_cortex_notebook_p']:.3f}) |")
    L.append("| Fig. 5a control: same r with uniform plaque weights | | "
             f"{sh['ad_uniform_weights_r']:.2f} | " + " | ".join(fmt(runs(a, 'ad_uniform_weights_r')) for a in arms)
             + f" | {ge['ad_uniform_weights_r']:.2f} |")
    diff = {a: np.subtract(runs(a, "ad_cortex_r"), runs(a, "ad_uniform_weights_r")) for a in arms}
    L.append("| Fig. 5a: r minus the uniform-weights control | | "
             f"{sh['ad_cortex_r'] - sh['ad_uniform_weights_r']:+.3f} | " + " | ".join(fmt(diff[a], 3) for a in arms)
             + f" | {ge['ad_cortex_r'] - ge['ad_uniform_weights_r']:+.3f} |")

    L += ["", "## Training (paper, p. 5: max accuracy over 150 epochs, train 0.87, validation 0.70)", "",
          "| Arm | Epochs | Logged max train acc | Logged max val acc (micro) | Final model, val acc macro / micro |",
          "|---|---|---|---|---|"]
    for a, A in arms.items():
        t = [r["training"] for r in A["runs"].values()]
        L.append(f"| {name[a]} | {t[0]['epochs_run']} | {fmt([x['logged']['train_acc_max'] for x in t])} ({t[0]['logged']['train_acc_average']}) "
                 f"| {fmt([x['logged']['val_acc_max'] for x in t])} "
                 f"| {fmt([x['final_model_eval_mode']['val']['macro'] for x in t])} / {fmt([x['final_model_eval_mode']['val']['micro'] for x in t])} |")

    L += ["", "## Similarity-matrix agreement (Pearson r over all 51,219 x 72,626 voxel pairs; region level in brackets)", "",
          "| Arm | vs released | seed vs seed | vs genes only |", "|---|---|---|---|"]
    for a, A in arms.items():
        names = list(A["runs"])
        pairs = [(x, y) for i, x in enumerate(names) for y in names[i + 1:]]
        L.append(f"| {name[a]} | {fmt([vox[n]['shipped'] for n in names])} ({fmt([reg[n]['shipped'] for n in names])}) "
                 f"| {fmt([vox[x][y] for x, y in pairs])} ({fmt([reg[x][y] for x, y in pairs])}) "
                 f"| {fmt([vox[n]['genes'] for n in names])} ({fmt([reg[n]['genes'] for n in names])}) |")
    L.append(f"| Released | | | {vox['shipped']['genes']:.2f} ({reg['shipped']['genes']:.2f}) |")
    arm_list = list(arms)
    for i, a in enumerate(arm_list):
        for b in arm_list[i + 1:]:
            cross = [vox[x][y] for x in arms[a]["runs"] for y in arms[b]["runs"]]
            L.append(f"| {name[a]} x {name[b]} | | {fmt(cross)} (across arms) | |")

    L += ["", "## Maps compared with the released embeddings' maps (Pearson r)", "",
          "| | " + " | ".join(name[a] for a in arms) + " | Genes only |", "|---|" + "---|" * len(arms) + "---|"]
    gm = summary["genes_maps_vs_shipped"]
    ms = {a: [r["maps_vs_shipped"] for r in A["runs"].values()] for a, A in arms.items()}
    L.append("| Fig. 4d difference maps (mean of 6) | " + " | ".join(fmt([np.mean(list(x["fig4d_diff_maps"].values())) for x in ms[a]]) for a in arms)
             + f" | {np.mean(list(gm['fig4d_diff_maps'].values())):.2f} |")
    L.append("| Fig. 3 seed translations (mean of 7) | " + " | ".join(fmt([np.mean(list(x["fig3_seed_translations"].values())) for x in ms[a]]) for a in arms)
             + f" | {np.mean(list(gm['fig3_seed_translations'].values())):.2f} |")
    L.append("| Fig. 4g translated PC2 | " + " | ".join(fmt([x["fig4g_translated_pc2"] for x in ms[a]]) for a in arms)
             + f" | {gm['fig4g_translated_pc2']:.2f} |")
    L.append("| Fig. 5a translated plaque, cortex | " + " | ".join(fmt([x["fig5a_translated_ad_cortex"] for x in ms[a]]) for a in arms)
             + f" | {gm['fig5a_translated_ad_cortex']:.2f} |")

    L += ["", "## Fig. 3/4a-c seeds: selectivity = share of target voxels kept - share of cortex voxels kept (0.6 cutoff)", "",
          "| Mouse seed | Released | " + " | ".join(name[a] for a in arms) + " | Genes only |", "|---|---|" + "---|" * len(arms) + "---|"]
    for k in sh["seeds"]:
        def sel(d):
            return d[k]["target_kept"] - d[k]["cortex_kept"]
        L.append(f"| {k} | {sel(sh['seeds']):+.2f} | "
                 + " | ".join(fmt([sel(r["z"]["seeds"]) for r in A["runs"].values()]) for A in arms.values())
                 + f" | {sel(ge['seeds']):+.2f} |")
    L.append("")
    L.append("Top-3 human regions for the mouse visual areas: Released: " + ", ".join(sh["seeds"]["Visual areas"]["top3"]) + ".")
    for a, A in arms.items():
        L.append(f"{name[a]}: " + "; ".join(f"s{n.rsplit('_s', 1)[1]}: " + ", ".join(r["z"]["seeds"]["Visual areas"]["top3"])
                                       for n, r in A["runs"].items()) + ".")
    (RESULTS / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

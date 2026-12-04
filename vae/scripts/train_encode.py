"""Train the authors' VAE on the shipped mouse matrix, then encode mouse and human voxels.

Replays the training part of vendor/e3_vae_540c846/main.py with the authors' classes, unchanged:
seed_everything -> GetWeights (if weights) -> LitNet / LitNet_w -> MouseHumanDataModule ->
Trainer.fit -> LitNet.load_from_checkpoint("last.ckpt"). Differences from main.py, all needed
to run it on the data we have, and none of them touching the model or its training:
  - in_channels is the number of shared genes (2834) instead of the hardcoded 2835;
  - data paths point at data.ign/ (see prepare_data.py);
  - a CSVLogger is added next to their TensorBoardLogger, and the progress bar is off;
  - encoding is a direct forward pass in eval mode, which is what their predict_step does,
    so that both the sampled z (what the authors shipped) and mu can be saved.

The script checks itself as it goes: the train/validation split is replayed from the seed and
compared element by element with the split the authors' data module drew, which also proves
that our mouse array equals their GeneDataset's; the reloaded checkpoint must reproduce the
trained model's outputs; and encoding must not depend on batch size.

Usage (from the vae folder):
  python scripts/train_encode.py --arm paper --seed 0 --out runs.ign/paper/seed0
  python scripts/train_encode.py --arm repo  --seed 0 --out runs.ign/smoke --smoke
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent.parent
VENDOR = HERE / "vendor" / "e3_vae_540c846"
sys.path.insert(0, str(VENDOR))

import lightning  # noqa: E402
import lightning.pytorch as pl  # noqa: E402
from lightning.pytorch import seed_everything  # noqa: E402
from lightning.pytorch.callbacks import ModelCheckpoint  # noqa: E402
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

import dataset as authors_dataset  # noqa: E402
import model as authors_model  # noqa: E402
from dataset import GetWeights, MouseHumanDataModule  # noqa: E402
from model import LitNet, LitNet_w  # noqa: E402

assert Path(authors_model.__file__).resolve().parent == VENDOR
assert Path(authors_dataset.__file__).resolve().parent == VENDOR


def shared_genes(data_dir):
    """The mouse gene columns that GeneDataset keeps: those found in the header file, in mouse order."""
    mouse_cols = pd.read_csv(data_dir / "mouse_expression.csv", nrows=0).columns
    header = set(pd.read_csv(data_dir / "genes_shared.csv").columns)
    genes = [c for c in mouse_cols if not c.startswith("Region") and c in header]
    assert genes == list(pd.read_csv(data_dir / "genes_shared.csv").columns)
    return genes


def build_config(arm, seed, data_dir, n_genes, smoke, max_epochs):
    layers = []
    while arm is not None:  # an arm file may name a parent arm with `inherits:`
        layer = OmegaConf.to_container(OmegaConf.load(HERE / "configs" / f"arm_{arm}.yaml"))
        arm = layer.pop("inherits", None)
        layers.insert(0, OmegaConf.create(layer))
    cfg = OmegaConf.merge(OmegaConf.load(VENDOR / "config.yaml"), *layers)
    cfg = OmegaConf.to_container(cfg)
    for key in ("hydra", "defaults"):
        cfg.pop(key, None)
    cfg.setdefault("class_weights", "authors")  # authors = GetWeights as written (N / count^2)
    assert cfg["class_weights"] in ("authors", "inverse_frequency"), cfg["class_weights"]
    cfg["seed"] = seed
    cfg["model"]["in_channels"] = n_genes
    mouse = str(data_dir / "mouse_expression.csv")
    cfg["data"].update(
        mouse_voxel_data_path=mouse,
        human_voxel_data_path=str(data_dir / "genes_shared.csv"),  # only its header is read
        coronal_maskcoronal_path=mouse,  # GetWeights reads only the label column
        mouse_region_data_path="unused",
        human_region_data_path="unused",
        coronal_masksagittal_path="unused",
        sagittal_masksagittal_path="unused",
    )
    cfg["trainer"]["enable_progress_bar"] = False
    if max_epochs is not None:  # timing tests only; real runs use the arm's value
        cfg["trainer"]["max_epochs"] = max_epochs
    if smoke:
        cfg["trainer"].update(max_epochs=1, limit_train_batches=10, limit_val_batches=3)
        cfg["data"]["num_workers"] = 0
    return cfg


def load_mouse(data_dir, genes):
    df = pd.read_csv(data_dir / "mouse_expression.csv", index_col=0)
    x = df[genes].to_numpy(dtype=np.float32)
    names = df["Region67"].to_numpy()
    codes = pd.Categorical(names).codes.astype(np.int64)  # GeneDataset: astype("category")
    return x, codes, names


@torch.no_grad()
def forward_all(net, x, device, bsize=4096):
    net.eval()
    mus, zs, preds = [], [], []
    for start in range(0, len(x), bsize):
        mu, _std, z, _dec, cls = net(torch.from_numpy(x[start:start + bsize]).to(device))
        mus.append(mu.cpu().numpy())
        zs.append(z.cpu().numpy())
        preds.append(cls.argmax(dim=1).cpu().numpy())
    return np.concatenate(mus), np.concatenate(zs), np.concatenate(preds)


def accuracies(pred, y, idx):
    yt, yp = y[idx], pred[idx]
    classes = np.unique(yt)
    return {"micro": float((yt == yp).mean()),
            "macro": float(np.mean([(yp[yt == c] == c).mean() for c in classes])),
            "classes_present": int(len(classes))}


def write_encoding(path, values, region):
    df = pd.DataFrame(values.astype(np.float32))
    df["Region"] = region
    df.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["paper", "repo", "paper_literal"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=HERE / "data.ign")
    ap.add_argument("--smoke", action="store_true", help="1 short epoch, to test the pipeline")
    ap.add_argument("--max-epochs", type=int, default=None, help="override, for timing tests only")
    args = ap.parse_args()
    out, data_dir = args.out.resolve(), args.data.resolve()
    if (out / "last.ckpt").exists():
        sys.exit(f"{out} already holds a trained model; refusing to overwrite it")
    out.mkdir(parents=True, exist_ok=True)
    timings, t0 = {}, time.time()

    genes = shared_genes(data_dir)
    cfg = build_config(args.arm, args.seed, data_dir, len(genes), args.smoke, args.max_epochs)
    OmegaConf.save(OmegaConf.create(cfg), out / "config_resolved.yaml")

    # --- training, as main.py lines 46-86 ---
    seed_everything(cfg["seed"], workers=True)
    if cfg["weights"]:
        weights = GetWeights(ref_data_path=cfg["data"]["coronal_maskcoronal_path"],
                             labelcol=cfg["data"]["mouse_labelcol"]).balance_weights
        if cfg["class_weights"] == "inverse_frequency":
            labels = pd.read_csv(cfg["data"]["coronal_maskcoronal_path"],
                                 usecols=[cfg["data"]["mouse_labelcol"]]).iloc[:, 0]
            counts = np.bincount(pd.Categorical(labels).codes)
            assert np.allclose(weights, len(labels) / counts ** 2)  # same class order as GetWeights
            weights = len(labels) / counts
        model = LitNet_w(weights, **cfg["model"])
    else:
        weights = None
        model = LitNet(**cfg["model"])
    data = MouseHumanDataModule(seed=cfg["seed"], **cfg["data"])
    loggers = [TensorBoardLogger(save_dir=out), CSVLogger(save_dir=out, name="csv")]
    trainer = pl.Trainer(default_root_dir=out, callbacks=[ModelCheckpoint(dirpath=out, save_last=True)],
                         logger=loggers, **cfg["trainer"])
    timings["setup_s"] = time.time() - t0
    t1 = time.time()
    trainer.fit(model=model, datamodule=data)
    timings["fit_s"] = time.time() - t1
    # The learning rate AdamW actually ran with (no scheduler is attached in any arm).
    used_lr = [g["lr"] for g in trainer.optimizers[0].param_groups] if trainer.optimizers else None

    # --- check the split and our mouse array against the authors' data module ---
    t2 = time.time()
    x_mouse, y_mouse, names_mouse = load_mouse(data_dir, genes)
    assert x_mouse.shape == (51219, len(genes)) and len(np.unique(y_mouse)) == 67
    np.random.seed(cfg["seed"])  # the global state seed_everything left for setup()'s split
    train_idx, val_idx = train_test_split(np.arange(len(y_mouse)), train_size=0.8)
    for part, idx in (("train", train_idx), ("val", val_idx)):
        ds = getattr(data, f"{part}_ds")
        assert len(ds) == len(idx), part
        assert np.array_equal(torch.stack([t[0] for t in ds]).numpy(), x_mouse[idx]), part
        assert np.array_equal(np.array([int(t[1]) for t in ds]), y_mouse[idx]), part
    np.savez(out / "split.npz", train=train_idx, val=val_idx)
    if weights is not None:
        counts = np.bincount(y_mouse)
        power = 1 if cfg["class_weights"] == "inverse_frequency" else 2  # authors: N / count^2
        assert np.allclose(weights, len(y_mouse) / counts ** power)
        assert np.allclose(model.w, weights)

    # --- reload as main.py line 97 does, and check it equals the trained model ---
    # (Lightning moves the model back to the CPU when fit() ends, so choose the device here.)
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    best = LitNet.load_from_checkpoint(out / "last.ckpt", map_location=device)
    probe = torch.from_numpy(x_mouse[:512]).to(device)
    model.to(device)
    model.eval()
    best.eval()
    with torch.no_grad():
        assert torch.equal(model(probe)[0], best(probe)[0]), "checkpoint differs from trained model"
    mu_small = np.concatenate([forward_all(best, x_mouse[s:s + 64], device)[0] for s in range(0, 512, 64)])
    mu_large = forward_all(best, x_mouse[:512], device)[0]
    batch_diff = float(np.abs(mu_small - mu_large).max())
    assert batch_diff < 1e-4, f"encoding depends on batch size ({batch_diff})"
    timings["checks_s"] = time.time() - t2

    # --- encode both species ---
    t3 = time.time()
    x_human = np.load(data_dir / "human_expression_scaled.npy")
    region_human = np.load(data_dir / "human_region.npy")
    assert x_human.shape == (72626, len(genes)) and len(region_human) == len(x_human)
    torch.manual_seed(cfg["seed"])  # z = mu + std * eps; seed eps so the sample is reproducible
    mu_m, z_m, pred_m = forward_all(best, x_mouse, device)
    mu_h, z_h, _ = forward_all(best, x_human, device)
    for kind, mouse_vals, human_vals in (("encoding", z_m, z_h), ("encoding_mu", mu_m, mu_h)):
        (out / kind).mkdir(exist_ok=True)
        write_encoding(out / kind / "mouse_voxel_encoding.csv", mouse_vals, names_mouse)
        write_encoding(out / kind / "human_voxel_2mm_encoding.csv", human_vals, region_human.astype(float))
    timings["encode_s"] = time.time() - t3

    # --- metrics ---
    log = pd.read_csv(Path(loggers[1].log_dir) / "metrics.csv")
    per_epoch = log.groupby("epoch")[["hp/train_acc", "hp/val_acc"]].max()
    metrics = {
        "arm": args.arm,
        "seed": cfg["seed"],
        "smoke": args.smoke,
        "max_epochs_override": args.max_epochs,
        "model_class": type(model).__name__,
        "class_weights": cfg["class_weights"] if cfg["weights"] else None,
        "optimizer": {"name": cfg["model"]["optimizer"]["name"],
                      "lr_configured": cfg["model"]["optimizer"]["init_args"].get("lr", "default"),
                      "lr_used": used_lr},
        "n_genes": len(genes),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "epochs_run": int(trainer.current_epoch),
        "logged": {  # as the authors' code logs them (see PROVENANCE.md for micro/macro)
            "train_acc_max": float(per_epoch["hp/train_acc"].max()),
            "val_acc_max": float(per_epoch["hp/val_acc"].max()),
            "train_acc_last": float(per_epoch["hp/train_acc"].dropna().iloc[-1]),
            "val_acc_last": float(per_epoch["hp/val_acc"].dropna().iloc[-1]),
            "train_acc_average": "macro" if cfg["weights"] else "micro",
            "val_acc_average": "micro",
        },
        "final_model_eval_mode": {"train": accuracies(pred_m, y_mouse, train_idx),
                                  "val": accuracies(pred_m, y_mouse, val_idx)},
        "latent_std_mean": {"mouse_mu": float(mu_m.std(axis=0).mean()),
                            "human_mu": float(mu_h.std(axis=0).mean()),
                            "mouse_z_minus_mu": float((z_m - mu_m).std()),
                            "human_z_minus_mu": float((z_h - mu_h).std())},
        "checks": {"split_replayed_exactly": True, "checkpoint_reload_identical": True,
                   "encode_batch_size_max_abs_diff": batch_diff},
        "timings_s": timings,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "lightning": lightning.__version__, "device": str(device),
                        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                        "host": platform.node()},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

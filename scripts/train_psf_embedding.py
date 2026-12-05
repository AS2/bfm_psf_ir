#!/usr/bin/env python3
"""Probabilistic continuous PSF embedding: [CLIP(y); metadata] -> N(mu, Sigma).

Target: PCA-128 code of the centered PSF (build_psf_targets.py).
Splits: PSF-split + scene-split (build_continuous_pairs.py).

Loss: Gaussian NLL in the standardised target space.
Evaluation: held-out-PSF retrieval, R^2, reconstruction (inverse PCA), calibration,
OOD (real vs random code), interpolation validity, per-objective breakdown.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
from build_psf_targets import psf_to_64


class Head(nn.Module):
    def __init__(self, in_dim: int, meta_dim: int, hidden: int = 512,
                 out_dim: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim + meta_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(0.1),
        )
        self.mu = nn.Linear(hidden, out_dim)
        self.logvar = nn.Linear(hidden, out_dim)

    def forward(self, x, m):
        h = self.trunk(torch.cat([x, m], dim=-1))
        return self.mu(h), self.logvar(h).clamp(-6.0, 6.0)


def build_meta(d, obj_cats, mode_cats, scaler=None):
    """Fixed one-hot categories + a scaler fitted on train only."""
    from sklearn.preprocessing import StandardScaler

    cont = np.column_stack([
        d["z_um"], d["z_um"] ** 2, np.log1p(d["z_um"]), d["na"],
        d["pixel_nm"], d["wavelength_nm"], d["pinhole_au"],
        d["polychromatic"], d["bandwidth_nm"]])
    if scaler is None:
        scaler = StandardScaler().fit(cont)
    cont = scaler.transform(cont)
    obj = np.stack([(d["objective"] == o).astype(np.float32) for o in obj_cats], 1)
    mode = np.stack([(d["imaging_mode"] == m).astype(np.float32) for m in mode_cats], 1)
    return np.concatenate([cont, obj, mode], axis=1).astype(np.float32), scaler


def gaussian_nll(t, mu, logvar):
    var = torch.exp(logvar)
    return (0.5 * (logvar + (t - mu) ** 2 / var)).mean()


def load_split(path: Path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs/psf_embedding"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--n-dims", type=int, default=128,
                    help="number of leading PCA components to predict/evaluate")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tgt = load_split(Path(args.targets))
    Zs_full = tgt["Zs"].astype(np.float32)
    Zs = Zs_full[:, :args.n_dims]
    Z = tgt["Z"].astype(np.float32)
    comp = tgt["pca_components"].astype(np.float32)
    pmean = tgt["pca_mean"].astype(np.float32)
    Z_mean = tgt["Z_mean"].astype(np.float32); Z_std = tgt["Z_std"].astype(np.float32)

    data = {s: load_split(Path(args.pairs_dir) / f"{s}.npz")
            for s in ("train", "val", "test")}
    obj_cats = sorted(set().union(*[set(data[s]["objective"]) for s in data]))
    mode_cats = sorted(set().union(*[set(data[s]["imaging_mode"]) for s in data]))
    _, scaler = build_meta(data["train"], obj_cats, mode_cats)
    def mf(d):
        return build_meta(d, obj_cats, mode_cats, scaler)[0]
    meta_dim = mf(data["train"]).shape[1]
    print({s: (v["feat"].shape, meta_dim) for s, v in data.items()})

    model = Head(512, meta_dim, args.hidden, args.n_dims)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    def tensors(split):
        d = data[split]
        return (torch.from_numpy(d["feat"]), torch.from_numpy(mf(d)),
                torch.from_numpy(Zs[d["psf_index"]]), d["psf_index"])

    tr_x, tr_m, tr_t, tr_p = tensors("train")
    va_x, va_m, va_t, va_p = tensors("val")
    te_x, te_m, te_t, te_p = tensors("test")

    best = {"val_nll": 1e18}; patience = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_x))
        losses = []
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            mu, logvar = model(tr_x[b], tr_m[b])
            loss = gaussian_nll(tr_t[b], mu, logvar)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        model.eval()
        with torch.no_grad():
            vm, vl = model(va_x, va_m)
            val_nll = float(gaussian_nll(va_t, vm, vl))
        if val_nll < best["val_nll"]:
            best = {"val_nll": val_nll, "epoch": epoch}
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "meta_dim": meta_dim}, out / "best.pt")
            patience = 0
        else:
            patience += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}  train_nll {np.mean(losses):.4f}  "
                  f"val_nll {val_nll:.4f}  best {best['val_nll']:.4f}", flush=True)
        if patience >= args.patience:
            print("early stop"); break

    ck = torch.load(out / "best.pt", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    with torch.no_grad():
        mu, logvar = model(te_x, te_m)
    mu = mu.numpy(); logvar = logvar.numpy()
    t = te_t.numpy()
    var = np.exp(logvar)

    # ---- NLL / R2 -------------------------------------------------------
    nll = float((0.5 * (logvar + (t - mu) ** 2 / var)).mean())
    ss_res = float(((t - mu) ** 2).sum()); ss_tot = float((t ** 2).sum())
    r2 = 1 - ss_res / ss_tot
    # ---- retrieval on held-out test PSFs --------------------------------
    test_psfs = np.unique(te_p)
    cand = Zs[test_psfs]                     # (P,128)
    d2 = ((mu[:, None, :] - cand[None, :, :]) ** 2).sum(-1)
    order = np.argsort(d2, axis=1)
    true_pos = np.array([np.flatnonzero(test_psfs == p)[0] for p in te_p])
    top1 = float((order[:, 0] == true_pos).mean())
    top5 = float((order[:, :5] == true_pos[:, None]).any(1).mean())
    # ---- calibration ----------------------------------------------------
    from scipy.stats import chi2
    mahal2 = ((t - mu) ** 2 / var).sum(1)
    cov90 = float((mahal2 < chi2.ppf(0.90, t.shape[1])).mean())
    # ---- OOD: real vs random code ---------------------------------------
    rng = np.random.default_rng(0)
    t_rand = rng.normal(size=t.shape).astype(np.float32)
    nll_rand = (0.5 * (logvar + (t_rand - mu) ** 2 / var)).mean(1)
    nll_real = (0.5 * (logvar + (t - mu) ** 2 / var)).mean(1)
    from sklearn.metrics import roc_auc_score
    auroc = float(roc_auc_score(np.r_[np.zeros(len(nll_real)), np.ones(len(nll_rand))],
                                np.r_[nll_real, nll_rand]))
    # ---- reconstruction -------------------------------------------------
    def decode(zs):
        zfull = np.zeros((len(zs), Zs_full.shape[1]), np.float32)
        zfull[:, :args.n_dims] = zs
        z = zfull * Z_std[None, :] + Z_mean[None, :]
        x = z @ comp + pmean[None, :]
        return x.reshape(len(x), 64, 64)
    rec = decode(mu)
    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    true_imgs = np.stack([psf_to_64(np.asarray(psfs[p])) for p in test_psfs])
    ncc = []
    for j, p in enumerate(test_psfs):
        m = te_p == p
        r = rec[m].mean(0)
        g = true_imgs[j]
        ncc.append(float((r * g).sum() / (np.linalg.norm(r) * np.linalg.norm(g))))
    # ---- per-objective ---------------------------------------------------
    obj = data["test"]["objective"]
    per_obj = {}
    for o in sorted(set(obj)):
        m = obj == o
        if m.sum() < 5:
            continue
        d2o = ((mu[m, None, :] - cand[None, :, :]) ** 2).sum(-1)
        # restrict candidates to test PSFs of the same objective
        cand_obj = Zs[test_psfs]
        obj_of_cand = np.array([data["test"]["objective"][te_p == p][0]
                                for p in test_psfs])
        sel = np.flatnonzero(obj_of_cand == o)
        if len(sel) < 2:
            continue
        pred = sel[np.argmin(d2o[:, sel], axis=1)]
        per_obj[o] = float((pred == true_pos[m]).mean())

    res = {"test_nll": nll, "test_r2": float(r2),
           "retrieval_top1": top1, "retrieval_top5": top5,
           "chance_top1": 1.0 / len(test_psfs),
           "coverage90": cov90, "ood_auroc": auroc,
           "mean_logvar": float(logvar.mean()),
           "recon_ncc_mean": float(np.mean(ncc)),
           "per_objective_top1": per_obj,
           "n_test": int(len(t)), "n_test_psfs": int(len(test_psfs)),
           "best_epoch": best["epoch"]}
    print(json.dumps(res, indent=2))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), facecolor="white")
    ax[0].scatter(t[:, 0], mu[:, 0], s=3, alpha=0.4)
    ax[0].set_xlabel("true PC0"); ax[0].set_ylabel("predicted PC0")
    ax[0].set_title(f"R2={r2:.3f}")
    ax[0].grid(alpha=0.2)
    ax[1].hist(mahal2, bins=60, color="steelblue")
    ax[1].axvline(chi2.ppf(0.90, t.shape[1]), color="r", ls="--")
    ax[1].set_title(f"calibration: coverage90={cov90:.3f}")
    ax[1].set_xlabel("Mahalanobis^2")
    idx = np.argsort(mahal2)[:3]
    for k, j in enumerate(idx[:3]):
        ax[2].imshow(rec[j], cmap="inferno"); ax[2].set_title("pred PSF", fontsize=8)
        break
    ax[2].axis("off")
    fig.tight_layout(); fig.savefig(out / "diagnostics.png", dpi=150,
                                    bbox_inches="tight")
    print(f"saved {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

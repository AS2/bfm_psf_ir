#!/usr/bin/env python3
"""Linear probe: how much PSF information is in the blurred image vs metadata?

This is a diagnostic for the "everything collapses to the mean" problem.
We pair random clean images with random PSFs (as the training data does),
blur, and fit ridge regressions to the 256-d functional PSF embedding:

  image    -> PSF          (how much the image alone tells us)
  metadata -> PSF          (the "short path" through known acquisition params)
  image    -> residual     (does the image add anything beyond metadata?)
  both     -> PSF

If metadata explains most of the variance and the image explains little of
the residual, a model is rational to ignore the image branch -- which is
exactly the observed collapse.

Usage:
    python scripts/psf_inverse_probe.py --n 3000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
PSF_DIR = ROOT / "data/processed/psf_micro_grid_10k"
CORPUS = ROOT / "data/processed/image_corpus_256"
OUT = ROOT / ".scratch/psf_diversity"


def load_pairs(n: int, seed: int):
    rng = np.random.default_rng(seed)
    meta = pd.read_parquet(PSF_DIR / "metadata.parquet")
    idx_corpus = pd.read_parquet(CORPUS / "index.parquet")
    idx_corpus = idx_corpus[idx_corpus.domain.isin(["natural", "medical"])]
    img_rows = idx_corpus.sample(n=n, random_state=seed, replace=True)
    psf_idx = rng.integers(0, len(meta), n)
    psfs = np.load(PSF_DIR / "psfs.npy", mmap_mode="r")[:, 0, 0]
    fixed_row = idx_corpus[idx_corpus.domain == "natural"].iloc[0]
    fixed = np.asarray(Image.open(CORPUS / fixed_row.file).convert("L"),
                       np.float32)
    fixed = (fixed - fixed.mean()) / max(fixed.std(), 1e-6)
    blurs = np.empty((n, 256, 256), np.float32)
    blurs_fixed = np.empty((n, 256, 256), np.float32)
    t = time.time()
    for i, (_, row) in enumerate(img_rows.iterrows()):
        a = np.asarray(Image.open(CORPUS / row.file).convert("L"), np.float32)
        a = (a - a.mean()) / max(a.std(), 1e-6)
        h = np.array(psfs[psf_idx[i]], np.float32, copy=True)
        h /= h.sum()
        for dst, scene in ((blurs, a), (blurs_fixed, fixed)):
            y = fftconvolve(scene, h, mode="same")
            y = y - y.mean()
            y /= max(y.std(), 1e-6)
            dst[i] = y
        if (i + 1) % 500 == 0:
            print(f"  blur {i+1}/{n} ({time.time()-t:.0f}s)", flush=True)
    return meta.iloc[psf_idx].reset_index(drop=True), blurs, blurs_fixed


def image_features(blurs: np.ndarray, size: int = 32) -> np.ndarray:
    """Block-mean downsample + low-frequency power spectrum."""
    n, h, w = blurs.shape
    k = h // size
    small = blurs.reshape(n, size, k, size, k).mean(axis=(2, 4))
    feat = [small.reshape(n, -1)]
    # radial power spectrum (rotation invariant, captures rings/width)
    F = np.abs(np.fft.rfft2(blurs, axes=(-2, -1))) ** 2
    yy, xx = np.mgrid[0:h, 0:F.shape[2]]
    rr = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2).astype(int)
    nb = 48
    rad = np.empty((n, nb), np.float32)
    for b in range(nb):
        m = rr == b
        if m.any():
            rad[:, b] = F[:, m].mean(1)
        else:
            rad[:, b] = 0.0
    rad = np.log1p(rad)
    feat.append(rad)
    return np.concatenate(feat, axis=1)


def metadata_features(meta: pd.DataFrame) -> np.ndarray:
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    num = meta[["z_um", "na", "pixel_nm", "wavelength_nm",
                "bandwidth_nm"]].to_numpy(np.float64)
    num = np.column_stack([num, meta["z_um"].to_numpy() ** 2,
                           np.log1p(meta["z_um"].to_numpy())])
    pin = meta["pinhole_au"].fillna(0.0).to_numpy(np.float64)[:, None]
    poly = meta["polychromatic"].to_numpy(np.float64)[:, None]
    cont = np.column_stack([num, pin, poly])
    cont = StandardScaler().fit_transform(cont)
    cont = PolynomialFeatures(2, include_bias=False).fit_transform(cont)
    cats = pd.get_dummies(
        meta[["objective", "imaging_mode", "immersion", "fluorophore"]],
        dtype=np.float64).to_numpy()
    return np.concatenate([cont, cats], axis=1)


def r2_multi(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "fig").mkdir(parents=True, exist_ok=True)

    Z = np.load(out / "features_kernel_mse_all.npz")["Z"]
    # Z rows are the first N entries of the 10k grid; we sampled PSF indices
    # from the full grid, so reload the embedding aligned to the full grid.
    # Here we re-derive Z for the sampled indices by using the saved PCA
    # components if available; otherwise fall back to the first n rows.
    meta, blurs, blurs_fixed = load_pairs(args.n, args.seed)
    # Align Z to the sampled PSFs: the embedding was saved for the same 10k
    # order, so we can index it by the PSF index.  We need those indices, so
    # re-sample deterministically exactly as load_pairs did.
    rng = np.random.default_rng(args.seed)
    full = pd.read_parquet(PSF_DIR / "metadata.parquet")
    idx_corpus = pd.read_parquet(CORPUS / "index.parquet")
    idx_corpus = idx_corpus[idx_corpus.domain.isin(["natural", "medical"])]
    idx_corpus.sample(n=args.n, random_state=args.seed, replace=True)
    psf_idx = rng.integers(0, len(full), args.n)
    Zs = Z[psf_idx]

    Fimg = image_features(blurs)
    Fimg_fixed = image_features(blurs_fixed)
    Fmeta = metadata_features(meta)
    print("features: image", Fimg.shape, "metadata", Fmeta.shape,
          "target", Zs.shape)

    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    # train/test split
    n = len(Zs)
    rng2 = np.random.default_rng(args.seed + 1)
    perm = rng2.permutation(n)
    n_test = int(0.2 * n)
    test, train = perm[:n_test], perm[n_test:]
    alphas = np.logspace(-2, 5, 15)

    def fit_predict(F, y_train_idx, y_test_idx):
        sc = StandardScaler().fit(F[train])
        Xtr = sc.transform(F[train]); Xte = sc.transform(F[test])
        mu = y_train_idx.mean(0); sd = y_train_idx.std(0) + 1e-8
        ytr = (y_train_idx - mu) / sd
        m = RidgeCV(alphas=alphas).fit(Xtr, ytr)
        pred = m.predict(Xte) * sd + mu
        return pred, float(m.alpha_)

    # 1) metadata -> Z
    pred_meta, a_meta = fit_predict(Fmeta, Zs[train], Zs[test])
    # 2) image -> Z (unknown scene) and fixed-scene upper bound
    pred_img, a_img = fit_predict(Fimg, Zs[train], Zs[test])
    pred_img_fixed, a_img_fixed = fit_predict(Fimg_fixed, Zs[train], Zs[test])
    # 3) both -> Z
    pred_both, a_both = fit_predict(np.concatenate([Fimg, Fmeta], 1),
                                    Zs[train], Zs[test])
    # 4) image -> residual after metadata: does the image add anything?
    scm = StandardScaler().fit(Fmeta[train])
    mu_z = Zs[train].mean(0); sd_z = Zs[train].std(0) + 1e-8
    m_meta = RidgeCV(alphas=alphas).fit(
        scm.transform(Fmeta[train]), (Zs[train] - mu_z) / sd_z)
    pred_meta_train = m_meta.predict(scm.transform(Fmeta[train])) * sd_z + mu_z
    resid_train = Zs[train] - pred_meta_train
    resid_test = Zs[test] - pred_meta

    sci = StandardScaler().fit(Fimg[train])
    Xtr = sci.transform(Fimg[train]); Xte = sci.transform(Fimg[test])
    mu_r = resid_train.mean(0); sd_r = resid_train.std(0) + 1e-8
    m_res = RidgeCV(alphas=alphas).fit(Xtr, (resid_train - mu_r) / sd_r)
    pred_res = m_res.predict(Xte) * sd_r + mu_r

    res = {
        "n": n, "n_train": len(train), "n_test": len(test),
        "r2_metadata": r2_multi(Zs[test], pred_meta),
        "r2_image": r2_multi(Zs[test], pred_img),
        "r2_image_fixed_scene": r2_multi(Zs[test], pred_img_fixed),
        "r2_both_stage": float(
            1 - (1 - r2_multi(Zs[test], pred_meta))
            * (1 - r2_multi(resid_test, pred_res))),
        "r2_image_on_metadata_residual": r2_multi(resid_test, pred_res),
        "var_share_residual": float(
            ((resid_test - resid_test.mean(0)) ** 2).sum()
            / ((Zs[test] - Zs[test].mean(0)) ** 2).sum()),
        "alphas": {"meta": a_meta, "image": a_img,
                   "image_fixed": a_img_fixed, "both": a_both,
                   "residual": float(m_res.alpha_)},
        "distance_mean_predictor": float(np.linalg.norm(Zs[test], axis=1).mean()),
        "distance_meta_predictor": float(
            np.linalg.norm(Zs[test] - pred_meta, axis=1).mean()),
        "distance_image_predictor": float(
            np.linalg.norm(Zs[test] - pred_img, axis=1).mean()),
    }
    print(json.dumps(res, indent=2))
    (out / "inverse_probe.json").write_text(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["metadata", "image\n(unknown scene)", "image\n(fixed scene)",
              "meta + image→residual", "image→residual"]
    vals = [res["r2_metadata"], res["r2_image"],
            res["r2_image_fixed_scene"], res["r2_both_stage"],
            res["r2_image_on_metadata_residual"]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="white")
    ax[0].bar(labels, vals,
              color=["tab:blue", "tab:orange", "tab:olive", "tab:green",
                     "tab:red"])
    ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("test R²")
    for i, v in enumerate(vals):
        ax[0].text(i, min(v + 0.02, 1.02), f"{v:.2f}", ha="center", fontsize=8)
    ax[0].set_title("PSF variance explained (256-d functional embedding)")
    ax[0].tick_params(axis="x", rotation=15)
    ax[0].grid(alpha=0.2, axis="y")
    # per-PC explained variance
    err = ((Zs[test] - pred_meta) ** 2).sum(0)
    tot = ((Zs[test] - Zs[test].mean(0)) ** 2).sum(0)
    ax[1].plot(1 - err / np.maximum(tot, 1e-12), label="metadata", lw=1.5)
    err = ((Zs[test] - pred_img) ** 2).sum(0)
    ax[1].plot(1 - err / np.maximum(tot, 1e-12), label="image", lw=1.5)
    ax[1].set_xlabel("PCA component")
    ax[1].set_ylabel("R² per component")
    ax[1].set_title("which components the image/metadata explain")
    ax[1].legend(frameon=False); ax[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "fig/inverse_probe.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / 'fig/inverse_probe.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

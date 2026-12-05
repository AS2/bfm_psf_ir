#!/usr/bin/env python3
"""Build the continuous PSF target: PCA of centered PSF images.

Each PSF is cropped to the central 81x81 (scale preserved, shift removed by the
generator), resized to 64x64, and PCA-compressed to 128 dimensions.  The PCA
basis is saved so that a predicted code can be decoded back to an image.

Outputs .scratch/psf_targets/<name>.npz:
  Z           (N,128)  PCA scores
  Zs          (N,128)  per-dimension standardised scores (for NLL)
  pca_mean    (4096,)
  pca_components (128,4096)
  Z_mean, Z_std (128,)
  index, rms, strehl, objective, z_um, ...
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def psf_to_64(h: np.ndarray) -> np.ndarray:
    from scipy.ndimage import zoom
    c = h.shape[0] // 2
    crop = h[c - 40:c + 41, c - 40:c + 41].astype(np.float32)  # 81x81
    z = zoom(crop, 64.0 / 81.0, order=1)
    # zoom can return 64 or 65; force 64x64
    out = np.zeros((64, 64), np.float32)
    hh = min(64, z.shape[0]); ww = min(64, z.shape[1])
    out[:hh, :ww] = z[:hh, :ww]
    s = out.sum()
    return out / s if s > 0 else out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--out", default=str(Path(".scratch/psf_targets/psf_pca128.npz")))
    ap.add_argument("--n-components", type=int, default=128)
    args = ap.parse_args()

    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    meta = pd.read_parquet(Path(args.psf_dir) / "metadata.parquet")
    n = len(psfs)
    print(f"PSFs: {n}")

    X = np.empty((n, 64 * 64), np.float32)
    for i in range(n):
        X[i] = psf_to_64(np.asarray(psfs[i])).reshape(-1)
        if (i + 1) % 2000 == 0:
            print(f"  preprocess {i+1}/{n}", flush=True)

    from sklearn.decomposition import PCA
    p = PCA(n_components=args.n_components, svd_solver="randomized",
            random_state=0, iterated_power=4)
    Z = p.fit_transform(X).astype(np.float32)
    Z_mean = Z.mean(0); Z_std = Z.std(0) + 1e-8
    Zs = ((Z - Z_mean) / Z_std).astype(np.float32)
    print(f"PCA {args.n_components}: explained {p.explained_variance_ratio_.sum():.4f}")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, Z=Z, Zs=Zs, pca_mean=p.mean_.astype(np.float32),
        pca_components=p.components_.astype(np.float32),
        Z_mean=Z_mean.astype(np.float32), Z_std=Z_std.astype(np.float32),
        index=np.arange(n, dtype=np.int64),
        rms=meta.rms_rad.to_numpy(np.float32),
        strehl=meta.strehl_zernike.to_numpy(np.float32),
        objective=meta.objective.to_numpy().astype(str),
        z_um=meta.z_um.to_numpy(np.float32),
        prior=meta.prior.to_numpy().astype(str) if "prior" in meta else np.array(["?"] * n),
        pca_evr=p.explained_variance_ratio_.astype(np.float32),
    )
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

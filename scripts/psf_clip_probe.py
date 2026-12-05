#!/usr/bin/env python3
"""Does CLIP encode useful PSF information?

Same ridge probe as psf_inverse_probe.py, but the image features are CLIP
ViT-B/32 embeddings of (a) the blurred image and (b) the clean image.
If CLIP(blurred) explains little of the PSF variance, CLIP is not a good
scene encoder for PSF prediction.

Requires open_clip_torch and network access for the first weight download.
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
CACHE = ROOT / ".scratch/hf_cache"


def load_pairs(n: int, seed: int):
    rng = np.random.default_rng(seed)
    meta = pd.read_parquet(PSF_DIR / "metadata.parquet")
    idx = pd.read_parquet(CORPUS / "index.parquet")
    idx = idx[idx.domain.isin(["natural", "medical"])]
    rows = idx.sample(n=n, random_state=seed, replace=True)
    psf_idx = rng.integers(0, len(meta), n)
    psfs = np.load(PSF_DIR / "psfs.npy", mmap_mode="r")[:, 0, 0]
    clean = np.empty((n, 256, 256), np.float32)
    blur = np.empty((n, 256, 256), np.float32)
    for i, (_, row) in enumerate(rows.iterrows()):
        a = np.asarray(Image.open(CORPUS / row.file).convert("L"), np.float32)
        clean[i] = a
        h = np.array(psfs[psf_idx[i]], np.float32, copy=True)
        h /= h.sum()
        y = fftconvolve(a, h, mode="same")
        blur[i] = y
        if (i + 1) % 200 == 0:
            print(f"  pairs {i+1}/{n}", flush=True)
    return meta.iloc[psf_idx].reset_index(drop=True), psf_idx, clean, blur


def clip_features(imgs: np.ndarray, model, preprocess, batch: int = 32):
    import torch

    out = []
    for i in range(0, len(imgs), batch):
        tens = []
        for a in imgs[i:i + batch]:
            rgb = np.repeat(np.clip(a, 0, 255).astype(np.uint8)[..., None], 3, axis=-1)
            tens.append(preprocess(Image.fromarray(rgb)))
        x = torch.stack(tens)
        with torch.no_grad():
            f = model.encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out.append(f.cpu().numpy())
    return np.concatenate(out)


def r2_multi(y, pred):
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "fig").mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    import open_clip
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    print("loading CLIP ViT-B/32 ...", flush=True)
    t = time.time()
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu",
        cache_dir=str(CACHE))
    model.eval()
    print(f"loaded in {time.time()-t:.0f}s")

    meta, psf_idx, clean, blur = load_pairs(args.n, args.seed)
    Z = np.load(out / "features_kernel_mse_all.npz")["Z"][psf_idx]

    t = time.time()
    print("CLIP on blurred ...", flush=True)
    fb = clip_features(blur, model, preprocess)
    print(f"  done {time.time()-t:.0f}s", flush=True)
    t = time.time()
    print("CLIP on clean ...", flush=True)
    fc = clip_features(clean, model, preprocess)
    print(f"  done {time.time()-t:.0f}s", flush=True)

    # metadata features (same as inverse probe, simplified)
    md = pd.get_dummies(meta[["objective", "imaging_mode"]], dtype=np.float64)
    cont = np.column_stack([
        meta.z_um, meta.z_um ** 2, np.log1p(meta.z_um), meta.na,
        meta.pixel_nm, meta.wavelength_nm, meta.bandwidth_nm,
        meta.pinhole_au.fillna(0.0), meta.polychromatic.astype(float)])
    fm = np.concatenate([StandardScaler().fit_transform(cont),
                         md.to_numpy()], axis=1)

    n = len(Z)
    rng = np.random.default_rng(args.seed + 1)
    perm = rng.permutation(n)
    n_test = int(0.2 * n)
    test, train = perm[:n_test], perm[n_test:]

    def fit(F, y):
        sc = StandardScaler().fit(F[train])
        mu = y[train].mean(0); sd = y[train].std(0) + 1e-8
        m = RidgeCV(alphas=np.logspace(-2, 5, 15)).fit(
            sc.transform(F[train]), (y[train] - mu) / sd)
        pred = m.predict(sc.transform(F[test])) * sd + mu
        return pred, float(m.alpha_)

    p_blur, a_blur = fit(fb, Z)
    p_clean, a_clean = fit(fc, Z)
    p_both, a_both = fit(np.concatenate([fb, fm], 1), Z)
    p_meta, a_meta = fit(fm, Z)
    sc = StandardScaler().fit(fm[train])
    mu = Z[train].mean(0); sd = Z[train].std(0) + 1e-8
    m_meta = RidgeCV(alphas=np.logspace(-2, 5, 15)).fit(
        sc.transform(fm[train]), (Z[train] - mu) / sd)
    resid_train = Z[train] - (m_meta.predict(sc.transform(fm[train])) * sd + mu)
    resid_test = Z[test] - p_meta
    scb = StandardScaler().fit(fb[train])
    mur = resid_train.mean(0); sdr = resid_train.std(0) + 1e-8
    m_res = RidgeCV(alphas=np.logspace(-2, 5, 15)).fit(
        scb.transform(fb[train]), (resid_train - mur) / sdr)
    p_res = m_res.predict(scb.transform(fb[test])) * sdr + mur

    res = {
        "n": n, "n_train": len(train), "n_test": len(test),
        "r2_clip_blurred": r2_multi(Z[test], p_blur),
        "r2_clip_clean": r2_multi(Z[test], p_clean),
        "r2_clip_blurred_plus_metadata_joint": r2_multi(Z[test], p_both),
        "r2_clip_plus_metadata_stage": float(
            1 - (1 - r2_multi(Z[test], p_meta))
            * (1 - r2_multi(resid_test, p_res))),
        "r2_metadata": r2_multi(Z[test], p_meta),
        "r2_clip_on_metadata_residual": r2_multi(resid_test, p_res),
        "alphas": {"clip_blur": a_blur, "clip_clean": a_clean,
                   "both": a_both, "metadata": a_meta},
        "note": "CLIP ViT-B/32, 512-d embeddings, ridge readout to the "
                "256-d functional PSF embedding",
    }
    print(json.dumps(res, indent=2))
    (out / "clip_probe.json").write_text(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    old = json.loads((out / "inverse_probe.json").read_text())
    labels = ["hand image\n(unknown scene)", "CLIP blurred", "CLIP clean",
              "metadata", "CLIP→residual\nafter metadata",
              "metadata +\nCLIP→residual"]
    vals = [old["r2_image"], res["r2_clip_blurred"], res["r2_clip_clean"],
            res["r2_metadata"], res["r2_clip_on_metadata_residual"],
            res["r2_clip_plus_metadata_stage"]]
    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor="white")
    ax.bar(labels, vals, color=["tab:orange", "tab:purple", "tab:gray",
                                "tab:blue", "tab:red", "tab:green"])
    for i, v in enumerate(vals):
        ax.text(i, max(v, 0) + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylabel("test R²")
    ax.set_ylim(min(0, min(vals) - 0.05), 1.0)
    ax.set_title("CLIP features vs hand-crafted image features")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig/clip_probe.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / 'clip_probe.json'}")
    print(f"saved {out / 'fig/clip_probe.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

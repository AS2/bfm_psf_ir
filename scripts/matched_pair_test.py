#!/usr/bin/env python3
"""Matched-pair test: isolate the fine PSF difference.

Select pairs of held-out PSFs with:
  * same objective, close z and pinhole;
  * close coarse PCA components PC0/PC3;
  * large fine-component difference ||PC1..PC16||.
Then blur two medical scenes with each PSF and evaluate the trained relative
encoder on the fine difference.  If the fine R^2 survives here, it is not a
coarse-parameter confound.

Usage:
  .venv/bin/python scripts/matched_pair_test.py \
      --ckpt runs/relative_pixel_v3/best.pt \
      --targets .scratch/psf_targets/deabe_pca128.npz \
      --psf-dir data/processed/psf_micro_confocal_deabe_10k \
      --out runs/matched_pair_v3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.signal import fftconvolve
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/processed/image_corpus_256"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_custom_encoder import CNNEncoder
from train_psf_embedding import build_meta


def load(p):
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in d.files}


def select_matched(meta, Zs, heldout, n_pairs, seed=0, max_psfs=1200):
    rng = np.random.default_rng(seed)
    idx = rng.choice(heldout, size=min(max_psfs, len(heldout)), replace=False)
    idx = np.sort(idx)
    pairs = []
    for obj in sorted(set(meta.objective.iloc[idx])):
        ii = idx[(meta.objective.iloc[idx] == obj).to_numpy()]
        if len(ii) < 4:
            continue
        z = meta.z_um.to_numpy()[ii]
        pin = meta.pinhole_au.fillna(0.0).to_numpy()[ii]
        C = Zs[ii]
        for a in range(len(ii)):
            for b in range(a + 1, len(ii)):
                if abs(z[a] - z[b]) > 1.5 or abs(pin[a] - pin[b]) > 0.15:
                    continue
                if abs(C[a, 0] - C[b, 0]) > 0.7 or abs(C[a, 3] - C[b, 3]) > 0.7:
                    continue
                fine = float(np.linalg.norm(C[a, 1:16] - C[b, 1:16]))
                pairs.append((int(ii[a]), int(ii[b]), fine))
    pairs.sort(key=lambda x: x[2], reverse=True)
    # greedy, no duplicate PSF
    chosen, used = [], set()
    for a, b, s in pairs:
        if a in used or b in used:
            continue
        chosen.append((a, b, s)); used.add(a); used.add(b)
        if len(chosen) >= n_pairs:
            break
    return chosen


def load_scene(idx, row):
    return np.asarray(Image.open(CORPUS / row.file).convert("L"), np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs/matched_pair_test"))
    ap.add_argument("--n-pairs", type=int, default=300)
    ap.add_argument("--n-scenes", type=int, default=2)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tgt = load(args.targets); Zs = tgt["Zs"].astype(np.float32)
    meta = pd.read_parquet(Path(args.psf_dir) / "metadata.parquet")
    splits = load(ROOT / ".scratch/continuous_pairs/deabe/splits.npz")
    train_psfs = set(splits["psf_train"].tolist())
    heldout = np.array([i for i in range(len(meta)) if i not in train_psfs])
    pairs = select_matched(meta, Zs, heldout, args.n_pairs, args.seed)
    print(f"matched pairs: {len(pairs)}", flush=True)

    idx = pd.read_parquet(CORPUS / "index.parquet")
    row_med = idx[idx.domain == "medical"].sample(n=args.n_pairs * args.n_scenes,
                                                   random_state=args.seed)
    scenes = [load_scene(idx, r) for _, r in row_med.iterrows()]
    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]

    x1, x2, m1, m2, t1, t2 = [], [], [], [], [], []
    for k, (a, b, _) in enumerate(pairs):
        h1 = np.array(psfs[a], np.float32, copy=True); h1 /= h1.sum()
        h2 = np.array(psfs[b], np.float32, copy=True); h2 /= h2.sum()
        for q in range(args.n_scenes):
            x = scenes[(k * args.n_scenes + q) % len(scenes)]
            for dst, h in ((x1, h1), (x2, h2)):
                y = fftconvolve(x, h, mode="same")
                y = zoom(y, args.size / y.shape[0], order=1)[:args.size, :args.size]
                y = y - y.mean(); y /= max(y.std(), 1e-6)
                dst.append(y)
        m1.append(meta.iloc[a].to_dict()); m2.append(meta.iloc[b].to_dict())
        t1.append(Zs[a]); t2.append(Zs[b])
    # one metadata/target entry per image (n_scenes per pair)
    m1 = [r for r in m1 for _ in range(args.n_scenes)]
    m2 = [r for r in m2 for _ in range(args.n_scenes)]
    t1 = np.repeat(np.stack(t1), args.n_scenes, axis=0)
    t2 = np.repeat(np.stack(t2), args.n_scenes, axis=0)
    x1 = torch.from_numpy(np.stack(x1)[:, None]); x2 = torch.from_numpy(np.stack(x2)[:, None])
    # metadata features with the training split's scaler/categories
    dtr = load(ROOT / ".scratch/continuous_pairs/deabe/train.npz")
    obj = sorted(set(dtr["objective"]))
    mode = sorted(set(dtr["imaging_mode"]))
    _, sc = build_meta(dtr, obj, mode)
    def mf_from_dict(d):
        arr = {k: np.array([d[k]] * 1) for k in []}
        return None
    # build a dict-style split for build_meta
    keys = ["z_um", "na", "pixel_nm", "wavelength_nm", "pinhole_au",
            "polychromatic", "bandwidth_nm"]
    def to_split(dd):
        outd = {k: np.array([r[k] for r in dd], dtype=object) for k in ("objective", "imaging_mode")}
        for k in keys:
            outd[k] = np.array([float(r[k]) if r[k] is not None and not (isinstance(r[k], float) and np.isnan(r[k])) else 0.0
                                for r in dd], dtype=np.float32)
        return outd
    fm1 = build_meta(to_split(m1), obj, mode, sc)[0]
    fm2 = build_meta(to_split(m2), obj, mode, sc)[0]
    m1t = torch.from_numpy(fm1); m2t = torch.from_numpy(fm2)
    t1 = torch.from_numpy(t1); t2 = torch.from_numpy(t2)

    ck = torch.load(args.ckpt, weights_only=False, map_location="cpu")
    model = CNNEncoder(ck["meta_dim"], 128, ck["args"].get("width", 32))
    model.load_state_dict(ck["model"]); model.eval()
    with torch.no_grad():
        mu1, _ = model(x1, m1t); mu2, _ = model(x2, m2t)
    mu1 = mu1.numpy(); mu2 = mu2.numpy(); t1 = t1.numpy(); t2 = t2.numpy()
    def per(y, p):
        return 1 - ((y - p) ** 2).sum(0) / np.maximum(((y - y.mean(0)) ** 2).sum(0), 1e-12)
    rel = per(t1 - t2, mu1 - mu2)
    ab = per(np.r_[t1, t2], np.r_[mu1, mu2])
    res = {"n_pairs": len(pairs), "n_samples": int(len(x1)),
           "rel_per_pc": rel.tolist(), "abs_per_pc": ab.tolist(),
           "rel_total": float(1 - ((t1 - t2 - (mu1 - mu2)) ** 2).sum() / ((t1 - t2) ** 2).sum())}
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("per_pc")}, indent=2))
    print("rel per-PC top8", np.round(rel[:8], 3))
    print("abs per-PC top8", np.round(ab[:8], 3))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

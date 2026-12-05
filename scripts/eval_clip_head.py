#!/usr/bin/env python3
"""Evaluate a trained CLIP-contrastive head.

Reports:
  * overall retrieval top-1 (K-way);
  * per-objective retrieval top-1 (only slots of the same objective) -- this
    asks whether the head distinguishes PSFs *within* one objective, i.e.
    whether it learned aberration rather than scale;
  * linear probes from the head embedding to rms_rad, Strehl, and a PCA
    descriptor of the PSF image;
  * within-slot / across-slot cosine (scene invariance).

Usage:
    .venv/bin/python scripts/eval_clip_head.py \
        --cache .scratch/clip_pairs/medical_deabe_1500x16.npz \
        --ckpt runs/clip_contrastive_deabe_k16/final.pt \
        --psf-dir data/processed/psf_micro_confocal_deabe_10k \
        --out runs/clip_contrastive_deabe_k16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_clip_contrastive import Head


def ridge_r2(z, target, train_mask, val_mask, alphas=np.logspace(-2, 5, 15)):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(z[train_mask])
    m = RidgeCV(alphas=alphas).fit(sc.transform(z[train_mask]), target[train_mask])
    pred = m.predict(sc.transform(z[val_mask]))
    y = target[val_mask]
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = np.load(args.cache, allow_pickle=True)
    feat = d["feat"].astype(np.float32)
    scene_row = d["scene_row"].astype(np.int64)
    slot = d["slot"].astype(np.int64)
    K = int(slot.max()) + 1
    N = len(feat) // K
    psf_index = d["psf_index"].astype(np.int64)
    psf_rms = d["psf_rms"].astype(np.float32)
    psf_strehl = d["psf_strehl"].astype(np.float32)
    psf_objective = d["psf_objective"].astype(str)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    head = Head(feat.shape[1], a["hidden"], a["out_dim"])
    head.load_state_dict(ck["model"])
    head.eval()
    with torch.no_grad():
        z = head(torch.from_numpy(feat)).numpy().reshape(N, K, -1)

    scenes = np.unique(scene_row.reshape(-1, K)[:, 0])
    rng = np.random.default_rng(a["seed"])
    rng.shuffle(scenes)
    n_val = max(1, int(round(a["val_frac"] * len(scenes))))
    val_scenes = scenes[:n_val]
    train_scenes = scenes[n_val:]
    train_mask = np.isin(scene_row.reshape(-1, K)[:, 0], train_scenes)
    val_mask = np.isin(scene_row.reshape(-1, K)[:, 0], val_scenes)

    # per-slot centroids from train scenes
    mu = np.stack([z[train_mask, p].mean(0) for p in range(K)])
    mu /= np.linalg.norm(mu, axis=1, keepdims=True).clip(min=1e-12)
    zv = z[val_mask]                       # (Nval, K, D)
    sim = np.einsum("nkd,pd->nkp", zv, mu)
    pred = sim.argmax(-1)
    truth = np.tile(np.arange(K), (len(zv), 1))
    overall_top1 = float((pred == truth).mean())

    # per-objective retrieval: restrict candidates to slots of the same objective
    per_obj = {}
    for obj in sorted(set(psf_objective)):
        slots = np.flatnonzero(psf_objective == obj)
        if len(slots) < 2:
            continue
        sub = sim[:, :, slots]             # (Nval, K, n_slots)
        p = sub.argmax(-1)
        # truth slot index within `slots`
        truth_in = np.tile(np.arange(K), (len(zv), 1))
        # map each true slot to its position in `slots` (or -1)
        pos = np.full(K, -1, dtype=int)
        pos[slots] = np.arange(len(slots))
        tpos = pos[truth_in]
        ok = tpos >= 0
        per_obj[obj] = {
            "n_slots": int(len(slots)),
            "top1": float((p[ok] == tpos[ok]).mean()),
            "chance": 1.0 / len(slots),
        }

    # linear probes
    rms_t = np.tile(psf_rms, N)
    strehl_t = np.tile(psf_strehl, N)
    zf = z.reshape(-1, z.shape[-1])
    tr_flat = np.repeat(train_mask, K)
    va_flat = np.repeat(val_mask, K)
    probes = {
        "rms_rad": ridge_r2(zf, rms_t, tr_flat, va_flat),
        "strehl": ridge_r2(zf, strehl_t, tr_flat, va_flat),
    }

    # PSF image PCA descriptor
    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    imgs = np.asarray(psfs[psf_index], np.float32)
    crop = (imgs.shape[1] // 32) * 32
    imgs = imgs[:, :crop, :crop]
    k = crop // 32
    small = imgs.reshape(len(imgs), 32, k, 32, k).mean(axis=(2, 4)).reshape(len(imgs), -1)
    from sklearn.decomposition import PCA
    desc = PCA(n_components=min(16, K), random_state=0).fit_transform(small)
    desc_t = np.tile(desc, (N, 1))
    probes["psf_pca16"] = ridge_r2(zf, desc_t, tr_flat, va_flat)

    # scene invariance
    sim_pairs = zv.reshape(-1, z.shape[-1]) @ zv.reshape(-1, z.shape[-1]).T
    same = (np.tile(np.arange(K), len(zv))[:, None]
            == np.tile(np.arange(K), len(zv))[None, :])
    within = float(sim_pairs[same].mean())
    across = float(sim_pairs[~same].mean())

    res = {
        "K": int(K), "n_scenes": int(N),
        "overall_top1": overall_top1, "chance": 1.0 / K,
        "per_objective": per_obj,
        "linear_probe_r2": probes,
        "within_slot_cos": within, "across_slot_cos": across,
        "psf_objectives": dict(zip(psf_index.tolist(), psf_objective.tolist())),
    }
    print(json.dumps(res, indent=2))
    if args.out:
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        (out / "eval.json").write_text(json.dumps(res, indent=2))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        objs = list(per_obj)
        vals = [per_obj[o]["top1"] for o in objs]
        ch = [per_obj[o]["chance"] for o in objs]
        fig, ax = plt.subplots(figsize=(9, 4.5), facecolor="white")
        x = np.arange(len(objs))
        ax.bar(x, vals, color="steelblue", label="retrieval top-1")
        ax.plot(x, ch, "r_", ms=18, label="chance (1/n_slots)")
        ax.set_xticks(x); ax.set_xticklabels(objs, rotation=25, fontsize=8)
        ax.set_ylabel("top-1 within objective")
        ax.set_title("Does the head separate PSFs within the same objective?")
        ax.legend(frameon=False); ax.grid(alpha=0.2, axis="y")
        fig.tight_layout()
        fig.savefig(out / "per_objective.png", dpi=150, bbox_inches="tight")
        print(f"saved {out / 'eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

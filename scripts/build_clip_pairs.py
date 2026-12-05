#!/usr/bin/env python3
"""Build a cached (scene x PSF) CLIP-feature table for the contrastive baseline.

For each of N medical scenes and each of K fixed PSFs:
  y = h * x  ->  CLIP ViT-B/32 (frozen) -> 512-d feature.

The cache is scene-major: row index = scene_id * K + slot.
Contrastive training then only needs the cached features (fast on CPU).

Usage:
    HF_HOME=$PWD/.scratch/hf_cache \
    .venv/bin/python scripts/build_clip_pairs.py \
        --n-scenes 1500 --k-psf 8 \
        --psf-dir data/processed/psf_micro_confocal_deabe_10k \
        --out .scratch/clip_pairs/medical_deabe_1500x8.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/processed/image_corpus_256"
CACHE = ROOT / ".scratch/hf_cache"


def clip_features(imgs: np.ndarray, model, preprocess, batch: int = 64):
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
    return np.concatenate(out).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-scenes", type=int, default=1500)
    ap.add_argument("--k-psf", type=int, default=8)
    ap.add_argument("--psf-dir", default=str(ROOT / "data/processed/psf_micro_confocal_deabe_10k"))
    ap.add_argument("--out", default=str(ROOT / ".scratch/clip_pairs/medical_deabe.npz"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip-model", default="ViT-B/32")
    ap.add_argument("--clip-pretrained", default="openai")
    ap.add_argument("--clip-batch", type=int, default=64)
    args = ap.parse_args()

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---- medical scenes (streamed; never hold all images) ---------------
    idx = pd.read_parquet(CORPUS / "index.parquet")
    idx = idx[idx.domain == "medical"]
    rows = idx.sample(n=args.n_scenes, random_state=args.seed, replace=False)
    scene_ids = rows.index.to_numpy(np.int64)
    print(f"medical scenes: {len(rows)}", flush=True)

    # ---- fixed PSF set --------------------------------------------------
    psf_meta = pd.read_parquet(Path(args.psf_dir) / "metadata.parquet")
    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    psf_idx = rng.choice(len(psf_meta), size=args.k_psf, replace=False)
    psf_meta = psf_meta.iloc[psf_idx].reset_index(drop=True)
    h_list = []
    for s in range(args.k_psf):
        h = np.array(psfs[psf_idx[s]], np.float32, copy=True)
        h /= h.sum()
        h_list.append(h)
    print(f"PSF slots: {psf_idx.tolist()}", flush=True)

    # ---- CLIP model (frozen) -------------------------------------------
    import open_clip
    print("loading CLIP ...", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained, device="cpu",
        cache_dir=str(CACHE))
    model.eval()

    # ---- stream: scene -> blur K -> CLIP -> keep only features ----------
    n, k = len(rows), args.k_psf
    buf, feats = [], []
    cap = max(1, args.clip_batch)
    t = time.time()
    for i, (_, row) in enumerate(rows.iterrows()):
        x = np.asarray(Image.open(CORPUS / row.file).convert("L"), np.float32)
        for s in range(k):
            y = fftconvolve(x, h_list[s], mode="same")
            buf.append(y.astype(np.float32))
            if len(buf) >= cap:
                feats.append(clip_features(np.stack(buf), model, preprocess, batch=cap))
                buf.clear()
        if (i + 1) % 100 == 0:
            done = i * k + len(buf)
            print(f"  scenes {i+1}/{n}  imgs {done}/{n*k}  ({time.time()-t:.0f}s)",
                  flush=True)
    if buf:
        feats.append(clip_features(np.stack(buf), model, preprocess, batch=len(buf)))
    feat = np.concatenate(feats, axis=0)
    print(f"CLIP features: {feat.shape}", flush=True)

    row_scene = np.repeat(np.arange(n), k)
    row_slot = np.tile(np.arange(k), n)
    np.savez_compressed(
        out, feat=feat, scene_row=row_scene, slot=row_slot,
        scene_ids=scene_ids, psf_index=psf_idx.astype(np.int64),
        psf_rms=psf_meta.rms_rad.to_numpy(np.float32),
        psf_strehl=psf_meta.strehl_zernike.to_numpy(np.float32),
        psf_family=(psf_meta["grid_family"].to_numpy().astype(str)
                    if "grid_family" in psf_meta else
                    np.array([str(psf_meta["prior"].iloc[0])] * len(psf_meta))),
        psf_objective=psf_meta.objective.to_numpy().astype(str),
        psf_z=psf_meta.z_um.to_numpy(np.float32),
        psf_mode=psf_meta.imaging_mode.to_numpy().astype(str),
    )
    print(f"saved {out}  feat={feat.shape}  scenes={n}  K={k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

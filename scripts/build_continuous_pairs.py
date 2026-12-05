#!/usr/bin/env python3
"""Build continuous (scene, PSF) pairs with PSF and scene splits.

PSF pool (default 512) is split into train/val/test; medical scenes are split
into train/val/test.  For each scene we sample K PSFs from the split's pool,
blur, and cache frozen-CLIP features.  The continuous target (PCA code of the
PSF) is looked up later by psf_index from .scratch/psf_targets/....

Usage:
  HF_HOME=$PWD/.scratch/hf_cache .venv/bin/python scripts/build_continuous_pairs.py \
      --psf-dir data/processed/psf_micro_confocal_deabe_10k \
      --out-dir .scratch/continuous_pairs/deabe \
      --n-train 1500 --n-val 300 --n-test 300 --psf-pool 512 --k-psf 16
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
CORPUS = ROOT / "data/processed/image_corpus_256"
CACHE = ROOT / ".scratch/hf_cache"


def make_splits(args):
    rng = np.random.default_rng(args.seed)
    idx = pd.read_parquet(CORPUS / "index.parquet")
    idx = idx[idx.domain == "medical"].reset_index(drop=False)
    total = args.n_train + args.n_val + args.n_test
    rows = idx.sample(n=total, random_state=args.seed, replace=False).reset_index(drop=True)
    perm = rng.permutation(total)
    train_rows = rows.iloc[perm[:args.n_train]].reset_index(drop=True)
    val_rows = rows.iloc[perm[args.n_train:args.n_train + args.n_val]].reset_index(drop=True)
    test_rows = rows.iloc[perm[args.n_train + args.n_val:]].reset_index(drop=True)

    meta = pd.read_parquet(Path(args.psf_dir) / "metadata.parquet")
    pool = rng.choice(len(meta), size=args.psf_pool, replace=False)
    pool = np.sort(pool)
    pperm = rng.permutation(len(pool))
    n_tr = int(round(0.7 * len(pool)))
    n_va = int(round(0.15 * len(pool)))
    psf_train = pool[pperm[:n_tr]]
    psf_val = pool[pperm[n_tr:n_tr + n_va]]
    psf_test = pool[pperm[n_tr + n_va:]]
    return meta, {
        "train": (train_rows, psf_train),
        "val": (val_rows, psf_val),
        "test": (test_rows, psf_test),
    }, {"psf_train": psf_train, "psf_val": psf_val, "psf_test": psf_test,
        "scene_train": train_rows["index"].to_numpy(),
        "scene_val": val_rows["index"].to_numpy(),
        "scene_test": test_rows["index"].to_numpy()}


def clip_features(imgs, model, preprocess, batch=64):
    import torch
    out = []
    for i in range(0, len(imgs), batch):
        tens = []
        for a in imgs[i:i + batch]:
            rgb = np.repeat(np.clip(a, 0, 255).astype(np.uint8)[..., None], 3, axis=-1)
            tens.append(preprocess(Image.fromarray(rgb)))
        with torch.no_grad():
            f = model.encode_image(torch.stack(tens))
        out.append((f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / ".scratch/continuous_pairs/deabe"))
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--psf-pool", type=int, default=512)
    ap.add_argument("--k-psf", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clip-model", default="ViT-B/32")
    ap.add_argument("--clip-pretrained", default="openai")
    ap.add_argument("--clip-batch", type=int, default=64)
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    meta, splits, split_arrays = make_splits(args)
    np.savez_compressed(out / "splits.npz", **split_arrays)
    (out / "splits.json").write_text(json.dumps(
        {k: np.asarray(v).tolist() for k, v in split_arrays.items()}, indent=2))
    print("splits:", {k: len(v[1]) for k, v in splits.items()},
          "scenes:", {k: len(v[0]) for k, v in splits.items()})

    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    import open_clip
    print("loading CLIP ...", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained, device="cpu",
        cache_dir=str(CACHE))
    model.eval()

    for name, (rows, psf_pool) in splits.items():
        rng = np.random.default_rng(args.seed + 100 + {"train": 0, "val": 1, "test": 2}[name])
        k = min(args.k_psf, len(psf_pool))
        feats, psf_ids, scene_ids = [], [], []
        buf = []
        t = time.time()
        for i, (_, row) in enumerate(rows.iterrows()):
            x = np.asarray(Image.open(CORPUS / row.file).convert("L"), np.float32)
            pair_psfs = rng.choice(psf_pool, size=k, replace=False)
            for pi in pair_psfs:
                h = np.array(psfs[pi], np.float32, copy=True)
                h /= h.sum()
                y = fftconvolve(x, h, mode="same")
                buf.append((y.astype(np.float32), int(pi), int(row["index"])))
                if len(buf) >= args.clip_batch:
                    arr = np.stack([b[0] for b in buf])
                    feats.append(clip_features(arr, model, preprocess, args.clip_batch))
                    psf_ids.extend(b[1] for b in buf)
                    scene_ids.extend(b[2] for b in buf)
                    buf.clear()
            if (i + 1) % 100 == 0:
                print(f"  {name} scenes {i+1}/{len(rows)}  ({time.time()-t:.0f}s)",
                      flush=True)
        if buf:
            arr = np.stack([b[0] for b in buf])
            feats.append(clip_features(arr, model, preprocess, len(buf)))
            psf_ids.extend(b[1] for b in buf)
            scene_ids.extend(b[2] for b in buf)
        feat = np.concatenate(feats, axis=0)
        pid = np.asarray(psf_ids, np.int64)
        sid = np.asarray(scene_ids, np.int64)
        pm = meta.iloc[pid]
        np.savez_compressed(
            out / f"{name}.npz", feat=feat, psf_index=pid, scene_id=sid,
            rms=pm.rms_rad.to_numpy(np.float32),
            strehl=pm.strehl_zernike.to_numpy(np.float32),
            objective=pm.objective.to_numpy().astype(str),
            z_um=pm.z_um.to_numpy(np.float32),
            na=pm.na.to_numpy(np.float32),
            pixel_nm=pm.pixel_nm.to_numpy(np.float32),
            wavelength_nm=pm.wavelength_nm.to_numpy(np.float32),
            pinhole_au=pm.pinhole_au.fillna(0.0).to_numpy(np.float32),
            polychromatic=pm.polychromatic.to_numpy(np.float32),
            bandwidth_nm=pm.bandwidth_nm.to_numpy(np.float32),
            imaging_mode=pm.imaging_mode.to_numpy().astype(str),
        )
        print(f"saved {out / f'{name}.npz'}  feat={feat.shape}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

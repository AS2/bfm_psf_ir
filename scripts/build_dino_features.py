#!/usr/bin/env python3
"""Recompute features for the existing continuous (scene, PSF) pairs with DINOv2.

Uses the exact scene_id / psf_index pairs already stored in
.scratch/continuous_pairs/<name>/<split>.npz, so the comparison with CLIP is
apples-to-apples (same pairs, same targets).

Usage:
  HF_HOME=$PWD/.scratch/hf_cache .venv/bin/python scripts/build_dino_features.py \
      --pairs-dir .scratch/continuous_pairs/deabe --psf-dir data/processed/psf_micro_confocal_deabe_10k \
      --split train --max-pairs 4000 --out .scratch/dino_pairs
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


def dino_features(imgs, model, transform, batch=32):
    import torch
    out = []
    for i in range(0, len(imgs), batch):
        tens = []
        for a in imgs[i:i + batch]:
            rgb = np.repeat(np.clip(a, 0, 255).astype(np.uint8)[..., None], 3, axis=-1)
            tens.append(transform(Image.fromarray(rgb)))
        with torch.no_grad():
            f = model(torch.stack(tens))
        out.append(f.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--max-pairs", type=int, default=0, help="0 = all")
    ap.add_argument("--out", default=str(ROOT / ".scratch/dino_pairs"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = np.load(Path(args.pairs_dir) / f"{args.split}.npz", allow_pickle=True)
    n = len(d["feat"])
    rng = np.random.default_rng(args.seed)
    sel = np.arange(n) if args.max_pairs <= 0 else rng.choice(n, size=min(args.max_pairs, n), replace=False)
    sel = np.sort(sel)
    print(f"{args.split}: {len(sel)}/{n} pairs", flush=True)

    idx = pd.read_parquet(CORPUS / "index.parquet")
    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    scene_cache = {}
    imgs = []
    keep = {k: d[k][sel] for k in d.files if k != "feat"}
    t = time.time()
    for j, i in enumerate(sel):
        sid = int(d["scene_id"][i]); pid = int(d["psf_index"][i])
        if sid not in scene_cache:
            row = idx.loc[sid]
            scene_cache[sid] = np.asarray(Image.open(CORPUS / row.file).convert("L"), np.float32)
        x = scene_cache[sid]
        h = np.array(psfs[pid], np.float32, copy=True); h /= h.sum()
        imgs.append(fftconvolve(x, h, mode="same").astype(np.float32))
        if (j + 1) % 500 == 0:
            print(f"  blur {j+1}/{len(sel)} ({time.time()-t:.0f}s)", flush=True)

    import timm
    model = timm.create_model(args.model, pretrained=True, num_classes=0,
                              dynamic_img_size=True)
    model.eval()
    cfg = model.pretrained_cfg
    transform = timm.data.create_transform(
        input_size=(3, 224, 224), mean=cfg["mean"], std=cfg["std"],
        is_training=False)
    print("DINO forward ...", flush=True)
    t = time.time()
    feat = dino_features(imgs, model, transform, args.batch)
    print(f"  done {time.time()-t:.0f}s, feat={feat.shape}", flush=True)
    np.savez_compressed(out / f"{args.split}_dino.npz", feat=feat, **keep)
    print(f"saved {out / f'{args.split}_dino.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

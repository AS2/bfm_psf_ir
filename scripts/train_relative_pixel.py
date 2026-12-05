#!/usr/bin/env python3
"""Pixel-level paired/relative encoder (decisive scene-nuisance test).

Same scene x, two PSFs: y1 = h1*x, y2 = h2*x.  A shared pixel CNN E(y, meta)
predicts the PSF code; the loss includes
    NLL(t1, mu1) + NLL(t2, mu2) + lambda * MSE(mu1 - mu2, t1 - t2).
The relative term cancels the scene.  If the fine PCA components become
predictable in the difference, the fine PSF is in the images and the absolute
model failed because of the scene; if not, it is an information limit.

Usage:
  .venv/bin/python scripts/train_relative_pixel.py \
      --pairs-dir .scratch/continuous_pairs/deabe \
      --targets .scratch/psf_targets/deabe_pca128.npz \
      --psf-dir data/processed/psf_micro_confocal_deabe_10k \
      --out runs/relative_pixel_deabe --n-scenes 500 --epochs 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.signal import fftconvolve
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/processed/image_corpus_256"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_custom_encoder import CNNEncoder, gaussian_nll
from train_psf_embedding import build_meta


def load(pp):
    d = np.load(pp, allow_pickle=True)
    return {k: d[k] for k in d.files}


def load_images(rows, d, psf_dir, size=96):
    idx = pd.read_parquet(CORPUS / "index.parquet")
    psfs = np.load(Path(psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    cache = {}
    imgs = np.empty((len(rows), size, size), np.float32)
    t = time.time()
    for j, i in enumerate(rows):
        sid = int(d["scene_id"][i]); pid = int(d["psf_index"][i])
        if sid not in cache:
            row = idx.loc[sid]
            cache[sid] = np.asarray(Image.open(CORPUS / row.file).convert("L"), np.float32)
        h = np.array(psfs[pid], np.float32, copy=True); h /= h.sum()
        y = fftconvolve(cache[sid], h, mode="same")
        y = zoom(y, size / y.shape[0], order=1)[:size, :size]
        y = y - y.mean(); y /= max(y.std(), 1e-6)
        imgs[j] = y
        if (j + 1) % 500 == 0:
            print(f"  images {j+1}/{len(rows)} ({time.time()-t:.0f}s)", flush=True)
    return imgs


def select_pairs(d, n_scenes, n_pairs, seed, Zs=None, hard=False, fine_slice=slice(1, 16),
                 hard_frac=0.0):
    rng = np.random.default_rng(seed)
    scenes = np.unique(d["scene_id"])
    rng.shuffle(scenes)
    scenes = scenes[:n_scenes]
    i1, i2 = [], []
    frac = 1.0 if hard else float(hard_frac)
    n_hard = int(round(n_pairs * frac))
    for s in scenes:
        rr = np.flatnonzero(d["scene_id"] == s)
        used = 0
        if n_hard > 0 and Zs is not None and len(rr) > 1:
            combos = [(a, b) for ai, a in enumerate(rr) for b in rr[ai + 1:]]
            score = [float(np.linalg.norm(Zs[d["psf_index"][a]][fine_slice]
                                          - Zs[d["psf_index"][b]][fine_slice]))
                     for a, b in combos]
            order = np.argsort(score)[::-1][:n_hard]
            for k in order:
                i1.append(combos[k][0]); i2.append(combos[k][1])
            used = len(order)
        rng.shuffle(rr)
        for k in range(n_pairs - used):
            i1.append(rr[(2 * k) % len(rr)]); i2.append(rr[(2 * k + 1) % len(rr)])
    return np.asarray(i1), np.asarray(i2), scenes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs/relative_pixel_deabe"))
    ap.add_argument("--n-scenes", type=int, default=500)
    ap.add_argument("--n-val-scenes", type=int, default=100)
    ap.add_argument("--n-test-scenes", type=int, default=100)
    ap.add_argument("--n-pairs", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rel-weight", type=float, default=1.0)
    ap.add_argument("--relative-only", action="store_true")
    ap.add_argument("--anchor-weight", type=float, default=0.0)
    ap.add_argument("--fine-weight", type=float, default=3.0)
    ap.add_argument("--hard-pairs", action="store_true")
    ap.add_argument("--hard-frac", type=float, default=0.5)
    ap.add_argument("--norm-rel", action="store_true", default=True)
    ap.add_argument("--no-norm-rel", dest="norm_rel", action="store_false")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tgt = load(args.targets); Zs = tgt["Zs"].astype(np.float32)
    dtr = load(Path(args.pairs_dir) / "train.npz")
    dva = load(Path(args.pairs_dir) / "val.npz")
    dte = load(Path(args.pairs_dir) / "test.npz")

    tr1, tr2, _ = select_pairs(dtr, args.n_scenes, args.n_pairs, args.seed,
                               Zs=Zs, hard=args.hard_pairs, hard_frac=args.hard_frac)
    va1, va2, _ = select_pairs(dva, args.n_val_scenes, args.n_pairs, args.seed + 1,
                               Zs=Zs, hard=False)
    te1, te2, _ = select_pairs(dte, args.n_test_scenes, args.n_pairs, args.seed + 2,
                               Zs=Zs, hard=False)
    print(f"pairs: train {len(tr1)}, val {len(va1)}, test {len(te1)}", flush=True)
    tr_rows = np.unique(np.r_[tr1, tr2]); va_rows = np.unique(np.r_[va1, va2]); te_rows = np.unique(np.r_[te1, te2])
    tr_imgs = load_images(tr_rows, dtr, args.psf_dir, args.size)
    va_imgs = load_images(va_rows, dva, args.psf_dir, args.size)
    te_imgs = load_images(te_rows, dte, args.psf_dir, args.size)
    tr_pos = {int(r): i for i, r in enumerate(tr_rows)}
    va_pos = {int(r): i for i, r in enumerate(va_rows)}
    te_pos = {int(r): i for i, r in enumerate(te_rows)}

    obj = sorted(set(dtr["objective"]) | set(dva["objective"]) | set(dte["objective"]))
    mode = sorted(set(dtr["imaging_mode"]) | set(dva["imaging_mode"]) | set(dte["imaging_mode"]))
    _, sc = build_meta(dtr, obj, mode)
    def mf(d, rows): return build_meta({k: d[k][rows] for k in d}, obj, mode, sc)[0]
    trm = mf(dtr, tr_rows); vam = mf(dva, va_rows); tem = mf(dte, te_rows)

    def pair_tensors(imgs, pos, d, m, i1, i2):
        x1 = torch.from_numpy(imgs[[pos[int(r)] for r in i1]][:, None])
        x2 = torch.from_numpy(imgs[[pos[int(r)] for r in i2]][:, None])
        m1 = torch.from_numpy(m[[pos[int(r)] for r in i1]])
        m2 = torch.from_numpy(m[[pos[int(r)] for r in i2]])
        t1 = torch.from_numpy(Zs[d["psf_index"][i1]])
        t2 = torch.from_numpy(Zs[d["psf_index"][i2]])
        return x1, x2, m1, m2, t1, t2
    trt = pair_tensors(tr_imgs, tr_pos, dtr, trm, tr1, tr2)
    vat = pair_tensors(va_imgs, va_pos, dva, vam, va1, va2)
    tet = pair_tensors(te_imgs, te_pos, dte, tem, te1, te2)

    model = CNNEncoder(trm.shape[1], 128, args.width)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    best = {"val": 1e18}; patience = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(trt[0])); losses = []
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            mu1, lv1 = model(trt[0][b], trt[2][b])
            mu2, lv2 = model(trt[1][b], trt[3][b])
            w = torch.ones(mu1.shape[-1], device=mu1.device)
            w[1:16] = args.fine_weight
            w = w / w.mean()
            dmu = mu1 - mu2; dt = trt[4][b] - trt[5][b]
            err = (((dmu - dt) ** 2) * w).sum(1)
            if args.norm_rel:
                rel = (err / (((dt ** 2) * w).sum(1) + 1e-2)).mean()
            else:
                rel = err.mean()
            anchor = (1.0 - float(args.relative_only)) * args.anchor_weight * (
                gaussian_nll(trt[4][b], mu1, lv1) + gaussian_nll(trt[5][b], mu2, lv2))
            loss = args.rel_weight * rel + anchor
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        model.eval()
        with torch.no_grad():
            vm1, vl1 = model(vat[0], vat[2]); vm2, vl2 = model(vat[1], vat[3])
            vnll = float(gaussian_nll(vat[4], vm1, vl1) + gaussian_nll(vat[5], vm2, vl2))
            wv = torch.ones(vm1.shape[-1]); wv[1:16] = args.fine_weight
            wv = wv / wv.mean()
            verr = ((((vm1 - vm2) - (vat[4] - vat[5])) ** 2) * wv).sum(1)
            vrel = float((verr / (((vat[4] - vat[5]) ** 2 * wv).sum(1) + 1e-2)).mean()
                         if args.norm_rel else verr.mean())
            vscore = args.rel_weight * vrel + (1.0 - float(args.relative_only)) * args.anchor_weight * vnll
        if vscore < best["val"]:
            best = {"val": vscore, "epoch": epoch}
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "meta_dim": trm.shape[1]}, out / "best.pt")
            patience = 0
        else:
            patience += 1
        print(f"  epoch {epoch:3d} train {np.mean(losses):.4f} val_nll {vnll:.4f} val_rel {vrel:.4f} best {best['val']:.4f}", flush=True)
        if patience >= 8:
            print("early stop"); break

    ck = torch.load(out / "best.pt", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    with torch.no_grad():
        mu1, lv1 = model(tet[0], tet[2]); mu2, lv2 = model(tet[1], tet[3])
    mu1 = mu1.numpy(); mu2 = mu2.numpy(); t1 = tet[4].numpy(); t2 = tet[5].numpy()
    def per_pc(y, p):
        return 1 - ((y - p) ** 2).sum(0) / np.maximum(((y - y.mean(0)) ** 2).sum(0), 1e-12)
    abs_r2 = per_pc(np.concatenate([t1, t2]), np.concatenate([mu1, mu2]))
    rel_r2 = per_pc(t1 - t2, mu1 - mu2)
    rel_tot = 1 - ((t1 - t2 - (mu1 - mu2)) ** 2).sum() / ((t1 - t2) ** 2).sum()
    res = {"abs_r2_total": float(1 - ((np.concatenate([t1, t2]) - np.concatenate([mu1, mu2])) ** 2).sum()
                                / ((np.concatenate([t1, t2]) - np.concatenate([t1, t2]).mean(0)) ** 2).sum()),
           "rel_r2_total": float(rel_tot), "abs_per_pc": abs_r2.tolist(),
           "rel_per_pc": rel_r2.tolist(), "best_epoch": best["epoch"],
           "relative_only": bool(args.relative_only), "fine_weight": args.fine_weight,
           "hard_pairs": bool(args.hard_pairs), "hard_frac": args.hard_frac,
           "norm_rel": bool(args.norm_rel), "anchor_weight": args.anchor_weight}
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("per_pc")}, indent=2))
    print("abs per-PC top8", np.round(abs_r2[:8], 3))
    print("rel per-PC top8", np.round(rel_r2[:8], 3))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

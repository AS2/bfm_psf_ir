#!/usr/bin/env python3
"""Custom low-level CNN encoder for the continuous PSF code.

Why: CLIP and DINO are semantic / blur-robust and both fail on the fine PCA
components of the PSF.  Here we train a small CNN from scratch on the actual
blurred images, with:
  * Gaussian NLL to the continuous PSF code (PCA-128);
  * a supervised-contrastive auxiliary on the predicted code, positives =
    same PSF / different scene (this is the scene-invariance pressure).
PSF and scene splits are the same as the continuous pairs cache.

Usage:
  .venv/bin/python scripts/train_custom_encoder.py \
      --pairs-dir .scratch/continuous_pairs/deabe \
      --targets .scratch/psf_targets/deabe_pca128.npz \
      --psf-dir data/processed/psf_micro_confocal_deabe_10k \
      --out runs/custom_encoder_deabe --epochs 30
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.signal import fftconvolve
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/processed/image_corpus_256"


class CNNEncoder(nn.Module):
    def __init__(self, meta_dim: int, out_dim: int = 128, width: int = 32):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, width, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(width * 4, width * 4, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.meta = nn.Sequential(nn.Linear(meta_dim, 64), nn.GELU())
        self.head = nn.Sequential(nn.Linear(width * 4 + 64, 256), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(256, 2 * out_dim))

    def forward(self, img, meta):
        h = torch.cat([self.cnn(img), self.meta(meta)], dim=-1)
        out = self.head(h)
        mu, logvar = out.chunk(2, dim=-1)
        return mu, logvar.clamp(-6.0, 6.0)


def load_subset(pairs_dir: Path, split: str, psf_dir: Path, max_pairs: int,
                size: int = 96, seed: int = 0):
    d = np.load(pairs_dir / f"{split}.npz", allow_pickle=True)
    n = len(d["feat"])
    rng = np.random.default_rng(seed)
    sel = (np.arange(n) if max_pairs <= 0
           else np.sort(rng.choice(n, size=min(max_pairs, n), replace=False)))
    idx = pd.read_parquet(CORPUS / "index.parquet")
    psfs = np.load(psf_dir / "psfs.npy", mmap_mode="r")[:, 0, 0]
    scene_cache = {}
    imgs = np.empty((len(sel), size, size), np.float32)
    t = time.time()
    for j, i in enumerate(sel):
        sid = int(d["scene_id"][i]); pid = int(d["psf_index"][i])
        if sid not in scene_cache:
            row = idx.loc[sid]
            scene_cache[sid] = np.asarray(Image.open(CORPUS / row.file).convert("L"), np.float32)
        h = np.array(psfs[pid], np.float32, copy=True); h /= h.sum()
        y = fftconvolve(scene_cache[sid], h, mode="same")
        y = zoom(y, size / y.shape[0], order=1)
        y = y[:size, :size]
        y = y - y.mean(); y /= max(y.std(), 1e-6)
        imgs[j] = y
        if (j + 1) % 500 == 0:
            print(f"  {split} images {j+1}/{len(sel)} ({time.time()-t:.0f}s)", flush=True)
    keep = {k: d[k][sel] for k in d.files if k != "feat"}
    return imgs, keep


def gaussian_nll(t, mu, logvar):
    var = torch.exp(logvar)
    return (0.5 * (logvar + (t - mu) ** 2 / var)).mean()


def supcon(mu, labels, tau=0.1):
    z = F.normalize(mu, dim=-1)
    sim = z @ z.t() / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    if pos.sum() == 0:
        return torch.tensor(0.0, device=z.device)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(log_prob * pos).sum() / pos.sum()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs/custom_encoder_deabe"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-train", type=int, default=4000)
    ap.add_argument("--max-val", type=int, default=800)
    ap.add_argument("--max-test", type=int, default=1000)
    ap.add_argument("--supcon-weight", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tgt = np.load(args.targets, allow_pickle=True)
    Zs = tgt["Zs"].astype(np.float32)

    imgs, dtr = load_subset(Path(args.pairs_dir), "train", Path(args.psf_dir),
                            args.max_train, seed=args.seed)
    vimgs, dva = load_subset(Path(args.pairs_dir), "val", Path(args.psf_dir),
                             args.max_val, seed=args.seed)
    timgs, dte = load_subset(Path(args.pairs_dir), "test", Path(args.psf_dir),
                             args.max_test, seed=args.seed)

    from train_psf_embedding import build_meta
    obj = sorted(set(dtr["objective"]) | set(dva["objective"]) | set(dte["objective"]))
    mode = sorted(set(dtr["imaging_mode"]) | set(dva["imaging_mode"]) | set(dte["imaging_mode"]))
    _, sc = build_meta(dtr, obj, mode)
    def mf(d): return build_meta(d, obj, mode, sc)[0]
    trm, vam, tem = mf(dtr), mf(dva), mf(dte)
    tr_y = Zs[dtr["psf_index"]]; va_y = Zs[dva["psf_index"]]; te_y = Zs[dte["psf_index"]]
    tr_lab = torch.from_numpy(dtr["psf_index"].astype(np.int64))

    tr_x = torch.from_numpy(imgs[:, None]); va_x = torch.from_numpy(vimgs[:, None])
    te_x = torch.from_numpy(timgs[:, None])
    tr_m = torch.from_numpy(trm); va_m = torch.from_numpy(vam); te_m = torch.from_numpy(tem)
    tr_t = torch.from_numpy(tr_y); va_t = torch.from_numpy(va_y); te_t = torch.from_numpy(te_y)

    model = CNNEncoder(trm.shape[1], 128)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    best = {"val_nll": 1e18}; patience = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_x))
        losses = []
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            mu, logvar = model(tr_x[b], tr_m[b])
            loss = gaussian_nll(tr_t[b], mu, logvar) + args.supcon_weight * supcon(mu, tr_lab[b])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        model.eval()
        with torch.no_grad():
            vm, vl = model(va_x, va_m)
            vnll = float(gaussian_nll(va_t, vm, vl))
        if vnll < best["val_nll"]:
            best = {"val_nll": vnll, "epoch": epoch}
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "meta_dim": trm.shape[1]}, out / "best.pt")
            patience = 0
        else:
            patience += 1
        print(f"  epoch {epoch:3d} train {np.mean(losses):.4f} val_nll {vnll:.4f} best {best['val_nll']:.4f}", flush=True)
        if patience >= 10:
            print("early stop"); break

    ck = torch.load(out / "best.pt", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    with torch.no_grad():
        mu, logvar = model(te_x, te_m)
    mu = mu.numpy(); logvar = logvar.numpy(); t = te_y
    var = np.exp(logvar)
    per = 1 - ((t - mu) ** 2).sum(0) / np.maximum(((t - t.mean(0)) ** 2).sum(0), 1e-12)
    tot = 1 - ((t - mu) ** 2).sum() / ((t - t.mean(0)) ** 2).sum()
    test_psfs = np.unique(dte["psf_index"])
    cand = Zs[test_psfs]
    d2 = ((mu[:, None, :] - cand[None, :, :]) ** 2).sum(-1)
    true_pos = np.array([np.flatnonzero(test_psfs == p)[0] for p in dte["psf_index"]])
    top1 = float((d2.argmin(1) == true_pos).mean())
    from scipy.stats import chi2
    mahal2 = ((t - mu) ** 2 / var).sum(1)
    cov90 = float((mahal2 < chi2.ppf(0.90, t.shape[1])).mean())
    res = {"test_nll": float((0.5 * (logvar + (t - mu) ** 2 / var)).mean()),
           "test_r2": float(tot), "per_pc_r2": per.tolist(),
           "retrieval_top1": top1, "chance_top1": 1.0 / len(test_psfs),
           "coverage90": cov90, "best_epoch": best["epoch"]}
    print(json.dumps({k: v for k, v in res.items() if k != "per_pc_r2"}, indent=2))
    print("per-PC top8", np.round(per[:8], 3))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

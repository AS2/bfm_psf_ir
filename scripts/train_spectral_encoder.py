#!/usr/bin/env python3
"""Frequency-domain PSF encoder.

Key idea: after blurring, Y = H * X.  The scene spectrum X has a smooth 1/f
envelope; the PSF OTF H has rings/zeros/attenuations.  If we subtract a smooth
envelope from log|Y|^2, the residual highlights the OTF structure.  A CNN on
that residual (plus the log-spectrum itself and metadata) predicts the
continuous PSF code (PCA-128) with a Gaussian NLL + SupCon auxiliary.

Usage:
  .venv/bin/python scripts/train_spectral_encoder.py \
      --pairs-dir .scratch/continuous_pairs/deabe \
      --targets .scratch/psf_targets/deabe_pca128.npz \
      --psf-dir data/processed/psf_micro_confocal_deabe_10k \
      --out runs/spectral_encoder_w48_d4 --width 48 --depth 4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_custom_encoder import gaussian_nll, load_subset, supcon


class ConvTrunk(nn.Module):
    def __init__(self, in_ch: int, width: int, depth: int):
        super().__init__()
        layers = []
        c = in_ch
        for i in range(depth):
            out = width * (2 if i >= 1 else 1)
            layers += [nn.Conv2d(c, out, 3, stride=2, padding=1), nn.GELU()]
            c = out
        self.out_dim = c
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class SpectralCNN(nn.Module):
    def __init__(self, in_ch: int, meta_dim: int, width: int = 48,
                 depth: int = 4, out_dim: int = 128):
        super().__init__()
        self.cnn = ConvTrunk(in_ch, width, depth)
        self.meta = nn.Sequential(nn.Linear(meta_dim, 64), nn.GELU())
        self.head = nn.Sequential(nn.Linear(self.cnn.out_dim + 64, 256), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(256, 2 * out_dim))

    def forward(self, spec, meta):
        h = torch.cat([self.cnn(spec), self.meta(meta)], dim=-1)
        out = self.head(h)
        mu, logvar = out.chunk(2, dim=-1)
        return mu, logvar.clamp(-6.0, 6.0)


class HybridCNN(nn.Module):
    def __init__(self, in_ch: int, meta_dim: int, width: int = 48,
                 depth: int = 4, out_dim: int = 128):
        super().__init__()
        self.pixel = ConvTrunk(1, width, depth)
        self.spec = ConvTrunk(in_ch, width, depth)
        self.meta = nn.Sequential(nn.Linear(meta_dim, 64), nn.GELU())
        hdim = self.pixel.out_dim + self.spec.out_dim + 64
        self.head = nn.Sequential(nn.Linear(hdim, 256), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(256, 2 * out_dim))

    def forward(self, img, spec, meta):
        h = torch.cat([self.pixel(img), self.spec(spec), self.meta(meta)], dim=-1)
        out = self.head(h)
        mu, logvar = out.chunk(2, dim=-1)
        return mu, logvar.clamp(-6.0, 6.0)


def spectral_features(imgs: np.ndarray, sigma: float = 8.0, use_prior=None):
    """imgs: (N,H,W) -> (N,2,H,W): log power spectrum + envelope residual."""
    from scipy.ndimage import gaussian_filter
    F = np.fft.fftshift(np.fft.fft2(imgs, axes=(-2, -1)), axes=(-2, -1))
    logp = np.log1p(np.abs(F) ** 2).astype(np.float32)
    env = gaussian_filter(logp, sigma=(0, sigma, sigma))
    resid = (logp - env).astype(np.float32)
    chans = [logp]
    if use_prior is not None:
        chans.append((logp - use_prior[None]).astype(np.float32))
    chans.append(resid)
    return np.stack(chans, axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--psf-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs/spectral_encoder"))
    ap.add_argument("--arch", default="spectral", choices=["spectral", "hybrid"])
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-train", type=int, default=4000)
    ap.add_argument("--max-val", type=int, default=800)
    ap.add_argument("--max-test", type=int, default=1000)
    ap.add_argument("--supcon-weight", type=float, default=0.1)
    ap.add_argument("--sigma", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tgt = np.load(args.targets, allow_pickle=True)
    Zs = tgt["Zs"].astype(np.float32)

    tr_imgs, dtr = load_subset(Path(args.pairs_dir), "train", Path(args.psf_dir),
                               args.max_train, size=args.size, seed=args.seed)
    va_imgs, dva = load_subset(Path(args.pairs_dir), "val", Path(args.psf_dir),
                               args.max_val, size=args.size, seed=args.seed)
    te_imgs, dte = load_subset(Path(args.pairs_dir), "test", Path(args.psf_dir),
                               args.max_test, size=args.size, seed=args.seed)

    from train_psf_embedding import build_meta
    obj = sorted(set(dtr["objective"]) | set(dva["objective"]) | set(dte["objective"]))
    mode = sorted(set(dtr["imaging_mode"]) | set(dva["imaging_mode"]) | set(dte["imaging_mode"]))
    _, sc = build_meta(dtr, obj, mode)
    def mf(d): return build_meta(d, obj, mode, sc)[0]
    trm, vam, tem = mf(dtr), mf(dva), mf(dte)

    t = time.time()
    tr_s = spectral_features(tr_imgs, args.sigma)
    va_s = spectral_features(va_imgs, args.sigma)
    te_s = spectral_features(te_imgs, args.sigma)
    # standardise per channel/frequency bin on train
    mu = tr_s.mean((0, 2, 3), keepdims=True)
    sd = tr_s.std((0, 2, 3), keepdims=True) + 1e-6
    tr_s = (tr_s - mu) / sd; va_s = (va_s - mu) / sd; te_s = (te_s - mu) / sd
    print(f"spectra: {tr_s.shape} in {time.time()-t:.0f}s", flush=True)

    tr_y = torch.from_numpy(Zs[dtr["psf_index"]])
    va_y = torch.from_numpy(Zs[dva["psf_index"]])
    te_y = torch.from_numpy(Zs[dte["psf_index"]])
    tr_lab = torch.from_numpy(dtr["psf_index"].astype(np.int64))
    tr_x = torch.from_numpy(tr_s); va_x = torch.from_numpy(va_s); te_x = torch.from_numpy(te_s)
    tr_img = torch.from_numpy(tr_imgs[:, None]); va_img = torch.from_numpy(va_imgs[:, None])
    te_img = torch.from_numpy(te_imgs[:, None])
    tr_m = torch.from_numpy(trm); va_m = torch.from_numpy(vam); te_m = torch.from_numpy(tem)

    if args.arch == "hybrid":
        model = HybridCNN(tr_s.shape[1], trm.shape[1], args.width, args.depth)
    else:
        model = SpectralCNN(tr_s.shape[1], trm.shape[1], args.width, args.depth)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    best = {"val_nll": 1e18}; patience = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_x)); losses = []
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            mu_, lv_ = (model(tr_img[b], tr_x[b], tr_m[b]) if args.arch == "hybrid"
                        else model(tr_x[b], tr_m[b]))
            loss = gaussian_nll(tr_y[b], mu_, lv_) + args.supcon_weight * supcon(mu_, tr_lab[b])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        model.eval()
        with torch.no_grad():
            vm, vl = (model(va_img, va_x, va_m) if args.arch == "hybrid"
                      else model(va_x, va_m))
            vnll = float(gaussian_nll(va_y, vm, vl))
        if vnll < best["val_nll"]:
            best = {"val_nll": vnll, "epoch": epoch}
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "meta_dim": trm.shape[1], "mu": mu, "sd": sd}, out / "best.pt")
            patience = 0
        else:
            patience += 1
        print(f"  epoch {epoch:3d} train {np.mean(losses):.4f} val_nll {vnll:.4f} best {best['val_nll']:.4f}", flush=True)
        if patience >= 10:
            print("early stop"); break

    ck = torch.load(out / "best.pt", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    with torch.no_grad():
        mu_, lv_ = (model(te_img, te_x, te_m) if args.arch == "hybrid"
                    else model(te_x, te_m))
    mu_ = mu_.numpy(); lv_ = lv_.numpy(); t = te_y.numpy(); var = np.exp(lv_)
    per = 1 - ((t - mu_) ** 2).sum(0) / np.maximum(((t - t.mean(0)) ** 2).sum(0), 1e-12)
    tot = 1 - ((t - mu_) ** 2).sum() / ((t - t.mean(0)) ** 2).sum()
    test_psfs = np.unique(dte["psf_index"]); cand = Zs[test_psfs]
    d2 = ((mu_[:, None, :] - cand[None, :, :]) ** 2).sum(-1)
    true_pos = np.array([np.flatnonzero(test_psfs == p)[0] for p in dte["psf_index"]])
    top1 = float((d2.argmin(1) == true_pos).mean())
    from scipy.stats import chi2
    mahal2 = ((t - mu_) ** 2 / var).sum(1)
    cov90 = float((mahal2 < chi2.ppf(0.90, t.shape[1])).mean())
    res = {"arch": {"kind": args.arch, "width": args.width, "depth": args.depth,
                    "size": args.size, "sigma": args.sigma},
           "test_nll": float((0.5 * (lv_ + (t - mu_) ** 2 / var)).mean()),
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

#!/usr/bin/env python3
"""Evaluate a trained PSF VAE: reconstruction, OTF, latent geometry."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402

from data import PSFCollate, PSFPairDataset, SplitConfig, build_splits  # noqa: E402
from models import build_model  # noqa: E402
from training.losses import hf_descriptor, ncc_loss, otf_loss  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/psf_vae_eval.png")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    domains = [d.strip() for d in a["domains"].split(",") if d.strip()]
    cfg = SplitConfig(domain=domains, test_fraction=a["test_fraction"],
                      seed=a["seed"], psf_group=a["psf_group"])
    splits = build_splits(a["corpus"], a["psf"], cfg)
    test_images = splits[1].iloc[:args.limit]
    test_psfs = splits[3]
    ds = PSFPairDataset(test_images, test_psfs, a["corpus"], a["psf"],
                        train=False, seed=a["seed"])
    loader = DataLoader(ds, batch_size=8, shuffle=False,
                        collate_fn=PSFCollate(device))
    model = build_model(a).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    preds, targets, mus, descs, xs = [], [], [], [], []
    metrics = {"ncc": 0.0, "otf": 0.0, "n": 0}
    with torch.no_grad():
        for batch in loader:
            out = model(batch["x"], batch["meta"])
            pred, mu = out[0], out[1]
            metrics["ncc"] += float(ncc_loss(pred, batch["y"])) * len(pred)
            metrics["otf"] += float(otf_loss(pred, batch["y"])) * len(pred)
            metrics["n"] += len(pred)
            preds.append(pred.cpu())
            targets.append(batch["y"].cpu())
            mus.append(mu.cpu())
            descs.append(hf_descriptor(batch["y"]).cpu())
            xs.append(batch["x"][:1].cpu())
    n = metrics.pop("n")
    for k in ("ncc", "otf"):
        metrics[k] /= max(n, 1)
    preds = torch.cat(preds)
    targets = torch.cat(targets)
    mus = torch.cat(mus)
    descs = torch.cat(descs)
    print(json.dumps(metrics, indent=2))

    # latent PCA
    u, s, v = torch.pca_lowrank(mus - mus.mean(0, keepdim=True), q=2)
    pc = (mus - mus.mean(0, keepdim=True)) @ v[:, :2]

    # radial MTF curves
    def radial(psf):
        otf = torch.fft.fftshift(torch.fft.fft2(psf, norm="ortho"),
                                 dim=(-2, -1)).abs()
        h, w = psf.shape[-2:]
        dc = otf[..., h // 2, w // 2].clamp_min(1e-8)
        otf = otf / dc[..., None, None]
        y = torch.linspace(-1, 1, h)
        x = torch.linspace(-1, 1, w)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        r = torch.sqrt(xx ** 2 + yy ** 2).flatten()
        vals = otf[:, 0].reshape(otf.shape[0], -1)
        bins = torch.linspace(0, 1, 41)
        out = []
        for i in range(len(bins) - 1):
            m = (r >= bins[i]) & (r < bins[i + 1])
            if m.any():
                out.append(vals[:, m].mean(dim=1))
            else:
                out.append(torch.zeros(vals.shape[0]))
        return torch.stack(out, dim=1)

    mtf_p = radial(preds)
    mtf_t = radial(targets)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8), facecolor="white")
    axes[0, 0].imshow(xs[0][0, 0], cmap="gray")
    axes[0, 0].set_title("x (blurred)"); axes[0, 0].axis("off")
    axes[0, 1].imshow(targets[0, 0], cmap="inferno", norm=PowerNorm(0.35))
    axes[0, 1].set_title("GT PSF"); axes[0, 1].axis("off")
    axes[0, 2].imshow(preds[0, 0], cmap="inferno", norm=PowerNorm(0.35))
    axes[0, 2].set_title("reconstruction"); axes[0, 2].axis("off")

    sc = axes[1, 0].scatter(pc[:, 0], pc[:, 1], c=descs, s=6, cmap="viridis")
    plt.colorbar(sc, ax=axes[1, 0], label="HF MTF descriptor")
    axes[1, 0].set_title("latent PCA (colored by HF masking)")
    axes[1, 0].grid(alpha=0.2)

    axes[1, 1].plot(mtf_t.mean(0), label="GT")
    axes[1, 1].plot(mtf_p.mean(0), label="pred")
    axes[1, 1].set_title("radial MTF"); axes[1, 1].legend(); axes[1, 1].grid(alpha=0.2)

    axes[1, 2].imshow(preds[1, 0], cmap="inferno", norm=PowerNorm(0.35))
    axes[1, 2].set_title("reconstruction 2"); axes[1, 2].axis("off")
    fig.tight_layout()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

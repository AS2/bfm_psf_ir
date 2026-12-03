#!/usr/bin/env python3
"""Smoke-test the PSF dataloaders and render clean/x/PSF examples."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402

from data import SplitConfig, build_splits, make_dataloaders  # noqa: E402


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(torch.mean((a - b) ** 2))
    return float(10.0 * np.log10(1.0 / mse)) if mse > 0 else float("inf")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/processed/image_corpus_256")
    ap.add_argument("--psf", default="data/processed/psf_micro_grid_10k")
    ap.add_argument("--domain", default="natural")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--psf-group", choices=["cell", "objective", "index"],
                    default="cell")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="docs/assets/dataloader_examples.png")
    args = ap.parse_args()

    cfg = SplitConfig(domain=args.domain, test_fraction=args.test_fraction,
                      seed=0, psf_group=args.psf_group)
    train_images, test_images, train_psfs, test_psfs = build_splits(
        args.corpus, args.psf, cfg)
    print(f"images: train {len(train_images)} / test {len(test_images)}")
    print(f"  sources: train {train_images.source_id.nunique()} / "
          f"test {test_images.source_id.nunique()}")
    print(f"psfs:   train {len(train_psfs)} / test {len(test_psfs)}")
    print(f"  objectives: train {train_psfs.objective.nunique()} / "
          f"test {test_psfs.objective.nunique()}")

    assert set(train_images.source_id) & set(test_images.source_id) == set()
    if args.psf_group == "cell":
        cell = lambda d: set(zip(d.objective, d.grid_family,
                                 d.grid_severity, d.depth_bin))
        assert cell(train_psfs) & cell(test_psfs) == set()
    print("no source overlap: ok")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| cuda:", torch.cuda.is_available())

    train_loader, test_loader, _ = make_dataloaders(
        args.corpus, args.psf, cfg, batch_size=args.batch_size,
        num_workers=0, device=device)

    train_batch = next(iter(train_loader))
    test_batch = next(iter(test_loader))
    for name, b in [("train", train_batch), ("test", test_batch)]:
        print(f"{name}: x {tuple(b['x'].shape)} {b['x'].dtype}, "
              f"y {tuple(b['y'].shape)}, device {b['x'].device}")

    t0 = time.time()
    _ = next(iter(train_loader))
    print(f"one train batch: {time.time() - t0:.3f}s")

    n = 4
    panels = [("train", train_batch), ("test", test_batch)]
    fig, axes = plt.subplots(2 * n, 3, figsize=(9, 3.0 * 2 * n),
                             facecolor="white", squeeze=False)
    for s, (split, batch) in enumerate(panels):
        for i in range(min(n, batch["x"].shape[0])):
            row = s * n + i
            clean = batch["clean"][i, 0].detach().cpu()
            x = batch["x"][i, 0].detach().cpu()
            y = batch["y"][i, 0].detach().cpu()
            axes[row, 0].imshow(clean, cmap="gray", vmin=0, vmax=1)
            axes[row, 0].set_title(f"{split} clean {batch['image_id'][i]}", fontsize=8)
            axes[row, 1].imshow(x, cmap="gray", vmin=0, vmax=1)
            axes[row, 1].set_title(f"{split} x = clean * PSF, "
                                   f"PSNR {psnr(clean, x):.1f} dB", fontsize=8)
            axes[row, 2].imshow(y, cmap="inferno", norm=PowerNorm(0.35))
            axes[row, 2].set_title(f"{split} y = PSF #{batch['psf_index'][i]} "
                                   f"({batch['psf_family'][i]})", fontsize=8)
            for ax in axes[row]:
                ax.axis("off")
    fig.tight_layout()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

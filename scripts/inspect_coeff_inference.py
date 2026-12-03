#!/usr/bin/env python3
"""Compare predicted PSF/coeffs with GT on blurred test images."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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


def coeff_vec(text, n=20):
    out = np.zeros(n, np.float32)
    d = json.loads(text) if isinstance(text, str) else {}
    for k, v in d.items():
        i = int(k)
        if 0 <= i < n:
            out[i] = float(v)
    return out


def ncc(a, b):
    a = a.ravel(); b = b.ravel()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--min-z", type=float, default=0.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/coeff_inference.png")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    domains = [d.strip() for d in a["domains"].split(",") if d.strip()]
    cfg = SplitConfig(domain=domains, test_fraction=a["test_fraction"],
                      seed=a["seed"], psf_group=a["psf_group"])
    splits = build_splits(a["corpus"], a["psf"], cfg)
    test_images = splits[1].iloc[:args.limit]
    test_psfs = splits[3]
    if args.min_z:
        test_psfs = test_psfs[test_psfs.z_um >= args.min_z]
    ds = PSFPairDataset(test_images, test_psfs, a["corpus"], a["psf"],
                        train=False, seed=a["seed"])
    loader = DataLoader(ds, batch_size=8, shuffle=False,
                        collate_fn=PSFCollate(args.device))
    model = build_model(a).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    meta_df = pd.read_parquet(Path(a["psf"]) / "metadata.parquet")

    records = []
    panels = []
    with torch.no_grad():
        for batch in loader:
            mu, _ = model.encode(batch["x"], batch["meta"])
            pred = model.decode(mu, batch["meta"])
            coeff_pred = model.coeffs(mu, batch["meta"]).cpu().numpy()
            for i in range(len(pred)):
                idx = int(batch["psf_index"][i])
                row = meta_df.iloc[idx]
                c_gt = coeff_vec(row["coeff_raw_osa"])
                c_t = torch.tensor(c_gt[None], dtype=torch.float32)
                psf_gtcoef = model.psf(c_t, batch["meta"][i:i+1])[0, 0].cpu().numpy()
                y = batch["y"][i, 0].cpu().numpy()
                p = pred[i, 0].cpu().numpy()
                records.append({
                    "image": batch["image_id"][i],
                    "psf_index": idx,
                    "ncc_pred": ncc(p, y),
                    "ncc_gtcoef": ncc(psf_gtcoef, y),
                    "coef_mse": float(np.mean((coeff_pred[i] - c_gt) ** 2)),
                    "coef_pred": coeff_pred[i].tolist(),
                    "coef_gt": c_gt.tolist(),
                    "z_um": float(row["z_um"]),
                    "family": str(row["grid_family"]),
                    "mode": str(row["imaging_mode"]),
                })
                if len(panels) < 4:
                    panels.append((batch["x"][i, 0].cpu().numpy(), y, p, psf_gtcoef))
    rec = pd.DataFrame(records)
    print(rec[["image", "psf_index", "z_um", "family", "mode",
               "ncc_pred", "ncc_gtcoef", "coef_mse"]].head(12).to_string())
    print("means: ncc_pred", rec.ncc_pred.mean(), "ncc_gtcoef",
          rec.ncc_gtcoef.mean(), "coef_mse", rec.coef_mse.mean())
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rec.drop(columns=["coef_pred", "coef_gt"]).to_csv(out.with_suffix(".csv"), index=False)
    fig, axes = plt.subplots(len(panels), 4, figsize=(10, 2.6 * len(panels)),
                             facecolor="white", squeeze=False)
    titles = ["x (blurred)", "y (GT PSF)", "predicted PSF", "render GT coeffs"]
    for i, panel in enumerate(panels):
        for j, (img, title) in enumerate(zip(panel, titles)):
            axes[i, j].imshow(img, cmap="gray" if j == 0 else "inferno",
                              norm=None if j == 0 else PowerNorm(0.35))
            axes[i, j].set_title(title, fontsize=8); axes[i, j].axis("off")
    fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=140, bbox_inches="tight")
    print("saved", out.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Plot OTF-model loss history and validation predictions."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import SplitConfig, build_splits, PSFPairDataset, PSFCollate  # noqa: E402
from models import build_model  # noqa: E402
from training.losses import ncc_loss, weighted_otf_loss  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = ROOT / args.run
    ck = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    a = dict(ck["args"])
    a["arch"] = {"vit": "vit_otf", "cnn": "otf"}.get(a.get("arch", "otf"), a.get("arch", "otf"))
    m = build_model(a); m.load_state_dict(ck["model"]); m.eval()

    hist = json.loads((run / "history.json").read_text())
    e = np.arange(1, len(hist["train"]) + 1)
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5), facecolor="white")
    ax[0,0].plot(e, hist["train"], label="train"); ax[0,0].plot(e, hist["val"], label="val")
    ax[0,0].set_title("total"); ax[0,0].legend(); ax[0,0].grid(alpha=.25)
    ax[0,1].plot(e, hist["train_otf"], label="train"); ax[0,1].plot(e, hist["val_otf"], label="val")
    ax[0,1].set_title("OTF complex"); ax[0,1].legend(); ax[0,1].grid(alpha=.25)
    ax[0,2].plot(e, hist["train_mtf"], label="train"); ax[0,2].plot(e, hist["val_mtf"], label="val")
    ax[0,2].set_title("log MTF"); ax[0,2].legend(); ax[0,2].grid(alpha=.25)
    ax[1,0].plot(e, hist["train_psf"], label="train"); ax[1,0].plot(e, hist["val_psf"], label="val")
    ax[1,0].set_title("weighted OTF"); ax[1,0].legend(); ax[1,0].grid(alpha=.25)
    ax[1,1].plot(e, hist["train_rec"], label="train"); ax[1,1].plot(e, hist["val_rec"], label="val")
    ax[1,1].set_title("forward rec"); ax[1,1].legend(); ax[1,1].grid(alpha=.25)
    ax[1,2].plot(e, hist["lr"]); ax[1,2].set_title("LR"); ax[1,2].grid(alpha=.25)
    fig.suptitle(f"{args.run} — training")
    fig.tight_layout(); fig.savefig(run / "losses.png", dpi=150, bbox_inches="tight")

    cfg = SplitConfig(domain=["medical","natural"], test_fraction=0.2, seed=0, psf_group="cell")
    tr_i, te_i, tr_p, te_p = build_splits(ROOT/"data/processed/image_corpus_256",
                                          ROOT/"data/processed/psf_micro_grid_10k", cfg)
    ds = PSFPairDataset(te_i.iloc[:args.n], te_p, ROOT/"data/processed/image_corpus_256",
                        ROOT/"data/processed/psf_micro_grid_10k", train=False)
    b = next(iter(torch.utils.data.DataLoader(ds, batch_size=args.n, collate_fn=PSFCollate("cpu"))))
    with torch.no_grad():
        pred = m.reconstruct(b["x"])
    nc = float(ncc_loss(pred, b["y"])); otf = float(weighted_otf_loss(pred, b["y"]))
    fig, ax = plt.subplots(len(pred), 5, figsize=(15, 3*len(pred)), facecolor="white")
    for i in range(len(pred)):
        gt = b["y"][i,0]; pr = pred[i,0]
        gt_otf = torch.log1p(torch.fft.fftshift(torch.fft.fft2(gt)).abs())
        pr_otf = torch.log1p(torch.fft.fftshift(torch.fft.fft2(pr)).abs())
        vmax = float(torch.quantile(gt, 0.999))
        ax[i,0].imshow(b["x"][i,0], cmap="gray", vmin=0, vmax=1); ax[i,0].set_title("blurred")
        ax[i,1].imshow(gt, cmap="magma", vmin=0, vmax=vmax); ax[i,1].set_title("GT PSF")
        ax[i,2].imshow(pr, cmap="magma", vmin=0, vmax=vmax); ax[i,2].set_title("pred PSF")
        ax[i,3].imshow(gt_otf, cmap="magma"); ax[i,3].set_title("GT |OTF|")
        ax[i,4].imshow(pr_otf, cmap="magma"); ax[i,4].set_title("pred |OTF|")
        for j in range(5): ax[i,j].axis("off")
    fig.suptitle(f"val: NCC={nc:.4f}, weighted OTF={otf:.5f}")
    fig.tight_layout(); fig.savefig(run / "val_predictions.png", dpi=130, bbox_inches="tight")
    print(json.dumps({"ncc": nc, "otf": otf}))
    print("saved", run/"losses.png", run/"val_predictions.png")

if __name__ == "__main__":
    raise SystemExit(main())

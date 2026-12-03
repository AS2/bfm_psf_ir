#!/usr/bin/env python3
"""Check 4x4-cell masking: token count, energy fraction, coverage and visual."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import PSFPairDataset, PSFCollate, SplitConfig, build_splits  # noqa: E402
from models import FrequencyBERTCells  # noqa: E402

def main():
    m = FrequencyBERTCells(img_size=256, patch=16, cell=4, d_model=384,
                           nhead=8, depth=10, ffn=1024, mask_ratio=0.3)
    m.eval()
    print(f"params: {sum(p.numel() for p in m.parameters())/1e6:.2f} M")
    print(f"tokens: {m.n_tokens}, cells: {m.n_cells}, mask ratio: {m.mask_ratio}")
    print(f"loss: img={m.img_loss_weight}, freq={m.freq_loss_weight}, spec={m.spectral_weight}")

    cfg = SplitConfig(domain=["medical", "natural"], test_fraction=0.2, psf_group="cell")
    tr_i, te_i, tr_p, te_p = build_splits(
        ROOT/"data/processed/image_corpus_256", ROOT/"data/processed/psf_micro_grid_10k", cfg)
    ds = PSFPairDataset(te_i.iloc[:16], te_p, ROOT/"data/processed/image_corpus_256",
                        ROOT/"data/processed/psf_micro_grid_10k", train=False)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=16, collate_fn=PSFCollate("cpu"))))
    x = batch["x"]
    raw = m._features(x)
    # cell energy from logmag channel
    ec = raw[:,0].reshape(len(x), m.gh, m.cell, m.gw, m.cell).sum(dim=(2,4)).reshape(len(x), -1)
    idx = m._sample_cells(len(x), "cpu")
    cm, pix = m._cell_map(idx)
    ef = float(ec.gather(1, idx).sum() / ec.sum())
    # radial group distribution of cells
    yy, xx = torch.meshgrid(torch.arange(m.gh), torch.arange(m.gw), indexing="ij")
    rr = torch.sqrt((yy - (m.gh-1)/2)**2 + (xx - (m.gw-1)/2)**2).flatten()
    rn = rr / rr.max().clamp_min(1e-6)
    bands = torch.cat([rn[idx[i]] for i in range(len(x))])
    lo = float((bands < 1/3).float().mean()); mid = float(((bands>=1/3)&(bands<2/3)).float().mean()); hi = float((bands>=2/3).float().mean())
    print(f"masked cells: {idx.shape[1]}/{m.n_cells} = {idx.shape[1]/m.n_cells:.3f}")
    print(f"masked energy fraction: {ef:.3f}")
    print(f"radial cells low/mid/high: {lo:.2f}/{mid:.2f}/{hi:.2f}")

    # visual
    spec = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2,-1))
    pix_full = torch.cat([pix, pix.flip(-1)], dim=-1)
    pixs = torch.fft.fftshift(pix_full)
    masked = spec * (~pixs[:,None])
    img = torch.fft.irfft2(torch.fft.ifftshift(masked, dim=(-2,-1)),
                           s=(256,256), norm="ortho")
    fig, ax = plt.subplots(1,4,figsize=(14,3.5),facecolor="white")
    ax[0].imshow(x[0,0],cmap="gray",vmin=0,vmax=1); ax[0].set_title("blurred")
    ax[1].imshow(torch.log1p(spec[0,0].abs()),cmap="magma"); ax[1].set_title("FFT")
    ax[2].imshow(torch.log1p(masked[0,0].abs()),cmap="magma")
    ax[2].imshow(pixs[0].float(),cmap="Reds",alpha=0.25); ax[2].set_title("masked (4x4 cells)")
    ax[3].imshow(img[0,0],cmap="gray",vmin=0,vmax=1); ax[3].set_title("IFFT")
    for a in ax: a.axis("off")
    fig.tight_layout(); out=ROOT/"docs/assets/mask_cells_check.png"
    fig.savefig(out,dpi=140,bbox_inches="tight"); print("saved",out)
    return 0

if __name__ == "__main__": raise SystemExit(main())

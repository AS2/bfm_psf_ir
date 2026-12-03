#!/usr/bin/env python3
"""Verify network size, loss weights and frequency-band coverage before training."""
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
from models import FrequencyBERT  # noqa: E402

CFG = dict(img_size=256, patch=16, d_model=384, depth=10, nhead=8, ffn=1024,
           mask_ratio=0.3, mask_mode="frequency_bands", n_bands=8,
           n_selected_rings=6, protect_lowest=False, protect_dc=True,
           energy_aware=True, energy_alpha=2.0,
           spectral_repr="logmag_phase")
IMG_W, FREQ_W, SPEC_W = 100.0, 0.5, 0.5

def main():
    m = FrequencyBERT(**CFG)
    m.img_loss_weight, m.freq_loss_weight, m.spectral_weight = IMG_W, FREQ_W, SPEC_W
    m.eval()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"params: {n_params/1e6:.2f} M")
    print(f"loss weights: img={IMG_W}, freq={FREQ_W}, spectral={SPEC_W}")

    cfg = SplitConfig(domain=["medical", "natural"], test_fraction=0.2,
                      psf_group="cell")
    tr_i, te_i, tr_p, te_p = build_splits(
        ROOT / "data/processed/image_corpus_256",
        ROOT / "data/processed/psf_micro_grid_10k", cfg)
    ds = PSFPairDataset(te_i.iloc[:16], te_p, ROOT / "data/processed/image_corpus_256",
                        ROOT / "data/processed/psf_micro_grid_10k", train=False)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=16,
                                                 collate_fn=PSFCollate("cpu"))))
    x = batch["x"]
    patches = m._features(x)
    target, mean, std = m._normalize(patches)
    energy = m._token_energy(target)
    mask_idx, num_mask = m._sample_mask(len(x), "cpu", energy)
    band = m.band_id
    masked_bands = band[mask_idx[:, 0] - 1]  # not representative; use full
    counts = []
    for i in range(len(x)):
        b = band[mask_idx[i] - 1]
        counts.append(b)
    all_b = torch.cat(counts)
    c1, c2 = m.n_bands // 3, (2 * m.n_bands) // 3
    low = int((all_b < c1).sum())
    mid = int(((all_b >= c1) & (all_b < c2)).sum())
    high = int((all_b >= c2).sum())
    total = int(all_b.numel())
    efrac = float(energy.gather(1, mask_idx - 1).sum() / energy.sum())
    print(f"mask: {num_mask}/{m.n_tokens} = {num_mask/m.n_tokens:.3f}; masked energy fraction={efrac:.3f}")
    print(f"masked patch distribution: low {low/total:.2f}, mid {mid/total:.2f}, high {high/total:.2f}")

    # visual for first sample
    torch.manual_seed(0)
    idx = mask_idx[0] - 1
    gh, gw = m.grid_h, m.grid_w
    rows, cols = idx // gw, idx % gw
    ph = torch.zeros(gh, gw, dtype=torch.bool); ph[rows, cols] = True
    pf = torch.zeros(gh, 2*gw, dtype=torch.bool); pf[:, :gw] = ph; pf[:, gw:] = ph.flip(-1)
    pix = pf.repeat_interleave(m.patch, 0).repeat_interleave(m.patch, 1)
    spec = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
    pix_shift = torch.fft.fftshift(pix)
    masked = spec * (~pix_shift[None, None])
    img = torch.fft.irfft2(torch.fft.ifftshift(masked, dim=(-2, -1)),
                           s=(256, 256), norm="ortho")
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.5), facecolor="white")
    ax[0].imshow(x[0,0], cmap="gray", vmin=0, vmax=1); ax[0].set_title("blurred")
    ax[1].imshow(torch.log1p(spec[0,0].abs()), cmap="magma"); ax[1].set_title("FFT magnitude")
    ax[2].imshow(torch.log1p(masked[0,0].abs()), cmap="magma")
    ax[2].imshow(pix_shift.float(), cmap="Reds", alpha=0.25); ax[2].set_title("masked spectrum")
    ax[3].imshow(img[0,0], cmap="gray", vmin=0, vmax=1); ax[3].set_title("IFFT after mask")
    for a in ax: a.axis("off")
    fig.tight_layout()
    out = ROOT / "docs/assets/mask_check.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)

    ok = (IMG_W > FREQ_W and high > 0 and low > 0 and efrac > 0.15)
    print("REQUIREMENTS", "PASS" if ok else "FAIL",
          f"(img>freq, high>0, low>0, energy_frac>0.15)")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())

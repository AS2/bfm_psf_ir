#!/usr/bin/env python3
"""Fisher / Jacobian identifiability of Zernike modes.

At a reference confocal condition, render PSFs with +/- delta for each Zernike
mode, project the derivative onto the PCA-128 PSF code, and build the Fisher
matrix in (a) code space and (b) image space (blurred medical scenes).

Outputs:
  - eigenvalues of the code-space and image-space Fisher matrices;
  - per-mode sensitivity;
  - per-PC sensitivity (which PCA components react to Zernike modes);
  - a heatmap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from psf.params import MicroscopeParams
from psf.zernike import AberrationSpec
from psf.generator import GibsonLanniPSF
from psf.pipeline import apply_pinhole
from build_psf_targets import psf_to_64

CORPUS = ROOT / "data/processed/image_corpus_256"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=str(ROOT / ".scratch/psf_targets/deabe_pca128.npz"))
    ap.add_argument("--out", default=str(ROOT / "runs/fisher_identifiability"))
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--n-scenes", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tgt = np.load(args.targets, allow_pickle=True)
    comp = tgt["pca_components"].astype(np.float32)
    Z_std = tgt["Z_std"].astype(np.float32)

    # reference confocal condition (water_60x, z=0, pinhole 0.75 AU)
    params = MicroscopeParams(
        na=1.2, wavelength_nm=527.0, pixel_nm=72.62,
        n_s=1.33, n_i=1.33, n_g=1.515, t_g_nm=178758.0,
        n_pix_pupil=256, n_pix_psf=161, apod_factor=True,
        sz_correction=True, gibson_lanni=True, polychromatic=False)
    pin_au = 0.756
    pin_px = pin_au * 0.61 * params.wavelength_nm / params.na / params.pixel_nm
    modes = list(range(3, 15))

    # A non-zero reference aberration is required: at zero aberration the PSF
    # is even in each coefficient, so a +/- delta derivative vanishes.
    rng = np.random.default_rng(0)
    ref = {k: float(rng.uniform(-0.5, 0.5)) for k in modes}
    ref[4] = float(rng.uniform(-1.0, 1.0))
    ref[12] = float(rng.uniform(-1.0, 1.0))

    def render_raw(raw):
        ab = AberrationSpec.from_raw_osa(raw, params.wavelength_nm)
        h = GibsonLanniPSF(params, ab).render(z_um=0.0, normalize=True)
        return apply_pinhole(h, pin_px)

    psfs = {}
    for k in modes:
        for sign in (+1, -1):
            raw = dict(ref); raw[k] = ref[k] + sign * args.delta
            psfs[(k, sign)] = render_raw(raw)

    # code-space Jacobian: dPC/dc_k
    dPC = np.zeros((128, len(modes)), np.float32)
    for j, k in enumerate(modes):
        h64p = psf_to_64(psfs[(k, +1)]).reshape(-1)
        h64m = psf_to_64(psfs[(k, -1)]).reshape(-1)
        d64 = (h64p - h64m) / (2 * args.delta)
        dPC[:, j] = comp @ d64
    dZ = dPC / Z_std[:, None]
    G_pc = dZ.T @ dZ
    ev_pc = np.linalg.eigvalsh(G_pc)[::-1]
    sens_pc = np.sqrt((dZ ** 2).sum(1))
    sens_mode = np.sqrt((G_pc.diagonal()))

    # image-space Jacobian: blur clean medical scenes
    idx = pd.read_parquet(CORPUS / "index.parquet")
    rows = idx[idx.domain == "medical"].sample(n=args.n_scenes, random_state=0)
    G_img = np.zeros((len(modes), len(modes)), np.float64)
    for _, row in rows.iterrows():
        x = np.asarray(Image.open(CORPUS / row.file).convert("L"), np.float32)
        x = (x - x.mean()) / max(x.std(), 1e-6)
        dys = []
        for k in modes:
            yp = fftconvolve(x, psfs[(k, +1)], mode="same")
            ym = fftconvolve(x, psfs[(k, -1)], mode="same")
            dys.append(((yp - ym) / (2 * args.delta)).reshape(-1))
        J = np.stack(dys, 1)                  # (pixels, modes)
        G_img += J.T @ J
    G_img /= args.n_scenes
    ev_img = np.linalg.eigvalsh(G_img)[::-1]
    # normalised image-space mode sensitivity
    sens_img = np.sqrt(G_img.diagonal())

    res = {
        "reference": {"na": params.na, "lambda_nm": params.wavelength_nm,
                      "pixel_nm": params.pixel_nm, "pinhole_au": pin_au,
                      "pinhole_px": float(pin_px)},
        "modes": modes,
        "ev_pc": ev_pc.tolist(), "ev_img": ev_img.tolist(),
        "condition_pc": float(ev_pc[0] / max(ev_pc[-1], 1e-12)),
        "condition_img": float(ev_img[0] / max(ev_img[-1], 1e-12)),
        "effective_rank_pc": float(ev_pc.sum() ** 2 / (ev_pc ** 2).sum()),
        "effective_rank_img": float(ev_img.sum() ** 2 / (ev_img ** 2).sum()),
        "sens_mode_pc": sens_mode.tolist(),
        "sens_mode_img": sens_img.tolist(),
        "sens_pc_top16": sens_pc[:16].tolist(),
    }
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("ev_pc", "ev_img", "sens_mode_pc",
                                   "sens_mode_img", "sens_pc_top16")}, indent=2))
    print("ev_pc", np.round(ev_pc, 4))
    print("sens_mode_pc", np.round(sens_mode, 4))
    print("sens_pc_top16", np.round(sens_pc[:16], 4))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), facecolor="white")
    ax[0, 0].semilogy(np.arange(1, len(ev_pc) + 1), ev_pc, "o-", label="code space")
    ax[0, 0].semilogy(np.arange(1, len(ev_img) + 1), ev_img / ev_img[0] * ev_pc[0],
                      "s--", label="image space (scaled)")
    ax[0, 0].set_xlabel("eigenvalue rank"); ax[0, 0].set_ylabel("eigenvalue")
    ax[0, 0].set_title("Fisher spectrum"); ax[0, 0].legend(frameon=False)
    ax[0, 0].grid(alpha=0.2, which="both")
    im = ax[0, 1].imshow(G_pc / np.sqrt(np.outer(np.diag(G_pc), np.diag(G_pc))),
                         cmap="RdBu_r", vmin=-1, vmax=1)
    ax[0, 1].set_xticks(range(len(modes))); ax[0, 1].set_xticklabels(modes, fontsize=7)
    ax[0, 1].set_yticks(range(len(modes))); ax[0, 1].set_yticklabels(modes, fontsize=7)
    ax[0, 1].set_title("code-space Fisher (normalised)")
    plt.colorbar(im, ax=ax[0, 1], fraction=0.046)
    ax[1, 0].bar(range(len(modes)), sens_mode / sens_mode.max(), color="steelblue")
    ax[1, 0].set_xticks(range(len(modes))); ax[1, 0].set_xticklabels(modes, fontsize=7)
    ax[1, 0].set_title("per-mode sensitivity (code space, normalised)")
    ax[1, 0].grid(alpha=0.2, axis="y")
    tau = np.arange(1, 65)
    ax[1, 1].plot(tau, sens_pc[:64], "o-", ms=2)
    ax[1, 1].set_xlabel("PCA component"); ax[1, 1].set_ylabel("||dPC/dc||")
    ax[1, 1].set_title("per-PC sensitivity to Zernike modes")
    ax[1, 1].grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(out / "fisher.png", dpi=150, bbox_inches="tight")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

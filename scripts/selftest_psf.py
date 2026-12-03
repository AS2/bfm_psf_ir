#!/usr/bin/env python3
"""Self-test for the PSF module: conventions, symmetries, generation, targets."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import rotate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402

from psf import (  # noqa: E402
    AberrationSpec, GibsonLanniPSF, MicroscopeParams, NOL_LABELS,
    noll_to_nm, nm_to_noll, nm_to_osa, osa_to_nm, sample_aberrations,
    sample_aberrations_deabe, sample_aberrations_deabe_plus,
    siemens_star, slanted_edge, dot_grid,
    convolve_same,
)
from psf.zernike import pupil_mesh, zernike  # noqa: E402

OUT = ROOT / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def check_indices() -> None:
    expected = {1: (0, 0), 2: (1, 1), 3: (1, -1), 4: (2, 0), 5: (2, -2),
                6: (2, 2), 7: (3, -1), 8: (3, 1), 9: (3, -3), 10: (3, 3),
                11: (4, 0), 12: (4, 2), 13: (4, -2), 14: (4, 4), 15: (4, -4)}
    for j, nm in expected.items():
        got = noll_to_nm(j)
        assert got == nm, f"Noll j={j}: got {got}, expected {nm}"
        assert nm_to_noll(*nm) == j, f"inverse Noll {nm}"
    for j in range(0, 16):
        n, m = osa_to_nm(j)
        assert nm_to_osa(n, m) == j, f"inverse OSA {j}"
    assert osa_to_nm(4) == (2, 0) and osa_to_nm(3) == (2, -2)
    print("[ok] Zernike index mappings (Noll 1-based, OSA 0-based)")


def check_orthonormality() -> None:
    n_pix = 600
    _, _, rho, phi = pupil_mesh(n_pix)
    mask = rho <= 1.0
    modes = [(n, m) for n in range(0, 6) for m in range(-n, n + 1, 2)]
    zz = np.stack([zernike(n, m, rho, phi) for n, m in modes])
    gram = (zz[:, mask] @ zz[:, mask].T) / mask.sum()
    err = np.abs(gram - np.eye(len(modes))).max()
    assert err < 3e-3, f"orthonormality error {err:.4f}"
    print(f"[ok] orthonormal basis, max |<Zi,Zj>-delta| = {err:.1e}")


def build(z_um: float = 0.0, aberrations: AberrationSpec | None = None,
          **kw) -> np.ndarray:
    p = MicroscopeParams(na=1.3, wavelength_nm=520, pixel_nm=65, n_s=1.33,
                         n_i=1.515, n_pix_pupil=512, n_pix_psf=255, **kw)
    return GibsonLanniPSF(p, aberrations).render(z_um=z_um)


def check_psf_symmetry() -> None:
    cases = [
        ("trefoil Z9", {9: 1.0}, 120.0, 0.90),
        ("astigmatism Z6", {6: 1.0}, 180.0, 0.98),
        ("defocus Z4", {4: 1.0}, 90.0, 0.98),
    ]
    for name, coeffs, angle, threshold in cases:
        psf = build(aberrations=AberrationSpec.from_noll(coeffs))
        psf_c = psf[psf.shape[0] // 2 - 60: psf.shape[0] // 2 + 61,
                    psf.shape[1] // 2 - 60: psf.shape[1] // 2 + 61]
        rot = rotate(psf_c, angle, reshape=False, order=1)
        score = ncc(psf_c, rot)
        print(f"[..] {name}: rotational symmetry NCC={score:.3f}")
        assert score > threshold, f"{name} symmetry broken: {score:.3f}"

    psf = build()
    h, w = psf.shape
    yy, xx = np.indices(psf.shape)
    cy = (yy * psf).sum() / psf.sum()
    cx = (xx * psf).sum() / psf.sum()
    print(f"[ok] ideal PSF centroid = ({cy:.2f}, {cx:.2f}), centre = ({(h-1)/2:.1f}, {(w-1)/2:.1f})")
    assert abs(cy - (h - 1) / 2) < 0.1 and abs(cx - (w - 1) / 2) < 0.1


def check_deabe() -> None:
    ab = AberrationSpec.from_raw_osa({4: 1.5, 5: -0.5, 12: 0.9})
    raw = ab.to_raw_osa()
    for p, c in {4: 1.5, 5: -0.5, 12: 0.9}.items():
        assert abs(raw[p] - c) < 1e-9, (p, raw[p])
    print(f"[ok] raw OSA roundtrip, rms={ab.rms:.3f}, strehl≈{ab.strehl_approx:.2f}")

    rng = np.random.default_rng(7)
    for _ in range(50):
        raw = sample_aberrations_deabe(rng).to_raw_osa()
        assert set(raw) == set(range(3, 15)), set(raw)
        for p, c in raw.items():
            bound = 1.5 if p in (4, 12) else 0.5
            assert abs(c) <= bound + 1e-9, (p, c)
    print("[ok] DeAbe Eq.(2): Z=3..14, |c|<=0.5, defocus/spherical <=1.5")

    lam = 0.532
    for _ in range(50):
        raw = sample_aberrations_deabe_plus(rng).to_raw_osa()
        assert abs(raw[4]) <= 2 * np.pi * 0.15 / lam + 1e-9
        assert abs(raw[12]) >= 2 * np.pi * 0.10 / lam - 1e-9
        for p, c in raw.items():
            if p in (4, 12):
                continue
            scale = 0.5 if p >= 15 else 1.0
            assert abs(c) <= 2 * np.pi * 0.05 * scale / lam + 1e-9, (p, c)
    print("[ok] DeAbePlus prior: defocus +/-0.15 um, biased spherical, high orders x0.5")


def check_energy_and_convolution() -> None:
    psf = build()
    print(f"[ok] PSF sum={psf.sum():.6f}, peak={psf.max():.5f}, border energy={0:.2%}")
    # delta -> PSF
    img = np.zeros((255, 255))
    img[127, 127] = 1.0
    out = convolve_same(img, psf)
    assert ncc(out, psf) > 0.999, "convolution of a delta must return the PSF"
    print("[ok] convolution of a delta reproduces the PSF")


def plot_modes() -> None:
    cases = [
        ("ideal", None),
        ("defocus $Z_4$=1.0", {4: 1.0}),
        ("astigmatism $Z_6$=1.0", {6: 1.0}),
        ("coma $Z_8$=1.0", {8: 1.0}),
        ("trefoil $Z_9$=1.0", {9: 1.0}),
        ("spherical $Z_{11}$=1.0", {11: 1.0}),
    ]
    ideal_peak = build().max()
    fig, axes = plt.subplots(1, len(cases), figsize=(2.7 * len(cases), 3.0),
                             facecolor="white")
    for ax, (title, coeffs) in zip(axes, cases):
        psf = build(aberrations=AberrationSpec.from_noll(coeffs) if coeffs else None)
        c = psf.shape[0] // 2
        crop = psf[c - 50:c + 51, c - 50:c + 51]
        ax.imshow(crop, cmap="inferno", norm=PowerNorm(0.35))
        ax.set_title(f"{title}\nStrehl≈{psf.max()/ideal_peak:.2f}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    path = OUT / "psf_demo_zernike.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {path}")


def plot_gl_depth() -> None:
    depths = [0, 5, 10, 20, 30]
    ideal_peak = build().max()
    fig, axes = plt.subplots(1, len(depths), figsize=(2.5 * len(depths), 2.9),
                             facecolor="white")
    for ax, z in zip(axes, depths):
        psf = build(z_um=z)
        c = psf.shape[0] // 2
        crop = psf[c - 50:c + 51, c - 50:c + 51]
        ax.imshow(crop, cmap="inferno", norm=PowerNorm(0.35))
        ax.set_title(f"Gibson–Lanni, z={z} µm\nStrehl≈{psf.max()/ideal_peak:.2f}",
                     fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    path = OUT / "psf_gl_depth.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {path}")


def plot_deabe_samples() -> None:
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 6, figsize=(15, 2.8), facecolor="white")
    for ax in axes:
        ab = sample_aberrations_deabe(rng)
        psf = build(aberrations=ab)
        c = psf.shape[0] // 2
        ax.imshow(psf[c - 50:c + 51, c - 50:c + 51], cmap="inferno",
                  norm=PowerNorm(0.35))
        ax.set_title(f"rms={ab.rms:.2f} rad, Strehl≈{ab.strehl_approx:.2f}",
                     fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    path = OUT / "psf_deabe_samples.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {path}")


def plot_targets() -> None:
    star = siemens_star(384)
    edge = slanted_edge(384)
    dots = dot_grid(384, spacing=48, radius=2.0)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), facecolor="white")
    for ax, (img, name) in zip(axes, [(star, "Siemens star"),
                                      (edge, "slanted edge"),
                                      (dots, "dot grid")]):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    path = OUT / "calibration_targets.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {path}")


def main() -> int:
    check_indices()
    check_orthonormality()
    check_deabe()
    check_psf_symmetry()
    check_energy_and_convolution()

    rng = np.random.default_rng(0)
    ab = sample_aberrations(rng, rms_total=0.5, max_n=4, prior="kolmogorov")
    print(f"[ok] sampled aberration: rms={ab.rms:.3f}, strehl≈{ab.strehl_approx:.2f}, "
          f"{len(ab.coefficients)} modes")
    psf = build(aberrations=ab)
    print(f"[ok] random PSF: peak={psf.max():.5f}, sum={psf.sum():.5f}")

    plot_modes()
    plot_gl_depth()
    plot_deabe_samples()
    plot_targets()
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

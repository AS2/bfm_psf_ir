"""Image formation: convolution with 2D PSFs, spatially varying and noisy."""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

__all__ = ["convolve_same", "add_gaussian_noise", "add_poisson_noise",
           "corrupt", "convolve_varying"]


def convolve_same(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Linear convolution with reflect boundaries, output shape == input shape.

    The PSF is assumed centred (our generator recentres it).  Reflect padding
    avoids the dark border that zero padding creates at image edges.
    """
    img = np.asarray(img, dtype=np.float64)
    psf = np.asarray(psf, dtype=np.float64)
    if img.ndim != 2 or psf.ndim != 2:
        raise ValueError("convolve_same expects 2D arrays")
    ph, pw = psf.shape
    pad_h, pad_w = ph // 2, pw // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
    out = fftconvolve(padded, psf, mode="same")
    return out[pad_h:pad_h + img.shape[0], pad_w:pad_w + img.shape[1]]


def add_gaussian_noise(img: np.ndarray, sigma: float,
                       rng: np.random.Generator | None = None) -> np.ndarray:
    if sigma <= 0:
        return img
    rng = rng or np.random.default_rng()
    return img + rng.normal(0.0, sigma, size=img.shape)


def add_poisson_noise(img: np.ndarray, peak_photons: float,
                      rng: np.random.Generator | None = None) -> np.ndarray:
    """Poisson noise with the signal scaled to ``peak_photons`` at its maximum."""
    rng = rng or np.random.default_rng()
    peak = float(np.max(img))
    if peak <= 0 or peak_photons <= 0:
        return img
    scale = peak_photons / peak
    noisy = rng.poisson(np.clip(img, 0, None) * scale) / scale
    return noisy.astype(np.float64)


def corrupt(img: np.ndarray, psf: np.ndarray, sigma: float = 0.0,
            poisson_peak: float | None = None,
            rng: np.random.Generator | None = None) -> np.ndarray:
    """Blur + noise; returns float64 in the same value range as ``img``."""
    out = convolve_same(img, psf)
    if poisson_peak is not None:
        out = add_poisson_noise(out, poisson_peak, rng)
    if sigma > 0:
        out = add_gaussian_noise(out, sigma, rng)
    return out


def _hann2d(h: int, w: int) -> np.ndarray:
    wy = np.hanning(h + 2)[1:-1]
    wx = np.hanning(w + 2)[1:-1]
    return np.outer(wy, wx)


def convolve_varying(img: np.ndarray, psf_grid: np.ndarray, tile: int | None = None) -> np.ndarray:
    """Spatially varying convolution.

    ``psf_grid`` has shape ``(rows, cols, ph, pw)`` with PSFs sampled on a
    regular grid over the image (row 0 = top, col 0 = left).  The image is
    split into cells, each convolved with its PSF and blended with a Hann
    window to hide seams.
    """
    img = np.asarray(img, dtype=np.float64)
    psf_grid = np.asarray(psf_grid, dtype=np.float64)
    if psf_grid.ndim != 4:
        raise ValueError("psf_grid must be (rows, cols, ph, pw)")
    R, C = psf_grid.shape[:2]
    H, W = img.shape
    ys = np.linspace(0, H, R + 1).astype(int)
    xs = np.linspace(0, W, C + 1).astype(int)

    acc = np.zeros_like(img)
    wsum = np.zeros_like(img)
    for r in range(R):
        for c in range(C):
            y0, y1 = ys[r], ys[r + 1]
            x0, x1 = xs[c], xs[c + 1]
            patch = img[y0:y1, x0:x1]
            conv = convolve_same(patch, psf_grid[r, c])
            win = _hann2d(y1 - y0, x1 - x0)
            acc[y0:y1, x0:x1] += conv * win
            wsum[y0:y1, x0:x1] += win
    out = acc / np.maximum(wsum, 1e-12)
    return out

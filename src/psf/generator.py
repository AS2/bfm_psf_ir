"""Thin wrapper over ``psf_generator`` that pins down our conventions.

The library is used only as a propagator: we pass our own Zernike phase through
``special_phase_mask`` (see :mod:`psf.zernike`), so the coefficient ordering and
normalisation do not depend on ``zernikepy``.  Gibson-Lanni corrections,
apodisation and polychromatic averaging are handled here.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from .params import MicroscopeParams
from .zernike import AberrationSpec

__all__ = ["GibsonLanniPSF"]

try:  # keep import errors readable
    import torch
    from psf_generator.propagators import ScalarCartesianPropagator
except ImportError as exc:  # pragma: no cover - environment dependent
    raise ImportError(
        "psf_generator is required: pip install psf-generator "
        "(it also needs torch)."
    ) from exc


class _SafeScalarCartesianPropagator(ScalarCartesianPropagator):
    """Scalar propagator with a guard in the Gibson-Lanni optical path.

    ``psf_generator`` computes ``sqrt(n_s^2 - n_i^2 sin^2(theta))`` without
    clamping.  At the pupil positions where ``sin(theta)`` is clamped to
    ``n_s / n_i`` the argument can become a tiny negative number depending on
    the exact refractive index (e.g. n_s=1.38, n_i=1.515), producing an
    all-NaN PSF.  Clamping to zero is the correct limit of that square root.
    """

    def compute_optical_path(self, sin_t: "torch.Tensor") -> "torch.Tensor":
        sin2 = sin_t ** 2

        def root(n2: float):
            return torch.sqrt((n2 - self.n_i ** 2 * sin2).clamp(min=0.0))

        return (self.z_p * root(self.n_s ** 2)
                + self.t_i * root(self.n_i ** 2)
                - self.t_i0 * root(self.n_i0 ** 2)
                + self.t_g * root(self.n_g ** 2)
                - self.t_g0 * root(self.n_g0 ** 2))


class GibsonLanniPSF:
    """Render 2D PSFs of a Gibson-Lanni microscope with Zernike aberrations."""

    def __init__(
        self,
        params: MicroscopeParams | None = None,
        aberrations: AberrationSpec | None = None,
        device: str = "cpu",
    ) -> None:
        self.params = params or MicroscopeParams()
        self.aberrations = aberrations
        self.device = device
        self._ideal_peak: float | None = None

    # ------------------------------------------------------------------
    # wavelength handling
    # ------------------------------------------------------------------
    def wavelength_grid(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        if not p.polychromatic or p.n_wavelengths <= 1:
            return np.array([p.wavelength_nm]), np.array([1.0])
        sigma = p.emission_bandwidth_nm / 2.3548
        lam = np.linspace(p.wavelength_nm - 2 * sigma, p.wavelength_nm + 2 * sigma,
                          p.n_wavelengths)
        w = np.exp(-0.5 * ((lam - p.wavelength_nm) / sigma) ** 2)
        return lam, w / w.sum()

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------
    def _render_mono(self, wavelength_nm: float, z_um: float) -> np.ndarray:
        p = self.params
        mask = None
        if self.aberrations is not None and self.aberrations.coefficients:
            phase = self.aberrations.phase(p.n_pix_pupil, wavelength_nm)
            mask = torch.from_numpy(phase).to(torch.float32).to(self.device)

        prop = _SafeScalarCartesianPropagator(
            n_pix_pupil=p.n_pix_pupil,
            n_pix_psf=p.n_pix_psf,
            device=self.device,
            special_phase_mask=mask,
            wavelength=float(wavelength_nm),
            na=float(p.na),
            pix_size=float(p.pixel_nm),
            defocus_step=0.0,
            n_defocus=1,
            sz_correction=bool(p.sz_correction),
            apod_factor=bool(p.apod_factor),
            gibson_lanni=bool(p.gibson_lanni),
            z_p=float(z_um) * 1000.0,
            n_s=float(p.n_s),
            n_g=float(p.n_g),
            n_g0=float(p.n_g0 if p.n_g0 is not None else p.n_g),
            t_g=float(p.t_g_nm),
            t_g0=float(p.t_g_nm),
            n_i=float(p.n_i),
            n_i0=float(p.n_i0 if p.n_i0 is not None else p.n_i),
            t_i0=float(p.t_i0_nm),
        )
        field = prop.compute_focus_field().detach().cpu().numpy()
        psf = np.abs(np.squeeze(field)) ** 2
        if psf.ndim == 3:                       # defensive: z-stack of one plane
            psf = psf[psf.shape[0] // 2]
        return psf.astype(np.float64)

    def render(self, z_um: float = 0.0, normalize: bool = True,
               center: bool = True) -> np.ndarray:
        """Return a 2D PSF (odd-sized, normalised to unit sum by default)."""
        lam, w = self.wavelength_grid()
        psf = sum(wi * self._render_mono(lami, z_um) for lami, wi in zip(lam, w))
        if normalize:
            total = psf.sum()
            if total <= 0:
                raise FloatingPointError("rendered PSF has zero energy")
            psf = psf / total
        if center:
            psf = recenter_psf(psf)
        return psf.astype(np.float32)

    # ------------------------------------------------------------------
    # diagnostics
    # ------------------------------------------------------------------
    def strehl(self, z_um: float = 0.0) -> float:
        """Peak ratio against the aberration-free PSF at the same settings."""
        if self._ideal_peak is None:
            ideal = GibsonLanniPSF(self.params, None, self.device)
            peak = float(ideal.render(z_um=0.0, normalize=True).max())
            self._ideal_peak = peak
        cur = float(self.render(z_um=z_um, normalize=True).max())
        return cur / self._ideal_peak

    def energy_at_border(self, z_um: float = 0.0, width: int = 2) -> float:
        """Fraction of PSF energy within ``width`` pixels of the frame."""
        psf = self.render(z_um=z_um, normalize=True, center=False)
        b = np.zeros_like(psf, dtype=bool)
        b[:width, :] = b[-width:, :] = True
        b[:, :width] = b[:, -width:] = True
        return float(psf[b].sum())

    def metadata(self, z_um: float = 0.0) -> dict:
        lam, w = self.wavelength_grid()
        return {
            "generator": "psf.GibsonLanniPSF",
            "params": self.params.as_dict(),
            "z_um": float(z_um),
            "aberrations": self.aberrations.to_dict() if self.aberrations else None,
            "wavelengths_nm": [float(x) for x in lam],
            "wavelength_weights": [float(x) for x in w],
            "strehl": self.strehl(z_um),
        }


def recenter_psf(psf: np.ndarray, eps: float = 0.05) -> np.ndarray:
    """Shift the PSF so that its centroid sits at ((H-1)/2, (W-1)/2).

    Uses a cubic spline shift; tiny sub-pixel shifts are left alone to avoid
    needless interpolation blur.
    """
    from scipy.ndimage import shift as nd_shift

    h, w = psf.shape
    yy, xx = np.indices(psf.shape)
    total = psf.sum()
    cy = float((yy * psf).sum() / total)
    cx = float((xx * psf).sum() / total)
    dy = (h - 1) / 2.0 - cy
    dx = (w - 1) / 2.0 - cx
    if abs(dy) < eps and abs(dx) < eps:
        return psf
    shifted = nd_shift(psf, shift=(dy, dx), order=3, mode="constant", cval=0.0)
    # Cubic-spline shift can undershoot below zero (visible as "sparkles" on a
    # log scale).  A PSF is an intensity, so clip and renormalise.
    np.maximum(shifted, 0.0, out=shifted)
    s = shifted.sum()
    return shifted / s if s > 0 else shifted


def crop_center(psf: np.ndarray, size: int) -> np.ndarray:
    """Centre-crop a PSF to ``size`` x ``size`` (odd recommended)."""
    h, w = psf.shape
    if size > min(h, w):
        raise ValueError(f"cannot crop {psf.shape} to {size}")
    y0 = (h - size) // 2
    x0 = (w - size) // 2
    return psf[y0:y0 + size, x0:x0 + size]


def make_psfs(
    params: MicroscopeParams,
    aberrations: Iterable[AberrationSpec | None],
    z_um: float = 0.0,
    device: str = "cpu",
) -> list[np.ndarray]:
    """Convenience: render a list of PSFs for a list of aberration sets."""
    out = []
    for ab in aberrations:
        out.append(GibsonLanniPSF(params, ab, device).render(z_um=z_um))
    return out

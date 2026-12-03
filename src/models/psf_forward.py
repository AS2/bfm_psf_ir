"""Differentiable batched Gibson-Lanni + Zernike PSF renderer."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from psf.zernike import osa_to_nm

__all__ = ["PhysicalPSFRenderer", "zernike_phase_torch"]


def _mode_terms(n_modes: int = 20):
    """Precompute (power, coeff, angular, norm) for OSA modes 0..n_modes-1."""
    terms = []
    for j in range(n_modes):
        n, m = osa_to_nm(j)
        am = abs(m)
        polys = []
        for k in range((n - am) // 2 + 1):
            c = ((-1) ** k * math.comb(n - k, k)
                 * math.comb(n - 2 * k, (n - am) // 2 - k))
            if c:
                polys.append((n - 2 * k, c))
        norm = math.sqrt(n + 1.0) if m == 0 else math.sqrt(2.0 * (n + 1.0))
        terms.append((polys, m, norm))
    return terms


def zernike_phase_torch(coeffs: torch.Tensor, rho: torch.Tensor,
                        phi: torch.Tensor, terms: list,
                        raw: bool = True) -> torch.Tensor:
    """Sum coefficients * Zernike over a batch of unit-disk grids.

    ``raw=True`` matches the DeAbe/``coeff_raw_osa`` convention: the
    polynomial has max value 1, so no orthonormal ``norm_factor`` is applied.
    """
    rho = rho.clamp(max=1.0)
    phase = torch.zeros_like(rho)
    for j, (polys, m, norm) in enumerate(terms):
        if not raw:
            pass
        else:
            norm = 1.0
        radial = torch.zeros_like(rho)
        for power, c in polys:
            radial = radial + c * rho.pow(power)
        if m > 0:
            radial = radial * torch.cos(m * phi)
        elif m < 0:
            radial = radial * torch.sin(abs(m) * phi)
        phase = phase + coeffs[:, j, None, None] * (norm * radial)
    return phase


class PhysicalPSFRenderer(nn.Module):
    """Gibson-Lanni scalar PSF renderer (monochromatic, optional confocal)."""

    def __init__(self, n_modes: int = 20, size: int = 161, t_i0_nm: float = 100_000.0,
                 n_g: float = 1.515):
        super().__init__()
        self.size = size
        self.n_modes = n_modes
        self.t_i0_nm = t_i0_nm
        self.n_g = n_g
        self.terms = _mode_terms(n_modes)
        c = (size - 1) / 2.0
        ys, xs = torch.meshgrid(
            torch.arange(size, dtype=torch.float32),
            torch.arange(size, dtype=torch.float32), indexing="ij")
        self.register_buffer("r_pix", torch.sqrt((xs - c) ** 2 + (ys - c) ** 2))
        self.register_buffer("phi", torch.atan2(ys - c, xs - c))
        self.register_buffer("ref_wl", torch.tensor(520.0))

    def _mono(self, coeffs, meta, lam, n_g=None):
        b = coeffs.shape[0]
        na = meta[:, 0] * 1.5
        pixel = (meta[:, 2] * 150.0).clamp_min(1.0)
        n_s = meta[:, 3] * 1.5
        n_i = meta[:, 4] * 1.6
        z_um = meta[:, 5] * 50.0
        n_g_vec = torch.full((coeffs.shape[0],), self.n_g,
                             device=coeffs.device) if n_g is None else n_g
        r_pix = self.r_pix[None, ...]
        R = (na * self.size * pixel / lam).clamp_min(1.0)
        rho = (r_pix / R[:, None, None]).clamp(min=0.0)
        mask = (rho <= 1.0).float()
        s_max = na / n_i
        sin_t = (s_max[:, None, None] * rho).clamp(
            max=torch.minimum(n_s / n_i, n_g_vec / n_i)[:, None, None])
        z_p = z_um * 1000.0
        n_s2 = n_s[:, None, None] ** 2
        n_i2 = n_i[:, None, None] ** 2
        term_s = torch.sqrt((n_s2 - n_i2 * sin_t ** 2).clamp_min(1e-6))
        term_i = n_i[:, None, None] * torch.sqrt((1.0 - sin_t ** 2).clamp_min(1e-6))
        path = z_p[:, None, None] * term_s \
            - (n_i[:, None, None] * z_p[:, None, None] / n_s[:, None, None]) * term_i
        s_zz = torch.sqrt((1.0 - s_max[:, None, None] ** 2 * rho ** 2).clamp_min(1e-4))
        k = (2.0 * math.pi / lam)[:, None, None]
        correction = torch.exp(1j * k * path) / torch.sqrt(s_zz)
        coeff_scaled = coeffs * (self.ref_wl / lam)[:, None]
        phase = zernike_phase_torch(coeff_scaled, rho, self.phi[None, ...], self.terms)
        pupil = mask * torch.exp(1j * phase) * correction
        field = torch.fft.fft2(pupil)
        return torch.fft.fftshift(field.abs() ** 2, dim=(-2, -1))

    def forward(self, coeffs: torch.Tensor, meta: torch.Tensor,
                n_g: torch.Tensor | None = None) -> torch.Tensor:
        b = coeffs.shape[0]
        lam0 = (meta[:, 1] * 700.0).clamp_min(1.0)
        bandwidth = (meta[:, 10] * 45.0).clamp_min(0.0)
        poly = meta[:, 11] > 0.5
        pixel = (meta[:, 2] * 150.0).clamp_min(1.0)
        na = meta[:, 0] * 1.5
        pinhole_au = meta[:, 6] * 2.0
        confocal = meta[:, 7] > 0.5

        if bool(poly.any()):
            sigma = bandwidth.clamp(min=1.0) / 2.3548
            lam_grid = lam0[:, None] + torch.tensor(
                [-2.0, 0.0, 2.0], device=coeffs.device, dtype=torch.float32
            )[None, :] * sigma[:, None]
            w = torch.exp(-0.5 * ((lam_grid - lam0[:, None]) / sigma[:, None]) ** 2)
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            psf = torch.zeros(b, self.size, self.size, device=coeffs.device)
            for j in range(3):
                psf = psf + w[:, j, None, None] * self._mono(coeffs, meta, lam_grid[:, j], n_g)
        else:
            psf = self._mono(coeffs, meta, lam0, n_g)

        if bool(confocal.any()):
            psf = self._confocal(psf, pinhole_au, lam0, na, pixel)

        psf = psf / psf.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        return psf.unsqueeze(1)

    def _confocal(self, psf, pinhole_au, lam, na, pixel):
        # detection PSF blurred by a disk of radius AU*0.61*lambda/NA (pixels)
        radius = (pinhole_au * 0.61 * lam / na / pixel).clamp(min=0.5)  # B
        radius = radius.clamp(max=self.size / 2)
        kernel = self._disk_kernels(radius)             # B,1,k,k
        h_det = self._conv_disk(psf.unsqueeze(1), kernel).squeeze(1)
        return psf * h_det

    def _disk_kernels(self, radius):
        k = int(self.size)
        ys, xs = torch.meshgrid(torch.arange(k, device=radius.device, dtype=torch.float32),
                                torch.arange(k, device=radius.device, dtype=torch.float32), indexing="ij")
        c = (k - 1) / 2.0
        r = torch.sqrt((xs - c) ** 2 + (ys - c) ** 2)[None, None]
        d = (r <= radius[:, None, None, None]).float()
        return d / d.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)

    def _conv_disk(self, psf, kernel):
        b, _, h, w = psf.shape
        pad = kernel.shape[-1] // 2
        x = F.pad(psf, (pad, pad, pad, pad), mode="constant")
        k = kernel
        out = F.conv2d(x.reshape(1, b, x.shape[-2], x.shape[-1]), k, groups=b)
        return out.reshape(b, 1, h, w)

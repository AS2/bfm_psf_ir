"""Losses for the PSF VAE: reconstruction, OTF, KL and HF-contrastive."""
from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "radial_profile_loss", "log_psf_loss",
    "reconstruction_loss", "otf_loss", "weighted_otf_loss",
    "wiener_reconstruction_loss", "forward_reconstruction_loss",
    "kl_divergence", "hf_descriptor", "supcon_loss", "ncc_loss",
    "centroid_loss", "otf_distance_matrix", "rkd_loss",
    "soft_neighbor_loss",
]


def reconstruction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target) + 0.5 * F.l1_loss(pred, target)


def _radial_weight(h: int, w: int, device) -> torch.Tensor:
    y = torch.linspace(-1, 1, h, device=device)
    x = torch.linspace(-1, 1, w, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    r = torch.sqrt(xx ** 2 + yy ** 2 + 1e-12)
    r = r / r.max().clamp_min(1e-12)
    return (r ** 2).clamp(0, 1)[None, None]


def _normalised_otf(psf: torch.Tensor) -> torch.Tensor:
    h, w = psf.shape[-2:]
    otf = torch.fft.fftshift(torch.fft.fft2(psf, norm="ortho"), dim=(-2, -1))
    dc = otf[..., h // 2, w // 2].unsqueeze(-1).unsqueeze(-1)
    return otf / dc.abs().clamp_min(1e-8)


def otf_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Weighted complex OTF error + log-MTF error, emphasising high frequencies."""
    op = _normalised_otf(pred)
    ot = _normalised_otf(target)
    w = _radial_weight(pred.shape[-2], pred.shape[-1], pred.device)
    complex_err = (w * (op - ot).abs() ** 2).mean()
    mtf_err = F.mse_loss(torch.log1p(op.abs()), torch.log1p(ot.abs()))
    return complex_err + 0.1 * mtf_err


def ncc_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred.flatten(1)
    t = target.flatten(1)
    num = (p * t).sum(dim=1)
    den = torch.sqrt((p * p).sum(dim=1) * (t * t).sum(dim=1)).clamp_min(1e-12)
    return (1.0 - num / den).mean()


def centroid_loss(pred: torch.Tensor) -> torch.Tensor:
    """Penalise PSF mass drifting away from the frame centre."""
    b, _, h, w = pred.shape
    y = torch.linspace(-1, 1, h, device=pred.device)
    x = torch.linspace(-1, 1, w, device=pred.device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    total = pred.sum(dim=(-2, -1)).clamp_min(1e-12)
    cy = (pred[..., :, :] * yy).sum(dim=(-2, -1)) / total
    cx = (pred[..., :, :] * xx).sum(dim=(-2, -1)) / total
    return (cy ** 2 + cx ** 2).mean()


def _pad_psf(psf: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Place a centred PSF at the FFT origin and zero-pad to the image size."""
    b, _, ph, pw = psf.shape
    out = torch.zeros(b, 1, h, w, device=psf.device, dtype=psf.dtype)
    shifted = torch.fft.ifftshift(psf, dim=(-2, -1))
    out[..., :ph, :pw] = shifted
    return out


def forward_reconstruction_loss(pred_psf: torch.Tensor,
                                clean: torch.Tensor,
                                blurred: torch.Tensor) -> torch.Tensor:
    """Forward image-formation loss || y * h_theta - x ||^2.

    ``clean`` is y, ``pred_psf`` is the predicted PSF and ``blurred`` is x.
    """
    from data.psf_dataset import convolve_psf_batch
    rendered = convolve_psf_batch(clean, pred_psf)
    return F.mse_loss(rendered, blurred)


def wiener_reconstruction_loss(pred_psf: torch.Tensor, blurred: torch.Tensor,
                               clean: torch.Tensor,
                               eps: float = 1e-3) -> torch.Tensor:
    """Differentiable Wiener restoration || R_theta(x) - y ||^2.

    ``pred_psf`` is the model's PSF, ``blurred`` is x, ``clean`` is y.
    """
    pred_psf = pred_psf / pred_psf.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    h, w = blurred.shape[-2:]
    psf_pad = _pad_psf(pred_psf, h, w)
    H = torch.fft.fft2(psf_pad)
    X = torch.fft.fft2(blurred)
    Y = X * H.conj() / (H.abs() ** 2 + eps)
    restored = torch.fft.ifft2(Y).real
    return F.mse_loss(restored, clean) + 0.5 * F.l1_loss(restored, clean)


def weighted_otf_loss(pred: torch.Tensor, target: torch.Tensor,
                      eps: float = 0.02) -> torch.Tensor:
    """High-frequency-weighted OTF error; inverse MTF compensates low values."""
    op = _normalised_otf(pred)
    ot = _normalised_otf(target)
    r = _radial_weight(pred.shape[-2], pred.shape[-1], pred.device).clamp(0, 1)
    # emphasise high frequencies and where the GT MTF is small
    w = r ** 2 / (ot.abs() + eps)
    w = w / w.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    w = w.clamp(max=20.0)
    complex_err = (w * (op - ot).abs() ** 2).mean()
    mtf_err = F.mse_loss(torch.log1p(op.abs()), torch.log1p(ot.abs()))
    return complex_err + 0.1 * mtf_err


def otf_distance_matrix(psf: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Pairwise high-frequency OTF distances for a batch of PSFs."""
    b = psf.shape[0]
    otf = _normalised_otf(psf)[:, 0]                  # B,H,W complex
    h, w = otf.shape[-2:]
    weight = _radial_weight(h, w, psf.device)[0, 0]   # H,W
    weight = weight / weight.mean().clamp_min(eps)
    energy = (weight * otf.abs() ** 2).sum(dim=(-2, -1))  # B
    gram = torch.einsum("bhw,chw->bc", otf * weight, otf.conj())
    d2 = energy[:, None] + energy[None, :] - 2.0 * gram.real
    d2 = d2.clamp_min(0.0)
    return torch.sqrt(d2 + eps)


def rkd_loss(z: torch.Tensor, gt_psf: torch.Tensor,
             eps: float = 1e-6) -> torch.Tensor:
    """Distance-wise RKD: latent distances should be proportional to OTF distances."""
    n = z.shape[0]
    if n < 3:
        return z.new_zeros(())
    dz = torch.cdist(z, z, p=2)
    dh = otf_distance_matrix(gt_psf)
    mask = ~torch.eye(n, dtype=torch.bool, device=z.device)
    mz = dz[mask].mean().clamp_min(eps)
    mh = dh[mask].mean().clamp_min(eps)
    return (((dz / mz) - (dh / mh))[mask] ** 2).mean()


def soft_neighbor_loss(z: torch.Tensor, gt_psf: torch.Tensor,
                       eps: float = 1e-8) -> torch.Tensor:
    """t-SNE-like soft-neighbour KL: match PSF-distance and latent-distance neighbours."""
    n = z.shape[0]
    if n < 3:
        return z.new_zeros(())
    dz = torch.cdist(z, z, p=2)
    dh = otf_distance_matrix(gt_psf)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    tau_h = dh[~eye].median().clamp_min(eps) * 0.5
    tau_z = dz[~eye].median().clamp_min(eps) * 0.5
    logits_h = -dh / tau_h
    logits_h = logits_h.masked_fill(eye, float("-inf"))
    p = torch.softmax(logits_h, dim=1)
    p = (p + p.t()) * 0.5
    p = p / p.sum(dim=1, keepdim=True).clamp_min(eps)
    logits_z = -dz / tau_z
    logits_z = logits_z.masked_fill(eye, float("-inf"))
    log_q = torch.log_softmax(logits_z, dim=1)
    return -(p * log_q).sum(dim=1).mean()


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return (-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)).mean()


@torch.no_grad()
def hf_descriptor(psf: torch.Tensor, radius: float = 0.5) -> torch.Tensor:
    """Scalar per PSF: mean MTF transmission in the high-frequency band."""
    otf = _normalised_otf(psf).abs()
    h, w = psf.shape[-2:]
    y = torch.linspace(-1, 1, h, device=psf.device)
    x = torch.linspace(-1, 1, w, device=psf.device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    r = torch.sqrt(xx ** 2 + yy ** 2 + 1e-12)
    mask = r > radius
    return otf[..., mask].mean(dim=-1).flatten()


def supcon_loss(z: torch.Tensor, labels: torch.Tensor,
                temperature: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss on the latent projection."""
    if z.shape[0] < 2:
        return z.new_zeros(())
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / temperature
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    if pos.sum() == 0:
        return z.new_zeros(())
    return -(log_prob * pos).sum() / pos.sum()


def radial_profile_loss(pred: torch.Tensor, target: torch.Tensor,
                        bins: int = 64, eps: float = 1e-8) -> torch.Tensor:
    """Compare log radial profiles; directly targets rings/Airy structure."""
    h, w = pred.shape[-2:]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=pred.device),
                          torch.linspace(-1, 1, w, device=pred.device), indexing="ij")
    r = torch.sqrt(x * x + y * y)
    idx = (r / (r.max() + eps) * bins).long().clamp(0, bins - 1).reshape(-1)
    p = pred.reshape(pred.shape[0], -1)
    t = target.reshape(target.shape[0], -1)
    pp = torch.zeros(p.shape[0], bins, device=pred.device)
    tp = torch.zeros_like(pp)
    pp.scatter_add_(1, idx.expand(p.shape[0], -1), p)
    tp.scatter_add_(1, idx.expand(t.shape[0], -1), t)
    cnt = torch.zeros(bins, device=pred.device).scatter_add_(0, idx, torch.ones_like(idx, dtype=pred.dtype))
    pp = pp / cnt.clamp_min(1)
    tp = tp / cnt.clamp_min(1)
    return F.mse_loss(torch.log1p(pp * 1e4), torch.log1p(tp * 1e4))


def log_psf_loss(pred: torch.Tensor, target: torch.Tensor, scale: float = 1e3) -> torch.Tensor:
    return F.mse_loss(torch.log1p(pred * scale), torch.log1p(target * scale))

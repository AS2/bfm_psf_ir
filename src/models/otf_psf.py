"""Direct PSF model with a complex OTF decoder (no metadata conditioning)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .psf_vae import CNNEncoder, Decoder, _gn

__all__ = ["OTFPSFModel"]


class OTFDecoder(nn.Module):
    """CNN decoder that outputs a centered complex OTF."""

    def __init__(self, latent_dim: int, out_size: int = 161, width: int = 256):
        super().__init__()
        self.out_size = out_size
        self.fc = nn.Linear(latent_dim, 8 * 8 * width)
        self.width = width
        chs = [width, 128, 64, 32, 16]
        self.blocks = nn.ModuleList()
        cin = width
        for cout in chs[1:]:
            self.blocks.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(cin, cout, 3, padding=1), _gn(cout), nn.SiLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), _gn(cout), nn.SiLU(inplace=True)))
            cin = cout
        self.to_otf = nn.Conv2d(cin, 2, 3, padding=1)

    def forward(self, z):
        h = self.fc(z).view(-1, self.width, 8, 8)
        for block in self.blocks:
            h = block(h)
        h = F.interpolate(h, size=(self.out_size, self.out_size),
                          mode="bilinear", align_corners=False)
        o = self.to_otf(h)
        # bounded centered OTF; enforce Hermitian symmetry
        otf = torch.complex(torch.tanh(o[:, 0]), torch.tanh(o[:, 1]))
        otf = 0.5 * (otf + torch.conj(torch.flip(otf, dims=(-2, -1))))
        c = self.out_size // 2
        mask = torch.ones_like(otf.real); mask[..., c, c] = 0.0
        return torch.complex(otf.real, otf.imag * mask)


class OTFPSFModel(nn.Module):
    def __init__(self, latent_dim: int = 64, width: int = 32,
                 out_size: int = 161, decoder_width: int = 256):
        super().__init__()
        self.encoder = CNNEncoder(1, width)
        self.mu = nn.Linear(self.encoder.out_dim, latent_dim)
        self.logvar = nn.Linear(self.encoder.out_dim, latent_dim)
        self.decoder = OTFDecoder(latent_dim, out_size=out_size, width=decoder_width)
        self.out_size = out_size

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        otf = self.decoder(z)
        psf = torch.fft.ifft2(torch.fft.ifftshift(otf, dim=(-2, -1))).real ** 2
        psf = psf[:, None]
        return psf / psf.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12), otf

    @torch.no_grad()
    def reconstruct(self, x):
        mu, _ = self.encode(x)
        psf, _ = self.decode(mu)
        return psf

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        psf, otf = self.decode(z)
        return psf, mu, logvar, z, otf

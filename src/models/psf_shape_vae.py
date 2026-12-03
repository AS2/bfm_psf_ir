"""PSF-only shape VAE: FNO encoder/decoder on the explicit PSF tensor."""
from __future__ import annotations
import torch
import torch.nn as nn
from .psf_vae import FNOEncoder, FNODecoder

__all__ = ["PSFShapeVAE"]


class PSFShapeVAE(nn.Module):
    def __init__(self, latent_dim=64, width=32, modes=32, out_size=161,
                 encoder_modes=32):
        super().__init__()
        self.encoder = FNOEncoder(1, width=width, modes=encoder_modes)
        self.mu = nn.Linear(self.encoder.out_dim, latent_dim)
        self.logvar = nn.Linear(self.encoder.out_dim, latent_dim)
        self.decoder = FNODecoder(latent_dim, 0, out_size=out_size,
                                  width=width, modes=modes, blocks=4,
                                  use_prior=False)

    def encode(self, y):
        h = self.encoder(y)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, y):
        mu, logvar = self.encode(y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar, z

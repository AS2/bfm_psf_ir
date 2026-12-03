"""ViT encoder + cross-attention OTF decoder (no metadata conditioning)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ViTOTFPSFModel"]


class ViTEncoder(nn.Module):
    def __init__(self, img_size=256, patch=16, d_model=256, depth=6, nhead=8,
                 ffn=1024, dropout=0.1):
        super().__init__()
        self.patch = patch
        self.grid_h = img_size // patch
        self.grid_w = (img_size // 2) // patch
        self.proj = nn.Conv2d(1, d_model, patch, stride=patch)
        n = self.grid_h * self.grid_w
        self.pos = nn.Parameter(torch.zeros(1, n, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, ffn, dropout,
                                           activation="gelu", batch_first=True,
                                           norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(d_model)
        self.out_dim = d_model
        self.n_tokens = n

    def forward(self, x):
        h = self.proj(x[:, :, :, :self.grid_w * self.patch])
        h = h.flatten(2).transpose(1, 2)
        h = self.blocks(h + self.pos)
        return self.norm(h)


class CrossOTFDecoder(nn.Module):
    def __init__(self, d_model=256, nhead=8, out_size=161, q=16):
        super().__init__()
        self.q = q
        self.query = nn.Parameter(torch.randn(1, q * q, d_model) * 0.02)
        self.qpos = nn.Parameter(torch.zeros(1, q * q, d_model))
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(),
                                 nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.up = nn.Sequential(
            nn.Conv2d(d_model, 128, 3, padding=1), nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 2, 3, padding=1))
        self.out_size = out_size

    def forward(self, tokens, z):
        b = tokens.shape[0]
        tokens = torch.cat([z[:, None, :], tokens], dim=1)
        q = self.query.expand(b, -1, -1) + self.qpos
        a, _ = self.attn(q, tokens, tokens, need_weights=False)
        h = self.norm1(q + a)
        h = self.norm2(h + self.ffn(h))
        h = h.transpose(1, 2).reshape(b, -1, self.q, self.q)
        h = self.up(h)
        h = F.interpolate(h, size=(self.out_size, self.out_size),
                          mode="bilinear", align_corners=False)
        o = h
        otf = torch.complex(torch.tanh(o[:, 0]), torch.tanh(o[:, 1]))
        otf = 0.5 * (otf + torch.conj(torch.flip(otf, dims=(-2, -1))))
        c = self.out_size // 2
        mask = torch.ones_like(otf.real); mask[..., c, c] = 0.0
        return torch.complex(otf.real, otf.imag * mask)


class ViTOTFPSFModel(nn.Module):
    def __init__(self, latent_dim=64, d_model=256, depth=6, nhead=8, ffn=1024,
                 out_size=161, q=16):
        super().__init__()
        self.encoder = ViTEncoder(d_model=d_model, depth=depth, nhead=nhead, ffn=ffn)
        self.mu = nn.Linear(d_model, latent_dim)
        self.logvar = nn.Linear(d_model, latent_dim)
        self.decoder = CrossOTFDecoder(d_model, nhead, out_size, q)
        self.zproj = nn.Linear(latent_dim, d_model)
        self.out_size = out_size

    def encode(self, x):
        h = self.encoder(x).mean(dim=1)
        return self.mu(h), self.logvar(h)

    def decode_from(self, tokens, z):
        otf = self.decoder(tokens, self.zproj(z))
        psf = torch.fft.ifft2(torch.fft.ifftshift(otf, dim=(-2, -1))).real ** 2
        psf = psf[:, None]
        return psf / psf.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12), otf

    @torch.no_grad()
    def reconstruct(self, x):
        tokens = self.encoder(x)
        mu = self.mu(tokens.mean(1))
        psf, otf = self.decode_from(tokens, mu)
        return psf

    def forward(self, x):
        tokens = self.encoder(x)
        mu, logvar = self.mu(tokens.mean(1)), self.logvar(tokens.mean(1))
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        psf, otf = self.decode_from(tokens, z)
        return psf, mu, logvar, z, otf

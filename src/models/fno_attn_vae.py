"""FNO-Attention VAE: spectral encoder and OTF-space spectral decoder."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .psf_vae import _gn


class SpectralAttnConv2d(nn.Module):
    """Spectral convolution with learnable frequency-patch attention gates."""

    def __init__(self, cin: int, cout: int, modes1: int, modes2: int):
        super().__init__()
        self.cin, self.cout = cin, cout
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (cin * cout)
        self.weight = nn.Parameter(
            scale * torch.randn(cin, cout, modes1, modes2, 2))
        self.attn = nn.MultiheadAttention(cin, num_heads=4, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(cin, cin), nn.GELU(), nn.Linear(cin, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_ft = torch.fft.rfft2(x)
        m1 = min(self.modes1, h)
        m2 = min(self.modes2, w // 2 + 1)
        low = x_ft[:, :, :m1, :m2]

        # 4x4 frequency patches -> self-attention -> per-patch gates
        pool = F.adaptive_avg_pool2d(low.abs(), (4, 4))
        tokens = pool.flatten(2).transpose(1, 2)          # B,16,C
        attn, _ = self.attn(tokens, tokens, tokens)
        gate = torch.sigmoid(self.gate(attn)).view(b, 1, 4, 4)
        gate = F.interpolate(gate, size=(m1, m2), mode="bilinear",
                             align_corners=False)
        low = low * gate

        out_ft = torch.zeros(b, self.cout, h, w // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        weights = torch.view_as_complex(self.weight[:, :, :m1, :m2])
        out_ft[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", low, weights)
        return torch.fft.irfft2(out_ft, s=(h, w))


class FNOAttnBlock(nn.Module):
    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = SpectralAttnConv2d(width, width, modes1, modes2)
        self.pointwise = nn.Conv2d(width, width, 1)
        self.norm = _gn(width)
        self.act = nn.GELU()

    def forward(self, x):
        return x + self.act(self.norm(self.spectral(x) + self.pointwise(x)))


class FNOAttnEncoder(nn.Module):
    def __init__(self, in_ch: int = 1, width: int = 32, modes: int = 32,
                 blocks: int = 4):
        super().__init__()
        self.lift = nn.Conv2d(in_ch, width, 1)
        self.blocks = nn.Sequential(
            *[FNOAttnBlock(width, modes, modes) for _ in range(blocks)])
        self.pool = 8
        self.out_dim = width * self.pool * self.pool

    def forward(self, x):
        x = self.blocks(self.lift(x))
        return F.adaptive_avg_pool2d(x, (self.pool, self.pool)).flatten(1)


class OTFAttnDecoder(nn.Module):
    """Latent -> half-spectrum OTF (161x81) -> real PSF via irfft2."""

    def __init__(self, latent_dim: int, meta_dim: int, width: int = 32,
                 out_size: int = 161, modes_h: int = 16, modes_w: int = 8,
                 blocks: int = 4):
        super().__init__()
        self.out_size = out_size
        self.width = width
        self.fc = nn.Linear(latent_dim + meta_dim, 16 * 16 * width)
        self.lift = nn.Conv2d(width, width, 1)
        self.blocks = nn.Sequential(
            *[FNOAttnBlock(width, modes_h, modes_w) for _ in range(blocks)])
        self.to_otf = nn.Conv2d(width, 2, 3, padding=1)
        nn.init.normal_(self.to_otf.weight, std=1e-3)
        nn.init.zeros_(self.to_otf.bias)
        # A broad Gaussian core as the OTF anchor; the network learns the residual.
        y = torch.linspace(-1, 1, out_size)
        yy, xx = torch.meshgrid(y, y, indexing="ij")
        base = torch.exp(-0.5 * ((xx ** 2 + yy ** 2) / 0.03 ** 2))
        base = base / base.sum()
        self.register_buffer("base_otf", torch.fft.rfft2(base)[None, None])

    def forward(self, z):
        h = self.fc(z).view(-1, self.width, 16, 16)
        h = F.interpolate(h, size=(self.out_size, self.out_size // 2 + 1),
                          mode="bilinear", align_corners=False)
        h = self.blocks(self.lift(h))
        raw = self.to_otf(h)
        otf = self.base_otf[:, 0] + 0.1 * torch.complex(raw[:, 0], raw[:, 1])
        # DC must be 1 for a normalised PSF.
        otf = otf.clone()
        otf[:, 0, 0] = 1.0 + 0.0j
        psf = torch.fft.irfft2(otf, s=(self.out_size, self.out_size)).unsqueeze(1)
        psf = F.relu(psf)
        return psf / psf.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


class FNOAttnVAE(nn.Module):
    def __init__(self, latent_dim: int = 64, meta_dim: int = 12,
                 width: int = 32, encoder_modes: int = 32,
                 out_size: int = 161, decoder_width: int = 32,
                 decoder_modes_h: int = 16, decoder_modes_w: int = 8):
        super().__init__()
        self.encoder = FNOAttnEncoder(1, width=width, modes=encoder_modes)
        self.meta = nn.Sequential(
            nn.Linear(meta_dim, 64), nn.SiLU(inplace=True),
            nn.Linear(64, 64), nn.SiLU(inplace=True))
        self.mu = nn.Linear(self.encoder.out_dim + 64, latent_dim)
        self.logvar = nn.Linear(self.encoder.out_dim + 64, latent_dim)
        self.decoder_net = OTFAttnDecoder(
            latent_dim, 64, width=decoder_width, out_size=out_size,
            modes_h=decoder_modes_h, modes_w=decoder_modes_w)

    def encode(self, x, meta):
        h = torch.cat([self.encoder(x), self.meta(meta)], dim=1)
        return self.mu(h), self.logvar(h)

    def decode(self, z, meta):
        return self.decoder_net(torch.cat([z, self.meta(meta)], dim=1))

    def forward(self, x, meta):
        mu, logvar = self.encode(x, meta)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, meta), mu, logvar, z

"""Conditional VAE over the PSF tensor (no explicit Zernike parameterisation)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["CNNEncoder", "FNOEncoder", "FNODecoder", "PSFVAE"]


def _gn(ch: int) -> nn.GroupNorm:
    groups = 8 if ch % 8 == 0 else 1
    return nn.GroupNorm(groups, ch)


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1),
            _gn(cout),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            _gn(cout),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CNNEncoder(nn.Module):
    def __init__(self, in_ch: int = 1, width: int = 32):
        super().__init__()
        widths = [width, width * 2, width * 4, width * 8]
        blocks = []
        cin = in_ch
        for w in widths:
            blocks.append(ConvBlock(cin, w))
            cin = w
        self.blocks = nn.Sequential(*blocks)
        self.out_dim = widths[-1]

    def forward(self, x):
        x = self.blocks(x)
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


class SpectralConv2d(nn.Module):
    """2D spectral convolution (FNO) using the positive-frequency half."""

    def __init__(self, cin: int, cout: int, modes1: int, modes2: int):
        super().__init__()
        self.cin, self.cout = cin, cout
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (cin * cout)
        self.weight = nn.Parameter(
            scale * torch.randn(cin, cout, modes1, modes2, 2))

    def forward(self, x):
        b, _, h, width = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(b, self.cout, h, width // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        weights = torch.view_as_complex(self.weight)
        m1 = min(self.modes1, h)
        m2 = min(self.modes2, width // 2 + 1)
        out_ft[:, :, :m1, :m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], weights[:, :, :m1, :m2])
        return torch.fft.irfft2(out_ft, s=(h, width))


class FNOBlock(nn.Module):
    def __init__(self, width: int, modes: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes, modes)
        self.pointwise = nn.Conv2d(width, width, 1)
        self.norm = _gn(width)
        self.act = nn.GELU()

    def forward(self, x):
        return x + self.act(self.norm(self.spectral(x) + self.pointwise(x)))


class FNOEncoder(nn.Module):
    """Spectral encoder; useful when the PSF/OTF is the object of interest."""

    def __init__(self, in_ch: int = 1, width: int = 32, modes: int = 12,
                 blocks: int = 4):
        super().__init__()
        self.lift = nn.Conv2d(in_ch, width, 1)
        self.blocks = nn.Sequential(*[FNOBlock(width, modes) for _ in range(blocks)])
        self.out_dim = width

    def forward(self, x):
        x = self.blocks(self.lift(x))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int, meta_dim: int, out_size: int = 161,
                 width: int = 256, use_prior: bool = True):
        super().__init__()
        self.out_size = out_size
        self.fc = nn.Linear(latent_dim + meta_dim, 8 * 8 * width)
        self.width = width
        chs = [width, 128, 64, 32, 16]
        self.blocks = nn.ModuleList()
        cin = width
        for cout in chs[1:]:
            self.blocks.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(cin, cout, 3, padding=1),
                _gn(cout),
                nn.SiLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1),
                _gn(cout),
                nn.SiLU(inplace=True),
            ))
            cin = cout
        self.to_psf = nn.Conv2d(cin, 1, 3, padding=1)
        y = torch.linspace(-1, 1, out_size)
        yy, xx = torch.meshgrid(y, y, indexing="ij")
        r = torch.sqrt(xx ** 2 + yy ** 2)
        prior = torch.exp(-0.5 * (r / 0.40) ** 2)
        self.use_prior = use_prior
        self.use_prior = use_prior
        self.register_buffer("radial_prior", prior[None, None])

    def forward(self, z):
        h = self.fc(z).view(-1, self.width, 8, 8)
        for block in self.blocks:
            h = block(h)
        h = F.interpolate(h, size=(self.out_size, self.out_size),
                          mode="bilinear", align_corners=False)
        psf = F.softplus(self.to_psf(h))
        if self.use_prior:
            psf = psf * self.radial_prior
        return psf / psf.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


class FNODecoder(nn.Module):
    """Spectral decoder: low-res latent -> 161x161 -> FNO blocks -> PSF."""

    def __init__(self, latent_dim: int, meta_dim: int, out_size: int = 161,
                 width: int = 64, modes: int = 32, blocks: int = 4,
                 use_prior: bool = True):
        super().__init__()
        self.out_size = out_size
        self.width = width
        self.fc = nn.Linear(latent_dim + meta_dim, 16 * 16 * width)
        self.lift = nn.Conv2d(width, width, 1)
        self.blocks = nn.ModuleList([FNOBlock(width, modes) for _ in range(blocks)])
        self.to_psf = nn.Conv2d(width, 1, 3, padding=1)
        y = torch.linspace(-1, 1, out_size)
        yy, xx = torch.meshgrid(y, y, indexing="ij")
        r = torch.sqrt(xx ** 2 + yy ** 2)
        prior = torch.exp(-0.5 * (r / 0.40) ** 2)
        self.use_prior = use_prior
        self.use_prior = use_prior
        self.register_buffer("radial_prior", prior[None, None])

    def forward(self, z):
        h = self.fc(z).view(-1, self.width, 16, 16)
        h = F.interpolate(h, size=(self.out_size, self.out_size),
                          mode="bilinear", align_corners=False)
        h = self.lift(h)
        for block in self.blocks:
            h = block(h)
        psf = F.softplus(self.to_psf(h))
        if self.use_prior:
            psf = psf * self.radial_prior
        return psf / psf.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)



class PSFVAE(nn.Module):
    def __init__(self, encoder: str = "cnn", latent_dim: int = 64,
                 meta_dim: int = 12, width: int = 32, out_size: int = 161,
                 fno_modes: int = 12, decoder: str = "cnn",
                 decoder_width: int = 64, decoder_modes: int = 32,
                 decoder_prior: bool = True, deterministic: bool = False):
        super().__init__()
        if encoder == "cnn":
            self.encoder = CNNEncoder(1, width)
        elif encoder == "fno":
            self.encoder = FNOEncoder(1, width=width, modes=fno_modes)
        else:
            raise ValueError(f"unknown encoder {encoder!r}")
        feat_dim = self.encoder.out_dim
        if meta_dim > 0:
            self.meta = nn.Sequential(
                nn.Linear(meta_dim, 64), nn.SiLU(inplace=True),
                nn.Linear(64, 64), nn.SiLU(inplace=True))
            feat_dim += 64
        else:
            self.meta = None
        self.mu = nn.Linear(feat_dim, latent_dim)
        self.logvar = nn.Linear(feat_dim, latent_dim)
        if decoder == "cnn":
            self.decoder = Decoder(latent_dim, 64 if meta_dim > 0 else 0,
                                   out_size=out_size, use_prior=decoder_prior)
        elif decoder == "fno":
            self.decoder = FNODecoder(latent_dim, 64 if meta_dim > 0 else 0,
                                     out_size=out_size,
                                     width=decoder_width,
                                     modes=decoder_modes,
                                     use_prior=decoder_prior)
        else:
            raise ValueError(f"unknown decoder {decoder!r}")
        self.deterministic = deterministic
        self.project = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.SiLU(inplace=True),
            nn.Linear(128, 128),
        )

    def encode(self, x, meta=None):
        h = self.encoder(x)
        if self.meta is not None:
            h = torch.cat([h, self.meta(meta)], dim=1)
        return self.mu(h), self.logvar(h)

    def decode(self, z, meta=None):
        if self.meta is not None:
            z = torch.cat([z, self.meta(meta)], dim=1)
        return self.decoder(z)

    def forward(self, x, meta):
        mu, logvar = self.encode(x, meta)
        z = mu if self.deterministic else mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, meta), mu, logvar, z

    def sample(self, n: int, meta: torch.Tensor, device=None):
        device = device or meta.device
        z = torch.randn(n, self.mu.out_features, device=device)
        return self.decode(z, meta.repeat(n, 1) if meta.shape[0] == 1 else meta)

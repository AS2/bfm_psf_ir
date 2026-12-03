"""Frequency-patch transformer encoder for PSF parameter prediction."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["FrequencyTransformerEncoder"]


class FrequencyTransformerEncoder(nn.Module):
    """FFT -> non-overlapping frequency patches -> tokens -> transformer.

    The full 2-D spectrum is used (not just low modes).  Real and imaginary
    parts are kept, so phase is not discarded.
    """

    def __init__(self, img_size: int = 256, patch: int = 8,
                 d_model: int = 128, nhead: int = 4, layers: int = 4,
                 ffn: int = 256, dropout: float = 0.1, in_ch: int = 1):
        super().__init__()
        if img_size % patch:
            raise ValueError("img_size must be divisible by patch")
        self.img_size = img_size
        self.patch = patch
        self.grid = img_size // patch
        self.n_tokens = self.grid * self.grid
        token_dim = 2 * in_ch * patch * patch
        self.proj = nn.Linear(token_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens + 1, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ffn,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        spec = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"),
                                  dim=(-2, -1))
        feat = torch.cat([spec.real, spec.imag], dim=1)      # B,2C,H,W
        p = self.patch
        patches = feat.unfold(2, p, p).unfold(3, p, p)
        patches = patches.permute(0, 2, 3, 1, 4, 5)
        patches = patches.reshape(b, self.n_tokens, -1)
        tokens = self.proj(patches)
        cls = self.cls.expand(b, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos
        tokens = self.blocks(tokens)
        return self.norm(tokens[:, 0])

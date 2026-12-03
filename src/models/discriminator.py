"""PatchGAN discriminator for explicit spatial PSF sharpness."""
from __future__ import annotations
import torch
import torch.nn as nn

__all__ = ["PatchDiscriminator"]


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch=1, width=64):
        super().__init__()
        def block(cin, cout, stride=2, norm=True):
            layers = [nn.Conv2d(cin, cout, 4, stride, 1)]
            if norm: layers.append(nn.GroupNorm(8 if cout % 8 == 0 else 1, cout))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        self.net = nn.Sequential(
            *block(in_ch, width, 2, False),
            *block(width, width * 2, 2),
            *block(width * 2, width * 4, 2),
            *block(width * 4, width * 4, 1),
            nn.Conv2d(width * 4, 1, 4, 1, 1))

    def forward(self, x):
        return self.net(x)

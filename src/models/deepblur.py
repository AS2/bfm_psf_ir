"""DeepBlur-style PSF regressor: ResNet encoder + ASPP + softmax PSF head."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DeepBlurPSF"]


def gn(c):
    return nn.GroupNorm(8 if c % 8 == 0 else 1, c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = gn(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = gn(cout)
        self.skip = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), gn(cout))
                     if cin != cout or stride != 1 else nn.Identity())
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        h = self.act(self.n1(self.conv1(x)))
        h = self.n2(self.conv2(h))
        return self.act(h + self.skip(x))


class ASPP(nn.Module):
    def __init__(self, cin, cout=1024, width=256):
        super().__init__()
        self.branches = nn.ModuleList()
        for rate in (2, 4, 8):
            self.branches.append(nn.Sequential(
                nn.Conv2d(cin, width, 3, padding=rate, dilation=rate, bias=False),
                gn(width), nn.SiLU(inplace=True)))
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, width, 1, bias=False),
            gn(width), nn.SiLU(inplace=True))
        self.project = nn.Sequential(
            nn.Conv2d(width * 4, cout, 1, bias=False), gn(cout), nn.SiLU(inplace=True))

    def forward(self, x):
        hs = [b(x) for b in self.branches]
        g = self.global_branch(x)
        g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat(hs + [g], dim=1))


class DeepBlurPSF(nn.Module):
    def __init__(self, out_size=161, width=(32, 128, 256, 512, 768, 1024),
                 decoder_width=512):
        super().__init__()
        self.out_size = out_size
        self.stem = nn.Sequential(nn.Conv2d(1, width[0], 3, padding=1, bias=False),
                                  gn(width[0]), nn.SiLU(inplace=True))
        blocks = []
        cin = width[0]
        for c in width[1:]:
            blocks.append(ResBlock(cin, c, stride=2)); cin = c
        self.encoder = nn.Sequential(*blocks)
        self.aspp = ASPP(cin, cout=1024, width=256)
        self.dec = nn.Sequential(
            nn.Conv2d(1024, decoder_width, 3, padding=1, bias=False), gn(decoder_width),
            nn.SiLU(inplace=True))
        chans = [decoder_width, 256, 128, 64, 32]
        for cin, cout in zip(chans[:-1], chans[1:]):
            self.dec.add_module(f"up{cout}", nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), gn(cout),
                nn.SiLU(inplace=True)))
        self.head = nn.Conv2d(chans[-1], 1, 3, padding=1)

    def forward(self, x):
        h = self.encoder(self.stem(x))
        h = self.aspp(h)
        h = self.dec(h)
        h = self.head(h)
        h = F.interpolate(h, size=(self.out_size, self.out_size),
                          mode="bilinear", align_corners=False)
        psf = torch.softmax(h.flatten(2), dim=-1).reshape(-1, 1, self.out_size, self.out_size)
        return psf

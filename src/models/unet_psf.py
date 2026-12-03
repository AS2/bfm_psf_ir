"""U-Net image-to-PSF regressor with full-resolution skip connections."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["UNetPSF"]

def gn(c): return nn.GroupNorm(8 if c % 8 == 0 else 1, c)

class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), gn(cout),
                                 nn.SiLU(inplace=True), nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                                 gn(cout), nn.SiLU(inplace=True))
    def forward(self, x): return self.net(x)

class UNetPSF(nn.Module):
    def __init__(self, out_size=161, width=32):
        super().__init__()
        chs = [width, width*2, width*4, width*8, width*16]
        self.enc = nn.ModuleList(); cin = 1
        for c in chs:
            self.enc.append(Block(cin, c)); cin = c
        self.down = nn.ModuleList([nn.Conv2d(chs[i], chs[i], 4, 2, 1) for i in range(len(chs)-1)])
        self.up = nn.ModuleList(); self.dec = nn.ModuleList()
        for i in range(len(chs)-2, -1, -1):
            self.up.append(nn.ConvTranspose2d(chs[i+1], chs[i], 2, 2))
            self.dec.append(Block(chs[i]*2, chs[i]))
        self.head = nn.Conv2d(chs[0], 1, 1)
        self.out_size = out_size

    def forward(self, x):
        skips=[]
        h=x
        for i,b in enumerate(self.enc):
            h=b(h)
            if i < len(self.enc)-1:
                skips.append(h); h=self.down[i](h)
        for i,(u,d) in enumerate(zip(self.up,self.dec)):
            h=u(h); h=torch.cat([h, skips[-1-i]],1); h=d(h)
        h=self.head(h)
        h=F.interpolate(h,size=(self.out_size,self.out_size),mode="bilinear",align_corners=False)
        return torch.softmax(h.flatten(2),dim=-1).reshape(-1,1,self.out_size,self.out_size)

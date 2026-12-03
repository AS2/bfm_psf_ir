"""Frequency BERT with 16x16 tokens and 4x4 masked cells."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["FrequencyBERTCells"]


class FrequencyBERTCells(nn.Module):
    def __init__(self, img_size: int = 256, patch: int = 16, cell: int = 4,
                 d_model: int = 384, nhead: int = 8, depth: int = 10,
                 ffn: int = 1024, mask_ratio: float = 0.3,
                 spectral_repr: str = "logmag_phase"):
        super().__init__()
        if spectral_repr not in ("realimag", "logmag_phase"):
            raise ValueError(spectral_repr)
        self.img_size, self.patch, self.cell = img_size, patch, cell
        self.mask_ratio = mask_ratio
        self.spectral_repr = spectral_repr
        self.grid_h, self.grid_w = img_size // patch, (img_size // 2) // patch
        self.n_tokens = self.grid_h * self.grid_w
        self.gh, self.gw = (img_size // 2) // cell, 0
        self.gh = (img_size // cell)
        self.gw = ((img_size // 2) // cell)
        self.n_cells = self.gh * self.gw
        self.feat_channels = 2 if spectral_repr == "realimag" else 3
        token_in = (self.feat_channels + 1) * patch * patch
        token_out = self.feat_channels * patch * patch
        self.proj = nn.Linear(token_in, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens + 1, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02); nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                           dim_feedforward=ffn, dropout=0.1,
                                           activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)
        self.decoder = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                     nn.LayerNorm(d_model), nn.Linear(d_model, token_out))
        self.out_dim = d_model
        self.img_loss_weight = 100.0
        self.freq_loss_weight = 0.5
        self.spectral_weight = 0.5

    def patchify(self, feat):
        b, c, h, w = feat.shape
        p = self.patch
        x = feat.unfold(2, p, p).unfold(3, p, p)
        return x.permute(0, 2, 3, 1, 4, 5).reshape(b, self.n_tokens, -1)

    def unpatchify(self, tokens, c):
        b = tokens.shape[0]; p = self.patch
        x = tokens.reshape(b, self.grid_h, self.grid_w, c, p, p)
        return x.permute(0, 3, 1, 4, 2, 5).reshape(b, c, self.img_size, self.img_size // 2)

    def _features(self, x):
        spec = torch.fft.rfft2(x, norm="ortho")[..., :self.img_size // 2]
        if self.spectral_repr == "realimag":
            return torch.cat([spec.real, spec.imag], dim=1)
        mag = spec.abs()
        phase = torch.angle(spec)
        return torch.cat([torch.log1p(mag) / 5.0, torch.cos(phase), torch.sin(phase)], dim=1)

    def _inverse(self, feat):
        if self.spectral_repr == "realimag":
            return torch.complex(feat[:, 0], feat[:, 1])
        mag = torch.expm1((feat[:, 0].clamp(0, 1.2) * 5.0))
        phase = torch.atan2(feat[:, 2], feat[:, 1])
        return torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))

    def _sample_cells(self, b, device, energy=None):
        n_mask = max(1, int(self.mask_ratio * self.n_cells))
        ids = torch.rand(b, self.n_cells, device=device).argsort(dim=1)
        return ids[:, :n_mask]

    def _cell_map(self, idx):
        b = idx.shape[0]
        cm = torch.zeros(b, self.gh, self.gw, dtype=torch.bool, device=idx.device)
        bi = torch.arange(b, device=idx.device)[:, None]
        cm[bi, idx // self.gw, idx % self.gw] = True
        pix = cm.repeat_interleave(self.cell, 1).repeat_interleave(self.cell, 2)
        return cm, pix

    def _forward_core(self, x, sample_mask=True):
        b = x.shape[0]
        raw = self._features(x)
        if sample_mask:
            idx = self._sample_cells(b, x.device)
            cm, pix = self._cell_map(idx)
        else:
            idx = None; cm = pix = None
        masked = raw * (~pix[:, None]) if pix is not None else raw
        inp = torch.cat([masked, pix[:, None].float()], dim=1) if pix is not None \
            else torch.cat([raw, torch.zeros_like(raw[:, :1])], dim=1)
        tok = self.proj(self.patchify(inp))
        cls = self.cls.expand(b, -1, -1)
        h = self.encoder(torch.cat([cls, tok], dim=1) + self.pos)
        pred = self.decoder(h[:, 1:])
        pred_map = self.unpatchify(pred, self.feat_channels)
        return raw, masked, pix, h, pred_map, idx

    def forward(self, x):
        raw, masked, pix, h, pred_map, idx = self._forward_core(x, True)
        # loss only on masked pixels
        freq_mse = ((pred_map - raw) ** 2 * pix[:, None]).sum() / (pix.sum() * self.feat_channels).clamp_min(1)
        rec = torch.where(pix[:, None], pred_map, raw)
        cplx = self._inverse(rec)
        img = torch.fft.irfft2(cplx, s=(self.img_size, self.img_size), norm="ortho")
        img_mse = F.mse_loss(img.unsqueeze(1), x)
        gt_spec = torch.fft.rfft2(x, norm="ortho")[..., :self.img_size // 2][:, 0]
        spectral = F.mse_loss(torch.log1p(cplx.abs()), torch.log1p(gt_spec.abs()))
        loss = (self.freq_loss_weight * freq_mse + self.img_loss_weight * img_mse
                + self.spectral_weight * spectral)
        return {"loss": loss, "freq_mse": freq_mse, "img_mse": img_mse,
                "spectral": spectral, "mask_energy_frac": torch.tensor(0.0),
                "cls": self.norm(h[:, 0])}

    @torch.no_grad()
    def encode(self, x):
        _, _, _, h, _, _ = self._forward_core(x, False)
        return self.norm(h[:, 0])

    @torch.no_grad()
    def reconstruct(self, x):
        raw, masked, pix, h, pred_map, idx = self._forward_core(x, True)
        rec = torch.where(pix[:, None], pred_map, raw)
        cplx = self._inverse(rec)
        return torch.fft.irfft2(cplx, s=(self.img_size, self.img_size), norm="ortho").unsqueeze(1)

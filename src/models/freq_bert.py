"""BERT-style masked autoencoding on half-spectrum frequency patches.

Uses torch.fft.rfft2 (Hermitian half-plane only), 16x16 patches by default.
Token features for ``logmag_phase`` are [log1p(|F|)/5, cos(phi), sin(phi)]
so both magnitude and phase are retained and the transform is invertible.

Masking modes: random, low_freq_bias, high_freq_bias, ring, frequency_bands.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["FrequencyBERT"]


class FrequencyBERT(nn.Module):
    def __init__(self, img_size: int = 256, patch: int = 16,
                 d_model: int = 256, nhead: int = 8, depth: int = 8,
                 ffn: int = 512, mask_ratio: float = 0.3,
                 mask_mode: str = "frequency_bands", n_bands: int = 8,
                 n_selected_rings: int = 6, protect_lowest: bool = False,
                 protect_dc: bool = True,
                 energy_aware: bool = True, energy_alpha: float = 2.0,
                 ring_budgets: tuple[float, float, float] = (0.05, 0.10, 0.15),
                 token_fractions: tuple[float, float] = (0.16, 0.37),
                 spectral_repr: str = "logmag_phase",
                 spectral_weight: float = 1.0, in_ch: int = 1):
        super().__init__()
        if img_size % patch or (img_size // 2) % patch:
            raise ValueError("img_size and img_size/2 must be divisible by patch")
        if spectral_repr not in ("realimag", "logmag_phase"):
            raise ValueError(f"unknown spectral_repr {spectral_repr!r}")
        if mask_mode not in ("random", "low_freq_bias", "high_freq_bias",
                             "ring", "frequency_bands"):
            raise ValueError(f"unknown mask_mode {mask_mode!r}")
        self.img_size, self.patch = img_size, patch
        self.mask_ratio, self.mask_mode = mask_ratio, mask_mode
        self.n_bands, self.spectral_repr = n_bands, spectral_repr
        self.n_selected_rings = n_selected_rings
        self.protect_lowest = protect_lowest
        self.protect_dc = protect_dc
        self.energy_aware = energy_aware
        self.energy_alpha = energy_alpha
        self.ring_budgets = ring_budgets
        self.token_fractions = token_fractions
        self.freq_loss_weight = 1.0
        self.grid_h = img_size // patch
        self.grid_w = (img_size // 2) // patch
        self.n_tokens = self.grid_h * self.grid_w
        self.feat_channels = 2 if spectral_repr == "realimag" else 3
        token_dim = self.feat_channels * patch * patch

        self.proj = nn.Linear(token_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens + 1, d_model))
        self.mask = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.mask, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ffn,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.LayerNorm(d_model), nn.Linear(d_model, token_dim))
        self.out_dim = d_model
        self.img_loss_weight = 1.0
        self.spectral_weight = spectral_weight

        # radius of each frequency patch (DC at row 0, col 0 for rfft)
        fy = torch.fft.fftfreq(img_size)
        fx = torch.fft.rfftfreq(img_size)[:img_size // 2]
        cy = torch.tensor([fy[i * patch + patch // 2] for i in range(self.grid_h)])
        cx = torch.tensor([fx[j * patch + patch // 2] for j in range(self.grid_w)])
        rr = torch.sqrt(cy[:, None] ** 2 + cx[None, :] ** 2)
        r = rr / rr.max().clamp_min(1e-8)
        self.register_buffer("patch_radius", r.reshape(-1))
        self.register_buffer("freq_weight",
                             ((r ** 2) / (r ** 2).mean().clamp_min(1e-8)).reshape(-1))

        # equal-area rings: split sorted r^2 into equal-count chunks
        order = torch.argsort(r.reshape(-1) ** 2)
        base = self.n_tokens // self.n_bands
        rem = self.n_tokens % self.n_bands
        band_id = torch.empty(self.n_tokens, dtype=torch.long)
        pos = 0
        sizes = []
        for b in range(self.n_bands):
            n = base + (1 if b < rem else 0)
            band_id[order[pos:pos + n]] = b
            sizes.append(n)
            pos += n
        self.register_buffer("band_id", band_id)
        self.band_sizes = sizes

    # -- representation -------------------------------------------------
    def patchify(self, feat):
        b = feat.shape[0]
        p = self.patch
        x = feat.unfold(2, p, p).unfold(3, p, p)
        return x.permute(0, 2, 3, 1, 4, 5).reshape(b, self.n_tokens, -1)

    def unpatchify(self, tokens):
        b = tokens.shape[0]
        p, c = self.patch, self.feat_channels
        x = tokens.reshape(b, self.grid_h, self.grid_w, c, p, p)
        return x.permute(0, 3, 1, 4, 2, 5).reshape(
            b, c, self.grid_h * p, self.grid_w * p)

    def _half_spectrum(self, x):
        spec = torch.fft.rfft2(x, norm="ortho")
        return spec[..., :self.img_size // 2]  # drop Nyquist column

    def _features(self, x):
        spec = self._half_spectrum(x)
        if self.spectral_repr == "realimag":
            feat = torch.cat([spec.real, spec.imag], dim=1)
        else:
            mag = spec.abs()
            logmag = torch.log1p(mag) / 5.0
            phase = torch.angle(spec)
            feat = torch.cat([logmag, torch.cos(phase), torch.sin(phase)], dim=1)
        return self.patchify(feat)

    def _inverse(self, feat_map):
        if self.spectral_repr == "realimag":
            return torch.complex(feat_map[:, 0], feat_map[:, 1])
        logmag = feat_map[:, 0].clamp(0.0, 1.2) * 5.0
        mag = torch.expm1(logmag.clamp_min(0.0))
        phase = torch.atan2(feat_map[:, 2], feat_map[:, 1])
        return torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))

    def _normalize(self, patches):
        if self.spectral_repr == "realimag":
            mean = patches.mean(dim=-1, keepdim=True)
            std = patches.std(dim=-1, keepdim=True).clamp_min(1e-6)
            return (patches - mean) / std, mean, std
        return patches, torch.zeros_like(patches[..., :1]), torch.ones_like(patches[..., :1])

    def _denormalize(self, patches, mean, std):
        return patches * std + mean if self.spectral_repr == "realimag" else patches

    # -- masking --------------------------------------------------------
    def _mask_weights(self, device):
        r = self.patch_radius.to(device)
        if self.mask_mode == "random":
            return torch.ones_like(r)
        if self.mask_mode == "low_freq_bias":
            return torch.exp(-0.5 * (r / 0.35) ** 2) + 1e-4
        if self.mask_mode == "high_freq_bias":
            return r ** 2 + 1e-4
        if self.mask_mode == "ring":
            return torch.exp(-0.5 * ((r - 0.55) / 0.18) ** 2) + 1e-4
        return torch.ones_like(r)  # frequency_bands handled explicitly

    def _token_energy(self, target):
        if self.spectral_repr == "logmag_phase":
            p2 = self.patch * self.patch
            return target[:, :, :p2].mean(dim=-1).clamp_min(0.0)
        return target.abs().mean(dim=-1)

    def _sample_mask(self, b, device, energy=None):
        num_mask = max(1, int(self.mask_ratio * self.n_tokens))
        if self.mask_mode != "frequency_bands":
            probs = self._mask_weights(device)[None, :].expand(b, -1)
            if self.energy_aware and energy is not None:
                probs = probs * energy.clamp_min(1e-6) ** self.energy_alpha
            return torch.multinomial(probs, num_mask, replacement=False) + 1, num_mask

        band_id = self.band_id.to(device)
        band_indices = [torch.nonzero(band_id == b, as_tuple=False).flatten()
                        for b in range(self.n_bands)]
        if self.protect_dc:
            band_indices[0] = band_indices[0][band_indices[0] != 0]
        cuts = [0, self.n_bands // 3, (2 * self.n_bands) // 3, self.n_bands]
        groups = [[band_indices[b] for b in range(cuts[g], cuts[g + 1])
                   if b < self.n_bands and not (self.protect_lowest and b == 0)]
                  for g in range(3)]
        caps = [max(1, int(self.token_fractions[0] * num_mask))]
        caps.append(max(1, int(self.token_fractions[1] * num_mask)))
        caps.append(max(0, num_mask - sum(caps)))
        all_idx = []
        for i in range(b):
            total_e = energy[i].sum().clamp_min(1e-8) if energy is not None else None
            selected, chosen_energy = [], 0.0
            for g, parts in enumerate(groups):
                if not parts or caps[g] <= 0:
                    continue
                cand = torch.cat(parts)
                if self.energy_aware and energy is not None:
                    cand = cand[energy[i][cand].argsort(descending=True)]
                else:
                    cand = cand[torch.randperm(cand.numel(), device=device)]
                gsel, genergy = [], 0.0
                for j in cand.tolist():
                    if len(gsel) >= caps[g]:
                        break
                    ej = float(energy[i, j]) if energy is not None else 0.0
                    if total_e is not None and (genergy + ej) / float(total_e) > self.ring_budgets[g]:
                        continue
                    gsel.append(j); genergy += ej
                if len(gsel) < caps[g]:
                    # fill remainder with the lowest-energy candidates (minimal added energy)
                    rest = [j for j in cand.tolist() if j not in gsel]
                    rest.sort(key=lambda j: float(energy[i, j]) if energy is not None else 0.0)
                    for j in rest[:caps[g] - len(gsel)]:
                        gsel.append(j); genergy += float(energy[i, j]) if energy is not None else 0.0
                selected.extend(gsel); chosen_energy += genergy
            sel = torch.tensor(selected[:num_mask], device=device)
            if sel.numel() < num_mask:
                left = torch.tensor([j for j in range(self.n_tokens) if j not in set(selected)],
                                    device=device)
                sel = torch.cat([sel, left[:num_mask - sel.numel()]])
            all_idx.append(sel)
        return torch.stack(all_idx) + 1, num_mask

    # -- forward / encode ----------------------------------------------
    def forward(self, x, mask_ratio=None):
        if mask_ratio is not None:
            self.mask_ratio = mask_ratio
        b = x.shape[0]
        patches = self._features(x)
        target, mean, std = self._normalize(patches)
        energy = self._token_energy(target)
        tokens = self.proj(target)
        cls = self.cls.expand(b, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos

        mask_idx, num_mask = self._sample_mask(b, x.device, energy)
        masked = tokens.clone()
        b_idx = torch.arange(b, device=x.device)[:, None].expand(-1, num_mask)
        masked[b_idx, mask_idx] = self.mask
        h = self.encoder(masked)
        pred = self.decoder(h[b_idx, mask_idx])
        t_masked = target[b_idx, mask_idx - 1]
        w_masked = self.freq_weight[None, mask_idx - 1, None]
        freq_mse = (w_masked * (pred - t_masked) ** 2).mean()
        energy_frac = (energy[b_idx, mask_idx - 1].sum()
                       / energy.sum().clamp_min(1e-8)).detach()

        rec = target.clone()
        rec[b_idx, mask_idx - 1] = pred
        feat_map = self.unpatchify(self._denormalize(rec, mean, std))
        cplx = self._inverse(feat_map)
        img = torch.fft.irfft2(cplx, s=(self.img_size, self.img_size), norm="ortho")
        img_mse = F.mse_loss(img.unsqueeze(1), x)

        gt_spec = self._half_spectrum(x)[:, 0]
        spectral = F.mse_loss(torch.log1p(cplx.abs()), torch.log1p(gt_spec.abs()))
        loss = (self.freq_loss_weight * freq_mse
                + self.spectral_weight * spectral
                + self.img_loss_weight * img_mse)
        return {"loss": loss, "cls": self.norm(h[:, 0]),
                "freq_mse": freq_mse, "img_mse": img_mse, "spectral": spectral,
                "mask_energy_frac": energy_frac,
                "pred": pred, "target": t_masked}

    @torch.no_grad()
    def encode(self, x):
        patches = self._features(x)
        target, _, _ = self._normalize(patches)
        tokens = self.proj(target)
        cls = self.cls.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos
        return self.norm(self.encoder(tokens)[:, 0])

    @torch.no_grad()
    def reconstruct(self, x, mask_ratio=None):
        if mask_ratio is not None:
            self.mask_ratio = mask_ratio
        b = x.shape[0]
        patches = self._features(x)
        target, mean, std = self._normalize(patches)
        energy = self._token_energy(target)
        tokens = self.proj(target)
        cls = self.cls.expand(b, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos
        mask_idx, num_mask = self._sample_mask(b, x.device, energy)
        masked = tokens.clone()
        b_idx = torch.arange(b, device=x.device)[:, None].expand(-1, num_mask)
        masked[b_idx, mask_idx] = self.mask
        h = self.encoder(masked)
        pred = self.decoder(h[b_idx, mask_idx])
        rec = target.clone()
        rec[b_idx, mask_idx - 1] = pred
        feat_map = self.unpatchify(self._denormalize(rec, mean, std))
        cplx = self._inverse(feat_map)
        return torch.fft.irfft2(cplx, s=(self.img_size, self.img_size), norm="ortho").unsqueeze(1)

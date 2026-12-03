#!/usr/bin/env python3
"""BERT-style masked frequency-patch pretraining of the encoder."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from models import FrequencyBERT, FrequencyBERTCells  # noqa: E402
from data import SplitConfig, build_splits, PSFPairDataset, PSFCollate  # noqa: E402


class Corpus(Dataset):
    def __init__(self, files):
        self.files = list(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        a = np.asarray(Image.open(self.files[i]).convert("L"), dtype=np.float32) / 255.0
        return torch.from_numpy(a)[None]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/processed/image_corpus_256")
    ap.add_argument("--psf", default="data/processed/psf_micro_grid_10k")
    ap.add_argument("--source", choices=["clean", "blurred"], default="blurred")
    ap.add_argument("--arch", choices=["freq", "cells"], default="freq")
    ap.add_argument("--domains", default="medical,natural")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=512)
    ap.add_argument("--mask-ratio", type=float, default=0.3)
    ap.add_argument("--mask-mode", choices=["random", "low_freq_bias",
                                           "high_freq_bias", "ring",
                                           "frequency_bands"],
                    default="frequency_bands")
    ap.add_argument("--n-bands", type=int, default=8)
    ap.add_argument("--n-selected-rings", type=int, default=6)
    ap.add_argument("--protect-lowest", action="store_true", default=False)
    ap.add_argument("--protect-dc", action="store_true", default=True)
    ap.add_argument("--energy-alpha", type=float, default=2.0)
    ap.add_argument("--freq-weight", type=float, default=1.0)
    ap.add_argument("--spectral-repr", choices=["realimag", "logmag_phase"],
                    default="logmag_phase")
    ap.add_argument("--img-loss-weight", type=float, default=1.0)
    ap.add_argument("--spectral-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-fraction", type=float, default=0.2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/freq_bert_pretrain")
    args = ap.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")

    if args.source == "clean":
        df = pd.read_parquet(Path(args.corpus) / "index.parquet")
        df = df[df.domain.isin(domains)]
        files = [str(Path(args.corpus) / f) for f in df.file.tolist()]
        rng = np.random.default_rng(args.seed); rng.shuffle(files)
        if args.limit:
            files = files[:args.limit]
        split = int(0.9 * len(files))
        tr_files, va_files = files[:split], files[split:]
        tr = DataLoader(Corpus(tr_files), batch_size=args.batch_size, shuffle=True)
        va = DataLoader(Corpus(va_files), batch_size=args.batch_size, shuffle=False)
    else:
        cfg = SplitConfig(domain=domains, test_fraction=0.2, seed=args.seed,
                          psf_group="cell")
        tr_i, te_i, tr_p, te_p = build_splits(args.corpus, args.psf, cfg)
        if args.limit:
            tr_i = tr_i.iloc[:args.limit]
            te_i = te_i.iloc[:max(64, args.limit // 4)]
        tr = DataLoader(PSFPairDataset(tr_i, tr_p, args.corpus, args.psf,
                                       train=True, seed=args.seed),
                        batch_size=args.batch_size, shuffle=True,
                        collate_fn=PSFCollate(device))
        va = DataLoader(PSFPairDataset(te_i, te_p, args.corpus, args.psf,
                                       train=False, seed=args.seed),
                        batch_size=args.batch_size, shuffle=False,
                        collate_fn=PSFCollate(device))
    print("device", device, "source", args.source, "train", len(tr.dataset), "val", len(va.dataset))
    if args.arch == "cells":
        model = FrequencyBERTCells(img_size=256, patch=args.patch, cell=4,
                                   d_model=args.d_model, nhead=args.nhead,
                                   depth=args.depth, ffn=args.ffn,
                                   mask_ratio=args.mask_ratio,
                                   spectral_repr=args.spectral_repr).to(device)
    else:
        model = FrequencyBERT(img_size=256, patch=args.patch, d_model=args.d_model,
                              nhead=args.nhead, depth=args.depth, ffn=args.ffn,
                              mask_ratio=args.mask_ratio,
                              mask_mode=args.mask_mode,
                              n_bands=args.n_bands,
                              n_selected_rings=args.n_selected_rings,
                              protect_lowest=args.protect_lowest,
                              protect_dc=args.protect_dc,
                              energy_alpha=args.energy_alpha,
                              spectral_repr=args.spectral_repr,
                              spectral_weight=args.spectral_weight).to(device)
    model.img_loss_weight = args.img_loss_weight
    model.freq_loss_weight = args.freq_weight
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(tr)
    warmup = int(args.warmup_fraction * total_steps)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return (args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * prog))) / args.lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    history = {"train": [], "val": [], "lr": []}
    best = float("inf")

    for epoch in range(args.epochs):
        model.train(); tot = 0.0; n = 0
        comp = {"freq": 0.0, "img": 0.0, "spec": 0.0, "mask_energy": 0.0}
        for batch in tr:
            x = batch["x"] if isinstance(batch, dict) else batch.to(device)
            res = model(x)
            loss = res["loss"]
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss.detach())
            comp["freq"] += float(res["freq_mse"].detach())
            comp["img"] += float(res["img_mse"].detach())
            comp["spec"] += float(res["spectral"].detach())
            comp["mask_energy"] += float(res["mask_energy_frac"])
            n += 1
        model.eval(); vtot = 0.0; vn = 0; vf = 0.0; vi = 0.0; vs = 0.0; vme = 0.0
        with torch.no_grad():
            for batch in va:
                xb = batch["x"] if isinstance(batch, dict) else batch.to(device)
                o = model(xb)
                vtot += float(o["loss"]); vf += float(o["freq_mse"])
                vi += float(o["img_mse"]); vs += float(o["spectral"])
                vme += float(o["mask_energy_frac"]); vn += 1
        tr_l, va_l = tot / max(n, 1), vtot / max(vn, 1)
        history["train"].append(tr_l); history["val"].append(va_l)
        history["lr"].append(float(opt.param_groups[0]["lr"]))
        history.setdefault("train_freq", []).append(comp["freq"] / max(n, 1))
        history.setdefault("train_img", []).append(comp["img"] / max(n, 1))
        history.setdefault("train_spec", []).append(comp["spec"] / max(n, 1))
        history.setdefault("val_freq", []).append(vf / max(vn, 1))
        history.setdefault("val_img", []).append(vi / max(vn, 1))
        history.setdefault("val_spec", []).append(vs / max(vn, 1))
        history.setdefault("train_mask_energy", []).append(comp["mask_energy"] / max(n, 1))
        history.setdefault("val_mask_energy", []).append(vme / max(vn, 1))
        print(f"epoch {epoch+1}: "
              f"train {tr_l:.5f} "
              f"[freq {comp['freq']/max(n,1):.5f}, "
              f"img {comp['img']/max(n,1):.6f}, "
              f"spec {comp['spec']/max(n,1):.6f}] | "
              f"val {va_l:.5f} "
              f"[freq {vf/max(vn,1):.5f}, "
              f"img {vi/max(vn,1):.6f}, "
              f"spec {vs/max(vn,1):.6f}] | "
              f"maskE {comp['mask_energy']/max(n,1):.3f}/"
              f"{vme/max(vn,1):.3f} "
              f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        if va_l < best:
            best = va_l
            torch.save({"encoder": model.state_dict(), "args": vars(args)},
                       out / "encoder.pt")
            # reconstruction example
            with torch.no_grad():
                xb = next(iter(va))
                x = (xb["x"] if isinstance(xb, dict) else xb.to(device))[:1].to(device)
                img = model.reconstruct(x)   # [B,1,H,W] image
                fig, ax = plt.subplots(1, 2, figsize=(6, 3))
                ax[0].imshow(x[0, 0].cpu(), cmap="gray", vmin=0, vmax=1); ax[0].set_title("input")
                ax[1].imshow(img[0, 0].cpu(), cmap="gray", vmin=0, vmax=1); ax[1].set_title("recon")
                for a in ax: a.axis("off")
                fig.tight_layout(); fig.savefig(out / "recon_example.png", dpi=120)
                plt.close(fig)
    print("best val loss", best, "saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

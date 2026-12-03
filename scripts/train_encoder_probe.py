#!/usr/bin/env python3
"""Supervised probe: can a frequency-transformer encoder recover PSF parameters?"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, r2_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import PSFCollate, PSFPairDataset, SplitConfig, build_splits  # noqa: E402
from models import CNNEncoder, FrequencyTransformerEncoder  # noqa: E402

MODE_NAMES = {
    3: "astig-45", 4: "defocus", 5: "astig-0", 6: "coma-x", 7: "coma-y",
    8: "trefoil-x", 9: "trefoil-y", 10: "spherical", 11: "2nd-astig-45",
    12: "2nd-astig-0", 13: "2nd-coma-x", 14: "2nd-coma-y",
}


def coeff_vector(text: str, n: int = 20) -> np.ndarray:
    out = np.zeros(n, dtype=np.float32)
    try:
        d = json.loads(text) if isinstance(text, str) else {}
    except json.JSONDecodeError:
        d = {}
    for k, v in d.items():
        i = int(k)
        if 0 <= i < n:
            out[i] = float(v)
    return out


class Probe(nn.Module):
    def __init__(self, encoder, n_families: int, n_coeffs: int):
        super().__init__()
        self.encoder = encoder
        self.family = nn.Linear(encoder.out_dim, n_families)
        self.coeff = nn.Linear(encoder.out_dim, n_coeffs)
        self.z = nn.Linear(encoder.out_dim, 1)

    def forward(self, x):
        h = self.encoder(x)
        return self.family(h), self.coeff(h), self.z(h)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/processed/image_corpus_256")
    ap.add_argument("--psf", default="data/processed/psf_micro_grid_10k")
    ap.add_argument("--domains", default="medical,natural")
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--backbone", choices=["freq", "cnn"], default="freq")
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/freq_encoder_probe")
    args = ap.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    cfg = SplitConfig(domain=domains, test_fraction=0.2, seed=0,
                      psf_group="cell")
    tr_i, te_i, tr_p, te_p = build_splits(args.corpus, args.psf, cfg)
    tr_i, te_i = tr_i.iloc[:args.limit], te_i.iloc[:args.limit // 4]
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, "train", len(tr_i), "test", len(te_i))

    meta = pd.read_parquet(Path(args.psf) / "metadata.parquet")
    coeff_all = np.stack([coeff_vector(s) for s in meta["coeff_raw_osa"]])
    tr_idx = tr_p["index"].to_numpy()
    active = np.where(coeff_all[tr_idx].std(axis=0) > 1e-6)[0]
    mu = coeff_all[tr_idx][:, active].mean(axis=0)
    sd = coeff_all[tr_idx][:, active].std(axis=0).clip(min=1e-6)
    families = sorted(tr_p["grid_family"].unique())
    fam_to_i = {f: i for i, f in enumerate(families)}
    print("active modes", [MODE_NAMES.get(int(i), str(i)) for i in active])
    print("families", families)

    class DS(PSFPairDataset):
        def __getitem__(self, i):
            item = super().__getitem__(i)
            return item

    def loader(images, psfs):
        ds = DS(images, psfs, args.corpus, args.psf, train=False, seed=0)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                          collate_fn=PSFCollate(device))

    def targets(batch):
        idx = np.asarray(batch["psf_index"])
        c = coeff_all[idx][:, active]
        c = (c - mu) / sd
        fam = torch.tensor([fam_to_i[f] for f in batch["psf_family"]],
                           device=device)
        z = torch.tensor(batch["psf_z"], dtype=torch.float32,
                         device=device) / 50.0
        return torch.from_numpy(c).float().to(device), fam, z

    # train images must use train=True for random PSF pairing
    tr_ds = PSFPairDataset(tr_i, tr_p, args.corpus, args.psf, train=True, seed=0)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                           collate_fn=PSFCollate(device))
    te_loader = loader(te_i, te_p)

    if args.backbone == "freq":
        enc = FrequencyTransformerEncoder(img_size=256, patch=args.patch,
                                          d_model=args.d_model,
                                          layers=args.layers)
    else:
        enc = CNNEncoder(1, width=32)
    model = Probe(enc, len(families), len(active)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    total_steps = args.epochs * len(tr_loader)
    warmup_steps = int(args.warmup_fraction * total_steps)
    peak = args.lr
    base = args.lr

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        return (args.min_lr + (peak - args.min_lr) * cosine) / base
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    print(f"steps={total_steps} warmup={warmup_steps} peak_lr={peak}", flush=True)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    history = {"train": {}, "val": {}, "lr": []}
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train(); totals = [0.0, 0.0, 0.0, 0.0]; n = 0
        for batch in tr_loader:
            logits, cpred, zpred = model(batch["x"])
            ctrue, fam, ztrue = targets(batch)
            lf = F.cross_entropy(logits, fam)
            lc = F.mse_loss(cpred, ctrue)
            lz = F.mse_loss(zpred.squeeze(1), ztrue)
            loss = lf + lc + 0.1 * lz
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            for i, v in enumerate([loss, lf, lc, lz]):
                totals[i] += float(v.detach())
            n += 1
        lr_now = opt.param_groups[0]["lr"]
        model.eval(); preds, trues, cp, ct, zp, zt = [], [], [], [], [], []
        val_loss = 0.0
        with torch.no_grad():
            for batch in te_loader:
                logits, cpred, zpred = model(batch["x"])
                ctrue, fam, ztrue = targets(batch)
                val_loss += float(lf_c := (F.cross_entropy(logits, fam)
                                           + F.mse_loss(cpred, ctrue)
                                           + 0.1 * F.mse_loss(zpred.squeeze(1), ztrue)))
                preds.append(logits.argmax(1).cpu()); trues.append(fam.cpu())
                cp.append(cpred.cpu()); ct.append(ctrue.cpu())
                zp.append(zpred.squeeze(1).cpu()); zt.append(ztrue.cpu())
        val_loss /= max(len(te_loader), 1)
        acc = accuracy_score(torch.cat(trues), torch.cat(preds))
        cp, ct = torch.cat(cp).numpy(), torch.cat(ct).numpy()
        r2 = [r2_score(ct[:, j], cp[:, j]) for j in range(ct.shape[1])]
        tr = [totals[0]/n, totals[1]/n, totals[2]/n, totals[3]/n]
        for key, val in zip(["loss", "fam", "coeff", "z"], tr):
            history["train"].setdefault(key, []).append(val)
        history["val"].setdefault("loss", []).append(val_loss)
        history["val"].setdefault("acc", []).append(float(acc))
        history["val"].setdefault("r2_mean", []).append(float(np.mean(r2)))
        history["lr"].append(float(lr_now))
        print(f"epoch {epoch+1}: loss={tr[0]:.4f} fam={tr[1]:.4f} "
              f"coeff={tr[2]:.4f} z={tr[3]:.4f} | test acc={acc:.3f} "
              f"R2 mean={np.mean(r2):.3f} | lr={lr_now:.2e}", flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        torch.save({"encoder": enc.state_dict(), "args": vars(args),
                    "active_modes": active.tolist(), "families": families,
                    "coeff_mean": mu, "coeff_std": sd}, out / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"encoder": enc.state_dict(), "args": vars(args),
                        "active_modes": active.tolist(), "families": families,
                        "coeff_mean": mu, "coeff_std": sd,
                        "val_loss": float(best_val),
                        "accuracy": float(acc),
                        "r2": {MODE_NAMES.get(int(i), str(i)): float(v)
                               for i, v in zip(active, r2)},
                        "r2_mean": float(np.mean(r2))}, out / "encoder.pt")
            (out / "probe.json").write_text(json.dumps({
                "epoch": epoch + 1, "accuracy": float(acc),
                "chance": 1.0 / len(families),
                "r2": {MODE_NAMES.get(int(i), str(i)): float(v)
                       for i, v in zip(active, r2)},
                "r2_mean": float(np.mean(r2)), "val_loss": float(best_val),
            }, indent=2))
    print("best_val_loss", best_val, "saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

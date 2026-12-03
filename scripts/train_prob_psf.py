#!/usr/bin/env python3
"""Train a probabilistic model p(unknown PSF params | image, known settings)."""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import PSFCollate, PSFPairDataset, SplitConfig, build_splits  # noqa: E402
from models import ProbPSFModel  # noqa: E402
from training.losses import forward_reconstruction_loss, weighted_otf_loss  # noqa: E402

COEFF_MODES = list(range(3, 15))
IMM_N = {"air": 1.0, "water": 1.33, "glycerol": 1.45, "oil": 1.515, "silicone": 1.40}


def coeff_vec(text):
    out = np.zeros(20, np.float32)
    d = json.loads(text) if isinstance(text, str) else {}
    for k, v in d.items():
        j = int(k)
        if 0 <= j < 20:
            out[j] = float(v)
    return out


def one_hot(names, vocab):
    idx = torch.tensor([vocab[n] for n in names], dtype=torch.long)
    return F.one_hot(idx, num_classes=len(vocab)).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--latent", type=int, default=0)  # unused, compatibility
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-fraction", type=float, default=0.15)
    ap.add_argument("--otf-weight", type=float, default=1.0)
    ap.add_argument("--rec-weight", type=float, default=1.0)
    ap.add_argument("--nll-weight", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/prob_psf")
    args = ap.parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    cfg = SplitConfig(domain=["medical", "natural"], test_fraction=0.2, seed=args.seed, psf_group="cell")
    tr_i, te_i, tr_p, te_p = build_splits(ROOT/"data/processed/image_corpus_256",
                                          ROOT/"data/processed/psf_micro_grid_10k", cfg)
    tr_i, te_i = tr_i.iloc[:args.limit], te_i.iloc[:max(64, args.limit//4)]
    tr = DataLoader(PSFPairDataset(tr_i, tr_p, ROOT/"data/processed/image_corpus_256",
                                   ROOT/"data/processed/psf_micro_grid_10k", train=True, seed=args.seed),
                    batch_size=args.batch_size, shuffle=True, collate_fn=PSFCollate(device))
    va = DataLoader(PSFPairDataset(te_i, te_p, ROOT/"data/processed/image_corpus_256",
                                   ROOT/"data/processed/psf_micro_grid_10k", train=False, seed=args.seed),
                    batch_size=args.batch_size, shuffle=False, collate_fn=PSFCollate(device))

    meta_all = pd.read_parquet(ROOT/"data/processed/psf_micro_grid_10k/metadata.parquet")
    coeff_all = np.stack([coeff_vec(s) for s in meta_all["coeff_raw_osa"]])[:, COEFF_MODES]
    tr_rows = meta_all.iloc[tr_p["index"].to_numpy()]
    raw = {
        "ns": tr_rows["n_s"].to_numpy(np.float32),
        "ng": tr_rows["n_g"].to_numpy(np.float32),
        "tg": (tr_rows["t_g_nm"].to_numpy(np.float32) / 1000.0),
        "thick": tr_rows["sample_thickness_um"].to_numpy(np.float32),
        "coeff": coeff_all[tr_p["index"].to_numpy()],
    }
    tgt_mean = torch.tensor(np.concatenate([[raw["ns"].mean(), raw["ng"].mean(),
                                             raw["tg"].mean(), raw["thick"].mean()],
                                            raw["coeff"].mean(0)]), dtype=torch.float32)
    tgt_std = torch.tensor(np.concatenate([[raw["ns"].std(), raw["ng"].std(),
                                            raw["tg"].std(), raw["thick"].std()],
                                           raw["coeff"].std(0)]), dtype=torch.float32).clamp_min(1e-4)
    imm_vocab = {v: i for i, v in enumerate(sorted(tr_p["immersion"].unique()))}
    flu_vocab = {v: i for i, v in enumerate(sorted(tr_p["fluorophore"].unique()))}
    known_dim = 8 + len(imm_vocab) + len(flu_vocab)
    model = ProbPSFModel(known_dim=known_dim, coeff_dim=12, width=args.width,
                         hidden=args.hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params/1e6:.2f}M, known_dim {known_dim}, targets {tgt_mean.numel()}, device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(tr); warm = int(args.warmup_fraction * steps)
    def lr_lambda(step):
        if step < warm: return (step + 1) / max(warm, 1)
        p = (step - warm) / max(steps - warm, 1)
        return (args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * p))) / args.lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    out = ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    hist = {"train": [], "val": [], "train_nll": [], "val_nll": [], "train_otf": [],
            "val_otf": [], "train_rec": [], "val_rec": [], "lr": []}

    def known_vec(b):
        m = b["meta"]
        num = torch.stack([m[:, 0], m[:, 1], m[:, 2], m[:, 5], m[:, 6], m[:, 7],
                           m[:, 10], m[:, 11]], dim=1)
        return torch.cat([num, one_hot(b["immersion"], imm_vocab).to(device),
                          one_hot(b["fluorophore"], flu_vocab).to(device)], dim=1)

    def targets(b):
        m = b["meta"]
        ns = m[:, 3] * 1.5; ng = b["psf_ng"]
        tg = m[:, 8] * 2e5 / 1000.0; thick = m[:, 9] * 100.0
        co = b["psf_coeff"][:, COEFF_MODES]
        return torch.cat([ns[:, None], ng[:, None], tg[:, None], thick[:, None], co], 1)

    def physical(b, un):
        ns = un[:, 0].clamp(1.0, 1.8); ng = un[:, 1].clamp(1.2, 1.9)
        tg = un[:, 2].clamp(0.01, 1.0); thick = un[:, 3].clamp(0.5, 120.0)
        co = un[:, 4:].clamp(-1.5, 1.5)
        co20 = torch.zeros(len(co), 20, device=device); co20[:, COEFF_MODES] = co
        m = torch.zeros(len(co), 12, device=device)
        km = b["meta"]
        m[:, 0] = km[:, 0]; m[:, 1] = km[:, 1]; m[:, 2] = km[:, 2]
        m[:, 3] = ns / 1.5
        m[:, 4] = torch.tensor([IMM_N.get(x, 1.0) for x in b["immersion"]],
                               device=device) / 1.6
        m[:, 5] = km[:, 5]; m[:, 6] = km[:, 6]; m[:, 7] = km[:, 7]
        m[:, 8] = tg * 1000.0 / 2e5; m[:, 9] = thick / 100.0
        m[:, 10] = km[:, 10]; m[:, 11] = km[:, 11]
        return co20, m, ng

    def loss_fn(b, sample=True):
        mu, lv = model(b["x"], known_vec(b))
        tn = (targets(b) - tgt_mean.to(device)) / tgt_std.to(device)
        nll = model.nll(mu, lv, tn)
        u = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if sample else mu
        un = u * tgt_std.to(device) + tgt_mean.to(device)
        zero = nll.new_zeros(())
        if args.otf_weight == 0 and args.rec_weight == 0:
            return args.nll_weight * nll, {"loss": args.nll_weight * nll, "nll": nll,
                                           "otf": zero, "rec": zero}
        co20, m, ng = physical(b, un)
        pred = model.psf(co20, m, ng)
        otf = weighted_otf_loss(pred, b["y"]); rec = forward_reconstruction_loss(pred, b["clean"], b["x"])
        loss = args.nll_weight * nll + args.otf_weight * otf + args.rec_weight * rec
        return loss, {"loss": loss, "nll": nll, "otf": otf, "rec": rec}

    best = float("inf")
    for ep in range(args.epochs):
        model.train(); trs = [0.0]*4; n = 0
        for b in tr:
            loss, d = loss_fn(b, True)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            trs[0] += float(d["loss"]); trs[1] += float(d["nll"]); trs[2] += float(d["otf"]); trs[3] += float(d["rec"]); n += 1
        model.eval(); vs = [0.0]*4; vn = 0
        with torch.no_grad():
            for b in va:
                _, d = loss_fn(b, False)
                vs[0] += float(d["loss"]); vs[1] += float(d["nll"]); vs[2] += float(d["otf"]); vs[3] += float(d["rec"]); vn += 1
        vals = [x/max(n,1) for x in trs] + [x/max(vn,1) for x in vs]
        hist["train"].append(vals[0]); hist["val"].append(vals[4])
        hist["train_nll"].append(vals[1]); hist["val_nll"].append(vals[5])
        hist["train_otf"].append(vals[2]); hist["val_otf"].append(vals[6])
        hist["train_rec"].append(vals[3]); hist["val_rec"].append(vals[7])
        hist["lr"].append(float(opt.param_groups[0]["lr"]))
        print(f"epoch {ep+1}: train {vals[0]:.4f} [nll {vals[1]:.4f}, otf {vals[2]:.4f}, rec {vals[3]:.5f}] | "
              f"val {vals[4]:.4f} [nll {vals[5]:.4f}, otf {vals[6]:.4f}, rec {vals[7]:.5f}] "
              f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        (out/"history.json").write_text(json.dumps(hist, indent=2))
        if vals[4] < best:
            best = vals[4]
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "known_dim": known_dim, "coeff_modes": COEFF_MODES,
                        "tgt_mean": tgt_mean, "tgt_std": tgt_std,
                        "imm_vocab": imm_vocab, "flu_vocab": flu_vocab}, out/"checkpoint.pt")
    print("best", best, "saved", out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

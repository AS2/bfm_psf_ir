#!/usr/bin/env python3
"""Train a direct PSF model whose decoder predicts a complex OTF."""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import PSFCollate, PSFPairDataset, SplitConfig, build_splits  # noqa: E402
from models import OTFPSFModel, ViTOTFPSFModel  # noqa: E402
from training.losses import forward_reconstruction_loss, weighted_otf_loss  # noqa: E402


def target_otf(y):
    otf = torch.fft.fftshift(torch.fft.fft2(y[:, 0], norm="ortho"), dim=(-2, -1))
    c = otf.shape[-1] // 2
    dc = otf[..., c, c].abs().clamp_min(1e-8)
    return otf / dc[:, None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--arch", choices=["cnn", "vit"], default="cnn")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--q", type=int, default=16)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--decoder-width", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-fraction", type=float, default=0.15)
    ap.add_argument("--kl-weight", type=float, default=0.0)
    ap.add_argument("--otf-weight", type=float, default=1.0)
    ap.add_argument("--rec-weight", type=float, default=1.0)
    ap.add_argument("--psf-weight", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/otf_psf")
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
    if args.arch == "vit":
        model = ViTOTFPSFModel(latent_dim=args.latent, d_model=args.d_model,
                               depth=args.depth, nhead=args.nhead, ffn=args.ffn,
                               out_size=161, q=args.q).to(device)
    else:
        model = OTFPSFModel(latent_dim=args.latent, width=args.width,
                            out_size=161, decoder_width=args.decoder_width).to(device)
    print("params", sum(p.numel() for p in model.parameters())/1e6, "device", device, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(tr); warm = int(args.warmup_fraction * steps)
    def lr_lambda(step):
        if step < warm: return (step + 1) / max(warm, 1)
        p = (step - warm) / max(steps - warm, 1)
        return (args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * p))) / args.lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    out = ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    hist = {k: [] for k in ["train","val","train_otf","val_otf","train_mtf","val_mtf","train_psf","val_psf","train_rec","val_rec","lr"]}

    def loss_fn(b):
        pred, mu, logvar, z, otf = model(b["x"])
        tgt = target_otf(b["y"])
        otf_l = F.mse_loss(otf.real, tgt.real) + F.mse_loss(otf.imag, tgt.imag)
        mtf_l = F.mse_loss(torch.log1p(otf.abs()), torch.log1p(tgt.abs()))
        psf_l = weighted_otf_loss(pred, b["y"])
        rec_l = forward_reconstruction_loss(pred, b["clean"], b["x"])
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()
        loss = (args.otf_weight * (otf_l + mtf_l) + args.psf_weight * psf_l
                + args.rec_weight * rec_l + args.kl_weight * kl)
        return loss, {"loss": loss, "otf": otf_l, "mtf": mtf_l, "psf": psf_l, "rec": rec_l}

    best = float("inf")
    for ep in range(args.epochs):
        model.train(); agg = [0.0]*5; n = 0
        for b in tr:
            loss, d = loss_fn(b)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            for i, k in enumerate(["loss","otf","mtf","psf","rec"]): agg[i] += float(d[k])
            n += 1
        model.eval(); vagg = [0.0]*5; vn = 0
        with torch.no_grad():
            for b in va:
                _, d = loss_fn(b)
                for i, k in enumerate(["loss","otf","mtf","psf","rec"]): vagg[i] += float(d[k])
                vn += 1
        a = [x/max(n,1) for x in agg]; v = [x/max(vn,1) for x in vagg]
        for k, val in zip(["train","train_otf","train_mtf","train_psf","train_rec"], a): hist[k].append(val)
        for k, val in zip(["val","val_otf","val_mtf","val_psf","val_rec"], v): hist[k].append(val)
        hist["lr"].append(float(opt.param_groups[0]["lr"]))
        print(f"epoch {ep+1}: train {a[0]:.4f} [otf {a[1]:.4f}, mtf {a[2]:.4f}, psf {a[3]:.4f}, rec {a[4]:.5f}] | "
              f"val {v[0]:.4f} [otf {v[1]:.4f}, mtf {v[2]:.4f}, psf {v[3]:.4f}, rec {v[4]:.5f}] "
              f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        (out/"history.json").write_text(json.dumps(hist, indent=2))
        if v[0] < best:
            best = v[0]
            torch.save({"model": model.state_dict(), "args": vars(args)}, out/"checkpoint.pt")
    print("best", best, "saved", out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

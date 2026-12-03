#!/usr/bin/env python3
"""Train DeepBlur-style PSF regressor."""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import PSFCollate, PSFPairDataset, SplitConfig, build_splits  # noqa: E402
from models import DeepBlurPSF  # noqa: E402
from training.losses import forward_reconstruction_loss, ncc_loss, weighted_otf_loss  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-fraction", type=float, default=0.15)
    ap.add_argument("--psf-weight", type=float, default=10.0)
    ap.add_argument("--rec-weight", type=float, default=1.0)
    ap.add_argument("--ncc-weight", type=float, default=1.0)
    ap.add_argument("--decoder-width", type=int, default=512)
    ap.add_argument("--resume", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/deepblur_psf")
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
    model = DeepBlurPSF(out_size=161, decoder_width=args.decoder_width).to(device)
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        print("resumed", args.resume, flush=True)
    print("params", sum(p.numel() for p in model.parameters())/1e6, "device", device, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(tr); warm = int(args.warmup_fraction * steps)
    def lr_lambda(step):
        if step < warm: return (step + 1) / max(warm, 1)
        p = (step - warm) / max(steps - warm, 1)
        return (args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * p))) / args.lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    out = ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    hist = {k: [] for k in ["train","val","train_otf","val_otf","train_rec","val_rec","train_ncc","val_ncc","lr"]}

    def loss_fn(b):
        pred = model(b["x"])
        otf = weighted_otf_loss(pred, b["y"])
        rec = forward_reconstruction_loss(pred, b["clean"], b["x"])
        ncc = ncc_loss(pred, b["y"])
        loss = args.psf_weight * otf + args.rec_weight * rec + args.ncc_weight * ncc
        return loss, {"loss": loss, "otf": otf, "rec": rec, "ncc": ncc}

    best = float("inf")
    for ep in range(args.epochs):
        model.train(); agg = [0.0]*4; n = 0
        for b in tr:
            loss, d = loss_fn(b)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            for i, k in enumerate(["loss","otf","rec","ncc"]): agg[i] += float(d[k])
            n += 1
        model.eval(); vagg = [0.0]*4; vn = 0
        with torch.no_grad():
            for b in va:
                _, d = loss_fn(b)
                for i, k in enumerate(["loss","otf","rec","ncc"]): vagg[i] += float(d[k])
                vn += 1
        a = [x/max(n,1) for x in agg]; v = [x/max(vn,1) for x in vagg]
        for k, val in zip(["train","train_otf","train_rec","train_ncc"], a): hist[k].append(val)
        for k, val in zip(["val","val_otf","val_rec","val_ncc"], v): hist[k].append(val)
        hist["lr"].append(float(opt.param_groups[0]["lr"]))
        print(f"epoch {ep+1}: train {a[0]:.4f} [otf {a[1]:.5f}, rec {a[2]:.5f}, ncc {a[3]:.4f}] | "
              f"val {v[0]:.4f} [otf {v[1]:.5f}, rec {v[2]:.5f}, ncc {v[3]:.4f}] "
              f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        (out/"history.json").write_text(json.dumps(hist, indent=2))
        if v[0] < best:
            best = v[0]
            torch.save({"model": model.state_dict(), "args": vars(args)}, out/"checkpoint.pt")
    print("best", best, "saved", out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

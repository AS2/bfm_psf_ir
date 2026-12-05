#!/usr/bin/env python3
"""Paired/relative sanity check on cached CLIP features.

For the same scene, take two different PSFs (y1 = h1*x, y2 = h2*x).
A shared encoder E(f, meta) -> code; train
    L = NLL(t1, mu1) + NLL(t2, mu2) + lambda * MSE(mu1 - mu2, t1 - t2).
The relative term cancels the scene by construction.  If the fine PCA
components become predictable in the difference, the information is present
and the absolute model failed because of scene nuisance; if not, the
information is not in the features.

Usage:
  .venv/bin/python scripts/train_relative_clip.py \
      --pairs-dir .scratch/continuous_pairs/deabe \
      --targets .scratch/psf_targets/deabe_pca128.npz \
      --out runs/relative_clip_deabe --epochs 60
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_psf_embedding import build_meta


class Enc(nn.Module):
    def __init__(self, in_dim: int, meta_dim: int, hidden: int = 512,
                 out_dim: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim + meta_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(),
            nn.Dropout(0.1),
        )
        self.mu = nn.Linear(hidden // 2, out_dim)
        self.logvar = nn.Linear(hidden // 2, out_dim)

    def forward(self, x, m):
        h = self.trunk(torch.cat([x, m], dim=-1))
        return self.mu(h), self.logvar(h).clamp(-6.0, 6.0)


def gaussian_nll(t, mu, logvar):
    var = torch.exp(logvar)
    return (0.5 * (logvar + (t - mu) ** 2 / var)).mean()


def load(p):
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in d.files}


def make_pairs(d, meta, Zs, n_per_scene: int, seed: int):
    rng = np.random.default_rng(seed)
    rows = {}
    for i, s in enumerate(d["scene_id"]):
        rows.setdefault(int(s), []).append(i)
    i1, i2 = [], []
    for s, rr in rows.items():
        rr = list(rr)
        rng.shuffle(rr)
        for k in range(n_per_scene):
            a = rr[(2 * k) % len(rr)]
            b = rr[(2 * k + 1) % len(rr)]
            i1.append(a); i2.append(b)
    i1 = np.asarray(i1); i2 = np.asarray(i2)
    return {
        "f1": d["feat"][i1], "f2": d["feat"][i2],
        "m1": meta[i1], "m2": meta[i2],
        "t1": Zs[d["psf_index"][i1]], "t2": Zs[d["psf_index"][i2]],
        "psf1": d["psf_index"][i1], "psf2": d["psf_index"][i2],
        "scene": d["scene_id"][i1],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs/relative_clip_deabe"))
    ap.add_argument("--n-per-scene", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rel-weight", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--out-dim", type=int, default=128)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tgt = load(args.targets); Zs = tgt["Zs"].astype(np.float32)
    dtr = load(Path(args.pairs_dir) / "train.npz")
    dva = load(Path(args.pairs_dir) / "val.npz")
    dte = load(Path(args.pairs_dir) / "test.npz")

    obj = sorted(set(dtr["objective"]) | set(dva["objective"]) | set(dte["objective"]))
    mode = sorted(set(dtr["imaging_mode"]) | set(dva["imaging_mode"]) | set(dte["imaging_mode"]))
    _, sc = build_meta(dtr, obj, mode)
    def mf(d): return build_meta(d, obj, mode, sc)[0]
    tr = make_pairs(dtr, mf(dtr), Zs, args.n_per_scene, args.seed)
    va = make_pairs(dva, mf(dva), Zs, args.n_per_scene, args.seed + 1)
    te = make_pairs(dte, mf(dte), Zs, args.n_per_scene, args.seed + 2)
    print({k: len(v["f1"]) for k, v in (("train", tr), ("val", va), ("test", te))})

    model = Enc(dtr["feat"].shape[1], mf(dtr).shape[1], args.hidden, args.out_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    def t(x): return torch.from_numpy(x).float()
    trt = {k: t(v) for k, v in tr.items() if k in ("f1", "f2", "m1", "m2", "t1", "t2")}
    vat = {k: t(v) for k, v in va.items() if k in ("f1", "f2", "m1", "m2", "t1", "t2")}
    tet = {k: t(v) for k, v in te.items() if k in ("f1", "f2", "m1", "m2", "t1", "t2")}

    best = {"val": 1e18}; patience = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(trt["f1"])); losses = []
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            mu1, lv1 = model(trt["f1"][b], trt["m1"][b])
            mu2, lv2 = model(trt["f2"][b], trt["m2"][b])
            loss = (gaussian_nll(trt["t1"][b], mu1, lv1)
                    + gaussian_nll(trt["t2"][b], mu2, lv2)
                    + args.rel_weight * F.mse_loss(mu1 - mu2, trt["t1"][b] - trt["t2"][b]))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        model.eval()
        with torch.no_grad():
            vm1, vl1 = model(vat["f1"], vat["m1"])
            vm2, vl2 = model(vat["f2"], vat["m2"])
            vnll = float(gaussian_nll(vat["t1"], vm1, vl1) + gaussian_nll(vat["t2"], vm2, vl2))
            vrel = float(F.mse_loss(vm1 - vm2, vat["t1"] - vat["t2"]))
            vscore = vnll + args.rel_weight * vrel
        if vscore < best["val"]:
            best = {"val": vscore, "epoch": epoch}
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "meta_dim": mf(dtr).shape[1]}, out / "best.pt")
            patience = 0
        else:
            patience += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d} train {np.mean(losses):.4f} val_nll {vnll:.4f} val_rel {vrel:.4f} best {best['val']:.4f}", flush=True)
        if patience >= args.patience:
            print("early stop"); break

    ck = torch.load(out / "best.pt", weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    with torch.no_grad():
        mu1, lv1 = model(tet["f1"], tet["m1"])
        mu2, lv2 = model(tet["f2"], tet["m2"])
    mu1 = mu1.numpy(); mu2 = mu2.numpy()
    t1 = tet["t1"].numpy(); t2 = tet["t2"].numpy()
    def per_pc_r2(y, p):
        return 1 - ((y - p) ** 2).sum(0) / np.maximum(((y - y.mean(0)) ** 2).sum(0), 1e-12)
    abs_r2 = per_pc_r2(np.concatenate([t1, t2]), np.concatenate([mu1, mu2]))
    rel_r2 = per_pc_r2(t1 - t2, mu1 - mu2)
    rel_tot = 1 - ((t1 - t2 - (mu1 - mu2)) ** 2).sum() / ((t1 - t2) ** 2).sum()
    # retrieval on absolute mu (test PSFs)
    test_psfs = np.unique(np.concatenate([te["psf1"], te["psf2"]]))
    cand = Zs[test_psfs]
    def top1(mu, psf):
        d2 = ((mu[:, None, :] - cand[None, :, :]) ** 2).sum(-1)
        tp = np.array([np.flatnonzero(test_psfs == p)[0] for p in psf])
        return float((d2.argmin(1) == tp).mean())
    res = {
        "abs_r2_total": float(1 - ((np.concatenate([t1, t2]) - np.concatenate([mu1, mu2])) ** 2).sum()
                              / ((np.concatenate([t1, t2]) - np.concatenate([t1, t2]).mean(0)) ** 2).sum()),
        "rel_r2_total": float(rel_tot),
        "abs_per_pc": abs_r2.tolist(), "rel_per_pc": rel_r2.tolist(),
        "retrieval_top1": top1(mu1, te["psf1"]),
        "chance_top1": 1.0 / len(test_psfs),
        "best_epoch": best["epoch"],
    }
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("per_pc")}, indent=2))
    print("abs per-PC top8", np.round(abs_r2[:8], 3))
    print("rel per-PC top8", np.round(rel_r2[:8], 3))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

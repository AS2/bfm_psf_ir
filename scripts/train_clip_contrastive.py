#!/usr/bin/env python3
"""Frozen CLIP + MLP head, trained with factorized InfoNCE (no VAE).

Batch = B scenes x K fixed PSFs.  For an anchor (scene i, PSF p):
  positive      = (scene j, PSF p), j != i      (same PSF, different scene)
  hard negative = (scene i, PSF q), q != p      (same scene, different PSF)
  easy negative = (scene j, PSF q), j != i, q != p

The hard negative is the whole point: it forces the head to use the blur,
not the scene content.  The head output is the DL baseline embedding; it can
later be fed to a VAE / used for retrieval.

Usage:
    .venv/bin/python scripts/train_clip_contrastive.py \
        --cache .scratch/clip_pairs/medical_deabe_1500x8.npz \
        --out runs/clip_contrastive_deabe --epochs 60
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    def __init__(self, in_dim: int = 512, hidden: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def factorized_loss(z: torch.Tensor, tau: float, hard_weight: float):
    """z: (B, K, D), L2-normalized. Returns scalar loss."""
    B, K, D = z.shape
    zf = z.reshape(B * K, D)
    S = (zf @ zf.t()) / tau
    idx = torch.arange(B * K, device=z.device)
    scene = idx // K
    slot = idx % K

    pos = (slot[:, None] == slot[None, :]) & (scene[:, None] != scene[None, :])
    hard = (scene[:, None] == scene[None, :]) & (slot[:, None] != slot[None, :])
    self_mask = torch.eye(B * K, dtype=torch.bool, device=z.device)
    neg = ~(pos | self_mask)

    # weighted denominator: hard negatives get `hard_weight`
    weights = torch.ones_like(S)
    weights[hard] = hard_weight
    logits = S.masked_fill(self_mask | (~neg & ~pos), float("-inf"))
    # include positives in the denominator with weight 1
    denom = torch.logsumexp(logits + torch.log(weights.clamp_min(1e-12)), dim=1)
    # numerator: sum over positives
    pos_logits = S.masked_fill(~pos, float("-inf"))
    num = torch.logsumexp(pos_logits, dim=1)
    return -(num - denom).mean()


@torch.no_grad()
def evaluate(head, feat, scene_row, slot, train_scenes, val_scenes, K, tau,
             hard_weight, dev):
    head.eval()
    z = head(torch.from_numpy(feat).to(dev)).cpu().numpy()
    z = z.reshape(-1, K, z.shape[-1])
    # per-slot centroids from train scenes
    train_mask = np.isin(scene_row.reshape(-1, K)[:, 0], train_scenes)
    mu = np.stack([z[train_mask, p].mean(0) for p in range(K)])
    mu /= np.linalg.norm(mu, axis=1, keepdims=True).clip(min=1e-12)
    val_mask = np.isin(scene_row.reshape(-1, K)[:, 0], val_scenes)
    zv = z[val_mask]                       # (Nval, K, D)
    sim = np.einsum("nkd,pd->nkp", zv, mu)  # (Nval, K, K)
    pred = sim.argmax(-1)
    truth = np.tile(np.arange(K), (len(zv), 1))
    top1 = float((pred == truth).mean())
    # scene invariance: mean cosine within slot vs across slots
    zflat = zv.reshape(-1, zv.shape[-1])
    sim_pairs = zflat @ zflat.T
    same = (np.tile(np.arange(K), len(zv))[:, None]
            == np.tile(np.arange(K), len(zv))[None, :])
    within = float(sim_pairs[same].mean())
    across = float(sim_pairs[~same].mean())
    # val loss
    with torch.no_grad():
        xval = feat.reshape(-1, K, feat.shape[-1])[val_mask].reshape(-1, feat.shape[-1])
        zt = head(torch.from_numpy(xval).to(dev))
        zt = zt.reshape(len(zv), K, -1)
        loss = float(factorized_loss(zt, tau, hard_weight).cpu())
    return {"val_loss": loss, "retrieval_top1": top1,
            "within_slot_cos": within, "across_slot_cos": across,
            "z": z}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=str(ROOT_RUN := Path("runs/clip_contrastive")))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-scenes", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--hard-weight", type=float, default=3.0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--out-dim", type=int, default=128)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    d = np.load(args.cache, allow_pickle=True)
    feat = d["feat"].astype(np.float32)
    scene_row = d["scene_row"].astype(np.int64)
    slot = d["slot"].astype(np.int64)
    K = int(slot.max()) + 1
    N = len(feat) // K
    print(f"cache: {feat.shape}, scenes={N}, K={K}")

    scenes = np.unique(scene_row.reshape(-1, K)[:, 0])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(scenes)
    n_val = max(1, int(round(args.val_frac * len(scenes))))
    val_scenes = scenes[:n_val]
    train_scenes = scenes[n_val:]
    train_mask = np.isin(scene_row.reshape(-1, K)[:, 0], train_scenes)
    print(f"train scenes={len(train_scenes)}, val scenes={len(val_scenes)}")

    head = Head(feat.shape[1], args.hidden, args.out_dim).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    train_scene_arr = train_scenes
    best = {"retrieval_top1": -1.0}

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        head.train()
        perm = rng.permutation(len(train_scene_arr))
        losses = []
        for start in range(0, len(perm), args.batch_scenes):
            bs = train_scene_arr[perm[start:start + args.batch_scenes]]
            rows = (bs[:, None] * K + np.arange(K)[None, :]).reshape(-1)
            x = torch.from_numpy(feat[rows]).to(dev).reshape(len(bs), K, -1)
            z = head(x)
            loss = factorized_loss(z, args.tau, args.hard_weight)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach().cpu()))
        sched.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            ev = evaluate(head, feat, scene_row, slot, train_scenes,
                          val_scenes, K, args.tau, args.hard_weight, dev)
            print(f"  epoch {epoch:3d}  train_loss {np.mean(losses):.4f}  "
                  f"val_loss {ev['val_loss']:.4f}  top1 {ev['retrieval_top1']:.3f}  "
                  f"within/across cos {ev['within_slot_cos']:.3f}/{ev['across_slot_cos']:.3f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
            if ev["retrieval_top1"] > best["retrieval_top1"]:
                best = {k: v for k, v in ev.items() if k != "z"}
                torch.save({"model": head.state_dict(), "args": vars(args),
                            "K": K, "metrics": best}, out / "best.pt")
        else:
            print(f"  epoch {epoch:3d}  train_loss {np.mean(losses):.4f}", flush=True)

    # final eval + save
    ev = evaluate(head, feat, scene_row, slot, train_scenes, val_scenes, K,
                  args.tau, args.hard_weight, dev)
    metrics = {k: v for k, v in ev.items() if k != "z"}
    metrics.update({"n_scenes": int(N), "K": int(K),
                    "train_scenes": int(len(train_scenes)),
                    "val_scenes": int(len(val_scenes)),
                    "chance_top1": 1.0 / K,
                    "hard_weight": args.hard_weight, "tau": args.tau})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    torch.save({"model": head.state_dict(), "args": vars(args), "K": K,
                "metrics": metrics}, out / "final.pt")
    # t-SNE of val head embeddings, colored by slot
    try:
        from sklearn.manifold import TSNE
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        z = ev["z"]
        val_mask = np.isin(scene_row.reshape(-1, K)[:, 0], val_scenes)
        zv = z[val_mask].reshape(-1, z.shape[-1])
        sl = np.tile(np.arange(K), len(zv) // K)
        emb = TSNE(n_components=2, perplexity=30, init="pca",
                   random_state=0, max_iter=750).fit_transform(zv)
        fig, ax = plt.subplots(figsize=(6, 5), facecolor="white")
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=sl, cmap="tab10", s=8, alpha=0.7)
        ax.set_title(f"CLIP+head val embeddings · retrieval top1={metrics['retrieval_top1']:.3f}")
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(sc, ax=ax, fraction=0.046).set_label("PSF slot")
        fig.tight_layout()
        fig.savefig(out / "tsne.png", dpi=150, bbox_inches="tight")
    except Exception as exc:
        print("tsne skipped:", exc)
    print(json.dumps(metrics, indent=2))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

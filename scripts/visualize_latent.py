#!/usr/bin/env python3
"""t-SNE of VAE latents, coloured by PSF family, depth and thickness."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from data import PSFCollate, PSFPairDataset, SplitConfig, build_splits  # noqa: E402
from models import build_model  # noqa: E402


def collect(checkpoint: Path, limit: int, device: str):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    domains = [d.strip() for d in a["domains"].split(",") if d.strip()]
    cfg = SplitConfig(domain=domains, test_fraction=a["test_fraction"],
                      seed=a["seed"], psf_group=a["psf_group"])
    splits = build_splits(a["corpus"], a["psf"], cfg)
    test_images = splits[1].iloc[:limit]
    ds = PSFPairDataset(test_images, splits[3], a["corpus"], a["psf"],
                        train=False, seed=a["seed"])
    loader = DataLoader(ds, batch_size=64, shuffle=False,
                        collate_fn=PSFCollate(device))
    model = build_model(a).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    mus, family, z, thick = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["x"], batch["meta"])
            mu = out[1]
            mus.append(mu.cpu())
            family.extend(batch["psf_family"])
            z.extend(batch["psf_z"])
            thick.extend(batch["psf_thickness"])
    return (torch.cat(mus).numpy(), np.array(family), np.array(z),
            np.array(thick), checkpoint.parent.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", required=True,
                    help="comma-separated checkpoint paths")
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="docs/assets/psf_vae_latent_tsne.png")
    args = ap.parse_args()

    paths = [Path(p.strip()) for p in args.checkpoints.split(",") if p.strip()]
    rows = [collect(p, args.limit, args.device) for p in paths]
    fig, axes = plt.subplots(len(rows), 3, figsize=(15, 4.5 * len(rows)),
                             facecolor="white", squeeze=False)
    families = sorted(set().union(*[set(r[1]) for r in rows]))
    cmap = plt.get_cmap("tab10")
    colors = {f: cmap(i % 10) for i, f in enumerate(families)}

    for r, (mu, family, z, thick, name) in enumerate(rows):
        X = StandardScaler().fit_transform(mu)
        emb = TSNE(n_components=2, perplexity=30, init="pca",
                   learning_rate="auto", random_state=0,
                   max_iter=750).fit_transform(X)
        for f in families:
            m = family == f
            if m.any():
                axes[r, 0].scatter(emb[m, 0], emb[m, 1], s=8, alpha=0.75,
                                   c=[colors[f]], label=f)
        axes[r, 0].set_title(f"{name} · family")
        axes[r, 0].legend(fontsize=7, markerscale=2, loc="best")
        sc = axes[r, 1].scatter(emb[:, 0], emb[:, 1], s=8, alpha=0.8, c=z,
                                cmap="viridis")
        axes[r, 1].set_title(f"{name} · z (µm)")
        plt.colorbar(sc, ax=axes[r, 1], fraction=0.046)
        sc = axes[r, 2].scatter(emb[:, 0], emb[:, 1], s=8, alpha=0.8, c=thick,
                                cmap="plasma")
        axes[r, 2].set_title(f"{name} · thickness (µm)")
        plt.colorbar(sc, ax=axes[r, 2], fraction=0.046)
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(alpha=0.2)
    fig.tight_layout()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

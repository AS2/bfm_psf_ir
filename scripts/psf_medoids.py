#!/usr/bin/env python3
"""k-medoids atlas: typical (representative) PSFs, not extremes.

FPS picks the most extreme PSFs.  k-medoids instead partitions the dataset
into k clusters and shows the point closest to each cluster centre, so the
selection is balanced and representative.

Outputs:
  medoids_k<K>.csv
  fig/medoids_atlas_k<K>.png
  fig/medoids_nn_k<K>.png
  fig/medoids_compare_k<K>.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".scratch/psf_diversity"
SHORT = {"astigmatism": "astig", "coma": "coma", "defocus": "defoc",
         "mixed_all": "mixAll", "mixed_low": "mixLow", "none": "none",
         "spherical": "spher", "trefoil": "tref"}


def short_family(name: str) -> str:
    return SHORT.get(name, name[:6])


def psf_panel(ax, psf, title, vmin, vmax, crop=81):
    from matplotlib.colors import LogNorm
    c = psf.shape[0] // 2
    h = crop // 2
    img = psf[c - h:c + h + 1, c - h:c + h + 1]
    ax.imshow(img, cmap="inferno", norm=LogNorm(vmin=vmin, vmax=vmax),
              interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=5.5, pad=1.5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--knn", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "fig").mkdir(parents=True, exist_ok=True)

    Z = np.load(out / "features_kernel_mse_all.npz")["Z"]
    meta = pd.read_parquet(out / "meta_kernel_mse_all.parquet").reset_index(drop=True)
    n = len(Z)

    from sklearn.cluster import MiniBatchKMeans
    from scipy.spatial.distance import cdist

    km = MiniBatchKMeans(n_clusters=args.k, random_state=0, n_init=10,
                         batch_size=4096).fit(Z)
    labels = km.labels_
    centers = km.cluster_centers_
    sizes = np.bincount(labels, minlength=args.k)

    medoids = []
    for c in range(args.k):
        members = np.flatnonzero(labels == c)
        if len(members) == 0:
            continue
        d = cdist(Z[members], centers[c:c + 1]).ravel()
        medoids.append(int(members[int(np.argmin(d))]))
    medoids = np.asarray(medoids)
    # sort by cluster size: most typical first
    order = np.argsort(sizes[labels[medoids]])[::-1]
    medoids = medoids[order]
    sizes_sorted = sizes[labels[medoids]]

    # Voronoi under the medoids themselves (not the k-means centres)
    Dm = cdist(Z[medoids], Z)
    assign = Dm.argmin(0)
    cell = np.bincount(assign, minlength=len(medoids))
    dmin = Dm.min(0)

    psfs = np.load(ROOT / "data/processed/psf_micro_grid_10k/psfs.npy",
                   mmap_mode="r")[:, 0, 0]

    rows = []
    for rank, (m, csize) in enumerate(zip(medoids, sizes_sorted)):
        mm = meta.iloc[m]
        members = np.flatnonzero(assign == rank)
        rows.append(dict(
            rank=rank, index=int(m), cluster_size=int(csize),
            voronoi_size=int(cell[rank]),
            mean_dist_to_medoid=float(dmin[assign == rank].mean()),
            max_dist_to_medoid=float(dmin[assign == rank].max()),
            family=mm.grid_family, severity=float(mm.grid_severity),
            sign=float(mm.grid_sign), objective=mm.objective,
            na=float(mm.na), z_um=float(mm.z_um),
            depth_bin=int(mm.depth_bin), mode=mm.imaging_mode,
            pinhole_au=float(mm.pinhole_au) if pd.notna(mm.pinhole_au) else np.nan,
            rms_rad=float(mm.rms_rad), strehl=float(mm.strehl_zernike),
            airy_px=float(0.61 * mm.wavelength_nm / mm.na / mm.pixel_nm),
            pixel_nm=float(mm.pixel_nm),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(out / f"medoids_k{args.k}.csv", index=False)
    print(df[["rank", "index", "cluster_size", "family", "severity",
              "objective", "z_um", "mode", "rms_rad"]].to_string(index=False))
    print("\ncell sizes:", df.voronoi_size.describe().round(1).to_dict())
    print("coverage radius (max dist to medoid):", round(float(dmin.max()), 4))
    print("family:", df.family.value_counts().to_dict())
    print("mode:", df["mode"].value_counts().to_dict())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---- atlas -----------------------------------------------------------
    ncol = 8
    nrow = int(np.ceil(len(medoids) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.0 * ncol, 2.1 * nrow),
                             facecolor="white")
    axes = np.atleast_2d(axes)
    vmax = float(np.percentile([psfs[m].max() for m in medoids], 95))
    vmin = vmax * 1e-4
    for k, (m, csize) in enumerate(zip(medoids, sizes_sorted)):
        r, c = divmod(k, ncol)
        mm = meta.iloc[m]
        ttl = (f"#{k} {short_family(mm.grid_family)} s={mm.grid_severity:.2f}\n"
               f"{mm.objective} z={mm.z_um:.0f} "
               f"{'conf' if mm.imaging_mode == 'confocal' else 'wide'}\n"
               f"n={int(csize)}")
        psf_panel(axes[r, c], np.asarray(psfs[m]), ttl, vmin, vmax)
    for k in range(len(medoids), nrow * ncol):
        r, c = divmod(k, ncol)
        axes[r, c].axis("off")
    fig.suptitle(f"Typical PSFs · k-medoids, K={len(medoids)} · sorted by cluster size",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "fig" / f"medoids_atlas_k{args.k}.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # ---- medoid + nearest neighbours ------------------------------------
    nrow = min(12, len(medoids))
    ncol = 1 + args.knn
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.45 * ncol, 1.55 * nrow),
                             facecolor="white")
    axes = np.atleast_2d(axes)
    for k in range(nrow):
        m = medoids[k]
        d = cdist(Z[m:m + 1], Z).ravel()
        nn = np.argsort(d)[:ncol]
        for q, b in enumerate(nn):
            mm = meta.iloc[b]
            ttl = ("MEDOID\n" if q == 0 else "") + \
                  f"{short_family(mm.grid_family)} {mm.grid_severity:.2f}\n" + \
                  (f"{d[b]:.4f}" if q else f"n={int(sizes_sorted[k])}")
            psf_panel(axes[k, q], np.asarray(psfs[b]), ttl, vmin, vmax)
            if q == 0:
                for s in axes[k, q].spines.values():
                    s.set_edgecolor("lime"); s.set_linewidth(2)
    fig.suptitle(f"k-medoids (green) and {args.knn} nearest neighbours · kernel MSE",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig" / f"medoids_nn_k{args.k}.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # ---- comparison with FPS --------------------------------------------
    # coverage of the top-N medoids (by cluster size) vs FPS coverage curve
    fps_stats = json.loads((out / "stats_kernel_mse_all.json").read_text())
    fps_curve = fps_stats["coverage_curve"]
    ns = np.arange(1, len(medoids) + 1)
    med_curve = []
    for q in ns:
        med_curve.append(float(cdist(Z[medoids[:q]], Z).min(0).max()))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="white")
    ax[0].plot(np.arange(1, len(fps_curve) + 1), fps_curve, label="FPS (extremes)",
               color="tab:orange")
    ax[0].plot(ns, med_curve, label="k-medoids (typical)", color="tab:blue")
    ax[0].set_xlabel("number of anchors")
    ax[0].set_ylabel("coverage radius (max dist to nearest anchor)")
    ax[0].set_title("coverage: extremes win, medoids are balanced")
    ax[0].legend(frameon=False); ax[0].grid(alpha=0.2)
    ax[1].bar(["FPS", "k-medoids"],
              [fps_stats["fps_radius"], round(float(dmin.max()), 4)],
              color=["tab:orange", "tab:blue"])
    ax[1].set_ylabel("coverage radius at 64 anchors")
    ax[1].set_title("worst-case coverage at N=64")
    ax[1].grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig" / f"medoids_compare_k{args.k}.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {out / f'medoids_k{args.k}.csv'}")
    print(f"saved {out / 'fig' / f'medoids_atlas_k{args.k}.png'}")
    print(f"saved {out / 'fig' / f'medoids_nn_k{args.k}.png'}")
    print(f"saved {out / 'fig' / f'medoids_compare_k{args.k}.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""How rare are "unusual" PSFs in the 10k grid?

Measures:
  * distance of every PSF to the dataset mean (the collapse target);
  * share of total variance carried by the top q% most unusual PSFs;
  * k-means cluster-size entropy / effective number of types;
  * radial "ringiness" (prominence of the first radial maxima);
  * distance to the nearest FPS anchor (coverage).

Outputs .scratch/psf_diversity/rarity.json and fig/rarity.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".scratch/psf_diversity"
N = 161
C = 80


def radial_profiles(psfs, chunk: int = 500):
    yy, xx = np.mgrid[0:N, 0:N]
    r = np.sqrt((yy - C) ** 2 + (xx - C) ** 2)
    rbin = r.astype(int)
    n_r = 81
    cnt = np.bincount(rbin.ravel(), minlength=n_r + 1)[:n_r + 1]
    idx_by_r = [np.flatnonzero(rbin.ravel() == k) for k in range(n_r + 1)]
    out = np.empty((len(psfs), n_r + 1), dtype=np.float32)
    for start in range(0, len(psfs), chunk):
        stop = min(start + chunk, len(psfs))
        P = np.asarray(psfs[start:stop], dtype=np.float32)
        m = stop - start
        flat = P.reshape(m, -1)
        acc = np.empty((m, n_r + 1), dtype=np.float32)
        for k, idx in enumerate(idx_by_r):
            acc[:, k] = flat[:, idx].sum(1)
        out[start:stop] = acc / cnt[None, :].astype(np.float32)
    return out


def ring_score(profiles: np.ndarray) -> np.ndarray:
    """Max prominence of radial maxima in r=2..20, relative to the peak."""
    from scipy.signal import find_peaks

    scores = np.zeros(len(profiles), dtype=np.float32)
    for i, p in enumerate(profiles):
        p = p / max(p[0], 1e-12)
        pk, props = find_peaks(p[2:21], prominence=1e-4)
        if len(pk):
            scores[i] = float(np.max(props["prominences"]))
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--psf-dir",
                    default=str(ROOT / "data/processed/psf_micro_grid_10k"))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "fig").mkdir(parents=True, exist_ok=True)

    stats = pd.read_parquet(out / "shape_stats.parquet")
    Z = np.load(out / "features_kernel_mse_all.npz")["Z"]
    n = len(Z)
    mean = Z.mean(axis=0)
    dmean = np.sqrt(((Z - mean) ** 2).sum(axis=1))  # distance to the mean PSF
    order = np.argsort(dmean)[::-1]
    total = float((dmean ** 2).sum())

    fracs = {}
    for q in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
        k = max(1, int(round(q * n)))
        fracs[f"top_{int(q*100)}pct_variance_share"] = float(
            (dmean[order[:k]] ** 2).sum() / total)

    thresholds = {}
    for t in (0.05, 0.10, 0.20, 0.30, 0.50):
        thresholds[f"frac_within_{t}"] = float((dmean <= t).mean())

    # ---- cluster-size entropy -------------------------------------------
    from sklearn.cluster import MiniBatchKMeans

    clusters = {}
    for k in (50, 100, 200):
        km = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=3,
                             batch_size=4096).fit(Z)
        sizes = np.bincount(km.labels_, minlength=k)
        p = sizes / sizes.sum()
        p = p[p > 0]
        ent = float(-(p * np.log(p)).sum())
        clusters[f"k{k}"] = {
            "effective_types": float(np.exp(ent)),
            "frac_clusters_lt_1pct": float((p < 0.01).mean()),
            "mass_top10_clusters": float(np.sort(p)[::-1][:10].sum()),
            "clusters_to_cover_90pct": int(
                np.searchsorted(np.cumsum(np.sort(p)[::-1]), 0.90) + 1),
        }

    # ---- ringiness -------------------------------------------------------
    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    prof = radial_profiles(psfs)
    rs = ring_score(prof)
    stats["ring_score"] = rs
    ring = {
        "ring_gt_1pct": float((rs > 0.01).mean()),
        "ring_gt_2pct": float((rs > 0.02).mean()),
        "ring_gt_5pct": float((rs > 0.05).mean()),
        "ring_gt_10pct": float((rs > 0.10).mean()),
    }
    ring_by_mode = stats.assign(ring=rs).groupby("imaging_mode")["ring"].mean().to_dict()
    ring_by_family = stats.assign(ring=rs).groupby("grid_family")["ring"].mean().to_dict()

    # ---- distance to nearest anchor -------------------------------------
    assign = pd.read_csv(out / "assignments_kernel_mse_all.csv")
    cov = assign["dist"].to_numpy()
    coverage = {
        "frac_le_0.05": float((cov <= 0.05).mean()),
        "frac_le_0.10": float((cov <= 0.10).mean()),
        "frac_gt_0.15": float((cov > 0.15).mean()),
        "frac_gt_0.20": float((cov > 0.20).mean()),
    }

    res = {
        "n": n,
        "mean_psf_distance": {
            "median": float(np.median(dmean)),
            "p90": float(np.percentile(dmean, 90)),
            "p99": float(np.percentile(dmean, 99)),
            "max": float(dmean.max()),
        },
        "variance_share": fracs,
        "within_mean": thresholds,
        "clusters": clusters,
        "ringiness": ring,
        "ringiness_by_mode": {k: float(v) for k, v in ring_by_mode.items()},
        "ringiness_by_family": {k: float(v) for k, v in ring_by_family.items()},
        "coverage": coverage,
        "top_unusual": [
            {"index": int(i), "d_mean": float(dmean[i]),
             "family": stats.iloc[i].grid_family,
             "severity": float(stats.iloc[i].grid_severity),
             "objective": stats.iloc[i].objective,
             "z_um": float(stats.iloc[i].z_um),
             "mode": stats.iloc[i].imaging_mode,
             "r99": float(stats.iloc[i].r99),
             "anisotropy": float(stats.iloc[i].anisotropy)}
            for i in order[:20]
        ],
    }
    (out / "rarity.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    # ---- plot ------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(13, 9), facecolor="white")
    ax[0, 0].hist(dmean, bins=80, color="steelblue")
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xlabel("distance to mean PSF (RMSE)")
    ax[0, 0].set_ylabel("count (log)")
    ax[0, 0].set_title("how far is a PSF from the collapse target?")
    ax[0, 0].axvline(np.median(dmean), color="k", ls="--", lw=0.8,
                     label=f"median {np.median(dmean):.3f}")
    ax[0, 0].legend(frameon=False)

    qs = np.arange(1, n + 1) / n
    cum = np.cumsum(dmean[order] ** 2) / total
    ax[0, 1].plot(qs * 100, cum * 100, color="darkorange")
    ax[0, 1].plot([0, 100], [0, 100], "k--", lw=0.6)
    for q in (2, 5, 10, 20):
        k = int(round(q / 100 * n))
        ax[0, 1].scatter([q], [cum[k - 1] * 100], s=25, color="k", zorder=3)
        ax[0, 1].annotate(f"top {q}% -> {cum[k-1]*100:.0f}% var",
                          (q, cum[k - 1] * 100), fontsize=7,
                          xytext=(5, -10), textcoords="offset points")
    ax[0, 1].set_xlabel("most unusual PSFs, % of dataset")
    ax[0, 1].set_ylabel("share of total squared distance, %")
    ax[0, 1].set_title("rare PSFs carry a disproportionate variance share")
    ax[0, 1].grid(alpha=0.2)

    sizes = np.bincount(MiniBatchKMeans(
        n_clusters=100, random_state=0, n_init=3,
        batch_size=4096).fit_predict(Z), minlength=100)
    ax[1, 0].hist(sizes, bins=40, color="seagreen")
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_xlabel("cluster size (k-means K=100)")
    ax[1, 0].set_ylabel("count (log)")
    ax[1, 0].set_title(
        f"effective types: {clusters['k100']['effective_types']:.1f}; "
        f"{clusters['k100']['clusters_to_cover_90pct']} clusters cover 90%")
    ax[1, 0].grid(alpha=0.2)

    for fam in ("astigmatism", "coma", "spherical", "defocus", "none"):
        m = stats.grid_family == fam
        ax[1, 1].hist(rs[m], bins=40, histtype="step", lw=1.5, label=fam)
    ax[1, 1].set_yscale("log")
    ax[1, 1].set_xlabel("ring score (max radial peak prominence / peak)")
    ax[1, 1].set_ylabel("count (log)")
    ax[1, 1].set_title("ringiness by family")
    ax[1, 1].legend(frameon=False, fontsize=7)
    ax[1, 1].grid(alpha=0.2)
    fig.suptitle("Rarity of unusual PSF shapes in the 10k grid", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "fig/rarity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    stats.to_parquet(out / "shape_stats.parquet", index=False)
    print(f"\nsaved {out / 'rarity.json'}")
    print(f"saved {out / 'fig/rarity.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

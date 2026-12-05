#!/usr/bin/env python3
"""Tail and asymmetry statistics for the 10k PSF grid.

Answers a simple question: do we actually have PSFs with large tails and
strong asymmetries (astigmatism/coma), and who are they?

Metrics per PSF h (normalized, 161x161, centre at (80,80)):
  r50/r90/r99   radius containing 50/90/99% of the energy (px)
  tail20/tail40 fraction of energy outside r=20/40 px
  rms_radius    sqrt(<r^2>) (px)
  anisotropy    sqrt(lambda_min/lambda_max) of the second-moment matrix,
                1 = isotropic, ->0 = elongated
  centroid_offset distance of the centroid from the grid centre (px)
  sector_cv     coefficient of variation of energy in 8 angular sectors
                within r<15 px (azimuthal asymmetry)

Outputs (default .scratch/psf_diversity/):
  shape_stats.parquet
  fig/tails_diagnostics.png   -- r99 vs z, anisotropy by family, radial profiles
  fig/tails_gallery.png       -- big-tail PSFs and most anisotropic PSFs
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PSF_DIR = ROOT / "data/processed/psf_micro_grid_10k"
OUT = ROOT / ".scratch/psf_diversity"
N = 161
C = 80


def compute(psf_dir: Path, chunk: int = 500) -> pd.DataFrame:
    psfs = np.load(psf_dir / "psfs.npy", mmap_mode="r")[:, 0, 0]
    meta = pd.read_parquet(psf_dir / "metadata.parquet")
    n = len(psfs)
    yy, xx = np.mgrid[0:N, 0:N]
    rr = np.sqrt((yy - C) ** 2 + (xx - C) ** 2)
    rint = rr.astype(int)
    order = np.argsort(rint.ravel())
    rs = rint.ravel()[order]
    rmax = int(rint.max()) + 1

    out = {k: np.empty(n, np.float32) for k in
           ("r50", "r90", "r99", "tail10", "tail20", "tail40", "rms_radius",
            "anisotropy", "centroid_offset", "sector_cv", "peak_fraction")}
    ang = np.arctan2(yy - C, xx - C)
    sec = ((ang + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    sec_masks = [sec == k for k in range(8)]
    ring15 = rr < 15

    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        P = np.asarray(psfs[start:stop], dtype=np.float32)
        m = stop - start
        tot = P.sum(axis=(1, 2))
        Pf = P.reshape(m, -1)[:, order]
        c = np.cumsum(Pf, axis=1)
        c /= c[:, -1:]
        for q, name in ((0.50, "r50"), (0.90, "r90"), (0.99, "r99")):
            idx = np.clip((c < q).sum(axis=1), 0, len(rs) - 1)
            out[name][start:stop] = rs[idx]
        out["tail10"][start:stop] = P[:, rr > 10].sum(1) / tot
        out["tail20"][start:stop] = P[:, rr > 20].sum(1) / tot
        out["tail40"][start:stop] = P[:, rr > 40].sum(1) / tot
        out["peak_fraction"][start:stop] = P.max(axis=(1, 2))

        cy = (P * yy).sum(axis=(1, 2)) / tot
        cx = (P * xx).sum(axis=(1, 2)) / tot
        mxx = (P * (xx - cx[:, None, None]) ** 2).sum(axis=(1, 2)) / tot
        myy = (P * (yy - cy[:, None, None]) ** 2).sum(axis=(1, 2)) / tot
        mxy = (P * (xx - cx[:, None, None]) * (yy - cy[:, None, None])).sum(axis=(1, 2)) / tot
        tr = mxx + myy
        det = mxx * myy - mxy ** 2
        disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
        l1 = tr / 2 + disc
        l2 = tr / 2 - disc
        out["rms_radius"][start:stop] = np.sqrt(np.maximum(tr, 0))
        out["anisotropy"][start:stop] = np.sqrt(np.maximum(l2, 0) / np.maximum(l1, 1e-12))
        out["centroid_offset"][start:stop] = np.sqrt((cx - C) ** 2 + (cy - C) ** 2)
        sec_e = np.stack([P[:, sm].sum(1) for sm in sec_masks], axis=1)
        out["sector_cv"][start:stop] = sec_e.std(1) / np.maximum(sec_e.mean(1), 1e-12)

    df = meta.copy()
    for k, v in out.items():
        df[k] = v
    return df


def profiles(psfs, idx, n_r=80):
    yy, xx = np.mgrid[0:N, 0:N]
    rr = np.sqrt((yy - C) ** 2 + (xx - C) ** 2).astype(int)
    bins = np.arange(n_r + 1)
    prof = []
    for i in idx:
        h = np.asarray(psfs[i], dtype=np.float64)
        p = np.bincount(rr.ravel(), weights=h.ravel(), minlength=n_r + 1)[:n_r + 1]
        cnt = np.bincount(rr.ravel(), minlength=n_r + 1)[:n_r + 1]
        prof.append(p / np.maximum(cnt, 1))
    return np.stack(prof)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--psf-dir", default=str(PSF_DIR))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "fig").mkdir(parents=True, exist_ok=True)

    df = compute(Path(args.psf_dir))
    df.to_parquet(out / "shape_stats.parquet", index=False)
    print(df[["r50", "r90", "r99", "tail20", "tail40", "anisotropy",
              "centroid_offset", "sector_cv"]].describe().round(3).to_string())
    print("\ncounts:")
    print("  r99>60 px:      ", int((df.r99 > 60).sum()))
    print("  tail20>0.20:    ", int((df.tail20 > 0.20).sum()))
    print("  aniso<0.80:     ", int((df.anisotropy < 0.80).sum()))
    print("  aniso<0.80 & confocal:", int(((df.anisotropy < 0.80) & (df.imaging_mode == "confocal")).sum()))
    print("\nby mode:")
    print(df.groupby("imaging_mode")[["r99", "tail20", "anisotropy"]].mean().round(3).to_string())
    print("\nby family (mean):")
    print(df.groupby("grid_family")[["r99", "tail20", "anisotropy", "centroid_offset", "sector_cv"]].mean().round(3).to_string())

    # ---- diagnostics -----------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), facecolor="white")
    for mode, color in (("widefield", "tab:blue"), ("confocal", "tab:red")):
        m = df.imaging_mode == mode
        ax[0, 0].scatter(df.z_um[m], df.r99[m], s=3, alpha=0.35,
                         c=color, label=mode, rasterized=True)
    ax[0, 0].set_xlabel("z (µm)"); ax[0, 0].set_ylabel("r99 (px)")
    ax[0, 0].set_title("tail extent vs depth")
    ax[0, 0].legend(frameon=False, markerscale=3); ax[0, 0].grid(alpha=0.2)

    fams = ["none", "defocus", "astigmatism", "coma", "trefoil",
            "spherical", "mixed_low", "mixed_all"]
    data = [df.loc[(df.grid_family == f) & (df.grid_severity == 1.25), "anisotropy"]
            for f in fams]
    bp = ax[0, 1].boxplot(data, labels=fams, patch_artist=True, showfliers=False)
    for b in bp["boxes"]:
        b.set_facecolor("lightsteelblue")
    ax[0, 1].set_title("anisotropy at severity 1.25 (1 = round)")
    ax[0, 1].tick_params(axis="x", rotation=35, labelsize=8)
    ax[0, 1].grid(alpha=0.2, axis="y")

    # radial profiles for six representative PSFs
    picks = {}
    def first(mask):
        idx = df.index[mask]
        return int(idx[0]) if len(idx) else None
    picks["none, z=0, wide"] = first((df.grid_family == "none") & (df.z_um == 0) & (df.imaging_mode == "widefield"))
    picks["astig 1.25, conf"] = first((df.grid_family == "astigmatism") & (df.grid_severity == 1.25) & (df.imaging_mode == "confocal"))
    picks["coma 1.25, conf"] = first((df.grid_family == "coma") & (df.grid_severity == 1.25) & (df.imaging_mode == "confocal"))
    picks["spher 1.25, wide"] = first((df.grid_family == "spherical") & (df.grid_severity == 1.25) & (df.imaging_mode == "widefield"))
    picks["defocus z=35, wide"] = first((df.z_um > 34) & (df.imaging_mode == "widefield"))
    picks["defocus z=29, conf"] = first((df.z_um > 28) & (df.imaging_mode == "confocal"))
    idxs = [i for i in picks.values() if i is not None]
    labels = [k for k, i in picks.items() if i is not None]
    prof = profiles(psfs, idxs)
    r = np.arange(prof.shape[1])
    for p, lab in zip(prof, labels):
        ax[1, 0].semilogy(r + 1e-1, p + 1e-12, lw=1.5, label=lab)
    ax[1, 0].set_xlabel("radius (px)"); ax[1, 0].set_ylabel("radially averaged PSF")
    ax[1, 0].set_title("radial profiles: tails vs compact core")
    ax[1, 0].legend(frameon=False, fontsize=7); ax[1, 0].grid(alpha=0.2)
    ax[1, 0].set_xlim(0, 80); ax[1, 0].set_ylim(1e-9, None)

    ax[1, 1].hist(df.loc[df.grid_family == "astigmatism", "anisotropy"],
                  bins=60, alpha=0.7, label="astigmatism", color="tab:orange")
    ax[1, 1].hist(df.loc[df.grid_family != "astigmatism", "anisotropy"],
                  bins=60, alpha=0.5, label="other families", color="tab:gray")
    ax[1, 1].set_xlabel("anisotropy"); ax[1, 1].set_ylabel("count")
    ax[1, 1].set_title("astigmatism is the asymmetric population")
    ax[1, 1].legend(frameon=False); ax[1, 1].grid(alpha=0.2)
    fig.suptitle("PSF tails and asymmetry in the 10k grid", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "fig/tails_diagnostics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- gallery ---------------------------------------------------------
    top_tail = df.nlargest(8, "tail20").index.to_numpy()
    top_asym = df.nsmallest(8, "anisotropy").index.to_numpy()
    fig, axes = plt.subplots(2, 8, figsize=(20, 5.6), facecolor="white")
    for row, idxs2, kind in ((0, top_tail, "TAILS (tail20)"),
                             (1, top_asym, "ASYMMETRY (1/aniso)")):
        for col, i in enumerate(idxs2):
            h = np.asarray(psfs[i], dtype=np.float32)
            vmax = max(float(h.max()), 1e-9)
            logh = np.log10(h + vmax * 1e-6)
            axes[row, col].imshow(logh, cmap="inferno",
                                  vmin=np.log10(vmax) - 5, vmax=np.log10(vmax))
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            m = df.loc[i]
            axes[row, col].set_title(
                f"{kind.split()[0]} #{i}\n{m.grid_family} s={m.grid_severity:.2f}\n"
                f"{m.objective} z={m.z_um:.0f} {m.imaging_mode[:4]}\n"
                f"r99={m.r99:.0f}px aniso={m.anisotropy:.2f}",
                fontsize=6.5)
    fig.suptitle("Big-tail PSFs are mostly widefield high-z defocus; "
                 "strong asymmetry is astigmatism/coma", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig/tails_gallery.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {out / 'shape_stats.parquet'}")
    print(f"saved {out / 'fig/tails_diagnostics.png'}")
    print(f"saved {out / 'fig/tails_gallery.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

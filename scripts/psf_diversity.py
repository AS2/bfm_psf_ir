#!/usr/bin/env python3
"""PSF diversity atlas: functional distances, farthest-point anchors, kNN graph.

Idea
----
A PSF is not interesting by itself but by how it changes an image.  For a PSF
``h`` and a clean image ``x`` the observation is ``y = h * x``.  For two PSFs
the expected squared difference of their effects is

    E_x || h_i*x - h_j*x ||^2 = sum_w S_x(w) |H_i(w) - H_j(w)|^2 ,

where ``S_x`` is the mean power spectrum of the probe images and ``H = DFT(h)``.
With unit-variance probes this is exactly the per-pixel MSE (RMSE^2) of the
difference image.  So the "difference of influence" is a frequency-weighted
L2 distance between OTFs and can be computed without convolving every image.

With ``weight = S_x(w) * |w|^beta`` we get a family of metrics:

    beta   name   meaning
    0      mse    plain image MSE (natural-image spectrum)
    1      grad   gradient/detail-weighted MSE (default)
    2      lap    Laplacian-weighted MSE

Two spaces are supported:

    kernel  the PSF exactly as stored (what the network / deconvolution sees);
            dominated by sampling scale and defocus.
    shape   PSFs resampled to a common Airy radius (pixel-factor scale
            removed); reveals the aberration manifold.

Selection
---------
Farthest-point sampling (FPS) = greedy k-center: start from the point farthest
from the mean, then repeatedly add the point with the largest distance to the
already selected set.  This maximises the minimum pairwise distance (2-approx
of k-center) and gives the "N most diverse" PSFs.  For every anchor we also
report its k nearest neighbours and its Voronoi cell (which PSFs it covers).

Also computed: k-medoids (representative anchors), outlier score (distance to
the k-th neighbour), symmetric kNN graph, connected components, Louvain
communities and their association with metadata.

Usage
-----
    python scripts/psf_diversity.py features --space kernel --metric grad
    python scripts/psf_diversity.py analyze  --space kernel --metric grad \
        --n-anchors 64 --knn 12
    python scripts/psf_diversity.py all --space shape --metric grad

Outputs go to ``.scratch/psf_diversity`` by default.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PSF = ROOT / "data/processed/psf_micro_grid_10k"
DEFAULT_CORPUS = ROOT / "data/processed/image_corpus_256"
DEFAULT_OUT = ROOT / ".scratch/psf_diversity"

PSF_N = 161
TARGET_AIRY_PX = 3.38
SHORT = {"astigmatism": "astig", "coma": "coma", "defocus": "defoc",
         "mixed_all": "mixAll", "mixed_low": "mixLow", "none": "none",
         "spherical": "spher", "trefoil": "tref"}


def short_family(name: str) -> str:
    return SHORT.get(name, name[:6])  # median 0.61*lambda/(NA*pixel_nm) in this corpus


# ---------------------------------------------------------------------------
# data / spectra
# ---------------------------------------------------------------------------
def load_meta(psf_dir: Path, subset: str,
              where: str | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    meta = pd.read_parquet(psf_dir / "metadata.parquet")
    if subset == "all":
        idx = np.arange(len(meta))
    elif subset == "depth0":
        idx = np.flatnonzero(meta["depth_bin"].to_numpy() == 0)
    elif subset == "wf":
        idx = np.flatnonzero(meta["imaging_mode"].to_numpy() == "widefield")
    elif subset == "wf_depth0":
        idx = np.flatnonzero((meta["depth_bin"].to_numpy() == 0)
                             & (meta["imaging_mode"].to_numpy() == "widefield"))
    else:
        raise ValueError(f"unknown subset {subset!r}")
    if where:
        keep = meta.iloc[idx].eval(where).to_numpy()
        idx = idx[keep]
    return meta.iloc[idx].reset_index(drop=True), idx


def auto_tag(args: argparse.Namespace) -> str:
    if args.tag:
        return args.tag
    base = f"{args.space}_{args.metric}_{args.subset}"
    if getattr(args, "where", None):
        import hashlib
        base += "_" + hashlib.md5(args.where.encode()).hexdigest()[:8]
    return base


def load_probe_images(corpus: Path, n_per_domain: int = 24) -> np.ndarray:
    from PIL import Image

    imgs: list[np.ndarray] = []
    for domain in ("natural", "medical"):
        files = sorted((corpus / domain).glob("*.png"))
        if not files:
            continue
        # deterministic spread over the domain, keep non-flat images
        take = np.linspace(0, len(files) - 1, n_per_domain).astype(int)
        for k in take:
            a = np.asarray(Image.open(files[k]).convert("L"), dtype=np.float32)
            if a.size == 0:
                continue
            a = a - a.mean()
            sd = a.std()
            if sd < 3.0:
                continue
            imgs.append(a / sd)
    if not imgs:
        raise RuntimeError(f"no probe images found under {corpus}")
    return np.stack(imgs).astype(np.float32)


def probe_power_spectrum(probes: np.ndarray) -> np.ndarray:
    """Mean power spectrum sampled on the 161-grid rfft frequencies."""
    X = np.fft.rfft2(probes, axes=(-2, -1))
    S256 = (np.abs(X) ** 2).mean(axis=0)
    fy = np.fft.fftfreq(PSF_N)
    fx = np.fft.rfftfreq(PSF_N)
    iy = np.mod(np.round(fy * 256).astype(int), 256)
    ix = np.round(fx * 256).astype(int)
    S = S256[np.ix_(iy, ix)].astype(np.float64)
    # normalise so that sum(S)/N^2 == 1: with unit-variance probes d^2 is MSE
    S *= PSF_N * PSF_N / S.sum()
    return S


def metric_weights(S: np.ndarray, beta: float, step: int = 2) -> np.ndarray:
    fy = np.fft.fftfreq(PSF_N)
    fx = np.fft.rfftfreq(PSF_N)
    R = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    W = (S / (PSF_N * PSF_N)) * (R ** beta + 1e-12)
    W = W / W.sum()  # unit total weight -> d is a weighted RMS of |dH|
    Ws = W[::step, ::step] * (step * step)  # quadrature correction
    return Ws.astype(np.float64)


def resample_psf_real(P: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Resample PSFs in real space to a common Airy radius.

    ``scale = target_airy / current_airy``.  Output index ``n`` samples the
    continuous PSF at ``n / scale``, i.e. a larger ``scale`` shrinks the PSF in
    pixels.  Cubic interpolation, clipped to >=0 and renormalised to unit sum.
    """
    from scipy.ndimage import affine_transform

    out = np.empty_like(P)
    centre = (PSF_N - 1) / 2.0
    for i in range(len(P)):
        zoom = 1.0 / scale[i]          # output index -> input index
        off = centre * (1.0 - zoom)
        h = affine_transform(P[i], matrix=zoom * np.eye(2),
                             offset=np.array([off, off]), order=3,
                             mode="constant", cval=0.0,
                             output_shape=(PSF_N, PSF_N))
        np.maximum(h, 0.0, out=h)
        h /= max(float(h.sum()), 1e-12)
        out[i] = h
    return out


def _centroid_shift(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sub-pixel centroid of each PSF in ``H`` (inverse FFT, first moment)."""
    h = np.fft.irfft2(H, s=(PSF_N, PSF_N), axes=(-2, -1))
    h = np.maximum(h, 0.0)
    tot = h.sum(axis=(-2, -1), keepdims=True).clip(min=1e-12)
    yy, xx = np.mgrid[0:PSF_N, 0:PSF_N]
    cy = (h * yy).sum(axis=(-2, -1)) / tot[..., 0, 0]
    cx = (h * xx).sum(axis=(-2, -1)) / tot[..., 0, 0]
    return cy, cx


def apply_centering(H: np.ndarray) -> np.ndarray:
    """Shift each PSF so its centroid sits at the centre of the grid."""
    cy, cx = _centroid_shift(H)
    fy = np.fft.fftfreq(PSF_N)[:, None]
    fx = np.fft.rfftfreq(PSF_N)[None, :]
    phase = np.exp(-2j * np.pi * (fy * cy[:, None, None] + fx * cx[:, None, None]))
    return (H * phase).astype(np.complex64)


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def build_features(psf_dir: Path, meta: pd.DataFrame, idx: np.ndarray,
                   S: np.ndarray, space: str, beta: float,
                   step: int = 2, chunk: int = 256,
                   align_centroid: bool = False,
                   verbose: bool = True) -> np.ndarray:
    psfs = np.load(psf_dir / "psfs.npy", mmap_mode="r")[:, 0, 0]
    n = len(idx)
    Ws = metric_weights(S, beta, step)  # (81, 41)
    dim = Ws.shape[0] * Ws.shape[1] * 2
    F = np.empty((n, dim), dtype=np.float32)
    scale = None
    if space == "shape":
        airy = (0.61 * meta["wavelength_nm"].to_numpy()
                / meta["na"].to_numpy() / meta["pixel_nm"].to_numpy())
        scale = (TARGET_AIRY_PX / airy).astype(np.float64)
    t0 = time.time()
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        chunk_idx = idx[start:stop]
        P = np.asarray(psfs[chunk_idx], dtype=np.float32)
        if space == "shape":
            P = resample_psf_real(P, scale[start:stop])
        H = np.fft.rfft2(P, axes=(-2, -1))
        if space == "shape" and align_centroid:
            H = apply_centering(H)
        Hs = H[:, ::step, ::step]
        Fchunk = Hs * np.sqrt(Ws[None, :, :])
        F[start:stop, :] = np.concatenate(
            [Fchunk.real.reshape(stop - start, -1),
             Fchunk.imag.reshape(stop - start, -1)], axis=1)
        if verbose and (start // chunk) % 4 == 0:
            print(f"  features {stop}/{n}  ({time.time() - t0:.0f}s)", flush=True)
    return F


def pca_embed(F: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.decomposition import PCA

    p = PCA(n_components=n_components, svd_solver="randomized",
            random_state=0, iterated_power=4)
    Z = p.fit_transform(F)
    return Z.astype(np.float32), p.explained_variance_ratio_.astype(np.float32)


def cmd_features(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, idx = load_meta(Path(args.psf_dir), args.subset, args.where)
    if args.limit:
        meta = meta.iloc[:args.limit].reset_index(drop=True)
        idx = idx[:args.limit]
    probes = load_probe_images(Path(args.corpus))
    S = probe_power_spectrum(probes)
    print(f"[features] space={args.space} metric={args.metric} "
          f"subset={args.subset} n={len(idx)} probes={len(probes)}")
    F = build_features(Path(args.psf_dir), meta, idx, S, args.space,
                       BETA[args.metric], align_centroid=args.align_centroid)
    print(f"[features] matrix {F.shape}, {F.nbytes / 1e6:.0f} MB; PCA...")
    n_comp = min(args.n_components, F.shape[0] - 1, F.shape[1])
    Z, evr = pca_embed(F, n_comp)
    print(f"[features] PCA {args.n_components} comps, "
          f"explained {evr.sum():.5f}")
    tag = auto_tag(args)
    np.savez_compressed(out / f"features_{tag}.npz", Z=Z, evr=evr,
                        idx=idx, beta=np.array([BETA[args.metric]]),
                        space=np.array([args.space]),
                        subset=np.array([args.subset]),
                        align_centroid=np.array([args.align_centroid]))
    np.save(out / "probes.npy", probes)
    meta.to_parquet(out / f"meta_{tag}.parquet", index=False)
    print(f"[features] saved {out / f'features_{tag}.npz'}")


# ---------------------------------------------------------------------------
# selection / graph
# ---------------------------------------------------------------------------
def fps_anchors(Z: np.ndarray, n_anchors: int) -> tuple[np.ndarray, np.ndarray]:
    """Farthest-point sampling.  Returns (anchor order, coverage curve)."""
    from scipy.spatial.distance import cdist

    mu = Z.mean(axis=0)
    d0 = ((Z - mu) ** 2).sum(axis=1)
    first = int(np.argmax(d0))
    anchors = [first]
    dmin = cdist(Z[first:first + 1], Z, metric="euclidean").ravel()
    cover = [float(dmin.max())]
    for _ in range(1, n_anchors):
        nxt = int(np.argmax(dmin))
        if dmin[nxt] <= 0:
            break
        anchors.append(nxt)
        d = cdist(Z[nxt:nxt + 1], Z, metric="euclidean").ravel()
        dmin = np.minimum(dmin, d)
        cover.append(float(dmin.max()))
    return np.asarray(anchors, dtype=int), np.asarray(cover)


def kmedoid_anchors(Z: np.ndarray, n_anchors: int, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import MiniBatchKMeans
    from scipy.spatial.distance import cdist

    km = MiniBatchKMeans(n_clusters=n_anchors, random_state=seed,
                         n_init=3, batch_size=2048)
    lab = km.fit_predict(Z)
    anchors = []
    for c in range(n_anchors):
        members = np.flatnonzero(lab == c)
        if len(members) == 0:
            continue
        d = cdist(Z[members], Z[c:c + 1]).ravel()
        anchors.append(int(members[int(np.argmin(d))]))
    return np.asarray(anchors, dtype=int)


def random_coverage(Z: np.ndarray, n_anchors: int, n_draws: int,
                    seed: int = 0) -> np.ndarray:
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_draws):
        a = rng.choice(len(Z), n_anchors, replace=False)
        d = cdist(Z[a], Z).min(axis=0)
        vals.append(float(d.max()))
    return np.asarray(vals)


def build_knn_graph(Z: np.ndarray, k: int):
    from sklearn.neighbors import kneighbors_graph

    A = kneighbors_graph(Z, n_neighbors=k, mode="distance", n_jobs=-1)
    A = A.maximum(A.T)
    return A


def louvain(A, seed: int = 0):
    import networkx as nx

    G = nx.from_scipy_sparse_array(A)
    comms = nx.community.louvain_communities(G, seed=seed, resolution=1.0)
    labels = np.empty(G.number_of_nodes(), dtype=int)
    for c, nodes in enumerate(comms):
        labels[list(nodes)] = c
    q = nx.community.modularity(G, comms)
    return labels, float(q), len(comms)


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
BETA = {"mse": 0.0, "grad": 1.0, "lap": 2.0, "otf": 0.0}


def pair_stats(Z: np.ndarray, meta: pd.DataFrame, n_pairs: int,
               seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(Z)
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    d = np.sqrt(((Z[i] - Z[j]) ** 2).sum(axis=1))
    out: dict[str, float] = {"n_pairs": int(len(d))}
    for key in ("grid_family", "objective", "imaging_mode", "depth_bin"):
        same = meta[key].to_numpy()[i] == meta[key].to_numpy()[j]
        out[f"d_same_{key}"] = float(d[same].mean()) if same.any() else float("nan")
        out[f"d_diff_{key}"] = float(d[~same].mean()) if (~same).any() else float("nan")
    for key in ("z_um", "rms_rad", "na", "pixel_nm"):
        delta = np.abs(meta[key].to_numpy()[i] - meta[key].to_numpy()[j])
        out[f"rho_d_{key}"] = float(pd.Series(d).corr(pd.Series(delta),
                                                      method="spearman"))
    out["d_mean"] = float(d.mean())
    out["d_median"] = float(np.median(d))
    out["d_p90"] = float(np.percentile(d, 90))
    out["d_max"] = float(d.max())
    return out


def analyze_space(args: argparse.Namespace) -> None:
    from scipy.spatial.distance import cdist
    from sklearn.metrics import (adjusted_mutual_info_score, silhouette_score)
    from sklearn.neighbors import NearestNeighbors

    out = Path(args.out)
    tag_in = auto_tag(args)
    f = np.load(out / f"features_{tag_in}.npz", allow_pickle=False)
    Z = f["Z"]
    meta = pd.read_parquet(out / f"meta_{tag_in}.parquet").reset_index(drop=True)
    n = len(Z)
    print(f"[analyze] {tag_in}: n={n} dim={Z.shape[1]} "
          f"evr={f['evr'].sum():.4f}")

    # ---- diversity / selection -------------------------------------------
    t = time.time()
    anchors, cover = fps_anchors(Z, args.n_anchors)
    print(f"[analyze] FPS {len(anchors)} anchors in {time.time() - t:.1f}s, "
          f"radius {cover[-1]:.4f}")
    kmed = kmedoid_anchors(Z, args.n_anchors, seed=args.seed)
    rnd = random_coverage(Z, args.n_anchors, args.random_draws, seed=args.seed)
    print(f"[analyze] random coverage {rnd.mean():.4f} ± {rnd.std():.4f}; "
          f"FPS {cover[-1]:.4f}; k-medoids {cdist(Z[kmed], Z).min(0).max():.4f}")

    # ---- nearest neighbours ---------------------------------------------
    nn = NearestNeighbors(n_neighbors=args.knn + 1, n_jobs=-1).fit(Z)
    dist, ind = nn.kneighbors(Z)
    outlier = dist[:, -1]  # distance to k-th neighbour

    # anchors -> neighbours
    rows = []
    for rank, a in enumerate(anchors):
        d = cdist(Z[a:a + 1], Z).ravel()
        order = np.argsort(d)[:args.knn + 1]
        for r, b in enumerate(order[1:], start=1):
            rows.append(dict(anchor_rank=rank, anchor=int(a), rank=r,
                             neighbour=int(b), distance=float(d[b]),
                             same_family=bool(meta.grid_family[a] == meta.grid_family[b]),
                             same_objective=bool(meta.objective[a] == meta.objective[b]),
                             same_mode=bool(meta.imaging_mode[a] == meta.imaging_mode[b])))
    knn_df = pd.DataFrame(rows)

    # Voronoi assignment
    da = cdist(Z[anchors], Z)
    assign = da.argmin(axis=0)
    cell_dist = da.min(axis=0)
    cell_sizes = np.bincount(assign, minlength=len(anchors))

    # ---- graph -----------------------------------------------------------
    graph_info = {}
    comm = np.full(n, -1, dtype=int)
    degree = np.zeros(n, dtype=int)
    if not args.no_graph:
        t = time.time()
        A = build_knn_graph(Z, args.graph_k)
        degree = np.asarray((A > 0).sum(axis=1)).ravel()
        from scipy.sparse.csgraph import connected_components
        ncomp, comp = connected_components(A, directed=False)
        print(f"[analyze] graph: {A.nnz} edges, {ncomp} components "
              f"({time.time() - t:.0f}s)")
        t = time.time()
        comm, mod, ncomm = louvain(A, seed=args.seed)
        print(f"[analyze] Louvain: {ncomm} communities, modularity {mod:.3f} "
              f"({time.time() - t:.0f}s)")
        graph_info = {"n_edges": int(A.nnz), "n_components": int(ncomp),
                      "modularity": mod, "n_communities": int(ncomm),
                      "largest_component": int(np.bincount(comp).max())}
        for key in ("grid_family", "objective", "imaging_mode", "depth_bin"):
            graph_info[f"ami_comm_{key}"] = float(
                adjusted_mutual_info_score(meta[key].to_numpy(), comm))

    # ---- embedding quality ----------------------------------------------
    emb_quality = {}
    if n > 2000:
        sub = np.random.default_rng(args.seed).choice(n, 2000, replace=False)
    else:
        sub = np.arange(n)
    for key in ("grid_family", "objective", "imaging_mode"):
        try:
            emb_quality[f"silhouette_{key}"] = float(
                silhouette_score(Z[sub, :16], meta[key].to_numpy()[sub]))
        except Exception:
            emb_quality[f"silhouette_{key}"] = float("nan")

    # ---- anchor table ----------------------------------------------------
    arows = []
    for rank, a in enumerate(anchors):
        near = np.argsort(cdist(Z[a:a + 1], Z).ravel())[1]
        m = meta.iloc[a]
        arows.append(dict(
            anchor_rank=rank, index=int(a), fps_radius=float(cover[min(rank, len(cover) - 1)]),
            nn1_index=int(near), nn1_dist=float(np.linalg.norm(Z[a] - Z[near])),
            cell_size=int(cell_sizes[rank]), cell_mean_dist=float(cell_dist[assign == rank].mean()),
            outlier_score=float(outlier[a]), degree=int(degree[a]),
            community=int(comm[a]), family=m.grid_family, severity=float(m.grid_severity),
            sign=float(m.grid_sign), objective=m.objective, na=float(m.na),
            z_um=float(m.z_um), depth_bin=int(m.depth_bin), mode=m.imaging_mode,
            pinhole_au=float(m.pinhole_au) if pd.notna(m.pinhole_au) else np.nan,
            rms_rad=float(m.rms_rad), strehl=float(m.strehl_zernike),
            airy_px=float(0.61 * m.wavelength_nm / m.na / m.pixel_nm),
            pixel_nm=float(m.pixel_nm),
        ))
    anchors_df = pd.DataFrame(arows)

    # ---- stats json ------------------------------------------------------
    stats = {
        "space": args.space, "metric": args.metric, "subset": args.subset,
        "n": int(n), "n_components": int(Z.shape[1]),
        "evr_sum": float(f["evr"].sum()),
        "target_airy_px": TARGET_AIRY_PX,
        "n_anchors": int(len(anchors)),
        "fps_radius": float(cover[-1]),
        "random_radius_mean": float(rnd.mean()),
        "random_radius_std": float(rnd.std()),
        "kmedoid_radius": float(cdist(Z[kmed], Z).min(0).max()),
        "cell_size_min": int(cell_sizes.min()),
        "cell_size_max": int(cell_sizes.max()),
        "cell_size_median": float(np.median(cell_sizes)),
        "outlier_p50": float(np.median(outlier)),
        "outlier_p99": float(np.percentile(outlier, 99)),
        "outlier_max": float(outlier.max()),
        "pair_stats": pair_stats(Z, meta, args.n_pairs, seed=args.seed),
        "graph": graph_info,
        "embedding_quality": emb_quality,
        "coverage_curve": [float(x) for x in cover],
    }
    (out / f"stats_{tag_in}.json").write_text(json.dumps(stats, indent=2))
    anchors_df.to_csv(out / f"anchors_{tag_in}.csv", index=False)
    knn_df.to_csv(out / f"knn_{tag_in}.csv", index=False)
    pd.DataFrame({"index": np.arange(n), "anchor": assign,
                  "anchor_rank": assign, "dist": cell_dist,
                  "outlier_score": outlier, "degree": degree,
                  "community": comm}).to_csv(
        out / f"assignments_{tag_in}.csv", index=False)
    print(f"[analyze] stats saved for {tag_in}")

    # ---- plots -----------------------------------------------------------
    try:
        make_plots(out, tag_in, Z, meta, anchors, anchors_df, knn_df, assign,
                   cell_sizes, cell_dist, cover, rnd, outlier, comm,
                   args, stats)
    except Exception as exc:  # plotting must not kill the analysis
        print(f"[analyze] plotting failed: {exc!r}", file=sys.stderr)


def cmd_drivers(args: argparse.Namespace) -> None:
    """Variance decomposition of pair distances over metadata factors."""
    out = Path(args.out)
    tag = auto_tag(args)
    f = np.load(out / f"features_{tag}.npz", allow_pickle=False)
    Z = f["Z"]
    meta = pd.read_parquet(out / f"meta_{tag}.parquet").reset_index(drop=True)
    n = len(Z)
    rng = np.random.default_rng(args.seed)
    ii = rng.integers(0, n, args.n_pairs)
    jj = rng.integers(0, n, args.n_pairs)
    keep = ii != jj
    ii, jj = ii[keep], jj[keep]
    d = np.sqrt(((Z[ii] - Z[jj]) ** 2).sum(axis=1))

    def eta2(labels: np.ndarray) -> float:
        ok = pd.notna(labels)
        if ok.sum() < 2 or len(np.unique(labels[ok])) < 2:
            return float("nan")
        dd, ll = d[ok], labels[ok]
        grand = dd.mean()
        num = 0.0
        for g in np.unique(ll):
            m = ll == g
            num += m.sum() * (dd[m].mean() - grand) ** 2
        return float(num / ((dd - grand) ** 2).sum())

    rows = []
    cat = ["grid_family", "objective", "imaging_mode", "depth_bin"]
    for col in cat:
        same = meta[col].to_numpy()[ii] == meta[col].to_numpy()[jj]
        rows.append(dict(factor=col, kind="same/different", eta2=eta2(same),
                         d_same=float(d[same].mean()) if same.any() else float("nan"),
                         d_diff=float(d[~same].mean()) if (~same).any() else float("nan")))
    for col in ["grid_severity", "rms_rad", "z_um", "na", "pixel_nm",
                "sample_thickness_um", "bandwidth_nm"]:
        delta = np.abs(meta[col].to_numpy()[ii] - meta[col].to_numpy()[jj])
        bins = pd.qcut(delta, 8, duplicates="drop", labels=False)
        rows.append(dict(factor=col, kind="|delta| bins", eta2=eta2(bins),
                         d_same=float("nan"), d_diff=float("nan")))
    df = pd.DataFrame(rows).sort_values("eta2", ascending=False)
    df.to_csv(out / f"drivers_{tag}.csv", index=False)
    print(df.to_string(index=False))

    # conditional family effect inside each objective (and inside z=0 widefield)
    cond = []
    for obj in sorted(meta.objective.unique()):
        m = (meta.objective.to_numpy()[ii] == obj) & (meta.objective.to_numpy()[jj] == obj)
        if m.sum() < 500:
            continue
        same = meta.grid_family.to_numpy()[ii][m] == meta.grid_family.to_numpy()[jj][m]
        cond.append(dict(scope=f"objective={obj}", n=int(m.sum()),
                         ratio=float(d[m][same].mean() / d[m][~same].mean())))
    base = (meta.depth_bin.to_numpy()[ii] == 0) & (meta.depth_bin.to_numpy()[jj] == 0) & \
           (meta.imaging_mode.to_numpy()[ii] == "widefield") & \
           (meta.imaging_mode.to_numpy()[jj] == "widefield")
    for obj in sorted(meta.objective.unique()):
        m = base & (meta.objective.to_numpy()[ii] == obj) & (meta.objective.to_numpy()[jj] == obj)
        if m.sum() < 200:
            continue
        same = meta.grid_family.to_numpy()[ii][m] == meta.grid_family.to_numpy()[jj][m]
        cond.append(dict(scope=f"z=0 widefield objective={obj}", n=int(m.sum()),
                         ratio=float(d[m][same].mean() / d[m][~same].mean())))
    cdf = pd.DataFrame(cond)
    cdf.to_csv(out / f"drivers_conditional_{tag}.csv", index=False)
    print("\nconditional within/between family ratio (lower => family matters):")
    print(cdf.to_string(index=False))
    res = {"tag": tag, "eta2": df.set_index("factor")["eta2"].to_dict(),
           "conditional_family_ratio": cdf.set_index("scope")["ratio"].to_dict(),
           "mean_distance": float(d.mean())}
    (out / f"drivers_{tag}.json").write_text(json.dumps(res, indent=2))


def cmd_validate(args: argparse.Namespace) -> None:
    """Check that the spectral distance predicts the real image MSE."""
    out = Path(args.out)
    tag = auto_tag(args)
    f = np.load(out / f"features_{tag}.npz", allow_pickle=False)
    Z = f["Z"]
    meta = pd.read_parquet(out / f"meta_{tag}.parquet").reset_index(drop=True)
    probes = np.load(out / "probes.npy")
    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    n = len(Z)
    rng = np.random.default_rng(args.seed)

    # candidate pairs, then pick some from the near and far tails
    cand = rng.integers(0, n, (4000, 2))
    cand = cand[cand[:, 0] != cand[:, 1]]
    d = np.sqrt(((Z[cand[:, 0]] - Z[cand[:, 1]]) ** 2).sum(1))
    order = np.argsort(d)
    lo = order[:20]
    hi = order[-20:]
    mid = rng.choice(order, 20, replace=False)
    pairs = cand[np.concatenate([lo, hi, mid])]

    pad = (256 - PSF_N) // 2
    Xf = np.fft.rfft2(probes, axes=(-2, -1))
    S256 = (np.abs(Xf) ** 2).mean(axis=0)
    S256 *= 256 * 256 / S256.sum()

    rows = []
    for a, b in pairs:
        hpa = np.zeros((256, 256), np.float32)
        hpb = np.zeros((256, 256), np.float32)
        hpa[pad:pad + PSF_N, pad:pad + PSF_N] = np.asarray(psfs[a])
        hpb[pad:pad + PSF_N, pad:pad + PSF_N] = np.asarray(psfs[b])
        Hpa = np.fft.rfft2(hpa)
        Hpb = np.fft.rfft2(hpb)
        ya = np.fft.irfft2(Xf * Hpa[None], s=(256, 256), axes=(-2, -1))
        yb = np.fft.irfft2(Xf * Hpb[None], s=(256, 256), axes=(-2, -1))
        mse = float(((ya - yb) ** 2).mean())
        d256 = float(np.sqrt(((S256 / 256 ** 2) * np.abs(Hpa - Hpb) ** 2).sum()))
        dpred = float(np.linalg.norm(Z[a] - Z[b]))
        rows.append(dict(a=int(a), b=int(b), d_pred=dpred, d_spec256=d256,
                         mse=mse, rmse=float(np.sqrt(mse))))
    df = pd.DataFrame(rows)
    rho = float(df["d_pred"].corr(df["rmse"], method="spearman"))
    rho2 = float(df["d_spec256"].corr(df["rmse"], method="spearman"))
    ratio = float((df["rmse"] / df["d_pred"]).median())
    res = {"tag": tag, "n_pairs": len(df), "spearman_pred_rmse": rho,
           "spearman_spec256_rmse": rho2, "median_rmse_over_pred": ratio,
           "median_rmse_over_spec256": float((df["rmse"] / df["d_spec256"]).median())}
    (out / f"validation_{tag}.json").write_text(json.dumps(res, indent=2))
    df.to_csv(out / f"validation_{tag}.csv", index=False)
    print(f"[validate] {res}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="white")
    ax.scatter(df["d_pred"], df["rmse"], s=14, alpha=0.7, label="PCA distance")
    ax.scatter(df["d_spec256"], df["rmse"], s=14, alpha=0.5, marker="x",
               label="256-grid spectral prediction")
    lim = [min(df[["d_pred", "rmse"]].min()), max(df[["d_pred", "rmse"]].max())]
    ax.plot(lim, lim, "k--", lw=0.7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("predicted distance")
    ax.set_ylabel("actual RMSE of blurred probe images")
    ax.set_title(f"metric validation · {tag}\nSpearman {rho:.3f}")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.2, which="both")
    fig.tight_layout()
    (out / "fig").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig" / f"validation_{tag}.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------
def _psf_panel(ax, psf: np.ndarray, title: str, vmin: float, vmax: float,
               crop: int = 81) -> None:
    from matplotlib.colors import LogNorm

    c = psf.shape[0] // 2
    h = crop // 2
    img = psf[c - h:c + h + 1, c - h:c + h + 1]
    ax.imshow(img, cmap="inferno", norm=LogNorm(vmin=vmin, vmax=vmax),
              interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=5.5, pad=1.5)


def make_plots(out: Path, tag: str, Z, meta, anchors, anchors_df, knn_df,
               assign, cell_sizes, cell_dist, cover, rnd, outlier, comm,
               args, stats) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from scipy.spatial.distance import cdist

    figdir = out / "fig"
    figdir.mkdir(parents=True, exist_ok=True)
    psfs = np.load(Path(args.psf_dir) / "psfs.npy", mmap_mode="r")[:, 0, 0]
    n = len(Z)

    # ---- 1. embedding -----------------------------------------------------
    if args.tsne and n <= args.tsne_limit:
        from sklearn.manifold import TSNE
        t = time.time()
        print(f"[plots] t-SNE on {n} points ...", flush=True)
        emb = TSNE(n_components=2, perplexity=min(40, max(5, n // 200)),
                   init="pca", learning_rate="auto", max_iter=750,
                   random_state=0, n_jobs=8).fit_transform(Z[:, :64])
        print(f"[plots] t-SNE done in {time.time() - t:.0f}s")
        method = "t-SNE"
    else:
        emb = Z[:, :2]
        method = "PCA"
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), facecolor="white")
    ax = axes.ravel()
    fams = meta.grid_family.to_numpy()
    for f in sorted(set(fams)):
        m = fams == f
        ax[0].scatter(emb[m, 0], emb[m, 1], s=2, alpha=0.6,
                      label=f, rasterized=True)
    ax[0].legend(fontsize=7, markerscale=3, frameon=False, loc="best")
    ax[0].set_title(f"{tag} · {method} · aberration family")
    sc = ax[1].scatter(emb[:, 0], emb[:, 1], s=2, alpha=0.6,
                       c=meta.rms_rad, cmap="magma", rasterized=True)
    plt.colorbar(sc, ax=ax[1], fraction=0.046).set_label("rms_rad")
    ax[1].set_title("aberration strength (rms, rad)")
    sc = ax[2].scatter(emb[:, 0], emb[:, 1], s=2, alpha=0.6,
                       c=meta.z_um, cmap="viridis", rasterized=True)
    plt.colorbar(sc, ax=ax[2], fraction=0.046).set_label("z (µm)")
    ax[2].set_title("depth z")
    airy = 0.61 * meta.wavelength_nm / meta.na / meta.pixel_nm
    sc = ax[3].scatter(emb[:, 0], emb[:, 1], s=2, alpha=0.6,
                       c=airy, cmap="coolwarm", rasterized=True)
    plt.colorbar(sc, ax=ax[3], fraction=0.046).set_label("Airy radius (px)")
    ax[3].set_title("sampling scale (pixels per Airy radius)")
    for a in ax:
        a.set_xticks([]); a.set_yticks([]); a.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(figdir / f"embedding_{tag}.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # ---- 2. atlas ---------------------------------------------------------
    na = min(len(anchors), args.n_anchors)
    ncol = 8
    nrow = int(np.ceil(na / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.0 * ncol, 2.1 * nrow),
                             facecolor="white")
    axes = np.atleast_2d(axes)
    vmax = float(np.percentile([psfs[a].max() for a in anchors], 95))
    vmin = vmax * 1e-4
    for k, a in enumerate(anchors[:na]):
        r, c = divmod(k, ncol)
        m = meta.iloc[a]
        ttl = (f"#{k} {short_family(m.grid_family)} s={m.grid_severity:.2f}\n"
               f"{m.objective} z={m.z_um:.0f} "
               f"{'conf' if m.imaging_mode == 'confocal' else 'wide'}")
        _psf_panel(axes[r, c], np.asarray(psfs[a]), ttl, vmin, vmax)
    for k in range(na, nrow * ncol):
        r, c = divmod(k, ncol)
        axes[r, c].axis("off")
    fig.suptitle(f"Diverse PSF anchors · {tag} · FPS (k-center), N={na}",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(figdir / f"atlas_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 3. anchor + nearest neighbours ----------------------------------
    nrow = min(8, len(anchors))
    ncol = 1 + args.knn
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.5 * ncol, 1.6 * nrow),
                             facecolor="white")
    axes = np.atleast_2d(axes)
    for k in range(nrow):
        a = anchors[k]
        d = cdist(Z[a:a + 1], Z).ravel()
        order = np.argsort(d)[:ncol]
        for q, b in enumerate(order):
            m = meta.iloc[b]
            ttl = ("ANCHOR\n" if q == 0 else "") + \
                  f"{short_family(m.grid_family)} {m.grid_severity:.2f}\n" + \
                  (f"{d[b]:.4f}" if q else f"z={m.z_um:.0f}")
            _psf_panel(axes[k, q], np.asarray(psfs[b]), ttl, vmin, vmax)
            if q == 0:
                for s in axes[k, q].spines.values():
                    s.set_edgecolor("red"); s.set_linewidth(2)
    fig.suptitle(f"FPS anchors (red) and their {args.knn} nearest neighbours · {tag}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(figdir / f"anchor_nn_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 4. coverage / distances -----------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), facecolor="white")
    ns = np.arange(1, len(cover) + 1)
    ax[0, 0].plot(ns, cover, "o-", ms=2, label="FPS")
    ax[0, 0].axhline(rnd.mean(), color="gray", ls="--",
                     label=f"random ({rnd.mean():.3f})")
    ax[0, 0].fill_between([1, len(cover)], rnd.mean() - rnd.std(),
                          rnd.mean() + rnd.std(), color="gray", alpha=0.2)
    ax[0, 0].set_xlabel("number of anchors")
    ax[0, 0].set_ylabel("coverage radius (max dist to nearest anchor)")
    ax[0, 0].legend(frameon=False); ax[0, 0].grid(alpha=0.2)
    ax[0, 0].set_title("k-center coverage")
    ax[0, 1].hist(cell_sizes, bins=40, color="steelblue")
    ax[0, 1].set_xlabel("Voronoi cell size"); ax[0, 1].set_ylabel("count")
    ax[0, 1].set_title("how many PSFs each anchor covers")
    ax[1, 0].hist(outlier, bins=60, color="indianred")
    ax[1, 0].set_xlabel(f"distance to {args.knn}-th neighbour")
    ax[1, 0].set_ylabel("count")
    ax[1, 0].set_title("isolation / outlier score")
    ax[1, 1].hist(cell_dist, bins=60, color="seagreen")
    ax[1, 1].set_xlabel("distance to assigned anchor"); ax[1, 1].set_ylabel("count")
    ax[1, 1].set_title("coverage distance distribution")
    fig.tight_layout()
    fig.savefig(figdir / f"coverage_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 5. what drives the distance -------------------------------------
    ps = stats["pair_stats"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), facecolor="white")
    keys = ["grid_family", "objective", "imaging_mode", "depth_bin"]
    same = [ps[f"d_same_{k}"] for k in keys]
    diff = [ps[f"d_diff_{k}"] for k in keys]
    x = np.arange(len(keys)); w = 0.36
    ax[0, 0].bar(x - w / 2, same, w, label="same")
    ax[0, 0].bar(x + w / 2, diff, w, label="different")
    ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(keys, rotation=20, fontsize=8)
    ax[0, 0].set_ylabel("mean distance"); ax[0, 0].legend(frameon=False)
    ax[0, 0].set_title("pair distance by metadata agreement")
    rho = [ps[f"rho_d_{k}"] for k in ("z_um", "rms_rad", "na", "pixel_nm")]
    ax[0, 1].bar(range(4), rho, color="slateblue")
    ax[0, 1].set_xticks(range(4))
    ax[0, 1].set_xticklabels(["z", "rms", "NA", "pixel"], fontsize=8)
    ax[0, 1].set_ylabel("Spearman rho"); ax[0, 1].axhline(0, color="k", lw=0.5)
    ax[0, 1].set_title("distance vs |difference| of parameter")
    # distance histogram (sampled pairs)
    rng = np.random.default_rng(0)
    ii = rng.integers(0, n, 200000); jj = rng.integers(0, n, 200000)
    keep = ii != jj
    dd = np.sqrt(((Z[ii[keep]] - Z[jj[keep]]) ** 2).sum(1))
    ax[1, 0].hist(dd, bins=80, color="darkorange")
    ax[1, 0].set_xlabel("functional distance (RMSE)")
    ax[1, 0].set_ylabel("count"); ax[1, 0].set_title("pairwise distance distribution")
    if len(stats["graph"]):
        ax[1, 1].axis("off")
        txt = "\n".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}"
                        for k, v in stats["graph"].items())
        ax[1, 1].text(0.02, 0.98, txt, va="top", family="monospace", fontsize=9)
        ax[1, 1].set_title("kNN graph")
    fig.tight_layout()
    fig.savefig(figdir / f"factors_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 6. influence demo ------------------------------------------------
    probes = np.load(out / "probes.npy")
    clean = probes[:3]
    pairs: list[tuple[int, int, str]] = []
    if len(anchors) >= 4:
        a0, a1 = anchors[0], anchors[1]
        pairs.append((a0, a1, "two most distant anchors"))
        near = int(np.argsort(cdist(Z[a0:a0 + 1], Z).ravel())[1])
        pairs.append((a0, near, "anchor 0 vs its nearest neighbour"))
        pairs.append((anchors[2], int(np.argsort(cdist(Z[anchors[2]:anchors[2] + 1], Z).ravel())[1]),
                      "anchor 2 vs its nearest neighbour"))
    if pairs:
        fig, axes = plt.subplots(len(pairs), 4, figsize=(16, 3.2 * len(pairs)),
                                 facecolor="white")
        axes = np.atleast_2d(axes)
        for row, (a, b, label) in enumerate(pairs):
            from scipy.signal import fftconvolve
            ha = np.asarray(psfs[a], dtype=np.float32)
            hb = np.asarray(psfs[b], dtype=np.float32)
            ha = ha / ha.sum(); hb = hb / hb.sum()
            x = clean[0]
            ya = fftconvolve(x, ha, mode="same")
            yb = fftconvolve(x, hb, mode="same")
            sl = slice(32, 224)  # drop zero-padding boundary effects
            rms = float(np.sqrt(((ya[sl, sl] - yb[sl, sl]) ** 2).mean()))
            axes[row, 0].imshow(x, cmap="gray"); axes[row, 0].set_title("clean")
            axes[row, 1].imshow(ya, cmap="gray"); axes[row, 1].set_title(f"PSF #{a}")
            axes[row, 2].imshow(yb, cmap="gray"); axes[row, 2].set_title(f"PSF #{b}")
            lim = max(abs(ya - yb).max(), 1e-6)
            axes[row, 3].imshow(ya - yb, cmap="bwr", vmin=-lim, vmax=lim)
            axes[row, 3].set_title(f"difference · RMSE {rms:.4f}")
            for q in range(4):
                axes[row, q].set_xticks([]); axes[row, q].set_yticks([])
            axes[row, 0].set_ylabel(label, fontsize=8)
        fig.suptitle(f"Difference of influence on a probe image · {tag}",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(figdir / f"influence_{tag}.png", dpi=150,
                    bbox_inches="tight")
        plt.close(fig)

    print(f"[plots] saved to {figdir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["features", "analyze", "validate", "drivers", "all"])
    ap.add_argument("--psf-dir", default=str(DEFAULT_PSF))
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--space", default="kernel", choices=["kernel", "shape"])
    ap.add_argument("--metric", default="grad", choices=list(BETA))
    ap.add_argument("--subset", default="all",
                    choices=["all", "depth0", "wf", "wf_depth0"])
    ap.add_argument("--where", default=None,
                    help="pandas query string applied after --subset, e.g. "
                         "\"objective=='water_60x' and depth_bin==0\"")
    ap.add_argument("--n-components", type=int, default=256)
    ap.add_argument("--n-anchors", type=int, default=64)
    ap.add_argument("--knn", type=int, default=12)
    ap.add_argument("--graph-k", type=int, default=15)
    ap.add_argument("--n-pairs", type=int, default=300000)
    ap.add_argument("--random-draws", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--align-centroid", action="store_true")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--tsne", action="store_true", default=True)
    ap.add_argument("--no-tsne", dest="tsne", action="store_false")
    ap.add_argument("--tsne-limit", type=int, default=10000)
    args = ap.parse_args()
    if args.stage in ("features", "all"):
        cmd_features(args)
    if args.stage in ("analyze", "all"):
        analyze_space(args)
    if args.stage in ("validate", "all"):
        cmd_validate(args)
    if args.stage in ("drivers", "all"):
        cmd_drivers(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

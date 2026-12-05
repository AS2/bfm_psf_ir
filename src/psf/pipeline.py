"""Config-driven pipeline: sample optics, render PSFs, save a dataset."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch

from .config import PSFConfig
from .convolve import convolve_same
from .generator import GibsonLanniPSF
from .params import MicroscopeParams
from .zernike import (
    AberrationSpec, sample_aberrations_deabe, sample_aberrations_deabe_plus,
)

__all__ = [
    "sample_configuration", "render_sample", "generate", "save_preview",
    "apply_pinhole",
]

# Zernike patterns (OSA 0-based) used by the deterministic grid design.
FAMILY_PATTERNS: dict[str, dict[int, float]] = {
    "none": {},
    "defocus": {4: 1.0},
    "astigmatism": {3: 1.0, 5: -1.0},
    "coma": {7: 1.0, 8: 1.0},
    "trefoil": {6: 1.0, 9: -1.0},
    "spherical": {12: 1.0},
    "mixed_low": {3: 0.7, 4: 0.3, 5: -0.7, 7: 0.7, 8: 0.7, 12: 0.4},
    "mixed_all": {
        3: 0.6, 4: 0.25, 5: -0.6, 6: 0.4, 7: 0.6, 8: -0.6,
        9: 0.4, 10: 0.3, 11: -0.3, 12: 0.5, 13: 0.3, 14: -0.3,
    },
}


def _configure_torch(cfg: PSFConfig) -> None:
    torch.set_num_threads(max(1, int(cfg.render.torch_threads)))


def _weighted_choice(rng: np.random.Generator, items: Sequence[Any]):
    weights = np.array([float(getattr(it, "weight", 1.0)) for it in items], dtype=float)
    weights /= weights.sum()
    return items[int(rng.choice(len(items), p=weights))]


def _mode_bound(cfg: PSFConfig, index: int) -> float:
    a = cfg.aberration
    if a.bound_by_mode is not None:
        return float(a.bound_by_mode.get(index, a.default_bound))
    if index == 4:
        return float(a.bound_defocus)
    if index == 12:
        return float(a.bound_spherical)
    return float(a.bound)


def _empty_aberrations(wavelength_nm: float) -> AberrationSpec:
    return AberrationSpec({}, "noll", wavelength_nm)


def _sample_aberrations(cfg: PSFConfig, rng: np.random.Generator,
                        wavelength_nm: float) -> AberrationSpec:
    a = cfg.aberration
    if a.prior != "explicit" and rng.random() < a.zero_prob:
        return _empty_aberrations(wavelength_nm)

    if a.prior == "none":
        ab = _empty_aberrations(wavelength_nm)
    elif a.prior == "deabe":
        ab = sample_aberrations_deabe(
            rng, M=a.M,
            bounds=a.bound_by_mode,
            default_bound=a.default_bound if a.bound_by_mode is not None else None,
            wavelength_ref_nm=wavelength_nm)
    elif a.prior == "deabe_plus":
        dp = a.deabe_plus
        ab = sample_aberrations_deabe_plus(
            rng, a_um=dp.a_um, defocus_um=dp.defocus_um,
            sphe_base_um=dp.sphe_base_um, sphe_range_um=dp.sphe_range_um,
            p_max=dp.p_max, high_order_from=dp.high_order_from,
            high_order_scale=dp.high_order_scale,
            wavelength_um=wavelength_nm / 1000.0,
            wavelength_ref_nm=wavelength_nm)
    elif a.prior == "explicit":
        ab = AberrationSpec.from_raw_osa(a.explicit_raw_osa or {}, wavelength_nm)
    else:  # pragma: no cover
        raise ValueError(f"unknown aberration prior {a.prior!r}")

    if cfg.optical.defocus_raw_rad is not None:
        raw = ab.to_raw_osa()
        raw[4] = raw.get(4, 0.0) + cfg.optical.defocus_raw_rad.sample(rng)
        ab = AberrationSpec.from_raw_osa(raw, wavelength_nm)
    if a.target_rms_rad is not None and ab.rms > 0:
        # DeAbe/DeAbePlus rescale the whole coefficient vector to a target
        # RMS phase drawn from amMin..amMax (0.5..2.0 rad in the paper code).
        ab = ab.with_rms(a.target_rms_rad.sample(rng))
    return ab


def _sample_objective(cfg: PSFConfig, rng: np.random.Generator):
    objs = cfg.optical.objectives
    return _weighted_choice(rng, objs) if objs else None


def _sample_medium(cfg: PSFConfig, rng: np.random.Generator):
    media = cfg.optical.media
    return _weighted_choice(rng, media) if media else None


def _sample_fluorophore(cfg: PSFConfig, rng: np.random.Generator):
    fl = cfg.optical.fluorophores
    return _weighted_choice(rng, fl) if fl else None


def _build_sample(cfg: PSFConfig, spec: dict[str, Any],
                  rng: np.random.Generator) -> dict[str, Any]:
    """Assemble a sample dict from resolved optical values."""
    o = cfg.optical
    r = cfg.render
    wavelength = float(spec["wavelength_nm"])
    na = float(spec["na"])
    pixel = float(spec["pixel_nm"])
    pinhole_au = spec.get("pinhole_au")
    pinhole_radius = (pinhole_au * 0.61 * wavelength / na / pixel
                      if pinhole_au else None)

    params = MicroscopeParams(
        na=na, wavelength_nm=wavelength, pixel_nm=pixel,
        n_s=float(spec["n_s"]), n_i=float(spec["n_i"]),
        n_g=float(spec["n_g"]), t_g_nm=float(spec["t_g_nm"]),
        n_i0=o.n_i0, n_g0=o.n_g0, t_i0_nm=float(spec["t_i0_nm"]),
        n_pix_pupil=r.n_pix_pupil, n_pix_psf=r.n_pix_psf,
        apod_factor=o.apod_factor, sz_correction=r.sz_correction,
        gibson_lanni=bool(spec["gibson_lanni"]),
        polychromatic=bool(spec["polychromatic"]),
        emission_bandwidth_nm=float(spec["bandwidth_nm"]),
        n_wavelengths=o.n_wavelengths if spec["polychromatic"] else 1,
    )
    ab: AberrationSpec = spec["aberrations"]
    fields = _field_coefficients(cfg, ab, rng)
    objective = spec.get("objective")
    medium = spec.get("medium")
    fluorophore = spec.get("fluorophore")
    meta = {
        "domain": o.domain,
        "objective": objective.name if objective is not None else None,
        "immersion": objective.immersion if objective is not None else None,
        "medium": medium.name if medium is not None else None,
        "fluorophore": fluorophore.name if fluorophore is not None else None,
        "na": na,
        "wavelength_nm": wavelength,
        "pixel_nm": pixel,
        "n_s": float(spec["n_s"]),
        "n_i": float(spec["n_i"]),
        "n_g": float(spec["n_g"]),
        "t_g_nm": float(spec["t_g_nm"]),
        "sample_thickness_um": spec.get("thickness_um"),
        "z_um": float(spec["z_um"]),
        "z_max_um": float(spec.get("z_max_um", 0.0)),
        "gibson_lanni": bool(spec["gibson_lanni"]),
        "polychromatic": bool(spec["polychromatic"]),
        "bandwidth_nm": float(spec["bandwidth_nm"]) if spec["polychromatic"] else 0.0,
        "imaging_mode": spec["imaging_mode"],
        "pinhole_au": pinhole_au,
        "pinhole_radius_px": pinhole_radius,
        "rms_rad": ab.rms,
        "strehl_zernike": ab.strehl_approx,
        "n_modes": len(ab.coefficients),
        "prior": cfg.aberration.prior,
        "coeff_raw_osa": json.dumps(ab.to_raw_osa(), sort_keys=True),
    }
    meta.update(spec.get("extra_meta") or {})
    return {"params": params, "aberrations": ab, "fields": fields,
            "z_um": float(spec["z_um"]), "meta": meta}


def sample_configuration(cfg: PSFConfig,
                         rng: np.random.Generator) -> dict[str, Any]:
    """Draw one optical configuration at random (legacy / camera mode)."""
    o = cfg.optical
    objective = _sample_objective(cfg, rng) if o.domain == "microscopy" else None
    if objective is not None:
        na, n_i = objective.na, objective.n_i
        t_i0_nm, z_max_obj = objective.t_i0_nm, objective.z_max_um
    else:
        na, n_i, t_i0_nm, z_max_obj = o.na.sample(rng), o.n_i, o.t_i0_nm, o.z_um.high

    fluorophore = _sample_fluorophore(cfg, rng) if o.domain == "microscopy" else None
    wavelength = (fluorophore.emission_nm if fluorophore is not None
                  else o.wavelength_nm.sample(rng))
    medium = _sample_medium(cfg, rng) if o.domain == "microscopy" else None

    if o.domain == "camera":
        n_s = n_g = 1.0
        t_g = 0.0
        gibson_lanni = False
    else:
        n_s = medium.n_s if medium is not None else float(rng.choice(o.n_s_values))
        n_g = float(o.n_g if o.n_g is not None else 1.515)
        t_g = (o.coverslip_t_g_nm.sample(rng) if o.coverslip_t_g_nm is not None
               else float(o.t_g_nm))
        gibson_lanni = bool(o.gibson_lanni)

    thickness_um = (o.sample_thickness_um.sample(rng)
                    if o.sample_thickness_um is not None else None)
    if o.domain == "camera":
        z_um = z_max_um = 0.0
    else:
        z_hi = min(o.z_um.high, z_max_obj)
        if thickness_um is not None:
            z_hi = min(z_hi, thickness_um)
        z_hi = max(0.0, float(z_hi))
        z_lo = min(float(o.z_um.low), z_hi)
        z_um = 0.0 if rng.random() < o.z_zero_prob else float(rng.uniform(z_lo, z_hi))
        z_max_um = z_hi

    pixel = (o.pixel_nm.sample(rng) if o.pixel_nm is not None
             else o.pixel_factor.sample(rng) * wavelength / (4.0 * na))
    polychromatic = bool(rng.random() < o.polychromatic_prob)
    bandwidth = o.bandwidth_nm.sample(rng)

    imaging_mode = "widefield"
    pinhole_au = None
    if o.domain == "microscopy" and rng.random() < o.confocal_prob:
        imaging_mode = "confocal"
        pinhole_au = o.pinhole_au.sample(rng)

    ab = _sample_aberrations(cfg, rng, wavelength)
    spec = {
        "objective": objective, "medium": medium, "fluorophore": fluorophore,
        "wavelength_nm": wavelength, "na": na, "n_i": n_i,
        "n_s": n_s, "n_g": n_g, "t_g_nm": t_g, "t_i0_nm": t_i0_nm,
        "z_um": z_um, "z_max_um": z_max_um, "thickness_um": thickness_um,
        "pixel_nm": pixel, "polychromatic": polychromatic,
        "bandwidth_nm": bandwidth, "imaging_mode": imaging_mode,
        "pinhole_au": pinhole_au, "gibson_lanni": gibson_lanni,
        "aberrations": ab,
    }
    return _build_sample(cfg, spec, rng)


def _balanced(n: int, k: int, seed: int) -> np.ndarray:
    if n % k:
        raise ValueError(f"grid design: {n} is not divisible by {k}")
    arr = np.tile(np.arange(k), n // k)
    np.random.default_rng(seed).shuffle(arr)
    return arr


def _grid_aberrations(cfg: PSFConfig, family: str, severity: float,
                      sign: float, wavelength_nm: float) -> AberrationSpec:
    if family not in FAMILY_PATTERNS:
        raise ValueError(f"unknown grid family {family!r}; "
                         f"choose from {list(FAMILY_PATTERNS)}")
    pattern = FAMILY_PATTERNS[family]
    raw = {j: sign * severity * _mode_bound(cfg, j) * w
           for j, w in pattern.items()}
    return AberrationSpec.from_raw_osa(raw, wavelength_nm)


def grid_samples(cfg: PSFConfig) -> Iterator[dict[str, Any]]:
    """Deterministic balanced design.

    Objectives x aberration families x severities x depth bins are fully
    crossed; media, fluorophores, imaging mode, sign and pinhole level are
    balanced with independent deterministic permutations.  Continuous factors
    (pixel, coverslip, thickness, bandwidth, in-bin depth) come from a Sobol
    sequence, so samples are space-filling instead of random clusters.
    """
    from scipy.stats.qmc import Sobol

    o, g, n = cfg.optical, cfg.dataset.grid, cfg.dataset.n_samples
    if o.domain != "microscopy":
        raise ValueError("grid design is implemented for microscopy")
    if not o.objectives or not o.media or not o.fluorophores:
        raise ValueError("grid design needs objectives/media/fluorophores")
    if not o.sample_thickness_um or not o.coverslip_t_g_nm:
        raise ValueError("grid design needs sample_thickness_um and coverslip_t_g_nm")
    unknown = set(g.families) - set(FAMILY_PATTERNS)
    if unknown:
        raise ValueError(f"unknown families: {sorted(unknown)}")

    objectives = o.objectives
    media = o.media
    flu = o.fluorophores
    if g.fluorophore_subset:
        by_name = {f.name: f for f in flu}
        missing = set(g.fluorophore_subset) - set(by_name)
        if missing:
            raise ValueError(f"unknown fluorophores in grid subset: {sorted(missing)}")
        flu = [by_name[name] for name in g.fluorophore_subset]

    families, severities = g.families, g.severities
    depth_bins, pinhole_levels = g.depth_bins, g.pinhole_levels
    product = len(objectives) * len(families) * len(severities) * depth_bins
    if product > n or n % product:
        raise ValueError(f"grid design: n={n} must be a multiple of "
                         f"{len(objectives)}x{len(families)}x"
                         f"{len(severities)}x{depth_bins}={product}")
    for k, name in [(len(objectives), "objectives"), (len(families), "families"),
                    (len(severities), "severities"), (depth_bins, "depth_bins"),
                    (len(media), "media"), (len(flu), "fluorophores"),
                    (2, "imaging modes"), (len(pinhole_levels), "pinhole_levels"),
                    (2, "signs")]:
        if n % k:
            raise ValueError(f"grid design: n={n} is not divisible by {name} ({k})")

    idx = np.arange(n)
    obj_i = idx % len(objectives)
    fam_i = (idx // len(objectives)) % len(families)
    sev_i = (idx // (len(objectives) * len(families))) % len(severities)
    depth_i = (idx // (len(objectives) * len(families) * len(severities))) % depth_bins

    seed = cfg.dataset.seed
    mode_i = _balanced(n, 2, seed + 11)
    med_i = _balanced(n, len(media), seed + 12)
    flu_i = _balanced(n, len(flu), seed + 13)
    sign_i = _balanced(n, 2, seed + 14)
    pin_i = _balanced(n, len(pinhole_levels), seed + 15)
    poly_i = _balanced(n, 10, seed + 16)
    m_bits = int(np.ceil(np.log2(max(n, 2))))
    sobol = Sobol(d=5, scramble=False, seed=seed + 17).random_base2(m_bits)[:n]

    poly_count = int(round(o.polychromatic_prob * 10))
    for i in range(n):
        objective = objectives[obj_i[i]]
        medium = media[med_i[i]]
        fluorophore = flu[flu_i[i]]
        family = families[fam_i[i]]
        severity = float(severities[sev_i[i]])
        sign = 1.0 if sign_i[i] == 0 else -1.0
        wavelength = float(fluorophore.emission_nm)

        thickness = o.sample_thickness_um.low + sobol[i, 2] * o.sample_thickness_um.span
        t_g = o.coverslip_t_g_nm.low + sobol[i, 1] * o.coverslip_t_g_nm.span
        if o.pixel_nm is not None:
            pixel = o.pixel_nm.low + sobol[i, 0] * o.pixel_nm.span
        else:
            pixel = (o.pixel_factor.low + sobol[i, 0] * o.pixel_factor.span) \
                * wavelength / (4.0 * objective.na)
        bandwidth = o.bandwidth_nm.low + sobol[i, 3] * o.bandwidth_nm.span
        z_max = float(min(objective.z_max_um, thickness))
        b = int(depth_i[i])
        z_um = 0.0 if b == 0 else (b + float(sobol[i, 4])) / depth_bins * z_max
        imaging_mode = "confocal" if mode_i[i] == 1 else "widefield"
        pinhole_au = (float(pinhole_levels[pin_i[i]])
                      if imaging_mode == "confocal" else None)
        polychromatic = int(poly_i[i]) < poly_count
        ab = _grid_aberrations(cfg, family, severity, sign, wavelength)
        spec = {
            "objective": objective, "medium": medium, "fluorophore": fluorophore,
            "wavelength_nm": wavelength, "na": objective.na, "n_i": objective.n_i,
            "n_s": medium.n_s, "n_g": float(o.n_g if o.n_g is not None else 1.515),
            "t_g_nm": float(t_g), "t_i0_nm": objective.t_i0_nm,
            "z_um": z_um, "z_max_um": z_max, "thickness_um": float(thickness),
            "pixel_nm": float(pixel), "polychromatic": polychromatic,
            "bandwidth_nm": float(bandwidth), "imaging_mode": imaging_mode,
            "pinhole_au": pinhole_au, "gibson_lanni": bool(o.gibson_lanni),
            "aberrations": ab,
            "extra_meta": {
                "design": "grid",
                "grid_family": family,
                "grid_severity": severity,
                "grid_sign": sign,
                "depth_bin": b,
                "grid_index": i,
            },
        }
        yield _build_sample(cfg, spec, np.random.default_rng(seed + 100_000 + i))


def _field_coefficients(cfg: PSFConfig, ab: AberrationSpec,
                        rng: np.random.Generator) -> list[tuple[float, float, dict[int, float]]]:
    ny, nx = cfg.field.points
    if cfg.field.variation <= 0.0 or ny * nx == 1:
        return [(0.0, 0.0, ab.to_raw_osa())]

    modes = list(range(3, cfg.aberration.M + 1))
    bounds = {j: _mode_bound(cfg, j) for j in modes}
    slopes = {j: (float(rng.normal()), float(rng.normal())) for j in modes}
    base = ab.to_raw_osa()
    fy = np.linspace(-1.0, 1.0, ny)
    fx = np.linspace(-1.0, 1.0, nx)
    out = []
    for y in fy:
        for x in fx:
            coeffs = {}
            for j in modes:
                c = base.get(j, 0.0) + cfg.field.variation * bounds[j] * (
                    slopes[j][0] * x + slopes[j][1] * y)
                if abs(c) > 1e-12:
                    coeffs[j] = c
            out.append((float(x), float(y), coeffs))
    return out


def _disk_kernel(radius_px: float) -> np.ndarray:
    r = int(np.ceil(radius_px))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return ((x * x + y * y) <= radius_px ** 2).astype(np.float64)


def apply_pinhole(psf: np.ndarray, radius_px: float) -> np.ndarray:
    """Effective confocal PSF: h * (h ⊗ P), P a binary disk."""
    if radius_px <= 0:
        return psf
    kernel = _disk_kernel(radius_px)
    detected = convolve_same(psf, kernel)
    effective = np.maximum(psf, 0.0) * np.maximum(detected, 0.0)
    total = effective.sum()
    return (effective / total if total > 0 else psf).astype(np.float32)


def render_sample(cfg: PSFConfig, sample: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    _configure_torch(cfg)
    params: MicroscopeParams = sample["params"]
    r = cfg.render
    fields = sample["fields"]
    ny, nx = cfg.field.points
    psfs = []
    for _, _, coeffs in fields:
        ab = AberrationSpec.from_raw_osa(coeffs, params.wavelength_nm)
        psf = GibsonLanniPSF(params, ab, device=r.device).render(
            z_um=sample["z_um"], normalize=r.normalize, center=r.center)
        psfs.append(psf.astype(np.float32))

    if sample["meta"]["imaging_mode"] == "confocal":
        radius = sample["meta"].get("pinhole_radius_px") or 0.0
        psfs = [apply_pinhole(p, radius) for p in psfs]

    grid = np.stack(psfs).reshape(ny, nx, psfs[0].shape[0], psfs[0].shape[1])
    meta = dict(sample["meta"])
    meta.update({"field_points": [ny, nx],
                 "field_variation": float(cfg.field.variation),
                 "psf_shape": list(grid.shape)})
    return grid, meta


# --------------------------------------------------------------------------
# per-sample visualisation
# --------------------------------------------------------------------------

_VIS_LUT = None
_VIS_FONT = None


def _vis_assets(size: int):
    global _VIS_LUT, _VIS_FONT
    import matplotlib
    from PIL import ImageFont
    if _VIS_LUT is None:
        cmap = matplotlib.colormaps["inferno"]
        _VIS_LUT = (cmap(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    if _VIS_FONT is None:
        for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                     "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
            try:
                _VIS_FONT = ImageFont.truetype(path, 11)
                break
            except OSError:
                continue
        else:
            _VIS_FONT = ImageFont.load_default()
    return _VIS_LUT, _VIS_FONT


def save_psf_visual(path: str | Path, psf: np.ndarray, meta: dict,
                    size: int = 256) -> Path:
    """Write a per-sample PNG with an inferno rendering and a short caption."""
    from PIL import Image, ImageDraw

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    psf = np.asarray(psf, dtype=np.float64)
    c = min(97, psf.shape[0], psf.shape[1])
    y0, x0 = (psf.shape[0] - c) // 2, (psf.shape[1] - c) // 2
    psf = psf[y0:y0 + c, x0:x0 + c]
    lut, font = _vis_assets(size)
    a = np.clip(psf, 0, None)
    peak = float(a.max())
    if peak > 0:
        a = a / peak
    a = a ** 0.45
    rgb = lut[np.clip((a * 255).astype(np.int16), 0, 255)]
    img = Image.fromarray(rgb).resize((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size + 34), (8, 8, 8))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    mode = "conf" if meta.get("imaging_mode") == "confocal" else "wf"
    line1 = (f"#{meta.get('index', 0):05d} {meta.get('objective') or ''} "
             f"NA={meta.get('na', 0):.2f}")
    line2 = (f"{mode} z={meta.get('z_um', 0):.1f}um "
             f"rms={meta.get('rms_rad', 0):.2f} "
             f"S(Z)={meta.get('strehl_zernike', 0):.2f}")
    draw.text((4, size + 2), line1, fill=(230, 230, 230), font=font)
    draw.text((4, size + 17), line2, fill=(180, 180, 180), font=font)
    canvas.save(path)
    return path


def _split_labels(n: int, splits: dict[str, float],
                  rng: np.random.Generator) -> np.ndarray:
    names = list(splits)
    if not names:
        return np.array(["all"] * n)
    order = rng.permutation(n)
    cuts = np.cumsum([int(round(splits[k] * n)) for k in names])
    cuts[-1] = n
    labels = np.empty(n, dtype=object)
    start = 0
    for k, cut in zip(names, cuts):
        labels[order[start:cut]] = k
        start = cut
    labels[start:] = names[-1] if names else "all"
    return labels


def _save_preview(cfg: PSFConfig, arr: np.ndarray, records: list[dict],
                  path: Path, count: int) -> Path | None:
    if not path:
        return None
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    n = min(count, arr.shape[0])
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 3.0 * rows),
                             facecolor="white", squeeze=False)
    ny, nx = cfg.field.points
    picks = (np.linspace(0, arr.shape[0] - 1, n).astype(int)
             if arr.shape[0] > n else np.arange(n))
    for j, i in enumerate(picks):
        ax = axes[j // cols, j % cols]
        img = np.asarray(arr[i, ny // 2, nx // 2], dtype=np.float64)
        img = img / max(float(img.max()), 1e-12)
        ax.imshow(img, cmap="inferno", norm=PowerNorm(0.35))
        m = records[i]
        mode = "conf" if m.get("imaging_mode") == "confocal" else "wf"
        ax.set_title(f"{m.get('objective') or ''} {mode} NA={m['na']:.2f}\n"
                     f"z={m['z_um']:.0f}µm, rms={m['rms_rad']:.2f}", fontsize=7)
        ax.axis("off")
    for j in range(n, rows * cols):
        axes[j // cols, j % cols].axis("off")
    fig.suptitle(cfg.name, fontsize=11)
    fig.tight_layout(h_pad=1.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def save_preview(cfg: PSFConfig, arr: np.ndarray, records: list[dict],
                 path: str | Path | None = None) -> Path | None:
    return _save_preview(cfg, arr, records,
                         Path(path or cfg.dataset.preview_path or "preview.png"),
                         cfg.dataset.preview_count)


def generate(cfg: PSFConfig, progress: bool = True) -> tuple[np.ndarray, Any, Path]:
    """Generate a PSF dataset; returns (memmap/array, dataframe, out_dir)."""
    import pandas as pd
    import yaml

    _configure_torch(cfg)
    rng = np.random.default_rng(cfg.dataset.seed)
    out_dir = Path(cfg.dataset.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = cfg.dataset.n_samples
    ny, nx = cfg.field.points
    h = w = cfg.render.n_pix_psf
    dtype = np.float16 if cfg.render.dtype == "float16" else np.float32

    if cfg.dataset.save_format == "stack_npy":
        arr = np.lib.format.open_memmap(out_dir / "psfs.npy", mode="w+",
                                        dtype=dtype, shape=(n, ny, nx, h, w))
    else:
        arr = np.empty((n, ny, nx, h, w), dtype=dtype)

    records: list[dict] = []
    if cfg.dataset.design == "grid":
        samples = grid_samples(cfg)
    else:
        samples = (sample_configuration(cfg, rng) for _ in range(n))

    visuals_dir = out_dir / "visuals"
    for i, sample in enumerate(samples):
        psf, meta = render_sample(cfg, sample)
        meta["index"] = i
        arr[i] = psf.astype(dtype)
        if cfg.dataset.save_visuals:
            rel = Path("visuals") / f"{i:05d}.png"
            save_psf_visual(out_dir / rel, psf[ny // 2, nx // 2], meta,
                            size=cfg.dataset.visual_size)
            meta["visual"] = str(rel)
        records.append(meta)
        if progress and (i + 1) % max(1, n // 20) == 0:
            print(f"  {i + 1}/{n}")

    if cfg.dataset.save_format == "stack_npy":
        arr.flush()
    else:
        files_dir = out_dir / "psfs"
        files_dir.mkdir(exist_ok=True)
        for i, rec in enumerate(records):
            p = files_dir / f"{i:06d}.npy"
            np.save(p, arr[i])
            rec["file"] = str(p)

    splits = _split_labels(n, cfg.dataset.splits,
                           np.random.default_rng(cfg.dataset.seed + 1))
    for rec, sp in zip(records, splits):
        rec["split"] = str(sp)

    df = pd.DataFrame(records)
    if cfg.dataset.save_metadata:
        df.to_parquet(out_dir / "metadata.parquet", index=False)
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))
    save_preview(cfg, arr, records)
    return arr, df, out_dir

"""PSF conditions of the mini-benchmark.

Zernike levels follow DeAbe (Guo et al., Nat. Commun. 2024, Eq. 2): the
coefficients are quoted **on the non-normalised OSA basis, in radians of
phase**, where the polynomial reaches 1 at the pupil edge.  DeAbe allows
|c| <= 0.5 rad for Z=3..14 and |c| <= 1.5 rad for defocus (Z=4) and primary
spherical (Z=12).  ``AberrationSpec.from_raw_osa`` converts them to our
RMS-normalised basis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from psf import (
    AberrationSpec, GibsonLanniPSF, MicroscopeParams, crop_center,
    sample_aberrations_deabe,
)

__all__ = ["Condition", "ConditionSet", "default_conditions"]

PSF_SIZE = 161         # px, cropped from the generated 255x255 PSF
PUPIL = 512

# DeAbe upper bounds, radians on the raw OSA basis.
BOUND = 0.5
BOUND_LOW = 1.5


def _gaussian_psf(size: int, sigma: float) -> np.ndarray:
    c = size // 2
    y, x = np.mgrid[0:size, 0:size]
    psf = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2.0 * sigma ** 2))
    return (psf / psf.sum()).astype(np.float32)


def _motion_psf(size: int, length: float, angle_deg: float,
                thickness: float = 0.7) -> np.ndarray:
    c = size // 2
    y, x = np.mgrid[0:size, 0:size]
    x = x - c
    y = y - c
    a = np.deg2rad(angle_deg)
    along = x * np.cos(a) + y * np.sin(a)
    perp = -x * np.sin(a) + y * np.cos(a)
    psf = np.exp(-0.5 * (perp / thickness) ** 2) * (np.abs(along) <= length / 2.0)
    if psf.sum() <= 0:
        raise ValueError("empty motion kernel")
    return (psf / psf.sum()).astype(np.float32)


@dataclass
class Condition:
    """One degradation condition: a PSF plus its generating parameters."""

    name: str
    family: str                       # none | gaussian | motion | zernike | gibson_lanni
    params: dict = field(default_factory=dict)
    size: int = PSF_SIZE

    @cached_property
    def aberrations(self) -> AberrationSpec | None:
        if self.family != "zernike":
            return None
        p = MicroscopeParams(**self.params["microscope"])
        if "coefficients_rms_noll" in self.params:
            return AberrationSpec.from_noll(self.params["coefficients_rms_noll"],
                                            p.wavelength_nm)
        return AberrationSpec.from_raw_osa(self.params["coefficients_raw_osa"],
                                           p.wavelength_nm)

    @cached_property
    def psf(self) -> np.ndarray:
        if self.family == "none":
            psf = np.zeros((self.size, self.size), dtype=np.float32)
            psf[self.size // 2, self.size // 2] = 1.0
            return psf
        if self.family == "gaussian":
            return _gaussian_psf(self.size, float(self.params["sigma"]))
        if self.family == "motion":
            return _motion_psf(self.size, float(self.params["length"]),
                               float(self.params["angle_deg"]))
        if self.family in ("zernike", "gibson_lanni"):
            p = MicroscopeParams(**self.params["microscope"])
            psf = GibsonLanniPSF(p, self.aberrations).render(
                z_um=self.params.get("z_um", 0.0))
            psf = crop_center(psf, self.size)
            return (psf / psf.sum()).astype(np.float32)
        raise ValueError(f"unknown family {self.family!r}")

    @property
    def strehl(self) -> float | None:
        return self.aberrations.strehl_approx if self.aberrations else None

    def meta(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "params": self.params,
            "psf_size": self.size,
            "strehl_approx": self.strehl,
            "aberrations": self.aberrations.to_dict() if self.aberrations else None,
            "psf_energy_in_crop": float(self.psf.sum()),
        }


@dataclass
class ConditionSet:
    conditions: list[Condition]

    def __iter__(self):
        return iter(self.conditions)

    def __len__(self) -> int:
        return len(self.conditions)

    def names(self) -> list[str]:
        return [c.name for c in self.conditions]

    def meta(self) -> dict:
        return {c.name: c.meta() for c in self.conditions}


def _microscope(**kw) -> dict:
    base = dict(na=1.3, wavelength_nm=520.0, pixel_nm=65.0, n_s=1.33,
                n_i=1.515, n_g=1.515, n_pix_pupil=PUPIL, n_pix_psf=255,
                gibson_lanni=True)
    base.update(kw)
    return base


def _zernike(name: str, coeffs_raw_osa: dict[int, float]) -> Condition:
    return Condition(name, "zernike",
                     {"microscope": _microscope(),
                      "coefficients_raw_osa": coeffs_raw_osa})


def _zernike_rms(name: str, noll_j: int, rms: float) -> Condition:
    """Single mode at a fixed total RMS (physical severity ladder)."""
    return Condition(name, "zernike",
                     {"microscope": _microscope(),
                      "coefficients_rms_noll": {noll_j: rms}})


def _mix_condition(name: str, rng: np.random.Generator, M: int = 14) -> Condition:
    ab = sample_aberrations_deabe(rng, M=M, wavelength_ref_nm=520.0)
    return _zernike(name, ab.to_raw_osa())


def default_conditions(preset: str = "pilot") -> ConditionSet:
    """The degradation grid of the mini-benchmark.

    ``pilot``  - 6 conditions to validate the pipeline (cheap on CPU).
    ``full``   - single-mode DeAbe bounds, a stress level (2x), mixed draws,
                 Gaussian and motion baselines.
    """
    conds: list[Condition] = [Condition("ideal", "none")]

    if preset == "pilot":
        conds += [
            Condition("gauss_s1.5", "gaussian", {"sigma": 1.5}),
            Condition("gauss_s2.5", "gaussian", {"sigma": 2.5}),
            _zernike_rms("z_defocus_r0.8", 4, 0.8),
            _zernike_rms("z_astig_r0.8", 6, 0.8),
            _zernike_rms("z_coma_r0.8", 8, 0.8),
            _zernike_rms("z_spherical_r0.8", 11, 0.8),
            _mix_condition("z_mix_deabe", np.random.default_rng(20261123)),
        ]
        return ConditionSet(conds)

    if preset != "full":
        raise ValueError(f"unknown preset {preset!r}")

    for sigma in (1.0, 1.5, 2.5):
        conds.append(Condition(f"gauss_s{sigma}", "gaussian", {"sigma": sigma}))

    # single-mode severity ladder: fixed RMS, so Strehl is comparable across
    # modes (0.4 rad -> ~0.85, 0.8 rad -> ~0.53).  The equivalent DeAbe-style
    # raw coefficient is written into the metadata by to_raw_osa().
    modes = [("defocus", 4), ("astig", 6), ("coma", 8), ("spherical", 11)]
    for label, j in modes:
        for rms in (0.4, 0.8):
            conds.append(_zernike_rms(f"z_{label}_r{rms}", j, rms))

    rng = np.random.default_rng(20261123)
    for k in range(2):
        conds.append(_mix_condition(f"z_mix_deabe_{k}", rng))

    for z in (5.0, 10.0, 20.0):
        conds.append(Condition(f"gl_z{int(z)}", "gibson_lanni",
                               {"microscope": _microscope(), "z_um": z}))
    for length in (15.0, 25.0):
        conds.append(Condition(f"motion_l{int(length)}_a30", "motion",
                               {"length": length, "angle_deg": 30.0}))
    return ConditionSet(conds)

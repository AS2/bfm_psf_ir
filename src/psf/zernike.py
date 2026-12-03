"""Zernike polynomials with an explicit, documented convention.

Basis
-----
Orthonormal Zernike polynomials on the unit disk (Noll normalization):

    Z_n^0(rho, phi) = sqrt(n + 1) * R_n^0(rho)
    Z_n^m(rho, phi) = sqrt(2 (n + 1)) * R_n^|m|(rho) * cos(m phi),  m > 0
    Z_n^m(rho, phi) = sqrt(2 (n + 1)) * R_n^|m|(rho) * sin(|m| phi), m < 0

so that <Z_i, Z_j> = delta_ij with the area measure dA/pi.  A coefficient is
therefore an RMS wavefront error in radians at the reference wavelength.

Two indexings are supported:

* ``noll`` -- 1-based Noll index (j=1 piston, j=4 defocus, j=5/6 astigmatism,
  j=7/8 coma, j=11 primary spherical).  This is the default because it is the
  convention most papers on microscopy/camera aberrations quote.
* ``osa``  -- 0-based OSA/ANSI index (j=0 piston, j=3 astigmatism, j=4 defocus,
  j=5 astigmatism, j=6/7 trefoil/coma, ...).  Handy to interoperate with
  ``psf_generator`` / ``zernikepy``.

The phase sign is exp(+i * phase), matching ``psf_generator``'s
``special_phase_mask``.  Flipping the sign of odd modes (coma, trefoil) mirrors
the PSF, so keep this convention when generating and fitting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np

__all__ = [
    "noll_to_nm", "nm_to_noll", "osa_to_nm", "nm_to_osa",
    "zernike_radial", "zernike", "zernike_phase",
    "AberrationSpec", "sample_aberrations",
    "sample_aberrations_deabe", "sample_aberrations_deabe_plus",
    "DEABE_BOUND", "DEABE_BOUND_LOW_ORDER", "DEABE_M",
    "NOL_LABELS", "MODES_BY_N",
]


# --------------------------------------------------------------------------
# index conversions
# --------------------------------------------------------------------------

def noll_to_nm(j: int) -> tuple[int, int]:
    """1-based Noll index -> (n, m).  j=1 is piston."""
    if j < 1:
        raise ValueError(f"Noll index is 1-based, got {j}")
    n = math.ceil((-3.0 + math.sqrt(9.0 + 8.0 * (j - 1))) / 2.0)
    s = j - n * (n + 1) // 2          # 1..n+1, position inside the radial shell
    if n % 2 == 0 and s == 1:
        m = 0
    else:
        if n % 2 == 1:
            amag = s if s % 2 == 1 else s - 1
        else:
            amag = s if s % 2 == 0 else s - 1
        m = amag if j % 2 == 0 else -amag
    if abs(m) > n or (n - abs(m)) % 2:
        raise RuntimeError(f"internal Noll mapping error for j={j}: n={n}, m={m}")
    return n, m


def nm_to_noll(n: int, m: int) -> int:
    """(n, m) -> 1-based Noll index.

    Within a radial shell the two modes sharing |m| occupy consecutive Noll
    indices and the sign of m alternates with the parity of j (j even -> m>0).
    """
    _check_nm(n, m)
    j0 = n * (n + 1) // 2 + 1
    if m == 0:
        return j0
    for s in (abs(m), abs(m) + 1):
        j = j0 + s - 1
        if ((j % 2 == 0) == (m > 0)) and noll_to_nm(j)[1] == m:
            return j
    raise RuntimeError(f"internal Noll inverse error for n={n}, m={m}")


def osa_to_nm(j: int) -> tuple[int, int]:
    """0-based OSA/ANSI index -> (n, m).  j=0 is piston."""
    if j < 0:
        raise ValueError(f"OSA index is non-negative, got {j}")
    n = math.ceil((-3.0 + math.sqrt(9.0 + 8.0 * j)) / 2.0)
    m = 2 * j - n * (n + 2)
    _check_nm(n, m)
    return n, m


def nm_to_osa(n: int, m: int) -> int:
    """(n, m) -> 0-based OSA/ANSI index."""
    _check_nm(n, m)
    return (n * (n + 2) + m) // 2


def _check_nm(n: int, m: int) -> None:
    if n < 0 or abs(m) > n or (n - abs(m)) % 2:
        raise ValueError(f"invalid Zernike indices n={n}, m={m}")


# --------------------------------------------------------------------------
# polynomials
# --------------------------------------------------------------------------

def zernike_radial(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    """Radial polynomial R_n^|m|(rho), no normalization."""
    m = abs(m)
    out = np.zeros_like(rho, dtype=np.float64)
    for k in range((n - m) // 2 + 1):
        c = (-1) ** k * math.comb(n - k, k) * math.comb(n - 2 * k, (n - m) // 2 - k)
        out += c * rho ** (n - 2 * k)
    return out


def norm_factor(n: int, m: int) -> float:
    return math.sqrt(n + 1.0) if m == 0 else math.sqrt(2.0 * (n + 1.0))


def zernike(n: int, m: int, rho: np.ndarray, phi: np.ndarray,
            outside: float = 0.0) -> np.ndarray:
    """Orthonormal Zernike polynomial Z_n^m on the unit disk."""
    _check_nm(n, m)
    z = norm_factor(n, m) * zernike_radial(n, m, rho)
    if m > 0:
        z = z * np.cos(m * phi)
    elif m < 0:
        z = z * np.sin(-m * phi)
    return np.where(rho <= 1.0, z, outside)


def pupil_mesh(n_pix: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cartesian grid on [-1, 1]^2 plus polar coordinates and disk mask."""
    x = np.linspace(-1.0, 1.0, n_pix)
    xx, yy = np.meshgrid(x, x, indexing="xy")
    rho = np.hypot(xx, yy)
    phi = np.arctan2(yy, xx)
    return xx, yy, rho, phi


def zernike_phase(modes: Iterable[tuple[int, int, float]], n_pix: int) -> np.ndarray:
    """Sum of a_j * Z_{n_j}^{m_j} over the pupil, in radians."""
    _, _, rho, phi = pupil_mesh(n_pix)
    phase = np.zeros((n_pix, n_pix), dtype=np.float64)
    for n, m, a in modes:
        if a:
            phase += a * zernike(n, m, rho, phi)
    return phase


# --------------------------------------------------------------------------
# aberration container
# --------------------------------------------------------------------------

# Human-readable names for the Noll modes used in the project.
NOL_LABELS: dict[int, str] = {
    1: "piston",
    2: "tilt x",
    3: "tilt y",
    4: "defocus",
    5: "astigmatism 45",
    6: "astigmatism 0",
    7: "coma y",
    8: "coma x",
    9: "trefoil y",
    10: "trefoil x",
    11: "spherical",
    12: "2nd astigmatism 0",
    13: "2nd astigmatism 45",
    14: "quadrafoil 0",
    15: "quadrafoil 45",
}

MODES_BY_N: dict[int, list[tuple[int, int]]] = {
    n: [(n, m) for m in range(-n, n + 1, 2)] for n in range(0, 11)
}


@dataclass
class AberrationSpec:
    """A set of Zernike coefficients (RMS radians at the reference wavelength)."""

    coefficients: dict[int, float] = field(default_factory=dict)
    basis: str = "noll"
    wavelength_ref_nm: float = 520.0

    def __post_init__(self) -> None:
        if self.basis not in ("noll", "osa"):
            raise ValueError(f"basis must be 'noll' or 'osa', got {self.basis!r}")
        self.coefficients = {int(k): float(v) for k, v in self.coefficients.items()}
        # validate
        for j in self.coefficients:
            self.nm(j)

    # -- conversion ------------------------------------------------------
    def nm(self, j: int) -> tuple[int, int]:
        return noll_to_nm(j) if self.basis == "noll" else osa_to_nm(j)

    def index(self, n: int, m: int) -> int:
        return nm_to_noll(n, m) if self.basis == "noll" else nm_to_osa(n, m)

    def as_noll(self) -> dict[int, float]:
        out: dict[int, float] = {}
        for j, a in self.coefficients.items():
            n, m = self.nm(j)
            out[nm_to_noll(n, m)] = out.get(nm_to_noll(n, m), 0.0) + a
        return out

    def as_modes(self) -> list[tuple[int, int, float]]:
        return [(n, m, a) for (n, m), a in
                ((self.nm(j), a) for j, a in sorted(self.coefficients.items()))]

    # -- physics ---------------------------------------------------------
    def phase(self, n_pix: int, wavelength_nm: float | None = None) -> np.ndarray:
        """Pupil phase in radians at ``wavelength_nm`` (default: reference)."""
        scale = 1.0
        if wavelength_nm is not None:
            scale = self.wavelength_ref_nm / float(wavelength_nm)
        return zernike_phase(self.as_modes(), n_pix) * scale

    @property
    def rms(self) -> float:
        """Total RMS wavefront error in radians (basis is orthonormal)."""
        return float(np.sqrt(sum(a * a for a in self.coefficients.values())))

    @property
    def strehl_approx(self) -> float:
        """Maréchal approximation exp(-rms^2)."""
        return float(np.exp(-self.rms ** 2))

    def with_rms(self, rms: float) -> "AberrationSpec":
        """Rescale all coefficients to a target total RMS."""
        cur = self.rms
        if cur == 0:
            raise ValueError("cannot rescale a zero aberration set")
        k = float(rms) / cur
        return AberrationSpec({j: a * k for j, a in self.coefficients.items()},
                              self.basis, self.wavelength_ref_nm)

    def to_dict(self) -> dict:
        return {
            "basis": self.basis,
            "wavelength_ref_nm": self.wavelength_ref_nm,
            "rms": self.rms,
            "strehl_approx": self.strehl_approx,
            "coefficients": [
                {"index": j, "n": self.nm(j)[0], "m": self.nm(j)[1], "rms_rad": a,
                 "label": NOL_LABELS.get(j, "") if self.basis == "noll" else ""}
                for j, a in sorted(self.coefficients.items())
            ],
            "raw_osa_rad": self.to_raw_osa(),
        }

    @classmethod
    def from_noll(cls, coefficients: Mapping[int, float],
                  wavelength_ref_nm: float = 520.0) -> "AberrationSpec":
        return cls(dict(coefficients), "noll", wavelength_ref_nm)

    # -- raw (non-normalised, max=1) OSA convention ----------------------
    def to_raw_osa(self) -> dict[int, float]:
        """Coefficients on the *non-normalised* OSA basis, in radians.

        This is the convention used by DeAbe / DeAbePlus: the polynomial has
        max value 1 on the pupil edge, so ``c=1 rad`` is *not* 1 rad RMS.
        """
        out: dict[int, float] = {}
        for j, a in self.coefficients.items():
            n, m = self.nm(j)
            out[nm_to_osa(n, m)] = a * norm_factor(n, m)
        return {p: out[p] for p in sorted(out)}

    @classmethod
    def from_raw_osa(cls, coefficients_rad: Mapping[int, float],
                     wavelength_ref_nm: float = 520.0) -> "AberrationSpec":
        """Build from DeAbe-style coefficients ``c_p`` (radians, raw basis)."""
        rms: dict[int, float] = {}
        for p, c in coefficients_rad.items():
            n, m = osa_to_nm(int(p))
            rms[int(p)] = float(c) / norm_factor(n, m)
        return cls(rms, "osa", wavelength_ref_nm)


def sample_aberrations(
    rng: np.random.Generator,
    rms_total: float = 0.5,
    max_n: int = 4,
    prior: str = "kolmogorov",
    n_sparse: int = 4,
) -> AberrationSpec:
    """Draw a random aberration set with a fixed total RMS.

    prior:
      * ``kolmogorov`` -- per-mode sigma proportional to (n+1)^(-11/6)
        (Noll's classical turbulence spectrum);
      * ``uniform``    -- equal per-mode sigma;
      * ``sparse``     -- only ``n_sparse`` random non-piston modes.
    """
    modes: list[tuple[int, int]] = []
    for n in range(1, max_n + 1):
        modes.extend(MODES_BY_N[n])
    if not modes:
        raise ValueError("max_n must be >= 1")

    if prior == "sparse":
        picked = rng.choice(len(modes), size=min(n_sparse, len(modes)), replace=False)
        modes = [modes[i] for i in sorted(picked)]
        sig = np.ones(len(modes))
    elif prior == "uniform":
        sig = np.ones(len(modes))
    elif prior == "kolmogorov":
        sig = np.array([(n + 1.0) ** (-11.0 / 6.0) for n, _ in modes])
    else:
        raise ValueError(f"unknown prior {prior!r}")

    a = rng.normal(size=len(modes)) * sig
    a *= float(rms_total) / np.sqrt(np.sum(a * a))
    coeffs = {nm_to_noll(n, m): float(v) for (n, m), v in zip(modes, a)}
    return AberrationSpec(coeffs, basis="noll")

# --------------------------------------------------------------------------
# DeAbe priors
# --------------------------------------------------------------------------

#: DeAbe paper (Guo et al., Nat. Commun. 2024), Eq. (2):
#:   c_Z = 0                    for Z = 0, 1, 2 (piston, tilts)
#:   |c_Z| <= 1.5 rad           for Z = 4 (defocus), 12 (spherical)
#:   |c_Z| <= 0.5 rad           otherwise, 3 <= Z <= M
#: Indexing is OSA/ANSI 0-based; coefficients multiply the *non-normalised*
#: Zernike polynomials (max value 1 on the pupil edge), so they are not RMS.
DEABE_BOUND = 0.5
DEABE_BOUND_LOW_ORDER = 1.5
DEABE_M = 14


def sample_aberrations_deabe(
    rng: np.random.Generator,
    M: int = DEABE_M,
    bound: float = DEABE_BOUND,
    bound_defocus: float = DEABE_BOUND_LOW_ORDER,
    bound_spherical: float = DEABE_BOUND_LOW_ORDER,
    wavelength_ref_nm: float = 520.0,
    bounds: Mapping[int, float] | None = None,
    default_bound: float | None = None,
) -> AberrationSpec:
    """Draw coefficients exactly as in DeAbe Eq. (2).

    Uniform in [-bound, bound] for Z=3..M, with defocus (Z=4) and primary
    spherical (Z=12) allowed the wider [-1.5, 1.5] rad range.  Piston and
    tilts are zero.
    """
    raw: dict[int, float] = {}
    for p in range(3, int(M) + 1):
        if bounds is not None:
            b = float(bounds.get(p, default_bound if default_bound is not None else bound))
        else:
            b = bound
            if p == 4:
                b = bound_defocus
            elif p == 12:
                b = bound_spherical
        raw[p] = float(rng.uniform(-b, b))
    return AberrationSpec.from_raw_osa(raw, wavelength_ref_nm)


def sample_aberrations_deabe_plus(
    rng: np.random.Generator,
    a_um: float = 0.05,
    defocus_um: float = 0.15,
    sphe_base_um: float = 0.10,
    sphe_range_um: float = 0.15,
    wavelength_um: float = 0.532,
    p_max: int = 15,
    high_order_from: int = 15,
    high_order_scale: float = 0.5,
    wavelength_ref_nm: float | None = None,
) -> AberrationSpec:
    """Draw coefficients as in ``DeAbePlus/mScripts/test_gen_simu_3Dimage.m``.

    Differences from the paper prior:
      * all modes are uniform in +/- 0.05 um OPD (about +/- 0.59 rad at 532 nm);
      * defocus is uniform in +/- 0.15 um (about +/- 1.77 rad);
      * primary spherical is *biased away from zero*: sign * (base + range * u)
        with base 0.1 um, range 0.15 um — real datasets rarely sit at zero SA;
      * modes above ``high_order_from`` are attenuated by ``high_order_scale``
        (the ``random2`` option).
    """
    raw_rad: dict[int, float] = {}
    for p in range(3, int(p_max) + 1):
        if p in (4, 12):
            continue
        scale = high_order_scale if p >= high_order_from else 1.0
        c_um = float(rng.uniform(-a_um, a_um)) * scale
        raw_rad[p] = 2.0 * np.pi * c_um / wavelength_um

    raw_rad[4] = 2.0 * np.pi * float(rng.uniform(-defocus_um, defocus_um)) / wavelength_um

    u = float(rng.uniform(-1.0, 1.0))
    sign = 1.0 if u >= 0 else -1.0
    c_sphe_um = sign * sphe_base_um + sphe_range_um * u
    raw_rad[12] = 2.0 * np.pi * c_sphe_um / wavelength_um

    ref = wavelength_ref_nm if wavelength_ref_nm is not None else wavelength_um * 1000.0
    return AberrationSpec.from_raw_osa(raw_rad, ref)

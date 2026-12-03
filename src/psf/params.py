"""Physical parameters of a microscope / lens used by the PSF generator."""
from __future__ import annotations

from dataclasses import asdict, dataclass

__all__ = ["MicroscopeParams"]


@dataclass(frozen=True)
class MicroscopeParams:
    """Optical configuration of a widefield/confocal acquisition.

    All lengths are in nanometres unless the field name says otherwise
    (``z_p_um`` is in micrometres to match the acquisition metadata).
    """

    na: float = 1.3
    wavelength_nm: float = 520.0
    pixel_nm: float = 65.0

    # stratified medium: sample / immersion / coverslip
    n_s: float = 1.33          # sample (water-like)
    n_i: float = 1.515         # immersion oil
    n_g: float = 1.515         # coverslip glass
    t_g_nm: float = 170_000.0  # coverslip thickness
    n_i0: float | None = None  # design immersion index (None -> n_i)
    n_g0: float | None = None  # design coverslip index (None -> n_g)
    t_i0_nm: float = 100_000.0 # design immersion working distance

    # sampling of the numerical model
    n_pix_pupil: int = 512
    n_pix_psf: int = 255

    # physics switches
    apod_factor: bool = False
    sz_correction: bool = True
    gibson_lanni: bool = True
    polychromatic: bool = False
    emission_bandwidth_nm: float = 40.0
    n_wavelengths: int = 5

    def __post_init__(self) -> None:
        if not 0 < self.na <= self.n_i:
            raise ValueError(f"NA={self.na} must be in (0, n_i={self.n_i}]")
        if self.wavelength_nm <= 0 or self.pixel_nm <= 0:
            raise ValueError("wavelength and pixel size must be positive")
        if self.n_pix_pupil < 64:
            raise ValueError("n_pix_pupil is too small")
        if self.n_pix_psf < 16:
            raise ValueError("n_pix_psf is too small")

    @property
    def fov_um(self) -> float:
        return self.pixel_nm * self.n_pix_psf / 1000.0

    @property
    def cutoff_na(self) -> float:
        """Spatial cutoff frequency in cycles / pixel (2 NA / lambda)."""
        return 2.0 * self.na * self.pixel_nm / self.wavelength_nm

    def replace(self, **kwargs) -> "MicroscopeParams":
        return MicroscopeParams(**{**asdict(self), **kwargs})

    def as_dict(self) -> dict:
        d = asdict(self)
        d["fov_um"] = self.fov_um
        return d

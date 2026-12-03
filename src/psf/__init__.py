"""PSF generation for the BFM-PSF image-restoration project.

Typical use::

    from psf import MicroscopeParams, AberrationSpec, GibsonLanniPSF

    p = MicroscopeParams(na=1.3, wavelength_nm=520, pixel_nm=65, n_s=1.33, z_p_um=0)
    a = AberrationSpec.from_noll({4: 0.5, 6: -0.3, 11: 0.2})   # RMS radians
    psf = GibsonLanniPSF(p, a).render()
"""
from .params import MicroscopeParams
from .zernike import (
    AberrationSpec, NOL_LABELS, noll_to_nm, nm_to_noll, osa_to_nm, nm_to_osa,
    sample_aberrations, sample_aberrations_deabe, sample_aberrations_deabe_plus,
    zernike, zernike_phase,
)
from .generator import GibsonLanniPSF, crop_center, make_psfs
from .convolve import (
    add_gaussian_noise, add_poisson_noise, convolve_same, convolve_varying, corrupt,
)
from .targets import siemens_star, slanted_edge, dot_grid, checkerboard
from .io import save_psf, load_psf
from .config import (
    AberrationConfig, DatasetConfig, FieldConfig, FluorophoreConfig,
    MediumConfig, ObjectiveConfig, OpticalConfig, PSFConfig, RenderConfig,
)
from .pipeline import (
    apply_pinhole, generate, render_sample, sample_configuration, save_preview,
)

__all__ = [
    "MicroscopeParams", "AberrationSpec", "NOL_LABELS",
    "noll_to_nm", "nm_to_noll", "osa_to_nm", "nm_to_osa",
    "sample_aberrations", "sample_aberrations_deabe",
    "sample_aberrations_deabe_plus", "zernike", "zernike_phase",
    "GibsonLanniPSF", "crop_center", "make_psfs",
    "convolve_same", "convolve_varying", "corrupt",
    "add_gaussian_noise", "add_poisson_noise",
    "siemens_star", "slanted_edge", "dot_grid", "checkerboard",
    "save_psf", "load_psf",
    "PSFConfig", "OpticalConfig", "AberrationConfig", "RenderConfig",
    "ObjectiveConfig", "MediumConfig", "FluorophoreConfig",
    "FieldConfig", "DatasetConfig",
    "sample_configuration", "render_sample", "generate", "save_preview",
    "apply_pinhole",
]

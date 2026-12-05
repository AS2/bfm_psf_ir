"""Declarative configuration for PSF generation.

Everything that used to be a constant in the generation scripts lives here and
can be overridden from YAML / a notebook entry point:

* optical domain and parameter ranges (microscopy or camera),
* real objective / immersion / medium / fluorophore presets,
* aberration prior (DeAbe, DeAbePlus, none, explicit) with per-mode bounds,
* rendering resolution / device / dtype,
* optional field-dependent aberrations and confocal pinhole,
* dataset size, seed, splits and output paths.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

__all__ = [
    "Range", "ObjectiveConfig", "MediumConfig", "FluorophoreConfig",
    "AberrationConfig", "DeAbePlusConfig", "RenderConfig", "OpticalConfig",
    "FieldConfig", "DatasetConfig", "PSFConfig",
]


class Range(BaseModel):
    """Uniform range [low, high]."""

    low: float
    high: float

    @model_validator(mode="after")
    def _ordered(self):
        if self.high < self.low:
            raise ValueError(f"range high ({self.high}) < low ({self.low})")
        return self

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))

    @property
    def span(self) -> float:
        return self.high - self.low


# --------------------------------------------------------------------------
# microscopy presets
# --------------------------------------------------------------------------

class ObjectiveConfig(BaseModel):
    """A real microscope objective: NA and immersion are tied together."""

    name: str
    na: float
    n_i: float
    immersion: str = "air"
    t_i0_nm: float = 100_000.0
    z_max_um: float = 50.0
    weight: float = 1.0

    @model_validator(mode="after")
    def _check(self):
        if not 0.0 < self.na <= self.n_i:
            raise ValueError(f"{self.name}: NA={self.na} must be in (0, n_i={self.n_i}]")
        if self.z_max_um < 0:
            raise ValueError(f"{self.name}: z_max_um must be >= 0")
        if self.weight <= 0:
            raise ValueError(f"{self.name}: weight must be > 0")
        return self


class MediumConfig(BaseModel):
    """Sample medium / mounting medium."""

    name: str
    n_s: float
    weight: float = 1.0

    @model_validator(mode="after")
    def _check(self):
        if self.n_s <= 1.0:
            raise ValueError(f"{self.name}: n_s must be > 1")
        if self.weight <= 0:
            raise ValueError(f"{self.name}: weight must be > 0")
        return self


class FluorophoreConfig(BaseModel):
    """Common fluorescence emission line."""

    name: str
    emission_nm: float
    weight: float = 1.0

    @model_validator(mode="after")
    def _check(self):
        if not 300.0 <= self.emission_nm <= 1000.0:
            raise ValueError(f"{self.name}: emission_nm out of range")
        if self.weight <= 0:
            raise ValueError(f"{self.name}: weight must be > 0")
        return self


class DeAbePlusConfig(BaseModel):
    a_um: float = 0.05
    defocus_um: float = 0.15
    sphe_base_um: float = 0.10
    sphe_range_um: float = 0.15
    p_max: int = 15
    high_order_from: int = 15
    high_order_scale: float = 0.5


class AberrationConfig(BaseModel):
    prior: Literal["none", "deabe", "deabe_plus", "explicit"] = "deabe"
    # DeAbe-style global rescale of the total RMS wavefront error (radians).
    # In the original MATLAB recipe this is amMin..amMax = 0.5..2.0 rad.
    target_rms_rad: Range | None = None
    M: int = 14
    bound: float = 0.5
    bound_defocus: float = 1.5
    bound_spherical: float = 1.5
    bound_by_mode: dict[int, float] | None = None
    default_bound: float = 0.15
    zero_prob: float = 0.1
    explicit_raw_osa: dict[int, float] | None = None
    deabe_plus: DeAbePlusConfig = Field(default_factory=DeAbePlusConfig)

    @model_validator(mode="after")
    def _validate(self):
        if self.prior == "explicit" and not self.explicit_raw_osa:
            raise ValueError("prior='explicit' requires explicit_raw_osa")
        if self.M < 3:
            raise ValueError("M must be >= 3 (piston and tilts are excluded)")
        if not 0.0 <= self.zero_prob <= 1.0:
            raise ValueError("zero_prob must be in [0, 1]")
        if self.bound_by_mode is not None:
            for j, b in self.bound_by_mode.items():
                if int(j) < 0 or b < 0:
                    raise ValueError("bound_by_mode keys/values must be non-negative")
        if self.default_bound < 0:
            raise ValueError("default_bound must be non-negative")
        return self


class RenderConfig(BaseModel):
    n_pix_pupil: int = 256
    n_pix_psf: int = 161
    device: Literal["cpu", "cuda"] = "cpu"
    torch_threads: int = 4
    dtype: Literal["float32", "float16"] = "float32"
    center: bool = True
    normalize: bool = True
    sz_correction: bool = True


class OpticalConfig(BaseModel):
    domain: Literal["microscopy", "camera"] = "microscopy"

    # --- microscopy presets (preferred) ---------------------------------
    objectives: list[ObjectiveConfig] | None = None
    media: list[MediumConfig] | None = None
    fluorophores: list[FluorophoreConfig] | None = None
    coverslip_t_g_nm: Range | None = None
    sample_thickness_um: Range | None = None

    # --- fallback ranges (used when presets are absent) -----------------
    na: Range = Field(default_factory=lambda: Range(low=1.0, high=1.4))
    wavelength_nm: Range = Field(default_factory=lambda: Range(low=480, high=620))
    pixel_factor: Range = Field(default_factory=lambda: Range(low=0.5, high=1.0))
    pixel_nm: Range | None = None
    n_s_values: list[float] = Field(default_factory=lambda: [1.33, 1.38, 1.47])
    n_i: float = 1.515
    n_g: float | None = None
    n_i0: float | None = None
    n_g0: float | None = None
    t_g_nm: float = 170_000.0
    t_i0_nm: float = 100_000.0
    z_um: Range = Field(default_factory=lambda: Range(low=0.0, high=15.0))
    z_zero_prob: float = 0.35
    polychromatic_prob: float = 0.5
    bandwidth_nm: Range = Field(default_factory=lambda: Range(low=20.0, high=60.0))
    n_wavelengths: int = 3
    gibson_lanni: bool = True
    apod_factor: bool = True
    defocus_raw_rad: Range | None = None

    # --- confocal --------------------------------------------------------
    confocal_prob: float = 0.0
    pinhole_au: Range = Field(default_factory=lambda: Range(low=0.6, high=1.5))

    @model_validator(mode="after")
    def _check(self):
        if not 0.0 <= self.z_zero_prob <= 1.0:
            raise ValueError("z_zero_prob must be in [0, 1]")
        if not 0.0 <= self.polychromatic_prob <= 1.0:
            raise ValueError("polychromatic_prob must be in [0, 1]")
        if not 0.0 <= self.confocal_prob <= 1.0:
            raise ValueError("confocal_prob must be in [0, 1]")
        if self.objectives is not None and not self.objectives:
            raise ValueError("objectives must be non-empty when provided")
        if self.media is not None and not self.media:
            raise ValueError("media must be non-empty when provided")
        if self.fluorophores is not None and not self.fluorophores:
            raise ValueError("fluorophores must be non-empty when provided")
        return self


class FieldConfig(BaseModel):
    points: tuple[int, int] = (1, 1)
    variation: float = 0.0

    @model_validator(mode="after")
    def _check(self):
        if self.points[0] < 1 or self.points[1] < 1:
            raise ValueError("field.points must be >= 1")
        if self.variation < 0:
            raise ValueError("field.variation must be >= 0")
        return self

    @property
    def n_points(self) -> int:
        return self.points[0] * self.points[1]


class GridDesignConfig(BaseModel):
    """Deterministic balanced design for dataset generation."""

    families: list[str] = Field(default_factory=lambda: [
        "none", "defocus", "astigmatism", "coma", "trefoil", "spherical",
        "mixed_low", "mixed_all",
    ])
    severities: list[float] = Field(
        default_factory=lambda: [0.25, 0.5, 0.75, 1.0, 1.25])
    depth_bins: int = 5
    pinhole_levels: list[float] = Field(
        default_factory=lambda: [0.6, 0.8, 1.0, 1.2, 1.5])
    fluorophore_subset: list[str] | None = None

    @model_validator(mode="after")
    def _check(self):
        if not self.families:
            raise ValueError("grid.families must be non-empty")
        if not self.severities or any(s < 0 for s in self.severities):
            raise ValueError("grid.severities must be non-empty and >= 0")
        if self.depth_bins < 1:
            raise ValueError("grid.depth_bins must be >= 1")
        if not self.pinhole_levels or any(p <= 0 for p in self.pinhole_levels):
            raise ValueError("grid.pinhole_levels must be non-empty and > 0")
        return self


class DatasetConfig(BaseModel):
    n_samples: int = 100
    seed: int = 0
    design: Literal["random", "grid"] = "random"
    grid: GridDesignConfig = Field(default_factory=GridDesignConfig)
    splits: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1})
    out_dir: str = "data/processed/psf_dataset"
    save_format: Literal["stack_npy", "per_file"] = "stack_npy"
    save_metadata: bool = True
    save_visuals: bool = True
    visual_size: int = 256
    preview_count: int = 12
    preview_path: str | None = "docs/assets/psf_generation_preview.png"

    @model_validator(mode="after")
    def _validate(self):
        if self.n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        if self.splits:
            total = sum(self.splits.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"splits must sum to 1, got {total}")
            if any(v < 0 for v in self.splits.values()):
                raise ValueError("split fractions must be non-negative")
        return self


class PSFConfig(BaseModel):
    name: str = "psf_dataset"
    optical: OpticalConfig = Field(default_factory=OpticalConfig)
    aberration: AberrationConfig = Field(default_factory=AberrationConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    field: FieldConfig = Field(default_factory=FieldConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)

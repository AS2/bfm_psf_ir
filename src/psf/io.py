"""Saving and loading PSFs and benchmark artefacts with metadata sidecars."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

__all__ = ["save_psf", "load_psf", "save_gray16", "load_gray", "write_json"]


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)!r}")


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                               default=_json_default))


def save_psf(path: str | Path, psf: np.ndarray, meta: dict | None = None) -> Path:
    """Save ``psf`` as .npy next to a .json sidecar."""
    path = Path(path)
    if path.suffix != ".npy":
        path = path.with_suffix(".npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(psf, dtype=np.float32))
    if meta is not None:
        write_json(path.with_suffix(".json"), meta)
    return path


def load_psf(path: str | Path) -> tuple[np.ndarray, dict | None]:
    path = Path(path)
    psf = np.load(path)
    sidecar = path.with_suffix(".json")
    meta = json.loads(sidecar.read_text()) if sidecar.exists() else None
    return psf, meta


def save_gray16(path: str | Path, img: np.ndarray, vmin: float = 0.0,
                vmax: float = 1.0) -> Path:
    """Save a float image as 16-bit grayscale PNG (values clipped to [vmin, vmax])."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.clip((np.asarray(img, dtype=np.float64) - vmin) / (vmax - vmin), 0, 1)
    Image.fromarray(np.round(a * 65535).astype(np.uint16)).save(path)
    return path


def load_gray(path: str | Path) -> np.ndarray:
    """Load an 8- or 16-bit grayscale image as float64 in [0, 1]."""
    a = np.asarray(Image.open(path))
    if a.dtype == np.uint16:
        return a.astype(np.float64) / 65535.0
    return a.astype(np.float64) / 255.0

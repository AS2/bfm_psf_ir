"""Synthetic calibration targets with known spatial frequency content."""
from __future__ import annotations

import numpy as np

__all__ = ["siemens_star", "slanted_edge", "dot_grid", "checkerboard"]


def _supersample(n: int, ss: int) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel-centre coordinates on an n*ss grid (for antialiasing)."""
    x = (np.arange(n * ss) + 0.5) / ss
    xx, yy = np.meshgrid(x, x, indexing="xy")
    return xx, yy


def siemens_star(n: int = 512, spokes: int = 36, supersample: int = 4) -> np.ndarray:
    """Binary sector star (Siemens star) in [0, 1], antialiased."""
    xx, yy = _supersample(n, supersample)
    cx = cy = n / 2.0
    theta = np.arctan2(yy - cy, xx - cx)
    r = np.hypot(xx - cx, yy - cy)
    sector = (np.floor((theta + np.pi) / (2 * np.pi) * spokes) % 2).astype(np.float64)
    sector[r > n / 2.0 - 1] = 0.5
    img = sector.reshape(n, supersample, n, supersample).mean(axis=(1, 3))
    return img


def slanted_edge(n: int = 512, angle_deg: float = 5.0,
                 supersample: int = 8) -> np.ndarray:
    """Ideal step edge rotated by ``angle_deg`` (ISO 12233 style)."""
    xx, yy = _supersample(n, supersample)
    a = np.deg2rad(angle_deg)
    d = (xx - n / 2.0) * np.cos(a) + (yy - n / 2.0) * np.sin(a)
    edge = (d >= 0).astype(np.float64)
    return edge.reshape(n, supersample, n, supersample).mean(axis=(1, 3))


def dot_grid(n: int = 512, spacing: int = 64, radius: float = 2.0) -> np.ndarray:
    """Grid of small disks; useful to check PSF centring and shifts."""
    img = np.zeros((n, n), dtype=np.float64)
    yy, xx = np.mgrid[0:n, 0:n]
    for y in range(spacing // 2, n, spacing):
        for x in range(spacing // 2, n, spacing):
            img[(xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2] = 1.0
    return img


def checkerboard(n: int = 512, square: int = 16) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    return ((yy // square + xx // square) % 2).astype(np.float64)

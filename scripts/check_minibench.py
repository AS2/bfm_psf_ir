#!/usr/bin/env python3
"""Sanity-check the generated mini-bench: PSNR/SSIM of the degradation itself.

For every (domain, condition) it reports the mean PSNR/SSIM between the sharp
image and the degraded one.  This is the "best possible" reference point: no
restoration model can beat the clean image, and the ordering should follow the
PSF severity.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bench.metrics import psnr, ssim  # noqa: E402
from psf.io import load_gray  # noqa: E402


def main() -> int:
    out = ROOT / "data" / "processed" / "minibench"
    index = out / "index.jsonl"
    if not index.exists():
        print(f"missing {index}; run scripts/make_minibench.py first")
        return 1

    rows = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
    values: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    sharp_cache: dict[str, np.ndarray] = {}

    for r in rows:
        sharp_path = out / r["sharp"]
        if str(sharp_path) not in sharp_cache:
            sharp_cache[str(sharp_path)] = load_gray(sharp_path)
        sharp = sharp_cache[str(sharp_path)]
        blur = load_gray(out / r["blurred"])
        values[(r["domain"], r["condition"])].append(
            (psnr(sharp, blur), ssim(sharp, blur)))

    conditions = sorted({r["condition"] for r in rows}, key=lambda n: _order(n))
    domains = sorted({r["domain"] for r in rows})
    print(f"{'condition':22s} " + " ".join(f"{d:>18s}" for d in domains))
    for cond in conditions:
        cells = []
        for domain in domains:
            v = values.get((domain, cond))
            if not v:
                cells.append(f"{'-':>18s}")
                continue
            p = np.array([x[0] for x in v])
            s = np.array([x[1] for x in v])
            cells.append(f"{p.mean():7.2f} / {s.mean():.3f}  ")
        print(f"{cond:22s} " + " ".join(cells))
    print("\n(PSNR dB / SSIM, mean over samples)")
    return 0


def _order(name: str) -> tuple:
    order = {"ideal": 0}
    return (order.get(name, 1), name)


if __name__ == "__main__":
    raise SystemExit(main())

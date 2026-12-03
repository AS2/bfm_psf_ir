#!/usr/bin/env python3
"""Generate PSFs from a YAML configuration.

Examples
--------
    python scripts/generate_psfs.py --config configs/psf_micro_realistic.yaml --n 100
    python scripts/generate_psfs.py --config configs/psf_camera_field.yaml --preview-only
    python scripts/generate_psfs.py --config configs/psf_micro_realistic.yaml \
        --n 5000 --out data/processed/psf_5k --seed 7
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psf import (  # noqa: E402
    PSFConfig, generate, render_sample, sample_configuration, save_preview,
)


def load_config(path: str | Path) -> PSFConfig:
    return PSFConfig.model_validate(yaml.safe_load(Path(path).read_text()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML configuration")
    ap.add_argument("--n", type=int, default=None,
                    help="override dataset.n_samples")
    ap.add_argument("--out", default=None, help="override dataset.out_dir")
    ap.add_argument("--seed", type=int, default=None,
                    help="override dataset.seed")
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"])
    ap.add_argument("--preview-only", action="store_true",
                    help="render a handful of PSFs and a preview figure")
    ap.add_argument("--preview", default=None, help="preview image path")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.n is not None:
        cfg.dataset.n_samples = args.n
    if args.out is not None:
        cfg.dataset.out_dir = args.out
    if args.seed is not None:
        cfg.dataset.seed = args.seed
    if args.device is not None:
        cfg.render.device = args.device
    if args.preview is not None:
        cfg.dataset.preview_path = args.preview

    print(f"config: {Path(args.config).resolve()}")
    print(f"  name={cfg.name} domain={cfg.optical.domain} "
          f"prior={cfg.aberration.prior} samples={cfg.dataset.n_samples}")

    if args.preview_only:
        n = min(max(1, args.n or cfg.dataset.preview_count), 64)
        rng = np.random.default_rng(cfg.dataset.seed)
        psfs, metas = [], []
        for _ in range(n):
            sample = sample_configuration(cfg, rng)
            psf, meta = render_sample(cfg, sample)
            psfs.append(psf)
            metas.append(meta)
        arr = np.stack(psfs)
        path = save_preview(cfg, arr, metas, cfg.dataset.preview_path)
        print(f"  rendered {n} PSFs, shape={arr.shape}")
        if path:
            print(f"  preview -> {path}")
        return 0

    arr, df, out_dir = generate(cfg)
    print(f"  saved {arr.shape[0]} PSFs, shape={arr.shape}, dtype={arr.dtype}")
    print(f"  output -> {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

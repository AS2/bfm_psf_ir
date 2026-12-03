#!/usr/bin/env python3
"""Generate the IR mini-benchmark from the downloaded corpora.

For every domain (faces / text / natural) and every PSF condition we store

    sharp/<sample>.png
    blurred/<condition>/<sample>.png
    psfs/<condition>.npy (+ .json)
    index.jsonl

Images are 16-bit PNG; PSFs are float32 npy normalised to unit sum.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench import default_conditions, iter_celeba, iter_div2k, iter_iam  # noqa: E402
from psf import corrupt  # noqa: E402
from psf.io import save_gray16, save_psf, write_json  # noqa: E402


def _rng(sample_id: str, condition: str, seed: int) -> np.random.Generator:
    key = zlib.crc32(f"{sample_id}|{condition}|{seed}".encode())
    return np.random.default_rng(key)


def _samples(domain: str, raw: Path, limit: int, seed: int,
             text_width: int = 0):
    if domain == "faces":
        return iter_celeba(raw, limit=limit, crop=160, seed=seed)
    if domain == "text":
        return iter_iam(raw, split="test", limit=limit,
                        width=text_width or None, seed=seed)
    if domain == "natural":
        return iter_div2k(raw, limit=limit, crop=256, seed=seed)
    raise ValueError(domain)


def montage(out: Path, conditions, domains, path: Path) -> None:
    fig, axes = plt.subplots(len(conditions), len(domains),
                             figsize=(3.0 * len(domains), 1.65 * len(conditions)),
                             facecolor="white")
    axes = np.atleast_2d(axes)
    for r, cond in enumerate(conditions):
        for c, domain in enumerate(domains):
            ax = axes[r, c]
            d = out / domain / "blurred" / cond.name
            files = sorted(d.glob("*.png"))
            if files:
                from psf.io import load_gray
                img = load_gray(files[0])
                if domain == "text":       # display crop only; data keeps full line
                    img = img[:, :512]
                ax.imshow(img, cmap="gray", vmin=0, vmax=1, aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(cond.name, fontsize=8)
            if r == 0:
                ax.set_title(domain, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--limit", type=int, default=10, help="samples per domain")
    ap.add_argument("--domains", default="faces,text,natural")
    ap.add_argument("--out", default="data/processed/minibench")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--noise", type=float, default=0.01, help="Gaussian sigma, [0,1]")
    ap.add_argument("--text-width", type=int, default=0,
                    help="crop IAM lines to this width; 0 = keep full line")
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--montage", default="docs/assets/minibench_pilot.png")
    args = ap.parse_args()

    out = ROOT / args.out
    raw = ROOT / args.raw
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    conditions = default_conditions(args.preset)

    if out.exists() and any(out.iterdir()) and not args.force:
        print(f"[warn] {out} is not empty; use --force to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    # 1. PSFs and their metadata
    write_json(out / "conditions.json", {
        "preset": args.preset,
        "noise_sigma": args.noise,
        "seed": args.seed,
        "conditions": conditions.meta(),
    })
    for cond in conditions:
        psf = cond.psf
        energy = float(psf.sum())
        if energy < 0.99:
            print(f"[warn] {cond.name}: only {energy:.3f} of PSF energy in the crop")
        save_psf(out / "psfs" / f"{cond.name}.npy", psf, cond.meta())
    print(f"[ok] {len(conditions)} PSFs -> {out / 'psfs'}")

    # 2. images
    index_path = out / "index.jsonl"
    rows: list[dict] = []
    for domain in domains:
        n = 0
        for sample in _samples(domain, raw, args.limit, args.seed, args.text_width):
            sharp_rel = Path(domain) / "sharp" / f"{sample.sample_id}.png"
            save_gray16(out / sharp_rel, sample.image)
            for cond in conditions:
                rng = _rng(sample.sample_id, cond.name, args.seed)
                blurred = corrupt(sample.image, cond.psf, sigma=args.noise, rng=rng)
                blur_rel = Path(domain) / "blurred" / cond.name / f"{sample.sample_id}.png"
                save_gray16(out / blur_rel, blurred)
                rows.append({
                    "sample_id": sample.sample_id,
                    "domain": domain,
                    "condition": cond.name,
                    "family": cond.family,
                    "sharp": str(sharp_rel),
                    "blurred": str(blur_rel),
                    "psf": str(Path("psfs") / f"{cond.name}.npy"),
                    "noise_sigma": args.noise,
                    "text": sample.text,
                    "source": sample.source,
                    "source_index": sample.source_index,
                    "meta": sample.meta,
                })
            n += 1
            print(f"  {domain}: {sample.sample_id} ({n}/{args.limit})", end="\r")
        print(f"  {domain}: {n} samples")

    index_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"[ok] {len(rows)} rows -> {index_path}")
    print(f"[ok] {len(rows)} blurred + {len(rows)//len(conditions)} sharp images")

    if args.montage:
        montage(out, conditions, domains, ROOT / args.montage)
        print(f"[ok] montage -> {ROOT / args.montage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

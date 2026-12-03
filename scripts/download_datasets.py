#!/usr/bin/env python3
"""Download the base corpora for the IR mini-benchmark.

Keeps original archives, writes data/raw/MANIFEST.json with provenance
(url, license, size, sha256, download time).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

HF = "https://huggingface.co/datasets"

SOURCES: dict[str, dict] = {
    "celeba": {
        "license": "non-commercial research",
        "homepage": "http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html",
        "files": [
            (f"{HF}/nielsr/CelebA-faces/resolve/main/data/train-00000-of-00003.parquet",
             "celeba/train-00000-of-00003.parquet"),
            (f"{HF}/nielsr/CelebA-faces/resolve/main/data/train-00001-of-00003.parquet",
             "celeba/train-00001-of-00003.parquet"),
            (f"{HF}/nielsr/CelebA-faces/resolve/main/data/train-00002-of-00003.parquet",
             "celeba/train-00002-of-00003.parquet"),
        ],
        "extract": None,
    },
    "iam_line": {
        "license": "MIT packaging; original IAM non-commercial research",
        "homepage": "https://huggingface.co/datasets/Teklia/IAM-line",
        "files": [
            (f"{HF}/Teklia/IAM-line/resolve/main/data/train.parquet", "iam_line/train.parquet"),
            (f"{HF}/Teklia/IAM-line/resolve/main/data/validation.parquet", "iam_line/validation.parquet"),
            (f"{HF}/Teklia/IAM-line/resolve/main/data/test.parquet", "iam_line/test.parquet"),
        ],
        "extract": None,
    },
    "div2k_train": {
        "license": "research use (NTIRE / ETH CVL)",
        "homepage": "https://data.vision.ee.ethz.ch/cvl/DIV2K/",
        "files": [
            ("https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
             "div2k_train/DIV2K_train_HR.zip"),
        ],
        "extract": "div2k_train/DIV2K_train_HR.zip",
    },
    "div2k_val": {
        "license": "research use (NTIRE / ETH CVL)",
        "homepage": "https://data.vision.ee.ethz.ch/cvl/DIV2K/",
        "files": [
            ("https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
             "div2k_val/DIV2K_valid_HR.zip"),
        ],
        "extract": "div2k_val/DIV2K_valid_HR.zip",
    },
}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    total = 0
    t0 = time.time()
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        size = int(r.headers.get("content-length", 0))
        print(f"[get ] {dest.relative_to(ROOT)} ({size / 1e6:.1f} MB)")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                total += len(chunk)
                if total // (100 << 20) != (total - len(chunk)) // (100 << 20):
                    speed = total / 1e6 / max(time.time() - t0, 1e-6)
                    print(f"       {total / 1e6:7.1f} / {size / 1e6:.1f} MB  ({speed:.1f} MB/s)")
    tmp.replace(dest)
    print(f"[done] {dest.relative_to(ROOT)} {total / 1e6:.1f} MB in {time.time() - t0:.1f}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", choices=list(SOURCES), default=None)
    args = ap.parse_args()
    names = args.only or list(SOURCES)

    manifest_path = RAW / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for name in names:
        spec = SOURCES[name]
        print(f"\n=== {name} ===")
        entries = manifest.setdefault(name, {"license": spec["license"],
                                             "homepage": spec["homepage"], "files": []})
        for url, rel in spec["files"]:
            dest = RAW / rel
            download(url, dest)
            digest = sha256(dest)
            entries["files"] = [f for f in entries["files"] if f["path"] != rel]
            entries["files"].append({
                "path": rel,
                "url": url,
                "bytes": dest.stat().st_size,
                "sha256": digest,
                "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            })
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        if spec["extract"]:
            zpath = RAW / spec["extract"]
            out = zpath.parent
            print(f"[unzip] {zpath.name} -> {out}")
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(out)
            npng = len(list(out.rglob("*.png")))
            entries["extracted_png"] = npng
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
            print(f"[unzip] {npng} png extracted")

    print("\nmanifest:", manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Build fixed-size clean-image corpora for dynamic train/test assembly.

Every image is converted to 8-bit grayscale and rescaled so its shorter side is
``--size``; then a 256x256 centre crop (faces/natural) or 256x256 tiles (text)
is written.  Text tiles keep the full-line transcription in metadata.

Output (default ``data/processed/image_corpus_256``)::

    faces/000000.png ...
    text/000000.png ...
    natural/000000.png ...
    index.parquet
    stats.json
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def resize_shorter(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    if w <= h:
        nw, nh = size, max(size, round(h * size / w))
    else:
        nw, nh = max(size, round(w * size / h)), size
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


def center_crop(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    if w < size or h < size:
        raise ValueError(f"image {img.size} smaller than crop {size}")
    left = (w - size) // 2
    top = (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def _open(value) -> Image.Image:
    if isinstance(value, dict):
        value = value["bytes"]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(value)))
    return value


def tile_positions(length: int, patch: int) -> list[int]:
    """Evenly spaced starts covering [0, length-patch] (overlap at edges)."""
    if length <= patch:
        return [0]
    n = int(np.ceil(length / patch))
    return [int(round(v)) for v in np.linspace(0, length - patch, n)]


def _save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=False, compress_level=6)


def iter_celeba(raw: Path):
    idx = 0
    for shard in sorted((raw / "celeba").glob("*.parquet")):
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=64, columns=["image"]):
            for value in batch.column("image").to_pylist():
                yield idx, _open(value)
                idx += 1


def iter_iam(raw: Path):
    path = raw / "iam_line" / "train.parquet"
    pf = pq.ParquetFile(path)
    n = 0
    for batch in pf.iter_batches(batch_size=32, columns=["image", "text"]):
        images = batch.column("image").to_pylist()
        texts = batch.column("text").to_pylist()
        for value, text in zip(images, texts):
            yield n, _open(value), text
            n += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/image_corpus_256")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--domains", default="faces,text,natural")
    ap.add_argument("--face-limit", type=int, default=0)
    ap.add_argument("--text-limit", type=int, default=0)
    ap.add_argument("--natural-limit", type=int, default=0)
    ap.add_argument("--text-stride", type=int, default=256)
    ap.add_argument("--min-ink", type=float, default=0.005,
                    help="drop text tiles with less dark-pixel fraction")
    ap.add_argument("--natural-mode", choices=["patch", "resize"], default="patch",
                    help="patch: native 256x256 tiles; resize: old resize+crop")
    args = ap.parse_args()

    out = ROOT / args.out
    raw = ROOT / args.raw
    size = args.size
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    rows = []
    started = time.time()

    if "faces" in domains:
        n = 0
        out_dir = out / "faces"
        for idx, im in iter_celeba(raw):
            if args.face_limit and n >= args.face_limit:
                break
            w, h = im.size
            img = center_crop(resize_shorter(im.convert("L"), size), size)
            rel = Path("faces") / f"{n:06d}.png"
            _save(img, out / rel)
            rows.append({"domain": "faces", "file": str(rel), "source": "celeba",
                         "source_split": "all", "source_id": f"celeba_{idx:06d}", "text": None,
                         "tile": 0, "native_w": w, "native_h": h,
                         "size": size, "split": "train", "ink": None})
            n += 1
            if n % 1000 == 0:
                print(f"  faces {n}", flush=True)
        print(f"[ok] faces: {n}", flush=True)

    if "text" in domains:
        n_line = 0
        n_tile = 0
        out_dir = out / "text"
        for idx, im, text in iter_iam(raw):
            if args.text_limit and n_line >= args.text_limit:
                break
            w, h = im.size
            img = resize_shorter(im.convert("L"), size)
            # height is `size`; tile along width with the requested stride
            for t, x0 in enumerate(range(0, img.size[0], args.text_stride)):
                tile = img.crop((x0, 0, min(x0 + size, img.size[0]), size))
                if tile.size[0] < size:
                    canvas = Image.new("L", (size, size), 255)
                    canvas.paste(tile, (0, 0))
                    tile = canvas
                a = np.asarray(tile, dtype=np.uint8)
                ink = float((a < 200).mean())
                if ink < args.min_ink:
                    continue
                rel = Path("text") / f"{n_tile:06d}.png"
                _save(tile, out / rel)
                rows.append({
                    "domain": "text", "file": str(rel), "source": "iam",
                    "source_split": "train", "source_id": f"iam_train_{idx:05d}", "text": text,
                    "tile": t, "tile_x0_native": int(round(x0 * h / size)),
                    "native_w": w, "native_h": h, "size": size, "split": "train",
                    "ink": ink,
                })
                n_tile += 1
            n_line += 1
            if n_line % 500 == 0:
                print(f"  text lines {n_line}, tiles {n_tile}", flush=True)
        print(f"[ok] text: {n_line} lines -> {n_tile} tiles", flush=True)

    if "natural" in domains:
        n = 0
        out_dir = out / "natural"
        files = sorted((raw / "div2k_train" / "DIV2K_train_HR").glob("*.png"))
        for path in files:
            if args.natural_limit and n >= args.natural_limit:
                break
            im = Image.open(path).convert("L")
            w, h = im.size
            if args.natural_mode == "resize":
                img = center_crop(resize_shorter(im, size), size)
                rel = Path("natural") / f"{n:06d}.png"
                _save(img, out / rel)
                rows.append({"domain": "natural", "file": str(rel),
                             "source": "div2k_train", "source_split": "train",
                             "source_id": path.stem, "text": None, "tile": 0,
                             "native_w": w, "native_h": h, "size": size,
                             "split": "train", "ink": None})
                n += 1
            else:
                for yi, y in enumerate(tile_positions(h, size)):
                    for xi, x in enumerate(tile_positions(w, size)):
                        tile = im.crop((x, y, x + size, y + size))
                        rel = Path("natural") / f"{n:06d}.png"
                        _save(tile, out / rel)
                        rows.append({
                            "domain": "natural", "file": str(rel),
                            "source": "div2k_train", "source_split": "train",
                            "source_id": path.stem, "text": None,
                            "tile": yi * 1000 + xi,
                            "tile_x0_native": x, "tile_y0_native": y,
                            "native_w": w, "native_h": h, "size": size,
                            "split": "train", "ink": None,
                        })
                        n += 1
        print(f"[ok] natural patches: {n}", flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_parquet(out / "index.parquet", index=False)
    stats = {
        "size": size,
        "domains": {d: int((df.domain == d).sum()) for d in domains},
        "total": len(df),
        "source": df.source.value_counts().to_dict(),
        "elapsed_sec": round(time.time() - started, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

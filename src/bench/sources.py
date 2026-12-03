"""Readers for the base corpora used by the mini-benchmark."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

__all__ = ["Sample", "iter_celeba", "iter_iam", "iter_div2k"]


@dataclass
class Sample:
    sample_id: str
    domain: str
    image: np.ndarray                 # float32 [0, 1], 2D
    source: str
    source_index: int
    text: str | None = None
    meta: dict = field(default_factory=dict)


def _to_pil(value) -> Image.Image:
    if isinstance(value, dict):        # HF Image feature: {"bytes", "path"}
        value = value["bytes"]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(value)))
    if isinstance(value, Image.Image):
        return value
    raise TypeError(f"unsupported image value: {type(value)!r}")


def _to_float(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float32) / 255.0


def _crop(img: np.ndarray, size: int, rng: np.random.Generator,
          random: bool) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = img.shape
    if h < size or w < size:
        raise ValueError(f"image {img.shape} smaller than crop {size}")
    if random:
        y0 = int(rng.integers(0, h - size + 1))
        x0 = int(rng.integers(0, w - size + 1))
    else:
        y0, x0 = (h - size) // 2, (w - size) // 2
    return img[y0:y0 + size, x0:x0 + size], (y0, x0)


def iter_celeba(raw_dir: Path, limit: int = 10, crop: int = 160,
                seed: int = 0, random_crop: bool = True) -> Iterator[Sample]:
    rng = np.random.default_rng(seed)
    files = sorted(raw_dir.glob("celeba/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no CelebA parquet under {raw_dir}")
    n = 0
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=16, columns=["image"]):
            for value in batch.column("image").to_pylist():
                if n >= limit:
                    return
                img = _to_float(_to_pil(value))
                c, (y0, x0) = _crop(img, crop, rng, random_crop)
                yield Sample(f"celeba_{n:05d}", "faces", c, str(path), n,
                             meta={"crop_y": y0, "crop_x": x0, "crop": crop})
                n += 1


def iter_iam(raw_dir: Path, split: str = "test", limit: int = 10,
             width: int | None = None, seed: int = 0,
             random_crop: bool = True) -> Iterator[Sample]:
    rng = np.random.default_rng(seed)
    path = raw_dir / "iam_line" / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    pf = pq.ParquetFile(path)
    n = 0
    for batch in pf.iter_batches(batch_size=8, columns=["image", "text"]):
        images = batch.column("image").to_pylist()
        texts = batch.column("text").to_pylist()
        for value, text in zip(images, texts):
            if n >= limit:
                return
            img = _to_float(_to_pil(value))
            h, w = img.shape
            x0 = 0
            if width is not None and w > width:
                x0 = int(rng.integers(0, w - width + 1)) if random_crop else (w - width) // 2
                img = img[:, x0:x0 + width]
            yield Sample(f"iam_{split}_{n:05d}", "text", img, str(path), n,
                         text=text,
                         meta={"crop_x": int(x0), "crop_width": int(img.shape[1]),
                               "orig_width": int(w), "height": int(h)})
            n += 1


def iter_div2k(raw_dir: Path, limit: int = 10, crop: int = 256,
               seed: int = 0, random_crop: bool = True) -> Iterator[Sample]:
    rng = np.random.default_rng(seed)
    files = sorted((raw_dir / "div2k_val" / "DIV2K_valid_HR").glob("*.png"))
    if not files:
        raise FileNotFoundError("no DIV2K PNGs")
    for n, path in enumerate(files[:limit]):
        img = _to_float(Image.open(path))
        c, (y0, x0) = _crop(img, crop, rng, random_crop)
        yield Sample(f"div2k_{path.stem}", "natural", c, str(path), n,
                     meta={"crop_y": y0, "crop_x": x0, "crop": crop})

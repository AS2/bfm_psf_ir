#!/usr/bin/env python3
"""Add NCT-CRC-HE-100K histology microscopy patches to the 256x256 corpus.

Downloads the 31 parquet shards one by one, converts each 224x224 RGB H&E
patch to 256x256 grayscale, writes ``medical/`` and merges the index at the
end.  Completed shards are recorded in ``medical_done.json`` so an interrupted
run can be resumed.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
API = "https://huggingface.co/api/datasets/1aurent/NCT-CRC-HE/tree/main/data"
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def list_shards() -> list[dict]:
    data = requests.get(API, timeout=60).json()
    files = [x for x in data
             if x["path"].startswith("data/NCT_CRC_HE_100K-")
             and "NONORM" not in x["path"] and x["path"].endswith(".parquet")]
    files.sort(key=lambda x: x["path"])
    return files


def download(path: str, dest: Path, size: int, attempts: int = 5) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        return
    url = f"https://huggingface.co/datasets/1aurent/NCT-CRC-HE/resolve/main/{path}"
    tmp = dest.with_suffix(".part")
    for attempt in range(1, attempts + 1):
        try:
            print(f"[get ] {dest.name} ({size / 1e9:.2f} GB), try {attempt}", flush=True)
            tmp.unlink(missing_ok=True)
            with requests.get(url, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            if tmp.stat().st_size != size:
                raise IOError(f"size mismatch {tmp.stat().st_size} != {size}")
            tmp.replace(dest)
            return
        except Exception as e:
            print(f"  download failed: {e}", flush=True)
            time.sleep(5 * attempt)
    raise RuntimeError(f"failed to download {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/nct_crc")
    ap.add_argument("--corpus", default="data/processed/image_corpus_256")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--keep-raw", action="store_true")
    args = ap.parse_args()

    raw = ROOT / args.raw
    corpus = ROOT / args.corpus
    rows_path = corpus / "medical_rows.parquet"
    done_path = corpus / "medical_done.json"
    shards = list_shards()
    print(f"shards: {len(shards)}")

    rows = pd.read_parquet(rows_path) if rows_path.exists() else pd.DataFrame()
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    idx = len(rows)

    for si, sh in enumerate(shards):
        name = Path(sh["path"]).name
        if name in done:
            print(f"[skip] shard {si + 1}/{len(shards)} already done")
            continue
        dest = raw / name
        download(sh["path"], dest, int(sh["size"]))

        new_rows = []
        pf = pq.ParquetFile(dest)
        for batch in pf.iter_batches(batch_size=64, columns=["image", "label"]):
            images = batch.column("image").to_pylist()
            labels = batch.column("label").to_pylist()
            for ri, (value, label) in enumerate(zip(images, labels)):
                raw_bytes = value["bytes"] if isinstance(value, dict) else value
                im = Image.open(io.BytesIO(raw_bytes)).convert("L")
                w, h = im.size
                im = im.resize((args.size, args.size), Image.Resampling.LANCZOS)
                rel = Path("medical") / f"{idx:06d}.png"
                (corpus / rel).parent.mkdir(parents=True, exist_ok=True)
                im.save(corpus / rel, format="PNG", compress_level=6)
                new_rows.append({
                    "domain": "medical", "file": str(rel),
                    "source": "nct_crc_he", "source_split": "train",
                    "source_id": f"nct_{idx:06d}", "text": None,
                    "tile": 0, "native_w": w, "native_h": h,
                    "size": args.size, "split": "train", "ink": None,
                    "label": int(label),
                    "tissue_class": CLASSES[int(label)] if 0 <= int(label) < len(CLASSES) else None,
                })
                idx += 1
        rows = pd.concat([rows, pd.DataFrame(new_rows)], ignore_index=True)
        rows.to_parquet(rows_path, index=False)
        done.add(name)
        done_path.write_text(json.dumps(sorted(done), indent=2))
        if not args.keep_raw:
            dest.unlink(missing_ok=True)
        print(f"  shard {si + 1}/{len(shards)} -> {len(rows)} patches", flush=True)

    index_path = corpus / "index.parquet"
    old = pd.read_parquet(index_path)
    out = pd.concat([old[old.domain != "medical"], rows], ignore_index=True)
    out = out.sort_values(["domain", "file"]).reset_index(drop=True)
    out.to_parquet(index_path, index=False)

    stats = json.loads((corpus / "stats.json").read_text())
    stats["domains"]["medical"] = int(len(rows))
    stats["total"] = int(len(out))
    stats["source"]["nct_crc_he"] = int(len(rows))
    stats["medical"] = {
        "dataset": "NCT-CRC-HE-100K",
        "shards": len(shards),
        "patches": int(len(rows)),
        "native_size": 224,
        "resized_to": args.size,
        "classes": CLASSES,
    }
    (corpus / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    for p in (rows_path, done_path):
        p.unlink(missing_ok=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

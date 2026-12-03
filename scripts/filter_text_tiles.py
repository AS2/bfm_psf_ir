#!/usr/bin/env python3
"""Drop nearly empty text tiles from an already built corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/processed/image_corpus_256")
    ap.add_argument("--min-ink", type=float, default=0.005)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.corpus)
    df = pd.read_parquet(root / "index.parquet")
    text = df[df.domain == "text"].copy()
    inks = []
    for f in text.file:
        a = np.asarray(Image.open(root / f), dtype=np.uint8)
        inks.append(float((a < 200).mean()))
    text["ink"] = inks
    keep = text[text.ink >= args.min_ink]
    drop = text[text.ink < args.min_ink]
    print(f"text tiles: {len(text)}, keep {len(keep)}, drop {len(drop)}")

    if not args.dry_run:
        for f in drop.file:
            (root / f).unlink(missing_ok=True)
        others = df[df.domain != "text"].copy()
        others["ink"] = np.nan
        out = pd.concat([others, keep], ignore_index=True)
        out = out.sort_values(["domain", "file"]).reset_index(drop=True)
        out.to_parquet(root / "index.parquet", index=False)
        stats_path = root / "stats.json"
        stats = json.loads(stats_path.read_text())
        stats["domains"]["text"] = int(len(keep))
        stats["total"] = int(len(out))
        stats["text_filter"] = {"min_ink": args.min_ink, "removed": int(len(drop))}
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

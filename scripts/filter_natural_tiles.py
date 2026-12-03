#!/usr/bin/env python3
"""Drop low-variance (nearly uniform) natural patches from the corpus."""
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
    ap.add_argument("--min-std", type=float, default=0.01)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.corpus)
    df = pd.read_parquet(root / "index.parquet")
    nat = df[df.domain == "natural"].copy()
    stds = []
    for f in nat.file:
        a = np.asarray(Image.open(root / f), dtype=np.float32) / 255.0
        stds.append(float(a.std()))
    nat["std"] = stds
    keep = nat[nat["std"] >= args.min_std]
    drop = nat[nat["std"] < args.min_std]
    print(f"natural patches: {len(nat)}, keep {len(keep)}, drop {len(drop)}")

    if not args.dry_run:
        for f in drop.file:
            (root / f).unlink(missing_ok=True)
        others = df[df.domain != "natural"].copy()
        others["std"] = np.nan
        out = pd.concat([others, keep], ignore_index=True)
        out = out.sort_values(["domain", "file"]).reset_index(drop=True)
        out.to_parquet(root / "index.parquet", index=False)
        stats = json.loads((root / "stats.json").read_text())
        stats["domains"]["natural"] = int(len(keep))
        stats["total"] = int(len(out))
        stats["natural_filter"] = {"min_std": args.min_std, "removed": int(len(drop))}
        (root / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Replot saved training histories with KL and beta*KL panels."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.plots import plot_history  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="history.png")
    args = ap.parse_args()
    for run in args.runs:
        run = Path(run)
        history = json.loads((run / "history.json").read_text())
        config = json.loads((run / "config.json").read_text())
        kl_weight = float(config["args"].get("kl_weight", 1e-4))
        out = run / args.out
        plot_history(history, out, kl_weight, title=run.name)
        print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

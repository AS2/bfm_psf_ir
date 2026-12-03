#!/usr/bin/env python3
"""Linear probes from VAE latents to Zernike coefficients and family labels."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import PSFCollate, PSFPairDataset, SplitConfig, build_splits  # noqa: E402
from models import build_model  # noqa: E402

MODE_NAMES = {
    0: "piston", 1: "tilt-x", 2: "tilt-y", 3: "astig-45", 4: "defocus",
    5: "astig-0", 6: "coma-x", 7: "coma-y", 8: "trefoil-x", 9: "trefoil-y",
    10: "spherical", 11: "2nd-astig-45", 12: "2nd-astig-0", 13: "2nd-coma-x",
    14: "2nd-coma-y", 15: "2nd-trefoil-x", 16: "2nd-trefoil-y", 17: "2nd-spherical",
    18: "4th-astig-45", 19: "4th-astig-0",
}


def coeff_vector(text: str, n: int = 20) -> np.ndarray:
    out = np.zeros(n, dtype=np.float32)
    try:
        d = json.loads(text) if isinstance(text, str) else {}
    except json.JSONDecodeError:
        d = {}
    for k, v in d.items():
        i = int(k)
        if 0 <= i < n:
            out[i] = float(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/latent_probe.json")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    domains = [d.strip() for d in a["domains"].split(",") if d.strip()]
    cfg = SplitConfig(domain=domains, test_fraction=a["test_fraction"],
                      seed=a["seed"], psf_group=a["psf_group"])
    splits = build_splits(a["corpus"], a["psf"], cfg)
    images = splits[1].iloc[:args.limit]
    ds = PSFPairDataset(images, splits[3], a["corpus"], a["psf"],
                        train=False, seed=a["seed"])
    loader = DataLoader(ds, batch_size=64, shuffle=False,
                        collate_fn=PSFCollate(args.device))
    model = build_model(a).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    mus, idxs, fams, metas = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["x"], batch["meta"])
            mu = out[1]
            mus.append(mu.cpu())
            idxs.extend(batch["psf_index"])
            fams.extend(batch["psf_family"])
            metas.append(batch["meta"][0].cpu())
    mu = torch.cat(mus).numpy()
    meta_df = pd.read_parquet(Path(a["psf"]) / "metadata.parquet")
    coeffs = np.stack([coeff_vector(meta_df.iloc[i]["coeff_raw_osa"])
                       for i in idxs])
    fams = np.array(fams)

    # only modes with real variance
    active = [i for i in range(coeffs.shape[1]) if coeffs[:, i].std() > 1e-6]
    Xtr, Xte, ytr, yte = train_test_split(
        mu, coeffs[:, active], test_size=0.25, random_state=0)
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    ridge = Ridge(alpha=1.0).fit(Xtr, ytr)
    pred = ridge.predict(Xte)
    r2 = {MODE_NAMES.get(active[j], str(active[j])): float(r2_score(yte[:, j], pred[:, j]))
          for j in range(len(active))}

    # family probe
    ftr, fte, yftr, yfte = train_test_split(
        mu, fams, test_size=0.25, random_state=0, stratify=fams)
    fs = StandardScaler().fit(ftr)
    clf = LogisticRegression(max_iter=2000).fit(fs.transform(ftr), yftr)
    acc = float(accuracy_score(yfte, clf.predict(fs.transform(fte))))
    chance = float(1.0 / len(set(fams)))

    result = {
        "checkpoint": str(args.checkpoint),
        "n": len(mu),
        "active_modes": [MODE_NAMES.get(i, str(i)) for i in active],
        "zernike_r2": r2,
        "family_accuracy": acc,
        "family_chance": chance,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

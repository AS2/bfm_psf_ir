#!/usr/bin/env python3
"""Linear probe: pretrained FrequencyBERT CLS vs random-init baseline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import PSFCollate, PSFPairDataset, SplitConfig, build_splits  # noqa: E402
from models import FrequencyBERT, FrequencyBERTCells  # noqa: E402

MODES = {
    3: "astig-45", 4: "defocus", 5: "astig-0", 6: "coma-x", 7: "coma-y",
    8: "trefoil-x", 9: "trefoil-y", 10: "spherical", 11: "2nd-astig-45",
    12: "2nd-astig-0", 13: "2nd-coma-x", 14: "2nd-coma-y",
}


def coeff_vec(text, n=20):
    out = np.zeros(n, np.float32)
    d = json.loads(text) if isinstance(text, str) else {}
    for k, v in d.items():
        i = int(k)
        if 0 <= i < n:
            out[i] = float(v)
    return out


def build(ck):
    a = ck["args"]
    if a.get("arch") == "cells":
        return FrequencyBERTCells(
            img_size=256, patch=a["patch"], cell=4, d_model=a["d_model"],
            nhead=a.get("nhead", 8), depth=a["depth"], ffn=a.get("ffn", 1024),
            mask_ratio=a["mask_ratio"],
            spectral_repr=a.get("spectral_repr", "logmag_phase"))
    return FrequencyBERT(
        img_size=256, patch=a["patch"], d_model=a["d_model"],
        nhead=a.get("nhead", 8), depth=a["depth"], ffn=a.get("ffn", 512),
        mask_ratio=a["mask_ratio"], mask_mode=a.get("mask_mode", "frequency_bands"),
        n_bands=a.get("n_bands", 8), n_selected_rings=a.get("n_selected_rings", 5),
        spectral_repr=a.get("spectral_repr", "logmag_phase"),
        spectral_weight=a.get("spectral_weight", 1.0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=4000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/freq_bert_probe")
    args = ap.parse_args()

    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = SplitConfig(domain=["medical", "natural"], test_fraction=0.2,
                      psf_group="cell", seed=0)
    tr_i, te_i, tr_p, te_p = build_splits(
        ROOT / "data/processed/image_corpus_256",
        ROOT / "data/processed/psf_micro_grid_10k", cfg)
    tr_i, te_i = tr_i.iloc[:args.limit], te_i.iloc[:args.limit // 4]
    train_ds = PSFPairDataset(tr_i, tr_p, ROOT / "data/processed/image_corpus_256",
                              ROOT / "data/processed/psf_micro_grid_10k",
                              train=False, seed=0)
    test_ds = PSFPairDataset(te_i, te_p, ROOT / "data/processed/image_corpus_256",
                             ROOT / "data/processed/psf_micro_grid_10k",
                             train=False, seed=0)
    tr_loader = DataLoader(train_ds, batch_size=32, shuffle=False,
                           collate_fn=PSFCollate(device))
    te_loader = DataLoader(test_ds, batch_size=32, shuffle=False,
                           collate_fn=PSFCollate(device))

    meta = pd.read_parquet(ROOT / "data/processed/psf_micro_grid_10k/metadata.parquet")
    coeff_all = np.stack([coeff_vec(s) for s in meta["coeff_raw_osa"]])
    tr_idx = tr_p["index"].to_numpy()
    active = np.where(coeff_all[tr_idx].std(axis=0) > 1e-6)[0]
    mu = coeff_all[tr_idx][:, active].mean(0)
    sd = coeff_all[tr_idx][:, active].std(0).clip(min=1e-6)
    fams = sorted(tr_p["grid_family"].unique())
    fam_to_i = {f: i for i, f in enumerate(fams)}

    def extract(model, loader):
        model.eval(); hs = []; cf = []; ff = []; zz = []
        with torch.no_grad():
            for batch in loader:
                hs.append(model.encode(batch["x"]).cpu())
                cf.append(torch.from_numpy(coeff_all[np.asarray(batch["psf_index"])][:, active]).float())
                ff.append(torch.tensor([fam_to_i[f] for f in batch["psf_family"]]))
                zz.append(torch.tensor(batch["psf_z"], dtype=torch.float32))
        return torch.cat(hs).numpy(), torch.cat(cf).numpy(), torch.cat(ff).numpy(), torch.cat(zz).numpy()

    pre = build(ck).to(device); pre.load_state_dict(ck["encoder"], strict=False)
    torch.manual_seed(args.seed)
    rnd = build(ck).to(device)

    results = {}
    for name, model in [("pretrained", pre), ("random", rnd)]:
        htr, ctr, ftr, ztr = extract(model, tr_loader)
        hte, cte, fte, zte = extract(model, te_loader)
        sc = StandardScaler().fit(htr)
        htr, hte = sc.transform(htr), sc.transform(hte)
        ctr_n = (ctr - mu) / sd; cte_n = (cte - mu) / sd
        ridge = Ridge(alpha=1.0).fit(htr, ctr_n)
        cp = ridge.predict(hte)
        r2 = [float(r2_score(cte_n[:, j], cp[:, j])) for j in range(cte_n.shape[1])]
        clf = LogisticRegression(max_iter=2000).fit(htr, ftr)
        acc = float(accuracy_score(fte, clf.predict(hte)))
        zr = Ridge(alpha=1.0).fit(htr, ztr)
        zp = zr.predict(hte)
        results[name] = {
            "family_accuracy": acc,
            "chance": 1.0 / len(fams),
            "zernike_r2_mean": float(np.mean(r2)),
            "zernike_r2": {MODES.get(int(i), str(i)): float(v) for i, v in zip(active, r2)},
            "z_r2": float(r2_score(zte, zp)),
            "z_mae_um": float(mean_absolute_error(zte, zp)),
        }
        print(name, json.dumps({k: v for k, v in results[name].items() if k != "zernike_r2"}, indent=2))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.with_suffix(".json")).write_text(json.dumps(results, indent=2))
    print("saved", out.with_suffix(".json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

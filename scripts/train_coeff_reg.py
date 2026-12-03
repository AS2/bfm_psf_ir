#!/usr/bin/env python3
"""Directly regress Zernike coefficients (3..14) from image + known metadata."""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import PSFCollate, PSFPairDataset, SplitConfig, build_splits  # noqa: E402
from models import CoeffRegressor  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-fraction", type=float, default=0.1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/coeff_reg")
    args = ap.parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SplitConfig(domain=["medical","natural"], test_fraction=0.2, seed=args.seed, psf_group="cell")
    tr_i, te_i, tr_p, te_p = build_splits(ROOT/"data/processed/image_corpus_256", ROOT/"data/processed/psf_micro_grid_10k", cfg)
    tr_i, te_i = tr_i.iloc[:args.limit], te_i.iloc[:max(64,args.limit//4)]
    tr = DataLoader(PSFPairDataset(tr_i,tr_p,ROOT/"data/processed/image_corpus_256",ROOT/"data/processed/psf_micro_grid_10k",train=True,seed=args.seed),batch_size=args.batch_size,shuffle=True,collate_fn=PSFCollate(device))
    va = DataLoader(PSFPairDataset(te_i,te_p,ROOT/"data/processed/image_corpus_256",ROOT/"data/processed/psf_micro_grid_10k",train=False,seed=args.seed),batch_size=args.batch_size,shuffle=False,collate_fn=PSFCollate(device))
    coeff_all = np.stack([np.array([float(json.loads(s).get(str(i),0.0)) for i in range(20)]) for s in pd.read_parquet(ROOT/"data/processed/psf_micro_grid_10k/metadata.parquet")["coeff_raw_osa"]])[:,3:15]
    trc = coeff_all[tr_p["index"].to_numpy()]
    mean = torch.tensor(trc.mean(0),dtype=torch.float32,device=device); std=torch.tensor(trc.std(0),dtype=torch.float32,device=device).clamp_min(1e-4)
    model = CoeffRegressor(known_dim=8,coeff_dim=12,width=args.width,hidden=args.hidden).to(device)
    print("params",sum(p.numel() for p in model.parameters())/1e6,"device",device,flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4); steps=args.epochs*len(tr); warm=int(args.warmup_fraction*steps)
    def lr_lambda(step):
        if step<warm: return (step+1)/max(warm,1)
        p=(step-warm)/max(steps-warm,1); return (args.min_lr+(args.lr-args.min_lr)*0.5*(1+math.cos(math.pi*p)))/args.lr
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda)
    out=ROOT/args.out; out.mkdir(parents=True,exist_ok=True); best=1e9
    for ep in range(args.epochs):
        model.train(); tl=0;n=0
        for b in tr:
            known=torch.stack([b["meta"][:,0],b["meta"][:,1],b["meta"][:,2],b["meta"][:,5],b["meta"][:,6],b["meta"][:,7],b["meta"][:,10],b["meta"][:,11]],1)
            t=(b["psf_coeff"][:,3:15]-mean)/std
            pred=model(b["x"],known); loss=F.mse_loss(pred,t)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step(); tl+=float(loss);n+=1
        model.eval(); vl=0;vn=0
        with torch.no_grad():
            for b in va:
                known=torch.stack([b["meta"][:,0],b["meta"][:,1],b["meta"][:,2],b["meta"][:,5],b["meta"][:,6],b["meta"][:,7],b["meta"][:,10],b["meta"][:,11]],1)
                t=(b["psf_coeff"][:,3:15]-mean)/std; vl+=float(F.mse_loss(model(b["x"],known),t));vn+=1
        print(f"epoch {ep+1}: train {tl/n:.5f} val {vl/vn:.5f}",flush=True)
        if vl/vn<best:
            best=vl/vn; torch.save({"model":model.state_dict(),"args":vars(args),"mean":mean,"std":std},out/"checkpoint.pt")
    print("best",best)
    return 0

if __name__=="__main__": raise SystemExit(main())

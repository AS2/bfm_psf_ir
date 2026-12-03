#!/usr/bin/env python3
"""Train a PSF-only VAE (GT PSF -> latent -> GT PSF)."""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import SplitConfig, build_splits
from models import PSFShapeVAE
from training.losses import weighted_otf_loss, ncc_loss, kl_divergence, radial_profile_loss

class PSFOnly(Dataset):
    def __init__(self, arr, idx): self.arr, self.idx = arr, idx
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        j = int(self.idx[i]); return torch.from_numpy(np.asarray(self.arr[j, 0, 0], np.float32))[None]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--modes", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-fraction", type=float, default=0.15)
    ap.add_argument("--kl-weight", type=float, default=1e-4)
    ap.add_argument("--otf-weight", type=float, default=10.0)
    ap.add_argument("--ncc-weight", type=float, default=1.0)
    ap.add_argument("--radial-weight", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/psf_shape_vae")
    a = ap.parse_args()
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SplitConfig(domain=["medical","natural"], test_fraction=0.2, seed=a.seed, psf_group="cell")
    tr_i, te_i, tr_p, te_p = build_splits(ROOT/"data/processed/image_corpus_256", ROOT/"data/processed/psf_micro_grid_10k", cfg)
    arr = np.load(ROOT/"data/processed/psf_micro_grid_10k/psfs.npy", mmap_mode="r")
    tr_idx = tr_p["index"].to_numpy()[:a.limit]; te_idx = te_p["index"].to_numpy()[:max(64,a.limit//4)]
    tr = DataLoader(PSFOnly(arr,tr_idx), batch_size=a.batch_size, shuffle=True)
    va = DataLoader(PSFOnly(arr,te_idx), batch_size=a.batch_size, shuffle=False)
    m = PSFShapeVAE(latent_dim=a.latent, width=a.width, modes=a.modes, out_size=161, encoder_modes=a.modes).to(dev)
    print("params", sum(p.numel() for p in m.parameters())/1e6, "device", dev, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4); steps=a.epochs*len(tr); warm=int(a.warmup_fraction*steps)
    def lr_lambda(step):
        if step<warm: return (step+1)/max(warm,1)
        p=(step-warm)/max(steps-warm,1); return (a.min_lr+(a.lr-a.min_lr)*0.5*(1+math.cos(math.pi*p)))/a.lr
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda); out=ROOT/a.out; out.mkdir(parents=True,exist_ok=True)
    hist={k:[] for k in ["train","val","train_otf","val_otf","train_ncc","val_ncc","train_radial","val_radial","train_kl","val_kl","lr"]}; best=1e9
    def loss_fn(y):
        p,mu,lv,z=m(y); rec=F.mse_loss(p,y); otf=weighted_otf_loss(p,y); ncc=ncc_loss(p,y); rad=radial_profile_loss(p,y); kl=kl_divergence(mu,lv)
        loss=a.otf_weight*otf+a.ncc_weight*ncc+a.radial_weight*rad+a.kl_weight*kl+rec
        return loss,{"loss":loss,"rec":rec,"otf":otf,"ncc":ncc,"radial":rad,"kl":kl}
    for ep in range(a.epochs):
        m.train(); agg=[0.]*6;n=0
        for y in tr:
            y=y.to(dev); loss,d=loss_fn(y); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); sched.step()
            for i,k in enumerate(["loss","otf","ncc","radial","kl","rec"]): agg[i]+=float(d[k])
            n+=1
        m.eval(); v=[0.]*6;vn=0
        with torch.no_grad():
            for y in va:
                y=y.to(dev); _,d=loss_fn(y)
                for i,k in enumerate(["loss","otf","ncc","radial","kl","rec"]): v[i]+=float(d[k])
                vn+=1
        aa=[x/max(n,1) for x in agg]; vv=[x/max(vn,1) for x in v]
        for k,x in zip(["train","train_otf","train_ncc","train_radial","train_kl"],aa): hist[k].append(x)
        for k,x in zip(["val","val_otf","val_ncc","val_radial","val_kl"],vv): hist[k].append(x)
        hist["lr"].append(float(opt.param_groups[0]["lr"]))
        print(f"epoch {ep+1}: train {aa[0]:.4f} [otf {aa[1]:.5f} ncc {aa[2]:.4f} rad {aa[3]:.5f} kl {aa[4]:.3f}] | val {vv[0]:.4f} [otf {vv[1]:.5f} ncc {vv[2]:.4f} rad {vv[3]:.5f} kl {vv[4]:.3f}]",flush=True)
        (out/"history.json").write_text(json.dumps(hist,indent=2))
        if vv[0]<best: best=vv[0]; torch.save({"model":m.state_dict(),"args":vars(a)},out/"checkpoint.pt")
    print("best",best)
    return 0
if __name__=="__main__": raise SystemExit(main())

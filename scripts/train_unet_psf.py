#!/usr/bin/env python3
import argparse,json,math,sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from data import PSFCollate,PSFPairDataset,SplitConfig,build_splits
from models import UNetPSF
from training.losses import forward_reconstruction_loss,ncc_loss,weighted_otf_loss
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--limit",type=int,default=10000); ap.add_argument("--epochs",type=int,default=50); ap.add_argument("--batch-size",type=int,default=8); ap.add_argument("--width",type=int,default=32); ap.add_argument("--lr",type=float,default=2e-4); ap.add_argument("--min-lr",type=float,default=1e-6); ap.add_argument("--warmup-fraction",type=float,default=.15); ap.add_argument("--psf-weight",type=float,default=10); ap.add_argument("--rec-weight",type=float,default=1); ap.add_argument("--ncc-weight",type=float,default=1); ap.add_argument("--device",default="auto"); ap.add_argument("--seed",type=int,default=0); ap.add_argument("--out",default="runs/unet_psf"); a=ap.parse_args()
 dev=a.device if a.device!="auto" else ("cuda" if torch.cuda.is_available() else "cpu")
 cfg=SplitConfig(domain=["medical","natural"],test_fraction=.2,seed=a.seed,psf_group="cell"); tr_i,te_i,tr_p,te_p=build_splits(ROOT/"data/processed/image_corpus_256",ROOT/"data/processed/psf_micro_grid_10k",cfg); tr_i,te_i=tr_i.iloc[:a.limit],te_i.iloc[:max(64,a.limit//4)]
 tr=DataLoader(PSFPairDataset(tr_i,tr_p,ROOT/"data/processed/image_corpus_256",ROOT/"data/processed/psf_micro_grid_10k",train=True,seed=a.seed),batch_size=a.batch_size,shuffle=True,collate_fn=PSFCollate(dev)); va=DataLoader(PSFPairDataset(te_i,te_p,ROOT/"data/processed/image_corpus_256",ROOT/"data/processed/psf_micro_grid_10k",train=False,seed=a.seed),batch_size=a.batch_size,shuffle=False,collate_fn=PSFCollate(dev))
 m=UNetPSF(out_size=161,width=a.width).to(dev); print("params",sum(p.numel() for p in m.parameters())/1e6,flush=True); opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4); steps=a.epochs*len(tr); warm=int(a.warmup_fraction*steps)
 def lr_lambda(step):
  if step<warm: return (step+1)/max(warm,1)
  p=(step-warm)/max(steps-warm,1); return (a.min_lr+(a.lr-a.min_lr)*.5*(1+math.cos(math.pi*p)))/a.lr
 sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda); out=ROOT/a.out; out.mkdir(parents=True,exist_ok=True); hist={k:[] for k in ["train","val","train_otf","val_otf","train_rec","val_rec","train_ncc","val_ncc","lr"]}; best=1e9
 def loss_fn(b):
  p=m(b["x"]); otf=weighted_otf_loss(p,b["y"]); rec=forward_reconstruction_loss(p,b["clean"],b["x"]); ncc=ncc_loss(p,b["y"]); loss=a.psf_weight*otf+a.rec_weight*rec+a.ncc_weight*ncc; return loss,{"loss":loss,"otf":otf,"rec":rec,"ncc":ncc}
 for ep in range(a.epochs):
  m.train(); agg=[0.]*4;n=0
  for b in tr:
   loss,d=loss_fn(b); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1); opt.step(); sched.step(); [agg.__setitem__(i,agg[i]+float(d[k])) for i,k in enumerate(["loss","otf","rec","ncc"])]; n+=1
  m.eval(); v=[0.]*4;vn=0
  with torch.no_grad():
   for b in va:
    loss,d=loss_fn(b); [v.__setitem__(i,v[i]+float(d[k])) for i,k in enumerate(["loss","otf","rec","ncc"])]; vn+=1
  aa=[x/max(n,1) for x in agg]; vv=[x/max(vn,1) for x in v]
  for k,x in zip(["train","train_otf","train_rec","train_ncc"],aa): hist[k].append(x)
  for k,x in zip(["val","val_otf","val_rec","val_ncc"],vv): hist[k].append(x)
  hist["lr"].append(float(opt.param_groups[0]["lr"])); print(f"epoch {ep+1}: train {aa[0]:.4f} [otf {aa[1]:.5f} rec {aa[2]:.5f} ncc {aa[3]:.4f}] | val {vv[0]:.4f} [otf {vv[1]:.5f} rec {vv[2]:.5f} ncc {vv[3]:.4f}]",flush=True); (out/"history.json").write_text(json.dumps(hist,indent=2))
  if vv[0]<best: best=vv[0]; torch.save({"model":m.state_dict(),"args":vars(a)},out/"checkpoint.pt")
 print("best",best)
if __name__=="__main__": raise SystemExit(main())

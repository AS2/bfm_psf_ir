#!/usr/bin/env python3
"""Simplified PSF VAE: MSE forward reconstruction, weighted OTF, KL and RKD."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402

from data import PSFCollate, PSFPairDataset, SplitConfig, build_splits  # noqa: E402
from models import build_model, PatchDiscriminator  # noqa: E402
from training.losses import (  # noqa: E402
    forward_reconstruction_loss, kl_divergence, ncc_loss, rkd_loss,
    soft_neighbor_loss, weighted_otf_loss, radial_profile_loss, log_psf_loss,
)
from training.plots import plot_history  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/processed/image_corpus_256")
    ap.add_argument("--psf", default="data/processed/psf_micro_grid_10k")
    ap.add_argument("--domains", default="medical,natural")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--psf-group", choices=["cell", "objective", "index"],
                    default="cell")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=128)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-fraction", type=float, default=0.2)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--arch", choices=["psf", "fno_attn", "coeff"], default="psf")
    ap.add_argument("--n-modes", type=int, default=20)
    ap.add_argument("--encoder", choices=["cnn", "fno"], default="cnn")
    ap.add_argument("--encoder-modes", type=int, default=32)
    ap.add_argument("--decoder-modes-h", type=int, default=16)
    ap.add_argument("--decoder-modes-w", type=int, default=8)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--fno-modes", type=int, default=12)
    ap.add_argument("--decoder", choices=["cnn", "fno"], default="cnn")
    ap.add_argument("--decoder-width", type=int, default=64)
    ap.add_argument("--decoder-modes", type=int, default=32)
    ap.add_argument("--rec-mode", choices=["forward", "wiener"],
                    default="forward")
    ap.add_argument("--rec-weight", type=float, default=1.0)
    ap.add_argument("--psf-weight", type=float, default=10.0)
    ap.add_argument("--coeff-weight", type=float, default=0.1)
    ap.add_argument("--kl-weight", type=float, default=1e-4)
    ap.add_argument("--contrast-mode", choices=["rkd", "soft", "none"],
                    default="rkd")
    ap.add_argument("--contrast-weight", type=float, default=0.1)
    ap.add_argument("--rec-warmup", type=int, default=0)
    ap.add_argument("--adv-weight", type=float, default=0.0)
    ap.add_argument("--hf-weight", type=float, default=0.0)
    ap.add_argument("--ncc-weight", type=float, default=0.0)
    ap.add_argument("--radial-weight", type=float, default=0.0)
    ap.add_argument("--log-weight", type=float, default=0.0)
    ap.add_argument("--meta-dim", type=int, default=12)
    ap.add_argument("--resume", default="")
    ap.add_argument("--no-decoder-prior", action="store_true", default=False)
    ap.add_argument("--deterministic", action="store_true", default=False)
    ap.add_argument("--d-lr", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/psf_vae")
    ap.add_argument("--harness-experiment", default=None,
                    help="attach this run to a harness experiment id")
    ap.add_argument("--harness-run", default=None,
                    help="optional harness run id (created by `harness run`)")
    return ap.parse_args()


def make_loaders(args, splits, device):
    train_images, test_images, train_psfs, test_psfs = splits
    if args.limit:
        train_images = train_images.iloc[:args.limit]
        test_images = test_images.iloc[:max(64, args.limit // 4)]
    train_ds = PSFPairDataset(train_images, train_psfs, args.corpus, args.psf,
                              train=True, seed=args.seed)
    test_ds = PSFPairDataset(test_images, test_psfs, args.corpus, args.psf,
                             train=False, seed=args.seed)
    collate = PSFCollate(device)
    return (
        DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                   num_workers=args.num_workers, collate_fn=collate),
        DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                   num_workers=args.num_workers, collate_fn=collate),
    )


def batch_losses(model, batch, args, rec_scale=1.0):
    meta = batch["meta"][:, :args.meta_dim]
    out = model(batch["x"], meta)
    if len(out) == 5:
        pred, mu, logvar, _, coeffs = out
        coeff_mse = F.mse_loss(coeffs, batch["psf_coeff"])
    else:
        pred, mu, logvar, _ = out
        coeff_mse = pred.new_zeros(())
    if args.rec_mode == "forward":
        rec = forward_reconstruction_loss(pred, batch["clean"], batch["x"])
    else:
        from training.losses import wiener_reconstruction_loss
        rec = wiener_reconstruction_loss(pred, batch["x"], batch["clean"])
    psf = weighted_otf_loss(pred, batch["y"])
    kl = kl_divergence(mu, logvar)
    if args.contrast_mode == "rkd":
        con = rkd_loss(mu, batch["y"])
    elif args.contrast_mode == "soft":
        con = soft_neighbor_loss(mu, batch["y"])
    else:
        con = mu.new_zeros(())
    if args.hf_weight > 0:
        k = pred.new_tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)
        hp = F.conv2d(pred, k, padding=1)
        hy = F.conv2d(batch["y"], k, padding=1)
        hf = F.mse_loss(hp, hy)
    else:
        hf = pred.new_zeros(())
    ncc = ncc_loss(pred, batch["y"]) if args.ncc_weight > 0 else pred.new_zeros(())
    radial = radial_profile_loss(pred, batch["y"]) if args.radial_weight > 0 else pred.new_zeros(())
    logp = log_psf_loss(pred, batch["y"]) if args.log_weight > 0 else pred.new_zeros(())
    loss = (rec_scale * args.rec_weight * rec + args.psf_weight * psf
            + args.kl_weight * kl + args.contrast_weight * con
            + args.coeff_weight * coeff_mse + args.hf_weight * hf
            + args.ncc_weight * ncc + args.radial_weight * radial
            + args.log_weight * logp)
    return loss, {"loss": loss, "rec": rec, "psf": psf, "kl": kl,
                  "con": con, "coeff": coeff_mse, "hf": hf, "ncc": ncc,
                  "radial": radial, "logp": logp}, pred


def run_epoch(model, loader, args, opt=None, rec_scale=1.0, sched=None,
              disc=None, opt_d=None):
    train = opt is not None
    model.train(train)
    if disc is not None:
        disc.train(train)
    sums, n = {}, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            loss, parts, pred = batch_losses(model, batch, args, rec_scale)
            if train:
                if disc is not None and args.adv_weight > 0:
                    opt_d.zero_grad(set_to_none=True)
                    real = disc(batch["y"])
                    fake = disc(pred.detach())
                    d_loss = 0.5 * (F.binary_cross_entropy_with_logits(real, torch.ones_like(real))
                                    + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake)))
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    opt_d.step()
                    adv = F.binary_cross_entropy_with_logits(
                        disc(pred), torch.ones_like(disc(pred)))
                    loss = loss + args.adv_weight * adv
                    parts["adv"] = adv
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if sched is not None:
                    sched.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


def save_examples(model, loader, device, path, latent):
    model.eval()
    batch = next(iter(loader))
    md = model.meta[0].in_features if model.meta is not None else 0
    meta = batch["meta"][:, :md]
    with torch.no_grad():
        out = model(batch["x"], meta)
        pred = out[0]
        n = min(4, batch["x"].shape[0])
        fig, axes = plt.subplots(n, 4, figsize=(10, 2.6 * n),
                                 facecolor="white", squeeze=False)
        for i in range(n):
            x = batch["x"][i, 0].detach().cpu()
            y = batch["y"][i, 0].detach().cpu()
            p = pred[i, 0].detach().cpu()
            z = torch.randn(1, latent, device=device)
            s = model.decode(z, meta[i:i + 1])[0, 0].detach().cpu()
            for ax, img, title in zip(
                    axes[i], [x, y, p, s],
                    ["x (blurred)", "y (GT PSF)", "reconstruction", "prior sample"]):
                ax.imshow(img, cmap="inferno" if title != "x (blurred)" else "gray",
                          norm=PowerNorm(0.35) if title != "x (blurred)" else None)
                ax.set_title(title, fontsize=8)
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)


def main():
    args = parse_args()
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    cfg = SplitConfig(domain=domains, test_fraction=args.test_fraction,
                      seed=args.seed, psf_group=args.psf_group)
    splits = build_splits(args.corpus, args.psf, cfg)
    print("split:", [len(s) for s in splits])
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    train_loader, test_loader = make_loaders(args, splits, device)
    if args.no_decoder_prior:
        args.decoder_prior = False
    else:
        args.decoder_prior = True
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        a = dict(ck["args"]); a.update(vars(args)); a["arch"] = a.get("arch", "psf")
        args.meta_dim = int(ck["args"].get("meta_dim", 10))
        a["meta_dim"] = args.meta_dim
        model = build_model(a).to(device)
        model.load_state_dict(ck["model"])
        print("resumed", args.resume, flush=True)
    else:
        model = build_model(vars(args)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    disc = PatchDiscriminator().to(device) if args.adv_weight > 0 else None
    opt_d = (torch.optim.AdamW(disc.parameters(), lr=args.d_lr, weight_decay=1e-4)
             if disc is not None else None)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(args.warmup_fraction * total_steps)
    peak = args.lr
    base = args.lr

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        return (args.min_lr + (peak - args.min_lr) * cosine) / base
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    print(f"steps={total_steps} warmup={warmup_steps} peak_lr={peak}", flush=True)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({
        "args": vars(args), "splits": [len(s) for s in splits],
    }, indent=2))

    session = None
    experiment_id = args.harness_experiment or os.environ.get("HARNESS_EXPERIMENT_ID")
    if experiment_id:
        from harness import Harness
        harness = Harness.open()
        session = harness.attach(
            experiment_id,
            run_id=args.harness_run or os.environ.get("HARNESS_RUN_ID"),
        )
        session.log_params({**vars(args), "splits": [len(s) for s in splits]})
        session.log_model(model)

    history = {"train": {}, "val": {}}
    best, bad = float("inf"), 0
    epochs_run = 0
    loop = session.epochs(args.epochs) if session is not None else range(args.epochs)
    for ep in loop:
        epoch = int(ep)
        epochs_run = epoch + 1
        t0 = time.time()
        rec_scale = 0.0 if epoch < args.rec_warmup else 1.0
        tr = run_epoch(model, train_loader, args, opt, rec_scale, sched, disc, opt_d)
        va = run_epoch(model, test_loader, args, None, rec_scale)
        for split, values in [("train", tr), ("val", va)]:
            for k, v in values.items():
                history[split].setdefault(k, []).append(v)
        history.setdefault("lr", []).append(float(opt.param_groups[0]["lr"]))
        score = va["loss"]
        print(f"epoch {epoch + 1}: " +
              ", ".join(f"{k}={tr[k]:.4f}" for k in tr)
              + " | val " + ", ".join(f"{k}={va[k]:.4f}" for k in va)
              + f" | {time.time() - t0:.1f}s", flush=True)
        if session is not None:
            ep.log(train=tr, val=va, lr=float(opt.param_groups[0]["lr"]),
                   extra={"val_score": score},
                   step_time=time.time() - t0)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        plot_history(history, out / "history.png", args.kl_weight,
                     title=out.name)

        state = {"model": model.state_dict(), "args": vars(args),
                 "epoch": epoch + 1}
        torch.save(state, out / "last.pt")
        if score < best - args.min_delta:
            best, bad = score, 0
            torch.save(state, out / "best.pt")
            torch.save(state, out / "checkpoint.pt")
            save_examples(model, test_loader, device, out / "best_examples.png",
                          args.latent)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping at epoch {epoch + 1} (patience {args.patience})")
                break

    if (out / "best.pt").exists():
        ckpt = torch.load(out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        save_examples(model, test_loader, device, out / "final_examples.png",
                      args.latent)
    if session is not None:
        artifacts = [
            ("trainer_history", out / "history.json"),
            ("history_plot", out / "history.png"),
            ("config", out / "config.json"),
            ("best_examples", out / "best_examples.png"),
            ("final_examples", out / "final_examples.png"),
        ]
        for name, path in artifacts:
            if path.exists():
                session.log_artifact(path, name)
        if (session.config.clearml.upload_checkpoints
                and (out / "best.pt").exists()):
            session.log_artifact(out / "best.pt", "best_checkpoint")
        verdict = os.environ.get("HARNESS_VERDICT") or None
        conclusion = os.environ.get("HARNESS_CONCLUSION") or None
        if verdict and not conclusion:
            print("[harness] verdict without conclusion; leaving pending",
                  flush=True)
            verdict = None
        session.finish(
            verdict=verdict, conclusion=conclusion,
            summary={"best_val_loss": None if best == float("inf") else best,
                     "epochs_run": epochs_run},
        )
    print("best loss:", best, "| artifacts:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Training-history plots shared by the trainer and the replot utility."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_history(history: dict, path: Path, kl_weight: float,
                 title: str = "") -> None:
    epochs = list(range(1, len(history["train"]["loss"]) + 1))
    beta_kl = {
        "train": [kl_weight * x for x in history["train"].get("kl", [])],
        "val": [kl_weight * x for x in history["val"].get("kl", [])],
    }
    panels = [
        ("loss", "loss", history),
        ("rec", "reconstruction", history),
        ("psf", "weighted OTF", history),
        ("kl", "KL (nats)", history),
        ("con", "contrastive / RKD", history),
        ("beta_kl", f"β·KL (β={kl_weight:g})", beta_kl),
    ]
    panels.append(("lr", "learning rate", {"train": history.get("lr", [])}))
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.8), facecolor="white")
    for ax, (key, label, source) in zip(axes.flat, panels):
        if key == "beta_kl":
            tr, va = source["train"], source["val"]
        elif key == "lr":
            tr, va = source["train"], []
        else:
            tr, va = source["train"].get(key, []), source["val"].get(key, [])
        ax.plot(epochs[:len(tr)], tr, label="train")
        if va:
            ax.plot(epochs[:len(va)], va, label="test")
        ax.set_title(label, fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

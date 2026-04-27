"""Build the anime dataset, fine-tune the model, and sample the result."""

import glob
import os
import pickle

import numpy as np
import torch
import matplotlib.pyplot as plt

from src.config import SEED, DEVICE, seed_everything
from src.sg3_setup import ensure_stylegan3_on_path, disable_custom_ops
from src.dataset import build_dataset_zip, make_dataloader
from src.finetune import load_trainable_networks, finetune
from src.models import tensor_to_pil

RAW_DIR = "./data/anime_raw/images"
SNAP_DIR = os.path.abspath("./outputs/finetune/snapshots")


def main():
    seed_everything(SEED)
    ensure_stylegan3_on_path()
    disable_custom_ops()

    zip_path = build_dataset_zip(RAW_DIR)
    # batch_size=3 keeps VRAM within the 16 GB on the RTX 5060 Ti used here.
    _, dataloader = make_dataloader(zip_path, resolution=256, batch_size=3)

    G, D, G_ema = load_trainable_networks(batch_size=3)
    finetune(G, D, G_ema, dataloader, total_kimg=10, batch_size=3)

    sample_finetuned()


def sample_finetuned():
    """Load the newest snapshot and render a 4x4 grid of samples."""
    snapshots = sorted(glob.glob(os.path.join(SNAP_DIR, "network-snapshot-*.pkl")))
    if not snapshots:
        print("No snapshots found; run training first.")
        return

    ckpt = snapshots[-1]
    print("Loading fine-tuned snapshot:", ckpt)
    with open(ckpt, "rb") as f:
        G_ft = pickle.load(f)["G_ema"].to(DEVICE).eval()
    for p in G_ft.parameters():
        p.requires_grad_(False)

    rng = np.random.RandomState(SEED + 4)
    sample_seeds = [int(x) for x in rng.randint(0, 100_000, size=16)]

    imgs = []
    for s in sample_seeds:
        z = torch.from_numpy(np.random.RandomState(s).randn(1, G_ft.z_dim)).to(DEVICE).float()
        c = torch.zeros([1, G_ft.c_dim], device=DEVICE)
        with torch.no_grad():
            img = G_ft(z, c, truncation_psi=0.7, noise_mode="const")
        imgs.append((s, tensor_to_pil(img)[0]))

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for ax, (s, pil) in zip(axes.flat, imgs):
        ax.imshow(pil)
        ax.set_title(f"seed={s}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Samples from fine-tuned StyleGAN3 (Anime Faces)", fontsize=14)
    plt.tight_layout()
    os.makedirs("outputs/finetune", exist_ok=True)
    plt.savefig("outputs/finetune/finetuned_samples.png", dpi=120, bbox_inches="tight")
    print("Saved outputs/finetune/finetuned_samples.png")


if __name__ == "__main__":
    main()

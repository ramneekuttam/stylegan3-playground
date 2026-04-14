"""Generator loading and small tensor/latent utilities shared by all tasks."""

import pickle

import numpy as np
import torch
from PIL import Image

from .config import DEVICE, PRETRAINED_PATH


def load_stylegan3(pkl_path=PRETRAINED_PATH, device=DEVICE):
    """Load the StyleGAN3 generator (EMA weights) from a pickle."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    G = data["G_ema"].to(device).eval()
    for p in G.parameters():
        p.requires_grad_(False)
    return G


def describe(G) -> None:
    """Print the key generator dimensions."""
    print("Loaded generator.")
    print("  z_dim =", G.z_dim)
    print("  w_dim =", G.w_dim)
    print("  num_ws =", G.num_ws, "  (number of style layers)")
    print("  img_resolution =", G.img_resolution)


def tensor_to_pil(img_tensor):
    """Convert a (N, 3, H, W) generator output in [-1, 1] to a list of PIL images."""
    img = (img_tensor.clamp(-1, 1) + 1) * 127.5
    img = img.permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy()
    return [Image.fromarray(a, "RGB") for a in img]


def seed_to_z(G, seed, device=DEVICE):
    """Deterministic z latent for a given integer seed."""
    z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim))
    return z.to(device).float()


def seed_to_w(G, seed, truncation_psi=0.7, device=DEVICE):
    """Map a seed's z latent through the mapping network to W space."""
    z = seed_to_z(G, seed, device)
    c = torch.zeros([1, G.c_dim], device=device)
    with torch.no_grad():
        w = G.mapping(z, c, truncation_psi=truncation_psi)
    return w


def synthesize_from_w(G, w, noise_mode="const"):
    """Run the synthesis network on a W latent and return a PIL image."""
    with torch.no_grad():
        img = G.synthesis(w, noise_mode=noise_mode)
    return tensor_to_pil(img)[0]

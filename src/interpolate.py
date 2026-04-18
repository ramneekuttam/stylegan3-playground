"""Latent space interpolation between two seeds.

We map both seeds into W space, linearly interpolate (torch.lerp) between the
two latents over `num_steps` equally spaced alphas, synthesize each intermediate
image, and lay the sequence out in a single matplotlib figure.
"""

import os

import matplotlib.pyplot as plt
import torch

from .config import OUTPUTS_DIR
from .models import seed_to_w, synthesize_from_w


def interpolate_between_seeds(
    G,
    seed_a,
    seed_b,
    num_steps=10,
    truncation_psi=0.7,
    out_dir=os.path.join(OUTPUTS_DIR, "interpolation"),
    save_figure_path=os.path.join(OUTPUTS_DIR, "interpolation", "interp.png"),
):
    """Interpolate in W space from seed_a to seed_b and save the strip figure.

    Returns a list of (alpha, PIL image) tuples.
    """
    os.makedirs(out_dir, exist_ok=True)
    w_a = seed_to_w(G, seed_a, truncation_psi)
    w_b = seed_to_w(G, seed_b, truncation_psi)

    alphas = torch.linspace(0.0, 1.0, num_steps, device=w_a.device)
    images = []
    for i, alpha in enumerate(alphas):
        w_interp = torch.lerp(w_a, w_b, alpha)
        pil = synthesize_from_w(G, w_interp)
        pil.save(os.path.join(out_dir, f"interp_{i:02d}_a{alpha.item():.2f}.png"))
        images.append((alpha.item(), pil))

    cols = num_steps
    fig, axes = plt.subplots(1, cols, figsize=(2.5 * cols, 2.8))
    for ax, (a, pil) in zip(axes, images):
        ax.imshow(pil)
        ax.set_title(f"a={a:.2f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"W-space interpolation: seed {seed_a} -> seed {seed_b}", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_figure_path, dpi=120, bbox_inches="tight")
    plt.show()
    return images

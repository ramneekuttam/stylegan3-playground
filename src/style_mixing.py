"""Style mixing with a pretrained StyleGAN3 model.

Each seed is mapped into the intermediate latent space W+ (one w vector per
synthesis layer). To mix, we take a source (row) latent and overwrite a chosen
set of layers with the corresponding layers from a style (column) latent.

Which layers you replace controls *what* is transferred:

  * low / coarse layers  -> pose, face shape, overall geometry
  * middle layers        -> facial features, hair structure
  * high / fine layers   -> colour scheme, lighting, micro texture

Replacing coarse layers makes the source take on the style image's structure,
while replacing only fine layers keeps the source's identity and just repaints
its colour/texture. Vary `style_layers` to see this trade-off.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import OUTPUTS_DIR
from .models import tensor_to_pil


def style_mix(
    G,
    row_seeds,
    col_seeds,
    style_layers,
    truncation_psi=0.7,
    out_path=os.path.join(OUTPUTS_DIR, "style_mixing", "style_mix.png"),
    title_suffix="",
):
    """Render a (rows x cols) style-mixing grid and save it to out_path."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    device = next(G.parameters()).device
    num_ws = G.num_ws

    def w_of(seed):
        z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).to(device).float()
        c = torch.zeros([1, G.c_dim], device=device)
        with torch.no_grad():
            w = G.mapping(z, c, truncation_psi=truncation_psi)
        return w[0]

    row_w = {s: w_of(s) for s in row_seeds}
    col_w = {s: w_of(s) for s in col_seeds}

    def render(w_single):
        with torch.no_grad():
            img = G.synthesis(w_single.unsqueeze(0), noise_mode="const")
        return tensor_to_pil(img)[0]

    style_layers = list(style_layers)
    assert all(0 <= l < num_ws for l in style_layers), \
        f"style_layers must all be in [0, {num_ws - 1}]"

    n_rows = len(row_seeds) + 1
    n_cols = len(col_seeds) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.4 * n_rows))

    axes[0, 0].axis("off")
    for j, cs in enumerate(col_seeds):
        axes[0, j + 1].imshow(render(col_w[cs]))
        axes[0, j + 1].set_title(f"style\nseed={cs}", fontsize=9)
        axes[0, j + 1].axis("off")
    for i, rs in enumerate(row_seeds):
        axes[i + 1, 0].imshow(render(row_w[rs]))
        axes[i + 1, 0].set_ylabel(
            f"source\nseed={rs}", fontsize=9, rotation=0, labelpad=35, va="center"
        )
        axes[i + 1, 0].set_xticks([])
        axes[i + 1, 0].set_yticks([])

    for i, rs in enumerate(row_seeds):
        for j, cs in enumerate(col_seeds):
            w_mixed = row_w[rs].clone()
            for l in style_layers:
                w_mixed[l] = col_w[cs][l]
            axes[i + 1, j + 1].imshow(render(w_mixed))
            axes[i + 1, j + 1].axis("off")

    fig.suptitle(
        f"Style mixing - replacing layers {style_layers} of source w+ with style w+ {title_suffix}",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.show()

"""Generate captioned face images from random seeds and save a grid."""

import numpy as np
import matplotlib.pyplot as plt

from src.config import SEED, seed_everything
from src.sg3_setup import ensure_stylegan3_on_path, disable_custom_ops
from src.models import load_stylegan3
from src.generate import generate_images_from_seeds


def main():
    seed_everything(SEED)
    ensure_stylegan3_on_path()
    disable_custom_ops()

    G = load_stylegan3()
    rng = np.random.RandomState(SEED)
    seeds = [int(x) for x in rng.randint(0, 10_000, size=6)]
    print("Sampling seeds:", seeds)

    results = generate_images_from_seeds(G, seeds, truncation_psi=0.7)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, (s, pil, _) in zip(axes.flat, results):
        ax.imshow(pil)
        ax.axis("off")
    fig.suptitle("Generated images with seed captions", fontsize=14)
    plt.tight_layout()
    plt.savefig("outputs/generation/grid.png", dpi=120, bbox_inches="tight")
    print("Saved outputs/generation/grid.png")


if __name__ == "__main__":
    main()

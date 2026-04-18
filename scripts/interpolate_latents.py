"""Interpolate in W space between two random seeds and save the strip figure."""

import numpy as np

from src.config import SEED, seed_everything
from src.sg3_setup import ensure_stylegan3_on_path, disable_custom_ops
from src.models import load_stylegan3
from src.interpolate import interpolate_between_seeds


def main():
    seed_everything(SEED)
    ensure_stylegan3_on_path()
    disable_custom_ops()

    G = load_stylegan3()
    rng = np.random.RandomState(SEED + 1)
    seed_a, seed_b = int(rng.randint(0, 100000)), int(rng.randint(0, 100000))
    print(f"Interpolating between seed_a={seed_a} and seed_b={seed_b}")

    interpolate_between_seeds(G, seed_a, seed_b, num_steps=10)
    print("Saved outputs/interpolation/interp.png")


if __name__ == "__main__":
    main()

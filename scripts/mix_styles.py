"""Style mixing over a few source/style seeds.

We sweep a couple of different `style_layers` sets to show how coarse vs. fine
layer replacement changes what gets transferred.
"""

import numpy as np

from src.config import SEED, seed_everything
from src.sg3_setup import ensure_stylegan3_on_path, disable_custom_ops
from src.models import load_stylegan3
from src.style_mixing import style_mix


def main():
    seed_everything(SEED)
    ensure_stylegan3_on_path()
    disable_custom_ops()

    G = load_stylegan3()
    rng = np.random.RandomState(SEED + 2)
    row_seeds = [int(x) for x in rng.randint(0, 10_000, size=3)]
    col_seeds = [int(x) for x in rng.randint(0, 10_000, size=3)]
    print("row (source) seeds:", row_seeds)
    print("col (style)  seeds:", col_seeds)
    print(f"Generator has num_ws = {G.num_ws} style layers")

    # Coarse layers -> transfer pose/structure.
    style_mix(G, row_seeds, col_seeds, style_layers=range(0, 4),
              out_path="outputs/style_mixing/style_mix_coarse.png", title_suffix="(coarse)")
    # Middle layers -> transfer facial features / identity.
    style_mix(G, row_seeds, col_seeds, style_layers=range(4, 8),
              out_path="outputs/style_mixing/style_mix_middle.png", title_suffix="(middle)")
    # Fine layers -> transfer colour/texture only.
    style_mix(G, row_seeds, col_seeds, style_layers=range(8, G.num_ws),
              out_path="outputs/style_mixing/style_mix_fine.png", title_suffix="(fine)")
    print("Saved outputs/style_mixing/style_mix_*.png")


if __name__ == "__main__":
    main()

"""Global configuration and reproducibility helpers."""

import os
import random

import numpy as np
import torch

# Fixed base seed used throughout the project so every run is reproducible.
SEED = 2023425

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Default local paths (kept out of git via .gitignore).
CHECKPOINTS_DIR = os.path.abspath("./checkpoints")
DATA_DIR = os.path.abspath("./data")
OUTPUTS_DIR = os.path.abspath("./outputs")

PRETRAINED_PATH = os.path.join(CHECKPOINTS_DIR, "stylegan3-t-ffhq-1024x1024.pkl")
PRETRAINED_256_PATH = os.path.join(CHECKPOINTS_DIR, "stylegan3-t-ffhqu-256x256.pkl")
PRETRAINED_256_URL = (
    "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/"
    "versions/1/files/stylegan3-t-ffhqu-256x256.pkl"
)


def seed_everything(seed: int = SEED) -> None:
    """Seed python / numpy / torch RNGs for reproducible generation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

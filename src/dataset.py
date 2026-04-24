"""Anime Faces dataset preparation.

Two stages:

  1. `build_dataset_zip` calls the official StyleGAN3 `dataset_tool.py` to
     centre-crop / resize the raw images to 256x256 and pack them into the
     zip format the training loop expects.
  2. `AnimeZipDataset` reads that zip lazily and yields normalised tensors in
     [-1, 1], with a random horizontal flip for light augmentation.
"""

import io
import os
import subprocess
import sys
import zipfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import DATA_DIR
from .sg3_setup import STYLEGAN3_DIR

DATASET_ZIP = os.path.join(DATA_DIR, "anime_256.zip")


def build_dataset_zip(raw_dir, dataset_zip=DATASET_ZIP, resolution="256x256"):
    """Pack raw images into a StyleGAN3 dataset zip via dataset_tool.py."""
    if os.path.isfile(dataset_zip):
        size_mb = os.path.getsize(dataset_zip) / 1e6
        print(f"Dataset zip already exists at {dataset_zip} ({size_mb:.1f} MB)")
        return dataset_zip

    os.makedirs(os.path.dirname(dataset_zip), exist_ok=True)
    cmd = [
        sys.executable,
        os.path.join(STYLEGAN3_DIR, "dataset_tool.py"),
        "--source", os.path.abspath(raw_dir),
        "--dest", dataset_zip,
        "--resolution", resolution,
        "--transform", "center-crop",
    ]
    print(" ".join(cmd))
    subprocess.check_call(cmd)
    return dataset_zip


class AnimeZipDataset(Dataset):
    """Lazily reads images from a packed dataset zip and normalises to [-1, 1]."""

    def __init__(self, zip_path, resolution=256):
        self.zip_path = zip_path
        self.resolution = resolution
        self.zf = zipfile.ZipFile(zip_path, "r")
        self.image_names = sorted(
            n for n in self.zf.namelist() if n.lower().endswith(".jpg")
        )
        print(f"Dataset: {len(self.image_names)} images from {zip_path}")

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        try:
            data = self.zf.read(self.image_names[idx])
            img = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            # Skip an unreadable entry by sampling another index at random.
            return self[torch.randint(len(self), (1,)).item()]
        img = img.resize((self.resolution, self.resolution), Image.LANCZOS)
        if torch.rand(1).item() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        arr = np.array(img, dtype=np.float32).transpose(2, 0, 1)
        arr = arr / 127.5 - 1.0
        return torch.from_numpy(arr)


def make_dataloader(zip_path=DATASET_ZIP, resolution=256, batch_size=4):
    """Convenience wrapper returning (dataset, dataloader)."""
    dataset = AnimeZipDataset(zip_path, resolution=resolution)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    return dataset, dataloader

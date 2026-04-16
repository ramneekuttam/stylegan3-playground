"""Image generation from a pretrained model with a seed caption overlay.

For each seed we sample a z latent, run the generator, then draw the seed
number onto the image with PIL before saving it. The caption makes it trivial
to tell which image came from which seed.
"""

import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .config import DEVICE, OUTPUTS_DIR
from .models import tensor_to_pil


def _get_font(size):
    """Return a bold TrueType font if one is available, else PIL's default."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/Library/Fonts/Arial Bold.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def overlay_seed_caption(pil_img: Image.Image, seed: int) -> Image.Image:
    """Draw a semi-transparent banner with 'Seed: <n>' along the bottom edge."""
    img = pil_img.copy().convert("RGB")
    W, H = img.size
    banner_h = max(40, H // 16)
    font_size = max(18, H // 28)
    font = _get_font(font_size)

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([0, H - banner_h, W, H], fill=(0, 0, 0, 160))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(img)
    text = f"Seed: {seed}"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (W - tw) // 2
    ty = H - banner_h + (banner_h - th) // 2 - 2
    draw.text((tx, ty), text, fill=(255, 255, 255), font=font)
    return img


def generate_images_from_seeds(
    G,
    seeds,
    truncation_psi=0.7,
    noise_mode="const",
    out_dir=os.path.join(OUTPUTS_DIR, "generation"),
    device=DEVICE,
):
    """Generate one captioned image per seed and save them to out_dir.

    Returns a list of (seed, PIL image, saved path) tuples.
    """
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for s in seeds:
        z = torch.from_numpy(np.random.RandomState(s).randn(1, G.z_dim)).to(device).float()
        c = torch.zeros([1, G.c_dim], device=device)
        with torch.no_grad():
            img = G(z, c, truncation_psi=truncation_psi, noise_mode=noise_mode)
        pil = tensor_to_pil(img)[0]
        pil = overlay_seed_caption(pil, s)
        out_path = os.path.join(out_dir, f"seed_{s:06d}.png")
        pil.save(out_path)
        results.append((s, pil, out_path))
        print(f"  saved {out_path}")
    return results

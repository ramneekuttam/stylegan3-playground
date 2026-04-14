"""StyleGAN3 experiments package.

Helper modules refactored out of the exploratory notebook so each capability
can be imported and run as plain Python.

    generate.py       image generation with seed-caption overlay
    interpolate.py    W-space latent interpolation between two seeds
    style_mixing.py   layer-wise style mixing
    dataset.py        anime dataset pipeline
    finetune.py       fine-tuning a pretrained model on a custom domain
"""

__all__ = [
    "config",
    "sg3_setup",
    "models",
    "generate",
    "interpolate",
    "style_mixing",
    "dataset",
    "finetune",
]

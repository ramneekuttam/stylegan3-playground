"""Make the official NVlabs/stylegan3 repo importable.

This project builds on top of NVIDIA's reference implementation. We clone it
once into ./stylegan3 and put it on sys.path so `torch_utils`, `dnnlib`, etc.
are importable.

On machines without a working CUDA/ninja toolchain the custom ops fail to
compile. We fall back to the (slower) native PyTorch implementations by turning
their `_init` off — this keeps everything runnable on CPU / plain GPUs.
"""

import os
import subprocess
import sys

STYLEGAN3_DIR = os.path.abspath("./stylegan3")
STYLEGAN3_URL = "https://github.com/NVlabs/stylegan3.git"


def ensure_stylegan3_on_path():
    """Clone the stylegan3 repo if missing and add it to sys.path."""
    if not os.path.isdir(STYLEGAN3_DIR):
        subprocess.check_call(["git", "clone", STYLEGAN3_URL, STYLEGAN3_DIR])
        print("Cloned StyleGAN3 repo.")
    else:
        print("StyleGAN3 repo already exists.")

    if STYLEGAN3_DIR not in sys.path:
        sys.path.insert(0, STYLEGAN3_DIR)
    return STYLEGAN3_DIR


def disable_custom_ops():
    """Force native PyTorch fallbacks for the custom CUDA ops.

    Avoids ninja/nvcc compilation crashes at the cost of speed. Must be called
    after `ensure_stylegan3_on_path()`.
    """
    import torch_utils.ops.bias_act as _ba
    import torch_utils.ops.conv2d_gradfix as _cg
    import torch_utils.ops.filtered_lrelu as _fl
    import torch_utils.ops.upfirdn2d as _ud

    _ba._init = lambda: False
    _fl._init = lambda: False
    _ud._init = lambda: False
    _cg._init = lambda: False
    print("Custom CUDA ops disabled; using native PyTorch fallbacks.")

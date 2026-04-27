# StyleGAN3 Playground

Experiments with a pretrained [StyleGAN3](https://github.com/NVlabs/stylegan3)
model — image generation, latent-space interpolation, style mixing, and
fine-tuning on a custom (anime faces) domain. The exploratory work lives in
[`notebooks/stylegan3_experiments.ipynb`](notebooks/stylegan3_experiments.ipynb);
the reusable pieces are factored into the `src/` package with thin runner
scripts in `scripts/`.

## What's here

| Capability | Module | Runner |
|------------|--------|--------|
| Seed-captioned image generation | [`src/generate.py`](src/generate.py) | [`scripts/generate_faces.py`](scripts/generate_faces.py) |
| W-space latent interpolation | [`src/interpolate.py`](src/interpolate.py) | [`scripts/interpolate_latents.py`](scripts/interpolate_latents.py) |
| Layer-wise style mixing | [`src/style_mixing.py`](src/style_mixing.py) | [`scripts/mix_styles.py`](scripts/mix_styles.py) |
| Anime dataset + fine-tuning | [`src/dataset.py`](src/dataset.py), [`src/finetune.py`](src/finetune.py) | [`scripts/finetune_anime.py`](scripts/finetune_anime.py) |

Shared plumbing lives in [`src/config.py`](src/config.py) (seeds, paths, device),
[`src/sg3_setup.py`](src/sg3_setup.py) (clones the StyleGAN3 repo and disables the
custom CUDA ops for CPU-safe runs) and [`src/models.py`](src/models.py) (generator
loading and tensor/latent helpers).

## Setup

```bash
pip install -r requirements.txt
```

The StyleGAN3 reference repo is cloned automatically into `./stylegan3` on first
run. Pretrained checkpoints are expected under `./checkpoints/`:

- `stylegan3-t-ffhq-1024x1024.pkl` — generation / interpolation / style mixing
- `stylegan3-t-ffhqu-256x256.pkl` — starting point for fine-tuning

## Usage

Run any capability from the project root so the `src` package is importable:

```bash
python -m scripts.generate_faces       # captioned samples -> outputs/generation/
python -m scripts.interpolate_latents  # interpolation strip -> outputs/interpolation/
python -m scripts.mix_styles           # style-mix grids -> outputs/style_mixing/
python -m scripts.finetune_anime       # dataset + fine-tuning -> outputs/finetune/
```

## Results

Selected figures (full-resolution versions under `outputs/`):

- **Generation** — six seeds, each captioned with its seed number
  (`outputs/generation/grid.png`).
- **Interpolation** — smooth W-space transition between two seeds over 10 steps
  (`outputs/interpolation/interp.png`).
- **Style mixing** — coarse / middle / fine layer swaps, showing how each band
  transfers pose, facial features, and colour respectively
  (`outputs/style_mixing/`).
- **Fine-tuning** — samples from the model after adapting to anime faces
  (`outputs/finetune/finetuned_samples.png`).

A full write-up with figures is in [`docs/report.pdf`](docs/report.pdf).

## Layout

```
src/        reusable modules (generation, interpolation, style mixing, fine-tuning)
scripts/    command-line runners for each capability
notebooks/  end-to-end exploratory notebook
outputs/    generated figures
docs/        report
```

## Hardware

All generation and fine-tuning was run on a single **NVIDIA GeForce RTX 5060 Ti
(16 GB)**. The small batch sizes and short fine-tuning schedule in the runners
are tuned to fit comfortably in that VRAM budget.

## Notes

The custom CUDA ops from the upstream repo are disabled in `sg3_setup.py` so
everything runs on plain PyTorch (slower, but avoids ninja/nvcc build issues).
Remove that call if you have a working toolchain and want the fast path.

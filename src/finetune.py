"""Fine-tuning a pretrained StyleGAN3 on Anime Faces.

A compact re-implementation of the StyleGAN3 training step: non-saturating
logistic GAN loss with a lazily-applied R1 gradient penalty, plus an EMA copy
of the generator for sampling. We resume from the 256x256 FFHQ-U checkpoint and
adapt it to the anime domain, snapshotting the networks every `snapshot_kimg`.
"""

import copy
import os
import pickle
import time

import torch
import torch.nn.functional as F

from .config import DEVICE, OUTPUTS_DIR, PRETRAINED_256_PATH


def load_trainable_networks(pretrained_path=PRETRAINED_256_PATH, batch_size=4, device=DEVICE):
    """Load G / D (trainable) and an EMA copy of G from a checkpoint pickle."""
    with open(pretrained_path, "rb") as f:
        resume_data = pickle.load(f)
    G = resume_data["G_ema"].to(device).train()
    D = resume_data["D"].to(device).train()
    G_ema = copy.deepcopy(G).eval()

    for p in G.parameters():
        p.requires_grad_(True)
    for p in D.parameters():
        p.requires_grad_(True)

    # The minibatch-std layer's group size must divide the (small) batch size.
    for _, module in D.named_modules():
        if hasattr(module, "group_size"):
            module.group_size = min(8, batch_size)
    return G, D, G_ema


def finetune(
    G,
    D,
    G_ema,
    dataloader,
    total_kimg=10,
    batch_size=3,
    r1_gamma=6.6,
    r1_interval=16,
    ema_beta=0.999,
    snapshot_kimg=1,
    snap_dir=os.path.join(OUTPUTS_DIR, "finetune", "snapshots"),
    device=DEVICE,
):
    """Run the fine-tuning loop and periodically snapshot the networks."""
    os.makedirs(snap_dir, exist_ok=True)

    G_opt = torch.optim.Adam(G.parameters(), lr=0.0025, betas=(0.0, 0.99), eps=1e-8)
    D_opt = torch.optim.Adam(D.parameters(), lr=0.002, betas=(0.0, 0.99), eps=1e-8)

    total_steps = (total_kimg * 1000) // batch_size
    data_iter = iter(dataloader)
    cur_kimg = 0.0
    t_start = time.time()
    last_snap_kimg = -1

    print(f"Training for {total_kimg} kimg ({total_steps} steps, batch={batch_size})")
    print(f"Snapshots every {snapshot_kimg} kimg -> {snap_dir}\n")

    for step in range(total_steps):
        try:
            real = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            real = next(data_iter)
        real = real.to(device)

        # ---- Discriminator step ----
        D_opt.zero_grad()
        z = torch.randn(batch_size, G.z_dim, device=device)
        c = torch.zeros(batch_size, G.c_dim, device=device)
        with torch.no_grad():
            fake = G(z, c)
        d_real = D(real, c)
        d_fake = D(fake, c)
        d_loss = F.softplus(-d_real).mean() + F.softplus(d_fake).mean()

        if step % r1_interval == 0:
            real_r1 = real.detach().requires_grad_(True)
            d_r1 = D(real_r1, c)
            r1_grads = torch.autograd.grad(
                outputs=d_r1.sum(), inputs=real_r1, create_graph=True
            )[0]
            r1_penalty = r1_grads.square().sum([1, 2, 3]).mean()
            d_loss = d_loss + (r1_gamma / 2) * r1_penalty * r1_interval

        d_loss.backward()
        D_opt.step()

        # ---- Generator step ----
        G_opt.zero_grad()
        z = torch.randn(batch_size, G.z_dim, device=device)
        fake = G(z, c)
        g_loss = F.softplus(-D(fake, c)).mean()
        g_loss.backward()
        G_opt.step()

        # ---- EMA update ----
        with torch.no_grad():
            for p_ema, p in zip(G_ema.parameters(), G.parameters()):
                p_ema.lerp_(p, 1 - ema_beta)

        cur_kimg = (step + 1) * batch_size / 1000.0

        if (step + 1) % 200 == 0 or step == 0:
            elapsed = time.time() - t_start
            kimg_s = cur_kimg / elapsed if elapsed > 0 else 0
            eta = (total_kimg - cur_kimg) / kimg_s if kimg_s > 0 else 0
            print(
                f"  kimg {cur_kimg:7.1f}/{total_kimg} | d_loss {d_loss.item():.3f} "
                f"| g_loss {g_loss.item():.3f} | {kimg_s:.2f} kimg/s | ETA {eta / 60:.0f} min"
            )

        snap_kimg_bin = int(cur_kimg // snapshot_kimg)
        if snap_kimg_bin > last_snap_kimg:
            last_snap_kimg = snap_kimg_bin
            _save_snapshot(G, D, G_ema, snap_dir, cur_kimg)

    final = _save_snapshot(G, D, G_ema, snap_dir, cur_kimg)
    print(f"\nTraining complete. Final snapshot: {final}")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} minutes")
    return final


def _save_snapshot(G, D, G_ema, snap_dir, cur_kimg):
    snap_path = os.path.join(snap_dir, f"network-snapshot-{int(cur_kimg):06d}.pkl")
    snap_data = {
        "G": copy.deepcopy(G).eval().cpu(),
        "D": copy.deepcopy(D).eval().cpu(),
        "G_ema": copy.deepcopy(G_ema).eval().cpu(),
    }
    with open(snap_path, "wb") as f:
        pickle.dump(snap_data, f)
    print(f"  >> Snapshot saved: {snap_path}")
    return snap_path

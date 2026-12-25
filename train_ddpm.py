#!/usr/bin/env python3
"""Train a small diffusion model for SeoraAI on a CPU runner.

Free GPU is not always available, but a GitHub Actions runner is, and it is free
for public repositories. A small DDPM at 64x64 does not need a GPU to learn: it
needs a few thousand steps, and it produces real images at the end.

    STEPS=1500 BS=16 python3 train_ddpm.py

Outputs into OUT (default ./out):
    model/            the trained UNet, loadable with UNet2DModel.from_pretrained
    samples.png       an 4x4 grid of images from the trained model
    metrics.json      steps, final loss, wall time, dataset, licence note
"""
import json
import os
import time

import numpy as np
import torch
from datasets import load_dataset
from diffusers import DDPMScheduler, DDIMScheduler, UNet2DModel
from PIL import Image
from torch.utils.data import DataLoader, Dataset

STEPS = int(os.environ.get("STEPS", "1200"))
BS = int(os.environ.get("BS", "16"))
LR = float(os.environ.get("LR", "2e-4"))
SIZE = int(os.environ.get("SIZE", "64"))
OUT = os.environ.get("OUT", "out")
SEED = int(os.environ.get("SEED", "0"))
DATASET = os.environ.get("DATASET", "huggan/smithsonian_butterflies_subset")

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))


class Packed(Dataset):
    """Dataset already resized into one uint8 tensor: no decode cost per step."""

    def __init__(self, arr):
        self.arr = arr

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        return torch.from_numpy(self.arr[i]).float().div(127.5).sub(1.0).permute(2, 0, 1)


def build_dataset(limit=1200):
    print("loading", DATASET, flush=True)
    ds = load_dataset(DATASET, split="train")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    arr = np.zeros((len(ds), SIZE, SIZE, 3), dtype=np.uint8)
    for i, row in enumerate(ds):
        img = row["image"].convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
        arr[i] = np.asarray(img)
        if i % 200 == 0:
            print("prepared", i, flush=True)
    print("dataset ready", arr.shape, flush=True)
    return arr


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    arr = build_dataset()
    loader = DataLoader(Packed(arr), batch_size=BS, shuffle=True, drop_last=True,
                        num_workers=0)

    model = UNet2DModel(
        sample_size=SIZE,
        in_channels=3,
        out_channels=3,
        layers_per_block=1,
        block_out_channels=(64, 128, 128),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
    )
    print("parameters: %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)

    noise = DDPMScheduler(num_train_timesteps=1000)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    losses = []
    step = 0
    while step < STEPS:
        for batch in loader:
            t = torch.randint(0, noise.config.num_train_timesteps, (batch.shape[0],)).long()
            noise_t = torch.randn_like(batch)
            noisy = noise.add_noise(batch, noise_t, t)
            pred = model(noisy, t).sample
            loss = torch.nn.functional.mse_loss(pred, noise_t)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            if step % 300 == 0 and step:
                model.save_pretrained(os.path.join(OUT, "model"))
                with open(os.path.join(OUT, "checkpoint_step.txt"), "w") as fh:
                    fh.write(str(step))
                print("checkpoint at step %d" % step, flush=True)
            if step % 25 == 0:
                print("step %d loss %.4f elapsed %.1f min" % (step, loss.item(), (time.time() - t0) / 60), flush=True)
            step += 1
            if step >= STEPS:
                break

    model.save_pretrained(os.path.join(OUT, "model"))

    # Sample with DDIM: 50 steps instead of 1000, which matters on CPU.
    sampler = DDIMScheduler.from_config(noise.config)
    sampler.set_timesteps(50)
    gen = torch.Generator().manual_seed(SEED)
    x = torch.randn(16, 3, SIZE, SIZE, generator=gen)
    for t in sampler.timesteps:
        with torch.no_grad():
            eps = model(x, t).sample
        x = sampler.step(eps, t, x).prev_sample
    imgs = (x.clamp(-1, 1) + 1) / 2
    grid = Image.new("RGB", (SIZE * 4, SIZE * 4))
    for i in range(16):
        tile = Image.fromarray((imgs[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        grid.paste(tile, ((i % 4) * SIZE, (i // 4) * SIZE))
    grid.save(os.path.join(OUT, "samples.png"))

    meta = {
        "dataset": DATASET,
        "dataset_note": "Smithsonian butterflies subset via Hugging Face; images are public-domain museum specimens",
        "size": SIZE,
        "steps": STEPS,
        "batch": BS,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "loss_first_25": round(float(np.mean(losses[:25])), 4),
        "loss_last_25": round(float(np.mean(losses[-25:])), 4),
        "minutes": round((time.time() - t0) / 60, 1),
        "device": "cpu",
    }
    with open(os.path.join(OUT, "metrics.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()

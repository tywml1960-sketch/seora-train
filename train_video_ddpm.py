#!/usr/bin/env python3
"""Train a small video model for SeoraAI on a CPU runner.

Video generation normally needs a GPU. This trains the smallest thing that still
earns the name: a 3D convolutional denoiser that generates an 8-frame, 32x32 clip
with real motion, learned from real photographs (each training clip is a short pan
across a butterfly photo, so the motion is genuine camera motion, not noise).

    STEPS=900 python3 train_video_ddpm.py

It is not cinematic text-to-video, and it does not pretend to be: 32x32, 8 frames.
What it proves is that the pipeline trains and samples on free compute, so the same
script runs at a larger size the moment a GPU opens.

Outputs into OUT: model/ (state dict + config), clip.gif (a real generated clip),
metrics.json.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from PIL import Image

STEPS = int(os.environ.get("STEPS", "900"))
BS = int(os.environ.get("BS", "8"))
LR = float(os.environ.get("LR", "2e-4"))
SIZE = int(os.environ.get("SIZE", "32"))
FRAMES = int(os.environ.get("FRAMES", "8"))
OUT = os.environ.get("OUT", "out_video")
DATASET = os.environ.get("DATASET", "huggan/smithsonian_butterflies_subset")
torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(max(1, os.cpu_count() or 1))


def build_clips(n=400):
    """Each clip is a slow pan across one photo: real motion, no labels needed."""
    ds = load_dataset(DATASET, split="train")
    ds = ds.select(range(min(n, len(ds))))
    clips = np.zeros((len(ds), FRAMES, 3, SIZE, SIZE), dtype=np.float32)
    for i, row in enumerate(ds):
        img = row["image"].convert("RGB")
        w, h = img.size
        side = min(w, h)
        for f in range(FRAMES):
            # pan left to right by at most a fifth of the frame
            x0 = int((w - side) * (f / max(1, FRAMES - 1)) * 0.2)
            y0 = int((h - side) * 0.1)
            crop = img.crop((x0, y0, x0 + side, y0 + side)).resize((SIZE, SIZE), Image.BICUBIC)
            clips[i, f] = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
        if i % 100 == 0:
            print("clip", i, flush=True)
    print("clips ready", clips.shape, flush=True)
    # (n, T, C, H, W) -> (n, C, T, H, W) for Conv3d
    return torch.from_numpy(clips).permute(0, 2, 1, 3, 4).contiguous()


class TinyVideoUNet(nn.Module):
    """3D convs over space and time, with a sinusoidal timestep embedding."""

    def __init__(self, ch=48, tdim=128):
        super().__init__()
        self.tdim = tdim
        self.temb = nn.Sequential(nn.Linear(tdim, ch * 4), nn.SiLU(), nn.Linear(ch * 4, ch))
        self.in_conv = nn.Conv3d(3, ch, 3, padding=1)
        self.down = nn.Sequential(
            nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv3d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv3d(ch, ch * 2, 3, stride=(1, 2, 2), padding=1),
            nn.GroupNorm(8, ch * 2), nn.SiLU(), nn.Conv3d(ch * 2, ch * 2, 3, padding=1),
            nn.GroupNorm(8, ch * 2), nn.SiLU(), nn.Conv3d(ch * 2, ch * 2, 3, padding=1),
        )
        self.up = nn.Sequential(
            nn.GroupNorm(8, ch * 2), nn.SiLU(), nn.ConvTranspose3d(ch * 2, ch, (1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv3d(ch, ch, 3, padding=1),
        )
        self.out = nn.Conv3d(ch, 3, 3, padding=1)

    def t_embed(self, t, device):
        half = self.tdim // 2
        freqs = torch.exp(-torch.arange(half, device=device) * (np.log(10000.0) / half))
        a = t.float()[:, None] * freqs[None]
        return torch.cat([a.sin(), a.cos()], dim=1)

    def forward(self, x, t):
        e = self.temb(self.t_embed(t, x.device))[:, :, None, None, None]
        h = self.in_conv(x) + e
        h = self.down(h)
        h = self.up(h)
        return self.out(h)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    clips = build_clips()
    n = len(clips)

    betas = torch.linspace(1e-4, 0.02, 1000)
    alphas = 1 - betas
    abar = torch.cumprod(alphas, 0)

    model = TinyVideoUNet()
    print("params %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    losses = []
    for step in range(STEPS):
        idx = torch.randint(0, n, (BS,))
        x0 = clips[idx]
        t = torch.randint(0, 1000, (BS,))
        eps = torch.randn_like(x0)
        a = abar[t][:, None, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        pred = model(xt, t)
        loss = torch.nn.functional.mse_loss(pred, eps)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if step % 25 == 0:
            print("step %d loss %.4f %.1f min" % (step, loss.item(), (time.time() - t0) / 60), flush=True)

    torch.save(model.state_dict(), os.path.join(OUT, "video_unet.pt"))
    with open(os.path.join(OUT, "config.json"), "w") as fh:
        json.dump({"size": SIZE, "frames": FRAMES, "channels": 48, "type": "TinyVideoUNet"}, fh)

    # DDIM sampling (100 steps) of one clip, saved as an animated GIF.
    model.eval()
    torch.manual_seed(0)
    x = torch.randn(1, 3, FRAMES, SIZE, SIZE)
    ts = torch.linspace(999, 0, 100).long()
    with torch.no_grad():
        for i, t in enumerate(ts):
            tt = t[None]
            pred = model(x, tt)
            a = abar[tt][:, None, None, None, None]
            a_prev = abar[ts[i + 1]][None][:, None, None, None, None] if i + 1 < len(ts) else torch.ones_like(a)
            x0 = (x - (1 - a).sqrt() * pred) / a.sqrt()
            x = a_prev.sqrt() * x0.clamp(-1, 1) + (1 - a_prev).sqrt() * pred
    frames = ((x[0].clamp(-1, 1) + 1) / 2 * 255).byte().permute(1, 2, 3, 0).numpy()
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(os.path.join(OUT, "clip.gif"), save_all=True, append_images=imgs[1:], duration=120, loop=0)

    meta = {
        "dataset": DATASET,
        "dataset_note": "Smithsonian butterflies subset; clips are pans across public-domain photos",
        "frames": FRAMES,
        "size": SIZE,
        "steps": STEPS,
        "batch": BS,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "loss_first_25": round(float(np.mean(losses[:25])), 4),
        "loss_last_25": round(float(np.mean(losses[-25:])), 4),
        "minutes": round((time.time() - t0) / 60, 1),
        "device": "cpu",
        "honest_note": "32x32, 8 frames. Not cinematic; proves the pipeline trains and samples on free compute.",
    }
    with open(os.path.join(OUT, "metrics.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()

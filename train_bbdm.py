"""
train_bbdm.py

Complete training script for Brownian Bridge Diffusion Model (BBDM)
with Multi-Hypothesis (multiple xT) Best-of-K optimization + LPIPS diversity.

Usage example:
    python train_bbdm.py --data_csv data/train_pairs.csv --epochs 100 --batch 8 --K 4

Notes:
- Expects a CSV with lines: path_to_src,path_to_tgt
- Images should be RGB and will be resized to img_size
- Requires: torch, torchvision, lpips, einops, tqdm
- This script is a practical, runnable baseline. For research/production,
  consider stronger U-Net, scheduler, distributed training, FID hooks.

"""

import os
import argparse
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import csv
import math
import random
from tqdm import tqdm

# LPIPS
import lpips

# ---------------------------
# Utils / Model components
# ---------------------------

def default_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


class PairedImageDataset(Dataset):
    def __init__(self, csv_file: str, img_size: int = 256):
        self.pairs = []
        with open(csv_file, 'r') as f:
            r = csv.reader(f)
            for row in r:
                if len(row) >= 2:
                    self.pairs.append((row[0], row[1]))
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),  # [0,1]
            transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])  # -> [-1,1]
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        a, b = self.pairs[idx]
        A = Image.open(a).convert('RGB')
        B = Image.open(b).convert('RGB')
        return self.transform(A), self.transform(B)


# Tiny U-Net (practical baseline)
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU()
        )
        if in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.lin = nn.Sequential(nn.Linear(dim, dim*4), nn.SiLU(), nn.Linear(dim*4, dim))

    def forward(self, t):
        # t: [B] in [0,1]
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None] * freqs[None, :] * 2 * math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] != self.dim:
            # pad if needed
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.lin(emb)


class TinyUNet(nn.Module):
    def __init__(self, in_ch=6, base=64):
        super().__init__()
        self.enc1 = ResidualBlock(in_ch, base)
        self.enc2 = ResidualBlock(base, base*2)
        self.enc3 = ResidualBlock(base*2, base*4)

        self.mid = ResidualBlock(base*4, base*4)

        self.dec3 = ResidualBlock(base*8, base*2)
        self.dec2 = ResidualBlock(base*4, base)
        self.dec1 = ResidualBlock(base*2, base)

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.out = nn.Conv2d(base, 3, 1)

        self.time_mlp = TimeEmbedding(base)

    def forward(self, noisy_tgt, src, t):
        # noisy_tgt, src: [B,3,H,W] in [-1,1]; t: [B] in [0,1]
        x = torch.cat([noisy_tgt, src], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))

        te = self.time_mlp(t)
        te = te.view(te.size(0), te.size(1), 1, 1)
        e3 = e3 + te

        m = self.mid(e3)
        d3 = self.up(m)
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up(d3)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.dec2(d2)

        out = self.dec1(d2)
        out = self.out(out)
        return out


# ---------------------------
# Brownian Bridge helpers
# ---------------------------

def q_sample_bridge(x0: torch.Tensor, xT: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized Brownian bridge forward sample.
    xt = (1-t) * x0 + t * xT + sqrt(t*(1-t)) * eps
    returns xt, eps
    """
    # x0, xT: [B,C,H,W], t: [B]
    B = x0.shape[0]
    device = x0.device
    t_ = t.view(B, 1, 1, 1)
    eps = torch.randn_like(x0)
    sqrt_term = torch.sqrt(t_ * (1.0 - t_) + 1e-12)
    xt = (1.0 - t_) * x0 + t_ * xT + sqrt_term * eps
    return xt, eps


def estimate_xT_from_pred(xt: torch.Tensor, x0: torch.Tensor, pred_eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    Reconstruct estimated xT from xt and predicted eps (approx):
    from xt = (1-t)x0 + t xT + sqrt(t(1-t)) eps
    => xT = (xt - (1-t)x0 - sqrt(t(1-t)) eps) / t
    """
    B = xt.shape[0]
    t_ = t.view(B, 1, 1, 1)
    sqrt_term = torch.sqrt(t_ * (1.0 - t_) + 1e-12)
    # avoid division by zero: if t very small, clamp
    denom = t_.clamp(min=1e-4)
    xT_hat = (xt - (1.0 - t_) * x0 - sqrt_term * pred_eps) / denom
    return xT_hat


# ---------------------------
# Training loop
# ---------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_csv', type=str, required=True)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--img_size', type=int, default=256)
    p.add_argument('--K', type=int, default=4, help='number of hypotheses per input')
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--lambda_div', type=float, default=0.8)
    p.add_argument('--margin', type=float, default=0.08)
    p.add_argument('--save_dir', type=str, default='checkpoints')
    p.add_argument('--device', type=str, default=default_device())
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--resume', type=str, default=None)
    return p.parse_args()


def train(args):
    device = args.device
    os.makedirs(args.save_dir, exist_ok=True)

    ds = PairedImageDataset(args.data_csv, img_size=args.img_size)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)

    model = TinyUNet(in_ch=6, base=64).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # LPIPS metric
    lpips_fn = lpips.LPIPS(net='alex').to(device)

    start_epoch = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck['model'])
        optim.load_state_dict(ck['optim'])
        start_epoch = ck.get('epoch', 0) + 1
        print(f"Resumed from {args.resume}, start_epoch={start_epoch}")

    scaler = torch.cuda.amp.GradScaler(enabled=(device.startswith('cuda')))

    for ep in range(start_epoch, args.epochs):
        model.train()
        pbar = tqdm(dl)
        epoch_loss = 0.0
        for i, (src, tgt) in enumerate(pbar):
            src = src.to(device)  # [B,3,H,W] in [-1,1]
            tgt = tgt.to(device)
            B = src.size(0)

            # For each hypothesis k, sample a terminal xT_k
            # Implementation choice: xT = tgt + gaussian perturbation (controlled by sigma_T)
            sigma_T = 0.1  # you can tune this; small sigma keeps xT near target

            losses = []
            xT_hyps = []
            xT_est_hyps = []

            # sample t for bridge (random per batch)
            t = torch.rand(B, device=device).clamp(1e-4, 1.0 - 1e-4)

            # vectorized loop over K (could be further optimized by stacking)
            for k in range(args.K):
                noise_T = torch.randn_like(tgt) * sigma_T
                xT = (tgt + noise_T).clamp(-1, 1)  # keep in [-1,1]
                xT_hyps.append(xT)

                # q sample: xt and true eps
                xt, eps_true = q_sample_bridge(src, xT, t)

                with torch.cuda.amp.autocast(enabled=(device.startswith('cuda'))):
                    pred_eps = model(xt, src, t)  # predict eps
                    loss_mse = F.mse_loss(pred_eps, eps_true)
                losses.append(loss_mse)

                # estimate xT from predicted eps for diversity comparison
                xT_hat = estimate_xT_from_pred(xt, src, pred_eps, t)
                xT_est_hyps.append(xT_hat)

            # Stack losses -> [K]
            losses_stack = torch.stack(losses)
            # best-of-K: take min across hypotheses (we want at least one hypothesis to explain target well)
            min_loss, min_idx = torch.min(losses_stack, dim=0)
            # min_loss is a scalar because we computed loss per hypothesis aggregated over batch

            # diversity term: encourage different xT_est_hyps via LPIPS pairwise distances
            div_loss = torch.tensor(0.0, device=device)
            for a in range(args.K):
                for b in range(a+1, args.K):
                    # LPIPS expects inputs in [-1,1]
                    xa = xT_est_hyps[a].clamp(-1,1)
                    xb = xT_est_hyps[b].clamp(-1,1)
                    # compute per-batch average LPIPS
                    d = lpips_fn(xa, xb).mean()
                    # we want d to be large; penalize if below margin
                    div_loss = div_loss + F.relu(args.margin - d)

            total_loss = min_loss + args.lambda_div * div_loss

            optim.zero_grad()
            scaler.scale(total_loss).backward()
            scaler.step(optim)
            scaler.update()

            epoch_loss += total_loss.item()
            pbar.set_description(f"ep{ep} loss:{total_loss.item():.4f} recon:{min_loss.item():.4f} div:{div_loss.item():.4f}")

        avg_loss = epoch_loss / len(dl)
        print(f"Epoch {ep} avg_loss: {avg_loss:.4f}")

        # save checkpoint
        ckpt = {
            'epoch': ep,
            'model': model.state_dict(),
            'optim': optim.state_dict(),
        }
        torch.save(ckpt, os.path.join(args.save_dir, f'ckpt_ep{ep}.pt'))

    print('Training finished')


if __name__ == '__main__':
    args = parse_args()
    train(args)

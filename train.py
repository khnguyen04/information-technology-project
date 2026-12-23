import os
from PIL import Image
import math
import torch.optim as optim
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from torchvision.utils import save_image


# ---------------------------------------------------
# Utility
# ---------------------------------------------------
def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------
# Dataset 
# ---------------------------------------------------
class XrayBBDMDataset(Dataset):
    def __init__(self, root="data", img_size=256):
        self.root = root
        self.files = [
            os.path.join(root, f)
            for f in os.listdir(root)
            if f.lower().endswith(".png")
        ]

        if len(self.files) == 0:
            raise ValueError("No PNG images found in the data/ folder")

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # 1-channel grayscale normalized
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("L")  # X-ray -> grayscale
        return self.transform(img)

# ---------------------------------------------------
# Residual Block
# ---------------------------------------------------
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
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)

# ---------------------------------------------------
# Time embedding for diffusion
# ---------------------------------------------------
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.lin = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None] * freqs[None, :] * 2 * math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] != self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.lin(emb)

# ---------------------------------------------------
# TinyUNet for Type 3 Self-Consistency BBDM
# ---------------------------------------------------
class TinyUNetType3(nn.Module):
    def __init__(self, in_ch=1, base=64):
        super().__init__()
        # Encoder
        self.enc1 = ResidualBlock(in_ch, base)        # [B,64,256,256]
        self.enc2 = ResidualBlock(base, base * 2)     # [B,128,128,128]  
        self.enc3 = ResidualBlock(base * 2, base * 4) # [B,256,64,64]

        # Middle
        self.mid = ResidualBlock(base * 4, base * 4)  # [B,256,64,64]

        # Decoder - FIXED CHANNEL DIMENSIONS
        self.dec3 = ResidualBlock(base * 4 + base * 2, base * 2)  # 256+128=384 → 128
        self.dec2 = ResidualBlock(base * 2 + base, base)          # 128+64=192 → 64
        self.dec1 = ResidualBlock(base, base)                     # 64 → 64 (KHÔNG concat thêm)

        # Upsample + Output
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.out = nn.Conv2d(base, 1, 1)

        # Time embedding
        self.time_mlp = TimeEmbedding(base * 4)

    def forward(self, x0, t):
        # Encoder
        e1 = self.enc1(x0)                            # [B,64,256,256]
        e2 = self.enc2(F.avg_pool2d(e1, 2))           # [B,128,128,128]
        e3 = self.enc3(F.avg_pool2d(e2, 2))           # [B,256,64,64]

        # Time embedding
        te = self.time_mlp(t).view(t.size(0), -1, 1, 1)
        e3 = e3 + te

        # Middle
        m = self.mid(e3)                              # [B,256,64,64]

        # Decoder - FIXED
        d3 = self.up(m)                               # [B,256,128,128] 
        d3 = torch.cat([d3, e2], dim=1)               # [B,384,128,128]
        d3 = self.dec3(d3)                            # [B,128,128,128]

        d2 = self.up(d3)                              # [B,128,256,256]
        d2 = torch.cat([d2, e1], dim=1)               # [B,192,256,256]  
        d2 = self.dec2(d2)                            # [B,64,256,256]

        # KHÔNG concat thêm e1 ở đây nữa
        d1 = self.dec1(d2)                            # [B,64,256,256]

        return self.out(d1)                           # [B,1,256,256]

# ---------------------------------------------------
# Brownian Bridge: x0 -> xt
# ---------------------------------------------------
def brownian_bridge_sample(x0, t):
    """
    Generate Brownian Bridge noisy image xt from x0.
    
    Args:
        x0: (B,1,H,W) input grayscale image
        t: (B,1) time in [0,1]
        
    Returns:
        xt: noisy image
        noise: the random noise added
    """
    t_ = t.view(-1, 1, 1, 1)
    noise = torch.randn_like(x0)
    sigma = torch.sqrt(t_ * (1 - t_) + 1e-12)  # noise peaks at t=0.5
    xt = x0 + sigma * noise
    return xt, noise


# ---------------------------------------------------
# Estimate x0 from xt and predicted noise
# ---------------------------------------------------
def predict_x0_from_xt(xt, pred_noise, t):
    """
    Reconstruct x0 from xt and predicted noise.
    
    Args:
        xt: noisy image
        pred_noise: model's predicted noise
        t: time in [0,1]
        
    Returns:
        x0_pred: predicted clean image
    """
    t_ = t.view(-1, 1, 1, 1)
    sigma = torch.sqrt(t_ * (1 - t_) + 1e-12)
    x0_pred = xt - sigma * pred_noise
    return x0_pred

# ---------------------------------------------------
# Training function
# ---------------------------------------------------
def train_bbdm(
    dataset,
    model,
    epochs=50,
    batch_size=8,
    lr=1e-4,
    save_dir="checkpoints",
    device=None
):
    """
    Train Brownian Bridge Diffusion Model (Type 3) on grayscale X-ray dataset.
    
    Args:
        dataset: torch.utils.data.Dataset
        model: TinyUNetType3 instance
        epochs: number of training epochs
        batch_size: batch size
        lr: learning rate
        save_dir: directory to save checkpoints
        device: "cuda" or "cpu" (default auto)
    """
    os.makedirs(save_dir, exist_ok=True)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for x0 in tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}"):
            x0 = x0.to(device)  # (B,1,H,W)
            B = x0.size(0)
            # Sample random times
            t = torch.rand(B, 1, device=device)  # t in [0,1]

            # Brownian Bridge noisy image
            xt, noise = brownian_bridge_sample(x0, t)

            # Model prediction
            pred_noise = model(xt, t)

            # Loss: MSE between predicted noise and true noise
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * B

        print(f"[Epoch {epoch}/{epochs}] Average Loss: {running_loss / len(dataset):.6f}")
        # Save checkpoint every epoch
        save_path = os.path.join(save_dir, f"bbdm_epoch{epoch}.pt")
        torch.save(model.state_dict(), save_path)
        print(f"Epoch {epoch} completed. Checkpoint saved to {save_path}")

# ---------------------------------------------------
# Test function
# ---------------------------------------------------
def noise_difference(noise, pred_noise):
    """
    Compute how different model predicted noise is from real noise.
    """
    mse = F.mse_loss(pred_noise, noise).item()
    mae = F.l1_loss(pred_noise, noise).item()
    cos = F.cosine_similarity(pred_noise.flatten(), noise.flatten(), dim=0).item()

    return {
        "MSE": mse,
        "MAE": mae,
        "CosineSimilarity": cos
    }

def bbdm_reverse_sample(model, xt, steps=50):
    """
    Reverse sampling from xt -> x0 without knowing t during inference.
    Returns:
        x0_pred_final: x0 estimated at t=0
        pred_noise_final: noise predicted by the model at the last step
    """

    device = xt.device
    B = xt.size(0)

    # fixed time schedule
    t_schedule = torch.linspace(1, 0, steps+1, device=device)

    x = xt.clone()

    pred_noise_final = None
    x0_pred_final = None

    with torch.no_grad():
        for i in range(steps):

            t_now = t_schedule[i].view(1,1).repeat(B,1)
            t_next = t_schedule[i+1].view(1,1).repeat(B,1)

            # model predicts noise at current xt, t
            pred_noise = model(x, t_now)

            # store final noise at t very close to 0
            pred_noise_final = pred_noise

            sigma_now = torch.sqrt(t_now * (1 - t_now) + 1e-12)
            sigma_next = torch.sqrt(t_next * (1 - t_next) + 1e-12)

            # reverse step: recover x0 estimate at t_now
            x0_pred = x - sigma_now.view(B,1,1,1) * pred_noise

            # save last x0 predicted
            x0_pred_final = x0_pred

            # compute xt at next step t_next
            x = x0_pred + sigma_next.view(B,1,1,1) * torch.randn_like(x)

    return x0_pred_final.clamp(-1,1), pred_noise_final


def test_bbdm_no_t(
    model, checkpoint_path, x0, save_dir="test_results", device=None
):
    model = model.to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    os.makedirs(save_dir, exist_ok=True)

    x0 = x0.unsqueeze(0)  # add batch dim -> (1,1,H,W)

    t = torch.rand(1,1, device="cpu")

    # Brownian Bridge noisy image
    xt, noise = brownian_bridge_sample(x0, t)
    xt = xt.to(device)
    noise = noise.to(device)

    # SAVE INPUT xt
    save_image((x0 + 1) / 2, os.path.join(save_dir, "x0.png"))
    save_image((xt + 1)/2, os.path.join(save_dir, "xt.png"))

    # run multi-step sampler
    x_pred, noise_pred = bbdm_reverse_sample(model, xt, steps=50)

    save_image((x_pred + 1)/2, os.path.join(save_dir, "xt_reconstructed.png"))

    diff_stats = noise_difference(noise, noise_pred)
    print(diff_stats)
    
    return x_pred, diff_stats


if __name__ == "__main__":
    def train():
        # ---------------------------
        # Config
        # ---------------------------
        EPOCHS = 10
        BATCH_SIZE = 1
        LEARNING_RATE = 1e-4
        SAVE_DIR = "checkpoints_update"
        IMG_SIZE = 256
        BASE_CH = 64
        DATA_DIR = "images_1"

        # ---------------------------
        # Dataset
        # ---------------------------
        dataset = XrayBBDMDataset(root=DATA_DIR, img_size=IMG_SIZE)
        print(f"Found {len(dataset)} images in {DATA_DIR}")

        # ---------------------------
        # Model
        # ---------------------------
        model = TinyUNetType3(in_ch=1, base=BASE_CH)

        # ---------------------------
        # Train
        # ---------------------------
        train_bbdm(
            dataset=dataset,
            model=model,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            lr=LEARNING_RATE,
            save_dir=SAVE_DIR,
            device=default_device()
        )

    def test():
        # Load 1 X-ray test image
        img = Image.open("images_3/00003926_000.png").convert("L")
        transform = transforms.Compose([
            transforms.Resize((256,256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5],[0.5])
        ])
        x0 = transform(img) # (1,H,W)

        # Tạo model
        model = TinyUNetType3(in_ch=1, base=64)

        # Test
        _, _ = test_bbdm_no_t(
            model=model,
            checkpoint_path="checkpoints_update/bbdm_epoch10.pt",
            x0=x0,
            save_dir="test_results_update",
            device=default_device()
        )

    import argparse
    parser = argparse.ArgumentParser(description="Mode")
    parser.add_argument('mode', type=str, help="Mode selected")
    args = parser.parse_args()
    if args.mode == "train":
        train()
    elif args.mode == "test":
        test()
        
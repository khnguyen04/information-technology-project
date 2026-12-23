import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
import math
import os
from tqdm import tqdm
from PIL import Image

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
    
# -------------------------
# 1. Simple VAE for Latent
# -------------------------
class VAE(nn.Module):
    def __init__(self, in_ch=1, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU()
        )
        self.fc_mu = nn.Linear(128*32*32, latent_dim)
        self.fc_logvar = nn.Linear(128*32*32, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, 128*32*32)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, in_ch, 4, 2, 1), nn.Tanh()
        )

    def encode(self, x):
        h = self.enc(x)
        h = h.flatten(1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def decode(self, z):
        h = self.fc_dec(z).view(-1,128,32,32)
        return self.dec(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_rec = self.decode(z)
        return x_rec, mu, logvar, z

# -------------------------
# 2. Tiny UNet for Latent
# -------------------------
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

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin = nn.Sequential(
            nn.Linear(dim, dim*4), nn.SiLU(),
            nn.Linear(dim*4, dim)
        )

    def forward(self, t):
        half = self.lin[0].in_features // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:,None]*freqs[None,:]*2*math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.lin(emb)

class TinyUNet(nn.Module):
    def __init__(self, in_ch=64, base=64):
        super().__init__()
        self.enc1 = ResidualBlock(in_ch, base)
        self.enc2 = ResidualBlock(base, base*2)
        self.mid = ResidualBlock(base*2, base*2)
        self.dec2 = ResidualBlock(base*2+base*2, base)
        self.dec1 = ResidualBlock(base+base, base)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.out = nn.Conv2d(base, in_ch, 1)
        self.time_mlp = TimeEmbedding(base*2)

    def forward(self, x, t):
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1,2))
        te = self.time_mlp(t).view(t.size(0),-1,1,1)
        m = self.mid(e2+te)
        d2 = self.dec2(torch.cat([self.up(m), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return self.out(d1)

# -------------------------
# 3. Forward/Reverse Noise
# -------------------------
def q_sample(z0, t, device="cuda"):
    """
    Add noise according to linear schedule
    """
    beta = 0.02*t  # simple linear schedule
    noise = torch.randn_like(z0)
    zt = torch.sqrt(1-beta)*z0 + torch.sqrt(beta)*noise
    return zt, noise

def p_sample(model, zt, t, steps=50):
    """
    Reverse diffusion in latent space
    """
    x = zt
    for i in reversed(range(steps)):
        ti = torch.full((zt.size(0),1), i/steps, device=zt.device)
        eps_pred = model(x, ti)
        # simplified DDPM step
        x = (x - eps_pred*0.02)/torch.sqrt(1-0.02)
    return x

# -------------------------
# 4. Training Loop
# -------------------------
def train_ldm(dataset, vae, unet, epochs=10, batch_size=4, lr=1e-4):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae.to(device); unet.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(list(vae.parameters())+list(unet.parameters()), lr=lr)
    for epoch in range(epochs):
        for x in tqdm(loader):
            x = x.to(device)
            x_rec, mu, logvar, z0 = vae(x)
            t = torch.rand(x.size(0),1,device=device)
            zt, noise = q_sample(z0, t)
            eps_pred = unet(zt, t)
            loss = F.mse_loss(eps_pred, noise)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        print(f"Epoch {epoch} loss={loss.item():.4f}")

def generate_ldm_samples(vae, unet, n_samples=1, steps=50, device="cuda", save_dir="ldm_samples"):
    """
    Generate images from pure noise using Latent Diffusion Model (LDM).
    
    Args:
        vae: trained VAE (encoder-decoder)
        unet: trained UNet in latent space
        n_samples: number of images to generate
        steps: number of reverse diffusion steps
        device: "cuda" or "cpu"
        save_dir: folder to save generated images
    """
    os.makedirs(save_dir, exist_ok=True)
    vae.to(device).eval()
    unet.to(device).eval()
    
    # Start from pure latent noise
    z = torch.randn(n_samples, vae.latent_dim, device=device)
    
    # reshape latent to 2D feature map for UNet (e.g., [B,C,H_latent,W_latent])
    # assuming VAE encoder downscales 256x256 -> 32x32
    z = z.view(n_samples, vae.latent_dim, 1, 1).expand(-1,-1,32,32)
    
    # Reverse diffusion
    with torch.no_grad():
        for i in reversed(range(steps)):
            t = torch.full((n_samples,1), i/steps, device=device)
            eps_pred = unet(z, t)
            # simple DDPM update
            beta = 0.02*t
            z = (z - eps_pred*torch.sqrt(beta)) / torch.sqrt(1-beta)
    
    # Decode latent to image
    imgs = vae.decode(z.view(n_samples, vae.latent_dim))
    imgs = (imgs.clamp(-1,1)+1)/2  # [-1,1] -> [0,1]
    
    # Save images
    for i in range(n_samples):
        utils.save_image(imgs[i], os.path.join(save_dir, f"sample_{i}.png"))
    print(f"Saved {n_samples} generated images to {save_dir}")
    return imgs

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def train(DATA_DIR = "images_1"):
        vae = VAE(in_ch=1, latent_dim=64)
        unet = TinyUNet(in_ch=64, base=64)
        # ---------------------------
        # Dataset
        # ---------------------------
        dataset = XrayBBDMDataset(root=DATA_DIR, img_size=IMG_SIZE)
        print(f"Found {len(dataset)} images in {DATA_DIR}")

        train_ldm(dataset, vae, unet, epochs=5)

    def test():
        # Load trained VAE + UNet
        vae = VAE(in_ch=1, latent_dim=64)
        unet = TinyUNet(in_ch=64, base=64)
        
        vae.load_state_dict(torch.load("vae_checkpoint.pt", map_location=device))
        unet.load_state_dict(torch.load("unet_checkpoint.pt", map_location=device))
        
        # Sinh 5 ảnh X-ray giả
        generate_ldm_samples(vae, unet, n_samples=5, steps=50, device=device, save_dir="ldm_generated")

    import argparse
    parser = argparse.ArgumentParser(description="Mode")
    parser.add_argument('mode', type=str, help="Mode selected")
    args = parser.parse_args()
    if args.mode == "train":
        train()
    elif args.mode == "test":
        test()
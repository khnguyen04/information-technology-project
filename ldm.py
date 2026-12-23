import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from tqdm import tqdm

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

# --- Encoder (VAE) ---
class Encoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 4, 2, 1)  # 256x256 -> 128x128
        self.conv2 = nn.Conv2d(64, 128, 4, 2, 1) # 128x128 -> 64x64
        self.conv3 = nn.Conv2d(128, 256, 4, 2, 1) # 64x64 -> 32x32
        self.conv4 = nn.Conv2d(256, 512, 4, 2, 1) # 32x32 -> 16x16
        self.fc_mu = nn.Linear(512*16*16, latent_dim)
        self.fc_logvar = nn.Linear(512*16*16, latent_dim)
    
    def forward(self, x):
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        h = F.relu(self.conv3(h))
        h = F.relu(self.conv4(h))
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

# --- Reparameterization trick ---
def reparameterize(mu, logvar):
    std = torch.exp(0.5*logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

# --- Decoder (VAE) ---
class Decoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512*16*16)
        self.deconv1 = nn.ConvTranspose2d(512, 256, 4, 2, 1) # 16x16 -> 32x32
        self.deconv2 = nn.ConvTranspose2d(256, 128, 4, 2, 1) # 32x32 -> 64x64
        self.deconv3 = nn.ConvTranspose2d(128, 64, 4, 2, 1)  # 64x64 -> 128x128
        self.deconv4 = nn.ConvTranspose2d(64, 1, 4, 2, 1)    # 128x128 -> 256x256
    
    def forward(self, z):
        h = F.relu(self.fc(z))
        h = h.view(h.size(0), 512, 16, 16)
        h = F.relu(self.deconv1(h))
        h = F.relu(self.deconv2(h))
        h = F.relu(self.deconv3(h))
        x_recon = torch.tanh(self.deconv4(h))  # output normalized [-1,1]
        return x_recon

# --- Simple Diffusion model on latent space (denoising autoencoder) ---
class LatentDiffusion(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim)
        )
    
    def forward(self, z_noisy):
        return self.net(z_noisy)

# --- Discriminator for GAN ---
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 4, 2, 1)
        self.conv2 = nn.Conv2d(64, 128, 4, 2, 1)
        self.conv3 = nn.Conv2d(128, 256, 4, 2, 1)
        self.conv4 = nn.Conv2d(256, 512, 4, 2, 1)
        self.fc = nn.Linear(512*16*16, 1)
    
    def forward(self, x):
        h = F.leaky_relu(self.conv1(x), 0.2)
        h = F.leaky_relu(self.conv2(h), 0.2)
        h = F.leaky_relu(self.conv3(h), 0.2)
        h = F.leaky_relu(self.conv4(h), 0.2)
        h = h.view(h.size(0), -1)
        return torch.sigmoid(self.fc(h))

# --- Losses ---
def vae_loss(x, x_recon, mu, logvar):
    recon_loss = F.mse_loss(x_recon, x, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kld

def gan_loss_D(real_out, fake_out):
    real_loss = F.binary_cross_entropy(real_out, torch.ones_like(real_out))
    fake_loss = F.binary_cross_entropy(fake_out, torch.zeros_like(fake_out))
    return real_loss + fake_loss

def gan_loss_G(fake_out):
    return F.binary_cross_entropy(fake_out, torch.ones_like(fake_out))

# --- Training step ---
def train_step(encoder, decoder, diffusion, discriminator, optimizer_vae, optimizer_gan, x, device):
    encoder.train()
    decoder.train()
    diffusion.train()
    discriminator.train()

    x = x.to(device)

    # VAE forward
    mu, logvar = encoder(x)
    z = reparameterize(mu, logvar)
    x_recon = decoder(z)

    # VAE loss
    loss_vae = vae_loss(x, x_recon, mu, logvar)

    # Diffusion on latent space: add noise and predict noise (simplified)
    noise = torch.randn_like(z) * 0.1
    z_noisy = z + noise
    noise_pred = diffusion(z_noisy)
    loss_diffusion = F.mse_loss(noise_pred, noise)

    # GAN discriminator loss
    fake_imgs = decoder(z).detach()  # detach để tránh tính gradient từ generator cho discriminator
    real_out = discriminator(x)
    fake_out = discriminator(fake_imgs)
    loss_D = gan_loss_D(real_out, fake_out)

    # Update discriminator
    optimizer_gan.zero_grad()
    loss_D.backward()
    optimizer_gan.step()

    # GAN generator loss (update generator = encoder + decoder)
    fake_imgs_for_G = decoder(z)  # tính lại để có đồ thị gradient mới
    fake_out_for_G = discriminator(fake_imgs_for_G)
    loss_G = gan_loss_G(fake_out_for_G)

    # Tổng loss VAE + diffusion + GAN generator
    optimizer_vae.zero_grad()
    total_vae_gan_loss = loss_vae + loss_diffusion + loss_G
    total_vae_gan_loss.backward()
    optimizer_vae.step()

    return loss_vae.item(), loss_diffusion.item(), loss_D.item(), loss_G.item()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    latent_dim = 128
    encoder = Encoder(latent_dim).to(device)
    decoder = Decoder(latent_dim).to(device)
    diffusion = LatentDiffusion(latent_dim).to(device)
    discriminator = Discriminator().to(device)

    optimizer_vae = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()) + list(diffusion.parameters()), lr=1e-4)
    optimizer_gan = torch.optim.Adam(discriminator.parameters(), lr=1e-4)

    # Load dataset XrayBBDMDataset
    dataset = XrayBBDMDataset(root="images_1", img_size=256)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2)

    epochs = 2
    for epoch in range(1, epochs+1):
        for imgs in tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}"):
            loss_vae, loss_diffusion, loss_D, loss_G = train_step(
                encoder, decoder, diffusion, discriminator,
                optimizer_vae, optimizer_gan, imgs, device
            )

        # Lưu ảnh sinh ra từ latent mẫu
        with torch.no_grad():
            z = torch.randn(16, latent_dim).to(device)
            samples = decoder(z)
            # samples nằm trong [-1, 1], chuyển về [0, 1]
            samples = (samples + 1) / 2
            save_image(samples, f"samples_epoch_{epoch}.png", nrow=4)

        print(f"Epoch {epoch} | VAE Loss: {loss_vae:.4f} Diffusion Loss: {loss_diffusion:.4f} D Loss: {loss_D:.4f} G Loss: {loss_G:.4f}")

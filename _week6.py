import os
import itertools
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image

# =======================
#  CONFIG
# =======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data_root = "data/unpaired"
epochs = 100
batch_size = 1
lr = 0.0002
img_size = 256
save_interval = 2
lambda_cycle = 10.0
lambda_identity = 5.0

# =======================
#  Dataset
# =======================
class ImageDataset(Dataset):
    def __init__(self, root, transform=None, mode="train"):
        self.transform = transform
        self.files_A = sorted(os.listdir(os.path.join(root, f"{mode}A")))
        self.files_B = sorted(os.listdir(os.path.join(root, f"{mode}B")))
        self.path_A = os.path.join(root, f"{mode}A")
        self.path_B = os.path.join(root, f"{mode}B")

    def __getitem__(self, index):
        file_A = self.files_A[index % len(self.files_A)]
        file_B = self.files_B[index % len(self.files_B)]

        img_A = Image.open(os.path.join(self.path_A, file_A)).convert("RGB")
        img_B = Image.open(os.path.join(self.path_B, file_B)).convert("RGB")

        if self.transform:
            img_A = self.transform(img_A)
            img_B = self.transform(img_B)

        return {"A": img_A, "B": img_B}

    def __len__(self):
        return max(len(self.files_A), len(self.files_B))

transform = transforms.Compose([
    transforms.Resize(int(img_size * 1.12), Image.BICUBIC),
    transforms.RandomCrop(img_size),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_loader = DataLoader(
    ImageDataset(data_root, transform=transform, mode="train"),
    batch_size=batch_size, shuffle=True, num_workers=4
)

# =======================
#  Model components
# =======================
def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)

# --- Residual Block ---
class ResidualBlock(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
        )

    def forward(self, x):
        return x + self.block(x)

# --- Generator (ResNet9) ---
class GeneratorResNet(nn.Module):
    def __init__(self, input_nc, output_nc, n_residual_blocks=9):
        super().__init__()

        # Initial convolution block
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        ]

        # Downsampling
        in_features = 64
        out_features = in_features * 2
        for _ in range(2):
            model += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features *= 2

        # Residual blocks
        for _ in range(n_residual_blocks):
            model += [ResidualBlock(in_features)]

        # Upsampling
        out_features = in_features // 2
        for _ in range(2):
            model += [
                nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features //= 2

        # Output layer
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_nc, 7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)

# --- Discriminator (PatchGAN) ---
class Discriminator(nn.Module):
    def __init__(self, input_nc):
        super().__init__()
        model = [
            nn.Conv2d(input_nc, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, 4, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(512, 1, 4, padding=1),
        ]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)

# =======================
#  Initialize networks
# =======================
G_A2B = GeneratorResNet(3, 3).to(device)
G_B2A = GeneratorResNet(3, 3).to(device)
D_A = Discriminator(3).to(device)
D_B = Discriminator(3).to(device)

G_A2B.apply(weights_init_normal)
G_B2A.apply(weights_init_normal)
D_A.apply(weights_init_normal)
D_B.apply(weights_init_normal)

# =======================
#  Loss functions
# =======================
criterion_GAN = nn.MSELoss()
criterion_cycle = nn.L1Loss()
criterion_identity = nn.L1Loss()

# =======================
#  Optimizers
# =======================
optimizer_G = optim.Adam(
    itertools.chain(G_A2B.parameters(), G_B2A.parameters()),
    lr=lr, betas=(0.5, 0.999)
)
optimizer_D_A = optim.Adam(D_A.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_D_B = optim.Adam(D_B.parameters(), lr=lr, betas=(0.5, 0.999))

# =======================
#  Training loop
# =======================
def train():
    for epoch in range(1, epochs + 1):
        for i, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")):
            real_A = batch["A"].to(device)
            real_B = batch["B"].to(device)

            valid = torch.ones((real_A.size(0), 1, 30, 30), device=device)
            fake = torch.zeros((real_A.size(0), 1, 30, 30), device=device)

            # ------------------
            #  Train Generators
            # ------------------
            optimizer_G.zero_grad()

            # Identity loss
            loss_id_A = criterion_identity(G_B2A(real_A), real_A)
            loss_id_B = criterion_identity(G_A2B(real_B), real_B)
            loss_identity = (loss_id_A + loss_id_B) * lambda_identity

            # GAN loss
            fake_B = G_A2B(real_A)
            loss_GAN_A2B = criterion_GAN(D_B(fake_B), valid)
            fake_A = G_B2A(real_B)
            loss_GAN_B2A = criterion_GAN(D_A(fake_A), valid)

            # Cycle loss
            recov_A = G_B2A(fake_B)
            recov_B = G_A2B(fake_A)
            loss_cycle = (criterion_cycle(recov_A, real_A) + criterion_cycle(recov_B, real_B)) * lambda_cycle

            # Total loss
            loss_G = loss_GAN_A2B + loss_GAN_B2A + loss_cycle + loss_identity
            loss_G.backward()
            optimizer_G.step()

            # -----------------------
            #  Train Discriminator A
            # -----------------------
            optimizer_D_A.zero_grad()
            loss_real = criterion_GAN(D_A(real_A), valid)
            loss_fake = criterion_GAN(D_A(fake_A.detach()), fake)
            loss_D_A = 0.5 * (loss_real + loss_fake)
            loss_D_A.backward()
            optimizer_D_A.step()

            # -----------------------
            #  Train Discriminator B
            # -----------------------
            optimizer_D_B.zero_grad()
            loss_real = criterion_GAN(D_B(real_B), valid)
            loss_fake = criterion_GAN(D_B(fake_B.detach()), fake)
            loss_D_B = 0.5 * (loss_real + loss_fake)
            loss_D_B.backward()
            optimizer_D_B.step()

        print(f"[Epoch {epoch}/{epochs}] [G loss: {loss_G.item():.4f}] [D_A: {loss_D_A.item():.4f}] [D_B: {loss_D_B.item():.4f}]")

        if epoch % save_interval == 0:
            os.makedirs("output", exist_ok=True)
            save_image(real_A[:4] * 0.5 + 0.5, f"output/epoch{epoch}_realA.png")
            save_image(fake_B[:4] * 0.5 + 0.5, f"output/epoch{epoch}_fakeB.png")

            save_image(real_B[:4] * 0.5 + 0.5, f"output/epoch{epoch}_realB.png")
            save_image(fake_A[:4] * 0.5 + 0.5, f"output/epoch{epoch}_fakeA.png")

            torch.save(G_A2B.state_dict(), f"output/G_A2B_{epoch}.pth")
            torch.save(G_B2A.state_dict(), f"output/G_B2A_{epoch}.pth")
            torch.save(D_A.state_dict(), f"output/D_A_{epoch}.pth")
            torch.save(D_B.state_dict(), f"output/D_B_{epoch}.pth")

    print("Training complete!")
###
if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.freeze_support()
    train()
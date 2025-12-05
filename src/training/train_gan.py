import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# allow "from models..." imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.gan_generator import Generator, Discriminator, NZ


DATA_DIR = Path("dataset/final/train")
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
EPOCHS = 20
LR = 2e-4
IMG_SIZE = 64  # DCGAN works with 64x64


def main():
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5))
    ])

    dataset = datasets.ImageFolder(str(DATA_DIR), transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    netG = Generator().to(DEVICE)
    netD = Discriminator().to(DEVICE)

    criterion = nn.BCELoss()
    optimizerD = torch.optim.Adam(netD.parameters(), lr=LR, betas=(0.5, 0.999))
    optimizerG = torch.optim.Adam(netG.parameters(), lr=LR, betas=(0.5, 0.999))

    for epoch in range(EPOCHS):
        netG.train()
        netD.train()

        for real, _ in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            real = real.to(DEVICE)
            b_size = real.size(0)

            label_real = torch.full((b_size,), 1., dtype=torch.float, device=DEVICE)
            label_fake = torch.full((b_size,), 0., dtype=torch.float, device=DEVICE)

            # --------- Train D ----------
            netD.zero_grad()
            output_real = netD(real)
            lossD_real = criterion(output_real, label_real)

            noise = torch.randn(b_size, NZ, 1, 1, device=DEVICE)
            fake = netG(noise)
            output_fake = netD(fake.detach())
            lossD_fake = criterion(output_fake, label_fake)

            lossD = lossD_real + lossD_fake
            lossD.backward()
            optimizerD.step()

            # --------- Train G ----------
            netG.zero_grad()
            output_fake = netD(fake)
            lossG = criterion(output_fake, label_real)
            lossG.backward()
            optimizerG.step()

        print(f"Epoch {epoch+1}/{EPOCHS}: lossD={lossD.item():.4f}, lossG={lossG.item():.4f}")

    torch.save(netG.state_dict(), CHECKPOINT_DIR / "gan_generator.pth")
    print("GAN trained. Generator saved to checkpoints/gan_generator.pth")


if __name__ == "__main__":
    main()

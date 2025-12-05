import os
import sys
from pathlib import Path

import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.gan_generator import Generator, NZ


TRAIN_DIR = Path("dataset/final/train")
OUT_DIR = Path("dataset/augmented/train")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 64
IMAGES_PER_CLASS = 200  # how many GAN images per class


def main():
    gen = Generator().to(DEVICE)
    gen_ckpt = Path("checkpoints/gan_generator.pth")
    if not gen_ckpt.exists():
        raise FileNotFoundError("Run train_gan.py first.")
    gen.load_state_dict(torch.load(gen_ckpt, map_location=DEVICE))
    gen.eval()

    to_pil = transforms.ToPILImage()

    for cls_dir in TRAIN_DIR.iterdir():
        if not cls_dir.is_dir():
            continue

        out_cls_dir = OUT_DIR / cls_dir.name
        out_cls_dir.mkdir(parents=True, exist_ok=True)

        print(f"Generating GAN images for class: {cls_dir.name}")
        for i in tqdm(range(IMAGES_PER_CLASS)):
            noise = torch.randn(1, NZ, 1, 1, device=DEVICE)
            with torch.no_grad():
                fake = gen(noise)[0].cpu()
            # de-normalize from [-1,1] to [0,1]
            fake = (fake + 1) / 2
            img = to_pil(fake)
            img.save(out_cls_dir / f"gan_{i:04d}.png")

    print("GAN augmentation complete. Images in dataset/augmented/train")


if __name__ == "__main__":
    main()

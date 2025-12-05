import os
import shutil
from pathlib import Path

REAL_TRAIN = Path("dataset/final/train")
GAN_TRAIN = Path("dataset/augmented/train")

def main():
    if not GAN_TRAIN.exists():
        print("No GAN data found. Run generate_gan_images.py first.")
        return

    for cls_dir in GAN_TRAIN.iterdir():
        if not cls_dir.is_dir():
            continue

        target_dir = REAL_TRAIN / cls_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)

        for f in cls_dir.iterdir():
            if f.is_file():
                shutil.copy(f, target_dir / f.name)

        print(f"Merged GAN images into: {target_dir}")

    print("Merge completed. Now dataset/final/train has real + GAN images.")


if __name__ == "__main__":
    main()

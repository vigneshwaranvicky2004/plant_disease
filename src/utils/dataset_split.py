import os
import shutil
import random
from pathlib import Path

FILTERED_DIR = Path("dataset/filtered")
FINAL_DIR = Path("dataset/final")

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15  # rest is test


def main():
    train_dir = FINAL_DIR / "train"
    val_dir = FINAL_DIR / "val"
    test_dir = FINAL_DIR / "test"

    for d in (train_dir, val_dir, test_dir):
        d.mkdir(parents=True, exist_ok=True)

    for cls_dir in FILTERED_DIR.iterdir():
        if not cls_dir.is_dir():
            continue

        images = [p for p in cls_dir.iterdir() if p.is_file()]
        random.shuffle(images)

        n = len(images)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)

        splits = {
            train_dir / cls_dir.name: images[:n_train],
            val_dir / cls_dir.name: images[n_train:n_train + n_val],
            test_dir / cls_dir.name: images[n_train + n_val:],
        }

        for out_cls_dir, files in splits.items():
            out_cls_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy(f, out_cls_dir / f.name)

    print("Split done. Data in dataset/final/train, val, test")


if __name__ == "__main__":
    main()

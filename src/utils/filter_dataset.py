import os
import shutil
from pathlib import Path

RAW_DIR = Path("dataset/raw")
OUT_DIR = Path("dataset/filtered")

TARGET_PREFIXES = ("Tomato_", "Potato_")  # PlantVillage naming style

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for cls_dir in RAW_DIR.iterdir():
        if not cls_dir.is_dir():
            continue
        if not cls_dir.name.startswith(TARGET_PREFIXES):
            continue

        out_cls_dir = OUT_DIR / cls_dir.name
        out_cls_dir.mkdir(parents=True, exist_ok=True)

        for img in cls_dir.iterdir():
            if img.is_file():
                shutil.copy(img, out_cls_dir / img.name)

    print("Filtered classes saved to:", OUT_DIR)


if __name__ == "__main__":
    main()

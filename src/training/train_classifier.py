import os
import sys
import time
import argparse
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch
import torch.nn as nn
from tqdm import tqdm
import torch.backends.cudnn as cudnn

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.vit_model import ViTClassifier


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset/final")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--accumulate-grad", type=int, default=1)
    p.add_argument("--scheduler", choices=["onecycle", "cosine", "none"], default="onecycle")
    p.add_argument("--max-lr", type=float, default=None)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--save-dir", default="checkpoints")
    p.add_argument("--start-fresh", action="store_true", help="Remove previous checkpoints before training")
    p.add_argument("--early-stop-patience", type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()

    # Force GPU detection and explicit feedback
    if torch.cuda.is_available():
        device = "cuda"
        print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"✅ CUDA version: {torch.version.cuda}")
    else:
        device = "cpu"
        print("⚠️  GPU not detected — using CPU (slow). Install CUDA-enabled PyTorch for GPU acceleration.")

    data_path = Path(args.data)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.start_fresh:
        # remove old checkpoints
        for f in save_dir.glob("*.pth"):
            try:
                f.unlink()
            except Exception:
                pass

    IMAGE_SIZE = 224

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop((IMAGE_SIZE, IMAGE_SIZE), scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_ds = datasets.ImageFolder(str(data_path / "train"), transform=train_transform)
    val_ds = datasets.ImageFolder(str(data_path / "val"), transform=val_transform)

    pin_memory = True if device == "cuda" else False
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=pin_memory)

    model = ViTClassifier(num_classes=len(train_ds.classes), pretrained=True).to(device)

    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if "head" not in name:
                param.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    # Scheduler setup
    scheduler = None
    if args.scheduler == "onecycle":
        total_steps = args.epochs * max(1, len(train_loader) // max(1, args.accumulate_grad))
        max_lr = args.max_lr if args.max_lr is not None else args.lr * 10
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr, total_steps=total_steps)
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # cuDNN and AMP
    if device == "cuda":
        cudnn.benchmark = True
        scaler = torch.cuda.amp.GradScaler()
        print("✅ Mixed precision (AMP) enabled for GPU")
    else:
        scaler = None
        print("ℹ️  CPU mode — no mixed precision")

    best_acc = 0.0
    no_improve = 0

    print(f"Starting training on {device} — epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}")

    for epoch in range(args.epochs):
        model.train()
        correct = 0
        total = 0

        for step, (x, y) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")):
            x, y = x.to(device), y.to(device)

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    out = model(x)
                    loss = criterion(out, y) / max(1, args.accumulate_grad)
                scaler.scale(loss).backward()
            else:
                out = model(x)
                loss = criterion(out, y) / max(1, args.accumulate_grad)
                loss.backward()

            if (step + 1) % max(1, args.accumulate_grad) == 0:
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                    scheduler.step()

            correct += (out.argmax(1) == y).sum().item()
            total += len(y)

        train_acc = correct / total if total > 0 else 0.0

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        pred = model(x).argmax(1)
                else:
                    pred = model(x).argmax(1)
                val_correct += (pred == y).sum().item()
                val_total += len(y)

        val_acc = val_correct / val_total if val_total > 0 else 0.0

        if scheduler is not None and not isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
            scheduler.step()

        print(f"Epoch {epoch+1}/{args.epochs} → Train: {train_acc:.4f} | Val: {val_acc:.4f}")

        # Save latest checkpoint
        last_ckpt = save_dir / "vit_last.pth"
        torch.save({"epoch": epoch + 1, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict()}, last_ckpt)

        # Save best
        if val_acc > best_acc:
            best_acc = val_acc
            best_ckpt = save_dir / "vit_best.pth"
            torch.save(model.state_dict(), best_ckpt)
            print("🔥 BEST MODEL SAVED!")
            no_improve = 0
        else:
            no_improve += 1

        # Early stopping
        if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
            print(f"No improvement for {no_improve} epochs — stopping early.")
            break


if __name__ == "__main__":
    main()

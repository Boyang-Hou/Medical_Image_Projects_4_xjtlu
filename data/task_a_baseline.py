"""
Task A Baseline: PCam Binary Classification with ResNet50
==========================================================

Pathology Image-Report Fusion Assisted Diagnosis System
Supervisor: Dr. Hong Seng Gan (AIAC, XJTLU)

Day 2 baseline training script. Consolidated from Kaggle notebook
`day2_baseline` after full-data validation (val AUC = 0.9943 @ epoch 3).

Dataset:
    PatchCamelyon (PCam), via Kaggle competition:
    https://www.kaggle.com/competitions/histopathologic-cancer-detection
    220,025 training images, 96x96 RGB .tif, binary labels (~40% positive)

Model:
    torchvision ResNet50 with IMAGENET1K_V2 weights, fc layer replaced with
    a 2-class linear head. Trained with Adam + CrossEntropy + AMP mixed
    precision. HFlip/VFlip/ColorJitter augmentation on train split only.

Reference benchmark:
    Veeling et al., MICCAI 2018 -- PCam P4M-DenseNet: AUC 0.963, Acc 0.898

Usage:
    # Kaggle notebook (default paths):
    python task_a_baseline.py

    # Quick smoke test on 5000-image subset:
    python task_a_baseline.py --debug

    # Local run with custom data root:
    python task_a_baseline.py --data-root /path/to/pcam --epochs 3

Outputs written to --out-dir (default /kaggle/working):
    resnet50_pcam_best.pt     best checkpoint by val AUC
    day2_training_curves.png  loss + val AUC/acc over epochs
    day2_history.csv          per-epoch metrics

Notes:
    - The `AssertionError: can only test a child process` messages printed
      by PyTorch's DataLoader on epoch boundaries are a known harmless bug
      when num_workers > 0 inside Jupyter. They do not affect training.
    - Set num_workers=0 if you want to silence them at a small speed cost.

Environment:
    Kaggle Notebook, Python 3.10, environment pinned to 2026-03-20
    GPU: Tesla P100 (16GB)
    Key packages: torch, torchvision, scikit-learn, pandas, tqdm
"""

import argparse
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm.auto import tqdm


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=str,
                   default="/kaggle/input/competitions/histopathologic-cancer-detection",
                   help="Dataset root containing train/ and train_labels.csv")
    p.add_argument("--out-dir", type=str, default="/kaggle/working",
                   help="Where checkpoints, figures, and history are written")
    p.add_argument("--debug", action="store_true",
                   help="Use only 5000 samples and 1 epoch, for pipeline smoke test")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128,
                   help="Drop to 64 on 16GB GPUs if OOM")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2,
                   help="Set to 0 to silence the Jupyter child-process warnings")
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ImageNet normalization, required for torchvision pretrained weights
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------

class PCamDataset(Dataset):
    """Reads 96x96 .tif patches indexed by a DataFrame with `id` and `label`."""

    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["id"] + ".tif")
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(row["label"], dtype=torch.long)


def build_transforms():
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),  # pathology patches have no canonical orientation
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, val_tf


def build_loaders(args):
    train_dir = os.path.join(args.data_root, "train")
    labels_csv = os.path.join(args.data_root, "train_labels.csv")

    df = pd.read_csv(labels_csv)
    print(f"Total samples: {len(df)} | Positive ratio: {df['label'].mean():.3f}")

    if args.debug:
        df = df.sample(n=5000, random_state=args.seed).reset_index(drop=True)
        print(f"[DEBUG] using 5000-sample subset")

    train_df, val_df = train_test_split(
        df, test_size=args.val_split, stratify=df["label"], random_state=args.seed
    )
    print(f"Train: {len(train_df)} | Val: {len(val_df)}")

    train_tf, val_tf = build_transforms()
    train_ds = PCamDataset(train_df, train_dir, transform=train_tf)
    val_ds = PCamDataset(val_df, train_dir, transform=val_tf)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    return train_loader, val_loader


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------

def build_model(num_classes=2):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ----------------------------------------------------------------------
# Train / Eval loops
# ----------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    total_loss, n = 0.0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]")
    for i, (xb, yb) in enumerate(pbar):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            logits = model(xb)
            loss = criterion(logits, yb)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * xb.size(0)
        n += xb.size(0)
        if i % 50 == 0:
            pbar.set_postfix(loss=f"{total_loss / n:.4f}")
    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    all_probs, all_labels = [], []
    for xb, yb in tqdm(loader, desc="val"):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            logits = model(xb)
            loss = criterion(logits, yb)
        probs = torch.softmax(logits, dim=1)[:, 1]
        total_loss += loss.item() * xb.size(0)
        n += xb.size(0)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(yb.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = (probs >= 0.5).astype(int)
    return {
        "loss": total_loss / n,
        "auc": roc_auc_score(labels, probs),
        "acc": accuracy_score(labels, preds),
        "cm": confusion_matrix(labels, preds),
    }


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------

def plot_curves(history, out_path):
    epochs_x = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs_x, history["train_loss"], "o-", label="train")
    axes[0].plot(epochs_x, history["val_loss"], "o-", label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_x, history["val_auc"], "o-", label="AUC", color="green")
    axes[1].plot(epochs_x, history["val_acc"], "o-", label="Acc", color="orange")
    axes[1].set_title("Val AUC / Acc")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.show()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = get_args()
    if args.debug:
        args.epochs = 1

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | DEBUG: {args.debug} | Epochs: {args.epochs}")

    # Data
    train_loader, val_loader = build_loaders(args)
    xb, yb = next(iter(train_loader))
    print(f"Batch shape: {xb.shape}, labels: {yb.shape}, label sample: {yb[:8].tolist()}")

    # Model, loss, optim, AMP
    model = build_model().to(device)
    print(f"Params (M): {sum(p.numel() for p in model.parameters()) / 1e6:.2f}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda")

    # Training loop
    history = {"train_loss": [], "val_loss": [], "val_auc": [], "val_acc": []}
    best_auc = 0.0
    best_path = os.path.join(args.out_dir, "resnet50_pcam_best.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, epoch
        )
        val = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0

        print(
            f"[Epoch {epoch}] "
            f"train_loss={tr_loss:.4f} | val_loss={val['loss']:.4f} | "
            f"val_auc={val['auc']:.4f} | val_acc={val['acc']:.4f} | time={dt:.0f}s"
        )
        print("Confusion matrix:\n", val["cm"])

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val["loss"])
        history["val_auc"].append(val["auc"])
        history["val_acc"].append(val["acc"])

        if val["auc"] > best_auc:
            best_auc = val["auc"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "auc": best_auc,
                    "config": {"lr": args.lr, "bs": args.batch_size},
                },
                best_path,
            )
            print(f"  ✓ saved best checkpoint (AUC={best_auc:.4f})")

    print(f"\nBest val AUC: {best_auc:.4f}")

    # Artifacts
    curves_path = os.path.join(args.out_dir, "day2_training_curves.png")
    history_path = os.path.join(args.out_dir, "day2_history.csv")
    plot_curves(history, curves_path)
    pd.DataFrame(history).to_csv(history_path, index=False)
    print(f"Saved: {os.path.basename(curves_path)}, "
          f"{os.path.basename(history_path)}, "
          f"{os.path.basename(best_path)}")


if __name__ == "__main__":
    main()

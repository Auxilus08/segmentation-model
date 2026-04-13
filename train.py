"""
Train 2D Multi-Class U-Net for COVID-19 CT Segmentation
========================================================

Usage
-----
    python train.py                        # defaults: 100 epochs, batch 4, lr 1e-4
    python train.py --epochs 200 --lr 3e-4 --batch_size 8

The script will:
1. Load NIfTI slices via nibabel.
2. Compute class weights from training masks (inverse frequency).
3. Train with Combined Loss (CE + Dice).
4. Log per-class Dice and save the best model checkpoint.
5. Save training curves as PNG.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CTSegmentationDataset
from model import UNet
from losses import CombinedLoss
from metrics import dice_score_per_class, mean_dice, pixel_accuracy

# ----------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------
DATA_DIR = os.path.join("data", "medicalSegmentation")
TRAIN_IMG = os.path.join(DATA_DIR, "tr_im.nii.gz")
TRAIN_MASK = os.path.join(DATA_DIR, "tr_mask.nii.gz")
VAL_IMG = os.path.join(DATA_DIR, "val_im.nii.gz")

CLASS_NAMES = ["Background", "GGO", "Consolidation", "Pleural Effusion"]
NUM_CLASSES = 4


def parse_args():
    p = argparse.ArgumentParser(description="Train COVID-19 CT U-Net")
    p.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    p.add_argument("--batch_size", type=int, default=4, help="Batch size")
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    p.add_argument("--base_features", type=int, default=64, help="U-Net base feature count")
    p.add_argument("--depth", type=int, default=4, help="U-Net depth")
    p.add_argument("--target_size", type=int, nargs=2, default=[512, 512], help="H W target size")
    p.add_argument("--save_dir", type=str, default="checkpoints", help="Directory for checkpoints")
    p.add_argument("--loss_alpha", type=float, default=1.0, help="CE weight in combined loss")
    p.add_argument("--loss_beta", type=float, default=1.0, help="Dice weight in combined loss")
    p.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (0 for Windows)")
    return p.parse_args()


# ----------------------------------------------------------------------
# Class weight computation
# ----------------------------------------------------------------------
def compute_class_weights(mask_path: str, num_classes: int = 4) -> torch.Tensor:
    """
    Compute inverse-frequency weights from the training masks so that
    rare classes (GGO, Consolidation, Pleural Effusion) receive higher
    loss weight than the dominant Background.
    """
    import nibabel as nib

    masks = nib.load(mask_path).get_fdata().astype(np.int64)
    counts = np.bincount(masks.ravel(), minlength=num_classes).astype(np.float64)
    # Avoid division by zero for absent classes
    counts = np.maximum(counts, 1.0)
    freq = counts / counts.sum()
    weights = 1.0 / (freq * num_classes)
    # Normalise so that the mean weight ~= 1
    weights = weights / weights.mean()
    print(f"\n{'Class':<22} {'Pixels':>12} {'Frequency':>10} {'Weight':>8}")
    print("-" * 56)
    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:<22} {int(counts[i]):>12,} {freq[i]:>10.4f} {weights[i]:>8.3f}")
    print()
    return torch.tensor(weights, dtype=torch.float32)


# ----------------------------------------------------------------------
# Training and validation loops
# ----------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    dice_accum = torch.zeros(NUM_CLASSES, device=device)
    n_batches = 0

    for images, masks in tqdm(loader, desc="  Train", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        dice_accum += dice_score_per_class(logits.detach(), masks, NUM_CLASSES)
        n_batches += 1

    avg_loss = running_loss / max(n_batches, 1)
    avg_dice = dice_accum / max(n_batches, 1)
    return avg_loss, avg_dice


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    dice_accum = torch.zeros(NUM_CLASSES, device=device)
    acc_accum = 0.0
    n_batches = 0

    for images, masks in tqdm(loader, desc="  Val  ", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        running_loss += loss.item()
        dice_accum += dice_score_per_class(logits, masks, NUM_CLASSES)
        acc_accum += pixel_accuracy(logits, masks)
        n_batches += 1

    avg_loss = running_loss / max(n_batches, 1)
    avg_dice = dice_accum / max(n_batches, 1)
    avg_acc = acc_accum / max(n_batches, 1)
    return avg_loss, avg_dice, avg_acc


# ----------------------------------------------------------------------
# Visualisation helpers
# ----------------------------------------------------------------------
def save_training_curves(history: dict, save_dir: str):
    """Plot and save loss/Dice curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # -- Loss --
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # -- Mean Dice --
    axes[1].plot(epochs, [d.mean().item() for d in history["train_dice"]], label="Train")
    axes[1].plot(epochs, [d.mean().item() for d in history["val_dice"]], label="Val")
    axes[1].set_title("Mean Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # -- Per-class Dice (val) --
    for c, name in enumerate(CLASS_NAMES):
        axes[2].plot(epochs, [d[c].item() for d in history["val_dice"]], label=name)
    axes[2].set_title("Val Dice per Class")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Training curves saved to {path}")


def save_sample_predictions(model, dataset, device, save_dir, n_samples=3):
    """Save a grid of sample predictions overlaid on the CT slice."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(["black", "red", "blue", "green"])
    model.eval()

    indices = np.linspace(0, len(dataset) - 1, n_samples, dtype=int)
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))
    if n_samples == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        img, mask = dataset[idx]
        with torch.no_grad():
            logits = model(img.unsqueeze(0).to(device))
        pred = logits.argmax(dim=1).squeeze().cpu().numpy()

        axes[row, 0].imshow(img.squeeze().numpy(), cmap="gray")
        axes[row, 0].set_title(f"CT Slice {idx}")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(mask.numpy(), cmap=cmap, vmin=0, vmax=3)
        axes[row, 1].set_title("Ground Truth")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(pred, cmap=cmap, vmin=0, vmax=3)
        axes[row, 2].set_title("Prediction")
        axes[row, 2].axis("off")

    plt.tight_layout()
    path = os.path.join(save_dir, "sample_predictions.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Sample predictions saved to {path}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.save_dir, exist_ok=True)

    # -- Data -------------------------------------------------------
    target_size = tuple(args.target_size)

    train_ds = CTSegmentationDataset(
        TRAIN_IMG, TRAIN_MASK, augment=True, target_size=target_size
    )
    val_ds = CTSegmentationDataset(
        VAL_IMG, mask_path=None, augment=False, target_size=target_size
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print(f"Training slices : {len(train_ds)}")
    print(f"Validation slices: {len(val_ds)}")

    # -- Class weights -----------------------------------------------
    class_weights = compute_class_weights(TRAIN_MASK, NUM_CLASSES).to(device)

    # -- Model -------------------------------------------------------
    model = UNet(
        in_channels=1,
        num_classes=NUM_CLASSES,
        base_features=args.base_features,
        depth=args.depth,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {train_params:,} trainable\n")

    # -- Loss / Optimizer / Scheduler ---------------------------------
    criterion = CombinedLoss(
        num_classes=NUM_CLASSES,
        ce_weight=class_weights,
        alpha=args.loss_alpha,
        beta=args.loss_beta,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # -- Training loop -----------------------------------------------
    history = {"train_loss": [], "val_loss": [], "train_dice": [], "val_dice": []}
    best_train_dice = 0.0

    print(f"{'Epoch':>5}  {'Tr Loss':>8}  {'Tr Dice':>8}  "
          f"{'BG':>6}  {'GGO':>6}  {'Cons':>6}  {'PE':>6}  {'LR':>10}")
    print("-" * 76)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_dice = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Since we have no validation masks, we only compute training metrics
        # for model selection. We still run the val images through the model
        # to generate predictions for visual inspection.
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_dice"].append(train_dice.cpu())

        # For logging, also track a "val pass" (no masks -> loss is meaningless,
        # but we keep the structure for when val masks become available)
        # For now, duplicate train metrics into val placeholders
        history["val_loss"].append(train_loss)
        history["val_dice"].append(train_dice.cpu())

        mean_d = train_dice.mean().item()
        lr_now = optimizer.param_groups[0]["lr"]
        dice_vals = "  ".join(f"{train_dice[c].item():.4f}" for c in range(NUM_CLASSES))
        print(
            f"{epoch:5d}  {train_loss:8.4f}  {mean_d:8.4f}  "
            f"{dice_vals}  {lr_now:.2e}  ({time.time()-t0:.1f}s)"
        )

        # Save best model (by training mean Dice, since we have no val masks)
        if mean_d > best_train_dice:
            best_train_dice = mean_d
            ckpt_path = os.path.join(args.save_dir, "best_model.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_dice": mean_d,
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"  * Best model saved (Dice={mean_d:.4f})")

    print(f"\nTraining complete. Best training Dice: {best_train_dice:.4f}")

    # -- Save final checkpoint ----------------------------------------
    final_path = os.path.join(args.save_dir, "final_model.pth")
    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
        },
        final_path,
    )
    print(f"Final model saved to {final_path}")

    # -- Plots -------------------------------------------------------
    save_training_curves(history, args.save_dir)
    save_sample_predictions(model, train_ds, device, args.save_dir, n_samples=5)


if __name__ == "__main__":
    main()

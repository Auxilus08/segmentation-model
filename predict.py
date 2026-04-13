"""
Inference Script
================
Load a trained U-Net checkpoint and generate predictions on new NIfTI volumes.
Saves predicted masks as a NIfTI file and optional overlay PNGs.

Usage
-----
    python predict.py --input data/medicalSegmentation/val_im.nii.gz \
                      --checkpoint checkpoints/best_model.pth \
                      --output predictions/
"""

import argparse
import os

import numpy as np
import nibabel as nib
import torch

from dataset import CTSegmentationDataset
from model import UNet

CLASS_NAMES = ["Background", "GGO", "Consolidation", "Pleural Effusion"]
NUM_CLASSES = 4


def parse_args():
    p = argparse.ArgumentParser(description="Run inference with trained U-Net")
    p.add_argument("--input", type=str, required=True, help="Path to input .nii.gz volume")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    p.add_argument("--output", type=str, default="predictions", help="Output directory")
    p.add_argument("--target_size", type=int, nargs=2, default=[512, 512], help="H W")
    p.add_argument("--save_overlay", action="store_true", help="Save overlay PNGs")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output, exist_ok=True)

    # ── Load checkpoint ──────────────────────────────────────────────
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_args = ckpt.get("args", {})
    model = UNet(
        in_channels=1,
        num_classes=NUM_CLASSES,
        base_features=saved_args.get("base_features", 64),
        depth=saved_args.get("depth", 4),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    # ── Dataset ──────────────────────────────────────────────────────
    ds = CTSegmentationDataset(
        args.input, mask_path=None, target_size=tuple(args.target_size)
    )
    print(f"Input volume has {len(ds)} slices")

    # ── Predict ──────────────────────────────────────────────────────
    all_preds = []
    with torch.no_grad():
        for i in range(len(ds)):
            img, _ = ds[i]
            logits = model(img.unsqueeze(0).to(device))
            pred = logits.argmax(dim=1).squeeze().cpu().numpy()
            all_preds.append(pred)

    pred_volume = np.stack(all_preds, axis=-1).astype(np.int16)  # (H, W, N)

    # ── Save as NIfTI ────────────────────────────────────────────────
    nii_out = nib.Nifti1Image(pred_volume, affine=np.eye(4))
    out_path = os.path.join(args.output, "predicted_masks.nii.gz")
    nib.save(nii_out, out_path)
    print(f"Predicted masks saved to {out_path}")

    # ── Class distribution ───────────────────────────────────────────
    unique, counts = np.unique(pred_volume, return_counts=True)
    print("\nPredicted class distribution:")
    for u, c in zip(unique, counts):
        name = CLASS_NAMES[u] if u < len(CLASS_NAMES) else f"Class {u}"
        print(f"  {name}: {c:,} pixels ({100*c/pred_volume.size:.1f}%)")

    # ── Optional overlay visualisation ───────────────────────────────
    if args.save_overlay:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap

        cmap = ListedColormap(["black", "red", "blue", "green"])
        for i in range(len(ds)):
            img, _ = ds[i]
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            axes[0].imshow(img.squeeze().numpy(), cmap="gray")
            axes[0].set_title(f"Slice {i}")
            axes[0].axis("off")
            axes[1].imshow(all_preds[i], cmap=cmap, vmin=0, vmax=3)
            axes[1].set_title("Prediction")
            axes[1].axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(args.output, f"slice_{i:03d}.png"), dpi=100)
            plt.close()
        print(f"Overlay images saved to {args.output}/")


if __name__ == "__main__":
    main()

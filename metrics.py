"""
Evaluation Metrics
==================
Per-class and mean Dice scores, pixel accuracy.
"""

import torch
import torch.nn.functional as F


def dice_score_per_class(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 4,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """
    Compute Dice coefficient for each class.

    Parameters
    ----------
    logits  : (B, C, H, W)
    targets : (B, H, W)

    Returns
    -------
    Tensor of shape (C,) with per-class Dice scores.
    """
    preds = logits.argmax(dim=1)  # (B, H, W)
    dice = torch.zeros(num_classes, device=logits.device)
    for c in range(num_classes):
        pred_c = (preds == c).float()
        tgt_c = (targets == c).float()
        intersection = (pred_c * tgt_c).sum()
        dice[c] = (2.0 * intersection + smooth) / (pred_c.sum() + tgt_c.sum() + smooth)
    return dice


def mean_dice(logits: torch.Tensor, targets: torch.Tensor, num_classes: int = 4) -> float:
    """Mean Dice across all classes."""
    return dice_score_per_class(logits, targets, num_classes).mean().item()


def pixel_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Overall pixel-level accuracy."""
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

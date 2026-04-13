"""
Loss Functions for Multi-Class Segmentation
=============================================
Provides:
  - Weighted Cross-Entropy Loss  (handles class imbalance via per-class weights)
  - Multi-Class Dice Loss         (directly optimises overlap per class)
  - Combined Loss                 (CE + Dice for robust training)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedCELoss(nn.Module):
    """
    Standard Cross-Entropy with optional per-class weights to
    counteract the heavy class imbalance (background >> pathologies).
    """

    def __init__(self, weight: torch.Tensor | None = None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (B, C, H, W) raw network output
        targets : (B, H, W)    integer class labels
        """
        return self.ce(logits, targets)


class MultiClassDiceLoss(nn.Module):
    """
    Soft Dice Loss averaged over all classes.

    Dice = 2 * |A ∩ B| / (|A| + |B|)

    Particularly useful when foreground classes are small.
    """

    def __init__(self, num_classes: int = 4, smooth: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)  # (B, C, H, W)
        # One-hot encode targets → (B, C, H, W)
        targets_oh = F.one_hot(targets, self.num_classes)  # (B, H, W, C)
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)  # sum over batch, height, width
        intersection = (probs * targets_oh).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + targets_oh.sum(dim=dims)

        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_per_class.mean()


class CombinedLoss(nn.Module):
    """
    α · WeightedCE  +  β · DiceLoss

    Good default: α = 1.0, β = 1.0.
    """

    def __init__(
        self,
        num_classes: int = 4,
        ce_weight: torch.Tensor | None = None,
        alpha: float = 1.0,
        beta: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.ce_loss = WeightedCELoss(weight=ce_weight)
        self.dice_loss = MultiClassDiceLoss(num_classes=num_classes)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.ce_loss(logits, targets) + self.beta * self.dice_loss(logits, targets)

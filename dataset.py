"""
COVID-19 CT Segmentation Dataset
=================================
Loads 2D axial slices from 3D NIfTI volumes using nibabel.
Supports on-the-fly augmentation for training.
"""

import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset


class CTSegmentationDataset(Dataset):
    """
    Extracts 2D axial slices from .nii.gz volumes.

    Parameters
    ----------
    image_path : str
        Path to the NIfTI image volume (e.g. tr_im.nii.gz).
    mask_path : str or None
        Path to the NIfTI mask volume (e.g. tr_mask.nii.gz).
        If None, masks are returned as zero tensors (inference mode).
    num_classes : int
        Number of segmentation classes (default 4).
    augment : bool
        Whether to apply random augmentations during training.
    target_size : tuple[int, int] or None
        If given, centre-crop or zero-pad each slice to this size.
    """

    def __init__(
        self,
        image_path: str,
        mask_path: str | None = None,
        num_classes: int = 4,
        augment: bool = False,
        target_size: tuple[int, int] | None = (512, 512),
    ):
        super().__init__()
        self.num_classes = num_classes
        self.augment = augment
        self.target_size = target_size

        # ------------------------------------------------------------------
        # Load the full 3D volume into memory (fits comfortably for 100/10
        # slices) and extract individual 2D slices along the 3rd axis.
        # ------------------------------------------------------------------
        img_nii = nib.load(image_path)
        self.images = img_nii.get_fdata().astype(np.float32)  # (H, W, N)

        if mask_path is not None:
            mask_nii = nib.load(mask_path)
            self.masks = mask_nii.get_fdata().astype(np.int64)  # (H, W, N)
        else:
            self.masks = None

        # Number of slices = size along 3rd axis
        self.num_slices = self.images.shape[2]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(image: np.ndarray) -> np.ndarray:
        """Min-max normalise a 2-D image to [0, 1]."""
        mn, mx = image.min(), image.max()
        if mx - mn > 1e-8:
            return (image - mn) / (mx - mn)
        return image - mn  # constant image → all zeros

    @staticmethod
    def _pad_or_crop(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        """Centre-pad (zero) or centre-crop *image* to (target_h, target_w)."""
        h, w = image.shape[:2]
        # — Vertical —
        if h < target_h:
            pad_top = (target_h - h) // 2
            pad_bot = target_h - h - pad_top
            image = np.pad(image, ((pad_top, pad_bot), (0, 0)), mode="constant")
        elif h > target_h:
            start = (h - target_h) // 2
            image = image[start: start + target_h, :]
        # — Horizontal —
        if w < target_w:
            pad_left = (target_w - w) // 2
            pad_right = target_w - w - pad_left
            image = np.pad(image, ((0, 0), (pad_left, pad_right)), mode="constant")
        elif w > target_w:
            start = (w - target_w) // 2
            image = image[:, start: start + target_w]
        return image

    def _augment(self, image: np.ndarray, mask: np.ndarray):
        """Simple geometric augmentations (no extra dependencies)."""
        # Random horizontal flip
        if np.random.rand() > 0.5:
            image = np.flip(image, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
        # Random vertical flip
        if np.random.rand() > 0.5:
            image = np.flip(image, axis=0).copy()
            mask = np.flip(mask, axis=0).copy()
        # Random 90° rotation
        k = np.random.randint(0, 4)
        image = np.rot90(image, k).copy()
        mask = np.rot90(mask, k).copy()
        return image, mask

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.num_slices

    def __getitem__(self, idx: int):
        image = self.images[:, :, idx].copy()  # (H, W)
        image = self._normalize(image)

        if self.masks is not None:
            mask = self.masks[:, :, idx].copy()  # (H, W) with int labels 0-3
        else:
            mask = np.zeros_like(image, dtype=np.int64)

        # Resize / pad
        if self.target_size is not None:
            th, tw = self.target_size
            image = self._pad_or_crop(image, th, tw)
            mask = self._pad_or_crop(mask, th, tw)

        # Augmentation
        if self.augment and self.masks is not None:
            image, mask = self._augment(image, mask)

        # To tensors  — image: (1, H, W), mask: (H, W) long
        image_tensor = torch.from_numpy(image).unsqueeze(0).float()
        mask_tensor = torch.from_numpy(mask.astype(np.int64)).long()

        return image_tensor, mask_tensor

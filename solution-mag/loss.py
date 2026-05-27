"""
loss.py
=======
Combined loss for multi-class semantic segmentation.

Combines Cross-Entropy (good for overall accuracy) with Dice Loss (robust to
class imbalance, which is severe in archaeological segmentation where most
pixels are background).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dice loss
# ---------------------------------------------------------------------------


class DiceLoss(nn.Module):
    """Soft Dice Loss for multi-class segmentation.

    Computes Dice per class then averages (macro), optionally weighted.

    Parameters
    ----------
    num_classes:
        Total number of classes.
    class_weights:
        Optional per-class weight tensor of shape ``(num_classes,)``.
    smooth:
        Laplace smoothing constant to avoid division by zero.
    ignore_index:
        Class index to exclude from loss (e.g. ``255`` for void).

    Notes
    -----
    Input logits are converted to probabilities via softmax before computing
    the Dice coefficient.
    """

    def __init__(
        self,
        num_classes: int,
        class_weights: Optional[torch.Tensor] = None,
        smooth: float = 1.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_index = ignore_index
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Dice loss.

        Parameters
        ----------
        logits:
            Raw model output ``(B, C, H, W)``.
        targets:
            Ground-truth class indices ``(B, H, W)``, dtype int64.

        Returns
        -------
        torch.Tensor
            Scalar Dice loss.
        """
        probs = F.softmax(logits, dim=1)  # (B, C, H, W)

        # One-hot encode targets
        targets_one_hot = F.one_hot(targets.clamp(min=0), num_classes=self.num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()  # (B, C, H, W)

        # Mask ignored pixels
        if self.ignore_index >= 0:
            valid = (targets != self.ignore_index).unsqueeze(1).float()  # (B, 1, H, W)
            probs = probs * valid
            targets_one_hot = targets_one_hot * valid

        # Per-class Dice
        dims = (0, 2, 3)  # sum over batch, H, W
        intersection = (probs * targets_one_hot).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + targets_one_hot.sum(dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        # Weighted average
        if self.class_weights is not None:
            w = self.class_weights.to(dice_per_class.device)
            loss = 1.0 - (dice_per_class * w).sum() / w.sum()
        else:
            loss = 1.0 - dice_per_class.mean()

        return loss


# ---------------------------------------------------------------------------
# Combined loss
# ---------------------------------------------------------------------------


class SegmentationLoss(nn.Module):
    """Weighted sum of Cross-Entropy and Dice losses.

    Parameters
    ----------
    num_classes:
        Total number of classes.
    ce_weight:
        Scalar weight for the CE term.
    dice_weight:
        Scalar weight for the Dice term.
    class_weights:
        Optional per-class weight tensor of shape ``(num_classes,)``.
    ignore_index:
        Class index excluded from CE loss.

    Examples
    --------
    >>> criterion = SegmentationLoss(num_classes=8)
    >>> loss = criterion(logits, masks)
    """

    def __init__(
        self,
        num_classes: int,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

        self.ce = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index,
        )
        self.dice = DiceLoss(
            num_classes=num_classes,
            class_weights=class_weights,
            ignore_index=ignore_index,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute combined loss.

        Parameters
        ----------
        logits:
            ``(B, C, H, W)`` raw model output.
        targets:
            ``(B, H, W)`` ground-truth class indices, int64.

        Returns
        -------
        torch.Tensor
            Scalar combined loss.
        """
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        total = self.ce_weight * ce_loss + self.dice_weight * dice_loss
        return total


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_loss(cfg: Dict, device: torch.device) -> SegmentationLoss:
    """Instantiate the combined loss from config.

    Parameters
    ----------
    cfg:
        Full config dict.
    device:
        Target device for class weight tensor.

    Returns
    -------
    SegmentationLoss
    """
    loss_cfg = cfg.get("loss", {})
    num_classes = int(cfg.get("num_classes", 8))
    ce_weight = float(loss_cfg.get("ce_weight", 1.0))
    dice_weight = float(loss_cfg.get("dice_weight", 1.0))

    class_weights_list: Optional[List[float]] = loss_cfg.get("class_weights", None)
    class_weights: Optional[torch.Tensor] = None
    if class_weights_list is not None:
        class_weights = torch.tensor(class_weights_list, dtype=torch.float32, device=device)

    criterion = SegmentationLoss(
        num_classes=num_classes,
        ce_weight=ce_weight,
        dice_weight=dice_weight,
        class_weights=class_weights,
    )
    logger.info(
        "Loss: CE×%.2f + Dice×%.2f  class_weights=%s",
        ce_weight,
        dice_weight,
        class_weights_list,
    )
    return criterion

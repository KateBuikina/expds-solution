"""
metrics.py
==========
Segmentation metrics: per-class and mean IoU / Dice.

All metrics are computed from accumulated confusion matrix entries across
an entire epoch to avoid per-batch bias from uneven class distributions.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Confusion matrix accumulator
# ---------------------------------------------------------------------------


class SegmentationMetrics:
    """Incrementally accumulates predictions and computes epoch-level metrics.

    Parameters
    ----------
    num_classes:
        Total number of segmentation classes.
    class_names:
        Optional list of class name strings (for pretty-printing).
    ignore_index:
        Class index excluded from metrics.

    Examples
    --------
    >>> metrics = SegmentationMetrics(num_classes=8)
    >>> for logits, masks in val_loader:
    ...     metrics.update(logits, masks)
    >>> results = metrics.compute()
    >>> metrics.reset()
    """

    def __init__(
        self,
        num_classes: int,
        class_names: Optional[List[str]] = None,
        ignore_index: int = -100,
    ) -> None:
        self.num_classes = num_classes
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.ignore_index = ignore_index
        self._conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self) -> None:
        """Clear accumulated statistics."""
        self._conf_matrix[:] = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Update confusion matrix with a batch of predictions.

        Parameters
        ----------
        logits:
            Raw model output ``(B, C, H, W)``.
        targets:
            Ground-truth class indices ``(B, H, W)``, int64.
        """
        preds = logits.argmax(dim=1)  # (B, H, W)
        self._accumulate(preds.cpu().numpy(), targets.cpu().numpy())

    def _accumulate(self, preds: np.ndarray, targets: np.ndarray) -> None:
        preds_flat = preds.ravel()
        targets_flat = targets.ravel()

        # Mask ignored pixels
        valid = targets_flat != self.ignore_index
        preds_flat = preds_flat[valid]
        targets_flat = targets_flat[valid]

        # Clip to valid range (safety)
        preds_flat = np.clip(preds_flat, 0, self.num_classes - 1)
        targets_flat = np.clip(targets_flat, 0, self.num_classes - 1)

        # Bincount trick for fast confusion matrix update
        idx = targets_flat * self.num_classes + preds_flat
        counts = np.bincount(idx, minlength=self.num_classes ** 2)
        self._conf_matrix += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict[str, float]:
        """Compute per-class and mean IoU / Dice from accumulated stats.

        Returns
        -------
        Dict[str, float]
            Dictionary with keys:
            * ``"mean_iou"`` — macro-averaged IoU over present classes.
            * ``"mean_dice"`` — macro-averaged Dice over present classes.
            * ``"iou_{class_name}"`` — per-class IoU.
            * ``"dice_{class_name}"`` — per-class Dice.
        """
        cm = self._conf_matrix.astype(np.float64)
        results: Dict[str, float] = {}

        ious: List[float] = []
        dices: List[float] = []

        for c in range(self.num_classes):
            tp = cm[c, c]
            fn = cm[c, :].sum() - tp   # actual positives minus TP
            fp = cm[:, c].sum() - tp   # predicted positives minus TP

            # Skip classes with no ground-truth presence
            if (tp + fn) == 0:
                continue

            iou = tp / (tp + fp + fn + 1e-8)
            dice = 2 * tp / (2 * tp + fp + fn + 1e-8)

            ious.append(iou)
            dices.append(dice)

            name = self.class_names[c]
            results[f"iou_{name}"] = float(iou)
            results[f"dice_{name}"] = float(dice)

        results["mean_iou"] = float(np.mean(ious)) if ious else 0.0
        results["mean_dice"] = float(np.mean(dices)) if dices else 0.0

        return results

    def log_summary(self) -> None:
        """Log a formatted summary to the module logger."""
        results = self.compute()
        logger.info("── Validation metrics ──────────────────────────────")
        logger.info("  mean IoU  : %.4f", results["mean_iou"])
        logger.info("  mean Dice : %.4f", results["mean_dice"])
        for c, name in enumerate(self.class_names):
            iou_key = f"iou_{name}"
            dice_key = f"dice_{name}"
            if iou_key in results:
                logger.info(
                    "  %-26s IoU=%.4f  Dice=%.4f",
                    name,
                    results[iou_key],
                    results[dice_key],
                )
        logger.info("────────────────────────────────────────────────────")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_metrics(cfg: Dict) -> SegmentationMetrics:
    """Build metrics tracker from config.

    Parameters
    ----------
    cfg:
        Full config dict.

    Returns
    -------
    SegmentationMetrics
    """
    num_classes = int(cfg.get("num_classes", 8))
    class_mapping: Dict[str, int] = cfg.get("classes", {})
    # Build class_names list ordered by index
    class_names = [""] * num_classes
    for name, idx in class_mapping.items():
        if 0 <= idx < num_classes:
            class_names[idx] = name
    class_names = [n if n else str(i) for i, n in enumerate(class_names)]
    return SegmentationMetrics(num_classes=num_classes, class_names=class_names)

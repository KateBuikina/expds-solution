"""
metrics.py
----------
Метрики сегментации:
  • IoU    (Intersection over Union, Jaccard index)
  • Dice   (F1 Score)

Реализованы через накопление confusion matrix → позволяет считать
метрики на всём датасете, а не усреднять по батчам.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch


# ===========================================================================
# SegmentationMetrics — класс с накопителем
# ===========================================================================

class SegmentationMetrics:
    """
    Накапливает confusion matrix по батчам, в конце вычисляет
    mean IoU и mean Dice.

    Parameters
    ----------
    num_classes : int
    ignore_index : int | None
        Класс, исключаемый из расчёта (например, фон = 0).
    class_names : list[str] | None
        Для читаемого вывода.
    """

    def __init__(
        self,
        num_classes: int = 6,
        ignore_index: Optional[int] = None,
        class_names: Optional[list] = None,
    ) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self._conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    # ------------------------------------------------------------------
    # Обновление
    # ------------------------------------------------------------------

    def update(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        """
        Parameters
        ----------
        logits  : (B, C, H, W) — сырые logits или вероятности
        targets : (B, H, W)    — индексы классов (LongTensor)
        """
        preds = logits.argmax(dim=1)  # (B, H, W)
        self._update_conf(preds, targets)

    def update_preds(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        """Принимает уже предсказанные классы (B, H, W)."""
        self._update_conf(preds, targets)

    def _update_conf(
        self, preds: torch.Tensor, targets: torch.Tensor
    ) -> None:
        preds_np = preds.detach().cpu().numpy().flatten()
        targets_np = targets.detach().cpu().numpy().flatten()

        if self.ignore_index is not None:
            valid = targets_np != self.ignore_index
            preds_np = preds_np[valid]
            targets_np = targets_np[valid]

        # Быстрый расчёт confusion matrix через numpy bincount
        combined = targets_np * self.num_classes + preds_np
        cm_flat = np.bincount(combined, minlength=self.num_classes ** 2)
        self._conf_matrix += cm_flat.reshape(self.num_classes, self.num_classes)

    # ------------------------------------------------------------------
    # Вычисление
    # ------------------------------------------------------------------

    def compute(self) -> Dict[str, float]:
        """
        Вычисляет mean IoU и mean Dice по накопленной матрице.

        Returns
        -------
        dict
            {"mean_iou": float, "mean_dice": float,
             "iou_per_class": list[float], "dice_per_class": list[float]}
        """
        cm = self._conf_matrix.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        iou_per_class = np.where(
            (tp + fp + fn) > 0,
            tp / (tp + fp + fn + 1e-8),
            np.nan,
        )
        dice_per_class = np.where(
            (2 * tp + fp + fn) > 0,
            2 * tp / (2 * tp + fp + fn + 1e-8),
            np.nan,
        )

        mean_iou = float(np.nanmean(iou_per_class))
        mean_dice = float(np.nanmean(dice_per_class))

        fg_iou_vals = np.array(
            [iou_per_class[i] for i in range(len(iou_per_class)) if i != 0],
            dtype=np.float64,
        )
        fg_iou_vals = fg_iou_vals[~np.isnan(fg_iou_vals)]
        mean_iou_fg = float(np.mean(fg_iou_vals)) if fg_iou_vals.size > 0 else float("nan")

        fg_dice_vals = np.array(
            [dice_per_class[i] for i in range(len(dice_per_class)) if i != 0],
            dtype=np.float64,
        )
        fg_dice_vals = fg_dice_vals[~np.isnan(fg_dice_vals)]
        mean_dice_fg = float(np.mean(fg_dice_vals)) if fg_dice_vals.size > 0 else float("nan")

        return {
            "mean_iou": mean_iou,
            "mean_dice": mean_dice,
            "mean_iou_fg": mean_iou_fg,
            "mean_dice_fg": mean_dice_fg,
            "iou_per_class": iou_per_class.tolist(),
            "dice_per_class": dice_per_class.tolist(),
        }

    def compute_pretty(self) -> str:
        result = self.compute()
        iou_per_class = result["iou_per_class"]
        dice_per_class = result["dice_per_class"]

        lines = [
            f"{'Класс':<30} {'IoU':>8} {'Dice':>8}",
            "-" * 50,
        ]
        for i, name in enumerate(self.class_names):
            iou = iou_per_class[i]
            dice = dice_per_class[i]
            iou_s = f"{iou:.4f}" if not np.isnan(iou) else "  N/A  "
            dice_s = f"{dice:.4f}" if not np.isnan(dice) else "  N/A  "
            lines.append(f"{name:<30} {iou_s:>8} {dice_s:>8}")

        lines.append("-" * 50)
        lines.append(
            f"{'Mean':<30} {result['mean_iou']:>8.4f} {result['mean_dice']:>8.4f}"
        )

        lines.append(
            f"{'Mean (без фона)':<30} {result['mean_iou_fg']:>8.4f} {result['mean_dice_fg']:>8.4f}"
        )

        return "\n".join(lines)

    def reset(self) -> None:
        self._conf_matrix[:] = 0


# ===========================================================================
# Быстрые функции для использования внутри батча
# ===========================================================================

def batch_iou(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: Optional[int] = None,
) -> float:
    """Считает mean IoU для одного батча (без накопления)."""
    m = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index)
    m.update(logits, targets)
    return m.compute()["mean_iou"]


def batch_dice(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: Optional[int] = None,
) -> float:
    """Считает mean Dice для одного батча (без накопления)."""
    m = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index)
    m.update(logits, targets)
    return m.compute()["mean_dice"]

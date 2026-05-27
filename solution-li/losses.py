"""
losses.py (ПОЛНАЯ ВЕРСИЯ С FOCAL LOSS)
---------------------------------------
Конфигурируемые функции потерь для семантической сегментации.

Доступные варианты (cfg['loss']['name']):
  • "cross_entropy"  — стандартный CrossEntropyLoss
  • "bce_dice"       — Binary Cross-Entropy + Dice (для бинарного случая)
  • "ce_dice"        — CrossEntropy + Dice (для многоклассового случая)
  • "focal"          — Focal Loss (для экстремального дисбаланса) ✨ НОВОЕ
  • "focal_dice"     — Focal Loss + Dice ✨ НОВОЕ
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# Dice Loss
# ===========================================================================

class DiceLoss(nn.Module):
    """
    Soft Dice Loss для многоклассовой сегментации.

    Parameters
    ----------
    num_classes : int
    smooth : float
        Сглаживание, предотвращающее деление на 0.
    ignore_index : int | None
        Класс, который исключается из расчёта.
    reduction : str
        "mean" | "sum" | "none" — как усреднять по классам.
    """

    def __init__(
        self,
        num_classes: int = 6,
        smooth: float = 1.0,
        ignore_index: Optional[int] = None,
        reduction: str = "mean",
        include_background: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.include_background = include_background

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (B, C, H, W) — сырые logits
        targets : (B, H, W)    — индексы классов (LongTensor)
        """
        probs = F.softmax(logits, dim=1)  # (B, C, H, W)
        B, C, H, W = probs.shape

        # One-hot encode targets → (B, C, H, W)
        targets_one_hot = F.one_hot(targets.clamp(0, C - 1), num_classes=C)  # (B,H,W,C)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()        # (B,C,H,W)

        # Маска ignore_index
        if self.ignore_index is not None:
            valid = (targets != self.ignore_index).unsqueeze(1).float()  # (B,1,H,W)
            probs = probs * valid
            targets_one_hot = targets_one_hot * valid

        # Расчёт dice per class
        dims = (0, 2, 3)  # усредняем по B, H, W
        intersection = (probs * targets_one_hot).sum(dim=dims)   # (C,)
        cardinality = probs.sum(dim=dims) + targets_one_hot.sum(dim=dims)  # (C,)

        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_values = (
            dice_per_class
            if self.include_background or dice_per_class.numel() <= 1
            else dice_per_class[1:]
        )

        if self.reduction == "mean":
            return 1.0 - dice_values.mean()
        elif self.reduction == "sum":
            return (1.0 - dice_values).sum()
        else:
            return 1.0 - dice_values


# ===========================================================================
# Комбинированный CE + Dice
# ===========================================================================

class CombinedCEDiceLoss(nn.Module):
    """
    L = ce_weight * CrossEntropy + dice_weight * DiceLoss

    Parameters
    ----------
    num_classes : int
    ce_weight : float
    dice_weight : float
    smooth : float
    class_weights : torch.Tensor | None
        Веса классов для CrossEntropy (tensor длиной num_classes).
    ignore_index : int
    """

    def __init__(
        self,
        num_classes: int = 6,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = DiceLoss(
            num_classes=num_classes,
            smooth=smooth,
            ignore_index=None,  # уже обрабатываем через маску
            include_background=False,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_ce = self.ce(logits, targets)
        loss_dice = self.dice(logits, targets)
        return self.ce_weight * loss_ce + self.dice_weight * loss_dice


# ===========================================================================
# BCE + Dice (бинарный случай, num_classes=2)
# ===========================================================================

class BCEDiceLoss(nn.Module):
    """
    BCE + Dice для бинарной сегментации (num_classes=2).
    Работает с logits для класса 1 (канал 1).
    """

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (B, 2, H, W) → берём канал класса 1
        pos_logits = logits[:, 1]               # (B, H, W)
        pos_targets = targets.float()           # (B, H, W), 0 или 1

        loss_bce = self.bce(pos_logits, pos_targets)

        probs = torch.sigmoid(pos_logits)
        intersection = (probs * pos_targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum() + pos_targets.sum() + self.smooth
        )
        loss_dice = 1.0 - dice

        return self.bce_weight * loss_bce + (1 - self.bce_weight) * loss_dice


# ===========================================================================
# ✨ НОВОЕ: Focal Loss
# ===========================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss для борьбы с экстремальным дисбалансом классов.

    Focal Loss = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Где:
      p_t     - вероятность правильного класса
      gamma   - фокусирующий параметр (обычно 2.0)
      alpha_t - вес класса

    Focal Loss автоматически уменьшает вес легких примеров (фон)
    и фокусируется на сложных примерах (объекты).

    Parameters
    ----------
    num_classes : int
    alpha : list[float] | None
        Веса классов (аналог class_weights)
    gamma : float
        Фокусирующий параметр:
        - gamma=0: обычный CrossEntropy
        - gamma=2: сильный фокус на сложных примерах (рекомендуется)
        - gamma=5: экстремальный фокус
    """

    def __init__(
        self,
        num_classes: int = 6,
        alpha: Optional[list] = None,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma

        if alpha is not None:
            self.alpha = torch.tensor(alpha, dtype=torch.float32)
        else:
            self.alpha = torch.ones(num_classes, dtype=torch.float32)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (B, C, H, W)
        targets : (B, H, W)
        """
        # Переместим alpha на то же устройство, что и logits
        if self.alpha.device != logits.device:
            self.alpha = self.alpha.to(logits.device)

        # Softmax для получения вероятностей
        probs = F.softmax(logits, dim=1)  # (B, C, H, W)

        # Преобразуем targets в one-hot
        B, C, H, W = logits.shape
        targets_one_hot = F.one_hot(targets.clamp(0, C - 1), num_classes=C)  # (B, H, W, C)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()  # (B, C, H, W)

        # Вероятность правильного класса
        p_t = (probs * targets_one_hot).sum(dim=1)  # (B, H, W)

        # Избегаем log(0)
        p_t = torch.clamp(p_t, min=1e-7, max=1.0 - 1e-7)

        # Focal term: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** self.gamma

        # Cross entropy loss: -log(p_t)
        ce_loss = -torch.log(p_t)

        # Alpha weighting
        alpha_t = self.alpha[targets]  # (B, H, W)

        # Focal Loss
        focal_loss = alpha_t * focal_weight * ce_loss

        return focal_loss.mean()


class FocalDiceLoss(nn.Module):
    """
    Комбинация Focal Loss + Dice Loss

    Лучший вариант для экстремального дисбаланса!

    Parameters
    ----------
    num_classes : int
    focal_alpha : list[float] | None
        Веса классов для Focal Loss
    focal_gamma : float
        Фокусирующий параметр (рекомендуется 2.0)
    dice_smooth : float
        Сглаживание для Dice Loss
    focal_weight : float
        Вес Focal Loss в комбинации (обычно 0.5)
    dice_weight : float
        Вес Dice Loss в комбинации (обычно 0.5)
    """

    def __init__(
        self,
        num_classes: int = 6,
        focal_alpha: Optional[list] = None,
        focal_gamma: float = 2.0,
        dice_smooth: float = 1.0,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
    ):
        super().__init__()
        self.focal = FocalLoss(num_classes, focal_alpha, focal_gamma)
        self.dice = DiceLoss(num_classes, dice_smooth, include_background=False)
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_focal = self.focal(logits, targets)
        loss_dice = self.dice(logits, targets)
        return self.focal_weight * loss_focal + self.dice_weight * loss_dice


# ===========================================================================
# Фабрика (ОБНОВЛЁННАЯ с поддержкой Focal Loss)
# ===========================================================================

def build_loss(cfg: dict, device: torch.device) -> nn.Module:
    """
    Создаёт функцию потерь по конфигу.

    Parameters
    ----------
    cfg : dict
        Полный config.yaml → dict.
    device : torch.device
        Устройство для весов классов.

    Returns
    -------
    nn.Module

    Доступные функции потерь:
    --------------------------
    - "cross_entropy"  : Стандартный CE
    - "bce_dice"       : BCE + Dice (бинарная сегментация)
    - "ce_dice"        : CE + Dice
    - "focal"          : Focal Loss (для дисбаланса) ✨ НОВОЕ
    - "focal_dice"     : Focal + Dice (РЕКОМЕНДУЕТСЯ!) ✨ НОВОЕ
    """
    loss_cfg = cfg.get("loss", {})
    cls_cfg = cfg.get("classes", {})

    name = loss_cfg.get("name", "ce_dice").lower()
    num_classes = cls_cfg.get("num_classes", 6)
    smooth = loss_cfg.get("smooth", 1.0)

    # Веса классов
    raw_weights = cls_cfg.get("class_weights")
    class_weights: Optional[torch.Tensor] = None
    if raw_weights is not None:
        class_weights = torch.tensor(raw_weights, dtype=torch.float32, device=device)

    # =========================================================================
    # ✨ НОВОЕ: Focal Loss
    # =========================================================================

    if name == "focal":
        gamma = loss_cfg.get("focal_gamma", 2.0)
        criterion = FocalLoss(
            num_classes=num_classes,
            alpha=raw_weights,  # Используем те же веса классов
            gamma=gamma,
        )
        print(f"[build_loss] Using Focal Loss (gamma={gamma})")

    elif name == "focal_dice":
        gamma = loss_cfg.get("focal_gamma", 2.0)
        focal_w = loss_cfg.get("focal_weight", 0.5)
        dice_w = loss_cfg.get("dice_weight", 0.5)
        criterion = FocalDiceLoss(
            num_classes=num_classes,
            focal_alpha=raw_weights,
            focal_gamma=gamma,
            dice_smooth=smooth,
            focal_weight=focal_w,
            dice_weight=dice_w,
        )
        print(f"[build_loss] Using Focal+Dice Loss (gamma={gamma}, focal_w={focal_w}, dice_w={dice_w})")

    # =========================================================================
    # Старые варианты
    # =========================================================================

    elif name == "cross_entropy":
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("[build_loss] Using Cross Entropy Loss")

    elif name == "bce_dice":
        bce_w = loss_cfg.get("ce_weight", 0.5)
        criterion = BCEDiceLoss(bce_weight=bce_w, smooth=smooth)
        print(f"[build_loss] Using BCE+Dice Loss (bce_w={bce_w})")

    elif name == "ce_dice":
        ce_w = loss_cfg.get("ce_weight", 0.5)
        dice_w = loss_cfg.get("dice_weight", 0.5)
        criterion = CombinedCEDiceLoss(
            num_classes=num_classes,
            ce_weight=ce_w,
            dice_weight=dice_w,
            smooth=smooth,
            class_weights=class_weights,
        )
        print(f"[build_loss] Using CE+Dice Loss (ce_w={ce_w}, dice_w={dice_w})")

    else:
        raise ValueError(
            f"Неизвестная функция потерь: '{name}'. "
            "Доступны: cross_entropy, bce_dice, ce_dice, focal, focal_dice"
        )

    return criterion.to(device)

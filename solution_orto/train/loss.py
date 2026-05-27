from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from utils.vectorizer import CLASS_ORDER

EXPERT_CLASS_WEIGHTS: Dict[str, float] = {
    "kurgany_povrezhdennye": 0.278,
    "kurgany_tselye": 0.222,
    "gorodishcha": 0.167,
    "arkhitektury": 0.111,
    "fortifikatsii": 0.056,
}


def build_class_weight_tensor(
    background_weight: float = 1.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    fg_per_class_scale: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    w = [EXPERT_CLASS_WEIGHTS[name] for name in CLASS_ORDER]
    if fg_per_class_scale is not None:
        scales = list(fg_per_class_scale)
        if len(scales) != len(CLASS_ORDER):
            raise ValueError("fg_per_class_scale must have length 5")
        w = [w[i] * float(scales[i]) for i in range(len(CLASS_ORDER))]
    w.append(float(background_weight))
    return torch.tensor(w, dtype=dtype, device=device)


def _gather_alpha(
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    flat = targets.view(-1)
    valid = flat != ignore_index
    out = torch.zeros_like(flat, dtype=class_weights.dtype)
    if valid.any():
        idx = flat[valid].clamp(min=0, max=class_weights.numel() - 1)
        out[valid] = class_weights[idx]
    return out.view_as(targets)


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    gamma: float = 2.0,
    ignore_index: int = 255,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    b, c, h, w = logits.shape
    logits_flat = logits.permute(0, 2, 3, 1).reshape(-1, c)
    targets_flat = targets.view(-1)
    valid = targets_flat != ignore_index
    if label_smoothing > 0.0:
        ce = F.cross_entropy(
            logits_flat,
            targets_flat,
            reduction="none",
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
    else:
        ce = F.cross_entropy(
            logits_flat,
            targets_flat,
            reduction="none",
            ignore_index=ignore_index,
        )
    pt = torch.exp(-ce)
    alpha = _gather_alpha(targets, class_weights, ignore_index).reshape(-1)
    focal = alpha * (1.0 - pt) ** gamma * ce
    if valid.any():
        return focal[valid].mean()
    return logits.sum() * 0.0


def dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    ignore_index: int = 255,
    eps: float = 1e-6,
) -> torch.Tensor:
    prob = F.softmax(logits, dim=1)
    b, c, _, _ = prob.shape
    mask_valid = (targets != ignore_index).float().unsqueeze(1)
    safe = targets.clone()
    safe[targets == ignore_index] = 0
    one_hot = F.one_hot(safe, num_classes=c).permute(0, 3, 1, 2).float()
    one_hot = one_hot * mask_valid
    prob = prob * mask_valid
    dims = (0, 2, 3)
    intersection = (prob * one_hot).sum(dims)
    denom = prob.sum(dims) + one_hot.sum(dims)
    dice_per_class = (2.0 * intersection + eps) / (denom + eps)
    w = class_weights.view(-1)[:c]
    num = (w * dice_per_class).sum()
    den = w.sum().clamp_min(eps)
    dice_mean = num / den
    return 1.0 - dice_mean


def instance_bce_dice(
    instance_prob: torch.Tensor,
    fg_mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    dev_t = instance_prob.device.type
    with torch.amp.autocast(device_type=dev_t, enabled=False):
        p = instance_prob.float().clamp(eps, 1.0 - eps)
        t = fg_mask.float().clamp(0.0, 1.0)
        logits = torch.logit(p, eps=eps)
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="mean")
        inter = (p * t).sum(dim=(1, 2))
        denom = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
        dice = (2.0 * inter + eps) / (denom + eps)
        loss = bce + (1.0 - dice.mean())
    return loss


class OrthoSegCompositeLoss(torch.nn.Module):
    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        lambda_dice: float = 1.0,
        lambda_instance: float = 0.5,
        focal_gamma: float = 2.0,
        ignore_index: int = 255,
        background_weight: float = 1.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.lambda_dice = lambda_dice
        self.lambda_instance = lambda_instance
        self.focal_gamma = focal_gamma
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        if class_weights is None:
            self.register_buffer(
                "class_weights",
                build_class_weight_tensor(background_weight=background_weight),
            )
        else:
            self.register_buffer("class_weights", class_weights)

    def forward(
        self,
        cls_logits: torch.Tensor,
        targets: torch.Tensor,
        instance_prob: Optional[torch.Tensor] = None,
        fg_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        cw = self.class_weights.to(dtype=cls_logits.dtype, device=cls_logits.device)
        lf = focal_loss(
            cls_logits,
            targets,
            cw,
            gamma=self.focal_gamma,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
        ld = dice_loss(cls_logits, targets, cw, ignore_index=self.ignore_index)
        total = lf + self.lambda_dice * ld
        parts: Dict[str, torch.Tensor] = {"focal": lf.detach(), "dice": ld.detach()}
        if (
            instance_prob is not None
            and fg_mask is not None
            and self.lambda_instance > 0
        ):
            li = instance_bce_dice(instance_prob, fg_mask)
            total = total + self.lambda_instance * li
            parts["instance"] = li.detach()
        return total, parts


__all__ = [
    "CLASS_ORDER",
    "EXPERT_CLASS_WEIGHTS",
    "OrthoSegCompositeLoss",
    "build_class_weight_tensor",
    "dice_loss",
    "focal_loss",
    "instance_bce_dice",
]

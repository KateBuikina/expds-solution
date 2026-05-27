"""
model.py
--------
Поддерживаемые архитектуры:
  • U-Net    — реализован через segmentation_models_pytorch (smp)
  • SegFormer — реализован через transformers (HuggingFace)

Фабричная функция build_model(cfg) возвращает nn.Module.
Выход: logits (B, C, H, W); softmax применяется снаружи (в inference/метриках).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# Внутренняя реализация U-Net (без внешних зависимостей)
# ===========================================================================

class _DoubleConv(nn.Module):
    """(Conv → BN → ReLU) × 2"""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            _DoubleConv(in_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class _Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, bilinear: bool = True) -> None:
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = _DoubleConv(in_ch, out_ch)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)
            self.conv = _DoubleConv(in_ch, out_ch)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # Pad x1 to match x2 size
        diff_h = x2.size(2) - x1.size(2)
        diff_w = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_w // 2, diff_w - diff_w // 2,
                         diff_h // 2, diff_h - diff_h // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class VanillaUNet(nn.Module):
    """
    Классический U-Net без предобученного энкодера.
    Подходит для любого числа входных каналов.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 6,
        features: tuple[int, ...] = (64, 128, 256, 512),
        bilinear: bool = True,
    ) -> None:
        super().__init__()
        self.inc = _DoubleConv(in_channels, features[0])
        self.downs = nn.ModuleList(
            [_Down(features[i], features[i + 1]) for i in range(len(features) - 1)]
        )
        # Bottleneck
        self.bottleneck = _DoubleConv(features[-1], features[-1] * 2)

        # Decoder
        up_channels = [features[-1] * 2] + list(reversed(features))
        self.ups = nn.ModuleList(
            [
                _Up(up_channels[i] + up_channels[i + 1], up_channels[i + 1], bilinear)
                for i in range(len(up_channels) - 1)
            ]
        )
        self.outc = nn.Conv2d(features[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        x = self.bottleneck(skips[-1])
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return self.outc(x)


# ===========================================================================
# U-Net через segmentation_models_pytorch (предобученный энкодер)
# ===========================================================================

def _build_smp_unet(cfg: dict) -> nn.Module:
    try:
        import segmentation_models_pytorch as smp
    except ImportError as e:
        raise ImportError(
            "segmentation_models_pytorch не найден. "
            "Установите: pip install segmentation-models-pytorch"
        ) from e

    model_cfg = cfg.get("model", {})
    cls_cfg = cfg.get("classes", {})

    encoder = model_cfg.get("encoder", "resnet34")
    pretrained = model_cfg.get("pretrained", True)
    in_channels = model_cfg.get("in_channels", 4)
    num_classes = cls_cfg.get("num_classes", 6)

    encoder_weights = "imagenet" if pretrained else None

    # SMP не поддерживает in_channels > 3 с imagenet напрямую,
    # но SMP сам обрабатывает конвертацию через aux_params
    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
        activation=None,         # возвращаем logits
    )
    return model


# ===========================================================================
# SegFormer через transformers
# ===========================================================================

def _build_segformer(cfg: dict) -> nn.Module:
    try:
        from transformers import SegformerForSemanticSegmentation
    except ImportError as e:
        raise ImportError(
            "transformers не найден. "
            "Установите: pip install transformers"
        ) from e

    model_cfg = cfg.get("model", {})
    cls_cfg = cfg.get("classes", {})
    sf_cfg = model_cfg.get("segformer", {})

    num_classes = cls_cfg.get("num_classes", 6)
    model_name = sf_cfg.get("model_name", "nvidia/mit-b2")
    in_channels = model_cfg.get("in_channels", 4)

    model = SegformerForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )

    # Патч первого свёрточного слоя под in_channels
    if in_channels != 3:
        first_layer = model.segformer.encoder.patch_embeddings[0].proj
        old_weight = first_layer.weight.data  # (out, 3, kH, kW)
        new_layer = nn.Conv2d(
            in_channels, old_weight.shape[0],
            kernel_size=first_layer.kernel_size,
            stride=first_layer.stride,
            padding=first_layer.padding,
        )
        # Инициализируем новые каналы средним по RGB
        new_weight = old_weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1)
        new_layer.weight = nn.Parameter(new_weight)
        new_layer.bias = first_layer.bias
        model.segformer.encoder.patch_embeddings[0].proj = new_layer

    # Обёртка, приводящая выход к полному разрешению
    return _SegFormerWrapper(model)


class _SegFormerWrapper(nn.Module):
    """Поднимает logits SegFormer до (B, C, H, W) исходного разрешения."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        logits = out.logits  # (B, C, H/4, W/4)
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)


# ===========================================================================
# Фабрика
# ===========================================================================

def build_model(cfg: dict) -> nn.Module:
    """
    Создаёт модель по конфигу.

    Параметры
    ---------
    cfg : dict
        Полный config.yaml → dict.

    Возвращает
    ----------
    nn.Module с интерфейсом forward(x) → logits (B, C, H, W).
    """
    model_cfg = cfg.get("model", {})
    arch = model_cfg.get("architecture", "unet").lower()
    cls_cfg = cfg.get("classes", {})

    if arch == "unet":
        # Сначала пробуем SMP (предобученный энкодер)
        try:
            model = _build_smp_unet(cfg)
            print(f"[model] Используется SMP U-Net (encoder={model_cfg.get('encoder', 'resnet34')})")
        except ImportError:
            # Фоллбэк — ванильный U-Net
            in_ch = model_cfg.get("in_channels", 4)
            n_cls = cls_cfg.get("num_classes", 6)
            model = VanillaUNet(in_channels=in_ch, num_classes=n_cls)
            print(f"[model] Используется VanillaUNet (in_channels={in_ch}, classes={n_cls})")

    elif arch == "segformer":
        model = _build_segformer(cfg)
        print(f"[model] Используется SegFormer ({model_cfg.get('segformer', {}).get('model_name', 'nvidia/mit-b2')})")

    else:
        raise ValueError(f"Неизвестная архитектура: '{arch}'. Доступны: unet, segformer")

    return model


def count_parameters(model: nn.Module) -> str:
    """Возвращает строку с числом параметров модели."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return (
        f"Параметры: всего={total:,} | обучаемых={trainable:,} "
        f"({100 * trainable / max(total, 1):.1f}%)"
    )

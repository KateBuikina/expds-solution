"""
Семантическая сегментация орто (интерфейс как solution-li / las): ``forward(x)`` → логиты ``(B, C, H, W)``.

Классы в маске: 0..4 — объекты (порядок ``utils.vectorizer.CLASS_ORDER``), 5 — фон, 255 — игнор.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES_FOREGROUND = 5
NUM_CLASSES_TOTAL = NUM_CLASSES_FOREGROUND + 1


class _DoubleConv(nn.Module):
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
        diff_h = x2.size(2) - x1.size(2)
        diff_w = x2.size(3) - x1.size(3)
        x1 = F.pad(
            x1,
            [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2],
        )
        return self.conv(torch.cat([x2, x1], dim=1))


class VanillaUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 6,
        features: tuple[int, ...] = (64, 128, 256, 512),
        bilinear: bool = True,
    ) -> None:
        super().__init__()
        self.inc = _DoubleConv(in_channels, features[0])
        self.downs = nn.ModuleList(
            [_Down(features[i], features[i + 1]) for i in range(len(features) - 1)]
        )
        self.bottleneck = _DoubleConv(features[-1], features[-1] * 2)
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


def _build_smp_unet(cfg: dict) -> nn.Module:
    try:
        import segmentation_models_pytorch as smp
    except ImportError as e:
        raise ImportError(
            "segmentation_models_pytorch не найден. Установите: pip install segmentation-models-pytorch"
        ) from e

    model_cfg = cfg.get("model", {})
    cls_cfg = cfg.get("classes", {})

    encoder = model_cfg.get("encoder", "resnet34")
    pretrained = model_cfg.get("pretrained", True)
    in_channels = model_cfg.get("in_channels", 3)
    num_classes = cls_cfg.get("num_classes", NUM_CLASSES_TOTAL)

    encoder_weights = "imagenet" if pretrained else None

    return smp.Unet(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
        activation=None,
    )


def _build_segformer(cfg: dict) -> nn.Module:
    try:
        from transformers import SegformerForSemanticSegmentation
    except ImportError as e:
        raise ImportError("transformers не найден. Установите: pip install transformers") from e

    model_cfg = cfg.get("model", {})
    cls_cfg = cfg.get("classes", {})
    sf_cfg = model_cfg.get("segformer", {})

    num_classes = cls_cfg.get("num_classes", NUM_CLASSES_TOTAL)
    model_name = sf_cfg.get("model_name", "nvidia/mit-b2")
    in_channels = model_cfg.get("in_channels", 3)

    model = SegformerForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )

    if in_channels != 3:
        first_layer = model.segformer.encoder.patch_embeddings[0].proj
        old_weight = first_layer.weight.data
        new_layer = nn.Conv2d(
            in_channels,
            old_weight.shape[0],
            kernel_size=first_layer.kernel_size,
            stride=first_layer.stride,
            padding=first_layer.padding,
        )
        new_weight = old_weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1)
        new_layer.weight = nn.Parameter(new_weight)
        new_layer.bias = first_layer.bias
        model.segformer.encoder.patch_embeddings[0].proj = new_layer

    return _SegFormerWrapper(model)


class _SegFormerWrapper(nn.Module):
    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        logits = out.logits
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)


def build_model(cfg: dict) -> nn.Module:
    """
    cfg: полный YAML (секции ``model``, ``classes``), как в solution-li.
    Возвращает модуль с ``forward(x) -> (B, num_classes, H, W)`` логиты.
    """
    model_cfg = cfg.get("model", {})
    arch = str(model_cfg.get("architecture", "unet")).lower()
    cls_cfg = cfg.get("classes", {})

    if arch == "unet":
        try:
            model = _build_smp_unet(cfg)
        except ImportError:
            in_ch = int(model_cfg.get("in_channels", 3))
            n_cls = int(cls_cfg.get("num_classes", NUM_CLASSES_TOTAL))
            model = VanillaUNet(in_channels=in_ch, num_classes=n_cls)

    elif arch == "segformer":
        model = _build_segformer(cfg)

    else:
        raise ValueError(f"Неизвестная архитектура: '{arch}'. Доступны: unet, segformer")

    return model


__all__ = [
    "NUM_CLASSES_FOREGROUND",
    "NUM_CLASSES_TOTAL",
    "VanillaUNet",
    "build_model",
]

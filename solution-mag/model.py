"""
model.py
U-Net segmentation model for single-channel magnetometry data.
"""
from __future__ import annotations
import logging
from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class DoubleConv(nn.Module):
    """Two consecutive Conv→BN→ReLU blocks."""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        mid_channels = mid_channels or out_channels
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """Downsampling block: MaxPool → DoubleConv."""
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class Up(nn.Module):
    """Upsampling block: bilinear upsample → concat skip → DoubleConv."""
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_h = skip.size(2) - x.size(2)
        diff_w = skip.size(3) - x.size(3)
        x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Final 1×1 convolution to produce class logits."""
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------
class UNet(nn.Module):
    """Fully-convolutional U-Net for single-channel semantic segmentation."""
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 8,
        base_features: int = 64,
        depth: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        features = [base_features * (2 ** i) for i in range(depth + 1)]
        self.inc = DoubleConv(in_channels, features[0], dropout=dropout)
        self.downs = nn.ModuleList(
            [Down(features[i], features[i + 1], dropout=dropout) for i in range(depth)]
        )
        self.ups = nn.ModuleList(
            [Up(features[i + 1] + features[i], features[i], dropout=dropout) for i in range(depth - 1, -1, -1)]
        )
        self.outc = OutConv(features[0], num_classes)
        self._init_weights()
        logger.info(
            "UNet created: in_channels=%d  num_classes=%d  depth=%d  base_features=%d",
            in_channels, num_classes, depth, base_features,
        )

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        x = self.inc(x)
        skips.append(x)
        for down in self.downs:
            x = down(x)
            skips.append(x)
        x = skips.pop()
        for up in self.ups:
            skip = skips.pop()
            x = up(x, skip)
        return self.outc(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_model(cfg: Dict) -> UNet:
    """Instantiate a segmentation model from config."""
    model_cfg = cfg.get("model", {})
    num_classes = int(cfg.get("num_classes", 8))
    in_channels = int(model_cfg.get("in_channels", 1))
    dropout = float(model_cfg.get("dropout", 0.2))
    base_features = int(model_cfg.get("base_features", 64))
    depth = int(model_cfg.get("depth", 4))
    model = UNet(
        in_channels=in_channels,
        num_classes=num_classes,
        base_features=base_features,
        depth=depth,
        dropout=dropout,
    )
    n_params = model.count_parameters()
    logger.info("Model parameters: %s", f"{n_params:,}")
    return model
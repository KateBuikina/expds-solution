from __future__ import annotations

import math
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import torch.nn.functional as F
from torchvision.transforms import ColorJitter

from utils.vectorizer import CLASS_ORDER

try:
    import cv2
except ImportError as e:
    raise ImportError("Требуется opencv-python для ресайза и mosaic.") from e


NUM_CLASSES = 6
IGNORE_INDEX = 255


def collect_pairs(
    images_dir: str,
    labels_dir: str,
    image_suffix: str = ".tif",
    label_suffix: str = ".tif",
) -> List[Tuple[str, str]]:
    imgs = {
        os.path.splitext(f)[0]: os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if f.endswith(image_suffix)
    }
    out: List[Tuple[str, str]] = []
    for name, ip in imgs.items():
        lp = os.path.join(labels_dir, name + label_suffix)
        if os.path.isfile(lp):
            out.append((ip, lp))
    return sorted(out, key=lambda x: x[0])


def _read_image_window(path: str, window: Window) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(window=window, boundless=True, fill_value=0)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if arr.max() > 1.5:
        arr = np.clip(arr, 0, 255)
    return arr


def _read_label_window(path: str, window: Window) -> np.ndarray:
    with rasterio.open(path) as src:
        lbl = src.read(1, window=window, boundless=True, fill_value=IGNORE_INDEX)
    return lbl.astype(np.uint8)


def _to_rgb_chw(image_chw: np.ndarray) -> np.ndarray:
    if image_chw.ndim != 3:
        raise ValueError("ожидается CHW")
    c, _, _ = image_chw.shape
    if c >= 3:
        return image_chw[:3].astype(np.float32, copy=False)
    if c == 1:
        return np.repeat(image_chw, 3, axis=0)
    return np.concatenate([image_chw, image_chw[-1:]], axis=0)


def _resize_pair(
    image_chw: np.ndarray,
    label_hw: np.ndarray,
    out_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    image_chw = _to_rgb_chw(image_chw)
    _, h, w = image_chw.shape
    img_np = np.transpose(image_chw, (1, 2, 0))
    img_resized = cv2.resize(img_np, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    lbl_resized = cv2.resize(label_hw, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    out_chw = np.transpose(img_resized, (2, 0, 1)).astype(np.float32)
    return out_chw, lbl_resized.astype(np.uint8)


def _to_tensor_image(chw: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(chw[:3].copy())
    if x.shape[0] < 3:
        pad = 3 - x.shape[0]
        x = torch.cat([x, x[-1:].repeat(pad, 1, 1)], dim=0)
    x = x / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype).view(3, 1, 1)
    return (x - mean) / std


def _random_window(
    width: int,
    height: int,
    crop_w: int,
    crop_h: int,
) -> Window:
    col_off = random.randint(0, max(0, width - crop_w))
    row_off = random.randint(0, max(0, height - crop_h))
    return Window(col_off, row_off, crop_w, crop_h)


def _foreground_ratio(label_hw: np.ndarray) -> float:
    fg = np.logical_and(label_hw < NUM_CLASSES - 1, label_hw != IGNORE_INDEX)
    return float(fg.mean()) if label_hw.size else 0.0


class OrthoSegChunkDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        pairs: Sequence[Tuple[str, str]],
        chunk_size: int = 512,
        training: bool = True,
        mosaic_prob: float = 0.35,
        scale_range: Tuple[float, float] = (0.8, 1.5),
        color_jitter: Optional[ColorJitter] = None,
        recall_fg_prob: float = 0.65,
        max_read_attempts: int = 32,
    ) -> None:
        super().__init__()
        self.pairs = list(pairs)
        if not self.pairs:
            raise ValueError("Список пар изображение–метка пуст.")
        cs = int(chunk_size)
        self.chunk_size = max(32, ((cs + 31) // 32) * 32)
        self.training = training
        self.mosaic_prob = mosaic_prob
        self.scale_range = scale_range
        self.recall_fg_prob = recall_fg_prob
        self.max_read_attempts = max_read_attempts
        self.color_jitter = color_jitter or ColorJitter(0.25, 0.25, 0.25, 0.04)

    def __len__(self) -> int:
        return max(1, len(self.pairs) * 4)

    def _read_crops_for_mosaic(self, half: int) -> Tuple[np.ndarray, np.ndarray]:
        quads_img: List[np.ndarray] = []
        quads_lbl: List[np.ndarray] = []
        for _ in range(4):
            img, lbl = self._read_random_crop(half)
            quads_img.append(img)
            quads_lbl.append(lbl)
        top = np.concatenate([quads_img[0], quads_img[1]], axis=2)
        bot = np.concatenate([quads_img[2], quads_img[3]], axis=2)
        img_full = np.concatenate([top, bot], axis=1)
        lt = np.concatenate([quads_lbl[0], quads_lbl[1]], axis=1)
        lb = np.concatenate([quads_lbl[2], quads_lbl[3]], axis=1)
        lbl_full = np.concatenate([lt, lb], axis=0)
        return img_full, lbl_full

    def _read_random_crop(self, out_size: int) -> Tuple[np.ndarray, np.ndarray]:
        ip, lp = random.choice(self.pairs)
        with rasterio.open(ip) as src:
            w, h = src.width, src.height
        scale = random.uniform(self.scale_range[0], self.scale_range[1]) if self.training else 1.0
        crop = max(out_size, min(w, h, int(math.ceil(out_size * scale))))
        crop = min(crop, w, h)
        win = _random_window(w, h, crop, crop)
        img = _read_image_window(ip, win)
        lbl = _read_label_window(lp, win)
        img, lbl = _resize_pair(img, lbl, out_size)
        return img, lbl

    def _sample_window_with_recall_bias(self, ip: str, lp: str, crop: int) -> Tuple[np.ndarray, np.ndarray]:
        with rasterio.open(ip) as src:
            w, h = src.width, src.height
        crop = min(crop, w, h)
        for _ in range(self.max_read_attempts):
            win = _random_window(w, h, crop, crop)
            img = _read_image_window(ip, win)
            lbl = _read_label_window(lp, win)
            if not self.training:
                break
            fr = _foreground_ratio(lbl)
            if fr > 0.0 or random.random() > self.recall_fg_prob:
                break
        img, lbl = _resize_pair(img, lbl, self.chunk_size)
        return img, lbl

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self.training and random.random() < self.mosaic_prob and len(self.pairs) >= 1:
            half = max(8, self.chunk_size // 2)
            img, lbl = self._read_crops_for_mosaic(half)
            if img.shape[1] != self.chunk_size or img.shape[2] != self.chunk_size:
                img, lbl = _resize_pair(img, lbl, self.chunk_size)
        else:
            ip, lp = random.choice(self.pairs)
            scale = random.uniform(self.scale_range[0], self.scale_range[1]) if self.training else 1.0
            with rasterio.open(ip) as src:
                w, h = src.width, src.height
            crop = int(min(w, h, max(self.chunk_size, int(math.ceil(self.chunk_size * scale)))))
            img, lbl = self._sample_window_with_recall_bias(ip, lp, crop)

        if self.training:
            t = torch.from_numpy(img[:3].copy()) / 255.0
            t = self.color_jitter(t)
            img = img.copy()
            img[:3] = (t * 255.0).numpy()

        tensor_img = _to_tensor_image(img)
        label = torch.from_numpy(lbl.astype(np.int64))
        ch, cw = tensor_img.shape[-2], tensor_img.shape[-1]
        if ch != self.chunk_size or cw != self.chunk_size:
            tensor_img = F.interpolate(
                tensor_img.unsqueeze(0),
                size=(self.chunk_size, self.chunk_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            label = (
                F.interpolate(
                    label.float().unsqueeze(0).unsqueeze(0),
                    size=(self.chunk_size, self.chunk_size),
                    mode="nearest",
                )
                .squeeze(0)
                .squeeze(0)
                .long()
            )
        fg_mask = ((label < NUM_CLASSES - 1) & (label != IGNORE_INDEX)).float()

        return {
            "image": tensor_img,
            "label": label,
            "fg_mask": fg_mask,
            "class_names": CLASS_ORDER,
        }


def ortho_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    images = torch.stack([b["image"] for b in batch], dim=0)
    labels = torch.stack([b["label"] for b in batch], dim=0)
    fg_masks = torch.stack([b["fg_mask"] for b in batch], dim=0)
    return {"image": images, "label": labels, "fg_mask": fg_masks}


__all__ = [
    "CLASS_ORDER",
    "IGNORE_INDEX",
    "NUM_CLASSES",
    "OrthoSegChunkDataset",
    "collect_pairs",
    "ortho_collate_fn",
]

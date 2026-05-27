"""
dataloader.py
-------------
Фабрика DataLoader-ов: train / val (/ test).
Содержит:
  • сборку Albumentations-пайплайнов
  • разбивку на train/val
  • нормализацию по mean/std
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import ArchaeologicalDataset
from my_utils.file_scanner import FilePair

# ---------------------------------------------------------------------------
# Albumentations — опционально
# ---------------------------------------------------------------------------
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    _ALB_AVAILABLE = True
except ImportError:
    _ALB_AVAILABLE = False


# ===========================================================================
# Аугментации
# ===========================================================================

def build_train_transform(cfg: dict) -> Optional[object]:
    """
    Создаёт Albumentations-трансформ для обучения по секции config.

    Returns None, если albumentations не установлен.
    """
    if not _ALB_AVAILABLE:
        print(
            "[dataloader] albumentations не найден. "
            "Аугментации отключены. Установите: pip install albumentations"
        )
        return None

    aug_cfg = cfg.get("augmentation", {})
    if not aug_cfg.get("enabled", True):
        return None

    t_cfg = aug_cfg.get("train", {})

    transforms = []

    # Геометрические
    hflip_p = t_cfg.get("horizontal_flip", 0.5)
    if hflip_p > 0:
        transforms.append(A.HorizontalFlip(p=hflip_p))

    vflip_p = t_cfg.get("vertical_flip", 0.5)
    if vflip_p > 0:
        transforms.append(A.VerticalFlip(p=vflip_p))

    if t_cfg.get("rotate_90", True):
        transforms.append(A.RandomRotate90(p=0.5))

    rotate_deg = t_cfg.get("random_rotate", 0)
    if rotate_deg > 0:
        transforms.append(
            A.Rotate(limit=rotate_deg, border_mode=0, p=0.4)
        )

    # Эластичные деформации
    et = t_cfg.get("elastic_transform", {})
    if et.get("p", 0) > 0:
        transforms.append(
            A.ElasticTransform(
                alpha=et.get("alpha", 120),
                sigma=et.get("sigma", 6),
                p=et.get("p", 0.15),
            )
        )

    # Фотометрические
    rbc = t_cfg.get("random_brightness_contrast", {})
    if rbc.get("p", 0) > 0:
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=rbc.get("brightness_limit", 0.2),
                contrast_limit=rbc.get("contrast_limit", 0.2),
                p=rbc.get("p", 0.3),
            )
        )

    gn = t_cfg.get("gaussian_noise", {})
    if gn.get("p", 0) > 0:
        var_limit = gn.get("var_limit", [10, 50])
        transforms.append(
            A.GaussNoise(var_limit=tuple(var_limit), p=gn.get("p", 0.2))
        )

    return A.Compose(transforms, additional_targets={"mask": "mask"})


def build_val_transform(cfg: dict) -> Optional[object]:
    """Для валидации — только нормализация (без случайных трансформаций)."""
    return None  # нормализация выполняется отдельно через normalize_fn


# ===========================================================================
# Нормализация
# ===========================================================================

def build_normalize_fn(cfg: dict, num_channels: int) -> Optional[object]:
    """
    Возвращает Albumentations Normalize или None.

    Если mean/std не заданы, использует диапазон [0, 1] без нормализации.
    """
    if not _ALB_AVAILABLE:
        return None

    norm_cfg = cfg.get("normalization", {})
    mean = norm_cfg.get("mean")
    std = norm_cfg.get("std")

    if mean is None or std is None:
        # Изображение уже в [0,1] из dataset._load_tiff → просто пасс
        return None

    mean = list(mean)[:num_channels]
    std = list(std)[:num_channels]

    # Дополняем, если каналов больше, чем задано
    while len(mean) < num_channels:
        mean.append(0.5)
    while len(std) < num_channels:
        std.append(0.5)

    return A.Compose(
        [A.Normalize(mean=mean, std=std, max_pixel_value=1.0)]
    )


# ===========================================================================
# Фабрика DataLoader-ов
# ===========================================================================

def build_dataloaders(
    pairs: List[FilePair],
    cfg: dict,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """
    Разбивает ``pairs`` на train/val(/test) и создаёт DataLoader-ы.

    Parameters
    ----------
    pairs : list[FilePair]
        Все найденные пары TIFF + GeoJSON.
    cfg : dict
        Полный конфиг (config.yaml → dict).
    seed : int
        Зерно для воспроизводимости.

    Returns
    -------
    dict
        {"train": DataLoader, "val": DataLoader} и, опционально, "test".
    """
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})
    cls_cfg = cfg.get("classes", {})

    chunk_size: Tuple[int, int] = tuple(data_cfg.get("chunk_size", [512, 512]))
    val_split: float = data_cfg.get("val_split", 0.2)
    test_split: float = data_cfg.get("test_split", 0.0)
    cache: bool = data_cfg.get("cache_masks", False)
    num_workers: int = data_cfg.get("num_workers", 4)
    pin_memory: bool = data_cfg.get("pin_memory", True)
    batch_size: int = train_cfg.get("batch_size", 8)
    num_channels: int = data_cfg.get("num_channels", 4)
    class_names: list = cls_cfg.get("names", None)
    class_field: str = data_cfg.get("class_field", "class")
    random_crop_tries: int = int(data_cfg.get("random_crop_tries", 12))
    min_fg_pixels: int = int(data_cfg.get("min_fg_pixels", 64))

    # Перемешиваем индексы воспроизводимо
    indices = list(range(len(pairs)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n = len(indices)
    n_test = int(n * test_split)
    n_val = int(n * val_split)
    n_train = n - n_val - n_test

    if n_train <= 0:
        raise ValueError(
            f"Слишком мало данных ({n} пар) для разбивки "
            f"val_split={val_split}, test_split={test_split}."
        )

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :] if n_test > 0 else []

    # Трансформы
    train_transform = build_train_transform(cfg)
    val_transform = build_val_transform(cfg)
    normalize_fn = build_normalize_fn(cfg, num_channels)

    # Datasets
    def _make_dataset(
        idx_list: list, aug, *, random_crop: bool
    ) -> ArchaeologicalDataset:
        selected_pairs = [pairs[i] for i in idx_list]
        return ArchaeologicalDataset(
            pairs=selected_pairs,
            class_names=class_names,
            chunk_size=chunk_size,
            transform=aug,
            normalize=normalize_fn,
            cache=cache,
            class_field=class_field,
            filter_empty=True,
            num_channels=num_channels,
            random_crop=random_crop,
            random_crop_tries=(random_crop_tries if random_crop else 1),
            min_fg_pixels=(min_fg_pixels if random_crop else 1),
        )

    loaders: Dict[str, DataLoader] = {}

    train_ds = _make_dataset(train_idx, train_transform, random_crop=True)
    loaders["train"] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        worker_init_fn=_worker_init_fn,
    )

    if val_idx:
        val_ds = _make_dataset(val_idx, val_transform, random_crop=False)
        loaders["val"] = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )

    if test_idx:
        test_ds = _make_dataset(test_idx, val_transform, random_crop=False)
        loaders["test"] = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )

    return loaders


# ---------------------------------------------------------------------------
# worker_init_fn для воспроизводимости в многопоточных загрузчиках
# ---------------------------------------------------------------------------

def _worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)

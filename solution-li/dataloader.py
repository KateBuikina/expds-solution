from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset import LiHillshadeDataset
from my_utils.file_scanner import LiPair

try:
    import albumentations as A

    _ALB_AVAILABLE = True
except ImportError:
    _ALB_AVAILABLE = False


def build_train_transform(cfg: dict) -> Optional[object]:
    if not _ALB_AVAILABLE:
        print(
            "[dataloader] albumentations не найден. "
            "Установите: pip install albumentations"
        )
        return None
    aug_cfg = cfg.get("augmentation", {})
    if not aug_cfg.get("enabled", True):
        return None
    t_cfg = aug_cfg.get("train", {})
    transforms = []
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
        transforms.append(A.Rotate(limit=rotate_deg, border_mode=0, p=0.4))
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
    return None


def build_normalize_fn(cfg: dict, num_channels: int) -> Optional[object]:
    if not _ALB_AVAILABLE:
        return None
    norm_cfg = cfg.get("normalization", {})
    mean = norm_cfg.get("mean")
    std = norm_cfg.get("std")
    if mean is None or std is None:
        return None
    mean = list(mean)[:num_channels]
    std = list(std)[:num_channels]
    while len(mean) < num_channels:
        mean.append(0.5)
    while len(std) < num_channels:
        std.append(0.5)
    return A.Compose([A.Normalize(mean=mean, std=std, max_pixel_value=1.0)])


def build_dataloaders(
    pairs: List[LiPair],
    cfg: dict,
    seed: int = 42,
) -> Dict[str, DataLoader]:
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
    num_channels: int = cfg.get("model", {}).get("in_channels", 4)
    class_names: list = cls_cfg.get("names", None)
    class_field: str = data_cfg.get("class_field", "class")
    random_crop_tries: int = int(data_cfg.get("random_crop_tries", 12))
    min_fg_pixels: int = int(data_cfg.get("min_fg_pixels", 64))
    eval_cfg = data_cfg.get("stable_validation", {})
    eval_window_mode: str = str(eval_cfg.get("window_mode", "center"))
    eval_stride = eval_cfg.get("stride", None)
    eval_max_windows = eval_cfg.get("max_windows", None)

    n = len(pairs)
    n_test = int(n * test_split)
    n_val = int(n * val_split)
    n_train = n - n_val - n_test
    if n_train <= 0:
        raise ValueError(
            f"Слишком мало данных ({n} пар) для разбивки "
            f"val_split={val_split}, test_split={test_split}."
        )
    split_cfg = data_cfg.get("stratified_split", {})
    train_idx, val_idx, test_idx = _split_indices(
        pairs=pairs,
        n_val=n_val,
        n_test=n_test,
        seed=seed,
        split_cfg=split_cfg,
    )

    train_transform = build_train_transform(cfg)
    val_transform = build_val_transform(cfg)
    normalize_fn = build_normalize_fn(cfg, num_channels)

    def _make_dataset(
        idx_list: list, aug, *, random_crop: bool
    ) -> LiHillshadeDataset:
        selected_pairs = [pairs[i] for i in idx_list]
        return LiHillshadeDataset(
            pairs=selected_pairs,
            class_names=class_names,
            chunk_size=chunk_size,
            transform_aug=aug,
            normalize=normalize_fn,
            cache=cache,
            class_field=class_field,
            filter_empty=True,
            random_crop=random_crop,
            random_crop_tries=(random_crop_tries if random_crop else 1),
            min_fg_pixels=(min_fg_pixels if random_crop else 1),
            eval_window_mode=(eval_window_mode if not random_crop else "center"),
            eval_stride=(eval_stride if not random_crop else None),
            eval_max_windows=(eval_max_windows if not random_crop else None),
        )

    loaders: Dict[str, DataLoader] = {}
    train_pairs = [pairs[i] for i in train_idx]
    train_ds = LiHillshadeDataset(
        pairs=train_pairs,
        class_names=class_names,
        chunk_size=chunk_size,
        transform_aug=train_transform,
        normalize=normalize_fn,
        cache=cache,
        class_field=class_field,
        filter_empty=True,
        random_crop=True,
        random_crop_tries=random_crop_tries,
        min_fg_pixels=min_fg_pixels,
    )
    sampler = _build_weighted_sampler(train_ds.pairs, cfg, seed)
    loaders["train"] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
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


def _pair_classes(pair: LiPair) -> Set[str]:
    out: Set[str] = set()
    geojson_paths = pair.geojson_paths if hasattr(pair, "geojson_paths") else [pair.geojson_path]
    for p in geojson_paths:
        n = p.name.lower()
        if "поврежд" in n or "povr" in n or "damaged" in n:
            out.add("kurgany_povrezhdennye")
        elif "цел" in n or "tsel" in n:
            out.add("kurgany_tselye")
        elif "городищ" in n or "gorodish" in n:
            out.add("gorodishcha")
        elif "фортифик" in n or "fortif" in n:
            out.add("fortifikatsii")
        elif "архитект" in n or "arkhit" in n:
            out.add("arkhitektury")
    return out


def _split_indices(
    pairs: List[LiPair],
    n_val: int,
    n_test: int,
    seed: int,
    split_cfg: dict,
) -> Tuple[List[int], List[int], List[int]]:
    n = len(pairs)
    all_idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(all_idx)
    enabled = bool(split_cfg.get("enabled", True))
    if not enabled:
        val_idx = all_idx[:n_val]
        test_idx = all_idx[n_val : n_val + n_test]
        train_idx = all_idx[n_val + n_test :]
        return train_idx, val_idx, test_idx
    pair_cls = [_pair_classes(p) for p in pairs]
    freq: Dict[str, int] = {}
    for cls_set in pair_cls:
        for c in cls_set:
            freq[c] = freq.get(c, 0) + 1
    min_cfg = split_cfg.get("min_val_per_class", {})
    min_val_per_class = {str(k): int(v) for k, v in dict(min_cfg).items()}
    val_set: Set[int] = set()
    val_cls_count: Dict[str, int] = {}
    if n_val > 0:
        class_order = sorted(
            min_val_per_class.keys(),
            key=lambda c: (freq.get(c, 0), c),
        )
        for c in class_order:
            need = max(0, min_val_per_class.get(c, 0))
            if need == 0:
                continue
            candidates = [i for i in all_idx if c in pair_cls[i]]
            rng.shuffle(candidates)
            for i in candidates:
                if len(val_set) >= n_val:
                    break
                if i in val_set:
                    continue
                val_set.add(i)
                for cc in pair_cls[i]:
                    val_cls_count[cc] = val_cls_count.get(cc, 0) + 1
                if val_cls_count.get(c, 0) >= need:
                    break
        remain = [i for i in all_idx if i not in val_set]
        remain.sort(
            key=lambda i: -sum((n / max(1, freq.get(c, 1))) for c in pair_cls[i])
        )
        for i in remain:
            if len(val_set) >= n_val:
                break
            val_set.add(i)
    remain = [i for i in all_idx if i not in val_set]
    test_idx = remain[:n_test] if n_test > 0 else []
    train_idx = remain[n_test:]
    val_idx = sorted(val_set)
    return train_idx, val_idx, test_idx


def _build_weighted_sampler(
    train_pairs: List[LiPair],
    cfg: dict,
    seed: int,
) -> Optional[WeightedRandomSampler]:
    samp_cfg = cfg.get("data", {}).get("weighted_pair_sampling", {})
    if not bool(samp_cfg.get("enabled", False)):
        return None
    if not train_pairs:
        return None
    class_boosts: Dict[str, float] = {
        str(k): float(v) for k, v in dict(samp_cfg.get("class_boosts", {})).items()
    }
    default_boost = float(samp_cfg.get("default_boost", 1.0))
    pair_classes = [_pair_classes(p) for p in train_pairs]
    freq: Dict[str, int] = {}
    for cls_set in pair_classes:
        for c in cls_set:
            freq[c] = freq.get(c, 0) + 1
    n = len(train_pairs)
    weights: List[float] = []
    for cls_set in pair_classes:
        if not cls_set:
            weights.append(1.0)
            continue
        w = 0.0
        for c in cls_set:
            inv = n / max(1, freq.get(c, 1))
            boost = class_boosts.get(c, default_boost)
            w += inv * boost
        weights.append(max(w, 1e-6))
    w_t = torch.as_tensor(weights, dtype=torch.double)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return WeightedRandomSampler(
        weights=w_t,
        num_samples=len(weights),
        replacement=True,
        generator=gen,
    )


def _worker_init_fn(worker_id: int) -> None:
    wseed = torch.initial_seed() % (2**32)
    np.random.seed(wseed)
    random.seed(wseed)

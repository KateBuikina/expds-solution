"""
dataset.py (OPTIMIZED)
Patch-based dataset with cached masks for fast training.
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset
from augmentations import MagnetometryAugmenter
from preprocessing import MagnetometryPreprocessor
from rasterize import load_geojson_for_tif, rasterize_annotations

logger = logging.getLogger(__name__)


def _is_mag_training_raster(tif_path: Path) -> bool:
    if "maggr" in tif_path.stem.casefold():
        return True
    for parent in tif_path.parents:
        name = parent.name
        if name and "maggr" in name.casefold():
            return True
    return False


def _iter_geotiffs(root_dir: Path):
    for path in root_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.casefold() not in (".tif", ".tiff"):
            continue
        yield path


def _compute_patches(
    height: int,
    width: int,
    patch_size: int,
    overlap: int,
    stride: Optional[int] = None,
) -> List[Tuple[int, int, int, int]]:
    if stride is None:
        stride = max(1, patch_size - overlap)
    else:
        stride = max(1, int(stride))
    patches: List[Tuple[int, int, int, int]] = []
    row = 0
    while row < height:
        row_end = min(row + patch_size, height)
        row_start = max(0, row_end - patch_size)
        col = 0
        while col < width:
            col_end = min(col + patch_size, width)
            col_start = max(0, col_end - patch_size)
            patches.append((row_start, col_start, row_end, col_end))
            if col_end == width: break
            col += stride
        if row_end == height: break
        row += stride
    return patches


def _discover_samples(root_dir: Path) -> List[Dict]:
    samples: List[Dict] = []
    seen: set = set()
    tif_files: List[Path] = []
    for tif_path in _iter_geotiffs(root_dir):
        if not _is_mag_training_raster(tif_path):
            continue
        key = tif_path.resolve()
        if key in seen:
            continue
        seen.add(key)
        tif_files.append(tif_path)
    tif_files.sort(key=lambda p: str(p).casefold())
    if not tif_files:
        logger.warning("No MagGr-context .tif/.tiff files found under %s", root_dir)
    for tif_path in tif_files:
        geojson_paths = load_geojson_for_tif(tif_path, root_dir)
        samples.append({"tif_path": tif_path, "geojson_paths": geojson_paths, "parent_dir": tif_path.parent})
        logger.debug("Found sample: %s  annotations=%s", tif_path.name, list(geojson_paths.keys()))
    logger.info("Total rasters discovered: %d", len(samples))
    return samples


class MagnetometryDataset(Dataset):
    """Optimized patch-based dataset with cached masks."""

    def __init__(
        self,
        root_dir: Path,
        cfg: Dict,
        split: str = "train",
        train_indices: Optional[List[int]] = None,
        val_indices: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.split = split

        data_cfg = cfg.get("data", {})
        train_cfg = cfg.get("training", {})
        raster_cfg = cfg.get("rasterization", {})

        self.patch_size: int = int(train_cfg.get("patch_size", 512))
        self.overlap: int = int(train_cfg.get("patch_overlap", 64))
        self.class_mapping: Dict[str, int] = cfg["classes"]
        self.class_priority: List[str] = cfg.get("class_priority", list(self.class_mapping.keys()))
        self.finds_buffer: float = float(raster_cfg.get("finds_points_buffer_meters", 5.0))
        self.all_touched: bool = bool(raster_cfg.get("all_touched", False))

        self.preprocessor = MagnetometryPreprocessor(cfg.get("preprocessing", {}))

        aug_cfg = cfg.get("augmentations", {"enabled": False})
        if split == "train" and aug_cfg.get("enabled", True):
            seed = cfg.get("training", {}).get("seed", 42)
            self.augmenter: Optional[MagnetometryAugmenter] = MagnetometryAugmenter(aug_cfg, seed=seed)
        else:
            self.augmenter = None

        # Build sample index
        all_samples = _discover_samples(root_dir)
        if split == "train" and train_indices is not None:
            samples = [all_samples[i] for i in train_indices]
        elif split == "val" and val_indices is not None:
            samples = [all_samples[i] for i in val_indices]
        else:
            samples = all_samples

        self._mask_cache: Dict[Path, np.ndarray] = {}
        self._raster_info: Dict[Path, Dict] = {}
        self._rio_handles: Dict[Path, object] = {}

        for sample in samples:
            tif_path = sample["tif_path"]
            if tif_path not in self._mask_cache:
                try:
                    with rasterio.open(tif_path) as src:
                        self._raster_info[tif_path] = {"height": src.height, "width": src.width, "crs": src.crs, "transform": src.transform}
                    full_mask = rasterize_annotations(
                        tif_path=tif_path,
                        geojson_paths=sample["geojson_paths"],
                        class_mapping=self.class_mapping,
                        class_priority=self.class_priority,
                        finds_points_buffer_meters=self.finds_buffer,
                        all_touched=self.all_touched,
                    )
                    self._mask_cache[tif_path] = full_mask
                    logger.debug("Cached mask for %s: shape=%s", tif_path.name, full_mask.shape)
                except Exception as exc:
                    logger.warning("Failed to cache %s: %s", tif_path, exc)
                    self._mask_cache[tif_path] = None
                    self._raster_info[tif_path] = None

        # Expand samples into patches
        self._patch_index: List[Dict] = []
        for sample in samples:
            tif_path = sample["tif_path"]
            info = self._raster_info.get(tif_path)
            if info is None: continue
            h, w = info["height"], info["width"]
            ps_stride = train_cfg.get("patch_stride")
            stride_arg = int(ps_stride) if ps_stride is not None else None
            patches = _compute_patches(h, w, self.patch_size, self.overlap, stride=stride_arg)
            for patch in patches:
                self._patch_index.append({**sample, "patch": patch})

        logger.info("Dataset split='%s': %d patches from %d rasters", split, len(self._patch_index), len(samples))

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_rio_handles"] = {}
        return d

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._rio_handles = {}

    def _rio_open(self, tif_path: Path):
        key = tif_path.resolve()
        src = self._rio_handles.get(key)
        if src is None:
            src = rasterio.open(tif_path)
            self._rio_handles[key] = src
        return src

    def close_rasters(self) -> None:
        for src in self._rio_handles.values():
            try:
                src.close()
            except Exception:
                pass
        self._rio_handles.clear()

    def __del__(self):
        try:
            self.close_rasters()
        except Exception:
            pass

    def __len__(self) -> int:
        return len(self._patch_index)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        record = self._patch_index[idx]
        tif_path: Path = record["tif_path"]
        r0, c0, r1, c1 = record["patch"]

        # 🔑 Быстрое чтение патча из кэшированной маски
        mask_patch = self._mask_cache.get(tif_path)
        if mask_patch is not None:
            mask_patch = mask_patch[r0:r1, c0:c1].copy()
        else:
            mask_patch = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)

        # 🔑 Чтение только нужного окна из TIFF
        try:
            src = self._rio_open(tif_path)
            window = rasterio.windows.Window(col_off=c0, row_off=r0, width=(c1 - c0), height=(r1 - r0))
            raw = src.read(1, window=window, out_shape=(r1 - r0, c1 - c0)).astype(np.float32)
        except Exception as exc:
            logger.error("Error reading %s patch %s: %s", tif_path, record["patch"], exc)
            raw = np.zeros((r1 - r0, c1 - c0), dtype=np.float32)

        # Pad edge patches if needed
        ph, pw = r1 - r0, c1 - c0
        if ph < self.patch_size or pw < self.patch_size:
            padded_raw = np.zeros((self.patch_size, self.patch_size), dtype=np.float32)
            padded_mask = np.zeros((self.patch_size, self.patch_size), dtype=np.uint8)
            padded_raw[:ph, :pw] = raw
            padded_mask[:ph, :pw] = mask_patch
            raw, mask_patch = padded_raw, padded_mask

        # Preprocessing
        image = self.preprocessor(raw)  # (1, H, W) float32

        # Augmentation (train only)
        if self.augmenter is not None:
            image, mask_patch = self.augmenter(image, mask_patch)

        # Convert to tensors
        image_tensor = torch.from_numpy(image).float()
        mask_tensor = torch.from_numpy(mask_patch).long()

        return image_tensor, mask_tensor


def build_datasets(cfg: Dict) -> Tuple["MagnetometryDataset", "MagnetometryDataset"]:
    import random
    root_dir = Path(cfg["data"]["root_dir"])
    val_split = float(cfg["training"].get("val_split", 0.2))
    seed = int(cfg["training"].get("seed", 42))

    all_samples = _discover_samples(root_dir)
    n = len(all_samples)
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    n_val = max(1, int(n * val_split))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    logger.info("Split: %d train rasters, %d val rasters (%.0f%% val)", len(train_indices), len(val_indices), val_split * 100)

    train_ds = MagnetometryDataset(root_dir, cfg, split="train", train_indices=train_indices)
    val_ds = MagnetometryDataset(root_dir, cfg, split="val", val_indices=val_indices)
    return train_ds, val_ds
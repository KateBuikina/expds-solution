from __future__ import annotations

from typing import Dict

import numpy as np


def percentile_clip(array: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    lo_val, hi_val = np.nanpercentile(array, (low, high))
    return np.clip(array, lo_val, hi_val)


def zscore_normalize(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = np.nanmean(array)
    std = np.nanstd(array)
    return (array - mean) / (std + eps)


def preprocess_mag_patch(array_hw: np.ndarray, prep_cfg: Dict) -> np.ndarray:
    arr = array_hw.astype(np.float32)
    if arr.ndim == 3:
        arr = arr.squeeze(0)
    if not np.isfinite(arr).all():
        finite_mean = np.nanmean(arr)
        arr = np.where(np.isfinite(arr), arr, finite_mean)
    pc = prep_cfg.get("percentile_clip", {})
    arr = percentile_clip(arr, low=float(pc.get("low", 1.0)), high=float(pc.get("high", 99.0)))
    if prep_cfg.get("zscore", True):
        arr = zscore_normalize(arr)
    return arr[np.newaxis, :, :].astype(np.float32)

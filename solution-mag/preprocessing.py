"""
preprocessing.py
================
Signal-aware preprocessing for magnetometry raster data.

Design principles
-----------------
* Magnetometry data is **not RGB**: single-channel float32 with noise and
  outliers.  Standard ImageNet normalisation is wrong here.
* Percentile clipping removes hard outliers before statistics.
* Z-score normalisation standardises the distribution.
* Optional anomaly enhancement amplifies weak magnetic anomalies that carry
  archaeological information.
* All operations preserve spatial geometry (no resizing / resampling).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, laplace

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual transforms
# ---------------------------------------------------------------------------


def percentile_clip(
    array: np.ndarray,
    low: float = 1.0,
    high: float = 99.0,
) -> np.ndarray:
    """Clip values to the [*low*, *high*] percentile range.

    Parameters
    ----------
    array:
        Input 2-D array ``(H, W)``.
    low:
        Lower percentile (0–100).
    high:
        Upper percentile (0–100).

    Returns
    -------
    np.ndarray
        Clipped array, same shape as input.
    """
    lo_val, hi_val = np.nanpercentile(array, (low, high))
    clipped = np.clip(array, lo_val, hi_val)
    logger.debug("Percentile clip: [%.4f, %.4f]", lo_val, hi_val)
    return clipped


def zscore_normalize(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score normalise an array.

    Parameters
    ----------
    array:
        Input array (any shape).
    eps:
        Small value to avoid division by zero.

    Returns
    -------
    np.ndarray
        Normalised array with zero mean and unit std.
    """
    mean = np.nanmean(array)
    std = np.nanstd(array)
    normalised = (array - mean) / (std + eps)
    logger.debug("Z-score: mean=%.4f std=%.4f", mean, std)
    return normalised


def enhance_anomalies_laplacian(
    array: np.ndarray,
    weight: float = 0.3,
) -> np.ndarray:
    """Enhance weak magnetic anomalies using Laplacian (edge sharpening).

    The Laplacian highlights local curvature — areas where the magnetic
    gradient changes sharply, which corresponds to subsurface structures.

    Parameters
    ----------
    array:
        Z-score normalised 2-D array ``(H, W)``.
    weight:
        Blending weight: ``out = (1 - weight) * array + weight * enhanced``.

    Returns
    -------
    np.ndarray
        Enhanced array, same shape.
    """
    lap = laplace(array.astype(np.float32))
    # Normalise Laplacian to same scale as input
    lap_std = np.std(lap)
    if lap_std > 1e-8:
        lap = lap / lap_std * np.std(array)
    return (1.0 - weight) * array + weight * lap


def enhance_anomalies_highpass(
    array: np.ndarray,
    sigma: float = 3.0,
    weight: float = 0.3,
) -> np.ndarray:
    """Enhance weak magnetic anomalies using a Gaussian high-pass filter.

    Subtracts the low-frequency background (Gaussian blur) to expose
    short-wavelength anomalies caused by near-surface structures.

    Parameters
    ----------
    array:
        Z-score normalised 2-D array ``(H, W)``.
    sigma:
        Gaussian blur radius (pixels).
    weight:
        Blending weight.

    Returns
    -------
    np.ndarray
        Enhanced array, same shape.
    """
    low_freq = gaussian_filter(array.astype(np.float32), sigma=sigma)
    high_freq = array - low_freq
    return (1.0 - weight) * array + weight * high_freq


def apply_gaussian_smoothing(array: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Apply Gaussian smoothing to reduce high-frequency noise.

    Parameters
    ----------
    array:
        Input 2-D array ``(H, W)``.
    sigma:
        Gaussian standard deviation in pixels.

    Returns
    -------
    np.ndarray
        Smoothed array.
    """
    return gaussian_filter(array.astype(np.float32), sigma=sigma)


def add_channel_dim(array: np.ndarray) -> np.ndarray:
    """Convert ``(H, W)`` to ``(1, H, W)``.

    Parameters
    ----------
    array:
        2-D array.

    Returns
    -------
    np.ndarray
        3-D array with a leading channel dimension.
    """
    if array.ndim == 2:
        return array[np.newaxis, :, :]
    if array.ndim == 3 and array.shape[0] == 1:
        return array
    raise ValueError(f"Unexpected array shape: {array.shape}")


# ---------------------------------------------------------------------------
# Composed pipeline
# ---------------------------------------------------------------------------


class MagnetometryPreprocessor:
    """Stateless preprocessing pipeline for magnetometry data.

    Parameters
    ----------
    cfg:
        ``preprocessing`` block from ``config.yaml`` (as a dict).

    Examples
    --------
    >>> prep = MagnetometryPreprocessor(cfg["preprocessing"])
    >>> tensor = prep(raw_array)  # shape (1, H, W), float32
    """

    def __init__(self, cfg: Dict) -> None:
        self.cfg = cfg

    def __call__(self, array: np.ndarray) -> np.ndarray:
        """Run the full preprocessing pipeline.

        Parameters
        ----------
        array:
            Raw magnetometry data, shape ``(H, W)`` or ``(1, H, W)``.

        Returns
        -------
        np.ndarray
            Preprocessed float32 array, shape ``(1, H, W)``.
        """
        # Flatten to 2-D for processing
        if array.ndim == 3:
            array = array.squeeze(0)
        array = array.astype(np.float32)

        # Replace NaN/Inf with local mean or zero
        if not np.isfinite(array).all():
            finite_mean = np.nanmean(array)
            array = np.where(np.isfinite(array), array, finite_mean)

        # 1. Percentile clipping
        pc_cfg = self.cfg.get("percentile_clip", {})
        array = percentile_clip(
            array,
            low=float(pc_cfg.get("low", 1.0)),
            high=float(pc_cfg.get("high", 99.0)),
        )

        # 2. Optional Gaussian smoothing (pre-normalisation denoising)
        gs_cfg = self.cfg.get("gaussian_smoothing", {})
        if gs_cfg.get("enabled", False):
            array = apply_gaussian_smoothing(array, sigma=float(gs_cfg.get("sigma", 1.0)))

        # 3. Z-score normalisation
        if self.cfg.get("zscore", True):
            array = zscore_normalize(array)

        # 4. Anomaly enhancement
        ae_cfg = self.cfg.get("anomaly_enhancement", {})
        if ae_cfg.get("enabled", False):
            method = ae_cfg.get("method", "laplacian")
            weight = float(ae_cfg.get("weight", 0.3))
            if method == "laplacian":
                array = enhance_anomalies_laplacian(array, weight=weight)
            elif method == "highpass":
                sigma = float(ae_cfg.get("highpass_sigma", 3.0))
                array = enhance_anomalies_highpass(array, sigma=sigma, weight=weight)
            else:
                logger.warning("Unknown anomaly enhancement method '%s' — skipping", method)

        # 5. Add channel dimension (H, W) → (1, H, W)
        array = add_channel_dim(array)

        return array.astype(np.float32)

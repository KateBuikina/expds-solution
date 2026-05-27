"""
augmentations.py
================
Geospatially safe augmentations for magnetometry segmentation.

Rules
-----
* Only **rigid** transforms — no stretching, shearing, or elastic deformation
  that would distort the physical relationship between anomalies and structures.
* Image and mask are **always transformed together** to keep alignment.
* Noise is applied only to the image, not the mask.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Functional transforms (image + mask pairs)
# ---------------------------------------------------------------------------


def random_flip_horizontal(
    image: np.ndarray,
    mask: np.ndarray,
    p: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flip image and mask horizontally with probability *p*.

    Parameters
    ----------
    image:
        Float32 array ``(1, H, W)``.
    mask:
        Integer array ``(H, W)``.
    p:
        Flip probability.
    rng:
        NumPy random generator (for reproducibility).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (image, mask) — possibly flipped.
    """
    rng = rng or np.random.default_rng()
    if rng.random() < p:
        image = np.flip(image, axis=2).copy()
        mask = np.flip(mask, axis=1).copy()
    return image, mask


def random_flip_vertical(
    image: np.ndarray,
    mask: np.ndarray,
    p: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flip image and mask vertically with probability *p*.

    Parameters
    ----------
    image:
        Float32 array ``(1, H, W)``.
    mask:
        Integer array ``(H, W)``.
    p:
        Flip probability.
    rng:
        NumPy random generator.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (image, mask) — possibly flipped.
    """
    rng = rng or np.random.default_rng()
    if rng.random() < p:
        image = np.flip(image, axis=1).copy()
        mask = np.flip(mask, axis=0).copy()
    return image, mask


def random_rotate90(
    image: np.ndarray,
    mask: np.ndarray,
    p: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate image and mask by a random multiple of 90° with probability *p*.

    Parameters
    ----------
    image:
        Float32 array ``(1, H, W)``.
    mask:
        Integer array ``(H, W)``.
    p:
        Rotation probability.
    rng:
        NumPy random generator.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (image, mask) — possibly rotated.
    """
    rng = rng or np.random.default_rng()
    if rng.random() < p:
        k = int(rng.integers(1, 4))  # 1, 2, or 3 quarter-turns
        # image: (1, H, W) → rotate spatial dims
        image = np.rot90(image, k=k, axes=(1, 2)).copy()
        mask = np.rot90(mask, k=k, axes=(0, 1)).copy()
    return image, mask


def add_gaussian_noise(
    image: np.ndarray,
    std: float = 0.02,
    p: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Add zero-mean Gaussian noise to the image.

    Noise is calibrated relative to the image's own standard deviation so it
    degrades signal consistently regardless of absolute amplitude.

    Parameters
    ----------
    image:
        Float32 array ``(1, H, W)``.
    std:
        Noise standard deviation as a fraction of image std.
    p:
        Application probability.
    rng:
        NumPy random generator.

    Returns
    -------
    np.ndarray
        Noisy image, same shape.
    """
    rng = rng or np.random.default_rng()
    if rng.random() < p:
        scale = float(np.std(image)) * std
        noise = rng.standard_normal(image.shape).astype(np.float32) * scale
        image = image + noise
    return image


# ---------------------------------------------------------------------------
# Composed augmenter
# ---------------------------------------------------------------------------


class MagnetometryAugmenter:
    """Applies a chain of geospatially safe augmentations to (image, mask) pairs.

    Parameters
    ----------
    cfg:
        ``augmentations`` block from ``config.yaml`` (as a dict).
    seed:
        Optional random seed for reproducibility.

    Examples
    --------
    >>> aug = MagnetometryAugmenter(cfg["augmentations"], seed=42)
    >>> image_aug, mask_aug = aug(image, mask)
    """

    def __init__(self, cfg: Dict, seed: Optional[int] = None) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    def __call__(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply augmentations to an (image, mask) pair.

        Parameters
        ----------
        image:
            Preprocessed magnetometry array ``(1, H, W)``, float32.
        mask:
            Class-index mask ``(H, W)``, uint8.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Augmented ``(image, mask)``.
        """
        if not self.cfg.get("enabled", True):
            return image, mask

        # Horizontal flip
        if self.cfg.get("flip_horizontal", True):
            image, mask = random_flip_horizontal(image, mask, p=0.5, rng=self.rng)

        # Vertical flip
        if self.cfg.get("flip_vertical", True):
            image, mask = random_flip_vertical(image, mask, p=0.5, rng=self.rng)

        # Rotate ±90 / 180 / 270
        if self.cfg.get("rotate_90", True):
            image, mask = random_rotate90(image, mask, p=0.5, rng=self.rng)

        # Gaussian noise (image only)
        noise_cfg = self.cfg.get("gaussian_noise", {})
        if noise_cfg.get("enabled", True):
            image = add_gaussian_noise(
                image,
                std=float(noise_cfg.get("std", 0.02)),
                p=0.5,
                rng=self.rng,
            )

        return image, mask

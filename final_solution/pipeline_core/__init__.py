from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

import numpy as np
import rasterio


@dataclass
class ChunkPayload:
    array: np.ndarray
    chunk_id: str
    transform: rasterio.Affine
    bbox_3857: Tuple[float, float, float, float]
    modality: Optional[str] = None
    route_tag: Optional[str] = None
    region_name: str = ""
    source_relpath: str = ""
    confidence: float = 0.0
    model_path: Optional[str] = None
    skip: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

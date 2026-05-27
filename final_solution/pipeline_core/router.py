from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Generator, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from pipeline_core import ChunkPayload

logger = logging.getLogger(__name__)


class ThresholdsConfig(BaseModel):
    rule_confidence_min: float = 0.85
    classifier_timeout_sec: float = 2.0


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chunk_size: int = 512
    batch_size: int = 1
    overlap_pixels: int = 64
    classifier_weights: str = "models/classifier_mobilenet_v3_small.pt"
    classifier_arch: Optional[str] = None
    use_classifier: bool = False
    classifier_timeout_sec: int = 2
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    dispatch_table: Dict[str, Optional[str]] = Field(default_factory=dict)
    config_paths: Dict[str, str] = Field(default_factory=dict)
    paths: Dict[str, str] = Field(default_factory=dict)
    inference: Dict[str, Any] = Field(default_factory=dict)
    las_max_grid_cells: int = 10_000_000
    las_resample_soft_cap_m: float = 2.0
    overlap_ratio_orto: float = 0.10


CLASSIFIER_TO_KEY = {
    "magnetics": "magnetics",
    "lidar": "lidar_la",
    "sat_aerial": "sat_aerial",
    "orthophoto": "orthophoto",
}


ROUTE_TO_KEY = {
    "mag": "magnetics",
    "las": "lidar_la",
    "li": "lidar_li",
    "sat": "sat_aerial",
    "orto": "orthophoto",
}

DISPATCH_KEY_TO_ROUTE_TAG = {
    "magnetics": "mag",
    "lidar_la": "las",
    "lidar_li": "li",
    "sat_aerial": "sat",
    "orthophoto": "orto",
}


def load_pipeline_config(path: str) -> PipelineConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return PipelineConfig.model_validate(raw)


def resolve_dispatch_key(route_tag: Optional[str], modality: Optional[str]) -> Optional[str]:
    if route_tag and route_tag in ROUTE_TO_KEY:
        return ROUTE_TO_KEY[route_tag]
    if modality:
        return CLASSIFIER_TO_KEY.get(modality)
    return None


def route_tag_from_modality(modality: Optional[str]) -> Optional[str]:
    if not modality:
        return None
    key = resolve_dispatch_key(None, modality)
    if key is None:
        return None
    return DISPATCH_KEY_TO_ROUTE_TAG.get(key)


def run_router(
    payloads: Generator[ChunkPayload, None, None],
    cfg: PipelineConfig,
    root: Optional[Path] = None,
) -> Generator[ChunkPayload, None, None]:
    skip_modalities = {"noise", "unknown"}
    for payload in payloads:
        if payload.skip:
            yield payload
            continue
        if payload.modality in skip_modalities:
            payload.skip = True
            yield payload
            continue
        key = resolve_dispatch_key(payload.route_tag, payload.modality)
        if key is None:
            payload.skip = True
            yield payload
            continue
        mp = cfg.dispatch_table.get(key)
        if not mp:
            payload.skip = True
            yield payload
            continue
        resolved = Path(mp)
        if not resolved.is_absolute() and root is not None:
            resolved = (root / mp).resolve()
        else:
            resolved = resolved.resolve()
        if not resolved.is_file():
            logger.warning("Нет весов %s", resolved)
            payload.skip = True
        else:
            payload.model_path = str(resolved)
        yield payload

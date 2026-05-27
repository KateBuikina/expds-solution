from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Dict, Generator, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from pipeline_core import ChunkPayload

logger = logging.getLogger(__name__)

_CLASSIFIER_CACHE: Dict[Tuple[str, str], nn.Module] = {}

NN_CLASSES = [
    "magnetics",
    "lidar",
    "sat_aerial",
    "orthophoto",
    "noise",
    "unknown",
]
RULE_CONF = 0.85


def _apply_rules(arr: np.ndarray) -> Tuple[str, float]:
    c, h, w = arr.shape
    valid_mask = ~np.isnan(arr) & (arr != 0)
    total = c * h * w
    zero_nan_ratio = 1.0 - (np.count_nonzero(valid_mask) / max(total, 1))
    std_val = float(np.nanstd(arr))
    if zero_nan_ratio > 0.95:
        return "noise", 0.98
    if c in (1, 2) and std_val < 0.08:
        return "magnetics", 0.92
    if c in (3, 4) and std_val < 0.15:
        return "lidar", 0.89
    if c == 3 and std_val > 0.30:
        return "sat_aerial", 0.88
    if c == 3 and 0.10 <= std_val <= 0.30:
        return "orthophoto", 0.87
    return "unknown", 0.50


def build_classifier_model(arch: str, num_classes: int = len(NN_CLASSES)) -> nn.Module:
    a = arch.strip().lower().replace("-", "_")
    if a in ("mobilenet_v3_small", "mobilenet"):
        from torchvision.models import mobilenet_v3_small

        m = mobilenet_v3_small(weights=None)
        inf = m.classifier[3].in_features
        m.classifier[3] = nn.Linear(inf, num_classes)
        return m
    if a in ("shufflenet_v2_x0_5", "shufflenet", "shuffle"):
        from torchvision.models import shufflenet_v2_x0_5

        m = shufflenet_v2_x0_5(weights=None)
        inf = m.fc.in_features
        m.fc = nn.Linear(inf, num_classes)
        return m
    raise ValueError(f"unknown classifier arch: {arch!r}")


def _guess_arch_from_state(state: dict) -> str:
    keys = set(state.keys())
    if "classifier.3.weight" in keys:
        return "mobilenet_v3_small"
    if "fc.weight" in keys:
        return "shufflenet_v2_x0_5"
    if any(isinstance(k, str) and k.startswith("features.") for k in keys):
        return "mobilenet_v3_small"
    if any(isinstance(k, str) and "stage" in k for k in keys):
        return "shufflenet_v2_x0_5"
    return "mobilenet_v3_small"


def load_classifier_checkpoint(path: str, arch_hint: Optional[str] = None) -> Tuple[str, dict]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    embedded: Optional[str] = None
    if isinstance(raw, dict) and "state_dict" in raw:
        state = raw["state_dict"]
        embedded = raw.get("arch")
        if isinstance(embedded, str):
            embedded = embedded.strip()
    else:
        state = raw
    arch = embedded or _guess_arch_from_state(state) or arch_hint
    return str(arch), state


def _load_classifier_model(path: str, arch: Optional[str] = None) -> nn.Module:
    arch_res, state = load_classifier_checkpoint(path, arch)
    model = build_classifier_model(arch_res, len(NN_CLASSES))
    try:
        model.load_state_dict(state, strict=True)
    except Exception as e:
        logger.warning("Веса классификатора не загружены %s: %s", path, e)
    model.eval()
    return model


def get_classifier_model(weights_path: str, arch: Optional[str], device: torch.device) -> nn.Module:
    key = (str(Path(weights_path).resolve()), (arch or "").strip())
    if key not in _CLASSIFIER_CACHE:
        logger.info("Loading classifier weights: %s", Path(weights_path).name)
        _CLASSIFIER_CACHE[key] = _load_classifier_model(weights_path, arch=arch)
    m = _CLASSIFIER_CACHE[key]
    return m.to(device)


def _nn_forward(
    model: nn.Module,
    arr: np.ndarray,
    device: torch.device,
) -> Tuple[str, float]:
    inp = torch.tensor(arr, dtype=torch.float32, device=device)
    if inp.shape[0] != 3:
        if inp.shape[0] >= 3:
            inp = inp[:3]
        else:
            inp = inp.repeat(3, 1, 1)[:3]
    inp = F.interpolate(inp.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)
    with torch.inference_mode():
        inp = inp.half()
        out = model(inp)
        probs = F.softmax(out.float(), dim=1)
        conf, idx = probs.max(dim=1)
        return NN_CLASSES[int(idx.item())], float(conf.item())


def run_classifier_stream(
    payloads: Generator[ChunkPayload, None, None],
    weights_path: str,
    timeout_sec: int,
    device: torch.device,
    classifier_arch: Optional[str] = None,
) -> Generator[ChunkPayload, None, None]:
    model = get_classifier_model(weights_path, classifier_arch, device)
    for payload in payloads:
        if payload.skip:
            yield payload
            continue
        if payload.array.size == 0 or np.all(np.isnan(payload.array)):
            payload.skip = True
            yield payload
            continue
        mod, conf = _apply_rules(payload.array)
        if conf >= RULE_CONF:
            payload.modality = mod
            payload.confidence = conf
        else:
            try:
                with ThreadPoolExecutor(max_workers=1) as ex:
                    fut = ex.submit(_nn_forward, model, payload.array, device)
                    mod, conf = fut.result(timeout=timeout_sec)
                payload.modality = mod
                payload.confidence = conf
            except FuturesTimeout:
                logger.warning("Таймаут классификатора %s", payload.chunk_id)
                payload.modality = "unknown"
                payload.confidence = 0.1
            except Exception as e:
                logger.warning("Ошибка классификатора %s: %s", payload.chunk_id, e)
                payload.skip = True
        yield payload

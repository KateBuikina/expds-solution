"""
Инференс семантической сегментации: окна с перекрытием, усреднение логитов,
постобработка (контуры, площадь, порог уверенности), вывод GeoJSON.

Запуск из ``solution_orto``::

    python inference/main.py <input_dir> <output_geojson>

Чтение растров — через ``rasterio``. VRAM: батчи окон.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.amp import autocast
import yaml
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _amp_context(use_amp: bool):
    if use_amp:
        return autocast("cuda", dtype=torch.float16)
    return nullcontext()

from train.compile_util import maybe_torch_compile
from train.loss import CLASS_ORDER
from train.model import NUM_CLASSES_FOREGROUND, NUM_CLASSES_TOTAL, build_model
from utils.vectorizer import (
    binary_mask_to_linestrings,
    binary_mask_to_polygons,
    build_feature_collection,
    linestring_to_feature,
    polygon_to_feature,
    write_geojson,
)


def _normalize_chw(chw: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(chw[:3].copy())
    if x.shape[0] < 3:
        pad = 3 - x.shape[0]
        x = torch.cat([x, x[-1:].repeat(pad, 1, 1)], dim=0)
    x = x.float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype).view(3, 1, 1)
    return (x - mean) / std


def _offsets(dim: int, chunk: int, stride: int) -> List[int]:
    if dim <= chunk:
        return [0]
    out: List[int] = list(range(0, dim - chunk + 1, stride))
    last = dim - chunk
    if last not in out:
        out.append(last)
    return sorted(set(out))


def _read_window_padded(
    path: str,
    row_off: int,
    col_off: int,
    chunk: int,
) -> Tuple[np.ndarray, rasterio.Affine, Tuple[int, int, int, int]]:
    with rasterio.open(path) as src:
        h, w = src.height, src.width
        ch = min(chunk, h - row_off)
        cw = min(chunk, w - col_off)
        win = Window(col_off, row_off, cw, ch)
        arr = src.read(window=win, boundless=True, fill_value=0).astype(np.float32)
        if arr.max() > 1.5:
            arr = np.clip(arr, 0, 255)
        tf = window_transform(win, src.transform)
    if arr.shape[1] < chunk or arr.shape[2] < chunk:
        pad = np.zeros((arr.shape[0], chunk, chunk), dtype=np.float32)
        pad[:, : arr.shape[1], : arr.shape[2]] = arr
        arr = pad
    return arr, tf, (row_off, col_off, ch, cw)


def _load_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_temperature(calib_path: Path) -> float:
    if not calib_path.is_file():
        return 1.0
    with open(calib_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return float(data.get("temperature", 1.0))


def accumulate_file(
    path: str,
    model: torch.nn.Module,
    device: torch.device,
    chunk: int,
    overlap: float,
    batch_size: int,
    temperature: float,
    use_amp: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Полное изображение: накопление суммы логитов и счётчика окон (среднее = сумма/счётчик).
    Возвращает ``logits_sum`` (C,H,W) float32 и ``counts`` (H,W) float32.
    """
    with rasterio.open(path) as src:
        h, w = src.height, src.width
    stride = max(1, int(round(chunk * (1.0 - overlap))))
    rows = _offsets(h, chunk, stride)
    cols = _offsets(w, chunk, stride)
    win_list: List[Tuple[str, int, int, int]] = [(path, r, c, chunk) for r in rows for c in cols]
    logits_acc = np.zeros((NUM_CLASSES_TOTAL, h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    n = len(win_list)
    i = 0

    while i < n:
        batch = win_list[i : i + batch_size]
        tensors: List[torch.Tensor] = []
        meta: List[Tuple[int, int, int, int]] = []
        with ThreadPoolExecutor(max_workers=min(8, len(batch))) as ex:
            futures = [ex.submit(_read_window_padded, p[0], p[1], p[2], p[3]) for p in batch]
            for fut in futures:
                arr, _, (row_off, col_off, ch, cw) = fut.result()
                tensors.append(_normalize_chw(arr))
                meta.append((row_off, col_off, ch, cw))
        batch_t = torch.stack(tensors, dim=0).to(device, non_blocking=True)
        with torch.inference_mode(), _amp_context(use_amp):
            logits = model(batch_t)
            logits = F.interpolate(logits, size=(chunk, chunk), mode="bilinear", align_corners=False)
            logits = logits / float(temperature)
        logits_np = logits.float().cpu().numpy()
        for bi in range(logits_np.shape[0]):
            row_off, col_off, ch, cw = meta[bi]
            sl = logits_np[bi, :, :ch, :cw]
            logits_acc[:, row_off : row_off + ch, col_off : col_off + cw] += sl
            counts[row_off : row_off + ch, col_off : col_off + cw] += 1.0
        i += batch_size
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    counts = np.maximum(counts, 1e-6)
    logits_mean = logits_acc / counts.reshape(1, h, w)
    return logits_mean, counts


def _per_class_conf_thresholds(inf: Dict[str, Any]) -> Optional[np.ndarray]:
    lst = inf.get("per_class_confidence_min")
    if lst is None:
        return None
    if len(lst) != NUM_CLASSES_FOREGROUND:
        raise ValueError("per_class_confidence_min must have 5 entries")
    return np.array([float(x) for x in lst], dtype=np.float32)


def postprocess_to_features(
    logits: np.ndarray,
    transform: rasterio.Affine,
    conf_min: float,
    min_area_m2: float,
    region_name: str,
    conf_min_per_class: Optional[np.ndarray] = None,
    vectorize_as_polylines: bool = False,
    min_polyline_length_m: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """logits (C,H,W) → полигоны по классам с фильтрами."""
    t = torch.from_numpy(logits).unsqueeze(0)
    prob = F.softmax(t, dim=1).squeeze(0).numpy()
    fg = prob[:NUM_CLASSES_FOREGROUND]
    conf_map = fg.max(axis=0).astype(np.float32)
    cls_fg = np.argmax(fg, axis=0).astype(np.int32)
    if conf_min_per_class is None:
        thr = np.full(NUM_CLASSES_FOREGROUND, conf_min, dtype=np.float32)
    else:
        thr = np.asarray(conf_min_per_class, dtype=np.float32).reshape(-1)
        if thr.shape[0] != NUM_CLASSES_FOREGROUND:
            raise ValueError("conf_min_per_class must have shape (5,)")
    feats: List[Dict[str, Any]] = []
    min_line_m = (
        float(min_polyline_length_m)
        if min_polyline_length_m is not None
        else max(5.0, math.sqrt(max(float(min_area_m2), 0.0)))
    )
    for k in range(NUM_CLASSES_FOREGROUND):
        mask = (cls_fg == k) & (conf_map >= float(thr[k]))
        if mask.sum() == 0:
            continue
        if vectorize_as_polylines:
            lines = binary_mask_to_linestrings(
                mask.astype(np.uint8),
                transform,
                min_length_m=min_line_m,
                confidence_map=conf_map,
            )
            for line, conf in lines:
                feats.append(
                    linestring_to_feature(
                        line,
                        class_name=CLASS_ORDER[k],
                        region_name=region_name,
                        confidence=conf,
                    )
                )
            continue
        polys = binary_mask_to_polygons(
            mask.astype(np.uint8),
            transform,
            min_area_m2=min_area_m2,
            confidence_map=conf_map,
        )
        for poly, conf in polys:
            feats.append(
                polygon_to_feature(
                    poly,
                    class_name=CLASS_ORDER[k],
                    region_name=region_name,
                    confidence=conf,
                )
            )
    return feats


def run_inference(
    input_dir: Path,
    output_path: Path,
    config_path: Path,
) -> None:
    cfg = _load_config(config_path)
    inf = cfg.get("inference", {})
    paths_cfg = cfg.get("paths", {})
    chunk = int(inf.get("chunk_size", 512))
    overlap = float(inf.get("overlap", 0.12))
    batch_size = min(int(inf.get("batch_size", 4)), 8)
    conf_min = float(inf.get("confidence_min", 0.35))
    conf_per_class = _per_class_conf_thresholds(inf)
    min_area = float(inf.get("min_area_m2", 25.0))
    vectorize_as_polylines = bool(inf.get("vectorize_as_polylines", False))
    min_poly_len = inf.get("min_polyline_length_m")
    if min_poly_len is not None:
        min_poly_len = float(min_poly_len)
    weights_path = ROOT / str(paths_cfg.get("weights", "models/ortho_model.safetensors"))
    calib_path = ROOT / str(paths_cfg.get("calibration", "models/calibration.json"))
    temperature = _load_temperature(calib_path)
    if "classes" not in cfg:
        cfg["classes"] = {"num_classes": NUM_CLASSES_TOTAL}
    if "model" not in cfg:
        cfg["model"] = {"architecture": "unet", "encoder": "resnet34", "pretrained": False, "in_channels": 3}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model = build_model(cfg).to(device)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Нет весов: {weights_path}")
    tensors = load_file(str(weights_path))
    model.load_state_dict({k: v.float() for k, v in tensors.items()})
    model.eval()
    if use_amp:
        model = maybe_torch_compile(model)

    tifs = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in (".tif", ".tiff")])
    if not tifs:
        raise FileNotFoundError(f"Нет .tif в {input_dir}")

    all_features: List[Dict[str, Any]] = []
    for tif_path in tifs:
        region_name = tif_path.stem
        with rasterio.open(tif_path) as src:
            transform = src.transform
        logits, _ = accumulate_file(
            str(tif_path),
            model,
            device,
            chunk,
            overlap,
            batch_size,
            temperature,
            use_amp,
        )
        feats = postprocess_to_features(
            logits,
            transform,
            conf_min=conf_min,
            min_area_m2=min_area,
            region_name=region_name,
            conf_min_per_class=conf_per_class,
            vectorize_as_polylines=vectorize_as_polylines,
            min_polyline_length_m=min_poly_len,
        )
        all_features.extend(feats)

    collection = build_feature_collection(all_features)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_geojson(str(output_path), collection)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Инференс семантической сегментации орто")
    p.add_argument("input_dir", type=str, help="Каталог с валидационными .tif")
    p.add_argument("output_geojson", type=str, help="Путь к выходному GeoJSON")
    p.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "pipeline.yaml"),
        help="YAML с порогами и путями к весам",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_inference(Path(args.input_dir), Path(args.output_geojson), Path(args.config))


if __name__ == "__main__":
    main()

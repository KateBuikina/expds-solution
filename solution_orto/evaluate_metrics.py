# -*- coding: utf-8 -*-
"""
Оценка семантической модели по регламенту: Weighted Expert F1, soft-matching, greedy one-to-one,
вспомогательные метрики (Soft Recall, Center Deviation, FP Ratio).

Вход: каталоги с парами ``*.tif`` (орто + растровая разметка), как при обучении.
Конфиг и веса: ``configs/pipeline.yaml``, ``models/ortho_model.safetensors``, ``models/calibration.json``.

Запуск из ``solution_orto``::

    python evaluate_metrics.py --img-dir data_expds_prepared/val/images --label-dir data_expds_prepared/val/labels
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import rasterio
import torch
from safetensors.torch import load_file
from shapely.geometry import shape as shapely_shape
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.main import (
    accumulate_file,
    postprocess_to_features,
    _load_config,
    _load_temperature,
)
from train.compile_util import maybe_torch_compile
from train.dataset import IGNORE_INDEX, collect_pairs
from train.model import NUM_CLASSES_FOREGROUND, NUM_CLASSES_TOTAL, build_model
from utils.metric import InstanceAnnotation, compute_full_report
from utils.vectorizer import CLASS_ORDER, binary_mask_to_polygons


def _dict_features_to_instances(feats: List[Dict[str, Any]]) -> List[InstanceAnnotation]:
    out: List[InstanceAnnotation] = []
    for f in feats:
        geom = shapely_shape(f["geometry"])
        if geom.is_empty:
            continue
        if geom.geom_type == "Polygon":
            poly = geom
        elif geom.geom_type == "MultiPolygon":
            poly = max(geom.geoms, key=lambda p: p.area)
        else:
            continue
        p = f["properties"]
        out.append(
            InstanceAnnotation(
                class_name=p["class_name"],
                polygon=poly,
                confidence=float(p["confidence"]),
                region_name=str(p.get("region_name", "")),
            )
        )
    return out


def _label_raster_has_object_pixels(label_path: Path) -> bool:
    with rasterio.open(label_path) as src:
        for _, win in src.block_windows(1):
            blk = src.read(1, window=win)
            if np.any((blk < NUM_CLASSES_FOREGROUND) & (blk != IGNORE_INDEX)):
                return True
    return False


def _label_raster_to_gt(
    label_path: Path,
    min_area_m2: float,
    region_name: str,
) -> List[InstanceAnnotation]:
    with rasterio.open(label_path) as src:
        arr = src.read(1)
        transform = src.transform
    out: List[InstanceAnnotation] = []
    for k in range(NUM_CLASSES_FOREGROUND):
        mask = (arr == k).astype("uint8")
        polys = binary_mask_to_polygons(
            mask,
            transform,
            min_area_m2=min_area_m2,
            confidence_map=None,
        )
        for poly, _ in polys:
            out.append(
                InstanceAnnotation(
                    class_name=CLASS_ORDER[k],
                    polygon=poly,
                    confidence=1.0,
                    region_name=region_name,
                )
            )
    return out


def _diagnose_label_dirs(label_paths: List[Path]) -> Dict[str, Any]:
    with_fg: List[str] = []
    without_fg: List[str] = []
    for lp in label_paths:
        if _label_raster_has_object_pixels(lp):
            with_fg.append(lp.name)
        else:
            without_fg.append(lp.name)
    return {
        "files_with_object_pixels": len(with_fg),
        "files_background_only": len(without_fg),
        "sample_names_with_objects": with_fg[:5],
    }


def _resolve_conf_thresholds(
    inf: Dict[str, Any],
    conf_min: float,
    conf_min_per_class_cli: Optional[str],
) -> np.ndarray:
    if conf_min_per_class_cli:
        parts = [float(x.strip()) for x in conf_min_per_class_cli.split(",")]
        if len(parts) != NUM_CLASSES_FOREGROUND:
            raise SystemExit("--conf-min-per-class: нужно 5 чисел через запятую")
        return np.array(parts, dtype=np.float32)
    lst = inf.get("per_class_confidence_min")
    if lst is not None and len(lst) == NUM_CLASSES_FOREGROUND:
        return np.array([float(x) for x in lst], dtype=np.float32)
    return np.full(NUM_CLASSES_FOREGROUND, conf_min, dtype=np.float32)


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = _load_config(Path(args.config))
    inf = cfg.get("inference", {})
    paths_cfg = cfg.get("paths", {})
    chunk = int(inf.get("chunk_size", 512))
    overlap = float(inf.get("overlap", 0.12))
    batch_size = min(int(inf.get("batch_size", 4)), 8)
    conf_min = (
        float(args.conf_min)
        if args.conf_min is not None
        else float(inf.get("confidence_min", 0.35))
    )
    min_area = float(inf.get("min_area_m2", 25.0))
    gt_min_area = float(args.gt_min_area) if args.gt_min_area is not None else min_area
    pred_min_area = float(args.pred_min_area) if args.pred_min_area is not None else min_area
    iou_thr = float(inf.get("iou_match_threshold", 0.3))
    conf_thr = _resolve_conf_thresholds(
        inf,
        conf_min,
        getattr(args, "conf_min_per_class", None),
    )

    weights_path = ROOT / str(paths_cfg.get("weights", "models/ortho_model.safetensors"))
    calib_path = ROOT / str(paths_cfg.get("calibration", "models/calibration.json"))
    temperature = _load_temperature(calib_path)
    if "classes" not in cfg:
        cfg["classes"] = {"num_classes": NUM_CLASSES_TOTAL}
    if "model" not in cfg:
        cfg["model"] = {"architecture": "unet", "encoder": "resnet34", "pretrained": False, "in_channels": 3}

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"

    model = build_model(cfg).to(device)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Нет весов: {weights_path}")
    tensors = load_file(str(weights_path))
    model.load_state_dict({k: v.float() for k, v in tensors.items()})
    model.eval()
    if use_amp:
        model = maybe_torch_compile(model)

    pairs = collect_pairs(str(args.img_dir), str(args.label_dir))
    if not pairs:
        raise SystemExit("Нет пар изображение–метка в указанных каталогах.")

    preds_all: List[InstanceAnnotation] = []
    gt_all: List[InstanceAnnotation] = []

    for ip, lp in tqdm(pairs, desc="Сцены", unit="файл"):
        region = Path(ip).stem
        logits, _ = accumulate_file(
            ip,
            model,
            device,
            chunk,
            overlap,
            batch_size,
            temperature,
            use_amp,
        )
        with rasterio.open(ip) as src:
            transform = src.transform
        feats = postprocess_to_features(
            logits,
            transform,
            conf_min=conf_min,
            min_area_m2=pred_min_area,
            region_name=region,
            conf_min_per_class=conf_thr,
        )
        preds_all.extend(_dict_features_to_instances(feats))

        gt_all.extend(_label_raster_to_gt(Path(lp), gt_min_area, region))

    if len(gt_all) == 0:
        diag = _diagnose_label_dirs([Path(lp) for _, lp in pairs])
    else:
        diag = {"skipped_raster_scan": True, "reason": "ground_truth_instances > 0"}
    report = compute_full_report(
        preds_all,
        gt_all,
        iou_threshold=iou_thr,
    )
    report["num_scenes"] = len(pairs)
    report["num_pred_instances"] = len(preds_all)
    report["num_gt_instances"] = len(gt_all)
    report["temperature_used"] = temperature
    report["confidence_min_used"] = conf_min
    report["per_class_confidence_min_used"] = {
        CLASS_ORDER[i]: float(conf_thr[i]) for i in range(NUM_CLASSES_FOREGROUND)
    }
    report["gt_min_area_m2_used"] = gt_min_area
    report["pred_min_area_m2_used"] = pred_min_area
    report["label_raster_scan"] = diag

    fg_files = diag.get("files_with_object_pixels")
    if fg_files is not None:
        if fg_files == 0:
            report["warning"] = (
                "Во всех файлах меток нет пикселей классов 0–4 (только фон 5 и/или игнор 255). "
                "Типичная причина: нет растровой метки и не сработала растеризация GeoJSON из папки *разметка региона "
                "(run_train_expds.py), поэтому подставлена синтетическая маска «только фон». "
                "Пересоберите data_expds_prepared с --force-prepare после добавления разметки. "
                "Без объектов в GT взвешенный F1 и recall по регламенту здесь не информативны."
            )
            print(report["warning"], file=sys.stderr)
        elif len(gt_all) == 0 and fg_files > 0:
            report["warning"] = (
                "Пиксели объектов в метках есть, но после векторизации с gt_min_area_m2 не осталось полигонов. "
                "Понизьте порог (например --gt-min-area 0) или проверьте CRS/масштаб (площадь в м², EPSG:3857)."
            )
            print(report["warning"], file=sys.stderr)

    if len(preds_all) == 0 and len(gt_all) > 0:
        report["pred_debug_hint"] = (
            "Нет ни одного предсказанного экземпляра при ненулевом GT: попробуйте --conf-min 0, "
            "--pred-min-area 0; иначе усилите обучение / проверьте веса."
        )

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Метрики по регламенту (Weighted Expert F1 и др.)")
    ap.add_argument(
        "--img-dir",
        type=Path,
        default=ROOT / "data_expds_prepared" / "val" / "images",
        help="Каталог ортоизображений (.tif)",
    )
    ap.add_argument(
        "--label-dir",
        type=Path,
        default=ROOT / "data_expds_prepared" / "val" / "labels",
        help="Каталог растровых меток (те же имена стемов, что у орто)",
    )
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pipeline.yaml")
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Сохранить JSON-отчёт (опционально)",
    )
    ap.add_argument(
        "--conf-min",
        type=float,
        default=None,
        help="Порог уверенности для постобработки предсказаний (по умолчанию из configs/pipeline.yaml)",
    )
    ap.add_argument(
        "--conf-min-per-class",
        type=str,
        default=None,
        help="5 порогов через запятую (порядок CLASS_ORDER); иначе inference.per_class_confidence_min из YAML",
    )
    ap.add_argument(
        "--gt-min-area",
        type=float,
        default=None,
        help="Мин. площадь полигона GT в м² (по умолчанию как min_area_m2 из конфига)",
    )
    ap.add_argument(
        "--pred-min-area",
        type=float,
        default=None,
        help="Мин. площадь полигона предсказания в м² (по умолчанию как min_area_m2 из конфига)",
    )
    args = ap.parse_args()

    args.img_dir = args.img_dir.resolve()
    args.label_dir = args.label_dir.resolve()

    report = run_evaluation(args)
    text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Сохранено: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()

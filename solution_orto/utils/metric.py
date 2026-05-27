"""
Метрики валидации для орто-сегментации экземпляров (Приложение 4 регламента).

Реализованы:
- **Weighted Expert F1**: по классам F1 с последующим взвешиванием экспертными весами;
- **Soft-matching**: GT считается найденным, если IoU > порога *или* центроид предсказания
  попадает внутрь GT-полигона (EPSG:3857, метры);
- **Greedy one-to-one**: сопоставление в порядке убывания confidence;
- Вспомогательные показатели: Soft Recall, Center Deviation (м), FP Ratio.

Координаты и геометрия предполагаются в **EPSG:3857** (плоские метры), без онлайн-запросов.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, MutableSet, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.validation import make_valid


# Экспертные веса классов (Приложение 4). Фон в метрике не участвует.
EXPERT_CLASS_WEIGHTS: Dict[str, float] = {
    "kurgany_povrezhdennye": 0.278,
    "kurgany_tselye": 0.222,
    "gorodishcha": 0.167,
    "arkhitektury": 0.111,
    "fortifikatsii": 0.056,
}


@dataclass
class InstanceAnnotation:
    """
    Один экземпляр (GT или предсказание) для расчёта метрик.

    :param class_name: Имя класса из EXPERT_CLASS_WEIGHTS (без фона).
    :param polygon: Полигон в EPSG:3857.
    :param confidence: Уверенность [0, 1] (для GT обычно 1.0).
    :param region_name: Опциональная метка региона (для отчётов).
    """

    class_name: str
    polygon: Polygon
    confidence: float = 1.0
    region_name: str = ""

    def centroid_xy(self) -> Tuple[float, float]:
        """Центроид полигона (x, y) в метрах EPSG:3857."""
        c = self.polygon.centroid
        return float(c.x), float(c.y)


def _ensure_valid_polygon(poly: Polygon) -> Polygon:
    """
    Приводит полигон к валидной геометрии (для стабильного IoU и point-in-polygon).

    Невалидные полигоны исправляются через ``make_valid``; при полном провале — пустой полигон.
    """
    if poly.is_valid:
        return poly
    fixed = make_valid(poly)
    if isinstance(fixed, Polygon) and fixed.area > 0:
        return fixed
    if hasattr(fixed, "geoms"):
        polys = [g for g in fixed.geoms if isinstance(g, Polygon) and g.area > 0]
        if polys:
            return max(polys, key=lambda p: p.area)
    return Polygon()


def polygon_iou(a: Polygon, b: Polygon) -> float:
    """
    IoU двух полигонов. Пустые или невалидные пересечения дают 0.
    """
    if a.is_empty or b.is_empty:
        return 0.0
    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0
    union = a.union(b).area
    if union <= 0:
        return 0.0
    return float(inter / union)


def centroid_inside(pred_polygon: Polygon, gt_polygon: Polygon) -> bool:
    """
    True, если центроид **предсказания** лежит внутри GT-полигона (включая границу).

    Соответствует условию «центроид предсказания внутри GT-полигона» из регламента.
    """
    if pred_polygon.is_empty or gt_polygon.is_empty:
        return False
    c = pred_polygon.centroid
    return bool(gt_polygon.covers(Point(c.x, c.y)))


def soft_match(
    pred_poly: Polygon,
    gt_poly: Polygon,
    iou_threshold: float = 0.3,
) -> bool:
    """
    Soft-matching: пара считается совпавшей, если IoU > ``iou_threshold``
    **или** центроид предсказания попадает внутрь GT.
    """
    p = _ensure_valid_polygon(pred_poly)
    g = _ensure_valid_polygon(gt_poly)
    if p.is_empty or g.is_empty:
        return False
    if polygon_iou(p, g) > iou_threshold:
        return True
    return centroid_inside(p, g)


def _per_class_lists(
    items: Sequence[InstanceAnnotation],
) -> Dict[str, List[InstanceAnnotation]]:
    out: Dict[str, List[InstanceAnnotation]] = {k: [] for k in EXPERT_CLASS_WEIGHTS}
    for it in items:
        if it.class_name in out:
            out[it.class_name].append(it)
    return out


def greedy_match_one_to_one(
    predictions: Sequence[InstanceAnnotation],
    ground_truth: Sequence[InstanceAnnotation],
    iou_threshold: float = 0.3,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Жадное сопоставление предсказаний с GT **внутри одного класса**.

    Порядок: сортировка предсказаний по убыванию ``confidence``. Для каждого предсказания
    выбирается первый ещё не сопоставленный GT с ``soft_match`` True (one-to-one).

    :returns: (список пар (idx_pred, idx_gt), индексы FP-предсказаний, индексы пропущенных GT).
    """
    preds = list(predictions)
    gts = list(ground_truth)
    order = sorted(range(len(preds)), key=lambda i: preds[i].confidence, reverse=True)
    unmatched_gt: MutableSet[int] = set(range(len(gts)))
    pairs: List[Tuple[int, int]] = []
    matched_pred: MutableSet[int] = set()

    for pi in order:
        best_j: Optional[int] = None
        for j in list(unmatched_gt):
            if soft_match(preds[pi].polygon, gts[j].polygon, iou_threshold=iou_threshold):
                best_j = j
                break
        if best_j is not None:
            pairs.append((pi, best_j))
            unmatched_gt.discard(best_j)
            matched_pred.add(pi)

    fp_indices = [i for i in range(len(preds)) if i not in matched_pred]
    fn_indices = list(unmatched_gt)
    return pairs, fp_indices, fn_indices


def center_deviation_m(
    pred_poly: Polygon,
    gt_poly: Polygon,
) -> float:
    """
    Евклидово расстояние между центроидами предсказания и GT в **метрах** (EPSG:3857).
    """
    a = _ensure_valid_polygon(pred_poly).centroid
    b = _ensure_valid_polygon(gt_poly).centroid
    return float(np.hypot(a.x - b.x, a.y - b.y))


def compute_per_class_metrics(
    predictions: Sequence[InstanceAnnotation],
    ground_truth: Sequence[InstanceAnnotation],
    iou_threshold: float = 0.3,
) -> Dict[str, Dict[str, Any]]:
    """
    Считает TP/FP/FN, Precision, Recall, F1 и вспомогательные величины по каждому классу.

    TP определяется через ``greedy_match_one_to_one`` и ``soft_match``.
    """
    pred_by = _per_class_lists(predictions)
    gt_by = _per_class_lists(ground_truth)
    result: Dict[str, Dict[str, Any]] = {}

    for cls in EXPERT_CLASS_WEIGHTS:
        preds = pred_by[cls]
        gts = gt_by[cls]
        pairs, fp_idx, fn_idx = greedy_match_one_to_one(preds, gts, iou_threshold=iou_threshold)
        tp = len(pairs)
        fp = len(fp_idx)
        fn = len(fn_idx)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        center_dists: List[float] = []
        for pi, gi in pairs:
            center_dists.append(center_deviation_m(preds[pi].polygon, gts[gi].polygon))
        mean_center = float(np.mean(center_dists)) if center_dists else 0.0

        num_pred = len(preds)
        fp_ratio = fp / num_pred if num_pred > 0 else 0.0

        result[cls] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "soft_recall": rec,
            "mean_center_deviation_m": mean_center,
            "fp_ratio": fp_ratio,
            "num_predictions": num_pred,
            "num_gt": len(gts),
        }
    return result


def weighted_expert_f1(
    per_class: Mapping[str, Mapping[str, Any]],
    weights: Optional[Mapping[str, float]] = None,
) -> float:
    """
    Взвешенное F1: ``sum_c w_c * F1_c / sum_c w_c`` только по классам из ``weights``.
    """
    wmap = weights or EXPERT_CLASS_WEIGHTS
    num = 0.0
    den = 0.0
    for cls, w in wmap.items():
        if cls not in per_class:
            continue
        num += float(w) * float(per_class[cls]["f1"])
        den += float(w)
    if den <= 0:
        return 0.0
    return float(num / den)


def aggregate_auxiliary_metrics(
    per_class: Mapping[str, Mapping[str, Any]],
    weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """
    Взвешенные по экспертным весам средние: Soft Recall, Center Deviation, FP Ratio.
    """
    wmap = weights or EXPERT_CLASS_WEIGHTS
    num_r = num_d = num_f = 0.0
    den = 0.0
    for cls, w in wmap.items():
        if cls not in per_class:
            continue
        row = per_class[cls]
        ww = float(w)
        num_r += ww * float(row["soft_recall"])
        num_d += ww * float(row["mean_center_deviation_m"])
        num_f += ww * float(row["fp_ratio"])
        den += ww
    if den <= 0:
        return {
            "weighted_soft_recall": 0.0,
            "weighted_mean_center_deviation_m": 0.0,
            "weighted_fp_ratio": 0.0,
        }
    return {
        "weighted_soft_recall": float(num_r / den),
        "weighted_mean_center_deviation_m": float(num_d / den),
        "weighted_fp_ratio": float(num_f / den),
    }


def compute_full_report(
    predictions: Sequence[InstanceAnnotation],
    ground_truth: Sequence[InstanceAnnotation],
    iou_threshold: float = 0.3,
    weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """
    Полный отчёт: per-class таблица, ``weighted_expert_f1``, агрегаты по вспомогательным метрикам.

    Предназначено для валидации после **temperature scaling** (confidence должны быть уже откалиброваны).
    """
    per_class = compute_per_class_metrics(
        predictions, ground_truth, iou_threshold=iou_threshold
    )
    w = weights or EXPERT_CLASS_WEIGHTS
    agg = aggregate_auxiliary_metrics(per_class, weights=w)
    return {
        "iou_threshold": iou_threshold,
        "per_class": per_class,
        "weighted_expert_f1": weighted_expert_f1(per_class, weights=w),
        **agg,
    }


def temperature_scale_logits(logits: np.ndarray, temperature: float) -> np.ndarray:
    """
    Масштабирование логитов перед softmax: ``logits / T`` (калибровка confidence на валидации).

    :param logits: Массив произвольной формы с последней осью классов.
    :param temperature: T > 0; при T=1 изменений нет.
    """
    t = float(temperature)
    if t <= 0:
        raise ValueError("temperature must be positive")
    return logits / t


__all__ = [
    "EXPERT_CLASS_WEIGHTS",
    "InstanceAnnotation",
    "aggregate_auxiliary_metrics",
    "centroid_inside",
    "compute_full_report",
    "compute_per_class_metrics",
    "greedy_match_one_to_one",
    "polygon_iou",
    "soft_match",
    "temperature_scale_logits",
    "weighted_expert_f1",
    "center_deviation_m",
]

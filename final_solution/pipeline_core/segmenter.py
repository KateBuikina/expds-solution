from __future__ import annotations
import gc
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
import yaml
import rasterio
from rasterio.crs import CRS as RioCRS
from rasterio.transform import array_bounds, from_bounds
from rasterio.windows import Window
from rasterio.windows import transform as rio_window_transform
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from safetensors.torch import load_file
from pipeline_core.compile_util import maybe_torch_compile
from pipeline_core.mag_preproc import preprocess_mag_patch
from pipeline_core.mag_unet import build_model as build_mag_model
from pipeline_core.orto_segmentation import NUM_CLASSES_FOREGROUND, build_model as build_orto_model
from pipeline_core.router import ROUTE_TO_KEY
from pipeline_core.smp_segmentation import build_model as build_smp_model
from utils.las_grid import las_to_rio_crs, stream_points_to_grid
from utils.li_group import LiHillshadeGroup
from utils.scene_epsg import coerce_positive_epsg, resolve_li_src_epsg_for_warp
from utils.vectorizer import (
    CLASS_ORDER,
    binary_mask_to_linestrings,
    binary_mask_to_polygons,
    linestring_to_feature,
    polygon_to_feature,
)

# Потоковая безопасность для rasterio/numpy внутри контейнера
os.environ["GDAL_NUM_THREADS"] = "1"
os.environ["PROJ_NUM_THREADS"] = "1"

logger = logging.getLogger(__name__)

_MODEL_CACHE: Dict[Tuple[str, str], Tuple[torch.nn.Module, dict]] = {}

_ROUTE_CLASS_SUFFIX = {"mag": "Mag", "las": "Las", "li": "Li", "sat": "Sat", "orto": "Orto"}


def _qualified_class_name(base: str, route_tag: str) -> str:
    suf = _ROUTE_CLASS_SUFFIX.get(route_tag)
    if suf is None:
        return base
    return f"{base}_{suf}"


def _deadline_hit(t_deadline: Optional[float]) -> bool:
    return t_deadline is not None and time.monotonic() >= t_deadline


def _suppress_small_components_before_polygonize(
    m: np.ndarray,
    transform: rasterio.Affine,
    min_area_m2: float,
    *,
    morph_open_iterations: Optional[int] = None,
) -> np.ndarray:
    if m.max() == 0:
        return m
    try:
        import cv2
    except ImportError:
        return m
    px_area = abs(float(transform[0]) * float(transform[4]))
    if morph_open_iterations is None:
        try:
            open_it = int(os.environ.get("MASK_VECTOR_OPEN_ITERATIONS", "0"))
        except ValueError:
            open_it = 0
    else:
        open_it = int(morph_open_iterations)
    open_it = max(0, min(open_it, 5))
    if open_it > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        m2 = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=open_it)
    else:
        m2 = m
    if m2.max() == 0:
        return m2
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m2, connectivity=8)
    if num <= 1:
        return m2
    areas_px = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    areas_m2 = areas_px * px_area
    keep_ids = np.flatnonzero(areas_m2 >= float(min_area_m2)) + 1
    if keep_ids.size == 0:
        return np.zeros_like(m2)
    sel = np.isin(labels, keep_ids)
    return sel.astype(np.uint8)


def _scale_affine_resolution(transform: rasterio.Affine, factor: float) -> rasterio.Affine:
    return rasterio.Affine(
        transform.a * factor,
        transform.b * factor,
        transform.c,
        transform.d * factor,
        transform.e * factor,
        transform.f,
    )


def _try_epsg_from_li_anchor(src: rasterio.io.DatasetReader) -> Optional[int]:
    try:
        if src.crs is not None:
            e = src.crs.to_epsg()
            if e is not None:
                return int(e)
    except Exception:
        pass
    wanted = frozenset(
        {"EPSG", "EPSG_CODE", "AUTHORITY_CODE", "SRS_EPSG", "PROJECTED_CS_EPSG"}
    )
    for ns in ("", "GDAL", "TIFF"):
        try:
            td = src.tags(ns=ns) if ns else src.tags()
        except Exception:
            td = {}
        for k, val in td.items():
            ku = k.upper().replace(" ", "_")
            if ku not in wanted and "EPSG" not in ku:
                continue
            v = coerce_positive_epsg(val)
            if v is not None:
                return v
    return None


def _maybe_warp_li_mask_to_epsg3857(
    mask: np.ndarray,
    transform: rasterio.Affine,
    src_epsg: Optional[int],
) -> Tuple[np.ndarray, rasterio.Affine]:
    if src_epsg is None:
        return mask, transform
    h, w = mask.shape
    src_crs = RioCRS.from_epsg(int(src_epsg))
    dst_crs = RioCRS.from_epsg(3857)
    left, bottom, right, top = array_bounds(h, w, transform)
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs, dst_crs, w, h, left, bottom, right, top
    )
    dst = np.zeros((dst_h, dst_w), dtype=mask.dtype)
    reproject(
        source=mask,
        destination=dst,
        src_transform=transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.nearest,
    )
    logger.info("Li: raster mask reproject EPSG:%s → EPSG:3857 (%s×%s px)", int(src_epsg), dst_w, dst_h)
    return dst, dst_transform


def _maybe_warp_li_gray_to_epsg3857(
    band: np.ndarray,
    transform: rasterio.Affine,
    src_epsg: Optional[int],
    *,
    dtype_out: Any = np.float32,
    resampling: Any = None,
) -> Tuple[np.ndarray, rasterio.Affine]:
    try:
        from rasterio.enums import Resampling as _RioRes

        if resampling is None:
            rs = Resampling.bilinear if dtype_out != np.uint8 else Resampling.nearest
        elif isinstance(resampling, str):
            rs = getattr(_RioRes, resampling, Resampling.bilinear)
        else:
            rs = resampling
    except Exception:
        rs = Resampling.bilinear if dtype_out != np.uint8 else Resampling.nearest
    if src_epsg is None:
        return band.astype(dtype_out), transform
    h, w = band.shape[:2]
    src_crs = RioCRS.from_epsg(int(src_epsg))
    dst_crs = RioCRS.from_epsg(3857)
    left, bottom, right, top = array_bounds(h, w, transform)
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs, dst_crs, w, h, left, bottom, right, top
    )
    dst = np.zeros((dst_h, dst_w), dtype=np.float32)
    reproject(
        source=band.astype(np.float32),
        destination=dst,
        src_transform=transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=rs,
    )
    return dst.astype(dtype_out), dst_transform


def _effective_li_open_iterations(pipeline_cfg: Any) -> int:
    raw = os.environ.get("MASK_VECTOR_OPEN_ITERATIONS_LI")
    if raw is not None:
        vs = raw.strip().lower()
        if vs == "none" or vs == "off":
            try:
                return int(os.environ.get("MASK_VECTOR_OPEN_ITERATIONS", "0"))
            except ValueError:
                return 0
        try:
            return int(raw)
        except ValueError:
            pass
    pinf = getattr(pipeline_cfg, "inference", None) or {}
    if "li_vector_open_iterations" in pinf and pinf["li_vector_open_iterations"] is not None:
        try:
            return int(pinf["li_vector_open_iterations"])
        except (TypeError, ValueError):
            pass
    return 1


def _pipeline_li_softmax_thresholds(
    pipeline_cfg: Any,
    fg_class_names: List[str],
) -> Tuple[float, np.ndarray]:
    pinf = getattr(pipeline_cfg, "inference", None) or {}
    conf_min_li = float(
        pinf.get("confidence_min_li", pinf.get("confidence_min", 0.35))
    )
    nf = len(fg_class_names)
    thr_vec = np.full(nf, conf_min_li, dtype=np.float32)
    pcl = pinf.get("per_class_confidence_min_li")
    if isinstance(pcl, dict):
        for j, n in enumerate(fg_class_names):
            if n in pcl:
                thr_vec[j] = float(pcl[n])
    elif pcl is not None:
        lst = list(pcl)
        for i, val in enumerate(lst):
            if i < nf:
                thr_vec[i] = float(val)
    return conf_min_li, thr_vec.astype(np.float32)


def _pipeline_route_softmax_thresholds(
    pipeline_cfg: Any,
    fg_class_names: List[str],
    route_tag: str,
) -> Tuple[float, np.ndarray]:
    pinf = getattr(pipeline_cfg, "inference", None) or {}
    base_min = float(pinf.get("confidence_min", 0.35))
    conf_min = float(pinf.get(f"confidence_min_{route_tag}", base_min))
    nf = len(fg_class_names)
    thr_vec = np.full(nf, conf_min, dtype=np.float32)
    pcl = pinf.get(f"per_class_confidence_min_{route_tag}")
    if pcl is None:
        pcl = pinf.get("per_class_confidence_min")
    if isinstance(pcl, dict):
        for j, n in enumerate(fg_class_names):
            if n in pcl:
                thr_vec[j] = float(pcl[n])
    elif pcl is not None:
        lst = list(pcl)
        for i, val in enumerate(lst):
            if i < nf:
                thr_vec[i] = float(val)
    return conf_min, thr_vec.astype(np.float32)


def _pipeline_route_allowed_classes(
    pipeline_cfg: Any,
    route_tag: str,
    names: List[str],
) -> Optional[set[int]]:
    pinf = getattr(pipeline_cfg, "inference", None) or {}
    raw = pinf.get(f"allowed_classes_{route_tag}")
    if raw is None:
        return None
    allowed_names = [str(x).strip() for x in list(raw) if str(x).strip()]
    if len(allowed_names) == 0:
        return set()
    idx_map = {n: i for i, n in enumerate(names)}
    allowed_idx: set[int] = set()
    for n in allowed_names:
        i = idx_map.get(n)
        if i is not None and i > 0:
            allowed_idx.add(int(i))
    return allowed_idx


def _apply_allowed_classes_mask(pred_cls: np.ndarray, allowed_idx: Optional[set[int]]) -> np.ndarray:
    if allowed_idx is None:
        return pred_cls
    if len(allowed_idx) == 0:
        return np.zeros_like(pred_cls, dtype=np.uint8)
    out = pred_cls.copy()
    keep = np.isin(out, np.array(sorted(list(allowed_idx)), dtype=np.uint8))
    out[~keep] = 0
    return out


def _pipeline_route_min_area(
    pipeline_cfg: Any,
    route_tag: str,
    fallback_min_area: float,
) -> float:
    pinf = getattr(pipeline_cfg, "inference", None) or {}
    raw = pinf.get(f"min_area_m2_{route_tag}")
    if raw is None:
        return float(fallback_min_area)
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return float(fallback_min_area)
    return max(0.0, v)


def _li_softmax_probability(logits_mean: np.ndarray, device: torch.device) -> np.ndarray:
    if device.type == "cuda":
        tlm = torch.as_tensor(logits_mean, dtype=torch.float32, device=device)
        prob = F.softmax(tlm.unsqueeze(0), dim=1).squeeze(0).float().cpu().numpy()
        del tlm
        return prob
    t = torch.from_numpy(logits_mean.astype(np.float32)).unsqueeze(0)
    return F.softmax(t, dim=1).squeeze(0).numpy()


def _li_masked_argmax_decode(
    prob: np.ndarray, thr_vec: np.ndarray, fg_conf_min: float
) -> np.ndarray:
    n_c, th, tw = prob.shape
    if n_c <= 1 or thr_vec.shape[0] == 0:
        return np.zeros((th, tw), dtype=np.uint8)
    nf = min(n_c - 1, int(thr_vec.shape[0]))
    if nf < 1:
        return np.zeros((th, tw), dtype=np.uint8)
    fg_prob = np.ascontiguousarray(prob[1:], dtype=np.float32)
    fg_prob = fg_prob[:nf]
    cls_fg = fg_prob.argmax(axis=0).astype(np.int32)
    idx = cls_fg[np.newaxis, ...]
    p_win = np.take_along_axis(fg_prob, idx, axis=0).squeeze(0)
    t_row = thr_vec[np.clip(cls_fg, 0, nf - 1)]
    fg_thr_global = np.float32(fg_conf_min)
    fg_mask = np.bitwise_and(p_win >= fg_thr_global, p_win >= t_row)
    masked = np.zeros((th, tw), dtype=np.uint8)
    masked[fg_mask] = (cls_fg[fg_mask] + 1).astype(np.uint8)
    return masked


def _log_route_thresholds(route_tag: str, fg_names: List[str], conf_min: float, thr_vec: np.ndarray) -> None:
    if not fg_names:
        logger.info("%s thresholds: no foreground classes", route_tag.upper())
        return
    pairs = []
    for i, name in enumerate(fg_names):
        tv = float(thr_vec[i]) if i < thr_vec.shape[0] else float(conf_min)
        pairs.append(f"{name}:{tv:.3f}")
    logger.info(
        "%s thresholds: global=%.3f per_class=[%s]",
        route_tag.upper(),
        float(conf_min),
        ", ".join(pairs),
    )


def _log_route_prob_stats(route_tag: str, prob: np.ndarray) -> None:
    if prob.ndim != 3 or prob.shape[0] <= 1:
        return
    fg = np.ascontiguousarray(prob[1:], dtype=np.float32)
    fg_max = fg.max(axis=0)
    p50 = float(np.percentile(fg_max, 50))
    p90 = float(np.percentile(fg_max, 90))
    p99 = float(np.percentile(fg_max, 99))
    logger.info(
        "%s fg prob stats: mean=%.4f p50=%.4f p90=%.4f p99=%.4f max=%.4f",
        route_tag.upper(),
        float(fg_max.mean()),
        p50,
        p90,
        p99,
        float(fg_max.max()),
    )


def _log_decode_histogram(route_tag: str, names: List[str], pred_cls: np.ndarray) -> None:
    if pred_cls.size == 0:
        logger.info("%s decode histogram: empty", route_tag.upper())
        return
    need = max(int(pred_cls.max()) + 1, len(names))
    hist = np.bincount(pred_cls.reshape(-1), minlength=max(1, need)).tolist()
    logger.info("%s thresholded decode histogram [idx->pixels]: %s", route_tag.upper(), hist)
    if len(names) > 1:
        parts = []
        total_fg = max(1, int((pred_cls > 0).sum()))
        for k in range(1, min(len(names), len(hist))):
            px = int(hist[k])
            if px <= 0:
                continue
            parts.append(f"{names[k]}={px} ({100.0 * px / total_fg:.2f}% fg)")
        logger.info("%s foreground class pixels: %s", route_tag.upper(), "; ".join(parts) if parts else "none")


def _log_feature_class_counts(route_tag: str, feats: List[Dict[str, Any]]) -> None:
    if not feats:
        logger.info("%s features by class: none", route_tag.upper())
        return
    cnt: Dict[str, int] = {}
    for f in feats:
        props = f.get("properties") if isinstance(f, dict) else None
        cname = props.get("class_name") if isinstance(props, dict) else None
        if not isinstance(cname, str):
            cname = "unknown"
        cnt[cname] = cnt.get(cname, 0) + 1
    ordered = ", ".join(f"{k}:{v}" for k, v in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])))
    logger.info("%s features by class: %s", route_tag.upper(), ordered)


def _log_export_bounds(route_tag: str, transform: rasterio.Affine, width: int, height: int, src_epsg: Optional[int]) -> None:
    left, bottom, right, top = array_bounds(int(height), int(width), transform)
    logger.info(
        "%s src bounds: [%.3f, %.3f, %.3f, %.3f] epsg=%s",
        route_tag.upper(),
        float(left),
        float(bottom),
        float(right),
        float(top),
        str(src_epsg) if src_epsg is not None else "none",
    )
    if src_epsg is None:
        return
    try:
        b3857 = transform_bounds(
            RioCRS.from_epsg(int(src_epsg)),
            RioCRS.from_epsg(3857),
            left,
            bottom,
            right,
            top,
            densify_pts=21,
        )
        logger.info(
            "%s projected bounds EPSG:3857: [%.3f, %.3f, %.3f, %.3f]",
            route_tag.upper(),
            float(b3857[0]),
            float(b3857[1]),
            float(b3857[2]),
            float(b3857[3]),
        )
    except Exception as e:
        logger.warning("%s bounds reprojection failed: %s", route_tag.upper(), e)


def _li_probabilities_to_features(
    prob: np.ndarray,
    transform: rasterio.Affine,
    names: List[str],
    region_name: str,
    min_area: float,
    fg_conf_min: float,
    thr_vec: np.ndarray,
    *,
    morph_open_iterations: Optional[int],
    tile_overlap_override_px: Optional[int],
    _subtile: bool,
) -> List[Dict[str, Any]]:
    try:
        px_thresh = int(os.environ.get("MASK_VECTOR_TILE_PIXELS", "6000000"))
    except ValueError:
        px_thresh = 6_000_000
    try:
        tile_sz = int(os.environ.get("MASK_VECTOR_TILE_SIZE", "4096"))
    except ValueError:
        tile_sz = 4096
    tile_sz = max(512, tile_sz)
    nf = len(names) - 1
    if nf <= 0:
        return []
    eff_thr = thr_vec.astype(np.float32).copy()
    if eff_thr.shape[0] < nf:
        pad = nf - eff_thr.shape[0]
        eff_thr = np.concatenate([eff_thr, np.full(pad, float(fg_conf_min), dtype=np.float32)])
    elif eff_thr.shape[0] > nf:
        eff_thr = eff_thr[:nf]

    if not _subtile and prob[0].size >= px_thresh:
        acc: List[Dict[str, Any]] = []
        th, tw = prob.shape[-2:]
        try:
            if tile_overlap_override_px is not None:
                overlap_vec = int(tile_overlap_override_px)
            else:
                overlap_vec = int(os.environ.get("MASK_VECTOR_TILE_OVERLAP", "512"))
        except ValueError:
            overlap_vec = 512
        overlap_vec = max(0, min(overlap_vec, tile_sz - 1))
        step = max(1, tile_sz - overlap_vec)
        ty_offs = _axis_cover_offsets(th, tile_sz, step)
        tx_offs = _axis_cover_offsets(tw, tile_sz, step)
        for ty in ty_offs:
            for tx in tx_offs:
                hh = min(tile_sz, th - ty)
                ww = min(tile_sz, tw - tx)
                subprob = np.ascontiguousarray(prob[:, ty : ty + hh, tx : tx + ww], dtype=np.float32)
                if subprob[1:].max() < 1e-8:
                    continue
                win = Window(tx, ty, ww, hh)
                sub_tr = rio_window_transform(win, transform)
                acc.extend(
                    _li_probabilities_to_features(
                        subprob,
                        sub_tr,
                        names,
                        region_name,
                        min_area,
                        fg_conf_min,
                        eff_thr,
                        morph_open_iterations=morph_open_iterations,
                        tile_overlap_override_px=tile_overlap_override_px,
                        _subtile=True,
                    )
                )
        return acc

    feats: List[Dict[str, Any]] = []
    px_area = abs(float(transform[0]) * float(transform[4]))
    cc_from = 256 * 256
    for j in range(nf):
        k = j + 1
        cls_fg_local = np.argmax(prob[1:], axis=0)
        pj = np.ascontiguousarray(prob[k], dtype=np.float32)
        tk = float(max(float(fg_conf_min), float(eff_thr[j])))
        bm = np.logical_and(cls_fg_local == j, pj >= tk).astype(np.uint8)
        if bm.max() == 0:
            continue
        if float(bm.sum()) * px_area < min_area:
            continue
        conf_map_native = pj
        if bm.size >= cc_from:
            m_work = _suppress_small_components_before_polygonize(
                bm,
                transform,
                min_area,
                morph_open_iterations=morph_open_iterations,
            )
        else:
            m_work = bm
        if m_work.max() == 0:
            continue
        polys = binary_mask_to_polygons(
            m_work,
            transform,
            min_area_m2=min_area,
            confidence_map=conf_map_native,
        )
        name = _qualified_class_name(names[k], "li")
        for poly, conf in polys:
            conf = float(conf) if conf is not None else 1.0
            feats.append(polygon_to_feature(poly, name, region_name, conf))
    return feats


def _warp_then_li_features_from_probs(
    prob: np.ndarray,
    transform: rasterio.Affine,
    names: List[str],
    region_name: str,
    min_area: float,
    fg_conf_min: float,
    thr_vec: np.ndarray,
    *,
    morph_open_iterations: Optional[int],
    eff_epsg: Optional[int],
    tile_overlap_override_px: Optional[int],
) -> List[Dict[str, Any]]:
    if eff_epsg is None:
        return _li_probabilities_to_features(
            prob,
            transform,
            names,
            region_name,
            min_area,
            fg_conf_min,
            thr_vec,
            morph_open_iterations=morph_open_iterations,
            tile_overlap_override_px=tile_overlap_override_px,
            _subtile=False,
        )
    probs_warped: List[np.ndarray] = []
    dst_tf: rasterio.Affine = transform
    for c in range(prob.shape[0]):
        cw, tfw = _maybe_warp_li_gray_to_epsg3857(
            prob[c], transform, eff_epsg, dtype_out=np.float32, resampling=Resampling.average,
        )
        probs_warped.append(cw)
        dst_tf = tfw
    prob2 = np.stack(probs_warped, axis=0).astype(np.float32)
    denom = np.maximum(prob2.sum(axis=0, keepdims=True), 1e-12)
    prob2 /= denom
    return _li_probabilities_to_features(
        prob2,
        dst_tf,
        names,
        region_name,
        min_area,
        fg_conf_min,
        thr_vec,
        morph_open_iterations=morph_open_iterations,
        tile_overlap_override_px=tile_overlap_override_px,
        _subtile=False,
    )


def _li_downsample_majority(pred_cls: np.ndarray, factor: int) -> np.ndarray:
    if factor < 2:
        return pred_cls
    h, w = pred_cls.shape
    nh, nw = h // factor, w // factor
    if nh < 1 or nw < 1:
        return pred_cls.copy()
    trimmed = pred_cls[: nh * factor, : nw * factor]
    blocks = trimmed.reshape(nh, factor, nw, factor).transpose(0, 2, 1, 3).reshape(
        nh, nw, factor * factor
    )
    flat = blocks.reshape(-1, factor * factor)
    nc = int(min(256, max(6, int(trimmed.max()) + 1)))
    counts = np.column_stack([(flat == c).sum(axis=1) for c in range(nc)])
    return np.argmax(counts, axis=1).astype(np.uint8).reshape(nh, nw)


def _windows(
    tw: int, th: int, cw: int, ch: int, overlap: int,
) -> List[Tuple[int, int, int, int]]:
    if tw <= cw and th <= ch:
        return [(0, 0, tw, th)]
    out: List[Tuple[int, int, int, int]] = []
    step_y = max(1, ch - overlap)
    step_x = max(1, cw - overlap)
    y = 0
    while y < th:
        x = 0
        h_win = min(ch, th - y)
        while x < tw:
            w_win = min(cw, tw - x)
            out.append((x, y, w_win, h_win))
            if x + w_win >= tw:
                break
            x += step_x
        if y + h_win >= th:
            break
        y += step_y
    return out

def _get_model(
    route_tag: str, weights: Path, cfg_path: Path, device: torch.device,
) -> Tuple[torch.nn.Module, dict]:
    key = (route_tag, str(weights.resolve()))
    if key in _MODEL_CACHE:
        logger.info("Reusing loaded model: route=%s", route_tag)
        return _MODEL_CACHE[key]
    logger.info("Loading model config: %s", cfg_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if route_tag == "mag":
        model = build_mag_model(cfg)
    elif route_tag == "orto":
        full: Dict[str, Any] = {
            "classes": cfg.get("classes", {"num_classes": 6}),
            "model": cfg.get("model", {}),
        }
        model = build_orto_model(full)
    else:
        model = build_smp_model(cfg)
    logger.info("Loading weights (safetensors): %s", weights)
    tensors = load_file(str(weights), device="cpu")
    model.load_state_dict({k: v for k, v in tensors.items()}, strict=False)
    model.to(device).eval()
    model = maybe_torch_compile(model)
    _MODEL_CACHE[key] = (model, cfg)
    return model, cfg

def _autocast(device: torch.device, use_fp16: bool):
    try:
        from torch.amp import autocast
        return autocast(device_type=device.type, enabled=use_fp16 and device.type == "cuda")
    except ImportError:
        from torch.cuda.amp import autocast
        return autocast(enabled=use_fp16 and device.type == "cuda")

def _axis_cover_offsets(dim: int, tile: int, step: int) -> List[int]:
    if dim <= 0:
        return []
    step = max(1, step)
    out: List[int] = []
    pos = 0
    while pos < dim:
        out.append(pos)
        if pos + tile >= dim:
            break
        pos += step
    return out


def _multiclass_mask_to_features_tiled(
    mask: np.ndarray,
    transform: rasterio.Affine,
    class_names: List[str],
    region_name: str,
    min_area: float,
    route_tag: str,
    *,
    tile: int,
) -> List[Dict[str, Any]]:
    th, tw = mask.shape
    acc: List[Dict[str, Any]] = []
    try:
        overlap_vec = int(os.environ.get("MASK_VECTOR_TILE_OVERLAP", "512"))
    except ValueError:
        overlap_vec = 512
    overlap_vec = max(0, min(overlap_vec, tile - 1))
    step = max(1, tile - overlap_vec)
    ty_offs = _axis_cover_offsets(th, tile, step)
    tx_offs = _axis_cover_offsets(tw, tile, step)
    ntot = max(1, len(ty_offs) * len(tx_offs))
    log_every = max(1, ntot // 12)
    ti = 0
    logger.info(
        "Mask vectorize: %s tiles (tile=%s step=%s overlap=%s)",
        ntot,
        tile,
        step,
        overlap_vec,
    )
    for ty in ty_offs:
        for tx in tx_offs:
            ti += 1
            if ti == 1 or ti % log_every == 0 or ti == ntot:
                logger.info("Mask vectorize: tile %s / %s (offset col=%s row=%s)", ti, ntot, tx, ty)
            h = min(tile, th - ty)
            w = min(tile, tw - tx)
            sub = mask[ty : ty + h, tx : tx + w]
            if sub.max() == 0:
                continue
            win = Window(tx, ty, w, h)
            sub_tr = rio_window_transform(win, transform)
            acc.extend(
                _multiclass_mask_to_features(
                    sub,
                    sub_tr,
                    class_names,
                    region_name,
                    min_area,
                    route_tag,
                    _subtile=True,
                )
            )
    return acc


def _multiclass_mask_to_features(
    mask: np.ndarray,
    transform: rasterio.Affine,
    class_names: List[str],
    region_name: str,
    min_area: float,
    route_tag: str,
    *,
    _subtile: bool = False,
    confidence_maps: Optional[List[Optional[np.ndarray]]] = None,
    morph_open_iterations: Optional[int] = None,
) -> List[Dict[str, Any]]:
    try:
        px_thresh = int(os.environ.get("MASK_VECTOR_TILE_PIXELS", "6000000"))
    except ValueError:
        px_thresh = 6_000_000
    try:
        tile_sz = int(os.environ.get("MASK_VECTOR_TILE_SIZE", "4096"))
    except ValueError:
        tile_sz = 4096
    tile_sz = max(512, tile_sz)

    if not _subtile and mask.size >= px_thresh:
        logger.info(
            "Large mask (%s px); tiled vectorization (tile=%s px)",
            mask.size,
            tile_sz,
        )
        return _multiclass_mask_to_features_tiled(
            mask, transform, class_names, region_name, min_area, route_tag, tile=tile_sz
        )
    feats: List[Dict[str, Any]] = []
    px_area = abs(float(transform[0]) * float(transform[4]))
    cc_from = 256 * 256
    for k in range(1, len(class_names)):
        m = (mask == k).astype(np.uint8)
        if m.max() == 0:
            continue
        if float(m.sum()) * px_area < min_area:
            continue
        m_work = (
            _suppress_small_components_before_polygonize(
                m, transform, min_area, morph_open_iterations=morph_open_iterations
            )
            if m.size >= cc_from
            else m
        )
        if m_work.max() == 0:
            continue
        conf_map = None
        if confidence_maps is not None and k < len(confidence_maps):
            conf_map = confidence_maps[k]
        polys = binary_mask_to_polygons(m_work, transform, min_area_m2=min_area, confidence_map=conf_map)
        name = _qualified_class_name(class_names[k], route_tag)
        for poly, conf in polys:
            conf = float(conf) if conf is not None else 1.0
            feats.append(polygon_to_feature(poly, name, region_name, conf))
    return feats

def run_mag(
    tif_path: Path,
    region_name: str,
    weights: Path,
    cfg_path: Path,
    device: torch.device,
    overlap: int,
    min_area: float,
    time_deadline: Optional[float] = None,
) -> List[Dict[str, Any]]:
    model, cfg = _get_model("mag", weights, cfg_path, device)
    prep_cfg = cfg.get("preprocessing", {})
    patch = int(cfg.get("training", {}).get("patch_size", 384))
    fp16 = bool(cfg.get("training", {}).get("fp16", True))
    use_amp = fp16 and device.type == "cuda"
    logger.info("Opening GeoTIFF (mag): %s", tif_path)
    with rasterio.open(tif_path) as src:
        transform_full = src.transform
        src_crs = src.crs
        th, tw = src.height, src.width
        num_classes = int(cfg.get("num_classes", 3))
        logits_sum = np.zeros((num_classes, th, tw), dtype=np.float32)
        wt = np.zeros((th, tw), dtype=np.float32)
        for col0, row0, w_win, h_win in _windows(tw, th, patch, patch, overlap):
            if _deadline_hit(time_deadline):
                logger.warning("mag: deadline, partial output for %s", tif_path)
                break
            win = Window(col0, row0, w_win, h_win)
            band = src.read(1, window=win).astype(np.float32)
            if band.ndim == 2:
                patch_arr = preprocess_mag_patch(band, prep_cfg)
            else:
                patch_arr = preprocess_mag_patch(band.squeeze(0), prep_cfg)
            if h_win != patch or w_win != patch:
                try:
                    import cv2
                    pa = patch_arr.squeeze(0)
                    pa = cv2.resize(pa, (patch, patch), interpolation=cv2.INTER_LINEAR)
                    patch_arr = pa[np.newaxis, :, :]
                except ImportError:
                    from scipy.ndimage import zoom
                    zf = (patch / h_win, patch / w_win)
                    pa = zoom(patch_arr.squeeze(0), zf, order=1)
                    patch_arr = pa[np.newaxis, :, :]
            x = torch.from_numpy(patch_arr).unsqueeze(0).to(device)
            with torch.inference_mode(), _autocast(device, use_amp):
                pred = model(x)
            if h_win != pred.shape[-2] or w_win != pred.shape[-1]:
                pred = F.interpolate(pred, size=(h_win, w_win), mode="bilinear", align_corners=False)
            lo_np = pred.squeeze(0).float().cpu().numpy()
            logits_sum[:, row0 : row0 + h_win, col0 : col0 + w_win] += lo_np
            wt[row0 : row0 + h_win, col0 : col0 + w_win] += 1.0
    wt = np.maximum(wt, 1e-6)
    logits_sum /= wt[np.newaxis, :, :]
    pred_cls = np.argmax(logits_sum, axis=0).astype(np.uint8)
    names = list(cfg.get("classes", {}).get("names", ["background", "object_poly", "finds_points"]))
    feats = _multiclass_mask_to_features(pred_cls, transform_full, names, region_name, min_area, "mag")
    return _attach_crs(feats, src_crs)

def run_las(
    las_path: Path,
    region_name: str,
    weights: Path,
    cfg_path: Path,
    device: torch.device,
    overlap: int,
    min_area: float,
    pipeline_cfg: Any,
    time_deadline: Optional[float] = None,
    scene_export_src_epsg: Optional[int] = None,
) -> List[Dict[str, Any]]:
    import laspy

    model, cfg = _get_model("las", weights, cfg_path, device)
    data_cfg = cfg.get("data", {})
    chunk_size = tuple(data_cfg.get("chunk_size", [512, 512]))
    ch, cw = int(chunk_size[0]), int(chunk_size[1])
    base_gsd = float(data_cfg.get("pixel_size_m", 0.5))
    override = data_cfg.get("override_epsg")
    override_epsg = int(override) if override is not None else None
    max_cells = int(getattr(pipeline_cfg, "las_max_grid_cells", 10_000_000))
    soft_cap = float(getattr(pipeline_cfg, "las_resample_soft_cap_m", 2.0))

    with laspy.open(las_path) as f:
        hdr = f.header
        x_min, x_max = float(hdr.x_min), float(hdr.x_max)
        y_min, y_max = float(hdr.y_min), float(hdr.y_max)
    ref_crs = las_to_rio_crs(hdr, override_epsg)
    if ref_crs is None and scene_export_src_epsg is not None:
        ref_crs = RioCRS.from_epsg(int(scene_export_src_epsg))
        logger.info(
            "LAS: в заголовке нет CRS — для метаданных объектов используется scene EPSG:%s",
            int(scene_export_src_epsg),
        )
    dx = x_max - x_min
    dy = y_max - y_min
    tw0 = max(1, int(np.ceil(dx / base_gsd)))
    th0 = max(1, int(np.ceil(dy / base_gsd)))
    if th0 * tw0 <= max_cells:
        gsd, tw, th = base_gsd, tw0, th0
    else:
        gsd_t = float(np.sqrt((dx * dy) / float(max(1, max_cells * 0.99))))
        gsd = max(base_gsd, gsd_t)
        if gsd > soft_cap + 1e-6:
            logger.info("LAS: gsd=%.4f m (exceeds soft cap %.2f m for time/memory)", gsd, soft_cap)
        tw = max(1, int(np.ceil(dx / gsd)))
        th = max(1, int(np.ceil(dy / gsd)))
        if th * tw > max_cells:
            gsd = gsd * 1.1
            tw = max(1, int(np.ceil(dx / gsd)))
            th = max(1, int(np.ceil(dy / gsd)))
    logger.info(
        "LAS one-pass grid: gsd=%.4f m, %dx%d=%d cells (max_cells=%d)",
        gsd,
        tw,
        th,
        th * tw,
        max_cells,
    )

    transform_full = from_bounds(x_min, y_min, x_max, y_max, tw, th)
    ref_epsg = None
    if ref_crs is not None:
        try:
            ref_epsg = int(ref_crs.to_epsg()) if ref_crs.to_epsg() is not None else None
        except Exception:
            ref_epsg = None
    _log_export_bounds("las", transform_full, tw, th, ref_epsg)
    logger.info("LAS single read of points -> raster: %s", las_path)
    if _deadline_hit(time_deadline):
        logger.warning("las: deadline before point raster, skip %s", las_path)
        return []
    image_full = stream_points_to_grid(
        las_path, transform_full, th, tw, x_min, x_max, y_min, y_max, time_deadline=time_deadline
    )
    num_classes = int(cfg.get("classes", {}).get("num_classes", 6))
    logits_sum = np.zeros((num_classes, th, tw), dtype=np.float32)
    weight = np.zeros((th, tw), dtype=np.float32)
    fp16 = bool(cfg.get("training", {}).get("fp16", True))
    use_amp = fp16 and device.type == "cuda"
    for col0, row0, w_win, h_win in _windows(tw, th, cw, ch, overlap):
        if _deadline_hit(time_deadline):
            logger.warning("las: deadline in window loop, partial %s", las_path)
            break
        image = np.ascontiguousarray(
            image_full[row0 : row0 + h_win, col0 : col0 + w_win, :],
            dtype=np.float32,
        )
        if image.shape[0] < 1 or image.shape[1] < 1:
            continue
        if w_win != cw or h_win != ch:
            try:
                import cv2

                image = cv2.resize(image, (cw, ch), interpolation=cv2.INTER_LINEAR)
            except ImportError:
                from scipy.ndimage import zoom

                image = zoom(image, (ch / h_win, cw / w_win, 1.0), order=1)
        x = torch.from_numpy(image.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
        with torch.inference_mode(), _autocast(device, use_amp):
            pred = model(x)
        if h_win != pred.shape[-2] or w_win != pred.shape[-1]:
            pred = F.interpolate(pred, size=(h_win, w_win), mode="bilinear", align_corners=False)
        lo_np = pred.squeeze(0).float().cpu().numpy()
        logits_sum[:, row0 : row0 + h_win, col0 : col0 + w_win] += lo_np
        weight[row0 : row0 + h_win, col0 : col0 + w_win] += 1.0
    del image_full
    gc.collect()
    weight = np.maximum(weight, 1e-6)
    logits_sum /= weight[np.newaxis, :, :]
    names = list(cfg.get("classes", {}).get("names", []))
    prob = _li_softmax_probability(logits_sum, device)
    conf_min_las, thr_las = _pipeline_route_softmax_thresholds(
        pipeline_cfg, names[1:] if len(names) > 1 else [], "las"
    )
    _log_route_thresholds("las", names[1:] if len(names) > 1 else [], conf_min_las, thr_las)
    _log_route_prob_stats("las", prob)
    allowed_idx_las = _pipeline_route_allowed_classes(pipeline_cfg, "las", names)
    pred_cls = (
        _li_masked_argmax_decode(prob, thr_las, conf_min_las)
        if len(names) > 1
        else np.zeros((th, tw), dtype=np.uint8)
    )
    pred_cls = _apply_allowed_classes_mask(pred_cls, allowed_idx_las)
    eff_min_area_las = _pipeline_route_min_area(pipeline_cfg, "las", min_area)
    _log_decode_histogram("las", names, pred_cls)
    conf_maps: List[Optional[np.ndarray]] = [None]
    for k in range(1, len(names)):
        if k < prob.shape[0]:
            conf_maps.append(np.ascontiguousarray(prob[k], dtype=np.float32))
        else:
            conf_maps.append(None)
    feats = _multiclass_mask_to_features(
        pred_cls,
        transform_full,
        names,
        region_name,
        eff_min_area_las,
        "las",
        confidence_maps=conf_maps,
    )
    _log_feature_class_counts("las", feats)
    return _attach_crs(feats, ref_crs)

def _attach_crs(feats: List[Dict[str, Any]], crs: Optional[RioCRS]) -> List[Dict[str, Any]]:
    if crs is None:
        return feats
    try:
        wkt = crs.to_wkt()
    except Exception:
        wkt = None
    epsg_code: Optional[int] = None
    try:
        e = crs.to_epsg()
        if e is not None:
            epsg_code = int(e)
    except Exception:
        pass
    if wkt is None and epsg_code is None:
        return feats
    for f in feats:
        p = f.setdefault("properties", {})
        if isinstance(p, dict):
            if wkt is not None:
                p["_crs_wkt"] = wkt
            if epsg_code is not None:
                p["_crs_epsg"] = epsg_code
    return feats

def _li_rasters_pixel_aligned(
    ref: rasterio.io.DatasetReader, others: Tuple[rasterio.io.DatasetReader, ...]
) -> bool:
    for s in others:
        if s.height != ref.height or s.width != ref.width:
            return False
        if s.transform != ref.transform:
            return False
        if (s.crs is None) ^ (ref.crs is None):
            return False
        if s.crs is not None and s.crs != ref.crs:
            return False
    return True


def _normalize_li_patch(image: np.ndarray) -> np.ndarray:
    vmin = image.min(axis=(0, 1), keepdims=True)
    vmax = image.max(axis=(0, 1), keepdims=True)
    denom = np.where(vmax - vmin > 0, vmax - vmin, 1.0)
    return (image - vmin) / denom


def _read_li_patch_aligned(
    srcs: Tuple[rasterio.io.DatasetReader, ...], window: Window
) -> np.ndarray:
    bands = [src.read(1, window=window).astype(np.float32) for src in srcs]
    return _normalize_li_patch(np.stack(bands, axis=-1))


def _resize_2d_hw(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    if arr.shape == (h, w):
        return arr
    try:
        import cv2

        return cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        from scipy.ndimage import zoom

        return zoom(arr, (h / arr.shape[0], w / arr.shape[1]), order=1)


def _read_li_patch_misaligned_window(
    src_c: rasterio.io.DatasetReader,
    others: Tuple[
        rasterio.io.DatasetReader, rasterio.io.DatasetReader, rasterio.io.DatasetReader
    ],
    window: Window,
) -> np.ndarray:
    win_transform = src_c.window_transform(window)
    h = int(round(window.height))
    w = int(round(window.width))
    dst_crs = src_c.crs
    c0 = src_c.read(1, window=window).astype(np.float32)
    if c0.shape != (h, w):
        c0 = _resize_2d_hw(c0, h, w)
    bands: List[np.ndarray] = [c0]
    for src in others:
        if dst_crs is None:
            arr = src.read(1, window=window).astype(np.float32)
            bands.append(_resize_2d_hw(arr, h, w))
            continue
        src_crs = src.crs or dst_crs
        if src_crs is None:
            arr = src.read(1, window=window).astype(np.float32)
            bands.append(_resize_2d_hw(arr, h, w))
            continue
        dest = np.zeros((h, w), dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dest,
            src_transform=src.transform,
            src_crs=src_crs,
            dst_transform=win_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )
        bands.append(np.nan_to_num(dest, nan=0.0, posinf=0.0, neginf=0.0))
    return _normalize_li_patch(np.stack(bands, axis=-1))


def run_li(
    group: LiHillshadeGroup,
    region_name: str,
    weights: Path,
    cfg_path: Path,
    device: torch.device,
    overlap: int,
    min_area: float,
    pipeline_cfg: Any,
    time_deadline: Optional[float] = None,
    scene_export_src_epsg: Optional[int] = None,
) -> List[Dict[str, Any]]:
    model, cfg = _get_model("li", weights, cfg_path, device)
    data_cfg = cfg.get("data", {})
    chunk_size = tuple(data_cfg.get("chunk_size", [512, 512]))
    ch, cw = int(chunk_size[0]), int(chunk_size[1])
    prev_gdal = os.environ.get("GDAL_NUM_THREADS")
    prev_proj = os.environ.get("PROJ_NUM_THREADS")
    try:
        try:
            n_thr = max(1, min(16, int(os.environ.get("INFERENCE_THREADS", "4"))))
        except ValueError:
            n_thr = 4
        os.environ["GDAL_NUM_THREADS"] = str(n_thr)
        os.environ["PROJ_NUM_THREADS"] = str(n_thr)

        logger.info("Opening LI rasters: %s", group.c_path)
        with rasterio.open(group.c_path) as src_c, rasterio.open(group.ch_path) as src_ch_r, rasterio.open(
            group.g_path
        ) as src_g_r, rasterio.open(group.i_path) as src_i_r:
            transform_full = src_c.transform
            ref_crs = src_c.crs
            inferred_epsg = _try_epsg_from_li_anchor(src_c)
            eff_epsg, epsg_note = resolve_li_src_epsg_for_warp(
                pipeline_cfg, scene_export_src_epsg, inferred_epsg
            )
            logger.info(
                "Li: эффективный EPSG для перевода маски в 3857: %s (%s)",
                eff_epsg if eff_epsg is not None else "нет",
                epsg_note,
            )
            th, tw = src_c.height, src_c.width
            _log_export_bounds("li", transform_full, tw, th, eff_epsg)
            others_raw = (src_ch_r, src_g_r, src_i_r)
            li_px_aligned = _li_rasters_pixel_aligned(src_c, others_raw)
            if li_px_aligned:
                logger.info("LI rasters share _c grid (fast path).")
            elif src_c.crs is None:
                logger.error(
                    "LI channels use different grids but anchor CRS is missing; skip %s",
                    group.c_path,
                )
                return []
            else:
                logger.info(
                    "LI rasters differ; per-window reproject ch/g/i onto _c (%s×%s px)",
                    tw,
                    th,
                )
            try:
                li_large_px_notice = int(os.environ.get("LI_DIRECT_TILE_PIXELS", "12000000"))
            except ValueError:
                li_large_px_notice = 12_000_000
            num_px = int(th) * int(tw)
            if num_px >= li_large_px_notice:
                logger.info(
                    "LI large raster (%s px ≥ %s): logits accumulation + softmax (overlap=%s). "
                    "Set LI_FORCE_LARGE_LI_ZERO_OVERLAP to restore overlap=0 behaviour.",
                    num_px,
                    li_large_px_notice,
                    overlap,
                )
            force_zero_ov = str(os.environ.get("LI_FORCE_LARGE_LI_ZERO_OVERLAP", "")).strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            overlap_eff = 0 if (num_px >= li_large_px_notice and force_zero_ov) else overlap
            num_classes = int(cfg.get("classes", {}).get("num_classes", 6))
            logits_sum = np.zeros((num_classes, th, tw), dtype=np.float32)
            weight = np.zeros((th, tw), dtype=np.float32)
            fp16 = bool(cfg.get("training", {}).get("fp16", True))
            use_amp = fp16 and device.type == "cuda"
            win_list = _windows(tw, th, cw, ch, overlap_eff)
            n_win = len(win_list)
            log_step = max(1, min(250, n_win // 15))
            logger.info("LI: %d inference windows (%s×%s, overlap=%s)", n_win, cw, ch, overlap_eff)
            for wi, (col0, row0, w_win, h_win) in enumerate(win_list):
                if wi != 0 and wi % log_step == 0:
                    logger.info("LI: progress %d / %d windows", wi, n_win)
                if _deadline_hit(time_deadline):
                    logger.warning("li: deadline, partial for %s", group.c_path)
                    break
                win = Window(col0, row0, w_win, h_win)
                if li_px_aligned:
                    image = _read_li_patch_aligned((src_c, src_ch_r, src_g_r, src_i_r), win)
                else:
                    image = _read_li_patch_misaligned_window(src_c, others_raw, win)
                if w_win != cw or h_win != ch:
                    try:
                        import cv2

                        image = cv2.resize(image, (cw, ch), interpolation=cv2.INTER_LINEAR)
                    except ImportError:
                        from scipy.ndimage import zoom

                        image = zoom(image, (ch / h_win, cw / w_win, 1.0), order=1)
                x = torch.from_numpy(image.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
                with torch.inference_mode(), _autocast(device, use_amp):
                    pred = model(x)
                if h_win != pred.shape[-2] or w_win != pred.shape[-1]:
                    pred = F.interpolate(pred, size=(h_win, w_win), mode="bilinear", align_corners=False)
                lo_np = pred.squeeze(0).float().cpu().numpy()
                logits_sum[:, row0 : row0 + h_win, col0 : col0 + w_win] += lo_np
                weight[row0 : row0 + h_win, col0 : col0 + w_win] += 1.0
            weight = np.maximum(weight, 1e-6)
            logits_sum /= weight[np.newaxis, :, :]
            prob = _li_softmax_probability(logits_sum, device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            logger.info("LI: inference windows done (%s), vectorizing with softmax thresholds…", n_win)
            names = list(cfg.get("classes", {}).get("names", []))
            nc = int(cfg.get("classes", {}).get("num_classes", len(names)))
            pred_argmax = np.argmax(logits_sum, axis=0).astype(np.uint8)
            n_lab = int(pred_argmax.max()) + 1 if logits_sum.size else 1
            hist_raw = np.bincount(
                pred_argmax.reshape(-1), minlength=max(n_lab, nc, len(names)),
            ).tolist()
            fg_conf_min_li, fg_thr_vec = _pipeline_li_softmax_thresholds(
                pipeline_cfg, names[1:] if len(names) > 1 else [],
            )
            _log_route_thresholds("li", names[1:] if len(names) > 1 else [], fg_conf_min_li, fg_thr_vec)
            _log_route_prob_stats("li", prob)
            allowed_idx_li = _pipeline_route_allowed_classes(pipeline_cfg, "li", names)
            masked_decode = (
                _li_masked_argmax_decode(prob, fg_thr_vec, fg_conf_min_li)
                if len(names) > 1
                else np.zeros((th, tw), dtype=np.uint8)
            )
            masked_decode = _apply_allowed_classes_mask(masked_decode, allowed_idx_li)
            eff_min_area_li = _pipeline_route_min_area(pipeline_cfg, "li", min_area)
            logger.info("LI argmax logits histogram [idx->pixels]: %s", hist_raw)
            _log_decode_histogram("li", names, masked_decode)
            fg_px = int((masked_decode > 0).sum())
            logger.info(
                "LI foreground px after thresholds=%s (%.5f%% of scene)",
                fg_px,
                100.0 * fg_px / max(1, masked_decode.size),
            )
            if eff_epsg is None:
                logger.warning(
                    "Li: EPSG источника не определён — маска не переводится в EPSG:3857. Задайте "
                    "inference.scene_export_src_epsg, inference.li_export_src_epsg, SCENE_EXPORT_SRC_EPSG или "
                    "LI_EXPORT_SRC_EPSG."
                )

            morph_it = _effective_li_open_iterations(pipeline_cfg)
            pinf_li = getattr(pipeline_cfg, "inference", None) or {}
            try:
                li_tile_ov_raw = pinf_li.get("mask_vector_tile_overlap_li")
                li_tile_ov: Optional[int] = int(li_tile_ov_raw) if li_tile_ov_raw is not None else None
            except (TypeError, ValueError):
                li_tile_ov = None

            def li_vectorize_probs(pstack: np.ndarray, tf: rasterio.Affine) -> List[Dict[str, Any]]:
                return _warp_then_li_features_from_probs(
                    pstack,
                    tf,
                    names,
                    region_name,
                    eff_min_area_li,
                    fg_conf_min_li,
                    fg_thr_vec,
                    morph_open_iterations=morph_it,
                    eff_epsg=eff_epsg,
                    tile_overlap_override_px=li_tile_ov,
                )

            def li_vectorize_fallback_multiclass(
                pc: np.ndarray, tf: rasterio.Affine,
            ) -> List[Dict[str, Any]]:
                pc2, tf2 = _maybe_warp_li_mask_to_epsg3857(pc, tf, eff_epsg)
                return _multiclass_mask_to_features(pc2, tf2, names, region_name, eff_min_area_li, "li")

            feats = li_vectorize_probs(prob.astype(np.float32), transform_full)
            if len(feats) == 0:
                fg_frac = float((masked_decode > 0).mean()) if masked_decode.size else 0.0
                raw_factors = os.environ.get("LI_VECTOR_RETRY_BLOCK_FACTORS", "4,16,64").strip()
                factors_list: List[int] = []
                for part in raw_factors.split(","):
                    part = part.strip()
                    if not part:
                        continue
                    try:
                        fv = int(part)
                    except ValueError:
                        continue
                    if fv >= 2 and fv not in factors_list:
                        factors_list.append(fv)
                if not factors_list:
                    try:
                        lone = int(os.environ.get("LI_VECTOR_RETRY_BLOCK_FACTOR", "4"))
                    except ValueError:
                        lone = 4
                    if lone >= 2:
                        factors_list = [lone]
                if fg_frac > 0.02 and factors_list:
                    for factor in factors_list:
                        logger.warning(
                            "Li: 0 features after vectorize with thresholded fg %.2f%% — retry block-majority factor=%s",
                            fg_frac * 100.0,
                            factor,
                        )
                        pc_lo = _li_downsample_majority(masked_decode, factor)
                        tf_lo = _scale_affine_resolution(transform_full, float(factor))
                        feats = li_vectorize_fallback_multiclass(pc_lo, tf_lo)
                        if len(feats) > 0:
                            logger.info(
                                "Li block-majority factor=%s produced %s features",
                                factor,
                                len(feats),
                            )
                            break
            logger.info("LI GeoJSON features after vectorize: %s", len(feats))
            _log_feature_class_counts("li", feats)
            crs_out = RioCRS.from_epsg(3857) if eff_epsg is not None else ref_crs
            return _attach_crs(feats, crs_out)
    finally:
        if prev_gdal is None:
            os.environ.pop("GDAL_NUM_THREADS", None)
        else:
            os.environ["GDAL_NUM_THREADS"] = prev_gdal
        if prev_proj is None:
            os.environ.pop("PROJ_NUM_THREADS", None)
        else:
            os.environ["PROJ_NUM_THREADS"] = prev_proj

def _read_sat_from_src(src: rasterio.io.DatasetReader, window: Window, n_ch: int) -> np.ndarray:
    data = src.read(window=window, out_dtype=np.float32)
    image = data.transpose(1, 2, 0)
    vmin = image.min(axis=(0, 1), keepdims=True)
    vmax = image.max(axis=(0, 1), keepdims=True)
    denom = np.where(vmax - vmin > 0, vmax - vmin, 1.0)
    image = (image - vmin) / denom
    if image.shape[-1] >= n_ch:
        image = image[:, :, :n_ch]
    else:
        pad = n_ch - image.shape[-1]
        image = np.concatenate([image, np.repeat(image[:, :, -1:], pad, axis=-1)], axis=-1)
    return image

def run_sat(
    tif_path: Path,
    region_name: str,
    weights: Path,
    cfg_path: Path,
    device: torch.device,
    overlap: int,
    min_area: float,
    pipeline_cfg: Any,
    time_deadline: Optional[float] = None,
) -> List[Dict[str, Any]]:
    model, cfg = _get_model("sat", weights, cfg_path, device)
    data_cfg = cfg.get("data", {})
    chunk_size = tuple(data_cfg.get("chunk_size", [512, 512]))
    ch, cw = int(chunk_size[0]), int(chunk_size[1])
    n_ch = int(data_cfg.get("num_channels", 4))
    logger.info("Opening GeoTIFF (sat): %s", tif_path)
    with rasterio.open(tif_path) as src:
        transform_full = src.transform
        ref_crs = src.crs
        th, tw = src.height, src.width
        ref_epsg = None
        if ref_crs is not None:
            try:
                ref_epsg = int(ref_crs.to_epsg()) if ref_crs.to_epsg() is not None else None
            except Exception:
                ref_epsg = None
        _log_export_bounds("sat", transform_full, tw, th, ref_epsg)
        num_classes = int(cfg.get("classes", {}).get("num_classes", 6))
        logits_sum = np.zeros((num_classes, th, tw), dtype=np.float32)
        weight = np.zeros((th, tw), dtype=np.float32)
        fp16 = bool(cfg.get("training", {}).get("fp16", True))
        use_amp = fp16 and device.type == "cuda"
        for col0, row0, w_win, h_win in _windows(tw, th, cw, ch, overlap):
            if _deadline_hit(time_deadline):
                logger.warning("sat: deadline, partial for %s", tif_path)
                break
            win = Window(col0, row0, w_win, h_win)
            image = _read_sat_from_src(src, win, n_ch)
            if w_win != cw or h_win != ch:
                try:
                    import cv2
                    image = cv2.resize(image, (cw, ch), interpolation=cv2.INTER_LINEAR)
                except ImportError:
                    from scipy.ndimage import zoom
                    image = zoom(image, (ch / h_win, cw / w_win, 1.0), order=1)
            x = torch.from_numpy(image.transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
            with torch.inference_mode(), _autocast(device, use_amp):
                pred = model(x)
            if h_win != pred.shape[-2] or w_win != pred.shape[-1]:
                pred = F.interpolate(pred, size=(h_win, w_win), mode="bilinear", align_corners=False)
            lo_np = pred.squeeze(0).float().cpu().numpy()
            logits_sum[:, row0 : row0 + h_win, col0 : col0 + w_win] += lo_np
            weight[row0 : row0 + h_win, col0 : col0 + w_win] += 1.0
    weight = np.maximum(weight, 1e-6)
    logits_sum /= weight[np.newaxis, :, :]
    names = list(cfg.get("classes", {}).get("names", []))
    prob = _li_softmax_probability(logits_sum, device)
    conf_min_sat, thr_sat = _pipeline_route_softmax_thresholds(
        pipeline_cfg, names[1:] if len(names) > 1 else [], "sat"
    )
    _log_route_thresholds("sat", names[1:] if len(names) > 1 else [], conf_min_sat, thr_sat)
    _log_route_prob_stats("sat", prob)
    allowed_idx_sat = _pipeline_route_allowed_classes(pipeline_cfg, "sat", names)
    pred_cls = (
        _li_masked_argmax_decode(prob, thr_sat, conf_min_sat)
        if len(names) > 1
        else np.zeros((th, tw), dtype=np.uint8)
    )
    pred_cls = _apply_allowed_classes_mask(pred_cls, allowed_idx_sat)
    eff_min_area_sat = _pipeline_route_min_area(pipeline_cfg, "sat", min_area)
    _log_decode_histogram("sat", names, pred_cls)
    conf_maps: List[Optional[np.ndarray]] = [None]
    for k in range(1, len(names)):
        if k < prob.shape[0]:
            conf_maps.append(np.ascontiguousarray(prob[k], dtype=np.float32))
        else:
            conf_maps.append(None)
    feats = _multiclass_mask_to_features(
        pred_cls,
        transform_full,
        names,
        region_name,
        eff_min_area_sat,
        "sat",
        confidence_maps=conf_maps,
    )
    _log_feature_class_counts("sat", feats)
    return _attach_crs(feats, ref_crs)

def _normalize_orto_chw(arr: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(arr[:3].copy())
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
    out = list(range(0, dim - chunk + 1, stride))
    last = dim - chunk
    if last not in out:
        out.append(last)
    return sorted(set(out))

def _read_orto_pad_from_src(src: rasterio.io.DatasetReader, h: int, w: int, row_off: int, col_off: int, chunk: int) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    ch = min(chunk, h - row_off)
    cw = min(chunk, w - col_off)
    win = Window(col_off, row_off, cw, ch)
    arr = src.read(window=win, boundless=True, fill_value=0).astype(np.float32)
    if arr.max() > 1.5:
        arr = np.clip(arr, 0, 255)
    if arr.shape[1] < chunk or arr.shape[2] < chunk:
        pad = np.zeros((arr.shape[0], chunk, chunk), dtype=np.float32)
        pad[:, : arr.shape[1], : arr.shape[2]] = arr
        arr = pad
    return arr, (row_off, col_off, ch, cw)

def run_orto(
    tif_path: Path,
    region_name: str,
    weights: Path,
    cfg_path: Path,
    device: torch.device,
    pipeline_cfg: Any,
    root: Path,
    min_area: float,
    time_deadline: Optional[float] = None,
) -> List[Dict[str, Any]]:
    model, cfg = _get_model("orto", weights, cfg_path, device)
    inf = cfg.get("inference", {})
    chunk = int(inf.get("chunk_size", 512))
    # Исправление: читаем overlap из pipeline_cfg, а не хардкодим 0.12
    overlap_ratio = float(getattr(pipeline_cfg, "overlap_ratio_orto", 0.10))
    batch_size = min(int(inf.get("batch_size", 4)), 16)
    conf_min = float(inf.get("confidence_min", 0.35))
    pcl = inf.get("per_class_confidence_min")
    
    thr = np.full(NUM_CLASSES_FOREGROUND, conf_min, dtype=np.float32)
    if pcl:
        for i, val in enumerate(pcl):
            if i < NUM_CLASSES_FOREGROUND:
                thr[i] = float(val)
                
    calib_rel = pipeline_cfg.paths.get("orto_calibration", "models/orto_calibration.json")
    calib_path = (root / calib_rel).resolve() if not Path(calib_rel).is_absolute() else Path(calib_rel)
    temperature = 1.0
    if calib_path.is_file():
        with open(calib_path, "r", encoding="utf-8") as f:
            temperature = float(json.load(f).get("temperature", 1.0))
            
    stride = max(1, int(round(chunk * (1.0 - overlap_ratio))))
    fp16 = bool(cfg.get("training", {}).get("fp16", True))
    use_amp = fp16 and device.type == "cuda"
    logger.info("Opening GeoTIFF (orto): %s", tif_path)
    with rasterio.open(tif_path) as src:
        h, w = src.height, src.width
        transform = src.transform
        crs = src.crs
        rows = _offsets(h, chunk, stride)
        cols = _offsets(w, chunk, stride)
        num_c = NUM_CLASSES_FOREGROUND + 1
        # Оптимизация: используем float16 для накопления, если GPU, иначе float32
        dtype_acc = np.float16 if device.type == "cuda" else np.float32
        logits_acc = np.zeros((num_c, h, w), dtype=dtype_acc)
        counts = np.zeros((h, w), dtype=np.float16)
        win_list = [(r, c) for r in rows for c in cols]
        logger.info("Orto inference: size=%dx%d, windows=%d, batch_size=%d", w, h, len(win_list), batch_size)
        i = 0
        while i < len(win_list):
            if _deadline_hit(time_deadline):
                logger.warning("orto: deadline in window loop, partial for %s", tif_path)
                break
            batch = win_list[i : i + batch_size]
            tensors: List[torch.Tensor] = []
            meta: List[Tuple[int, int, int, int]] = []
            for r, c in batch:
                arr, (row_off, col_off, chh, cww) = _read_orto_pad_from_src(src, h, w, r, c, chunk)
                tensors.append(_normalize_orto_chw(arr))
                meta.append((row_off, col_off, chh, cww))
            batch_t = torch.stack(tensors, dim=0).to(device)
            with torch.inference_mode(), _autocast(device, use_amp):
                logits = model(batch_t)
                if logits.shape[-2] != chunk or logits.shape[-1] != chunk:
                    logits = F.interpolate(logits, size=(chunk, chunk), mode="bilinear", align_corners=False)
                logits = logits / float(temperature)
                logits_np = logits.float().cpu().numpy()
            for bi in range(logits_np.shape[0]):
                row_off, col_off, chh, cww = meta[bi]
                sl = logits_np[bi, :, :chh, :cww]
                logits_acc[:, row_off : row_off + chh, col_off : col_off + cww] += sl
                counts[row_off : row_off + chh, col_off : col_off + cww] += 1.0
            i += batch_size 
    np.maximum(counts, 1e-6, out=counts)
    np.divide(logits_acc, counts.reshape(1, h, w), out=logits_acc)
    logits_mean = logits_acc.astype(np.float32)
    if device.type == "cuda":
        tlm = torch.as_tensor(logits_mean, dtype=torch.float32, device=device)
        prob = F.softmax(tlm.unsqueeze(0), dim=1).squeeze(0)
        fg = prob[:NUM_CLASSES_FOREGROUND]
        conf_map = fg.max(dim=0)[0].float().cpu().numpy()
        cls_fg = torch.argmax(fg, dim=0).cpu().numpy().astype(np.int32)
        del tlm, prob, fg
    else:
        t = torch.from_numpy(logits_mean).unsqueeze(0)
        prob = F.softmax(t, dim=1).squeeze(0).numpy()
        fg = prob[:NUM_CLASSES_FOREGROUND]
        conf_map = fg.max(axis=0).astype(np.float32)
        cls_fg = np.argmax(fg, axis=0).astype(np.int32)
        
    feats: List[Dict[str, Any]] = []
    pinf = getattr(pipeline_cfg, "inference", None) or {}
    use_polylines = bool(pinf.get("vectorize_as_polylines", False))
    min_line_raw = pinf.get("min_polyline_length_m")
    min_line_m = (
        float(min_line_raw)
        if min_line_raw is not None
        else max(5.0, math.sqrt(max(float(min_area), 0.0)))
    )
    for k in range(NUM_CLASSES_FOREGROUND):
        mask = (cls_fg == k) & (conf_map >= float(thr[k]))
        if mask.sum() == 0:
            continue
        if use_polylines:
            lines = binary_mask_to_linestrings(
                mask.astype(np.uint8),
                transform,
                min_length_m=min_line_m,
                confidence_map=conf_map,
            )
            for line, conf in lines:
                conf = float(conf) if conf is not None else 1.0
                feats.append(
                    linestring_to_feature(
                        line, _qualified_class_name(CLASS_ORDER[k], "orto"), region_name, conf
                    )
                )
            continue
        polys = binary_mask_to_polygons(
            mask.astype(np.uint8), transform, min_area_m2=min_area, confidence_map=conf_map,
        )
        for poly, conf in polys:
            conf = float(conf) if conf is not None else 1.0
            feats.append(
                polygon_to_feature(
                    poly, _qualified_class_name(CLASS_ORDER[k], "orto"), region_name, conf
                )
            )
            
    if device.type == "cuda":
        torch.cuda.empty_cache()
        gc.collect()
    return _attach_crs(feats, crs)


def run_file(
    path: Path,
    route_tag: str,
    region_name: str,
    pipeline_cfg: Any,
    root: Path,
    device: torch.device,
    li_group: Optional[LiHillshadeGroup] = None,
    time_deadline: Optional[float] = None,
    scene_export_src_epsg: Optional[int] = None,
) -> List[Dict[str, Any]]:
    key = ROUTE_TO_KEY.get(route_tag)
    if key is None:
        return []
    wname = pipeline_cfg.dispatch_table.get(key)
    if not wname:
        return []
    logger.info("run_file: route=%s input=%s", route_tag, path)
    weights = (root / wname).resolve() if not Path(wname).is_absolute() else Path(wname)
    cfg_rel = pipeline_cfg.config_paths.get(key, " ")
    cfg_path = (root / cfg_rel).resolve() if cfg_rel else root / "configs" / "mag.yaml"
    overlap = int(getattr(pipeline_cfg, "overlap_pixels", 64))
    min_area = float(pipeline_cfg.inference.get("min_area_m2", 25.0))
    if route_tag == "mag":
        return run_mag(path, region_name, weights, cfg_path, device, overlap, min_area, time_deadline)
    if route_tag == "las":
        return run_las(
            path,
            region_name,
            weights,
            cfg_path,
            device,
            overlap,
            min_area,
            pipeline_cfg,
            time_deadline,
            scene_export_src_epsg=scene_export_src_epsg,
        )
    if route_tag == "li":
        if li_group is None:
            return []
        return run_li(
            li_group,
            region_name,
            weights,
            cfg_path,
            device,
            overlap,
            min_area,
            pipeline_cfg,
            time_deadline,
            scene_export_src_epsg=scene_export_src_epsg,
        )
    if route_tag == "sat":
        return run_sat(path, region_name, weights, cfg_path, device, overlap, min_area, pipeline_cfg, time_deadline)
    if route_tag == "orto":
        return run_orto(path, region_name, weights, cfg_path, device, pipeline_cfg, root, min_area, time_deadline)
    return []
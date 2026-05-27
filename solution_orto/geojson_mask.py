# -*- coding: utf-8 -*-
"""
Растеризация векторной разметки (GeoJSON в каталогах ``*_разметка``) в одноканальную маску
0..4 — классы, 5 — фон, как в ``train/dataset.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, mapping, shape

from train.model import NUM_CLASSES_FOREGROUND

BACKGROUND_CLASS = 5


def _crs_from_geojson_header(obj: Dict[str, Any]) -> CRS:
    crs = obj.get("crs")
    if not crs:
        return CRS.from_epsg(3857)
    props = crs.get("properties") or {}
    name = str(props.get("name", ""))
    m = re.search(r"EPSG::(\d+)", name)
    if m:
        return CRS.from_epsg(int(m.group(1)))
    m = re.search(r"EPSG[:\s]+(\d+)", name, re.I)
    if m:
        return CRS.from_epsg(int(m.group(1)))
    return CRS.from_epsg(3857)


def _stem_to_class_id(stem: str) -> Optional[int]:
    low = stem.lower()
    if "maggr_objectpoly" in low:
        if "городище" in stem.lower() or "городищ" in stem.lower():
            return 2
        return None
    tail = stem
    for sep in ("_SpOr_", "_Or_", "_Li_", "_La_", "_Ae_"):
        if sep in stem:
            tail = stem.split(sep)[-1]
            break
    tl = tail.lower()
    if "повреж" in tl or "povrezh" in tl:
        return 0
    if ("кург" in tl or "kurgan" in tl) and ("цел" in tl or "tsel" in tl or "целые" in tl):
        return 1
    if "город" in tl or "gorod" in tl:
        return 2
    if "архит" in tl or "arkh" in tl:
        return 3
    if "фортиф" in tl or "fort" in tl:
        return 4
    return None


def _buffered_line_parts(g: LineString | MultiLineString, buf_m: float) -> List[Polygon]:
    out: List[Polygon] = []
    if buf_m <= 0 or g.is_empty:
        return out
    lines = [g] if isinstance(g, LineString) else list(g.geoms)
    for ln in lines:
        if ln.is_empty or not isinstance(ln, LineString):
            continue
        bg = ln.buffer(buf_m)
        if bg.is_empty:
            continue
        if isinstance(bg, Polygon):
            out.append(bg)
        elif isinstance(bg, MultiPolygon):
            out.extend(p for p in bg.geoms if isinstance(p, Polygon) and not p.is_empty)
    return out


def _polygons_from_shapely_for_raster(g: Optional[object], line_buffer_meters: float) -> List[Dict[str, Any]]:
    if g is None or g.is_empty:
        return []
    gt = g.geom_type
    if gt == "Polygon":
        return [mapping(g)]
    if gt == "MultiPolygon":
        return [mapping(p) for p in g.geoms if not p.is_empty]
    if gt == "LineString":
        return [mapping(p) for p in _buffered_line_parts(g, line_buffer_meters)]
    if gt == "MultiLineString":
        return [mapping(p) for p in _buffered_line_parts(g, line_buffer_meters)]
    if gt == "GeometryCollection":
        acc: List[Dict[str, Any]] = []
        for sub in g.geoms:
            acc.extend(_polygons_from_shapely_for_raster(sub, line_buffer_meters))
        return acc
    return []


def _burn_polygons_from_feature_geom(
    geom: Optional[Dict[str, Any]],
    src_crs: CRS,
    dst_crs: CRS,
    line_buffer_meters: float,
) -> List[Dict[str, Any]]:
    if not geom:
        return []
    try:
        gdj = geom if dst_crs == src_crs else transform_geom(src_crs, dst_crs, geom)
    except Exception:
        return []
    try:
        g = shape(gdj)
    except Exception:
        return []
    return _polygons_from_shapely_for_raster(g, line_buffer_meters)


def _region_root(ortho: Path, data_root: Path) -> Path:
    rel = ortho.resolve().relative_to(data_root.resolve())
    if not rel.parts:
        return data_root
    return (data_root / rel.parts[0]).resolve()


def _collect_geojson_paths(region_root: Path) -> List[Path]:
    out: List[Path] = []
    for p in region_root.rglob("*.geojson"):
        if "extra" in p.parts:
            continue
        parent = p.parent.name.lower()
        if "разметка" not in parent and "razmetka" not in parent:
            continue
        name_l = p.name.lower()
        if "границ" in name_l or "findspoint" in name_l or "finds_point" in name_l:
            continue
        out.append(p)
    return sorted(out)


def has_mappable_geojson_in_region(ortho_path: Path, data_root: Path) -> bool:
    data_root = data_root.resolve()
    ortho_path = ortho_path.resolve()
    if not ortho_path.is_file():
        return False
    region_root = _region_root(ortho_path, data_root)
    for p in _collect_geojson_paths(region_root):
        if _stem_to_class_id(p.stem) is not None:
            return True
    return False


def build_label_array_from_geojson(
    ortho_path: Path,
    data_root: Path,
    line_buffer_meters: float = 3.0,
) -> Optional[np.ndarray]:
    data_root = data_root.resolve()
    ortho_path = ortho_path.resolve()
    if not ortho_path.is_file():
        return None
    region_root = _region_root(ortho_path, data_root)
    if not region_root.is_dir():
        return None
    gj_paths = _collect_geojson_paths(region_root)
    if not gj_paths:
        return None

    with rasterio.open(ortho_path) as src:
        h, w = src.height, src.width
        transform = src.transform
        dst_crs = src.crs

    by_class: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(NUM_CLASSES_FOREGROUND)}

    for gj in gj_paths:
        cls_id = _stem_to_class_id(gj.stem)
        if cls_id is None or not (0 <= cls_id < NUM_CLASSES_FOREGROUND):
            continue
        try:
            raw = gj.read_text(encoding="utf-8")
        except OSError:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        src_crs = _crs_from_geojson_header(obj)
        feats = obj.get("features") or []
        for feat in feats:
            geom = feat.get("geometry")
            for gdict in _burn_polygons_from_feature_geom(geom, src_crs, dst_crs, line_buffer_meters):
                by_class[cls_id].append(gdict)

    out = np.full((h, w), BACKGROUND_CLASS, dtype=np.uint8)
    burned = False
    for cls_id in range(NUM_CLASSES_FOREGROUND):
        geoms = by_class[cls_id]
        if not geoms:
            continue
        try:
            mask = rasterize(
                [(g, 1) for g in geoms],
                out_shape=(h, w),
                transform=transform,
                fill=0,
                dtype=np.uint8,
                all_touched=False,
            )
        except Exception:
            continue
        out[mask == 1] = cls_id
        burned = True

    if not burned:
        return None
    return out


def write_label_array(ortho_path: Path, label_array: np.ndarray, dst_path: Path) -> None:
    with rasterio.open(ortho_path) as src:
        prof = src.profile.copy()
    prof.update(count=1, dtype="uint8", nodata=None)
    if "compress" in prof:
        del prof["compress"]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dst_path, "w", **prof) as dst:
        dst.write(label_array, 1)

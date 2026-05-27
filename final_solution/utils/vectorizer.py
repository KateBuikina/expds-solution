from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import rasterio
from pydantic import BaseModel, Field
from scipy import ndimage as ndi
from shapely.geometry import LineString, Polygon, mapping
from shapely.validation import make_valid
from skimage.morphology import skeletonize

CLASS_ORDER: Tuple[str, ...] = (
    "kurgany_povrezhdennye",
    "kurgany_tselye",
    "gorodishcha",
    "arkhitektury",
    "fortifikatsii",
)


class FeatureProperties(BaseModel):
    class_name: str = Field(...)
    region_name: str = Field("")
    confidence: float = Field(..., ge=0.0, le=1.0)
    crs_hint: str = Field("EPSG:3857")


def _ring_to_polygon(contour: np.ndarray, transform: rasterio.Affine) -> Optional[Polygon]:
    if contour.shape[0] < 3:
        return None
    pts = contour.reshape(-1, 2).astype(np.float64)
    xs, ys = rasterio.transform.xy(transform, pts[:, 1], pts[:, 0], offset="center")
    coords = list(zip(xs, ys))
    if len(coords) < 3:
        return None
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    poly = Polygon(coords)
    if not poly.is_valid:
        poly = make_valid(poly)
        if not isinstance(poly, Polygon):
            return None
    return poly


def _binary_mask_to_polygons_core(
    m: np.ndarray,
    transform: rasterio.Affine,
    min_area_m2: float,
    confidence_map: Optional[np.ndarray],
) -> List[Tuple[Polygon, float]]:
    if m.max() == 0:
        return []
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[Tuple[Polygon, float]] = []
    for cnt in contours:
        poly = _ring_to_polygon(cnt, transform)
        if poly is None or poly.is_empty:
            continue
        area = float(poly.area)
        if area < min_area_m2:
            continue
        conf = 1.0
        if confidence_map is not None:
            x, y, w, h = cv2.boundingRect(cnt)
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(confidence_map.shape[1], x + w)
            y1 = min(confidence_map.shape[0], y + h)
            roi = confidence_map[y0:y1, x0:x1]
            if roi.size:
                conf = float(np.max(roi))
        out.append((poly, conf))
    return out


def _neighbors8(p: Tuple[int, int], pixels: Set[Tuple[int, int]]) -> Iterable[Tuple[int, int]]:
    r, c = p
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            q = (r + dr, c + dc)
            if q in pixels:
                yield q


def _degree(p: Tuple[int, int], pixels: Set[Tuple[int, int]]) -> int:
    return sum(1 for _ in _neighbors8(p, pixels))


def _edge_key(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    return (a, b) if a <= b else (b, a)


def _extract_ring_chain(pixels: Set[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
    start = min(pixels)
    nbs = sorted(_neighbors8(start, pixels))
    if len(nbs) != 2:
        return []
    prev, cur = start, nbs[0]
    path: List[Tuple[int, int]] = [start]
    for _ in range(len(pixels) + 3):
        path.append(cur)
        if cur == start and len(path) > 2:
            return [path[:-1]]
        cand = [x for x in _neighbors8(cur, pixels) if x != prev]
        if len(cand) != 1:
            return []
        prev, cur = cur, cand[0]
    return []


def _skeleton_pixels_to_chains(pixels: Set[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
    if len(pixels) < 2:
        return []
    special = {p for p in pixels if _degree(p, pixels) != 2}
    if not special:
        ring = _extract_ring_chain(pixels)
        return ring if ring else []
    visited_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    chains: List[List[Tuple[int, int]]] = []
    for s in sorted(special):
        for nb in sorted(_neighbors8(s, pixels)):
            ek = _edge_key(s, nb)
            if ek in visited_edges:
                continue
            path: List[Tuple[int, int]] = [s]
            prev, cur = s, nb
            while True:
                visited_edges.add(_edge_key(prev, cur))
                path.append(cur)
                if cur in special and cur != s:
                    break
                cand = [x for x in _neighbors8(cur, pixels) if x != prev]
                if len(cand) != 1:
                    break
                prev, cur = cur, cand[0]
            if len(path) >= 2:
                chains.append(path)
    return chains


def _path_to_linestring(
    path: List[Tuple[int, int]],
    transform: rasterio.Affine,
) -> Optional[LineString]:
    coords = []
    for r, c in path:
        xs, ys = rasterio.transform.xy(transform, int(r), int(c), offset="center")
        coords.append((float(xs), float(ys)))
    if len(coords) < 2:
        return None
    ln = LineString(coords)
    if not ln.is_valid:
        fx = make_valid(ln)
        if fx.geom_type == "LineString":
            ln = fx
        elif fx.geom_type == "MultiLineString":
            best = max((g for g in fx.geoms if g.geom_type == "LineString"), key=lambda x: x.length, default=None)
            if best is None:
                return None
            ln = best
        else:
            return None
    return ln


def _binary_mask_to_linestrings_core(
    m: np.ndarray,
    transform: rasterio.Affine,
    min_length_m: float,
    confidence_map: Optional[np.ndarray],
) -> List[Tuple[LineString, float]]:
    sk = skeletonize(m.astype(bool))
    if sk.max() == 0:
        return []
    struct = np.ones((3, 3), dtype=np.int32)
    labeled, num = ndi.label(sk.astype(np.uint8), structure=struct)
    out: List[Tuple[LineString, float]] = []
    for lab in range(1, num + 1):
        rc = np.argwhere(labeled == lab)
        pixels = {(int(r), int(c)) for r, c in rc}
        for path in _skeleton_pixels_to_chains(pixels):
            line = _path_to_linestring(path, transform)
            if line is None or line.is_empty:
                continue
            if float(line.length) < min_length_m:
                continue
            conf = 1.0
            if confidence_map is not None and len(path):
                rs = [p[0] for p in path]
                cs = [p[1] for p in path]
                r0 = max(0, min(rs))
                r1 = min(m.shape[0] - 1, max(rs))
                c0 = max(0, min(cs))
                c1 = min(m.shape[1] - 1, max(cs))
                roi = confidence_map[r0 : r1 + 1, c0 : c1 + 1]
                if roi.size:
                    conf = float(np.max(roi))
            out.append((line, conf))
    return out


def binary_mask_to_linestrings(
    mask: np.ndarray,
    transform: rasterio.Affine,
    min_length_m: float,
    confidence_map: Optional[np.ndarray] = None,
) -> List[Tuple[LineString, float]]:
    m = (mask > 0).astype(np.uint8)
    if m.max() == 0:
        return []
    h, w = m.shape[:2]
    pixel_cap = 48_000_000
    if h * w <= pixel_cap:
        return _binary_mask_to_linestrings_core(m, transform, min_length_m, confidence_map)
    down = max(2, int(np.ceil(np.sqrt((h * w) / pixel_cap))))
    nh, nw = max(1, h // down), max(1, w // down)
    m_small = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
    conf_small = None
    if confidence_map is not None:
        conf_small = cv2.resize(
            confidence_map.astype(np.float32),
            (nw, nh),
            interpolation=cv2.INTER_AREA,
        )
    t2 = transform * rasterio.Affine.scale(float(down), float(down))
    return _binary_mask_to_linestrings_core(m_small, t2, min_length_m, conf_small)


def binary_mask_to_polygons(
    mask: np.ndarray,
    transform: rasterio.Affine,
    min_area_m2: float,
    confidence_map: Optional[np.ndarray] = None,
) -> List[Tuple[Polygon, float]]:
    m = (mask > 0).astype(np.uint8)
    if m.max() == 0:
        return []
    h, w = m.shape[:2]
    pixel_cap = 48_000_000
    if h * w <= pixel_cap:
        return _binary_mask_to_polygons_core(m, transform, min_area_m2, confidence_map)
    down = max(2, int(np.ceil(np.sqrt((h * w) / pixel_cap))))
    nh, nw = max(1, h // down), max(1, w // down)
    m_small = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
    conf_small = None
    if confidence_map is not None:
        conf_small = cv2.resize(
            confidence_map.astype(np.float32),
            (nw, nh),
            interpolation=cv2.INTER_AREA,
        )
    t2 = transform * rasterio.Affine.scale(float(down), float(down))
    min_area_adj = min_area_m2 / max(1.0, float(down * down))
    return _binary_mask_to_polygons_core(m_small, t2, min_area_adj, conf_small)


def class_index_to_name(idx: int) -> str:
    if 0 <= idx < len(CLASS_ORDER):
        return CLASS_ORDER[idx]
    return "background"


def build_feature_collection(
    features: Sequence[Dict[str, Any]],
    collection_crs_note: str = "EPSG:4326",
) -> Dict[str, Any]:
    return {
        "type": "FeatureCollection",
        "properties": {"crs_note": collection_crs_note},
        "features": list(features),
    }


def polygon_to_feature(
    poly: Polygon,
    class_name: str,
    region_name: str,
    confidence: float,
) -> Dict[str, Any]:
    props = FeatureProperties(
        class_name=class_name,
        region_name=region_name,
        confidence=float(confidence),
    )
    return {
        "type": "Feature",
        "geometry": mapping(poly),
        "properties": props.model_dump(),
    }


def linestring_to_feature(
    line: LineString,
    class_name: str,
    region_name: str,
    confidence: float,
) -> Dict[str, Any]:
    props = FeatureProperties(
        class_name=class_name,
        region_name=region_name,
        confidence=float(confidence),
    )
    return {
        "type": "Feature",
        "geometry": mapping(line),
        "properties": props.model_dump(),
    }


def write_geojson(path: str, collection: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(collection, f, ensure_ascii=False, indent=2)


__all__ = [
    "CLASS_ORDER",
    "FeatureProperties",
    "binary_mask_to_linestrings",
    "binary_mask_to_polygons",
    "build_feature_collection",
    "class_index_to_name",
    "linestring_to_feature",
    "polygon_to_feature",
    "write_geojson",
]

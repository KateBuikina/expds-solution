from __future__ import annotations
import json
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

from pyproj import CRS, Transformer
from rasterio.crs import CRS as RioCRS
from rasterio.warp import transform_geom
from shapely.geometry import mapping, shape
from shapely.ops import transform

_CLASS_BASE_NAMES = frozenset(
    {
        "kurgany_tselye",
        "kurgany_povrezhdennye",
        "gorodishcha",
        "fortifikatsii",
        "arkhitektury",
        "object_poly",
        "finds_points",
    }
)
_ROUTE_QUAL_SUFFIXES = frozenset(("Mag", "Las", "Li", "Sat", "Orto"))
_QUALIFIED_CLASS_NAMES = frozenset(
    f"{b}_{s}" for b in _CLASS_BASE_NAMES for s in _ROUTE_QUAL_SUFFIXES
)
ALLOWED_CLASS_NAMES = frozenset(_CLASS_BASE_NAMES) | _QUALIFIED_CLASS_NAMES

_DST_3857 = CRS.from_epsg(3857)
_DST_RIO3857 = RioCRS.from_epsg(3857)
_EPSG_IS_GEOGRAPHIC: dict[int, bool] = {}


def _epsg_is_geographic(epsg: int) -> bool:
    if epsg not in _EPSG_IS_GEOGRAPHIC:
        try:
            _EPSG_IS_GEOGRAPHIC[epsg] = bool(CRS.from_epsg(epsg).is_geographic)
        except Exception:
            _EPSG_IS_GEOGRAPHIC[epsg] = False
    return _EPSG_IS_GEOGRAPHIC[epsg]


def _cannot_be_lon_lat_degrees(bounds: tuple[float, float, float, float]) -> bool:
    minx, miny, maxx, maxy = bounds
    try:
        xs = (float(minx), float(maxx))
        ys = (float(miny), float(maxy))
    except (TypeError, ValueError):
        return True
    if not all(math.isfinite(v) for v in xs + ys):
        return True
    return max(abs(x) for x in xs) > 180.0 + 1e-6 or max(abs(y) for y in ys) > 90.0 + 1e-6


def _is_valid_json_number(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v)


def _position_ok(pos: Sequence[Any]) -> bool:
    if len(pos) < 2:
        return False
    if not _is_valid_json_number(pos[0]) or not _is_valid_json_number(pos[1]):
        return False
    if len(pos) > 2 and not _is_valid_json_number(pos[2]):
        return False
    return True


def _rings_ok(rings: Any) -> bool:
    if not isinstance(rings, (list, tuple)):
        return False
    for ring in rings:
        if not isinstance(ring, (list, tuple)):
            return False
        for pos in ring:
            if not isinstance(pos, (list, tuple)) or not _position_ok(pos):
                return False
    return bool(rings)


def _polygon_dict_coords_valid(geom_dict: Dict[str, Any]) -> bool:
    if geom_dict.get("type") != "Polygon":
        return False
    coords = geom_dict.get("coordinates")
    if not isinstance(coords, (list, tuple)) or not coords:
        return False
    return _rings_ok(coords)


def _linestring_dict_coords_valid(geom_dict: Dict[str, Any]) -> bool:
    if geom_dict.get("type") != "LineString":
        return False
    coords = geom_dict.get("coordinates")
    if not isinstance(coords, (list, tuple)) or len(coords) < 2:
        return False
    for pos in coords:
        if not isinstance(pos, (list, tuple)) or not _position_ok(pos):
            return False
    return True


def _coords_resemble_web_mercator(bounds: tuple[float, float, float, float]) -> bool:
    minx, miny, maxx, maxy = bounds
    try:
        xs = (float(minx), float(maxx))
        ys = (float(miny), float(maxy))
    except (TypeError, ValueError):
        return False
    for v in xs + ys:
        if not math.isfinite(v):
            return False
    if max(xs) - min(xs) > 4e7 or max(ys) - min(ys) > 4e7:
        return False
    if abs(min(xs)) > 2e7 or abs(max(xs)) > 2e7:
        return False
    if abs(min(ys)) > 1.7e7 or abs(max(ys)) > 1.7e7:
        return False
    return min(xs) >= 2e6 and max(xs) <= 2e7 and min(ys) >= 4e6 and max(ys) <= 1.5e7


def _coords_resemble_metric_projected_utm_like(bounds: tuple[float, float, float, float]) -> bool:
    minx, miny, maxx, maxy = bounds
    try:
        xmin = float(min(minx, maxx))
        xmax = float(max(minx, maxx))
        ymin = float(min(miny, maxy))
        ymax = float(max(miny, maxy))
    except (TypeError, ValueError):
        return False
    for v in (xmin, xmax, ymin, ymax):
        if not math.isfinite(v):
            return False

    def utmish(ax_min: float, ax_max: float, ay_min: float, ay_max: float) -> bool:
        dx = ax_max - ax_min
        dy = ay_max - ay_min
        if dx <= 0 or dy <= 0 or dx > 2.5e6 or dy > 2.5e6:
            return False
        return (
            1e4 <= ax_min <= 1.35e6
            and 1e4 <= ax_max <= 1.35e6
            and 5e6 <= ay_min <= 9e6
            and 5e6 <= ay_max <= 9e6
        )

    return utmish(xmin, xmax, ymin, ymax) or utmish(ymin, ymax, xmin, xmax)


def _crs_wkt_is_engineering_local(crs_wkt: Optional[str]) -> bool:
    if not crs_wkt or not isinstance(crs_wkt, str):
        return False
    lw = crs_wkt.lower()
    return "engineeringcrs" in lw or "unknown engineering datum" in lw


def _geometry_to_epsg3857_dict(
    geom: Any,
    crs_wkt: Optional[str],
    crs_epsg: Optional[int],
) -> Optional[Dict[str, Any]]:
    try:
        g = shape(geom)
    except Exception:
        return None
    if g.is_empty:
        return None
    gj = mapping(g)
    bounds = g.bounds

    def try_transform_src(src_rio: RioCRS) -> Optional[Dict[str, Any]]:
        try:
            te = src_rio.to_epsg()
            if te == 3857:
                return gj
            return transform_geom(src_rio, _DST_RIO3857, gj)
        except Exception:
            return None

    ov = os.environ.get("GEO_EXPORT_OVERRIDE_SRC_EPSG", "").strip()
    had_crs_attempt = False
    if ov:
        had_crs_attempt = True
        try:
            r = try_transform_src(RioCRS.from_epsg(int(ov)))
            if r is not None:
                return r
        except (ValueError, TypeError):
            pass

    if crs_epsg is not None:
        try:
            ei = int(crs_epsg)
            if _epsg_is_geographic(ei) and _cannot_be_lon_lat_degrees(bounds):
                had_crs_attempt = True
                logger.warning(
                    "GeoJSON export: EPSG:%s geographic в метаданных объекта, но огибающая не в диапазоне lon/lat — "
                    "перепроецирование по EPSG не выполняется (оставляем координаты как есть).",
                    ei,
                )
            else:
                had_crs_attempt = True
                if ei == 3857:
                    return gj
                r = try_transform_src(RioCRS.from_epsg(ei))
                if r is not None:
                    return r
        except (ValueError, TypeError):
            pass

    if crs_wkt:
        had_crs_attempt = True
        if not _crs_wkt_is_engineering_local(crs_wkt):
            try:
                src_rio = RioCRS.from_wkt(crs_wkt)
                r = try_transform_src(src_rio)
                if r is not None:
                    return r
            except Exception:
                pass
            src_py = None
            try:
                src_py = CRS.from_wkt(crs_wkt)
            except Exception:
                try:
                    src_py = CRS.from_string(crs_wkt)
                except Exception:
                    pass
            if src_py is not None:
                if src_py.equals(_DST_3857):
                    return gj
                try:
                    t = Transformer.from_crs(src_py, _DST_3857, always_xy=True)
                    gw = transform(t.transform, g)
                    if not gw.is_empty:
                        return mapping(gw)
                except Exception:
                    pass

    fb = (
        os.environ.get("GEO_EXPORT_FALLBACK_SRC_EPSG", "").strip()
        or os.environ.get("LI_EXPORT_SRC_EPSG", "").strip()
        or os.environ.get("SCENE_EXPORT_SRC_EPSG", "").strip()
    )
    if fb:
        had_crs_attempt = True
        try:
            r = try_transform_src(RioCRS.from_epsg(int(fb)))
            if r is not None:
                return r
        except (ValueError, TypeError):
            pass

    if had_crs_attempt and _coords_resemble_web_mercator(bounds):
        logger.warning(
            "CRS из метаданных не переводится в EPSG:3857; огибающая полигона похожа на Web Mercator — записываем координаты без преобразования."
        )
        return gj

    if had_crs_attempt and _coords_resemble_metric_projected_utm_like(bounds):
        logger.warning(
            "CRS из метаданных не переводится в EPSG:3857; огибающая похожа на метры в проекции (например UTM) — записываем координаты без преобразования."
        )
        return gj

    if had_crs_attempt and _crs_wkt_is_engineering_local(crs_wkt):
        logger.warning(
            "GeoTIFF с Engineering/local CRS (нет пути в EPSG:3857) — записываем координаты полигонов как есть."
        )
        return gj

    if not had_crs_attempt:
        return gj

    return None


def _polygon_geometry_dicts(geom: Any) -> List[Dict[str, Any]]:
    if geom is None:
        return []
    try:
        g = shape(geom)
    except Exception:
        return []
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [mapping(g)]
    if g.geom_type == "MultiPolygon":
        return [mapping(p) for p in g.geoms if not p.is_empty]
    return []


def _linestring_geometry_dicts(geom: Any) -> List[Dict[str, Any]]:
    if geom is None:
        return []
    try:
        g = shape(geom)
    except Exception:
        return []
    if g.is_empty:
        return []
    if g.geom_type == "LineString":
        return [mapping(g)] if len(g.coords) >= 2 else []
    if g.geom_type == "MultiLineString":
        return [mapping(ls) for ls in g.geoms if not ls.is_empty and len(ls.coords) >= 2]
    return []


def save_result_geojson(features: List[Dict[str, Any]], output_path: str) -> int:
    out: List[Dict[str, Any]] = []
    n_in = len(features)
    skipped_class = 0
    skipped_geom = 0
    for f in features:
        props = dict(f.get("properties") or {})
        wkt = props.pop("_crs_wkt", None)
        wkt_s = str(wkt) if wkt else None
        crs_epsg = props.pop("_crs_epsg", None)
        epsg_i: Optional[int] = None
        if crs_epsg is not None:
            try:
                epsg_i = int(crs_epsg)
            except (TypeError, ValueError):
                epsg_i = None

        class_name = props.get("class_name")
        if not isinstance(class_name, str) or class_name not in ALLOWED_CLASS_NAMES:
            skipped_class += 1
            if skipped_class <= 5:
                logger.warning(
                    "GeoJSON export: пропуск объекта (class_name=%r не из допустимого набора)",
                    class_name,
                )
            continue

        region_name = props.get("region_name")
        if not region_name or not isinstance(region_name, str):
            region_name = "default_source"

        conf = props.get("confidence")
        try:
            confidence = max(0.0, min(1.0, float(conf)))
        except (TypeError, ValueError):
            confidence = 1.0
        if not math.isfinite(confidence):
            confidence = 1.0

        props_out = {
            "class_name": class_name,
            "region_name": region_name,
            "confidence": confidence,
        }

        geom_in = f.get("geometry")
        if geom_in is None:
            skipped_geom += 1
            continue

        geom3857 = _geometry_to_epsg3857_dict(geom_in, wkt_s, epsg_i)
        if geom3857 is None:
            skipped_geom += 1
            logger.warning(
                "GeoJSON export: пропуск объекта class=%s (не удалось привести геометрию к EPSG:3857)",
                class_name,
            )
            continue

        if isinstance(geom3857, dict) and geom3857.get("type") in ("LineString", "MultiLineString"):
            line_written = False
            for geom_dict in _linestring_geometry_dicts(geom3857):
                if not _linestring_dict_coords_valid(geom_dict):
                    continue
                line_written = True
                out.append(
                    {
                        "type": "Feature",
                        "geometry": geom_dict,
                        "properties": dict(props_out),
                    }
                )
            if not line_written:
                skipped_geom += 1
                logger.warning(
                    "GeoJSON export: пропуск объекта class=%s (линия после перепроецирования не прошла проверку координат)",
                    class_name,
                )
            continue

        poly_written = False
        for geom_dict in _polygon_geometry_dicts(geom3857):
            if not _polygon_dict_coords_valid(geom_dict):
                continue
            poly_written = True
            out.append(
                {
                    "type": "Feature",
                    "geometry": geom_dict,
                    "properties": dict(props_out),
                }
            )
        if not poly_written:
            skipped_geom += 1
            gt = geom3857.get("type") if isinstance(geom3857, dict) else type(geom3857).__name__
            logger.warning(
                "GeoJSON export: пропуск объекта class=%s (нет валидных полигонов после EPSG:3857, type=%s)",
                class_name,
                gt,
            )

    if skipped_class or skipped_geom:
        logger.warning(
            "GeoJSON export: вход объектов=%s, записано=%s, отфильтровано по class_name=%s, по геометрии=%s",
            n_in,
            len(out),
            skipped_class,
            skipped_geom,
        )

    result: Dict[str, Any] = {"type": "FeatureCollection", "features": out}

    dest = Path(output_path)
    logger.info("Serializing GeoJSON to file: %s", output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            prefix=".result.",
            dir=dest.parent,
            delete=False,
        ) as f_out:
            tmp_name = f_out.name
            json.dump(result, f_out, ensure_ascii=False, indent=2, allow_nan=False)
            f_out.flush()
            try:
                os.fsync(f_out.fileno())
            except OSError:
                pass
        os.replace(tmp_name, dest)
    except BaseException:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return len(out)

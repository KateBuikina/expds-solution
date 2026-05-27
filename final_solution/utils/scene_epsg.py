from __future__ import annotations

import logging
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Set

import rasterio
from pyproj import CRS as PyCRS

logger = logging.getLogger(__name__)


def coerce_positive_epsg(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    if isinstance(raw, float):
        if not math.isfinite(raw) or raw <= 0:
            return None
        return int(raw)
    s = str(raw).strip()
    if not s or s.lower() in ("null", "none", "~", ""):
        return None
    up = s.upper()
    if up.startswith("EPSG:"):
        s = s.split(":", 1)[-1].strip()
    try:
        v = int(float(s))
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def _wkt_is_engineering_local(wkt: str) -> bool:
    lw = wkt.lower()
    return "engineeringcrs" in lw or "unknown engineering datum" in lw


def infer_epsg_from_las_under(root: Path) -> Optional[int]:
    if not root.is_dir():
        return None
    try:
        import laspy
        from rasterio.crs import CRS as RioCRS
    except Exception:
        return None
    found: list[int] = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in (".las", ".laz"):
            continue
        try:
            with laspy.open(p) as f:
                hdr = f.header
            try:
                pj = hdr.parse_crs()
            except Exception:
                continue
            if pj is None:
                continue
            try:
                rc = RioCRS.from_wkt(pj.to_wkt())
            except Exception:
                continue
            try:
                wkt = rc.to_wkt() or ""
            except Exception:
                wkt = ""
            if _wkt_is_engineering_local(wkt):
                continue
            epsg = rc.to_epsg()
            if epsg is None:
                continue
            ei = int(epsg)
            if ei in {3857, 4326, 4979, 4267, 4258}:
                continue
            try:
                if PyCRS.from_epsg(ei).is_geographic:
                    continue
            except Exception:
                continue
            found.append(ei)
        except Exception:
            continue
    if not found:
        return None
    best, n = Counter(found).most_common(1)[0]
    logger.info(
        "Автовыбор scene EPSG: EPSG:%s (совпадений по LAS/LAZ: %s)",
        best,
        n,
    )
    return best


def infer_projected_epsg_from_input_tree(
    root: Path,
    exclude_epsg: Optional[Set[int]] = None,
) -> Optional[int]:
    if not root.is_dir():
        return None
    if exclude_epsg is None:
        exclude_epsg = {3857, 4326, 4979, 4267, 4258}
    found: list[int] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".tif", ".tiff"):
            continue
        try:
            with rasterio.open(p) as ds:
                if ds.crs is None:
                    continue
                try:
                    wkt = ds.crs.to_wkt()
                except Exception:
                    continue
                if not wkt or _wkt_is_engineering_local(wkt):
                    continue
                epsg = ds.crs.to_epsg()
                if epsg is None:
                    continue
                ei = int(epsg)
                if ei in exclude_epsg:
                    continue
                try:
                    if PyCRS.from_epsg(ei).is_geographic:
                        continue
                except Exception:
                    continue
                found.append(ei)
        except Exception:
            continue
    if not found:
        return None
    best, n = Counter(found).most_common(1)[0]
    logger.info(
        "Автовыбор scene EPSG: EPSG:%s (совпадений по GeoTIFF: %s; исключены градусы и EPSG:3857 как исходная СК)",
        best,
        n,
    )
    return best


def resolve_scene_export_epsg(pipeline_cfg: Any, input_dir: Path) -> tuple[Optional[int], str]:
    for env_k in ("SCENE_EXPORT_SRC_EPSG", "EXPEDITION_EXPORT_SRC_EPSG"):
        v = os.environ.get(env_k, "").strip()
        if v:
            e = coerce_positive_epsg(v)
            if e:
                return e, env_k
    inf = getattr(pipeline_cfg, "inference", None)
    inf_d = inf if isinstance(inf, dict) else {}
    e = coerce_positive_epsg(inf_d.get("scene_export_src_epsg"))
    if e:
        return e, "inference.scene_export_src_epsg"
    e = coerce_positive_epsg(inf_d.get("li_export_src_epsg"))
    if e:
        return e, "inference.li_export_src_epsg (общий scene для LAS/Li)"
    e_las = infer_epsg_from_las_under(input_dir)
    if e_las:
        return e_las, "автовыбор по доминирующему проектированному EPSG из LAS/LAZ"
    guessed = infer_projected_epsg_from_input_tree(input_dir)
    if guessed:
        return guessed, "автовыбор по доминирующему проектированному EPSG среди GeoTIFF"
    return None, "нет (задайте inference.scene_export_src_epsg или переменную SCENE_EXPORT_SRC_EPSG)"


def resolve_li_src_epsg_for_warp(
    pipeline_cfg: Any,
    scene_epsg: Optional[int],
    inferred_li_epsg: Optional[int],
) -> tuple[Optional[int], str]:
    v = os.environ.get("LI_FORCE_EXPORT_SRC_EPSG", "").strip()
    if v:
        e = coerce_positive_epsg(v)
        if e:
            return e, "LI_FORCE_EXPORT_SRC_EPSG"
    v = os.environ.get("LI_EXPORT_SRC_EPSG", "").strip()
    if v:
        e = coerce_positive_epsg(v)
        if e:
            return e, "LI_EXPORT_SRC_EPSG"
    inf = getattr(pipeline_cfg, "inference", None)
    inf_d = inf if isinstance(inf, dict) else {}
    e = coerce_positive_epsg(inf_d.get("li_export_src_epsg"))
    if e:
        return e, "inference.li_export_src_epsg"
    if inferred_li_epsg is not None:
        return inferred_li_epsg, "EPSG из CRS/тегов Li (_c.tif)"
    if scene_epsg is not None:
        return scene_epsg, "scene EPSG (конфиг/env/автовыбор)"
    return None, "нет"

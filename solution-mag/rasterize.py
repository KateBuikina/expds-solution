"""
rasterize.py
============
Convert GeoJSON vector annotations into pixel-wise segmentation masks
aligned with a reference GeoTIFF raster.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import re
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize as rio_rasterize
from rasterio.transform import Affine
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def _reproject_geodataframe(
    gdf: gpd.GeoDataFrame,
    target_crs: str,
) -> gpd.GeoDataFrame:
    """Reproject *gdf* to *target_crs* if needed.

    Parameters
    ----------
    gdf:
        Input GeoDataFrame.
    target_crs:
        Target CRS string (e.g. ``"EPSG:32637"``).

    Returns
    -------
    gpd.GeoDataFrame
        Reprojected (or original) GeoDataFrame.
    """
    if gdf.crs is None:
        logger.warning("GeoDataFrame has no CRS — assuming target CRS %s", target_crs)
        gdf = gdf.set_crs(target_crs)
    elif gdf.crs.to_epsg() != rasterio.crs.CRS.from_user_input(target_crs).to_epsg():
        gdf = gdf.to_crs(target_crs)
    return gdf


def _buffer_points(
    gdf: gpd.GeoDataFrame,
    buffer_meters: float,
) -> gpd.GeoDataFrame:
    """Expand point geometries into circular buffers.

    Only point / multipoint geometries are buffered; polygons are left as-is.

    Parameters
    ----------
    gdf:
        Input GeoDataFrame (mixed geometry types allowed).
    buffer_meters:
        Buffer radius in the CRS unit (assumed metres for projected CRS).

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame with buffered geometries.
    """
    mask = gdf.geometry.geom_type.isin(["Point", "MultiPoint"])
    if mask.any():
        gdf = gdf.copy()
        gdf.loc[mask, "geometry"] = gdf.loc[mask, "geometry"].buffer(buffer_meters)
    return gdf


def _build_shapes(
    gdf: gpd.GeoDataFrame,
    burn_value: int,
) -> List[Tuple[dict, int]]:
    """Convert GeoDataFrame rows to (geometry_dict, value) pairs for rasterio."""
    shapes = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        shapes.append((mapping(geom), burn_value))
    return shapes


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def rasterize_annotations(
    tif_path: Path,
    geojson_paths: Dict[str, Path],
    class_mapping: Dict[str, int],
    class_priority: List[str],
    finds_points_buffer_meters: float = 5.0,
    all_touched: bool = False,
) -> np.ndarray:
    """Rasterize one or more GeoJSON files into a single class-index mask.

    The mask has the same spatial extent and resolution as the reference
    GeoTIFF at *tif_path*.

    Parameters
    ----------
    tif_path:
        Path to the reference ``.tif`` file.
    geojson_paths:
        Mapping of ``{layer_name: geojson_path}``.  Recognised layer names
        are the keys defined in *class_mapping*.
    class_mapping:
        ``{class_name: class_index}`` dict (from config).
    class_priority:
        Class names ordered from *lowest* to *highest* priority.  When two
        layers overlap the higher-priority class wins.
    finds_points_buffer_meters:
        Radius used to inflate point geometries (``finds_points`` layer).
    all_touched:
        If ``True``, all pixels touched by a geometry are burned; otherwise
        only pixels whose centre falls inside.

    Returns
    -------
    np.ndarray
        Integer mask of shape ``(H, W)`` with class indices.
    """
    with rasterio.open(tif_path) as src:
        height: int = src.height
        width: int = src.width
        transform: Affine = src.transform
        target_crs: str = src.crs.to_string() if src.crs else "EPSG:32637"

    mask = np.zeros((height, width), dtype=np.uint8)

    # Process layers in priority order (lowest first so higher overwrites)
    priority_index = {name: i for i, name in enumerate(class_priority)}

    sorted_layers = sorted(
        geojson_paths.items(),
        key=lambda kv: priority_index.get(kv[0], 0),
    )

    for layer_name, geojson_path in sorted_layers:
        if layer_name not in class_mapping:
            logger.warning("Layer '%s' not in class_mapping — skipping", layer_name)
            continue

        burn_value: int = class_mapping[layer_name]

        try:
            gdf = gpd.read_file(geojson_path)
        except Exception as exc:
            logger.warning("Cannot read %s: %s", geojson_path, exc)
            continue

        if gdf.empty:
            logger.debug("Empty GeoDataFrame for layer '%s'", layer_name)
            continue

        gdf = _reproject_geodataframe(gdf, target_crs)

        # Buffer points for finds_points layer
        if layer_name == "finds_points":
            gdf = _buffer_points(gdf, finds_points_buffer_meters)

        shapes = _build_shapes(gdf, burn_value)
        if not shapes:
            continue

        layer_mask = rio_rasterize(
            shapes=shapes,
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype=np.uint8,
            all_touched=all_touched,
        )

        # Apply: non-zero pixels from this layer overwrite the current mask
        update = layer_mask > 0
        mask[update] = layer_mask[update]

    logger.debug(
        "Rasterized mask for %s — unique classes: %s",
        tif_path.name,
        np.unique(mask).tolist(),
    )
    return mask



def _strip_leading_index(name: str) -> str:
    return re.sub(r"^\d+_", "", name)


def _maggr_base_candidates(tif_path: Path) -> List[str]:
    out: List[str] = []

    def push(fragment: str) -> None:
        m = re.search(r"(.+?MagGr)", fragment, flags=re.IGNORECASE)
        if not m:
            return
        b = _strip_leading_index(m.group(1))
        if b and b not in out:
            out.append(b)

    push(tif_path.stem)
    for parent in [tif_path.parent, *tif_path.parents]:
        if parent == parent.parent:
            break
        push(parent.name)
    return out


def load_geojson_for_tif(
    tif_path: Path,
    root_dir: Path,
) -> Dict[str, Path]:
    bases = _maggr_base_candidates(tif_path)
    if not bases:
        logger.debug("MagGr base not found for %s", tif_path)

    layer_files = (
        ("object_poly", "{base}_ObjectPoly.geojson"),
        ("finds_points", "{base}_FindsPoints.geojson"),
    )

    found: Dict[str, Path] = {}
    for layer_key, pattern in layer_files:
        if layer_key in found:
            continue
        for base in bases:
            filename = pattern.format(base=base)
            matches = list(root_dir.rglob(filename))
            if matches:
                found[layer_key] = matches[0]
                break
        if layer_key not in found:
            logger.debug("Annotation not found for layer %s (bases tried: %s)", layer_key, bases)

    return found

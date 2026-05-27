from __future__ import annotations
import logging
import time
from pathlib import Path
from typing import Optional
import laspy
import numpy as np
import rasterio
from rasterio.crs import CRS as RioCRS
from rasterio.transform import rowcol

logger = logging.getLogger(__name__)

def las_to_rio_crs(header: laspy.LasHeader, override_epsg: Optional[int]) -> Optional[RioCRS]:
    if override_epsg is not None:
        return RioCRS.from_epsg(int(override_epsg))
    try:
        pj = header.parse_crs()
        if pj is None:
            return None
        return RioCRS.from_wkt(pj.to_wkt())
    except Exception:
        return None

def stream_points_to_grid(
    las_path: Path,
    transform: rasterio.transform.Affine,
    height: int,
    width: int,
    west: float,
    east: float,
    south: float,
    north: float,
    time_deadline: Optional[float] = None,
) -> np.ndarray:
    # Быстрая проверка пересечения bbox тайла и LAS файла
    # Позволяет не читать весь файл если тайл далеко от облака точек
    try:
        with laspy.open(las_path) as f:
            hdr = f.header
            las_w, las_e = float(hdr.min[0]), float(hdr.max[0])
            las_s, las_n = float(hdr.min[1]), float(hdr.max[1])
            if east < las_w or west > las_e or north < las_s or south > las_n:
                logger.debug(f"Tile bbox does not intersect LAS bounds, skipping read for {las_path.name}")
                return np.zeros((height, width, 4), dtype=np.float32)
    except Exception as e:
        logger.warning(f"Could not check LAS bounds for {las_path.name}: {e}")

    z_max = np.full((height, width), -np.inf, dtype=np.float32)
    z_min = np.full((height, width), np.inf, dtype=np.float32)
    int_max = np.full((height, width), -np.inf, dtype=np.float32)
    count = np.zeros((height, width), dtype=np.int32)

    zmax_f = z_max.ravel()
    zmin_f = z_min.ravel()
    int_f = int_max.ravel()
    cnt_f = count.ravel()

    chunk_n = 4_000_000
    points_read = 0
    chunk_idx = 0

    with laspy.open(las_path) as f:
        for pts in f.chunk_iterator(chunk_n):
            chunk_idx += 1
            if time_deadline is not None and chunk_idx % 4 == 0 and time.monotonic() >= time_deadline:
                logger.warning("LAS chunk read stopped by time budget: %s", las_path.name)
                break
            x = np.asarray(pts.x, dtype=np.float64)
            y = np.asarray(pts.y, dtype=np.float64)
            z = np.asarray(pts.z, dtype=np.float32)
            try:
                intens = np.asarray(pts.intensity, dtype=np.float32)
            except AttributeError:
                intens = np.zeros_like(z, dtype=np.float32)

            m = (x >= west) & (x <= east) & (y >= south) & (y <= north)
            if not m.any():
                continue
            x, y, z, intens = x[m], y[m], z[m], intens[m]
            points_read += len(x)

            rows, cols = rowcol(transform, x, y)
            rows = np.asarray(rows, dtype=np.int64)
            cols = np.asarray(cols, dtype=np.int64)
            inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
            if not inside.any():
                continue

            rows, cols, z, intens = rows[inside], cols[inside], z[inside], intens[inside]
            flat_idx = rows * width + cols

            np.maximum.at(zmax_f, flat_idx, z)
            np.minimum.at(zmin_f, flat_idx, z)
            np.maximum.at(int_f, flat_idx, intens)
            np.add.at(cnt_f, flat_idx, 1)

    logger.debug(f"Processed {points_read} points from LAS tile")

    valid_cell = count > 0
    z_span = np.where(valid_cell, z_max - z_min, 0.0).astype(np.float32)
    z_top = np.where(valid_cell, z_max, 0.0).astype(np.float32)
    dens = np.log1p(count.astype(np.float32))
    int_ch = np.where(valid_cell, int_max, 0.0).astype(np.float32)

    def norm_tile(x: np.ndarray) -> np.ndarray:
        if not valid_cell.any():
            return x.astype(np.float32)
        v = x[valid_cell]
        lo, hi = float(v.min()), float(v.max())
        out = np.zeros_like(x, dtype=np.float32)
        if hi - lo < 1e-6:
            out[valid_cell] = 0.5
            return out
        out[valid_cell] = (x[valid_cell] - lo) / (hi - lo)
        return out

    c0 = norm_tile(z_top)
    c1 = norm_tile(int_ch)
    c2 = norm_tile(dens)
    c3 = norm_tile(z_span)
    return np.stack([c0, c1, c2, c3], axis=-1)
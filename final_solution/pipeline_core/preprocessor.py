from __future__ import annotations
import logging
import os
from typing import Generator, Tuple
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.windows import Window
from rasterio.vrt import WarpedVRT
from pipeline_core import ChunkPayload

logger = logging.getLogger(__name__)
SUPPORTED = (".tif", ".tiff", ".las", ".laz")
CHUNK_DEFAULT = 512

def _normalize_pad(arr: np.ndarray, target: int) -> np.ndarray:
    c, h, w = arr.shape
    mn = np.nanmin(arr)
    mx = np.nanmax(arr)
    if mx == mn:
        norm = np.zeros_like(arr, dtype=np.float32)
    else:
        norm = (arr.astype(np.float32) - mn) / (mx - mn + 1e-8)
    np.clip(norm, 0.0, 1.0, out=norm)
    pad_h = max(0, target - h)
    pad_w = max(0, target - w)
    if pad_h > 0 or pad_w > 0:
        norm = np.pad(norm, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
    return norm[:, :target, :target].copy()

def iter_tiff_chunks(path: str, chunk: int) -> Generator[ChunkPayload, None, None]:
    logger.info(f"Starting chunk iteration for {os.path.basename(path)}")
    n = 0
    with rasterio.open(path) as src:
        vrt = WarpedVRT(src, crs=CRS.from_epsg(3857))
        width, height = vrt.width, vrt.height
        tf = vrt.transform
        for row_off in range(0, height, chunk):
            for col_off in range(0, width, chunk):
                win = Window(col_off, row_off, chunk, chunk)
                data = vrt.read(window=win, boundless=True, fill_value=0)
                b = rasterio.windows.bounds(win, tf)
                yield ChunkPayload(
                    array=_normalize_pad(data, chunk),
                    chunk_id=f"{os.path.splitext(os.path.basename(path))[0]}{n:04d}",
                    transform=tf,
                    bbox_3857=b,
                )
                n += 1
    logger.info(f"Finished chunk iteration for {os.path.basename(path)} ({n} chunks)")

def run_preprocessor(input_dir: str, chunk_size: int = CHUNK_DEFAULT) -> Generator[ChunkPayload, None, None]:
    if not os.path.isdir(input_dir):
        logger.warning("Нет директории %s", input_dir)
        return
    for fn in sorted(os.listdir(input_dir)):
        low = fn.lower()
        if not low.endswith((".tif", ".tiff")):
            continue
        fp = os.path.join(input_dir, fn)
        try:
            yield from iter_tiff_chunks(fp, chunk_size)
        except Exception as e:
            logger.warning("Ошибка %s: %s", fp, e)
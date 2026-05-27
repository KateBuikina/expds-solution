from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import laspy
import numpy as np
import torch
from pyproj import CRS as PyprojCRS
from rasterio.crs import CRS as RioCRS
from rasterio.features import rasterize
from rasterio.transform import from_bounds, rowcol
from shapely.geometry import mapping, shape
from torch.utils.data import Dataset

from my_utils.file_scanner import LasPair

try:
    import rasterio
except ImportError as e:
    raise ImportError("Установите rasterio: pip install rasterio") from e

try:
    import cv2
except ImportError:
    cv2 = None


CLASS_NAMES: List[str] = [
    "background",
    "kurgany_tselye",
    "kurgany_povrezhdennye",
    "gorodishcha",
    "fortifikatsii",
    "arkhitektury",
]

CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def _build_class_to_idx(class_names: List[str]) -> Dict[str, int]:
    return {name: idx for idx, name in enumerate(class_names)}


def has_objects(
    pair: LasPair,
    class_to_idx: Optional[Dict[str, int]] = None,
    class_field: str = "class",
) -> bool:
    if class_to_idx is None:
        class_to_idx = CLASS_TO_IDX
    geojson_path = pair.geojson_path
    try:
        with open(geojson_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    features = gj.get("features", [])
    if not features:
        return False
    for feat in features:
        geom = feat.get("geometry")
        if geom is None:
            continue
        try:
            shp = shape(geom)
            if not shp.is_valid:
                shp = shp.buffer(0)
            if shp.is_empty:
                continue
        except Exception:
            continue
        props = feat.get("properties") or {}
        class_name = str(props.get(class_field, ""))
        if class_name:
            idx = class_to_idx.get(class_name, None)
            if idx is not None and idx > 0:
                return True
        cls_idx = _class_from_filename(geojson_path, class_to_idx)
        if cls_idx > 0:
            return True
    return False


def filter_empty_pairs(
    pairs: List[LasPair],
    class_names: Optional[List[str]] = None,
    class_field: str = "class",
    verbose: bool = True,
) -> List[LasPair]:
    if class_names is None:
        class_names = CLASS_NAMES
    class_to_idx = _build_class_to_idx(class_names)
    filtered = []
    empty_count = 0
    for pair in pairs:
        if has_objects(pair, class_to_idx, class_field):
            filtered.append(pair)
        else:
            empty_count += 1
    if verbose and empty_count > 0:
        print(
            f"[dataset] Отфильтровано {empty_count} пар без объектов "
            f"({len(filtered)}/{len(pairs)} осталось)"
        )
    return filtered


def _get_geojson_crs(gj: dict) -> PyprojCRS:
    crs_info = gj.get("crs")
    if crs_info is None:
        return PyprojCRS.from_epsg(4326)
    try:
        name = crs_info.get("properties", {}).get("name", "")
        return PyprojCRS.from_user_input(name)
    except Exception as e:
        print(f"Ошибка определения CRS GeoJSON: {str(e)} — используем WGS84")
        return PyprojCRS.from_epsg(4326)


def _reproject_geom(geom, src_crs, dst_crs):
    from pyproj import Transformer
    from shapely.ops import transform as shp_transform

    if src_crs == dst_crs:
        return geom
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    return shp_transform(transformer.transform, geom)


def _class_from_filename(path: Path, class_to_idx: Dict[str, int]) -> int:
    KEYWORDS = {
        "городищ": "gorodishcha",
        "gorodish": "gorodishcha",
        "целые": "kurgany_tselye",
        "целый": "kurgany_tselye",
        "tselye": "kurgany_tselye",
        "tsel": "kurgany_tselye",
        "поврежд": "kurgany_povrezhdennye",
        "povr": "kurgany_povrezhdennye",
        "damaged": "kurgany_povrezhdennye",
        "фортифик": "fortifikatsii",
        "fortif": "fortifikatsii",
        "архитект": "arkhitektury",
        "arkhit": "arkhitektury",
    }
    stem_lower = path.stem.lower()
    for keyword, class_name in KEYWORDS.items():
        if keyword in stem_lower:
            idx = class_to_idx.get(class_name, 0)
            if idx == 0 and class_name != "background":
                print(
                    f"[dataset] WARNING: Class '{class_name}' not in class_to_idx, using background"
                )
            return idx
    print(
        f"[dataset] WARNING: Could not determine class from filename: '{path.name}' -> background"
    )
    return 0


def _geojson_to_mask(
    geojson_path: Path,
    transform: rasterio.transform.Affine,
    ref_crs: RioCRS,
    height: int,
    width: int,
    class_to_idx: Dict[str, int],
    class_field: str = "class",
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.int64)
    try:
        with open(geojson_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Ошибка загрузки GeoJSON {geojson_path}: {str(e)}") from e
    features = gj.get("features", [])
    if not features:
        return mask
    src_crs = _get_geojson_crs(gj)
    cls_idx = _class_from_filename(geojson_path, class_to_idx)
    shapes_iter = []
    for feat in features:
        geom = feat.get("geometry")
        if geom is None:
            continue
        try:
            shp = shape(geom)
            if not shp.is_valid:
                shp = shp.buffer(0)
            if shp.is_empty:
                continue
            dst_crs = PyprojCRS.from_wkt(ref_crs.to_wkt())
            if src_crs != dst_crs:
                shp = _reproject_geom(shp, src_crs, dst_crs)
        except Exception as e:
            print(f"Ошибка обработки геометрии в {geojson_path}: {str(e)}")
            continue
        props = feat.get("properties") or {}
        idx = class_to_idx.get(str(props.get(class_field, "")), cls_idx)
        shapes_iter.append((mapping(shp), idx))
    if not shapes_iter:
        return mask
    burned = rasterize(
        shapes=shapes_iter,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.int64,
        all_touched=False,
    )
    return np.where(burned > 0, burned, mask)


def _las_to_rio_crs(header: laspy.LasHeader, override_epsg: Optional[int]) -> RioCRS:
    if override_epsg is not None:
        return RioCRS.from_epsg(int(override_epsg))
    try:
        pj = header.parse_crs()
        if pj is None:
            return RioCRS.from_epsg(4326)
        return RioCRS.from_wkt(pj.to_wkt())
    except Exception:
        return RioCRS.from_epsg(4326)


def _stream_points_to_grid(
    las_path: Path,
    transform: rasterio.transform.Affine,
    height: int,
    width: int,
    west: float,
    east: float,
    south: float,
    north: float,
) -> np.ndarray:
    z_max = np.full((height, width), -np.inf, dtype=np.float32)
    z_min = np.full((height, width), np.inf, dtype=np.float32)
    int_max = np.full((height, width), -np.inf, dtype=np.float32)
    count = np.zeros((height, width), dtype=np.int32)
    zmax_f = z_max.ravel()
    zmin_f = z_min.ravel()
    int_f = int_max.ravel()
    cnt_f = count.ravel()
    chunk_n = 2_000_000
    with laspy.open(las_path) as f:
        for pts in f.chunk_iterator(chunk_n):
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
            x = x[m]
            y = y[m]
            z = z[m]
            intens = intens[m]
            rows, cols = rowcol(transform, x, y)
            rows = np.asarray(rows, dtype=np.int64)
            cols = np.asarray(cols, dtype=np.int64)
            inside = (
                (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
            )
            if not inside.any():
                continue
            rows = rows[inside]
            cols = cols[inside]
            z = z[inside]
            intens = intens[inside]
            flat_idx = rows * width + cols
            np.maximum.at(zmax_f, flat_idx, z)
            np.minimum.at(zmin_f, flat_idx, z)
            np.maximum.at(int_f, flat_idx, intens)
            np.add.at(cnt_f, flat_idx, 1)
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


def _resize_raster_mask(
    image: np.ndarray,
    mask: np.ndarray,
    src_h: int,
    src_w: int,
    dst_h: int,
    dst_w: int,
    transform: rasterio.transform.Affine,
) -> Tuple[np.ndarray, np.ndarray, rasterio.transform.Affine]:
    if cv2 is not None:
        resized_img = cv2.resize(image, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        resized_mask = cv2.resize(
            mask.astype(np.float32), (dst_w, dst_h), interpolation=cv2.INTER_NEAREST
        ).astype(np.int64)
    else:
        from scipy.ndimage import zoom

        factors = (dst_h / src_h, dst_w / src_w, 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resized_img = zoom(image, factors, order=1)
        factors_m = (dst_h / src_h, dst_w / src_w)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resized_mask = zoom(mask.astype(np.float32), factors_m, order=0).astype(np.int64)
    sx = src_w / dst_w
    sy = src_h / dst_h
    new_transform = rasterio.transform.Affine(
        transform.a * sx,
        transform.b,
        transform.c,
        transform.d,
        transform.e * sy,
        transform.f,
    )
    return resized_img, resized_mask, new_transform


class LasRasterDataset(Dataset):
    def __init__(
        self,
        pairs: List[LasPair],
        class_names: Optional[List[str]] = None,
        chunk_size: Tuple[int, int] = (512, 512),
        pixel_size_m: float = 0.5,
        max_raster_pixels: int = 4_000_000,
        override_epsg: Optional[int] = None,
        transform_aug: Optional[Callable] = None,
        normalize: Optional[Callable] = None,
        cache: bool = False,
        class_field: str = "class",
        filter_empty: bool = True,
        rng_seed: int = 42,
    ) -> None:
        if filter_empty:
            pairs = filter_empty_pairs(pairs, class_names, class_field, verbose=True)
        self.pairs = pairs
        self.class_names = class_names or CLASS_NAMES
        self.class_to_idx = _build_class_to_idx(self.class_names)
        self.chunk_size = chunk_size
        self.pixel_size_m = float(pixel_size_m)
        self.max_raster_pixels = int(max_raster_pixels)
        self.override_epsg = override_epsg
        self.transform_aug = transform_aug
        self.normalize = normalize
        self.cache = cache
        self.class_field = class_field
        self._rng = np.random.default_rng(rng_seed)
        self._cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if not pairs:
            raise ValueError("Список пар пуст — нечего загружать.")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.cache and idx in self._cache:
            image, mask = self._cache[idx]
        else:
            image, mask = self._load_pair(idx)
            if self.cache:
                self._cache[idx] = (image.copy(), mask.copy())
        if self.transform_aug is not None:
            augmented = self.transform_aug(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
        if self.normalize is not None:
            image = self.normalize(image=image)["image"]
        if image.ndim == 2:
            image = image[..., np.newaxis]
        image = image.transpose(2, 0, 1).astype(np.float32)
        image_tensor = torch.from_numpy(image)
        mask_tensor = torch.from_numpy(mask.astype(np.int64))
        return {"image": image_tensor, "mask": mask_tensor}

    def _load_pair(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        pair = self.pairs[idx]
        las_path = pair.las_path
        gsd = self.pixel_size_m
        ch, cw = self.chunk_size[0], self.chunk_size[1]
        with laspy.open(las_path) as f:
            h = f.header
            x_min, x_max = float(h.x_min), float(h.x_max)
            y_min, y_max = float(h.y_min), float(h.y_max)
        tw = max(1, int(np.ceil((x_max - x_min) / gsd)))
        th = max(1, int(np.ceil((y_max - y_min) / gsd)))
        if tw >= cw:
            col0 = int(self._rng.integers(0, tw - cw + 1))
            w_win = cw
        else:
            col0 = 0
            w_win = tw
        if th >= ch:
            row0 = int(self._rng.integers(0, th - ch + 1))
            h_win = ch
        else:
            row0 = 0
            h_win = th
        west = x_min + col0 * gsd
        east = west + w_win * gsd
        north = y_max - row0 * gsd
        south = north - h_win * gsd
        transform = from_bounds(west, south, east, north, w_win, h_win)
        ref_crs = _las_to_rio_crs(h, self.override_epsg)
        image = _stream_points_to_grid(
            las_path, transform, h_win, w_win, west, east, south, north
        )
        mask = _geojson_to_mask(
            pair.geojson_path,
            transform,
            ref_crs,
            h_win,
            w_win,
            self.class_to_idx,
            self.class_field,
        )
        if w_win != cw or h_win != ch:
            image, mask, _ = _resize_raster_mask(image, mask, h_win, w_win, ch, cw, transform)
        return image, mask

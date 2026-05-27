from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from pyproj import CRS as PyprojCRS
from rasterio.crs import CRS as RioCRS
from rasterio.features import rasterize
from shapely.geometry import mapping, shape
from torch.utils.data import Dataset

from my_utils.file_scanner import LiPair

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import rasterio
    from rasterio.warp import Resampling, reproject
    from rasterio.windows import Window
except ImportError as e:
    raise ImportError("Установите rasterio: pip install rasterio") from e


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
    pair: LiPair,
    class_to_idx: Optional[Dict[str, int]] = None,
    class_field: str = "class",
) -> bool:
    if class_to_idx is None:
        class_to_idx = CLASS_TO_IDX
    geojson_paths = pair.geojson_paths if hasattr(pair, "geojson_paths") else [pair.geojson_path]
    for geojson_path in geojson_paths:
        try:
            with open(geojson_path, "r", encoding="utf-8") as f:
                gj = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        features = gj.get("features", [])
        if not features:
            continue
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
    pairs: List[LiPair],
    class_names: Optional[List[str]] = None,
    class_field: str = "class",
    verbose: bool = True,
) -> List[LiPair]:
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
        name = str(crs_info.get("properties", {}).get("name", "")).strip()
        name = name.replace("EPSG::", "EPSG:")
        m = re.search(r"EPSG:(\d+)", name, re.IGNORECASE)
        if m:
            return PyprojCRS.from_epsg(int(m.group(1)))
        return PyprojCRS.from_user_input(name)
    except Exception as e:
        print(f"Ошибка определения CRS GeoJSON: {str(e)} — используем WGS84")
        return PyprojCRS.from_epsg(4326)


def _raster_crs_to_pyproj(ref_crs: Optional[RioCRS]) -> Optional[PyprojCRS]:
    if ref_crs is None:
        return None
    try:
        wkt = ref_crs.to_wkt()
        if not wkt:
            return None
        return PyprojCRS.from_wkt(wkt)
    except Exception:
        return None


def _reproject_geom(geom, src_crs: PyprojCRS, dst_crs: PyprojCRS):
    from pyproj import Transformer
    from shapely.ops import transform as shp_transform

    if src_crs.equals(dst_crs):
        return geom
    try:
        transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    except Exception as e1:
        try:
            transformer = Transformer.from_crs(
                src_crs, dst_crs, always_xy=True, allow_ballpark=True
            )
        except Exception:
            raise e1 from None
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


def _tif_crs_needs_epsg_guess(tif_crs: Optional[RioCRS]) -> bool:
    if tif_crs is None:
        return True
    w = (tif_crs.to_wkt() or "").upper()
    return "LOCAL_CS" in w or "ENGINEERINGCRS" in w


def _geojson_first_coord(gj: dict) -> Optional[Tuple[float, float]]:
    for feat in gj.get("features") or []:
        geom = feat.get("geometry")
        if not geom:
            continue
        try:
            shp = shape(geom)
            if shp.is_empty:
                continue
            pt = shp.representative_point()
            return (float(pt.x), float(pt.y))
        except Exception:
            continue
    return None


def _resolve_raster_geom_crs(
    tif_crs: Optional[RioCRS],
    ref_h: int,
    ref_w: int,
    ref_transform: rasterio.transform.Affine,
    geojson_path: Path,
) -> Optional[PyprojCRS]:
    py = _raster_crs_to_pyproj(tif_crs)
    if not _tif_crs_needs_epsg_guess(tif_crs):
        return py
    try:
        with open(geojson_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return py
    sample = _geojson_first_coord(gj)
    if sample is None:
        return py
    gx, gy = sample
    src_crs = _get_geojson_crs(gj)
    left, bottom, right, top = rasterio.transform.array_bounds(
        ref_h, ref_w, ref_transform
    )
    cx_r = (left + right) * 0.5
    cy_r = (bottom + top) * 0.5
    from pyproj import Transformer

    best_epsg: Optional[int] = None
    best_d = float("inf")
    for epsg in range(32601, 32661):
        try:
            t = Transformer.from_crs(src_crs, f"EPSG:{epsg}", always_xy=True)
            ex, ny = t.transform(gx, gy)
        except Exception:
            continue
        d = abs(ex - cx_r) + abs(ny - cy_r)
        if d < best_d:
            best_d = d
            best_epsg = epsg
    if best_epsg is not None and best_d < 2500.0:
        return PyprojCRS.from_epsg(best_epsg)
    return py


def _geojson_to_mask(
    geojson_path: Path,
    transform: rasterio.transform.Affine,
    dst_pyproj: Optional[PyprojCRS],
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
            if dst_pyproj is not None and not src_crs.equals(dst_pyproj):
                shp = _reproject_geom(shp, src_crs, dst_pyproj)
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


def _geojsons_to_mask(
    geojson_paths: List[Path],
    transform: rasterio.transform.Affine,
    dst_pyproj: Optional[PyprojCRS],
    height: int,
    width: int,
    class_to_idx: Dict[str, int],
    class_field: str = "class",
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.int64)
    for geojson_path in geojson_paths:
        m = _geojson_to_mask(
            geojson_path=geojson_path,
            transform=transform,
            dst_pyproj=dst_pyproj,
            height=height,
            width=width,
            class_to_idx=class_to_idx,
            class_field=class_field,
        )
        mask = np.where(m > 0, m, mask)
    return mask


def _force_band_hw(arr: np.ndarray, ref_h: int, ref_w: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"ожидался HxW, получено {a.shape}")
    if a.shape[0] == ref_h and a.shape[1] == ref_w:
        return a
    if cv2 is not None:
        return cv2.resize(a, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
    from scipy.ndimage import zoom

    zy = ref_h / a.shape[0]
    zx = ref_w / a.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = zoom(a, (zy, zx), order=1).astype(np.float32)
    oh, ow = out.shape[0], out.shape[1]
    if oh == ref_h and ow == ref_w:
        return out
    if oh >= ref_h and ow >= ref_w:
        y0 = (oh - ref_h) // 2
        x0 = (ow - ref_w) // 2
        return out[y0 : y0 + ref_h, x0 : x0 + ref_w].copy()
    canvas = np.zeros((ref_h, ref_w), dtype=np.float32)
    ch = min(ref_h, oh)
    cw = min(ref_w, ow)
    canvas[:ch, :cw] = out[:ch, :cw]
    return canvas


def _read_band_window_to_ref(
    path: Path,
    win: Window,
    ref_transform: rasterio.transform.Affine,
    ref_crs: Optional[RioCRS],
    out_h: int,
    out_w: int,
    ref_full_h: int,
    ref_full_w: int,
) -> np.ndarray:
    dst_transform = rasterio.windows.transform(win, ref_transform)
    dest = np.zeros((out_h, out_w), dtype=np.float32)
    reproject_ok = False
    with rasterio.open(path) as src:
        try:
            reproject(
                source=rasterio.band(src, 1),
                destination=dest,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=ref_crs,
                resampling=Resampling.bilinear,
            )
            reproject_ok = True
        except Exception:
            reproject_ok = False
        if not reproject_ok and ref_full_h > 0 and ref_full_w > 0:
            wy0 = int(win.row_off * src.height / ref_full_h)
            wx0 = int(win.col_off * src.width / ref_full_w)
            wh = max(1, int(round(win.height * src.height / ref_full_h)))
            ww = max(1, int(round(win.width * src.width / ref_full_w)))
            wy0 = max(0, min(wy0, src.height - 1))
            wx0 = max(0, min(wx0, src.width - 1))
            wh = min(wh, src.height - wy0)
            ww = min(ww, src.width - wx0)
            data = src.read(1, window=Window(wx0, wy0, ww, wh)).astype(np.float32)
            dest = _force_band_hw(data, out_h, out_w)
    return _force_band_hw(dest, out_h, out_w)


def _read_band_aligned_to_ref(
    path: Path,
    ref_transform: rasterio.transform.Affine,
    ref_crs: Optional[RioCRS],
    ref_h: int,
    ref_w: int,
) -> np.ndarray:
    with rasterio.open(path) as src:
        dest = np.zeros((ref_h, ref_w), dtype=np.float32)
        reproject_ok = False
        try:
            reproject(
                source=rasterio.band(src, 1),
                destination=dest,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref_transform,
                dst_crs=ref_crs,
                resampling=Resampling.bilinear,
            )
            reproject_ok = True
        except Exception:
            reproject_ok = False
        if not reproject_ok:
            data = src.read(1).astype(np.float32)
            up, _ = _resize_image(
                data[..., np.newaxis],
                src.height,
                src.width,
                ref_h,
                ref_w,
                src.transform,
            )
            dest = up[..., 0] if up.ndim == 3 else up
    return _force_band_hw(dest, ref_h, ref_w)


def _resize_image(
    image: np.ndarray,
    src_h: int,
    src_w: int,
    dst_h: int,
    dst_w: int,
    transform: rasterio.transform.Affine,
) -> Tuple[np.ndarray, rasterio.transform.Affine]:
    if cv2 is not None:
        resized = cv2.resize(image, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
    else:
        from scipy.ndimage import zoom

        factors = (dst_h / src_h, dst_w / src_w, 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resized = zoom(image, factors, order=1)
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
    return resized, new_transform


class LiHillshadeDataset(Dataset):
    def __init__(
        self,
        pairs: List[LiPair],
        class_names: Optional[List[str]] = None,
        chunk_size: Tuple[int, int] = (512, 512),
        transform_aug: Optional[Callable] = None,
        normalize: Optional[Callable] = None,
        cache: bool = False,
        class_field: str = "class",
        filter_empty: bool = True,
        random_crop: bool = True,
        random_crop_tries: int = 1,
        min_fg_pixels: int = 1,
        eval_window_mode: str = "center",
        eval_stride: Optional[int] = None,
        eval_max_windows: Optional[int] = None,
    ) -> None:
        if filter_empty:
            pairs = filter_empty_pairs(pairs, class_names, class_field, verbose=True)
        self.pairs = pairs
        self.class_names = class_names or CLASS_NAMES
        self.class_to_idx = _build_class_to_idx(self.class_names)
        self.chunk_size = chunk_size
        self.transform_aug = transform_aug
        self.normalize = normalize
        self.cache = cache
        self.class_field = class_field
        self.random_crop = random_crop
        self.random_crop_tries = max(1, int(random_crop_tries))
        self.min_fg_pixels = max(1, int(min_fg_pixels))
        self.eval_window_mode = str(eval_window_mode or "center").strip().lower()
        self.eval_stride = int(eval_stride) if eval_stride is not None else None
        self.eval_max_windows = (
            int(eval_max_windows) if eval_max_windows is not None else None
        )
        if self.eval_window_mode == "max_fg" and self.eval_max_windows is None:
            self.eval_max_windows = 24
        self._cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._mask_dst_crs: Dict[Tuple[str, str], Optional[PyprojCRS]] = {}
        self._eval_window_cache: Dict[int, Window] = {}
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
        g = pair.group
        chsz_h, chsz_w = self.chunk_size
        geojson_paths = pair.geojson_paths if hasattr(pair, "geojson_paths") else [pair.geojson_path]
        cache_key = (
            str(g.c_path.resolve()),
            "|".join(sorted(str(p.resolve()) for p in geojson_paths)),
        )

        with rasterio.open(g.c_path) as src_c:
            ref_h, ref_w = src_c.height, src_c.width
            transform = src_c.transform
            tif_crs = src_c.crs

            if cache_key not in self._mask_dst_crs:
                self._mask_dst_crs[cache_key] = _resolve_raster_geom_crs(
                    tif_crs, ref_h, ref_w, transform, geojson_paths[0]
                )
            dst_py = self._mask_dst_crs[cache_key]
            if dst_py is None:
                dst_py = _raster_crs_to_pyproj(tif_crs)

            use_window = ref_h >= chsz_h and ref_w >= chsz_w
            if use_window:
                if self.random_crop:
                    best_pack = None
                    best_fg = -1
                    tries = self.random_crop_tries
                    for _ in range(tries):
                        row0 = int(np.random.randint(0, ref_h - chsz_h + 1))
                        col0 = int(np.random.randint(0, ref_w - chsz_w + 1))
                        win = Window(col0, row0, chsz_w, chsz_h)
                        out_h, out_w = chsz_h, chsz_w
                        bands_try = [src_c.read(1, window=win, out_dtype=np.float32)]
                        for p in (g.ch_path, g.g_path, g.i_path):
                            bands_try.append(
                                _read_band_window_to_ref(
                                    p, win, transform, tif_crs, out_h, out_w, ref_h, ref_w
                                )
                            )
                        image_try = np.stack(bands_try, axis=-1)
                        mt_try = rasterio.windows.transform(win, transform)
                        mask_try = _geojsons_to_mask(
                            geojson_paths,
                            mt_try,
                            dst_py,
                            out_h,
                            out_w,
                            self.class_to_idx,
                            self.class_field,
                        )
                        fg = int((mask_try > 0).sum())
                        if fg > best_fg:
                            best_fg = fg
                            best_pack = (image_try, mt_try, mask_try, out_h, out_w)
                        if fg >= self.min_fg_pixels:
                            break
                    assert best_pack is not None
                    image, mask_transform, mask, height, width = best_pack
                else:
                    win = self._eval_window_cache.get(idx)
                    if win is None:
                        win = self._pick_eval_window(
                            idx=idx,
                            ref_h=ref_h,
                            ref_w=ref_w,
                            ch_h=chsz_h,
                            ch_w=chsz_w,
                            transform=transform,
                            tif_crs=tif_crs,
                            geojson_paths=geojson_paths,
                            dst_py=dst_py,
                        )
                        self._eval_window_cache[idx] = win
                    row0 = int(win.row_off)
                    col0 = int(win.col_off)
                    win = Window(col0, row0, chsz_w, chsz_h)
                    out_h, out_w = chsz_h, chsz_w
                    bands = [src_c.read(1, window=win, out_dtype=np.float32)]
                    for p in (g.ch_path, g.g_path, g.i_path):
                        bands.append(
                            _read_band_window_to_ref(
                                p, win, transform, tif_crs, out_h, out_w, ref_h, ref_w
                            )
                        )
                    image = np.stack(bands, axis=-1)
                    mask_transform = rasterio.windows.transform(win, transform)
                    height, width = out_h, out_w
                    mask = None
            else:
                bands = []
                for i, p in enumerate((g.c_path, g.ch_path, g.g_path, g.i_path)):
                    if i == 0:
                        data = src_c.read(1).astype(np.float32)
                        data = _force_band_hw(data, ref_h, ref_w)
                    else:
                        data = _read_band_aligned_to_ref(
                            p, transform, tif_crs, ref_h, ref_w
                        )
                    bands.append(data)
                image = np.stack(bands, axis=-1)
                height, width = ref_h, ref_w
                if (height, width) != (chsz_h, chsz_w):
                    image, mask_transform = _resize_image(
                        image, height, width, chsz_h, chsz_w, transform
                    )
                    height, width = chsz_h, chsz_w
                else:
                    mask_transform = transform
                mask = None

        vmin = image.min(axis=(0, 1), keepdims=True)
        vmax = image.max(axis=(0, 1), keepdims=True)
        denom = np.where(vmax - vmin > 0, vmax - vmin, 1.0)
        image = (image - vmin) / denom

        if mask is None:
            mask = _geojsons_to_mask(
                geojson_paths,
                mask_transform,
                dst_py,
                height,
                width,
                self.class_to_idx,
                self.class_field,
            )
        return image, mask

    def _pick_eval_window(
        self,
        idx: int,
        ref_h: int,
        ref_w: int,
        ch_h: int,
        ch_w: int,
        transform: rasterio.transform.Affine,
        tif_crs: Optional[RioCRS],
        geojson_paths: List[Path],
        dst_py: Optional[PyprojCRS],
    ) -> Window:
        center_win = Window(
            max(0, (ref_w - ch_w) // 2),
            max(0, (ref_h - ch_h) // 2),
            ch_w,
            ch_h,
        )
        if self.eval_window_mode != "max_fg":
            return center_win
        stride = self.eval_stride
        if stride is None or stride <= 0:
            stride = max(1, min(ch_h, ch_w) // 2)
        row_starts = self._grid_starts(ref_h, ch_h, stride)
        col_starts = self._grid_starts(ref_w, ch_w, stride)
        all_windows = [(r, c) for r in row_starts for c in col_starts]
        eval_windows = all_windows
        if self.eval_max_windows is not None and self.eval_max_windows > 0:
            if len(all_windows) > self.eval_max_windows:
                eval_windows = []
                if self.eval_max_windows == 1:
                    eval_windows = [all_windows[len(all_windows) // 2]]
                else:
                    denom = self.eval_max_windows - 1
                    last = len(all_windows) - 1
                    used = set()
                    for i in range(self.eval_max_windows):
                        pos = int(round(i * last / denom))
                        if pos in used:
                            continue
                        used.add(pos)
                        eval_windows.append(all_windows[pos])
                if not eval_windows:
                    eval_windows = all_windows[: self.eval_max_windows]
        best_win = center_win
        best_fg = -1
        for row0, col0 in eval_windows:
            win = Window(col0, row0, ch_w, ch_h)
            mt = rasterio.windows.transform(win, transform)
            mask = _geojsons_to_mask(
                geojson_paths,
                mt,
                dst_py,
                ch_h,
                ch_w,
                self.class_to_idx,
                self.class_field,
            )
            fg = int((mask > 0).sum())
            if fg > best_fg:
                best_fg = fg
                best_win = win
        return best_win

    @staticmethod
    def _grid_starts(full: int, chunk: int, stride: int) -> List[int]:
        if full <= chunk:
            return [0]
        vals = list(range(0, full - chunk + 1, stride))
        if vals[-1] != full - chunk:
            vals.append(full - chunk)
        return vals

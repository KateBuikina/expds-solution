"""
dataset.py
----------
PyTorch Dataset для семантической сегментации археологических объектов.

Входные данные:
  • TIFF-чанки (многоканальные, загружаются через rasterio)
  • GeoJSON-разметка (полигоны/точки объектов с полем класса)

Выход:
  • image : FloatTensor (C, H, W) — нормализованный растр
  • mask  : LongTensor  (H, W)   — индексы классов [0, num_classes)
"""

from __future__ import annotations

from shapely.geometry import shape, mapping

import json
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from pyproj import CRS

# rasterio
try:
    import rasterio
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    from rasterio.windows import Window
except ImportError as e:
    raise ImportError("Установите rasterio: pip install rasterio") from e

# Shapely
try:
    from shapely.geometry import shape, mapping
    from shapely.ops import unary_union
except ImportError as e:
    raise ImportError("Установите shapely: pip install shapely") from e

from my_utils.file_scanner import FilePair


# ===========================================================================
# Вспомогательные функции
# ===========================================================================

CLASS_NAMES: List[str] = [
    "background",
    "kurgany_tselye",
    "kurgany_povrezhdennye",
    "gorodishcha",
    "fortifikatsii",
    "arkhitektury",
]

CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def has_objects(
        pair: FilePair,
        class_to_idx: Optional[Dict[str, int]] = None,
        class_field: str = "class",
) -> bool:
    """Проверяет наличие объектов (не background) в паре."""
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
        pairs: List[FilePair],
        class_names: Optional[List[str]] = None,
        class_field: str = "class",
        verbose: bool = True,
) -> List[FilePair]:
    """Фильтрует пары, оставляя только те, где есть объекты."""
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


def _build_class_to_idx(class_names: List[str]) -> Dict[str, int]:
    return {name: idx for idx, name in enumerate(class_names)}


def _match_channel_count(image: np.ndarray, target_c: int) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] == target_c:
        return image
    c = image.shape[2]
    if c < target_c:
        pad = np.zeros((*image.shape[:2], target_c - c), dtype=image.dtype)
        return np.concatenate([image, pad], axis=2)
    return image[:, :, :target_c]


def _get_geojson_crs(gj: dict) -> CRS:
    """Извлекает CRS из GeoJSON. Если не указан — использует стандарт WGS84 (EPSG:4326)."""
    crs_info = gj.get("crs")
    if crs_info is None:
        return CRS.from_epsg(4326)
    try:
        name = crs_info.get("properties", {}).get("name", "")
        return CRS.from_user_input(name)
    except Exception as e:
        print(f"Ошибка определения CRS GeoJSON: {str(e)} — используем WGS84")
        return CRS.from_epsg(4326)


def _reproject_geom(geom, src_crs, dst_crs):
    """Перепроецирует Shapely-геометрию из src_crs в dst_crs."""
    from pyproj import Transformer
    from shapely.ops import transform as shp_transform

    if src_crs == dst_crs:
        return geom

    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    return shp_transform(transformer.transform, geom)


def _geojson_to_mask(
    geojson_path: Path,
    transform,
    tif_crs: CRS,  # Явно указали тип для ясности
    height: int,
    width: int,
    class_to_idx: Dict[str, int],
    class_field: str = "class",
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.int64)

    # 1. Исправили порядок: сначала загружаем GeoJSON, потом получаем его CRS
    try:
        with open(geojson_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Ошибка загрузки GeoJSON {geojson_path}: {str(e)}") from e

    features = gj.get("features", [])
    if not features:
        return mask

    # 2. Удалили дублирующий расчет src_crs и используем корректную переменную gj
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

            # 3. Исправили проверку CRS и перепроекцию
            if src_crs is not None and tif_crs is not None and src_crs != tif_crs:
                shp = _reproject_geom(shp, src_crs, tif_crs)  # Используем переданный tif_crs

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
    transform,
    tif_crs: CRS,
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
            tif_crs=tif_crs,
            height=height,
            width=width,
            class_to_idx=class_to_idx,
            class_field=class_field,
        )
        mask = np.where(m > 0, m, mask)
    return mask


def _class_from_filename(path: Path, class_to_idx: Dict[str, int]) -> int:
    """
    Определяет индекс класса по имени GeoJSON файла.

    НОВАЯ ЛОГИКА:
    Класс берется из ИМЕНИ ФАЙЛА, потому что в properties.class его нет!

    Примеры:
        Шумгора_Sp_городища.geojson           -> gorodishcha
        Юшково_Li_курганы_поврежденные.geojson -> kurgany_povrezhdennye
        Демидовка_SpOr_курганы_целые.geojson   -> kurgany_tselye
    """
    # Таблица ключевых слов -> имя класса
    KEYWORDS = {
        # городища
        "городищ": "gorodishcha",
        "gorodish": "gorodishcha",

        # курганы целые
        "целые": "kurgany_tselye",
        "целый": "kurgany_tselye",
        "tselye": "kurgany_tselye",
        "tsel": "kurgany_tselye",

        # курганы повреждённые (ВАЖНО: проверяем ПЕРЕД "курган")
        "поврежд": "kurgany_povrezhdennye",
        "povr": "kurgany_povrezhdennye",
        "damaged": "kurgany_povrezhdennye",

        # фортификации
        "фортифик": "fortifikatsii",
        "fortif": "fortifikatsii",

        # архитектура
        "архитект": "arkhitektury",
        "arkhit": "arkhitektury",
    }

    stem_lower = path.stem.lower()

    # ВАЖНО: Сначала проверяем "поврежденные", потом "курганы"
    # Иначе "курганы_поврежденные" попадет в "kurgany_tselye"!

    for keyword, class_name in KEYWORDS.items():
        if keyword in stem_lower:
            idx = class_to_idx.get(class_name, 0)
            # Отладка
            if idx == 0 and class_name != "background":
                print(f"[dataset] WARNING: Class '{class_name}' not in class_to_idx, using background")
            return idx

    # Не распознали - фон
    print(f"[dataset] WARNING: Could not determine class from filename: '{path.name}' -> background")
    return 0


# ===========================================================================
# ArchaeologicalDataset
# ===========================================================================

class ArchaeologicalDataset(Dataset):
    """
    Dataset для пар TIFF + GeoJSON.

    Parameters
    ----------
    pairs : list[FilePair]
        Список пар (tif_path, geojson_path).
    class_names : list[str]
        Порядок классов; index 0 = background.
    chunk_size : tuple[int, int]
        (H, W) целевого чанка; если TIFF другого размера — масштабируется.
    transform : callable | None
        Albumentations-трансформ (или любой callable image+mask → dict).
    normalize : callable | None
        Нормализация изображения (image → image).
    cache : bool
        Кэшировать ли данные в ОЗУ.
    class_field : str
        Поле properties GeoJSON с именем класса.
    """

    def __init__(
        self,
        pairs: List[FilePair],
        class_names: Optional[List[str]] = None,
        chunk_size: Tuple[int, int] = (512, 512),
        transform: Optional[Callable] = None,
        normalize: Optional[Callable] = None,
        cache: bool = False,
        class_field: str = "class",
        filter_empty: bool = True,
        num_channels: Optional[int] = None,
        random_crop: bool = True,
        random_crop_tries: int = 1,
        min_fg_pixels: int = 1,
    ) -> None:
        # Фильтрация пустых пар
        if filter_empty:
            pairs = filter_empty_pairs(pairs, class_names, class_field, verbose=True)

        self.pairs = pairs
        self.class_names = class_names or CLASS_NAMES
        self.class_to_idx = _build_class_to_idx(self.class_names)
        self.chunk_size = chunk_size  # (H, W)
        self.transform = transform
        self.normalize = normalize
        self.cache = cache
        self.class_field = class_field
        self.num_channels = num_channels
        self.random_crop = random_crop
        self.random_crop_tries = max(1, int(random_crop_tries))
        self.min_fg_pixels = max(1, int(min_fg_pixels))

        self._cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        if not pairs:
            raise ValueError("Список пар пуст — нечего загружать.")

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        use_cache = self.cache and not self.random_crop
        if use_cache and idx in self._cache:
            image, mask = self._cache[idx]
        else:
            image, mask = self._load_pair(idx)
            if use_cache:
                self._cache[idx] = (image.copy(), mask.copy())

        # Аугментации (Albumentations ожидает HWC uint8/float32)
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        # Нормализация
        if self.normalize is not None:
            image = self.normalize(image=image)["image"]

        # HWC → CHW, float32
        if image.ndim == 2:
            image = image[..., np.newaxis]
        image = image.transpose(2, 0, 1).astype(np.float32)

        image_tensor = torch.from_numpy(image)
        mask_tensor = torch.from_numpy(mask.astype(np.int64))

        return {"image": image_tensor, "mask": mask_tensor}

    # ------------------------------------------------------------------
    # Вспомогательные методы
    # ------------------------------------------------------------------


    def _load_pair(self, idx: int):
        pair = self.pairs[idx]
        ch, cw = self.chunk_size

        with rasterio.open(pair.tif_path) as src:
            ref_h, ref_w = src.height, src.width
            base_transform = src.transform
            tif_crs = src.crs

            if ref_h >= ch and ref_w >= cw:
                geo_paths = pair.geojson_paths if hasattr(pair, "geojson_paths") else [pair.geojson_path]
                if self.random_crop:
                    best_pack = None
                    best_fg = -1
                    tries = self.random_crop_tries
                    for _ in range(tries):
                        row0 = int(np.random.randint(0, ref_h - ch + 1))
                        col0 = int(np.random.randint(0, ref_w - cw + 1))
                        win = Window(col0, row0, cw, ch)
                        data_try = src.read(window=win, out_dtype=np.float32)
                        gt_try = rasterio.windows.transform(win, base_transform)
                        mask_try = _geojsons_to_mask(
                            geojson_paths=geo_paths,
                            transform=gt_try,
                            tif_crs=tif_crs,
                            height=ch,
                            width=cw,
                            class_to_idx=self.class_to_idx,
                            class_field=self.class_field,
                        )
                        fg = int((mask_try > 0).sum())
                        if fg > best_fg:
                            best_fg = fg
                            best_pack = (data_try, gt_try, mask_try)
                        if fg >= self.min_fg_pixels:
                            break
                    assert best_pack is not None
                    data, geo_transform, mask = best_pack
                else:
                    row0 = max(0, (ref_h - ch) // 2)
                    col0 = max(0, (ref_w - cw) // 2)
                    win = Window(col0, row0, cw, ch)
                    data = src.read(window=win, out_dtype=np.float32)
                    geo_transform = rasterio.windows.transform(win, base_transform)
                    mask = None
                height, width = ch, cw
            else:
                data = src.read(out_dtype=np.float32)
                geo_transform = base_transform
                height, width = ref_h, ref_w
                mask = None

        image = data.transpose(1, 2, 0).astype(np.float32)
        vmin = image.min(axis=(0, 1), keepdims=True)
        vmax = image.max(axis=(0, 1), keepdims=True)
        denom = np.where(vmax - vmin > 0, vmax - vmin, 1.0)
        image = (image - vmin) / denom

        if ref_h < ch or ref_w < cw:
            if (height, width) != (ch, cw):
                image, geo_transform = self._resize_image(
                    image, height, width, ch, cw, geo_transform
                )
                height, width = ch, cw

        if self.num_channels is not None and image.ndim == 3:
            image = _match_channel_count(image, self.num_channels)

        if mask is None:
            geo_paths = pair.geojson_paths if hasattr(pair, "geojson_paths") else [pair.geojson_path]
            mask = _geojsons_to_mask(
                geojson_paths=geo_paths,
                transform=geo_transform,
                tif_crs=tif_crs,
                height=height,
                width=width,
                class_to_idx=self.class_to_idx,
                class_field=self.class_field,
            )
        return image, mask

    @staticmethod
    def _resize_image(
        image: np.ndarray,
        src_h: int,
        src_w: int,
        dst_h: int,
        dst_w: int,
        transform: rasterio.transform.Affine,
    ) -> Tuple[np.ndarray, rasterio.transform.Affine]:
        """Билинейный ресайз с обновлением аффинного преобразования."""
        try:
            import cv2  # быстрый ресайз

            resized = cv2.resize(image, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        except ImportError:
            # Fallback: scipy
            from scipy.ndimage import zoom

            factors = (dst_h / src_h, dst_w / src_w, 1.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                resized = zoom(image, factors, order=1)

        # Пересчёт трансформа: масштабируем пиксельный размер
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

    # ------------------------------------------------------------------
    # Отладка
    # ------------------------------------------------------------------

    def summary(self) -> str:
        lines = [
            f"ArchaeologicalDataset",
            f"  samples     : {len(self.pairs)}",
            f"  chunk_size  : {self.chunk_size}",
            f"  classes     : {self.class_names}",
            f"  augmentation: {self.transform is not None}",
            f"  cache       : {self.cache}",
        ]
        return "\n".join(lines)

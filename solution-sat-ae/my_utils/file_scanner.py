"""
my_utils/file_scanner.py
---------------------
Поиск пар TIFF + GeoJSON: спутник (SpOr) и аэрофотосъёмка (Ae).
Исключается LiDAR (Li).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence


@dataclass
class FilePair:
    """Пара: растровый чанк + разметка региона."""

    tif_path: Path
    geojson_paths: List[Path]

    def __repr__(self) -> str:
        return f"FilePair(tif={self.tif_path.name}, geojson_count={len(self.geojson_paths)})"

    @property
    def geojson_path(self) -> Path:
        if not self.geojson_paths:
            raise IndexError("geojson_paths is empty")
        return self.geojson_paths[0]


def _normalize_filter_keywords(
    filter_keyword: str | None,
    filter_keywords: Sequence[str] | None,
) -> tuple[str, ...]:
    if filter_keywords is not None:
        t = tuple(str(k).strip() for k in filter_keywords if str(k).strip())
        if t:
            return t
    if filter_keyword is not None and str(filter_keyword).strip():
        return (str(filter_keyword).strip(),)
    return ("SpOr", "Ae")


def _normalize_token(s: str) -> str:
    s = s.lower().replace("-", "_").replace(" ", "_")
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _drop_numeric_prefix(stem: str) -> str:
    return re.sub(r"^\d+_", "", stem, count=1)


def _detect_modality_token(s: str) -> Optional[str]:
    sl = s.lower()
    if "_li_" in sl or sl.startswith("li_"):
        return "li"
    if "_ae_" in sl or sl.startswith("ae_"):
        return "ae"
    if "_spor_" in sl or "spor_" in sl or sl.startswith("sp_") or "_sp_" in sl:
        return "sp"
    return None


def _site_token_from_stem(stem: str) -> str:
    stem_l = _normalize_token(_drop_numeric_prefix(stem))
    parts = re.split(r"_(?:spor|sp|ae|li|la|or)_", stem_l, maxsplit=1)
    token = parts[0] if parts else stem_l
    return _normalize_token(token)


def _is_name_match(tif_stem: str, geo_stem: str) -> bool:
    t = _site_token_from_stem(tif_stem)
    g = _site_token_from_stem(geo_stem)
    if not t or not g:
        return False
    if t == g:
        return True
    if len(t) >= 6 and t in g:
        return True
    if len(g) >= 6 and g in t:
        return True
    return False


def _geo_matches_tif(tif: Path, geo: Path) -> bool:
    tif_mod = _detect_modality_token(str(tif).lower())
    geo_mod = _detect_modality_token(geo.name.lower())
    if tif_mod in ("sp", "ae") and geo_mod in ("sp", "ae") and tif_mod != geo_mod:
        return False
    return _is_name_match(tif.stem, geo.stem)


class FileScanner:
    def __init__(
        self,
        root_dir: str | Path,
        filter_keyword: str | None = None,
        filter_keywords: Sequence[str] | None = None,
        tif_extensions: tuple[str, ...] = (".tif", ".tiff"),
        geojson_extension: str = ".geojson",
        pair_all_geojson_in_region: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.filter_keywords = _normalize_filter_keywords(filter_keyword, filter_keywords)
        self.tif_extensions = tif_extensions
        self.geojson_extension = geojson_extension
        self.pair_all_geojson_in_region = pair_all_geojson_in_region

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Директория не найдена: {self.root_dir.resolve()}")

    @classmethod
    def from_data_cfg(cls, root_dir: str | Path, data_cfg: dict[str, Any]) -> FileScanner:
        pair_all = bool(data_cfg.get("pair_all_geojson_in_region", False))
        fks = data_cfg.get("filter_keywords")
        if fks is not None:
            return cls(root_dir, filter_keywords=fks, pair_all_geojson_in_region=pair_all)
        fk = data_cfg.get("filter_keyword")
        if fk is not None:
            return cls(root_dir, filter_keyword=str(fk), pair_all_geojson_in_region=pair_all)
        return cls(root_dir, pair_all_geojson_in_region=pair_all)

    def scan(self) -> List[FilePair]:
        tif_files = self._find_tiff_files()
        geojson_files = self._find_training_geojson()

        kws = ", ".join(self.filter_keywords)
        print(f"[FileScanner] Found {len(tif_files)} TIFF (маркеры в пути: {kws})")
        print(f"[FileScanner] Found {len(geojson_files)} GeoJSON (Sp/SpOr или Ae в имени, без Li)")

        def get_region(path: Path) -> str:
            try:
                relative = path.relative_to(self.root_dir)
                return relative.parts[0] if relative.parts else "unknown"
            except ValueError:
                return "unknown"

        tif_by_region: defaultdict[str, list] = defaultdict(list)
        geo_by_region: defaultdict[str, list] = defaultdict(list)

        for tif in tif_files:
            tif_by_region[get_region(tif)].append(tif)

        for geo in geojson_files:
            geo_by_region[get_region(geo)].append(geo)

        pairs: List[FilePair] = []
        unmatched: List[Path] = []

        for region, tifs in tif_by_region.items():
            geos = geo_by_region.get(region, [])

            if not geos:
                print(f"[FileScanner] WARNING: Region '{region}' has {len(tifs)} TIFF but 0 GeoJSON")
                unmatched.extend(tifs)
                continue

            geos_sorted = sorted(set(geos))
            for tif in tifs:
                if self.pair_all_geojson_in_region:
                    matched = geos_sorted
                else:
                    matched = [g for g in geos_sorted if _geo_matches_tif(tif, g)]
                if not matched:
                    unmatched.append(tif)
                    continue
                pairs.append(FilePair(tif_path=tif, geojson_paths=matched))

        pairs.sort(key=lambda p: str(p.tif_path))

        if unmatched:
            names = [p.name for p in unmatched[:10]]
            suffix = f" ... и ещё {len(unmatched) - 10}" if len(unmatched) > 10 else ""
            print(f"[FileScanner] WARNING: No matching GeoJSON for {len(unmatched)} TIF files: {names}{suffix}")

        if not pairs:
            raise RuntimeError(f"[FileScanner] Не найдено ни одной пары (директория: {self.root_dir})")

        print(f"[FileScanner] Created {len(pairs)} pairs")
        return pairs

    def scan_report(self) -> str:
        pairs = self.scan()
        kws = ", ".join(self.filter_keywords)
        lines = [
            f"[FileScanner] Директория: {self.root_dir}",
            f"[FileScanner] Маркеры TIFF в пути: {kws}",
            f"[FileScanner] GeoJSON: Sp/SpOr или Ae в имени (без Li)",
            f"[FileScanner] Найдено пар: {len(pairs)}",
        ]
        for i, p in enumerate(pairs[:20]):
            lines.append(f"  [{i:>4}] {p.tif_path.relative_to(self.root_dir)}")
        if len(pairs) > 20:
            lines.append(f"  ... и ещё {len(pairs) - 20} пар")
        return "\n".join(lines)

    def _find_tiff_files(self) -> List[Path]:
        found: List[Path] = []
        for ext in self.tif_extensions:
            for path in self.root_dir.rglob(f"*{ext}"):
                s = str(path).lower()
                if any(kw.lower() in s for kw in self.filter_keywords):
                    found.append(path)
        return sorted(set(found))

    def _find_training_geojson(self) -> List[Path]:
        found: List[Path] = []
        for path in self.root_dir.rglob(f"*{self.geojson_extension}"):
            name_lower = path.name.lower()

            has_satellite = (
                "sp_" in name_lower
                or "spor_" in name_lower
                or name_lower.startswith("sp_")
                or "_sp_" in name_lower
                or "_spor_" in name_lower
            )
            has_aero = "ae_" in name_lower or "_ae_" in name_lower or name_lower.startswith("ae_")
            has_lidar = "li_" in name_lower or "_li_" in name_lower

            if (has_satellite or has_aero) and not has_lidar:
                found.append(path)

        return sorted(set(found))


if __name__ == "__main__":
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else "."
    scanner = FileScanner(root_dir=root)
    print(scanner.scan_report())

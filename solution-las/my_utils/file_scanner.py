from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Sequence


@dataclass
class LasPair:
    las_path: Path
    geojson_path: Path

    def __repr__(self) -> str:
        return f"LasPair(las={self.las_path.name}, geojson={self.geojson_path.name})"


def _normalize_filter_keywords(
    filter_keyword: str | None,
    filter_keywords: Sequence[str] | None,
) -> tuple[str, ...]:
    if filter_keywords is not None:
        t = tuple(k for k in filter_keywords if k)
        if t:
            return t
    if filter_keyword is not None and str(filter_keyword).strip():
        return (str(filter_keyword).strip(),)
    return ("La", "Li")


def _path_has_keyword(path: Path, keywords: tuple[str, ...]) -> bool:
    s = str(path).lower()
    for kw in keywords:
        k = kw.lower().strip()
        if not k:
            continue
        if f"_{k}_" in s or f"_{k}." in s or f"/{k}_" in s or f"\\{k}_" in s:
            return True
        if s.endswith(f"_{k}.las") or s.endswith(f"_{k}.laz"):
            return True
    return False


def _is_la_geojson(path: Path) -> bool:
    n = path.name.lower()
    return (
        "_la_" in n
        or "_li_" in n
        or n.startswith("la_")
        or n.startswith("li_")
    )


class LasFileScanner:
    def __init__(
        self,
        root_dir: str | Path,
        filter_keyword: str | None = None,
        filter_keywords: Sequence[str] | None = None,
        las_extensions: tuple[str, ...] = (".las", ".laz"),
        geojson_extension: str = ".geojson",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.filter_keywords = _normalize_filter_keywords(filter_keyword, filter_keywords)
        self.las_extensions = las_extensions
        self.geojson_extension = geojson_extension
        if not self.root_dir.exists():
            raise FileNotFoundError(
                f"Директория не найдена: {self.root_dir.resolve()}"
            )

    @classmethod
    def from_data_cfg(cls, root_dir: str | Path, data_cfg: dict[str, Any]) -> LasFileScanner:
        fks = data_cfg.get("filter_keywords")
        if fks is not None:
            return cls(root_dir, filter_keywords=fks)
        fk = data_cfg.get("filter_keyword")
        if fk is not None:
            return cls(root_dir, filter_keyword=str(fk))
        return cls(root_dir)

    def scan(self) -> List[LasPair]:
        las_files = self._find_las_files()
        geojson_files = self._find_training_geojson()
        kws = ", ".join(self.filter_keywords)
        print(f"[LasFileScanner] Found {len(las_files)} LAS/LAZ ({kws} in path)")
        print(f"[LasFileScanner] Found {len(geojson_files)} GeoJSON (La/Li)")

        def get_region(path: Path) -> str:
            try:
                relative = path.relative_to(self.root_dir)
                return relative.parts[0] if relative.parts else "unknown"
            except ValueError:
                return "unknown"

        las_by_region: defaultdict[str, list] = defaultdict(list)
        geo_by_region: defaultdict[str, list] = defaultdict(list)
        for p in las_files:
            las_by_region[get_region(p)].append(p)
        for p in geojson_files:
            geo_by_region[get_region(p)].append(p)

        pairs: List[LasPair] = []
        unmatched: List[Path] = []
        for region, lases in las_by_region.items():
            geos = geo_by_region.get(region, [])
            if not geos:
                print(f"[LasFileScanner] WARNING: Region '{region}' has LAS but 0 GeoJSON")
                unmatched.extend(lases)
                continue
            for las in lases:
                for geo in geos:
                    pairs.append(LasPair(las_path=las, geojson_path=geo))
        pairs.sort(key=lambda p: str(p.las_path))
        if unmatched:
            names = [p.name for p in unmatched[:10]]
            suffix = f" ... +{len(unmatched) - 10}" if len(unmatched) > 10 else ""
            print(f"[LasFileScanner] WARNING: No GeoJSON for {len(unmatched)} LAS: {names}{suffix}")
        if not pairs:
            raise RuntimeError(
                f"[LasFileScanner] Нет пар (директория: {self.root_dir})"
            )
        print(f"[LasFileScanner] Created {len(pairs)} pairs")
        return pairs

    def _find_las_files(self) -> List[Path]:
        found: List[Path] = []
        for ext in self.las_extensions:
            for path in self.root_dir.rglob(f"*{ext}"):
                if _path_has_keyword(path, self.filter_keywords):
                    found.append(path)
        return sorted(set(found))

    def _find_training_geojson(self) -> List[Path]:
        found: List[Path] = []
        for path in self.root_dir.rglob(f"*{self.geojson_extension}"):
            if "extra" in path.parts:
                continue
            if _is_la_geojson(path):
                found.append(path)
        return sorted(set(found))

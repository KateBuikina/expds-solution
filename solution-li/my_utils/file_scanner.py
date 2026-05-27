from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Optional, Sequence, Set, Tuple

_TIF_EXT = {".tif", ".tiff", ".TIF", ".TIFF"}

_SUFFIX_ORDER: Tuple[Tuple[str, str], ...] = (
    ("_ch", "ch"),
    ("_c", "c"),
    ("_g", "g"),
    ("_i", "i"),
)


@dataclass
class LiHillshadeGroup:
    c_path: Path
    ch_path: Path
    g_path: Path
    i_path: Path


@dataclass
class LiPair:
    group: LiHillshadeGroup
    geojson_paths: List[Path]

    def __repr__(self) -> str:
        return f"LiPair(c={self.group.c_path.name}, geojson_count={len(self.geojson_paths)})"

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
        return tuple(str(k).strip() for k in filter_keywords if str(k).strip())
    if filter_keyword is not None and str(filter_keyword).strip():
        return (str(filter_keyword).strip(),)
    return ("Li",)


def _path_has_keyword(path: Path, keywords: tuple[str, ...]) -> bool:
    if not keywords:
        return True
    s = str(path).lower()
    stem_l = path.stem.lower()
    parts_lower = [p.lower() for p in path.parts]
    for kw in keywords:
        k = kw.lower().strip()
        if not k:
            continue
        if f"_{k}_" in s or f"_{k}." in s or f"/{k}_" in s or f"\\{k}_" in s:
            return True
        if s.endswith(f"_{k}.tif") or s.endswith(f"_{k}.tiff"):
            return True
        if k == "li":
            if "lidar" in s or "hillshade" in s or "hilshade" in s or "hillshed" in s:
                return True
            if k in parts_lower:
                return True
            if "_li_" in stem_l or stem_l.startswith("li_"):
                return True
    return False


def _stem_base_and_kind(stem: str) -> Optional[Tuple[str, str]]:
    sl = stem.lower()
    for suf, kind in _SUFFIX_ORDER:
        if sl.endswith(suf.lower()):
            return stem[: -len(suf)], kind
    return None


def _canonical_cluster_base(raw_base: str) -> str:
    return re.sub(r"^\d+_", "", raw_base, count=1).lower()


def _is_anchor_c_stem(stem: str) -> bool:
    parsed = _stem_base_and_kind(stem)
    return parsed is not None and parsed[1] == "c"


def _region_key(path: Path, root: Path) -> str:
    try:
        rel = path.relative_to(root.resolve())
    except ValueError:
        return "__outside__"
    if len(rel.parts) >= 2:
        return rel.parts[0]
    return "__root__"


def _collect_tif_stems_flat(root: Path) -> Dict[str, List[Path]]:
    idx: Dict[str, List[Path]] = defaultdict(list)
    root_r = root.resolve()
    for p in root_r.rglob("*"):
        if not p.is_file() or p.suffix not in _TIF_EXT:
            continue
        idx[p.stem.lower()].append(p)
    return idx


def _pick_channel_scoped(
    candidates: List[Path],
    c_path: Path,
    root: Path,
) -> Optional[Path]:
    if not candidates:
        return None
    c_par = c_path.parent.resolve()
    same_parent = [p for p in candidates if p.parent.resolve() == c_par]
    if same_parent:
        return same_parent[0]
    reg_c = _region_key(c_path, root)
    if reg_c not in ("__outside__", "__root__"):
        same_reg = [p for p in candidates if _region_key(p, root) == reg_c]
        if same_reg:
            return sorted(same_reg, key=lambda x: str(x.resolve()))[0]
    return sorted(candidates, key=lambda x: str(x.resolve()))[0]


def _build_hillshade_clusters(
    root: Path,
) -> Dict[Tuple[str, str], Dict[str, List[Path]]]:
    root_r = root.resolve()
    clusters: Dict[Tuple[str, str], Dict[str, List[Path]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for p in root_r.rglob("*"):
        if not p.is_file() or p.suffix not in _TIF_EXT:
            continue
        parsed = _stem_base_and_kind(p.stem)
        if not parsed:
            continue
        base, kind = parsed
        reg = _region_key(p, root_r)
        key = (reg, _canonical_cluster_base(base))
        clusters[key][kind].append(p)
    return clusters


def _build_hillshade_clusters_flat(
    root: Path,
) -> Dict[str, Dict[str, List[Path]]]:
    root_r = root.resolve()
    out: Dict[str, Dict[str, List[Path]]] = defaultdict(lambda: defaultdict(list))
    for p in root_r.rglob("*"):
        if not p.is_file() or p.suffix not in _TIF_EXT:
            continue
        parsed = _stem_base_and_kind(p.stem)
        if not parsed:
            continue
        base, kind = parsed
        out[_canonical_cluster_base(base)][kind].append(p)
    return out


def _merged_kinds_for_anchor(
    c_path: Path,
    base: str,
    clusters_reg: Dict[Tuple[str, str], Dict[str, List[Path]]],
    clusters_flat: Dict[str, Dict[str, List[Path]]],
    root: Path,
) -> Dict[str, List[Path]]:
    reg = _region_key(c_path, root)
    ckey = _canonical_cluster_base(base)
    kr = (reg, ckey)
    reg_k = clusters_reg.get(kr, {})
    flat_k = clusters_flat.get(ckey, {})
    merged: Dict[str, List[Path]] = defaultdict(list)
    for kind in ("ch", "g", "i"):
        seen: Set[Path] = set()
        for bucket in (reg_k, flat_k):
            for p in bucket.get(kind, []):
                r = p.resolve()
                if r not in seen:
                    seen.add(r)
                    merged[kind].append(p)
    return merged


def _group_from_cluster(
    c_path: Path,
    kinds_lists: Dict[str, List[Path]],
    root: Path,
) -> Optional[LiHillshadeGroup]:
    root_r = root.resolve()
    ch = _pick_channel_scoped(kinds_lists.get("ch", []), c_path, root_r)
    g = _pick_channel_scoped(kinds_lists.get("g", []), c_path, root_r)
    i = _pick_channel_scoped(kinds_lists.get("i", []), c_path, root_r)
    if not ch or not g or not i:
        return None
    return LiHillshadeGroup(
        c_path=c_path.resolve(),
        ch_path=ch.resolve(),
        g_path=g.resolve(),
        i_path=i.resolve(),
    )


def _is_li_geojson(path: Path) -> bool:
    n = path.name.lower()
    return (
        "_li_" in n
        or n.startswith("li_")
    )


def _norm_stem_for_match(stem: str) -> str:
    return re.sub(r"^\d+_", "", stem, count=1).lower()


def _li_site_token(stem_lower: str) -> Optional[str]:
    if not stem_lower:
        return None
    parts = re.split(r"_li_", stem_lower, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) >= 2:
        t = parts[0].strip("_").strip()
        return t if t else None
    return None


def _site_tokens_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    fa = a.replace("-", "_").replace(" ", "_").lower()
    fb = b.replace("-", "_").replace(" ", "_").lower()
    return fa == fb


def _geojson_matches_li_group(grp: LiHillshadeGroup, geo: Path) -> bool:
    stem = grp.c_path.stem
    parsed = _stem_base_and_kind(stem)
    if not parsed:
        return False
    raw_base, kind = parsed
    if kind != "c":
        return False
    cbase = _canonical_cluster_base(raw_base)
    if not cbase:
        return False
    g_stem = _norm_stem_for_match(geo.stem)
    r_tok = _li_site_token(cbase)
    g_tok = _li_site_token(g_stem)
    if r_tok and g_tok and _site_tokens_equal(r_tok, g_tok):
        return True
    raw_l = raw_base.lower()
    if cbase == g_stem or cbase in g_stem or g_stem in cbase:
        return True
    if len(cbase) >= 6 and cbase in g_stem:
        return True
    if len(raw_l) >= 6 and raw_l in g_stem:
        return True
    return False


def hillshade_group_from_anchor(
    c_path: Path,
    search_root: Optional[Path] = None,
) -> Optional[LiHillshadeGroup]:
    c_path = Path(c_path).resolve()
    roots: List[Path] = []
    if search_root is not None:
        roots.append(Path(search_root).resolve())
    else:
        d = c_path.parent
        for _ in range(8):
            roots.append(d.resolve())
            if d == d.parent:
                break
            d = d.parent
    seen: Set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        if not root.is_dir():
            continue
        stem = c_path.stem
        parsed = _stem_base_and_kind(stem)
        if not parsed or parsed[1] != "c":
            continue
        base, _ = parsed
        clusters_reg = _build_hillshade_clusters(root)
        clusters_flat = _build_hillshade_clusters_flat(root)
        merged = _merged_kinds_for_anchor(
            c_path, base, clusters_reg, clusters_flat, root
        )
        g = _group_from_cluster(c_path, merged, root)
        if g is not None:
            return g
    return None


class LiFileScanner:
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
            raise FileNotFoundError(
                f"Директория не найдена: {self.root_dir.resolve()}"
            )

    @classmethod
    def from_data_cfg(cls, root_dir: str | Path, data_cfg: dict[str, Any]) -> LiFileScanner:
        pair_all = bool(data_cfg.get("pair_all_geojson_in_region", False))
        fks = data_cfg.get("filter_keywords")
        if fks is not None:
            return cls(root_dir, filter_keywords=fks, pair_all_geojson_in_region=pair_all)
        fk = data_cfg.get("filter_keyword")
        if fk is not None:
            return cls(root_dir, filter_keyword=str(fk), pair_all_geojson_in_region=pair_all)
        return cls(root_dir, pair_all_geojson_in_region=pair_all)

    def scan(self) -> List[LiPair]:
        groups = self._find_hillshade_groups()
        geojson_files = self._find_training_geojson()
        kws = "(без фильтра пути)" if not self.filter_keywords else ", ".join(self.filter_keywords)
        print(f"[LiFileScanner] Четвёрок _c/_ch/_g/_i: {len(groups)} | маркер: {kws}")
        print(f"[LiFileScanner] GeoJSON: {len(geojson_files)}")
        if not groups:
            self._print_scan_diagnostics()
            raise RuntimeError(
                f"[LiFileScanner] Нет четвёрок _c/_ch/_g/_i под {self.root_dir}. "
                "См. диагностику выше; при необходимости data.filter_keywords: []"
            )

        def get_region(path: Path) -> str:
            try:
                relative = path.relative_to(self.root_dir)
                return relative.parts[0] if relative.parts else "unknown"
            except ValueError:
                return "unknown"

        grp_by_region: DefaultDict[str, List[LiHillshadeGroup]] = defaultdict(list)
        geo_by_region: DefaultDict[str, List[Path]] = defaultdict(list)
        for g in groups:
            grp_by_region[get_region(g.c_path)].append(g)
        for p in geojson_files:
            geo_by_region[get_region(p)].append(p)

        pairs: List[LiPair] = []
        unmatched_grps: List[LiHillshadeGroup] = []
        for region, grps in grp_by_region.items():
            geos = geo_by_region.get(region, [])
            if not geos:
                print(f"[LiFileScanner] WARNING: регион '{region}': четвёрки без GeoJSON")
                unmatched_grps.extend(grps)
                continue
            for grp in grps:
                if self.pair_all_geojson_in_region:
                    pairs.append(LiPair(group=grp, geojson_paths=sorted(set(geos))))
                    continue
                if len(geos) == 1:
                    pairs.append(LiPair(group=grp, geojson_paths=[geos[0]]))
                    continue
                matched = [geo for geo in geos if _geojson_matches_li_group(grp, geo)]
                if not matched:
                    print(
                        f"[LiFileScanner] WARNING: нет GeoJSON по имени для {grp.c_path.name} "
                        f"(регион {region}); пропуск"
                    )
                    unmatched_grps.append(grp)
                    continue
                pairs.append(LiPair(group=grp, geojson_paths=sorted(set(matched))))
        pairs.sort(key=lambda p: str(p.group.c_path))
        if unmatched_grps:
            print(f"[LiFileScanner] WARNING: без корректной пары {len(unmatched_grps)} четвёрок")
        if not pairs:
            raise RuntimeError(
                f"[LiFileScanner] Четвёрок {len(groups)}, но нет пересечения с GeoJSON по регионам "
                f"(корень: {self.root_dir})"
            )
        print(f"[LiFileScanner] Пар: {len(pairs)}")
        return pairs

    def _print_scan_diagnostics(self) -> None:
        root_r = self.root_dir.resolve()
        clusters_reg = _build_hillshade_clusters(root_r)
        clusters_flat = _build_hillshade_clusters_flat(root_r)
        stem_index = _collect_tif_stems_flat(root_r)
        anchor_like = 0
        blocked_kw = 0
        incomplete = 0
        example_anchor: Optional[Path] = None
        example_kinds: Optional[Dict[str, List[Path]]] = None
        for ext in self.tif_extensions:
            for path in self.root_dir.rglob(f"*{ext}"):
                if not _is_anchor_c_stem(path.stem):
                    continue
                anchor_like += 1
                if not _path_has_keyword(path, self.filter_keywords):
                    blocked_kw += 1
                    continue
                parsed = _stem_base_and_kind(path.stem)
                if not parsed:
                    continue
                base, _ = parsed
                merged = _merged_kinds_for_anchor(
                    path, base, clusters_reg, clusters_flat, root_r
                )
                grp = _group_from_cluster(path, merged, root_r)
                if grp is None:
                    incomplete += 1
                    if example_anchor is None:
                        example_anchor = path
                        example_kinds = dict(merged)
        print(
            f"[LiFileScanner] Диагностика: якорей *_c: {anchor_like}; "
            f"отсечено filter_keywords: {blocked_kw}; "
            f"неполная четвёрка в регионе+base: {incomplete}"
        )
        if example_anchor is not None and example_kinds is not None:
            bl = _stem_base_and_kind(example_anchor.stem)
            base_l = _canonical_cluster_base(bl[0]) if bl else ""
            near = sorted(
                k for k in stem_index if k == base_l or k.startswith(base_l + "_")
            )[:24]
            have = {kk: len(v) for kk, v in example_kinds.items()}
            print(
                f"[LiFileScanner] Пример: {example_anchor.name} | регион+base ключ: "
                f"каналы найдено: {have} | stem с тем же base (фрагмент): {near}"
            )

    def _find_hillshade_groups(self) -> List[LiHillshadeGroup]:
        root_r = self.root_dir.resolve()
        clusters_reg = _build_hillshade_clusters(root_r)
        clusters_flat = _build_hillshade_clusters_flat(root_r)
        found: List[LiHillshadeGroup] = []
        seen_c: Set[Path] = set()
        for ext in self.tif_extensions:
            for path in self.root_dir.rglob(f"*{ext}"):
                if not _path_has_keyword(path, self.filter_keywords):
                    continue
                stem = path.stem
                if not _is_anchor_c_stem(stem):
                    continue
                parsed = _stem_base_and_kind(stem)
                if not parsed:
                    continue
                base, _ = parsed
                merged = _merged_kinds_for_anchor(
                    path, base, clusters_reg, clusters_flat, root_r
                )
                grp = _group_from_cluster(path, merged, root_r)
                if grp is None:
                    continue
                key = grp.c_path
                if key in seen_c:
                    continue
                seen_c.add(key)
                found.append(grp)
        return sorted(found, key=lambda g: str(g.c_path))

    def _find_training_geojson(self) -> List[Path]:
        found: List[Path] = []
        for path in self.root_dir.rglob(f"*{self.geojson_extension}"):
            if "extra" in path.parts:
                continue
            if _is_li_geojson(path):
                found.append(path)
        return sorted(set(found))

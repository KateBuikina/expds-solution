from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class LiHillshadeGroup:
    c_path: Path
    ch_path: Path
    g_path: Path
    i_path: Path


_SUFFIX_ORDER: tuple[tuple[str, str], ...] = (
    ("_ch", "ch"),
    ("_c", "c"),
    ("_g", "g"),
    ("_i", "i"),
)


def _stem_base_and_kind(stem: str) -> tuple[str, str] | None:
    sl = stem.lower()
    for suf, kind in _SUFFIX_ORDER:
        if sl.endswith(suf.lower()):
            return stem[: -len(suf)], kind
    return None


def _canonical_cluster_base(raw_base: str) -> str:
    return re.sub(r"^\d+_", "", raw_base, count=1).lower()


def _pick_channel(paths: list[Path], anchor_parent: Path) -> Path | None:
    if not paths:
        return None
    ap = anchor_parent.resolve()
    same_parent = [x for x in paths if x.parent.resolve() == ap]
    pool = same_parent if same_parent else paths
    return sorted(pool, key=lambda x: x.name.lower())[0]


def resolve_li_group(tif_path: Path) -> Optional[LiHillshadeGroup]:
    p = Path(tif_path).resolve()
    parsed = _stem_base_and_kind(p.stem)
    if parsed is None:
        return None
    raw_base_anchor, _kind_a = parsed
    site_key = _canonical_cluster_base(raw_base_anchor)

    roots: list[Path] = []
    d = p.parent.resolve()
    for _ in range(10):
        roots.append(d)
        par = d.parent.resolve()
        if par == d:
            break
        d = par

    exts = {".tif", ".tiff"}
    anchor_par = p.parent.resolve()

    for parent in roots:
        bucket: dict[str, list[Path]] = defaultdict(list)
        try:
            entries = list(parent.iterdir())
        except OSError:
            continue
        for q in entries:
            if not q.is_file():
                continue
            if q.suffix.lower() not in exts:
                continue
            pr = _stem_base_and_kind(q.stem)
            if pr is None:
                continue
            rb, kd = pr
            if _canonical_cluster_base(rb) != site_key:
                continue
            bucket[kd].append(q)

        c = _pick_channel(bucket.get("c", []), anchor_par)
        ch = _pick_channel(bucket.get("ch", []), anchor_par)
        g = _pick_channel(bucket.get("g", []), anchor_par)
        i = _pick_channel(bucket.get("i", []), anchor_par)
        if c and ch and g and i:
            return LiHillshadeGroup(
                c_path=c.resolve(),
                ch_path=ch.resolve(),
                g_path=g.resolve(),
                i_path=i.resolve(),
            )
    return None


def li_anchor_c_path(tif_path: Path) -> Optional[Path]:
    g = resolve_li_group(tif_path)
    return g.c_path if g else None

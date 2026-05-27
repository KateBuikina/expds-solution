# -*- coding: utf-8 -*-
"""
Подготовка данных из train-expds-2 (орто: имя содержит «Or»: SpOr / _Or_) и запуск обучения U-Net/SegFormer (семантические логиты).

Метки: растр с тем же stem / ``{stem}_разметка.tif`` / *_mask где-либо под ``--data-root``, либо растеризация GeoJSON
из папки ``*разметка`` внутри региона (первый уровень под ``--data-root``). Если не найдено, по умолчанию — растр-заглушка (фон).
Чтобы требовать только реальные метки: ``--strict-labels``.

Если ``data_expds_prepared`` уже заполнен, копирование пропускается; полная пересборка: ``--force-prepare``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
from tqdm import tqdm

from geojson_mask import (
    build_label_array_from_geojson,
    has_mappable_geojson_in_region,
    write_label_array,
)

ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT.parent
DATA_DEFAULT = WORKSPACE_ROOT / "train-expds-2"
PREP = ROOT / "data_expds_prepared"
RAZ = "\u0440\u0430\u0437\u043c\u0435\u0442\u043a\u0430"


def discover_ortho_paths(data_root: Path, only_true_or: bool) -> List[Path]:
    out: List[Path] = []
    for p in data_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".tif", ".tiff"):
            continue
        name = p.name
        if only_true_or:
            if "_Or_" not in name:
                continue
        else:
            if "Or" not in name:
                continue
        out.append(p)
    return sorted(out)


def region_key(data_root: Path, path: Path) -> str:
    rel = path.relative_to(data_root)
    return rel.parts[0] if rel.parts else "_"


def _label_name_variants(stem: str) -> Tuple[str, ...]:
    return (
        f"{stem}_{RAZ}.tif",
        f"{stem}_{RAZ}.tiff",
        f"{stem}_mask.tif",
        f"{stem}_mask.tiff",
        f"{stem}_razmetka.tif",
        f"{stem}_razmetka.tiff",
        f"{stem}_label.tif",
        f"{stem}_label.tiff",
    )


def build_raster_stem_index(data_root: Path) -> Dict[str, List[Path]]:
    ix: Dict[str, List[Path]] = defaultdict(list)
    for p in data_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".tif", ".tiff"):
            continue
        ix[p.stem].append(p)
    return dict(ix)


def find_label_raster(
    ortho: Path,
    data_root: Path,
    stem_index: Dict[str, List[Path]],
) -> Optional[Path]:
    stem = ortho.stem
    parent = ortho.parent
    ortho_res = ortho.resolve()

    for name in _label_name_variants(stem):
        cand = parent / name
        if cand.is_file():
            return cand

    stem_keys = (
        f"{stem}_{RAZ}",
        f"{stem}_mask",
        f"{stem}_razmetka",
        f"{stem}_label",
        stem,
    )
    candidates: List[Path] = []
    for key in stem_keys:
        for p in stem_index.get(key, []):
            if p.resolve() == ortho_res:
                continue
            candidates.append(p)
    if not candidates:
        return None

    def sort_key(p: Path) -> Tuple[int, int, str]:
        pr = p.resolve()
        same_parent = 1 if pr.parent == ortho_res.parent else 0
        try:
            depth = len(p.relative_to(data_root).parts)
        except ValueError:
            depth = 999
        return (same_parent, -depth, str(p))

    return max(candidates, key=sort_key)


def unique_name(data_root: Path, ortho: Path) -> str:
    rel = str(ortho.relative_to(data_root)).encode("utf-8")
    h = hashlib.sha256(rel).hexdigest()[:10]
    safe = ortho.stem.replace(" ", "_")[:80]
    return f"{h}_{safe}{ortho.suffix.lower()}"


def write_synth_bg_label(ortho: Path, label_path: Path, bg_class: int = 5) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ortho) as src:
        prof = src.profile.copy()
        prof.update(count=1, dtype="uint8", nodata=None)
        if "compress" in prof:
            del prof["compress"]
    with rasterio.open(label_path, "w", **prof) as dst:
        for _, window in dst.block_windows(1):
            chunk = np.full((window.height, window.width), bg_class, dtype=np.uint8)
            dst.write(chunk, 1, window=window)


def split_regions(
    paths: Sequence[Path],
    data_root: Path,
    val_ratio: float,
    seed: int,
) -> Tuple[List[Path], List[Path]]:
    rng = np.random.default_rng(seed)
    plist = list(paths)
    by_reg: Dict[str, List[Path]] = {}
    for p in plist:
        k = region_key(data_root, p)
        by_reg.setdefault(k, []).append(p)
    regs = sorted(by_reg.keys())
    if len(regs) < 2:
        if len(plist) == 1:
            return [plist[0]], [plist[0]]
        rng.shuffle(plist)
        n_val = max(1, int(round(len(plist) * val_ratio)))
        n_val = min(n_val, len(plist) - 1)
        return plist[:-n_val], plist[-n_val:]
    rng.shuffle(regs)
    n_val = max(1, int(round(len(regs) * val_ratio)))
    val_regs = set(regs[:n_val])
    train_p: List[Path] = []
    val_p: List[Path] = []
    for k, ps in by_reg.items():
        if k in val_regs:
            val_p.extend(ps)
        else:
            train_p.extend(ps)
    return train_p, val_p


def prepared_dirs() -> Tuple[Path, Path, Path, Path]:
    return (
        PREP / "train" / "images",
        PREP / "train" / "labels",
        PREP / "val" / "images",
        PREP / "val" / "labels",
    )


def _count_rasters(d: Path) -> int:
    return len(list(d.glob("*.tif"))) + len(list(d.glob("*.tiff")))


def can_reuse_prepared() -> bool:
    ti, tl, vi, vl = prepared_dirs()
    if not all(x.is_dir() for x in (ti, tl, vi, vl)):
        return False
    return (
        _count_rasters(ti) > 0
        and _count_rasters(tl) > 0
        and _count_rasters(vi) > 0
        and _count_rasters(vl) > 0
    )


def prepare_flat(
    train_paths: Sequence[Path],
    val_paths: Sequence[Path],
    data_root: Path,
    synth_bg: bool,
    stem_index: Dict[str, List[Path]],
) -> Tuple[Path, Path, Path, Path]:
    ti = PREP / "train" / "images"
    tl = PREP / "train" / "labels"
    vi = PREP / "val" / "images"
    vl = PREP / "val" / "labels"
    for d in (ti, tl, vi, vl):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    def handle(ortho: Path, img_dir: Path, lbl_dir: Path) -> None:
        un = unique_name(data_root, ortho)
        img_dst = img_dir / un
        shutil.copy2(ortho, img_dst)
        lab = find_label_raster(ortho, data_root, stem_index)
        lbl_dst = lbl_dir / Path(un).with_suffix(".tif")
        if lab is not None:
            shutil.copy2(lab, lbl_dst)
        else:
            arr = build_label_array_from_geojson(ortho, data_root)
            if arr is not None:
                write_label_array(ortho, arr, lbl_dst)
            elif synth_bg:
                write_synth_bg_label(ortho, lbl_dst)
            else:
                raise FileNotFoundError(
                    f"Нет разметки для {ortho}: растр *_разметка.tif / *_mask под {data_root} "
                    f"или GeoJSON в папке *разметка региона; уберите --strict-labels или добавьте данные."
                )

    items: List[Tuple[Path, Path, Path]] = [(p, ti, tl) for p in train_paths] + [
        (p, vi, vl) for p in val_paths
    ]
    n = len(items)
    print(
        f"Копирование орто и подготовка меток: {n} файлов (долго при больших GeoTIFF)…",
        flush=True,
    )
    for ortho, img_dir, lbl_dir in tqdm(
        items,
        desc="Подготовка train/val",
        unit="файл",
        file=sys.stdout,
        mininterval=0.3,
    ):
        handle(ortho, img_dir, lbl_dir)
    print("Подготовка каталогов завершена.", flush=True)
    return ti, tl, vi, vl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-root",
        type=Path,
        default=DATA_DEFAULT,
        help="Каталог train-expds-2",
    )
    ap.add_argument(
        "--only-true-or",
        action="store_true",
        help="Только файлы с «_Or_» в имени (ортофото), без SpOr-спутника",
    )
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Доля валидации (по умолчанию 10%%)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--strict-labels",
        action="store_true",
        help="Не подставлять маску фона: требовать растровую метку (поиск по всему --data-root)",
    )
    ap.add_argument(
        "--synth-bg-labels",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=("cuda", "cpu", "auto"),
        help="Обучение: cuda (по умолчанию), auto или cpu (пробрасывается в train.train)",
    )
    ap.add_argument(
        "--pretrained-backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="ImageNet-веса timm для backbone (рекомендуется)",
    )
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument(
        "--force-prepare",
        action="store_true",
        help="Пересоздать data_expds_prepared с нуля (игнорировать уже скопированные файлы)",
    )
    args = ap.parse_args()

    if not args.force_prepare and can_reuse_prepared():
        ti, tl, vi, vl = prepared_dirs()
        print(
            f"Используются готовые каталоги {PREP}: train {_count_rasters(ti)} орто / "
            f"{_count_rasters(tl)} меток, val {_count_rasters(vi)} / {_count_rasters(vl)}.",
            flush=True,
        )
        print("Пересборка из train-expds-2: --force-prepare", flush=True)
        if args.skip_train:
            print("Подготовлено:", PREP, flush=True)
            return
        print("Запуск обучения…", flush=True)
        _launch_train(args, ti, tl, vi, vl)
        return

    data_root = args.data_root.resolve()
    if not data_root.is_dir():
        print("Нет каталога данных:", data_root, file=sys.stderr)
        sys.exit(1)

    orthos = discover_ortho_paths(data_root, only_true_or=args.only_true_or)
    print(
        f"Найдено ортофайлов (Or в имени{' ; только _Or_' if args.only_true_or else ''}): {len(orthos)}",
        flush=True,
    )
    if not orthos:
        sys.exit(2)

    train_p, val_p = split_regions(orthos, data_root, args.val_ratio, args.seed)
    print(f"Train: {len(train_p)} окон регионов, Val: {len(val_p)}", flush=True)

    synth_bg = not args.strict_labels
    stem_index = build_raster_stem_index(data_root)
    if not synth_bg:
        print(
            "Режим --strict-labels: для каждого орто нужна растровая метка (поиск по всему --data-root).",
            flush=True,
        )
    elif any(
        find_label_raster(p, data_root, stem_index) is None
        and not has_mappable_geojson_in_region(p, data_root)
        for p in orthos
    ):
        ex = orthos[0].stem
        print(
            "Для части орто нет ни растровой метки (по stem), ни векторной в папке *разметка региона — "
            "будет подставлена маска «только фон» (класс 5). "
            f"Примеры растров: «{ex}.tif», «{ex}_{RAZ}.tif», *_mask.tif; либо GeoJSON в **/*разметка/*.geojson. "
            "Отказ от подстановки: --strict-labels.",
            flush=True,
        )

    ti, tl, vi, vl = prepare_flat(train_p, val_p, data_root, synth_bg=synth_bg, stem_index=stem_index)

    if args.skip_train:
        print("Подготовлено:", PREP, flush=True)
        return

    print("Запуск обучения…", flush=True)
    _launch_train(args, ti, tl, vi, vl)


def _launch_train(
    args: argparse.Namespace,
    ti: Path,
    tl: Path,
    vi: Path,
    vl: Path,
) -> None:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "train.train",
        "--train-img-dir",
        str(ti),
        "--train-label-dir",
        str(tl),
        "--val-img-dir",
        str(vi),
        "--val-label-dir",
        str(vl),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--chunk-size",
        str(args.chunk_size),
        "--out-dir",
        str(ROOT / "models"),
        "--device",
        str(args.device),
    ]
    if args.pretrained_backbone:
        cmd.append("--pretrained-backbone")
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    r = subprocess.run(cmd, cwd=str(ROOT), env=env)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()

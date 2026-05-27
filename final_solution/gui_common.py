from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

FINAL_ROOT = Path(__file__).resolve().parent
MAIN_PY = FINAL_ROOT / "inference" / "main.py"
DEFAULT_CFG = FINAL_ROOT / "configs" / "pipeline.yaml"

PROCESSING_PROGRESS_RE = re.compile(r"\[(?P<i>\d+)/(?P<n>\d+)\]\s+Processing")


def parse_processing_progress(line: str) -> tuple[int, int] | None:
    m = PROCESSING_PROGRESS_RE.search(line)
    if not m:
        return None
    return int(m.group("i")), int(m.group("n"))


def iter_input_files(input_dir: Path) -> list[Path]:
    out: list[Path] = []
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file():
            continue
        low = p.suffix.lower()
        if low in (".tif", ".tiff", ".las", ".laz"):
            out.append(p)
    return out


def filter_geotiffs(paths: list[Path]) -> list[Path]:
    return [p for p in paths if p.suffix.lower() in (".tif", ".tiff")]


def validate_output_geojson(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, "Файл не создан."
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        return False, f"Ошибка разбора JSON: {e}"
    if data.get("type") != "FeatureCollection":
        return False, "Корень GeoJSON не FeatureCollection."
    features = data.get("features", [])
    if not isinstance(features, list):
        return False, "Поле features не список."
    n = len(features)
    extra = f" Объектов: {n}."
    if features:
        f0 = features[0]
        geom = f0.get("geometry") or {}
        props = f0.get("properties") or {}
        extra += (
            f" Первая геометрия: {geom.get('type')}. "
            f"class_name={props.get('class_name')!r}, "
            f"confidence={props.get('confidence', '—')}."
        )
        req = ("class_name", "region_name")
        missing = [p for p in req if p not in props]
        if missing:
            extra += f" Нет свойств: {missing}."
    return True, extra.strip()


def build_inference_env(*, threads: str, budget: str, device_cuda: bool) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    t = threads.strip()
    if t:
        env["INFERENCE_THREADS"] = t
    b = budget.strip()
    if b != "":
        env["INFERENCE_TIME_BUDGET_SEC"] = b
    if device_cuda:
        env.pop("INFERENCE_DEVICE", None)
        env.pop("INFER_DEVICE", None)
        env.pop("FORCE_CPU", None)
    else:
        env["INFERENCE_DEVICE"] = "cpu"
    return env


def build_inference_command(
    input_dir: Path,
    output_path: Path,
    config_path: Path | None,
) -> list[str]:
    cmd: list[str] = [
        sys.executable,
        str(MAIN_PY),
        str(input_dir),
        str(output_path),
    ]
    if config_path is not None:
        cmd.extend(["--config", str(config_path.resolve())])
    return cmd


def subprocess_creationflags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0

from __future__ import annotations
import gc
import logging
import os
import sys
import time
from logging import Handler, LogRecord
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (OSError, ValueError, AttributeError):
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(line_buffering=True)
    except (OSError, ValueError, AttributeError):
        pass


class _DualFlushHandler(Handler):
    def __init__(self) -> None:
        super().__init__(logging.NOTSET)
        self.terminator = "\n"

    def emit(self, record: LogRecord) -> None:
        try:
            msg = self.format(record) + self.terminator
        except Exception:
            self.handleError(record)
            return
        for stream in (sys.stderr, sys.stdout):
            try:
                stream.write(msg)
                stream.flush()
            except (ValueError, OSError, BrokenPipeError, UnicodeError):
                pass
            except Exception:
                pass


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[_DualFlushHandler()],
    force=True,
)
logging.getLogger().setLevel(logging.INFO)
for _n in (
    "pipeline_core",
    "pipeline_core.segmenter",
    "pipeline_core.classifier",
    "utils",
    "utils.geo_export",
):
    logging.getLogger(_n).setLevel(logging.INFO)
logging.captureWarnings(True)
logger = logging.getLogger(__name__)

import torch

THREADS = os.environ.get("INFERENCE_THREADS", "4")
os.environ["OMP_NUM_THREADS"] = THREADS
os.environ["MKL_NUM_THREADS"] = THREADS
os.environ["OPENBLAS_NUM_THREADS"] = THREADS
os.environ["NUMEXPR_NUM_THREADS"] = THREADS
os.environ["VECLIB_MAXIMUM_THREADS"] = THREADS

try:
    import cv2
    cv2.setNumThreads(int(THREADS))
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_core.classifier import run_classifier_stream
from pipeline_core.preprocessor import iter_tiff_chunks
from pipeline_core.router import (
    PipelineConfig,
    load_pipeline_config,
    route_tag_from_modality,
    run_router,
)
from pipeline_core.segmenter import run_file
from utils.geo_export import save_result_geojson
from utils.li_group import resolve_li_group
from utils.scene_epsg import resolve_scene_export_epsg

def _env_first(*keys: str) -> Optional[str]:
    for k in keys:
        v = os.environ.get(k)
        if v is not None and str(v).strip() != "":
            return str(v).strip()
    return None

def _inference_time_budget_sec() -> float:
    v = os.environ.get("INFERENCE_TIME_BUDGET_SEC", "1500")
    try:
        s = float(v)
    except ValueError:
        s = 1500.0
    if s <= 0:
        return float("inf")
    return s

def _cuda_safe_empty_cache() -> None:
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.empty_cache()
    except RuntimeError:
        pass

def _pick_device() -> torch.device:
    force = (_env_first("INFERENCE_DEVICE", "INFER_DEVICE") or "").lower()
    if force == "cpu":
        return torch.device("cpu")
    fc = (_env_first("FORCE_CPU") or "").lower()
    if fc in ("1", "true", "yes", "on"):
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def route_tag_for_path(path: Path) -> Optional[str]:
    s = str(path).replace("\\", "/").lower()
    stem = path.stem.lower()
    suf = path.suffix.lower()
    if suf in (".las", ".laz"):
        return "las"
    if "_li_" in s or "_li_" in stem:
        return "li"
    if "maggr" in s:
        return "mag"
    if "spor" in s or "ae" in s or "/ae_" in s:
        return "sat"
    if "_la_" in s or "_la_" in stem:
        return "las"
    if "or" in s and "spor" not in s:
        return "orto"
    return None

def iter_input_files(input_dir: Path) -> List[Path]:
    out: List[Path] = []
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file():
            continue
        low = p.suffix.lower()
        if low in (".tif", ".tiff", ".las", ".laz"):
            out.append(p)
    return out

def infer_route_tag_from_classifier(
    fp: Path,
    pipeline_cfg: PipelineConfig,
    root: Path,
    device: torch.device,
) -> Optional[str]:
    wp = root / pipeline_cfg.classifier_weights
    if not wp.is_file():
        logger.warning("use_classifier: нет файла %s", wp)
        return None

    def first_chunk():
        yield from islice(iter_tiff_chunks(str(fp), pipeline_cfg.chunk_size), 1)

    gen = run_classifier_stream(
        first_chunk(),
        str(wp),
        pipeline_cfg.classifier_timeout_sec,
        device,
        classifier_arch=pipeline_cfg.classifier_arch,
    )
    gen = run_router(gen, pipeline_cfg, root)
    try:
        payload = next(gen)
    except StopIteration:
        return None
    if payload.skip:
        return None
    return route_tag_from_modality(payload.modality)

def _parse_argv_config_and_positional() -> tuple[list[str], str]:
    args = sys.argv[1:]
    cfg = str(ROOT / "configs" / "pipeline.yaml")
    pos: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            cfg = args[i + 1]
            i += 2
            continue
        pos.append(args[i])
        i += 1
    return pos, cfg

def main() -> None:
    for _s in (sys.stderr, sys.stdout):
        try:
            _s.write("inference: main() entry\n")
            _s.flush()
        except OSError:
            pass
    if not torch.cuda.is_available():
        logger.critical("CUDA недоступна: torch.cuda.is_available() == False")
        sys.exit(1)
    time_budget = _inference_time_budget_sec()
    time_deadline: Optional[float] = None
    if time_budget < float("inf"):
        time_deadline = time.monotonic() + time_budget
        logger.info(
            "Wall time budget: %.0f s (auto save+exit, reserve before 30m platform; INFERENCE_TIME_BUDGET_SEC<=0 disables)",
            time_budget,
        )
    logger.info("=" * 50)
    logger.info("Start inference pipeline")
    
    pos, cfg_default = _parse_argv_config_and_positional()
    raw_in = (
        pos[0]
        if len(pos) >= 1
        else _env_first(
            "INPUT_DIR", "INPUT", "INPUT_PATH", "DATA_DIR", "DATA_PATH",
            "CHALLENGE_INPUT", "TEST_DATA_PATH", "SM_CHANNEL_INPUT",
        )
        or ("/data/input" if Path("/data/input").is_dir() else None)
        or ("/input" if Path("/input").is_dir() else None)
    )
    def _default_out_path() -> str:
        if Path("/data/output").is_dir():
            return "/data/output/result.geojson"
        if Path("/output").is_dir():
            return "/output/result.geojson"
        return "result.geojson"

    raw_out = (
        pos[1]
        if len(pos) >= 2
        else _env_first(
            "OUTPUT_GEOJSON", "OUTPUT", "OUTPUT_PATH", "OUTPUT_FILE",
            "RESULT_PATH", "PREDICTION_PATH", "SUBMISSION_PATH",
            "CHALLENGE_OUTPUT", "SM_CHANNEL_OUTPUT",
        )
        or _default_out_path()
    )

    if not raw_out and raw_in:
        raw_out = _default_out_path() if (Path("/data/output").is_dir() or Path("/output").is_dir()) else str(Path(raw_in) / "result.geojson")

    if not raw_in or not raw_out:
        logger.error("Не удалось определить input_dir или output_geojson. Используем дефолтные пути платформы.")
        raw_in = raw_in or ("/data/input" if Path("/data/input").is_dir() else ".")
        raw_out = raw_out or _default_out_path()

    input_dir = Path(raw_in).resolve()
    out_path_str = raw_out
    cfg_path = Path(cfg_default).resolve()

    logger.info(f"Config: {cfg_path}")
    logger.info(f"Input dir: {input_dir}")
    logger.info(f"Output file: {out_path_str}")

    logger.info("Loading pipeline config from disk")
    pipeline_cfg = load_pipeline_config(str(cfg_path))
    logger.info("Pipeline config ready")
    dev = _pick_device()
    logger.info(f"Device: {dev.type}")
    logger.info(f"Threads set to: {os.environ.get('OMP_NUM_THREADS')}")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    all_features: List[Dict[str, Any]] = []
    li_done: Set[str] = set()

    if not input_dir.is_dir():
        logger.error(f"Входной каталог не найден: {input_dir}")
        sys.exit(1)

    scene_epsg, scene_epsg_note = resolve_scene_export_epsg(pipeline_cfg, input_dir)
    logger.info(
        "Экспедиция: scene EPSG=%s (%s)",
        scene_epsg if scene_epsg is not None else "—",
        scene_epsg_note,
    )

    files = iter_input_files(input_dir)
    logger.info(f"Found {len(files)} input files.")
    if len(files) == 0:
        logger.warning(
            "В каталоге нет файлов .tif/.tiff/.las/.laz (например только geojson в разметке). "
            "Укажите каталог со снимками или родительский каталог экспедиции."
        )
    stopped_by_time = False

    for idx, fp in enumerate(files, 1):
        if time_deadline is not None and time.monotonic() >= time_deadline:
            stopped_by_time = True
            logger.warning(
                "Time budget exceeded, saving partial result (processed %d of %d files)",
                idx - 1,
                len(files),
            )
            break
        try:
            try:
                rel = str(fp.relative_to(input_dir))
            except ValueError:
                rel = fp.name
            parts = Path(rel).parts
            region_name = parts[0] if len(parts) > 1 else input_dir.name
            if not region_name or region_name == ".":
                region_name = "default_source"

            logger.info(f"[{idx}/{len(files)}] Processing {rel}...")

            rt = route_tag_for_path(fp)
            if (
                rt is None
                and pipeline_cfg.use_classifier
                and fp.suffix.lower() in (".tif", ".tiff")
                and (time_deadline is None or time.monotonic() < time_deadline)
            ):
                rt = infer_route_tag_from_classifier(fp, pipeline_cfg, ROOT, dev)

            if rt is None:
                logger.warning(f"Skipping {rel}: unknown modality")
                continue

            if rt == "li":
                grp = resolve_li_group(fp)
                if grp is None:
                    logger.warning(
                        "Skipping %s: Li modality but quartet _c/_ch/_g/_i not found near this path",
                        rel,
                    )
                    continue
                key = str(grp.c_path.resolve())
                if key in li_done:
                    continue
                li_done.add(key)
                if time_deadline is not None and time.monotonic() >= time_deadline:
                    stopped_by_time = True
                    logger.warning(
                        "Time budget exceeded before heavy step, saving partial result (file %d/%d)",
                        idx,
                        len(files),
                    )
                    break
                feats = run_file(
                    grp.c_path,
                    rt,
                    region_name,
                    pipeline_cfg,
                    ROOT,
                    dev,
                    li_group=grp,
                    time_deadline=time_deadline,
                    scene_export_src_epsg=scene_epsg,
                )
                all_features.extend(feats)
                logger.info(f"Processed LI group ({len(feats)} features)")
                continue

            if time_deadline is not None and time.monotonic() >= time_deadline:
                stopped_by_time = True
                logger.warning(
                    "Time budget exceeded before heavy step, saving partial result (file %d/%d)",
                    idx,
                    len(files),
                )
                break
            feats = run_file(
                fp, rt, region_name, pipeline_cfg, ROOT, dev, li_group=None, time_deadline=time_deadline,
                scene_export_src_epsg=scene_epsg,
            )
            all_features.extend(feats)
            logger.info(f"Finished {rel} ({len(feats)} features)")
        except Exception as exc:
            logger.error(f"Ошибка при обработке {fp}: {exc}", exc_info=True)
        finally:
            if dev.type == "cuda":
                _cuda_safe_empty_cache()
            gc.collect()

    Path(out_path_str).parent.mkdir(parents=True, exist_ok=True)
    if stopped_by_time:
        logger.info("Writing partial result GeoJSON (time budget)")
    else:
        logger.info("Writing result GeoJSON")
    n_out = save_result_geojson(all_features, out_path_str)
    logger.info(f"Записано {n_out} объектов в {out_path_str}")
    if stopped_by_time:
        logger.info("Stopped after time budget, exiting")
        sys.exit(0)
    logger.info("Pipeline finished successfully.")

if __name__ == "__main__":
    main()
"""
verify_model.py
===============
Загрузка весов .safetensors и оценка метрик сегментации (как при validate в train).
"""
from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import build_datasets
from loss import build_loss
from metrics import build_metrics
from model import build_model
from paths import resolve_data_root

logger = logging.getLogger("verify_model")


def load_config(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_safetensors_metadata(path: Path) -> Dict[str, str] | None:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.metadata()


def prepare_cfg(cfg_path: Path, data_root_override: str | None) -> Dict:
    cfg = load_config(cfg_path)
    cfg = copy.deepcopy(cfg)
    root_raw = (
        data_root_override
        if data_root_override is not None
        else str(cfg["data"].get("root_dir", "../train-expds-2"))
    )
    cfg["data"]["root_dir"] = str(resolve_data_root(root_raw, cfg_path))
    cls_map = cfg.get("classes") or {}
    if cls_map:
        cfg["num_classes"] = max(int(v) for v in cls_map.values()) + 1
    return cfg


def load_weights(model: torch.nn.Module, path: Path, strict: bool) -> bool:
    state = load_file(str(path))
    incomp = model.load_state_dict(state, strict=False)
    if incomp.missing_keys:
        logger.error("Отсутствуют ключи: %s", incomp.missing_keys[:30])
        if len(incomp.missing_keys) > 30:
            logger.error("... всего %d", len(incomp.missing_keys))
        return False
    if incomp.unexpected_keys:
        logger.warning("Лишние ключи: %s", incomp.unexpected_keys[:30])
        if strict:
            return False
    return True


def smoke_forward(model: torch.nn.Module, device: torch.device, cfg: Dict) -> bool:
    model.eval()
    tcfg = cfg["training"]
    patch = int(tcfg.get("patch_size", 384))
    ch = int(cfg.get("model", {}).get("in_channels", 1))
    nc = int(cfg["num_classes"])
    x = torch.randn(2, ch, patch, patch, device=device, dtype=torch.float32)
    with torch.no_grad():
        y = model(x)
    if y.shape != (2, nc, patch, patch) or not torch.isfinite(y).all():
        logger.error("Smoke forward: неверная форма или нечисла: %s", tuple(y.shape))
        return False
    return True


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    metrics_tracker,
    device: torch.device,
    desc: str,
    max_batches: int | None,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    metrics_tracker.reset()
    total_loss = 0.0
    n_batches = 0
    it = loader
    if max_batches is not None:
        total = min(max_batches, len(loader))
    else:
        total = len(loader)
    pbar = tqdm(loader, desc=desc, leave=False, total=total)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += loss.item()
        metrics_tracker.update(logits.float(), masks)
        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break
    avg_loss = total_loss / max(1, n_batches)
    metrics = metrics_tracker.compute()
    return avg_loss, metrics


def print_metrics_table(split_name: str, avg_loss: float, metrics: Dict[str, float], class_names: list) -> None:
    logger.info("")
    logger.info("── %s ── loss=%.4f  mean_IoU=%.4f  mean_Dice=%.4f", split_name.upper(), avg_loss, metrics.get("mean_iou", 0.0), metrics.get("mean_dice", 0.0))
    for name in class_names:
        ik, dk = f"iou_{name}", f"dice_{name}"
        if ik in metrics:
            logger.info("    %-20s  IoU=%.4f  Dice=%.4f", name, metrics[ik], metrics[dk])


def make_val_loader(ds, cfg: Dict, device: torch.device) -> DataLoader:
    nw = int(cfg["training"].get("num_workers", 2))
    bs = int(cfg["training"]["batch_size"])
    kw: Dict = {"num_workers": nw, "pin_memory": device.type == "cuda"}
    if nw > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = 2
    return DataLoader(ds, batch_size=bs, shuffle=False, drop_last=False, **kw)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    ap = argparse.ArgumentParser(description="Метрики модели solution-mag (safetensors)")
    ap.add_argument("--weights", type=str, required=True, help="Путь к .safetensors")
    ap.add_argument("-c", "--config", type=str, default="config.yaml")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--no-strict", action="store_true", help="Не считать ошибкой лишние ключи весов")
    ap.add_argument("--split", type=str, default="val", choices=("val", "train", "both"))
    ap.add_argument("--max-batches", type=int, default=None, help="Ограничить число батчей (быстрая оценка)")
    ap.add_argument("--no-smoke", action="store_true", help="Не делать короткий dummy forward")
    args = ap.parse_args()

    weights_path = Path(args.weights).resolve()
    if not weights_path.is_file():
        logger.error("Файл не найден: %s", weights_path)
        return 1

    cfg_path = Path(args.config).resolve()
    cfg = prepare_cfg(cfg_path, args.data_root)
    logger.info("Данные: %s", cfg["data"]["root_dir"])

    md = read_safetensors_metadata(weights_path)
    if md:
        logger.info("Метаданные чекпоинта: %s", md)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Устройство: %s", device)

    model = build_model(cfg).to(device)
    if not load_weights(model, weights_path, strict=not args.no_strict):
        return 1

    if not args.no_smoke:
        if not smoke_forward(model, device, cfg):
            return 1
        logger.info("Smoke forward OK")

    train_ds, val_ds = build_datasets(cfg)
    criterion = build_loss(cfg, device)
    metrics_tracker = build_metrics(cfg)
    class_names = metrics_tracker.class_names

    splits = []
    if args.split in ("train", "both"):
        splits.append(("train", train_ds))
    if args.split in ("val", "both"):
        splits.append(("val", val_ds))

    for name, ds in splits:
        loader = make_val_loader(ds, cfg, device)
        avg_loss, metrics = evaluate_loader(
            model, loader, criterion, metrics_tracker, device, desc=f"Metrics [{name}]", max_batches=args.max_batches,
        )
        print_metrics_table(name, avg_loss, metrics, class_names)

    logger.info("")
    logger.info("Готово.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

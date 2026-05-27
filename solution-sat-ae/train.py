"""
train.py
Точка входа для обучения детектора археологических объектов.
Запуск:
python train.py --config config.yaml
python train.py --config config.yaml --resume checkpoints/last
"""
from __future__ import annotations
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", message=r".*np\.object.*", category=FutureWarning)
import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.amp import autocast  # ✅ Обновлённый импорт
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    StepLR,
    SequentialLR,
    LinearLR,
    ConstantLR,
)
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:
    raise ImportError("Установите tqdm: pip install tqdm")

try:
    import yaml
except ImportError:
    raise ImportError("Установите PyYAML: pip install pyyaml")

try:
    from safetensors.torch import save_file, load_file
except ImportError:
    raise ImportError("Установите safetensors: pip install safetensors")

from dataloader import build_dataloaders
from losses import build_loss
from metrics import SegmentationMetrics
from model import build_model, count_parameters
from my_utils.file_scanner import FileScanner
from my_utils.logger import build_logger
from dataset import filter_empty_pairs
from paths import resolve_data_root

# ============================================================================
# Seed
# ============================================================================
def set_seed(seed: int, cudnn_benchmark: bool = True) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = not cudnn_benchmark
    torch.backends.cudnn.benchmark = cudnn_benchmark

# ============================================================================
# Optimizer
# ============================================================================
def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    train_cfg = cfg.get("training", {})
    opt_cfg = train_cfg.get("optimizer", {})
    name = opt_cfg.get("name", "adamw").lower()
    lr = opt_cfg.get("lr", 3e-4)
    wd = opt_cfg.get("weight_decay", 1e-2)

    if name == "adam":
        return Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "adamw":
        return AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "sgd":
        momentum = opt_cfg.get("momentum", 0.9)
        return SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
    else:
        raise ValueError(f"Неизвестный оптимизатор: '{name}'")

# ============================================================================
# Scheduler
# ============================================================================
def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: dict,
    steps_per_epoch: int,
) -> Optional[object]:
    train_cfg = cfg.get("training", {})
    sch_cfg = train_cfg.get("scheduler", {})
    name = sch_cfg.get("name", "cosine_warmup").lower()
    total_epochs = train_cfg.get("epochs", 50)
    min_lr = sch_cfg.get("min_lr", 1e-6)

    if name == "none":
        return None
    elif name == "step":
        return StepLR(
            optimizer,
            step_size=sch_cfg.get("step_size", 10),
            gamma=sch_cfg.get("gamma", 0.5),
        )
    elif name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=min_lr)
    elif name == "cosine_warmup":
        warmup = sch_cfg.get("warmup_epochs", 5)
        warmup_sch = LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup
        )
        cosine_sch = CosineAnnealingLR(
            optimizer, T_max=total_epochs - warmup, eta_min=min_lr
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup_sch, cosine_sch],
            milestones=[warmup],
        )
    else:
        raise ValueError(f"Неизвестный scheduler: '{name}'")

# ============================================================================
# Один шаг обучения
# ============================================================================
def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler],
    device: torch.device,
    cfg: dict,
    epoch: int,
    logger,
) -> Dict[str, float]:
    model.train()
    train_cfg = cfg.get("training", {})
    accum_steps = train_cfg.get("accumulation_steps", 1)
    clip_norm = train_cfg.get("clip_grad_norm", None)
    fp16 = train_cfg.get("fp16", True) and scaler is not None
    log_interval = cfg.get("logging", {}).get("log_interval", 10)
    num_classes = cfg.get("classes", {}).get("num_classes", 6)
    total_loss = 0.0
    metrics = SegmentationMetrics(num_classes=num_classes)
    global_step = (epoch - 1) * len(loader)

    pbar = tqdm(loader, desc=f"Train E{epoch}", leave=False, dynamic_ncols=True)
    optimizer.zero_grad()

    for step, batch in enumerate(pbar):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with autocast(device_type=device.type, enabled=fp16):
            logits = model(images)
            loss = criterion(logits, masks)
            if accum_steps > 1:
                loss = loss / accum_steps

        if fp16:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % accum_steps == 0:
            if fp16:
                if clip_norm:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if clip_norm:
                    nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()
            optimizer.zero_grad()

        batch_loss = loss.item() * (accum_steps if accum_steps > 1 else 1)
        total_loss += batch_loss
        metrics.update(logits.detach(), masks.detach())

        pbar.set_postfix({"loss": f"{batch_loss:.4f}"})

        if log_interval > 0 and (step + 1) % log_interval == 0:
            logger.log_step(global_step + step, {"train/batch_loss": batch_loss})

    avg_loss = total_loss / len(loader)
    m = metrics.compute()

    return {
        "train_loss": avg_loss,
        "train_iou": m["mean_iou"],
        "train_dice": m["mean_dice"],
    }

# ============================================================================
# Один шаг валидации
# ============================================================================
@torch.no_grad()
def val_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    cfg: dict,
    epoch: int,
) -> Dict[str, float]:
    model.eval()
    fp16 = cfg.get("training", {}).get("fp16", True)
    num_classes = cfg.get("classes", {}).get("num_classes", 6)
    class_names = cfg.get("classes", {}).get("names", None)
    total_loss = 0.0
    metrics = SegmentationMetrics(num_classes=num_classes, class_names=class_names)
    pbar = tqdm(loader, desc=f"Val   E{epoch}", leave=False, dynamic_ncols=True)

    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with autocast(device_type=device.type, enabled=fp16):
            logits = model(images)
            loss = criterion(logits, masks)

        total_loss += loss.item()
        metrics.update(logits, masks)
        pbar.set_postfix({"val_loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / len(loader)
    m = metrics.compute()

    return {
        "val_loss": avg_loss,
        "val_iou": m["mean_iou"],
        "val_dice": m["mean_dice"],
        "_metrics_obj": metrics,
    }

# ============================================================================
# Чекпоинты (SAFETENSORS + META)
# ============================================================================
def save_checkpoint(base_path: Path, model: nn.Module, optimizer: torch.optim.Optimizer,
                    scaler: Optional[GradScaler], scheduler, epoch: int,
                    metrics: Dict[str, float], cfg: dict) -> None:
    # 1. Веса модели -> .safetensors
    save_file(model.state_dict(), f"{base_path}.safetensors")

    # 2. Метаданные (оптимизатор, шедулер, эпоха, конфиг) -> _meta.pt
    meta_state = {
        "epoch": epoch,
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": {k: v for k, v in metrics.items() if k != "_metrics_obj"},
        "cfg": cfg,
    }
    if scaler is not None:
        meta_state["scaler_state_dict"] = scaler.state_dict()
    if scheduler is not None:
        meta_state["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(meta_state, f"{base_path}_meta.pt")

def load_checkpoint(base_path: Path, model: nn.Module,
                    optimizer: Optional[torch.optim.Optimizer],
                    scaler: Optional[GradScaler], scheduler,
                    device: torch.device) -> int:
    # Приводим к базовому пути (убираем расширения если пользователь их указал)
    base_path = base_path.with_suffix("")

    safetensors_path = f"{base_path}.safetensors"
    meta_path = f"{base_path}_meta.pt"

    if not os.path.exists(safetensors_path):
        raise FileNotFoundError(f"Не найден файл весов: {safetensors_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Не найден файл метаданных: {meta_path}")

    # 1. Загрузка весов модели
    state_dict = load_file(safetensors_path, device=device.type)
    model.load_state_dict(state_dict)

    # 2. Загрузка метаданных
    meta = torch.load(meta_path, map_location=device, weights_only=False)

    if optimizer and "optimizer_state_dict" in meta:
        optimizer.load_state_dict(meta["optimizer_state_dict"])
    if scaler and "scaler_state_dict" in meta:
        scaler.load_state_dict(meta["scaler_state_dict"])
    if scheduler and "scheduler_state_dict" in meta:
        scheduler.load_state_dict(meta["scheduler_state_dict"])

    return meta.get("epoch", 0)

# ============================================================================
# Менеджер лучшей модели
# ============================================================================
class BestModelTracker:
    def __init__(self, monitor: str = "val_iou", mode: str = "max") -> None:
        self.monitor = monitor
        self.mode = mode
        self.best_value = -float("inf") if mode == "max" else float("inf")
        self.best_epoch = 0

    def is_better(self, value: float) -> bool:
        if self.mode == "max":
            return value > self.best_value
        return value < self.best_value

    def update(self, value: float, epoch: int) -> bool:
        if self.is_better(value):
            self.best_value = value
            self.best_epoch = epoch
            return True
        return False

# ============================================================================
# Главная функция
# ============================================================================
def train(
    cfg_path: str,
    resume_path: Optional[str] = None,
    data_root_override: Optional[str] = None,
) -> None:
    # ------------------------------------------------------------------
    # Конфиг
    # ------------------------------------------------------------------
    cfg_file = Path(cfg_path).resolve()
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # ------------------------------------------------------------------
    # Диагностика CUDA
    # ------------------------------------------------------------------
    print(f"\n{'='*50}")
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device     : {torch.cuda.get_device_name(0)}")
    print(f"{'='*50}\n")

    # ------------------------------------------------------------------
    # Воспроизводимость
    # ------------------------------------------------------------------
    seed = cfg.get("project", {}).get("seed", 42)
    cudnn_bm = cfg.get("device", {}).get("cudnn_benchmark", True)
    set_seed(seed, cudnn_benchmark=bool(cudnn_bm))

    # ------------------------------------------------------------------
    # Логгер
    # ------------------------------------------------------------------
    logger = build_logger(cfg)
    logger.info("=" * 60)
    logger.info(f"Эксперимент: {cfg['project']['experiment']}")
    logger.info(f"Конфиг: {cfg_path}")
    logger.log_config(cfg)

    data_cfg = cfg.setdefault("data", {})
    root_raw = (
        data_root_override
        if data_root_override is not None
        else str(data_cfg.get("root_dir", "../train-expds-2"))
    )
    data_cfg["root_dir"] = str(resolve_data_root(root_raw, cfg_file))

    # ------------------------------------------------------------------
    # Устройство
    # ------------------------------------------------------------------
    dev_cfg = cfg.get("device", {})
    use_cuda = dev_cfg.get("use_cuda", True) and torch.cuda.is_available()
    gpu_id = dev_cfg.get("gpu_id", 0)
    device = torch.device(f"cuda:{gpu_id}" if use_cuda else "cpu")
    logger.info(f"Устройство: {device}")
    if use_cuda:
        logger.info(f"GPU: {torch.cuda.get_device_name(gpu_id)}")

    # ------------------------------------------------------------------
    # Данные
    # ------------------------------------------------------------------
    data_cfg = cfg.get("data", {})
    root_dir = data_cfg["root_dir"]
    rr = Path(root_raw)
    if not rr.is_absolute():
        logger.info(f"Корень данных (относительно конфига): {rr.as_posix()}")
    scanner = FileScanner.from_data_cfg(root_dir, data_cfg)
    logger.info(f"Поиск данных: {root_dir} | TIFF: {scanner.filter_keywords}")
    pairs = scanner.scan()
    logger.info(f"Найдено пар: {len(pairs)}")

    pairs_before = len(pairs)
    pairs = filter_empty_pairs(pairs, cfg["classes"]["names"])
    logger.info(f"Pairs after filtering: {len(pairs)} (-{pairs_before - len(pairs)} empty masks)")
    logger.info(f"Using {len(pairs)} pairs for training")

    loaders = build_dataloaders(pairs, cfg, seed=seed)
    logger.info(f"Train: {len(loaders['train'].dataset)} сэмплов")
    if "val" in loaders:
        logger.info(f"Val:   {len(loaders['val'].dataset)} сэмплов")

    # ------------------------------------------------------------------
    # Модель
    # ------------------------------------------------------------------
    model = build_model(cfg).to(device)
    logger.info(count_parameters(model))

    # ------------------------------------------------------------------
    # Loss, optimizer, scheduler, AMP scaler
    # ------------------------------------------------------------------
    criterion = build_loss(cfg, device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(loaders["train"]))

    fp16 = cfg.get("training", {}).get("fp16", True) and use_cuda
    scaler = GradScaler() if fp16 else None
    logger.info(f"FP16 (AMP): {fp16}")

    # ------------------------------------------------------------------
    # Чекпоинты
    # ------------------------------------------------------------------
    ckpt_cfg = cfg.get("checkpoints", {})
    ckpt_dir = Path(ckpt_cfg.get("save_dir", "./checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    monitor = ckpt_cfg.get("monitor", "val_iou")
    ckpt_mode = ckpt_cfg.get("mode", "max")
    save_every = ckpt_cfg.get("save_every_n_epochs", 10)
    tracker = BestModelTracker(monitor=monitor, mode=ckpt_mode)

    start_epoch = 1
    if resume_path:
        resume_path = Path(resume_path)
        if resume_path.exists() or resume_path.with_suffix(".safetensors").exists():
            start_epoch = load_checkpoint(
                resume_path, model, optimizer, scaler, scheduler, device
            ) + 1
            logger.info(f"Возобновление с эпохи {start_epoch} ({resume_path})")
        else:
            logger.warning(f"Чекпоинт не найден: {resume_path}")

    # ------------------------------------------------------------------
    # Цикл обучения
    # ------------------------------------------------------------------
    total_epochs = cfg.get("training", {}).get("epochs", 50)
    logger.info(f"Начало обучения: {start_epoch} → {total_epochs}")
    logger.info("=" * 60)

    epoch_pbar = tqdm(
        range(start_epoch, total_epochs + 1),
        desc="Обучение",
        unit="epoch",
        dynamic_ncols=True,
    )

    for epoch in epoch_pbar:
        epoch_start = time.time()

        # ---- Train ----
        train_metrics = train_epoch(
            model, loaders["train"], criterion, optimizer, scaler,
            device, cfg, epoch, logger,
        )

        # ---- Val ----
        val_metrics: Dict[str, float] = {}
        if "val" in loaders:
            val_metrics = val_epoch(
                model, loaders["val"], criterion, device, cfg, epoch
            )
            if epoch % max(1, save_every) == 0:
                m_obj = val_metrics.pop("_metrics_obj", None)
                if m_obj:
                    logger.info("\n" + m_obj.compute_pretty())
            else:
                val_metrics.pop("_metrics_obj", None)

        epoch_time = time.time() - epoch_start
        all_metrics = {**train_metrics, **val_metrics}

        # ---- Вывод эпохи ----
        logger.log_epoch(epoch, total_epochs, all_metrics, epoch_time)

        epoch_pbar.set_postfix(
            {
                "loss": f"{train_metrics.get('train_loss', 0):.4f}",
                "tr_iou": f"{train_metrics.get('train_iou', 0):.4f}",
                "val_iou": f"{val_metrics.get('val_iou', 0):.4f}",
            }
        )

        # ---- LR scheduler шаг ----
        if scheduler is not None:
            scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        logger.log_lr(epoch, current_lr)

        # ---- Сохранение best ----
        monitor_value = all_metrics.get(monitor, 0.0)
        if ckpt_cfg.get("save_best", True) and tracker.update(monitor_value, epoch):
            best_path = ckpt_dir / "best"
            save_checkpoint(
                best_path, model, optimizer, scaler, scheduler,
                epoch, all_metrics, cfg,
            )
            logger.info(f"  ✓ Новый лучший чекпоинт ({monitor}={monitor_value:.4f}) → {best_path}.safetensors")

        # ---- Сохранение last ----
        if ckpt_cfg.get("save_last", True):
            last_path = ckpt_dir / "last"
            save_checkpoint(
                last_path, model, optimizer, scaler, scheduler,
                epoch, all_metrics, cfg,
            )

        # ---- Периодическое сохранение ----
        if save_every > 0 and epoch % save_every == 0:
            periodic_path = ckpt_dir / f"epoch_{epoch:04d}"
            save_checkpoint(
                periodic_path, model, optimizer, scaler, scheduler,
                epoch, all_metrics, cfg,
            )

    # ------------------------------------------------------------------
    # Финал
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info(f"Лучшая эпоха: {tracker.best_epoch} | {monitor}={tracker.best_value:.4f}")
    logger.info(f"Веса модели: {ckpt_dir / 'best.safetensors'}")
    logger.info(f"Логи:        {cfg['logging']['log_dir']}")
    logger.close()

# ============================================================================
# CLI
# ============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение детектора археологических объектов")
    parser.add_argument("--config", "-c", type=str, default="config.yaml",
                        help="Путь к конфигурационному файлу (default: config.yaml)")
    parser.add_argument("--resume", "-r", type=str, default=None,
                        help="Путь к базовому имени чекпоинта без расширения (напр.: checkpoints/last)")
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Каталог train-expds-2; перекрывает data.root_dir (относительный — от каталога config)",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train(cfg_path=args.config, resume_path=args.resume, data_root_override=args.data_root)
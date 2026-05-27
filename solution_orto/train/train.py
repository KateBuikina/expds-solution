"""
Обучение семантической сегментации орто (выход модели: логиты ``(B, C, H, W)``, как solution-li).

Запуск из каталога ``solution_orto`` (рабочая директория должна быть корнем пакета)::

    python -m train.train --train-img-dir data_expds_prepared/train/images \\
        --train-label-dir data_expds_prepared/train/labels \\
        --val-img-dir data_expds_prepared/val/images \\
        --val-label-dir data_expds_prepared/val/labels

С подготовкой данных из ``train-expds-2`` и обучением одной командой::

    python run_train_expds.py

Параметры архитектуры и лосса — в ``configs/pipeline.yaml`` (секции ``model``, ``classes``, ``training``).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", message=r".*np\.object.*", category=FutureWarning)
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.dataset import (
    IGNORE_INDEX,
    OrthoSegChunkDataset,
    collect_pairs,
    ortho_collate_fn,
)
from train.compile_util import maybe_torch_compile
from train.loss import OrthoSegCompositeLoss, build_class_weight_tensor
from train.model import NUM_CLASSES_TOTAL, build_model


def pick_device(arg: str) -> torch.device:
    """
    arg: ``auto`` — CUDA при наличии, иначе CPU; ``cuda`` — только GPU (ошибка если недоступна); ``cpu`` — принудительно CPU.
    """
    arg = arg.lower().strip()
    if arg == "cpu":
        return torch.device("cpu")
    if arg == "cuda":
        if not torch.cuda.is_available():
            print(
                "CUDA запрошена, но torch.cuda.is_available() == False.\n"
                f"  torch={torch.__version__}, torch.version.cuda={getattr(torch.version, 'cuda', None)}\n"
                "  Установите сборку с GPU: https://pytorch.org/get-started/locally/\n"
                "  Пример: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124",
                file=sys.stderr,
            )
            raise SystemExit(3)
        return torch.device("cuda", 0)
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", 0)
        print(
            "Внимание: CUDA недоступна, обучение на CPU (медленно).\n"
            f"  torch={torch.__version__}, torch.version.cuda={getattr(torch.version, 'cuda', None)}\n"
            "  Для GPU: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124",
            file=sys.stderr,
        )
        return torch.device("cpu")
    raise SystemExit(f"Неизвестный --device: {arg}")


def _amp_context(use_amp: bool):
    if use_amp:
        return autocast("cuda", dtype=torch.float16)
    return nullcontext()


def align_logits(
    logits: torch.Tensor,
    target_hw: Tuple[int, int],
) -> torch.Tensor:
    """Приводит карту логитов к размеру меток (H, W)."""
    h, w = target_hw
    if logits.shape[-2:] == (h, w):
        return logits
    return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


def _accumulate_confusion_iou(
    cm: np.ndarray,
    logits_hw: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    ignore_index: int,
) -> None:
    preds = logits_hw.argmax(dim=1)
    p = preds.detach().cpu().numpy().ravel()
    t = labels.detach().cpu().numpy().ravel()
    m = t != ignore_index
    p = p[m]
    t = t[m]
    if p.size == 0:
        return
    p = np.clip(p, 0, num_classes - 1)
    t = np.clip(t, 0, num_classes - 1)
    idx = t * num_classes + p
    c = np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    cm += c


def _mean_iou_from_confusion(cm: np.ndarray) -> float:
    cmf = cm.astype(np.float64)
    tp = np.diag(cmf)
    fp = cmf.sum(axis=0) - tp
    fn = cmf.sum(axis=1) - tp
    iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn + 1e-8), np.nan)
    return float(np.nanmean(iou))


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: OrthoSegCompositeLoss,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    grad_clip: float,
    use_amp: bool,
    epoch: int,
    num_epochs: int,
    num_classes: int,
    ignore_index: int,
) -> Tuple[float, float]:
    model.train()
    total = 0.0
    n = 0
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    pbar = tqdm(
        loader,
        desc=f"Train {epoch + 1}/{num_epochs}",
        leave=False,
        unit="batch",
    )
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _amp_context(use_amp):
            logits = model(images)
            cls_logits = align_logits(logits, (labels.shape[1], labels.shape[2]))
            loss, _ = criterion(cls_logits, labels, None, None)
        _accumulate_confusion_iou(cm, cls_logits, labels, num_classes, ignore_index)
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        lv = float(loss.detach().cpu())
        total += lv
        n += 1
        pbar.set_postfix(loss=f"{lv:.4f}", miou=f"{_mean_iou_from_confusion(cm):.4f}")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
    avg = total / max(1, n)
    return avg, _mean_iou_from_confusion(cm)


@torch.no_grad()
def validate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: OrthoSegCompositeLoss,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    num_epochs: int,
    num_classes: int,
    ignore_index: int,
) -> Tuple[float, float]:
    model.eval()
    total = 0.0
    n = 0
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    pbar = tqdm(
        loader,
        desc=f"Val {epoch + 1}/{num_epochs}",
        leave=False,
        unit="batch",
    )
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with _amp_context(use_amp):
            logits = model(images)
            cls_logits = align_logits(logits, (labels.shape[1], labels.shape[2]))
            loss, _ = criterion(cls_logits, labels, None, None)
        _accumulate_confusion_iou(cm, cls_logits, labels, num_classes, ignore_index)
        lv = float(loss.cpu())
        total += lv
        n += 1
        pbar.set_postfix(loss=f"{lv:.4f}", miou=f"{_mean_iou_from_confusion(cm):.4f}")
    avg = total / max(1, n)
    return avg, _mean_iou_from_confusion(cm)


@torch.no_grad()
def grid_search_temperature(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    ignore_index: int = IGNORE_INDEX,
    max_pixels: int = 200000,
) -> float:
    """
    Один проход по валидации, субдискретизация пикселей, затем сетка по T для минимума CE(logits/T).
    """
    model.eval()
    flat_logits: List[torch.Tensor] = []
    flat_labels: List[torch.Tensor] = []
    for batch in tqdm(loader, desc="Calib collect", leave=False, unit="batch"):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with _amp_context(use_amp):
            logits = align_logits(model(images), (labels.shape[1], labels.shape[2]))
        b, c, h, w = logits.shape
        lf = logits.permute(0, 2, 3, 1).reshape(-1, c)
        lb = labels.view(-1)
        flat_logits.append(lf.cpu())
        flat_labels.append(lb.cpu())
    logits_cat = torch.cat(flat_logits, dim=0)
    labels_cat = torch.cat(flat_labels, dim=0)
    valid = labels_cat != ignore_index
    if valid.sum() == 0:
        return 1.0
    idx = torch.where(valid)[0]
    if idx.numel() > max_pixels:
        sel = idx[torch.randperm(idx.numel())[:max_pixels]]
    else:
        sel = idx
    logits_cat = logits_cat[sel].float()
    labels_cat = labels_cat[sel].long()
    ts = np.linspace(0.25, 3.5, 28, dtype=np.float64)
    best_t = 1.0
    best = float("inf")
    for t in ts:
        scaled = logits_cat / float(t)
        loss = F.cross_entropy(scaled, labels_cat, reduction="mean")
        v = float(loss)
        if v < best:
            best = v
            best_t = float(t)
    return best_t


def export_safetensors_fp16(model: torch.nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    fp16 = {k: v.detach().cpu().half().contiguous() for k, v in state.items()}
    save_file(fp16, str(path))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Обучение семантической сегментации орто")
    p.add_argument("--train-img-dir", type=str, required=True)
    p.add_argument("--train-label-dir", type=str, required=True)
    p.add_argument("--val-img-dir", type=str, required=True)
    p.add_argument("--val-label-dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=512)
    p.add_argument("--out-dir", type=str, default="models")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "pipeline.yaml"))
    p.add_argument("--pretrained-backbone", action="store_true")
    p.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=("cuda", "cpu", "auto"),
        help="cuda — только GPU (по умолчанию); auto — GPU если есть; cpu — только CPU",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            full_cfg: Dict[str, Any] = yaml.safe_load(f) or {}
    except OSError as e:
        raise SystemExit(f"Не удалось прочитать конфиг {cfg_path}: {e}") from e
    tcfg = full_cfg.get("training") or {}
    if args.pretrained_backbone:
        full_cfg.setdefault("model", {})["pretrained"] = True
    device = pick_device(args.device)
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        try:
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
        name = torch.cuda.get_device_name(device.index or 0)
        print(f"Устройство: {device} ({name})", flush=True)
    else:
        print(f"Устройство: {device}", flush=True)

    lr = float(args.lr) if args.lr is not None else float(tcfg.get("lr", 1e-4))
    weight_decay = (
        float(args.weight_decay) if args.weight_decay is not None else float(tcfg.get("weight_decay", 0.05))
    )
    warmup_epochs = int(tcfg.get("warmup_epochs", 3))
    early_stopping_patience = int(tcfg.get("early_stopping_patience", 0))
    recall_fg_prob = float(tcfg.get("recall_fg_prob", 0.85))
    mosaic_prob = float(tcfg.get("mosaic_prob", 0.42))
    bg_w = float(tcfg.get("background_weight", 0.42))
    lambda_dice = float(tcfg.get("lambda_dice", 1.0))
    lambda_inst = float(tcfg.get("lambda_instance", 1.0))
    focal_gamma = float(tcfg.get("focal_gamma", 2.0))
    label_smoothing = float(tcfg.get("label_smoothing", 0.0))
    fg_scale_cfg = tcfg.get("focal_fg_per_class_scale")

    train_pairs = collect_pairs(args.train_img_dir, args.train_label_dir)
    val_pairs = collect_pairs(args.val_img_dir, args.val_label_dir)
    if not train_pairs:
        raise SystemExit("Нет пар train изображение–метка.")
    if not val_pairs:
        raise SystemExit("Нет пар val изображение–метка.")

    train_ds = OrthoSegChunkDataset(
        train_pairs,
        chunk_size=args.chunk_size,
        training=True,
        recall_fg_prob=recall_fg_prob,
        mosaic_prob=mosaic_prob,
    )
    val_ds = OrthoSegChunkDataset(val_pairs, chunk_size=args.chunk_size, training=False)

    batch_size = min(args.batch_size, int(tcfg.get("max_batch_size", 8)))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        collate_fn=ortho_collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        collate_fn=ortho_collate_fn,
    )

    n_cls = int((full_cfg.get("classes") or {}).get("num_classes", NUM_CLASSES_TOTAL))
    if n_cls != NUM_CLASSES_TOTAL:
        print(
            f"Предупреждение: classes.num_classes={n_cls}, ожидается {NUM_CLASSES_TOTAL} "
            f"(5 объектов + фон) для совместимости с метками и инференсом.",
            flush=True,
        )
    model = build_model(full_cfg).to(device)
    if use_amp:
        model = maybe_torch_compile(model)

    if fg_scale_cfg is not None:
        class_w = build_class_weight_tensor(
            background_weight=bg_w,
            device=device,
            fg_per_class_scale=[float(x) for x in fg_scale_cfg],
        )
        criterion = OrthoSegCompositeLoss(
            class_weights=class_w,
            lambda_dice=lambda_dice,
            lambda_instance=lambda_inst,
            focal_gamma=focal_gamma,
            background_weight=bg_w,
            label_smoothing=label_smoothing,
        ).to(device)
    else:
        criterion = OrthoSegCompositeLoss(
            lambda_dice=lambda_dice,
            lambda_instance=lambda_inst,
            focal_gamma=focal_gamma,
            background_weight=bg_w,
            label_smoothing=label_smoothing,
        ).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_epochs = max(1, args.epochs)
    if warmup_epochs > 0 and warmup_epochs < total_epochs:
        scheduler = SequentialLR(
            optimizer,
            [
                LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs),
                CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup_epochs)),
            ],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=total_epochs)
    scaler = (
        GradScaler("cuda", enabled=True)
        if use_amp
        else GradScaler(enabled=False)
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "ortho_model.safetensors"
    calib_path = out_dir / "calibration.json"

    grad_clip = float(tcfg.get("gradient_clip_max_norm", 1.0))

    best_val = float("inf")
    epochs_no_improve = 0
    planned_epochs = max(1, args.epochs)
    epoch_bar = tqdm(range(planned_epochs), desc="Epochs", unit="epoch")
    for epoch in epoch_bar:
        tr, tr_iou = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            grad_clip,
            use_amp,
            epoch,
            planned_epochs,
            n_cls,
            IGNORE_INDEX,
        )
        va, va_iou = validate_loss(
            model, val_loader, criterion, device, use_amp, epoch, planned_epochs,
            n_cls, IGNORE_INDEX,
        )
        scheduler.step()
        epoch_bar.set_postfix(
            train=f"{tr:.4f}",
            tr_iou=f"{tr_iou:.4f}",
            val=f"{va:.4f}",
            val_iou=f"{va_iou:.4f}",
        )
        tqdm.write(
            f"epoch {epoch + 1}/{planned_epochs} train_loss={tr:.4f} train_mIoU={tr_iou:.4f} "
            f"val_loss={va:.4f} val_mIoU={va_iou:.4f}"
        )
        if va < best_val:
            best_val = va
            export_safetensors_fp16(model, best_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if early_stopping_patience > 0 and epochs_no_improve >= early_stopping_patience:
            tqdm.write(
                f"Ранняя остановка: нет улучшения val {early_stopping_patience} эпох "
                f"(сделано {epoch + 1}/{planned_epochs})."
            )
            break

    tqdm.write("Калибровка temperature…")
    if best_path.is_file():
        tensors = load_file(str(best_path))
        model.load_state_dict({k: v.float().to(device) for k, v in tensors.items()})
    temp = grid_search_temperature(model, val_loader, device, use_amp)
    calib: Dict[str, Any] = {"temperature": temp}
    with open(calib_path, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)
    print(f"calibration temperature={temp:.4f} saved to {calib_path}")


if __name__ == "__main__":
    main()

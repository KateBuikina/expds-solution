"""
train.py (corrected & optimized for T4/Colab)
"""
from __future__ import annotations
import os
import warnings
for _env_k, _env_v in (
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("TF_CPP_MIN_LOG_LEVEL", "2"),
):
    os.environ.setdefault(_env_k, _env_v)
warnings.filterwarnings("ignore", message=r".*np\.object.*", category=FutureWarning)
import argparse
import logging
import platform
import random
import sys
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from safetensors.torch import save_file as safetensors_save

from dataset import build_datasets
from loss import build_loss
from metrics import build_metrics
from model import build_model
from paths import resolve_data_root

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger("train")
_W = 65

def _line(char: str = "─") -> None: logger.info(char * _W)
def _header(text: str, char: str = "═") -> None:
    logger.info(char * _W); logger.info(f"  {text}"); logger.info(char * _W)
def _kv(key: str, value) -> None: logger.info(f"    {key:<32s} {value}")
def _ok(text: str) -> None: logger.info(f"  OK  {text}")
def _warn(text: str) -> None: logger.info(f"  !!  {text}")

def get_gpu_usage():
    if torch.cuda.is_available():
        return f"{torch.cuda.memory_allocated()/1e9:.2f}/{torch.cuda.max_memory_allocated()/1e9:.2f}GB"
    return "CPU"

def set_seed(seed: int, cfg: Dict | None = None) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    tcfg = (cfg or {}).get("training", {})
    if "cudnn_benchmark" in tcfg:
        bench = bool(tcfg["cudnn_benchmark"])
    else:
        bench = platform.system() != "Windows"
    torch.backends.cudnn.benchmark = bench
    if platform.system() == "Windows" and not bench:
        logger.info("cudnn.benchmark=false (Windows: без автоподбора, иначе часто зависание прогрева/первого шага)")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

def load_config(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _print_config_summary(cfg: Dict) -> None:
    t = cfg["training"]
    _header("Configuration summary")
    _kv("Batch size", t["batch_size"])
    _kv("Epochs", t["epochs"])
    _kv("LR", t["learning_rate"])
    if t.get("max_steps_per_epoch"):
        _kv("max_steps_per_epoch", t["max_steps_per_epoch"])
    if t.get("max_val_steps_per_epoch"):
        _kv("max_val_steps_per_epoch", t["max_val_steps_per_epoch"])
    m = cfg.get("model", {})
    if m.get("base_features"):
        _kv("UNet base_features", m["base_features"])
    if m.get("depth"):
        _kv("UNet depth", m["depth"])
    _line()

def save_model_safetensors(
    path: Path,
    state_dict: Dict[str, torch.Tensor],
    *,
    epoch: int | None = None,
    best_iou: float | None = None,
    extra_metadata: Dict[str, str] | None = None,
) -> None:
    path = Path(path)
    if path.suffix.lower() != ".safetensors":
        path = path.with_suffix(".safetensors")
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
    metadata: Dict[str, str] = {"format": "solution-mag-unet"}
    if epoch is not None:
        metadata["epoch"] = str(int(epoch))
    if best_iou is not None:
        metadata["best_iou"] = f"{float(best_iou):.8f}"
    if extra_metadata:
        metadata.update({k: str(v) for k, v in extra_metadata.items()})
    safetensors_save(tensors, str(path), metadata=metadata)

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, cfg, epoch, total_epochs):
    model.train()
    train_metrics = build_metrics(cfg)
    use_amp = device.type == "cuda"
    grad_clip = float(cfg["training"].get("grad_clip", 1.0))
    total_loss = 0.0
    t_log = time.time()
    grad_accum_steps = int(cfg["training"].get("gradient_accumulation_steps", 1))
    n_batches = len(loader)
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [train]", total=n_batches, leave=False, miniters=1, smoothing=0.05)

    for step, (images, masks) in enumerate(pbar, start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks) / grad_accum_steps
        train_metrics.update(logits.float(), masks)
        scaler.scale(loss).backward()
        if (step % grad_accum_steps == 0) or (step == n_batches):
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True)
        else:
            grad_norm = torch.tensor(0.0, device=device)
        total_loss += loss.item() * grad_accum_steps
        dt = time.time() - t_log + 1e-6
        samples_per_sec = images.size(0) / dt
        t_log = time.time()
        pbar.set_postfix({
            "loss": f"{loss.item()*grad_accum_steps:.4f}",
            "avg": f"{(total_loss/step):.4f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            "gnorm": f"{float(grad_norm):.2f}",
            "img/s": f"{samples_per_sec:.1f}",
            "vram": get_gpu_usage()
        })
    m_tr = train_metrics.compute()
    train_iou = float(m_tr.get("mean_iou", 0.0))
    return total_loss / max(1, n_batches), train_iou

@torch.no_grad()
def validate(model, loader, criterion, metrics_tracker, device, cfg):
    model.eval(); metrics_tracker.reset(); total_loss = 0.0
    max_val = cfg["training"].get("max_val_steps_per_epoch")
    max_val = int(max_val) if max_val is not None else None
    n_batches = 0
    pbar = tqdm(loader, desc="Validation", leave=False)
    for images, masks in pbar:
        images = images.to(device); masks = masks.to(device)
        logits = model(images); loss = criterion(logits, masks)
        total_loss += loss.item(); metrics_tracker.update(logits.float(), masks)
        n_batches += 1
        if max_val is not None and n_batches >= max_val:
            break
    return total_loss / max(1, n_batches), metrics_tracker.compute()

def _maybe_torch_compile(model: torch.nn.Module, cfg: Dict, device: torch.device) -> torch.nn.Module:
    if device.type != "cuda":
        return model
    tcfg = cfg.get("training", {})
    if tcfg.get("torch_compile") is False:
        logger.info("torch.compile отключён (training.torch_compile: false)")
        return model
    if platform.system() == "Windows":
        logger.info(
            "torch.compile пропущен: на Windows Inductor нужен Triton "
            "(установка сложная; обучение без compile)"
        )
        return model
    try:
        import triton  # noqa: F401
    except ImportError:
        logger.info("torch.compile пропущен: нет пакета triton")
        return model
    try:
        compiled = torch.compile(model, mode="reduce-overhead")
        logger.info("torch.compile активирован (Inductor)")
        return compiled
    except Exception as e:
        logger.warning("torch.compile не активирован: %s", e)
        return model


def _make_loaders(train_ds, val_ds, cfg: Dict, device: torch.device):
    nw = int(cfg["training"].get("num_workers", 2))
    bs = int(cfg["training"]["batch_size"])
    kw: Dict = {"num_workers": nw, "pin_memory": device.type == "cuda"}
    if nw > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = 2
    max_steps = cfg["training"].get("max_steps_per_epoch")
    max_steps = int(max_steps) if max_steps is not None else None
    if max_steps is not None and max_steps > 0:
        gen = torch.Generator()
        gen.manual_seed(int(cfg["training"].get("seed", 42)))
        n_draw = max_steps * bs
        sampler = RandomSampler(train_ds, replacement=True, num_samples=n_draw, generator=gen)
        train_loader = DataLoader(
            train_ds,
            batch_size=bs,
            sampler=sampler,
            shuffle=False,
            drop_last=True,
            **kw,
        )
        logger.info("Train: max_steps_per_epoch=%d → %d батчей/эпоху (случайные патчи)", max_steps, len(train_loader))
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            drop_last=True,
            **kw,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        drop_last=False,
        **kw,
    )
    return train_loader, val_loader


def train(config_path: str | Path = "config.yaml", data_root_override: str | None = None) -> None:
    _header("TRAINING")
    cfg_path = Path(config_path).resolve()
    cfg = load_config(cfg_path)
    root_raw = (
        data_root_override
        if data_root_override is not None
        else str(cfg["data"].get("root_dir", "../train-expds-2"))
    )
    root_resolved = resolve_data_root(root_raw, cfg_path)
    cfg["data"]["root_dir"] = str(root_resolved)
    cls_map = cfg.get("classes") or {}
    if cls_map:
        cfg["num_classes"] = max(int(v) for v in cls_map.values()) + 1
    logger.info("Данные: %s", root_resolved)
    set_seed(int(cfg["training"].get("seed", 42)), cfg)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"✅ CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logger.warning("⚠️ No GPU. Running on CPU.")
    _print_config_summary(cfg)
    train_ds, val_ds = build_datasets(cfg)
    train_loader, val_loader = _make_loaders(train_ds, val_ds, cfg, device)
    
    model = build_model(cfg).to(device)
    model = _maybe_torch_compile(model, cfg, device)
    criterion = build_loss(cfg, device)
    metrics_tracker = build_metrics(cfg)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])
    scaler = torch.amp.GradScaler()  # ✅ Без device=...
    
    best_iou = -1
    patience = cfg["training"].get("early_stopping_patience", 10)
    no_improve = 0
    epoch_bar = tqdm(range(1, cfg["training"]["epochs"] + 1), desc="Training Progress")
    
    for epoch in epoch_bar:
        if epoch > 1 and device.type == "cuda":
            torch.cuda.empty_cache()
        train_loss, train_iou = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, cfg, epoch, cfg["training"]["epochs"])
        val_loss, metrics = validate(model, val_loader, criterion, metrics_tracker, device, cfg)
        scheduler.step()
        mean_iou = metrics.get("mean_iou", 0.0)
        epoch_bar.set_postfix({
            "train_loss": f"{train_loss:.4f}",
            "train_iou": f"{train_iou:.4f}",
            "val_loss": f"{val_loss:.4f}",
            "val_iou": f"{mean_iou:.4f}",
        })
        if mean_iou > best_iou:
            best_iou = mean_iou; no_improve = 0; _ok(f"New BEST 🚀 mIoU={best_iou:.4f}")
            save_model_safetensors(
                Path("checkpoints") / "ckpt_best",
                model.state_dict(),
                epoch=epoch,
                best_iou=best_iou,
            )
        else:
            no_improve += 1; _warn(f"No improvement ({no_improve}/{patience})")
        if no_improve >= patience: _warn("Early stopping triggered"); break
    _ok("Training finished")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Обучение магнитометрии (solution-mag)")
    ap.add_argument(
        "-c",
        "--config",
        type=str,
        default="config.yaml",
        help="Путь к config.yaml (относительно cwd или абсолютный)",
    )
    ap.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Каталог train-expds-2; перекрывает data.root_dir (относительный — от каталога конфига)",
    )
    args = ap.parse_args()
    train(config_path=args.config, data_root_override=args.data_root)
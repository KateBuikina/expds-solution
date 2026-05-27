"""
Исправленная версия logger.py без Unicode символов для Windows
Замените содержимое my_utils/logger.py на этот код
"""

from __future__ import annotations

import csv
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Попытка импортировать colorlog для цветного вывода
# ---------------------------------------------------------------------------
try:
    import colorlog  # pip install colorlog
    _COLOR_AVAILABLE = True
except ImportError:
    _COLOR_AVAILABLE = False

# ---------------------------------------------------------------------------
# Попытка импортировать TensorBoard SummaryWriter
# ---------------------------------------------------------------------------
try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    _TB_AVAILABLE = False


class TrainingLogger:
    """
    Единая точка логирования для цикла обучения.

    Parameters
    ----------
    log_dir : str | Path
        Папка для хранения лог-файлов.
    log_file : str
        Имя CSV-файла с метриками (например, "training.csv").
    console_level : str
        Уровень консольного логгера ("DEBUG", "INFO", "WARNING", …).
    use_tensorboard : bool
        Создавать ли SummaryWriter.
    tensorboard_dir : str | Path | None
        Папка для TensorBoard runs. Если None — использует log_dir/tb.
    experiment_name : str
        Имя эксперимента (добавляется к именам файлов).
    """

    def __init__(
        self,
        log_dir: str | Path = "./logs",
        log_file: str = "training.csv",
        console_level: str = "INFO",
        use_tensorboard: bool = True,
        tensorboard_dir: Optional[str | Path] = None,
        experiment_name: str = "experiment",
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name

        # ------------------------------------------------------------------
        # Python logger (консоль + файл)
        # ------------------------------------------------------------------
        self.logger = self._build_logger(console_level)

        # ------------------------------------------------------------------
        # CSV-файл метрик
        # ------------------------------------------------------------------
        self.csv_path = self.log_dir / log_file
        self._csv_initialized = False
        self._csv_fieldnames: list[str] = []

        # ------------------------------------------------------------------
        # TensorBoard
        # ------------------------------------------------------------------
        self.tb_writer: Optional[Any] = None
        if use_tensorboard:
            if _TB_AVAILABLE:
                tb_dir = Path(tensorboard_dir) if tensorboard_dir else self.log_dir / "tb" / experiment_name
                tb_dir.mkdir(parents=True, exist_ok=True)
                self.tb_writer = SummaryWriter(log_dir=str(tb_dir))
                self.info(f"TensorBoard -> {tb_dir}")
            else:
                self.warning(
                    "torch.utils.tensorboard не найден. "
                    "Установите tensorboard: pip install tensorboard"
                )

        # Метка времени запуска
        self._start_time = time.time()

    # ------------------------------------------------------------------
    # Делегаты Python logger
    # ------------------------------------------------------------------

    def debug(self, msg: str) -> None:
        self.logger.debug(msg)

    def info(self, msg: str) -> None:
        self.logger.info(msg)

    def warning(self, msg: str) -> None:
        self.logger.warning(msg)

    def error(self, msg: str) -> None:
        self.logger.error(msg)

    # ------------------------------------------------------------------
    # Логирование эпохи
    # ------------------------------------------------------------------

    def log_epoch(
        self,
        epoch: int,
        total_epochs: int,
        metrics: Dict[str, float],
        epoch_time: float,
    ) -> None:
        """
        Записывает метрики одной эпохи.

        Parameters
        ----------
        epoch : int
            Номер текущей эпохи (1-based).
        total_epochs : int
            Всего эпох.
        metrics : dict
            Словарь {имя_метрики: значение}, например
            {"train_loss": 0.42, "val_loss": 0.38, "val_iou": 0.67, "val_dice": 0.74}.
        epoch_time : float
            Время эпохи в секундах.
        """
        # Красивый консольный вывод
        metric_str = " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
        elapsed = time.time() - self._start_time
        self.info(
            f"Epoch {epoch:>3}/{total_epochs} | {metric_str} | "
            f"epoch_time: {epoch_time:.1f}s | elapsed: {self._fmt_time(elapsed)}"
        )

        # CSV
        self._write_csv({"epoch": epoch, "epoch_time": round(epoch_time, 2), **metrics})

        # TensorBoard
        if self.tb_writer is not None:
            for k, v in metrics.items():
                self.tb_writer.add_scalar(k, v, global_step=epoch)
            self.tb_writer.add_scalar("epoch_time", epoch_time, global_step=epoch)

    def log_step(self, step: int, metrics: Dict[str, float]) -> None:
        """Логирование шага (батча) — только в TensorBoard."""
        if self.tb_writer is not None:
            for k, v in metrics.items():
                self.tb_writer.add_scalar(k, v, global_step=step)

    def log_lr(self, epoch: int, lr: float) -> None:
        """Логирование learning rate."""
        self.debug(f"  LR = {lr:.2e}")
        if self.tb_writer is not None:
            self.tb_writer.add_scalar("learning_rate", lr, global_step=epoch)

    def log_config(self, config: Dict[str, Any]) -> None:
        """Сохраняет конфиг в текстовый файл."""
        cfg_path = self.log_dir / f"{self.experiment_name}_config.txt"
        with open(cfg_path, "w", encoding="utf-8") as f:
            import yaml  # отложенный импорт
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
        self.info(f"Config saved -> {cfg_path}")

    def close(self) -> None:
        """Освобождает ресурсы."""
        if self.tb_writer is not None:
            self.tb_writer.close()
        total = time.time() - self._start_time
        self.info(f"Training complete. Total time: {self._fmt_time(total)}")

    # ------------------------------------------------------------------
    # Приватные методы
    # ------------------------------------------------------------------

    def _build_logger(self, level_str: str) -> logging.Logger:
        level = getattr(logging, level_str.upper(), logging.INFO)
        logger = logging.getLogger(f"ArchDetector.{self.experiment_name}")
        logger.setLevel(logging.DEBUG)
        logger.handlers.clear()
        logger.propagate = False

        # Консольный хэндлер
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)

        if _COLOR_AVAILABLE:
            fmt = colorlog.ColoredFormatter(
                "%(log_color)s%(asctime)s [%(levelname)-8s]%(reset)s %(message)s",
                datefmt="%H:%M:%S",
                log_colors={
                    "DEBUG": "cyan",
                    "INFO": "green",
                    "WARNING": "yellow",
                    "ERROR": "red",
                    "CRITICAL": "bold_red",
                },
            )
        else:
            fmt = logging.Formatter(
                "%(asctime)s [%(levelname)-8s] %(message)s",
                datefmt="%H:%M:%S",
            )
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        # Файловый хэндлер
        log_txt = self.log_dir / f"{self.experiment_name}.log"
        fh = logging.FileHandler(log_txt, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)-8s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(fh)

        return logger

    def _write_csv(self, row: Dict[str, Any]) -> None:
        if not self._csv_initialized:
            self._csv_fieldnames = list(row.keys())
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self._csv_fieldnames)
                writer.writeheader()
            self._csv_initialized = True

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._csv_fieldnames, extrasaction="ignore")
            writer.writerow(row)

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        h, rem = divmod(int(seconds), 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Вспомогательная фабрика
# ---------------------------------------------------------------------------

def build_logger(cfg: Dict[str, Any]) -> TrainingLogger:
    """Создаёт TrainingLogger из секции config['logging'] + config['project']."""
    log_cfg = cfg.get("logging", {})
    proj_cfg = cfg.get("project", {})
    return TrainingLogger(
        log_dir=log_cfg.get("log_dir", "./logs"),
        log_file=log_cfg.get("log_file", "training.csv"),
        console_level=log_cfg.get("console_level", "INFO"),
        use_tensorboard=log_cfg.get("tensorboard", True),
        tensorboard_dir=log_cfg.get("tensorboard_dir", None),
        experiment_name=proj_cfg.get("experiment", "experiment"),
    )

# -*- coding: utf-8 -*-
from __future__ import annotations

import sys

import torch


def maybe_torch_compile(model: torch.nn.Module) -> torch.nn.Module:
    """
    ``torch.compile`` с Inductor на GPU требует Triton; на Windows Triton обычно нет —
    тогда компиляция падает на первом ``forward``. Без Triton / на win32 модель не трогаем.
    """
    if sys.platform == "win32":
        return model
    try:
        import triton  # noqa: F401
    except ImportError:
        return model
    try:
        return torch.compile(model, mode="reduce-overhead")
    except Exception:
        return model

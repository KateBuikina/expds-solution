from __future__ import annotations

import os
import sys

import torch


def maybe_torch_compile(model: torch.nn.Module) -> torch.nn.Module:
    if os.environ.get("FINAL_TORCH_COMPILE", "").strip() not in ("1", "true", "yes"):
        return model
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

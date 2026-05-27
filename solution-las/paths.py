from __future__ import annotations

from pathlib import Path


def resolve_data_root(root_dir: str | Path, config_path: Path) -> Path:
    p = Path(root_dir)
    if p.is_absolute():
        return p.resolve()
    return (config_path.resolve().parent / p).resolve()

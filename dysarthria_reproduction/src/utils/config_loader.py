from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return config


def resolve_project_path(project_root: str | Path, configured_path: str | None) -> Path | None:
    if configured_path is None:
        return None
    path = Path(configured_path)
    return path if path.is_absolute() else (Path(project_root) / path).resolve()

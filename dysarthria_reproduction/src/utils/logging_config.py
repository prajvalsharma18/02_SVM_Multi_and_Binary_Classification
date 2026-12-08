from __future__ import annotations

import logging
from pathlib import Path


def configure_logging(level: str = "INFO", log_directory: str | Path = "./logs") -> logging.Logger:
    project_root = Path(__file__).resolve().parents[2]
    log_dir = (project_root / log_directory).resolve() if not Path(log_directory).is_absolute() else Path(log_directory)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("dysarthria_reproduction")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        logger.addHandler(console)

        file_handler = logging.FileHandler(log_dir / "project.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

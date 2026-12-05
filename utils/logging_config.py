"""Application logging configuration for PayPilot AI."""

from __future__ import annotations

import logging
from pathlib import Path

from utils.config import BASE_DIR


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root/application logging without exposing sensitive credentials."""
    logger = logging.getLogger("paypilot_ai")
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        log_dir = Path(BASE_DIR) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "paypilot.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # Read-only filesystem fallback (e.g., restricted cloud environments)
        pass

    return logger


logger = setup_logging()

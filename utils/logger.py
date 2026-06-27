"""Centralized logging utilities for the project."""

from __future__ import annotations

import logging
import os
from typing import Optional


def _resolve_log_level(default: str = "INFO") -> int:
    """Resolve log level from LOG_LEVEL env var with safe fallback."""
    level_name = os.getenv("LOG_LEVEL", default).upper()
    return getattr(logging, level_name, logging.INFO)


def configure_logging(level: Optional[int] = None) -> None:
    """Configure root logging once with a consistent project format."""
    root_logger = logging.getLogger()

    if root_logger.handlers:
        if level is not None:
            root_logger.setLevel(level)
        return

    logging.basicConfig(
        level=level if level is not None else _resolve_log_level(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for the given module name."""
    configure_logging()
    return logging.getLogger(name)

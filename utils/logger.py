"""Logging utilities.

Provides a single :func:`get_logger` factory that configures the root handler
once (idempotently) using the level from application settings.
"""
from __future__ import annotations

import logging
import sys

from config import get_settings

_CONFIGURED = False
_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    settings = get_settings()
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(settings.log_level.upper())
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger with shared formatting/level."""
    _configure_root()
    return logging.getLogger(name)

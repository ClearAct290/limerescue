# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Logging helpers (rotating log files + optional callback sink for the GUI)."""
from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path
from typing import Callable, Optional

_FMT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(name: str = "limerescue", log_dir: Optional[Path] = None, level: int = logging.INFO,
                  console: bool = True) -> logging.Logger:
    root = logging.getLogger("lime_rescue")
    root.setLevel(level)
    for h in list(root.handlers):
        if getattr(h, "_lr_managed", False):
            root.removeHandler(h)
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(Path(log_dir) / f"{name}.log", maxBytes=5_000_000,
                                                  backupCount=3, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_FMT)); fh._lr_managed = True  # type: ignore[attr-defined]
        root.addHandler(fh)
    if console:
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(levelname)s: %(message)s")); sh._lr_managed = True  # type: ignore[attr-defined]
        root.addHandler(sh)
    root.propagate = False
    return root


class CallbackHandler(logging.Handler):
    """Forwards formatted log records to a callable (used by the trainer GUI log panel)."""

    def __init__(self, callback: Callable[[str], None], level: int = logging.INFO):
        super().__init__(level)
        self.callback = callback
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        self._lr_managed = False

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.callback(self.format(record))
        except Exception:
            pass


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"lime_rescue.{name}")

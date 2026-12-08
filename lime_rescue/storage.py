# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Temporary-file management and atomic file helpers.

Safety rule: nothing in this module ever deletes a directory unless it lives *inside* a
configured temp/cache root AND carries the LimeRescue marker file.  User music libraries
are therefore never touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from .logging_config import get_logger

log = get_logger("storage")
MARKER = ".limerescue_tmp"


def make_temp_dir(root: Path, prefix: str = "lr_") -> Path:
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    (d / MARKER).write_text(str(time.time()))
    return d


def safe_rmtree(path: Path, root: Path) -> bool:
    """Delete `path` only if it is a marked directory strictly inside `root`."""
    try:
        path, root = Path(path).resolve(), Path(root).resolve()
        if path == root or root not in path.parents:
            log.warning("refused to delete %s (outside temp root)", path); return False
        if not (path / MARKER).exists():
            log.warning("refused to delete %s (no LimeRescue marker)", path); return False
        shutil.rmtree(path, ignore_errors=True)
        return not path.exists()
    except Exception as e:  # pragma: no cover
        log.warning("cleanup failed for %s: %s", path, e); return False


class TempDir:
    """Context manager: unique temp dir that is removed on exit (success or error)."""

    def __init__(self, root: Path, prefix: str = "lr_"):
        self.root, self.prefix, self.path = Path(root), prefix, None  # type: ignore[assignment]

    def __enter__(self) -> Path:
        self.path = make_temp_dir(self.root, self.prefix); return self.path

    def __exit__(self, *exc) -> None:
        if self.path is not None:
            safe_rmtree(self.path, self.root)


def purge_stale_temp(root: Path, max_age_s: float = 3600.0) -> int:
    """Remove marked temp dirs older than `max_age_s` (leftovers from crashes)."""
    n = 0; root = Path(root)
    if not root.is_dir(): return 0
    for d in root.iterdir():
        try:
            if d.is_dir() and (d / MARKER).exists() and time.time() - (d / MARKER).stat().st_mtime > max_age_s:
                n += int(safe_rmtree(d, root))
        except OSError:
            pass
    return n


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try: os.remove(tmp)
            except OSError: pass


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def atomic_torch_save(obj: Any, path: Path) -> None:
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def free_disk_mb(path: Path) -> int:
    p = Path(path)
    while not p.exists() and p != p.parent: p = p.parent
    return int(shutil.disk_usage(p).free / 2**20)


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TB"


def human_time(s: float) -> str:
    s = int(max(0, s))
    h, r = divmod(s, 3600); m, sec = divmod(r, 60)
    return f"{h}h {m:02d}m" if h else (f"{m}m {sec:02d}s" if m else f"{sec}s")


def slugify(name: str, default: str = "model") -> str:
    out = "".join(c if (c.isalnum() or c in "-_") else "-" for c in name.strip().lower())
    out = "-".join(p for p in out.split("-") if p)
    return out[:48] or default

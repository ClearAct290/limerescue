# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""FTP / FTPS music library access — one file at a time.

Design (space-saving):
  1. Recursively *list* the remote tree (no bulk download).
  2. When a song is needed for probing or training, download that single file
     into a marked temp directory, use it, then delete it immediately.
  3. Credentials are never written to disk.

Plain FTP and explicit FTPS (AUTH TLS) are supported via the standard library.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from dataclasses import dataclass, field
from ftplib import FTP, FTP_TLS, error_perm
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .logging_config import get_logger
from .storage import MARKER, make_temp_dir, safe_rmtree

log = get_logger("ftp")

ProgressFn = Callable[[float, str], None]

_AUDIO_HINTS = {
    ".flac", ".wav", ".wave", ".mp3", ".mp2", ".wma", ".aac", ".m4a", ".m4b",
    ".ogg", ".oga", ".opus", ".spx", ".aiff", ".aif", ".alac", ".ape", ".wv",
    ".mpc", ".tta", ".ac3", ".eac3", ".dts", ".amr", ".caf", ".mka", ".ra",
    ".rm", ".w64", ".dsf", ".dff",
}


@dataclass
class FTPConfig:
    host: str = ""
    port: int = 21
    username: str = "anonymous"
    password: str = ""
    remote_path: str = "/"
    use_tls: bool = False
    passive: bool = True
    timeout: float = 45.0
    max_files: int = 0  # 0 = no limit (listing / training song cap)


@dataclass
class RemoteFile:
    rel: str          # path relative to remote_path, posix separators
    size: int = 0


def _connect(cfg: FTPConfig) -> FTP:
    if not cfg.host.strip():
        raise ValueError("FTP host is required")
    port = int(cfg.port or 21)
    if cfg.use_tls:
        ftp: FTP = FTP_TLS()
        ftp.connect(cfg.host.strip(), port, timeout=cfg.timeout)
        ftp.login(cfg.username or "anonymous", cfg.password or "")
        try:
            ftp.prot_p()
        except Exception as e:
            log.warning("FTPS PROT P failed (%s) — control-channel TLS only", e)
    else:
        ftp = FTP()
        ftp.connect(cfg.host.strip(), port, timeout=cfg.timeout)
        ftp.login(cfg.username or "anonymous", cfg.password or "")
    ftp.set_pasv(bool(cfg.passive))
    return ftp


def _cwd_start(ftp: FTP, cfg: FTPConfig) -> str:
    start = (cfg.remote_path or "/").rstrip("/") or "/"
    if start not in (".", "/"):
        ftp.cwd(start)
    return start


def test_connection(cfg: FTPConfig) -> Tuple[bool, str]:
    try:
        ftp = _connect(cfg)
        try:
            _cwd_start(ftp, cfg)
            pwd = ftp.pwd()
            names: List[str] = []
            ftp.retrlines("NLST", names.append)
            n = len(names)
            ftp.quit()
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass
            raise
        return True, f"Connected. Remote directory: {pwd} ({n} entries visible)"
    except Exception as e:
        return False, f"Connection failed: {e}"


def list_audio_files(
    cfg: FTPConfig,
    progress: Optional[ProgressFn] = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> List[RemoteFile]:
    """Recursively list audio files under remote_path. Downloads nothing."""
    ftp = _connect(cfg)
    out: List[RemoteFile] = []
    try:
        start = _cwd_start(ftp, cfg)
        if progress:
            progress(0.0, "Listing remote files…")

        def walk(prefix: str) -> None:
            if cancel and cancel():
                return
            if cfg.max_files and len(out) >= cfg.max_files:
                return
            entries: List[Tuple[str, bool, int]] = []
            try:
                for name, facts in ftp.mlsd():
                    if name in (".", ".."):
                        continue
                    is_dir = facts.get("type", "").lower() == "dir"
                    size = 0
                    if not is_dir:
                        try:
                            size = int(facts.get("size") or 0)
                        except (TypeError, ValueError):
                            size = 0
                    entries.append((name, is_dir, size))
            except (error_perm, AttributeError):
                names: List[str] = []
                ftp.retrlines("NLST", names.append)
                for name in names:
                    if name in (".", ".."):
                        continue
                    is_dir = False
                    try:
                        ftp.cwd(name)
                        ftp.cwd("..")
                        is_dir = True
                    except error_perm:
                        pass
                    entries.append((name, is_dir, 0))

            for name, is_dir, size in entries:
                if cancel and cancel():
                    return
                if cfg.max_files and len(out) >= cfg.max_files:
                    return
                rel = f"{prefix}/{name}" if prefix else name
                if is_dir:
                    try:
                        ftp.cwd(name)
                        walk(rel)
                        ftp.cwd("..")
                    except error_perm as e:
                        log.debug("skip dir %s: %s", rel, e)
                else:
                    ext = os.path.splitext(name)[1].lower()
                    if ext in _AUDIO_HINTS:
                        out.append(RemoteFile(rel=rel.replace("\\", "/"), size=size))
                        if progress and len(out) % 25 == 0:
                            progress(min(0.9, len(out) / 500.0), f"Found {len(out)} audio files…")

        walk("")
        if progress:
            progress(1.0, f"Found {len(out)} remote audio files")
        return out
    finally:
        try:
            ftp.quit()
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass


class FTPSession:
    """Thread-safe one-file download helper. Opens a connection per download for robustness."""

    def __init__(self, cfg: FTPConfig, temp_root: Path):
        self.cfg = cfg
        self.temp_root = Path(temp_root)
        self.temp_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def download(self, rel: str) -> Path:
        """Download a single remote file into a fresh marked temp dir. Caller must delete when done."""
        rel = rel.replace("\\", "/").lstrip("/")
        with self._lock:
            stage = make_temp_dir(self.temp_root, prefix="song_")
            local = stage / Path(rel).name
            ftp = _connect(self.cfg)
            try:
                start = _cwd_start(ftp, self.cfg)
                parts = rel.split("/")
                for p in parts[:-1]:
                    ftp.cwd(p)
                with open(local, "wb") as f:
                    ftp.retrbinary(f"RETR {parts[-1]}", f.write)
            finally:
                try:
                    ftp.quit()
                except Exception:
                    try:
                        ftp.close()
                    except Exception:
                        pass
            if not local.is_file() or local.stat().st_size == 0:
                safe_rmtree(stage, self.temp_root)
                raise RuntimeError(f"FTP download empty or failed: {rel}")
            return local

    def release(self, local_path: Path) -> None:
        """Delete the temp dir that holds a downloaded song (and only that marked dir)."""
        p = Path(local_path)
        # song file lives in stage/; stage has MARKER
        stage = p.parent
        if (stage / MARKER).exists():
            safe_rmtree(stage, self.temp_root)
        elif p.exists():
            try:
                p.unlink()
            except OSError:
                pass


def scan_ftp_library(
    cfg: FTPConfig,
    cache_dir: Path,
    progress: Optional[Callable[[dict], None]] = None,
    cancel: Optional[threading.Event] = None,
) -> "ScanResult":
    """List remote audio files and probe each one at a time (download → probe → delete).

    Returns a normal ScanResult whose SongEntry.path is empty and SongEntry.remote_rel is set.
    Duration / rate / channels come from the brief probe download.
    """
    from .audio_processing import FFmpegError, decode_audio, probe
    from .dataset import ScanResult, SongEntry, make_song_id

    t0 = time.time()
    emit = progress or (lambda d: None)
    cancel_fn = (lambda: cancel.is_set()) if cancel is not None else None

    emit(dict(stage="listing", files=0))
    remote_files = list_audio_files(cfg, progress=lambda f, m: emit(dict(stage="listing", files=0, message=m)),
                                    cancel=cancel_fn)
    if cfg.max_files and len(remote_files) > cfg.max_files:
        remote_files = remote_files[: cfg.max_files]

    res = ScanResult(root=f"ftp://{cfg.host}:{cfg.port}{cfg.remote_path}")
    res.total_files = len(remote_files)
    session = FTPSession(cfg, Path(cache_dir) / "ftp_tmp")
    done = 0

    for rf in remote_files:
        if cancel is not None and cancel.is_set():
            res.cancelled = True
            break
        local = None
        try:
            local = session.download(rf.rel)
            info = probe(local, timeout=40)
            if not info.has_audio or not info.duration or info.duration < 2.0:
                res.unreadable.append((rf.rel, "no usable audio stream or too short"))
                continue
            # light decode check
            try:
                probe_dur = min(1.0, info.duration / 2)
                a = decode_audio(local, 8000, 1, start=min(info.duration / 2, 3.0),
                                 duration=probe_dur, timeout=60)
                if a.shape[1] < 0.2 * 8000:
                    res.unreadable.append((rf.rel, "decode produced no audio"))
                    continue
            except FFmpegError as e:
                res.unreadable.append((rf.rel, f"decode error: {str(e)[:90]}"))
                continue
            size = rf.size or local.stat().st_size
            sid = make_song_id(rf.rel, size)
            entry = SongEntry(
                id=sid, path="", rel=rf.rel, size=size, mtime_ns=0,
                duration=float(info.duration), sample_rate=info.sample_rate or 44100,
                channels=info.channels or 2, codec=info.codec or "",
            )
            entry.remote_rel = rf.rel  # type: ignore[attr-defined]
            res.songs.append(entry)
            res.audio_bytes += size
            res.audio_seconds += float(info.duration)
        except Exception as e:
            res.unreadable.append((rf.rel, str(e)[:120]))
        finally:
            if local is not None:
                session.release(local)
            done += 1
            if done % 2 == 0 or done == len(remote_files):
                emit(dict(stage="probing", done=done, total=len(remote_files), path=rf.rel))

    res.songs.sort(key=lambda s: s.rel.lower())
    res.elapsed = time.time() - t0
    emit(dict(stage="done", result=res))
    return res

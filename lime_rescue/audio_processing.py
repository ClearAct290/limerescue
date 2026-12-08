# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""FFmpeg-backed audio I/O plus the DSP helpers used for alignment and level handling.

All audio inside LimeRescue is float32, shaped ``[channels, samples]``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import SAMPLE_RATE, app_dir
from .logging_config import get_logger

log = get_logger("audio")
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


class FFmpegError(RuntimeError):
    pass


# Demuxers accepted for *untrusted* uploads.  Playlist/script style demuxers (concat, hls, sdp, ...)
# are deliberately absent so an upload can never make FFmpeg open other local files or URLs.
SAFE_DEMUXERS = ("wav,w64,flac,mp3,ogg,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,asf,aac,ac3,eac3,dts,dtshd,truehd,mlp,"
                 "aiff,ape,caf,wv,tta,tak,rm,amr,amrnb,amrwb,au,voc,mpc,mpc8,mpeg,mpegts,avi,flv,dsf,xwma,oma,"
                 "ircam,sox,wsd,nut,gsm,aa,aax,ac4,iff,nistsphere,paf,pvf,sds,svx,smjpeg,mmf,s337m,tta,wtv,loas,"
                 "adx,aea,afc,ast,brstm,bfstm,genh,hca,kvag,msf,musx,rka,rsd,sbc,sln,thp,vag,xa,xvag,g722,g723_1,"
                 "g729,ilbc,qcp,dfpwm,laf,mca,osq,apac,wavarc,ea,dss,dts")


def _safe_input_args(safe: bool) -> List[str]:
    a = ["-protocol_whitelist", "file"]
    if safe: a += ["-format_whitelist", SAFE_DEMUXERS]
    return a


# --------------------------------------------------------------------------- binaries
_bin_cache: Dict[str, str] = {}


def find_binary(name: str) -> str:
    """Locate ffmpeg/ffprobe: $LIMERESCUE_FFMPEG_DIR, <app>/ffmpeg/bin, then PATH."""
    if name in _bin_cache:
        return _bin_cache[name]
    exe = name + (".exe" if sys.platform == "win32" else "")
    candidates: List[Path] = []
    if os.environ.get("LIMERESCUE_FFMPEG_DIR"):
        candidates.append(Path(os.environ["LIMERESCUE_FFMPEG_DIR"]) / exe)
    candidates += [app_dir() / "ffmpeg" / "bin" / exe, app_dir() / "ffmpeg" / exe]
    for c in candidates:
        if c.is_file():
            _bin_cache[name] = str(c); return str(c)
    found = shutil.which(name)
    if not found:
        raise FFmpegError(f"'{name}' was not found. Install FFmpeg and add it to PATH "
                          f"(see README, section 'FFmpeg').")
    _bin_cache[name] = found
    return found


def ffmpeg_version() -> str:
    try:
        out = subprocess.run([find_binary("ffmpeg"), "-version"], capture_output=True, timeout=20,
                             creationflags=_NOWIN).stdout.decode(errors="replace")
        return out.splitlines()[0] if out else "unknown"
    except Exception:
        return "unavailable"


def run_ffmpeg(args: Sequence[str], input_data: Optional[bytes] = None, timeout: float = 300,
               binary: str = "ffmpeg") -> bytes:
    """Run ffmpeg quietly; return stdout bytes. Raises FFmpegError (with stderr tail) on failure."""
    cmd = [find_binary(binary), "-hide_banner", "-loglevel", "error", "-nostdin", *map(str, args)]
    try:
        p = subprocess.run(cmd, input=input_data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout, creationflags=_NOWIN)
    except subprocess.TimeoutExpired:
        raise FFmpegError(f"ffmpeg timed out after {timeout:.0f}s")
    if p.returncode != 0:
        raise FFmpegError(p.stderr.decode(errors="replace").strip()[-600:] or f"ffmpeg exited with {p.returncode}")
    return p.stdout


# --------------------------------------------------------------------------- probing
@dataclass
class MediaInfo:
    path: str
    format_name: str = ""
    duration: Optional[float] = None
    sample_rate: int = 0
    channels: int = 0
    channel_layout: str = ""
    codec: str = ""
    bit_rate: Optional[int] = None
    has_audio: bool = False
    has_video: bool = False
    n_streams: int = 0
    bits_per_sample: int = 0
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)


def probe(path: os.PathLike, timeout: float = 30, safe: bool = False) -> MediaInfo:
    """Inspect a media file.  ``safe=True`` restricts demuxers (use for untrusted uploads)."""
    cmd = [find_binary("ffprobe"), "-v", "error", *_safe_input_args(safe), "-print_format", "json",
           "-show_format", "-show_streams", str(path)]
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
                           creationflags=_NOWIN)
    except subprocess.TimeoutExpired:
        raise FFmpegError("ffprobe timed out")
    if p.returncode != 0:
        raise FFmpegError(p.stderr.decode(errors="replace").strip()[-300:] or "unreadable media")
    try:
        d = json.loads(p.stdout.decode("utf-8", errors="replace") or "{}")
    except ValueError:
        raise FFmpegError("ffprobe returned invalid data")
    streams = d.get("streams", []) or []
    fmt = d.get("format", {}) or {}
    info = MediaInfo(path=str(path), format_name=fmt.get("format_name", ""), n_streams=len(streams), raw=d)
    info.has_video = any(s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) == 0
                         for s in streams)
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    info.has_audio = bool(audio)
    if audio:
        s = audio[0]
        info.sample_rate = int(s.get("sample_rate") or 0)
        info.channels = int(s.get("channels") or 0)
        info.channel_layout = s.get("channel_layout") or ""
        info.codec = s.get("codec_name", "")
        info.bits_per_sample = int(s.get("bits_per_raw_sample") or s.get("bits_per_sample") or 0)

    def _f(x):
        try: return float(x)
        except (TypeError, ValueError): return None
    dur = _f(fmt.get("duration"))
    if dur is None and audio: dur = _f(audio[0].get("duration"))
    info.duration = dur
    try: info.bit_rate = int(fmt.get("bit_rate")) if fmt.get("bit_rate") else None
    except ValueError: info.bit_rate = None
    return info


# --------------------------------------------------------------------------- decode / encode
def decode_audio(path: os.PathLike, sample_rate: int = SAMPLE_RATE, channels: Optional[int] = None,
                 start: Optional[float] = None, duration: Optional[float] = None,
                 safe: bool = False, timeout: float = 600) -> np.ndarray:
    """Decode the first audio stream to float32 ``[C, T]`` at ``sample_rate``.

    If ``channels`` is None the file's own channel count (and order) is preserved.
    ``duration`` caps the decoded length (also protects against containers that misreport it).
    """
    if channels is None:
        info = probe(path, safe=safe)
        if not info.has_audio: raise FFmpegError("no audio stream")
        channels = info.channels
    args: List[str] = []
    if start: args += ["-ss", f"{start:.4f}"]
    args += [*_safe_input_args(safe), "-i", str(path), "-map", "0:a:0", "-vn", "-sn", "-dn",
             "-ar", str(sample_rate), "-ac", str(channels)]
    if duration: args += ["-t", f"{duration:.4f}"]
    args += ["-f", "f32le", "pipe:1"]
    raw = run_ffmpeg(args, timeout=timeout)
    return raw_to_array(raw, channels)


def raw_to_array(raw: bytes, channels: int) -> np.ndarray:
    n = len(raw) // (4 * channels)
    if n == 0:
        return np.zeros((channels, 0), np.float32)
    a = np.frombuffer(raw[: n * 4 * channels], dtype="<f4").reshape(n, channels)
    return np.ascontiguousarray(a.T, dtype=np.float32)


def array_to_raw(x: np.ndarray) -> bytes:
    return np.ascontiguousarray(x.T.astype("<f4", copy=False)).tobytes()


def encode_flac(path: os.PathLike, audio: np.ndarray, sample_rate: int = SAMPLE_RATE, bit_depth: int = 32,
                compression: int = 8, channel_layout: Optional[str] = None, timeout: float = 600) -> None:
    """Write ``audio`` ([C,T] float32 in [-1, 1]) as FLAC (default 32-bit, compression level 8)."""
    if bit_depth not in (16, 24, 32): raise ValueError("bit_depth must be 16, 24 or 32")
    c = audio.shape[0]
    audio = np.clip(audio, -1.0, 1.0)
    fmt_args = {16: ["-sample_fmt", "s16"], 24: ["-sample_fmt", "s32", "-bits_per_raw_sample", "24"],
                32: ["-sample_fmt", "s32"]}[bit_depth]
    base_in = ["-f", "f32le", "-ar", str(sample_rate)]
    out = ["-c:a", "flac", *fmt_args, "-compression_level", str(compression), "-strict", "experimental",
           "-f", "flac", "-y", str(path)]
    data = array_to_raw(audio)
    tries: List[List[str]] = []
    if channel_layout: tries.append(base_in + ["-ch_layout", channel_layout])
    tries.append(base_in + ["-ac", str(c)])
    last: Optional[Exception] = None
    for pre in tries:
        try:
            run_ffmpeg([*pre, "-i", "pipe:0", *out], input_data=data, timeout=timeout); return
        except FFmpegError as e:
            last = e
    raise FFmpegError(f"FLAC encoding failed: {last}")


def write_audio(path: os.PathLike, audio: np.ndarray, sample_rate: int = SAMPLE_RATE,
                codec_args: Optional[Sequence[str]] = None) -> None:
    """Write audio to any container FFmpeg can mux (type picked from the extension)."""
    ext = Path(path).suffix.lower()
    args = ["-f", "f32le", "-ar", str(sample_rate), "-ac", str(audio.shape[0]), "-i", "pipe:0"]
    if codec_args: args += list(codec_args)
    elif ext == ".wav": args += ["-c:a", "pcm_s16le"]
    elif ext == ".flac": args += ["-c:a", "flac"]
    run_ffmpeg(args + ["-y", str(path)], input_data=array_to_raw(audio))


def resample_array(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """High-quality resampling of ``[C,T]`` audio using FFmpeg's swresample."""
    if sr_in == sr_out: return x.copy()
    raw = run_ffmpeg(["-f", "f32le", "-ar", str(sr_in), "-ac", str(x.shape[0]), "-i", "pipe:0",
                      "-ar", str(sr_out), "-f", "f32le", "pipe:1"], input_data=array_to_raw(x))
    return raw_to_array(raw, x.shape[0])


# --------------------------------------------------------------------------- channel layouts
def lfe_index(channel_layout: str, channels: int) -> Optional[int]:
    """Index of the LFE channel for common surround layouts (FFmpeg channel order), else None."""
    name = (channel_layout or "").lower()
    if channels >= 4 and name[:3] in ("3.1", "4.1", "5.1", "6.1", "7.1"):
        return 3
    if channels == 3 and name.startswith("2.1"):
        return 2
    return None


# --------------------------------------------------------------------------- level helpers
def rms_db(x: np.ndarray, floor: float = -120.0) -> float:
    if x.size == 0: return floor
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return max(floor, 20.0 * np.log10(r + 1e-12))


def gated_rms_db(x: np.ndarray, sr: int = SAMPLE_RATE, gate_db: float = -55.0, win_s: float = 0.4) -> float:
    """RMS (dB) over non-silent 0.4 s windows, so long silences don't inflate the gain."""
    m = x.mean(axis=0) if x.ndim == 2 else x
    w = max(1, int(win_s * sr)); n = len(m) // w
    if n == 0: return rms_db(m)
    blocks = m[: n * w].reshape(n, w).astype(np.float64)
    p = np.mean(blocks ** 2, axis=1)
    keep = p > 10 ** (gate_db / 10)
    if not keep.any(): return rms_db(m)
    return float(10 * np.log10(p[keep].mean() + 1e-12))


# --------------------------------------------------------------------------- alignment
def _next_pow2(n: int) -> int:
    return 1 << (max(1, n - 1)).bit_length()


def estimate_delay(ref: np.ndarray, deg: np.ndarray, sr: int, max_lag: int,
                   band: Tuple[float, float] = (200.0, 3000.0)) -> Tuple[float, float]:
    """GCC-PHAT delay estimate. Returns (delay_samples, confidence).

    Positive delay k means ``deg[t + k] ≈ ref[t]`` (the degraded signal lags the reference).
    The band is restricted to frequencies every codec/low-rate profile preserves.
    """
    a = ref.mean(axis=0) if ref.ndim == 2 else ref
    b = deg.mean(axis=0) if deg.ndim == 2 else deg
    n = _next_pow2(len(a) + len(b))
    A = np.fft.rfft(a.astype(np.float64), n); B = np.fft.rfft(b.astype(np.float64), n)
    G = B * np.conj(A)
    mag = np.abs(G)
    G = G / (mag + 0.01 * (mag.max() + 1e-20))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    G[(f < band[0]) | (f > band[1])] = 0
    r = np.fft.irfft(G, n)
    win = np.concatenate([r[n - max_lag:], r[: max_lag + 1]])
    k = int(np.argmax(win))
    delay = float(k - max_lag)
    if 0 < k < len(win) - 1:                         # parabolic sub-sample refinement
        y0, y1, y2 = win[k - 1], win[k], win[k + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12: delay += 0.5 * (y0 - y2) / den
    conf = float(win[k] / (np.sqrt(np.mean(win ** 2)) + 1e-12))
    return delay, conf


def shift_signal(x: np.ndarray, k: int, length: Optional[int] = None) -> np.ndarray:
    """Return y with ``y[:, t] = x[:, t + k]`` (zero padded), optionally cropped/padded to `length`."""
    t = x.shape[1]; length = t if length is None else length
    y = np.zeros((x.shape[0], length), x.dtype)
    src0, dst0 = max(k, 0), max(-k, 0)
    n = max(0, min(t - src0, length - dst0))
    if n: y[:, dst0:dst0 + n] = x[:, src0:src0 + n]
    return y


def band_correlation(a: np.ndarray, b: np.ndarray, sr: int, band: Tuple[float, float] = (200.0, 3000.0)) -> float:
    """Pearson correlation of the two signals after band-limiting (alignment quality check)."""
    a = a.mean(axis=0) if a.ndim == 2 else a
    b = b.mean(axis=0) if b.ndim == 2 else b
    n = min(len(a), len(b))
    if n < 64: return 0.0
    f = np.fft.rfftfreq(n, 1.0 / sr)
    m = (f >= band[0]) & (f <= band[1])
    A = np.fft.rfft(a[:n].astype(np.float64)) * m; B = np.fft.rfft(b[:n].astype(np.float64)) * m
    x, y = np.fft.irfft(A, n), np.fft.irfft(B, n)
    den = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.sum(x * y) / den) if den > 1e-12 else 0.0

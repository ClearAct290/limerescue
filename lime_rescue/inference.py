# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Inference: run a trained model over arbitrary audio and write 48 kHz / 32-bit FLAC.

* Input is decoded by FFmpeg to 48 kHz keeping the original channel count and order.
* The network is stereo.  Stereo is processed jointly; mono and every further channel of a multichannel
  file are processed as dual-mono, except an LFE channel which is passed through untouched.
* The level is normalised with the same gated-RMS rule used for training data and restored afterwards.
* Long audio is processed in overlapping chunks (overlap > the network's receptive field) so memory stays
  small on both a 6 GB GPU and a CPU, and the result equals a single pass.
* CUDA out-of-memory falls back to the CPU automatically.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .audio_processing import FFmpegError, decode_audio, encode_flac, gated_rms_db, lfe_index, probe
from .config import SAMPLE_RATE
from .logging_config import get_logger
from .model_architecture import receptive_field_seconds
from .model_manager import load_model

log = get_logger("inference")
SR = SAMPLE_RATE
MIN_SAMPLES = 4096
ProgressFn = Callable[[float, str], None]


def pick_device(pref: str = "auto") -> str:
    if pref in ("cuda", "gpu") or (pref == "auto"):
        if torch.cuda.is_available(): return "cuda"
        if pref in ("cuda", "gpu"): log.warning("CUDA requested but not available; using the CPU")
    return "cpu"


class Restorer:
    def __init__(self, model_dir: Path, device: str = "auto"):
        self.model_dir = Path(model_dir)
        self.model, self.meta = load_model(self.model_dir, "cpu")
        self.audio_cfg = self.model.audio
        self.device = pick_device(device)
        self.model.to(self.device).eval()
        self.overlap_s = max(0.75, 2.0 * receptive_field_seconds(self.model.cfg, self.audio_cfg))
        self.chunk_s = 20.0 if self.device == "cuda" else 8.0
        self._lock = threading.Lock()
        log.info("model %s loaded on %s", self.model_id, self.device)

    @property
    def model_id(self) -> str: return str(self.meta.get("model_id", self.model_dir.name))

    def info(self) -> Dict[str, Any]:
        t = self.meta.get("training", {}) or {}
        return dict(model_id=self.model_id, version=self.meta.get("model_version"), device=self.device,
                    steps=t.get("steps"), epochs=t.get("epochs"), created=self.meta.get("created_utc"),
                    parameters=self.meta.get("parameters"), arch=self.meta.get("arch"))

    # ------------------------------------------------------------------ low level
    def _to_cpu(self) -> None:
        log.warning("GPU out of memory during inference - continuing on the CPU")
        self.device = "cpu"; self.chunk_s = 8.0
        self.model.to("cpu")
        try: torch.cuda.empty_cache()
        except Exception: pass

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        if n < MIN_SAMPLES: x = F.pad(x, (0, MIN_SAMPLES - n))
        for _ in range(2):
            try:
                with torch.inference_mode(), torch.autocast(device_type=self.device, dtype=torch.float16,
                                                            enabled=self.device == "cuda"):
                    y = self.model(x.to(self.device))
                return y[..., :n].float().cpu()
            except RuntimeError as e:
                if self.device == "cuda" and "out of memory" in str(e).lower():
                    self._to_cpu(); continue
                raise
        raise RuntimeError("inference failed")

    def _run_pair(self, pair: np.ndarray, report: Callable[[int], None]) -> np.ndarray:
        """[2, T] normalised float32 -> [2, T], chunked with context on both sides."""
        t = pair.shape[1]
        out = np.zeros_like(pair)
        ov = int(self.overlap_s * SR)
        pos = 0
        while pos < t:
            ln = int(self.chunk_s * SR)
            end = min(t, pos + ln)
            if t - end < int(0.5 * SR): end = t              # avoid a tiny trailing chunk
            lo, hi = max(0, pos - ov), min(t, end + ov)
            y = self._forward(torch.from_numpy(np.ascontiguousarray(pair[:, lo:hi])).unsqueeze(0))
            out[:, pos:end] = y[0, :, pos - lo: pos - lo + (end - pos)].numpy()
            report(end - pos)
            pos = end
        return out

    # ------------------------------------------------------------------ public
    def restore(self, audio: np.ndarray, channel_layout: str = "", progress: Optional[ProgressFn] = None) -> np.ndarray:
        """Restore ``audio`` ([C, T] float32 at 48 kHz).  Returns the same shape."""
        if audio.ndim != 2 or audio.shape[1] == 0:
            raise ValueError("empty audio")
        if not np.isfinite(audio).all():
            audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
        c, t = audio.shape
        lfe = lfe_index(channel_layout, c)
        gain_db = float(np.clip(self.audio_cfg.target_rms_db - gated_rms_db(audio, SR), -24.0, 24.0))
        g = 10.0 ** (gain_db / 20.0)
        x = (audio * g).astype(np.float32)
        out = np.zeros_like(x)
        if lfe is not None: out[lfe] = x[lfe]
        groups = []
        if c >= 2 and lfe != 0 and lfe != 1: groups.append((0, 1))
        done_ch = {0, 1} if groups else set()
        for ch in range(c):
            if ch == lfe or ch in done_ch: continue
            groups.append((ch,))
        total = float(sum(t for _ in groups)) or 1.0
        state = {"done": 0.0}

        def report(n: int) -> None:
            state["done"] += n
            if progress: progress(min(1.0, state["done"] / total), "Running AI restoration")

        for grp in groups:
            if len(grp) == 2:
                out[list(grp)] = self._run_pair(x[list(grp)], report)
            else:
                ch = grp[0]
                y = self._run_pair(np.stack([x[ch], x[ch]]), report)
                out[ch] = 0.5 * (y[0] + y[1])
        res = out / g
        res = np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=-1.0)
        peak = float(np.abs(res).max())
        if peak > 0.999:
            res *= 0.999 / peak                              # keep the whole file's balance, avoid hard clipping
            log.info("output peak %.2f scaled to avoid clipping", peak)
        return res.astype(np.float32)

    def restore_file(self, src: Path, dst: Path, max_seconds: Optional[float] = None, safe: bool = True,
                     progress: Optional[ProgressFn] = None, max_channels: int = 8) -> Dict[str, Any]:
        """Decode ``src`` (any FFmpeg-readable media), restore it and write ``dst`` as 48 kHz 32-bit FLAC."""
        t0 = time.time()
        if progress: progress(0.0, "Preparing audio")
        info = probe(src, safe=safe)
        if not info.has_audio: raise FFmpegError("no audio stream")
        if not 1 <= info.channels <= max_channels: raise FFmpegError(f"unsupported channel count ({info.channels})")
        cap = (max_seconds + 1.0) if max_seconds else None
        audio = decode_audio(src, SR, info.channels, duration=cap, safe=safe)
        if audio.shape[1] < int(0.05 * SR): raise FFmpegError("the audio is too short")
        if max_seconds and audio.shape[1] / SR > max_seconds + 0.5: raise FFmpegError("the audio is too long")
        dur = audio.shape[1] / SR
        restored = self.restore(audio, info.channel_layout, progress)
        if progress: progress(1.0, "Encoding FLAC")
        encode_flac(dst, restored, SR, 32, 8, channel_layout=info.channel_layout or None)
        check = verify_flac(dst, info.channels)
        return dict(duration=round(dur, 2), channels=info.channels, channel_layout=info.channel_layout,
                    input_rate=info.sample_rate, input_codec=info.codec, device=self.device,
                    seconds=round(time.time() - t0, 1), output=check)


def verify_flac(path: Path, channels: int) -> Dict[str, Any]:
    """Confirm the written file really is 48 kHz, 32-bit FLAC with the expected channel count."""
    i = probe(path)
    s = (i.raw.get("streams") or [{}])[0]
    out = dict(codec=s.get("codec_name"), sample_rate=int(s.get("sample_rate") or 0), channels=int(s.get("channels") or 0),
               bits=int(s.get("bits_per_raw_sample") or 0), sample_fmt=s.get("sample_fmt"))
    if out["codec"] != "flac" or out["sample_rate"] != SR or out["channels"] != channels or out["bits"] != 32:
        raise FFmpegError(f"output verification failed: {out}")
    return out

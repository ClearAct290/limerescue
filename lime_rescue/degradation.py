# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Codec / resampling degradation: turns clean audio into aligned (clean, degraded) training pairs.

Degraded audio is produced by genuinely encoding with FFmpeg and decoding the result (never by
EQ tricks).  The decoded signal is then sample-aligned to the clean reference with GCC-PHAT, because
every codec adds its own delay/padding.
"""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .audio_processing import (FFmpegError, array_to_raw, band_correlation, estimate_delay, raw_to_array,
                               run_ffmpeg, shift_signal)
from .codec_detection import CATALOG, CATALOG_BY_ID, FAMILY_WEIGHTS, CodecProfile
from .config import SAMPLE_RATE, TrainConfig
from .logging_config import get_logger

log = get_logger("degrade")
SR = SAMPLE_RATE
MAX_LAG = int(0.25 * SR)
ALIGN_WINDOW = 12 * SR          # delay is constant for a stream: estimate it on the first 12 s only


@dataclass
class VariantSpec:
    kind: str                       # clean | resample | codec
    profile_id: Optional[str] = None
    setting: float = 0.0
    nominal_kbps: float = 0.0
    target_rate: int = 0            # 0 = native
    out_of_range: bool = False

    def key(self) -> Tuple:
        return (self.kind, self.profile_id, self.setting, self.target_rate)

    def label(self) -> str:
        if self.kind == "clean": return "clean (no degradation)"
        rate = f"{self.target_rate} Hz" if self.target_rate else "native rate"
        if self.kind == "resample": return f"resample-only @ {rate}"
        return f"{self.profile_id} ~{self.nominal_kbps:g} kbps @ {rate}"


# --------------------------------------------------------------------------- low-level encode/decode
def _encode_args(p: CodecProfile, setting: float, target_rate: int, codec_rate: int) -> List[str]:
    filters: List[str] = []
    if p.channels == 1:
        filters.append("pan=mono|c0=0.5*c0+0.5*c1")
    if target_rate and target_rate < SR:
        filters.append(f"aresample={target_rate}")
    args = ["-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0"]
    if filters: args += ["-af", ",".join(filters)]
    args += ["-ar", str(codec_rate)] + p.encoder_args(setting)
    return args


def encode_decode_buffer(p: CodecProfile, buf: np.ndarray, setting: float, target_rate: int, native_rate: int,
                         workdir: Optional[Path] = None, timeout: float = 180) -> Tuple[np.ndarray, Dict]:
    """Encode ``buf`` ([2,T] @48 kHz) with profile ``p`` and decode it back to 48 kHz.

    Returns (decoded [C,T'] with C = 1 for mono codecs, info).  Tries an in-memory pipe first and
    falls back to a temporary file for muxers that need seekable output.
    """
    degrade_rate, codec_rate = p.rate_plan(target_rate, native_rate)
    enc = _encode_args(p, setting, target_rate if not p.fixed_rate else 0, codec_rate)
    data = array_to_raw(buf)
    transport = "pipe"
    try:
        stream = run_ffmpeg(enc + ["-f", p.container, "pipe:1"], input_data=data, timeout=timeout)
        if not stream: raise FFmpegError("encoder produced no output")
        decoded = run_ffmpeg(["-i", "pipe:0", "-ar", str(SR), "-ac", str(p.channels), "-f", "f32le", "pipe:1"],
                             input_data=stream, timeout=timeout)
    except FFmpegError as e_pipe:
        if workdir is None: raise
        transport = "file"
        f = Path(workdir) / f"enc_{time.time_ns()}.bin"
        try:
            try:
                run_ffmpeg(enc + ["-f", p.container, "-y", str(f)], input_data=data, timeout=timeout)
                decoded = run_ffmpeg(["-i", str(f), "-ar", str(SR), "-ac", str(p.channels), "-f", "f32le", "pipe:1"],
                                     timeout=timeout)
                stream = f.read_bytes()
            except FFmpegError:
                raise FFmpegError(str(e_pipe))
        finally:
            try: f.unlink()
            except OSError: pass
    dec = raw_to_array(decoded, p.channels)
    dur = buf.shape[1] / SR
    info = dict(kbps_actual=round(len(stream) * 8 / dur / 1000.0, 2), codec_rate=codec_rate,
                degrade_rate=degrade_rate, transport=transport, encoder_args=" ".join(p.encoder_args(setting)))
    return dec, info


def probe_profile(p: CodecProfile) -> Tuple[bool, str, float]:
    """Real encode/decode round trip on a 1 s test signal -> (ok, reason, measured kbps)."""
    t = np.arange(SR) / SR
    rng = np.random.default_rng(0)
    sig = 0.25 * np.sin(2 * np.pi * 440 * t) + 0.15 * np.sin(2 * np.pi * 2500 * t) + 0.03 * rng.standard_normal(SR)
    buf = np.stack([sig, 0.8 * sig]).astype(np.float32)
    _, codec_rate = p.rate_plan(0, 44100)
    opts = p.bitrate_options(codec_rate, 0.0, 1e9)
    if not opts: return False, "no valid bitrate for this profile", 0.0
    setting, _, _ = opts[len(opts) // 2]
    try:
        with tempfile.TemporaryDirectory(prefix="lr_probe_") as td:
            dec, info = encode_decode_buffer(p, buf, setting, 0, 44100, workdir=Path(td), timeout=60)
    except FFmpegError as e:
        return False, f"encode/decode failed: {str(e)[:160]}", 0.0
    if dec.shape[1] < SR * 0.5 or not np.isfinite(dec).all() or float(np.abs(dec).max()) < 1e-3:
        return False, "round trip produced empty or invalid audio", 0.0
    return True, "", float(info["kbps_actual"])


# --------------------------------------------------------------------------- planning
class VariantPlanner:
    """Draws degradation variants: weighted family choice, bitrate ladder, sample-rate mix."""

    def __init__(self, cfg: TrainConfig, profiles: Sequence[CodecProfile], rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.profiles = list(profiles)
        self.by_family: Dict[str, List[CodecProfile]] = {}
        for p in self.profiles: self.by_family.setdefault(p.family, []).append(p)
        self.families = sorted(self.by_family)
        w = np.array([FAMILY_WEIGHTS.get(f, 1.0) for f in self.families], float)
        self.family_p = w / w.sum() if len(w) else w
        rates = list(cfg.sample_rates) or [0]
        sw = np.array(cfg.sample_rate_weights if len(cfg.sample_rate_weights) == len(rates) else [1.0] * len(rates), float)
        self.rates, self.rate_p = rates, sw / sw.sum()
        self.rs_rates = sorted({r for r in rates if r} | {11025, 16000})
        self.failures: Dict[Tuple, int] = {}

    def report_failure(self, spec: VariantSpec) -> None:
        self.failures[spec.key()] = self.failures.get(spec.key(), 0) + 1

    def _blocked(self, spec: VariantSpec) -> bool:
        return self.failures.get(spec.key(), 0) >= 3

    def pick(self, native_rate: int) -> VariantSpec:
        r = self.rng.random()
        if r < self.cfg.p_clean:
            return VariantSpec("clean")
        if r < self.cfg.p_clean + self.cfg.p_resample_only or not self.profiles:
            return VariantSpec("resample", target_rate=int(self.rng.choice(self.rs_rates)))
        for _ in range(16):
            fam = self.families[int(self.rng.choice(len(self.families), p=self.family_p))]
            grp = self.by_family[fam]
            p = grp[int(self.rng.integers(len(grp)))]
            tr = 0 if p.fixed_rate else int(self.rng.choice(self.rates, p=self.rate_p))
            if tr and native_rate and tr >= native_rate: tr = 0
            _, codec_rate = p.rate_plan(tr, native_rate or 44100)
            opts = p.bitrate_options(codec_rate, self.cfg.bitrate_min, self.cfg.bitrate_max)
            if not opts: continue
            s, nominal, oor = opts[int(self.rng.integers(len(opts)))]
            if oor and self.rng.random() < 0.5: continue       # out-of-range-only codecs (DTS, RA 14.4) are rarer
            spec = VariantSpec("codec", p.id, s, nominal, tr, oor)
            if not self._blocked(spec): return spec
        return VariantSpec("resample", target_rate=int(self.rng.choice(self.rs_rates)))


# --------------------------------------------------------------------------- rendering
@dataclass
class RenderResult:
    pairs: List[Optional[Tuple[np.ndarray, np.ndarray]]]     # (clean, degraded) [2, L] each, or None if rejected
    meta: Dict = field(default_factory=dict)
    status: str = "ok"
    pair_status: List[str] = field(default_factory=list)


def render_variant(pieces: Sequence[np.ndarray], margin: int, spec: VariantSpec, native_rate: int,
                   workdir: Optional[Path] = None) -> RenderResult:
    """Degrade several clean pieces ([2,Lp] each, ``margin`` samples of context on both ends) with one variant.

    The pieces are encoded together as one stream (fewer FFmpeg launches, realistic codec state) and
    split afterwards.  Returns aligned core segments with the margins removed.
    """
    n = len(pieces)
    cores = [p[:, margin:p.shape[1] - margin] for p in pieces]
    meta = dict(kind=spec.kind, profile=spec.profile_id, setting=spec.setting, bitrate_nominal=spec.nominal_kbps,
                target_rate=spec.target_rate, native_rate=native_rate, out_of_range=spec.out_of_range,
                label=spec.label())
    if spec.kind == "clean":
        meta.update(channels=2, codec="none", family="none")
        return RenderResult([(c, c.copy()) for c in cores], meta, "identity", ["identity"] * n)

    lead, gap = int(0.1 * SR), int(0.3 * SR)
    offs, pos, parts = [], lead, [np.zeros((2, lead), np.float32)]
    for p in pieces:
        offs.append(pos); parts.append(p); parts.append(np.zeros((2, gap), np.float32)); pos += p.shape[1] + gap
    buf = np.concatenate(parts, axis=1).astype(np.float32)

    prof = CATALOG_BY_ID.get(spec.profile_id) if spec.kind == "codec" else None
    mono = bool(prof and prof.channels == 1)
    try:
        if spec.kind == "resample":
            r = spec.target_rate
            raw = run_ffmpeg(["-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0", "-af",
                              f"aresample={r},aresample={SR}", "-ar", str(SR), "-ac", "2", "-f", "f32le", "pipe:1"],
                             input_data=array_to_raw(buf), timeout=120)
            dec, info = raw_to_array(raw, 2), dict(kbps_actual=0.0, codec_rate=r, degrade_rate=r, transport="pipe")
            meta.update(channels=2, codec="none", family="resample")
        else:
            if prof is None: raise FFmpegError(f"unknown profile {spec.profile_id}")
            dec, info = encode_decode_buffer(prof, buf, spec.setting, spec.target_rate, native_rate, workdir)
            meta.update(channels=prof.channels, codec=prof.encoder, family=prof.family, container=prof.container,
                        approximate=prof.approximate)
        meta.update(bitrate_actual=info["kbps_actual"], codec_rate=info["codec_rate"], transport=info["transport"],
                    encoder_args=info.get("encoder_args", ""))
    except FFmpegError as e:
        return RenderResult([None] * n, meta, f"failed: {str(e)[:200]}", ["failed"] * n)

    if dec.shape[0] == 1: dec = np.repeat(dec, 2, axis=0)
    ref = buf if not mono else np.repeat(0.5 * (buf[:1] + buf[1:2]), 2, axis=0)
    w = min(buf.shape[1], dec.shape[1], ALIGN_WINDOW)
    delay, conf = estimate_delay(ref[:, :w], dec[:, :w + MAX_LAG] if dec.shape[1] >= w + MAX_LAG else dec, SR, MAX_LAG)
    meta.update(delay_samples=round(delay, 2), align_confidence=round(conf, 1))
    if conf < 6.0:
        return RenderResult([None] * n, meta, "failed: could not align degraded audio", ["align_failed"] * n)
    aligned = shift_signal(dec, int(round(delay)), buf.shape[1])

    pairs: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []; pstat: List[str] = []
    for o, p in zip(offs, pieces):
        lo, hi = o + margin, o + p.shape[1] - margin
        c, d = ref[:, lo:hi], aligned[:, lo:hi]
        corr = band_correlation(c, d, SR)
        if not np.isfinite(d).all() or corr < 0.15:
            pairs.append(None); pstat.append(f"rejected(corr={corr:.2f})")
        else:
            pairs.append((c.copy(), d.copy())); pstat.append("ok")
    meta["status_detail"] = pstat
    return RenderResult(pairs, meta, "ok", pstat)

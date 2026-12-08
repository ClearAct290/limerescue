# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Deterministic synthetic 'music' generator.

Used for the automated tests, for the importer's like-for-like model benchmark and by
``scripts/make_synthetic_library.py``.  It produces bass, chords, a vibrato lead with formant-like
shaping, kick/snare/hi-hat percussion and stereo placement, so codec artefacts and bandwidth loss are
clearly measurable.  It is *not* intended as training material for real-world quality.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .audio_processing import write_audio

SR = 48000


def _adsr(n: int, a: float, d: float, s: float, r: float, sr: int = SR) -> np.ndarray:
    na, nd, nr = int(a * sr), int(d * sr), int(r * sr)
    ns = max(0, n - na - nd - nr)
    env = np.concatenate([np.linspace(0, 1, max(na, 1), endpoint=False), np.linspace(1, s, max(nd, 1), endpoint=False),
                          np.full(ns, s), np.linspace(s, 0, max(nr, 1))])
    return env[:n] if len(env) >= n else np.pad(env, (0, n - len(env)))


def _harm(f0: float, n: int, k_max: int, rolloff: float, sr: int = SR, vib: float = 0.0, formants=None) -> np.ndarray:
    t = np.arange(n) / sr
    ph = 2 * np.pi * f0 * (t + (vib * 0.004 / (2 * np.pi * 5.5)) * np.sin(2 * np.pi * 5.5 * t))
    out = np.zeros(n)
    for k in range(1, k_max + 1):
        if k * f0 >= sr / 2 * 0.95: break
        amp = 1.0 / (k ** rolloff)
        if formants:
            amp *= sum(np.exp(-((k * f0 - fc) / bw) ** 2) for fc, bw in formants) + 0.05
        out += amp * np.sin(k * ph)
    return out


def synth_music(seconds: float = 20.0, seed: int = 0, sr: int = SR) -> np.ndarray:
    """Return a stereo float32 array [2, T] in roughly [-0.85, 0.85]."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    mix = np.zeros((2, n))
    bpm = float(rng.integers(88, 142)); beat = 60.0 / bpm
    root = 55.0 * 2 ** (rng.integers(0, 12) / 12)
    scale = np.array([0, 2, 3, 5, 7, 8, 10])

    def place(sig, t0, pan):
        i = int(t0 * sr); m = min(len(sig), n - i)
        if m <= 0: return
        mix[0, i:i + m] += sig[:m] * (1 - pan) ** 0.5
        mix[1, i:i + m] += sig[:m] * pan ** 0.5

    for b in range(int(seconds / beat) + 1):
        t0 = b * beat
        deg = scale[rng.integers(0, 7)]
        if b % 2 == 0:                                                 # bass
            f = root * 2 ** (deg / 12); ln = int(beat * 1.9 * sr)
            place(0.5 * _harm(f, ln, 6, 1.5) * _adsr(ln, 0.01, 0.1, 0.6, 0.2), t0, 0.5)
        if b % 4 == 0:                                                 # chord pad
            ln = int(beat * 3.8 * sr)
            for j in (0, 2, 4):
                f = root * 4 * 2 ** (scale[(rng.integers(0, 7) + j) % 7] / 12)
                place(0.12 * _harm(f, ln, 14, 1.0) * _adsr(ln, 0.05, 0.2, 0.7, 0.4), t0, rng.uniform(0.2, 0.8))
        if rng.random() < 0.8:                                         # vibrato lead with formants
            f = root * 8 * 2 ** (scale[rng.integers(0, 7)] / 12); ln = int(beat * rng.choice([0.5, 1.0, 1.5]) * sr)
            place(0.18 * _harm(f, ln, 24, 0.8, vib=1.0, formants=[(700, 300), (1800, 500), (3200, 700)]) *
                  _adsr(ln, 0.03, 0.1, 0.8, 0.1), t0, rng.uniform(0.35, 0.65))
        if b % 2 == 0:                                                 # kick: 150 Hz -> 50 Hz sweep
            ln = int(0.25 * sr); t = np.arange(ln) / sr
            place(0.7 * np.sin(2 * np.pi * (50 * t + (100 / 30) * (1 - np.exp(-30 * t)))) * np.exp(-t * 18), t0, 0.5)
        if b % 4 == 2:                                                 # snare
            ln = int(0.2 * sr); t = np.arange(ln) / sr
            place(0.35 * rng.standard_normal(ln) * np.exp(-t * 22) + 0.2 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30),
                  t0, 0.5)
        for h in range(2):                                             # hi-hat (broadband HF)
            ln = int(0.05 * sr); t = np.arange(ln) / sr
            hh = np.diff(rng.standard_normal(ln + 1)) * np.exp(-t * 90)
            place(0.12 * hh, t0 + h * beat / 2, rng.uniform(0.3, 0.7))
    mix[1] = np.concatenate([np.zeros(24), mix[1][:-24]]) * 0.98 + 0.02 * mix[0]     # tiny Haas offset
    mix += 0.002 * rng.standard_normal(mix.shape)
    mix *= 0.85 / max(1e-6, np.abs(mix).max())
    return mix.astype(np.float32)


def make_library(root: Path, n_songs: int = 6, seconds: float = 20.0, seed: int = 0,
                 formats: Sequence[str] = ("flac", "wav", "mp3", "ogg"), extras: bool = True) -> List[Dict]:
    """Create a nested synthetic music library (plus a few deliberately awkward files) and return a manifest."""
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    out: List[Dict] = []
    for i in range(n_songs):
        fmt = formats[i % len(formats)]
        d = root / f"Artist {i % 3 + 1}" / f"Album {i % 2 + 1}"; d.mkdir(parents=True, exist_ok=True)
        p = d / f"{i + 1:02d} - Synthetic Song {i + 1}.{fmt}"
        write_audio(p, synth_music(seconds + float(rng.uniform(-2, 2)), seed=seed * 1000 + i), SR,
                    codec_args=["-b:a", "192k"] if fmt in ("mp3", "ogg") else None)
        out.append(dict(path=str(p), kind="audio", fmt=fmt))
    if extras:
        (root / "_extras").mkdir(exist_ok=True)
        (root / "_extras" / "cover.jpg").write_bytes(b"\xff\xd8\xff\xe0" + bytes(rng.integers(0, 256, 4000, dtype=np.uint8)))
        (root / "_extras" / "notes.txt").write_text("not audio\n")
        (root / "_extras" / "broken.flac").write_bytes(b"fLaC" + bytes(rng.integers(0, 256, 5000, dtype=np.uint8)))
        tmp = root / "_extras" / "tmp_mis.wav"
        mis = root / "_extras" / "misnamed_song.dat"            # a WAV with a wrong extension
        write_audio(tmp, synth_music(8.0, seed=seed + 777), SR)
        tmp.replace(mis)
        out += [dict(path=str(root / "_extras" / "cover.jpg"), kind="unsupported"),
                dict(path=str(root / "_extras" / "notes.txt"), kind="unsupported"),
                dict(path=str(root / "_extras" / "broken.flac"), kind="unreadable"),
                dict(path=str(mis), kind="audio", fmt="wav-misnamed")]
    return out

# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Validation sets, objective metrics, the synthetic benchmark and model-vs-model comparison."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from .audio_processing import decode_audio, ffmpeg_version, gated_rms_db
from .codec_detection import CATALOG_BY_ID, CodecProfile, detect_profiles
from .config import LOSS_VERSION, SAMPLE_RATE, AudioConfig, TrainConfig
from .dataset import MARGIN, SongEntry, _slice_piece
from .degradation import VariantPlanner, VariantSpec, render_variant
from .logging_config import get_logger
from .losses import RestorationLoss
from .synthetic import synth_music

log = get_logger("validation")
SR = SAMPLE_RATE


@dataclass
class ValSet:
    x: np.ndarray                    # degraded (level-normalised)  [N, 2, L]
    y: np.ndarray                    # clean reference             [N, 2, L]
    kinds: List[str]                 # clean | resample | codec
    labels: List[str]
    sig: str = ""
    in_sample: bool = False          # True when no held-out songs were available

    def __len__(self) -> int: return int(self.x.shape[0])


def _normalise(c: np.ndarray, d: np.ndarray, audio_cfg: AudioConfig):
    g = 10 ** (float(np.clip(audio_cfg.target_rms_db - gated_rms_db(d), -24.0, 24.0)) / 20.0)
    return (d * g).astype(np.float32), (c * g).astype(np.float32)


def _save_vs(path: Path, vs: ValSet) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, x=vs.x, y=vs.y, kinds=np.array(vs.kinds), labels=np.array(vs.labels), sig=vs.sig, in_sample=vs.in_sample)
    tmp.replace(path)


def _load_vs(path: Path) -> Optional[ValSet]:
    try:
        z = np.load(path, allow_pickle=False)
        return ValSet(z["x"], z["y"], [str(k) for k in z["kinds"]], [str(k) for k in z["labels"]], str(z["sig"]),
                      bool(z["in_sample"]))
    except Exception:
        return None


def build_validation_set(val_songs: Sequence[SongEntry], cfg: TrainConfig, profiles: Sequence[CodecProfile],
                         audio_cfg: AudioConfig, cache_dir: Path, in_sample: bool = False,
                         progress: Optional[Callable[[int, int], None]] = None) -> ValSet:
    """Fixed, deterministic validation pairs (cached) built from held-out songs."""
    desc = dict(songs=[s.id for s in val_songs], nseg=cfg.val_segments_per_song, seg=cfg.val_segment_seconds,
                br=[cfg.bitrate_min, cfg.bitrate_max], sr=cfg.sample_rates, srw=cfg.sample_rate_weights,
                profiles=[p.id for p in profiles], seed=cfg.seed, ff=ffmpeg_version(), tgt=audio_cfg.target_rms_db, v=3)
    sig = hashlib.sha1(json.dumps(desc, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"valset_{sig}.npz"
    if path.exists():
        vs = _load_vs(path)
        if vs is not None:
            vs.in_sample = in_sample
            return vs
    seg_s = float(cfg.val_segment_seconds); seg_n = int(seg_s * SR)
    xs, ys, kinds, labels = [], [], [], []
    vcfg = TrainConfig.from_dict(cfg.to_dict()); vcfg.p_clean = max(cfg.p_clean, 0.12)
    total = len(val_songs) * cfg.val_segments_per_song
    ftp_session = None
    for si, song in enumerate(val_songs):
        rng = np.random.default_rng([cfg.seed, 99, si])
        planner = VariantPlanner(vcfg, profiles, rng)
        span = max(0.0, song.duration - seg_s)
        local_path = song.path
        release = None
        try:
            if getattr(song, "is_remote", False) and song.remote_rel:
                from .ftp_library import FTPConfig, FTPSession
                from .config import get_paths
                if ftp_session is None:
                    fcfg = FTPConfig(
                        host=cfg.ftp_host, port=cfg.ftp_port or 21,
                        username=cfg.ftp_user or "anonymous", password=cfg.ftp_password or "",
                        remote_path=cfg.ftp_remote_path or "/", use_tls=bool(cfg.ftp_use_tls),
                        passive=bool(cfg.ftp_passive),
                    )
                    ftp_session = FTPSession(fcfg, get_paths().cache / "ftp_tmp")
                local_path = str(ftp_session.download(song.remote_rel))
                release = ftp_session.release
            for k in range(cfg.val_segments_per_song):
                start = span * (0.15 + 0.7 * (k + 0.5) / cfg.val_segments_per_song) if span > 0 else 0.0
                try:
                    lo = max(0.0, start - MARGIN / SR)
                    a = decode_audio(local_path, SR, 2, start=lo, duration=seg_s + 2 * MARGIN / SR + 0.1)
                    piece = np.zeros((2, seg_n + 2 * MARGIN), np.float32)
                    pad = int(round((lo - (start - MARGIN / SR)) * SR))
                    m = min(a.shape[1], piece.shape[1] - pad)
                    piece[:, pad:pad + m] = a[:, :m]
                except Exception as e:
                    log.warning("validation: cannot read %s: %s", song.rel, e)
                    continue
                pr, spec = None, None
                for _ in range(4):
                    spec = planner.pick(song.sample_rate)
                    res = render_variant([piece], MARGIN, spec, song.sample_rate)
                    if res.pairs and res.pairs[0] is not None:
                        pr = res.pairs[0]
                        break
                    planner.report_failure(spec)
                if pr is None:
                    continue
                c, d = pr
                d, c = _normalise(c, d, audio_cfg)
                xs.append(d)
                ys.append(c)
                kinds.append(spec.kind)
                labels.append(f"{song.rel} | {spec.label()}")
                if progress:
                    progress(len(xs), total)
        finally:
            if release is not None and local_path:
                try:
                    release(Path(local_path))
                except Exception:
                    pass
    if not xs:
        raise RuntimeError("could not build a validation set (no readable validation audio)")
    L = min(a.shape[1] for a in xs)
    vs = ValSet(np.stack([a[:, :L] for a in xs]), np.stack([a[:, :L] for a in ys]), kinds, labels, sig, in_sample)
    try: _save_vs(path, vs)
    except OSError as e: log.warning("could not cache validation set: %s", e)
    return vs


# --------------------------------------------------------------------------- metrics
_LSD_WIN = {}


def _logmag(x: torch.Tensor, n: int = 2048, hop: int = 512) -> torch.Tensor:
    # Cache windows per (n_fft, device) so STFT never mixes CPU window + CUDA input.
    key = (n, str(x.device))
    w = _LSD_WIN.get(key)
    if w is None or w.device != x.device:
        w = torch.hann_window(n, device=x.device, dtype=x.dtype if x.is_floating_point() else torch.float32)
        _LSD_WIN[key] = w
    X = torch.stft(x.reshape(-1, x.shape[-1]), n, hop, window=w, return_complex=True)
    return 20.0 * torch.log10(torch.sqrt(X.real ** 2 + X.imag ** 2) / float(torch.sqrt((w ** 2).sum())) + 1e-5)


def lsd(pred: torch.Tensor, ref: torch.Tensor, f_lo: float = 0.0, n: int = 2048) -> float:
    """Log-spectral distance in dB (lower is better); ``f_lo`` restricts it to bins above that frequency."""
    P, R = _logmag(pred.float(), n), _logmag(ref.float(), n)
    k0 = int(f_lo / (SR / 2) * (n // 2))
    d = (P[:, k0:] - R[:, k0:]) ** 2
    return float(torch.sqrt(d.mean(dim=1)).mean())


def si_sdr(pred: torch.Tensor, ref: torch.Tensor) -> float:
    p, r = pred.float().reshape(-1, pred.shape[-1]), ref.float().reshape(-1, ref.shape[-1])
    p, r = p - p.mean(-1, keepdim=True), r - r.mean(-1, keepdim=True)
    alpha = (p * r).sum(-1, keepdim=True) / (r.pow(2).sum(-1, keepdim=True) + 1e-9)
    t = alpha * r
    return float((10 * torch.log10(t.pow(2).sum(-1) / ((p - t).pow(2).sum(-1) + 1e-9) + 1e-9)).mean())


def evaluate_model(model: Optional[torch.nn.Module], vs: ValSet, device: str = "cpu", loss_fn: Optional[RestorationLoss] = None,
                   batch: int = 2, amp: bool = False, progress: Optional[Callable[[int, int], None]] = None) -> Dict:
    """Objective metrics of ``model`` on a validation set.  ``model=None`` evaluates the unprocessed input
    (identity baseline).  ``loss`` is the training objective, so it is comparable across runs only when
    ``loss_version`` matches."""
    loss_fn = (loss_fn or RestorationLoss()).to(device)
    dev = torch.device(device)
    if model is not None: model.eval()
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    kinds = np.array(vs.kinds)

    def acc(key: str, val: float, n: int) -> None:
        sums[key] = sums.get(key, 0.0) + val * n; counts[key] = counts.get(key, 0) + n

    with torch.no_grad():
        for i in range(0, len(vs), batch):
            x = torch.from_numpy(vs.x[i:i + batch]).to(dev); y = torch.from_numpy(vs.y[i:i + batch]).to(dev)
            if model is None:
                p = x
            else:
                with torch.autocast(device_type=dev.type, enabled=bool(amp and dev.type == "cuda")):
                    p = model(x)
            for j in range(x.shape[0]):
                k = str(kinds[i + j]); pj, yj, xj = p[j:j + 1], y[j:j + 1], x[j:j + 1]
                l = float(loss_fn(pj, yj)[0])
                for grp in ("all", "clean" if k == "clean" else "degraded"):
                    acc(f"loss_{grp}", l, 1)
                if k != "clean":
                    acc("lsd", lsd(pj, yj), 1); acc("lsd_hf", lsd(pj, yj, 4000.0), 1); acc("si_sdr", si_sdr(pj, yj), 1)
                    acc("lsd_in", lsd(xj, yj), 1); acc("lsd_hf_in", lsd(xj, yj, 4000.0), 1); acc("si_sdr_in", si_sdr(xj, yj), 1)
            if progress: progress(min(i + batch, len(vs)), len(vs))
    r = {k: sums[k] / counts[k] for k in sums}
    out = dict(loss=r.get("loss_all", math.nan), loss_clean=r.get("loss_clean"), loss_degraded=r.get("loss_degraded"),
               lsd_db=r.get("lsd"), lsd_hf_db=r.get("lsd_hf"), si_sdr_db=r.get("si_sdr"),
               lsd_in_db=r.get("lsd_in"), lsd_hf_in_db=r.get("lsd_hf_in"), si_sdr_in_db=r.get("si_sdr_in"),
               n_items=len(vs), loss_version=LOSS_VERSION, in_sample=vs.in_sample)
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}


# --------------------------------------------------------------------------- synthetic benchmark
_BENCH_PLAN = [("clean",), ("resample", 8000), ("resample", 22050), ("codec", "mp3_cbr", 32.0, 0),
               ("codec", "aac_lc", 32.0, 0), ("codec", "opus_vbr", 24.0, 8000), ("codec", "wma_v2", 48.0, 22050),
               ("codec", "vorbis_abr", 48.0, 0), ("codec", "ac3", 64.0, 0)]


def build_benchmark_set(cache_dir: Optional[Path] = None, audio_cfg: Optional[AudioConfig] = None) -> ValSet:
    """Fixed synthetic-music benchmark: identical for every installation, so any two models can be compared
    like-for-like.  It checks consistency (does the model help degraded input without harming clean input);
    it is *not* a substitute for listening to real music."""
    audio_cfg = audio_cfg or AudioConfig()
    avail = {s.id for s in detect_profiles() if s.available}
    plan = [p for p in _BENCH_PLAN if p[0] != "codec" or p[1] in avail]
    sig = hashlib.sha1((json.dumps(plan) + ffmpeg_version() + "|bench2").encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"benchmark_{sig}.npz" if cache_dir else None
    if path is not None and path.exists():
        vs = _load_vs(path)
        if vs is not None: return vs
    xs, ys, kinds, labels = [], [], [], []
    seg_n = int(5.0 * SR)
    for i, item in enumerate(plan):
        clip = synth_music(5.0 + 2 * MARGIN / SR, seed=9100 + i)[:, : seg_n + 2 * MARGIN]
        if clip.shape[1] < seg_n + 2 * MARGIN:
            clip = np.pad(clip, ((0, 0), (0, seg_n + 2 * MARGIN - clip.shape[1])))
        if item[0] == "clean": spec = VariantSpec("clean")
        elif item[0] == "resample": spec = VariantSpec("resample", target_rate=item[1])
        else: spec = VariantSpec("codec", item[1], item[2], item[2], item[3])
        res = render_variant([clip], MARGIN, spec, 44100)
        if not res.pairs or res.pairs[0] is None: continue
        c0, d0 = res.pairs[0]
        d, c = _normalise(c0, d0, audio_cfg)
        xs.append(d); ys.append(c); kinds.append(spec.kind); labels.append(spec.label())
    vs = ValSet(np.stack(xs), np.stack(ys), kinds, labels, sig)
    if path is not None:
        try: _save_vs(path, vs)
        except OSError: pass
    return vs


def benchmark_model(model: torch.nn.Module, device: str = "cpu", cache_dir: Optional[Path] = None,
                    audio_cfg: Optional[AudioConfig] = None) -> Dict:
    vs = build_benchmark_set(cache_dir, audio_cfg)
    r = evaluate_model(model, vs, device)
    r["benchmark_sig"] = vs.sig
    return r


# --------------------------------------------------------------------------- comparison
def compare_metrics(a: Dict, b: Dict, name_a: str = "installed", name_b: str = "imported") -> Dict:
    """Compare two metric dicts (from ``benchmark_model``).  Lower loss/LSD is better; higher SI-SDR is better."""
    rows = []
    for key, label, lower_better in (("loss", "Objective loss (lower is better)", True),
                                     ("loss_clean", "Loss on clean audio (should stay low)", True),
                                     ("loss_degraded", "Loss on degraded audio", True),
                                     ("lsd_db", "Log-spectral distance dB", True),
                                     ("lsd_hf_db", "LSD above 4 kHz dB", True),
                                     ("si_sdr_db", "SI-SDR dB (higher is better)", False)):
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None: continue
        win = "tie" if abs(va - vb) <= 0.02 * max(abs(va), abs(vb), 1e-9) else ((name_a if (va < vb) == lower_better else name_b))
        rows.append(dict(metric=label, a=va, b=vb, better=win))
    la, lb = a.get("loss"), b.get("loss")
    if la is None or lb is None or a.get("benchmark_sig") != b.get("benchmark_sig"):
        return dict(rows=rows, better="unknown", verdict="The models could not be measured on the same benchmark.")
    rel = (la - lb) / max(abs(la), 1e-9)
    ca, cb = a.get("loss_clean"), b.get("loss_clean")
    clean_worse = ca is not None and cb is not None and cb > ca * 1.10 + 0.01
    if abs(rel) <= 0.02:
        better, verdict = "tie", f"No meaningful difference on the benchmark ({abs(rel) * 100:.1f}% apart)."
    elif rel > 0:
        better, verdict = name_b, f"{name_b} measures {rel * 100:.1f}% lower loss than {name_a} on the shared benchmark."
    else:
        better, verdict = name_a, f"{name_a} measures {-rel * 100:.1f}% lower loss than {name_b} on the shared benchmark."
    if clean_worse and better == name_b:
        verdict += f" Warning: {name_b} alters clean audio more than {name_a} does."
    verdict += " (Synthetic benchmark - a consistency check, not a listening test.)"
    return dict(rows=rows, better=better, verdict=verdict)

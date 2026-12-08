# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Music-library discovery and the paired (degraded, clean) training-data pipeline.

* ``scan_library``      recursive discovery (extension + magic-byte sniffing, size-based duration estimate;
                        no ffprobe at scan time — bad files are skipped later when decoded)
* ``plan_segments``     picks aligned, stratified training segments across the whole song
* ``generate_song_pairs`` / ``generate_block``  decode -> degrade (real codecs) -> align -> int16 block store
* ``Block``             memory-mapped on-disk block; random aligned crops are drawn from it
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .audio_processing import FFmpegError, decode_audio, gated_rms_db, probe, rms_db
from .codec_detection import CodecProfile
from .config import SAMPLE_RATE, AudioConfig, TrainConfig
from .degradation import RenderResult, VariantPlanner, VariantSpec, render_variant
from .logging_config import get_logger
from .storage import atomic_write_json, make_temp_dir, read_json, safe_rmtree

log = get_logger("dataset")
SR = SAMPLE_RATE
MARGIN = int(0.35 * SR)           # codec warm-up context kept around every segment
LONG_SONG_S = 600.0               # longer songs are decoded segment by segment instead of whole

AUDIO_EXTS = {".flac", ".wav", ".wave", ".mp3", ".mp2", ".mpa", ".wma", ".aac", ".m4a", ".m4b", ".ogg", ".oga",
               ".opus", ".spx", ".aiff", ".aif", ".aifc", ".alac", ".ape", ".wv", ".mpc", ".tta", ".tak", ".ac3",
               ".eac3", ".dts", ".amr", ".au", ".snd", ".caf", ".mka", ".ra", ".rm", ".w64", ".dsf", ".dff"}
NON_AUDIO_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff", ".ico", ".txt", ".nfo", ".log",
                  ".cue", ".m3u", ".m3u8", ".pls", ".xml", ".json", ".db", ".ini", ".pdf", ".doc", ".docx", ".html",
                  ".htm", ".url", ".lnk", ".zip", ".rar", ".7z", ".gz", ".exe", ".dll", ".sfv", ".md5", ".sha1",
                  ".ffp", ".accurip", ".md", ".csv", ".py", ".tmp", ".part", ".mp4", ".mkv", ".avi", ".mov", ".ds_store"}
_SKIP_DIRS = {"$recycle.bin", "system volume information", "__macosx"}


# --------------------------------------------------------------------------- scanning
@dataclass
class SongEntry:
    id: str
    path: str
    rel: str
    size: int
    mtime_ns: int
    duration: float
    sample_rate: int
    channels: int
    codec: str = ""
    remote_rel: str = ""   # FTP: relative path on server; local file is materialised on demand

    def to_dict(self) -> dict: return asdict(self)

    @property
    def is_remote(self) -> bool:
        return bool(self.remote_rel)


@dataclass
class ScanResult:
    root: str
    songs: List[SongEntry] = field(default_factory=list)
    unsupported: List[Tuple[str, str]] = field(default_factory=list)
    unreadable: List[Tuple[str, str]] = field(default_factory=list)
    total_files: int = 0
    audio_bytes: int = 0
    audio_seconds: float = 0.0
    new_files: int = 0
    reused: int = 0
    elapsed: float = 0.0
    cancelled: bool = False

    def summary(self) -> str:
        return (f"{self.total_files} files found: {len(self.songs)} usable audio files "
                f"({self.audio_seconds / 3600:.1f} h, {self.audio_bytes / 2**30:.2f} GB), "
                f"{len(self.unsupported)} unsupported, {len(self.unreadable)} unreadable")


def make_song_id(rel: str, size: int) -> str:
    return hashlib.sha1(f"{rel.replace(os.sep, '/').lower()}|{size}".encode("utf-8", "replace")).hexdigest()[:16]


def sniff_audio(path: str) -> bool:
    """Recognise audio containers by their first bytes (works for misnamed files)."""
    try:
        with open(path, "rb") as f:
            h = f.read(64)
    except OSError:
        return False
    if len(h) < 4: return False
    if h[:4] in (b"RIFF", b"RF64") and h[8:12] in (b"WAVE", b"WAV "): return True
    if h[:4] in (b"fLaC", b"OggS", b"MAC ", b"wvpk", b"TTA1", b"MPCK", b"caff", b".snd", b"dns.", b".RMF", b"2SDF", b"DSD "):
        return True
    if h[:3] in (b"ID3", b"MP+"): return True
    if h[:4] == b"FORM" and h[8:12] in (b"AIFF", b"AIFC"): return True
    if h[4:8] == b"ftyp": return True
    if h[:16] == bytes.fromhex("3026B2758E66CF11A6D900AA0062CE6C"): return True      # ASF/WMA
    if h[:4] == b"\x1aE\xdf\xa3": return True                                       # Matroska/WebM audio
    if h[:2] == b"\x0b\x77" or h[:4] == b"\x7f\xfe\x80\x01": return True            # AC-3 / DTS
    if h[0] == 0xFF and (h[1] & 0xE0) == 0xE0: return True                          # MPEG audio / ADTS sync
    if h[:5] == b"#!AMR": return True
    return False


def _estimate_duration(size: int, ext: str) -> float:
    """Rough duration from file size. Real duration comes from decode later."""
    bps = {
        ".flac": 900_000, ".wav": 1_411_200, ".wave": 1_411_200,
        ".aiff": 1_411_200, ".aif": 1_411_200, ".aifc": 1_411_200,
        ".wv": 700_000, ".ape": 700_000, ".tta": 700_000, ".tak": 700_000,
        ".mp3": 192_000, ".mp2": 192_000, ".mpa": 192_000,
        ".m4a": 160_000, ".m4b": 160_000, ".aac": 160_000,
        ".ogg": 160_000, ".oga": 160_000, ".opus": 96_000, ".spx": 32_000,
        ".wma": 160_000, ".asf": 160_000,
        ".ac3": 384_000, ".eac3": 384_000, ".dts": 768_000,
        ".caf": 256_000, ".au": 256_000, ".snd": 256_000,
        ".ra": 64_000, ".rm": 64_000,
        ".dsf": 5_644_800, ".dff": 5_644_800,
    }.get(ext, 192_000)
    return max(3.0, (size * 8) / bps)


def scan_library(root: os.PathLike, cache_dir: Optional[os.PathLike] = None, progress: Optional[Callable[[dict], None]] = None,
                 cancel: Optional[threading.Event] = None, workers: int = 1) -> ScanResult:
    """Recursively discover usable audio files below ``root`` (never modifies the library).

    Intentionally minimal: no ffprobe, no ffmpeg, no thread-pool storms.
    For known audio extensions we only look at size.  Magic-byte sniffing is
    used only for extension-less / unusual names.  Corrupt files are skipped
    later when training actually tries to decode them.
    """
    t0 = time.time()
    rootp = Path(root).resolve()
    if not rootp.is_dir():
        raise NotADirectoryError(f"Not a folder: {root}")
    res = ScanResult(root=str(rootp))
    cache_file = None
    old: Dict[str, dict] = {}
    if cache_dir:
        cache_file = Path(cache_dir) / f"library_{hashlib.sha1(str(rootp).lower().encode()).hexdigest()[:12]}.json"
        old = (read_json(cache_file, {}) or {}).get("files", {})
    emit = progress or (lambda d: None)

    # ---- 1. list candidates (cheap) -----------------------------------------
    cands: List[Tuple[str, str, int, int]] = []         # (abs, rel, size, mtime_ns)
    n_listed = 0
    for dirpath, dirnames, filenames in os.walk(rootp, followlinks=False):
        dirnames[:] = [d for d in dirnames if d.lower() not in _SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if cancel is not None and cancel.is_set():
                res.cancelled = True
                break
            ap = os.path.join(dirpath, fn)
            try:
                st = os.stat(ap)
            except OSError as e:
                res.unreadable.append((ap, f"cannot stat: {e.strerror}"))
                continue
            n_listed += 1
            rel = os.path.relpath(ap, rootp)
            ext = os.path.splitext(fn)[1].lower()
            if fn.startswith("."):
                res.unsupported.append((ap, "hidden file"))
                continue
            if ext in NON_AUDIO_EXTS:
                res.unsupported.append((ap, f"not an audio file ({ext})"))
                continue
            if ext in AUDIO_EXTS or (not ext and sniff_audio(ap)):
                cands.append((ap, rel, st.st_size, st.st_mtime_ns))
            else:
                # unknown extension – only keep if magic says audio
                if sniff_audio(ap):
                    cands.append((ap, rel, st.st_size, st.st_mtime_ns))
                else:
                    res.unsupported.append((ap, "not recognised as audio"))
            if n_listed % 500 == 0:
                emit(dict(stage="listing", files=n_listed))
        if res.cancelled:
            break
    res.total_files = n_listed
    emit(dict(stage="listing", files=n_listed))

    # ---- 2. accept / reuse (almost free) ------------------------------------
    newcache: Dict[str, dict] = {}
    todo: List[Tuple[str, str, int, int]] = []
    for ap, rel, size, mt in cands:
        o = old.get(rel)
        if o and o.get("size") == size and o.get("mtime_ns") == mt and o.get("status") == "ok":
            newcache[rel] = o
            res.reused += 1
        else:
            todo.append((ap, rel, size, mt))
    res.new_files = len(todo)

    done = res.reused
    total = len(cands)
    # Sequential – no thread pool.  Opening thousands of threads + progress
    # callbacks was the main reason previous "fast" versions still felt slow.
    for ap, rel, size, mt in todo:
        if cancel is not None and cancel.is_set():
            res.cancelled = True
            break
        if size < 8_000:
            status, info = "unreadable", {"reason": "file too small"}
        else:
            ext = os.path.splitext(ap)[1].lower()
            status, info = "ok", dict(
                duration=_estimate_duration(size, ext),
                sample_rate=44100,
                channels=2,
                codec=ext.lstrip(".") or "unknown",
                estimated=True,
            )
        newcache[rel] = dict(size=size, mtime_ns=mt, status=status, **info)
        done += 1
        if done % 200 == 0 or done == total:
            emit(dict(stage="probing", done=done, total=total, path=rel))

    for ap, rel, size, mt in cands:
        e = newcache.get(rel)
        if e is None:
            continue
        if e["status"] == "ok":
            res.songs.append(SongEntry(
                make_song_id(rel, size), ap, rel, size, mt,
                float(e["duration"]), int(e.get("sample_rate", 44100)),
                int(e.get("channels", 2)), e.get("codec", "")))
            res.audio_bytes += size
            res.audio_seconds += float(e["duration"])
        elif e["status"] == "unsupported":
            res.unsupported.append((ap, e.get("reason", "unsupported")))
        else:
            res.unreadable.append((ap, e.get("reason", "unreadable")))

    res.songs.sort(key=lambda s: s.rel.lower())
    res.elapsed = time.time() - t0
    if cache_file is not None and not res.cancelled:
        try:
            atomic_write_json(cache_file, dict(root=str(rootp), scanned=time.time(), files=newcache))
        except OSError as e:
            log.warning("could not write scan cache: %s", e)
    emit(dict(stage="done", result=res))
    return res



# --------------------------------------------------------------------------- train / validation split
def _hash_frac(song_id: str) -> float:
    return int(hashlib.sha1(("val|" + song_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_songs(songs: Sequence[SongEntry], cfg: TrainConfig) -> Tuple[List[SongEntry], List[SongEntry]]:
    """Deterministic split by song-id hash: validation songs stay stable when new music is added."""
    usable = [s for s in songs if s.duration >= max(3.0, cfg.crop_seconds * 1.5)]
    usable.sort(key=lambda s: _hash_frac(s.id))
    if cfg.max_songs and len(usable) > cfg.max_songs:
        usable = usable[: cfg.max_songs]
    val = [s for s in usable if _hash_frac(s.id) < cfg.val_fraction]
    if not val and len(usable) >= 3:
        val = usable[:1]
    val = val[: cfg.max_val_songs]
    vids = {s.id for s in val}
    train = [s for s in usable if s.id not in vids]
    return train, val


def epoch_song_order(train: Sequence[SongEntry], cfg: TrainConfig, epoch: int, seen_ids: Optional[Set[str]] = None
                     ) -> Tuple[List[SongEntry], dict]:
    """Songs for one epoch: new songs plus a replay sample of previously trained ones (anti-forgetting)."""
    rng = np.random.default_rng([cfg.seed, epoch, 7])
    info = dict(new=len(train), replay=0, old_available=0)
    songs = list(train)
    if seen_ids:
        new = [s for s in train if s.id not in seen_ids]
        old = [s for s in train if s.id in seen_ids]
        info.update(new=len(new), old_available=len(old))
        if new and old:
            r = min(max(cfg.replay_ratio, 0.0), 0.9)
            n_old = min(len(old), max(1, int(round(len(new) * r / (1.0 - r)))))
            pick = rng.choice(len(old), n_old, replace=False)
            songs = new + [old[i] for i in sorted(pick)]
            info["replay"] = n_old
    order = rng.permutation(len(songs))
    return [songs[i] for i in order], info


# --------------------------------------------------------------------------- segment planning
def plan_segments(duration: float, seg_s: float, n_target: int, rng: np.random.Generator) -> List[float]:
    """Stratified segment start times (seconds) spread over the whole song."""
    if duration <= seg_s + 0.25:
        return [0.0]
    n = max(1, min(n_target, int(duration // seg_s)))
    span = duration - seg_s
    edges = np.linspace(0.0, span, n + 1)
    return [float(edges[i] + rng.random() * (edges[i + 1] - edges[i])) for i in range(n)]


def _slice_piece(audio: np.ndarray, start_s: float, seg_n: int) -> np.ndarray:
    s = int(round(start_s * SR))
    lo, hi = s - MARGIN, s + seg_n + MARGIN
    piece = np.zeros((2, hi - lo), np.float32)
    a0, a1 = max(lo, 0), min(hi, audio.shape[1])
    if a1 > a0: piece[:, a0 - lo:a1 - lo] = audio[:, a0:a1]
    return piece


def _to_i16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 32767.0), -32768, 32767).astype(np.int16)


@dataclass
class SongPairs:
    song: SongEntry
    clean: List[np.ndarray] = field(default_factory=list)       # int16 [2, L]
    deg: List[np.ndarray] = field(default_factory=list)
    gains_db: List[float] = field(default_factory=list)
    kinds: List[str] = field(default_factory=list)
    manifest: List[dict] = field(default_factory=list)
    error: str = ""


def generate_song_pairs(song: SongEntry, cfg: TrainConfig, profiles: Sequence[CodecProfile], rng: np.random.Generator,
                        audio_cfg: AudioConfig, workdir: Optional[Path] = None, seg_s: Optional[float] = None,
                        n_target: Optional[int] = None, status_cb: Optional[Callable[[str], None]] = None,
                        ftp_session=None) -> SongPairs:
    """Decode one song, cut aligned segments, degrade them with several real codec variants.

    For FTP songs (``song.remote_rel`` set): download that single file, process it, then delete it.
    """
    out = SongPairs(song)
    seg_s = float(seg_s or cfg.segment_seconds)
    seg_n = int(seg_s * SR)
    n_target = n_target or max(1, int(round(cfg.seconds_per_song / seg_s)))
    local_path = song.path
    release = None
    try:
        # --- materialise remote song (one file) ---------------------------------
        if song.is_remote:
            if ftp_session is None:
                from .ftp_library import FTPConfig, FTPSession
                from .config import get_paths
                fcfg = FTPConfig(
                    host=cfg.ftp_host, port=cfg.ftp_port or 21,
                    username=cfg.ftp_user or "anonymous", password=cfg.ftp_password or "",
                    remote_path=cfg.ftp_remote_path or "/", use_tls=bool(cfg.ftp_use_tls),
                    passive=bool(cfg.ftp_passive),
                )
                ftp_session = FTPSession(fcfg, get_paths().cache / "ftp_tmp")
            if status_cb:
                status_cb(f"FTP download {song.rel}")
            local_path = str(ftp_session.download(song.remote_rel))
            release = ftp_session.release

        starts = plan_segments(song.duration, seg_s, n_target, rng)
        if song.duration <= LONG_SONG_S:
            audio = decode_audio(local_path, SR, 2, duration=song.duration + 2.0)
            pieces = [_slice_piece(audio, s, seg_n) for s in starts]
            del audio
        else:
            pieces = []
            for s in starts:
                lo = max(0.0, s - MARGIN / SR)
                a = decode_audio(local_path, SR, 2, start=lo, duration=seg_s + 2 * MARGIN / SR + 0.1)
                pad = int(round((lo - (s - MARGIN / SR)) * SR))
                p = np.zeros((2, seg_n + 2 * MARGIN), np.float32)
                m = min(a.shape[1], p.shape[1] - pad)
                if m > 0:
                    p[:, pad:pad + m] = a[:, :m]
                pieces.append(p)

        # free the original download as soon as PCM is in memory
        if release is not None:
            try:
                release(Path(local_path))
            except Exception:
                pass
            release = None

        keep = [i for i, p in enumerate(pieces) if rms_db(p[:, MARGIN:-MARGIN]) > -65.0]
        if not keep:
            out.error = "silent"
            return out
        n_var = max(1, min(cfg.variants_per_song, len(keep)))
        order = rng.permutation(keep)
        groups = [list(order[i::n_var]) for i in range(n_var)]
        planner = VariantPlanner(cfg, profiles, rng)
        for g in groups:
            if not g:
                continue
            spec = planner.pick(song.sample_rate)
            res: Optional[RenderResult] = None
            for attempt in range(3):
                if status_cb:
                    status_cb(spec.label())
                res = render_variant([pieces[i] for i in g], MARGIN, spec, song.sample_rate, workdir)
                if not res.status.startswith("failed"):
                    break
                planner.report_failure(spec)
                log.debug("variant failed (%s): %s", spec.label(), res.status)
                spec = planner.pick(song.sample_rate)
            assert res is not None
            row = dict(song_id=song.id, source=song.rel, segments=[round(starts[i], 3) for i in g],
                       status=res.status, pairs=res.pair_status, **res.meta)
            out.manifest.append(row)
            for i, pr in zip(g, res.pairs):
                if pr is None:
                    continue
                c, d = pr
                gain = float(np.clip(audio_cfg.target_rms_db - gated_rms_db(d), -24.0, 24.0))
                out.clean.append(_to_i16(c))
                out.deg.append(_to_i16(d))
                out.gains_db.append(gain)
                out.kinds.append(spec.kind)
    except FFmpegError as e:
        out.error = f"decode failed: {str(e)[:160]}"
    except Exception as e:
        log.exception("unexpected error while preparing %s", song.rel)
        out.error = f"unexpected error: {e}"
    finally:
        if release is not None and local_path:
            try:
                release(Path(local_path))
            except Exception:
                pass
    return out


# --------------------------------------------------------------------------- block store
class Block:
    """A group of songs' aligned (clean, degraded) segments stored as int16 .npy files on disk."""

    def __init__(self, directory: Path, root: Path):
        self.dir, self.root = Path(directory), Path(root)
        self.segs: List[Tuple[int, int, int, float]] = []       # (file_idx, offset, length, gain_db)
        self.files: List[Tuple[Path, Path]] = []
        self._maps: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.songs_ok: List[str] = []
        self.seconds = 0.0

    def add(self, sp: SongPairs) -> None:
        if not sp.clean: return
        i = len(self.files)
        c = np.concatenate(sp.clean, axis=1); d = np.concatenate(sp.deg, axis=1)
        cp, dp = self.dir / f"c{i}.npy", self.dir / f"d{i}.npy"
        np.save(cp, c); np.save(dp, d)
        self.files.append((cp, dp))
        off = 0
        for a, g in zip(sp.clean, sp.gains_db):
            self.segs.append((i, off, a.shape[1], g)); off += a.shape[1]; self.seconds += a.shape[1] / SR
        self.songs_ok.append(sp.song.id)

    def n_crops(self, crop_n: int) -> int:
        return int(sum(max(1, l // crop_n) for _, _, l, _ in self.segs))

    def _get(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        if i not in self._maps:
            cp, dp = self.files[i]
            self._maps[i] = (np.load(cp, mmap_mode="r"), np.load(dp, mmap_mode="r"))
        return self._maps[i]

    def sample(self, rng: np.random.Generator, crop_n: int, batch: int, gain_jitter_db: float = 4.0
               ) -> Tuple[np.ndarray, np.ndarray]:
        """Random aligned crops -> (degraded, clean) float32 [B, 2, crop_n], level-normalised and augmented."""
        lens = np.array([l for _, _, l, _ in self.segs], float)
        idx = rng.choice(len(self.segs), size=batch, p=lens / lens.sum())
        xs = np.zeros((batch, 2, crop_n), np.float32); ys = np.zeros_like(xs)
        for b, si in enumerate(idx):
            fi, off, ln, gain = self.segs[si]
            c, d = self._get(fi)
            n = min(crop_n, ln)
            o = off + (int(rng.integers(0, ln - n + 1)) if ln > n else 0)
            g = 10 ** ((gain + rng.uniform(-gain_jitter_db, gain_jitter_db)) / 20.0)
            sgn = -1.0 if rng.random() < 0.5 else 1.0
            x = np.asarray(d[:, o:o + n], np.float32) * (g * sgn / 32767.0)
            y = np.asarray(c[:, o:o + n], np.float32) * (g * sgn / 32767.0)
            if rng.random() < 0.5: x, y = x[::-1], y[::-1]               # swap L/R
            xs[b, :, :n], ys[b, :, :n] = x, y
        return xs, ys

    def close(self) -> None:
        self._maps.clear()

    def delete(self) -> None:
        self.close()
        safe_rmtree(self.dir, self.root)


class ManifestWriter:
    """Gzip-compressed JSON-lines degradation manifest (one line per rendered variant)."""

    def __init__(self, path: Path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = gzip.open(self.path, "at", encoding="utf-8")
        self._lock = threading.Lock()

    def write_rows(self, rows: Iterable[dict], **extra) -> None:
        with self._lock:
            for r in rows:
                self._f.write(json.dumps({**extra, **r}, default=str) + "\n")
            self._f.flush()

    def close(self) -> None:
        with self._lock:
            try: self._f.close()
            except Exception: pass


def generate_block(songs: Sequence[SongEntry], cfg: TrainConfig, profiles: Sequence[CodecProfile], audio_cfg: AudioConfig,
                   temp_root: Path, epoch: int, block_idx: int, manifest: Optional[ManifestWriter] = None,
                   cancel: Optional[threading.Event] = None, progress: Optional[Callable[[dict], None]] = None
                   ) -> Tuple[Block, Dict[str, str]]:
    """Generate the aligned pair data for a block of songs using ``cfg.gen_workers`` threads."""
    d = make_temp_dir(temp_root, prefix=f"blk{epoch}_{block_idx}_")
    blk = Block(d, temp_root)
    failed: Dict[str, str] = {}
    done = [0]
    lock = threading.Lock()

    def work(i: int, s: SongEntry) -> SongPairs:
        if cancel is not None and cancel.is_set(): return SongPairs(s, error="cancelled")
        rng = np.random.default_rng([cfg.seed, epoch, block_idx, i])
        cb = (lambda lab: progress(dict(stage="generating", song=s.rel, profile=lab, done=done[0], total=len(songs)))) \
            if progress else None
        return generate_song_pairs(s, cfg, profiles, rng, audio_cfg, workdir=d, status_cb=cb)

    try:
        with ThreadPoolExecutor(max_workers=max(1, cfg.gen_workers)) as ex:
            futs = [ex.submit(work, i, s) for i, s in enumerate(songs)]
            for fut in futs:
                sp = fut.result()
                with lock:
                    done[0] += 1
                if sp.error and not sp.clean:
                    failed[sp.song.rel] = sp.error
                    log.warning("skipped %s: %s", sp.song.rel, sp.error)
                else:
                    blk.add(sp)
                if manifest is not None and sp.manifest:
                    manifest.write_rows(sp.manifest, epoch=epoch, block=block_idx)
                if manifest is not None and sp.error:
                    manifest.write_rows([dict(song_id=sp.song.id, source=sp.song.rel, status=f"song failed: {sp.error}")],
                                        epoch=epoch, block=block_idx)
                if progress:
                    progress(dict(stage="generating", song=sp.song.rel, profile="", done=done[0], total=len(songs)))
    except BaseException:
        blk.delete(); raise
    return blk, failed

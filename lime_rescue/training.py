# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Training engine.

Flow of one run (``Trainer.run``)::

    scan library -> detect codecs -> split songs (train / held-out validation) -> build validation set
    -> build or load model (new / incremental from a base model / resume from a checkpoint)
    -> per epoch: choose songs (new + replay of previously learned ones) -> generate blocks of aligned
       (degraded, clean) pairs in a background thread (real FFmpeg codecs) -> train on random crops
    -> validate (EMA weights) each epoch, checkpoint, finally export a versioned model folder + .7z archive.

Design notes
* Data generation for block N+1 runs while block N trains (bounded queue, blocks live on disk, never in RAM/VRAM).
* Mixed precision (FP16) on CUDA with a GradScaler; the STFT / loss parts of the model run in FP32.
* CUDA out-of-memory is handled automatically: halve the micro-batch (keeping the effective batch via more
  accumulation), then shrink the crop, finally fall back to the CPU.
* Pause / resume / stop are cooperative (checked between micro-batches) and a stop always writes a checkpoint.
* Previously trained models and checkpoints are never overwritten: every run exports a *new* model version.
"""
from __future__ import annotations

import copy
import math
import os
import queue
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

import numpy as np
import torch

from .audio_processing import ffmpeg_version
from .codec_detection import available_profiles, detect_profiles
from .config import (LOSS_VERSION, SAMPLE_RATE, VERSION, AudioConfig, ModelConfig, TrainConfig, detect_hardware,
                     get_paths)
from .dataset import ManifestWriter, SongEntry, epoch_song_order, generate_block, scan_library, split_songs
from .logging_config import get_logger
from .losses import RestorationLoss
from .model_architecture import build_model, count_params, load_state_dict_any, state_dict_fp16
from .model_manager import ModelStore, load_model, seen_songs, validate_model_dir, write_model_dir
from .storage import (atomic_torch_save, atomic_write_json, free_disk_mb, human_size, purge_stale_temp, read_json,
                      safe_rmtree, slugify)
from .validation import build_validation_set, evaluate_model

log = get_logger("training")
SR = SAMPLE_RATE
CKPT_FORMAT = 1


class StopTraining(Exception):
    """Raised inside the run to unwind after the user pressed Stop."""


class _StepLimit(Exception):
    """cfg.max_steps reached (used by tests / quick trials)."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def list_runs(store: ModelStore) -> List[Dict[str, Any]]:
    """Runs that have at least one checkpoint (newest first) - used by --resume and the GUI."""
    out = []
    if store.checkpoints.exists():
        for d in store.checkpoints.iterdir():
            lat = read_json(d / "latest.json") if d.is_dir() else None
            if isinstance(lat, dict) and (d / str(lat.get("file", ""))).exists():
                out.append(dict(run_id=d.name, **lat))
    out.sort(key=lambda r: str(r.get("time", "")), reverse=True)
    return out


def load_run_config(store: ModelStore, run_id: str) -> TrainConfig:
    d = read_json(store.checkpoints / run_id / "run_config.json")
    if not isinstance(d, dict):
        raise FileNotFoundError(f"run '{run_id}' has no saved configuration")
    cfg = TrainConfig.from_dict(d)
    cfg.resume_run = run_id
    return cfg


class Trainer:
    """Runs a complete training session.  Thread-friendly: call ``run()`` from a worker thread/process and
    use ``pause()/resume()/stop()`` from another.  ``progress`` receives a dict snapshot (see ``_emit``)."""

    def __init__(self, cfg: TrainConfig, progress: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.cfg = cfg
        self.progress_cb = progress
        self._state: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._pause = threading.Event()
        self._stop = threading.Event()
        self._halt = threading.Event()      # tells the data-generation thread to stop (also set on user stop)
        self.result: Optional[Dict[str, Any]] = None
        # run state
        self.step = 0
        self.cur_epoch = 0
        self.cur_block = 0
        self.epoch_blocks = 1
        self.block_frac = 0.0
        self.history: List[Dict[str, Any]] = []
        self.best: Dict[str, Any] = dict(val_loss=float("inf"), state=None, epoch=-1, metrics=None)
        self.seen_start: Set[str] = set()
        self.trained: Set[str] = set()
        self.skipped: Dict[str, str] = {}
        self.anchor: Optional[torch.nn.Module] = None
        self.base_id: Optional[str] = None
        self.base_metrics: Optional[Dict[str, Any]] = None
        self.baseline: Optional[Dict[str, Any]] = None
        self.last_metrics: Optional[Dict[str, Any]] = None
        self.last_metrics_step = -1
        self._acc = 0
        self._bad_streak = 0
        self._loss_win: deque = deque(maxlen=60)
        self._epoch_losses: List[float] = []
        self._paused_total = 0.0
        self._t_train0 = 0.0
        self._f0 = 0.0
        self._speed_win: deque = deque(maxlen=12)
        self._last_emit = 0.0
        self.manifest: Optional[ManifestWriter] = None

    # ------------------------------------------------------------------ controls
    def pause(self) -> None: self._pause.set()
    def resume(self) -> None: self._pause.clear()
    def stop(self) -> None: self._stop.set(); self._halt.set(); self._pause.clear()
    @property
    def paused(self) -> bool: return self._pause.is_set()

    def _emit(self, **kw: Any) -> None:
        with self._lock:
            self._state.update(kw)
            snap = dict(self._state)
        if self.progress_cb:
            try: self.progress_cb(snap)
            except Exception:                                          # a broken GUI callback must not stop training
                log.debug("progress callback failed", exc_info=True)

    def _ctrl(self) -> None:
        if self._stop.is_set(): raise StopTraining()
        if self._pause.is_set():
            t0 = time.time()
            self._emit(paused=True, message="Paused")
            while self._pause.is_set() and not self._stop.is_set():
                time.sleep(0.15)
            self._paused_total += time.time() - t0
            self._emit(paused=False, message="Resumed")
            if self._stop.is_set(): raise StopTraining()

    # ------------------------------------------------------------------ public entry
    def run(self) -> Dict[str, Any]:
        t0 = time.time()
        try:
            self.result = self._run()
        except Exception as e:
            log.exception("training failed")
            self._emit(stage="error", message=str(e))
            self.result = dict(status="error", error=str(e), message=f"Training failed: {e}")
        finally:
            if self.manifest is not None: self.manifest.close()
            self._cleanup_blocks()
        self.result["seconds"] = round(time.time() - t0, 1)
        self._emit(stage="done" if self.result.get("status") != "error" else "error", result=self.result)
        return self.result

    # ------------------------------------------------------------------ main
    def _run(self) -> Dict[str, Any]:
        try:
            self._prepare()
        except StopTraining:
            return dict(status="stopped", message="Stopped before training started.")
        status = "completed"
        try:
            self._train()
        except StopTraining:
            status = "stopped"
        except _StepLimit:
            status = "completed"
        if self.step == 0:
            return dict(status=status, message="No training steps were performed.", run_id=self.run_id)
        return self._finish(status)

    # ------------------------------------------------------------------ preparation
    def _prepare(self) -> None:
        cfg = self.cfg
        self.store = ModelStore(Path(cfg.model_root) if cfg.model_root else None)
        gp = get_paths()
        self.cache = Path(cfg.cache_dir) if cfg.cache_dir else gp.cache / "train"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.temp_root = self.cache / "blocks"
        self.temp_root.mkdir(parents=True, exist_ok=True)
        purge_stale_temp(self.temp_root, 24 * 3600.0)
        self.hw = detect_hardware()
        self._pick_device()
        if cfg.epochs < 1: raise RuntimeError("epochs must be at least 1")

        if not cfg.library_dir and not cfg.ftp_host:
            raise RuntimeError("No music library folder selected (local path or FTP host).")

        # -- library scan (local or FTP one-at-a-time) --------------------------------------
        self._emit(stage="scanning", message="Scanning the music library...", device=self.device)

        def scan_cb(d: dict) -> None:
            if d.get("stage") == "probing":
                self._emit(stage="scanning", message=f"Checking audio files ({d['done']}/{d['total']})",
                           scan_done=d["done"], scan_total=d["total"])
            elif d.get("stage") == "listing":
                self._emit(stage="scanning", message=d.get("message") or f"Listing files ({d.get('files', 0)})")

        if cfg.ftp_host and not cfg.library_dir:
            # FTP: list remotely, probe each song one-by-one (download → probe → delete).
            # Training later re-downloads each song only when needed, then deletes it again.
            from .ftp_library import FTPConfig, scan_ftp_library
            fcfg = FTPConfig(
                host=cfg.ftp_host, port=cfg.ftp_port or 21,
                username=cfg.ftp_user or "anonymous", password=cfg.ftp_password or "",
                remote_path=cfg.ftp_remote_path or "/", use_tls=bool(cfg.ftp_use_tls),
                passive=bool(cfg.ftp_passive), max_files=int(cfg.ftp_max_files or 0),
            )
            self._emit(stage="ftp", message="Connecting to FTP and listing remote files…")
            # Keep FTP gen workers low so only a few songs sit on disk at once
            if cfg.gen_workers > 2:
                cfg.gen_workers = 2
            scan = scan_ftp_library(fcfg, self.cache, progress=scan_cb, cancel=self._stop)
        else:
            # Sequential ultra-light scan (no ffprobe, rare progress updates).
            scan = scan_library(cfg.library_dir, self.cache, progress=scan_cb, cancel=self._stop)
        if scan.cancelled or self._stop.is_set():
            raise StopTraining()
        log.info(scan.summary())
        for p, why in scan.unreadable[:30]:
            log.warning("unreadable file skipped: %s (%s)", p, why)
        self.scan = scan
        if not scan.songs:
            raise RuntimeError("No usable audio files were found in the selected folder.")

        # -- codecs --------------------------------------------------------------------------
        self._emit(stage="codecs", message="Detecting FFmpeg encoders...")
        statuses = detect_profiles()
        self.profiles = available_profiles(statuses, cfg.profiles, cfg.allow_approximate)
        if cfg.profiles and not self.profiles:
            log.warning("none of the selected codec profiles can be encoded with this FFmpeg")
        if not self.profiles:
            log.warning("No codec profiles are available - training will use resampling degradation only.")
        log.info("codec profiles in use (%d): %s", len(self.profiles), ", ".join(p.id for p in self.profiles))
        self.profile_ids = [p.id for p in self.profiles]

        # -- split ----------------------------------------------------------------------------
        self.train_songs, val_songs = split_songs(scan.songs, cfg)
        if not self.train_songs:
            raise RuntimeError("The library has no songs long enough to train on.")
        self.in_sample_val = False
        if not val_songs:
            val_songs = self.train_songs[: min(2, len(self.train_songs))]
            self.in_sample_val = True
            log.warning("Too few songs for a held-out validation set: validating on training songs (in-sample).")
        self.val_songs = val_songs
        log.info("%d training songs, %d validation songs", len(self.train_songs), len(val_songs))

        est_mb = cfg.block_songs * cfg.seconds_per_song * SR * 2 * 2 * 2 / 2 ** 20
        free = free_disk_mb(self.cache)
        if free < est_mb * 1.2:
            raise RuntimeError(f"Not enough free disk space for training blocks: need about {est_mb * 2:.0f} MB, "
                               f"only {free} MB free in {self.cache}. Lower the block size or free some space.")
        if free < est_mb * 3:
            log.warning("Low disk space: %d MB free; a training block needs about %.0f MB.", free, est_mb)

        # -- model ----------------------------------------------------------------------------
        self._emit(stage="model", message="Preparing the neural network...")
        self._build_model()
        self.loss_fn = RestorationLoss().to(self.device)

        # -- validation set ---------------------------------------------------------------------
        self._emit(stage="validation-set", message="Building the validation set (real codec encodes)...")
        self.valset = build_validation_set(
            self.val_songs, cfg, self.profiles, self.model.audio, self.cache / "val", self.in_sample_val,
            progress=lambda a, b: self._emit(stage="validation-set", message=f"Validation set {a}/{b}"))
        self._ctrl()
        self.baseline = evaluate_model(None, self.valset, self.device, self.loss_fn, amp=False)
        log.info("baseline (unprocessed degraded audio) validation loss: %.4f", self.baseline["loss"])
        if self.base_id and self.anchor is not None:
            self.base_metrics = evaluate_model(self.anchor, self.valset, self.device, self.loss_fn, amp=self.use_amp)
            log.info("base model %s validation loss: %.4f", self.base_id, self.base_metrics["loss"])

        # -- schedule / bookkeeping ----------------------------------------------------------------
        n0 = len(epoch_song_order(self.train_songs, cfg, 0, self.seen_start)[0])
        spe = max(1, math.ceil(n0 * cfg.seconds_per_song / cfg.crop_seconds / (self.micro * self.accum)))
        self.total_steps_est = max(1, cfg.epochs * spe)
        self.run_dir = self.store.checkpoints / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.run_dir / "run_config.json", cfg.to_dict())
        self.manifest = ManifestWriter(self.store.metadata / f"{self.run_id}_manifest.jsonl.gz")
        self.started = _utc_now()
        self._emit(stage="ready", message="Ready to train", run_id=self.run_id, epochs=cfg.epochs,
                   train_songs=len(self.train_songs), val_songs=len(self.val_songs), device=self.device,
                   baseline_loss=self.baseline["loss"], total_steps_est=self.total_steps_est)

    def _pick_device(self) -> None:
        cfg = self.cfg
        cuda_ok = torch.cuda.is_available()
        want = cfg.device
        if want == "auto":
            dev = "cuda" if cuda_ok else "cpu"
        elif want == "cuda" and not cuda_ok:
            log.warning("CUDA was requested but is not available - using the CPU instead.")
            dev = "cpu"
        elif want in ("cuda", "cpu"):
            dev = want
        else:
            raise ValueError(f"unknown device '{want}'")
        self.device = dev
        self.use_amp = bool(cfg.amp and dev == "cuda")
        ncpu = os.cpu_count() or 2
        torch.set_num_threads(cfg.num_threads or max(1, ncpu - min(cfg.gen_workers, ncpu - 1)))
        if dev == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.cuda.reset_peak_memory_stats()
            log.info("training on GPU: %s (%d MB VRAM), mixed precision %s", self.hw.get("gpu_name"),
                     self.hw.get("vram_mb", 0), "on" if self.use_amp else "off")
        else:
            log.info("training on CPU with %d threads", torch.get_num_threads())
        self.micro, self.accum, self.crop_seconds = max(1, cfg.micro_batch), max(1, cfg.accum_steps), cfg.crop_seconds

    def _build_model(self) -> None:
        cfg = self.cfg
        ckpt = None
        self.base_lr = cfg.lr
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{slugify(cfg.run_name, 'limerescue')}-{ts}"
        if cfg.resume_run:
            ckpt = self._load_ckpt(cfg.resume_run)
            mc, ac = ModelConfig.from_dict(ckpt["model_cfg"]), AudioConfig.from_dict(ckpt["audio_cfg"])
            self.run_id = cfg.resume_run
            self.base_id = ckpt.get("base_model")
        elif cfg.base_model:
            base_dir = self.store.resolve(cfg.base_model)
            rep = validate_model_dir(base_dir, deep=True)
            if not rep.ok: raise RuntimeError("Base model is not usable: " + "; ".join(rep.errors))
            base, bmeta = load_model(base_dir, "cpu", check=False)
            mc, ac = base.cfg, base.audio
            self.seen_start = set(seen_songs(base_dir))
            self.base_id = str(bmeta.get("model_id", "")) or base_dir.name
            self.base_lr = cfg.lr * cfg.incremental_lr_scale
            if cfg.anchor_weight > 0:
                self.anchor = base.to(self.device).eval()
                for p in self.anchor.parameters(): p.requires_grad_(False)
            log.info("incremental training from model %s (%d songs already learned)", self.base_id, len(self.seen_start))
        else:
            mc, ac = ModelConfig.from_size(cfg.model_size), AudioConfig()
        self.model = build_model(mc, ac)
        if cfg.base_model and not cfg.resume_run:
            base_sd = torch.load(self.store.resolve(cfg.base_model) / "model.pt", map_location="cpu",
                                 weights_only=True)["state_dict"]
            load_state_dict_any(self.model, base_sd)
        self.model.to(self.device)
        self.model.set_grad_checkpoint(cfg.grad_checkpoint)
        self.model.train()
        self.ema = copy.deepcopy(self.model).eval()
        for p in self.ema.parameters(): p.requires_grad_(False)
        params = [p for p in self.model.parameters() if p.requires_grad]
        decay = [p for p in params if p.ndim >= 2]
        nodecay = [p for p in params if p.ndim < 2]
        self.opt = torch.optim.AdamW([dict(params=decay, weight_decay=cfg.weight_decay),
                                      dict(params=nodecay, weight_decay=0.0)], lr=self.base_lr, betas=(0.9, 0.99))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        log.info("model '%s': %.2f M parameters", mc.size, count_params(self.model) / 1e6)
        if ckpt is not None:
            self.model.load_state_dict(ckpt["model"])
            self.ema.load_state_dict(ckpt["ema"])
            self.opt.load_state_dict(ckpt["opt"])
            if self.use_amp and ckpt.get("scaler"): self.scaler.load_state_dict(ckpt["scaler"])
            self.step, self.cur_epoch, self.cur_block = int(ckpt["step"]), int(ckpt["epoch"]), int(ckpt["block"])
            self.seen_start = set(ckpt.get("seen_start", []))
            self.trained = set(ckpt.get("trained", []))
            self.history = list(ckpt.get("history", []))
            self.base_lr = float(ckpt.get("base_lr", cfg.lr))
            best = ckpt.get("best")
            if best and best.get("state") is not None: self.best = dict(best)
            log.info("resumed run %s at step %d (epoch %d, block %d)", self.run_id, self.step, self.cur_epoch + 1,
                     self.cur_block + 1)
            if self.base_id and cfg.anchor_weight > 0:
                try:
                    bdir = self.store.resolve(self.base_id)
                    self.anchor = load_model(bdir, self.device, check=False)[0]
                except Exception as e:
                    log.warning("could not reload the base model for the anchor term: %s", e)
        self.epoch0, self.block0 = self.cur_epoch, self.cur_block

    # ------------------------------------------------------------------ checkpoints
    def _ckpt_path(self, run_id: str) -> Path:
        d = self.store.checkpoints / run_id
        lat = read_json(d / "latest.json")
        if isinstance(lat, dict) and (d / str(lat.get("file", ""))).exists():
            return d / lat["file"]
        files = sorted(d.glob("ckpt_*.pt")) if d.is_dir() else []
        if not files: raise FileNotFoundError(f"no checkpoint found for run '{run_id}'")
        return files[-1]

    def _load_ckpt(self, run_id: str) -> Dict[str, Any]:
        path = self._ckpt_path(run_id)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("format") != CKPT_FORMAT: raise RuntimeError("unsupported checkpoint format")
        log.info("loaded checkpoint %s", path.name)
        return ck

    def _save_ckpt(self, final: bool = False) -> Path:
        t0 = time.time()
        self._emit(stage="checkpoint", message="Saving checkpoint...")
        best = None
        if self.best.get("state") is not None:
            best = dict(val_loss=self.best["val_loss"], state=self.best["state"], epoch=self.best["epoch"],
                        metrics=self.best.get("metrics"))
        ck = dict(format=CKPT_FORMAT, run_id=self.run_id, cfg=self.cfg.to_dict(), model_cfg=self.model.cfg.to_dict(),
                  audio_cfg=self.model.audio.to_dict(),
                  model={k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                  ema={k: v.detach().cpu() for k, v in self.ema.state_dict().items()},
                  opt=self.opt.state_dict(), scaler=self.scaler.state_dict() if self.use_amp else {},
                  step=int(self.step), epoch=int(self.cur_epoch), block=int(self.cur_block),
                  seen_start=sorted(self.seen_start), trained=sorted(self.trained), history=self.history,
                  base_lr=float(self.base_lr), base_model=self.base_id, best=best, created=_utc_now(),
                  limerescue_version=VERSION)
        name = f"ckpt_{self.step:08d}.pt"
        atomic_torch_save(ck, self.run_dir / name)
        atomic_write_json(self.run_dir / "latest.json", dict(file=name, step=self.step, epoch=self.cur_epoch,
                                                            block=self.cur_block, time=_utc_now(), final=final))
        files = sorted(self.run_dir.glob("ckpt_*.pt"))
        for old in files[: max(0, len(files) - max(1, self.cfg.keep_checkpoints))]:
            try: old.unlink()
            except OSError: pass
        log.info("checkpoint saved: %s (%s, %.1fs)", name, human_size((self.run_dir / name).stat().st_size),
                 time.time() - t0)
        return self.run_dir / name

    # ------------------------------------------------------------------ training loop
    def _lr_at(self, step: int) -> float:
        w = max(1, self.cfg.warmup_steps)
        if step < w: return self.base_lr * (step + 1) / w
        prog = min(1.0, (step - w) / max(1, self.total_steps_est - w))
        return self.base_lr * max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    def _gen_progress(self, d: dict) -> None:
        self._emit(stage="generating", song=d.get("song", ""), profile=d.get("profile", ""), gen_done=d.get("done", 0),
                   gen_total=d.get("total", 0),
                   message=f"Preparing training audio {d.get('done', 0)}/{d.get('total', 0)}")

    def _train(self) -> None:
        cfg = self.cfg
        q: "queue.Queue" = queue.Queue(maxsize=1)

        def put(item) -> bool:
            while not self._halt.is_set():
                try:
                    q.put(item, timeout=0.5); return True
                except queue.Full:
                    continue
            return False

        def producer() -> None:
            try:
                for epoch in range(self.epoch0, cfg.epochs):
                    order, info = epoch_song_order(self.train_songs, cfg, epoch, self.seen_start)
                    blocks = [order[i:i + cfg.block_songs] for i in range(0, len(order), cfg.block_songs)]
                    if not put(("epoch", epoch, info, len(blocks))): return
                    for bi, songs in enumerate(blocks):
                        if epoch == self.epoch0 and bi < self.block0: continue
                        if self._halt.is_set(): return
                        blk, failed = generate_block(songs, cfg, self.profiles, self.model.audio, self.temp_root,
                                                     epoch, bi, self.manifest, self._halt, self._gen_progress)
                        if self._halt.is_set():
                            blk.delete(); return
                        if not put(("block", epoch, bi, blk, failed)):
                            blk.delete(); return
                put(("end",))
            except BaseException as e:                                    # forwarded to the training thread
                log.exception("data generation failed")
                put(("error", e))

        th = threading.Thread(target=producer, name="lr-datagen", daemon=True)
        self._t_train0 = time.time(); self._paused_total = 0.0
        self._f0 = self._overall()
        th.start()
        try:
            while True:
                try:
                    item = q.get(timeout=0.5)
                except queue.Empty:
                    self._ctrl()
                    if not th.is_alive() and q.empty(): break
                    continue
                kind = item[0]
                if kind == "end": break
                if kind == "error": raise item[1]
                if kind == "epoch":
                    _, epoch, info, nblocks = item
                    self.cur_epoch, self.epoch_blocks = epoch, nblocks
                    if not (epoch == self.epoch0 and self.block0 > 0): self.cur_block = 0
                    self._epoch_losses = []
                    log.info("epoch %d/%d: %d songs (%d new, %d replayed from earlier training), %d blocks", epoch + 1,
                             cfg.epochs, info["new"] + info["replay"], info["new"], info["replay"], nblocks)
                    self._emit(epoch=epoch + 1, epochs=cfg.epochs, blocks=nblocks)
                    continue
                _, epoch, bi, blk, failed = item
                self.cur_epoch, self.cur_block = epoch, bi
                self.skipped.update(failed)
                try:
                    self._train_block(blk, epoch, bi)
                finally:
                    self.trained.update(blk.songs_ok)
                    blk.delete()
                self.cur_block = bi + 1
                if bi + 1 >= self.epoch_blocks:
                    self._epoch_end(epoch)
        finally:
            self._halt.set()                       # stop the producer; it finishes its current song batch quickly
            th.join(timeout=60)
            self._drain(q)

    def _drain(self, q: "queue.Queue") -> None:
        while True:
            try: item = q.get_nowait()
            except queue.Empty: break
            if item and item[0] == "block":
                try: item[3].delete()
                except Exception: pass

    def _cleanup_blocks(self) -> None:
        try:
            for d in Path(self.temp_root).iterdir():
                if d.is_dir() and d.name.startswith("blk"):
                    safe_rmtree(d, self.temp_root)
        except Exception:
            pass

    # -- one block --------------------------------------------------------------------------------
    def _train_block(self, blk, epoch: int, bi: int) -> None:
        cfg = self.cfg
        if not blk.segs:
            log.warning("block %d of epoch %d produced no usable audio; skipping", bi + 1, epoch + 1)
            return
        rng = np.random.default_rng([cfg.seed, 4242, epoch, bi, self.step])
        total_crops = blk.n_crops(int(round(self.crop_seconds * SR)))
        done_crops = 0
        self.block_frac = 0.0
        self.model.train()
        while done_crops < total_crops:
            self._ctrl()
            crop_n = int(round(self.crop_seconds * SR))
            x, y = blk.sample(rng, crop_n, self.micro)
            res = self._micro(x, y)
            done_crops += self.micro
            self.block_frac = min(1.0, done_crops / max(1, total_crops))
            if res is not None:
                self._loss_win.append(res[0]); self._epoch_losses.append(res[0])
            self._report(blk_info=(epoch, bi))
            if self._acc == 0 and self.step > 0 and self._step_just_taken:
                self._step_just_taken = False
                if cfg.checkpoint_every_steps and self.step % cfg.checkpoint_every_steps == 0:
                    self._save_ckpt()
                if cfg.max_steps and self.step >= cfg.max_steps:
                    raise _StepLimit()

    _step_just_taken = False

    def _report(self, blk_info=None, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_emit < 0.4: return
        self._last_emit = now
        self._speed_win.append((now, self.step))
        sps = 0.0
        if len(self._speed_win) >= 2:
            (t0, s0), (t1, s1) = self._speed_win[0], self._speed_win[-1]
            if t1 > t0: sps = (s1 - s0) / (t1 - t0)
        frac = self._overall()
        elapsed = time.time() - self._t_train0 - self._paused_total
        eta = None
        if frac - self._f0 > 0.01 and elapsed > 5:
            eta = elapsed * (1.0 - frac) / (frac - self._f0)
        loss = float(np.mean(self._loss_win)) if self._loss_win else None
        gpu = None
        if self.device == "cuda":
            try: gpu = int(torch.cuda.max_memory_allocated() / 2 ** 20)
            except Exception: gpu = None
        self._emit(stage="training", step=self.step, loss=loss, steps_per_s=sps, eta_s=eta, overall=frac,
                   block=self.cur_block + 1, blocks=self.epoch_blocks, epoch=self.cur_epoch + 1, epochs=self.cfg.epochs,
                   gpu_mb=gpu, lr=self._lr_at(self.step), micro_batch=self.micro, accum=self.accum,
                   crop_seconds=self.crop_seconds, device=self.device,
                   message=f"Training epoch {self.cur_epoch + 1}/{self.cfg.epochs}, block {self.cur_block + 1}/{self.epoch_blocks}")

    def _overall(self) -> float:
        nb = max(1, self.epoch_blocks)
        return min(1.0, (self.cur_epoch + (self.cur_block + self.block_frac) / nb) / max(1, self.cfg.epochs))

    # -- micro step ---------------------------------------------------------------------------------
    def _is_oom(self, e: BaseException) -> bool:
        if self.device != "cuda": return False
        return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()

    def _micro(self, x: np.ndarray, y: np.ndarray):
        for _ in range(8):
            try:
                return self._fwd_bwd(x, y)
            except RuntimeError as e:
                if not self._is_oom(e): raise
                self._handle_oom()
                n = int(round(self.crop_seconds * SR))
                x, y = x[: self.micro, :, :n], y[: self.micro, :, :n]
        raise RuntimeError("out of memory even after reducing the batch size")

    def _handle_oom(self) -> None:
        self.opt.zero_grad(set_to_none=True); self._acc = 0
        try: torch.cuda.empty_cache()
        except Exception: pass
        if self.micro > 1:
            new = max(1, self.micro // 2)
            self.accum = min(64, self.accum * max(1, self.micro // new))
            log.warning("GPU out of memory: micro-batch %d -> %d (gradient accumulation now %d)", self.micro, new, self.accum)
            self.micro = new
        elif self.crop_seconds > 0.6:
            self.crop_seconds = round(self.crop_seconds * 0.75, 3)
            log.warning("GPU out of memory: crop length reduced to %.2f s", self.crop_seconds)
        else:
            self._to_cpu()

    def _to_cpu(self) -> None:
        log.warning("GPU memory is insufficient - continuing on the CPU.")
        self.device, self.use_amp = "cpu", False
        self.model.to("cpu"); self.ema.to("cpu"); self.loss_fn.to("cpu")
        if self.anchor is not None: self.anchor.to("cpu")
        for st in self.opt.state.values():
            for k, v in list(st.items()):
                if torch.is_tensor(v): st[k] = v.cpu()
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        try: torch.cuda.empty_cache()
        except Exception: pass
        self.micro, self.accum = max(1, min(self.micro, 4)), max(self.accum, 2)

    def _fwd_bwd(self, x: np.ndarray, y: np.ndarray):
        dev = self.device
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
        yt = torch.from_numpy(np.ascontiguousarray(y)).to(dev)
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=self.use_amp):
            pred = self.model(xt)
        loss, parts = self.loss_fn(pred, yt)
        total = loss
        if self.anchor is not None:
            with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.float16, enabled=self.use_amp):
                ref = self.anchor(xt).float()
            total = total + self.cfg.anchor_weight * ((pred.float() - ref).abs().mean() / (ref.abs().mean() + 1e-4))
        if not bool(torch.isfinite(total)):
            self._bad_streak += 1
            log.warning("non-finite loss (%d in a row) - batch skipped", self._bad_streak)
            if self._bad_streak >= 25:
                raise RuntimeError("The loss became NaN/Inf repeatedly. Lower the learning rate or disable mixed precision.")
            return None
        self._bad_streak = 0
        self.scaler.scale(total / self.accum).backward()
        self._acc += 1
        if self._acc >= self.accum:
            self._opt_step()
        return float(loss.detach()), parts

    def _opt_step(self) -> None:
        lr = self._lr_at(self.step)
        for g in self.opt.param_groups: g["lr"] = lr
        self.scaler.unscale_(self.opt)
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self._acc = 0
        if not self.use_amp and not bool(torch.isfinite(gn)):
            self.opt.zero_grad(set_to_none=True)
            log.warning("non-finite gradient norm - update skipped")
            return
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        self._step_just_taken = True
        d = min(self.cfg.ema_decay, (1.0 + self.step) / (10.0 + self.step))
        with torch.no_grad():
            for e, p in zip(self.ema.parameters(), self.model.parameters()):
                e.mul_(d).add_(p.detach(), alpha=1.0 - d)

    # ------------------------------------------------------------------ validation / epoch end
    def _validate(self) -> Dict[str, Any]:
        self._emit(stage="validating", message="Validating on held-out songs...")
        m = evaluate_model(self.ema, self.valset, self.device, self.loss_fn, batch=2, amp=self.use_amp)
        self.last_metrics, self.last_metrics_step = m, self.step
        self.model.train()
        return m

    def _epoch_end(self, epoch: int) -> None:
        if self.step == 0: return
        m = self._validate()
        tl = float(np.mean(self._epoch_losses)) if self._epoch_losses else None
        entry = dict(epoch=epoch + 1, step=self.step, train_loss=None if tl is None else round(tl, 5),
                     val_loss=m["loss"], val_loss_clean=m.get("loss_clean"), lsd_db=m.get("lsd_db"),
                     lsd_hf_db=m.get("lsd_hf_db"), si_sdr_db=m.get("si_sdr_db"), time=_utc_now())
        self.history.append(entry)
        log.info("epoch %d finished: train loss %s, validation loss %.4f (unprocessed input: %.4f)", epoch + 1,
                 entry["train_loss"], m["loss"], self.baseline["loss"] if self.baseline else float("nan"))
        if m["loss"] < self.best["val_loss"]:
            self.best = dict(val_loss=m["loss"], state=state_dict_fp16(self.ema), epoch=epoch + 1, metrics=m)
        self.cur_epoch, self.cur_block = epoch + 1, 0
        self._emit(val_loss=m["loss"], history=list(self.history))
        self._save_ckpt()
        self._write_run_meta("running")

    # ------------------------------------------------------------------ finish / export
    def _write_run_meta(self, status: str, extra: Optional[dict] = None) -> None:
        try:
            atomic_write_json(self.store.metadata / f"{self.run_id}.json", dict(
                run_id=self.run_id, status=status, started=self.started, updated=_utc_now(), config=self.cfg.to_dict(),
                device=self.device, hardware=self.hw, ffmpeg=ffmpeg_version(), codec_profiles=self.profile_ids,
                library=dict(root=self.scan.root, songs=len(self.scan.songs), hours=round(self.scan.audio_seconds / 3600, 2),
                             unsupported=len(self.scan.unsupported), unreadable=len(self.scan.unreadable),
                             skipped_in_training=len(self.skipped)),
                baseline=self.baseline, base_model=self.base_id, base_model_metrics=self.base_metrics,
                history=self.history, skipped=dict(list(self.skipped.items())[:200]), **(extra or {})))
        except Exception:
            log.warning("could not write the run metadata", exc_info=True)

    def _finish(self, status: str) -> Dict[str, Any]:
        cfg = self.cfg
        self._emit(stage="exporting", message="Saving checkpoint and exporting the model...")
        if self.last_metrics_step != self.step:
            try: self._validate()
            except Exception:
                log.warning("final validation failed", exc_info=True)
        final = self.last_metrics
        self._save_ckpt(final=(status == "completed"))
        chosen = None
        if final is not None:
            chosen = dict(val_loss=final["loss"], state=state_dict_fp16(self.ema), epoch=len(self.history), metrics=final)
        if self.best.get("state") is not None and (chosen is None or self.best["val_loss"] < chosen["val_loss"]):
            chosen = dict(self.best)
        if chosen is None:
            chosen = dict(val_loss=None, state=state_dict_fp16(self.ema), epoch=len(self.history), metrics=None)
        model = build_model(self.model.cfg, self.model.audio)
        load_state_dict_any(model, chosen["state"])
        mid, version = self.store.next_model_id(cfg.run_name)
        seen = self.seen_start | self.trained
        meta = dict(
            model_id=mid, model_version=version, created_utc=_utc_now(), run_id=self.run_id,
            base_model=self.base_id, loss_version=LOSS_VERSION, limerescue_version=VERSION,
            training=dict(steps=self.step, epochs=len(self.history), epochs_planned=cfg.epochs, status=status,
                          best_epoch=chosen.get("epoch"), songs_trained_this_run=len(self.trained),
                          songs_total_learned=len(seen), library_hours=round(self.scan.audio_seconds / 3600, 2),
                          device=self.device, mixed_precision=self.use_amp, seconds_per_song=cfg.seconds_per_song,
                          codec_profiles=self.profile_ids, sample_rates=cfg.sample_rates,
                          bitrate_range_kbps=[cfg.bitrate_min, cfg.bitrate_max], learning_rate=cfg.lr,
                          config=cfg.to_dict()),
            validation=dict(val_loss=chosen["val_loss"], metrics=chosen.get("metrics"),
                            baseline_unprocessed=self.baseline, base_model=self.base_metrics,
                            held_out_songs=len(self.val_songs), in_sample=self.in_sample_val),
            hardware=dict(gpu=self.hw.get("gpu_name"), cuda=self.hw.get("cuda")),
            license="GPL-3.0-only", copyright="Copyright © 2026 clearact290")
        dest = self.store.releases / mid
        write_model_dir(dest, model, meta, songs_seen=seen)
        log.info("exported model %s (v%d) to %s", mid, version, dest)
        archive_path = None
        try:
            from .packaging import create_release_archive
            archive_path = create_release_archive(self.store, mid)
            log.info("release archive: %s", archive_path)
        except Exception as e:
            log.warning("could not create the .7z archive (%s). Run export_model.bat later.", e)
        activated, note = self._maybe_activate(mid, chosen, cfg.auto_activate)
        self._write_run_meta(status, dict(model_id=mid, activated=activated, activation_note=note,
                                          archive=str(archive_path) if archive_path else None))
        base_part = f" (baseline {self.baseline['loss']:.4f})" if self.baseline else ""
        msg = (f"Model {mid} saved. Validation loss {chosen['val_loss']}{base_part}. " if chosen["val_loss"] is not None
               else f"Model {mid} saved. ") + note
        return dict(status=status, run_id=self.run_id, model_id=mid, model_path=str(dest),
                    archive_path=str(archive_path) if archive_path else None, steps=self.step,
                    epochs_completed=len(self.history), val_loss=chosen["val_loss"], metrics=chosen.get("metrics"),
                    baseline=self.baseline, base_metrics=self.base_metrics, history=self.history, activated=activated,
                    activation_note=note, message=msg, in_sample=self.in_sample_val)

    def _maybe_activate(self, mid: str, chosen: Dict[str, Any], mode: str):
        st = self.store
        try:
            active = st.active_id()
            if mode == "never":
                return False, "It was not activated (auto-activate is off)."
            if mode == "always" or active is None:
                st.activate(mid)
                return True, "It is now the active model used by the web server."
            if chosen["val_loss"] is None:
                return False, "It was not activated (no validation result)."
            cur, _ = load_model(st.active_dir, self.device, check=False)
            cm = evaluate_model(cur, self.valset, self.device, self.loss_fn, amp=self.use_amp)
            if chosen["val_loss"] < cm["loss"]:
                st.activate(mid)
                return True, f"It beat the previously active model ({cm['loss']:.4f}) and is now active."
            return False, (f"The previously active model ({active}) validated better ({cm['loss']:.4f}) so it was kept "
                           f"active. Activate the new one manually if you prefer it.")
        except Exception as e:
            log.warning("activation step failed: %s", e)
            return False, f"It was not activated ({e})."

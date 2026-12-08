#!/usr/bin/env python3
# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Trainer entry point.

  python trainer.py              # launch the Qt6 wizard
  python trainer.py --cli ...    # command-line training
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lime_rescue.config import VERSION, TrainConfig, apply_preset, detect_hardware, recommend_preset, get_paths
from lime_rescue.logging_config import setup_logging
from lime_rescue.training import Trainer, list_runs, load_run_config


def run_cli(args) -> int:
    setup_logging("trainer", get_paths().logs, console=True)
    cfg = TrainConfig()
    if args.resume:
        from lime_rescue.model_manager import ModelStore
        cfg = load_run_config(ModelStore(Path(args.model_root) if args.model_root else None), args.resume)
        print(f"Resuming run {cfg.resume_run}")
    else:
        if not args.library and not getattr(args, "ftp_host", ""):
            print("Error: --library or --ftp-host is required for a new training run.", file=sys.stderr)
            return 2
        cfg.library_dir = args.library or ""
        cfg.run_name = args.name or "limerescue"
        if args.model_root:
            cfg.model_root = args.model_root
        if args.base_model:
            cfg.base_model = args.base_model
        if args.preset and args.preset != "auto":
            apply_preset(cfg, args.preset)
        else:
            apply_preset(cfg, recommend_preset())
        if args.device:
            cfg.device = args.device
        if args.epochs:
            cfg.epochs = args.epochs
        if args.seconds:
            cfg.seconds_per_song = args.seconds
        if args.max_steps:
            cfg.max_steps = args.max_steps
        if args.model_size:
            cfg.model_size = args.model_size
        if args.max_songs:
            cfg.max_songs = args.max_songs
        # FTP / FTPS
        if getattr(args, "ftp_host", ""):
            cfg.ftp_host = args.ftp_host
            cfg.ftp_port = getattr(args, "ftp_port", 21) or 21
            cfg.ftp_user = getattr(args, "ftp_user", "anonymous") or "anonymous"
            cfg.ftp_password = getattr(args, "ftp_password", "") or ""
            cfg.ftp_remote_path = getattr(args, "ftp_path", "/") or "/"
            cfg.ftp_use_tls = bool(getattr(args, "ftp_tls", False))
            cfg.ftp_max_files = int(getattr(args, "ftp_max_files", 0) or 0)
            cfg.library_dir = ""

    def progress(d):
        stage = d.get("stage", "")
        if stage == "training":
            loss = d.get("loss")
            print(f"\r  step {d.get('step',0):6d}  loss={loss:.4f if loss else 'n/a':>8}  "
                  f"epoch {d.get('epoch',0)}/{d.get('epochs',0)}  "
                  f"{d.get('steps_per_s',0):.2f} step/s   ", end="", flush=True)
        elif stage in ("ftp", "scanning", "codecs", "validation-set", "model", "generating",
                       "validating", "checkpoint", "exporting"):
            print(f"  [{stage}] {d.get('message', '')}")

    print(f"LimeRescue {VERSION} trainer (CLI)")
    t = Trainer(cfg, progress=progress)
    result = t.run()
    print()
    print(result.get("message", result.get("status")))
    if result.get("model_path"):
        print(f"Model: {result['model_path']}")
    return 0 if result.get("status") in ("completed", "stopped") else 1


def run_gui() -> int:
    try:
        from trainer_gui.wizard import run_gui as _run
        return _run()
    except ImportError as e:
        print("PySide6 is required for the graphical trainer.", file=sys.stderr)
        print("Install with:  pip install PySide6", file=sys.stderr)
        print(f"Import error: {e}", file=sys.stderr)
        print("\nYou can still train from the command line:", file=sys.stderr)
        print("  python trainer.py --cli --library /path/to/music --epochs 5", file=sys.stderr)
        return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=f"LimeRescue {VERSION} trainer")
    ap.add_argument("--cli", action="store_true", help="command-line mode (no GUI)")
    ap.add_argument("--library", default="", help="music library folder (local)")
    ap.add_argument("--name", default="limerescue", help="model / run name")
    ap.add_argument("--model-root", default="", help="override model root directory")
    ap.add_argument("--base-model", default="", help="continue from this model id")
    ap.add_argument("--resume", default="", help="resume a previous run id")
    ap.add_argument("--preset", default="auto", choices=["auto", "gpu_performance", "gpu_low_memory",
                                                          "cpu_performance", "cpu_low_memory"])
    ap.add_argument("--device", default="", choices=["", "auto", "cuda", "cpu"])
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0, help="seconds of audio per song")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-songs", type=int, default=0)
    ap.add_argument("--model-size", default="", choices=["", "tiny", "small", "standard", "large"])
    ap.add_argument("--ftp-host", default="", help="FTP/FTPS host (instead of --library)")
    ap.add_argument("--ftp-port", type=int, default=21)
    ap.add_argument("--ftp-user", default="anonymous")
    ap.add_argument("--ftp-password", default="")
    ap.add_argument("--ftp-path", default="/", help="remote folder path")
    ap.add_argument("--ftp-tls", action="store_true", help="use explicit FTPS (TLS)")
    ap.add_argument("--ftp-max-files", type=int, default=0, help="limit files downloaded (0=all)")
    a = ap.parse_args(argv)
    if a.cli or a.library or a.resume or a.ftp_host:
        return run_cli(a)
    return run_gui()


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# LimeRescue environment diagnostic
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main():
    print("=== LimeRescue environment diagnostic ===\n")
    print(f"Python : {sys.version.split()[0]}  ({sys.executable})")
    try:
        import torch
        print(f"PyTorch: {torch.__version__}  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU   : {torch.cuda.get_device_name(0)}")
            print(f"  VRAM  : {torch.cuda.get_device_properties(0).total_memory // 2**20} MB")
    except ImportError:
        print("PyTorch: NOT INSTALLED")
    try:
        from lime_rescue.audio_processing import ffmpeg_version, find_binary
        print(f"FFmpeg : {ffmpeg_version()}")
        print(f"  path : {find_binary('ffmpeg')}")
    except Exception as e:
        print(f"FFmpeg : ERROR — {e}")
    try:
        from lime_rescue.codec_detection import detect_profiles, format_report
        statuses = detect_profiles()
        n = sum(1 for s in statuses if s.available and not s.approximate)
        print(f"Codecs : {n} real encoder profiles available")
        print(format_report(statuses))
    except Exception as e:
        print(f"Codecs : ERROR — {e}")
    try:
        from lime_rescue.model_architecture import build_model, count_params
        from lime_rescue.config import ModelConfig, AudioConfig
        for size in ("tiny", "small", "standard"):
            m = build_model(ModelConfig.from_size(size), AudioConfig())
            print(f"Model '{size}': {count_params(m)/1e6:.2f} M parameters")
    except Exception as e:
        print(f"Model  : ERROR — {e}")
    try:
        from lime_rescue.model_manager import ModelStore
        store = ModelStore()
        models = store.list_models()
        print(f"\nInstalled models: {len(models)}")
        for m in models:
            print(" ", m.one_line())
        print(f"Active: {store.active_id() or '(none)'}")
    except Exception as e:
        print(f"Models : ERROR — {e}")
    print("\nDone.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

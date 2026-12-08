# LimeRescue 1.0.0

**AI-powered audio restoration** for heavily compressed, low-bitrate, or downsampled music.

LimeRescue trains a real neural network on *your* music library. It learns to map artificially degraded audio (real codec encodes + resampling) back toward the clean original, then serves the model through a local web interface.

> This is a complete Version 1.0 release — not a prototype. Train, export, import, and restore end-to-end.

---

## Features

- **Real trainable network** (LimeNet spectral U-Net) with mixed-precision, gradient accumulation, EMA, and automatic CPU fallback
- **Codec-based degradation** via FFmpeg (MP3, AAC, Opus, Vorbis, WMA, AC-3, Speex, …) — never simulated EQ
- **Incremental training** with replay and anchor loss to limit catastrophic forgetting
- **Qt6 training wizard** + full CLI
- **Separate FastAPI web server** on port 8640 with drag-and-drop UI, rate limits, and FLAC download
- **Model packaging** (`.7z` Ultra / LZMA2) with safe import, integrity checks, and benchmark comparison
- **CPU and CUDA** support with performance presets for 6 GB VRAM and low-memory systems

---

## Requirements

| Component | Notes |
|-----------|--------|
| **Python** | 3.11 or 3.12 |
| **PyTorch** | 2.1+ (CUDA build recommended for GPU training) |
| **FFmpeg** | Must be on `PATH` (or place binaries in `ffmpeg/bin/`) |
| **PySide6** | For the graphical trainer |
| **FastAPI + uvicorn** | For the web server |
| **py7zr** | For model import/export |

```bash
pip install -r requirements.txt
```

**Windows users:** install [FFmpeg](https://ffmpeg.org/download.html) and ensure `ffmpeg.exe` / `ffprobe.exe` are on your PATH.

---

## Quick start

### 1. Train a model

**Graphical (recommended):**

```
start_trainer.bat
```

or

```bash
python trainer.py
```

Walk through the wizard: choose a **local folder** or an **FTP / FTPS server** (host, port, user, password, remote path, optional TLS) → configure presets → train.

**FTP behaviour (space-saving):** the remote tree is listed recursively. Each audio file is downloaded only when needed (probe or training), processed, then **deleted immediately**. Files are not kept on disk in bulk. Credentials are never written to disk.

**Command line (local library):**

```bash
python trainer.py --cli --library "D:\Music" --epochs 8 --preset gpu_performance
```

**Command line (FTP / FTPS):**

```bash
python trainer.py --cli --ftp-host 192.168.1.10 --ftp-user music --ftp-password secret --ftp-path /albums --ftp-tls --epochs 8
```

Useful flags: `--base-model <id>` (incremental), `--resume <run_id>`, `--max-songs 20`, `--device cpu`, `--ftp-max-files 50`.

### 2. Start the web server

```
start_server.bat
```

Open http://127.0.0.1:8640, upload a degraded file, download the restored 48 kHz 32-bit FLAC.

### 3. Export / import models

```
export_model.bat                  # package the active model
import_model.bat path\to\model.7z # safe import with comparison
```

---

## Project layout

```
LimeRescue/
├── lime_rescue/          # core library
│   ├── model_architecture.py
│   ├── training.py
│   ├── inference.py
│   ├── degradation.py
│   ├── dataset.py
│   ├── codec_detection.py
│   ├── packaging.py
│   └── …
├── trainer_gui/          # Qt6 wizard
├── web/static/           # web UI
├── server.py             # FastAPI server (port 8640)
├── trainer.py            # trainer entry (GUI + CLI)
├── import_model.py
├── export_model.py
├── start_*.bat           # Windows launchers
├── tests/
├── scripts/diagnose.py
├── model/                # created at runtime (releases, active, checkpoints)
├── cache/
└── logs/
```

---

## Training notes

- The network is a lightweight spectral U-Net (frequency axis is spatial; time is never downsampled). An untrained model is an exact identity.
- Degradation uses real FFmpeg encoders. Unavailable codecs are reported and never silently substituted.
- Validation uses held-out songs when the library is large enough.
- Checkpoints and previous model versions are never overwritten.
- Presets: `gpu_performance`, `gpu_low_memory`, `cpu_performance`, `cpu_low_memory`.

Target hardware: RTX 4050 6 GB (or similar) and Intel Core i7-era CPUs.

---

## Diagnostics & tests

```bash
python scripts/diagnose.py
python tests/test_core.py
```

---

## License

GPL-3.0-only. See `LICENSE`.

Copyright © 2026 clearact290

Models you train inherit the rights of the audio you trained on. Do not redistribute a model trained on music you are not entitled to use.

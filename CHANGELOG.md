# Changelog

## 1.0.0 — 2026-12-08

Initial complete release.

### Included

- LimeNet spectral U-Net (tiny / small / standard / large) with residual zero-init identity
- Full training pipeline: recursive library scan, real FFmpeg codec degradation, aligned pairs, mixed-precision, EMA, gradient accumulation, OOM recovery, checkpoints, resume, incremental training with replay + anchor loss
- **FTP / FTPS library source** — host, port, username, password, remote path, optional explicit TLS; each remote file is downloaded only when needed, used for training, then deleted (no bulk keep)
- Qt6 training wizard and CLI (`trainer.py`)
- Separate FastAPI web server on port 8640 with rate limiting, job queue, FLAC output
- Model store (versioned releases, active model, integrity checks)
- 7z model import / export with safe extraction and benchmark comparison
- Codec catalogue with real encoder probing (MP3, AAC, Opus, Vorbis, WMA, AC-3, Speex, DTS, RealAudio, …)
- Automated tests and environment diagnostic
- Windows BAT launchers, README, GPL-3.0-only license

### Known limitations of 1.0

- Restoration quality depends heavily on the size and diversity of the training library; a few synthetic songs only produce a toy model.
- Some legacy codecs (WMA Professional, RealAudio Cook, HE-AAC) require FFmpeg builds that include the corresponding non-free encoders.
- Web server processes one restoration at a time (serial GPU/CPU lock) to stay stable on 6 GB VRAM.
- SFTP (SSH) is not included in 1.0 — use FTP or FTPS. SFTP can be added in a later release.

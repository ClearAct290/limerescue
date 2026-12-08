# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Central configuration: version constants, paths, presets and config dataclasses."""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

VERSION = "1.0.0"
ARCH_NAME = "limenet-spectral-unet"
ARCH_VERSION = 1            # bump when the network layout changes incompatibly
MODEL_FORMAT_VERSION = 1    # bump when the model folder layout changes
LOSS_VERSION = 1            # bump when RestorationLoss changes (validation numbers are only comparable within a version)
SAMPLE_RATE = 48000
COPYRIGHT = "Copyright © 2026 clearact290"
LICENSE_ID = "GPL-3.0-only"
DEFAULT_PORT = 8640
MODEL_FILES = ("model.pt", "config.json", "metadata.json")


# --------------------------------------------------------------------------- paths
def app_dir() -> Path:
    """Directory that contains the LimeRescue source (where bundled ffmpeg/ would live)."""
    return Path(__file__).resolve().parent.parent


def project_root() -> Path:
    """Data root (model/, logs/, cache/).  Override with $LIMERESCUE_HOME."""
    env = os.environ.get("LIMERESCUE_HOME")
    return Path(env).resolve() if env else app_dir()


@dataclass
class Paths:
    root: Path

    @property
    def model(self) -> Path: return self.root / "model"
    @property
    def active(self) -> Path: return self.model / "active"
    @property
    def checkpoints(self) -> Path: return self.model / "checkpoints"
    @property
    def releases(self) -> Path: return self.model / "releases"
    @property
    def metadata(self) -> Path: return self.model / "metadata"
    @property
    def logs(self) -> Path: return self.root / "logs"
    @property
    def cache(self) -> Path:
        env = os.environ.get("LIMERESCUE_CACHE")
        return Path(env).resolve() if env else self.root / "cache"
    @property
    def temp(self) -> Path:
        env = os.environ.get("LIMERESCUE_TEMP")
        return Path(env).resolve() if env else self.cache / "tmp"

    def ensure(self) -> "Paths":
        for p in (self.active, self.checkpoints, self.releases, self.metadata, self.logs, self.cache):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(root: Optional[os.PathLike] = None, ensure: bool = True) -> Paths:
    p = Paths(Path(root).resolve() if root else project_root())
    return p.ensure() if ensure else p


# --------------------------------------------------------------------------- audio / model
@dataclass
class AudioConfig:
    sample_rate: int = SAMPLE_RATE
    n_fft: int = 1024
    hop: int = 256
    compress: float = 0.3          # power-law magnitude compression used inside the network
    target_rms_db: float = -24.0   # level the network expects its input at (see inference / dataset)

    def to_dict(self) -> Dict[str, Any]: return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AudioConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


MODEL_SIZES: Dict[str, Dict[str, Any]] = {
    "tiny":     dict(base_channels=6,  bottleneck_channels=32,  dilations=(1, 2)),            # tests only
    "small":    dict(base_channels=16, bottleneck_channels=128, dilations=(1, 2, 4, 8)),      # CPU
    "standard": dict(base_channels=24, bottleneck_channels=192, dilations=(1, 2, 4, 8, 16)),  # GPU default
    "large":    dict(base_channels=32, bottleneck_channels=256, dilations=(1, 2, 4, 8, 16)),
}


@dataclass
class ModelConfig:
    arch: str = ARCH_NAME
    arch_version: int = ARCH_VERSION
    size: str = "standard"
    base_channels: int = 24
    bottleneck_channels: int = 192
    dilations: tuple = (1, 2, 4, 8, 16)

    @classmethod
    def from_size(cls, size: str) -> "ModelConfig":
        if size not in MODEL_SIZES:
            raise ValueError(f"Unknown model size '{size}'. Choose from {sorted(MODEL_SIZES)}")
        return cls(size=size, **MODEL_SIZES[size])

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self); d["dilations"] = list(self.dilations); return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "dilations" in d: d["dilations"] = tuple(d["dilations"])
        return cls(**d)


# --------------------------------------------------------------------------- training
@dataclass
class TrainConfig:
    # library / output
    library_dir: str = ""
    run_name: str = "limerescue"
    model_root: str = ""            # "" = <project>/model ; otherwise a folder that holds active/ releases/ ...
    model_size: str = "standard"
    base_model: str = ""            # model id / folder to continue from (incremental training)
    resume_run: str = ""            # run id whose latest checkpoint should be resumed
    # optional FTP / FTPS source (downloaded into cache before scanning)
    ftp_host: str = ""
    ftp_port: int = 21
    ftp_user: str = "anonymous"
    ftp_password: str = ""
    ftp_remote_path: str = "/"
    ftp_use_tls: bool = False       # explicit FTPS
    ftp_passive: bool = True
    ftp_max_files: int = 0          # 0 = no limit
    # hardware
    device: str = "auto"            # auto | cuda | cpu
    preset: str = "auto"
    amp: bool = True
    grad_checkpoint: bool = False
    micro_batch: int = 8
    accum_steps: int = 2
    num_threads: int = 0
    # data
    seconds_per_song: float = 100.0
    segment_seconds: float = 6.0
    crop_seconds: float = 2.0
    variants_per_song: int = 5
    block_songs: int = 24
    gen_workers: int = 2
    profiles: Optional[List[str]] = None   # None = every available (non-approximate) profile
    allow_approximate: bool = False
    bitrate_min: float = 24.0
    bitrate_max: float = 80.0
    sample_rates: List[int] = field(default_factory=lambda: [0, 22050, 8000])   # 0 = native
    sample_rate_weights: List[float] = field(default_factory=lambda: [0.55, 0.25, 0.20])
    p_clean: float = 0.06
    p_resample_only: float = 0.12
    val_fraction: float = 0.05
    max_val_songs: int = 16
    val_segments_per_song: int = 2
    val_segment_seconds: float = 3.0
    max_songs: int = 0              # 0 = no limit (use a small number for quick trials)
    # optimisation
    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    warmup_steps: int = 200
    # incremental training / forgetting protection
    replay_ratio: float = 0.4
    incremental_lr_scale: float = 0.5
    anchor_weight: float = 0.25        # learning-without-forgetting term against the base model's output
    auto_activate: str = "if_better"   # always | if_better | never
    # checkpoints
    checkpoint_every_steps: int = 500
    keep_checkpoints: int = 3
    seed: int = 1234
    max_steps: int = 0              # 0 = unlimited (hard stop used by tests)
    cache_dir: str = ""             # "" = <project>/cache/train

    def to_dict(self) -> Dict[str, Any]: return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


PRESETS: Dict[str, Dict[str, Any]] = {
    "gpu_performance": dict(device="cuda", amp=True, grad_checkpoint=False, micro_batch=8, accum_steps=2,
                            crop_seconds=2.0, model_size="standard", gen_workers=4, block_songs=20),
    "gpu_low_memory":  dict(device="cuda", amp=True, grad_checkpoint=True, micro_batch=4, accum_steps=4,
                            crop_seconds=1.5, model_size="standard", gen_workers=2, block_songs=16),
    "cpu_performance": dict(device="cpu", amp=False, grad_checkpoint=False, micro_batch=4, accum_steps=4,
                            crop_seconds=1.0, model_size="small", gen_workers=2, block_songs=16),
    "cpu_low_memory":  dict(device="cpu", amp=False, grad_checkpoint=True, micro_batch=2, accum_steps=8,
                            crop_seconds=0.75, model_size="small", gen_workers=1, block_songs=8),
}
PRESET_LABELS = {
    "gpu_performance": "GPU performance (NVIDIA, 6 GB+ VRAM)",
    "gpu_low_memory": "GPU low-memory (NVIDIA, 4 GB VRAM or shared)",
    "cpu_performance": "CPU performance (8 GB+ RAM)",
    "cpu_low_memory": "CPU low-memory",
}


def apply_preset(cfg: TrainConfig, name: str) -> TrainConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Choose from {sorted(PRESETS)}")
    for k, v in PRESETS[name].items():
        setattr(cfg, k, v)
    cfg.preset = name
    return cfg


def detect_hardware() -> Dict[str, Any]:
    info: Dict[str, Any] = dict(cuda=False, gpu_name=None, vram_mb=0, cpu_count=os.cpu_count() or 1,
                                ram_mb=0, torch=None, cuda_version=None)
    try:
        import psutil
        info["ram_mb"] = int(psutil.virtual_memory().total / 2**20)
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(cuda=True, gpu_name=props.name, vram_mb=int(props.total_memory / 2**20))
    except Exception:
        pass
    return info


def recommend_preset(hw: Optional[Dict[str, Any]] = None) -> str:
    hw = hw or detect_hardware()
    if hw.get("cuda"):
        return "gpu_performance" if hw.get("vram_mb", 0) >= 5000 else "gpu_low_memory"
    return "cpu_performance" if hw.get("ram_mb", 0) >= 7000 or hw.get("ram_mb", 0) == 0 else "cpu_low_memory"


# --------------------------------------------------------------------------- server
@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = DEFAULT_PORT
    max_upload_seconds: float = 300.0       # 5 minutes
    max_upload_mb: int = 400
    max_channels: int = 8
    rate_limit_songs: int = 5
    rate_limit_window_s: int = 120
    cooldown_s: int = 45 * 60
    abuse_limit: int = 30                   # raw upload attempts (valid or not) per window, per client
    job_ttl_s: int = 600                    # finished downloads are removed after this
    max_queue: int = 6
    trust_proxy: bool = False               # honour X-Forwarded-For (only behind your own reverse proxy)
    decode_timeout_s: int = 180
    model: str = ""                         # model id/folder override ("" = active model)
    device: str = "auto"

    @classmethod
    def from_env(cls) -> "ServerConfig":
        c = cls()
        env = os.environ.get
        c.host = env("LIMERESCUE_HOST", c.host)
        c.port = int(env("LIMERESCUE_PORT", c.port))
        c.trust_proxy = env("LIMERESCUE_TRUST_PROXY", "0") in ("1", "true", "yes")
        c.model = env("LIMERESCUE_MODEL", c.model)
        c.device = env("LIMERESCUE_DEVICE", c.device)
        return c

# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""LimeNet: a lightweight spectral U-Net for audio restoration and bandwidth extension.

Pipeline (all inside one ``nn.Module`` so a single state dict describes the whole restorer)::

    waveform [B,2,T] --STFT--> complex spectrogram --power-law compression (|X|^0.3)-->
    real/imag feature maps [B,4,F=512,N] --U-Net--> complex residual --> + input --> decompress --iSTFT--> waveform

* Frequency is the *spatial* axis that gets down/up-sampled (512 -> 32 bins); time is never
  down-sampled, so any clip length works and chunked inference has a small, known receptive field.
* At the bottleneck the whole (channel x frequency) vector of every frame is mixed by a 1x1 convolution,
  which gives the network the global spectral context that bandwidth extension needs, followed by
  dilated temporal convolutions for musical context.
* The network predicts a *residual* and its output layer is zero-initialised, so an untrained model is an
  exact identity: it cannot damage audio it has not learned to improve.
* There is no normalisation layer.  Residual blocks use learnable branch scales instead, which keeps
  training stable with the very small batches that fit on a 6 GB GPU and makes outputs independent of
  batch composition.
* Both stereo channels are processed jointly (stereo-aware).  Mono material is fed as dual-mono.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import AudioConfig, ModelConfig

_EPS = 1e-12


class ResBlock2d(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.scale = nn.Parameter(torch.full((1, c, 1, 1), 0.3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.c2(F.silu(self.c1(F.silu(x))))
        return x + self.scale * y


class TCNBlock(nn.Module):
    """Dilated temporal convolution block operating on [B, C, N]."""

    def __init__(self, c: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation)
        self.pw = nn.Conv1d(c, c, 1)
        self.scale = nn.Parameter(torch.full((1, c, 1), 0.3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.pw(F.silu(self.conv(F.silu(x))))


class LimeNet(nn.Module):
    """Feature-domain U-Net: [B, 4, F, N] -> residual of the same shape."""

    LEVELS = 4

    def __init__(self, cfg: ModelConfig, n_freq: int = 512, in_ch: int = 4):
        super().__init__()
        if n_freq % (2 ** self.LEVELS):
            raise ValueError("n_freq must be divisible by 16")
        b = cfg.base_channels
        self.chs = [b, 2 * b, 3 * b, 4 * b, 4 * b]
        self.f_bottom = n_freq >> self.LEVELS
        self.grad_ckpt = False
        self.stem = nn.Conv2d(in_ch, self.chs[0], 3, padding=1)
        self.enc = nn.ModuleList(ResBlock2d(self.chs[i]) for i in range(self.LEVELS))
        self.down = nn.ModuleList(nn.Conv2d(self.chs[i], self.chs[i + 1], 3, stride=(2, 1), padding=1)
                                  for i in range(self.LEVELS))
        flat = self.chs[-1] * self.f_bottom
        self.to_bn = nn.Conv1d(flat, cfg.bottleneck_channels, 1)
        self.tcn = nn.Sequential(*[TCNBlock(cfg.bottleneck_channels, d) for d in cfg.dilations])
        self.from_bn = nn.Conv1d(cfg.bottleneck_channels, flat, 1)
        self.up = nn.ModuleList(nn.Conv2d(self.chs[i + 1], self.chs[i], 3, padding=1) for i in range(self.LEVELS))
        self.dec = nn.ModuleList(ResBlock2d(self.chs[i]) for i in range(self.LEVELS))
        self.head = nn.Conv2d(self.chs[0], in_ch, 3, padding=1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)      # untrained model == identity

    def _run(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.grad_ckpt and self.training and x.requires_grad:
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        skips = []
        for i in range(self.LEVELS):
            h = self._run(self.enc[i], h)
            skips.append(h)
            h = self.down[i](h)
        b, c, f, n = h.shape
        z = self.from_bn(self.tcn(self.to_bn(h.reshape(b, c * f, n))))
        h = h + z.reshape(b, c, f, n)
        for i in reversed(range(self.LEVELS)):
            h = self.up[i](F.interpolate(h, scale_factor=(2, 1), mode="nearest")) + skips[i]
            h = self._run(self.dec[i], h)
        return self.head(F.silu(h))


class LimeRestorer(nn.Module):
    """Waveform-in / waveform-out restorer (48 kHz stereo)."""

    def __init__(self, cfg: ModelConfig, audio: AudioConfig):
        super().__init__()
        self.cfg, self.audio = cfg, audio
        self.n_fft, self.hop, self.c = audio.n_fft, audio.hop, audio.compress
        self.n_freq = audio.n_fft // 2
        self.net = LimeNet(cfg, n_freq=self.n_freq)
        self.register_buffer("window", torch.hann_window(audio.n_fft), persistent=False)

    def set_grad_checkpoint(self, on: bool) -> None:
        self.net.grad_ckpt = bool(on)

    # -- spectral helpers (always float32) ------------------------------------------------------
    def stft(self, wave: torch.Tensor) -> torch.Tensor:
        b, ch, t = wave.shape
        X = torch.stft(wave.reshape(b * ch, t), self.n_fft, self.hop, window=self.window.to(wave.device),
                       return_complex=True, center=True)
        return X.reshape(b, ch, X.shape[-2], X.shape[-1])

    def istft(self, X: torch.Tensor, length: int) -> torch.Tensor:
        b, ch, f, n = X.shape
        y = torch.istft(X.reshape(b * ch, f, n), self.n_fft, self.hop, window=self.window.to(X.device),
                        center=True, length=length)
        return y.reshape(b, ch, length)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.dim() != 3 or wave.shape[1] != 2:
            raise ValueError("expected [batch, 2, samples]")
        t = wave.shape[-1]
        dev = wave.device.type
        with torch.autocast(device_type=dev, enabled=False):
            X = self.stft(wave.float())                                        # [B,2,F+1,N]
            mag = torch.sqrt(X.real ** 2 + X.imag ** 2 + _EPS)
            Xc = X * mag.pow(self.c - 1.0)
            feats = torch.cat([Xc.real[:, :, : self.n_freq], Xc.imag[:, :, : self.n_freq]], dim=1)   # [B,4,F,N]
        res = self.net(feats)
        with torch.autocast(device_type=dev, enabled=False):
            res = res.float()
            re = feats[:, :2] + res[:, :2]
            im = feats[:, 2:] + res[:, 2:]
            Yc = torch.complex(re, im)
            Yc = torch.cat([Yc, Xc[:, :, self.n_freq:]], dim=2)                # Nyquist bin passes through
            ymag = torch.sqrt(Yc.real ** 2 + Yc.imag ** 2 + _EPS)
            Y = Yc * ymag.pow(1.0 / self.c - 1.0)
            return self.istft(Y, t)


def build_model(cfg: ModelConfig, audio: AudioConfig) -> LimeRestorer:
    if cfg.arch != "limenet-spectral-unet":
        raise ValueError(f"Unsupported architecture '{cfg.arch}'")
    return LimeRestorer(cfg, audio)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def receptive_field_seconds(cfg: ModelConfig, audio: AudioConfig) -> float:
    """Conservative one-sided temporal receptive field (used to size inference overlap)."""
    frames = 1 + 4 * 3 + sum(cfg.dilations) + 4 * 3 + 1
    return (frames * audio.hop + audio.n_fft) / audio.sample_rate


def state_dict_fp16(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
            for k, v in model.state_dict().items()}


def load_state_dict_any(model: nn.Module, sd: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)

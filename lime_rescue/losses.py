# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Training / validation objective for audio restoration.

Combination of (all computed in float32):

* relative waveform L1 (phase-accurate reconstruction),
* multi-resolution STFT loss: spectral convergence + frequency-weighted log-magnitude L1 +
  compressed-magnitude L1 (512/1024/2048-point windows),
* a log-mel L1 term as the perceptual / feature-based component.

Frequency weighting emphasises detail above ~4 kHz, where codecs and low sampling rates remove most
information, without ignoring the low end.  Log terms use a small absolute floor so digital silence is
not over-penalised.  ``LOSS_VERSION`` (config.py) must be bumped whenever this changes, because
validation numbers are only comparable between models evaluated with the same loss.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn

from .config import SAMPLE_RATE

WEIGHTS = dict(wave=1.0, sc=1.0, logmag=0.5, cmag=5.0, mel=1.0)


def _mel_fbank(n_freqs: int, sr: int, n_mels: int, f_min: float = 20.0) -> torch.Tensor:
    try:
        import torchaudio.functional as AF
        return AF.melscale_fbanks(n_freqs, f_min, sr / 2.0, n_mels, sr, norm="slaney", mel_scale="slaney")
    except Exception:                                                     # pragma: no cover - fallback path
        def hz2mel(f): return 2595.0 * torch.log10(1.0 + torch.as_tensor(f, dtype=torch.float64) / 700.0)
        def mel2hz(m): return 700.0 * (10 ** (m / 2595.0) - 1.0)
        pts = mel2hz(torch.linspace(float(hz2mel(f_min)), float(hz2mel(sr / 2.0)), n_mels + 2, dtype=torch.float64))
        freqs = torch.linspace(0, sr / 2.0, n_freqs, dtype=torch.float64)
        fb = torch.zeros(n_freqs, n_mels, dtype=torch.float64)
        for m in range(n_mels):
            lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
            up = (freqs - lo) / (c - lo); dn = (hi - freqs) / (hi - c)
            fb[:, m] = torch.clamp(torch.minimum(up, dn), min=0) * (2.0 / (hi - lo))
        return fb.float()


class RestorationLoss(nn.Module):
    def __init__(self, sr: int = SAMPLE_RATE, ffts: Sequence[int] = (512, 1024, 2048), n_mels: int = 96):
        super().__init__()
        self.sr, self.ffts = sr, tuple(ffts)
        for n in self.ffts:
            w = torch.hann_window(n)
            self.register_buffer(f"win{n}", w, persistent=False)
            f = torch.linspace(0, sr / 2, n // 2 + 1)
            self.register_buffer(f"fw{n}", (1.0 + torch.sigmoid((f - 4000.0) / 1500.0)).view(1, -1, 1), persistent=False)
            self.register_buffer(f"norm{n}", torch.sqrt((w ** 2).sum()), persistent=False)
        self.register_buffer("mel", _mel_fbank(1024 // 2 + 1, sr, n_mels), persistent=False)

    def _mag(self, x: torch.Tensor, n: int) -> torch.Tensor:
        X = torch.stft(x, n, n // 4, window=getattr(self, f"win{n}"), return_complex=True, center=True)
        return torch.sqrt(X.real ** 2 + X.imag ** 2 + 1e-12) / getattr(self, f"norm{n}")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred, target = pred.float(), target.float()
        b, c, t = pred.shape
        p, y = pred.reshape(b * c, t), target.reshape(b * c, t)
        wave = (p - y).abs().mean() / (y.abs().mean() + 1e-4)
        sc = logm = cm = 0.0
        mel_p = mel_y = None
        for n in self.ffts:
            Mp, My = self._mag(p, n), self._mag(y, n)
            fw = getattr(self, f"fw{n}")
            sc = sc + (torch.linalg.vector_norm(My - Mp, dim=(1, 2)) / (torch.linalg.vector_norm(My, dim=(1, 2)) + 1e-6)).mean()
            logm = logm + (fw * (torch.log(Mp + 1e-5) - torch.log(My + 1e-5)).abs()).mean()
            cm = cm + (fw * (Mp.pow(0.3) - My.pow(0.3)).abs()).mean()
            if n == 1024:
                mel_p, mel_y = Mp, My
        k = float(len(self.ffts))
        sc, logm, cm = sc / k, logm / k, cm / k
        mp = torch.log(torch.einsum("bft,fm->bmt", mel_p, self.mel) + 1e-5)
        my = torch.log(torch.einsum("bft,fm->bmt", mel_y, self.mel) + 1e-5)
        mel = (mp - my).abs().mean()
        w = WEIGHTS
        total = w["wave"] * wave + w["sc"] * sc + w["logmag"] * logm + w["cmag"] * cm + w["mel"] * mel
        parts = dict(wave=float(wave.detach()), sc=float(sc.detach()), logmag=float(logm.detach()),
                     cmag=float(cm.detach()), mel=float(mel.detach()))
        return total, parts

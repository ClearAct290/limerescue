# LimeRescue core tests (run with: python -m pytest tests/ -q  or  python tests/test_core.py)
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lime_rescue.config import AudioConfig, ModelConfig, TrainConfig, SAMPLE_RATE
from lime_rescue.model_architecture import build_model, count_params, state_dict_fp16, load_state_dict_any
from lime_rescue.losses import RestorationLoss
from lime_rescue.synthetic import synth_music, make_library
from lime_rescue.audio_processing import encode_flac, decode_audio, estimate_delay, band_correlation
from lime_rescue.inference import Restorer
from lime_rescue.model_manager import write_model_dir, validate_model_dir, load_model, ModelStore
from lime_rescue.degradation import VariantSpec, render_variant, VariantPlanner
from lime_rescue.codec_detection import detect_profiles, available_profiles


def test_model_forward():
    cfg = ModelConfig.from_size("tiny")
    audio = AudioConfig()
    m = build_model(cfg, audio)
    x = torch.randn(2, 2, 8192)
    y = m(x)
    assert y.shape == x.shape
    # untrained model is near-identity (zero-init residual)
    assert (y - x).abs().mean() < 0.15


def test_loss():
    loss_fn = RestorationLoss()
    p = torch.randn(2, 2, 4096)
    t = p + 0.01 * torch.randn_like(p)
    total, parts = loss_fn(p, t)
    assert total.ndim == 0 and total.item() > 0
    assert "wave" in parts and "mel" in parts


def test_synth_and_flac_roundtrip():
    audio = synth_music(3.0, seed=42)
    assert audio.shape[0] == 2 and audio.shape[1] == 3 * SAMPLE_RATE
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.flac"
        encode_flac(p, audio, SAMPLE_RATE, 32)
        back = decode_audio(p, SAMPLE_RATE, 2)
        assert back.shape[1] > SAMPLE_RATE * 2.5
        corr = band_correlation(audio[:, :back.shape[1]], back, SAMPLE_RATE)
        assert corr > 0.95


def test_model_save_load():
    cfg = ModelConfig.from_size("tiny")
    audio = AudioConfig()
    m = build_model(cfg, audio)
    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "m1"
        meta = dict(model_id="test-v1", model_version=1, created_utc="2026-01-01T00:00:00Z")
        write_model_dir(dest, m, meta, songs_seen=["s1"])
        rep = validate_model_dir(dest, deep=True)
        assert rep.ok, rep.errors
        m2, meta2 = load_model(dest, "cpu")
        assert meta2["model_id"] == "test-v1"
        x = torch.randn(1, 2, 4096)
        with torch.no_grad():
            assert torch.allclose(m(x), m2(x), atol=1e-4)


def test_inference_restorer():
    cfg = ModelConfig.from_size("tiny")
    audio = AudioConfig()
    m = build_model(cfg, audio)
    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "m1"
        write_model_dir(dest, m, dict(model_id="inf-v1", model_version=1, created_utc="2026-01-01T00:00:00Z"))
        r = Restorer(dest, "cpu")
        wave = synth_music(2.0, seed=7)
        out = r.restore(wave)
        assert out.shape == wave.shape
        assert np.isfinite(out).all()


def test_codec_detection():
    statuses = detect_profiles()
    assert len(statuses) > 5
    # at least mp3 or aac or vorbis should usually be present
    avail = available_profiles(statuses)
    print(f"  available codecs: {[p.id for p in avail]}")


def test_degradation_resample():
    pieces = [synth_music(1.5, seed=1)[:, : int(1.5 * SAMPLE_RATE) + 2 * int(0.35 * SAMPLE_RATE)]]
    margin = int(0.35 * SAMPLE_RATE)
    res = render_variant(pieces, margin, VariantSpec("resample", target_rate=8000), 44100)
    assert res.status == "ok"
    assert res.pairs[0] is not None
    c, d = res.pairs[0]
    assert c.shape == d.shape


def test_library_scan():
    from lime_rescue.dataset import scan_library
    with tempfile.TemporaryDirectory() as td:
        make_library(Path(td), n_songs=3, seconds=5.0, seed=3)
        scan = scan_library(td, cache_dir=Path(td) / "cache", workers=2)
        assert len(scan.songs) >= 3
        assert scan.audio_seconds > 10


def run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        name = fn.__name__
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as e:
            failed += 1
            print(f"  FAIL  {name}: {e}")
            import traceback
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_all())

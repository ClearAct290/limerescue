# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Codec profile catalogue and FFmpeg encoder detection.

Every profile is a *real* encode with the named encoder.  Profiles whose encoder is missing
(or fails a real encode/decode round trip) are reported as unavailable with a reason; they are
never silently replaced by another codec.  Optional "approximate" profiles are clearly labelled
and are off by default.
"""
from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .audio_processing import _NOWIN, ffmpeg_version, find_binary
from .config import get_paths
from .logging_config import get_logger
from .storage import atomic_write_json, read_json

log = get_logger("codecs")

# valid bitrate tables (kbps) for encoders that only accept discrete rates
_L3_MPEG1 = {32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320}
_L3_MPEG2 = {8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160}
_L3_MPEG25 = {8, 16, 24, 32, 40, 48, 56, 64}
_L2_MPEG1_STEREO = {64, 96, 112, 128, 160, 192, 224, 256, 320, 384}
_AC3 = {32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640}
_DTS_MIN = {32000: 192, 44100: 256, 48000: 320}   # measured limits of FFmpeg's DCA encoder (stereo)

FAMILY_WEIGHTS = {"MP3": 2.0, "AAC": 1.5, "WMA": 1.5, "Vorbis": 1.0, "Opus": 1.0, "AC-3": 0.7,
                  "MPEG Layer II": 0.6, "DTS": 0.5, "Speex": 0.5, "RealAudio": 0.5,
                  "RealAudio (approximation)": 0.4}


@dataclass(frozen=True)
class CodecProfile:
    id: str
    family: str
    label: str
    encoder: str
    container: str
    ladder: Tuple[Tuple[float, float], ...]      # (setting, nominal kbps)
    mode: str = "bitrate"                        # bitrate | quality | fixed
    extra: Tuple[str, ...] = ()
    strict: bool = False
    channels: int = 2                            # 1 = mono-only codec
    codec_rates: Tuple[int, ...] = ()            # supported sample rates (empty = any)
    fixed_rate: int = 0
    approximate: bool = False
    description: str = ""

    # -- sample-rate planning ------------------------------------------------
    def rate_plan(self, target_rate: int, native_rate: int) -> Tuple[int, int]:
        """Return (degrade_rate, codec_rate).  ``target_rate`` 0 means the source's native rate."""
        if self.fixed_rate:
            return self.fixed_rate, self.fixed_rate
        want = target_rate or native_rate
        if not self.codec_rates or want in self.codec_rates:
            return want, want
        above = [r for r in self.codec_rates if r >= want]
        return want, (min(above) if above else max(self.codec_rates))

    # -- bitrate validity ------------------------------------------------------
    def valid_at(self, codec_rate: int, kbps: float) -> bool:
        k = int(round(kbps))
        if self.id in ("mp3_cbr", "mp3_abr"):
            table = _L3_MPEG1 if codec_rate >= 32000 else (_L3_MPEG2 if codec_rate > 12000 else _L3_MPEG25)
            return k in table
        if self.id == "mp2":
            if self.channels == 1: return True
            return k in (_L2_MPEG1_STEREO if codec_rate >= 32000 else _L3_MPEG2)
        if self.id == "ac3":
            return k in _AC3
        if self.id == "dts":
            return k >= _DTS_MIN.get(codec_rate, 192)
        if self.id == "vorbis_abr":
            return k >= (45 if codec_rate > 24000 else 24)
        return True

    def bitrate_options(self, codec_rate: int, lo: float, hi: float) -> List[Tuple[float, float, bool]]:
        """Ladder entries usable at ``codec_rate``: [(setting, nominal_kbps, out_of_range)].

        Entries inside [lo, hi] are preferred; if none exist the valid entry closest to the range
        is returned and flagged ``out_of_range`` (e.g. DTS, whose FFmpeg encoder cannot go below
        192 kbps, or the fixed 14.4 kbps RealAudio 1.0 rate).
        """
        valid = [(s, n) for s, n in self.ladder if self.mode != "bitrate" or self.valid_at(codec_rate, n)]
        inside = [(s, n, False) for s, n in valid if lo - 1e-6 <= n <= hi + 1e-6]
        if inside or not valid:
            return inside
        mid = (lo + hi) / 2
        s, n = min(valid, key=lambda sn: abs(sn[1] - mid))
        return [(s, n, True)]

    def encoder_args(self, setting: float) -> List[str]:
        a = ["-c:a", self.encoder]
        if self.strict: a = ["-strict", "-2"] + a
        if self.mode == "bitrate": a += ["-b:a", str(int(round(setting * 1000)))]
        elif self.mode == "quality": a += ["-q:a", f"{setting:g}"]
        return a + list(self.extra)


def _b(*kbps: float) -> Tuple[Tuple[float, float], ...]:
    return tuple((float(k), float(k)) for k in kbps)


CATALOG: Tuple[CodecProfile, ...] = (
    # WMA ------------------------------------------------------------------------------------
    CodecProfile("wma_v1", "WMA", "WMA Standard v1 (wmav1)", "wmav1", "asf", _b(32, 48, 64, 80),
                 description="Windows Media Audio 1 (legacy WMA)"),
    CodecProfile("wma_v2", "WMA", "WMA Standard v2 (wmav2)", "wmav2", "asf", _b(32, 48, 64, 80),
                 description="Windows Media Audio 2 (the common WMA variant)"),
    CodecProfile("wma_pro", "WMA", "WMA Professional (wmapro)", "wmapro", "asf", _b(64, 80),
                 description="No FFmpeg encoder exists for WMA Professional (decode only)"),
    # Ogg Vorbis -----------------------------------------------------------------------------
    CodecProfile("vorbis_abr", "Vorbis", "Ogg Vorbis, managed bitrate (libvorbis)", "libvorbis", "ogg",
                 _b(32, 48, 64, 80), description="libvorbis with -b:a"),
    CodecProfile("vorbis_vbr", "Vorbis", "Ogg Vorbis, quality VBR (libvorbis)", "libvorbis", "ogg",
                 ((0.0, 64.0), (0.5, 73.0), (1.0, 82.0)), mode="quality",
                 description="libvorbis -q:a 0..1 (nominal bitrates are typical values; the real bitrate is measured)"),
    # Opus -----------------------------------------------------------------------------------
    CodecProfile("opus_vbr", "Opus", "Opus VBR (libopus)", "libopus", "ogg", _b(24, 32, 48, 64, 80),
                 extra=("-application", "audio", "-vbr", "on"), codec_rates=(8000, 12000, 16000, 24000, 48000)),
    CodecProfile("opus_cbr", "Opus", "Opus CBR (libopus)", "libopus", "ogg", _b(24, 32, 48, 64, 80),
                 extra=("-application", "audio", "-vbr", "off"), codec_rates=(8000, 12000, 16000, 24000, 48000)),
    # Speex (speech codec, mono) -------------------------------------------------------------
    CodecProfile("speex_nb", "Speex", "Speex narrowband 8 kHz (libspeex)", "libspeex", "ogg",
                 _b(8, 15, 24.6), channels=1, fixed_rate=8000,
                 description="Speech codec; mono. Reference is the mono downmix."),
    CodecProfile("speex_wb", "Speex", "Speex wideband 16 kHz (libspeex)", "libspeex", "ogg",
                 _b(16.8, 23.8, 34.2), channels=1, fixed_rate=16000,
                 description="Speech codec; mono. Reference is the mono downmix."),
    # MP3 (MPEG-1/2/2.5 Layer III) ------------------------------------------------------------
    CodecProfile("mp3_cbr", "MP3", "MP3 Layer III CBR (libmp3lame)", "libmp3lame", "mp3",
                 _b(24, 32, 40, 48, 56, 64, 80),
                 description="MPEG-1 Layer III at 32/44.1/48 kHz, MPEG-2/2.5 at lower rates"),
    CodecProfile("mp3_abr", "MP3", "MP3 Layer III ABR (libmp3lame)", "libmp3lame", "mp3", _b(32, 48, 64, 80),
                 extra=("-abr", "1")),
    CodecProfile("mp3_vbr", "MP3", "MP3 Layer III VBR (libmp3lame)", "libmp3lame", "mp3",
                 ((9.0, 65.0), (8.0, 85.0), (7.0, 100.0)), mode="quality",
                 description="LAME -V9/-V8/-V7 (nominal bitrates are typical values; the real bitrate is measured)"),
    # MPEG audio Layer II ---------------------------------------------------------------------
    CodecProfile("mp2", "MPEG Layer II", "MPEG-1/2 Layer II (mp2)", "mp2", "mp2", _b(48, 64, 80, 96),
                 codec_rates=(16000, 22050, 24000, 32000, 44100, 48000)),
    # AAC -------------------------------------------------------------------------------------
    CodecProfile("aac_lc", "AAC", "AAC-LC (FFmpeg native aac)", "aac", "adts", _b(24, 32, 48, 64, 80)),
    CodecProfile("aac_he_v1", "AAC", "HE-AAC v1 (libfdk_aac)", "libfdk_aac", "adts", _b(24, 32, 48, 64),
                 extra=("-profile:a", "aac_he"), description="Needs an FFmpeg build with libfdk_aac (non-free)"),
    CodecProfile("aac_he_v2", "AAC", "HE-AAC v2 (libfdk_aac)", "libfdk_aac", "adts", _b(24, 32),
                 extra=("-profile:a", "aac_he_v2"), description="Needs an FFmpeg build with libfdk_aac (non-free)"),
    # AC-3 ------------------------------------------------------------------------------------
    CodecProfile("ac3", "AC-3", "Dolby Digital AC-3 (ac3)", "ac3", "ac3", _b(48, 64, 80, 96),
                 codec_rates=(32000, 44100, 48000)),
    # DTS -------------------------------------------------------------------------------------
    CodecProfile("dts", "DTS", "DTS Coherent Acoustics (dca, experimental)", "dca", "dts",
                 _b(192, 256, 320), strict=True, codec_rates=(32000, 44100, 48000),
                 description="FFmpeg's DCA encoder cannot go below 192 kbps (32 kHz) / 256 (44.1) / 320 (48)"),
    # RealAudio -------------------------------------------------------------------------------
    CodecProfile("ra_144", "RealAudio", "RealAudio 1.0 / 14.4 kbps (real_144)", "real_144", "rm",
                 ((0.0, 14.4),), mode="fixed", channels=1, fixed_rate=8000,
                 description="Real encoder; mono 8 kHz speech codec"),
    CodecProfile("ra_288", "RealAudio", "RealAudio 2.0 / 28.8 kbps (ra_288)", "ra_288", "rm", ((0.0, 28.8),),
                 mode="fixed", channels=1, fixed_rate=8000, description="FFmpeg has a decoder only"),
    CodecProfile("ra_cook", "RealAudio", "RealAudio G2 / RA8 (cook)", "cook", "rm", _b(32, 64),
                 description="FFmpeg has a decoder only"),
    # clearly labelled approximations (never real encodes of the named codec) -------------------
    CodecProfile("approx_ra_288_g726", "RealAudio (approximation)",
                 "APPROXIMATION of RealAudio 2.0: G.726 ADPCM 32 kbps, 8 kHz mono (NOT a real RA 2.0 encode)",
                 "g726", "wav", _b(32), channels=1, fixed_rate=8000, approximate=True),
    CodecProfile("approx_ra_cook_aac", "RealAudio (approximation)",
                 "APPROXIMATION of RealAudio G2/Cook: AAC-LC at 22.05 kHz (NOT a real Cook encode)",
                 "aac", "adts", _b(32, 48), approximate=True, codec_rates=(22050,), fixed_rate=22050),
)
CATALOG_BY_ID: Dict[str, CodecProfile] = {p.id: p for p in CATALOG}
FAMILIES = ("WMA", "Vorbis", "Opus", "Speex", "MP3", "MPEG Layer II", "AAC", "AC-3", "DTS", "RealAudio")


@dataclass
class ProfileStatus:
    id: str
    family: str
    label: str
    encoder: str
    available: bool
    reason: str = ""
    approximate: bool = False
    description: str = ""
    measured_kbps: float = 0.0

    def to_dict(self) -> dict: return self.__dict__.copy()


def list_ffmpeg_encoders() -> Set[str]:
    try:
        out = subprocess.run([find_binary("ffmpeg"), "-hide_banner", "-encoders"], capture_output=True, timeout=30,
                             creationflags=_NOWIN).stdout.decode(errors="replace")
    except Exception:
        return set()
    names: Set[str] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] == "A":
            names.add(parts[1])
    return names


def _cache_key(encoders: Set[str]) -> str:
    return hashlib.sha1((ffmpeg_version() + "|" + ",".join(sorted(encoders)) + "|c2").encode()).hexdigest()


def detect_profiles(force: bool = False, cache: bool = True, progress=None) -> List[ProfileStatus]:
    """Detect which profiles can really be encoded (and decoded back) with this FFmpeg."""
    from .degradation import probe_profile   # local import: degradation depends on this module
    encoders = list_ffmpeg_encoders()
    key = _cache_key(encoders)
    cache_path = get_paths(ensure=False).cache / "codec_probe.json"
    cached = read_json(cache_path, {}) if (cache and not force) else {}
    if cached.get("key") == key:
        by_id = {r["id"]: r for r in cached.get("results", [])}
        if set(by_id) == {p.id for p in CATALOG}:
            return [ProfileStatus(**by_id[p.id]) for p in CATALOG]
    results: List[ProfileStatus] = []
    for i, p in enumerate(CATALOG):
        if progress: progress(i, len(CATALOG), p.label)
        st = ProfileStatus(p.id, p.family, p.label, p.encoder, False, approximate=p.approximate,
                           description=p.description)
        if p.encoder not in encoders:
            st.reason = f"encoder '{p.encoder}' is not present in this FFmpeg build"
            if p.description: st.reason += f" ({p.description})"
        else:
            ok, why, kbps = probe_profile(p)
            st.available, st.reason, st.measured_kbps = ok, ("" if ok else why), kbps
        results.append(st)
    if cache:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(cache_path, {"key": key, "ffmpeg": ffmpeg_version(),
                                           "results": [r.to_dict() for r in results]})
        except OSError:
            pass
    return results


def available_profiles(statuses: Optional[Sequence[ProfileStatus]] = None, selected: Optional[Sequence[str]] = None,
                       allow_approximate: bool = False) -> List[CodecProfile]:
    statuses = statuses if statuses is not None else detect_profiles()
    ok = {s.id for s in statuses if s.available}
    out = []
    for p in CATALOG:
        if p.id not in ok: continue
        if p.approximate and not allow_approximate and not (selected and p.id in selected): continue
        if selected is not None and p.id not in selected: continue
        out.append(p)
    return out


def format_report(statuses: Sequence[ProfileStatus]) -> str:
    lines = [f"FFmpeg: {ffmpeg_version()}", ""]
    for fam in list(FAMILIES) + ["RealAudio (approximation)"]:
        group = [s for s in statuses if s.family == fam]
        if not group: continue
        lines.append(fam)
        for s in group:
            tag = "AVAILABLE  " if s.available else "UNAVAILABLE"
            extra = f"  (~{s.measured_kbps:.0f} kbps probe)" if s.available and s.measured_kbps else ""
            lines.append(f"  [{tag}] {s.id:<20} {s.label}{extra}")
            if not s.available and s.reason: lines.append(f"      reason: {s.reason}")
    n = sum(s.available and not s.approximate for s in statuses)
    lines += ["", f"{n} real codec profiles available."]
    return "\n".join(lines)

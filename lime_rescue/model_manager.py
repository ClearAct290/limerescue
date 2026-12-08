# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Model folders: layout, versioning, integrity/compatibility checks, activation.

Layout (``<model root>`` defaults to ``<project>/model``)::

    active/               the model the web server loads (a full copy of one release folder)
    releases/<id>/        every trained/imported model version (model.pt, config.json, metadata.json, training_index.json)
    releases/<id>.7z      packaged archives for publishing
    checkpoints/<run>/    training checkpoints (never packaged)
    metadata/<run>.json   per-run training logs and degradation manifests
"""
from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .config import (ARCH_NAME, ARCH_VERSION, MODEL_FORMAT_VERSION, VERSION, AudioConfig, ModelConfig, get_paths)
from .logging_config import get_logger
from .model_architecture import LimeRestorer, build_model, count_params, load_state_dict_any, state_dict_fp16
from .storage import atomic_write_json, dir_size, read_json, sha256_file, slugify

log = get_logger("models")

README_TEXT = """LimeRescue model folder
=======================
Files
  model.pt             network weights (FP16 tensors only; loaded with torch.load(weights_only=True))
  config.json          architecture + audio settings needed to rebuild the network
  metadata.json        version, training information, validation numbers, SHA-256 checksums
  training_index.json  ids of the songs this model has already learned from (for incremental training)

Use: place the folder in <LimeRescue>/model/releases/ (or use import_model.bat) and activate it.
These weights were trained by the person who published them, on audio that person had the right to use.
Check that you have the right to redistribute a model trained on your music before publishing it.
LimeRescue is licensed under GPL-3.0-only. Copyright (c) 2026 clearact290
"""
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@dataclass
class ValidationReport:
    ok: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def fail(self, msg: str) -> None:
        self.ok = False; self.errors.append(msg)


@dataclass
class ModelInfo:
    id: str
    path: Path
    meta: Dict[str, Any]
    active: bool = False
    archive: Optional[Path] = None

    @property
    def version(self) -> int: return int(self.meta.get("model_version", 0))
    @property
    def created(self) -> str: return str(self.meta.get("created_utc", ""))

    def one_line(self) -> str:
        t = self.meta.get("training", {}); v = self.meta.get("validation", {})
        vl = v.get("val_loss")
        return (f"{'* ' if self.active else '  '}{self.id:<28} v{self.version:<3} steps={t.get('steps', '?'):<8} "
                f"epochs={t.get('epochs', '?'):<4} val_loss={vl if vl is not None else 'n/a'}")


def valid_model_id(s: str) -> bool:
    return bool(_ID_RE.match(s or ""))


def is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve()); return True
    except ValueError:
        return False


# --------------------------------------------------------------------------- validation / loading
def validate_model_dir(path: Path, deep: bool = True) -> ValidationReport:
    """Check a model folder: files, metadata, versions, checksums and (deep) that the weights fit the network."""
    path = Path(path)
    r = ValidationReport()
    if not path.is_dir():
        r.fail("model folder does not exist"); return r
    for fn in ("model.pt", "config.json", "metadata.json"):
        if not (path / fn).is_file(): r.fail(f"missing {fn}")
    if not r.ok: return r
    meta = read_json(path / "metadata.json")
    cfgj = read_json(path / "config.json")
    if not isinstance(meta, dict) or not isinstance(cfgj, dict):
        r.fail("metadata.json or config.json is not valid JSON"); return r
    r.meta = meta
    if int(meta.get("format_version", 0)) > MODEL_FORMAT_VERSION or int(meta.get("format_version", 0)) < 1:
        r.fail(f"unsupported model format version {meta.get('format_version')} (this LimeRescue understands {MODEL_FORMAT_VERSION})")
    mid = str(meta.get("model_id", ""))
    if not valid_model_id(mid): r.fail("metadata contains an invalid model id")
    try:
        mc = ModelConfig.from_dict(cfgj["model"]); ac = AudioConfig.from_dict(cfgj["audio"])
    except Exception as e:
        r.fail(f"config.json is invalid: {e}"); return r
    if mc.arch != ARCH_NAME: r.fail(f"unsupported architecture '{mc.arch}'")
    elif mc.arch_version != ARCH_VERSION: r.fail(f"incompatible architecture version {mc.arch_version} (need {ARCH_VERSION})")
    if ac.sample_rate != 48000: r.fail("only 48 kHz models are supported")
    sums = meta.get("sha256", {}) or {}
    for fn in ("model.pt", "config.json"):
        if fn in sums and sha256_file(path / fn) != sums[fn]:
            r.fail(f"checksum mismatch for {fn} (file is corrupted or was modified)")
    if "model.pt" not in sums: r.warnings.append("no checksum recorded for model.pt")
    if r.ok and deep:
        try:
            sd = torch.load(path / "model.pt", map_location="cpu", weights_only=True)["state_dict"]
            m = build_model(mc, ac)
            load_state_dict_any(m, sd)
        except Exception as e:
            r.fail(f"weights cannot be loaded into the network: {str(e)[:200]}")
    return r


def load_model(path: Path, device: str = "cpu", check: bool = True) -> Tuple[LimeRestorer, Dict[str, Any]]:
    path = Path(path)
    if check:
        rep = validate_model_dir(path, deep=False)
        if not rep.ok: raise ValueError("; ".join(rep.errors))
    cfgj = read_json(path / "config.json"); meta = read_json(path / "metadata.json", {})
    mc, ac = ModelConfig.from_dict(cfgj["model"]), AudioConfig.from_dict(cfgj["audio"])
    m = build_model(mc, ac)
    sd = torch.load(path / "model.pt", map_location="cpu", weights_only=True)["state_dict"]
    load_state_dict_any(m, sd)
    m.to(device).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m, meta


def write_model_dir(dest: Path, model: LimeRestorer, meta: Dict[str, Any], songs_seen: Sequence[str] = ()) -> Dict[str, Any]:
    """Write a complete, self-describing model folder (FP16 weights)."""
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    torch.save({"format": MODEL_FORMAT_VERSION, "state_dict": state_dict_fp16(model)}, dest / "model.pt")
    atomic_write_json(dest / "config.json", {"model": model.cfg.to_dict(), "audio": model.audio.to_dict()})
    atomic_write_json(dest / "training_index.json", {"songs_seen": sorted(set(songs_seen)), "count": len(set(songs_seen))})
    meta = dict(meta)
    meta.update(format_version=MODEL_FORMAT_VERSION, limerescue_version=VERSION, arch=model.cfg.arch,
                arch_version=model.cfg.arch_version, parameters=count_params(model), size=model.cfg.size,
                sha256={"model.pt": sha256_file(dest / "model.pt"), "config.json": sha256_file(dest / "config.json")})
    atomic_write_json(dest / "metadata.json", meta)
    (dest / "MODEL-README.txt").write_text(README_TEXT, encoding="utf-8")
    meta["size_bytes"] = dir_size(dest)
    return meta


def seen_songs(path: Path) -> List[str]:
    return list((read_json(Path(path) / "training_index.json", {}) or {}).get("songs_seen", []))


# --------------------------------------------------------------------------- the store
class ModelStore:
    def __init__(self, model_root: Optional[Path] = None):
        self.root = Path(model_root).resolve() if model_root else get_paths().model
        self.active_dir = self.root / "active"
        self.releases = self.root / "releases"
        self.checkpoints = self.root / "checkpoints"
        self.metadata = self.root / "metadata"
        for d in (self.active_dir, self.releases, self.checkpoints, self.metadata):
            d.mkdir(parents=True, exist_ok=True)

    # -- inventory --------------------------------------------------------------------------
    def active_meta(self) -> Optional[Dict[str, Any]]:
        m = read_json(self.active_dir / "metadata.json")
        return m if isinstance(m, dict) and (self.active_dir / "model.pt").exists() else None

    def active_id(self) -> Optional[str]:
        m = self.active_meta()
        return str(m["model_id"]) if m and m.get("model_id") else None

    def list_models(self) -> List[ModelInfo]:
        out: List[ModelInfo] = []
        aid = self.active_id()
        for d in sorted(self.releases.iterdir()) if self.releases.exists() else []:
            if d.is_dir() and (d / "metadata.json").exists():
                meta = read_json(d / "metadata.json", {}) or {}
                arc = self.releases / f"LimeRescue-model-{d.name}.7z"
                out.append(ModelInfo(d.name, d, meta, active=(d.name == aid), archive=arc if arc.exists() else None))
        out.sort(key=lambda m: (m.created, m.id))
        return out

    def get(self, model_id: str) -> ModelInfo:
        if not valid_model_id(model_id): raise ValueError(f"invalid model id '{model_id}'")
        d = self.releases / model_id
        if not (d / "metadata.json").exists(): raise FileNotFoundError(f"model '{model_id}' is not installed")
        return ModelInfo(model_id, d, read_json(d / "metadata.json", {}) or {}, active=(model_id == self.active_id()))

    def resolve(self, spec: str = "") -> Path:
        """'' -> active model; an installed id; or a path to a model folder."""
        if not spec:
            if self.active_meta() is None:
                raise FileNotFoundError("No model is installed. Train one with start_trainer.bat or import one with import_model.bat.")
            return self.active_dir
        p = Path(spec)
        if p.is_dir() and (p / "model.pt").exists(): return p
        return self.get(spec).path

    def next_model_id(self, name: str) -> Tuple[str, int]:
        slug = slugify(name, "limerescue")
        best = 0
        for d in self.releases.iterdir():
            m = re.fullmatch(re.escape(slug) + r"-v(\d+)", d.name)
            if m: best = max(best, int(m.group(1)))
        return f"{slug}-v{best + 1}", best + 1

    # -- install / activate -----------------------------------------------------------------
    def install_dir(self, src: Path, model_id: Optional[str] = None, overwrite: bool = False) -> str:
        """Copy a validated model folder into releases/<id>. Never overwrites unless ``overwrite``."""
        rep = validate_model_dir(src, deep=True)
        if not rep.ok: raise ValueError("; ".join(rep.errors))
        mid = model_id or rep.meta["model_id"]
        if not valid_model_id(mid): raise ValueError("invalid model id")
        dest = self.releases / mid
        if dest.exists() and not overwrite:
            raise FileExistsError(f"model '{mid}' is already installed")
        tmp = self.releases / f".incoming_{mid}_{int(time.time())}"
        shutil.copytree(src, tmp)
        meta = read_json(tmp / "metadata.json", {})
        if meta.get("model_id") != mid:
            meta["model_id"] = mid; atomic_write_json(tmp / "metadata.json", meta)
        if dest.exists(): shutil.rmtree(dest)
        tmp.rename(dest)
        return mid

    def activate(self, model_id: str) -> None:
        info = self.get(model_id)
        rep = validate_model_dir(info.path, deep=True)
        if not rep.ok: raise ValueError(f"model '{model_id}' failed validation: " + "; ".join(rep.errors))
        new, old = self.root / ".active_new", self.root / ".active_old"
        for d in (new, old):
            if d.exists(): shutil.rmtree(d)
        shutil.copytree(info.path, new)
        if self.active_dir.exists(): self.active_dir.rename(old)
        new.rename(self.active_dir)
        if old.exists(): shutil.rmtree(old, ignore_errors=True)
        log.info("activated model %s", model_id)

    def delete(self, model_id: str) -> None:
        info = self.get(model_id)
        if info.active: raise ValueError("cannot delete the active model; activate another one first")
        shutil.rmtree(info.path)
        arc = self.releases / f"LimeRescue-model-{model_id}.7z"
        if arc.exists(): arc.unlink()


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m lime_rescue.model_manager", description="List / inspect / activate LimeRescue models")
    ap.add_argument("action", choices=["list", "info", "activate", "validate", "delete"])
    ap.add_argument("model", nargs="?", default="")
    ap.add_argument("--model-root", default="")
    a = ap.parse_args(argv)
    st = ModelStore(Path(a.model_root) if a.model_root else None)
    if a.action == "list":
        ms = st.list_models()
        if not ms: print("No models installed. Train one (start_trainer.bat) or import one (import_model.bat).")
        for m in ms: print(m.one_line())
        print("\n(* = active; the web server uses the active model)")
        return 0
    if not a.model and a.action != "validate":
        ap.error("model id required")
    try:
        if a.action == "activate": st.activate(a.model); print(f"Active model is now '{a.model}'. Restart the web server to use it.")
        elif a.action == "delete": st.delete(a.model); print(f"Deleted '{a.model}'.")
        elif a.action == "info": print(json.dumps(st.get(a.model).meta, indent=2))
        elif a.action == "validate":
            rep = validate_model_dir(st.resolve(a.model))
            print("OK" if rep.ok else "INVALID: " + "; ".join(rep.errors))
            return 0 if rep.ok else 1
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        print(f"Error: {e}"); return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

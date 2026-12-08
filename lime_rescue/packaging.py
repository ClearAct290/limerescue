# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Model release archives (.7z, LZMA2 "Ultra") and the import workflow.

Archive layout (documented in the README)::

    LimeRescue-model-<model_id>.7z
    └── <model_id>/
        ├── model.pt              FP16 weights
        ├── config.json           architecture + audio configuration
        ├── metadata.json         version, training info, validation numbers, SHA-256 checksums
        ├── training_index.json   ids of songs already learned (for incremental training)
        └── MODEL-README.txt

Import is deliberately paranoid: the archive listing is checked *before* extraction (absolute paths,
``..``, drive letters, symlinks, unexpected file names, size bombs), extraction goes into a fresh staging
folder, and the extracted result is checked again and fully validated as a model before anything is
installed.  Nothing is overwritten without an explicit decision by the caller.
"""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import get_paths
from .logging_config import get_logger
from .model_manager import ModelStore, ValidationReport, load_model, valid_model_id, validate_model_dir
from .storage import make_temp_dir, read_json, safe_rmtree, sha256_file

log = get_logger("packaging")

ALLOWED_FILES = ("model.pt", "config.json", "metadata.json", "training_index.json", "MODEL-README.txt")
MAX_ARCHIVE_BYTES = 1 << 30          # 1 GiB uncompressed - real models are a few MB
MAX_ENTRIES = 64
ProgressFn = Callable[[float, str], None]     # (fraction 0..1, message)


def _require_py7zr():
    try:
        import py7zr
        return py7zr
    except ImportError as e:                                         # pragma: no cover
        raise RuntimeError("The 'py7zr' package is required for 7z archives. Install it with: pip install py7zr") from e


# --------------------------------------------------------------------------- creating archives
def create_release_archive(store: ModelStore, model_id: str, out_dir: Optional[Path] = None,
                           overwrite: bool = False) -> Path:
    """Pack an installed model version into ``LimeRescue-model-<id>.7z`` (LZMA2, level 9 = 7-Zip "Ultra")."""
    py7zr = _require_py7zr()
    info = store.get(model_id)
    rep = validate_model_dir(info.path, deep=False)
    if not rep.ok:
        raise ValueError(f"model '{model_id}' is not valid: " + "; ".join(rep.errors))
    out_dir = Path(out_dir) if out_dir else store.releases
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"LimeRescue-model-{model_id}.7z"
    if target.exists() and not overwrite:
        n = 2                                                          # never overwrite an earlier release
        while (out_dir / f"LimeRescue-model-{model_id}-{n}.7z").exists(): n += 1
        target = out_dir / f"LimeRescue-model-{model_id}-{n}.7z"
    part = target.with_name(target.name + ".part")
    filters = [{"id": py7zr.FILTER_LZMA2, "preset": 9}]
    try:
        with py7zr.SevenZipFile(str(part), "w", filters=filters) as z:
            for fn in ALLOWED_FILES:
                f = info.path / fn
                if f.is_file():
                    z.write(str(f), f"{model_id}/{fn}")
        os.replace(part, target)
    finally:
        if part.exists():
            try: part.unlink()
            except OSError: pass
    (target.with_name(target.name + ".sha256")).write_text(f"{sha256_file(target)}  {target.name}\n", encoding="utf-8")
    log.info("created %s (%d bytes)", target, target.stat().st_size)
    return target


# --------------------------------------------------------------------------- inspecting archives
@dataclass
class ArchiveInfo:
    ok: bool = True
    errors: List[str] = field(default_factory=list)
    root: str = ""                                        # top-level folder inside the archive ("" = flat)
    files: List[Tuple[str, int]] = field(default_factory=list)
    total_bytes: int = 0

    def fail(self, msg: str) -> None:
        self.ok = False; self.errors.append(msg)


def _bad_name(name: str) -> Optional[str]:
    n = name.replace("\\", "/")
    if not n or n.startswith("/") or (len(n) > 1 and n[1] == ":"):
        return "absolute path"
    parts = PurePosixPath(n).parts
    if any(p in ("..", "") for p in parts) or any(":" in p for p in parts):
        return "path traversal or invalid character"
    if any(len(p) > 120 for p in parts):
        return "name too long"
    return None


def inspect_archive(path: os.PathLike) -> ArchiveInfo:
    """Check a .7z archive's listing without extracting anything."""
    ai = ArchiveInfo()
    p = Path(path)
    if not p.is_file():
        ai.fail("the file does not exist"); return ai
    if p.suffix.lower() != ".7z":
        ai.fail("the file is not a .7z archive"); return ai
    py7zr = _require_py7zr()
    try:
        with open(p, "rb") as f:
            if f.read(6) != b"7z\xbc\xaf\x27\x1c":
                ai.fail("the file is not a valid 7z archive (bad signature)"); return ai
        with py7zr.SevenZipFile(str(p), "r") as z:
            if z.needs_password():
                ai.fail("password-protected archives are not supported"); return ai
            entries = list(z.list())
            symlinks = {getattr(f, "filename", "") for f in z.files if getattr(f, "is_symlink", False)}
    except py7zr.exceptions.Bad7zFile:
        ai.fail("the file is damaged or not a valid 7z archive"); return ai
    except Exception as e:
        ai.fail(f"the archive cannot be read: {str(e)[:120]}"); return ai
    if len(entries) > MAX_ENTRIES:
        ai.fail(f"the archive contains too many entries ({len(entries)})"); return ai
    names: List[str] = []
    for e in entries:
        name = str(getattr(e, "filename", "")).replace("\\", "/")
        why = _bad_name(name)
        if why:
            ai.fail(f"unsafe entry '{name[:60]}': {why}"); continue
        if name in symlinks:
            ai.fail(f"unsafe entry '{name[:60]}': symbolic links are not allowed"); continue
        if getattr(e, "is_directory", False):
            continue
        size = int(getattr(e, "uncompressed", 0) or 0)
        ai.files.append((name, size)); ai.total_bytes += size; names.append(name)
    if not ai.ok: return ai
    if ai.total_bytes > MAX_ARCHIVE_BYTES:
        ai.fail("the archive expands to an unreasonable size"); return ai
    if not names:
        ai.fail("the archive is empty"); return ai
    firsts = {PurePosixPath(n).parts[0] for n in names}
    depths = {len(PurePosixPath(n).parts) for n in names}
    if depths == {1}:
        ai.root = ""
    elif depths == {2} and len(firsts) == 1:
        ai.root = next(iter(firsts))
    else:
        ai.fail("unexpected folder structure (expected a single model folder)"); return ai
    base = {PurePosixPath(n).name for n in names}
    extra = sorted(base - set(ALLOWED_FILES))
    if extra:
        ai.fail(f"unexpected file(s) in the archive: {', '.join(extra[:4])}")
    missing = [f for f in ("model.pt", "config.json", "metadata.json") if f not in base]
    if missing:
        ai.fail(f"this is not a LimeRescue model archive (missing {', '.join(missing)})")
    if len(base) != len(names):
        ai.fail("duplicate file names in the archive")
    return ai


# --------------------------------------------------------------------------- extraction
def extract_archive_safe(archive: os.PathLike, staging_root: Path, progress: Optional[ProgressFn] = None) -> Path:
    """Extract a vetted archive into a fresh marked staging folder; return the folder holding the model files."""
    py7zr = _require_py7zr()
    ai = inspect_archive(archive)
    if not ai.ok:
        raise ValueError("; ".join(ai.errors))
    staging_root = Path(staging_root)
    stage = make_temp_dir(staging_root, prefix="import_")
    total = max(1, ai.total_bytes)
    state = {"done": 0}

    class _CB(py7zr.callbacks.ExtractCallback):                         # type: ignore[misc]
        def report_start_preparation(self) -> None: pass
        def report_start(self, processing_file_path: str, processing_bytes: str) -> None:
            if progress: progress(min(0.99, state["done"] / total), f"Extracting {Path(processing_file_path).name}...")
        def report_update(self, decompressed_bytes: str) -> None: pass
        def report_end(self, processing_file_path: str, wrote_bytes: str) -> None:
            try: state["done"] += int(wrote_bytes)
            except (TypeError, ValueError): pass
            if progress: progress(min(0.99, state["done"] / total), f"Extracted {Path(processing_file_path).name}")
        def report_warning(self, message: str) -> None: log.warning("7z warning: %s", message)
        def report_postprocess(self) -> None: pass

    try:
        with py7zr.SevenZipFile(str(archive), "r") as z:
            z.extract(path=str(stage), callback=_CB())
        model_dir = stage / ai.root if ai.root else stage
        # re-check what actually landed on disk
        real_stage = stage.resolve()
        actual = 0
        for f in stage.rglob("*"):
            if f.is_symlink():
                raise ValueError("the archive produced a symbolic link")
            try:
                f.resolve().relative_to(real_stage)
            except ValueError:
                raise ValueError("the archive tried to write outside the extraction folder")
            if f.is_file():
                if f.name == ".limerescue_tmp": continue
                if f.name not in ALLOWED_FILES: raise ValueError(f"unexpected file extracted: {f.name}")
                actual += f.stat().st_size
        if actual > MAX_ARCHIVE_BYTES: raise ValueError("extracted data is unreasonably large")
        if not (model_dir / "model.pt").is_file(): raise ValueError("model.pt was not extracted")
        if progress: progress(1.0, "Extraction finished")
        return model_dir
    except BaseException:
        safe_rmtree(stage, staging_root)
        raise


# --------------------------------------------------------------------------- comparison
def describe_model(meta: Dict[str, Any]) -> Dict[str, Any]:
    t = meta.get("training", {}) or {}
    v = meta.get("validation", {}) or {}
    return {
        "Model id": meta.get("model_id", "?"),
        "Version": meta.get("model_version", "?"),
        "Created (UTC)": meta.get("created_utc", "?"),
        "Network size": f"{meta.get('size', '?')} ({(meta.get('parameters') or 0) / 1e6:.2f} M parameters)",
        "Training steps": t.get("steps", "?"),
        "Epochs": t.get("epochs", "?"),
        "Songs learned": t.get("songs_total_learned", "?"),
        "Library size (hours)": t.get("library_hours", "?"),
        "Codec profiles": len(t.get("codec_profiles", []) or []) or "?",
        "Learning rate": t.get("learning_rate", "?"),
        "Validation loss (own validation set)": v.get("val_loss", "n/a"),
        "Loss definition version": meta.get("loss_version", "?"),
        "Trained with LimeRescue": meta.get("limerescue_version", "?"),
    }


def compare_models(dir_a: Path, dir_b: Path, name_a: str = "installed", name_b: str = "imported",
                   device: str = "cpu", progress: Optional[ProgressFn] = None) -> Dict[str, Any]:
    """Measure two model folders on the *same* fixed benchmark (identical for every installation)."""
    from .validation import build_benchmark_set, compare_metrics, evaluate_model
    cache = get_paths().cache / "bench"
    if progress: progress(0.05, "Preparing the shared benchmark...")
    vs = build_benchmark_set(cache)
    ma, _ = load_model(dir_a, device, check=False)
    mb, _ = load_model(dir_b, device, check=False)
    if progress: progress(0.2, f"Measuring {name_a}...")
    ra = evaluate_model(ma, vs, device); ra["benchmark_sig"] = vs.sig
    if progress: progress(0.6, f"Measuring {name_b}...")
    rb = evaluate_model(mb, vs, device); rb["benchmark_sig"] = vs.sig
    if progress: progress(0.95, "Comparing...")
    base = evaluate_model(None, vs, device)
    out = compare_metrics(ra, rb, name_a, name_b)
    out.update(metrics_a=ra, metrics_b=rb, unprocessed=base, benchmark_items=len(vs))
    if progress: progress(1.0, "Comparison finished")
    return out


# --------------------------------------------------------------------------- import workflow
@dataclass
class ImportPlan:
    archive: str
    staging_root: Path
    staged_dir: Path
    meta: Dict[str, Any]
    model_id: str
    report: ValidationReport
    conflict: bool = False                    # the same model id is already installed
    active_id: Optional[str] = None
    installed_rows: Dict[str, Any] = field(default_factory=dict)
    imported_rows: Dict[str, Any] = field(default_factory=dict)
    comparison: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)

    def summary_text(self) -> str:
        lines = [f"Imported model: {self.model_id}"]
        if self.comparison: lines.append(self.comparison.get("verdict", ""))
        lines += self.notes
        return "\n".join(l for l in lines if l)


def staging_dir(store: ModelStore) -> Path:
    d = store.root / ".import_staging"
    d.mkdir(parents=True, exist_ok=True)
    return d


def prepare_import(store: ModelStore, archive: os.PathLike, progress: Optional[ProgressFn] = None,
                   compare: bool = True, device: str = "cpu") -> ImportPlan:
    """Vet, extract and validate an archive and compare it with the installed (active) model.  Installs nothing."""
    staging = staging_dir(store)
    def sub(lo: float, hi: float) -> ProgressFn:
        return lambda f, m: progress(lo + (hi - lo) * f, m) if progress else None
    if progress: progress(0.0, "Checking the archive...")
    model_dir = extract_archive_safe(archive, staging, sub(0.02, 0.35))
    # the staging folder that carries the marker is the direct child of `staging`
    stage_marker_dir = model_dir if (model_dir / ".limerescue_tmp").exists() else model_dir.parent
    try:
        if progress: progress(0.4, "Validating the model files...")
        rep = validate_model_dir(model_dir, deep=True)
        if not rep.ok:
            raise ValueError("The model is not valid: " + "; ".join(rep.errors))
        mid = str(rep.meta.get("model_id"))
        plan = ImportPlan(str(archive), staging, model_dir, rep.meta, mid, rep)
        plan.notes += [f"Warning: {w}" for w in rep.warnings]
        plan.imported_rows = describe_model(rep.meta)
        plan.conflict = (store.releases / mid).exists()
        plan.active_id = store.active_id()
        if plan.conflict:
            plan.notes.append(f"A model with the id '{mid}' is already installed.")
        if plan.active_id:
            am = store.active_meta() or {}
            plan.installed_rows = describe_model(am)
            if compare:
                try:
                    plan.comparison = compare_models(store.active_dir, model_dir, f"installed ({plan.active_id})",
                                                     f"imported ({mid})", device, sub(0.45, 0.98))
                except Exception as e:
                    log.warning("model comparison failed: %s", e, exc_info=True)
                    plan.notes.append(f"The models could not be compared on the benchmark ({str(e)[:100]}).")
            plan.notes.append("Training steps or epochs alone do not show which model is better: different libraries "
                              "and settings are not directly comparable. Use the benchmark result above.")
        else:
            plan.notes.append("No model is installed yet; the imported model can become the active model.")
        if progress: progress(1.0, "Ready")
        return plan
    except BaseException:
        safe_rmtree(stage_marker_dir, staging)
        raise


def discard_import(plan: ImportPlan) -> None:
    d = plan.staged_dir
    marker_dir = d if (d / ".limerescue_tmp").exists() else d.parent
    safe_rmtree(marker_dir, plan.staging_root)


def _unique_id(store: ModelStore, base: str) -> str:
    cand, n = f"{base}-imported", 2
    while (store.releases / cand).exists():
        cand = f"{base}-imported{n}"; n += 1
    return cand[:64].rstrip("-._")


def commit_import(store: ModelStore, plan: ImportPlan, activate: bool = False, replace: bool = False) -> str:
    """Install the staged model.  ``replace`` overwrites an installed model with the same id (caller must have
    asked the user); otherwise a conflicting id is installed next to the existing one under a new id."""
    try:
        mid = plan.model_id
        if plan.conflict and not replace:
            mid = _unique_id(store, plan.model_id)
        if not valid_model_id(mid): raise ValueError("invalid model id")
        installed = store.install_dir(plan.staged_dir, model_id=mid, overwrite=replace and plan.conflict)
        if activate:
            store.activate(installed)
        log.info("imported model %s (activate=%s, replace=%s)", installed, activate, replace)
        return installed
    finally:
        discard_import(plan)

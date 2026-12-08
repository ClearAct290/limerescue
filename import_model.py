#!/usr/bin/env python3
# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Model import utility.  Opens a file picker for a LimeRescue model .7z, vets and extracts it safely, compares it
with the installed model on a shared benchmark and asks what to do before anything is installed or replaced.

    python import_model.py                          (graphical)
    python import_model.py model.7z --cli [--activate | --keep-current | --replace] [--yes]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lime_rescue.config import get_paths  # noqa: E402
from lime_rescue.logging_config import setup_logging  # noqa: E402
from lime_rescue.model_manager import ModelStore  # noqa: E402
from lime_rescue.packaging import ImportPlan, commit_import, discard_import, prepare_import  # noqa: E402


def format_plan(plan: ImportPlan) -> str:
    out = [f"Imported model: {plan.model_id}"]
    keys = list(plan.imported_rows)
    out.append(f"{'':38}{'Installed' if plan.installed_rows else '':26}Imported")
    for k in keys:
        out.append(f"{k:38}{str(plan.installed_rows.get(k, '')):26}{plan.imported_rows[k]}")
    if plan.comparison:
        out.append("\nBenchmark comparison (same audio for both models):")
        for r in plan.comparison["rows"]:
            out.append(f"  {r['metric']:42}{r['a']:>10}{r['b']:>10}   better: {r['better']}")
        out.append("\n" + plan.comparison["verdict"])
    out += [""] + plan.notes
    return "\n".join(out)


def run_cli(a) -> int:
    store = ModelStore(Path(a.model_root) if a.model_root else None)
    if not a.archive: print("Give the path of a .7z archive.", file=sys.stderr); return 2
    last = {"m": ""}
    def prog(f, m):
        if m != last["m"]: last["m"] = m; print(f"[{int(f * 100):3d}%] {m}")
    try:
        plan = prepare_import(store, a.archive, prog, compare=not a.no_compare)
    except Exception as e:
        print(f"Cannot import: {e}", file=sys.stderr); return 1
    print("\n" + format_plan(plan) + "\n")
    choice = "activate" if a.activate else "keep" if a.keep_current else "replace" if a.replace else ""
    if not choice and not a.yes:
        opts = "[a] install and make it the active model   [k] install but keep the current model active   "
        if plan.conflict: opts += "[r] replace the installed model with the same id   "
        ans = input(opts + "[c] cancel : ").strip().lower()
        choice = {"a": "activate", "k": "keep", "r": "replace" if plan.conflict else ""}.get(ans, "")
    if not choice:
        discard_import(plan); print("Nothing was installed."); return 0
    try:
        mid = commit_import(store, plan, activate=choice in ("activate", "replace"), replace=(choice == "replace" and plan.conflict))
    except Exception as e:
        print(f"Install failed: {e}", file=sys.stderr); return 1
    print(f"Installed '{mid}'." + (" It is now the active model - restart the web server to use it." if choice != "keep" else
                                  " The current model stays active. Activate it later with: python -m lime_rescue.model_manager activate " + mid))
    return 0


def run_gui(a) -> int:
    from trainer_gui import QtCore, QtWidgets, Signal
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    store = ModelStore(Path(a.model_root) if a.model_root else None)
    path = a.archive or QtWidgets.QFileDialog.getOpenFileName(None, "Select a LimeRescue model archive", str(Path.home()),
                                                               "LimeRescue model (*.7z)")[0]
    if not path: return 0

    class Worker(QtCore.QThread):
        progress = Signal(float, str); done = Signal(object); failed = Signal(str)
        def run(self):
            try: self.done.emit(prepare_import(store, path, lambda f, m: self.progress.emit(f, m), compare=not a.no_compare))
            except Exception as e: self.failed.emit(str(e))

    dlg = QtWidgets.QDialog(); dlg.setWindowTitle("Import a LimeRescue model"); dlg.resize(760, 560)
    lay = QtWidgets.QVBoxLayout(dlg)
    title = QtWidgets.QLabel(f"<b>{Path(path).name}</b>"); lay.addWidget(title)
    status = QtWidgets.QLabel("Checking the archive..."); lay.addWidget(status)
    bar = QtWidgets.QProgressBar(); bar.setRange(0, 1000); lay.addWidget(bar)
    detail = QtWidgets.QPlainTextEdit(); detail.setReadOnly(True); detail.setFont(QtWidgets.QApplication.font("QPlainTextEdit"))
    detail.setVisible(False); lay.addWidget(detail, 1)
    box = QtWidgets.QGroupBox("What should happen?"); bl = QtWidgets.QVBoxLayout(box); box.setVisible(False)
    r_act = QtWidgets.QRadioButton("Install it and make it the active model (the web server will use it)")
    r_keep = QtWidgets.QRadioButton("Install it next to the current model and keep the current one active")
    r_rep = QtWidgets.QRadioButton("Replace the installed model that has the same id, and make it active")
    for r in (r_act, r_keep, r_rep): bl.addWidget(r)
    lay.addWidget(box)
    buttons = QtWidgets.QDialogButtonBox(); install = buttons.addButton("Install", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
    cancel = buttons.addButton("Cancel", QtWidgets.QDialogButtonBox.ButtonRole.RejectRole)
    install.setEnabled(False); lay.addWidget(buttons)
    state = {"plan": None}
    w = Worker()
    w.progress.connect(lambda f, m: (bar.setValue(int(f * 1000)), status.setText(m)))
    def ok(plan: ImportPlan):
        state["plan"] = plan; bar.setValue(1000); status.setText("Review the details, then choose what to do.")
        detail.setPlainText(format_plan(plan)); detail.setVisible(True); box.setVisible(True)
        r_rep.setVisible(plan.conflict)
        better = plan.comparison and plan.comparison.get("better", "").startswith("imported")
        (r_act if (better or not plan.active_id) else r_keep).setChecked(True)
        install.setEnabled(True)
    def bad(msg):
        status.setText("The archive cannot be imported."); detail.setPlainText(msg); detail.setVisible(True); bar.setValue(0)
    w.done.connect(ok); w.failed.connect(bad)
    def do_install():
        plan = state["plan"]; QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            if plan.conflict and r_rep.isChecked():
                if QtWidgets.QMessageBox.question(dlg, "Replace model", f"This overwrites the installed model '{plan.model_id}'. Continue?"
                                                  ) != QtWidgets.QMessageBox.StandardButton.Yes:
                    return
            mid = commit_import(store, plan, activate=not r_keep.isChecked(), replace=r_rep.isChecked())
            state["plan"] = None
            QtWidgets.QMessageBox.information(dlg, "Import finished", f"Installed '{mid}'." + (
                "\nRestart the web server to use it." if not r_keep.isChecked() else "\nThe current model stays active."))
            dlg.accept()
        except Exception as e:
            QtWidgets.QMessageBox.critical(dlg, "Import failed", str(e))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
    install.clicked.connect(do_install); cancel.clicked.connect(dlg.reject)
    w.start(); dlg.exec(); w.wait(60000)
    if state["plan"] is not None: discard_import(state["plan"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Import a LimeRescue model (.7z)")
    ap.add_argument("archive", nargs="?", help="path of the .7z archive (omit to pick it in a window)")
    ap.add_argument("--cli", action="store_true", help="text mode")
    ap.add_argument("--model-root", default="")
    ap.add_argument("--activate", action="store_true", help="install and make active")
    ap.add_argument("--keep-current", action="store_true", help="install but keep the current model active")
    ap.add_argument("--replace", action="store_true", help="replace an installed model with the same id (then activate)")
    ap.add_argument("--yes", action="store_true", help="do not ask; with nothing chosen the import is cancelled")
    ap.add_argument("--no-compare", action="store_true", help="skip the benchmark comparison")
    a = ap.parse_args(argv)
    setup_logging("import", get_paths().logs, console=False)
    if a.cli or a.activate or a.keep_current or a.replace:
        return run_cli(a)
    try:
        return run_gui(a)
    except ImportError:
        print("PySide6 is not installed - using text mode.")
        return run_cli(a)


if __name__ == "__main__":
    raise SystemExit(main())

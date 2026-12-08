# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Qt6 training wizard (simplified but fully functional Version 1.0)."""
from __future__ import annotations

import html
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from lime_rescue.config import (
    VERSION, DEFAULT_PORT, TrainConfig, apply_preset, detect_hardware,
    recommend_preset, get_paths, PRESET_LABELS, PRESETS,
)
from lime_rescue.logging_config import setup_logging, CallbackHandler, get_logger
from lime_rescue.model_manager import ModelStore
from lime_rescue.storage import slugify

log = get_logger("gui")

try:
    from PySide6 import QtCore, QtGui, QtWidgets as W
    from PySide6.QtCore import Qt, Signal
except ImportError as e:
    raise ImportError("PySide6 is required for the trainer GUI") from e


class TrainWorker(QtCore.QThread):
    progress = Signal(dict)
    log_line = Signal(str)
    finished_result = Signal(dict)

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        self._trainer = None

    def run(self):
        from lime_rescue.training import Trainer
        def cb(d):
            self.progress.emit(d)
        self._trainer = Trainer(self.cfg, progress=cb)
        # route log messages into the GUI
        h = CallbackHandler(lambda s: self.log_line.emit(s))
        import logging
        logging.getLogger("lime_rescue").addHandler(h)
        try:
            result = self._trainer.run()
            self.finished_result.emit(result)
        except Exception as e:
            self.finished_result.emit(dict(status="error", message=str(e), error=str(e)))
        finally:
            logging.getLogger("lime_rescue").removeHandler(h)

    def pause(self):
        if self._trainer:
            self._trainer.pause()

    def resume(self):
        if self._trainer:
            self._trainer.resume()

    def stop(self):
        if self._trainer:
            self._trainer.stop()


class LimeWizard(W.QWizard):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"LimeRescue {VERSION} — Trainer")
        self.setWizardStyle(W.QWizard.WizardStyle.ModernStyle)
        self.setOption(W.QWizard.WizardOption.NoBackButtonOnLastPage, True)
        self.resize(900, 680)
        self.library = ""
        self.cfg: Optional[TrainConfig] = None
        self.result: Optional[dict] = None
        self.hw = detect_hardware()

        self.addPage(WelcomePage())
        self.addPage(LibraryPage())
        self.addPage(ConfigPage(self.hw))
        self.addPage(TrainPage())
        self.addPage(DonePage())


class WelcomePage(W.QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Welcome to LimeRescue")
        self.setSubTitle("Train a neural network to restore compressed and low-bitrate audio.")
        lay = W.QVBoxLayout(self)
        text = W.QLabel(
            "<p><b>LimeRescue</b> learns from your own music library.</p>"
            "<ol>"
            "<li>Select a folder that contains high-quality recordings.</li>"
            "<li>The trainer generates degraded (codec / low-rate) versions with FFmpeg.</li>"
            "<li>A neural network is trained to map the degraded audio back toward the clean original.</li>"
            "<li>The resulting model is used by the separate web server to restore new files.</li>"
            "</ol>"
            "<p>Training can take hours on a GPU and longer on CPU. You can pause or stop safely at any time; "
            "checkpoints are saved automatically.</p>"
        )
        text.setWordWrap(True)
        text.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(text)
        lay.addStretch(1)


class LibraryPage(W.QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Music library")
        self.setSubTitle("Local folder or an FTP / FTPS server. The original library is never modified.")
        lay = W.QVBoxLayout(self)
        self.source = W.QComboBox()
        self.source.addItem("Local folder on this computer", "local")
        self.source.addItem("FTP / FTPS server", "ftp")
        self.source.currentIndexChanged.connect(self._toggle)
        lay.addWidget(self.source)

        # -- local
        self.local_box = W.QWidget()
        ll = W.QVBoxLayout(self.local_box)
        ll.setContentsMargins(0, 0, 0, 0)
        row = W.QHBoxLayout()
        self.path = W.QLineEdit()
        self.path.setPlaceholderText("Path to your music library…")
        browse = W.QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        ll.addLayout(row)
        ll.addWidget(W.QLabel("Nested folders are scanned. Only read access is used."))
        lay.addWidget(self.local_box)

        # -- ftp
        self.ftp_box = W.QWidget()
        fl = W.QFormLayout(self.ftp_box)
        fl.setContentsMargins(0, 0, 0, 0)
        self.ftp_host = W.QLineEdit()
        self.ftp_host.setPlaceholderText("hostname or IP")
        fl.addRow("Host:", self.ftp_host)
        self.ftp_port = W.QSpinBox()
        self.ftp_port.setRange(1, 65535)
        self.ftp_port.setValue(21)
        fl.addRow("Port:", self.ftp_port)
        self.ftp_user = W.QLineEdit("anonymous")
        fl.addRow("Username:", self.ftp_user)
        self.ftp_pass = W.QLineEdit()
        self.ftp_pass.setEchoMode(W.QLineEdit.EchoMode.Password)
        fl.addRow("Password:", self.ftp_pass)
        self.ftp_tls = W.QCheckBox("Use FTPS (explicit TLS encryption)")
        fl.addRow("", self.ftp_tls)
        self.ftp_path = W.QLineEdit("/")
        self.ftp_path.setPlaceholderText("/path/to/music")
        fl.addRow("Remote folder:", self.ftp_path)
        test_row = W.QHBoxLayout()
        self.ftp_test = W.QPushButton("Test connection")
        self.ftp_test.clicked.connect(self._test_ftp)
        self.ftp_status = W.QLabel("")
        self.ftp_status.setWordWrap(True)
        test_row.addWidget(self.ftp_test)
        test_row.addWidget(self.ftp_status, 1)
        fl.addRow(test_row)
        fl.addRow(W.QLabel("Files are downloaded into a local cache before training. Credentials are not saved."))
        lay.addWidget(self.ftp_box)

        lay.addStretch(1)
        self._toggle()

    def _toggle(self):
        is_ftp = self.source.currentData() == "ftp"
        self.local_box.setVisible(not is_ftp)
        self.ftp_box.setVisible(is_ftp)

    def _browse(self):
        d = W.QFileDialog.getExistingDirectory(self, "Select music library folder")
        if d:
            self.path.setText(d)

    def _ftp_cfg(self):
        from lime_rescue.ftp_library import FTPConfig
        return FTPConfig(
            host=self.ftp_host.text().strip(),
            port=self.ftp_port.value(),
            username=self.ftp_user.text().strip() or "anonymous",
            password=self.ftp_pass.text(),
            remote_path=self.ftp_path.text().strip() or "/",
            use_tls=self.ftp_tls.isChecked(),
        )

    def _test_ftp(self):
        from lime_rescue.ftp_library import test_connection
        self.ftp_test.setEnabled(False)
        self.ftp_status.setText("Connecting…")
        W.QApplication.processEvents()
        ok, msg = test_connection(self._ftp_cfg())
        self.ftp_status.setText(msg)
        self.ftp_test.setEnabled(True)
        if not ok:
            W.QMessageBox.warning(self, "FTP", msg)

    def validatePage(self) -> bool:
        w = self.wizard()
        w.ftp_cfg = None
        if self.source.currentData() == "ftp":
            cfg = self._ftp_cfg()
            if not cfg.host:
                W.QMessageBox.warning(self, "FTP", "Enter the server host or IP address.")
                return False
            ok, msg = __import__("lime_rescue.ftp_library", fromlist=["test_connection"]).test_connection(cfg)
            if not ok:
                W.QMessageBox.warning(self, "FTP", msg)
                return False
            w.library = ""          # filled after download in training
            w.ftp_cfg = cfg
            return True
        p = Path(self.path.text().strip())
        if not p.is_dir():
            W.QMessageBox.warning(self, "Library", "Please choose an existing folder.")
            return False
        w.library = str(p)
        return True


class ConfigPage(W.QWizardPage):
    def __init__(self, hw: dict):
        super().__init__()
        self.hw = hw
        self.setTitle("Training settings")
        self.setSubTitle("Sensible defaults are chosen from the hardware that was detected.")
        form = W.QFormLayout(self)

        self.hw_label = W.QLabel()
        form.addRow(self.hw_label)

        self.preset = W.QComboBox()
        for k, label in PRESET_LABELS.items():
            self.preset.addItem(label, k)
        form.addRow("Performance preset:", self.preset)

        self.device = W.QComboBox()
        self.device.addItem("Automatic", "auto")
        self.device.addItem("CUDA (NVIDIA GPU)", "cuda")
        self.device.addItem("CPU only", "cpu")
        form.addRow("Device:", self.device)

        self.epochs = W.QSpinBox()
        self.epochs.setRange(1, 200)
        self.epochs.setValue(8)
        form.addRow("Epochs:", self.epochs)

        self.sps = W.QSpinBox()
        self.sps.setRange(15, 600)
        self.sps.setValue(90)
        self.sps.setSuffix(" s / song")
        form.addRow("Sampling coverage:", self.sps)

        self.name = W.QLineEdit("limerescue")
        form.addRow("Model name:", self.name)

        self.cont = W.QCheckBox("Continue from the currently active model (incremental training)")
        form.addRow(self.cont)

        self.preset.currentIndexChanged.connect(self._on_preset)
        self._on_preset()

    def initializePage(self):
        if self.hw.get("cuda"):
            self.hw_label.setText(
                f"Detected: NVIDIA GPU {self.hw.get('gpu_name')} ({self.hw.get('vram_mb')} MB VRAM)."
            )
        else:
            self.hw_label.setText("Detected: no CUDA GPU — training will run on the CPU.")
        store = ModelStore()
        has = store.active_id() is not None
        self.cont.setEnabled(has)
        self.cont.setChecked(has)

    def _on_preset(self):
        name = self.preset.currentData()
        p = PRESETS.get(name, {})
        if "device" in p:
            idx = self.device.findData(p["device"])
            if idx >= 0:
                self.device.setCurrentIndex(idx)

    def validatePage(self) -> bool:
        w = self.wizard()
        cfg = TrainConfig(library_dir=w.library or "", run_name=slugify(self.name.text(), "limerescue"))
        apply_preset(cfg, self.preset.currentData())
        cfg.device = self.device.currentData()
        cfg.epochs = self.epochs.value()
        cfg.seconds_per_song = float(self.sps.value())
        if self.cont.isChecked():
            store = ModelStore()
            cfg.base_model = store.active_id() or ""
        # FTP source (if chosen on the previous page)
        fcfg = getattr(w, "ftp_cfg", None)
        if fcfg is not None:
            cfg.ftp_host = fcfg.host
            cfg.ftp_port = fcfg.port
            cfg.ftp_user = fcfg.username
            cfg.ftp_password = fcfg.password
            cfg.ftp_remote_path = fcfg.remote_path
            cfg.ftp_use_tls = fcfg.use_tls
            cfg.ftp_passive = fcfg.passive
            cfg.library_dir = ""  # will be filled after download
        w.cfg = cfg
        return True


class TrainPage(W.QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Training")
        self.setSubTitle("The window stays responsive. You can pause or stop safely.")
        self.setButtonText(W.QWizard.WizardButton.NextButton, "Show results")
        lay = W.QVBoxLayout(self)

        self.msg = W.QLabel("Starting…")
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)

        self.bar = W.QProgressBar()
        self.bar.setRange(0, 1000)
        lay.addWidget(self.bar)

        self.stats = W.QLabel("")
        lay.addWidget(self.stats)

        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        lay.addWidget(self.log, 1)

        row = W.QHBoxLayout()
        self.b_pause = W.QPushButton("Pause")
        self.b_stop = W.QPushButton("Stop safely")
        self.b_pause.clicked.connect(self._toggle_pause)
        self.b_stop.clicked.connect(self._stop)
        row.addWidget(self.b_pause)
        row.addWidget(self.b_stop)
        row.addStretch(1)
        lay.addLayout(row)

        self.worker: Optional[TrainWorker] = None
        self._finished = False
        self._paused = False

    def initializePage(self):
        self._finished = False
        self.wizard().result = None
        self.bar.setValue(0)
        self.log.clear()
        self.msg.setText("Preparing…")
        self.worker = TrainWorker(self.wizard().cfg)
        self.worker.progress.connect(self._on_progress)
        self.worker.log_line.connect(self.log.appendPlainText)
        self.worker.finished_result.connect(self._done)
        self.worker.start()
        self.completeChanged.emit()

    def _on_progress(self, d: dict):
        stage = d.get("stage", "")
        self.msg.setText(d.get("message") or stage)
        overall = d.get("overall")
        if overall is not None:
            self.bar.setValue(int(overall * 1000))
        parts = []
        if d.get("step") is not None:
            parts.append(f"step {d['step']}")
        if d.get("loss") is not None:
            parts.append(f"loss {d['loss']:.4f}")
        if d.get("epoch"):
            parts.append(f"epoch {d['epoch']}/{d.get('epochs','?')}")
        if d.get("gpu_mb"):
            parts.append(f"GPU {d['gpu_mb']} MB")
        if d.get("steps_per_s"):
            parts.append(f"{d['steps_per_s']:.2f} step/s")
        self.stats.setText("  ·  ".join(parts))

    def _toggle_pause(self):
        if not self.worker:
            return
        if self._paused:
            self.worker.resume()
            self.b_pause.setText("Pause")
            self._paused = False
        else:
            self.worker.pause()
            self.b_pause.setText("Resume")
            self._paused = True

    def _stop(self):
        if self.worker:
            self.worker.stop()
            self.b_stop.setEnabled(False)
            self.msg.setText("Stopping after the current micro-batch…")

    def _done(self, res: dict):
        self.wizard().result = res
        self._finished = True
        self.bar.setValue(1000 if res.get("status") == "completed" else self.bar.value())
        self.msg.setText(str(res.get("message") or res.get("status")))
        self.b_pause.setEnabled(False)
        self.b_stop.setEnabled(False)
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        return self._finished

    def running(self) -> bool:
        return bool(self.worker and self.worker.isRunning())


class DonePage(W.QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Results")
        lay = W.QVBoxLayout(self)
        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.summary)
        row = W.QHBoxLayout()
        self.b_server = W.QPushButton("Start the web server")
        self.b_folder = W.QPushButton("Open model folder")
        self.b_server.clicked.connect(self.launch_server)
        self.b_folder.clicked.connect(self.open_folder)
        row.addWidget(self.b_server)
        row.addWidget(self.b_folder)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)

    def initializePage(self):
        r = self.wizard().result or {}
        st = r.get("status")
        self.setTitle({
            "completed": "Training complete",
            "stopped": "Training stopped",
            "error": "Training failed",
        }.get(st, "Results"))
        e = html.escape
        lines = [f"<p>{e(str(r.get('message', '')))}</p>"]
        if r.get("model_id"):
            lines.append(
                f"<p><b>Model:</b> {e(r['model_id'])} &nbsp; <b>Steps:</b> {r.get('steps')} &nbsp; "
                f"<b>Epochs:</b> {r.get('epochs_completed')}</p>"
            )
            if r.get("val_loss") is not None:
                lines.append(f"<p><b>Validation loss:</b> {r['val_loss']:.4f} (lower is better)</p>")
            lines.append(f"<p><b>Folder:</b> {e(str(r.get('model_path', '')))}</p>")
        self.summary.setText("".join(lines))
        ok = bool(r.get("model_path"))
        self.b_server.setEnabled(ok)
        self.b_folder.setEnabled(ok)

    def open_folder(self):
        p = (self.wizard().result or {}).get("model_path")
        if p:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(p)))

    def launch_server(self):
        r = self.wizard().result or {}
        cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "server.py"),
               "--model", str(r.get("model_path", ""))]
        try:
            if sys.platform == "win32":
                subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parents[1]),
                                 creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parents[1]), start_new_session=True)
        except OSError as e:
            W.QMessageBox.critical(self, "Web server", f"Could not start:\n{e}")
            return
        QtCore.QTimer.singleShot(2500, lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl(f"http://localhost:{DEFAULT_PORT}")))
        W.QMessageBox.information(self, "Web server",
                                  f"Server is starting.\nBrowser will open http://localhost:{DEFAULT_PORT}")


def run_gui() -> int:
    setup_logging("trainer", get_paths().logs, console=False)
    app = W.QApplication.instance() or W.QApplication(sys.argv[:1])
    app.setApplicationName("LimeRescue Trainer")
    app.setOrganizationName("LimeRescue")
    wiz = LimeWizard()
    wiz.show()
    return app.exec()

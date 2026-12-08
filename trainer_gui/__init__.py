# LimeRescue trainer GUI
from __future__ import annotations
try:
    from PySide6 import QtCore, QtGui, QtWidgets
    Signal = QtCore.Signal
except ImportError:
    QtCore = QtGui = QtWidgets = None  # type: ignore
    Signal = None  # type: ignore

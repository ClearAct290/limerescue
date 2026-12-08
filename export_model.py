#!/usr/bin/env python3
# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""Export an installed model to a .7z release archive.

    python export_model.py                  (picks active model)
    python export_model.py <model_id>
    python export_model.py --list
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lime_rescue.config import get_paths
from lime_rescue.logging_config import setup_logging
from lime_rescue.model_manager import ModelStore
from lime_rescue.packaging import create_release_archive


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export a LimeRescue model to a .7z archive")
    ap.add_argument("model", nargs="?", default="", help="model id (default: active model)")
    ap.add_argument("--list", action="store_true", help="list installed models")
    ap.add_argument("--model-root", default="")
    a = ap.parse_args(argv)
    setup_logging("export", get_paths().logs, console=True)
    store = ModelStore(Path(a.model_root) if a.model_root else None)

    if a.list:
        models = store.list_models()
        if not models:
            print("No models installed.")
            return 0
        for m in models:
            print(m.one_line())
        return 0

    mid = a.model or store.active_id()
    if not mid:
        print("No active model. Pass a model id or train/import one first.", file=sys.stderr)
        return 1
    try:
        arc = create_release_archive(store, mid)
    except Exception as e:
        print(f"Export failed: {e}", file=sys.stderr)
        return 1
    print(f"Created: {arc}")
    print(f"Checksum: {arc.with_name(arc.name + '.sha256')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

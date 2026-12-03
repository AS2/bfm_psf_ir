#!/usr/bin/env python3
"""Compatibility launcher for the harness installed from clearml_ops_kit.

The implementation lives in ~/Documents/GitHub/clearml_ops_kit/src/harness.
Install it editable into this project's environment:

    uv pip install --python .venv/bin/python -e ~/Documents/GitHub/clearml_ops_kit
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    from harness.cli import main
except ImportError:
    ops_kit = Path.home() / "Documents" / "GitHub" / "clearml_ops_kit" / "src"
    sys.path.insert(0, str(ops_kit))
    from harness.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

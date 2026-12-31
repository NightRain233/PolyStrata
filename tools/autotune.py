#!/usr/bin/env python3
"""Standalone thin entrypoint for PolyStrata hardware-adaptive Auto-Tuner v2.

Usage:
    python tools/autotune.py                                           # zero-arg auto-discover & tune
    python tools/autotune.py --probe-only --dry-run
    python tools/autotune.py --dry-run --ram-limit-mb 16384 --vram-limit-mb 8192
    python tools/autotune.py --engine /path/to/strata-poly --model /path/to/model.gguf --fast
    python tools/autotune.py --config /path/to/strata-qwen4.json --preset max-speed
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TERMINAL = _REPO_ROOT / "terminal"
if str(_TERMINAL) not in sys.path:
    sys.path.insert(0, str(_TERMINAL))

from serve.autotune.cli import run_tune_cli  # noqa: E402


def main() -> int:
    return run_tune_cli(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())

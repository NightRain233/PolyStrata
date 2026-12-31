#!/usr/bin/env python3
"""Build and strictly verify self-contained PolyStrata release bundles.

Supports Linux (`linux-x86_64`, `linux-aarch64`), Windows (`windows-x86_64`), and delegates
macOS (`macos-arm64`) to `tools/packaging/mac/package_polystrata_macos.py` so all four
platforms share one consistent layout, dev-artifact filter, and deterministic archive format.

Build mode (default):
    python3 tools/packaging/package_polystrata_bundle.py \\
        --platform linux-x86_64 --engine-dir /path/to/engine-bins --out /path/to/dist \\
        [--version 0.2.20] [--python-runtime /path/to/python | --skip-python] \\
        [--cuda-lib-dir /path/to/cuda/lib64 | --cuda-wheel-dir /path/to/wheels | --fetch-cuda-wheels] \\
        [--skip-deps] [--engine-tree] [--flat] [--no-manifest] [--json]

Verify mode:
    python3 tools/packaging/package_polystrata_bundle.py \\
        --verify /path/to/polystrata-linux-x86_64.tar.gz [--platform linux-x86_64] \\
        [--no-require-python] [--skip-binary-check] [--json]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import json
import os
import posixpath
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Sequence

PACKAGING_DIR = Path(__file__).resolve().parent
MAC_DIR = PACKAGING_DIR / "mac"
REPO_ROOT_DEFAULT = PACKAGING_DIR.parents[1]
for _p in (str(PACKAGING_DIR), str(MAC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import binary_deps  # noqa: E402
import package_terminal as pt  # noqa: E402

PLATFORM_ORDER: tuple[str, ...] = (
    "macos-arm64",
    "linux-x86_64",
    "linux-aarch64",
    "windows-x86_64",
)

HIP_FAMILIES: tuple[str, ...] = ("rdna4", "rdna3", "igpu", "rdna2", "rdna1")

HIP_PLATFORM_ORDER: tuple[str, ...] = (
    *(f"linux-x86_64-hip-{fam}" for fam in HIP_FAMILIES),
    *(f"windows-x86_64-hip-{fam}" for fam in HIP_FAMILIES),
)

ALL_PLATFORM_ORDER: tuple[str, ...] = PLATFORM_ORDER + HIP_PLATFORM_ORDER

PLATFORM_SPECS: dict[str, dict[str, Any]] = {
    "macos-arm64": {
        "archive_name": "polystrata-macos-arm64.tar.gz",
        "archive_ext": ".tar.gz",
        "archive_format": "tar.gz",
        "python_target": "darwin-arm64",
        "engine_bin": "strata-poly",
        "optional_bins": ("strata-vision", "strata-omni"),
    },
    "linux-x86_64": {
        "archive_name": "polystrata-linux-x86_64.tar.gz",
        "archive_ext": ".tar.gz",
        "archive_format": "tar.gz",
        "python_target": "linux-x86_64",
        "engine_bin": "strata-poly",
        "optional_bins": ("strata-vision", "strata-vision-hip", "strata-omni"),
        "elf_machine": 62,  # EM_X86_64
    },
    "linux-aarch64": {
        "archive_name": "polystrata-linux-aarch64.tar.gz",
        "archive_ext": ".tar.gz",
        "archive_format": "tar.gz",
        "python_target": "linux-aarch64",
        "engine_bin": "strata-poly",
        "optional_bins": ("strata-vision", "strata-vision-hip", "strata-omni"),
        "elf_machine": 183,  # EM_AARCH64
    },
    "windows-x86_64": {
        "archive_name": "polystrata-windows-x86_64.zip",
        "archive_ext": ".zip",
        "archive_format": "zip",
        "python_target": "windows-x86_64",
        "engine_bin": "strata-poly.exe",
        "optional_bins": ("strata-vision.exe", "strata-vision-hip.exe", "strata-omni.exe"),
        "pe_machine": 0x8664,  # IMAGE_FILE_MACHINE_AMD64
    },
    **{
        f"linux-x86_64-hip-{fam}": {
            "archive_name": f"polystrata-linux-x86_64-hip-{fam}.tar.gz",
            "archive_ext": ".tar.gz",
            "archive_format": "tar.gz",
            "python_target": "linux-x86_64",
            "engine_bin": "strata-poly",
            "optional_bins": ("strata-vision", "strata-vision-hip"),
            "elf_machine": 62,  # EM_X86_64
            "backend": "hip",
            "hip_family": fam,
            "default_engine_tree": True,
        }
        for fam in HIP_FAMILIES
    },
    **{
        f"windows-x86_64-hip-{fam}": {
            "archive_name": f"polystrata-windows-x86_64-hip-{fam}.zip",
            "archive_ext": ".zip",
            "archive_format": "zip",
            "python_target": "windows-x86_64",
            "engine_bin": "strata-poly.exe",
            "optional_bins": ("strata-vision.exe", "strata-vision-hip.exe"),
            "pe_machine": 0x8664,  # IMAGE_FILE_MACHINE_AMD64
            "backend": "hip",
            "hip_family": fam,
            "default_engine_tree": True,
        }
        for fam in HIP_FAMILIES
    },
}


def _is_windows_platform(platform: str) -> bool:
    spec = PLATFORM_SPECS.get(platform)
    return bool(spec and spec.get("archive_format") == "zip")


def _is_linux_platform(platform: str) -> bool:
    spec = PLATFORM_SPECS.get(platform)
    return bool(spec and "elf_machine" in spec)


def _is_hip_platform(platform: str) -> bool:
    spec = PLATFORM_SPECS.get(platform)
    return bool(spec and spec.get("backend") == "hip")

MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
COMPLETIONS_REL = Path("tools/packaging/completions")
POSIX_COMPLETION_FILES = ("polystrata.bash", "_polystrata", "polystrata.fish")
WINDOWS_COMPLETION_FILES = ("polystrata.ps1",)

# Pinned CUDA 13.0 runtime wheels matching terminal/setup.py and tools/packaging/constraints-cuda13.0.txt.
CUDA13_RUNTIME_WHEELS: tuple[str, ...] = (
    "nvidia-cublas==13.0.2.14",
    "nvidia-cuda-runtime==13.0.96",
)
_CUDA_WHEEL_PIP_PLATFORMS: dict[str, tuple[str, ...]] = {
    "windows-x86_64": ("win_amd64",),
    "linux-x86_64": (
        "manylinux_2_34_x86_64",
        "manylinux_2_28_x86_64",
        "manylinux_2_27_x86_64",
        "manylinux_2_17_x86_64",
        "manylinux2014_x86_64",
        "linux_x86_64",
    ),
    "linux-aarch64": (
        "manylinux_2_34_aarch64",
        "manylinux_2_28_aarch64",
        "manylinux_2_27_aarch64",
        "manylinux_2_17_aarch64",
        "manylinux2014_aarch64",
        "linux_aarch64",
    ),
}
_CUDA13_LINUX_LIB_RE = re.compile(r"^lib(cublas|cublasLt|cudart)\.so\.13(?:\..+)?$")
_CUDA13_WIN_LIB_RE = re.compile(r"^(cublas64_13|cublaslt64_13|cudart64_13)\.dll$", re.IGNORECASE)
_CUBLAS_LINUX_RE = re.compile(r"^libcublas\.so\.(\d+)$")
_CUBLAS_WIN_RE = re.compile(r"^cublas64_(\d+)\.dll$", re.IGNORECASE)
_SKIP_DEP_SCAN_SUFFIXES = frozenset({
    ".json", ".txt", ".md", ".cu", ".h", ".hpp", ".c", ".cpp", ".py",
    ".yaml", ".yml", ".metallib", ".bin", ".prof", ".co", ".hsaco", ".dat", ".ptx",
})
_MAX_BINARY_HEADER_READ = 65536
_MAX_BINARY_CSTR_LEN = 512
_SYNTHETIC_STUB_MAX_BYTES = 4096


class _BinaryImportParseError(ValueError):
    """Raised when a real-size ELF/PE binary has malformed or truncated import structures."""

TERMINAL_CORE_DIRS = ("serve", "strata_control", "strata_cli")
TERMINAL_SEED_TOOLS = (
    "chat",
    "strata_tokenizer",
    "gguf_reader",
    "dflash2_pack",
    "strata_mcp",
    "iq_pack",
    "strata_pack",
    "pack_index",
    "mtp_fetch",
    "mtp_pack",
    "mtp_rt",
    "draft_vocab",
    "calibrate",
)

_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_TAR_HAS_FILTER = "filter" in inspect.signature(tarfile.TarFile.extract).parameters
_NON_SO_LIB_SUFFIXES = (
    ".o", ".a", ".pyc", ".pyo", ".sha256", ".txt", ".json", ".md", ".py", ".h", ".hpp", ".c", ".cpp",
)

DEV_CACHE_DIRS = frozenset({
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".DS_Store",
    "__MACOSX",
})

DEV_ARTIFACT_SUFFIXES = (
    ".so",
    ".pyd",
    ".dylib",
    ".dll",
    ".o",
    ".a",
    ".pyc",
    ".pyo",
    ".egg-info",
)

LINUX_LAUNCHER_SCRIPT = """#!/bin/sh
# Self-contained PolyStrata launcher for Linux.
set -eu

self=$0
while [ -L "$self" ]; do
  dir=$(CDPATH= cd -- "$(dirname -- "$self")" && pwd -P)
  target=$(readlink "$self")
  case "$target" in
    /*) self=$target ;;
    *) self=$dir/$target ;;
  esac
done
HERE=$(CDPATH= cd -- "$(dirname -- "$self")" && pwd -P)
ROOT=$(CDPATH= cd -- "$HERE/.." && pwd -P)

if [ "${1:-}" = "--version" ] || [ "${1:-}" = "-V" ]; then
  if [ -f "$ROOT/VERSION" ]; then
    ver=$(tr -d '\\r\\n' < "$ROOT/VERSION")
  else
    ver="unknown"
  fi
  printf 'PolyStrata %s\\n' "$ver"
  exit 0
fi

is_runnable() {
  [ -f "$1" ] || return 1
  [ -x "$1" ] && return 0
  "$1" -c 'pass' 2>/dev/null
}

pick_python() {
  if [ -n "${POLYSTRATA_PYTHON:-}" ]; then
    if is_runnable "$POLYSTRATA_PYTHON"; then
      printf '%s\\n' "$POLYSTRATA_PYTHON"
      return 0
    fi
    printf 'polystrata: POLYSTRATA_PYTHON=%s is not executable\\n' "$POLYSTRATA_PYTHON" >&2
    return 1
  fi

  for candidate in "$ROOT/python/bin/python3" "$ROOT/python/bin/python"; do
    if is_runnable "$candidate"; then
      printf '%s\\n' "$candidate"
      return 0
    fi
  done

  for candidate in \\
      "$(command -v python3 2>/dev/null || true)" \\
      "$(command -v python 2>/dev/null || true)" \\
      /usr/local/bin/python3 \\
      /usr/bin/python3; do
    [ -n "$candidate" ] || continue
    is_runnable "$candidate" || continue
    if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 10) else 1)' 2>/dev/null; then
      printf '%s\\n' "$candidate"
      return 0
    fi
  done
  return 1
}

if ! PY=$(pick_python); then
  printf 'polystrata: no usable Python 3.10+ found (bundled runtime missing and no system Python 3.10+ on PATH)\\n' >&2
  exit 5
fi

case "$PY" in
  "$ROOT"/python/*)
    PYTHONNOUSERSITE=1
    export PYTHONNOUSERSITE
    unset PYTHONHOME PYTHONPATH
    ;;
esac

POLYSTRATA_BUNDLE_ROOT="$ROOT"
POLYSTRATA_ENGINE_DIR="$ROOT/engine"
export POLYSTRATA_BUNDLE_ROOT POLYSTRATA_ENGINE_DIR

exec "$PY" "$ROOT/terminal/polystrata.py" "$@"
"""

WINDOWS_CMD_LAUNCHER = "\r\n".join([
    "@echo off",
    "rem Self-contained PolyStrata launcher for Windows x86_64.",
    "setlocal",
    "chcp 65001 >nul 2>nul",
    'set "PYTHONUTF8=1"',
    'set "HERE=%~dp0"',
    'for %%I in ("%HERE%..") do set "ROOT=%%~fI"',
    'set "POLYSTRATA_BUNDLE_ROOT=%ROOT%"',
    'set "POLYSTRATA_ENGINE_DIR=%ROOT%\\engine"',
    'if "%~1"=="--version" goto :show_ver',
    'if "%~1"=="-V" goto :show_ver',
    'if not exist "%ROOT%\\terminal\\polystrata.py" goto :incomplete',
    "if defined POLYSTRATA_PYTHON goto :run_env",
    'if exist "%ROOT%\\python\\python.exe" goto :run_bundled',
    'py -3 -c "import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 10) else 1)" >nul 2>nul',
    "if not errorlevel 1 goto :run_py",
    'python -c "import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 10) else 1)" >nul 2>nul',
    "if not errorlevel 1 goto :run_python",
    "echo polystrata: no usable Python 3.10+ found (bundled runtime missing and no system Python 3.10+ on PATH). 1>&2",
    "exit /b 5",
    "",
    ":run_env",
    'if not exist "%POLYSTRATA_PYTHON%" goto :bad_env',
    '"%POLYSTRATA_PYTHON%" "%ROOT%\\terminal\\polystrata.py" %*',
    "exit /b %ERRORLEVEL%",
    "",
    ":run_bundled",
    'set "PYTHONNOUSERSITE=1"',
    'set "PYTHONHOME="',
    'set "PYTHONPATH="',
    '"%ROOT%\\python\\python.exe" "%ROOT%\\terminal\\polystrata.py" %*',
    "exit /b %ERRORLEVEL%",
    "",
    ":run_py",
    'py -3 "%ROOT%\\terminal\\polystrata.py" %*',
    "exit /b %ERRORLEVEL%",
    "",
    ":run_python",
    'python "%ROOT%\\terminal\\polystrata.py" %*',
    "exit /b %ERRORLEVEL%",
    "",
    ":show_ver",
    'if not exist "%ROOT%\\VERSION" goto :show_ver_unknown',
    'set "PS_VER="',
    'set /p PS_VER=<"%ROOT%\\VERSION"',
    "if not defined PS_VER goto :show_ver_unknown",
    "echo PolyStrata %PS_VER%",
    "exit /b 0",
    "",
    ":show_ver_unknown",
    "echo PolyStrata unknown",
    "exit /b 0",
    "",
    ":bad_env",
    "echo polystrata: POLYSTRATA_PYTHON=%POLYSTRATA_PYTHON% does not exist 1>&2",
    "exit /b 5",
    "",
    ":incomplete",
    'echo polystrata: cannot find terminal\\polystrata.py under "%ROOT%"; installation looks incomplete 1>&2',
    "exit /b 5",
]) + "\r\n"

WINDOWS_DIRECT_PS1_LAUNCHER = "\r\n".join([
    "# Self-contained PolyStrata direct PowerShell launcher for Windows x86_64.",
    "# Intentionally named polystrata-direct.ps1 (NEVER polystrata.ps1) so PowerShell resolves",
    "# polystrata.cmd on PATH and is not blocked by Windows' default Restricted execution policy.",
    "# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File bin\\polystrata-direct.ps1 ...",
    "$ErrorActionPreference = 'Stop'",
    "$here = Split-Path -Parent $MyInvocation.MyCommand.Path",
    "$root = Split-Path -Parent $here",
    "$app = Join-Path $root 'terminal\\polystrata.py'",
    "$env:POLYSTRATA_BUNDLE_ROOT = $root",
    "$env:POLYSTRATA_ENGINE_DIR = Join-Path $root 'engine'",
    "",
    "if ($args.Count -ge 1 -and ($args[0] -eq '--version' -or $args[0] -eq '-V')) {",
    "    $verFile = Join-Path $root 'VERSION'",
    "    $ver = 'unknown'",
    "    if (Test-Path -LiteralPath $verFile) {",
    "        $raw = (Get-Content -LiteralPath $verFile -TotalCount 1 -ErrorAction SilentlyContinue)",
    "        if ($raw) { $ver = ([string]$raw).Trim() }",
    "    }",
    '    Write-Output "PolyStrata $ver"',
    "    exit 0",
    "}",
    "",
    "if (-not (Test-Path -LiteralPath $app)) {",
    '    [Console]::Error.WriteLine("polystrata: cannot find terminal\\polystrata.py under $root")',
    "    exit 5",
    "}",
    "",
    "function Test-Python([string[]]$cmd) {",
    "    try {",
    "        $rest = @($cmd | Select-Object -Skip 1) + @('-c', 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 10) else 1)')",
    "        & $cmd[0] @rest *> $null",
    "        return ($LASTEXITCODE -eq 0)",
    "    } catch { return $false }",
    "}",
    "",
    "$py = $null",
    "$bundled = Join-Path $root 'python\\python.exe'",
    "if ($env:POLYSTRATA_PYTHON) {",
    "    if (-not (Test-Path -LiteralPath $env:POLYSTRATA_PYTHON)) {",
    '        [Console]::Error.WriteLine("polystrata: POLYSTRATA_PYTHON=$($env:POLYSTRATA_PYTHON) does not exist")',
    "        exit 5",
    "    }",
    "    $py = @($env:POLYSTRATA_PYTHON)",
    "} elseif (Test-Path -LiteralPath $bundled) {",
    "    $env:PYTHONNOUSERSITE = '1'",
    "    Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue",
    "    Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue",
    "    $py = @($bundled)",
    "} elseif (Test-Python @('py', '-3')) {",
    "    $py = @('py', '-3')",
    "} elseif (Test-Python @('python')) {",
    "    $py = @('python')",
    "}",
    "if (-not $py) {",
    "    [Console]::Error.WriteLine('polystrata: no usable Python 3.10+ found (bundled runtime missing and no system Python 3.10+ on PATH).')",
    "    exit 5",
    "}",
    "$env:PYTHONUTF8 = '1'",
    "$rest = @($py | Select-Object -Skip 1)",
    "& $py[0] @rest $app @args",
    "exit $LASTEXITCODE",
]) + "\r\n"


def sha256_file(path: Path) -> str:
    return pt.sha256(path)


def detect_version(repo_root: Path) -> str:
    agents = repo_root / "AGENTS.md"
    if agents.is_file():
        m = re.search(
            r"Version\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?(?:[-+][A-Za-z0-9._-]+)?)",
            agents.read_text(encoding="utf-8", errors="replace"),
        )
        if m:
            return m.group(1)
    return pt._source_version()


def detect_commit(repo_root: Path, explicit: str | None = None) -> str:
    if explicit:
        return explicit.strip()
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if out:
            return out
    except (OSError, subprocess.CalledProcessError):
        pass
    return "unknown"


def is_ignored_name(name: str) -> bool:
    """Return True for universal OS/bytecode junk stripped across all staged trees.

    Never strips native runtime libraries (.so, .dylib, .pyd, .dll) so bundled CPython
    runtimes and engine libraries remain intact.
    """
    low = name.lower()
    return (
        name in ("__pycache__", ".DS_Store", "__MACOSX")
        or name.startswith("._")
        or low.endswith((".pyc", ".pyo"))
    )


def is_repo_dev_artifact(name: str) -> bool:
    """Return True for compiled/dev/cache leftovers that must never be copied from repo source trees.

    MUST ONLY be applied to staged repository source trees (e.g. `terminal/`), NEVER to
    bundled Python runtimes (`python/`) or engine binary directories (`engine/`).
    """
    if is_ignored_name(name) or name in DEV_CACHE_DIRS:
        return True
    low = name.lower()
    if low.endswith(DEV_ARTIFACT_SUFFIXES):
        return True
    if ".so." in low and not low.endswith(_NON_SO_LIB_SUFFIXES):
        return True
    return False


def copy_ignore(_directory: str, names: list[str]) -> set[str]:
    return {n for n in names if is_ignored_name(n)}


def terminal_ignore(_directory: str, names: list[str]) -> set[str]:
    return {n for n in names if is_repo_dev_artifact(n)}


def is_serve_test_name(name: str) -> bool:
    return (
        name == "tests"
        or name.startswith("test_")
        or name.endswith(("_test.py", "_test.js", "_test.mjs", ".test.js", ".test.mjs"))
    )


def serve_ignore(_directory: str, names: list[str]) -> set[str]:
    return {n for n in names if is_repo_dev_artifact(n) or is_serve_test_name(n)}


def _is_shared_lib_name(name: str, platform: str) -> bool:
    if is_ignored_name(name):
        return False
    low = name.lower()
    if _is_windows_platform(platform):
        return low.endswith(".dll")
    if low.endswith(".so"):
        return True
    if ".so." in low and not low.endswith(_NON_SO_LIB_SUFFIXES):
        return True
    return False


def _has_traversal(raw_name: str) -> bool:
    if not raw_name:
        return False
    if _CTRL_CHAR_RE.search(raw_name):
        return True
    if raw_name.startswith("/") or "\\" in raw_name:
        return True
    if " -> " in raw_name or " link to " in raw_name:
        return True
    if re.match(r"^[A-Za-z]:", raw_name):
        return True
    return ".." in [p for p in raw_name.split("/") if p]


def _norm_member(name: str) -> str:
    n = name.replace("\\", "/")
    while n.startswith("./"):
        n = n[2:]
    return n.rstrip("/")


def _is_safe_tar_symlink(rel_member: str, linkname: str, *, allow_parent_refs: bool = False) -> bool:
    """Match polystrata-install.sh's strict check_tar_links() contract.

    When `allow_parent_refs=True` (used only while extracting the SHA-256-verified
    upstream python-build-standalone archive, whose `share/terminfo/*` entries use
    in-tree `../<dir>/<entry>` aliases), `..` segments are permitted only if the
    normalized target stays strictly inside the extraction root. Any such symlinks
    are materialized into regular files before archiving so the published bundle
    contains zero `..` symlinks and passes `polystrata-install.sh`.
    """
    if not linkname or _CTRL_CHAR_RE.search(linkname):
        return False
    if linkname.startswith("/") or "\\" in linkname:
        return False
    if " -> " in linkname or " link to " in linkname:
        return False
    if not allow_parent_refs and ".." in [seg for seg in linkname.split("/") if seg]:
        return False
    parent = posixpath.dirname(rel_member)
    resolved = posixpath.normpath(posixpath.join(parent, linkname) if parent else linkname)
    if resolved in (".", "..") or resolved.startswith("../") or resolved.startswith("/"):
        return False
    return True


def _resolve_symlink_inside(rel_member: str, linkname: str) -> str | None:
    if not _is_safe_tar_symlink(rel_member, linkname):
        return None
    parent = posixpath.dirname(rel_member)
    return posixpath.normpath(posixpath.join(parent, linkname) if parent else linkname)


def validate_binary_bytes(data: bytes, platform: str, label: str) -> str | None:
    """Validate ELF64 / PE64 binary magic and machine architecture for the target platform."""
    spec = PLATFORM_SPECS.get(platform)
    if spec is None:
        return f"unsupported platform: {platform!r}"

    if _is_linux_platform(platform):
        want_machine = spec["elf_machine"]
        want_arch = "x86_64" if want_machine == 62 else "aarch64"
        if len(data) < 20 or data[:4] != b"\x7fELF":
            if data[:2] == b"MZ":
                kind = "Windows PE/MZ executable"
            elif data[:4] in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"):
                kind = "macOS Mach-O binary"
            elif data[:2] == b"#!":
                kind = "script (#!)"
            else:
                kind = f"magic={data[:4]!r}"
            return f"{label}: expected 64-bit ELF {want_arch} binary for {platform}, got {kind}"
        ei_class = data[4]
        ei_data = data[5]
        if ei_class != 2 or ei_data != 1:
            return (
                f"{label}: expected ELF64 little-endian binary for {platform}, "
                f"got EI_CLASS={ei_class}, EI_DATA={ei_data}"
            )
        e_machine = int.from_bytes(data[18:20], "little")
        if e_machine != want_machine:
            arch_names = {62: "x86_64", 183: "aarch64", 3: "x86"}
            got_name = arch_names.get(e_machine, f"e_machine={e_machine}")
            return (
                f"{label}: wrong ELF architecture for {platform}: "
                f"got {got_name} (e_machine={e_machine}), expected {want_arch} (e_machine={want_machine})"
            )
        return None

    if _is_windows_platform(platform):
        want_machine = spec["pe_machine"]
        if len(data) < 64 or data[:2] != b"MZ":
            if data[:4] == b"\x7fELF":
                kind = "Linux ELF binary"
            elif data[:4] in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"):
                kind = "macOS Mach-O binary"
            else:
                kind = f"magic={data[:4]!r}"
            return f"{label}: expected Windows PE64 AMD64 binary for {platform}, got {kind}"
        pe_off = int.from_bytes(data[60:64], "little")
        if pe_off + 6 > len(data) or data[pe_off:pe_off + 4] != b"PE\x00\x00":
            return f"{label}: invalid PE header (missing PE\\0\\0 signature at offset {pe_off})"
        machine = int.from_bytes(data[pe_off + 4:pe_off + 6], "little")
        if machine != want_machine:
            arch_names = {0x8664: "AMD64", 0x014C: "x86 (32-bit)", 0xAA64: "ARM64"}
            got_name = arch_names.get(machine, f"0x{machine:04x}")
            return (
                f"{label}: wrong PE architecture for {platform}: "
                f"got {got_name} (0x{machine:04x}), expected AMD64 (0x{want_machine:04x})"
            )
        return None

    return None


def validate_engine_binary_file(path: Path, platform: str) -> str | None:
    try:
        with path.open("rb") as fh:
            head = fh.read(4096)
    except OSError as exc:
        return f"{path}: unreadable engine binary: {exc}"
    return validate_binary_bytes(head, platform, str(path.name))


def _assert_no_symlink_ancestors(root_resolved: Path, target_path: Path, label: str) -> None:
    """Fail closed if any ancestor between root_resolved and target_path is a symlink."""
    rel = target_path.relative_to(root_resolved)
    cur = root_resolved
    for part in rel.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink ancestor traversal rejected for {label}: {cur}")


def _extract_tar_safely(
    archive_path: Path,
    dest_dir: Path,
    *,
    allow_symlinks: bool = True,
    allow_parent_symlinks: bool = False,
) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        members = tf.getmembers()
        for member in members:
            raw = member.name
            if _has_traversal(raw):
                raise ValueError(f"unsafe member path in {archive_path}: {member.name}")
            if member.islnk():
                raise ValueError(f"hardlink not allowed in {archive_path}: {member.name}")
            norm = _norm_member(raw)
            if member.issym():
                if not allow_symlinks:
                    raise ValueError(f"symlink not allowed in {archive_path}: {member.name}")
                if not _is_safe_tar_symlink(norm, member.linkname, allow_parent_refs=allow_parent_symlinks):
                    raise ValueError(f"unsafe symlink in {archive_path}: {member.name} -> {member.linkname}")
            elif not (member.isfile() or member.isdir()):
                raise ValueError(f"disallowed special tar node in {archive_path}: {member.name}")
            if norm:
                target = (dest_resolved / norm).resolve()
                if target != dest_resolved and dest_resolved not in target.parents:
                    raise ValueError(f"member escapes extraction root: {member.name}")

        # Pass 2a: extract directories and regular files first (with strict non-symlink ancestor checks).
        deferred_parent_symlinks: list[tuple[str, tarfile.TarInfo]] = []
        for member in members:
            norm = _norm_member(member.name)
            if not norm or any(is_ignored_name(part) for part in norm.split("/") if part):
                continue
            dst = dest_resolved / norm
            _assert_no_symlink_ancestors(dest_resolved, dst, member.name)
            if member.issym() and allow_parent_symlinks:
                deferred_parent_symlinks.append((norm, member))
                continue
            if _TAR_HAS_FILTER:
                tf.extract(member, path=dest_dir, set_attrs=True, filter="data")
            else:
                tf.extract(member, path=dest_dir, set_attrs=True)

        # Pass 2b: create validated symlinks only after regular files/dirs exist, rejecting any
        # symlink-ancestor traversal, directory replacement, or post-creation root escape/cycle.
        for norm, member in deferred_parent_symlinks:
            dst = dest_resolved / norm
            _assert_no_symlink_ancestors(dest_resolved, dst, member.name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            parent_resolved = dst.parent.resolve()
            if parent_resolved != dest_resolved and dest_resolved not in parent_resolved.parents:
                raise ValueError(f"symlink parent escapes extraction root: {member.name}")
            if dst.is_dir() and not dst.is_symlink():
                raise ValueError(f"cannot replace directory with symlink: {member.name}")
            try:
                resolved_target = (parent_resolved / member.linkname).resolve()
            except RuntimeError as exc:
                raise ValueError(f"cyclic symlink in {archive_path}: {member.name} -> {member.linkname}") from exc
            if resolved_target != dest_resolved and dest_resolved not in resolved_target.parents:
                raise ValueError(f"symlink escapes extraction root: {member.name} -> {member.linkname}")
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            os.symlink(member.linkname, dst)

        # Final post-extraction containment re-check for chained symlinks created in Pass 2b.
        for norm, member in deferred_parent_symlinks:
            dst = dest_resolved / norm
            try:
                resolved_target = dst.resolve()
            except RuntimeError as exc:
                raise ValueError(f"cyclic symlink after extraction: {member.name} -> {member.linkname}") from exc
            if resolved_target != dest_resolved and dest_resolved not in resolved_target.parents:
                raise ValueError(f"chained symlink escapes extraction root: {member.name} -> {member.linkname}")


def _materialize_parent_symlinks(root: Path) -> int:
    """Replace in-tree file symlinks containing `..` segments with regular file copies.

    Upstream Linux python-build-standalone ships `share/terminfo/<x>/<name> -> ../<y>/<target>`.
    Materializing them inside `python/` keeps terminfo working while guaranteeing the final
    tarball contains zero `..` symlinks for `polystrata-install.sh`'s `check_tar_links()`.
    Any directory symlink containing `..`, cyclic symlink, or escaping target fails closed.
    """
    root_resolved = root.resolve()
    replaced = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        for dname in sorted(dirnames):
            dpath = cur / dname
            if not dpath.is_symlink():
                continue
            linkname = os.readlink(dpath)
            if ".." in [seg for seg in linkname.replace("\\", "/").split("/") if seg]:
                raise ValueError(f"directory symlink containing '..' is not allowed: {dpath} -> {linkname}")
            try:
                dtarget = dpath.resolve()
            except RuntimeError as exc:
                raise ValueError(f"cyclic directory symlink: {dpath} -> {linkname}") from exc
            if dtarget != root_resolved and root_resolved not in dtarget.parents:
                raise ValueError(f"directory symlink escapes runtime root: {dpath} -> {linkname}")
        for fname in sorted(filenames):
            fpath = cur / fname
            if not fpath.is_symlink():
                continue
            linkname = os.readlink(fpath)
            if ".." not in [seg for seg in linkname.replace("\\", "/").split("/") if seg]:
                continue
            try:
                target = fpath.resolve()
            except RuntimeError as exc:
                raise ValueError(f"cyclic parent symlink: {fpath} -> {linkname}") from exc
            if target != root_resolved and root_resolved not in target.parents:
                raise ValueError(f"parent symlink escapes runtime root: {fpath} -> {linkname}")
            if not target.is_file():
                raise ValueError(f"parent symlink does not resolve to regular file: {fpath} -> {linkname}")
            fpath.unlink()
            shutil.copy2(target, fpath)
            replaced += 1
    return replaced


def _extract_zip_safely(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        if not infos:
            raise ValueError(f"zip archive is empty: {archive_path}")
        for info in infos:
            raw = info.filename
            if _has_traversal(raw):
                raise ValueError(f"unsafe member path in {archive_path}: {raw}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"symlink not allowed in zip archive {archive_path}: {raw}")
            rel = _norm_member(raw)
            if not rel:
                continue
            target = (dest_resolved / rel).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise ValueError(f"member escapes extraction root: {raw}")
        for info in infos:
            rel = _norm_member(info.filename)
            if not rel or any(is_ignored_name(part) for part in rel.split("/") if part):
                continue
            target = dest_resolved / rel
            if info.is_dir() or info.filename.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_fh, target.open("wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh, 1 << 20)


def _locate_python_root(base_dir: Path, is_windows: bool) -> Path | None:
    rel_exe = Path("python.exe") if is_windows else Path("bin/python3")
    if (base_dir / rel_exe).exists() or (base_dir / rel_exe).is_symlink():
        return base_dir
    if (base_dir / "python" / rel_exe).exists() or (base_dir / "python" / rel_exe).is_symlink():
        return base_dir / "python"
    return None


def stage_python_runtime(
    stage_root: Path,
    staging_parent: Path,
    platform: str,
    *,
    python_dir: Path | None,
    python_cache: Path | None,
    skip_python: bool,
    skip_deps: bool,
    wheelhouse: Path | None = None,
) -> tuple[bool, bool, dict[str, Any]]:
    spec = PLATFORM_SPECS[platform]
    python_target = spec["python_target"]
    is_windows = _is_windows_platform(platform)
    pin = dict(pt.PYTHON_PINS[python_target])

    if skip_python:
        return (
            False,
            False,
            {
                "version": pt.PYTHON_VERSION,
                "build": pt.PBS_RELEASE,
                "sha256": pin["sha256"],
                "bundled": False,
                "deps_installed": False,
            },
        )

    dest_py = stage_root / "python"
    if python_dir is not None:
        src = python_dir.resolve()
        if not src.exists():
            raise FileNotFoundError(f"--python-runtime does not exist: {src}")
        if src.is_dir():
            copy_src = _locate_python_root(src, is_windows)
            if copy_src is None:
                want = "python.exe" if is_windows else "bin/python3"
                raise FileNotFoundError(f"--python-runtime directory does not contain {want}: {src}")
            shutil.copytree(copy_src, dest_py, symlinks=not is_windows, ignore=copy_ignore)
        elif src.is_file():
            unpack_tmp = staging_parent / "py-unpack"
            unpack_tmp.mkdir(parents=True, exist_ok=True)
            low = src.name.lower()
            if low.endswith(".zip"):
                _extract_zip_safely(src, unpack_tmp)
            elif low.endswith((".tar.gz", ".tgz", ".tar")):
                _extract_tar_safely(
                    src, unpack_tmp, allow_symlinks=not is_windows, allow_parent_symlinks=not is_windows,
                )
            else:
                raise ValueError(f"unsupported --python-runtime archive format: {src.name}")
            copy_src = _locate_python_root(unpack_tmp, is_windows)
            if copy_src is None:
                want = "python.exe" if is_windows else "bin/python3"
                raise FileNotFoundError(f"--python-runtime archive does not contain {want}: {src}")
            shutil.copytree(copy_src, dest_py, symlinks=not is_windows, ignore=copy_ignore)
        else:
            raise FileNotFoundError(f"--python-runtime is neither a directory nor a file: {src}")
    else:
        cache = python_cache.resolve() if python_cache else Path(tempfile.gettempdir()) / "polystrata-packaging-cache"
        cache.mkdir(parents=True, exist_ok=True)
        py_archive = pt.fetch_python(python_target, cache)
        _extract_tar_safely(
            py_archive, stage_root, allow_symlinks=not is_windows, allow_parent_symlinks=not is_windows,
        )

    if not is_windows:
        _materialize_parent_symlinks(dest_py)

    py_bin = dest_py / ("python.exe" if is_windows else "bin/python3")
    if not (py_bin.exists() or py_bin.is_symlink()):
        raise FileNotFoundError(f"staged python runtime missing expected interpreter at {py_bin}")
    if not is_windows and py_bin.is_file() and not py_bin.is_symlink():
        py_bin.chmod(py_bin.stat().st_mode | 0o755)

    deps_installed = False
    if not skip_deps:
        try:
            current_target = pt.host_target()
        except SystemExit:
            current_target = sys.platform
        if current_target != python_target:
            raise RuntimeError(
                f"installing locked {python_target} wheels requires a {python_target} host "
                f"(current host: {current_target}); pass --skip-deps for cross-platform layout checks"
            )
        lock_file = pt.lock_for(python_target)
        pt.install_locked(py_bin, lock_file, stage_root, wheelhouse.resolve() if wheelhouse else None)
        pt.drop_build_path_launchers(stage_root, staging_parent, python_target)
        pt.drop_pip(stage_root, python_target)
        pt.add_sitecustomize(stage_root, python_target)
        for cache_dir in list(stage_root.rglob("__pycache__")):
            shutil.rmtree(cache_dir, ignore_errors=True)
        probe = pt.run_probe(py_bin, stage_root)
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout).strip()[:300]
            raise RuntimeError(f"bundled interpreter failed runtime dependency probe: {detail}")
        deps_installed = True

    return (
        True,
        deps_installed,
        {
            "version": pt.PYTHON_VERSION,
            "build": pt.PBS_RELEASE,
            "sha256": pin["sha256"],
            "bundled": True,
            "deps_installed": deps_installed,
        },
    )


def stage_terminal_tree(
    repo_root: Path,
    stage_root: Path,
    *,
    platform: str | None = None,
) -> list[str]:
    """Copy PolyStrata terminal source tree into `stage_root/terminal/`, stripping dev binary artifacts."""
    term_src = repo_root / "terminal"
    for req_term in ("polystrata.py", "setup.py", "requirements.txt"):
        if not (term_src / req_term).is_file():
            raise FileNotFoundError(f"missing terminal file: {term_src / req_term}")

    term_out = stage_root / "terminal"
    term_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(term_src / "polystrata.py", term_out / "polystrata.py")
    shutil.copy2(term_src / "setup.py", term_out / "setup.py")
    shutil.copy2(term_src / "requirements.txt", term_out / "requirements.txt")
    ref_load = term_src / "ref" / "load.py"
    if ref_load.is_file():
        (term_out / "ref").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ref_load, term_out / "ref" / "load.py")
    if (term_src / "polystrata_cli").is_dir():
        shutil.copytree(term_src / "polystrata_cli", term_out / "polystrata_cli", ignore=terminal_ignore)
    for sub in TERMINAL_CORE_DIRS:
        src_sub = term_src / sub
        if not src_sub.is_dir():
            raise FileNotFoundError(f"missing terminal directory: {src_sub}")
        ign = serve_ignore if sub == "serve" else terminal_ignore
        shutil.copytree(src_sub, term_out / sub, ignore=ign)
    if (term_src / "data").is_dir():
        shutil.copytree(term_src / "data", term_out / "data", ignore=terminal_ignore)

    setup_imports = pt.setup_tool_imports(term_src) if ref_load.is_file() else []
    extra_platform_tools = ("metal_poly_setup",) if platform == "macos-arm64" else ()
    combined_seed = dict.fromkeys((*TERMINAL_SEED_TOOLS, *pt.INSTALLER_SCRIPTS, *setup_imports, *extra_platform_tools))
    seed_tools = tuple(name for name in combined_seed if (term_src / "tools" / f"{name}.py").is_file())
    resolved_tools = pt.local_imports(term_src, seed_tools)
    tools_out = term_out / "tools"
    tools_out.mkdir(parents=True, exist_ok=True)
    for mod_name in resolved_tools:
        src_tool = term_src / "tools" / f"{mod_name}.py"
        dst_tool = tools_out / f"{mod_name}.py"
        dst_tool.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_tool, dst_tool)

    if platform == "macos-arm64":
        metal_src = repo_root / "engine" / "metal"
        metal_out = stage_root / "engine" / "metal"
        metal_out.mkdir(parents=True, exist_ok=True)
        setup_mac_src = metal_src / "setup_mac.py"
        if not setup_mac_src.is_file():
            raise FileNotFoundError(f"missing macOS setup script: {setup_mac_src}")
        shutil.copy2(setup_mac_src, metal_out / "setup_mac.py")
        (metal_out / "setup_mac.py").chmod(0o644)
        for tool_name in pt.INSTALLER_METAL_TOOLS:
            src_mt = metal_src / "tools" / f"{tool_name}.py"
            if not src_mt.is_file():
                raise FileNotFoundError(f"missing macOS metal tool: {src_mt}")
            dst_mt = metal_out / "tools" / f"{tool_name}.py"
            dst_mt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_mt, dst_mt)
            dst_mt.chmod(0o644)

    return resolved_tools


def _normalize_dir_list(dirs: Path | Sequence[Path] | None) -> list[Path]:
    if dirs is None:
        return []
    if isinstance(dirs, (Path, str)):
        return [Path(dirs)]
    return [Path(d) for d in dirs if d]


def _is_cuda13_runtime_lib(name: str, platform: str) -> bool:
    if _is_hip_platform(platform):
        return False
    if _is_windows_platform(platform):
        return bool(_CUDA13_WIN_LIB_RE.match(name))
    if _is_linux_platform(platform):
        return bool(_CUDA13_LINUX_LIB_RE.match(name))
    return False


def _cuda13_wheel_packages_for_libs(libs: Sequence[str], platform: str) -> list[str]:
    need_cublas = False
    need_cudart = False
    for name in libs:
        if not _is_cuda13_runtime_lib(name, platform):
            continue
        low = name.lower()
        if "cublas" in low:
            need_cublas = True
        elif "cudart" in low:
            need_cudart = True
    out: list[str] = []
    if need_cublas:
        out.append(CUDA13_RUNTIME_WHEELS[0])
    if need_cudart:
        out.append(CUDA13_RUNTIME_WHEELS[1])
    return out


def _cuda_companion_libs(names: set[str], platform: str) -> list[str]:
    """Return dlopen/LoadLibrary companion CUDA libs (e.g. cublasLt) when cublas is present or needed."""
    if _is_hip_platform(platform):
        return []
    companions: set[str] = set()
    if _is_windows_platform(platform):
        lower_names = {n.lower() for n in names}
        for n in names:
            m = _CUBLAS_WIN_RE.match(n)
            if m:
                lt = f"cublasLt64_{m.group(1)}.dll"
                if lt.lower() not in lower_names:
                    companions.add(lt)
    elif _is_linux_platform(platform):
        for n in names:
            m = _CUBLAS_LINUX_RE.match(n)
            if m:
                lt = f"libcublasLt.so.{m.group(1)}"
                if lt not in names:
                    companions.add(lt)
    return sorted(companions, key=str.lower)


def _expand_cuda_lib_search_dirs(cuda_lib_dirs: Sequence[Path], platform: str) -> list[Path]:
    is_windows = _is_windows_platform(platform)
    sub_candidates = (
        (
            "bin/x64",
            "bin/x86_64",
            "bin",
            "nvidia/cu13/bin/x86_64",
            "nvidia/cu13/bin",
            "nvidia/cublas/bin",
            "nvidia/cuda_runtime/bin",
        )
        if is_windows
        else (
            "lib64",
            "lib",
            "targets/sbsa-linux/lib" if platform == "linux-aarch64" else "targets/x86_64-linux/lib",
            "nvidia/cu13/lib",
            "nvidia/cublas/lib",
            "nvidia/cuda_runtime/lib",
        )
    )
    resolved_dirs: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if "stubs" in {part.lower() for part in p.parts}:
            return
        if p.is_dir() and p not in seen:
            seen.add(p)
            resolved_dirs.append(p)

    for raw in cuda_lib_dirs:
        base = raw.expanduser().resolve()
        if not base.is_dir():
            raise FileNotFoundError(f"--cuda-lib-dir does not exist or is not a directory: {raw}")
        _add(base)
        for sub in sub_candidates:
            _add(base / sub)
    return resolved_dirs


def _is_safe_lib_basename(name: str) -> bool:
    """Return True iff `name` is a single safe library filename (no separators, traversal, or drive)."""
    if not name or name in (".", ".."):
        return False
    if _has_traversal(name):
        return False
    if "/" in name or "\\" in name:
        return False
    if re.match(r"^[A-Za-z]:", name):
        return False
    return True


def _cuda13_wheel_cache_tag(packages: Sequence[str] = CUDA13_RUNTIME_WHEELS) -> str:
    joined = ",".join(packages)
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]
    return f"cuda13-{digest}"


def _wheel_matches_pinned_package(whl_path: Path, packages: Sequence[str] = CUDA13_RUNTIME_WHEELS) -> bool:
    """Return True when `whl_path.name` matches one of the exact pinned `<dist>==<ver>` prefixes."""
    low = whl_path.name.lower()
    if not low.endswith(".whl"):
        return False
    for spec in packages:
        if "==" not in spec:
            continue
        dist, ver = spec.split("==", 1)
        norm_dist = re.sub(r"[-_.]+", "_", dist.strip()).lower()
        prefix = f"{norm_dist}-{ver.strip().lower()}-"
        if low.startswith(prefix):
            return True
    return False


def _read_exact_at(fh: BinaryIO, offset: int, length: int, file_size: int) -> bytes | None:
    if offset < 0 or length < 0 or length > _MAX_BINARY_HEADER_READ or offset + length > file_size:
        return None
    fh.seek(offset)
    chunk = fh.read(length)
    return chunk if len(chunk) == length else None


def _read_cstr_at(fh: BinaryIO, offset: int, limit_end: int) -> str | None:
    if offset < 0 or offset >= limit_end:
        return None
    to_read = min(_MAX_BINARY_CSTR_LEN, limit_end - offset)
    fh.seek(offset)
    chunk = fh.read(to_read)
    nul = chunk.find(b"\0")
    if nul == -1:
        return None
    return chunk[:nul].decode("ascii", "replace")


def _elf_needed_seek(fh: BinaryIO, file_size: int, label: str) -> list[str]:
    """Bounded seek-based ELF DT_NEEDED parser (<64 KiB RAM); rejects corrupt real-size ELFs."""
    if file_size < 64:
        raise _BinaryImportParseError(f"{label}: truncated ELF header ({file_size} bytes)")
    ehdr = _read_exact_at(fh, 0, 64, file_size)
    if ehdr is None or ehdr[:4] != b"\x7fELF":
        raise _BinaryImportParseError(f"{label}: unreadable ELF header")
    ei_class = ehdr[4]
    ei_data = ehdr[5]
    if ei_class not in (1, 2) or ei_data not in (1, 2):
        raise _BinaryImportParseError(f"{label}: invalid ELF class/endianness ({ei_class}, {ei_data})")
    is64 = ei_class == 2
    le = "<" if ei_data == 1 else ">"
    if is64:
        (shoff,) = struct.unpack_from(le + "Q", ehdr, 0x28)
        shentsize, shnum = struct.unpack_from(le + "HH", ehdr, 0x3A)
    else:
        (shoff,) = struct.unpack_from(le + "I", ehdr, 0x20)
        shentsize, shnum = struct.unpack_from(le + "HH", ehdr, 0x2E)

    # Allow ONLY minimal synthetic test stubs (<4096 B with e_shnum == 0) to report zero imports.
    if shnum == 0 and file_size < _SYNTHETIC_STUB_MAX_BYTES:
        return []
    min_sh = 64 if is64 else 40
    if shnum == 0 or shoff == 0 or shnum > 4096 or shentsize < min_sh or shentsize > 1024:
        raise _BinaryImportParseError(
            f"{label}: invalid or missing ELF section headers (file_size={file_size}, shoff={shoff}, shnum={shnum}, shentsize={shentsize})"
        )
    if shoff + shnum * shentsize > file_size:
        raise _BinaryImportParseError(f"{label}: ELF section header table extends past EOF")

    out: list[str] = []
    step = 16 if is64 else 8
    for i in range(shnum):
        sh = _read_exact_at(fh, shoff + i * shentsize, min_sh, file_size)
        if sh is None:
            raise _BinaryImportParseError(f"{label}: truncated ELF section header {i}")
        (stype,) = struct.unpack_from(le + "I", sh, 4)
        if stype != 6:  # SHT_DYNAMIC
            continue
        if is64:
            offset, size, link = struct.unpack_from(le + "QQI", sh, 0x18)
        else:
            offset, size, link = struct.unpack_from(le + "III", sh, 0x10)
        if link >= shnum or offset + size > file_size:
            raise _BinaryImportParseError(f"{label}: invalid SHT_DYNAMIC section (offset={offset}, size={size}, link={link})")
        str_sh = _read_exact_at(fh, shoff + link * shentsize, min_sh, file_size)
        if str_sh is None:
            raise _BinaryImportParseError(f"{label}: unreadable linked .dynstr section header {link}")
        if is64:
            stroff, strsize = struct.unpack_from(le + "QQ", str_sh, 0x18)
        else:
            stroff, strsize = struct.unpack_from(le + "II", str_sh, 0x10)
        if stroff + strsize > file_size:
            raise _BinaryImportParseError(f"{label}: linked .dynstr section extends past EOF")

        remaining = min(size, 4096 * step)
        pos = offset
        done = False
        while remaining >= step and not done:
            chunk_len = min(remaining, (_MAX_BINARY_HEADER_READ // step) * step)
            dyn_bytes = _read_exact_at(fh, pos, chunk_len, file_size)
            if dyn_bytes is None:
                raise _BinaryImportParseError(f"{label}: truncated SHT_DYNAMIC entries")
            for off_in in range(0, len(dyn_bytes) - step + 1, step):
                tag, val = struct.unpack_from(le + ("qQ" if is64 else "iI"), dyn_bytes, off_in)
                if tag == 0:
                    done = True
                    break
                if tag == 1:  # DT_NEEDED
                    nm = _read_cstr_at(fh, stroff + val, stroff + strsize)
                    if nm is None:
                        raise _BinaryImportParseError(f"{label}: out-of-bounds DT_NEEDED string offset {val}")
                    out.append(nm)
            pos += chunk_len
            remaining -= chunk_len
    return out


def _pe_imports_seek(fh: BinaryIO, file_size: int, label: str) -> list[str]:
    """Bounded seek-based PE import + delay-load parser (<64 KiB RAM); rejects corrupt real-size PEs."""
    if file_size < 64:
        raise _BinaryImportParseError(f"{label}: truncated PE/DOS header ({file_size} bytes)")
    dos = _read_exact_at(fh, 0, 64, file_size)
    if dos is None or dos[:2] != b"MZ":
        raise _BinaryImportParseError(f"{label}: unreadable PE/DOS header")
    (pe,) = struct.unpack_from("<I", dos, 0x3C)
    coff = _read_exact_at(fh, pe, 24, file_size)
    if coff is None or coff[:4] != b"PE\0\0":
        raise _BinaryImportParseError(f"{label}: invalid PE signature at offset {pe}")
    (nsec,) = struct.unpack_from("<H", coff, 6)
    (opt_size,) = struct.unpack_from("<H", coff, 20)

    # Allow ONLY minimal synthetic test stubs (<4096 B with opt_size == 0) to report zero imports.
    if opt_size == 0 and file_size < _SYNTHETIC_STUB_MAX_BYTES:
        return []
    opt = pe + 24
    if opt_size < 112 or opt_size > 4096 or nsec == 0 or nsec > 4096:
        raise _BinaryImportParseError(
            f"{label}: invalid PE optional/section header counts (file_size={file_size}, opt_size={opt_size}, nsec={nsec})"
        )
    if opt + opt_size + nsec * 40 > file_size:
        raise _BinaryImportParseError(f"{label}: PE headers extend past EOF")
    opt_bytes = _read_exact_at(fh, opt, opt_size, file_size)
    if opt_bytes is None:
        raise _BinaryImportParseError(f"{label}: unreadable PE optional header")
    (magic,) = struct.unpack_from("<H", opt_bytes, 0)
    if magic not in (0x10B, 0x20B):
        raise _BinaryImportParseError(f"{label}: unsupported PE optional header magic 0x{magic:04x}")
    dd_rel = 112 if magic == 0x20B else 96

    sec_base = opt + opt_size
    sections: list[tuple[int, int, int]] = []
    sec_idx = 0
    while sec_idx < nsec:
        batch = min(nsec - sec_idx, _MAX_BINARY_HEADER_READ // 40)
        sec_chunk = _read_exact_at(fh, sec_base + sec_idx * 40, batch * 40, file_size)
        if sec_chunk is None:
            raise _BinaryImportParseError(f"{label}: truncated PE section table")
        for j in range(batch):
            vsize, va, rsize, raw = struct.unpack_from("<IIII", sec_chunk, j * 40 + 8)
            sections.append((va, max(vsize, rsize), raw))
        sec_idx += batch

    def off(rva: int) -> int | None:
        for va, size, raw in sections:
            if va <= rva < va + size:
                pos = raw + rva - va
                return pos if 0 <= pos < file_size else None
        return None

    names: list[str] = []
    if dd_rel + 16 <= opt_size:
        imp_rva, imp_size = struct.unpack_from("<II", opt_bytes, dd_rel + 8)
        if imp_rva and imp_size:
            o = off(imp_rva)
            if o is None:
                raise _BinaryImportParseError(f"{label}: PE import table RVA 0x{imp_rva:x} outside all sections")
            for _ in range(4096):
                desc = _read_exact_at(fh, o, 20, file_size)
                if desc is None:
                    raise _BinaryImportParseError(f"{label}: truncated PE import descriptor at 0x{o:x}")
                _, _, _, name_rva, _ = struct.unpack_from("<IIIII", desc, 0)
                if not name_rva:
                    break
                name_off = off(name_rva)
                if name_off is None:
                    raise _BinaryImportParseError(f"{label}: PE import DLL name RVA 0x{name_rva:x} outside all sections")
                nm = _read_cstr_at(fh, name_off, file_size)
                if nm is None:
                    raise _BinaryImportParseError(f"{label}: unterminated PE import DLL name at 0x{name_off:x}")
                names.append(nm)
                o += 20

    # Delay-load imports are parsed independently so legacy/unmapped delay-load metadata
    # never discards already-parsed main Import Table entries.
    try:
        if dd_rel + 14 * 8 <= opt_size:
            delay_rva, delay_size = struct.unpack_from("<II", opt_bytes, dd_rel + 13 * 8)
            if delay_rva and delay_size:
                o = off(delay_rva)
                if o is not None:
                    for _ in range(4096):
                        desc = _read_exact_at(fh, o, 32, file_size)
                        if desc is None:
                            break
                        _attrs, name_rva = struct.unpack_from("<II", desc, 0)
                        if not name_rva:
                            break
                        name_off = off(name_rva)
                        if name_off is None:
                            break
                        nm = _read_cstr_at(fh, name_off, file_size)
                        if nm:
                            names.append(nm)
                        o += 32
    except (OSError, struct.error, ValueError):
        pass

    return names


def _read_binary_imports_seek(path: Path, label: str | None = None) -> tuple[str, list[str]]:
    """Read (kind, imported_libs) via bounded seek I/O (<64 KiB RAM). Raises _BinaryImportParseError on corrupt binaries."""
    lbl = label or str(path.name)
    with path.open("rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        if file_size == 0:
            return "", []
        head = fh.read(4)
        if head == b"\x7fELF":
            return "elf", _elf_needed_seek(fh, file_size, lbl)
        if head[:2] == b"MZ":
            return "pe", _pe_imports_seek(fh, file_size, lbl)
    return "", []


def _parse_build_json_lib_dirs(raw_bytes: bytes | None) -> set[str]:
    lib_dirs = {""}
    if not raw_bytes:
        return lib_dirs
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(parsed, dict):
            for entry in parsed.get("lib_dirs", []) or []:
                lib_dirs.add(str(entry).strip("/\\").replace("\\", "/"))
    except (UnicodeDecodeError, ValueError):
        pass
    return lib_dirs


def _is_dep_covered(
    kind: str,
    dep: str,
    *,
    bundled_linux: set[str],
    bundled_win_lower: set[str],
) -> bool:
    if kind == "pe":
        return (
            dep.lower() in bundled_win_lower
            or binary_deps._match(dep, binary_deps.WINDOWS_OS, True)
            or binary_deps._match(dep, binary_deps.WINDOWS_DRIVER, True)
        )
    if kind == "elf":
        return (
            dep in bundled_linux
            or binary_deps._match(dep, binary_deps.LINUX_OS, False)
            or binary_deps._match(dep, binary_deps.LINUX_DRIVER, False)
        )
    return True


def _find_uncovered_in_engine_dir(
    eng_dir: Path,
    platform: str,
    *,
    imports_cache: dict[tuple[str, int, int], tuple[str, list[str]]] | None = None,
) -> list[tuple[str, str]]:
    """Scan staged engine/ with bounded seek I/O and binary_deps allowlists, caching parsed imports."""
    eng_resolved = eng_dir.resolve()
    reg_rels: list[str] = []
    valid_sym_names: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(eng_dir, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not is_ignored_name(d))
        cur = Path(dirpath)
        for fname in sorted(filenames):
            if is_ignored_name(fname):
                continue
            p = cur / fname
            rel = p.relative_to(eng_dir).as_posix()
            if p.is_symlink():
                if _is_windows_platform(platform):
                    continue
                try:
                    target = p.resolve()
                except RuntimeError:
                    continue
                if target.is_file() and (target == eng_resolved or eng_resolved in target.parents):
                    valid_sym_names.add(fname)
            elif p.is_file():
                reg_rels.append(rel)
    if not reg_rels:
        return []

    reg_rels.sort()
    is_windows = _is_windows_platform(platform)
    lib_dirs = {""}
    if is_windows and "BUILD.json" in reg_rels:
        try:
            lib_dirs = _parse_build_json_lib_dirs((eng_dir / "BUILD.json").read_bytes())
        except OSError:
            pass
    bundled_win_lower = {
        Path(r).name.lower()
        for r in reg_rels
        if ("" if Path(r).parent.as_posix() == "." else Path(r).parent.as_posix()) in lib_dirs
    }
    bundled_linux = {Path(r).name for r in reg_rels} | valid_sym_names

    problems: list[tuple[str, str]] = []
    for rel in reg_rels:
        p = eng_dir / rel
        if p.suffix.lower() in _SKIP_DEP_SCAN_SUFFIXES:
            continue
        st = p.stat()
        cache_key = (rel, int(st.st_size), int(st.st_mtime_ns))
        if imports_cache is not None and cache_key in imports_cache:
            kind, names = imports_cache[cache_key]
        else:
            kind, names = _read_binary_imports_seek(p, f"engine/{rel}")
            if imports_cache is not None:
                imports_cache[cache_key] = (kind, names)
        for dep in names:
            if not _is_dep_covered(
                kind,
                dep,
                bundled_linux=bundled_linux,
                bundled_win_lower=bundled_win_lower,
            ):
                problems.append((rel, dep))
    return sorted(set(problems))


def _copy_lib_from_dirs(
    needed: str,
    search_dirs: Sequence[Path],
    eng_out: Path,
    platform: str,
    *,
    check_binary_format: bool,
) -> Path | None:
    """Copy a needed runtime library from local search dirs as a regular file under `eng_out / needed`."""
    if not _is_safe_lib_basename(needed):
        return None
    is_windows = _is_windows_platform(platform)
    candidates: list[Path] = []
    seen_real: set[Path] = set()

    def _queue(cand: Path) -> None:
        if "stubs" in {part.lower() for part in cand.parts}:
            return
        try:
            real = cand.resolve()
        except OSError:
            return
        if not real.is_file() or real in seen_real:
            return
        seen_real.add(real)
        candidates.append(real)

    for sdir in search_dirs:
        if is_windows:
            exact = sdir / needed
            if exact.exists():
                _queue(exact)
            for item in sorted(sdir.iterdir(), key=lambda p: p.name.lower()):
                if item.name.lower() == needed.lower():
                    _queue(item)
        else:
            exact = sdir / needed
            if exact.exists():
                _queue(exact)
    if not is_windows:
        prefix = needed + "."
        for sdir in search_dirs:
            for item in sorted(sdir.iterdir(), key=lambda p: p.name):
                if item.name.startswith(prefix) and _is_shared_lib_name(item.name, platform):
                    _queue(item)

    for real_src in candidates:
        if check_binary_format:
            err = validate_engine_binary_file(real_src, platform)
            if err:
                continue
        dst = eng_out / needed
        shutil.copy2(real_src, dst)
        if not is_windows:
            dst.chmod(0o755)
        return dst
    return None


def _wheel_matches_platform(whl_path: Path, platform: str) -> bool:
    name = whl_path.name
    if not name.lower().endswith(".whl"):
        return False
    parts = name[:-4].split("-")
    if len(parts) < 5:
        return False
    plat_tag = parts[-1].lower()
    if _is_windows_platform(platform):
        return "win_amd64" in plat_tag
    if platform == "linux-x86_64" or platform.startswith("linux-x86_64-"):
        return "x86_64" in plat_tag and ("linux" in plat_tag or "manylinux" in plat_tag)
    if platform == "linux-aarch64":
        return "aarch64" in plat_tag and ("linux" in plat_tag or "manylinux" in plat_tag)
    return False


def _extract_lib_from_wheels(
    needed: str,
    wheel_paths: Sequence[Path],
    eng_out: Path,
    platform: str,
    *,
    check_binary_format: bool,
) -> Path | None:
    """Safely extract a needed runtime library from compatible `.whl` archives into `eng_out / needed`."""
    if not _is_safe_lib_basename(needed):
        return None
    is_windows = _is_windows_platform(platform)
    for whl in sorted(wheel_paths, key=lambda p: p.name):
        if not whl.is_file() or not _wheel_matches_platform(whl, platform):
            continue
        try:
            zf_ctx = zipfile.ZipFile(whl, "r")
        except (OSError, zipfile.BadZipFile):
            continue
        with zf_ctx as zf:
            matches: list[tuple[int, str, zipfile.ZipInfo]] = []
            for zi in zf.infolist():
                if zi.is_dir() or zi.file_size == 0:
                    continue
                if _has_traversal(zi.filename) or stat.S_ISLNK(zi.external_attr >> 16):
                    continue
                norm = _norm_member(zi.filename)
                if not norm:
                    continue
                parts = norm.split("/")
                if any(part.lower() in ("stubs", "include") for part in parts[:-1]):
                    continue
                base = parts[-1]
                if is_windows:
                    if base.lower() == needed.lower():
                        matches.append((0, norm, zi))
                else:
                    if base == needed:
                        matches.append((0, norm, zi))
                    elif base.startswith(needed + ".") and _is_shared_lib_name(base, platform):
                        matches.append((1, norm, zi))
            matches.sort(key=lambda item: (item[0], item[1]))
            for _prio, norm, zi in matches:
                if check_binary_format:
                    with zf.open(zi, "r") as fh:
                        head = fh.read(4096)
                    if validate_binary_bytes(head, platform, f"{whl.name}:{norm}"):
                        continue
                dst = eng_out / needed
                with zf.open(zi, "r") as src_fh, dst.open("wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh, 1 << 20)
                if not is_windows:
                    dst.chmod(0o755)
                return dst
    return None


def _fetch_cuda13_wheels(
    platform: str,
    packages: Sequence[str],
    dest_dir: Path,
    repo_root: Path,
) -> list[Path]:
    """Download pinned CUDA 13.0 runtime wheels into a temp sibling dir, verify zip integrity, and atomically publish."""
    plat_tags = _CUDA_WHEEL_PIP_PLATFORMS.get(platform)
    if not plat_tags:
        raise ValueError(f"CUDA 13 wheel download is unsupported for platform {platform!r}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    constraints = repo_root / "tools" / "packaging" / "constraints-cuda13.0.txt"
    if not constraints.is_file():
        constraints = PACKAGING_DIR / "constraints-cuda13.0.txt"

    tmp_dl = Path(tempfile.mkdtemp(prefix=".dl-cuda13-", dir=str(dest_dir)))
    try:
        cmd = [
            sys.executable, "-m", "pip", "download",
            "--isolated", "--no-cache-dir", "--only-binary=:all:", "--no-deps",
            "--python-version", "3.12",
            "-d", str(tmp_dl),
        ]
        for tag in plat_tags:
            cmd.extend(["--platform", tag])
        if constraints.is_file():
            cmd.extend(["-c", str(constraints)])
        cmd.extend(packages)

        env = {
            **os.environ,
            "PIP_NO_INPUT": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        }
        for key in ("PYTHONHOME", "PYTHONPATH", "PIP_REQUIRE_VIRTUALENV"):
            env.pop(key, None)

        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[:600]
            raise RuntimeError(
                f"failed to download CUDA 13 runtime wheels ({', '.join(packages)}) for {platform}: {detail}"
            )

        published: list[Path] = []
        for whl in sorted(p for p in tmp_dl.glob("*.whl") if p.is_file()):
            if not _wheel_matches_platform(whl, platform) or not _wheel_matches_pinned_package(whl, packages):
                continue
            try:
                with zipfile.ZipFile(whl, "r") as zf:
                    bad_member = zf.testzip()
                    if bad_member is not None:
                        raise RuntimeError(f"corrupt wheel member {bad_member} in {whl.name}")
            except (OSError, zipfile.BadZipFile) as exc:
                raise RuntimeError(f"corrupt downloaded wheel {whl.name}: {exc}") from exc
            final_dst = dest_dir / whl.name
            os.replace(whl, final_dst)
            published.append(final_dst)
        return sorted(published, key=lambda p: p.name)
    finally:
        shutil.rmtree(tmp_dl, ignore_errors=True)


def _has_staged_lib(eng_out: Path, lib_name: str, is_windows: bool) -> bool:
    if not _is_safe_lib_basename(lib_name):
        return False
    if is_windows:
        target_low = lib_name.lower()
        return any(p.name.lower() == target_low for p in eng_out.iterdir())
    p = eng_out / lib_name
    return p.exists() or p.is_symlink()


def _bundle_missing_engine_libs(
    stage_root: Path,
    eng_out: Path,
    staged_rels: list[str],
    platform: str,
    *,
    cuda_lib_dirs: Path | Sequence[Path] | None = None,
    cuda_wheel_dir: Path | None = None,
    fetch_cuda_wheels: bool = False,
    wheel_cache_dir: Path | None = None,
    repo_root: Path = REPO_ROOT_DEFAULT,
    check_binary_format: bool = True,
) -> list[str]:
    """Resolve uncovered engine runtime libraries (e.g. CUDA 13 cuBLAS/cudart) into `eng_out`."""
    is_windows = _is_windows_platform(platform)
    is_hip = _is_hip_platform(platform)
    lib_search_dirs = _expand_cuda_lib_search_dirs(_normalize_dir_list(cuda_lib_dirs), platform)
    wheel_files: list[Path] = []
    if cuda_wheel_dir is not None:
        wdir = Path(cuda_wheel_dir).expanduser().resolve()
        if not wdir.is_dir():
            raise FileNotFoundError(f"--cuda-wheel-dir does not exist or is not a directory: {cuda_wheel_dir}")
        wheel_files = sorted(p for p in wdir.glob("*.whl") if p.is_file())

    fetched_packages: set[str] = set()
    added_rels: list[str] = []
    imports_cache: dict[tuple[str, int, int], tuple[str, list[str]]] = {}
    last_uncovered: list[tuple[str, str]] = []
    need_final_rescan = False

    for _pass in range(8):
        uncovered = _find_uncovered_in_engine_dir(eng_out, platform, imports_cache=imports_cache)
        last_uncovered = uncovered
        all_known_names = {Path(r).name for r in staged_rels} | {Path(r).name for r in added_rels} | {dep for _, dep in uncovered}
        companions = _cuda_companion_libs(all_known_names, platform)
        wanted_required = sorted({dep for _, dep in uncovered}, key=str.lower)
        seen_low = {w.lower() for w in wanted_required}
        wanted_all = wanted_required + [c for c in companions if c.lower() not in seen_low]
        if not wanted_all:
            need_final_rescan = False
            break

        progressed = False
        still_missing_cuda13: list[str] = []
        for lib_name in wanted_all:
            if not _is_safe_lib_basename(lib_name) or _has_staged_lib(eng_out, lib_name, is_windows):
                continue
            copied: Path | None = None
            if lib_search_dirs:
                copied = _copy_lib_from_dirs(
                    lib_name, lib_search_dirs, eng_out, platform, check_binary_format=check_binary_format,
                )
            if copied is None and wheel_files:
                copied = _extract_lib_from_wheels(
                    lib_name, wheel_files, eng_out, platform, check_binary_format=check_binary_format,
                )
            if copied is not None:
                added_rels.append(copied.relative_to(stage_root).as_posix())
                progressed = True
            elif _is_cuda13_runtime_lib(lib_name, platform):
                still_missing_cuda13.append(lib_name)

        if still_missing_cuda13 and fetch_cuda_wheels:
            cache_dest = (
                wheel_cache_dir
                if wheel_cache_dir is not None
                else stage_root.parent / "cuda13-wheels"
            )
            if cache_dest.is_dir():
                cached_wheels = sorted(
                    p for p in cache_dest.glob("*.whl")
                    if p.is_file()
                    and _wheel_matches_platform(p, platform)
                    and _wheel_matches_pinned_package(p, CUDA13_RUNTIME_WHEELS)
                    and zipfile.is_zipfile(p)
                )
                if cached_wheels:
                    wheel_files = sorted(set(wheel_files) | set(cached_wheels), key=lambda p: p.name)
                    for lib_name in list(still_missing_cuda13):
                        if _has_staged_lib(eng_out, lib_name, is_windows):
                            still_missing_cuda13.remove(lib_name)
                            continue
                        hit = _extract_lib_from_wheels(
                            lib_name, cached_wheels, eng_out, platform, check_binary_format=check_binary_format,
                        )
                        if hit is not None:
                            added_rels.append(hit.relative_to(stage_root).as_posix())
                            still_missing_cuda13.remove(lib_name)
                            progressed = True

            needed_pkgs = [
                pkg for pkg in _cuda13_wheel_packages_for_libs(still_missing_cuda13, platform)
                if pkg not in fetched_packages
            ]
            if needed_pkgs:
                fetched_packages.update(needed_pkgs)
                downloaded = _fetch_cuda13_wheels(platform, needed_pkgs, cache_dest, repo_root)
                wheel_files = sorted(set(wheel_files) | set(downloaded), key=lambda p: p.name)
                for lib_name in still_missing_cuda13:
                    if _has_staged_lib(eng_out, lib_name, is_windows):
                        continue
                    hit = _extract_lib_from_wheels(
                        lib_name, downloaded, eng_out, platform, check_binary_format=check_binary_format,
                    )
                    if hit is not None:
                        added_rels.append(hit.relative_to(stage_root).as_posix())
                        progressed = True

        need_final_rescan = progressed
        if not progressed:
            break

    final_uncovered = (
        _find_uncovered_in_engine_dir(eng_out, platform, imports_cache=imports_cache)
        if need_final_rescan
        else last_uncovered
    )
    if final_uncovered:
        detail = ", ".join(f"engine/{rel} -> {dep}" for rel, dep in final_uncovered)
        hint = (
            "Ensure the HIP --engine-dir contains the staged ROCm runtime libraries (e.g. rocm/lib or amdhip64_7.dll) and BUILD.json lib_dirs."
            if is_hip
            else "Pass --cuda-lib-dir <dir>, --cuda-wheel-dir <dir>, or --fetch-cuda-wheels to bundle missing CUDA 13 runtime libraries."
        )
        raise ValueError(
            f"staged engine/ has uncovered runtime library dependencies ({len(final_uncovered)}): {detail}. {hint}"
        )
    return added_rels


def stage_engine_dir(
    engine_dir: Path,
    stage_root: Path,
    platform: str,
    *,
    engine_tree: bool = False,
    check_binary_format: bool = True,
    cuda_lib_dirs: Path | Sequence[Path] | None = None,
    cuda_wheel_dir: Path | None = None,
    fetch_cuda_wheels: bool = False,
    wheel_cache_dir: Path | None = None,
    repo_root: Path = REPO_ROOT_DEFAULT,
) -> list[str]:
    """Validate and copy engine binaries and runtime libraries into `stage_root/engine/`."""
    spec = PLATFORM_SPECS[platform]
    is_windows = _is_windows_platform(platform)
    engine_tree = engine_tree or bool(spec.get("default_engine_tree"))
    engine_bin = spec["engine_bin"]
    optional_bins: tuple[str, ...] = spec["optional_bins"]

    engine_dir = engine_dir.resolve()
    if not engine_dir.is_dir():
        raise FileNotFoundError(f"--engine-dir does not exist or is not a directory: {engine_dir}")

    req_bin = engine_dir / engine_bin
    if req_bin.is_symlink():
        resolved = req_bin.resolve()
        if resolved != engine_dir and engine_dir not in resolved.parents:
            raise ValueError(f"engine binary symlink escapes --engine-dir: {req_bin}")
    if not req_bin.is_file():
        raise FileNotFoundError(f"missing required engine binary for {platform}: {req_bin}")

    if check_binary_format:
        err = validate_engine_binary_file(req_bin, platform)
        if err:
            raise ValueError(err)

    eng_out = stage_root / "engine"
    eng_out.mkdir(parents=True, exist_ok=True)
    staged_rels: list[str] = []

    def _copy_exec(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if not is_windows:
            dst.chmod(0o755)
        staged_rels.append(dst.relative_to(stage_root).as_posix())

    _copy_exec(req_bin, eng_out / engine_bin)

    for opt_name in optional_bins:
        opt_path = engine_dir / opt_name
        if not opt_path.exists():
            continue
        if opt_path.is_symlink():
            resolved = opt_path.resolve()
            if resolved != engine_dir and engine_dir not in resolved.parents:
                raise ValueError(f"optional engine binary symlink escapes --engine-dir: {opt_path}")
        if not opt_path.is_file():
            continue
        if check_binary_format:
            err = validate_engine_binary_file(opt_path, platform)
            if err:
                raise ValueError(err)
        _copy_exec(opt_path, eng_out / opt_name)

    already_names = {engine_bin, *optional_bins}

    if engine_tree:
        for dirpath, dirnames, filenames in os.walk(engine_dir, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if not is_ignored_name(d))
            cur = Path(dirpath)
            for fname in sorted(filenames):
                if is_ignored_name(fname):
                    continue
                src = cur / fname
                rel = src.relative_to(engine_dir)
                if rel.as_posix() in already_names:
                    continue
                dst = eng_out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.is_symlink():
                    if is_windows:
                        raise ValueError(f"symlink not allowed in Windows --engine-dir: {rel.as_posix()}")
                    linkname = os.readlink(src)
                    if not _is_safe_tar_symlink(f"engine/{rel.as_posix()}", linkname):
                        raise ValueError(f"unsafe symlink in --engine-dir: {rel.as_posix()} -> {linkname}")
                    target = (src.parent / linkname).resolve()
                    if not target.exists() or (target != engine_dir and engine_dir not in target.parents):
                        raise ValueError(f"dangling or escaping symlink in --engine-dir: {rel.as_posix()} -> {linkname}")
                    os.symlink(linkname, dst)
                elif src.is_file():
                    shutil.copy2(src, dst)
                staged_rels.append(dst.relative_to(stage_root).as_posix())
    else:
        for item in sorted(engine_dir.iterdir(), key=lambda p: p.name):
            name = item.name
            if name in already_names or is_ignored_name(name):
                continue
            low = name.lower()
            is_lib = _is_shared_lib_name(name, platform)
            is_meta = low == "build.json" or low.startswith("license")
            if not (is_lib or is_meta):
                continue
            dst = eng_out / name
            if item.is_symlink():
                if is_windows:
                    raise ValueError(f"symlink not allowed in Windows --engine-dir: {name}")
                linkname = os.readlink(item)
                if not _is_safe_tar_symlink(f"engine/{name}", linkname):
                    raise ValueError(f"unsafe symlink in --engine-dir: {name} -> {linkname}")
                target = (engine_dir / linkname).resolve()
                if not target.exists() or (target != engine_dir and engine_dir not in target.parents):
                    raise ValueError(f"dangling or escaping symlink in --engine-dir: {name} -> {linkname}")
                os.symlink(linkname, dst)
                staged_rels.append(dst.relative_to(stage_root).as_posix())
            elif item.is_file():
                shutil.copy2(item, dst)
                if is_lib and not is_windows:
                    dst.chmod(0o755)
                elif is_meta and not is_windows:
                    dst.chmod(0o644)
                staged_rels.append(dst.relative_to(stage_root).as_posix())

        tuning_src = engine_dir / "tuning"
        if tuning_src.is_dir() and not tuning_src.is_symlink():
            for tf in sorted(tuning_src.glob("*.txt")):
                if tf.is_file() and not tf.is_symlink():
                    dst = eng_out / "tuning" / tf.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(tf, dst)
                    if not is_windows:
                        dst.chmod(0o644)
                    staged_rels.append(dst.relative_to(stage_root).as_posix())

    # Post-stage integrity check: every symlink inside eng_out must resolve to a real staged member inside eng_out.
    eng_out_resolved = eng_out.resolve()
    for dirpath, _dirnames, filenames in os.walk(eng_out, followlinks=False):
        cur_dir = Path(dirpath)
        for fname in filenames:
            p = cur_dir / fname
            if not p.is_symlink():
                continue
            linkname = os.readlink(p)
            rel_p = p.relative_to(eng_out).as_posix()
            hop_cur = p
            seen: set[Path] = set()
            for _ in range(16):
                if hop_cur in seen:
                    raise ValueError(f"cyclic symlink in staged engine/: {rel_p} -> {linkname}")
                seen.add(hop_cur)
                if not hop_cur.is_symlink():
                    break
                nxt = os.readlink(hop_cur)
                if not _is_safe_tar_symlink(f"engine/{hop_cur.relative_to(eng_out).as_posix()}", nxt):
                    raise ValueError(f"unsafe symlink in staged engine/: {rel_p} -> {nxt}")
                hop_cur = hop_cur.parent / nxt
            else:
                raise ValueError(f"symlink chain too deep in staged engine/: {rel_p} -> {linkname}")
            final_target = hop_cur.resolve()
            if (
                not hop_cur.exists()
                or (final_target != eng_out_resolved and eng_out_resolved not in final_target.parents)
            ):
                raise ValueError(
                    f"dangling engine symlink in staged bundle (target was not staged into engine/): {rel_p} -> {linkname}"
                )

    added_libs = _bundle_missing_engine_libs(
        stage_root,
        eng_out,
        staged_rels,
        platform,
        cuda_lib_dirs=cuda_lib_dirs,
        cuda_wheel_dir=cuda_wheel_dir,
        fetch_cuda_wheels=fetch_cuda_wheels,
        wheel_cache_dir=wheel_cache_dir,
        repo_root=repo_root,
        check_binary_format=check_binary_format,
    )
    staged_rels.extend(added_libs)

    return sorted(set(staged_rels))


def stage_completions(repo_root: Path, stage_root: Path, platform: str) -> list[str]:
    comp_dir = repo_root / COMPLETIONS_REL
    is_windows = _is_windows_platform(platform)
    files = WINDOWS_COMPLETION_FILES if is_windows else POSIX_COMPLETION_FILES
    comp_out = stage_root / "share" / "completions"
    comp_out.mkdir(parents=True, exist_ok=True)
    for cname in files:
        src = comp_dir / cname
        if not src.is_file():
            raise FileNotFoundError(f"missing shell completion file: {src}")
        dst = comp_out / cname
        shutil.copy2(src, dst)
        if not is_windows:
            dst.chmod(0o644)
    return list(files)


def write_deterministic_tar_gz(source_root: Path, out_path: Path, top_prefix: str) -> None:
    entries: list[tuple[str, Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(source_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not is_ignored_name(d))
        filenames = sorted(f for f in filenames if not is_ignored_name(f))
        cur = Path(dirpath)
        rel_dir = cur.relative_to(source_root).as_posix()
        if rel_dir != ".":
            arc = f"{top_prefix}/{rel_dir}" if top_prefix else rel_dir
            entries.append((arc, cur, rel_dir))
        elif top_prefix:
            entries.append((top_prefix, cur, ""))
        for fname in filenames:
            fpath = cur / fname
            rel_file = fpath.relative_to(source_root).as_posix()
            arc = f"{top_prefix}/{rel_file}" if top_prefix else rel_file
            entries.append((arc, fpath, rel_file))

    entries.sort(key=lambda item: item[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        with tmp_path.open("wb") as raw, \
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz, \
                tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for arcname, fspath, rel_inner in entries:
                if _has_traversal(arcname):
                    raise ValueError(f"unsafe archive entry path: {arcname}")
                st = os.lstat(fspath)
                ti = tarfile.TarInfo(name=arcname)
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                if stat.S_ISLNK(st.st_mode):
                    linkname = os.readlink(fspath)
                    if not _is_safe_tar_symlink(arcname, linkname) or not _is_safe_tar_symlink(rel_inner, linkname):
                        raise ValueError(f"unsafe symlink refused in archive: {arcname} -> {linkname}")
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = linkname
                    ti.mode = 0o777
                    ti.size = 0
                    tf.addfile(ti)
                elif stat.S_ISDIR(st.st_mode):
                    ti.type = tarfile.DIRTYPE
                    ti.mode = 0o755
                    ti.size = 0
                    tf.addfile(ti)
                elif stat.S_ISREG(st.st_mode):
                    ti.type = tarfile.REGTYPE
                    ti.mode = 0o755 if (st.st_mode & 0o111) else 0o644
                    ti.size = st.st_size
                    with fspath.open("rb") as fh:
                        tf.addfile(ti, fh)
                else:
                    raise ValueError(f"unsupported file type in staging dir: {fspath}")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def write_deterministic_zip(source_root: Path, out_path: Path, top_prefix: str) -> None:
    entries: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(source_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not is_ignored_name(d))
        filenames = sorted(f for f in filenames if not is_ignored_name(f))
        cur = Path(dirpath)
        for fname in filenames:
            fpath = cur / fname
            rel_file = fpath.relative_to(source_root).as_posix()
            arc = f"{top_prefix}/{rel_file}" if top_prefix else rel_file
            entries.append((arc, fpath))

    entries.sort(key=lambda item: item[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for arcname, fspath in entries:
                if _has_traversal(arcname):
                    raise ValueError(f"unsafe zip archive entry path: {arcname}")
                st = os.lstat(fspath)
                if stat.S_ISLNK(st.st_mode):
                    raise ValueError(f"symlink not allowed in Windows zip archive: {arcname}")
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(f"unsupported file type in Windows zip archive: {fspath}")
                zi = zipfile.ZipInfo(filename=arcname, date_time=(1980, 1, 1, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.create_system = 3  # Unix permissions normalized deterministically across all build hosts
                mode = 0o100755 if (st.st_mode & 0o111) else 0o100644
                zi.external_attr = (mode & 0xFFFF) << 16
                with fspath.open("rb") as src_fh, zf.open(zi, "w") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh, 1 << 20)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _infer_platform_from_filename(archive_path: Path) -> str | None:
    name = archive_path.name
    for plat in sorted(ALL_PLATFORM_ORDER, key=len, reverse=True):
        spec = PLATFORM_SPECS[plat]
        ext = spec["archive_ext"]
        if name == spec["archive_name"]:
            return plat
        if name.startswith("polystrata-") and name.endswith(f"-{plat}{ext}"):
            return plat
    return None


def _write_text_atomic_0644(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _publish_file_atomic_0644(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_path.name}.", suffix=".tmp", dir=str(dst_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst_fh, src_path.open("rb") as src_fh:
            shutil.copyfileobj(src_fh, dst_fh, 1 << 20)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def build_polystrata_bundle(
    platform: str,
    engine_dir: Path,
    out_dir: Path,
    repo_root: Path = REPO_ROOT_DEFAULT,
    *,
    version: str | None = None,
    python_dir: Path | None = None,
    python_cache: Path | None = None,
    skip_python: bool = False,
    skip_deps: bool = False,
    wheelhouse: Path | None = None,
    engine_tree: bool = False,
    check_binary_format: bool = True,
    cuda_lib_dirs: Path | Sequence[Path] | None = None,
    cuda_wheel_dir: Path | None = None,
    fetch_cuda_wheels: bool = False,
    flat: bool = False,
    write_manifest: bool = True,
    commit: str | None = None,
) -> dict[str, Any]:
    if platform not in PLATFORM_SPECS:
        raise ValueError(f"unsupported platform {platform!r}; expected one of {', '.join(ALL_PLATFORM_ORDER)}")

    if platform == "macos-arm64":
        import package_polystrata_macos as mac_pkg  # noqa: PLC0415

        if python_dir is not None and python_dir.resolve().is_file():
            src_arc = python_dir.resolve()
            low = src_arc.name.lower()
            with tempfile.TemporaryDirectory(prefix="polystrata-macos-pyarc-") as py_td:
                unpack_tmp = Path(py_td)
                if low.endswith(".zip"):
                    _extract_zip_safely(src_arc, unpack_tmp)
                elif low.endswith((".tar.gz", ".tgz", ".tar")):
                    _extract_tar_safely(src_arc, unpack_tmp, allow_symlinks=True)
                else:
                    raise ValueError(f"unsupported --python-runtime archive format: {src_arc.name}")
                py_root = _locate_python_root(unpack_tmp, is_windows=False)
                if py_root is None:
                    raise FileNotFoundError(f"--python-runtime archive does not contain bin/python3: {src_arc}")
                return mac_pkg.build_polystrata_macos_archive(
                    engine_dir,
                    out_dir,
                    repo_root,
                    version=version,
                    python_dir=py_root,
                    python_cache=python_cache,
                    skip_python=skip_python,
                    skip_deps=skip_deps,
                    wheelhouse=wheelhouse,
                    flat=flat,
                    write_manifest=write_manifest,
                    commit=commit,
                )

        return mac_pkg.build_polystrata_macos_archive(
            engine_dir,
            out_dir,
            repo_root,
            version=version,
            python_dir=python_dir,
            python_cache=python_cache,
            skip_python=skip_python,
            skip_deps=skip_deps,
            wheelhouse=wheelhouse,
            flat=flat,
            write_manifest=write_manifest,
            commit=commit,
        )

    spec = PLATFORM_SPECS[platform]
    archive_name: str = spec["archive_name"]
    is_windows = _is_windows_platform(platform)

    repo_root = repo_root.resolve()
    engine_dir = engine_dir.resolve()
    out_dir = out_dir.resolve()

    ver = (version or detect_version(repo_root)).strip().lstrip("v")
    if not _VERSION_RE.match(ver) or ".." in ver:
        raise ValueError(f"invalid version string: {ver!r}")

    license_src = repo_root / "LICENSE"
    if not license_src.is_file():
        raise FileNotFoundError(f"missing LICENSE at {license_src}")

    with tempfile.TemporaryDirectory(prefix=f"polystrata-{platform}-stage-") as td:
        staging_parent = Path(td)
        stage = staging_parent / "bundle"
        stage.mkdir(parents=True)

        # 1. Python runtime (+ optional locked wheel install)
        python_bundled, deps_installed, python_meta = stage_python_runtime(
            stage,
            staging_parent,
            platform,
            python_dir=python_dir,
            python_cache=python_cache,
            skip_python=skip_python,
            skip_deps=skip_deps,
            wheelhouse=wheelhouse,
        )

        # 2. Launchers under bin/
        bin_dir = stage / "bin"
        bin_dir.mkdir(parents=True)
        if is_windows:
            (bin_dir / "polystrata.cmd").write_bytes(WINDOWS_CMD_LAUNCHER.encode("utf-8"))
            (bin_dir / "polystrata-direct.ps1").write_bytes(WINDOWS_DIRECT_PS1_LAUNCHER.encode("utf-8"))
        else:
            launcher = bin_dir / "polystrata"
            launcher.write_text(LINUX_LAUNCHER_SCRIPT, encoding="utf-8", newline="\n")
            launcher.chmod(0o755)

        # 3. Engine binaries + runtime shared libraries (including CUDA 13 runtime completion)
        cuda_wheel_cache = (
            python_cache.resolve() / "cuda13-wheels" / _cuda13_wheel_cache_tag() / platform
            if python_cache is not None
            else staging_parent / "cuda13-wheels"
        )
        engine_files = stage_engine_dir(
            engine_dir,
            stage,
            platform,
            engine_tree=engine_tree,
            check_binary_format=check_binary_format,
            cuda_lib_dirs=cuda_lib_dirs,
            cuda_wheel_dir=cuda_wheel_dir,
            fetch_cuda_wheels=fetch_cuda_wheels,
            wheel_cache_dir=cuda_wheel_cache,
            repo_root=repo_root,
        )

        # 4. Terminal source tree (filtered of compiled/dev binary leftovers and serve tests)
        resolved_tools = stage_terminal_tree(repo_root, stage, platform=platform)

        # 5. Shell completions under share/completions/
        completions = stage_completions(repo_root, stage, platform)

        # 6. VERSION, LICENSE, BUILD.json
        (stage / "VERSION").write_text(f"{ver}\n", encoding="utf-8", newline="\n")
        shutil.copy2(license_src, stage / "LICENSE")
        build_meta: dict[str, Any] = {
            "name": "polystrata",
            "version": ver,
            "platform": platform,
            "commit": detect_commit(repo_root, commit),
            "python_bundled": python_bundled,
            "deps_installed": deps_installed,
            "python": python_meta,
            "engine_files": engine_files,
            "terminal_tools": resolved_tools,
            "completions": completions,
        }
        if _is_hip_platform(platform):
            build_meta["backend"] = "hip"
            build_meta["hip_family"] = spec["hip_family"]
        (stage / "BUILD.json").write_text(
            json.dumps(build_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
        )

        # 7. Deterministic archive staged in temp dir and verified BEFORE publishing to out_dir
        staged_archive = staging_parent / archive_name
        top_prefix = "" if flat else f"polystrata-{ver}-{platform}"
        if is_windows:
            write_deterministic_zip(stage, staged_archive, top_prefix)
        else:
            write_deterministic_tar_gz(stage, staged_archive, top_prefix)

        ok, errors, verify_info = verify_polystrata_bundle(
            staged_archive,
            repo_root,
            platform=platform,
            require_python=python_bundled,
            check_binary_format=check_binary_format,
        )
        if not ok:
            raise RuntimeError(f"built {platform} archive failed strict verification: {errors}")

        digest = sha256_file(staged_archive)
        size_bytes = staged_archive.stat().st_size
        archive_path = out_dir / archive_name
        _publish_file_atomic_0644(staged_archive, archive_path)
        verify_info["archive"] = str(archive_path)

    sha_path = out_dir / f"{archive_name}.sha256"
    _write_text_atomic_0644(sha_path, f"{digest}  {archive_name}\n")
    manifest_line = f"{platform} {ver} {archive_name} {digest} {size_bytes}\n"
    manifest_path: Path | None = None
    if write_manifest:
        manifest_path = out_dir / "polystrata-manifest.txt"
        _write_text_atomic_0644(manifest_path, manifest_line)

    return {
        "archive": str(archive_path),
        "sha256_file": str(sha_path),
        "manifest_file": str(manifest_path) if manifest_path is not None else None,
        "manifest_line": manifest_line.strip(),
        "version": ver,
        "platform": platform,
        "sha256": digest,
        "bytes": size_bytes,
        "python_bundled": python_bundled,
        "deps_installed": deps_installed,
        "verify": verify_info,
    }


def _find_terminal_dev_artifacts(rel_paths: list[str]) -> list[str]:
    bad: list[str] = []
    for rel in rel_paths:
        if not rel.startswith("terminal/"):
            continue
        sub_parts = rel[len("terminal/"):].split("/")
        if any(is_repo_dev_artifact(part) for part in sub_parts):
            bad.append(rel)
    return bad


def _verify_linux_tar(
    archive_path: Path,
    platform: str,
    *,
    require_python: bool,
    check_binary_format: bool,
    info: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    raw_members: list[tuple[str, tarfile.TarInfo]] = []
    traversal: list[str] = []
    appledouble: list[str] = []
    junk_files: list[str] = []
    hardlinks: list[str] = []
    special_nodes: list[str] = []

    try:
        tf_ctx = tarfile.open(archive_path, "r:gz")
    except (OSError, tarfile.TarError) as exc:
        return [f"cannot open archive as tar.gz: {exc}"]

    with tf_ctx as tf:
        for member in tf.getmembers():
            if _has_traversal(member.name):
                traversal.append(member.name)
            norm = _norm_member(member.name)
            if not norm:
                continue
            parts = norm.split("/")
            base = parts[-1]
            if base.startswith("._") or "__MACOSX" in parts:
                appledouble.append(norm)
            elif (
                base in (".DS_Store", ".pytest_cache", ".mypy_cache", ".ruff_cache")
                or "__pycache__" in parts
                or any(p in (".pytest_cache", ".mypy_cache", ".ruff_cache") for p in parts)
                or base.lower().endswith((".pyc", ".pyo"))
            ):
                junk_files.append(norm)
            if member.islnk():
                hardlinks.append(norm)
            elif not (member.isfile() or member.isdir() or member.issym()):
                special_nodes.append(norm)
            raw_members.append((norm, member))

        if traversal:
            errors.append(f"path traversal entries found ({len(traversal)}): {traversal[:5]}")
        if appledouble:
            errors.append(f"AppleDouble entries found ({len(appledouble)}): {appledouble[:5]}")
        if junk_files:
            errors.append(f"disallowed cache/metadata entries found ({len(junk_files)}): {junk_files[:5]}")
        if hardlinks:
            errors.append(f"hardlink entries found ({len(hardlinks)}): {hardlinks[:5]}")
        if special_nodes:
            errors.append(f"disallowed special node entries found ({len(special_nodes)}): {special_nodes[:5]}")

        top_segments = {
            norm.split("/", 1)[0]
            for norm, member in raw_members
            if not _has_traversal(member.name)
        }
        prefix = ""
        if len(top_segments) == 1:
            candidate = next(iter(top_segments))
            if any("/" in norm for norm, member in raw_members if not _has_traversal(member.name)) and candidate not in ("bin", "engine", "terminal", "python", "share"):
                prefix = candidate + "/"
        info["top_prefix"] = prefix.rstrip("/")

        files_in_tar: dict[str, tarfile.TarInfo] = {}
        dirs_in_tar: set[str] = set()
        symlinks_in_tar: dict[str, str] = {}
        escaping_symlinks: list[str] = []

        for norm, member in raw_members:
            rel = norm[len(prefix):] if prefix and norm.startswith(prefix) else ("" if prefix and norm == prefix.rstrip("/") else norm)
            if not rel:
                continue
            if member.isfile():
                files_in_tar[rel] = member
            elif member.isdir():
                dirs_in_tar.add(rel)
            elif member.issym():
                if not _is_safe_tar_symlink(norm, member.linkname) or not _is_safe_tar_symlink(rel, member.linkname):
                    escaping_symlinks.append(f"{norm} -> {member.linkname}")
                else:
                    symlinks_in_tar[rel] = member.linkname

        info.update(
            file_count=len(files_in_tar),
            symlink_count=len(symlinks_in_tar),
            escaping_symlink_count=len(escaping_symlinks),
            hardlink_count=len(hardlinks),
            appledouble_count=len(appledouble),
            traversal_count=len(traversal),
        )

        if escaping_symlinks:
            errors.append(f"escaping or unsafe symlink entries found ({len(escaping_symlinks)}): {escaping_symlinks[:5]}")

        # Verify every engine/* symlink resolves to an actual member inside the tar archive (no dangling/cyclic links).
        dangling_engine_symlinks: list[str] = []
        valid_engine_symlink_names: set[str] = set()
        for rel_link, link_target in sorted(symlinks_in_tar.items()):
            if not rel_link.startswith("engine/"):
                continue
            cur = rel_link
            visited: set[str] = set()
            resolved_ok = False
            resolved_is_file = False
            for _ in range(16):
                if cur in visited:
                    break
                visited.add(cur)
                nxt = _resolve_symlink_inside(cur, symlinks_in_tar[cur])
                if nxt is None:
                    break
                if nxt in files_in_tar or nxt in dirs_in_tar:
                    resolved_ok = True
                    resolved_is_file = nxt in files_in_tar
                    break
                if nxt in symlinks_in_tar:
                    cur = nxt
                    continue
                break
            if not resolved_ok:
                dangling_engine_symlinks.append(f"{rel_link} -> {link_target}")
            elif resolved_is_file:
                valid_engine_symlink_names.add(rel_link.rsplit("/", 1)[-1])
        if dangling_engine_symlinks:
            errors.append(
                f"dangling or cyclic engine symlink entries found ({len(dangling_engine_symlinks)}): "
                f"{dangling_engine_symlinks[:5]}"
            )

        required_files = (
            "bin/polystrata",
            "engine/strata-poly",
            "terminal/polystrata.py",
            "terminal/setup.py",
            "terminal/requirements.txt",
            "terminal/tools/chat.py",
            "terminal/tools/highlight.py",
            "share/completions/polystrata.bash",
            "share/completions/_polystrata",
            "share/completions/polystrata.fish",
            "VERSION",
            "BUILD.json",
            "LICENSE",
        )
        for req in required_files:
            if req not in files_in_tar:
                errors.append(f"missing required archive entry: {req}")

        for exe in ("bin/polystrata", "engine/strata-poly"):
            m = files_in_tar.get(exe)
            if m is not None and (m.mode & 0o111) == 0:
                errors.append(f"required executable missing +x permission bit: {exe} (mode={oct(m.mode)})")

        for opt_exe in ("engine/strata-vision", "engine/strata-vision-hip", "engine/strata-omni"):
            m = files_in_tar.get(opt_exe)
            if m is not None and (m.mode & 0o111) == 0:
                errors.append(f"optional executable missing +x permission bit: {opt_exe} (mode={oct(m.mode)})")

        if check_binary_format:
            for bin_rel in ("engine/strata-poly", "engine/strata-vision", "engine/strata-vision-hip", "engine/strata-omni"):
                m = files_in_tar.get(bin_rel)
                if m is not None:
                    fh = tf.extractfile(m)
                    head = fh.read(4096) if fh is not None else b""
                    err = validate_binary_bytes(head, platform, bin_rel)
                    if err:
                        errors.append(err)

        engine_reg_members = [
            (rel[len("engine/"):], m)
            for rel, m in sorted(files_in_tar.items())
            if rel.startswith("engine/") and len(rel) > len("engine/")
        ]
        uncovered_deps: list[tuple[str, str]] = []
        if engine_reg_members:
            bundled_linux = {sub_rel.rsplit("/", 1)[-1] for sub_rel, _ in engine_reg_members} | valid_engine_symlink_names
            with tempfile.TemporaryDirectory(prefix="polystrata-verify-bin-") as dep_td:
                tmp_bin = Path(dep_td) / "member"
                for sub_rel, member in engine_reg_members:
                    if _has_traversal(sub_rel) or member.size == 0:
                        continue
                    if Path(sub_rel).suffix.lower() in _SKIP_DEP_SCAN_SUFFIXES:
                        continue
                    src_fh = tf.extractfile(member)
                    if src_fh is None:
                        continue
                    head = src_fh.read(4)
                    if head != b"\x7fELF":
                        continue
                    try:
                        with tmp_bin.open("wb") as out_fh:
                            out_fh.write(head)
                            shutil.copyfileobj(src_fh, out_fh, 1 << 20)
                        kind, names = _read_binary_imports_seek(tmp_bin, f"engine/{sub_rel}")
                    except _BinaryImportParseError as exc:
                        errors.append(f"failed to parse binary imports for engine/{sub_rel}: {exc}")
                        continue
                    finally:
                        tmp_bin.unlink(missing_ok=True)
                    for dep in names:
                        if not _is_dep_covered(
                            kind,
                            dep,
                            bundled_linux=bundled_linux,
                            bundled_win_lower=set(),
                        ):
                            uncovered_deps.append((sub_rel, dep))
            uncovered_deps = sorted(set(uncovered_deps))
        info["uncovered_engine_deps"] = [f"engine/{rel} -> {dep}" for rel, dep in uncovered_deps]
        if uncovered_deps:
            sample = ", ".join(f"engine/{rel} -> {dep}" for rel, dep in uncovered_deps[:10])
            if len(uncovered_deps) > 10:
                sample += f" (+{len(uncovered_deps) - 10} more)"
            errors.append(
                f"uncovered engine shared library dependencies ({len(uncovered_deps)}): {sample}"
            )

        serve_tests = [
            k for k in files_in_tar
            if k.startswith("terminal/serve/") and is_serve_test_name(k.rsplit("/", 1)[-1])
        ]
        if serve_tests:
            errors.append(f"unexpected test files under terminal/serve/: {serve_tests[:5]}")

        dev_leaks = _find_terminal_dev_artifacts(sorted(files_in_tar))
        if dev_leaks:
            errors.append(f"disallowed compiled/dev artifacts under terminal/: {dev_leaks[:5]}")

        build_json: dict[str, Any] | None = None
        bj_member = files_in_tar.get("BUILD.json")
        if bj_member is not None:
            fh = tf.extractfile(bj_member)
            try:
                parsed = json.loads((fh.read() if fh is not None else b"").decode("utf-8"))
                if not isinstance(parsed, dict):
                    errors.append("BUILD.json root must be a JSON object")
                else:
                    build_json = parsed
                    info["build_json"] = build_json
                    if build_json.get("platform") != platform:
                        errors.append(
                            f"BUILD.json platform mismatch: got {build_json.get('platform')!r}, expected {platform!r}"
                        )
            except Exception as exc:
                errors.append(f"invalid BUILD.json: {exc}")

        if require_python:
            py_target: tarfile.TarInfo | None = None
            if "python/bin/python3" in files_in_tar:
                py_target = files_in_tar["python/bin/python3"]
            elif "python/bin/python3" in symlinks_in_tar:
                resolved = _resolve_symlink_inside("python/bin/python3", symlinks_in_tar["python/bin/python3"])
                if resolved and resolved in files_in_tar:
                    py_target = files_in_tar[resolved]
            if py_target is None:
                errors.append("missing bundled Python runtime entry: python/bin/python3")
            elif (py_target.mode & 0o111) == 0:
                errors.append("bundled python/bin/python3 is not executable")
            if build_json is not None and build_json.get("python_bundled") is not True:
                errors.append("BUILD.json reports python_bundled != true while require_python=True")

    return errors


def _verify_windows_zip(
    archive_path: Path,
    *,
    platform: str = "windows-x86_64",
    require_python: bool,
    check_binary_format: bool,
    info: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    traversal: list[str] = []
    backslash_entries: list[str] = []
    symlinks: list[str] = []
    appledouble: list[str] = []
    junk_files: list[str] = []
    raw_entries: list[tuple[str, zipfile.ZipInfo]] = []

    try:
        zf_ctx = zipfile.ZipFile(archive_path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        return [f"cannot open archive as zip: {exc}"]

    with zf_ctx as zf:
        infos = zf.infolist()
        if not infos:
            return ["zip archive is empty"]

        for zi in infos:
            raw = zi.filename
            if "\\" in raw:
                backslash_entries.append(raw)
            if _has_traversal(raw):
                traversal.append(raw)
            if stat.S_ISLNK(zi.external_attr >> 16):
                symlinks.append(raw)
            norm = _norm_member(raw)
            if not norm:
                continue
            parts = norm.split("/")
            base = parts[-1]
            if base.startswith("._") or "__MACOSX" in parts:
                appledouble.append(norm)
            elif (
                base in (".DS_Store", ".pytest_cache", ".mypy_cache", ".ruff_cache")
                or "__pycache__" in parts
                or any(p in (".pytest_cache", ".mypy_cache", ".ruff_cache") for p in parts)
                or base.lower().endswith((".pyc", ".pyo"))
            ):
                junk_files.append(norm)
            raw_entries.append((norm, zi))

        if traversal:
            errors.append(f"path traversal entries found ({len(traversal)}): {traversal[:5]}")
        if backslash_entries:
            errors.append(f"non-POSIX backslash paths in zip ({len(backslash_entries)}): {backslash_entries[:5]}")
        if symlinks:
            errors.append(f"symlink entries disallowed in Windows zip ({len(symlinks)}): {symlinks[:5]}")
        if appledouble:
            errors.append(f"AppleDouble entries found ({len(appledouble)}): {appledouble[:5]}")
        if junk_files:
            errors.append(f"disallowed cache/metadata entries found ({len(junk_files)}): {junk_files[:5]}")

        top_segments = {
            norm.split("/", 1)[0]
            for norm, zi in raw_entries
            if not _has_traversal(zi.filename)
        }
        prefix = ""
        if len(top_segments) == 1:
            candidate = next(iter(top_segments))
            if any("/" in norm for norm, zi in raw_entries if not _has_traversal(zi.filename)) and candidate not in ("bin", "engine", "terminal", "python", "share"):
                prefix = candidate + "/"
        info["top_prefix"] = prefix.rstrip("/")

        files_in_zip: dict[str, zipfile.ZipInfo] = {}
        for norm, zi in raw_entries:
            if zi.is_dir():
                continue
            rel = norm[len(prefix):] if prefix and norm.startswith(prefix) else ("" if prefix and norm == prefix.rstrip("/") else norm)
            if not rel:
                continue
            files_in_zip[rel] = zi

        info.update(
            file_count=len(files_in_zip),
            symlink_count=len(symlinks),
            appledouble_count=len(appledouble),
            traversal_count=len(traversal),
        )

        if "bin/polystrata.ps1" in files_in_zip:
            errors.append(
                "forbidden entry bin/polystrata.ps1 found (PowerShell would execute it ahead of bin/polystrata.cmd "
                "and fail under Restricted execution policy; use bin/polystrata-direct.ps1 instead)"
            )

        required_files = (
            "bin/polystrata.cmd",
            "bin/polystrata-direct.ps1",
            "engine/strata-poly.exe",
            "terminal/polystrata.py",
            "terminal/setup.py",
            "terminal/requirements.txt",
            "terminal/tools/chat.py",
            "terminal/tools/highlight.py",
            "share/completions/polystrata.ps1",
            "VERSION",
            "BUILD.json",
            "LICENSE",
        )
        for req in required_files:
            if req not in files_in_zip:
                errors.append(f"missing required archive entry: {req}")

        if "bin/polystrata.cmd" in files_in_zip:
            with zf.open(files_in_zip["bin/polystrata.cmd"], "r") as fh:
                cmd_bytes = fh.read(1 << 20)
            if cmd_bytes.startswith(b"\xef\xbb\xbf"):
                errors.append("bin/polystrata.cmd must be UTF-8 without BOM")
            cmd_text = cmd_bytes.decode("utf-8", errors="replace")
            if "chcp 65001" not in cmd_text or "%ERRORLEVEL%" not in cmd_text:
                errors.append("bin/polystrata.cmd missing required UTF-8 (chcp 65001) or %ERRORLEVEL% propagation")

        if check_binary_format:
            for bin_rel in ("engine/strata-poly.exe", "engine/strata-vision.exe", "engine/strata-vision-hip.exe", "engine/strata-omni.exe"):
                zi = files_in_zip.get(bin_rel)
                if zi is not None:
                    with zf.open(zi, "r") as fh:
                        head = fh.read(4096)
                    err = validate_binary_bytes(head, platform, bin_rel)
                    if err:
                        errors.append(err)

        engine_zip_members = [
            (rel[len("engine/"):], zi)
            for rel, zi in sorted(files_in_zip.items())
            if rel.startswith("engine/") and len(rel) > len("engine/")
        ]
        uncovered_deps: list[tuple[str, str]] = []
        if engine_zip_members:
            eng_bj_info = files_in_zip.get("engine/BUILD.json")
            eng_bj_bytes: bytes | None = None
            if eng_bj_info is not None:
                with zf.open(eng_bj_info, "r") as bj_fh:
                    eng_bj_bytes = bj_fh.read(1 << 20)
            lib_dirs = _parse_build_json_lib_dirs(eng_bj_bytes)
            bundled_win_lower = {
                Path(sub_rel).name.lower()
                for sub_rel, _ in engine_zip_members
                if ("" if Path(sub_rel).parent.as_posix() == "." else Path(sub_rel).parent.as_posix()) in lib_dirs
            }
            with tempfile.TemporaryDirectory(prefix="polystrata-verify-bin-") as dep_td:
                tmp_bin = Path(dep_td) / "member"
                for sub_rel, zi in engine_zip_members:
                    if _has_traversal(sub_rel) or zi.file_size == 0:
                        continue
                    if Path(sub_rel).suffix.lower() in _SKIP_DEP_SCAN_SUFFIXES:
                        continue
                    with zf.open(zi, "r") as src_fh:
                        head = src_fh.read(2)
                        if head != b"MZ":
                            continue
                        try:
                            with tmp_bin.open("wb") as out_fh:
                                out_fh.write(head)
                                shutil.copyfileobj(src_fh, out_fh, 1 << 20)
                            kind, names = _read_binary_imports_seek(tmp_bin, f"engine/{sub_rel}")
                        except _BinaryImportParseError as exc:
                            errors.append(f"failed to parse binary imports for engine/{sub_rel}: {exc}")
                            continue
                        finally:
                            tmp_bin.unlink(missing_ok=True)
                    for dep in names:
                        if not _is_dep_covered(
                            kind,
                            dep,
                            bundled_linux=set(),
                            bundled_win_lower=bundled_win_lower,
                        ):
                            uncovered_deps.append((sub_rel, dep))
            uncovered_deps = sorted(set(uncovered_deps))
        info["uncovered_engine_deps"] = [f"engine/{rel} -> {dep}" for rel, dep in uncovered_deps]
        if uncovered_deps:
            sample = ", ".join(f"engine/{rel} -> {dep}" for rel, dep in uncovered_deps[:10])
            if len(uncovered_deps) > 10:
                sample += f" (+{len(uncovered_deps) - 10} more)"
            errors.append(
                f"uncovered engine shared library dependencies ({len(uncovered_deps)}): {sample}"
            )

        serve_tests = [
            k for k in files_in_zip
            if k.startswith("terminal/serve/") and is_serve_test_name(k.rsplit("/", 1)[-1])
        ]
        if serve_tests:
            errors.append(f"unexpected test files under terminal/serve/: {serve_tests[:5]}")

        dev_leaks = _find_terminal_dev_artifacts(sorted(files_in_zip))
        if dev_leaks:
            errors.append(f"disallowed compiled/dev artifacts under terminal/: {dev_leaks[:5]}")

        build_json: dict[str, Any] | None = None
        bj_info = files_in_zip.get("BUILD.json")
        if bj_info is not None:
            try:
                with zf.open(bj_info, "r") as fh:
                    parsed = json.loads(fh.read(4 << 20).decode("utf-8"))
                if not isinstance(parsed, dict):
                    errors.append("BUILD.json root must be a JSON object")
                else:
                    build_json = parsed
                    info["build_json"] = build_json
                    if build_json.get("platform") != platform:
                        errors.append(
                            f"BUILD.json platform mismatch: got {build_json.get('platform')!r}, expected {platform!r}"
                        )
            except Exception as exc:
                errors.append(f"invalid BUILD.json: {exc}")

        if require_python:
            if "python/python.exe" not in files_in_zip:
                errors.append("missing bundled Python runtime entry: python/python.exe")
            if build_json is not None and build_json.get("python_bundled") is not True:
                errors.append("BUILD.json reports python_bundled != true while require_python=True")

    return errors


def verify_polystrata_bundle(
    archive_path: Path,
    repo_root: Path = REPO_ROOT_DEFAULT,
    *,
    platform: str | None = None,
    require_python: bool = True,
    check_binary_format: bool = True,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Strictly verify a built PolyStrata bundle archive (.tar.gz or .zip)."""
    archive_path = Path(archive_path)
    repo_root = Path(repo_root)
    plat = platform or _infer_platform_from_filename(archive_path)
    if plat is None:
        return (
            False,
            [f"cannot infer platform from archive filename {archive_path.name!r}; pass --platform"],
            {"archive": str(archive_path)},
        )
    if plat not in PLATFORM_SPECS:
        return False, [f"unsupported platform: {plat!r}"], {"archive": str(archive_path), "platform": plat}

    if plat == "macos-arm64":
        import package_polystrata_macos as mac_pkg  # noqa: PLC0415

        return mac_pkg.verify_polystrata_macos_archive(archive_path, repo_root, require_python=require_python)

    info: dict[str, Any] = {
        "archive": str(archive_path),
        "platform": plat,
        "require_python": require_python,
    }
    if not archive_path.is_file():
        return False, [f"archive not found: {archive_path}"], info

    size_bytes = archive_path.stat().st_size
    info["bytes"] = size_bytes
    errors: list[str] = []
    if size_bytes == 0:
        errors.append("archive is empty (0 bytes)")
    elif size_bytes >= MAX_ARCHIVE_BYTES:
        errors.append(f"archive exceeds 2 GiB limit ({size_bytes} bytes)")

    if _is_windows_platform(plat):
        errors.extend(
            _verify_windows_zip(
                archive_path,
                platform=plat,
                require_python=require_python,
                check_binary_format=check_binary_format,
                info=info,
            )
        )
    else:
        errors.extend(
            _verify_linux_tar(
                archive_path,
                plat,
                require_python=require_python,
                check_binary_format=check_binary_format,
                info=info,
            )
        )

    return len(errors) == 0, errors, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build or strictly verify self-contained PolyStrata release bundles (Linux, Windows, macOS).",
    )
    ap.add_argument("--verify", type=Path, default=None, help="Verify an existing PolyStrata bundle archive")
    ap.add_argument(
        "--platform",
        choices=list(ALL_PLATFORM_ORDER),
        default=None,
        help="Target platform (required for build; inferred from filename for --verify if omitted)",
    )
    ap.add_argument("--engine-dir", type=Path, default=None, help="Directory holding engine binary (strata-poly[.exe]) and runtime libs")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for archive, .sha256, and optional manifest")
    ap.add_argument("--repo", type=Path, default=REPO_ROOT_DEFAULT, help="PolyStrata repository root")
    ap.add_argument("--version", default=None, help="Release version string (default: inferred from repo)")
    ap.add_argument(
        "--python-runtime", "--python-dir", dest="python_dir", type=Path, default=None,
        help="Existing standalone/embeddable CPython directory or archive (.tar.gz / .zip) to bundle",
    )
    ap.add_argument("--python-cache", type=Path, default=None, help="Cache directory for pinned CPython download")
    ap.add_argument("--wheelhouse", type=Path, default=None, help="Offline wheelhouse for locked runtime deps")
    ap.add_argument(
        "--cuda-lib-dir", action="append", type=Path, default=None,
        help="Local directory holding CUDA runtime libraries (e.g. cublas64_13.dll / libcublas.so.13) to bundle into engine/ (repeatable)",
    )
    ap.add_argument(
        "--cuda-wheel-dir", type=Path, default=None,
        help="Offline directory holding NVIDIA CUDA 13 .whl files (nvidia-cublas, nvidia-cuda-runtime) to extract missing libs into engine/",
    )
    ap.add_argument(
        "--fetch-cuda-wheels", action="store_true",
        help="Download pinned CUDA 13.0 runtime wheels (nvidia-cublas==13.0.2.14, nvidia-cuda-runtime==13.0.96) when engine/ is missing CUDA 13 libs",
    )
    ap.add_argument("--skip-python", action="store_true", help="Omit bundled Python runtime (launcher falls back to system Python 3.10+)")
    ap.add_argument("--skip-deps", action="store_true", help="Skip locked wheel installation into bundled Python (layout/cross-platform tests only)")
    ap.add_argument("--engine-tree", action="store_true", help="Recursively include all regular files under --engine-dir (e.g. ROCm device trees)")
    ap.add_argument("--skip-binary-check", action="store_true", help="Skip ELF/PE binary magic check on engine executables (test stubs only)")
    ap.add_argument("--no-require-python", action="store_true", help="With --verify: do not require bundled Python inside the archive")
    ap.add_argument("--flat", action="store_true", help="Do not wrap archive entries in a top-level polystrata-<ver>-<platform>/ directory")
    ap.add_argument("--no-manifest", action="store_true", help="Do not write a single-platform polystrata-manifest.txt next to the archive")
    ap.add_argument("--commit", default=None, help="Build commit SHA recorded in BUILD.json")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    if args.verify is not None:
        ok, errors, info = verify_polystrata_bundle(
            args.verify,
            args.repo,
            platform=args.platform,
            require_python=not args.no_require_python,
            check_binary_format=not args.skip_binary_check,
        )
        if args.json:
            print(json.dumps({"ok": ok, "errors": errors, "info": info}, indent=2))
        else:
            status = "PASS" if ok else "FAIL"
            print(
                f"[{status}] {args.verify.name}: platform={info.get('platform', 'unknown')} "
                f"files={info.get('file_count', 0)}"
            )
            for err in errors:
                print(f"  ERROR: {err}", file=sys.stderr)
        return 0 if ok else 1

    if args.platform is None or args.engine_dir is None or args.out is None:
        ap.error("--platform, --engine-dir, and --out are required unless --verify is passed")

    result = build_polystrata_bundle(
        args.platform,
        args.engine_dir,
        args.out,
        args.repo,
        version=args.version,
        python_dir=args.python_dir,
        python_cache=args.python_cache,
        skip_python=args.skip_python,
        skip_deps=args.skip_deps,
        wheelhouse=args.wheelhouse,
        engine_tree=args.engine_tree,
        check_binary_format=not args.skip_binary_check,
        cuda_lib_dirs=args.cuda_lib_dir,
        cuda_wheel_dir=args.cuda_wheel_dir,
        fetch_cuda_wheels=args.fetch_cuda_wheels,
        flat=args.flat,
        write_manifest=not args.no_manifest,
        commit=args.commit,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Built {result['archive']} ({result['bytes']} bytes, sha256={result['sha256']})")
        print(f"Manifest: {result['manifest_line']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

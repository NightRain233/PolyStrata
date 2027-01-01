#!/usr/bin/env python3
"""Portable, zero-dependency release acceptance and Release Notes CLI for PolyStrata.

Subcommands:
  preflight     Inspect host OS/arch, free RAM/swap, and optional NVIDIA GPU state.
  verify        Verify an installed PolyStrata bundle under a clean stock OS environment.
  render-notes  Render Two-Tier Pyramid Markdown release notes from structured JSON inputs.

Pure Python 3.10+ stdlib only; reuses `tools/packaging/binary_deps.py` for PE/ELF/Mach-O checks.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

PACKAGING_DIR = Path(__file__).resolve().parent
if str(PACKAGING_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGING_DIR))

import binary_deps  # noqa: E402

SCHEMA_VERSION = 1

CLEAN_ENV_STRIP_PREFIXES: tuple[str, ...] = (
    "STRATA_",
    "POLYSTRATA_",
    "CUDA_",
    "CUBLAS",
    "ROCM_",
    "HIP_",
    "HSA_",
    "SYCL_",
    "ONEAPI_",
    "DYLD_",
)
CLEAN_ENV_STRIP_EXACT: frozenset[str] = frozenset({
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "PYTHONPATH",
    "PYTHONHOME",
})
POSIX_STOCK_PATH = "/usr/bin:/bin"
WINDOWS_STOCK_PATH = (
    r"C:\Windows\system32;C:\Windows;C:\Windows\System32\Wbem;"
    r"C:\Windows\System32\WindowsPowerShell\v1.0"
)
POSIX_PRESERVE_KEYS: tuple[str, ...] = ("HOME", "USER", "LANG", "LC_ALL", "TMPDIR")
WINDOWS_PRESERVE_KEYS: tuple[str, ...] = (
    "SYSTEMROOT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
)

WINDOWS_MISSING_DLL_EXIT_CODES: frozenset[int] = frozenset({
    0xC0000135,      # 3221225781 (unsigned 32-bit STATUS_DLL_NOT_FOUND)
    -1073741515,     # signed 32-bit STATUS_DLL_NOT_FOUND
})

REQUIRED_MTL4_WEAK_SYMBOLS: tuple[str, ...] = (
    "_OBJC_CLASS_$_MTL4CommandQueueDescriptor",
    "_OBJC_CLASS_$_MTL4ArgumentTableDescriptor",
    "_OBJC_CLASS_$_MTL4CommitOptions",
)

WINDOWS_CUDA13_REQUIRED_DLLS: tuple[str, ...] = (
    "cublas64_13.dll",
    "cublasLt64_13.dll",
)

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SHA256SUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")
_LDD_NOT_FOUND_RE = re.compile(r"^\s*([^\s=>]+)\s*=>\s*not found\b")
_LINUX_MISSING_LIBCUDA_RE = re.compile(
    r"(?:error while loading shared libraries:\s*libcuda\.so\.1\b|"
    r"\blibcuda\.so\.1\b[^\n]*cannot open shared object file)",
    re.IGNORECASE,
)
_RUNPATH_LINE_RE = re.compile(r"\((?:RUNPATH|RPATH)\).*?\[([^\]]*)\]")
_DOCTOR_FAIL_SUMMARY_RE = re.compile(r"\b(\d+)\s+fail\b", re.IGNORECASE)
_DOCTOR_FAIL_BADGE_RE = re.compile(r"^\s*\[\s*FAIL\s*\]", re.MULTILINE | re.IGNORECASE)
_UPDATE_AVAILABLE_RE = re.compile(r"\b(?:is|update)\s+available\b", re.IGNORECASE)
_TBD_RE = re.compile(r"\bTBD\b", re.IGNORECASE)

_PERF_CLAIM_RE = re.compile(
    r"(?:\btok/s\b|\btokens?/s\b|\bms\b|\bfaster\b|\bspeedup\b|\bthroughput\b|"
    r"\blatency\b|\bttft\b|\bprefill\b|\bdecode\b|\d+(?:\.\d+)?\s*(?:%|x\b))",
    re.IGNORECASE,
)
_CONCRETE_HARDWARE_RE = re.compile(
    r"(?:\bApple\s+M[1-9]\w*|\bM[1-9]\s*(?:Pro|Max|Ultra)?\b|\bRTX\s*\d{3,4}\w*|"
    r"\bGTX\s*\d{3,4}\w*|\bRX\s*\d{3,4}\w*|\bR\d{4}\b|\bA(?:100|4000|5000|6000|\d{3,4})\b|"
    r"\bH[12]00\b|\bB[12]00\b|\bL40S?\b|\bGB10\b|\bDGX\s+Spark\b|\bStrix\s+Halo\b|"
    r"\bArc\s+[AB]\d{2,3}\b|\bMI\d{3}\w*|\bRadeon\s+\S+)",
    re.IGNORECASE,
)
_CONCRETE_MODEL_RE = re.compile(
    r"(?:\bQwen[\w.-]*|\bGLM[\w.-]*|\bDeepSeek[\w.-]*|\bGemma[\w.-]*|\bLlama[\w.-]*|"
    r"\bMiniCPM[\w.-]*|\bLFM[\w.-]*|\bFlint[\w.-]*|\bClover[\w.-]*|\bOrnith[\w.-]*|"
    r"\bTiel[\w.-]*|\bKolibri[\w.-]*|\bMistral[\w.-]*|\bMixtral[\w.-]*|\bPhi-\d[\w.-]*)",
    re.IGNORECASE,
)

_JARGON_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![A-Za-z0-9_])0-env(?![A-Za-z0-9_])"), "default settings"),
    (re.compile(r"\bS75\b"), "75% shared prefix"),
    (re.compile(r"\bslot_med\b"), "per-user med"),
    (re.compile(r"\bslot_sum\b"), "total concurrent"),
    (re.compile(r"\bitl95\b"), "p95 latency"),
    (re.compile(r"(?<![A-Za-z0-9_])ov=False\b"), "serialized"),
    (re.compile(r"(?<![A-Za-z0-9_])ov=True\b"), "overlapped"),
)

_MACHO_MAGICS: frozenset[bytes] = frozenset({
    b"\xcf\xfa\xed\xfe",
    b"\xce\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
})


# ---- Shared pure helpers -----------------------------------------------------------------------------------

def _normalize_platform(platform_name: str | None = None) -> str:
    if platform_name is not None:
        low = platform_name.strip().lower()
        if low in ("nt", "windows", "win32", "win", "win64"):
            return "windows"
        if low in ("darwin", "macos", "osx", "mac"):
            return "darwin"
        if low in ("linux", "linux2", "posix"):
            return "linux"
        return low
    if os.name == "nt" or sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def _is_stripped_env_key(key: str) -> bool:
    upper = key.upper()
    if upper in CLEAN_ENV_STRIP_EXACT:
        return True
    return any(upper.startswith(prefix) for prefix in CLEAN_ENV_STRIP_PREFIXES)


def build_clean_env(
    platform_name: str | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal stock OS environment for isolated release verification.

    Strips STRATA_*, POLYSTRATA_*, CUDA_*, CUBLAS*, ROCM_*, HIP_*, HSA_*, SYCL_*, ONEAPI_*,
    DYLD_*, LD_LIBRARY_PATH, LD_PRELOAD, PYTHONPATH, and PYTHONHOME, and replaces PATH with
    stock OS directories while preserving only minimal platform-standard OS variables.
    """
    plat = _normalize_platform(platform_name)
    source = os.environ if base_env is None else base_env
    clean: dict[str, str] = {}

    if plat == "windows":
        lookup = {k.upper(): v for k, v in source.items() if not _is_stripped_env_key(k)}
        for key in WINDOWS_PRESERVE_KEYS:
            if key in lookup:
                clean[key] = lookup[key]
        clean["PATH"] = WINDOWS_STOCK_PATH
        return clean

    for key in POSIX_PRESERVE_KEYS:
        if key in source and not _is_stripped_env_key(key):
            clean[key] = source[key]
    clean["PATH"] = POSIX_STOCK_PATH
    return clean


def parse_manifest(text: str) -> dict[str, dict[str, Any]]:
    """Parse `polystrata-manifest.txt` into a dict keyed by platform."""
    entries: dict[str, dict[str, Any]] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"invalid manifest line {lineno}: expected 5 fields "
                f"(<platform> <version> <filename> <sha256> <bytes>), got {len(parts)}"
            )
        plat, version, filename, sha256_raw, bytes_raw = parts
        if not _HEX64_RE.match(sha256_raw):
            raise ValueError(f"invalid manifest line {lineno}: bad SHA-256 digest {sha256_raw!r}")
        try:
            size_bytes = int(bytes_raw)
        except ValueError as exc:
            raise ValueError(f"invalid manifest line {lineno}: bad byte size {bytes_raw!r}") from exc
        if size_bytes < 0:
            raise ValueError(f"invalid manifest line {lineno}: negative byte size {size_bytes}")
        if plat in entries:
            raise ValueError(f"duplicate manifest platform entry {plat!r} on line {lineno}")
        entries[plat] = {
            "platform": plat,
            "version": version,
            "filename": filename,
            "sha256": sha256_raw.lower(),
            "bytes": size_bytes,
        }
    return entries


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse `SHA256SUMS.txt` (`<64-hex>  <filename>` or `*<filename>`) into `{filename: sha256}`."""
    sums: dict[str, str] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SHA256SUM_LINE_RE.match(line)
        if not m:
            raise ValueError(f"invalid SHA256SUMS line {lineno}: {line!r}")
        digest = m.group(1).lower()
        filename = m.group(2).strip()
        if not filename:
            raise ValueError(f"invalid SHA256SUMS line {lineno}: empty filename")
        if filename in sums and sums[filename] != digest:
            raise ValueError(f"conflicting SHA256SUMS entries for {filename!r} on line {lineno}")
        sums[filename] = digest
    return sums


def _sha256_and_size(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest().lower(), total


def verify_archive_integrity(
    archive: Path,
    *,
    expected_sha256: str | None = None,
    manifest_path: Path | None = None,
    sha256sums_path: Path | None = None,
    platform_key: str | None = None,
) -> dict[str, Any]:
    """Compute archive SHA-256 and byte size and verify against every provided source."""
    archive = Path(archive)
    checks: dict[str, Any] = {}
    errors: list[str] = []

    if not archive.is_file():
        errors.append(f"archive not found: {archive}")
        return {
            "ok": False,
            "archive": str(archive),
            "filename": archive.name,
            "sha256": None,
            "bytes": None,
            "checks": checks,
            "errors": errors,
        }

    actual_sha256, actual_bytes = _sha256_and_size(archive)

    if expected_sha256 is not None:
        exp = expected_sha256.strip().lower()
        if not _HEX64_RE.match(exp):
            msg = f"invalid --sha256 digest (expected 64 hex chars): {expected_sha256!r}"
            checks["expected_sha256"] = {"ok": False, "expected": exp, "actual": actual_sha256, "error": msg}
            errors.append(msg)
        else:
            ok = actual_sha256 == exp
            entry: dict[str, Any] = {"ok": ok, "expected": exp, "actual": actual_sha256}
            if not ok:
                msg = f"SHA-256 mismatch for {archive.name}: expected {exp}, got {actual_sha256}"
                entry["error"] = msg
                errors.append(msg)
            checks["expected_sha256"] = entry

    if manifest_path is not None:
        mpath = Path(manifest_path)
        try:
            manifest = parse_manifest(mpath.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError) as exc:
            msg = f"failed to read manifest {mpath}: {exc}"
            checks["manifest"] = {"ok": False, "path": str(mpath), "error": msg}
            errors.append(msg)
        else:
            row: dict[str, Any] | None = None
            if platform_key is not None:
                row = manifest.get(platform_key)
                if row is None:
                    msg = f"manifest {mpath.name} has no entry for platform {platform_key!r}"
                    checks["manifest"] = {"ok": False, "path": str(mpath), "platform": platform_key, "error": msg}
                    errors.append(msg)
            else:
                matches = [item for item in manifest.values() if item["filename"] == archive.name]
                if len(matches) == 1:
                    row = matches[0]
                elif len(matches) > 1:
                    msg = f"manifest {mpath.name} has multiple entries matching {archive.name!r}; pass --platform-key"
                    checks["manifest"] = {"ok": False, "path": str(mpath), "error": msg}
                    errors.append(msg)
                else:
                    msg = f"manifest {mpath.name} has no entry for filename {archive.name!r}"
                    checks["manifest"] = {"ok": False, "path": str(mpath), "error": msg}
                    errors.append(msg)

            if row is not None:
                sha_ok = actual_sha256 == row["sha256"]
                bytes_ok = actual_bytes == row["bytes"]
                row_errors: list[str] = []
                if not sha_ok:
                    row_errors.append(
                        f"manifest SHA-256 mismatch for {row['platform']}: "
                        f"expected {row['sha256']}, got {actual_sha256}"
                    )
                if not bytes_ok:
                    row_errors.append(
                        f"manifest byte-size mismatch for {row['platform']}: "
                        f"expected {row['bytes']}, got {actual_bytes}"
                    )
                errors.extend(row_errors)
                checks["manifest"] = {
                    "ok": sha_ok and bytes_ok,
                    "path": str(mpath),
                    "platform": row["platform"],
                    "version": row["version"],
                    "filename": row["filename"],
                    "expected_sha256": row["sha256"],
                    "actual_sha256": actual_sha256,
                    "expected_bytes": row["bytes"],
                    "actual_bytes": actual_bytes,
                    "errors": row_errors,
                }

    if sha256sums_path is not None:
        spath = Path(sha256sums_path)
        try:
            sums = parse_sha256sums(spath.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError) as exc:
            msg = f"failed to read SHA256SUMS {spath}: {exc}"
            checks["sha256sums"] = {"ok": False, "path": str(spath), "error": msg}
            errors.append(msg)
        else:
            expected_sum = sums.get(archive.name)
            if expected_sum is None:
                msg = f"SHA256SUMS {spath.name} has no entry for {archive.name!r}"
                checks["sha256sums"] = {"ok": False, "path": str(spath), "error": msg}
                errors.append(msg)
            else:
                ok = actual_sha256 == expected_sum
                entry = {
                    "ok": ok,
                    "path": str(spath),
                    "expected_sha256": expected_sum,
                    "actual_sha256": actual_sha256,
                }
                if not ok:
                    msg = (
                        f"SHA256SUMS mismatch for {archive.name}: "
                        f"expected {expected_sum}, got {actual_sha256}"
                    )
                    entry["error"] = msg
                    errors.append(msg)
                checks["sha256sums"] = entry

    return {
        "ok": len(errors) == 0,
        "archive": str(archive),
        "filename": archive.name,
        "sha256": actual_sha256,
        "bytes": actual_bytes,
        "checks": checks,
        "errors": errors,
    }


def parse_ldd_output(output: str, *, allow_no_gpu_driver: bool = False) -> list[str]:
    """Return missing library names from Linux `ldd` output (`=> not found`).

    Bundled runtime libraries (e.g. `libcublas.so.13`, `libcublasLt.so.13`, `libcudart.so.13`)
    are always reported as missing when unresolved. `libcuda.so.1` is tolerated ONLY when
    `allow_no_gpu_driver=True`.
    """
    missing: list[str] = []
    seen: set[str] = set()
    for line in output.splitlines():
        m = _LDD_NOT_FOUND_RE.match(line)
        if not m:
            continue
        lib = Path(m.group(1)).name
        if allow_no_gpu_driver and lib == "libcuda.so.1":
            continue
        if lib not in seen:
            seen.add(lib)
            missing.append(lib)
    return missing


def parse_readelf_runpath(output: str) -> list[str]:
    """Extract `RUNPATH` / `RPATH` entries from `readelf -d` output."""
    paths: list[str] = []
    for line in output.splitlines():
        m = _RUNPATH_LINE_RE.search(line)
        if not m:
            continue
        raw = m.group(1).strip()
        if not raw:
            continue
        for item in raw.split(":"):
            entry = item.strip()
            if entry:
                paths.append(entry)
    return paths


def normalize_jargon(text: str) -> str:
    """Translate internal benchmark jargon into clear public Release Notes wording."""
    out = text
    for pattern, repl in _JARGON_RULES:
        out = pattern.sub(repl, out)
    return out


def is_windows_missing_dll_rc(rc: int) -> bool:
    """Return True if exit code indicates Windows STATUS_DLL_NOT_FOUND (0xC0000135)."""
    return rc in WINDOWS_MISSING_DLL_EXIT_CODES


def parse_nm_metal4_symbols(output: str, *, require_poly_classes: bool = False) -> dict[str, Any]:
    """Validate macOS `nm -mu` output for Metal 4 weak-external symbol discipline."""
    weak_ext_tokens = ["weak", "external"]
    weak_symbols: set[str] = set()
    strong_symbols: list[dict[str, str]] = []

    for line in output.splitlines():
        tokens = line.split()
        if not tokens or tokens[-1].endswith(":"):
            continue
        for idx, tok in enumerate(tokens):
            if "MTL4" not in tok:
                continue
            is_weak_external = any(
                tokens[i:i + 2] == weak_ext_tokens
                for i in range(max(0, idx - 1))
            )
            if is_weak_external:
                weak_symbols.add(tok)
            else:
                strong_symbols.append({"symbol": tok, "line": line.strip()})

    missing_required: list[str] = []
    if require_poly_classes:
        missing_required = [sym for sym in REQUIRED_MTL4_WEAK_SYMBOLS if sym not in weak_symbols]

    ok = not strong_symbols and not missing_required
    return {
        "ok": ok,
        "weak_symbols": sorted(weak_symbols),
        "strong_symbols": strong_symbols,
        "missing_required": missing_required,
    }


# ---- Atomic file I/O ---------------------------------------------------------------------------------------

def _write_text_atomic(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


# ---- Subcommand 1: preflight -------------------------------------------------------------------------------

def parse_meminfo(text: str) -> dict[str, float | None]:
    """Parse Linux `/proc/meminfo` text into GiB / MiB memory fields."""
    vals_kib: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_()]+):\s+(\d+)\s*kB", line)
        if m:
            vals_kib[m.group(1)] = int(m.group(2))
    total_kib = vals_kib.get("MemTotal")
    avail_kib = vals_kib.get("MemAvailable", vals_kib.get("MemFree"))
    swap_total_kib = vals_kib.get("SwapTotal")
    swap_free_kib = vals_kib.get("SwapFree")
    swap_used_mib: float | None = None
    if swap_total_kib is not None and swap_free_kib is not None:
        swap_used_mib = round(max(0, swap_total_kib - swap_free_kib) / 1024.0, 2)
    return {
        "total_ram_gib": round(total_kib / (1024.0 * 1024.0), 2) if total_kib is not None else None,
        "free_ram_gib": round(avail_kib / (1024.0 * 1024.0), 2) if avail_kib is not None else None,
        "swap_total_mib": round(swap_total_kib / 1024.0, 2) if swap_total_kib is not None else None,
        "swap_used_mib": swap_used_mib,
    }


def _parse_size_to_mib(val_str: str, unit: str) -> float:
    val = float(val_str)
    u = unit.upper()
    if u == "G":
        return round(val * 1024.0, 2)
    if u == "K":
        return round(val / 1024.0, 2)
    return round(val, 2)


def parse_macos_swapusage(text: str) -> dict[str, float | None]:
    """Parse `sysctl vm.swapusage` output into swap MiB totals."""
    total_mib: float | None = None
    used_mib: float | None = None
    m_total = re.search(r"total\s*=\s*([0-9.]+)\s*([KMG])", text, re.IGNORECASE)
    if m_total:
        total_mib = _parse_size_to_mib(m_total.group(1), m_total.group(2))
    m_used = re.search(r"used\s*=\s*([0-9.]+)\s*([KMG])", text, re.IGNORECASE)
    if m_used:
        used_mib = _parse_size_to_mib(m_used.group(1), m_used.group(2))
    return {"swap_total_mib": total_mib, "swap_used_mib": used_mib}


def parse_macos_vm_stat(text: str) -> float | None:
    """Parse macOS `vm_stat` output into reclaimable/free RAM in GiB."""
    m_page = re.search(r"page size of (\d+) bytes", text)
    page_size = int(m_page.group(1)) if m_page else 4096
    pages = 0
    found_any = False
    for label in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
        m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", text)
        if m:
            pages += int(m.group(1))
            found_any = True
    if not found_any:
        return None
    return round((pages * page_size) / (1024.0 ** 3), 2)


def parse_nvidia_smi_csv(text: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    def _opt_float(tok: str) -> float | None:
        s = tok.strip()
        if not s or s.startswith("[") or s.lower() in ("n/a", "none"):
            return None
        try:
            return float(s)
        except ValueError:
            return None

    gpus: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        gpus.append({
            "index": idx,
            "name": parts[1],
            "memory_used_mib": _opt_float(parts[2]),
            "memory_free_mib": _opt_float(parts[3]),
            "utilization_gpu_pct": _opt_float(parts[4]),
            "temperature_gpu_c": _opt_float(parts[5]),
        })
    return gpus


def _read_windows_memory() -> dict[str, float | None]:
    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = _MemoryStatusEx()
    stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
    kernel32 = getattr(ctypes, "windll", None)
    if kernel32 is None:
        return {"total_ram_gib": None, "free_ram_gib": None, "swap_total_mib": None, "swap_used_mib": None}
    if not kernel32.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return {"total_ram_gib": None, "free_ram_gib": None, "swap_total_mib": None, "swap_used_mib": None}
    return {
        "total_ram_gib": round(stat.ullTotalPhys / (1024.0 ** 3), 2),
        "free_ram_gib": round(stat.ullAvailPhys / (1024.0 ** 3), 2),
        "swap_total_mib": round(stat.ullTotalPageFile / (1024.0 ** 2), 2),
        "swap_used_mib": round(max(0, stat.ullTotalPageFile - stat.ullAvailPageFile) / (1024.0 ** 2), 2),
    }


def _safe_run(
    cmd: Sequence[str] | str,
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float = 30.0,
) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            env=dict(env) if env is not None else None,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError as exc:
        return 127, "", str(exc)
    except subprocess.TimeoutExpired as exc:
        if isinstance(exc.stdout, bytes):
            out = exc.stdout.decode("utf-8", errors="replace")
        elif isinstance(exc.stdout, str):
            out = exc.stdout
        else:
            out = ""
        return 124, out, f"command timed out after {timeout}s"
    except OSError as exc:
        return 126, "", str(exc)


def collect_preflight(
    *,
    platform_name: str | None = None,
    runner: Callable[..., tuple[int, str, str]] = _safe_run,
) -> dict[str, Any]:
    """Collect OS/arch, free RAM/swap, and optional NVIDIA GPU telemetry."""
    plat = _normalize_platform(platform_name)
    arch = platform.machine().lower() or "unknown"
    mem: dict[str, float | None] = {
        "total_ram_gib": None,
        "free_ram_gib": None,
        "swap_total_mib": None,
        "swap_used_mib": None,
    }

    if plat == "linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                mem = parse_meminfo(meminfo.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    elif plat == "darwin":
        rc_tot, out_tot, _ = runner(["sysctl", "-n", "hw.memsize"], timeout=10.0)
        if rc_tot == 0:
            try:
                mem["total_ram_gib"] = round(int(out_tot.strip()) / (1024.0 ** 3), 2)
            except ValueError:
                pass
        rc_vm, out_vm, _ = runner(["vm_stat"], timeout=10.0)
        if rc_vm == 0 and out_vm:
            mem["free_ram_gib"] = parse_macos_vm_stat(out_vm)
        rc_sw, out_sw, _ = runner(["sysctl", "vm.swapusage"], timeout=10.0)
        if rc_sw == 0 and out_sw:
            swap = parse_macos_swapusage(out_sw)
            mem["swap_total_mib"] = swap["swap_total_mib"]
            mem["swap_used_mib"] = swap["swap_used_mib"]
    elif plat == "windows":
        mem = _read_windows_memory()

    gpus: list[dict[str, Any]] | None = None
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        rc_gpu, out_gpu, _ = runner(
            [
                nvidia_smi,
                "--query-gpu=index,name,memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=10.0,
        )
        if rc_gpu == 0 and out_gpu.strip():
            parsed_gpus = parse_nvidia_smi_csv(out_gpu)
            gpus = parsed_gpus if parsed_gpus else None

    return {
        "os": plat,
        "arch": arch,
        "total_ram_gib": mem["total_ram_gib"],
        "free_ram_gib": mem["free_ram_gib"],
        "swap_total_mib": mem["swap_total_mib"],
        "swap_used_mib": mem["swap_used_mib"],
        "gpus": gpus,
    }


def classify_preflight(
    snapshot: Mapping[str, Any],
    *,
    min_free_ram_gib: float | None = None,
    min_free_vram_mib: float | None = None,
    max_gpu_util: float | None = None,
    gpu_index: int | None = None,
) -> dict[str, Any]:
    """Classify host preflight state (`idle` vs `constrained`) and evaluate explicit thresholds."""
    total_ram_gib = snapshot.get("total_ram_gib")
    free_ram_gib = snapshot.get("free_ram_gib")
    gpus = snapshot.get("gpus")

    selected_gpu: dict[str, Any] | None = None
    gate_failures: list[str] = []
    warnings: list[str] = []

    if isinstance(gpus, list) and gpus:
        if gpu_index is not None:
            for item in gpus:
                if item.get("index") == gpu_index:
                    selected_gpu = dict(item)
                    break
            if selected_gpu is None:
                gate_failures.append(f"requested --gpu {gpu_index} not found in nvidia-smi output")
        else:
            selected_gpu = dict(gpus[0])
    elif gpu_index is not None:
        gate_failures.append(f"requested --gpu {gpu_index} unavailable (nvidia-smi returned no GPUs)")

    # Explicit threshold gates (fail-closed -> exit 2).
    if min_free_ram_gib is not None:
        if free_ram_gib is None:
            gate_failures.append(
                f"cannot enforce --min-free-ram-gib {min_free_ram_gib:.2f}: free RAM unavailable"
            )
        elif float(free_ram_gib) < min_free_ram_gib:
            gate_failures.append(
                f"free RAM {float(free_ram_gib):.2f} GiB < required --min-free-ram-gib {min_free_ram_gib:.2f} GiB"
            )

    if min_free_vram_mib is not None:
        free_vram = None if selected_gpu is None else selected_gpu.get("memory_free_mib")
        if free_vram is None:
            gate_failures.append(
                f"cannot enforce --min-free-vram-mib {min_free_vram_mib:.0f}: GPU free VRAM unavailable"
            )
        elif float(free_vram) < min_free_vram_mib:
            gpu_label = selected_gpu["index"] if selected_gpu is not None else 0
            gate_failures.append(
                f"GPU {gpu_label} free VRAM {float(free_vram):.0f} MiB < "
                f"required --min-free-vram-mib {min_free_vram_mib:.0f} MiB"
            )

    if max_gpu_util is not None:
        gpu_util = None if selected_gpu is None else selected_gpu.get("utilization_gpu_pct")
        if gpu_util is None:
            gate_failures.append(
                f"cannot enforce --max-gpu-util {max_gpu_util:.1f}%: GPU utilization unavailable"
            )
        elif float(gpu_util) > max_gpu_util:
            gpu_label = selected_gpu["index"] if selected_gpu is not None else 0
            gate_failures.append(
                f"GPU {gpu_label} utilization {float(gpu_util):.1f}% > "
                f"allowed --max-gpu-util {max_gpu_util:.1f}%"
            )

    # Default idle vs constrained heuristic: free_ram_gib >= 12 or >= 40% total, gpu_util <= 10%.
    if free_ram_gib is None:
        warnings.append("free RAM could not be determined")
    else:
        ram_val = float(free_ram_gib)
        pct_ok = (
            total_ram_gib is not None
            and float(total_ram_gib) > 0.0
            and (ram_val / float(total_ram_gib)) >= 0.40
        )
        if ram_val < 12.0 and not pct_ok:
            if total_ram_gib is not None and float(total_ram_gib) > 0.0:
                pct = 100.0 * ram_val / float(total_ram_gib)
                warnings.append(
                    f"low free RAM: {ram_val:.2f} GiB free ({pct:.0f}% of {float(total_ram_gib):.2f} GiB)"
                )
            else:
                warnings.append(f"low free RAM: {ram_val:.2f} GiB free (< 12.0 GiB)")

    if selected_gpu is not None and selected_gpu.get("utilization_gpu_pct") is not None:
        util_val = float(selected_gpu["utilization_gpu_pct"])
        if util_val > 10.0:
            warnings.append(
                f"GPU {selected_gpu['index']} busy: {util_val:.1f}% utilization (> 10.0%)"
            )

    for failure in gate_failures:
        if failure not in warnings:
            warnings.append(failure)

    desktop_state = "idle" if (not gate_failures and not warnings) else "constrained"

    return {
        "schema_version": SCHEMA_VERSION,
        "os": snapshot.get("os"),
        "arch": snapshot.get("arch"),
        "total_ram_gib": total_ram_gib,
        "free_ram_gib": free_ram_gib,
        "swap_total_mib": snapshot.get("swap_total_mib"),
        "swap_used_mib": snapshot.get("swap_used_mib"),
        "gpus": gpus,
        "selected_gpu": selected_gpu,
        "thresholds": {
            "min_free_ram_gib": min_free_ram_gib,
            "min_free_vram_mib": min_free_vram_mib,
            "max_gpu_util": max_gpu_util,
            "gpu": gpu_index,
        },
        "desktop_state": desktop_state,
        "warnings": warnings,
        "gate_failures": gate_failures,
        "ok": len(gate_failures) == 0,
    }


# ---- Subcommand 2: verify ----------------------------------------------------------------------------------

def _resolve_install_layout(
    install_dir: Path,
    bin_dir: Path | None,
    *,
    is_windows: bool,
) -> dict[str, Path]:
    root = Path(install_dir).resolve()
    if (root / "current").is_dir() and not (root / "engine").is_dir():
        bundle_root = (root / "current").resolve()
    else:
        bundle_root = root

    if bin_dir is not None:
        resolved_bin = Path(bin_dir).resolve()
    elif (root / "bin").is_dir():
        resolved_bin = (root / "bin").resolve()
    elif (root / "current" / "bin").is_dir():
        resolved_bin = (root / "current" / "bin").resolve()
    else:
        resolved_bin = (bundle_root / "bin").resolve()

    if (bundle_root / "engine").is_dir():
        engine_dir = (bundle_root / "engine").resolve()
    elif (root / "engine").is_dir():
        engine_dir = (root / "engine").resolve()
    elif (root / "current" / "engine").is_dir():
        engine_dir = (root / "current" / "engine").resolve()
    else:
        engine_dir = (bundle_root / "engine").resolve()

    launcher_candidates = (
        ("polystrata.cmd", "polystrata.exe", "polystrata")
        if is_windows
        else ("polystrata", "polystrata.cmd")
    )
    launcher = resolved_bin / launcher_candidates[0]
    for name in launcher_candidates:
        cand = resolved_bin / name
        if cand.is_file():
            launcher = cand
            break

    return {
        "install_dir": root,
        "bundle_root": bundle_root,
        "bin_dir": resolved_bin,
        "engine_dir": engine_dir,
        "launcher": launcher,
    }


def _find_engine_binary(engine_dir: Path, stem: str, *, is_windows: bool) -> Path | None:
    names = (f"{stem}.exe", stem) if is_windows else (stem, f"{stem}.exe")
    for name in names:
        cand = engine_dir / name
        if cand.is_file():
            return cand
    return None


def _build_cli_command(launcher: Path, args: Sequence[str], *, is_windows: bool) -> list[str] | str:
    cmd = [str(launcher), *args]
    if is_windows and launcher.suffix.lower() in (".cmd", ".bat"):
        return 'cmd.exe /d /s /c "' + subprocess.list2cmdline(cmd) + '"'
    return cmd


def _version_matches(output: str, expected_version: str) -> bool:
    exp = expected_version.strip()
    if not exp:
        return True
    exp_nov = exp.lstrip("v")
    for candidate in dict.fromkeys((exp, exp_nov)):
        if not candidate:
            continue
        if re.search(rf"(?<![A-Za-z0-9._-]){re.escape(candidate)}(?![A-Za-z0-9._-])", output):
            return True
    return False


def _doctor_has_failure(output: str) -> tuple[bool, int | None]:
    fail_count: int | None = None
    m = _DOCTOR_FAIL_SUMMARY_RE.search(output)
    if m:
        fail_count = int(m.group(1))
        if fail_count > 0:
            return True, fail_count
    if _DOCTOR_FAIL_BADGE_RE.search(output):
        return True, fail_count
    return False, fail_count


def _is_windows_cuda_engine(engine_dir: Path, bundle_root: Path, poly_bin: Path | None) -> bool:
    for meta_path in (engine_dir / "BUILD.json", bundle_root / "BUILD.json"):
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict):
            backend = str(meta.get("backend", "")).lower()
            if backend in ("hip", "rocm", "sycl", "metal", "cpu"):
                return False
            if backend == "cuda" or meta.get("cuda") or str(meta.get("toolkit", "")).startswith("13"):
                return True

    if poly_bin is not None and poly_bin.is_file():
        try:
            pe_deps = [d.lower() for d in binary_deps.pe_imports(poly_bin)]
            if any(d == "nvcuda.dll" or d.startswith(("cublas", "cudart")) for d in pe_deps):
                return True
            if any(d.startswith(("amdhip", "rocblas", "hipblas", "ze_")) for d in pe_deps):
                return False
        except (OSError, ValueError, struct.error):
            pass

    dll_names = {p.name.lower() for p in engine_dir.glob("*.dll")} if engine_dir.is_dir() else set()
    if any(name.startswith(("amdhip", "rocblas", "hipblas", "ze_")) for name in dll_names):
        return False
    return any(name.startswith(("cublas", "cudart")) for name in dll_names)


def _elf_needs_non_system_libs(path: Path) -> bool:
    try:
        needed = binary_deps.elf_needed(path)
    except (OSError, ValueError, struct.error):
        return True
    for lib in needed:
        if not binary_deps._match(lib, binary_deps.LINUX_OS, False):
            return True
    return False


def _is_macho_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(4) in _MACHO_MAGICS
    except OSError:
        return False


def run_verify(
    *,
    install_dir: Path,
    bin_dir: Path | None = None,
    expected_version: str | None = None,
    archive: Path | None = None,
    manifest: Path | None = None,
    sha256sums: Path | None = None,
    expected_sha256: str | None = None,
    platform_key: str | None = None,
    allow_no_gpu_driver: bool = False,
    skip_codesign: bool = False,
    check_metal4_weak: bool = False,
    allow_update_available: bool = False,
    platform_name: str | None = None,
    base_env: Mapping[str, str] | None = None,
    runner: Callable[..., tuple[int, str, str]] = _safe_run,
    preflight_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run isolated release verification against an installed PolyStrata directory."""
    plat = _normalize_platform(platform_name)
    is_windows = plat == "windows"
    clean_env = build_clean_env(plat, base_env)
    tool_env = {**clean_env, "LC_ALL": "C"} if not is_windows else dict(clean_env)
    layout = _resolve_install_layout(install_dir, bin_dir, is_windows=is_windows)

    checks: dict[str, Any] = {}
    errors: list[str] = []

    raw_preflight = (
        dict(preflight_snapshot)
        if preflight_snapshot is not None
        else collect_preflight(platform_name=plat, runner=runner)
    )
    preflight_info = classify_preflight(raw_preflight)

    # 1. Optional archive integrity verification.
    has_archive_sources = any(x is not None for x in (manifest, sha256sums, expected_sha256))
    if archive is not None:
        arc_res = verify_archive_integrity(
            archive,
            expected_sha256=expected_sha256,
            manifest_path=manifest,
            sha256sums_path=sha256sums,
            platform_key=platform_key,
        )
        checks["archive_integrity"] = arc_res
        if not arc_res["ok"]:
            errors.extend(arc_res["errors"])
    elif has_archive_sources:
        msg = "--manifest / --sha256sums / --sha256 requires --archive"
        checks["archive_integrity"] = {"ok": False, "error": msg}
        errors.append(msg)

    engine_dir = layout["engine_dir"]

    # 2. Static binary dependency check via binary_deps.uncovered (+ macOS min_os).
    if not engine_dir.is_dir():
        msg = f"engine directory not found: {engine_dir}"
        checks["binary_deps"] = {"ok": False, "engine_dir": str(engine_dir), "error": msg}
        errors.append(msg)
    else:
        uncovered_pairs = binary_deps.uncovered(engine_dir)
        uncovered_list = [{"file": rel, "library": lib} for rel, lib in uncovered_pairs]
        dep_errors = [f"uncovered import: {rel} -> {lib}" for rel, lib in uncovered_pairs]
        dep_check: dict[str, Any] = {
            "ok": len(uncovered_list) == 0,
            "engine_dir": str(engine_dir),
            "uncovered": uncovered_list,
        }
        if plat == "darwin":
            floor = binary_deps.MAC_MIN_OS
            floor_str = f"{floor[0]}.{floor[1]}"
            macho_versions: dict[str, str | None] = {}
            too_new: list[dict[str, str]] = []
            for path in sorted(engine_dir.rglob("*")):
                if not path.is_file() or path.is_symlink() or not _is_macho_file(path):
                    continue
                rel = path.relative_to(engine_dir).as_posix()
                try:
                    minos = binary_deps.macho_min_os(path)
                except (OSError, ValueError, struct.error):
                    minos = None
                ver_str = None if minos is None else f"{minos[0]}.{minos[1]}"
                macho_versions[rel] = ver_str
                if minos is not None and minos > floor:
                    too_new.append({"file": rel, "min_os": ver_str or "", "floor": floor_str})
                    dep_errors.append(f"{rel}: requires macOS {ver_str} > {floor_str}")
            dep_check["macos_min_os_floor"] = floor_str
            dep_check["macho_min_os"] = macho_versions
            dep_check["too_new_for_mac"] = too_new
            if too_new:
                dep_check["ok"] = False

        checks["binary_deps"] = dep_check
        errors.extend(dep_errors)

    # 3. CLI checks under clean env: --version, doctor, update --check.
    launcher = layout["launcher"]
    if not launcher.is_file():
        msg = f"polystrata launcher not found in {layout['bin_dir']}"
        for key in ("cli_version", "cli_doctor", "cli_update_check"):
            checks[key] = {"ok": False, "launcher": str(launcher), "error": msg}
        errors.append(msg)
    else:
        # 3a. polystrata --version
        rc, out, err = runner(_build_cli_command(launcher, ["--version"], is_windows=is_windows), env=clean_env, timeout=60.0)
        ver_out = out.strip()
        ver_ok = rc == 0 and bool(ver_out)
        ver_err: str | None = None
        if not ver_ok:
            ver_err = f"polystrata --version failed (rc={rc}): {(err or out).strip()[:240]}"
        elif expected_version is not None and not _version_matches(ver_out, expected_version):
            ver_ok = False
            ver_err = f"polystrata --version output {ver_out!r} does not match expected {expected_version!r}"
        checks["cli_version"] = {
            "ok": ver_ok,
            "rc": rc,
            "output": ver_out,
            "expected_version": expected_version,
            **({"error": ver_err} if ver_err else {}),
        }
        if ver_err:
            errors.append(ver_err)

        # 3b. polystrata doctor
        rc, out, err = runner(_build_cli_command(launcher, ["doctor"], is_windows=is_windows), env=clean_env, timeout=120.0)
        combined = "\n".join(p for p in (out, err) if p)
        has_fail, fail_count = _doctor_has_failure(combined)
        doc_ok = rc == 0 and not has_fail
        doc_err: str | None = None
        if not doc_ok:
            doc_err = (
                f"polystrata doctor failed (rc={rc}, fail_count={fail_count}): "
                f"{(err or out).strip()[:300]}"
            )
            errors.append(doc_err)
        checks["cli_doctor"] = {
            "ok": doc_ok,
            "rc": rc,
            "fail_count": fail_count,
            "output": out.strip()[:1200],
            "stderr": err.strip()[:400],
            **({"error": doc_err} if doc_err else {}),
        }

        # 3c. polystrata update --check
        rc, out, err = runner(
            _build_cli_command(launcher, ["update", "--check"], is_windows=is_windows),
            env=clean_env,
            timeout=60.0,
        )
        upd_combined = "\n".join(p for p in (out, err) if p)
        update_available = bool(_UPDATE_AVAILABLE_RE.search(upd_combined))
        upd_ok = rc == 0 and (not update_available or allow_update_available)
        upd_err: str | None = None
        if rc != 0:
            upd_err = f"polystrata update --check failed (rc={rc}): {(err or out).strip()[:240]}"
            errors.append(upd_err)
        elif update_available and not allow_update_available:
            upd_err = (
                f"polystrata update --check reported an update is available: {out.strip()[:200]} "
                "(pass --allow-update-available when verifying a pre-release)"
            )
            errors.append(upd_err)
        checks["cli_update_check"] = {
            "ok": upd_ok,
            "rc": rc,
            "update_available": update_available,
            "allow_update_available": allow_update_available,
            "output": out.strip()[:400],
            "stderr": err.strip()[:400],
            **({"error": upd_err} if upd_err else {}),
        }

    # Locate engine binaries once for platform checks and smoke runs.
    poly_bin = _find_engine_binary(engine_dir, "strata-poly", is_windows=is_windows) if engine_dir.is_dir() else None
    vision_bin = _find_engine_binary(engine_dir, "strata-vision", is_windows=is_windows) if engine_dir.is_dir() else None
    omni_bin = _find_engine_binary(engine_dir, "strata-omni", is_windows=is_windows) if engine_dir.is_dir() else None
    present_bins = [b for b in (poly_bin, vision_bin, omni_bin) if b is not None]

    # 4. Linux ELF RUNPATH + ldd checks (computed before engine smoke so --allow-no-gpu-driver
    # can safely tolerate rc=127 from missing host libcuda.so.1 only when ldd confirms all bundled libs resolve).
    linux_ldd_ok_by_bin: dict[str, bool] = {}
    if plat == "linux":
        readelf_results: dict[str, Any] = {}
        ldd_results: dict[str, Any] = {}
        readelf_ok = True
        ldd_ok = True
        for bpath in present_bins:
            rc_re, out_re, err_re = runner(["readelf", "-d", str(bpath)], env=tool_env, timeout=30.0)
            runpaths = parse_readelf_runpath(out_re) if rc_re == 0 else []
            require_origin = (bpath == poly_bin) or _elf_needs_non_system_libs(bpath)
            b_re_ok = rc_re == 0 and (("$ORIGIN" in runpaths) if require_origin else True)
            b_re_err: str | None = None
            if rc_re != 0:
                b_re_err = f"readelf -d failed for {bpath.name} (rc={rc_re}): {(err_re or out_re).strip()[:200]}"
            elif require_origin and "$ORIGIN" not in runpaths:
                b_re_err = f"{bpath.name} RUNPATH/RPATH missing $ORIGIN (got {runpaths})"
            if not b_re_ok:
                readelf_ok = False
                if b_re_err:
                    errors.append(b_re_err)
            readelf_results[bpath.name] = {
                "ok": b_re_ok,
                "rc": rc_re,
                "runpaths": runpaths,
                **({"error": b_re_err} if b_re_err else {}),
            }

            rc_ldd, out_ldd, err_ldd = runner(["ldd", str(bpath)], env=tool_env, timeout=30.0)
            missing_libs = parse_ldd_output(out_ldd, allow_no_gpu_driver=allow_no_gpu_driver) if rc_ldd == 0 else []
            b_ldd_ok = rc_ldd == 0 and len(missing_libs) == 0
            linux_ldd_ok_by_bin[bpath.name] = b_ldd_ok
            b_ldd_err: str | None = None
            if rc_ldd != 0:
                b_ldd_err = f"ldd failed for {bpath.name} (rc={rc_ldd}): {(err_ldd or out_ldd).strip()[:200]}"
            elif missing_libs:
                b_ldd_err = f"{bpath.name} has unresolved shared libraries under clean env: {', '.join(missing_libs)}"
            if not b_ldd_ok:
                ldd_ok = False
                if b_ldd_err:
                    errors.append(b_ldd_err)
            ldd_results[bpath.name] = {
                "ok": b_ldd_ok,
                "rc": rc_ldd,
                "missing": missing_libs,
                "allow_no_gpu_driver": allow_no_gpu_driver,
                **({"error": b_ldd_err} if b_ldd_err else {}),
            }

        checks["linux_runpath"] = {"ok": readelf_ok and bool(present_bins), "binaries": readelf_results}
        checks["linux_ldd"] = {"ok": ldd_ok and bool(present_bins), "binaries": ldd_results}

    # 5. Engine binary smoke under clean env.
    def _smoke_engine(bin_path: Path | None, name: str, flag: str, accepted_rcs: tuple[int, ...], *, required: bool) -> None:
        key = f"engine_{name.replace('-', '_')}"
        if bin_path is None:
            if required:
                msg = f"required engine binary not found: {name} in {engine_dir}"
                checks[key] = {"ok": False, "present": False, "error": msg}
                errors.append(msg)
            else:
                checks[key] = {"ok": True, "present": False, "skipped": True}
            return

        rc, out, err = runner([str(bin_path), flag], env=clean_env, timeout=60.0)
        missing_dll = is_windows_missing_dll_rc(rc)
        ok = rc in accepted_rcs
        smoke_err: str | None = None
        if not ok:
            combined_loader = "\n".join(p for p in (err, out) if p)
            if (
                plat == "linux"
                and allow_no_gpu_driver
                and rc == 127
                and bool(_LINUX_MISSING_LIBCUDA_RE.search(combined_loader))
                and linux_ldd_ok_by_bin.get(bin_path.name) is True
            ):
                checks[key] = {
                    "ok": True,
                    "present": True,
                    "path": str(bin_path),
                    "rc": rc,
                    "missing_dll": False,
                    "skipped_no_gpu_driver": True,
                    "note": (
                        f"{bin_path.name} {flag} exited with rc=127 because host libcuda.so.1 is absent "
                        "(tolerated under --allow-no-gpu-driver because ldd confirmed all bundled runtime libraries resolve)"
                    ),
                    "output": (err or out).strip()[:400],
                }
                return
            if missing_dll:
                smoke_err = (
                    f"{bin_path.name} {flag} exited with 0xC0000135 ({rc}, STATUS_DLL_NOT_FOUND): "
                    "missing required DLL in engine/ or system PATH"
                )
            else:
                smoke_err = (
                    f"{bin_path.name} {flag} failed (rc={rc}, accepted={list(accepted_rcs)}): "
                    f"{(err or out).strip()[:240]}"
                )
            errors.append(smoke_err)
        checks[key] = {
            "ok": ok,
            "present": True,
            "path": str(bin_path),
            "rc": rc,
            "missing_dll": missing_dll,
            "output": (out or err).strip()[:400],
            **({"error": smoke_err} if smoke_err else {}),
        }

    _smoke_engine(poly_bin, "strata-poly", "--help", (0, 2), required=True)
    _smoke_engine(vision_bin, "strata-vision", "--version", (0,), required=False)
    _smoke_engine(omni_bin, "strata-omni", "--version", (0,), required=False)

    # 6. Windows and macOS platform runtime checks.
    if plat == "windows":
        found_dlls = sorted(p.name for p in engine_dir.glob("*.dll")) if engine_dir.is_dir() else []
        found_lower = {name.lower() for name in found_dlls}
        cuda_engine = _is_windows_cuda_engine(engine_dir, layout["bundle_root"], poly_bin)
        missing_cuda_dlls = (
            [dll for dll in WINDOWS_CUDA13_REQUIRED_DLLS if dll.lower() not in found_lower]
            if cuda_engine
            else []
        )
        win_ok = len(missing_cuda_dlls) == 0
        win_err: str | None = None
        if not win_ok:
            win_err = (
                f"Windows CUDA engine missing required runtime DLL(s) in engine/: "
                f"{', '.join(missing_cuda_dlls)} (found: {', '.join(found_dlls) or 'none'})"
            )
            errors.append(win_err)
        checks["windows_runtime_dlls"] = {
            "ok": win_ok,
            "cuda_engine": cuda_engine,
            "found_dlls": found_dlls,
            "missing_required_dlls": missing_cuda_dlls,
            **({"error": win_err} if win_err else {}),
        }

    elif plat == "darwin":
        if skip_codesign:
            checks["macos_codesign"] = {"ok": True, "skipped": True}
        else:
            cs_results: dict[str, Any] = {}
            cs_ok = bool(present_bins)
            for bpath in present_bins:
                rc_cs, out_cs, err_cs = runner(
                    ["codesign", "--verify", "--deep", "--strict", str(bpath)],
                    env=tool_env,
                    timeout=60.0,
                )
                b_ok = rc_cs == 0
                b_err: str | None = None
                if not b_ok:
                    cs_ok = False
                    b_err = f"codesign verify failed for {bpath.name} (rc={rc_cs}): {(err_cs or out_cs).strip()[:240]}"
                    errors.append(b_err)
                cs_results[bpath.name] = {
                    "ok": b_ok,
                    "rc": rc_cs,
                    **({"error": b_err} if b_err else {}),
                }
            checks["macos_codesign"] = {"ok": cs_ok, "binaries": cs_results}

        if check_metal4_weak:
            m4_results: dict[str, Any] = {}
            m4_ok = bool(present_bins)
            for bpath in present_bins:
                rc_nm, out_nm, err_nm = runner(["nm", "-mu", str(bpath)], env=tool_env, timeout=60.0)
                if rc_nm != 0:
                    m4_ok = False
                    b_err = f"nm -mu failed for {bpath.name} (rc={rc_nm}): {(err_nm or out_nm).strip()[:240]}"
                    errors.append(b_err)
                    m4_results[bpath.name] = {"ok": False, "rc": rc_nm, "error": b_err}
                    continue
                parsed = parse_nm_metal4_symbols(out_nm, require_poly_classes=(bpath == poly_bin))
                b_errs: list[str] = []
                if parsed["strong_symbols"]:
                    syms = ", ".join(s["symbol"] for s in parsed["strong_symbols"])
                    b_errs.append(f"{bpath.name} has strong Metal 4 symbol(s): {syms}")
                if parsed["missing_required"]:
                    b_errs.append(
                        f"{bpath.name} missing required weak-external Metal 4 symbol(s): "
                        f"{', '.join(parsed['missing_required'])}"
                    )
                if not parsed["ok"]:
                    m4_ok = False
                    errors.extend(b_errs)
                m4_results[bpath.name] = {
                    "ok": parsed["ok"],
                    "rc": rc_nm,
                    "weak_symbols": parsed["weak_symbols"],
                    "strong_symbols": parsed["strong_symbols"],
                    "missing_required": parsed["missing_required"],
                    **({"errors": b_errs} if b_errs else {}),
                }
            checks["macos_metal4_weak"] = {"ok": m4_ok, "binaries": m4_results}

    verdict = "PASS" if len(errors) == 0 else "FAIL"
    return {
        "schema_version": SCHEMA_VERSION,
        "verdict": verdict,
        "platform": plat,
        "install_dir": str(layout["install_dir"]),
        "bundle_root": str(layout["bundle_root"]),
        "bin_dir": str(layout["bin_dir"]),
        "engine_dir": str(layout["engine_dir"]),
        "checks": checks,
        "errors": errors,
        "preflight": preflight_info,
    }


# ---- Subcommand 3: render-notes ----------------------------------------------------------------------------

def example_notes_schema() -> dict[str, Any]:
    """Return a clean, self-contained example JSON schema for `render-notes`."""
    return {
        "highlights": [
            {
                "title": "Faster Apple Silicon Metal 4 decode",
                "detail": "Qwen3.5-35B-A3B (Q4_K_M) on Apple M4 (16 GiB) reaches 38.4 tok/s decode under default settings.",
                "hardware": "Apple M4 (16 GiB)",
                "model": "Qwen3.5-35B-A3B (Q4_K_M)",
            },
            {
                "title": "Self-contained CUDA 13 bundles",
                "detail": "Linux and Windows release bundles now include required CUDA 13 cuBLAS runtime libraries.",
                "requires_hardware_model": False,
            },
        ],
        "longitudinal": {
            "apple_silicon": [
                {
                    "hardware": "Apple M4 (16 GiB)",
                    "model": "Qwen3.5-35B-A3B (Q4_K_M)",
                    "workload": "4K prompt + 128 decode",
                    "previous": "34.1 tok/s",
                    "current": "38.4 tok/s",
                    "delta": "+12.6%",
                    "notes": "0-env; Metal 4 weak-linked backend",
                }
            ],
            "nvidia_cuda": [
                {
                    "hardware": "RTX 4090 (24 GiB)",
                    "model": "Qwen3.5-35B-A3B (Q4_K_M)",
                    "workload": "S75 4-slot concurrent",
                    "previous": "112.0 tok/s slot_sum",
                    "current": "128.5 tok/s slot_sum",
                    "delta": "+14.7%",
                    "notes": "0-env, ov=True",
                }
            ],
            "multimodal": [
                {
                    "hardware": "Apple M4 (16 GiB)",
                    "model": "MiniCPM-V",
                    "workload": "Single image + 128 decode",
                    "previous": "18.2 tok/s",
                    "current": "20.1 tok/s",
                    "delta": "+10.4%",
                    "notes": "strata-vision bundled",
                }
            ],
        },
        "competitors": [
            {
                "scenario": "Single-user coding (4K context)",
                "hardware": "Apple M4 (16 GiB)",
                "model": "Qwen3.5-35B-A3B (Q4_K_M)",
                "workload": "4K prompt + 128 decode",
                "polystrata": "38.4 tok/s (slot_med), 26 ms itl95",
                "baselines": [
                    {"name": "llama.cpp", "result": "31.2 tok/s"},
                    {"name": "MLX", "result": "35.0 tok/s"},
                ],
                "wins": "Higher sustained decode throughput and lower p95 tail latency",
                "tradeoffs": "Slightly higher cold-start warm-up on the first prompt",
                "spec_mode": "disabled (standard greedy decode)",
                "desktop_state": "idle",
                "free_ram_gib": 14.2,
            }
        ],
        "methodology_notes": [
            "All same-machine A/B runs use identical quantization, prompts, and same-window back-to-back runs.",
            "Prefill and decode metrics are measured and reported separately.",
        ],
        "whats_new": [
            {"area": "Engine", "summary": "Bundled CUDA 13 cuBLAS runtime libraries on Linux and Windows."},
            {"area": "Packaging", "summary": "Added portable release acceptance and release notes CLI."},
        ],
        "verification_hosts": [
            {
                "platform": "macos-arm64",
                "host": "Apple M4 (16 GiB), macOS 15+",
                "scope": "Signed archive, clean-env doctor, Metal 4 weak symbols, real model smoke",
            },
            {
                "platform": "linux-x86_64",
                "host": "NVIDIA RTX 4090 (24 GiB), Ubuntu 22.04+",
                "scope": "Clean-env ldd/$ORIGIN check, doctor, CUDA 13 smoke",
            },
        ],
        "untested_limits": [
            "Windows AMD HIP family archives are published separately when built on a Windows ROCm host.",
            "Intel Arc Battlemage GPUs were not hardware-tested for this release.",
        ],
        "credits": [
            "Built on the Strata project (https://github.com/Niko1221/Strata).",
        ],
    }


def _merge_notes_inputs(inputs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "tag": None,
        "commit": None,
        "prev_tag": None,
        "highlights": [],
        "longitudinal": {
            "apple_silicon": [],
            "nvidia_cuda": [],
            "multimodal": [],
        },
        "competitors": [],
        "methodology_notes": [],
        "whats_new": [],
        "verification_hosts": [],
        "untested_limits": [],
        "credits": [],
    }
    for doc in inputs:
        for scalar in ("tag", "commit", "prev_tag"):
            val = doc.get(scalar)
            if isinstance(val, str) and val.strip():
                merged[scalar] = val.strip()

        for list_key in (
            "highlights",
            "competitors",
            "methodology_notes",
            "verification_hosts",
            "untested_limits",
            "credits",
        ):
            items = doc.get(list_key)
            if isinstance(items, list):
                merged[list_key].extend(items)

        wn = doc.get("whats_new")
        if isinstance(wn, list):
            merged["whats_new"].extend(wn)
        elif isinstance(wn, dict):
            for area, items in wn.items():
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            merged["whats_new"].append({"area": area, **item})
                        else:
                            merged["whats_new"].append({"area": area, "summary": str(item)})

        longi = doc.get("longitudinal")
        if isinstance(longi, dict):
            for group in ("apple_silicon", "nvidia_cuda", "multimodal"):
                rows = longi.get(group)
                if isinstance(rows, list):
                    merged["longitudinal"][group].extend(rows)
        elif isinstance(longi, list):
            for row in longi:
                if not isinstance(row, dict):
                    continue
                grp = str(row.get("group", "apple_silicon")).strip().lower()
                if grp not in merged["longitudinal"]:
                    grp = "apple_silicon"
                merged["longitudinal"][grp].append(row)

    return merged


def _md_cell(value: Any) -> str:
    text = normalize_jargon(str(value if value is not None else "")).strip()
    return text.replace("|", "\\|").replace("\n", " ")


def _format_baselines(value: Any) -> str:
    if isinstance(value, str):
        return _md_cell(value)
    if isinstance(value, dict):
        parts = [f"{k}: {v}" for k, v in value.items()]
        return _md_cell("; ".join(parts))
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                name = str(item.get("name", "")).strip()
                res = str(item.get("result", item.get("value", ""))).strip()
                parts.append(f"{name}: {res}" if name else res)
            else:
                parts.append(str(item))
        return _md_cell("; ".join(p for p in parts if p))
    return _md_cell(value)


def _format_bytes_human(size_bytes: int) -> str:
    mib = size_bytes / (1024.0 * 1024.0)
    return f"{size_bytes:,} B ({mib:.1f} MiB)"


def _busy_desktop_annotation(row: Mapping[str, Any]) -> str:
    state = str(row.get("desktop_state", "")).strip().lower()
    if state != "constrained":
        return ""
    free_ram = row.get("free_ram_gib")
    if free_ram is not None and str(free_ram).strip() != "":
        try:
            ram_str = f"{float(free_ram):.1f}"
        except (TypeError, ValueError):
            ram_str = str(free_ram).strip()
        return f" *(busy desktop, {ram_str} GiB free RAM)*"
    return " *(busy desktop, unknown GiB free RAM)*"


def _validate_strict_notes(
    data: Mapping[str, Any],
    *,
    tag: str,
    commit: str,
    markdown: str,
) -> list[str]:
    strict_errors: list[str] = []

    if not tag.strip():
        strict_errors.append("--strict: missing --tag")

    if not commit.strip() or not _HEX40_RE.match(commit.strip()):
        strict_errors.append(
            f"--strict: --commit must be a 40-character hex SHA (got {commit!r})"
        )

    if _TBD_RE.search(markdown):
        strict_errors.append("--strict: rendered release notes still contain a 'TBD' placeholder")

    for idx, item in enumerate(data.get("highlights", [])):
        if isinstance(item, dict):
            req_flag = item.get("requires_hardware_model")
            hw = str(item.get("hardware", "") or "").strip()
            model = str(item.get("model", "") or "").strip()
            combined = " ".join(
                str(item.get(k, "") or "") for k in ("title", "detail", "summary", "hardware", "model")
            )
            has_hw_key = "hardware" in item
            has_model_key = "model" in item
            if has_hw_key and not hw:
                strict_errors.append(f"--strict: highlights[{idx}] has empty 'hardware' field")
            if has_model_key and not model:
                strict_errors.append(f"--strict: highlights[{idx}] has empty 'model' field")
            needs_hw_model = (
                bool(req_flag)
                if req_flag is not None
                else bool(_PERF_CLAIM_RE.search(combined))
            )
            if needs_hw_model:
                has_hw = bool(hw) or bool(_CONCRETE_HARDWARE_RE.search(combined))
                has_model = bool(model) or bool(_CONCRETE_MODEL_RE.search(combined))
                if not has_hw or not has_model:
                    missing_parts = []
                    if not has_hw:
                        missing_parts.append("hardware")
                    if not has_model:
                        missing_parts.append("model")
                    strict_errors.append(
                        f"--strict: highlights[{idx}] makes a performance claim without concrete "
                        f"{'/'.join(missing_parts)} naming"
                    )
        else:
            text = str(item or "").strip()
            if _PERF_CLAIM_RE.search(text):
                has_hw = bool(_CONCRETE_HARDWARE_RE.search(text))
                has_model = bool(_CONCRETE_MODEL_RE.search(text))
                if not has_hw or not has_model:
                    missing_parts = []
                    if not has_hw:
                        missing_parts.append("hardware")
                    if not has_model:
                        missing_parts.append("model")
                    strict_errors.append(
                        f"--strict: highlights[{idx}] makes a performance claim without concrete "
                        f"{'/'.join(missing_parts)} naming"
                    )

    for idx, row in enumerate(data.get("competitors", [])):
        if not isinstance(row, dict):
            strict_errors.append(f"--strict: competitors[{idx}] must be an object")
            continue
        label = str(row.get("scenario", f"row {idx}")).strip() or f"row {idx}"
        for required_field in ("wins", "tradeoffs", "spec_mode"):
            val = str(row.get(required_field, "") or "").strip()
            if not val or _TBD_RE.search(val):
                strict_errors.append(
                    f"--strict: competitors[{idx}] ({label}) missing required field {required_field!r}"
                )

    return strict_errors


def render_release_notes(
    inputs: Sequence[Mapping[str, Any]],
    *,
    tag: str | None = None,
    commit: str | None = None,
    prev_tag: str | None = None,
    manifest: Mapping[str, Mapping[str, Any]] | None = None,
    strict: bool = False,
) -> tuple[str, list[str]]:
    """Render Two-Tier Pyramid Markdown release notes and return `(markdown, strict_errors)`."""
    data = _merge_notes_inputs(inputs)
    resolved_tag = (tag or data.get("tag") or "").strip()
    resolved_commit = (commit or data.get("commit") or "").strip()
    resolved_prev = (prev_tag or data.get("prev_tag") or "").strip()

    lines: list[str] = []
    heading = f"# PolyStrata {resolved_tag}".strip()
    lines.append(heading)
    lines.append("")
    if resolved_tag:
        lines.append(f"- **Release:** `{resolved_tag}`")
    if resolved_commit:
        lines.append(f"- **Commit:** `{resolved_commit}`")
    if resolved_prev:
        lines.append(f"- **Previous release:** `{resolved_prev}`")
    if resolved_tag or resolved_commit or resolved_prev:
        lines.append("")

    # 1. Highlights
    lines.append("## Highlights")
    lines.append("")
    highlights = data["highlights"]
    if highlights:
        for item in highlights:
            if isinstance(item, dict):
                title = normalize_jargon(str(item.get("title", "")).strip())
                detail = normalize_jargon(str(item.get("detail", item.get("summary", ""))).strip())
                hw = str(item.get("hardware", "") or "").strip()
                model = str(item.get("model", "") or "").strip()
                context_bits = [
                    bit for bit in (model, hw)
                    if bit and bit.lower() not in detail.lower() and bit.lower() not in title.lower()
                ]
                suffix = f" ({', '.join(context_bits)})" if context_bits else ""
                if title and detail:
                    lines.append(f"- **{title}:** {detail}{suffix}")
                elif title:
                    lines.append(f"- **{title}**{suffix}")
                elif detail:
                    lines.append(f"- {detail}{suffix}")
            else:
                text = normalize_jargon(str(item).strip())
                if text:
                    lines.append(f"- {text}")
    else:
        lines.append("- No release highlights provided.")
    lines.append("")

    # 2. Performance Summary (longitudinal)
    lines.append("## Performance Summary")
    lines.append("")
    group_specs = (
        ("apple_silicon", "Apple Silicon (Metal)"),
        ("nvidia_cuda", "NVIDIA CUDA"),
        ("multimodal", "Multimodal (Vision & Omni)"),
    )
    any_longi = False
    for group_key, group_title in group_specs:
        rows = data["longitudinal"].get(group_key) or []
        if not rows:
            continue
        any_longi = True
        lines.append(f"### {group_title}")
        lines.append("")
        lines.append("| Hardware | Model | Workload | Previous | Current | Delta | Notes |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in rows:
            if not isinstance(row, dict):
                continue
            notes_txt = _md_cell(row.get("notes", ""))
            busy_note = _busy_desktop_annotation(row)
            if busy_note:
                notes_txt = (notes_txt + busy_note).strip()
            lines.append(
                "| "
                + " | ".join([
                    _md_cell(row.get("hardware", "")),
                    _md_cell(row.get("model", "")),
                    _md_cell(row.get("workload", "")),
                    _md_cell(row.get("previous", "")),
                    _md_cell(row.get("current", "")),
                    _md_cell(row.get("delta", "")),
                    notes_txt,
                ])
                + " |"
            )
        lines.append("")
    if not any_longi:
        lines.append("No longitudinal benchmark rows recorded for this release.")
        lines.append("")

    # 3. Same-Machine Comparison (competitors)
    lines.append("## Same-Machine Comparison")
    lines.append("")
    competitors = data["competitors"]
    if competitors:
        lines.append("| Scenario | Workload | PolyStrata | Baselines | Wins | Trade-offs | Spec Mode |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in competitors:
            if not isinstance(row, dict):
                continue
            scenario_parts = [_md_cell(row.get("scenario", ""))]
            meta_bits = [
                _md_cell(row.get(k, ""))
                for k in ("hardware", "model")
                if str(row.get(k, "") or "").strip()
            ]
            if meta_bits:
                scenario_parts.append(f"({', '.join(meta_bits)})")
            scenario_cell = " ".join(p for p in scenario_parts if p)
            workload_cell = _md_cell(row.get("workload", "")) + _busy_desktop_annotation(row)
            lines.append(
                "| "
                + " | ".join([
                    scenario_cell,
                    workload_cell.strip(),
                    _md_cell(row.get("polystrata", "")),
                    _format_baselines(row.get("baselines", "")),
                    _md_cell(row.get("wins", "")),
                    _md_cell(row.get("tradeoffs", "")),
                    _md_cell(row.get("spec_mode", "")),
                ])
                + " |"
            )
        lines.append("")
    else:
        lines.append("No same-machine baseline comparisons recorded for this release.")
        lines.append("")

    # 4. Collapsible Methodology (<details>)
    lines.append("<details>")
    lines.append("<summary>Methodology</summary>")
    lines.append("")
    meth_notes = data["methodology_notes"]
    if meth_notes:
        for note in meth_notes:
            lines.append(f"- {normalize_jargon(str(note).strip())}")
    else:
        lines.append(
            "- Same-machine comparisons use identical model quantization, prompt sets, and "
            "same-window back-to-back runs with prefill and decode reported separately."
        )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    # 5. What's New
    lines.append("## What's New")
    lines.append("")
    whats_new = data["whats_new"]
    if whats_new:
        for item in whats_new:
            if isinstance(item, dict):
                area = normalize_jargon(str(item.get("area", "")).strip())
                summary = normalize_jargon(str(item.get("summary", item.get("detail", ""))).strip())
                if area and summary:
                    lines.append(f"- **{area}:** {summary}")
                elif summary:
                    lines.append(f"- {summary}")
            else:
                lines.append(f"- {normalize_jargon(str(item).strip())}")
    else:
        lines.append("- Maintenance and packaging updates.")
    lines.append("")

    # 6. Install & Upgrade
    dl_base = (
        f"https://github.com/simplexai-labs/PolyStrata/releases/download/{resolved_tag}"
        if resolved_tag
        else "https://github.com/simplexai-labs/PolyStrata/releases/latest/download"
    )
    lines.append("## Install & Upgrade")
    lines.append("")
    lines.append("**macOS (Homebrew):**")
    lines.append("")
    lines.append("```bash")
    lines.append("brew update && brew install simplexai-labs/tap/polystrata")
    lines.append("```")
    lines.append("")
    lines.append("**macOS & Linux (one-line installer):**")
    lines.append("")
    lines.append("```bash")
    lines.append(f"curl -fsSL {dl_base}/polystrata-install.sh | sh")
    lines.append("```")
    lines.append("")
    lines.append("**Windows (PowerShell):**")
    lines.append("")
    lines.append("```powershell")
    lines.append(f"irm {dl_base}/polystrata-install.ps1 | iex")
    lines.append("```")
    lines.append("")
    lines.append("**Upgrade an existing script install:**")
    lines.append("")
    lines.append("```bash")
    lines.append("polystrata update")
    lines.append("```")
    lines.append("")

    # 7. Verification Scope
    lines.append("## Verification Scope")
    lines.append("")
    hosts = data["verification_hosts"]
    if hosts:
        lines.append("### Verified Hosts")
        lines.append("")
        for h in hosts:
            if isinstance(h, dict):
                plat_lbl = str(h.get("platform", "")).strip()
                host_lbl = normalize_jargon(str(h.get("host", "")).strip())
                scope_lbl = normalize_jargon(str(h.get("scope", "")).strip())
                prefix = f"**{plat_lbl}** ({host_lbl})" if plat_lbl and host_lbl else f"**{plat_lbl or host_lbl}**"
                lines.append(f"- {prefix}: {scope_lbl}" if scope_lbl else f"- {prefix}")
            else:
                lines.append(f"- {normalize_jargon(str(h).strip())}")
        lines.append("")
    limits = data["untested_limits"]
    if limits:
        lines.append("### Untested & Known Limits")
        lines.append("")
        for lim in limits:
            lines.append(f"- {normalize_jargon(str(lim).strip())}")
        lines.append("")
    if not hosts and not limits:
        lines.append("- Verification scope was not provided.")
        lines.append("")

    # 8. Included Assets
    lines.append("## Included Assets")
    lines.append("")
    if manifest:
        lines.append("| Platform | Version | Asset | Size | SHA-256 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for plat_key, entry in manifest.items():
            lines.append(
                f"| `{plat_key}` | `{entry['version']}` | `{entry['filename']}` | "
                f"{_format_bytes_human(int(entry['bytes']))} | `{entry['sha256']}` |"
            )
        lines.append("")
    else:
        lines.append(
            "See the attached platform archives (`polystrata-macos-arm64.tar.gz`, "
            "`polystrata-linux-x86_64.tar.gz`, `polystrata-linux-aarch64.tar.gz`, "
            "`polystrata-windows-x86_64.zip`), `polystrata-manifest.txt`, and `SHA256SUMS.txt`."
        )
        lines.append("")
    lines.append(
        "> **Manual download tip:** Most users should download the full standalone `polystrata-*` "
        "bundle (CLI + runtime + engine) alongside `polystrata-manifest.txt` and `SHA256SUMS.txt`, "
        "verify the SHA-256 digest and exact byte size, extract the archive, and run "
        "`bin/polystrata doctor` (or `bin\\polystrata.cmd doctor` on Windows). "
        "`strata-poly-*` archives are engine-only components intended for manual or advanced swaps."
    )
    lines.append("")

    # 9. Credits
    lines.append("## Credits")
    lines.append("")
    credits_list = data["credits"]
    if credits_list:
        for item in credits_list:
            lines.append(f"- {normalize_jargon(str(item).strip())}")
    else:
        lines.append("- Built on the Strata project (https://github.com/Niko1221/Strata).")
    lines.append("")

    markdown = "\n".join(lines)
    strict_errors = (
        _validate_strict_notes(
            data,
            tag=resolved_tag,
            commit=resolved_commit,
            markdown=markdown,
        )
        if strict
        else []
    )
    return markdown, strict_errors


# ---- CLI ---------------------------------------------------------------------------------------------------

def _cmd_preflight(args: argparse.Namespace) -> int:
    snapshot = collect_preflight()
    result = classify_preflight(
        snapshot,
        min_free_ram_gib=args.min_free_ram_gib,
        min_free_vram_mib=args.min_free_vram_mib,
        max_gpu_util=args.max_gpu_util,
        gpu_index=args.gpu,
    )
    payload = json.dumps(result, indent=2) + "\n"
    if args.out_json is not None:
        _write_text_atomic(args.out_json, payload)
    sys.stdout.write(payload)
    if not result["ok"]:
        for msg in result["gate_failures"]:
            print(f"preflight FAIL: {msg}", file=sys.stderr)
        return 2
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    result = run_verify(
        install_dir=args.install_dir,
        bin_dir=args.bin_dir,
        expected_version=args.expected_version,
        archive=args.archive,
        manifest=args.manifest,
        sha256sums=args.sha256sums,
        expected_sha256=args.sha256,
        platform_key=args.platform_key,
        allow_no_gpu_driver=args.allow_no_gpu_driver,
        skip_codesign=args.skip_codesign,
        check_metal4_weak=args.check_metal4_weak,
        allow_update_available=args.allow_update_available,
    )
    payload = json.dumps(result, indent=2) + "\n"
    if args.out_json is not None:
        _write_text_atomic(args.out_json, payload)
    sys.stdout.write(payload)
    if result["verdict"] != "PASS":
        for msg in result["errors"]:
            print(f"verify FAIL: {msg}", file=sys.stderr)
        return 1
    return 0


def _cmd_render_notes(args: argparse.Namespace) -> int:
    if args.example_schema:
        sys.stdout.write(json.dumps(example_notes_schema(), indent=2) + "\n")
        return 0

    loaded_inputs: list[Mapping[str, Any]] = []
    for path in args.input:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"render-notes: failed to load input {path}: {exc}", file=sys.stderr)
            return 1
        if not isinstance(raw, dict):
            print(f"render-notes: input {path} must contain a JSON object", file=sys.stderr)
            return 1
        loaded_inputs.append(raw)

    manifest_data: dict[str, dict[str, Any]] | None = None
    if args.manifest is not None:
        try:
            manifest_data = parse_manifest(args.manifest.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError) as exc:
            print(f"render-notes: failed to parse manifest {args.manifest}: {exc}", file=sys.stderr)
            return 1

    markdown, strict_errors = render_release_notes(
        loaded_inputs,
        tag=args.tag,
        commit=args.commit,
        prev_tag=args.prev_tag,
        manifest=manifest_data,
        strict=args.strict,
    )
    if strict_errors:
        for err in strict_errors:
            print(f"render-notes: {err}", file=sys.stderr)
        return 1

    if args.out is not None:
        _write_text_atomic(args.out, markdown)
    else:
        sys.stdout.write(markdown)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="release_accept.py",
        description="Portable PolyStrata release acceptance, preflight, and Release Notes CLI.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # preflight
    p_pre = sub.add_parser(
        "preflight",
        help="Collect host OS/RAM/GPU telemetry and enforce optional idle thresholds.",
    )
    p_pre.add_argument("--min-free-ram-gib", type=float, default=None, help="Fail closed (exit 2) if free RAM GiB is below this threshold")
    p_pre.add_argument("--min-free-vram-mib", type=float, default=None, help="Fail closed (exit 2) if free GPU VRAM MiB is below this threshold")
    p_pre.add_argument("--max-gpu-util", type=float, default=None, help="Fail closed (exit 2) if GPU utilization %% exceeds this threshold")
    p_pre.add_argument("--gpu", type=int, default=None, help="Select specific NVIDIA GPU index")
    p_pre.add_argument("--out-json", type=Path, default=None, help="Write JSON report to this path")
    p_pre.set_defaults(func=_cmd_preflight)

    # verify
    p_ver = sub.add_parser(
        "verify",
        help="Verify an installed PolyStrata bundle under a clean stock OS environment.",
    )
    p_ver.add_argument("--install-dir", required=True, type=Path, help="Installed PolyStrata root directory")
    p_ver.add_argument("--bin-dir", type=Path, default=None, help="Directory holding polystrata launcher (default: <install-dir>/bin or current/bin)")
    p_ver.add_argument("--expected-version", default=None, help="Expected version string in `polystrata --version`")
    p_ver.add_argument("--archive", type=Path, default=None, help="Optional release archive to verify SHA-256 and byte size")
    p_ver.add_argument("--manifest", type=Path, default=None, help="Optional polystrata-manifest.txt to cross-check --archive")
    p_ver.add_argument("--sha256sums", type=Path, default=None, help="Optional SHA256SUMS.txt to cross-check --archive")
    p_ver.add_argument("--sha256", default=None, help="Expected 64-hex SHA-256 digest for --archive")
    p_ver.add_argument("--platform-key", default=None, help="Manifest platform key for --archive (default: match by filename)")
    p_ver.add_argument(
        "--allow-no-gpu-driver",
        action="store_true",
        help="Allow missing libcuda.so.1 in Linux ldd and loader smoke (rc=127) on GPU-less hosts",
    )
    p_ver.add_argument("--skip-codesign", action="store_true", help="Skip macOS codesign --verify --deep --strict checks")
    p_ver.add_argument("--check-metal4-weak", action="store_true", help="Verify macOS Metal 4 weak-external symbols via nm -mu")
    p_ver.add_argument("--allow-update-available", action="store_true", help="Allow `polystrata update --check` to report a newer release available")
    p_ver.add_argument("--out-json", type=Path, default=None, help="Write structured JSON verdict to this path")
    p_ver.set_defaults(func=_cmd_verify)

    # render-notes
    p_notes = sub.add_parser(
        "render-notes",
        help="Render Two-Tier Pyramid Markdown release notes from structured JSON inputs.",
    )
    p_notes.add_argument("--tag", default=None, help="Release tag (e.g. v0.2.20-poly.20)")
    p_notes.add_argument("--commit", default=None, help="40-hex release commit SHA")
    p_notes.add_argument("--prev-tag", default=None, help="Previous release tag")
    p_notes.add_argument("--input", type=Path, action="append", default=[], help="Structured JSON input file (repeatable)")
    p_notes.add_argument("--manifest", type=Path, default=None, help="Optional polystrata-manifest.txt to populate exact asset byte sizes")
    p_notes.add_argument("--out", type=Path, default=None, help="Write rendered Markdown to this file (default: stdout)")
    p_notes.add_argument("--strict", action="store_true", help="Fail non-zero on TBD placeholders, non-40-hex commit, or incomplete perf/comparison entries")
    p_notes.add_argument("--example-schema", action="store_true", help="Print example JSON input template and exit 0")
    p_notes.set_defaults(func=_cmd_render_notes)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

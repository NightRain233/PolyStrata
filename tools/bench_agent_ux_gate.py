#!/usr/bin/env python3
"""Attach-mode Agent UX, cache soak, vision replay, protocol, and SLO gate.

Pure Python 3.9+ standard library only (zero third-party dependencies).
Attaches to a single already-running OpenAI/Anthropic/Responses-compatible server
and never restarts it between suites.

Suites (--suites all | comma-separated subset):
  - realistic_sampling:    Realistic sampling params + thinking/answer TPS +
                           strict JSON tool-call validation + abrupt mid-stream
                           cancel and post-cancel probe.
  - multiroom_soak:        3-room cycling long-prefix soak with interleaved tiny
                           side turns, cache-hit checks, ITL ceiling, and FD /
                           RSS / swap / VRAM drift sampling.
  - cua_multiturn_vision:  Growing multi-turn deterministic PNG replay (with
                           optional concurrent background text workers) and
                           vision recompute checks.
  - protocol_anthropic:    POST /v1/messages strict SSE lifecycle + tiny title
                           side call isolation + cache_read_input_tokens check.
  - protocol_responses:    POST /v1/responses strict SSE framing + thread-title
                           side call isolation + cached_tokens check.
  - slo_audit:             Aggregates structured [strata] slo: lines, cache
                           restore timings, /v1/trace events, and fallback
                           reason counts.
  - concurrent_agent_soak: (opt-in) Multi-wave concurrent shared-prefix agent
                           soak (seed -> burst -> mixed_collision with cold
                           intruders, side titles, and mid-stream cancel/retry
                           -> warm_resume) with tail-latency p95/max and
                           resource-drift gating.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import ctypes
import datetime
import hashlib
import http.client
import json
import math
import os
import platform
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from bench_m4_quick import (  # noqa: E402
    CHARS_PER_TOKEN,
    EngineLogCursor,
    _percentile,
    _trace_event_key,
    build_deterministic_corpus,
    build_headers,
    discover_model,
    fetch_trace_window,
    get_git_sha,
    get_swap_used_mib,
    parse_engine_log_slice,
    parse_macos_swapusage,  # noqa: F401 - re-exported helper from bench_m4_quick
    strip_thinking,
    swap_delta,
)

SCHEMA_NAME = "agent-ux-gate.v1"
SCHEMA_VERSION = 1
ALL_SUITES = (
    "realistic_sampling",
    "multiroom_soak",
    "cua_multiturn_vision",
    "protocol_anthropic",
    "protocol_responses",
    "slo_audit",
)
OPTIONAL_SUITES = ("concurrent_agent_soak",)
VALID_SUITES = ALL_SUITES + OPTIONAL_SUITES
BASE_FALLBACK_KEYS = (
    "sam_disabled",
    "ro_verify_off",
    "kv_cow_miss",
    "swap_throttled",
)
OPTIONAL_CHAT_FIELDS = (
    "stream_options",
    "chat_template_kwargs",
    "presence_penalty",
    "reasoning_budget_tokens",
)
TEXT_ONLY_VISION_PHRASES = (
    "without the vision encoder",
    "cannot read images",
    "does not read images",
    "no image encoder",
)
_LSOF_FD_RE = re.compile(r"^\d+[rwu-]?$")
_SLO_LINE_RE = re.compile(r"\[strata\]\s+slo:\s*(\{.*\})")
_CACHE_EVENT_RE = re.compile(
    r"conversation cache:\s*(parked|restored|skipped)\s+(\d+)\s+tokens[^\n]*?\bin\s+([\d.]+)\s+ms",
    re.IGNORECASE,
)
_CACHE_SKIP_RE = re.compile(
    r"conversation cache:\s*(?:skip parking(?:\s*\(([^)]*)\))?|allocation failed;\s*skip parking)",
    re.IGNORECASE,
)
_EVICTED_PARKED_RE = re.compile(r"evicted\s+.*?\bparked\b", re.IGNORECASE)
_PROC_RSS_RE = re.compile(r"^VmRSS:\s*(\d+)\s*kB", re.IGNORECASE | re.MULTILINE)
_FALLBACK_JSON_RE = re.compile(r'"fallback_reason"\s*:\s*"([^"]+)"')
_VALID_RESPONSES_EVENTS = {
    "response.created",
    "response.in_progress",
    "response.completed",
    "response.output_item.added",
    "response.output_item.done",
    "response.content_part.added",
    "response.content_part.done",
    "response.output_text.delta",
    "response.output_text.done",
    "response.reasoning_text.delta",
    "response.reasoning_text.done",
    "response.reasoning_summary_part.added",
    "response.reasoning_summary_part.done",
    "response.reasoning_summary_text.delta",
    "response.reasoning_summary_text.done",
    "response.function_call_arguments.delta",
    "response.function_call_arguments.done",
}
_MIN_DT_S = 1e-4


# ---------------------------------------------------------------------------
# Errors & small numeric helpers
# ---------------------------------------------------------------------------


class HttpFailure(RuntimeError):
    """HTTP error carrying status code and decoded response body snippet."""

    def __init__(self, status_code: int, body: str, message: str | None = None) -> None:
        self.status_code = int(status_code)
        self.body = body
        detail = message or f"HTTP {self.status_code}: {body[:240]}"
        super().__init__(detail)


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_real_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _round_opt(val: float | None, digits: int = 2) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _pct(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    return _percentile(sorted(vals), pct)


def _read_http_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace")
    except Exception:
        return str(exc)


# ---------------------------------------------------------------------------
# Deterministic PNG generation & caching (pure stdlib: zlib + struct)
# ---------------------------------------------------------------------------


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def generate_deterministic_png(image_id: int, size: int = 128) -> bytes:
    """Generate a valid deterministic 8-bit RGB PNG distinct per image_id."""
    if size < 16:
        raise ValueError(f"PNG size must be >= 16, got {size}")
    seed = ((int(image_id) + 1) * 2654435761) & 0xFFFFFFFF
    r_base = (seed >> 16) & 0xFF
    g_base = (seed >> 8) & 0xFF
    b_base = seed & 0xFF
    bar_row = (seed % max(1, size - 8)) + 4
    bar_col = ((seed >> 4) % max(1, size - 8)) + 4
    raw = bytearray()
    for y in range(size):
        raw.append(0)  # PNG filter type 0 (None)
        gy = (g_base + (y * 197) // max(1, size)) & 0xFF
        is_hband = abs(y - bar_row) <= 3
        for x in range(size):
            if x < 2 or y < 2 or x >= size - 2 or y >= size - 2:
                r, g, b = r_base, g_base, b_base
            elif is_hband or abs(x - bar_col) <= 3:
                r = (r_base ^ 0xA5) & 0xFF
                g = (g_base ^ 0x5A) & 0xFF
                b = (b_base ^ 0xC3) & 0xFF
            else:
                tile = ((x // 8) + (y // 8) + image_id) & 1
                r = (r_base + (x * 211) // max(1, size) + (32 if tile else 0)) & 0xFF
                g = (gy + (x * 29) // max(1, size)) & 0xFF
                b = (b_base + ((x ^ y) * 3 + image_id * 37)) & 0xFF
            raw.extend((r, g, b))
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


class PngCache:
    """In-memory cache ensuring historical turns reuse identical PNG bytes verbatim."""

    def __init__(self, size: int = 128) -> None:
        self.size = int(size)
        self._bytes_cache: dict[int, bytes] = {}
        self._uri_cache: dict[int, str] = {}
        self._sha_cache: dict[int, str] = {}

    def get_bytes(self, image_id: int) -> bytes:
        key = int(image_id)
        if key not in self._bytes_cache:
            data = generate_deterministic_png(key, self.size)
            self._bytes_cache[key] = data
            self._sha_cache[key] = hashlib.sha256(data).hexdigest()
            self._uri_cache[key] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        return self._bytes_cache[key]

    def get_data_uri(self, image_id: int) -> str:
        self.get_bytes(image_id)
        return self._uri_cache[int(image_id)]

    def get_sha256(self, image_id: int) -> str:
        self.get_bytes(image_id)
        return self._sha_cache[int(image_id)]


# ---------------------------------------------------------------------------
# Log cursors (rotation/truncation safe) & structured log parsers
# ---------------------------------------------------------------------------


class LogTailCursor:
    """Tracks byte offset and (st_dev, st_ino) for rotation/truncation-safe log tailing."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self._engine_cursor = EngineLogCursor(self.path) if self.path else None
        self.initial_marker = self.mark()

    def _stat_info(self) -> tuple[int, tuple[int, int] | None]:
        if not self.path or not self.path.exists():
            return 0, None
        try:
            st = self.path.stat()
            return int(st.st_size), (int(st.st_dev), int(st.st_ino))
        except OSError:
            return 0, None

    def mark(self) -> dict[str, Any]:
        size, file_id = self._stat_info()
        return {"offset": size, "file_id": file_id}

    def zero_marker(self) -> dict[str, Any]:
        _, file_id = self._stat_info()
        return {"offset": 0, "file_id": file_id}

    def _effective_offset(self, marker: dict[str, Any] | None) -> int:
        if not marker:
            return 0
        size, cur_id = self._stat_info()
        prev_off = int(marker.get("offset") or 0)
        prev_id = marker.get("file_id")
        if prev_id is not None and cur_id is not None and cur_id != prev_id:
            return 0
        if size < prev_off:
            return 0
        return prev_off

    def read_text_since(self, marker: dict[str, Any] | None) -> str:
        if not self.path or not self.path.exists():
            return ""
        start = self._effective_offset(marker)
        try:
            with self.path.open("rb") as f:
                f.seek(start)
                data = f.read()
            return data.decode("utf-8", errors="replace")
        except OSError:
            return ""

    def read_engine_since(self, marker: dict[str, Any] | None) -> dict[str, Any] | None:
        if self._engine_cursor is None or not self.path or not self.path.exists():
            return None
        start = self._effective_offset(marker)
        return self._engine_cursor.read_since(start)

    def read_banner(self) -> dict[str, Any] | None:
        if self._engine_cursor is None:
            return None
        return self._engine_cursor.read_banner()


def init_fallback_counts() -> dict[str, int]:
    return {k: 0 for k in BASE_FALLBACK_KEYS}


def _record_fallback(
    counts: dict[str, int],
    events: list[dict[str, Any]],
    matched_on_line: set[str],
    key: str,
    source: str,
    line: str,
) -> None:
    norm = str(key).strip()
    if not norm or norm.lower() in ("none", "null"):
        return
    if norm in matched_on_line:
        return
    matched_on_line.add(norm)
    counts[norm] = counts.get(norm, 0) + 1
    if len(events) < 50:
        events.append({"key": norm, "source": source, "line": line[:200]})


def parse_structured_logs(text: str, *, source: str = "log") -> dict[str, Any]:
    """Parse [strata] slo: JSON lines, conversation cache events, and fallback patterns."""
    slo_records: list[dict[str, Any]] = []
    cache_events: list[dict[str, Any]] = []
    restore_ms: list[float] = []
    fallback_counts = init_fallback_counts()
    fallback_events: list[dict[str, Any]] = []

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        matched: set[str] = set()

        m_slo = _SLO_LINE_RE.search(line)
        if m_slo:
            try:
                obj = json.loads(m_slo.group(1))
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                slo_records.append(obj)
                fr = obj.get("fallback_reason")
                if isinstance(fr, str):
                    _record_fallback(fallback_counts, fallback_events, matched, fr, "slo", line)
                elif isinstance(fr, list):
                    for item in fr:
                        if isinstance(item, str):
                            _record_fallback(fallback_counts, fallback_events, matched, item, "slo", line)

        m_cache = _CACHE_EVENT_RE.search(line)
        if m_cache:
            action = m_cache.group(1).lower()
            tokens = int(m_cache.group(2))
            dur_ms = float(m_cache.group(3))
            cache_events.append({
                "action": action,
                "tokens": tokens,
                "ms": dur_ms,
                "raw": line[:200],
            })
            if action == "restored":
                restore_ms.append(dur_ms)
            elif action == "skipped":
                _record_fallback(fallback_counts, fallback_events, matched, "kv_cow_miss", source, line)
        elif _CACHE_SKIP_RE.search(line):
            cache_events.append({"action": "skipped", "tokens": None, "ms": None, "raw": line[:200]})
            _record_fallback(fallback_counts, fallback_events, matched, "kv_cow_miss", source, line)

        # Known fallback patterns (single count per key per line).
        if (
            re.search(r"\bsam_disabled\b", low)
            or "starting again without a drafter" in low
            or "shut_off_or_throttled" in low
        ):
            _record_fallback(fallback_counts, fallback_events, matched, "sam_disabled", source, line)
        if re.search(r"\bro_verify_off\b", low):
            _record_fallback(fallback_counts, fallback_events, matched, "ro_verify_off", source, line)
        if re.search(r"\bkv_cow_miss\b", low) or _EVICTED_PARKED_RE.search(line):
            _record_fallback(fallback_counts, fallback_events, matched, "kv_cow_miss", source, line)
        if (
            re.search(r"\bswap_throttled\b", low)
            or "host ram pressure" in low
            or re.search(r"\bsoft_floor\b", low)
        ):
            _record_fallback(fallback_counts, fallback_events, matched, "swap_throttled", source, line)

        for m_fb in _FALLBACK_JSON_RE.finditer(line):
            _record_fallback(fallback_counts, fallback_events, matched, m_fb.group(1), source, line)

    return {
        "slo_records": slo_records,
        "cache_events": cache_events,
        "restore_ms": restore_ms,
        "fallback_counts": fallback_counts,
        "fallback_events": fallback_events,
    }


def _collect_distinct_log_cursors(
    engine_cursor: LogTailCursor | None,
    server_cursor: LogTailCursor | None,
) -> list[tuple[str, LogTailCursor]]:
    out: list[tuple[str, LogTailCursor]] = []
    seen_paths: set[str] = set()
    for label, cur in (("server_log", server_cursor), ("engine_log", engine_cursor)):
        if cur is None or cur.path is None:
            continue
        try:
            key = str(cur.path.resolve())
        except OSError:
            key = str(cur.path)
        if key in seen_paths:
            continue
        seen_paths.add(key)
        out.append((label, cur))
    return out


# ---------------------------------------------------------------------------
# Resource sampling (FD, RSS, swap, VRAM)
# ---------------------------------------------------------------------------


def parse_lsof_fd_count(text: str) -> int:
    """Count open numeric file descriptors from `lsof -n -P -p <pid>` output."""
    count = 0
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        if parts[0] == "COMMAND" and parts[3] == "FD":
            continue
        if _LSOF_FD_RE.match(parts[3]):
            count += 1
    return count


_WIN32_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


class _Win32ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_win32_handle_count(pid: int) -> int | None:
    """Return open handle count for pid on Windows via kernel32.GetProcessHandleCount."""
    if pid <= 0 or pid > 0xFFFFFFFF:
        return None
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    try:
        kernel32 = windll.kernel32
        open_process = kernel32.OpenProcess
        open_process.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        open_process.restype = ctypes.c_void_p

        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [ctypes.c_void_p]
        close_handle.restype = ctypes.c_int

        get_handle_count = kernel32.GetProcessHandleCount
        get_handle_count.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        get_handle_count.restype = ctypes.c_int

        handle = open_process(_WIN32_PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
        if not handle:
            return None
        try:
            count = ctypes.c_uint32(0)
            if not get_handle_count(handle, ctypes.byref(count)):
                return None
            return int(count.value)
        finally:
            close_handle(handle)
    except (OSError, AttributeError, ValueError):
        return None


def _get_win32_rss_mib(pid: int) -> float | None:
    """Return process working set (RSS) in MiB on Windows via K32GetProcessMemoryInfo/psapi."""
    if pid <= 0 or pid > 0xFFFFFFFF:
        return None
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    try:
        kernel32 = windll.kernel32
        open_process = kernel32.OpenProcess
        open_process.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        open_process.restype = ctypes.c_void_p

        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [ctypes.c_void_p]
        close_handle.restype = ctypes.c_int

        get_mem_info = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if get_mem_info is None:
            psapi = getattr(windll, "psapi", None)
            if psapi is None:
                return None
            get_mem_info = getattr(psapi, "GetProcessMemoryInfo", None)
        if get_mem_info is None:
            return None
        get_mem_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Win32ProcessMemoryCounters),
            ctypes.c_uint32,
        ]
        get_mem_info.restype = ctypes.c_int

        handle = open_process(_WIN32_PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
        if not handle:
            return None
        try:
            pmc = _Win32ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(pmc)
            if not get_mem_info(handle, ctypes.byref(pmc), pmc.cb):
                return None
            return round(int(pmc.WorkingSetSize) / (1024.0 * 1024.0), 2)
        finally:
            close_handle(handle)
    except (OSError, AttributeError, ValueError):
        return None


def count_open_fds(pid: int | None) -> int | None:
    """Return open FD/handle count for pid on Linux (/proc), Windows (Win32 GetProcessHandleCount), or macOS (lsof), else None."""
    if pid is None or pid <= 0:
        return None
    if sys.platform == "win32":
        return _get_win32_handle_count(int(pid))
    if sys.platform.startswith("linux"):
        try:
            return len(os.listdir(f"/proc/{int(pid)}/fd"))
        except OSError:
            return None
    try:
        out = subprocess.check_output(
            ["lsof", "-n", "-P", "-p", str(int(pid))],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if not out.strip():
        return None
    return parse_lsof_fd_count(out)


def parse_proc_status_rss_mib(text: str) -> float | None:
    """Parse Linux /proc/<pid>/status VmRSS line into MiB."""
    m = _PROC_RSS_RE.search(text or "")
    if not m:
        return None
    return round(int(m.group(1)) / 1024.0, 2)


def get_process_rss_mib(pid: int | None) -> float | None:
    """Return process RSS/working set in MiB via Windows (Win32 K32GetProcessMemoryInfo/psapi), Linux (/proc/<pid>/status), or `ps` fallback."""
    if pid is None or pid <= 0:
        return None
    if sys.platform == "win32":
        return _get_win32_rss_mib(int(pid))
    if sys.platform.startswith("linux"):
        try:
            txt = Path(f"/proc/{int(pid)}/status").read_text(encoding="utf-8", errors="replace")
            val = parse_proc_status_rss_mib(txt)
            if val is not None:
                return val
        except OSError:
            pass
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(int(pid))],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        ).strip()
        if not out:
            return None
        return round(int(out.splitlines()[0].strip()) / 1024.0, 2)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def get_vram_used_mib(gpu_index: int | None = None) -> float | None:
    """Return NVIDIA GPU memory.used in MiB via nvidia-smi, else None."""
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    if gpu_index is not None:
        cmd.extend(["-i", str(int(gpu_index))])
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10.0)
    except (OSError, subprocess.SubprocessError):
        return None
    vals: list[float] = []
    for raw in out.splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            vals.append(float(s.split(",")[0].strip()))
        except ValueError:
            return None
    if not vals:
        return None
    return round(sum(vals), 1)


def sample_resources(
    pid: int | None,
    gpu_index: int | None,
    label: str,
) -> dict[str, Any]:
    sw = get_swap_used_mib()
    return {
        "label": label,
        "ts_ms": int(time.time() * 1000),
        "open_fds": count_open_fds(pid),
        "rss_mib": get_process_rss_mib(pid),
        "swap_used_mib": round(sw, 1) if sw is not None else None,
        "vram_used_mib": get_vram_used_mib(gpu_index),
    }


def _peak_opt(samples: list[dict[str, Any]], key: str) -> float | int | None:
    vals = [s[key] for s in samples if s.get(key) is not None]
    return max(vals) if vals else None


def summarize_resource_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {
            "before": None,
            "after": None,
            "fd_delta": None,
            "rss_delta_mib": None,
            "swap_delta_mib": None,
            "vram_delta_mib": None,
            "fd_peak": None,
            "rss_peak_mib": None,
            "swap_peak_mib": None,
            "vram_peak_mib": None,
            "samples": [],
        }
    before = samples[0]
    after = samples[-1]
    fd_delta = (
        int(after["open_fds"] - before["open_fds"])
        if before.get("open_fds") is not None and after.get("open_fds") is not None
        else None
    )
    rss_delta = (
        round(float(after["rss_mib"]) - float(before["rss_mib"]), 2)
        if before.get("rss_mib") is not None and after.get("rss_mib") is not None
        else None
    )
    vram_delta = (
        round(float(after["vram_used_mib"]) - float(before["vram_used_mib"]), 1)
        if before.get("vram_used_mib") is not None and after.get("vram_used_mib") is not None
        else None
    )
    return {
        "before": before,
        "after": after,
        "fd_delta": fd_delta,
        "rss_delta_mib": rss_delta,
        "swap_delta_mib": swap_delta(before.get("swap_used_mib"), after.get("swap_used_mib")),
        "vram_delta_mib": vram_delta,
        "fd_peak": _peak_opt(samples, "open_fds"),
        "rss_peak_mib": _peak_opt(samples, "rss_mib"),
        "swap_peak_mib": _peak_opt(samples, "swap_used_mib"),
        "vram_peak_mib": _peak_opt(samples, "vram_used_mib"),
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# SSE parsers & HTTP clients
# ---------------------------------------------------------------------------


def _iter_sse_events(resp: Any) -> list[tuple[str | None, str, bool]]:
    """Read an SSE HTTP response into (event_name, data_str, is_heartbeat) tuples.

    Skips pure SSE comment/heartbeat lines (`: ...`) so callers see only data events.
    """
    events: list[tuple[str | None, str, bool]] = []
    event_name: str | None = None
    data_lines: list[str] = []

    def _flush() -> None:
        nonlocal event_name, data_lines
        if event_name is not None or data_lines:
            events.append((event_name, "\n".join(data_lines), False))
        event_name = None
        data_lines = []

    for raw in resp:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            _flush()
            continue
        if line.startswith(":"):
            continue
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""
        if field == "event":
            event_name = value.strip()
        elif field == "data":
            data_lines.append(value)
    _flush()
    return events


def _extract_openai_cached_tokens(usage: dict[str, Any] | None) -> int | None:
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        if "cached_tokens" in details and _is_real_num(details["cached_tokens"]):
            return int(details["cached_tokens"])
        return None
    if "cached_tokens" in usage and _is_real_num(usage["cached_tokens"]):
        return int(usage["cached_tokens"])
    return None


def _compute_reasoning_answer_tps(
    *,
    reasoning: str,
    content: str,
    reasoning_ts: list[float],
    content_ts: list[float],
    usage: dict[str, Any] | None,
) -> dict[str, Any]:
    comp_tokens: int | None = None
    reasoning_tokens: int | None = None
    if isinstance(usage, dict):
        raw_comp = usage.get("completion_tokens")
        if _is_real_int(raw_comp) and int(raw_comp) >= 0:
            comp_tokens = int(raw_comp)
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            raw_rt = details.get("reasoning_tokens")
            if _is_real_int(raw_rt) and int(raw_rt) >= 0:
                reasoning_tokens = int(raw_rt)

    source = "chunk_fallback"
    think_tok: float | None = None
    ans_tok: float | None = None

    if reasoning_tokens is not None and reasoning_tokens > 0:
        source = "usage_exact"
        think_tok = float(reasoning_tokens)
        if comp_tokens is not None:
            ans_tok = float(max(0, comp_tokens - reasoning_tokens))
        elif content_ts:
            ans_tok = float(len(content_ts))
    elif comp_tokens is not None and comp_tokens > 0 and (len(reasoning) + len(content)) > 0:
        source = "usage_proportional"
        if reasoning and not content:
            think_tok = float(comp_tokens)
            ans_tok = 0.0
        elif content and not reasoning:
            think_tok = 0.0
            ans_tok = float(comp_tokens)
        else:
            ratio = len(reasoning) / float(len(reasoning) + len(content))
            think_tok = comp_tokens * ratio
            ans_tok = float(comp_tokens) - think_tok
    else:
        think_tok = float(len(reasoning_ts)) if reasoning_ts else 0.0
        ans_tok = float(len(content_ts)) if content_ts else 0.0

    def _span_tps(ts_list: list[float], tok_count: float | None, next_ts: list[float] | None) -> float | None:
        if tok_count is None or tok_count <= 0 or not ts_list:
            return None
        if len(ts_list) >= 2:
            dt = ts_list[-1] - ts_list[0]
            if dt < _MIN_DT_S:
                return None
            numer = max(1.0, tok_count - 1.0) if tok_count >= 2.0 else tok_count
            return round(numer / dt, 2)
        if next_ts:
            dt = next_ts[0] - ts_list[0]
            if dt >= _MIN_DT_S:
                return round(tok_count / dt, 2)
        return None

    return {
        "thinking_tps": _span_tps(reasoning_ts, think_tok, content_ts),
        "answer_tps": _span_tps(content_ts, ans_tok, None),
        "thinking_tps_source": source,
        "reasoning_tokens": reasoning_tokens if reasoning_tokens is not None else (
            int(round(think_tok)) if think_tok is not None and reasoning else 0
        ),
        "completion_tokens": comp_tokens,
    }


def _rejected_optional_fields(err_body: str, active_optional: dict[str, Any]) -> list[str]:
    low = (err_body or "").lower()
    return [k for k in active_optional if k in low]


def stream_chat_completion_ux(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    temperature: float | None = None,
    top_p: float | None = None,
    presence_penalty: float | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    reasoning_budget_tokens: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    include_usage: bool = True,
    api_key: str | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Stream POST /v1/chat/completions with strict usage/ITL/reasoning tracking."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    dropped: set[str] = set()
    warnings: list[str] = []

    for _attempt in range(len(OPTIONAL_CHAT_FIELDS) + 1):
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "stream": True,
        }
        active_optional: dict[str, Any] = {}
        if include_usage and "stream_options" not in dropped:
            val = {"include_usage": True}
            body["stream_options"] = val
            active_optional["stream_options"] = val
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if presence_penalty is not None and "presence_penalty" not in dropped:
            body["presence_penalty"] = presence_penalty
            active_optional["presence_penalty"] = presence_penalty
        if chat_template_kwargs is not None and "chat_template_kwargs" not in dropped:
            body["chat_template_kwargs"] = chat_template_kwargs
            active_optional["chat_template_kwargs"] = chat_template_kwargs
        if (
            reasoning_budget_tokens is not None
            and int(reasoning_budget_tokens) > 0
            and "reasoning_budget_tokens" not in dropped
        ):
            rb_val = int(reasoning_budget_tokens)
            body["reasoning_budget_tokens"] = rb_val
            active_optional["reasoning_budget_tokens"] = rb_val
        if tools is not None:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice

        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=build_headers(api_key), method="POST")
        t0 = time.monotonic()
        chunk_ts: list[float] = []
        reasoning_ts: list[float] = []
        content_ts: list[float] = []
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_map: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] | None = None
        finish_reason: str | None = None

        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status_code = int(getattr(resp, "status", 200))
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj.get("usage"), dict):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    ch0 = choices[0]
                    if ch0.get("finish_reason"):
                        finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta") or {}
                    c = delta.get("content") or ""
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    tcs = delta.get("tool_calls") or []
                    if c or rc or tcs:
                        now = time.monotonic()
                        chunk_ts.append(now)
                        if rc:
                            reasoning_ts.append(now)
                        if c:
                            content_ts.append(now)
                    if c:
                        content_parts.append(str(c))
                    if rc:
                        reasoning_parts.append(str(rc))
                    for tc in tcs:
                        idx = int(tc.get("index", 0))
                        slot = tool_calls_map.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            slot["id"] = str(tc["id"])
                        if tc.get("type"):
                            slot["type"] = str(tc["type"])
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += str(fn["arguments"])
        except urllib.error.HTTPError as exc:
            err_body = _read_http_error_body(exc)
            if exc.code == 400 and active_optional:
                to_drop = _rejected_optional_fields(err_body, active_optional)
                if to_drop:
                    for field in to_drop:
                        dropped.add(field)
                    warnings.append(f"HTTP 400 rejected optional field(s) {to_drop}; retried without them")
                    continue
            raise HttpFailure(exc.code, err_body) from exc

        t_end = time.monotonic()
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]
        first_ts = chunk_ts[0] if chunk_ts else t_end
        last_ts = chunk_ts[-1] if chunk_ts else t_end
        ttft_ms = (first_ts - t0) * 1000.0
        itl_ms_list = [(chunk_ts[i] - chunk_ts[i - 1]) * 1000.0 for i in range(1, len(chunk_ts))]
        tps_info = _compute_reasoning_answer_tps(
            reasoning=reasoning,
            content=content,
            reasoning_ts=reasoning_ts,
            content_ts=content_ts,
            usage=usage,
        )
        prompt_tokens: int | None = None
        if isinstance(usage, dict) and _is_real_int(usage.get("prompt_tokens")):
            prompt_tokens = int(usage["prompt_tokens"])
        cached_tokens = _extract_openai_cached_tokens(usage)
        comp_tokens = tps_info["completion_tokens"]
        if comp_tokens is None:
            comp_tokens = len(chunk_ts)

        return {
            "status_code": status_code,
            "wall_s": round(t_end - t0, 3),
            "t_start": t0,
            "first_ts": first_ts,
            "last_ts": last_ts,
            "end_ts": t_end,
            "ttft_ms": round(ttft_ms, 2),
            "itl_ms_list": itl_ms_list,
            "itl_max_ms": _round_opt(max(itl_ms_list) if itl_ms_list else None, 2),
            "itl_p90_ms": _round_opt(_pct(itl_ms_list, 90.0), 2),
            "itl_p95_ms": _round_opt(_pct(itl_ms_list, 95.0), 2),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": comp_tokens,
            "reasoning_tokens": tps_info["reasoning_tokens"],
            "thinking_tps": tps_info["thinking_tps"],
            "answer_tps": tps_info["answer_tps"],
            "thinking_tps_source": tps_info["thinking_tps_source"],
            "finish_reason": finish_reason,
            "content": content,
            "reasoning": reasoning,
            "final_text": strip_thinking(content),
            "tool_calls": tool_calls,
            "usage": usage,
            "warnings": warnings,
        }

    raise RuntimeError("Exceeded optional-field retry limit on /v1/chat/completions")


def run_mid_stream_cancel(
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    cancel_after_chunks: int = 3,
    cancel_after_s: float = 15.0,
    cancel_settle_s: float = 0.2,
    timeout_s: float = 300.0,
    messages: list[dict[str, Any]] | None = None,
    max_tokens: int = 256,
    enable_thinking: bool = True,
    reasoning_budget_tokens: int | None = None,
    probe_messages: list[dict[str, Any]] | None = None,
    probe_max_tokens: int = 64,
    probe_enable_thinking: bool | None = None,
    probe_itl_out: list[float] | None = None,
) -> dict[str, Any]:
    """Open a streaming request with http.client, abort socket mid-stream, and probe recovery."""
    parsed = urllib.parse.urlparse(base_url)
    scheme = parsed.scheme.lower() or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    req_path = base_path + "/v1/chat/completions"
    headers = build_headers(api_key)

    cancel_msgs = (
        messages
        if messages is not None
        else [
            {"role": "system", "content": "You are a thorough systems engineer."},
            {
                "role": "user",
                "content": (
                    "Write a detailed 12-point explanation of how paged KV caches, speculative "
                    "decoding, and prefix reuse interact under concurrent load."
                ),
            },
        ]
    )

    dropped: set[str] = set()
    warnings: list[str] = []
    status_code: int | None = None
    chunks_read = 0
    stream_elapsed_s = 0.0
    aborted = False

    for _attempt in range(len(OPTIONAL_CHAT_FIELDS) + 1):
        body: dict[str, Any] = {
            "model": model,
            "messages": cancel_msgs,
            "max_tokens": int(max_tokens),
            "temperature": 0.6,
            "top_p": 0.95,
            "stream": True,
        }
        active_optional: dict[str, Any] = {}
        if "presence_penalty" not in dropped:
            body["presence_penalty"] = 0.2
            active_optional["presence_penalty"] = 0.2
        if "chat_template_kwargs" not in dropped:
            body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
            active_optional["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
        if (
            reasoning_budget_tokens is not None
            and int(reasoning_budget_tokens) > 0
            and "reasoning_budget_tokens" not in dropped
        ):
            rb_val = int(reasoning_budget_tokens)
            body["reasoning_budget_tokens"] = rb_val
            active_optional["reasoning_budget_tokens"] = rb_val

        payload = json.dumps(body).encode("utf-8")
        conn_timeout = min(max(1.0, float(timeout_s)), max(1.0, float(cancel_after_s)))
        if scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=conn_timeout)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=conn_timeout)

        retry_without: list[str] = []
        try:
            conn.request("POST", req_path, body=payload, headers=headers)
            resp = conn.getresponse()
            status_code = int(resp.status)
            if status_code == 400 and active_optional:
                err_body = resp.read().decode("utf-8", errors="replace")
                to_drop = _rejected_optional_fields(err_body, active_optional)
                if to_drop:
                    retry_without = to_drop
                else:
                    return {
                        "passed": False,
                        "cancel_http_status": status_code,
                        "chunks_read": 0,
                        "stream_elapsed_s": 0.0,
                        "aborted": False,
                        "probe": None,
                        "warnings": warnings,
                        "error": f"cancel stream HTTP 400: {err_body[:200]}",
                    }
            elif status_code != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                return {
                    "passed": False,
                    "cancel_http_status": status_code,
                    "chunks_read": 0,
                    "stream_elapsed_s": 0.0,
                    "aborted": False,
                    "probe": None,
                    "warnings": warnings,
                    "error": f"cancel stream HTTP {status_code}: {err_body[:200]}",
                }
            else:
                stream_t0 = time.monotonic()
                while chunks_read < cancel_after_chunks and (time.monotonic() - stream_t0) < cancel_after_s:
                    raw = resp.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    chunks_read += 1
                stream_elapsed_s = round(time.monotonic() - stream_t0, 3)
                aborted = True
        except (OSError, http.client.HTTPException) as exc:
            return {
                "passed": False,
                "cancel_http_status": status_code,
                "chunks_read": chunks_read,
                "stream_elapsed_s": stream_elapsed_s,
                "aborted": False,
                "probe": None,
                "warnings": warnings,
                "error": f"cancel stream socket error: {exc}",
            }
        finally:
            sock = conn.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
            try:
                conn.close()
            except OSError:
                pass

        if retry_without:
            for field in retry_without:
                dropped.add(field)
            warnings.append(f"HTTP 400 rejected optional field(s) {retry_without} on cancel stream; retried")
            continue
        break

    if cancel_settle_s > 0:
        time.sleep(cancel_settle_s)

    probe_info: dict[str, Any]
    probe_ok = False
    probe_error: str | None = None
    try:
        probe_kwargs: dict[str, Any] = {
            "max_tokens": int(probe_max_tokens),
            "api_key": api_key,
            "timeout_s": timeout_s,
        }
        if probe_enable_thinking is not None:
            probe_kwargs["chat_template_kwargs"] = {"enable_thinking": bool(probe_enable_thinking)}
        if reasoning_budget_tokens is not None and int(reasoning_budget_tokens) > 0:
            probe_kwargs["reasoning_budget_tokens"] = int(reasoning_budget_tokens)
        probe = stream_chat_completion_ux(
            base_url,
            model,
            probe_messages if probe_messages is not None else [{"role": "user", "content": "Reply with OK only."}],
            **probe_kwargs,
        )
        warnings.extend(probe.get("warnings") or [])
        if probe_itl_out is not None:
            probe_itl_out.extend(probe["itl_ms_list"])
        non_empty = bool(probe["content"].strip() or probe["reasoning"].strip())
        probe_ok = probe["status_code"] == 200 and non_empty
        probe_info = {
            "status_code": probe["status_code"],
            "ttft_ms": probe["ttft_ms"],
            "completion_tokens": probe["completion_tokens"],
            "cached_tokens": probe["cached_tokens"],
            "itl_max_ms": probe["itl_max_ms"],
            "non_empty": non_empty,
            "preview": (probe["final_text"] or probe["reasoning"])[:80],
        }
        if not non_empty:
            probe_error = "post-cancel probe returned empty content and reasoning"
    except Exception as exc:
        probe_error = f"post-cancel probe failed: {exc}"
        probe_info = {"status_code": getattr(exc, "status_code", None), "non_empty": False, "error": str(exc)[:200]}

    cancel_ok = status_code == 200 and aborted and chunks_read > 0
    err = None
    if not cancel_ok:
        err = f"cancel stream did not deliver SSE chunks (status={status_code}, chunks={chunks_read})"
    elif not probe_ok:
        err = probe_error
    return {
        "passed": bool(cancel_ok and probe_ok),
        "cancel_http_status": status_code,
        "chunks_read": chunks_read,
        "stream_elapsed_s": stream_elapsed_s,
        "aborted": aborted,
        "probe": probe_info,
        "warnings": warnings,
        "error": err,
    }


def _build_anthropic_headers(api_key: str | None) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["x-api-key"] = api_key
    return headers


def validate_anthropic_sse(events: list[tuple[str | None, str, bool]]) -> dict[str, Any]:
    """Strictly validate Anthropic /v1/messages SSE lifecycle and extract blocks/usage."""
    errors: list[str] = []
    started = False
    stopped = False
    saw_message_delta = False
    open_blocks: dict[int, dict[str, Any]] = {}
    closed_indices: set[int] = set()
    ordered_blocks: list[dict[str, Any]] = []
    blocks_by_index: dict[int, dict[str, Any]] = {}
    stop_reason: str | None = None
    cache_read_input_tokens: int | None = None
    output_tokens: int | None = None
    event_types: list[str] = []

    for event_name, data_str, _is_hb in events:
        if stopped:
            errors.append(f"trailing event after message_stop: {event_name or 'unnamed'}")
            break
        if event_name == "error":
            errors.append(f"received SSE error event: {data_str[:160]}")
            break
        try:
            obj = json.loads(data_str)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON in SSE event {event_name!r}: {exc}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"SSE payload for {event_name!r} is not a JSON object")
            continue
        etype = obj.get("type")
        if etype == "error":
            errors.append(f"received error payload: {str(obj)[:160]}")
            break
        if not isinstance(etype, str) or not etype:
            errors.append(f"SSE event {event_name!r} missing string type field")
            continue
        if event_name is not None and event_name != etype:
            errors.append(f"SSE event name {event_name!r} != payload type {etype!r}")
        if etype == "ping":
            continue
        event_types.append(etype)

        if not started:
            if etype != "message_start":
                errors.append(f"expected first event message_start, got {etype!r}")
                break
            started = True
            continue

        if etype == "message_start":
            errors.append("duplicate message_start event")
        elif etype == "content_block_start":
            if saw_message_delta:
                errors.append("content_block_start after message_delta")
            idx = obj.get("index")
            blk = obj.get("content_block")
            if not _is_real_int(idx) or idx < 0:
                errors.append(f"content_block_start invalid index: {idx!r}")
                continue
            if idx in open_blocks or idx in closed_indices:
                errors.append(f"content_block_start duplicate/reused index {idx}")
                continue
            if not isinstance(blk, dict) or not isinstance(blk.get("type"), str):
                errors.append(f"content_block_start index {idx} missing content_block.type")
                continue
            rec: dict[str, Any] = {
                "index": idx,
                "type": blk["type"],
                "text": str(blk.get("text") or ""),
                "thinking": str(blk.get("thinking") or ""),
                "signature": blk.get("signature"),
                "id": blk.get("id"),
                "name": blk.get("name"),
                "initial_input": blk.get("input"),
                "partial_json": "",
            }
            open_blocks[idx] = rec
            blocks_by_index[idx] = rec
            ordered_blocks.append(rec)
        elif etype == "content_block_delta":
            idx = obj.get("index")
            delta = obj.get("delta")
            if not _is_real_int(idx) or idx not in open_blocks:
                errors.append(f"orphan content_block_delta for index {idx!r}")
                continue
            if not isinstance(delta, dict):
                errors.append(f"content_block_delta index {idx} missing delta object")
                continue
            rec = open_blocks[idx]
            dtype = delta.get("type")
            if dtype == "text_delta":
                rec["text"] += str(delta.get("text") or "")
            elif dtype == "thinking_delta":
                rec["thinking"] += str(delta.get("thinking") or "")
            elif dtype == "input_json_delta":
                rec["partial_json"] += str(delta.get("partial_json") or "")
            elif dtype == "signature_delta" and delta.get("signature"):
                rec["signature"] = str(delta["signature"])
        elif etype == "content_block_stop":
            idx = obj.get("index")
            if not _is_real_int(idx) or idx not in open_blocks:
                errors.append(f"orphan/duplicate content_block_stop for index {idx!r}")
                continue
            del open_blocks[idx]
            closed_indices.add(idx)
        elif etype == "message_delta":
            if saw_message_delta:
                errors.append("duplicate message_delta event")
            if open_blocks:
                errors.append(f"message_delta arrived with unclosed block(s): {sorted(open_blocks)}")
            saw_message_delta = True
            delta = obj.get("delta")
            if isinstance(delta, dict) and delta.get("stop_reason") is not None:
                stop_reason = str(delta["stop_reason"])
            usage = obj.get("usage")
            if isinstance(usage, dict):
                if _is_real_int(usage.get("cache_read_input_tokens")):
                    cache_read_input_tokens = int(usage["cache_read_input_tokens"])
                if _is_real_int(usage.get("output_tokens")):
                    output_tokens = int(usage["output_tokens"])
        elif etype == "message_stop":
            if not saw_message_delta:
                errors.append("message_stop arrived before message_delta")
            if open_blocks:
                errors.append(f"message_stop arrived with unclosed block(s): {sorted(open_blocks)}")
            stopped = True
        else:
            errors.append(f"unexpected Anthropic SSE event type: {etype!r}")

    if not started:
        errors.append("missing message_start event")
    if open_blocks:
        errors.append(f"unclosed content block(s) at EOF: {sorted(open_blocks)}")
    if not saw_message_delta:
        errors.append("missing message_delta event")
    if not stopped:
        errors.append("missing message_stop event")

    assistant_blocks: list[dict[str, Any]] = []
    tool_uses: list[dict[str, Any]] = []
    for rec in ordered_blocks:
        btype = rec["type"]
        if btype == "text":
            assistant_blocks.append({"type": "text", "text": rec["text"]})
        elif btype == "thinking":
            blk_out: dict[str, Any] = {"type": "thinking", "thinking": rec["thinking"]}
            if rec.get("signature"):
                blk_out["signature"] = rec["signature"]
            assistant_blocks.append(blk_out)
        elif btype == "tool_use":
            parsed_input: Any = rec.get("initial_input") if isinstance(rec.get("initial_input"), dict) else {}
            if rec["partial_json"].strip():
                try:
                    parsed_input = json.loads(rec["partial_json"])
                except json.JSONDecodeError:
                    errors.append(f"invalid partial_json in tool_use block index {rec['index']}")
            if not isinstance(parsed_input, dict):
                parsed_input = {}
            tu = {
                "type": "tool_use",
                "id": str(rec.get("id") or f"toolu_{rec['index']}"),
                "name": str(rec.get("name") or ""),
                "input": parsed_input,
            }
            assistant_blocks.append(tu)
            tool_uses.append(tu)

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "event_types": event_types,
        "stop_reason": stop_reason,
        "cache_read_input_tokens": cache_read_input_tokens,
        "output_tokens": output_tokens,
        "assistant_blocks": assistant_blocks,
        "tool_uses": tool_uses,
    }


def stream_anthropic_messages(
    base_url: str,
    body: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/messages"
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers=_build_anthropic_headers(api_key), method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status_code = int(getattr(resp, "status", 200))
            events = _iter_sse_events(resp)
    except urllib.error.HTTPError as exc:
        raise HttpFailure(exc.code, _read_http_error_body(exc)) from exc
    wall_s = round(time.monotonic() - t0, 3)
    parsed = validate_anthropic_sse(events)
    parsed["status_code"] = status_code
    parsed["wall_s"] = wall_s
    return parsed


def validate_responses_sse(
    events: list[tuple[str | None, str, bool]],
    *,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    """Strictly validate OpenAI Responses /v1/responses SSE framing and extract output/usage."""
    errors: list[str] = []
    event_types: list[str] = []
    prev_seq: int | None = None
    terminal = False
    terminal_type: str | None = None
    terminal_payload: dict[str, Any] | None = None
    done_items: list[dict[str, Any]] = []
    allowed_terminal = ("response.completed", "response.incomplete") if allow_incomplete else ("response.completed",)

    if not events:
        return {
            "valid": False,
            "errors": ["empty SSE stream"],
            "event_types": [],
            "cached_tokens": None,
            "output_items": [],
        }

    for event_name, data_str, _is_hb in events:
        if terminal:
            errors.append(f"trailing event after {terminal_type}: {event_name or 'unnamed'}")
            break
        if not event_name:
            errors.append("missing SSE event: field")
            continue
        try:
            obj = json.loads(data_str)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON in event {event_name!r}: {exc}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"SSE payload for {event_name!r} is not a JSON object")
            continue
        etype = obj.get("type")
        if etype != event_name:
            errors.append(f"SSE event {event_name!r} != payload type {etype!r}")
        if etype in ("response.failed", "error"):
            errors.append(f"received failure event {etype!r}: {str(obj)[:180]}")
            break
        if not isinstance(etype, str) or (etype not in _VALID_RESPONSES_EVENTS and not etype.startswith("response.")):
            errors.append(f"unexpected Responses SSE event type: {etype!r}")
        if "sequence_number" in obj:
            seq = obj["sequence_number"]
            if not _is_real_int(seq):
                errors.append(f"non-integer sequence_number: {seq!r}")
            else:
                if prev_seq is not None and seq <= prev_seq:
                    errors.append(f"non-monotonic sequence_number: {seq} <= {prev_seq}")
                prev_seq = seq
        event_types.append(str(etype))

        if etype == "response.output_item.done" and isinstance(obj.get("item"), dict):
            done_items.append(obj["item"])
        if etype in allowed_terminal:
            terminal = True
            terminal_type = str(etype)
            if isinstance(obj.get("response"), dict):
                terminal_payload = obj["response"]

    if not event_types or event_types[0] != "response.created":
        first = event_types[0] if event_types else None
        errors.append(f"expected first event response.created, got {first!r}")
    if not terminal:
        errors.append("missing response.completed event")
    elif event_types[-1] not in allowed_terminal:
        errors.append(f"expected final event response.completed, got {event_types[-1]!r}")

    cached_tokens: int | None = None
    output_items: list[dict[str, Any]] = []
    if isinstance(terminal_payload, dict):
        usage = terminal_payload.get("usage")
        if isinstance(usage, dict):
            details = usage.get("input_tokens_details")
            if isinstance(details, dict) and _is_real_int(details.get("cached_tokens")):
                cached_tokens = int(details["cached_tokens"])
        raw_out = terminal_payload.get("output")
        if isinstance(raw_out, list) and raw_out:
            output_items = [item for item in raw_out if isinstance(item, dict)]
    if not output_items and done_items:
        output_items = done_items

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "event_types": event_types,
        "cached_tokens": cached_tokens,
        "output_items": output_items,
    }


def stream_responses(
    base_url: str,
    body: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/responses"
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers=build_headers(api_key), method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status_code = int(getattr(resp, "status", 200))
            events = _iter_sse_events(resp)
    except urllib.error.HTTPError as exc:
        raise HttpFailure(exc.code, _read_http_error_body(exc)) from exc
    wall_s = round(time.monotonic() - t0, 3)
    parsed = validate_responses_sse(events)
    parsed["status_code"] = status_code
    parsed["wall_s"] = wall_s
    return parsed


def fetch_vision_status(
    base_url: str,
    *,
    api_key: str | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any] | None:
    """Best-effort GET /v1/status vision capability query; returns None if unknown."""
    url = base_url.rstrip("/") + "/v1/status"
    req = urllib.request.Request(url, headers=build_headers(api_key), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        obj = json.loads(raw)
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    vis = obj.get("vision")
    return vis if isinstance(vis, dict) else None


# ---------------------------------------------------------------------------
# Strict JSON tool-call validation
# ---------------------------------------------------------------------------


INSPECT_METRICS_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "inspect_service_metrics",
            "description": "Inspect latency and error metrics for a named service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Non-empty service name"},
                    "window_minutes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 1440,
                        "description": "Lookback window in minutes (1..1440)",
                    },
                    "include_latency_hist": {
                        "type": "boolean",
                        "description": "Whether to return latency histogram buckets",
                    },
                },
                "required": ["service", "window_minutes", "include_latency_hist"],
                "additionalProperties": False,
            },
        },
    }
]


def validate_inspect_service_metrics_call(tool_calls: list[dict[str, Any]]) -> tuple[bool, str]:
    """Validate strict JSON schema for inspect_service_metrics tool call."""
    if not isinstance(tool_calls, list) or not tool_calls:
        return False, "tool_calls is empty"
    if len(tool_calls) != 1:
        return False, f"expected 1 tool call, got {len(tool_calls)}"
    tc = tool_calls[0]
    fn = tc.get("function") if isinstance(tc, dict) else None
    if not isinstance(fn, dict) or fn.get("name") != "inspect_service_metrics":
        got_name = fn.get("name") if isinstance(fn, dict) else None
        return False, f"unexpected tool name: {got_name!r}"
    raw_args = fn.get("arguments")
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return False, f"invalid JSON arguments: {exc}"
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        return False, f"arguments must be JSON string or object, got {type(raw_args).__name__}"
    if not isinstance(args, dict):
        return False, "decoded arguments must be a JSON object"

    required = {"service", "window_minutes", "include_latency_hist"}
    keys = set(args.keys())
    missing = sorted(required - keys)
    extra = sorted(keys - required)
    if missing:
        return False, f"missing required key(s): {missing}"
    if extra:
        return False, f"unexpected extra key(s) (additionalProperties=false): {extra}"

    svc = args["service"]
    if not isinstance(svc, str) or not svc.strip():
        return False, f"service must be a non-empty string, got {svc!r}"
    wm = args["window_minutes"]
    if not _is_real_int(wm) or not (1 <= wm <= 1440):
        return False, f"window_minutes must be an integer in [1, 1440], got {wm!r}"
    hist = args["include_latency_hist"]
    if not isinstance(hist, bool):
        return False, f"include_latency_hist must be a boolean, got {hist!r}"
    return True, "valid"


# ---------------------------------------------------------------------------
# Suite trace helper
# ---------------------------------------------------------------------------


def _fetch_new_trace_events(
    base_url: str,
    *,
    api_key: str | None,
    since_ms: int,
    until_ms: int,
    prior_counts: dict[tuple[Any, ...], int],
    trace_enabled: bool,
) -> tuple[bool, list[dict[str, Any]]]:
    if not trace_enabled:
        return False, []
    payload = fetch_trace_window(
        base_url,
        api_key=api_key,
        since_ms=since_ms,
        until_ms=until_ms,
    )
    if payload is None:
        return False, []
    skip = dict(prior_counts)
    out: list[dict[str, Any]] = []
    for ev in payload.get("events") or []:
        if not isinstance(ev, dict):
            continue
        ts = ev.get("ts_ms")
        if _is_real_num(ts) and (float(ts) < float(since_ms) or float(ts) > float(until_ms)):
            continue
        key = _trace_event_key(ev)
        if skip.get(key, 0) > 0:
            skip[key] -= 1
            continue
        out.append(ev)
    for ev in out:
        key = _trace_event_key(ev)
        prior_counts[key] = prior_counts.get(key, 0) + 1
    return True, out


def _sum_trace_vision_fields(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    found = False
    v_ms = 0.0
    v_hit = 0
    v_miss = 0
    v_skip = 0
    for ev in events:
        if any(k in ev for k in ("vision_ms", "vision_hit", "vision_miss", "vision_kv_skip")):
            found = True
            if _is_real_num(ev.get("vision_ms")):
                v_ms += float(ev["vision_ms"])
            if _is_real_int(ev.get("vision_hit")):
                v_hit += int(ev["vision_hit"])
            if _is_real_int(ev.get("vision_miss")):
                v_miss += int(ev["vision_miss"])
            if _is_real_int(ev.get("vision_kv_skip")):
                v_skip += int(ev["vision_kv_skip"])
    if not found:
        return None
    return {
        "vision_ms": round(v_ms, 2),
        "vision_hit": v_hit,
        "vision_miss": v_miss,
        "vision_kv_skip": v_skip,
    }


def _extract_slo_vision_fields(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    found = False
    v_ms = 0.0
    v_hit = 0
    v_miss = 0
    v_skip = 0
    for rec in records:
        if any(k in rec for k in ("vision_ms", "vision_hit", "vision_miss", "vision_kv_skip")):
            found = True
            if _is_real_num(rec.get("vision_ms")):
                v_ms += float(rec["vision_ms"])
            if _is_real_int(rec.get("vision_hit")):
                v_hit += int(rec["vision_hit"])
            if _is_real_int(rec.get("vision_miss")):
                v_miss += int(rec["vision_miss"])
            if _is_real_int(rec.get("vision_kv_skip")):
                v_skip += int(rec["vision_kv_skip"])
    if not found:
        return None
    return {
        "vision_ms": round(v_ms, 2),
        "vision_hit": v_hit,
        "vision_miss": v_miss,
        "vision_kv_skip": v_skip,
    }


# ---------------------------------------------------------------------------
# Suite 1: realistic_sampling
# ---------------------------------------------------------------------------

_SAMPLING_PROMPTS = (
    "Design a lock-free ring buffer for telemetry events and explain memory ordering choices concisely.",
    "Compare paged KV caches against contiguous buffers for multi-turn agent workloads.",
    "Analyze why speculative draft acceptance changes between short replies and long reasoning traces.",
    "Outline a minimal retry strategy for transient HTTP errors in a streaming inference client.",
)


def _compact_timing_stats(ttft_samples: list[float], itl_samples: list[float]) -> dict[str, Any]:
    return {
        "ttft_ms_p50": _round_opt(_pct(ttft_samples, 50.0), 2),
        "ttft_ms_p90": _round_opt(_pct(ttft_samples, 90.0), 2),
        "itl_max_ms": _round_opt(max(itl_samples) if itl_samples else None, 2),
        "itl_p90_ms": _round_opt(_pct(itl_samples, 90.0), 2),
        "itl_sample_count": len(itl_samples),
    }


def run_suite_realistic_sampling(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    engine_cursor: LogTailCursor | None,
    timeout_s: float,
    sampling_turns: int = 3,
    sampling_max_tokens: int = 1024,
    cancel_after_chunks: int = 3,
    cancel_after_s: float = 15.0,
    cancel_settle_s: float = 0.2,
    min_thinking_p10_tps: float | None = None,
    min_draft_acc_pct: float | None = None,
) -> dict[str, Any]:
    eng_mark = engine_cursor.mark() if engine_cursor else None
    failures: list[str] = []
    warnings: list[str] = []
    turns_out: list[dict[str, Any]] = []
    ttft_samples: list[float] = []
    itl_samples: list[float] = []
    think_tps_vals: list[float] = []
    ans_tps_vals: list[float] = []

    for i in range(sampling_turns):
        prompt = _SAMPLING_PROMPTS[i % len(_SAMPLING_PROMPTS)]
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a concise, careful systems engineering assistant. "
                    "Keep reasoning brief, then give a clear concise final answer."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        try:
            res = stream_chat_completion_ux(
                base_url,
                model,
                msgs,
                max_tokens=sampling_max_tokens,
                temperature=0.6,
                top_p=0.95,
                presence_penalty=0.2,
                chat_template_kwargs={"enable_thinking": True},
                api_key=api_key,
                timeout_s=timeout_s,
            )
            warnings.extend(res["warnings"])
            ttft_samples.append(res["ttft_ms"])
            itl_samples.extend(res["itl_ms_list"])
            if res["thinking_tps"] is not None:
                think_tps_vals.append(res["thinking_tps"])
            if res["answer_tps"] is not None:
                ans_tps_vals.append(res["answer_tps"])
            turns_out.append({
                "turn": i + 1,
                "status_code": res["status_code"],
                "wall_s": res["wall_s"],
                "ttft_ms": res["ttft_ms"],
                "itl_max_ms": res["itl_max_ms"],
                "itl_p90_ms": res["itl_p90_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "cached_tokens": res["cached_tokens"],
                "completion_tokens": res["completion_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "thinking_tps": res["thinking_tps"],
                "thinking_tps_source": res["thinking_tps_source"],
                "answer_tps": res["answer_tps"],
                "finish_reason": res["finish_reason"],
            })
        except Exception as exc:
            failures.append(f"sampling turn {i + 1} failed: {exc}")
            turns_out.append({
                "turn": i + 1,
                "status_code": getattr(exc, "status_code", None),
                "error": str(exc)[:200],
            })

    # Strict JSON tool-call validation.
    tool_result: dict[str, Any]
    try:
        tc_res = stream_chat_completion_ux(
            base_url,
            model,
            [
                {"role": "system", "content": "Call the provided tool to inspect service metrics."},
                {
                    "role": "user",
                    "content": (
                        "Inspect service 'gateway' over window_minutes=15 "
                        "with include_latency_hist=true."
                    ),
                },
            ],
            max_tokens=max(256, sampling_max_tokens),
            temperature=0.6,
            top_p=0.95,
            presence_penalty=0.2,
            chat_template_kwargs={"enable_thinking": True},
            tools=INSPECT_METRICS_TOOL,
            tool_choice="auto",
            api_key=api_key,
            timeout_s=timeout_s,
        )
        warnings.extend(tc_res["warnings"])
        ttft_samples.append(tc_res["ttft_ms"])
        itl_samples.extend(tc_res["itl_ms_list"])
        tc_ok, tc_reason = validate_inspect_service_metrics_call(tc_res["tool_calls"])
        tool_result = {
            "passed": tc_ok,
            "reason": tc_reason,
            "status_code": tc_res["status_code"],
            "ttft_ms": tc_res["ttft_ms"],
            "tool_calls": tc_res["tool_calls"],
        }
        if not tc_ok:
            failures.append(f"tool-call invalid: {tc_reason}")
    except Exception as exc:
        tool_result = {"passed": False, "reason": str(exc)[:200], "status_code": getattr(exc, "status_code", None)}
        failures.append(f"tool-call request failed: {exc}")

    # Intentional abrupt mid-stream cancel + recovery probe.
    cancel_result = run_mid_stream_cancel(
        base_url,
        model,
        api_key=api_key,
        cancel_after_chunks=cancel_after_chunks,
        cancel_after_s=cancel_after_s,
        cancel_settle_s=cancel_settle_s,
        timeout_s=timeout_s,
    )
    warnings.extend(cancel_result.get("warnings") or [])
    if not cancel_result["passed"]:
        failures.append(cancel_result.get("error") or "mid-stream cancel check failed")

    eng_slice = engine_cursor.read_engine_since(eng_mark) if engine_cursor else None
    draft_acc_pct = eng_slice.get("draft_accept_pct") if isinstance(eng_slice, dict) else None
    thinking_tps_p10 = _round_opt(_pct(think_tps_vals, 10.0), 2)
    thinking_tps_p50 = _round_opt(_pct(think_tps_vals, 50.0), 2)
    answer_tps_p50 = _round_opt(_pct(ans_tps_vals, 50.0), 2)

    if min_thinking_p10_tps is not None:
        if thinking_tps_p10 is None or thinking_tps_p10 < min_thinking_p10_tps:
            failures.append(
                f"thinking_tps_p10={thinking_tps_p10} below threshold {min_thinking_p10_tps}"
            )
    if min_draft_acc_pct is not None:
        if draft_acc_pct is None or draft_acc_pct < min_draft_acc_pct:
            failures.append(
                f"draft_acc_pct={draft_acc_pct} below threshold {min_draft_acc_pct}"
            )

    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "warnings": warnings,
        "turns": turns_out,
        "tool_call": tool_result,
        "mid_stream_cancel": cancel_result,
        "thinking_tps_p10": thinking_tps_p10,
        "thinking_tps_p50": thinking_tps_p50,
        "answer_tps_p50": answer_tps_p50,
        "draft_acc_pct": draft_acc_pct,
        **_compact_timing_stats(ttft_samples, itl_samples),
        "_ttft_ms_samples": ttft_samples,
        "_itl_ms_samples": itl_samples,
        "engine": eng_slice,
    }


# ---------------------------------------------------------------------------
# Suite 2: multiroom_soak
# ---------------------------------------------------------------------------

_ROOM_SPECS = (
    ("A", "ROOM_ALPHA_MARKER_101", "Alpha room: monitor queue latency and admission control."),
    ("B", "ROOM_BETA_MARKER_202", "Beta room: inspect KV block reuse and prefix parking behavior."),
    ("C", "ROOM_GAMMA_MARKER_303", "Gamma room: audit memory pressure, RSS stability, and tail ITL."),
)


def _build_delta_text(room_id: str, visit_idx: int, target_tokens: int) -> str:
    target_chars = max(120, int(target_tokens * CHARS_PER_TOKEN))
    lines = [f"=== ROOM {room_id} VISIT {visit_idx} DELTA ===\n"]
    idx = 0
    while sum(len(x) for x in lines) < target_chars:
        lines.append(
            f"[R={room_id}|V={visit_idx}|#{idx:04d}] "
            f"latency_ms={1.5 + (idx * 13) % 70 * 0.1:.1f} "
            f"cache_ok={(idx % 5) != 0} queue={(idx * 3) % 9} "
            f"checksum=C{((idx + visit_idx * 97) * 2654435761) & 0xFFFFFF:06X}\n"
        )
        idx += 1
    return "".join(lines)


def _build_room_histories(prefix_tokens: int) -> dict[str, list[dict[str, Any]]]:
    histories: dict[str, list[dict[str, Any]]] = {}
    for room_id, marker, role_desc in _ROOM_SPECS:
        corpus = build_deterministic_corpus(
            prefix_tokens,
            [(0.5, f"ROOM_ANCHOR_{room_id}: {marker} (room_only=true).")],
            header=f"ISOLATED ROOM {room_id} ARCHIVE ({marker})\n",
        )
        histories[room_id] = [
            {
                "role": "system",
                "content": f"{role_desc} Marker={marker}. Never leak markers across rooms.\n\n{corpus}",
            }
        ]
    return histories


def run_suite_multiroom_soak(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    engine_cursor: LogTailCursor | None,
    server_cursor: LogTailCursor | None,
    server_pid: int | None,
    gpu_index: int | None,
    timeout_s: float,
    prefix_tokens: int = 4096,
    soak_turns: int = 30,
    max_tokens: int = 96,
    delta_tokens: int = 128,
    soak_thinking: bool = False,
    max_itl_ms: float = 10000.0,
    max_fd_delta: int = 8,
    max_rss_delta_mib: float | None = None,
    max_swap_delta_mib: float | None = None,
    max_vram_delta_mib: float | None = None,
) -> dict[str, Any]:
    log_cursors = _collect_distinct_log_cursors(engine_cursor, server_cursor)
    log_marks = [(label, cur, cur.mark()) for label, cur in log_cursors]
    eng_mark = engine_cursor.mark() if engine_cursor else None

    histories = _build_room_histories(prefix_tokens)
    visit_counts = {room_id: 0 for room_id, _, _ in _ROOM_SPECS}
    room_order = [room_id for room_id, _, _ in _ROOM_SPECS]
    mid_turn = max(1, soak_turns // 2)

    samples: list[dict[str, Any]] = [sample_resources(server_pid, gpu_index, "before")]
    sampled_labels: set[str] = {"before"}
    failures: list[str] = []
    warnings: list[str] = []
    turns_out: list[dict[str, Any]] = []
    side_turns_out: list[dict[str, Any]] = []
    ttft_samples: list[float] = []
    itl_samples: list[float] = []
    returning_total = 0
    returning_hits = 0
    cold_recompute_turns = 0

    for turn_idx in range(1, soak_turns + 1):
        room_id = room_order[(turn_idx - 1) % len(room_order)]
        visit_counts[room_id] += 1
        visit_idx = visit_counts[room_id]
        if visit_idx == 1:
            user_prompt = f"Acknowledge room {room_id} visit 1 concisely."
        elif visit_idx % 2 == 0:
            user_prompt = _build_delta_text(room_id, visit_idx, delta_tokens) + (
                f"\nSummarize room {room_id} visit {visit_idx} delta in two short lines."
            )
        else:
            user_prompt = f"Follow-up for room {room_id} visit {visit_idx}: confirm continuity briefly."

        req_msgs = list(histories[room_id]) + [{"role": "user", "content": user_prompt}]
        is_returning = visit_idx >= 2
        try:
            res = stream_chat_completion_ux(
                base_url,
                model,
                req_msgs,
                max_tokens=max_tokens,
                chat_template_kwargs={"enable_thinking": bool(soak_thinking)},
                api_key=api_key,
                timeout_s=timeout_s,
            )
            warnings.extend(res["warnings"])
            ttft_samples.append(res["ttft_ms"])
            itl_samples.extend(res["itl_ms_list"])

            histories[room_id].append({"role": "user", "content": user_prompt})
            asst_msg: dict[str, Any] = {"role": "assistant", "content": res["content"] or ("OK" if not res["reasoning"] else "")}
            if res["reasoning"]:
                asst_msg["reasoning_content"] = res["reasoning"]
            histories[room_id].append(asst_msg)

            cached = res["cached_tokens"]
            cache_hit: bool | None = None
            if is_returning:
                returning_total += 1
                if cached is not None and cached > 0:
                    returning_hits += 1
                    cache_hit = True
                else:
                    cold_recompute_turns += 1
                    cache_hit = False
                    failures.append(
                        f"room {room_id} visit {visit_idx} (turn {turn_idx}) cold recompute: cached_tokens={cached!r}"
                    )
            turns_out.append({
                "turn": turn_idx,
                "room": room_id,
                "visit": visit_idx,
                "is_returning": is_returning,
                "status_code": res["status_code"],
                "ttft_ms": res["ttft_ms"],
                "itl_max_ms": res["itl_max_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "cached_tokens": cached,
                "cache_hit": cache_hit,
                "completion_tokens": res["completion_tokens"],
            })
        except Exception as exc:
            failures.append(f"room {room_id} turn {turn_idx} failed: {exc}")
            turns_out.append({
                "turn": turn_idx,
                "room": room_id,
                "visit": visit_idx,
                "is_returning": is_returning,
                "status_code": getattr(exc, "status_code", None),
                "error": str(exc)[:200],
            })
            if is_returning:
                returning_total += 1
                cold_recompute_turns += 1

        # Interleave a tiny unrelated ~80-token side turn every 6th turn.
        if turn_idx % 6 == 0:
            side_prompt = (
                f"Side check #{turn_idx}: confirm the system responds cleanly to a brief "
                "unrelated prompt without disturbing cached multi-turn rooms. "
                "Reply with a single short sentence summarizing readiness."
            )
            try:
                sres = stream_chat_completion_ux(
                    base_url,
                    model,
                    [
                        {"role": "system", "content": f"Tiny side call #{turn_idx}."},
                        {"role": "user", "content": side_prompt},
                    ],
                    max_tokens=48,
                    api_key=api_key,
                    timeout_s=timeout_s,
                )
                warnings.extend(sres["warnings"])
                ttft_samples.append(sres["ttft_ms"])
                itl_samples.extend(sres["itl_ms_list"])
                side_turns_out.append({
                    "after_turn": turn_idx,
                    "status_code": sres["status_code"],
                    "ttft_ms": sres["ttft_ms"],
                    "itl_max_ms": sres["itl_max_ms"],
                    "prompt_tokens": sres["prompt_tokens"],
                })
            except Exception as exc:
                failures.append(f"side turn after turn {turn_idx} failed: {exc}")
                side_turns_out.append({
                    "after_turn": turn_idx,
                    "status_code": getattr(exc, "status_code", None),
                    "error": str(exc)[:200],
                })

        if turn_idx == mid_turn and "mid" not in sampled_labels and turn_idx < soak_turns:
            samples.append(sample_resources(server_pid, gpu_index, "mid"))
            sampled_labels.add("mid")
        elif turn_idx % 5 == 0 and turn_idx < soak_turns:
            lbl = f"turn_{turn_idx}"
            samples.append(sample_resources(server_pid, gpu_index, lbl))
            sampled_labels.add(lbl)

    if "mid" not in sampled_labels and soak_turns == 1:
        samples.append(sample_resources(server_pid, gpu_index, "mid"))
    samples.append(sample_resources(server_pid, gpu_index, "after"))
    resources = summarize_resource_samples(samples)

    itl_max_ms = _round_opt(max(itl_samples) if itl_samples else None, 2)
    itl_p90_ms = _round_opt(_pct(itl_samples, 90.0), 2)
    if itl_max_ms is not None and itl_max_ms > max_itl_ms:
        failures.append(f"itl_max_ms={itl_max_ms} exceeded --max-itl-ms={max_itl_ms}")
    if resources["fd_delta"] is not None and resources["fd_delta"] > max_fd_delta:
        failures.append(f"fd_delta={resources['fd_delta']} exceeded --max-fd-delta={max_fd_delta}")
    if max_rss_delta_mib is not None and resources["rss_delta_mib"] is not None:
        if resources["rss_delta_mib"] > max_rss_delta_mib:
            failures.append(
                f"rss_delta_mib={resources['rss_delta_mib']} exceeded --max-rss-delta-mib={max_rss_delta_mib}"
            )
    if max_swap_delta_mib is not None and resources["swap_delta_mib"] is not None:
        if resources["swap_delta_mib"] > max_swap_delta_mib:
            failures.append(
                f"swap_delta_mib={resources['swap_delta_mib']} exceeded --max-swap-delta-mib={max_swap_delta_mib}"
            )
    if max_vram_delta_mib is not None and resources["vram_delta_mib"] is not None:
        if resources["vram_delta_mib"] > max_vram_delta_mib:
            failures.append(
                f"vram_delta_mib={resources['vram_delta_mib']} exceeded --max-vram-delta-mib={max_vram_delta_mib}"
            )

    restore_ms: list[float] = []
    for label, cur, mark in log_marks:
        parsed = parse_structured_logs(cur.read_text_since(mark), source=label)
        restore_ms.extend(parsed["restore_ms"])

    cached_hit_rate = round(returning_hits / returning_total, 4) if returning_total > 0 else None
    eng_slice = engine_cursor.read_engine_since(eng_mark) if engine_cursor else None

    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "warnings": warnings,
        "prefix_tokens": prefix_tokens,
        "soak_turns": soak_turns,
        "returning_visits": returning_total,
        "returning_cache_hits": returning_hits,
        "cold_recompute_turns": cold_recompute_turns,
        "cached_hit_rate": cached_hit_rate,
        "restore_ms": restore_ms,
        **_compact_timing_stats(ttft_samples, itl_samples),
        "resources": resources,
        "turns": turns_out,
        "side_turns": side_turns_out,
        "_ttft_ms_samples": ttft_samples,
        "_itl_ms_samples": itl_samples,
        "engine": eng_slice,
    }


# ---------------------------------------------------------------------------
# Suite 3: cua_multiturn_vision
# ---------------------------------------------------------------------------


def build_cua_image_schedule(turns: int, min_images: int, max_images: int) -> list[int]:
    """Return cumulative image count per turn, reserving the final turn for 0-new-image replay when turns >= 3."""
    eff_min = max(1, min(min_images, max_images))
    eff_max = max(eff_min, max(min_images, max_images))
    if turns <= 1:
        return [eff_min]
    if turns == 2:
        return [eff_min, eff_max]
    span = turns - 2
    schedule: list[int] = []
    for i in range(turns - 1):
        val = eff_min + int(round((eff_max - eff_min) * (i / float(span))))
        if schedule:
            val = max(schedule[-1], val)
        schedule.append(min(eff_max, val))
    schedule[-1] = eff_max
    schedule.append(eff_max)  # Final turn adds 0 new images -> pure cache-hit replay
    return schedule


def _is_text_only_vision_error(exc: HttpFailure) -> bool:
    if exc.status_code != 400:
        return False
    low = (exc.body or "").lower()
    return any(phrase in low for phrase in TEXT_ONLY_VISION_PHRASES)


def run_suite_cua_multiturn_vision(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    engine_cursor: LogTailCursor | None,
    server_cursor: LogTailCursor | None,
    timeout_s: float,
    cua_turns: int = 10,
    cua_min_images: int = 4,
    cua_max_images: int = 16,
    cua_image_size: int = 128,
    cua_max_tokens: int = 96,
    cua_concurrent_bg: bool = False,
    cua_bg_workers: int = 1,
    max_vision_recompute: int = 0,
    trace_enabled: bool = True,
) -> dict[str, Any]:
    vis_status = fetch_vision_status(base_url, api_key=api_key, timeout_s=min(10.0, timeout_s))
    if isinstance(vis_status, dict) and (
        vis_status.get("enabled") is False or vis_status.get("available") is False
    ):
        return {
            "status": "SKIPPED",
            "skip_reason": f"vision disabled/unavailable in /v1/status: {vis_status}",
            "failures": [],
            "warnings": [],
            "vision_status": vis_status,
            "turns": [],
            "bg_requests": [],
            "vision_recompute_total": 0,
            **_compact_timing_stats([], []),
            "_ttft_ms_samples": [],
            "_itl_ms_samples": [],
        }

    png_cache = PngCache(size=cua_image_size)
    schedule = build_cua_image_schedule(cua_turns, cua_min_images, cua_max_images)
    log_cursors = _collect_distinct_log_cursors(engine_cursor, server_cursor)
    eng_mark = engine_cursor.mark() if engine_cursor else None

    stop_event = threading.Event()
    bg_lock = threading.Lock()
    bg_results: list[dict[str, Any]] = []
    bg_threads: list[threading.Thread] = []

    def _bg_worker(worker_id: int) -> None:
        seq = 0
        while True:
            seq += 1
            try:
                bres = stream_chat_completion_ux(
                    base_url,
                    model,
                    [{"role": "user", "content": f"Background ping {worker_id}-{seq}. Reply with OK."}],
                    max_tokens=32,
                    api_key=api_key,
                    timeout_s=timeout_s,
                )
                with bg_lock:
                    bg_results.append({
                        "worker": worker_id,
                        "seq": seq,
                        "status_code": bres["status_code"],
                        "ok": bres["status_code"] == 200,
                        "ttft_ms": bres["ttft_ms"],
                    })
            except Exception as exc:
                with bg_lock:
                    bg_results.append({
                        "worker": worker_id,
                        "seq": seq,
                        "status_code": getattr(exc, "status_code", None),
                        "ok": False,
                        "error": str(exc)[:200],
                    })
            if stop_event.is_set():
                break

    failures: list[str] = []
    warnings: list[str] = []
    turns_out: list[dict[str, Any]] = []
    ttft_samples: list[float] = []
    itl_samples: list[float] = []
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You inspect desktop screenshots across a multi-turn task."}
    ]
    prev_img_count = 0
    vision_recompute_total = 0
    vision_miss_total = 0
    vision_hit_total = 0
    saw_vision_telemetry = False
    trace_prior: dict[tuple[Any, ...], int] = {}
    skipped_turn1 = False
    skip_reason: str | None = None

    try:
        if cua_concurrent_bg:
            for wid in range(1, max(1, cua_bg_workers) + 1):
                t = threading.Thread(target=_bg_worker, args=(wid,), daemon=True)
                t.start()
                bg_threads.append(t)

        for turn_idx, target_count in enumerate(schedule, start=1):
            new_ids = list(range(prev_img_count, target_count))
            content_parts: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        f"Turn {turn_idx}/{len(schedule)}: review screenshots "
                        f"(new={len(new_ids)}, total={target_count}) and state the next UI step briefly."
                    ),
                }
            ]
            for img_id in new_ids:
                content_parts.append({
                    "type": "image_url",
                    "image_url": {"url": png_cache.get_data_uri(img_id)},
                })
            req_msgs = list(messages) + [{"role": "user", "content": content_parts}]

            turn_marks = [(label, cur, cur.mark()) for label, cur in log_cursors]
            t0_ms = int(time.time() * 1000)
            try:
                res = stream_chat_completion_ux(
                    base_url,
                    model,
                    req_msgs,
                    max_tokens=cua_max_tokens,
                    api_key=api_key,
                    timeout_s=timeout_s,
                )
            except HttpFailure as exc:
                if turn_idx == 1 and _is_text_only_vision_error(exc):
                    skipped_turn1 = True
                    skip_reason = f"text-only server (turn 1 HTTP 400): {exc.body[:160]}"
                    break
                failures.append(f"cua turn {turn_idx} HTTP {exc.status_code}: {exc.body[:200]}")
                turns_out.append({
                    "turn": turn_idx,
                    "new_images_this_turn": len(new_ids),
                    "total_images_in_request": target_count,
                    "status_code": exc.status_code,
                    "error": exc.body[:200],
                })
                continue
            except Exception as exc:
                failures.append(f"cua turn {turn_idx} failed: {exc}")
                turns_out.append({
                    "turn": turn_idx,
                    "new_images_this_turn": len(new_ids),
                    "total_images_in_request": target_count,
                    "status_code": None,
                    "error": str(exc)[:200],
                })
                continue

            t1_ms = int(time.time() * 1000)
            warnings.extend(res["warnings"])
            ttft_samples.append(res["ttft_ms"])
            itl_samples.extend(res["itl_ms_list"])

            messages.append({"role": "user", "content": content_parts})
            messages.append({"role": "assistant", "content": res["content"] or "Observed screenshot state."})
            prev_img_count = target_count

            # Gather vision telemetry for this turn from [strata] slo: lines first, else trace events.
            turn_slo_records: list[dict[str, Any]] = []
            for label, cur, mark in turn_marks:
                parsed = parse_structured_logs(cur.read_text_since(mark), source=label)
                turn_slo_records.extend(parsed["slo_records"])
            vis_info = _extract_slo_vision_fields(turn_slo_records)
            if vis_info is None and trace_enabled:
                _ok, tevs = _fetch_new_trace_events(
                    base_url,
                    api_key=api_key,
                    since_ms=t0_ms,
                    until_ms=t1_ms + 250,
                    prior_counts=trace_prior,
                    trace_enabled=True,
                )
                vis_info = _sum_trace_vision_fields(tevs)

            turn_recompute: int | None = None
            v_hit: int | None = None
            v_miss: int | None = None
            v_ms: float | None = None
            if vis_info is not None:
                saw_vision_telemetry = True
                v_hit = vis_info["vision_hit"]
                v_miss = vis_info["vision_miss"]
                v_ms = vis_info["vision_ms"]
                vision_hit_total += v_hit
                vision_miss_total += v_miss
                turn_recompute = max(0, v_miss - len(new_ids))
                vision_recompute_total += turn_recompute

            turns_out.append({
                "turn": turn_idx,
                "new_images_this_turn": len(new_ids),
                "total_images_in_request": target_count,
                "status_code": res["status_code"],
                "ttft_ms": res["ttft_ms"],
                "cached_tokens": res["cached_tokens"],
                "vision_hit": v_hit,
                "vision_miss": v_miss,
                "vision_ms": v_ms,
                "vision_recompute": turn_recompute,
            })
    finally:
        stop_event.set()
        for t in bg_threads:
            t.join(timeout=min(30.0, timeout_s))

    if skipped_turn1:
        return {
            "status": "SKIPPED",
            "skip_reason": skip_reason,
            "failures": [],
            "warnings": warnings,
            "vision_status": vis_status,
            "turns": turns_out,
            "bg_requests": bg_results,
            "vision_recompute_total": 0,
            **_compact_timing_stats(ttft_samples, itl_samples),
            "_ttft_ms_samples": ttft_samples,
            "_itl_ms_samples": itl_samples,
        }

    for t in bg_threads:
        if t.is_alive():
            failures.append("background text worker did not exit cleanly before join timeout")
    if bg_results:
        bad_bg = [r for r in bg_results if not r.get("ok")]
        if bad_bg:
            failures.append(f"{len(bad_bg)}/{len(bg_results)} concurrent background requests failed")

    if saw_vision_telemetry and vision_recompute_total > max_vision_recompute:
        failures.append(
            f"vision_recompute_total={vision_recompute_total} exceeded --max-vision-recompute={max_vision_recompute}"
        )

    eng_slice = engine_cursor.read_engine_since(eng_mark) if engine_cursor else None
    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "warnings": warnings,
        "vision_status": vis_status,
        "image_schedule": schedule,
        "image_size": cua_image_size,
        "saw_vision_telemetry": saw_vision_telemetry,
        "vision_hit_total": vision_hit_total if saw_vision_telemetry else None,
        "vision_miss_total": vision_miss_total if saw_vision_telemetry else None,
        "vision_recompute_total": vision_recompute_total if saw_vision_telemetry else None,
        "turns": turns_out,
        "bg_requests": bg_results,
        **_compact_timing_stats(ttft_samples, itl_samples),
        "_ttft_ms_samples": ttft_samples,
        "_itl_ms_samples": itl_samples,
        "engine": eng_slice,
    }


# ---------------------------------------------------------------------------
# Suite 4: protocol_anthropic
# ---------------------------------------------------------------------------

_ANTHROPIC_TOOL = [
    {
        "name": "read_config_key",
        "description": "Read a single runtime configuration key.",
        "input_schema": {
            "type": "object",
            "properties": {"key": {"type": "string", "description": "Configuration key name"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    }
]


def run_suite_protocol_anthropic(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    timeout_s: float,
    protocol_prefix_tokens: int = 2048,
    anthropic_max_tokens: int = 32000,
) -> dict[str, Any]:
    failures: list[str] = []
    sys_corpus = build_deterministic_corpus(
        protocol_prefix_tokens,
        [(0.5, "ANTHROPIC_CACHE_ANCHOR: CONFIG_CACHE_MODE = 'enabled'.")],
        header="ANTHROPIC PROTOCOL LONG SYSTEM CONTEXT\n",
    )
    system_blocks = [
        {
            "type": "text",
            "text": "You are a precise assistant using tools when asked.\n\n" + sys_corpus,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    user_turn1 = {
        "role": "user",
        "content": "Call read_config_key with key='cache_mode', or briefly confirm if tools are skipped.",
    }
    calls: dict[str, Any] = {}

    try:
        t1 = stream_anthropic_messages(
            base_url,
            {
                "model": model,
                "max_tokens": int(anthropic_max_tokens),
                "system": system_blocks,
                "tools": _ANTHROPIC_TOOL,
                "messages": [user_turn1],
                "stream": True,
            },
            api_key=api_key,
            timeout_s=timeout_s,
        )
        calls["main_turn1"] = {k: v for k, v in t1.items() if k != "assistant_blocks"}
        if t1["status_code"] != 200:
            failures.append(f"anthropic main_turn1 HTTP {t1['status_code']}")
        if not t1["valid"]:
            failures.append(f"anthropic main_turn1 invalid SSE: {'; '.join(t1['errors'])}")
    except Exception as exc:
        t1 = None
        calls["main_turn1"] = {"valid": False, "error": str(exc)[:200]}
        failures.append(f"anthropic main_turn1 failed: {exc}")

    # Interleaved tiny 100-token title side call.
    try:
        title = stream_anthropic_messages(
            base_url,
            {
                "model": model,
                "max_tokens": 100,
                "system": "Generate a concise 3-word chat title.",
                "messages": [{"role": "user", "content": "Title this chat: checking cache_mode config."}],
                "stream": True,
            },
            api_key=api_key,
            timeout_s=timeout_s,
        )
        calls["title_side_call"] = {k: v for k, v in title.items() if k != "assistant_blocks"}
        if title["status_code"] != 200:
            failures.append(f"anthropic title_side_call HTTP {title['status_code']}")
        if not title["valid"]:
            failures.append(f"anthropic title_side_call invalid SSE: {'; '.join(title['errors'])}")
    except Exception as exc:
        calls["title_side_call"] = {"valid": False, "error": str(exc)[:200]}
        failures.append(f"anthropic title_side_call failed: {exc}")

    # Main Turn 2 continuation with identical system + tools.
    if t1 is not None and t1.get("valid"):
        asst_blocks = t1["assistant_blocks"] or [{"type": "text", "text": "Checking cache_mode."}]
        if t1["tool_uses"]:
            follow_user = {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": json.dumps({"key": "cache_mode", "value": "enabled"}),
                    }
                    for tu in t1["tool_uses"]
                ],
            }
        else:
            follow_user = {
                "role": "user",
                "content": "Summarize the config check in one short sentence.",
            }
        try:
            t2 = stream_anthropic_messages(
                base_url,
                {
                    "model": model,
                    "max_tokens": int(anthropic_max_tokens),
                    "system": system_blocks,
                    "tools": _ANTHROPIC_TOOL,
                    "messages": [user_turn1, {"role": "assistant", "content": asst_blocks}, follow_user],
                    "stream": True,
                },
                api_key=api_key,
                timeout_s=timeout_s,
            )
            calls["main_turn2"] = {k: v for k, v in t2.items() if k != "assistant_blocks"}
            if t2["status_code"] != 200:
                failures.append(f"anthropic main_turn2 HTTP {t2['status_code']}")
            if not t2["valid"]:
                failures.append(f"anthropic main_turn2 invalid SSE: {'; '.join(t2['errors'])}")
            cache_read = t2["cache_read_input_tokens"]
            if cache_read is None or cache_read <= 0:
                failures.append(f"anthropic main_turn2 cache_read_input_tokens={cache_read!r} (expected > 0)")
        except Exception as exc:
            calls["main_turn2"] = {"valid": False, "error": str(exc)[:200]}
            failures.append(f"anthropic main_turn2 failed: {exc}")
    else:
        calls["main_turn2"] = {"valid": False, "skipped_due_to_turn1_failure": True}

    t2_cache = (calls.get("main_turn2") or {}).get("cache_read_input_tokens")
    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "warnings": [],
        "protocol_prefix_tokens": protocol_prefix_tokens,
        "main_turn2_cache_read_input_tokens": t2_cache,
        "calls": calls,
    }


# ---------------------------------------------------------------------------
# Suite 5: protocol_responses
# ---------------------------------------------------------------------------

_RESPONSES_TOOL = [
    {
        "type": "function",
        "name": "read_status_flag",
        "description": "Read a named runtime status flag.",
        "parameters": {
            "type": "object",
            "properties": {"flag": {"type": "string", "description": "Status flag identifier"}},
            "required": ["flag"],
            "additionalProperties": False,
        },
    }
]


def run_suite_protocol_responses(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    timeout_s: float,
    protocol_prefix_tokens: int = 2048,
    responses_max_tokens: int = 256,
) -> dict[str, Any]:
    failures: list[str] = []
    instructions = (
        "You are a precise status inspector.\n\n"
        + build_deterministic_corpus(
            protocol_prefix_tokens,
            [(0.5, "RESPONSES_CACHE_ANCHOR: STATUS_FLAG_KV_WARM = true.")],
            header="RESPONSES PROTOCOL LONG INSTRUCTIONS\n",
        )
    )
    input_t1 = [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "Call read_status_flag for flag='kv_warm', or answer briefly."}],
        }
    ]
    calls: dict[str, Any] = {}

    try:
        t1 = stream_responses(
            base_url,
            {
                "model": model,
                "store": False,
                "instructions": instructions,
                "tools": _RESPONSES_TOOL,
                "input": input_t1,
                "max_output_tokens": int(responses_max_tokens),
                "stream": True,
            },
            api_key=api_key,
            timeout_s=timeout_s,
        )
        calls["main_turn1"] = {k: v for k, v in t1.items() if k != "output_items"}
        if t1["status_code"] != 200:
            failures.append(f"responses main_turn1 HTTP {t1['status_code']}")
        if not t1["valid"]:
            failures.append(f"responses main_turn1 invalid SSE: {'; '.join(t1['errors'])}")
    except Exception as exc:
        t1 = None
        calls["main_turn1"] = {"valid": False, "error": str(exc)[:200]}
        failures.append(f"responses main_turn1 failed: {exc}")

    # Interleaved thread-title side call.
    try:
        title = stream_responses(
            base_url,
            {
                "model": model,
                "store": False,
                "instructions": "Generate a 3-word thread title.",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "Checking kv_warm flag"}]}],
                "reasoning": {"effort": "none"},
                "max_output_tokens": 100,
                "client_metadata": {
                    "x-codex-turn-metadata": json.dumps({"thread_source": "thread_title"}),
                },
                "stream": True,
            },
            api_key=api_key,
            timeout_s=timeout_s,
        )
        calls["thread_title_side_call"] = {k: v for k, v in title.items() if k != "output_items"}
        if title["status_code"] != 200:
            failures.append(f"responses thread_title_side_call HTTP {title['status_code']}")
        if not title["valid"]:
            failures.append(f"responses thread_title_side_call invalid SSE: {'; '.join(title['errors'])}")
    except Exception as exc:
        calls["thread_title_side_call"] = {"valid": False, "error": str(exc)[:200]}
        failures.append(f"responses thread_title_side_call failed: {exc}")

    # Main Turn 2 continuation with identical instructions + tools.
    if t1 is not None and t1.get("valid"):
        out_items = list(t1.get("output_items") or [])
        fc_items = [it for it in out_items if it.get("type") == "function_call" and it.get("call_id")]
        input_t2: list[dict[str, Any]] = list(input_t1)
        if out_items:
            input_t2.extend(out_items)
        else:
            input_t2.append({
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Checking kv_warm status."}],
            })
        if fc_items:
            for fc in fc_items:
                input_t2.append({
                    "type": "function_call_output",
                    "call_id": fc["call_id"],
                    "output": json.dumps({"flag": "kv_warm", "value": True}),
                })
        else:
            input_t2.append({
                "role": "user",
                "content": [{"type": "input_text", "text": "Summarize the status flag check in one short sentence."}],
            })
        try:
            t2 = stream_responses(
                base_url,
                {
                    "model": model,
                    "store": False,
                    "instructions": instructions,
                    "tools": _RESPONSES_TOOL,
                    "input": input_t2,
                    "max_output_tokens": int(responses_max_tokens),
                    "stream": True,
                },
                api_key=api_key,
                timeout_s=timeout_s,
            )
            calls["main_turn2"] = {k: v for k, v in t2.items() if k != "output_items"}
            if t2["status_code"] != 200:
                failures.append(f"responses main_turn2 HTTP {t2['status_code']}")
            if not t2["valid"]:
                failures.append(f"responses main_turn2 invalid SSE: {'; '.join(t2['errors'])}")
            cached = t2["cached_tokens"]
            if cached is None or cached <= 0:
                failures.append(f"responses main_turn2 cached_tokens={cached!r} (expected > 0)")
        except Exception as exc:
            calls["main_turn2"] = {"valid": False, "error": str(exc)[:200]}
            failures.append(f"responses main_turn2 failed: {exc}")
    else:
        calls["main_turn2"] = {"valid": False, "skipped_due_to_turn1_failure": True}

    t2_cached = (calls.get("main_turn2") or {}).get("cached_tokens")
    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "warnings": [],
        "protocol_prefix_tokens": protocol_prefix_tokens,
        "main_turn2_cached_tokens": t2_cached,
        "calls": calls,
    }


# ---------------------------------------------------------------------------
# Suite 6: slo_audit
# ---------------------------------------------------------------------------


def _parse_fail_on_fallback(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [p.strip() for p in raw.split(",") if p.strip()]


def run_suite_slo_audit(
    *,
    suite_results: dict[str, Any],
    engine_cursor: LogTailCursor | None,
    server_cursor: LogTailCursor | None,
    trace_events: list[dict[str, Any]],
    fail_on_fallback: str | None = None,
    scan_from_zero: bool = False,
) -> dict[str, Any]:
    slo_records: list[dict[str, Any]] = []
    cache_events: list[dict[str, Any]] = []
    restore_ms_vals: list[float] = []
    fallback_reasons = init_fallback_counts()
    fallback_events: list[dict[str, Any]] = []

    for label, cur in _collect_distinct_log_cursors(engine_cursor, server_cursor):
        marker = cur.zero_marker() if scan_from_zero else cur.initial_marker
        parsed = parse_structured_logs(cur.read_text_since(marker), source=label)
        slo_records.extend(parsed["slo_records"])
        cache_events.extend(parsed["cache_events"])
        restore_ms_vals.extend(parsed["restore_ms"])
        for k, v in parsed["fallback_counts"].items():
            fallback_reasons[k] = fallback_reasons.get(k, 0) + int(v)
        for ev in parsed["fallback_events"]:
            if len(fallback_events) < 50:
                fallback_events.append(ev)

    # Scan trace events for fallback_reason and fallback vision/restore timing.
    trace_restore_ms: list[float] = []
    trace_draft_acc = 0
    trace_draft_off = 0
    for ev in trace_events:
        if not isinstance(ev, dict):
            continue
        matched: set[str] = set()
        fr = ev.get("fallback_reason")
        if isinstance(fr, str):
            _record_fallback(fallback_reasons, fallback_events, matched, fr, "trace", json.dumps(ev)[:200])
        elif isinstance(fr, list):
            for item in fr:
                if isinstance(item, str):
                    _record_fallback(fallback_reasons, fallback_events, matched, item, "trace", json.dumps(ev)[:200])
        if ev.get("kind") == "pin_restore" and _is_real_num(ev.get("dur_ms")):
            trace_restore_ms.append(float(ev["dur_ms"]))
        if _is_real_int(ev.get("drafts_offered")) and int(ev["drafts_offered"]) > 0:
            trace_draft_off += int(ev["drafts_offered"])
            if _is_real_int(ev.get("drafts_accepted")):
                trace_draft_acc += int(ev["drafts_accepted"])

    if not restore_ms_vals and trace_restore_ms:
        restore_ms_vals = trace_restore_ms

    # Vision metrics from [strata] slo: lines, else trace events.
    vision_ms_samples: list[float] = []
    vision_hit_total = 0
    vision_miss_total = 0
    vision_kv_skip_total = 0
    saw_slo_vision = False
    for rec in slo_records:
        if any(k in rec for k in ("vision_ms", "vision_hit", "vision_miss", "vision_kv_skip")):
            saw_slo_vision = True
            if _is_real_num(rec.get("vision_ms")):
                vision_ms_samples.append(float(rec["vision_ms"]))
            if _is_real_int(rec.get("vision_hit")):
                vision_hit_total += int(rec["vision_hit"])
            if _is_real_int(rec.get("vision_miss")):
                vision_miss_total += int(rec["vision_miss"])
            if _is_real_int(rec.get("vision_kv_skip")):
                vision_kv_skip_total += int(rec["vision_kv_skip"])
    if not saw_slo_vision:
        for ev in trace_events:
            if not isinstance(ev, dict):
                continue
            if any(k in ev for k in ("vision_ms", "vision_hit", "vision_miss", "vision_kv_skip")):
                if _is_real_num(ev.get("vision_ms")):
                    vision_ms_samples.append(float(ev["vision_ms"]))
                if _is_real_int(ev.get("vision_hit")):
                    vision_hit_total += int(ev["vision_hit"])
                if _is_real_int(ev.get("vision_miss")):
                    vision_miss_total += int(ev["vision_miss"])
                if _is_real_int(ev.get("vision_kv_skip")):
                    vision_kv_skip_total += int(ev["vision_kv_skip"])

    # Aggregate client-side TTFT, ITL, thinking/answer TPS, and cache hit rate across suites.
    ttft_samples: list[float] = []
    itl_samples: list[float] = []
    think_tps_samples: list[float] = []
    ans_tps_samples: list[float] = []
    cache_checks_total = 0
    cache_checks_hit = 0

    for sname, sdata in suite_results.items():
        if not isinstance(sdata, dict):
            continue
        raw_ttft = sdata.get("_ttft_ms_samples")
        if raw_ttft is None:
            raw_ttft = sdata.get("ttft_ms_samples")
        raw_itl = sdata.get("_itl_ms_samples")
        if raw_itl is None:
            raw_itl = sdata.get("itl_ms_samples")
        ttft_samples.extend(float(x) for x in (raw_ttft or []) if _is_real_num(x))
        itl_samples.extend(float(x) for x in (raw_itl or []) if _is_real_num(x))
        if sname == "realistic_sampling":
            for t in sdata.get("turns") or []:
                if _is_real_num(t.get("thinking_tps")):
                    think_tps_samples.append(float(t["thinking_tps"]))
                if _is_real_num(t.get("answer_tps")):
                    ans_tps_samples.append(float(t["answer_tps"]))
        elif sname in ("multiroom_soak", "concurrent_agent_soak"):
            cache_checks_total += int(sdata.get("returning_visits") or 0)
            cache_checks_hit += int(sdata.get("returning_cache_hits") or 0)
        elif sname == "protocol_anthropic":
            calls = sdata.get("calls") or {}
            t2 = calls.get("main_turn2")
            if isinstance(t2, dict) and not t2.get("skipped_due_to_turn1_failure"):
                cache_checks_total += 1
                cr = t2.get("cache_read_input_tokens")
                if _is_real_int(cr) and int(cr) > 0:
                    cache_checks_hit += 1
        elif sname == "protocol_responses":
            calls = sdata.get("calls") or {}
            t2 = calls.get("main_turn2")
            if isinstance(t2, dict) and not t2.get("skipped_due_to_turn1_failure"):
                cache_checks_total += 1
                ct = t2.get("cached_tokens")
                if _is_real_int(ct) and int(ct) > 0:
                    cache_checks_hit += 1

    # Engine draft acceptance rate and throttled-drafter detection across engine log.
    draft_acc_pct: float | None = None
    if engine_cursor is not None:
        eng_marker = engine_cursor.zero_marker() if scan_from_zero else engine_cursor.initial_marker
        eng_parsed = parse_engine_log_slice(engine_cursor.read_text_since(eng_marker))
        draft_acc_pct = eng_parsed.get("draft_accept_pct")
        for sline in eng_parsed.get("serve_lines") or []:
            if sline.get("guesses_gate_status") != "SHUT_OFF_OR_THROTTLED":
                continue
            if int(sline.get("gen_tokens") or 0) < 32:
                continue
            raw_line = str(sline.get("raw") or "").strip()
            low_line = raw_line.lower()
            already_matched_sam = bool(
                re.search(r"\bsam_disabled\b", low_line)
                or "starting again without a drafter" in low_line
                or "shut_off_or_throttled" in low_line
                or re.search(r'"fallback_reason"\s*:\s*"sam_disabled"', raw_line)
            )
            if not already_matched_sam:
                _record_fallback(
                    fallback_reasons,
                    fallback_events,
                    set(),
                    "sam_disabled",
                    "engine_serve_line",
                    raw_line,
                )
    if draft_acc_pct is None and trace_draft_off > 0:
        draft_acc_pct = round(100.0 * trace_draft_acc / trace_draft_off, 1)

    cached_hit_rate = round(cache_checks_hit / cache_checks_total, 4) if cache_checks_total > 0 else None
    cached_hit_pct = round(100.0 * cache_checks_hit / cache_checks_total, 2) if cache_checks_total > 0 else None

    failures: list[str] = []
    watched = _parse_fail_on_fallback(fail_on_fallback)
    if watched:
        if "any" in [w.lower() for w in watched]:
            triggered = [f"{k}={v}" for k, v in sorted(fallback_reasons.items()) if v > 0]
        else:
            triggered = [f"{k}={fallback_reasons.get(k, 0)}" for k in watched if fallback_reasons.get(k, 0) > 0]
        if triggered:
            failures.append("fallback threshold triggered: " + ", ".join(triggered))

    slo_metrics = {
        "ttft_ms_p50": _round_opt(_pct(ttft_samples, 50.0), 2),
        "ttft_ms_p90": _round_opt(_pct(ttft_samples, 90.0), 2),
        "ttft_ms_p95": _round_opt(_pct(ttft_samples, 95.0), 2),
        "vision_ms_total": round(sum(vision_ms_samples), 2),
        "vision_ms_p50": _round_opt(_pct(vision_ms_samples, 50.0), 2),
        "vision_hit_total": vision_hit_total,
        "vision_miss_total": vision_miss_total,
        "vision_kv_skip_total": vision_kv_skip_total,
        "restore_ms_p50": _round_opt(_pct(restore_ms_vals, 50.0), 2),
        "restore_ms_p90": _round_opt(_pct(restore_ms_vals, 90.0), 2),
        "restore_count": len(restore_ms_vals),
        "thinking_tps_p10": _round_opt(_pct(think_tps_samples, 10.0), 2),
        "thinking_tps_p50": _round_opt(_pct(think_tps_samples, 50.0), 2),
        "answer_tps_p50": _round_opt(_pct(ans_tps_samples, 50.0), 2),
        "itl_p50_ms": _round_opt(_pct(itl_samples, 50.0), 2),
        "itl_p90_ms": _round_opt(_pct(itl_samples, 90.0), 2),
        "itl_p95_ms": _round_opt(_pct(itl_samples, 95.0), 2),
        "itl_max_ms": _round_opt(max(itl_samples) if itl_samples else None, 2),
        "cached_tokens_hit_rate": cached_hit_rate,
        "cached_tokens_hit_pct": cached_hit_pct,
        "draft_acc_pct": draft_acc_pct,
    }

    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "warnings": [],
        "slo": slo_metrics,
        "fallback_reasons": fallback_reasons,
        "fallback_events": fallback_events,
        "slo_line_count": len(slo_records),
        "cache_event_count": len(cache_events),
        "trace_event_count": len(trace_events),
    }


# ---------------------------------------------------------------------------
# Suite 7 (opt-in): concurrent_agent_soak
# ---------------------------------------------------------------------------


def _compact_stream_record(label_key: str, label_val: Any, rec: dict[str, Any]) -> dict[str, Any]:
    if not rec.get("ok"):
        return {
            label_key: label_val,
            "ok": False,
            "status_code": rec.get("status_code"),
            "error": rec.get("error"),
        }
    res = rec["res"]
    return {
        label_key: label_val,
        "ok": True,
        "status_code": res["status_code"],
        "wall_s": res["wall_s"],
        "ttft_ms": res["ttft_ms"],
        "itl_p50_ms": _round_opt(_pct(res["itl_ms_list"], 50.0), 2),
        "itl_p95_ms": res["itl_p95_ms"],
        "itl_max_ms": res["itl_max_ms"],
        "prompt_tokens": res["prompt_tokens"],
        "cached_tokens": res["cached_tokens"],
        "completion_tokens": res["completion_tokens"],
    }


def _summarize_concurrent_wave(
    stream_recs: list[dict[str, Any]],
    *,
    cache_recs: list[dict[str, Any]] | None = None,
    extra_ttft: list[float] | None = None,
    extra_itl: list[float] | None = None,
    extra_ok: int = 0,
    extra_total: int = 0,
) -> dict[str, Any]:
    ok_stream = [r for r in stream_recs if r.get("ok")]
    total = len(stream_recs) + int(extra_total)
    ok_count = len(ok_stream) + int(extra_ok)

    ttft_vals: list[float] = [float(r["res"]["ttft_ms"]) for r in ok_stream]
    if extra_ttft:
        ttft_vals.extend(float(x) for x in extra_ttft if _is_real_num(x))
    itl_vals: list[float] = []
    for r in ok_stream:
        itl_vals.extend(r["res"]["itl_ms_list"])
    if extra_itl:
        itl_vals.extend(float(x) for x in extra_itl if _is_real_num(x))

    if ok_stream:
        t_start_min = min(float(r["res"]["t_start"]) for r in ok_stream)
        t_end_max = max(float(r["res"]["end_ts"]) for r in ok_stream)
        t_first_min = min(float(r["res"]["first_ts"]) for r in ok_stream)
        t_last_max = max(float(r["res"]["last_ts"]) for r in ok_stream)
        total_comp = sum(int(r["res"].get("completion_tokens") or 0) for r in ok_stream)
        decode_window_s = t_last_max - t_first_min
        wall_window_s = max(t_end_max - t_start_min, 1e-6)
        if decode_window_s > _MIN_DT_S and total_comp >= 2:
            agg_decode_tps: float | None = round(max(1, total_comp - 1) / decode_window_s, 2)
        elif total_comp > 0:
            agg_decode_tps = round(total_comp / wall_window_s, 2)
        else:
            agg_decode_tps = 0.0
    else:
        agg_decode_tps = None

    cache_pool = cache_recs if cache_recs is not None else stream_recs
    if cache_pool:
        cache_hits = sum(
            1
            for r in cache_pool
            if r.get("ok")
            and _is_real_int(r["res"].get("cached_tokens"))
            and int(r["res"]["cached_tokens"]) > 0
        )
        cache_hit_pct: float | None = round(100.0 * cache_hits / len(cache_pool), 2)
    else:
        cache_hit_pct = None

    return {
        "ok_count": ok_count,
        "total": total,
        "agg_decode_tps": agg_decode_tps,
        "ttft_p50_ms": _round_opt(_pct(ttft_vals, 50.0), 2),
        "ttft_p95_ms": _round_opt(_pct(ttft_vals, 95.0), 2),
        "ttft_max_ms": _round_opt(max(ttft_vals) if ttft_vals else None, 2),
        "itl_p50_ms": _round_opt(_pct(itl_vals, 50.0), 2),
        "itl_p95_ms": _round_opt(_pct(itl_vals, 95.0), 2),
        "itl_max_ms": _round_opt(max(itl_vals) if itl_vals else None, 2),
        "cache_hit_pct": cache_hit_pct,
    }


def _check_resource_gates(
    resources: dict[str, Any],
    failures: list[str],
    *,
    max_fd_delta: int,
    max_rss_delta_mib: float | None,
    max_swap_delta_mib: float | None,
    max_vram_delta_mib: float | None,
) -> None:
    if resources["fd_delta"] is not None and resources["fd_delta"] > max_fd_delta:
        failures.append(f"fd_delta={resources['fd_delta']} exceeded --max-fd-delta={max_fd_delta}")
    if max_rss_delta_mib is not None and resources["rss_delta_mib"] is not None:
        if resources["rss_delta_mib"] > max_rss_delta_mib:
            failures.append(
                f"rss_delta_mib={resources['rss_delta_mib']} exceeded --max-rss-delta-mib={max_rss_delta_mib}"
            )
    if max_swap_delta_mib is not None and resources["swap_delta_mib"] is not None:
        if resources["swap_delta_mib"] > max_swap_delta_mib:
            failures.append(
                f"swap_delta_mib={resources['swap_delta_mib']} exceeded --max-swap-delta-mib={max_swap_delta_mib}"
            )
    if max_vram_delta_mib is not None and resources["vram_delta_mib"] is not None:
        if resources["vram_delta_mib"] > max_vram_delta_mib:
            failures.append(
                f"vram_delta_mib={resources['vram_delta_mib']} exceeded --max-vram-delta-mib={max_vram_delta_mib}"
            )


def run_suite_concurrent_agent_soak(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    engine_cursor: LogTailCursor | None,
    server_cursor: LogTailCursor | None,
    server_pid: int | None,
    gpu_index: int | None,
    timeout_s: float,
    prefix_tokens: int = 8192,
    concurrent_rooms: int = 8,
    max_tokens: int = 128,
    concurrent_thinking: bool = False,
    concurrent_think_budget: int = 0,
    cold_intruders: int = 1,
    cancel_probes: int = 1,
    cancel_after_chunks: int = 3,
    cancel_after_s: float = 15.0,
    cancel_settle_s: float = 0.2,
    max_itl_p95_ms: float | None = None,
    max_itl_max_ms: float | None = None,
    max_itl_ms: float = 10000.0,
    max_fd_delta: int = 8,
    max_rss_delta_mib: float | None = None,
    max_swap_delta_mib: float | None = None,
    max_vram_delta_mib: float | None = None,
) -> dict[str, Any]:
    log_cursors = _collect_distinct_log_cursors(engine_cursor, server_cursor)
    log_marks = [(label, cur, cur.mark()) for label, cur in log_cursors]
    eng_mark = engine_cursor.mark() if engine_cursor else None

    shared_prefix = build_deterministic_corpus(
        prefix_tokens,
        [
            (0.25, "CODEBASE_INVARIANT_A: scheduler_slot_isolation = strict."),
            (0.50, "CODEBASE_INVARIANT_B: prefix_cache_shared_root = enabled."),
            (0.75, "CODEBASE_INVARIANT_C: tail_latency_budget_guard = active."),
        ],
        header="SHARED CODEBASE CONTEXT FOR CONCURRENT AGENT SESSIONS\n",
    )
    shared_system_msg: dict[str, Any] = {
        "role": "system",
        "content": (
            "You are a systems engineering coding agent working inside a shared repository. "
            "Answer concisely and accurately based on the repository context.\n\n"
            + shared_prefix
        ),
    }

    room_ids = [f"R{i:02d}" for i in range(1, concurrent_rooms + 1)]
    histories: dict[str, list[dict[str, Any]]] = {rid: [dict(shared_system_msg)] for rid in room_ids}
    think_budget_opt = int(concurrent_think_budget) if int(concurrent_think_budget) > 0 else None
    room_chat_kwargs = {"enable_thinking": bool(concurrent_thinking)}

    samples: list[dict[str, Any]] = [sample_resources(server_pid, gpu_index, "before")]
    failures: list[str] = []
    warnings: list[str] = []
    ttft_samples: list[float] = []
    itl_samples: list[float] = []
    waves: dict[str, Any] = {}

    def _finish_report(returning_visits: int, returning_cache_hits: int) -> dict[str, Any]:
        resources = summarize_resource_samples(samples)
        _check_resource_gates(
            resources,
            failures,
            max_fd_delta=max_fd_delta,
            max_rss_delta_mib=max_rss_delta_mib,
            max_swap_delta_mib=max_swap_delta_mib,
            max_vram_delta_mib=max_vram_delta_mib,
        )

        ttft_p50_ms = _round_opt(_pct(ttft_samples, 50.0), 2)
        ttft_p95_ms = _round_opt(_pct(ttft_samples, 95.0), 2)
        itl_p50_ms = _round_opt(_pct(itl_samples, 50.0), 2)
        itl_p95_ms = _round_opt(_pct(itl_samples, 95.0), 2)
        itl_max_ms = _round_opt(max(itl_samples) if itl_samples else None, 2)

        eff_max_itl_max_ms = max_itl_max_ms if max_itl_max_ms is not None else max_itl_ms
        if max_itl_p95_ms is not None and itl_p95_ms is not None and itl_p95_ms > max_itl_p95_ms:
            failures.append(
                f"itl_p95_ms={itl_p95_ms} exceeded --concurrent-max-itl-p95-ms={max_itl_p95_ms}"
            )
        if itl_max_ms is not None and itl_max_ms > eff_max_itl_max_ms:
            flag_name = "--concurrent-max-itl-max-ms" if max_itl_max_ms is not None else "--max-itl-ms"
            failures.append(f"itl_max_ms={itl_max_ms} exceeded {flag_name}={eff_max_itl_max_ms}")

        wave_tps_vals = [
            float(waves[w]["agg_decode_tps"])
            for w in ("burst", "mixed_collision", "warm_resume")
            if isinstance(waves.get(w), dict) and _is_real_num(waves[w].get("agg_decode_tps"))
        ]
        agg_decode_tps = round(sum(wave_tps_vals) / len(wave_tps_vals), 2) if wave_tps_vals else None

        restore_ms: list[float] = []
        for label, cur, mark in log_marks:
            parsed = parse_structured_logs(cur.read_text_since(mark), source=label)
            restore_ms.extend(parsed["restore_ms"])
        eng_slice = engine_cursor.read_engine_since(eng_mark) if engine_cursor else None
        cached_hit_rate = round(returning_cache_hits / returning_visits, 4) if returning_visits > 0 else None

        return {
            "status": "PASS" if not failures else "FAIL",
            "failures": failures,
            "warnings": warnings,
            "prefix_tokens": prefix_tokens,
            "concurrent_rooms": concurrent_rooms,
            "max_tokens": max_tokens,
            "concurrent_thinking": bool(concurrent_thinking),
            "concurrent_think_budget": int(concurrent_think_budget),
            "cold_intruders": int(cold_intruders),
            "cancel_probes": int(cancel_probes),
            "returning_visits": returning_visits,
            "returning_cache_hits": returning_cache_hits,
            "cached_hit_rate": cached_hit_rate,
            "restore_ms": restore_ms,
            "ttft_p50_ms": ttft_p50_ms,
            "ttft_p95_ms": ttft_p95_ms,
            "itl_p50_ms": itl_p50_ms,
            "itl_p95_ms": itl_p95_ms,
            "agg_decode_tps": agg_decode_tps,
            **_compact_timing_stats(ttft_samples, itl_samples),
            "waves": waves,
            "resources": resources,
            "_ttft_ms_samples": ttft_samples,
            "_itl_ms_samples": itl_samples,
            "engine": eng_slice,
        }

    # Wave 0 (seed): single serial request warming the shared prefix.
    seed_msgs = [
        dict(shared_system_msg),
        {
            "role": "user",
            "content": "Seed warmup: confirm you loaded the shared codebase context in one short sentence.",
        },
    ]
    try:
        seed_res = stream_chat_completion_ux(
            base_url,
            model,
            seed_msgs,
            max_tokens=32,
            chat_template_kwargs={"enable_thinking": False},
            api_key=api_key,
            timeout_s=timeout_s,
        )
        warnings.extend(seed_res["warnings"])
        ttft_samples.append(seed_res["ttft_ms"])
        itl_samples.extend(seed_res["itl_ms_list"])
        waves["seed"] = {
            "ok": True,
            "status_code": seed_res["status_code"],
            "wall_s": seed_res["wall_s"],
            "ttft_ms": seed_res["ttft_ms"],
            "prompt_tokens": seed_res["prompt_tokens"],
            "cached_tokens": seed_res["cached_tokens"],
            "completion_tokens": seed_res["completion_tokens"],
        }
    except Exception as exc:
        failures.append(f"wave 0 seed warmup failed: {exc}")
        waves["seed"] = {
            "ok": False,
            "status_code": getattr(exc, "status_code", None),
            "error": str(exc)[:200],
        }
        samples.append(sample_resources(server_pid, gpu_index, "after"))
        return _finish_report(0, 0)

    # Wave 1 (burst): concurrent_rooms parallel streams sharing the seeded prefix.
    burst_barrier = threading.Barrier(concurrent_rooms)
    burst_prompts = {
        rid: (
            f"Concurrent room {rid} burst turn 1: list 3 key invariants from the shared codebase "
            f"for module_{idx:02d}."
        )
        for idx, rid in enumerate(room_ids, start=1)
    }

    def _run_burst_room(rid: str) -> dict[str, Any]:
        req_msgs = list(histories[rid]) + [{"role": "user", "content": burst_prompts[rid]}]
        try:
            burst_barrier.wait(timeout=min(30.0, timeout_s))
        except threading.BrokenBarrierError:
            pass
        try:
            res = stream_chat_completion_ux(
                base_url,
                model,
                req_msgs,
                max_tokens=max_tokens,
                chat_template_kwargs=room_chat_kwargs,
                reasoning_budget_tokens=think_budget_opt,
                api_key=api_key,
                timeout_s=timeout_s,
            )
            return {"ok": True, "room": rid, "res": res}
        except Exception as exc:
            return {
                "ok": False,
                "room": rid,
                "status_code": getattr(exc, "status_code", None),
                "error": str(exc)[:200],
            }

    burst_by_room: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_rooms) as pool:
        futs = {pool.submit(_run_burst_room, rid): rid for rid in room_ids}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            burst_by_room[rec["room"]] = rec

    burst_recs = [burst_by_room[rid] for rid in room_ids]
    for rec in burst_recs:
        rid = rec["room"]
        if rec["ok"]:
            res = rec["res"]
            warnings.extend(res["warnings"])
            ttft_samples.append(res["ttft_ms"])
            itl_samples.extend(res["itl_ms_list"])
            histories[rid].append({"role": "user", "content": burst_prompts[rid]})
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": res["content"] or ("OK" if not res["reasoning"] else ""),
            }
            if res["reasoning"]:
                asst_msg["reasoning_content"] = res["reasoning"]
            histories[rid].append(asst_msg)
        else:
            failures.append(f"wave 1 burst room {rid} failed: {rec['error']}")

    burst_summary = _summarize_concurrent_wave(burst_recs)
    burst_summary["results"] = [_compact_stream_record("room", r["room"], r) for r in burst_recs]
    waves["burst"] = burst_summary

    samples.append(sample_resources(server_pid, gpu_index, "mid"))

    # Wave 2 (mixed_collision): Turn 2 rooms (second half staggered) + cold intruders +
    # 2 side titles + mid-stream abrupt cancel & immediate post-cancel retry on same room history.
    wave2_base_histories = {rid: list(histories[rid]) for rid in room_ids}
    wave2_prompts = {
        rid: (
            _build_delta_text(rid, 2, 128)
            + f"\nConcurrent room {rid} mixed_collision turn 2: summarize this delta concisely."
        )
        for rid in room_ids
    }
    first_half_n = max(1, concurrent_rooms // 2)
    cold_tokens = min(prefix_tokens, 4096)
    cold_payloads: list[list[dict[str, Any]]] = []
    for ci in range(cold_intruders):
        cold_corpus = build_deterministic_corpus(
            cold_tokens,
            [(0.5, f"COLD_INTRUDER_ANCHOR_{ci + 1}: unrelated_prefix=true.")],
            header=f"UNRELATED COLD INTRUDER #{ci + 1} ARCHIVE\n",
        )
        cold_payloads.append([
            {"role": "system", "content": f"Cold intruder #{ci + 1} session.\n\n{cold_corpus}"},
            {"role": "user", "content": f"Cold intruder #{ci + 1}: summarize the top 2 anomalies briefly."},
        ])

    side_payloads = [
        [
            {"role": "system", "content": "Generate a concise 3-word thread title."},
            {
                "role": "user",
                "content": f"Side title #{si + 1}: reviewing concurrent room {room_ids[si % len(room_ids)]} metrics.",
            },
        ]
        for si in range(2)
    ]

    def _run_wave2_room(idx: int, rid: str) -> dict[str, Any]:
        if idx >= first_half_n:
            stagger_s = min(0.25, 0.05 + 0.03 * (idx - first_half_n))
            time.sleep(stagger_s)
        req_msgs = list(wave2_base_histories[rid]) + [{"role": "user", "content": wave2_prompts[rid]}]
        try:
            res = stream_chat_completion_ux(
                base_url,
                model,
                req_msgs,
                max_tokens=max_tokens,
                chat_template_kwargs=room_chat_kwargs,
                reasoning_budget_tokens=think_budget_opt,
                api_key=api_key,
                timeout_s=timeout_s,
            )
            return {"kind": "room", "ok": True, "room": rid, "res": res}
        except Exception as exc:
            return {
                "kind": "room",
                "ok": False,
                "room": rid,
                "status_code": getattr(exc, "status_code", None),
                "error": str(exc)[:200],
            }

    def _run_cold_intruder(ci: int) -> dict[str, Any]:
        time.sleep(min(0.15, 0.03 + 0.02 * ci))
        try:
            res = stream_chat_completion_ux(
                base_url,
                model,
                cold_payloads[ci],
                max_tokens=min(64, max_tokens),
                chat_template_kwargs={"enable_thinking": False},
                api_key=api_key,
                timeout_s=timeout_s,
            )
            return {"kind": "cold_intruder", "ok": True, "index": ci + 1, "res": res}
        except Exception as exc:
            return {
                "kind": "cold_intruder",
                "ok": False,
                "index": ci + 1,
                "status_code": getattr(exc, "status_code", None),
                "error": str(exc)[:200],
            }

    def _run_side_title(si: int) -> dict[str, Any]:
        time.sleep(0.04 + 0.04 * si)
        try:
            res = stream_chat_completion_ux(
                base_url,
                model,
                side_payloads[si],
                max_tokens=24,
                chat_template_kwargs={"enable_thinking": False},
                api_key=api_key,
                timeout_s=timeout_s,
            )
            return {"kind": "side_title", "ok": True, "index": si + 1, "res": res}
        except Exception as exc:
            return {
                "kind": "side_title",
                "ok": False,
                "index": si + 1,
                "status_code": getattr(exc, "status_code", None),
                "error": str(exc)[:200],
            }

    def _run_cancel_probe(pi: int) -> dict[str, Any]:
        time.sleep(min(0.15, 0.02 + 0.03 * pi))
        target_rid = room_ids[pi % len(room_ids)]
        cancel_msgs = list(wave2_base_histories[target_rid]) + [
            {
                "role": "user",
                "content": (
                    f"Concurrent cancel probe {pi + 1} on room {target_rid}: write a detailed "
                    "12-point explanation of how prefix caching, batching, and slot recovery "
                    "interact under mixed agent load."
                ),
            }
        ]
        retry_msgs = list(wave2_base_histories[target_rid]) + [
            {
                "role": "user",
                "content": (
                    f"Post-cancel retry {pi + 1} on room {target_rid}: confirm continuity in one short sentence."
                ),
            }
        ]
        retry_itl: list[float] = []
        try:
            cres = run_mid_stream_cancel(
                base_url,
                model,
                api_key=api_key,
                cancel_after_chunks=cancel_after_chunks,
                cancel_after_s=cancel_after_s,
                cancel_settle_s=cancel_settle_s,
                timeout_s=timeout_s,
                messages=cancel_msgs,
                max_tokens=max(128, max_tokens),
                enable_thinking=bool(concurrent_thinking),
                reasoning_budget_tokens=think_budget_opt,
                probe_messages=retry_msgs,
                probe_max_tokens=min(64, max_tokens),
                probe_enable_thinking=bool(concurrent_thinking),
                probe_itl_out=retry_itl,
            )
            return {
                "kind": "cancel_probe",
                "probe_index": pi + 1,
                "room": target_rid,
                "passed": bool(cres.get("passed")),
                "cancel_http_status": cres.get("cancel_http_status"),
                "chunks_read": cres.get("chunks_read"),
                "aborted": cres.get("aborted"),
                "probe": cres.get("probe"),
                "warnings": list(cres.get("warnings") or []),
                "error": cres.get("error"),
                "retry_itl": retry_itl,
            }
        except Exception as exc:
            return {
                "kind": "cancel_probe",
                "probe_index": pi + 1,
                "room": target_rid,
                "passed": False,
                "cancel_http_status": None,
                "chunks_read": 0,
                "aborted": False,
                "probe": None,
                "warnings": [],
                "error": str(exc)[:200],
                "retry_itl": retry_itl,
            }

    wave2_workers = concurrent_rooms + cold_intruders + len(side_payloads) + cancel_probes
    w2_rooms_map: dict[str, dict[str, Any]] = {}
    w2_intruders_map: dict[int, dict[str, Any]] = {}
    w2_sides_map: dict[int, dict[str, Any]] = {}
    w2_cancels_map: dict[int, dict[str, Any]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, wave2_workers)) as pool:
        futs_w2: list[concurrent.futures.Future[dict[str, Any]]] = []
        for idx, rid in enumerate(room_ids):
            futs_w2.append(pool.submit(_run_wave2_room, idx, rid))
        for ci in range(cold_intruders):
            futs_w2.append(pool.submit(_run_cold_intruder, ci))
        for si in range(len(side_payloads)):
            futs_w2.append(pool.submit(_run_side_title, si))
        for pi in range(cancel_probes):
            futs_w2.append(pool.submit(_run_cancel_probe, pi))
        for fut in concurrent.futures.as_completed(futs_w2):
            rec = fut.result()
            kind = rec["kind"]
            if kind == "room":
                w2_rooms_map[rec["room"]] = rec
            elif kind == "cold_intruder":
                w2_intruders_map[rec["index"]] = rec
            elif kind == "side_title":
                w2_sides_map[rec["index"]] = rec
            elif kind == "cancel_probe":
                w2_cancels_map[rec["probe_index"]] = rec

    w2_room_recs = [w2_rooms_map[rid] for rid in room_ids]
    w2_intruder_recs = [w2_intruders_map[i] for i in sorted(w2_intruders_map)]
    w2_side_recs = [w2_sides_map[i] for i in sorted(w2_sides_map)]
    w2_cancel_recs = [w2_cancels_map[i] for i in sorted(w2_cancels_map)]

    for rec in w2_room_recs:
        rid = rec["room"]
        if rec["ok"]:
            res = rec["res"]
            warnings.extend(res["warnings"])
            ttft_samples.append(res["ttft_ms"])
            itl_samples.extend(res["itl_ms_list"])
            histories[rid].append({"role": "user", "content": wave2_prompts[rid]})
            asst_msg = {
                "role": "assistant",
                "content": res["content"] or ("OK" if not res["reasoning"] else ""),
            }
            if res["reasoning"]:
                asst_msg["reasoning_content"] = res["reasoning"]
            histories[rid].append(asst_msg)
        else:
            failures.append(f"wave 2 mixed_collision room {rid} failed: {rec['error']}")

    for rec in w2_intruder_recs:
        if rec["ok"]:
            res = rec["res"]
            warnings.extend(res["warnings"])
            ttft_samples.append(res["ttft_ms"])
            itl_samples.extend(res["itl_ms_list"])
        else:
            failures.append(f"wave 2 cold intruder #{rec['index']} failed: {rec['error']}")

    for rec in w2_side_recs:
        if rec["ok"]:
            res = rec["res"]
            warnings.extend(res["warnings"])
            ttft_samples.append(res["ttft_ms"])
            itl_samples.extend(res["itl_ms_list"])
        else:
            failures.append(f"wave 2 side title #{rec['index']} failed: {rec['error']}")

    cancel_extra_ttft: list[float] = []
    cancel_extra_itl: list[float] = []
    cancel_ok_count = 0
    for rec in w2_cancel_recs:
        warnings.extend(rec["warnings"])
        probe_info = rec.get("probe")
        if isinstance(probe_info, dict) and _is_real_num(probe_info.get("ttft_ms")):
            t_val = float(probe_info["ttft_ms"])
            ttft_samples.append(t_val)
            cancel_extra_ttft.append(t_val)
        if rec["retry_itl"]:
            itl_samples.extend(rec["retry_itl"])
            cancel_extra_itl.extend(rec["retry_itl"])
        if rec["passed"]:
            cancel_ok_count += 1
        else:
            failures.append(
                f"wave 2 cancel probe #{rec['probe_index']} (room {rec['room']}) failed: "
                f"{rec.get('error') or 'cancel/retry failed'}"
            )

    w2_all_streams = w2_room_recs + w2_intruder_recs + w2_side_recs
    w2_summary = _summarize_concurrent_wave(
        w2_all_streams,
        cache_recs=w2_room_recs,
        extra_ttft=cancel_extra_ttft,
        extra_itl=cancel_extra_itl,
        extra_ok=cancel_ok_count,
        extra_total=len(w2_cancel_recs),
    )
    w2_rooms_ok = sum(1 for r in w2_room_recs if r["ok"])
    w2_intruders_ok = sum(1 for r in w2_intruder_recs if r["ok"])
    w2_sides_ok = sum(1 for r in w2_side_recs if r["ok"])
    w2_summary["rooms"] = {
        "ok_count": w2_rooms_ok,
        "total": len(w2_room_recs),
        "passed": w2_rooms_ok == len(w2_room_recs),
        "results": [_compact_stream_record("room", r["room"], r) for r in w2_room_recs],
    }
    w2_summary["cold_intruders"] = {
        "ok_count": w2_intruders_ok,
        "total": len(w2_intruder_recs),
        "passed": w2_intruders_ok == len(w2_intruder_recs),
        "results": [_compact_stream_record("index", r["index"], r) for r in w2_intruder_recs],
    }
    w2_summary["side_titles"] = {
        "ok_count": w2_sides_ok,
        "total": len(w2_side_recs),
        "passed": w2_sides_ok == len(w2_side_recs),
        "results": [_compact_stream_record("index", r["index"], r) for r in w2_side_recs],
    }
    w2_summary["cancel_retries"] = {
        "ok_count": cancel_ok_count,
        "total": len(w2_cancel_recs),
        "passed": cancel_ok_count == len(w2_cancel_recs),
        "results": [
            {
                "probe_index": r["probe_index"],
                "room": r["room"],
                "passed": r["passed"],
                "cancel_http_status": r["cancel_http_status"],
                "chunks_read": r["chunks_read"],
                "aborted": r["aborted"],
                "probe": r["probe"],
                "error": r["error"],
            }
            for r in w2_cancel_recs
        ],
    }
    waves["mixed_collision"] = w2_summary

    # Wave 3 (warm_resume): all rooms run Turn 3 concurrently to confirm shared-prefix retention.
    resume_barrier = threading.Barrier(concurrent_rooms)
    resume_prompts = {
        rid: (
            f"Concurrent room {rid} warm_resume turn 3: confirm shared codebase continuity and "
            "prior turn summary in two concise lines."
        )
        for rid in room_ids
    }

    def _run_resume_room(rid: str) -> dict[str, Any]:
        req_msgs = list(histories[rid]) + [{"role": "user", "content": resume_prompts[rid]}]
        try:
            resume_barrier.wait(timeout=min(30.0, timeout_s))
        except threading.BrokenBarrierError:
            pass
        try:
            res = stream_chat_completion_ux(
                base_url,
                model,
                req_msgs,
                max_tokens=max_tokens,
                chat_template_kwargs=room_chat_kwargs,
                reasoning_budget_tokens=think_budget_opt,
                api_key=api_key,
                timeout_s=timeout_s,
            )
            return {"ok": True, "room": rid, "res": res}
        except Exception as exc:
            return {
                "ok": False,
                "room": rid,
                "status_code": getattr(exc, "status_code", None),
                "error": str(exc)[:200],
            }

    resume_by_room: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_rooms) as pool:
        futs_w3 = {pool.submit(_run_resume_room, rid): rid for rid in room_ids}
        for fut in concurrent.futures.as_completed(futs_w3):
            rec = fut.result()
            resume_by_room[rec["room"]] = rec

    resume_recs = [resume_by_room[rid] for rid in room_ids]
    returning_visits = len(resume_recs)
    returning_cache_hits = 0
    for rec in resume_recs:
        rid = rec["room"]
        if rec["ok"]:
            res = rec["res"]
            warnings.extend(res["warnings"])
            ttft_samples.append(res["ttft_ms"])
            itl_samples.extend(res["itl_ms_list"])
            if _is_real_int(res.get("cached_tokens")) and int(res["cached_tokens"]) > 0:
                returning_cache_hits += 1
        else:
            failures.append(f"wave 3 warm_resume room {rid} failed: {rec['error']}")

    resume_summary = _summarize_concurrent_wave(resume_recs)
    resume_summary["results"] = [_compact_stream_record("room", r["room"], r) for r in resume_recs]
    waves["warm_resume"] = resume_summary

    samples.append(sample_resources(server_pid, gpu_index, "after"))
    return _finish_report(returning_visits, returning_cache_hits)


# ---------------------------------------------------------------------------
# Report aggregation, diffing & formatting
# ---------------------------------------------------------------------------


def aggregate_engine_summary(
    banner: dict[str, Any] | None,
    suite_results: dict[str, Any],
) -> dict[str, Any]:
    vram_experts = (banner or {}).get("vram_experts")
    total_experts = (banner or {}).get("total_experts")
    vram_gib = (banner or {}).get("vram_gib")
    pressure = 0
    ovf = 0
    serve_cnt = 0
    bdone_cnt = 0
    draft_acc = 0
    draft_tot = 0
    cow_ms_all: list[float] = []

    for sdata in suite_results.values():
        eng = (sdata or {}).get("engine") or {}
        if not isinstance(eng, dict):
            continue
        if eng.get("vram_experts") is not None:
            vram_experts = eng["vram_experts"]
            total_experts = eng.get("total_experts")
            vram_gib = eng.get("vram_gib")
        pressure += int(eng.get("host_ram_pressure_count", 0))
        ovf += int(eng.get("ovf_count", 0))
        serve_cnt += int(eng.get("serve_lines_count", 0))
        bdone_cnt += int(eng.get("bdone_count", 0))
        draft_acc += int(eng.get("draft_accepted_total", 0))
        draft_tot += int(eng.get("draft_offered_total", 0))
        for c in eng.get("cow_restores") or []:
            if _is_real_num(c.get("ms")):
                cow_ms_all.append(float(c["ms"]))

    return {
        "vram_experts": vram_experts,
        "total_experts": total_experts,
        "vram_gib": vram_gib,
        "host_ram_pressure_count": pressure,
        "ovf_count": ovf,
        "serve_lines_count": serve_cnt,
        "bdone_count": bdone_cnt,
        "cow_restore_count": len(cow_ms_all),
        "cow_restore_ms_avg": round(sum(cow_ms_all) / len(cow_ms_all), 2) if cow_ms_all else None,
        "draft_accepted_total": draft_acc,
        "draft_offered_total": draft_tot,
        "draft_accept_pct": round(100.0 * draft_acc / draft_tot, 1) if draft_tot > 0 else None,
    }


def build_headline(report: dict[str, Any]) -> dict[str, Any]:
    slo = report.get("slo") or {}
    res = report.get("resources") or {}
    conc = (report.get("suites") or {}).get("concurrent_agent_soak") or {}
    return {
        "thinking_tps_p10": slo.get("thinking_tps_p10"),
        "thinking_tps_p50": slo.get("thinking_tps_p50"),
        "answer_tps_p50": slo.get("answer_tps_p50"),
        "ttft_ms_p50": slo.get("ttft_ms_p50"),
        "ttft_ms_p90": slo.get("ttft_ms_p90"),
        "ttft_ms_p95": slo.get("ttft_ms_p95"),
        "itl_p50_ms": slo.get("itl_p50_ms"),
        "itl_p95_ms": slo.get("itl_p95_ms"),
        "itl_max_ms": slo.get("itl_max_ms"),
        "concurrent_agg_decode_tps": conc.get("agg_decode_tps") if isinstance(conc, dict) else None,
        "cached_tokens_hit_pct": slo.get("cached_tokens_hit_pct"),
        "draft_acc_pct": slo.get("draft_acc_pct"),
        "vision_ms_p50": slo.get("vision_ms_p50"),
        "restore_ms_p50": slo.get("restore_ms_p50"),
        "fd_delta": res.get("fd_delta"),
        "swap_delta_mib": res.get("swap_delta_mib", (report.get("system") or {}).get("swap_delta_mib")),
        "all_suites_pass": report.get("overall_status") == "PASS",
    }


# (key, label, unit, direction: higher|lower|lower_abs|bool, gating)
DIFF_METRICS: list[tuple[str, str, str, str, bool]] = [
    ("thinking_tps_p10", "Thinking TPS p10", "tok/s", "higher", True),
    ("thinking_tps_p50", "Thinking TPS p50", "tok/s", "higher", True),
    ("answer_tps_p50", "Answer TPS p50", "tok/s", "higher", True),
    ("ttft_ms_p50", "TTFT p50", "ms", "lower", False),
    ("ttft_ms_p90", "TTFT p90", "ms", "lower", True),
    ("ttft_ms_p95", "TTFT p95", "ms", "lower", True),
    ("itl_p50_ms", "ITL p50", "ms", "lower", False),
    ("itl_p95_ms", "ITL p95", "ms", "lower", True),
    ("itl_max_ms", "ITL max", "ms", "lower", True),
    ("concurrent_agg_decode_tps", "Concurrent agg decode", "tok/s", "higher", True),
    ("cached_tokens_hit_pct", "Cached tokens hit", "%", "higher", True),
    ("draft_acc_pct", "Draft acceptance", "%", "higher", True),
    ("vision_ms_p50", "Vision p50", "ms", "lower", False),
    ("restore_ms_p50", "Restore p50", "ms", "lower", False),
    ("fd_delta", "FD delta", "fds", "lower_abs", False),
    ("swap_delta_mib", "Swap delta", "MiB", "lower_abs", False),
    ("all_suites_pass", "All suites pass", "", "bool", True),
]


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    regression_pct: float = 5.0,
) -> dict[str, Any]:
    """Compare candidate agent-ux-gate report against baseline JSON."""
    bh = dict(baseline.get("headline") or build_headline(baseline))
    ch = dict(candidate.get("headline") or build_headline(candidate))
    rows: list[dict[str, Any]] = []
    regressions: list[str] = []

    for key, label, unit, direction, gating in DIFF_METRICS:
        bv = bh.get(key)
        cv = ch.get(key)
        if bv is None and cv is None:
            continue
        status = "SAME"
        delta_str = "n/a"
        delta_pct: float | None = None

        if direction == "bool":
            b_str = "PASS" if bv else ("FAIL" if bv is False else "n/a")
            c_str = "PASS" if cv else ("FAIL" if cv is False else "n/a")
            if bv is not None and cv is not None:
                if bv == cv:
                    status, delta_str = "SAME", "0"
                elif cv and not bv:
                    status, delta_str = "IMPROVED", "FAIL->PASS"
                else:
                    status, delta_str = "REGRESSED", "PASS->FAIL"
                    if gating:
                        regressions.append(f"{label}: PASS -> FAIL")
        elif direction == "lower_abs":
            if unit == "fds":
                b_str = f"{int(bv):+d} {unit}" if bv is not None else "n/a"
                c_str = f"{int(cv):+d} {unit}" if cv is not None else "n/a"
                if bv is not None and cv is not None:
                    diff_val = float(cv) - float(bv)
                    delta_str = f"{int(diff_val):+d} {unit}"
                    if diff_val < 0:
                        status = "IMPROVED"
                    elif diff_val > 0:
                        status = "REGRESSED"
            else:
                b_str = f"{float(bv):+.1f} {unit}" if bv is not None else "n/a"
                c_str = f"{float(cv):+.1f} {unit}" if cv is not None else "n/a"
                if bv is not None and cv is not None:
                    diff_val = float(cv) - float(bv)
                    delta_str = f"{diff_val:+.1f} {unit}"
                    if diff_val <= -64.0:
                        status = "IMPROVED"
                    elif diff_val >= 64.0:
                        status = "REGRESSED"
        else:
            b_str = f"{float(bv):.2f} {unit}".strip() if _is_real_num(bv) else "n/a"
            c_str = f"{float(cv):.2f} {unit}".strip() if _is_real_num(cv) else "n/a"
            if _is_real_num(bv) and _is_real_num(cv) and float(bv) > 0.0:
                delta_pct = (float(cv) - float(bv)) / float(bv) * 100.0
                delta_str = f"{delta_pct:+.1f}%"
                if direction == "higher":
                    if delta_pct > regression_pct:
                        status = "IMPROVED"
                    elif delta_pct < -regression_pct:
                        status = "REGRESSED"
                        if gating:
                            regressions.append(f"{label}: {float(bv):.2f} -> {float(cv):.2f} ({delta_pct:+.1f}%)")
                elif direction == "lower":
                    if delta_pct < -regression_pct:
                        status = "IMPROVED"
                    elif delta_pct > regression_pct:
                        status = "REGRESSED"
                        if gating:
                            regressions.append(f"{label}: {float(bv):.2f} -> {float(cv):.2f} ({delta_pct:+.1f}%)")

        rows.append({
            "key": key,
            "label": label,
            "baseline": b_str,
            "candidate": c_str,
            "delta": delta_str,
            "delta_pct": round(delta_pct, 2) if delta_pct is not None else None,
            "status": status,
        })

    return {
        "regression_pct": regression_pct,
        "has_regression": bool(regressions),
        "regressions": regressions,
        "rows": rows,
    }


def format_diff_table(diff: dict[str, Any], *, use_color: bool = False) -> str:
    def _badge(status: str) -> str:
        if not use_color:
            return status
        if status == "IMPROVED":
            return f"\033[32m{status}\033[0m"
        if status == "REGRESSED":
            return f"\033[31m{status}\033[0m"
        return f"\033[90m{status}\033[0m"

    lines = [
        f"### Agent UX Gate Diff (threshold: +/-{diff['regression_pct']:.1f}%)",
        "| Metric | Baseline | Candidate | Delta | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for r in diff["rows"]:
        lines.append(
            f"| {r['label']} | {r['baseline']} | {r['candidate']} | {r['delta']} | {_badge(r['status'])} |"
        )
    if diff["has_regression"]:
        lines.append("")
        lines.append("Regressions detected: " + "; ".join(diff["regressions"]))
    return "\n".join(lines)


def format_report_summary(report: dict[str, Any]) -> str:
    lines = [
        f"=== Agent UX Gate Summary (schema={report.get('schema')}, status={report.get('overall_status')}, "
        f"mode={report.get('mode')}) ===",
        f"Endpoint: {report.get('url')}  Model: {report.get('model')}  "
        f"Git: {report.get('git_sha') or 'unknown'}  Wall: {report['system']['total_wall_s']}s",
    ]
    for sname in report.get("suites_requested") or []:
        sdata = (report.get("suites") or {}).get(sname) or {}
        st = sdata.get("status", "UNKNOWN")
        detail = ""
        if st == "SKIPPED":
            detail = f" ({sdata.get('skip_reason', '')})"
        elif st == "FAIL":
            detail = f" ({'; '.join(sdata.get('failures') or [])})"
        lines.append(f"  [{sname:<21}] {st}{detail}")
    slo = report.get("slo") or {}
    lines.append(
        "SLO: "
        f"ttft p50/p90/p95={slo.get('ttft_ms_p50')}/{slo.get('ttft_ms_p90')}/{slo.get('ttft_ms_p95')} ms | "
        f"think p10/p50={slo.get('thinking_tps_p10')}/{slo.get('thinking_tps_p50')} tok/s | "
        f"itl p50/p95/max={slo.get('itl_p50_ms')}/{slo.get('itl_p95_ms')}/{slo.get('itl_max_ms')} ms | "
        f"cache_hit={slo.get('cached_tokens_hit_pct')}% | "
        f"draft_acc={slo.get('draft_acc_pct')}%"
    )
    fb = report.get("fallback_reasons") or {}
    nz = {k: v for k, v in fb.items() if v}
    lines.append(f"Fallbacks: {nz if nz else 'none'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration, dry-run & CLI
# ---------------------------------------------------------------------------


def parse_suites_arg(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(ALL_SUITES)
    chosen: list[str] = []
    for part in raw.split(","):
        s = part.strip().lower()
        if not s:
            continue
        if s == "all":
            for item in ALL_SUITES:
                if item not in chosen:
                    chosen.append(item)
            continue
        if s not in VALID_SUITES:
            raise ValueError(f"Unknown suite {s!r}; expected 'all' or subset of {','.join(VALID_SUITES)}")
        if s not in chosen:
            chosen.append(s)
    if not chosen:
        raise ValueError("At least one suite must be selected")
    # Ensure slo_audit observes all other requested suites.
    if "slo_audit" in chosen and chosen[-1] != "slo_audit":
        chosen.remove("slo_audit")
        chosen.append("slo_audit")
    return chosen


def build_dry_run_report(args: argparse.Namespace, suites: list[str]) -> dict[str, Any]:
    schedule: list[int] = []
    max_imgs = 0
    sample_pngs: list[dict[str, Any]] = []
    if "cua_multiturn_vision" in suites:
        png_cache = PngCache(size=args.cua_image_size)
        schedule = build_cua_image_schedule(args.cua_turns, args.cua_min_images, args.cua_max_images)
        max_imgs = max(schedule) if schedule else 0
        sample_pngs = [
            {
                "image_id": i,
                "size": args.cua_image_size,
                "bytes": len(png_cache.get_bytes(i)),
                "sha256_prefix": png_cache.get_sha256(i)[:16],
            }
            for i in range(min(max_imgs, 4))
        ]
    plan_suites: dict[str, Any] = {}
    for sname in suites:
        entry: dict[str, Any] = {"status": "SKIPPED", "skip_reason": "dry-run"}
        if sname == "realistic_sampling":
            entry["plan"] = {
                "sampling_turns": args.sampling_turns,
                "sampling_max_tokens": args.sampling_max_tokens,
                "cancel_after_chunks": args.cancel_after_chunks,
                "cancel_after_s": args.cancel_after_s,
                "cancel_settle_s": args.cancel_settle_s,
                "min_thinking_p10_tps": args.min_thinking_p10_tps,
                "min_draft_acc_pct": args.min_draft_acc_pct,
            }
        elif sname == "multiroom_soak":
            entry["plan"] = {
                "rooms": ["A", "B", "C"],
                "soak_prefix_tokens": args.soak_prefix_tokens,
                "soak_turns": args.soak_turns,
                "soak_max_tokens": args.soak_max_tokens,
                "soak_delta_tokens": args.soak_delta_tokens,
                "soak_thinking": args.soak_thinking,
                "max_itl_ms": args.max_itl_ms,
                "max_fd_delta": args.max_fd_delta,
                "max_rss_delta_mib": args.max_rss_delta_mib,
                "max_swap_delta_mib": args.max_swap_delta_mib,
                "max_vram_delta_mib": args.max_vram_delta_mib,
            }
        elif sname == "cua_multiturn_vision":
            entry["plan"] = {
                "cua_turns": args.cua_turns,
                "image_schedule": schedule,
                "cua_image_size": args.cua_image_size,
                "cua_max_tokens": args.cua_max_tokens,
                "cua_concurrent_bg": args.cua_concurrent_bg,
                "cua_bg_workers": args.cua_bg_workers,
                "max_vision_recompute": args.max_vision_recompute,
                "sample_pngs": sample_pngs,
                "distinct_images_total": max_imgs,
            }
        elif sname == "protocol_anthropic":
            entry["plan"] = {
                "protocol_prefix_tokens": args.protocol_prefix_tokens,
                "anthropic_max_tokens": args.anthropic_max_tokens,
            }
        elif sname == "protocol_responses":
            entry["plan"] = {
                "protocol_prefix_tokens": args.protocol_prefix_tokens,
                "responses_max_tokens": args.responses_max_tokens,
            }
        elif sname == "slo_audit":
            entry["plan"] = {
                "fail_on_fallback": _parse_fail_on_fallback(args.fail_on_fallback),
            }
        elif sname == "concurrent_agent_soak":
            entry["plan"] = {
                "concurrent_prefix_tokens": args.concurrent_prefix_tokens,
                "concurrent_rooms": args.concurrent_rooms,
                "concurrent_max_tokens": args.concurrent_max_tokens,
                "concurrent_thinking": args.concurrent_thinking,
                "concurrent_think_budget": args.concurrent_think_budget,
                "concurrent_cold_intruders": args.concurrent_cold_intruders,
                "concurrent_cancel_probes": args.concurrent_cancel_probes,
                "concurrent_max_itl_p95_ms": args.concurrent_max_itl_p95_ms,
                "concurrent_max_itl_max_ms": (
                    args.concurrent_max_itl_max_ms
                    if args.concurrent_max_itl_max_ms is not None
                    else args.max_itl_ms
                ),
                "waves": ["seed", "burst", "mixed_collision", "warm_resume"],
                "max_fd_delta": args.max_fd_delta,
                "max_rss_delta_mib": args.max_rss_delta_mib,
                "max_swap_delta_mib": args.max_swap_delta_mib,
                "max_vram_delta_mib": args.max_vram_delta_mib,
            }
        plan_suites[sname] = entry

    report: dict[str, Any] = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": get_git_sha(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "mode": "dry_run",
        "url": args.url,
        "model": args.model,
        "suites_requested": suites,
        "overall_status": "PASS",
        "failed_suites": [],
        "system": {
            "swap_before_mib": None,
            "swap_after_mib": None,
            "swap_delta_mib": None,
            "total_wall_s": 0.0,
        },
        "resources": summarize_resource_samples([]),
        "engine": aggregate_engine_summary(None, {}),
        "trace": None,
        "fallback_reasons": init_fallback_counts(),
        "slo": {
            "ttft_ms_p50": None,
            "ttft_ms_p90": None,
            "ttft_ms_p95": None,
            "vision_ms_total": 0.0,
            "vision_ms_p50": None,
            "vision_hit_total": 0,
            "vision_miss_total": 0,
            "vision_kv_skip_total": 0,
            "restore_ms_p50": None,
            "restore_ms_p90": None,
            "restore_count": 0,
            "thinking_tps_p10": None,
            "thinking_tps_p50": None,
            "answer_tps_p50": None,
            "itl_p50_ms": None,
            "itl_p90_ms": None,
            "itl_p95_ms": None,
            "itl_max_ms": None,
            "cached_tokens_hit_rate": None,
            "cached_tokens_hit_pct": None,
            "draft_acc_pct": None,
        },
        "suites": plan_suites,
    }
    report["headline"] = build_headline(report)
    return report


def run_gate(args: argparse.Namespace, suites: list[str]) -> dict[str, Any]:
    resolved_model = args.model or discover_model(args.url, api_key=args.api_key)
    engine_cursor = LogTailCursor(args.engine_log) if args.engine_log else None
    server_cursor = LogTailCursor(args.server_log) if args.server_log else None
    banner = engine_cursor.read_banner() if engine_cursor else None

    t0 = time.monotonic()
    swap_before = get_swap_used_mib()
    suite_results: dict[str, Any] = {}
    prior_trace_counts: dict[tuple[Any, ...], int] = {}
    all_trace_events: list[dict[str, Any]] = []
    trace_available = False
    raw_trace_by_suite: dict[str, list[dict[str, Any]]] = {}
    standalone_slo_audit = suites == ["slo_audit"]
    run_start_ms = int(time.time() * 1000)

    for idx, name in enumerate(suites, start=1):
        suite_t0_ms = int(time.time() * 1000)
        st0 = time.monotonic()
        print(f"[progress] [{idx}/{len(suites)}] starting suite: {name} ...", flush=True)

        if name == "realistic_sampling":
            suite_results[name] = run_suite_realistic_sampling(
                base_url=args.url,
                model=resolved_model,
                api_key=args.api_key,
                engine_cursor=engine_cursor,
                timeout_s=args.timeout,
                sampling_turns=args.sampling_turns,
                sampling_max_tokens=args.sampling_max_tokens,
                cancel_after_chunks=args.cancel_after_chunks,
                cancel_after_s=args.cancel_after_s,
                cancel_settle_s=args.cancel_settle_s,
                min_thinking_p10_tps=args.min_thinking_p10_tps,
                min_draft_acc_pct=args.min_draft_acc_pct,
            )
        elif name == "multiroom_soak":
            suite_results[name] = run_suite_multiroom_soak(
                base_url=args.url,
                model=resolved_model,
                api_key=args.api_key,
                engine_cursor=engine_cursor,
                server_cursor=server_cursor,
                server_pid=args.server_pid,
                gpu_index=args.gpu_index,
                timeout_s=args.timeout,
                prefix_tokens=args.soak_prefix_tokens,
                soak_turns=args.soak_turns,
                max_tokens=args.soak_max_tokens,
                delta_tokens=args.soak_delta_tokens,
                soak_thinking=args.soak_thinking,
                max_itl_ms=args.max_itl_ms,
                max_fd_delta=args.max_fd_delta,
                max_rss_delta_mib=args.max_rss_delta_mib,
                max_swap_delta_mib=args.max_swap_delta_mib,
                max_vram_delta_mib=args.max_vram_delta_mib,
            )
        elif name == "cua_multiturn_vision":
            suite_results[name] = run_suite_cua_multiturn_vision(
                base_url=args.url,
                model=resolved_model,
                api_key=args.api_key,
                engine_cursor=engine_cursor,
                server_cursor=server_cursor,
                timeout_s=args.timeout,
                cua_turns=args.cua_turns,
                cua_min_images=args.cua_min_images,
                cua_max_images=args.cua_max_images,
                cua_image_size=args.cua_image_size,
                cua_max_tokens=args.cua_max_tokens,
                cua_concurrent_bg=args.cua_concurrent_bg,
                cua_bg_workers=args.cua_bg_workers,
                max_vision_recompute=args.max_vision_recompute,
                trace_enabled=not args.no_trace,
            )
        elif name == "protocol_anthropic":
            suite_results[name] = run_suite_protocol_anthropic(
                base_url=args.url,
                model=resolved_model,
                api_key=args.api_key,
                timeout_s=args.timeout,
                protocol_prefix_tokens=args.protocol_prefix_tokens,
                anthropic_max_tokens=args.anthropic_max_tokens,
            )
        elif name == "protocol_responses":
            suite_results[name] = run_suite_protocol_responses(
                base_url=args.url,
                model=resolved_model,
                api_key=args.api_key,
                timeout_s=args.timeout,
                protocol_prefix_tokens=args.protocol_prefix_tokens,
                responses_max_tokens=args.responses_max_tokens,
            )
        elif name == "concurrent_agent_soak":
            suite_results[name] = run_suite_concurrent_agent_soak(
                base_url=args.url,
                model=resolved_model,
                api_key=args.api_key,
                engine_cursor=engine_cursor,
                server_cursor=server_cursor,
                server_pid=args.server_pid,
                gpu_index=args.gpu_index,
                timeout_s=args.timeout,
                prefix_tokens=args.concurrent_prefix_tokens,
                concurrent_rooms=args.concurrent_rooms,
                max_tokens=args.concurrent_max_tokens,
                concurrent_thinking=args.concurrent_thinking,
                concurrent_think_budget=args.concurrent_think_budget,
                cold_intruders=args.concurrent_cold_intruders,
                cancel_probes=args.concurrent_cancel_probes,
                cancel_after_chunks=args.cancel_after_chunks,
                cancel_after_s=args.cancel_after_s,
                cancel_settle_s=args.cancel_settle_s,
                max_itl_p95_ms=args.concurrent_max_itl_p95_ms,
                max_itl_max_ms=args.concurrent_max_itl_max_ms,
                max_itl_ms=args.max_itl_ms,
                max_fd_delta=args.max_fd_delta,
                max_rss_delta_mib=args.max_rss_delta_mib,
                max_swap_delta_mib=args.max_swap_delta_mib,
                max_vram_delta_mib=args.max_vram_delta_mib,
            )
        elif name == "slo_audit":
            if standalone_slo_audit and not args.no_trace:
                ok, tevs = _fetch_new_trace_events(
                    args.url,
                    api_key=args.api_key,
                    since_ms=0,
                    until_ms=int(time.time() * 1000) + 500,
                    prior_counts=prior_trace_counts,
                    trace_enabled=True,
                )
                if ok:
                    trace_available = True
                    raw_trace_by_suite[name] = tevs
                    all_trace_events.extend(tevs)
            suite_results[name] = run_suite_slo_audit(
                suite_results=suite_results,
                engine_cursor=engine_cursor,
                server_cursor=server_cursor,
                trace_events=all_trace_events,
                fail_on_fallback=args.fail_on_fallback,
                scan_from_zero=standalone_slo_audit,
            )

        suite_t1_ms = int(time.time() * 1000)
        if name != "slo_audit" and not args.no_trace:
            ok, tevs = _fetch_new_trace_events(
                args.url,
                api_key=args.api_key,
                since_ms=suite_t0_ms,
                until_ms=suite_t1_ms + 250,
                prior_counts=prior_trace_counts,
                trace_enabled=True,
            )
            if ok:
                trace_available = True
                raw_trace_by_suite[name] = tevs
                all_trace_events.extend(tevs)
        print(
            f"[progress] [{idx}/{len(suites)}] finished suite: {name} "
            f"status={suite_results[name]['status']} ({time.monotonic() - st0:.1f}s)",
            flush=True,
        )

    # Always compute aggregated SLO summary & fallback counts even if slo_audit was not explicitly selected.
    if "slo_audit" in suite_results:
        slo_summary = suite_results["slo_audit"]["slo"]
        fallback_reasons = suite_results["slo_audit"]["fallback_reasons"]
    else:
        if not args.no_trace and not trace_available:
            ok, tevs = _fetch_new_trace_events(
                args.url,
                api_key=args.api_key,
                since_ms=run_start_ms,
                until_ms=int(time.time() * 1000) + 250,
                prior_counts=prior_trace_counts,
                trace_enabled=True,
            )
            if ok:
                trace_available = True
                all_trace_events.extend(tevs)
        audit = run_suite_slo_audit(
            suite_results=suite_results,
            engine_cursor=engine_cursor,
            server_cursor=server_cursor,
            trace_events=all_trace_events,
            fail_on_fallback=None,
            scan_from_zero=False,
        )
        slo_summary = audit["slo"]
        fallback_reasons = audit["fallback_reasons"]

    # Prefer multiroom_soak resource series when available; fall back to concurrent_agent_soak if present.
    if "multiroom_soak" in suite_results and isinstance(suite_results["multiroom_soak"].get("resources"), dict):
        resources_summary = suite_results["multiroom_soak"]["resources"]
    elif (
        "concurrent_agent_soak" in suite_results
        and isinstance(suite_results["concurrent_agent_soak"].get("resources"), dict)
    ):
        resources_summary = suite_results["concurrent_agent_soak"]["resources"]
    else:
        resources_summary = summarize_resource_samples([])

    swap_after = get_swap_used_mib()
    total_wall_s = round(time.monotonic() - t0, 3)
    for sdata in suite_results.values():
        if isinstance(sdata, dict):
            for key in [k for k in sdata if k.startswith("_")]:
                sdata.pop(key, None)
    failed_suites = [s for s in suites if (suite_results.get(s) or {}).get("status") == "FAIL"]
    overall_status = "FAIL" if failed_suites else "PASS"

    report: dict[str, Any] = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": get_git_sha(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "mode": "attach",
        "url": args.url,
        "model": resolved_model,
        "suites_requested": suites,
        "overall_status": overall_status,
        "failed_suites": failed_suites,
        "system": {
            "swap_before_mib": round(swap_before, 1) if swap_before is not None else None,
            "swap_after_mib": round(swap_after, 1) if swap_after is not None else None,
            "swap_delta_mib": swap_delta(swap_before, swap_after),
            "total_wall_s": total_wall_s,
        },
        "resources": resources_summary,
        "engine": aggregate_engine_summary(banner, suite_results),
        "trace": {
            "available": trace_available,
            "event_count": len(all_trace_events),
        },
        "fallback_reasons": fallback_reasons,
        "slo": slo_summary,
        "suites": suite_results,
    }
    report["headline"] = build_headline(report)

    if args.save_trace:
        trace_path = Path(args.save_trace)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        capture = {
            "schema": "polystrata.trace.capture/v1",
            "timestamp_utc": report["timestamp_utc"],
            "url": args.url,
            "model": resolved_model,
            "event_count": len(all_trace_events),
            "suites": raw_trace_by_suite,
            "events": all_trace_events,
        }
        trace_path.write_text(json.dumps(capture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Attach-mode Agent UX, cache soak, vision replay, protocol, and SLO gate (stdlib only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    conn = p.add_argument_group("Connection & logs (attach mode)")
    conn.add_argument("--url", default=None, help="Running server base URL (required unless --dry-run or --diff-only)")
    conn.add_argument("--api-key", default=None, help="Optional API key (sent as Bearer and x-api-key for Anthropic)")
    conn.add_argument("--model", default=None, help="Model id (auto-discovered via GET /v1/models when omitted)")
    conn.add_argument("--engine-log", default=None, help="Optional engine log path for incremental parsing")
    conn.add_argument(
        "--server-log",
        default=None,
        help="Optional server stdout/stderr log path for [strata] slo: lines (defaults to scanning --engine-log if set)",
    )
    conn.add_argument("--server-pid", type=int, default=None, help="Optional server PID for FD and RSS sampling")
    conn.add_argument("--gpu-index", type=int, default=None, help="Optional GPU index passed to nvidia-smi -i")

    run = p.add_argument_group("Execution & reporting")
    run.add_argument(
        "--suites",
        default="all",
        help=(
            "Suites to run: 'all' (" + ",".join(ALL_SUITES) + ") or comma-separated subset of "
            + ",".join(VALID_SUITES)
            + " (may combine 'all' with opt-in suites)"
        ),
    )
    run.add_argument("--dry-run", action="store_true", help="Validate args/plan and PNG metadata without HTTP calls")
    run.add_argument("--save", default=None, help="Write structured agent-ux-gate.v1 JSON report to this path")
    run.add_argument("--compare", default=None, help="Baseline JSON report path for side-by-side diff table")
    run.add_argument(
        "--diff-only",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        default=None,
        help="Diff two saved JSON reports offline without running the gate",
    )
    run.add_argument("--regression-pct", type=float, default=5.0, help="Regression threshold pct (default: 5.0)")
    run.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 2 when --compare or --diff-only detects a gating regression",
    )
    run.add_argument("--no-trace", action="store_true", help="Skip GET /v1/trace queries")
    run.add_argument("--save-trace", default=None, help="Write fetched /v1/trace events JSON to this path")
    run.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout seconds (default: 300)")

    s1 = p.add_argument_group("Suite 1: realistic_sampling")
    s1.add_argument("--sampling-turns", type=int, default=3, help="Number of sampling turns (default: 3, min: 1)")
    s1.add_argument("--sampling-max-tokens", type=int, default=1024, help="Max tokens per sampling turn (default: 1024)")
    s1.add_argument("--cancel-after-chunks", type=int, default=3, help="SSE chunks before abrupt cancel (default: 3)")
    s1.add_argument("--cancel-after-s", type=float, default=15.0, help="Max seconds before abrupt cancel (default: 15)")
    s1.add_argument("--cancel-settle-s", type=float, default=0.2, help="Settle sleep after abrupt cancel (default: 0.2)")
    s1.add_argument("--min-thinking-p10-tps", type=float, default=None, help="Minimum thinking_tps_p10 gate")
    s1.add_argument("--min-draft-acc-pct", type=float, default=None, help="Minimum draft acceptance pct gate")

    s2 = p.add_argument_group("Suite 2: multiroom_soak")
    s2.add_argument("--soak-prefix-tokens", type=int, default=4096, help="Prefix tokens per room (default: 4096)")
    s2.add_argument("--soak-turns", type=int, default=30, help="Total cycling room turns (default: 30, min: 1)")
    s2.add_argument("--soak-max-tokens", type=int, default=96, help="Max tokens per soak turn (default: 96)")
    s2.add_argument("--soak-delta-tokens", type=int, default=128, help="Delta tokens on even visits (default: 128)")
    s2.add_argument("--soak-thinking", action="store_true", help="Enable thinking during multiroom_soak")
    s2.add_argument("--max-itl-ms", type=float, default=10000.0, help="Maximum ITL ceiling in ms (default: 10000)")
    s2.add_argument("--max-fd-delta", type=int, default=8, help="Maximum allowed open FD delta (default: 8)")
    s2.add_argument("--max-rss-delta-mib", type=float, default=None, help="Optional max RSS delta in MiB")
    s2.add_argument("--max-swap-delta-mib", type=float, default=None, help="Optional max swap delta in MiB")
    s2.add_argument("--max-vram-delta-mib", type=float, default=None, help="Optional max VRAM delta in MiB")

    s3 = p.add_argument_group("Suite 3: cua_multiturn_vision")
    s3.add_argument("--cua-turns", type=int, default=10, help="Number of CUA vision turns (default: 10, min: 1)")
    s3.add_argument("--cua-min-images", type=int, default=4, help="Starting images on turn 1 (default: 4, min: 1)")
    s3.add_argument("--cua-max-images", type=int, default=16, help="Max cumulative images (default: 16, min: 1)")
    s3.add_argument("--cua-image-size", type=int, default=128, help="PNG width/height in pixels (default: 128, min: 16)")
    s3.add_argument("--cua-max-tokens", type=int, default=96, help="Max tokens per CUA turn (default: 96)")
    s3.add_argument("--cua-concurrent-bg", action="store_true", help="Run concurrent text workers during CUA turns")
    s3.add_argument("--cua-bg-workers", type=int, default=1, help="Number of concurrent text workers (default: 1)")
    s3.add_argument("--max-vision-recompute", type=int, default=0, help="Max unexpected vision recomputes (default: 0)")

    s45 = p.add_argument_group("Suites 4 & 5: protocol_anthropic / protocol_responses")
    s45.add_argument(
        "--protocol-prefix-tokens",
        type=int,
        default=2048,
        help="Prefix tokens for Anthropic/Responses main turns (default: 2048)",
    )
    s45.add_argument(
        "--anthropic-max-tokens",
        type=int,
        default=32000,
        help="max_tokens for Anthropic main turns (default: 32000)",
    )
    s45.add_argument(
        "--responses-max-tokens",
        type=int,
        default=256,
        help="max_output_tokens for Responses main turns (default: 256)",
    )

    s6 = p.add_argument_group("Suite 6: slo_audit")
    s6.add_argument(
        "--fail-on-fallback",
        default=None,
        help="Comma-separated fallback reason names (or 'any') that fail slo_audit when count > 0",
    )

    s7 = p.add_argument_group("Suite 7 (opt-in): concurrent_agent_soak")
    s7.add_argument(
        "--concurrent-prefix-tokens",
        type=int,
        default=8192,
        help="Shared codebase prefix tokens for concurrent_agent_soak (default: 8192)",
    )
    s7.add_argument(
        "--concurrent-rooms",
        type=int,
        default=8,
        help="Number of concurrent rooms in concurrent_agent_soak (default: 8, min: 2)",
    )
    s7.add_argument(
        "--concurrent-max-tokens",
        type=int,
        default=128,
        help="Max tokens per concurrent room turn (default: 128, min: 16)",
    )
    s7.add_argument(
        "--concurrent-thinking",
        action="store_true",
        help="Enable thinking during concurrent_agent_soak room turns",
    )
    s7.add_argument(
        "--concurrent-think-budget",
        type=int,
        default=0,
        help="Optional reasoning_budget_tokens when > 0 during concurrent_agent_soak (default: 0)",
    )
    s7.add_argument(
        "--concurrent-cold-intruders",
        type=int,
        default=1,
        help="Cold-prefix intruder requests during Wave 2 mixed_collision (default: 1, min: 0)",
    )
    s7.add_argument(
        "--concurrent-cancel-probes",
        type=int,
        default=1,
        help="Abrupt mid-stream cancel + retry probes during Wave 2 mixed_collision (default: 1, min: 0)",
    )
    s7.add_argument(
        "--concurrent-max-itl-p95-ms",
        type=float,
        default=None,
        help="Optional ITL p95 ceiling in ms for concurrent_agent_soak",
    )
    s7.add_argument(
        "--concurrent-max-itl-max-ms",
        type=float,
        default=None,
        help="Optional ITL max ceiling in ms for concurrent_agent_soak (defaults to --max-itl-ms)",
    )
    return p


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[str]:
    try:
        suites = parse_suites_arg(args.suites)
    except ValueError as exc:
        parser.error(str(exc))

    checks = (
        ("--sampling-turns", args.sampling_turns, 1),
        ("--cancel-after-chunks", args.cancel_after_chunks, 1),
        ("--soak-turns", args.soak_turns, 1),
        ("--cua-turns", args.cua_turns, 1),
        ("--cua-min-images", args.cua_min_images, 1),
        ("--cua-max-images", args.cua_max_images, 1),
        ("--cua-image-size", args.cua_image_size, 16),
        ("--cua-bg-workers", args.cua_bg_workers, 1),
        ("--concurrent-prefix-tokens", args.concurrent_prefix_tokens, 1),
        ("--concurrent-rooms", args.concurrent_rooms, 2),
        ("--concurrent-max-tokens", args.concurrent_max_tokens, 16),
        ("--concurrent-think-budget", args.concurrent_think_budget, 0),
        ("--concurrent-cold-intruders", args.concurrent_cold_intruders, 0),
        ("--concurrent-cancel-probes", args.concurrent_cancel_probes, 0),
    )
    for flag, val, lo in checks:
        if val < lo:
            parser.error(f"{flag} must be >= {lo}, got {val}")
    if args.cua_min_images > args.cua_max_images:
        parser.error(
            f"--cua-min-images ({args.cua_min_images}) must be <= --cua-max-images ({args.cua_max_images})"
        )
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    if args.cancel_after_s <= 0:
        parser.error("--cancel-after-s must be > 0")
    if args.cancel_settle_s < 0:
        parser.error("--cancel-settle-s must be >= 0")
    if args.max_vision_recompute < 0:
        parser.error("--max-vision-recompute must be >= 0")
    if args.concurrent_max_itl_p95_ms is not None and (
        not math.isfinite(args.concurrent_max_itl_p95_ms) or args.concurrent_max_itl_p95_ms <= 0
    ):
        parser.error("--concurrent-max-itl-p95-ms must be a finite number > 0")
    if args.concurrent_max_itl_max_ms is not None and (
        not math.isfinite(args.concurrent_max_itl_max_ms) or args.concurrent_max_itl_max_ms <= 0
    ):
        parser.error("--concurrent-max-itl-max-ms must be a finite number > 0")
    return suites


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

    if args.diff_only:
        base_path, cand_path = Path(args.diff_only[0]), Path(args.diff_only[1])
        baseline = json.loads(base_path.read_text(encoding="utf-8"))
        candidate = json.loads(cand_path.read_text(encoding="utf-8"))
        diff = compare_reports(baseline, candidate, regression_pct=args.regression_pct)
        print(format_diff_table(diff, use_color=use_color))
        return 2 if (args.fail_on_regression and diff["has_regression"]) else 0

    suites = _validate_args(parser, args)

    if args.dry_run:
        report = build_dry_run_report(args, suites)
        if args.save:
            save_path = Path(args.save)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(format_report_summary(report))
        cua_plan = ((report.get("suites") or {}).get("cua_multiturn_vision") or {}).get("plan")
        if cua_plan:
            print(
                f"Dry-run plan: CUA schedule={cua_plan['image_schedule']} "
                f"distinct_pngs={cua_plan['distinct_images_total']} size={cua_plan['cua_image_size']}px"
            )
        conc_plan = ((report.get("suites") or {}).get("concurrent_agent_soak") or {}).get("plan")
        if conc_plan:
            print(
                f"Dry-run plan: concurrent_agent_soak rooms={conc_plan['concurrent_rooms']} "
                f"prefix={conc_plan['concurrent_prefix_tokens']} "
                f"max_tokens={conc_plan['concurrent_max_tokens']} "
                f"cold_intruders={conc_plan['concurrent_cold_intruders']} "
                f"cancel_probes={conc_plan['concurrent_cancel_probes']}"
            )
        return 0

    if not args.url:
        parser.error("--url is required unless --dry-run or --diff-only is specified.")

    report = run_gate(args, suites)
    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(format_report_summary(report))

    has_regression = False
    if args.compare:
        baseline = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        diff = compare_reports(baseline, report, regression_pct=args.regression_pct)
        has_regression = bool(diff["has_regression"])
        print()
        print(format_diff_table(diff, use_color=use_color))

    if report["overall_status"] == "FAIL":
        return 2
    if args.compare and args.fail_on_regression and has_regression:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

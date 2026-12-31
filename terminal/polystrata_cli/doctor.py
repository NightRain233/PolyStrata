"""Cross-platform environment diagnostics (`polystrata doctor`)."""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Mapping, Sequence

from strata_control import sysinfo
from strata_control.childenv import windows_no_window_kwargs

from .probe import ProbeError, ServerCapabilities, probe_server, resolve_server_target

_DEFAULT_CMD_TIMEOUT = 5.0
_DEFAULT_SERVER_TIMEOUT = 1.5
_CORE_PYTHON_DEPS: tuple[tuple[str, str], ...] = (
    ("jinja2", "jinja2"),
    ("yaml", "pyyaml"),
    ("regex", "regex"),
    ("psutil", "psutil"),
    ("requests", "requests"),
    ("numpy", "numpy"),
    ("PIL", "pillow"),
)
_OPTIONAL_TUI_DEPS: tuple[tuple[str, str], ...] = (("textual", "textual"),)
_LINUX_REQUIRED_LIBS: tuple[str, ...] = ("libatomic.so.1", "libgomp.so.1", "libstdc++.so.6")
_STATUS_BADGE = {"ok": "OK", "warn": "WARN", "fail": "FAIL", "info": "INFO"}


def _default_run_cmd(cmd: Sequence[str], timeout: float = _DEFAULT_CMD_TIMEOUT) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            **windows_no_window_kwargs(),
        )
        return int(proc.returncode), proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, "", str(exc)


def _default_read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _default_read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _default_glob_paths(base: Path, pattern: str) -> list[Path]:
    try:
        if not base.is_dir():
            return []
        return sorted(base.glob(pattern))
    except OSError:
        return []


def _default_psutil_vmem() -> tuple[int, int] | None:
    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except Exception:
        return None


def _default_windows_memory() -> tuple[int, int] | None:
    if os.name != "nt":
        return None
    try:

        class _MEMORYSTATUSEX(ctypes.Structure):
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

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not k32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
    except Exception:
        return None


@dataclass
class DoctorEnv:
    """Injectable host environment probes for `polystrata doctor`."""

    os_name: Callable[[], str] = sysinfo.system
    os_release: Callable[[], str] = sysinfo.release
    os_version: Callable[[], str] = sysinfo.version
    machine: Callable[[], str] = sysinfo.machine
    processor: Callable[[], str] = sysinfo.processor
    python_version: Callable[[], str] = lambda: sys.version.split()[0]
    cpu_count: Callable[[], int | None] = os.cpu_count
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)
    run_cmd: Callable[[Sequence[str], float], tuple[int, str, str]] = _default_run_cmd
    which: Callable[[str], str | None] = shutil.which
    read_text: Callable[[Path], str | None] = _default_read_text
    read_bytes: Callable[[Path], bytes | None] = _default_read_bytes
    path_exists: Callable[[Path], bool] = lambda p: p.exists()
    is_file: Callable[[Path], bool] = lambda p: p.is_file()
    is_dir: Callable[[Path], bool] = lambda p: p.is_dir()
    access: Callable[[Path, int], bool] = lambda p, mode: os.access(p, mode)
    glob_paths: Callable[[Path, str], list[Path]] = _default_glob_paths
    find_spec: Callable[[str], Any] = importlib.util.find_spec
    psutil_vmem: Callable[[], tuple[int, int] | None] = _default_psutil_vmem
    windows_memory: Callable[[], tuple[int, int] | None] = _default_windows_memory
    probe_fn: Callable[..., ServerCapabilities] = probe_server
    search_roots: list[Path] | None = None
    home: Path | None = None


@dataclass
class CheckResult:
    """One structured diagnostic check produced by `polystrata doctor`."""

    name: str
    status: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    remediations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
            "details": dict(self.details),
            "remediations": list(self.remediations),
        }


@dataclass
class DoctorReport:
    """Aggregate report returned by :func:`run_doctor`."""

    schema_version: int
    ok: bool
    platform: dict[str, str]
    summary: dict[str, int]
    checks: list[CheckResult]
    remediations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "ok": self.ok,
            "platform": dict(self.platform),
            "summary": dict(self.summary),
            "checks": [c.to_dict() for c in self.checks],
            "remediations": list(self.remediations),
        }


def _gib(num_bytes: int | None) -> float | None:
    if num_bytes is None or num_bytes < 0:
        return None
    return round(num_bytes / (1024**3), 2)


def _probe_macos_memory(env: DoctorEnv) -> tuple[int | None, int | None]:
    total_bytes: int | None = None
    avail_bytes: int | None = None
    rc, out, _ = env.run_cmd(["sysctl", "-n", "hw.memsize"], _DEFAULT_CMD_TIMEOUT)
    if rc == 0:
        try:
            total_bytes = int(out.strip())
        except ValueError:
            total_bytes = None
    rc_vm, vm_out, _ = env.run_cmd(["vm_stat"], _DEFAULT_CMD_TIMEOUT)
    if rc_vm == 0 and vm_out:
        m_page = re.search(r"page size of (\d+) bytes", vm_out)
        page_size = int(m_page.group(1)) if m_page else 4096
        pages = 0
        for label in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", vm_out)
            if m:
                pages += int(m.group(1))
        if pages > 0:
            avail_bytes = pages * page_size
    return total_bytes, avail_bytes


def _probe_linux_memory(env: DoctorEnv) -> tuple[int | None, int | None]:
    text = env.read_text(Path("/proc/meminfo"))
    if not text:
        return None, None
    vals: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_()]+):\s+(\d+)\s*kB", line)
        if m:
            vals[m.group(1)] = int(m.group(2)) * 1024
    total = vals.get("MemTotal")
    avail = vals.get("MemAvailable", vals.get("MemFree"))
    return total, avail


def _probe_memory(os_lower: str, env: DoctorEnv) -> tuple[int | None, int | None]:
    vmem = env.psutil_vmem()
    if vmem is not None:
        return vmem[0], vmem[1]
    if os_lower == "darwin":
        return _probe_macos_memory(env)
    if os_lower == "linux":
        return _probe_linux_memory(env)
    if os_lower == "windows":
        wmem = env.windows_memory()
        if wmem is not None:
            return wmem[0], wmem[1]
    return None, None


def _check_system(env: DoctorEnv) -> tuple[CheckResult, dict[str, str]]:
    os_name = env.os_name() or "Unknown"
    os_rel = env.os_release() or ""
    os_ver = env.os_version() or ""
    arch = env.machine() or "unknown"
    py_ver = env.python_version() or ""
    plat = {
        "system": os_name,
        "release": os_rel,
        "version": os_ver,
        "machine": arch,
        "python": py_ver,
    }
    os_low = os_name.lower()
    arch_low = arch.lower()

    if os_low == "darwin" and arch_low not in ("arm64", "aarch64"):
        return (
            CheckResult(
                name="system",
                status="fail",
                summary=f"macOS {os_rel} ({arch}) is unsupported — Apple Silicon (arm64) is required",
                details=plat,
                remediations=["PolyStrata on macOS requires an Apple Silicon Mac (M1 or newer) with Metal."],
            ),
            plat,
        )
    if os_low == "windows" and arch_low in ("arm64", "aarch64"):
        return (
            CheckResult(
                name="system",
                status="warn",
                summary=f"Windows {os_rel} ({arch}) — Windows ARM64 has limited GPU backend support",
                details=plat,
                remediations=[
                    "Windows ARM64 is experimental; Windows x86_64 with an NVIDIA or AMD GPU is recommended."
                ],
            ),
            plat,
        )
    return (
        CheckResult(
            name="system",
            status="ok",
            summary=f"{os_name} {os_rel} ({arch}), Python {py_ver}".strip(),
            details=plat,
        ),
        plat,
    )


def _check_cpu_memory(os_lower: str, env: DoctorEnv) -> tuple[CheckResult, float | None]:
    cores = env.cpu_count() or 0
    proc_name = (env.processor() or "").strip()
    if not proc_name and os_lower == "darwin":
        rc, out, _ = env.run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], _DEFAULT_CMD_TIMEOUT)
        if rc == 0:
            proc_name = out.strip()
    if not proc_name and os_lower == "linux":
        cpuinfo = env.read_text(Path("/proc/cpuinfo")) or ""
        m = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
        if m:
            proc_name = m.group(1).strip()

    total_b, avail_b = _probe_memory(os_lower, env)
    total_gib = _gib(total_b)
    avail_gib = _gib(avail_b)
    details = {
        "logical_cores": cores,
        "processor": proc_name or "unknown",
        "memory_total_gib": total_gib,
        "memory_available_gib": avail_gib,
    }

    rems: list[str] = []
    if total_gib is None:
        status = "warn"
        summary = f"{cores} logical CPUs ({proc_name or 'unknown'}), system RAM could not be detected"
        rems.append("Install `psutil` (`pip install psutil`) for reliable memory detection.")
    elif total_gib < 8.0:
        status = "warn"
        summary = f"{cores} logical CPUs, {total_gib} GiB RAM ({avail_gib} GiB available) — low memory"
        rems.append(
            "At least 8 GiB system RAM is recommended for running local models (16+ GiB for larger MoE models)."
        )
    else:
        avail_txt = f", {avail_gib} GiB available" if avail_gib is not None else ""
        cpu_txt = f" ({proc_name})" if proc_name else ""
        summary = f"{cores} logical CPUs{cpu_txt}, {total_gib} GiB RAM{avail_txt}"
        status = "ok"
    return CheckResult(name="cpu_memory", status=status, summary=summary, details=details, remediations=rems), total_gib


def _decode_kfd_gfx(raw_version: int) -> str | None:
    if raw_version <= 0:
        return None
    major = raw_version // 10000
    minor = (raw_version // 100) % 100
    stepping = raw_version % 100
    if major <= 0:
        return None
    return f"gfx{major}{minor:x}{stepping:x}"


def _expand_with_subdirs(dirs: Sequence[Path], env: DoctorEnv) -> list[Path]:
    expanded: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if p not in seen:
            seen.add(p)
            expanded.append(p)

    for base in dirs:
        _add(base)
        for sub in env.glob_paths(base, "*"):
            if env.is_dir(sub):
                _add(sub)
    return expanded


_LINUX_CUDA_LIB_RE = re.compile(r"^lib(cublas|cublasLt|cudart)\.so\.(\d+)$")
_WIN_CUDA_LIB_RE = re.compile(r"^(cublas64|cublaslt64|cudart64)_(\d+)\.dll$", re.IGNORECASE)
_LINUX_CUBLAS_VER_RE = re.compile(r"(?<![A-Za-z0-9_.-])(libcublas\.so\.\d+)(?![A-Za-z0-9_.-])")
_WIN_CUBLAS_VER_RE = re.compile(r"^cublas64_\d+\.dll$", re.IGNORECASE)
_WIN_ABS_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
_MAX_BINARY_HEADER_READ = 65536
_MAX_BINARY_CSTR_LEN = 512


def _read_exact_at(fh: BinaryIO, offset: int, length: int, file_size: int) -> bytes | None:
    if offset < 0 or length < 0 or length > _MAX_BINARY_HEADER_READ or offset + length > file_size:
        return None
    try:
        fh.seek(offset)
        chunk = fh.read(length)
    except OSError:
        return None
    return chunk if len(chunk) == length else None


def _read_cstr_at(fh: BinaryIO, offset: int, limit_end: int) -> str | None:
    if offset < 0 or offset >= limit_end:
        return None
    to_read = min(_MAX_BINARY_CSTR_LEN, limit_end - offset)
    try:
        fh.seek(offset)
        chunk = fh.read(to_read)
    except OSError:
        return None
    nul = chunk.find(b"\0")
    if nul == -1:
        return None
    return chunk[:nul].decode("ascii", "replace")


def _elf_needed_from_stream(fh: BinaryIO, file_size: int) -> list[str]:
    """Bounded seek-based ELF DT_NEEDED parser (<64 KiB peak RAM; zero external imports)."""
    ehdr = _read_exact_at(fh, 0, 64, file_size)
    if ehdr is None or ehdr[:4] != b"\x7fELF":
        return []
    ei_class = ehdr[4]
    ei_data = ehdr[5]
    if ei_class not in (1, 2) or ei_data not in (1, 2):
        return []
    is64 = ei_class == 2
    le = "<" if ei_data == 1 else ">"
    try:
        if is64:
            (shoff,) = struct.unpack_from(le + "Q", ehdr, 0x28)
            shentsize, shnum = struct.unpack_from(le + "HH", ehdr, 0x3A)
        else:
            (shoff,) = struct.unpack_from(le + "I", ehdr, 0x20)
            shentsize, shnum = struct.unpack_from(le + "HH", ehdr, 0x2E)
    except struct.error:
        return []
    min_sh = 64 if is64 else 40
    if shoff == 0 or shnum == 0 or shnum > 4096 or shentsize < min_sh or shentsize > 1024:
        return []
    if shoff + shnum * shentsize > file_size:
        return []

    out: list[str] = []
    step = 16 if is64 else 8
    for i in range(shnum):
        sh = _read_exact_at(fh, shoff + i * shentsize, min_sh, file_size)
        if sh is None:
            continue
        try:
            (stype,) = struct.unpack_from(le + "I", sh, 4)
            if stype != 6:  # SHT_DYNAMIC
                continue
            if is64:
                offset, size, link = struct.unpack_from(le + "QQI", sh, 0x18)
            else:
                offset, size, link = struct.unpack_from(le + "III", sh, 0x10)
            if link >= shnum or offset + size > file_size:
                continue
            str_sh = _read_exact_at(fh, shoff + link * shentsize, min_sh, file_size)
            if str_sh is None:
                continue
            if is64:
                stroff, strsize = struct.unpack_from(le + "QQ", str_sh, 0x18)
            else:
                stroff, strsize = struct.unpack_from(le + "II", str_sh, 0x10)
            if stroff + strsize > file_size:
                continue
            max_entries = min(size // step, 4096)
            dyn_bytes = _read_exact_at(fh, offset, max_entries * step, file_size)
            if dyn_bytes is None:
                continue
            for pos in range(0, len(dyn_bytes) - step + 1, step):
                tag, val = struct.unpack_from(le + ("qQ" if is64 else "iI"), dyn_bytes, pos)
                if tag == 0:
                    break
                if tag == 1:  # DT_NEEDED
                    nm = _read_cstr_at(fh, stroff + val, stroff + strsize)
                    if nm:
                        out.append(nm)
        except struct.error:
            continue
    return out


def _elf_needed_from_bytes(data: bytes) -> list[str]:
    """Convenience wrapper around :func:`_elf_needed_from_stream` for in-memory bytes."""
    return _elf_needed_from_stream(io.BytesIO(data), len(data))


def _pe_imports_from_stream(fh: BinaryIO, file_size: int) -> list[str]:
    """Bounded seek-based PE import + delay-load DLL parser (<64 KiB peak RAM)."""
    dos = _read_exact_at(fh, 0, 64, file_size)
    if dos is None or dos[:2] != b"MZ":
        return []
    try:
        (pe,) = struct.unpack_from("<I", dos, 0x3C)
        coff = _read_exact_at(fh, pe, 24, file_size)
        if coff is None or coff[:4] != b"PE\0\0":
            return []
        (nsec,) = struct.unpack_from("<H", coff, 6)
        (opt_size,) = struct.unpack_from("<H", coff, 20)
        opt = pe + 24
        if nsec == 0 or nsec > 4096 or opt_size < 112 or opt_size > 4096:
            return []
        if opt + opt_size + nsec * 40 > file_size:
            return []
        opt_bytes = _read_exact_at(fh, opt, opt_size, file_size)
        if opt_bytes is None:
            return []
        (magic,) = struct.unpack_from("<H", opt_bytes, 0)
        if magic not in (0x10B, 0x20B):
            return []
        dd_rel = 112 if magic == 0x20B else 96
        sec_base = opt + opt_size
        sections: list[tuple[int, int, int]] = []
        # Read section headers in bounded <=64 KiB chunks.
        sec_idx = 0
        while sec_idx < nsec:
            batch = min(nsec - sec_idx, _MAX_BINARY_HEADER_READ // 40)
            sec_chunk = _read_exact_at(fh, sec_base + sec_idx * 40, batch * 40, file_size)
            if sec_chunk is None:
                return []
            for j in range(batch):
                vsize, va, rsize, raw = struct.unpack_from("<IIII", sec_chunk, j * 40 + 8)
                sections.append((va, max(vsize, rsize), raw))
            sec_idx += batch
    except struct.error:
        return []

    def off(rva: int) -> int | None:
        for va, size, raw in sections:
            if va <= rva < va + size:
                pos = raw + rva - va
                return pos if 0 <= pos < file_size else None
        return None

    names: list[str] = []
    # Main Import Table (isolated from delay-load parsing below).
    try:
        if dd_rel + 16 <= opt_size:
            imp_rva, imp_size = struct.unpack_from("<II", opt_bytes, dd_rel + 8)
            if imp_rva and imp_size:
                o = off(imp_rva)
                if o is not None:
                    for _ in range(4096):
                        desc = _read_exact_at(fh, o, 20, file_size)
                        if desc is None:
                            break
                        _, _, _, name_rva, _ = struct.unpack_from("<IIIII", desc, 0)
                        if not name_rva:
                            break
                        name_off = off(name_rva)
                        if name_off is not None:
                            nm = _read_cstr_at(fh, name_off, file_size)
                            if nm:
                                names.append(nm)
                        o += 20
    except (OSError, struct.error, ValueError):
        pass

    # Delay-Load Import Table: errors here MUST NEVER discard already-parsed main imports.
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


def _pe_imports_from_bytes(data: bytes) -> list[str]:
    """Convenience wrapper around :func:`_pe_imports_from_stream` for in-memory bytes."""
    return _pe_imports_from_stream(io.BytesIO(data), len(data))


def _read_engine_imports(os_lower: str, engine_bin: Path, env: DoctorEnv) -> list[str]:
    """Read ELF/PE imports from `engine_bin` via bounded seek I/O (or injected mock `read_bytes`)."""
    if env.read_bytes is _default_read_bytes:
        try:
            file_size = int(engine_bin.stat().st_size)
            with engine_bin.open("rb") as fh:
                if os_lower == "linux":
                    return _elf_needed_from_stream(fh, file_size)
                if os_lower == "windows":
                    return _pe_imports_from_stream(fh, file_size)
        except OSError:
            return []
        return []
    raw_bytes = env.read_bytes(engine_bin)
    if not raw_bytes:
        return []
    if os_lower == "linux":
        return _elf_needed_from_bytes(raw_bytes)
    if os_lower == "windows":
        return _pe_imports_from_bytes(raw_bytes)
    return []


def _parse_cuda_major(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    m = re.match(r"^\s*(\d+)(?:\.\d+)*\s*$", str(value))
    if not m:
        return None
    num = int(m.group(1))
    return num if num > 0 else None


def _resolve_build_lib_dirs(eng_dir: Path, raw_ldirs: Any) -> list[Path]:
    """Resolve BUILD.json `lib_dirs` entries, preserving absolute paths and containing relative paths under `eng_dir`."""
    if not isinstance(raw_ldirs, list):
        return []
    resolved: list[Path] = []
    for item in raw_ldirs:
        raw = str(item).strip()
        if not raw:
            continue
        p = Path(raw)
        if p.is_absolute() or raw.startswith("/") or bool(_WIN_ABS_PATH_RE.match(raw)):
            resolved.append(p)
            continue
        cleaned = raw.strip("/\\").replace("\\", "/")
        parts = [seg for seg in cleaned.split("/") if seg and seg != "."]
        if not parts or ".." in parts:
            continue
        resolved.append(eng_dir.joinpath(*parts))
    return resolved


def _inspect_engine_cuda_requirements(
    os_lower: str,
    engine_bin: Path | None,
    engine_dir: Path | None,
    env: DoctorEnv,
) -> tuple[str | None, int | None, list[str], list[Path]]:
    """Inspect engine ELF/PE imports (falling back to engine/BUILD.json) for required CUDA major/libs."""
    eng_dir = engine_dir if engine_dir is not None else (engine_bin.parent if engine_bin is not None else None)
    build_lib_dirs: list[Path] = []
    build_cuda_major: int | None = None

    if eng_dir is not None:
        raw_bj = env.read_text(eng_dir / "BUILD.json")
        if raw_bj:
            try:
                bj = json.loads(raw_bj)
            except ValueError:
                bj = None
            if isinstance(bj, dict):
                build_lib_dirs = _resolve_build_lib_dirs(eng_dir, bj.get("lib_dirs"))
                backend_val = str(bj.get("backend") or "").strip().lower()
                if backend_val in ("", "cuda"):
                    for key in ("cuda", "toolkit"):
                        maj = _parse_cuda_major(bj.get(key))
                        if maj is not None:
                            build_cuda_major = maj
                            break

    imported_cuda_libs: list[str] = []
    imported_cublas: str | None = None
    imported_major: int | None = None

    if engine_bin is not None:
        imported = _read_engine_imports(os_lower, engine_bin, env)
        if os_lower == "linux":
            seen: set[str] = set()
            for name in imported:
                m = _LINUX_CUDA_LIB_RE.match(name)
                if not m:
                    continue
                if name not in seen:
                    seen.add(name)
                    imported_cuda_libs.append(name)
                maj = int(m.group(2))
                if m.group(1) == "cublas" and imported_cublas is None:
                    imported_cublas = name
                    imported_major = maj
                elif imported_major is None:
                    imported_major = maj
        elif os_lower == "windows":
            seen_low: set[str] = set()
            for name in imported:
                m = _WIN_CUDA_LIB_RE.match(name)
                if not m:
                    continue
                low = name.lower()
                if low not in seen_low:
                    seen_low.add(low)
                    imported_cuda_libs.append(name)
                maj = int(m.group(2))
                if m.group(1).lower() == "cublas64" and imported_cublas is None:
                    imported_cublas = name
                    imported_major = maj
                elif imported_major is None:
                    imported_major = maj

    if imported_cuda_libs:
        required_major = imported_major
        if imported_cublas is not None:
            required_cublas = imported_cublas
        elif required_major is not None:
            required_cublas = (
                f"cublas64_{required_major}.dll" if os_lower == "windows" else f"libcublas.so.{required_major}"
            )
        else:
            required_cublas = None
        return required_cublas, required_major, imported_cuda_libs, build_lib_dirs

    if build_cuda_major is not None:
        required_cublas = (
            f"cublas64_{build_cuda_major}.dll" if os_lower == "windows" else f"libcublas.so.{build_cuda_major}"
        )
        return required_cublas, build_cuda_major, [required_cublas], build_lib_dirs

    return None, None, [], build_lib_dirs


def _probe_cublas_runtime(
    os_lower: str,
    env: DoctorEnv,
    search_roots: list[Path],
    engine_dir: Path | None = None,
    engine_bin: Path | None = None,
) -> dict[str, Any]:
    required_cublas, required_major, required_cuda_libs, build_lib_dirs = _inspect_engine_cuda_requirements(
        os_lower, engine_bin, engine_dir, env
    )
    eng_dir = engine_dir if engine_dir is not None else (engine_bin.parent if engine_bin is not None else None)

    extra_roots: list[Path] = []
    if eng_dir is not None:
        extra_roots.append(eng_dir)
    extra_roots.extend(build_lib_dirs)
    env_eng = (env.environ.get("POLYSTRATA_ENGINE_DIR") or "").strip()
    if env_eng:
        extra_roots.append(Path(env_eng).expanduser())
    env_bundle = (env.environ.get("POLYSTRATA_BUNDLE_ROOT") or "").strip()
    if env_bundle:
        extra_roots.append(Path(env_bundle).expanduser() / "engine")
    extra_roots.extend(_expand_with_subdirs(search_roots, env))

    found_versions: list[str] = []
    seen_versions: set[str] = set()

    def _record_ver(name: str) -> None:
        key = name.lower() if os_lower == "windows" else name
        if key not in seen_versions:
            seen_versions.add(key)
            found_versions.append(name)

    if os_lower == "linux":
        rc, ld_out, _ = env.run_cmd(["ldconfig", "-p"], _DEFAULT_CMD_TIMEOUT)
        ld_text = ld_out if rc == 0 else ""
        for hit in _LINUX_CUBLAS_VER_RE.findall(ld_text):
            _record_ver(hit)

        lib_dirs: list[Path] = list(extra_roots)
        if required_major is not None:
            lib_dirs.append(Path(f"/usr/local/cuda-{required_major}/lib64"))
            for cand_cuda in env.glob_paths(Path("/usr/local"), f"cuda-{required_major}*"):
                lib_dirs.append(cand_cuda / "lib64")
        lib_dirs.extend(
            [
                Path("/usr/local/cuda/lib64"),
                Path("/usr/lib/x86_64-linux-gnu"),
                Path("/usr/lib/aarch64-linux-gnu"),
                Path("/usr/lib64"),
            ]
        )
        cuda_path = env.environ.get("CUDA_PATH", "").strip()
        if cuda_path:
            lib_dirs.append(Path(cuda_path) / "lib64")
        for seg in env.environ.get("LD_LIBRARY_PATH", "").split(":"):
            if seg.strip():
                lib_dirs.append(Path(seg.strip()))

        dedup_dirs: list[Path] = []
        seen_dirs: set[Path] = set()
        for d in lib_dirs:
            if d not in seen_dirs:
                seen_dirs.add(d)
                dedup_dirs.append(d)

        dir_cublas_hits: list[Path] = []
        for base in dedup_dirs:
            for p in env.glob_paths(base, "libcublas.so*"):
                dir_cublas_hits.append(p)
                if _LINUX_CUBLAS_VER_RE.fullmatch(p.name):
                    _record_ver(p.name)

        def _linux_has_soname(soname: str) -> bool:
            if ld_text and re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(soname)}(?![A-Za-z0-9_.-])", ld_text):
                return True
            if soname.startswith("libcublas.so") and any(p.name == soname for p in dir_cublas_hits):
                return True
            stem_pat = soname.split(".so", 1)[0] + ".so*"
            for base in dedup_dirs:
                cand = base / soname
                if env.is_file(cand) or env.path_exists(cand):
                    return True
                if not soname.startswith("libcublas.so"):
                    if any(p.name == soname for p in env.glob_paths(base, stem_pat)):
                        return True
            return False

        if required_cublas is not None:
            cublas_ok = _linux_has_soname(required_cublas)
            missing_libs = [lib for lib in required_cuda_libs if not _linux_has_soname(lib)]
        else:
            cublas_ok = (rc == 0 and "libcublas.so" in ld_text) or bool(dir_cublas_hits)
            missing_libs = []

        return {
            "cublas_found": cublas_ok,
            "cublas_required": required_cublas,
            "cublas_cuda_major": required_major,
            "cublas_found_versions": sorted(found_versions),
            "missing_cuda_libs": missing_libs,
        }

    if os_lower == "windows":
        dll_dirs: list[Path] = list(extra_roots)
        if required_major is not None:
            ver_pat = re.compile(rf"^CUDA_PATH_V{required_major}(?:_.*)?$", re.IGNORECASE)
            for key in sorted(env.environ):
                if ver_pat.match(key):
                    ver_cuda = (env.environ.get(key) or "").strip()
                    if ver_cuda:
                        dll_dirs.extend([Path(ver_cuda) / "bin" / "x64", Path(ver_cuda) / "bin"])
        cuda_path = env.environ.get("CUDA_PATH", "").strip()
        if cuda_path:
            dll_dirs.extend([Path(cuda_path) / "bin" / "x64", Path(cuda_path) / "bin"])
        for seg in env.environ.get("PATH", "").split(";"):
            if seg.strip():
                dll_dirs.append(Path(seg.strip()))

        dedup_dirs = []
        seen_dirs = set()
        for d in dll_dirs:
            if d not in seen_dirs:
                seen_dirs.add(d)
                dedup_dirs.append(d)

        dir_cublas_hits = []
        for base in dedup_dirs:
            for p in env.glob_paths(base, "cublas64_*.dll"):
                dir_cublas_hits.append(p)
                if _WIN_CUBLAS_VER_RE.match(p.name):
                    _record_ver(p.name)

        def _win_has_dll(dll_name: str) -> bool:
            target_low = dll_name.lower()
            if target_low.startswith("cublas64_") and any(p.name.lower() == target_low for p in dir_cublas_hits):
                return True
            if target_low.startswith("cublaslt64_"):
                glob_pat = "cublasLt64_*.dll"
            elif target_low.startswith("cudart64_"):
                glob_pat = "cudart64_*.dll"
            else:
                glob_pat = "cublas64_*.dll"
            for base in dedup_dirs:
                cand = base / dll_name
                if env.is_file(cand) or env.path_exists(cand):
                    return True
                if not target_low.startswith("cublas64_"):
                    if any(p.name.lower() == target_low for p in env.glob_paths(base, glob_pat)):
                        return True
            return False

        if required_cublas is not None:
            cublas_ok = _win_has_dll(required_cublas)
            missing_libs = [lib for lib in required_cuda_libs if not _win_has_dll(lib)]
        else:
            cublas_ok = bool(dir_cublas_hits)
            missing_libs = []

        return {
            "cublas_found": cublas_ok,
            "cublas_required": required_cublas,
            "cublas_cuda_major": required_major,
            "cublas_found_versions": sorted(found_versions, key=str.lower),
            "missing_cuda_libs": missing_libs,
        }

    return {
        "cublas_found": False,
        "cublas_required": required_cublas,
        "cublas_cuda_major": required_major,
        "cublas_found_versions": [],
        "missing_cuda_libs": [],
    }


def _detect_cublas(
    os_lower: str,
    env: DoctorEnv,
    search_roots: list[Path],
    engine_dir: Path | None = None,
    engine_bin: Path | None = None,
) -> bool:
    return bool(
        _probe_cublas_runtime(
            os_lower, env, search_roots, engine_dir=engine_dir, engine_bin=engine_bin
        )["cublas_found"]
    )


def _probe_nvidia(
    os_lower: str,
    env: DoctorEnv,
    search_roots: list[Path],
    engine_dir: Path | None = None,
    engine_bin: Path | None = None,
) -> dict[str, Any] | None:
    rc, out, _ = env.run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        _DEFAULT_CMD_TIMEOUT,
    )
    if rc != 0 or not out.strip():
        return None
    gpus: list[dict[str, Any]] = []
    driver = ""
    total_mib = 0.0
    vram_known_count = 0
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0]:
            continue
        name = parts[0]
        raw_mem = parts[1]
        vram_gib: float | None = None
        if raw_mem and "n/a" not in raw_mem.lower():
            try:
                mib = float(raw_mem)
                if mib >= 0:
                    total_mib += mib
                    vram_known_count += 1
                    vram_gib = round(mib / 1024.0, 2)
            except ValueError:
                vram_gib = None
        drv = parts[2] if len(parts) >= 3 else ""
        if drv and not driver:
            driver = drv
        gpus.append({"name": name, "vram_gib": vram_gib})
    if not gpus:
        return None
    cublas_info = _probe_cublas_runtime(
        os_lower, env, search_roots, engine_dir=engine_dir, engine_bin=engine_bin
    )
    return {
        "backend": "cuda",
        "count": len(gpus),
        "gpus": gpus,
        "total_vram_gib": round(total_mib / 1024.0, 2) if vram_known_count > 0 else None,
        "driver_version": driver or "unknown",
        **cublas_info,
    }


def _probe_rocm(os_lower: str, env: DoctorEnv) -> dict[str, Any] | None:
    archs: list[str] = []
    names: list[str] = []
    seen_arch: set[str] = set()

    def _add_arch(tag: str) -> None:
        low = tag.lower()
        if low == "gfx000" or low in seen_arch:
            return
        seen_arch.add(low)
        archs.append(low)

    rc_info, out_info, _ = env.run_cmd(["rocminfo"], _DEFAULT_CMD_TIMEOUT)
    if rc_info == 0 and out_info:
        for m in re.finditer(r"\b(gfx[0-9a-fA-F]{3,5})\b", out_info):
            _add_arch(m.group(1))
        for m in re.finditer(r"Marketing Name:\s*(.+)", out_info):
            name = m.group(1).strip()
            if name and "CPU" not in name.upper() and name not in names:
                names.append(name)

    kfd_present = False
    kfd_rw = True
    render_nodes: list[str] = []
    render_rw = True

    if os_lower == "linux":
        topo_root = Path("/sys/class/kfd/kfd/topology/nodes")
        for node_dir in env.glob_paths(topo_root, "*"):
            props = env.read_text(node_dir / "properties") or ""
            m_gfx = re.search(r"^gfx_target_version\s+(\d+)", props, re.MULTILINE)
            if m_gfx:
                decoded = _decode_kfd_gfx(int(m_gfx.group(1)))
                if decoded:
                    _add_arch(decoded)

        kfd_path = Path("/dev/kfd")
        kfd_present = env.path_exists(kfd_path)
        if kfd_present:
            kfd_rw = env.access(kfd_path, os.R_OK | os.W_OK)

        dri_nodes = env.glob_paths(Path("/dev/dri"), "renderD*")
        render_nodes = [str(p) for p in dri_nodes]
        if dri_nodes:
            render_rw = any(env.access(p, os.R_OK | os.W_OK) for p in dri_nodes)
        elif kfd_present:
            render_rw = False

    if not archs and not kfd_present:
        rc_smi, out_smi, _ = env.run_cmd(["rocm-smi", "--showproductname"], _DEFAULT_CMD_TIMEOUT)
        if rc_smi != 0 or not out_smi.strip():
            return None
        for line in out_smi.splitlines():
            if "Card series" in line or "Card Model" in line:
                names.append(line.split(":", 1)[-1].strip())

    return {
        "backend": "rocm",
        "gfx_archs": archs,
        "names": names,
        "kfd_present": kfd_present,
        "kfd_accessible": kfd_rw,
        "render_nodes": render_nodes,
        "render_accessible": render_rw,
    }


def _check_gpu(
    os_lower: str,
    arch_lower: str,
    total_ram_gib: float | None,
    env: DoctorEnv,
    search_roots: list[Path],
    engine_dir: Path | None = None,
    engine_bin: Path | None = None,
) -> CheckResult:
    if os_lower == "darwin":
        if arch_lower not in ("arm64", "aarch64"):
            return CheckResult(
                name="gpu",
                status="fail",
                summary="Apple Metal backend is unavailable on Intel macOS",
                details={"backend": "none"},
                remediations=["Use an Apple Silicon Mac (arm64) for Metal acceleration."],
            )
        rc_brand, brand_out, _ = env.run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], _DEFAULT_CMD_TIMEOUT)
        chip = brand_out.strip() if rc_brand == 0 and brand_out.strip() else "Apple Silicon"
        gpu_cores: int | None = None
        rc_sp, sp_out, _ = env.run_cmd(["system_profiler", "SPDisplaysDataType"], _DEFAULT_CMD_TIMEOUT)
        if rc_sp == 0 and sp_out:
            m_cores = re.search(r"Total Number of Cores:\s*(\d+)", sp_out)
            if m_cores:
                gpu_cores = int(m_cores.group(1))
        details = {
            "backend": "metal",
            "chip": chip,
            "unified_memory_gib": total_ram_gib,
            "gpu_cores": gpu_cores,
        }
        mem_txt = f", {total_ram_gib} GiB unified memory" if total_ram_gib is not None else ""
        core_txt = f", {gpu_cores} GPU cores" if gpu_cores is not None else ""
        return CheckResult(
            name="gpu",
            status="ok",
            summary=f"Apple Metal ({chip}{core_txt}{mem_txt})",
            details=details,
        )

    nvidia = _probe_nvidia(os_lower, env, search_roots, engine_dir=engine_dir, engine_bin=engine_bin)
    rocm = _probe_rocm(os_lower, env)

    if nvidia is not None:
        rems: list[str] = []
        first_name = nvidia["gpus"][0]["name"]
        count = nvidia["count"]
        vram = nvidia["total_vram_gib"]
        drv = nvidia["driver_version"]
        req_cublas = nvidia.get("cublas_required")
        req_major = nvidia.get("cublas_cuda_major")
        found_vers: list[str] = list(nvidia.get("cublas_found_versions") or [])
        missing_cuda: list[str] = list(nvidia.get("missing_cuda_libs") or [])

        if req_cublas and (not nvidia["cublas_found"] or missing_cuda):
            status = "fail"
            missing_list = missing_cuda or [req_cublas]
            missing_txt = ", ".join(missing_list)
            found_txt = ", ".join(found_vers)
            mismatch_txt = f"; found only {found_txt}" if found_txt else ""
            only_txt = f" (only {found_txt} detected)" if found_txt else ""
            cublas_note = f" (missing required {missing_txt}{mismatch_txt})"
            if req_major == 13:
                rems.append(
                    f"Installed engine requires CUDA 13 runtime libraries ({missing_txt}), which were not found"
                    f"{only_txt}. "
                    "Reinstall/update to a complete PolyStrata bundle (`polystrata update`) or install "
                    "CUDA 13 runtime libraries (`nvidia-cublas==13.0.2.14` / `nvidia-cuda-runtime==13.0.96` or CUDA 13 Toolkit)."
                )
            else:
                ver_label = f"CUDA {req_major}" if req_major else "matching CUDA"
                rems.append(
                    f"Installed engine requires {ver_label} runtime libraries ({missing_txt}), which were not found"
                    f"{only_txt}. "
                    "Reinstall/update to a matching PolyStrata bundle or install the matching CUDA runtime libraries."
                )
        elif not nvidia["cublas_found"]:
            status = "warn"
            rems.append(
                "CUDA cuBLAS runtime library was not detected; install CUDA runtime libraries or use a bundled PolyStrata engine build."
            )
            cublas_note = " (cuBLAS runtime not found)"
        else:
            status = "ok"
            cublas_note = ""
        details = {"nvidia": nvidia, **({"rocm": rocm} if rocm is not None else {})}
        vram_txt = f"{vram} GiB VRAM" if vram is not None else "unified/shared VRAM"
        return CheckResult(
            name="gpu",
            status=status,
            summary=f"NVIDIA CUDA: {count}x {first_name}, {vram_txt}, driver {drv}{cublas_note}",
            details=details,
            remediations=rems,
        )

    if rocm is not None:
        rems = []
        perm_ok = rocm["kfd_accessible"] and rocm["render_accessible"]
        archs_txt = ", ".join(rocm["gfx_archs"]) if rocm["gfx_archs"] else "ROCm device"
        if os_lower == "linux" and not perm_ok:
            status = "warn"
            rems.append(
                "Grant AMD GPU device access: `sudo usermod -aG render,video $USER` (then log out and sign back in)."
            )
            summary = f"AMD ROCm ({archs_txt}) detected, but /dev/kfd or /dev/dri/renderD* lacks read/write access"
        else:
            status = "ok"
            summary = f"AMD ROCm/HIP ({archs_txt})"
        return CheckResult(
            name="gpu",
            status=status,
            summary=summary,
            details={"rocm": rocm},
            remediations=rems,
        )

    return CheckResult(
        name="gpu",
        status="warn",
        summary="No supported GPU detected (checked NVIDIA CUDA and AMD ROCm/HIP)",
        details={"backend": "none"},
        remediations=[
            "Verify GPU drivers are installed (`nvidia-smi` for NVIDIA or `rocminfo` for AMD ROCm) before running GPU-accelerated models."
        ],
    )


def _append_windows_current_ptr(base: Path, roots: list[Path], env: DoctorEnv) -> None:
    ptr_text = env.read_text(base / "current" / "current.txt")
    if not ptr_text:
        return
    raw_rel = ptr_text.strip().replace("\\", "/")
    if not raw_rel:
        return
    resolved = base / Path(raw_rel)
    roots.extend([resolved, resolved / "bin", resolved / "engine"])


def _default_search_roots(os_lower: str, env: DoctorEnv) -> list[Path]:
    if env.search_roots is not None:
        return list(env.search_roots)
    home = env.home or Path.home()
    roots: list[Path] = []
    env_engine = env.environ.get("POLYSTRATA_ENGINE_DIR", "").strip()
    if env_engine:
        roots.append(Path(env_engine).expanduser())
    env_bundle = env.environ.get("POLYSTRATA_BUNDLE_ROOT", "").strip()
    if env_bundle:
        bundle_root = Path(env_bundle).expanduser()
        roots.extend([bundle_root / "engine", bundle_root])
    env_install = env.environ.get("POLYSTRATA_INSTALL_DIR", "").strip()
    if env_install:
        inst = Path(env_install).expanduser()
        roots.extend([inst / "current", inst / "current" / "bin", inst / "current" / "engine"])
        if os_lower == "windows":
            _append_windows_current_ptr(inst, roots, env)
    if os_lower == "windows":
        local = Path(env.environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")) / "PolyStrata"
        roots.extend([local / "current", local / "current" / "bin", local / "components" / "engine"])
        _append_windows_current_ptr(local, roots, env)
    else:
        xdg_data = Path(env.environ.get("XDG_DATA_HOME") or str(home / ".local" / "share")) / "polystrata"
        xdg_state = Path(env.environ.get("XDG_STATE_HOME") or str(home / ".local" / "state")) / "polystrata"
        roots.extend(
            [
                xdg_data / "current",
                xdg_data / "current" / "bin",
                xdg_state / "components" / "engine",
            ]
        )
    terminal_root = Path(__file__).resolve().parents[1]
    repo_root = terminal_root.parent
    roots.extend(
        [
            terminal_root,
            terminal_root / "bin",
            repo_root,
            repo_root / "engine" / "build",
            repo_root / "engine" / "metal",
            repo_root / "components" / "engine",
        ]
    )
    return roots


def _find_binary(names: Sequence[str], roots: Sequence[Path], env: DoctorEnv) -> Path | None:
    for root in roots:
        for name in names:
            cand = root / name
            if env.is_file(cand):
                return cand
        for sub in env.glob_paths(root, "*"):
            if env.is_dir(sub):
                for name in names:
                    cand = sub / name
                    if env.is_file(cand):
                        return cand
    for name in names:
        hit = env.which(name)
        if hit:
            return Path(hit)
    return None


def _check_metal_shaders(roots: Sequence[Path], engine_path: Path | None, env: DoctorEnv) -> dict[str, Any]:
    cand_dirs: list[Path] = []
    repo_candidates: list[Path] = []
    if engine_path is not None:
        cand_dirs.extend(
            [
                engine_path.parent,
                engine_path.parent / "metal",
                engine_path.parent.parent / "metal",
            ]
        )
        repo_candidates.extend([engine_path.parent, engine_path.parent.parent, engine_path.parent.parent.parent])
    for root in roots:
        cand_dirs.extend([root, root / "metal", root / "engine" / "metal"])
        repo_candidates.append(root)
        if root.name == "engine":
            repo_candidates.append(root.parent)
        elif root.name in ("build", "metal") and root.parent.name == "engine":
            repo_candidates.append(root.parent.parent)

    seen: set[Path] = set()
    for d in cand_dirs:
        if d in seen:
            continue
        seen.add(d)
        common_hdr = d / "strata-quant-common.h"
        if not env.is_file(common_hdr):
            continue
        for shader_dir, layout in (
            (d, "flat"),
            (d / "kernels", "kernels"),
            (d / "engine-msl", "engine-msl"),
        ):
            metal_files = env.glob_paths(shader_dir, "*.metal")
            if metal_files:
                return {
                    "found": True,
                    "dir": str(shader_dir),
                    "shader_count": len(metal_files),
                    "has_common_header": True,
                    "layout": layout,
                }

    seen_repos: set[Path] = set()
    for repo in repo_candidates:
        if repo in seen_repos:
            continue
        seen_repos.add(repo)
        src_hdr = repo / "engine" / "include" / "strata" / "quant" / "strata-quant-common.h"
        if not env.is_file(src_hdr):
            continue
        for shader_dir in (
            repo / "engine" / "metal" / "src" / "poly",
            repo / "engine" / "metal" / "kernels",
            repo / "engine" / "metal",
        ):
            metal_files = env.glob_paths(shader_dir, "*.metal")
            if metal_files:
                return {
                    "found": True,
                    "dir": str(shader_dir),
                    "shader_count": len(metal_files),
                    "has_common_header": True,
                    "layout": "source-tree",
                }

    return {"found": False, "dir": None, "shader_count": 0, "has_common_header": False}


def _missing_linux_libs(env: DoctorEnv) -> list[str]:
    rc, out, _ = env.run_cmd(["ldconfig", "-p"], _DEFAULT_CMD_TIMEOUT)
    ld_text = out if rc == 0 else ""
    std_dirs = (
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/lib/aarch64-linux-gnu"),
        Path("/usr/lib64"),
        Path("/usr/lib"),
        Path("/lib/x86_64-linux-gnu"),
        Path("/lib64"),
    )
    missing: list[str] = []
    for lib in _LINUX_REQUIRED_LIBS:
        if lib in ld_text:
            continue
        if any(env.is_file(d / lib) or env.path_exists(d / lib) for d in std_dirs):
            continue
        missing.append(lib)
    return missing


def _check_binaries(os_lower: str, env: DoctorEnv, search_roots: list[Path]) -> CheckResult:
    ext = ".exe" if os_lower == "windows" else ""
    engine_bin = _find_binary((f"strata-poly{ext}", f"strata{ext}"), search_roots, env)
    vision_bin = _find_binary((f"strata-vision{ext}",), search_roots, env)
    omni_bin = _find_binary((f"strata-omni{ext}",), search_roots, env)

    details: dict[str, Any] = {
        "engine_binary": str(engine_bin) if engine_bin else None,
        "vision_binary": str(vision_bin) if vision_bin else None,
        "omni_binary": str(omni_bin) if omni_bin else None,
    }
    rems: list[str] = []
    status = "ok"
    notes: list[str] = []

    if engine_bin is not None:
        notes.append(f"engine={engine_bin.name}")
    else:
        status = "warn"
        notes.append("engine binary not found")
        setup_hint = "START-HERE.bat" if os_lower == "windows" else "./setup.sh"
        rems.append(f"Install or download the PolyStrata engine with `{setup_hint}` (or `polystrata update`).")

    if vision_bin is not None:
        notes.append(f"vision={vision_bin.name}")
    else:
        notes.append("vision=absent (optional)")

    if omni_bin is not None:
        notes.append(f"omni={omni_bin.name}")
    else:
        notes.append("omni=absent (optional)")

    if os_lower == "darwin":
        metal_info = _check_metal_shaders(search_roots, engine_bin, env)
        details["metal_shaders"] = metal_info
        if metal_info["found"]:
            notes.append(f"metal_shaders={metal_info['shader_count']}")
        else:
            status = "warn"
            notes.append("Metal shaders missing")
            rems.append(
                "Ensure `metal/*.metal` and `metal/strata-quant-common.h` are present beside the PolyStrata Metal engine."
            )

    if os_lower == "linux":
        missing_libs = _missing_linux_libs(env)
        details["missing_linux_runtime_libs"] = missing_libs
        if missing_libs:
            status = "fail"
            notes.append(f"missing runtime libs: {', '.join(missing_libs)}")
            rems.append(
                "Install required C++ runtime libraries: "
                "Ubuntu/Debian: `sudo apt install libatomic1 libgomp1 libstdc++6`; "
                "Fedora/RHEL: `sudo dnf install libatomic libgomp libstdc++`; "
                "Arch: `sudo pacman -S gcc-libs`."
            )

    return CheckResult(
        name="binaries",
        status=status,
        summary=", ".join(notes),
        details=details,
        remediations=rems,
    )


def _check_dependencies(env: DoctorEnv) -> CheckResult:
    missing_core: list[str] = []
    present_core: list[str] = []
    for mod, pkg in _CORE_PYTHON_DEPS:
        if env.find_spec(mod) is None:
            missing_core.append(pkg)
        else:
            present_core.append(pkg)

    missing_optional: list[str] = []
    for mod, pkg in _OPTIONAL_TUI_DEPS:
        if env.find_spec(mod) is None:
            missing_optional.append(pkg)

    proxy_set = any(
        bool((env.environ.get(var) or "").strip())
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
    )
    no_proxy_tokens = {
        tok.strip().lower().strip("[]")
        for var in ("NO_PROXY", "no_proxy")
        for tok in (env.environ.get(var) or "").split(",")
        if tok.strip()
    }
    proxy_warning = proxy_set and ("127.0.0.1" not in no_proxy_tokens)

    rems: list[str] = []
    status = "ok"
    parts: list[str] = []
    if missing_core:
        status = "warn"
        parts.append(f"missing core Python packages: {', '.join(missing_core)}")
        rems.append(f"Install missing Python packages: `python3 -m pip install {' '.join(missing_core)}`.")
    else:
        parts.append(f"all {len(present_core)} core Python packages installed")

    if missing_optional:
        parts.append(f"optional TUI not installed ({', '.join(missing_optional)})")

    if proxy_warning:
        status = "warn"
        parts.append("HTTP_PROXY/HTTPS_PROXY is set without 127.0.0.1 in NO_PROXY")
        rems.append('Bypass proxy for local requests: `export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"`.')

    return CheckResult(
        name="dependencies",
        status=status,
        summary="; ".join(parts),
        details={
            "present_core": present_core,
            "missing_core": missing_core,
            "missing_optional": missing_optional,
            "proxy_warning": proxy_warning,
        },
        remediations=rems,
    )


def _check_server(
    env: DoctorEnv,
    *,
    url: str | None = None,
    port: int | None = None,
    api_key: str | None = None,
    require_server: bool = False,
    timeout: float = _DEFAULT_SERVER_TIMEOUT,
) -> CheckResult:
    explicit_target = bool(require_server or url is not None or port is not None)
    root_url = url or (f"http://127.0.0.1:{port}" if port else "default URL")
    try:
        root_url, resolved_key = resolve_server_target(url, port, api_key, env=env.environ)
        caps = env.probe_fn(root_url, api_key=resolved_key, timeout=timeout)
    except ProbeError as exc:
        if exc.kind == "unreachable" and not explicit_target:
            return CheckResult(
                name="server",
                status="info",
                summary=f"No PolyStrata server running at {url or (f'http://127.0.0.1:{port}' if port else 'default URL')} (optional)",
                details={"reachable": False, "kind": exc.kind},
            )
        if exc.kind == "not_polystrata" and not explicit_target:
            return CheckResult(
                name="server",
                status="warn",
                summary=f"Another service is occupying the default port at {root_url} (not PolyStrata)",
                details={"reachable": False, "kind": exc.kind, "root_url": root_url},
                remediations=[
                    "The default port is in use by another application; start PolyStrata with `--port <PORT>` and pass `--port`/`--url` to clients."
                ],
            )
        rem = (
            "Provide `--api-key` or set `POLYSTRATA_API_KEY` / `STRATA_API_KEY`."
            if exc.kind == "auth_failed"
            else "Start the PolyStrata server or check `--url` / `--port`."
        )
        return CheckResult(
            name="server",
            status="fail",
            summary=exc.message,
            details={"reachable": False, "kind": exc.kind},
            remediations=[rem],
        )

    ctx_txt = f"context={caps.max_context}" if caps.max_context else "context=unreported"
    flags = []
    if caps.vision:
        flags.append("vision")
    if caps.reasoning:
        flags.append("reasoning")
    cap_txt = f" [{', '.join(flags)}]" if flags else ""
    return CheckResult(
        name="server",
        status="ok",
        summary=f"Running at {caps.root_url}: model={caps.model_id}, {ctx_txt}{cap_txt}",
        details={
            "reachable": True,
            "root_url": caps.root_url,
            "model_id": caps.model_id,
            "max_context": caps.max_context,
            "context_reported": caps.context_reported,
            "vision": caps.vision,
            "reasoning": caps.reasoning,
            "reasoning_efforts": list(caps.reasoning_efforts),
            "loaded": caps.loaded,
        },
    )


def _check_coding_agents(env: DoctorEnv) -> CheckResult:
    """Detect installed Coding Agent CLIs (always informational; never fails doctor)."""
    from .agents import list_agents

    installed: list[str] = []
    missing: list[str] = []
    agents_detail: dict[str, dict[str, Any]] = {}
    for spec in list_agents():
        hit = env.which(spec.executable)
        if hit:
            installed.append(spec.name)
            agents_detail[spec.name] = {
                "display_name": spec.display_name,
                "executable": spec.executable,
                "installed": True,
                "path": str(hit),
            }
        else:
            missing.append(spec.name)
            agents_detail[spec.name] = {
                "display_name": spec.display_name,
                "executable": spec.executable,
                "installed": False,
                "path": None,
            }

    if installed and missing:
        summary = f"installed: {', '.join(installed)}; not found: {', '.join(missing)}"
    elif installed:
        summary = f"all installed: {', '.join(installed)}"
    elif missing:
        summary = f"none found ({', '.join(missing)})"
    else:
        summary = "no coding agents registered"

    return CheckResult(
        name="coding_agents",
        status="info",
        summary=summary,
        details={"installed": installed, "missing": missing, "agents": agents_detail},
        remediations=[],
    )


def run_doctor(
    *,
    url: str | None = None,
    port: int | None = None,
    api_key: str | None = None,
    require_server: bool = False,
    timeout: float = _DEFAULT_SERVER_TIMEOUT,
    env: DoctorEnv | None = None,
) -> DoctorReport:
    """Run all PolyStrata environment checks and return a structured DoctorReport."""
    ctx = env or DoctorEnv()
    sys_check, plat = _check_system(ctx)
    os_lower = plat["system"].lower()
    arch_lower = plat["machine"].lower()
    search_roots = _default_search_roots(os_lower, ctx)

    cpu_check, total_ram_gib = _check_cpu_memory(os_lower, ctx)
    bin_check = _check_binaries(os_lower, ctx, search_roots)
    raw_eng = bin_check.details.get("engine_binary")
    engine_bin = Path(raw_eng) if isinstance(raw_eng, str) and raw_eng else None
    engine_dir = engine_bin.parent if engine_bin is not None else None
    gpu_check = _check_gpu(
        os_lower, arch_lower, total_ram_gib, ctx, search_roots, engine_dir=engine_dir, engine_bin=engine_bin
    )
    dep_check = _check_dependencies(ctx)
    srv_check = _check_server(
        ctx,
        url=url,
        port=port,
        api_key=api_key,
        require_server=require_server,
        timeout=timeout,
    )
    agents_check = _check_coding_agents(ctx)

    checks = [sys_check, cpu_check, gpu_check, bin_check, dep_check, srv_check, agents_check]
    counts = {"ok": 0, "warn": 0, "fail": 0, "info": 0, "total": len(checks)}
    remediations: list[str] = []
    seen_rems: set[str] = set()
    for chk in checks:
        counts[chk.status] = counts.get(chk.status, 0) + 1
        for rem in chk.remediations:
            if rem not in seen_rems:
                seen_rems.add(rem)
                remediations.append(rem)

    return DoctorReport(
        schema_version=1,
        ok=(counts["fail"] == 0),
        platform=plat,
        summary=counts,
        checks=checks,
        remediations=remediations,
    )


def format_doctor_text(report: DoctorReport) -> str:
    """Render a DoctorReport as a concise human-readable terminal summary."""
    lines = [
        f"PolyStrata Doctor — {report.platform['system']} {report.platform['release']} "
        f"({report.platform['machine']}), Python {report.platform['python']}",
        "",
    ]
    for chk in report.checks:
        badge = _STATUS_BADGE.get(chk.status, chk.status.upper())
        lines.append(f"[{badge:>4s}] {chk.name:<13s} {chk.summary}")
    lines.append("")
    s = report.summary
    lines.append(f"Summary: {s['ok']} ok, {s['warn']} warn, {s['fail']} fail, {s['info']} info")
    if report.remediations:
        lines.append("")
        lines.append("Suggested fixes:")
        for rem in report.remediations:
            lines.append(f"  - {rem}")
    return "\n".join(lines) + "\n"


def run_doctor_cli(
    argv: Sequence[str],
    *,
    env: DoctorEnv | None = None,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    """CLI entrypoint for `polystrata doctor`."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    ap = argparse.ArgumentParser(
        prog="polystrata doctor",
        description="Inspect system hardware, runtime libraries, Python dependencies, and local PolyStrata server.",
    )
    ap.add_argument("--url", help="PolyStrata server URL to probe")
    ap.add_argument("--port", type=int, help="Local PolyStrata server port to probe")
    ap.add_argument("--api-key", help="Bearer token for the PolyStrata server")
    ap.add_argument("--require-server", action="store_true", help="Fail if the PolyStrata server is unreachable")
    ap.add_argument("--timeout", type=float, default=_DEFAULT_SERVER_TIMEOUT, help="Server probe timeout in seconds")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    try:
        ns = ap.parse_args(list(argv))
    except SystemExit as exc:
        return int(exc.code or 0)

    if ns.url and ns.port is not None:
        err_stream.write("polystrata doctor: cannot pass both --url and --port.\n")
        return 2

    report = run_doctor(
        url=ns.url,
        port=ns.port,
        api_key=ns.api_key,
        require_server=ns.require_server,
        timeout=ns.timeout,
        env=env,
    )
    if ns.as_json:
        out_stream.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        out_stream.write(format_doctor_text(report))
    return 0 if report.ok else 1

"""Stage 0: Sub-5s cross-platform hardware micro-probe, Busy-GPU/Dogfood Guard, and ambient monitor.

Supports:
- macOS Apple Silicon (Metal 3/4, unified memory, P/E cores, pmset thermal pressure, disk read).
- Linux NVIDIA (single/multi-GPU, sm_xx, VRAM, PCIe link, Busy-GPU/Dogfood Guard via
  `nvidia-smi --query-compute-apps`, NUMA/AVX2/AVX-512, cgroup-aware RAM, local disk speed).
- Windows NVIDIA (WDDM safe usable VRAM ceiling, power/clocks/temp/pstate, RAM, CPU headroom).
- `--ram-limit-mb` software memory capping to simulate 16 GB (or tighter) user machines.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from strata_control import sysinfo as _sysinfo
from strata_control.childenv import windows_no_window_kwargs

MIB = 1024 * 1024
BUSY_VRAM_MIB_THRESHOLD = 1024
BUSY_UTIL_PCT_THRESHOLD = 10.0
THERMAL_THROTTLE_TEMP_C = 83.0
CLOCK_DROP_THROTTLE_RATIO = 0.82
AMBIENT_CPU_SPIKE_PCT = 96.0
AMBIENT_VRAM_SPIKE_MIB = 512
AMBIENT_RAM_DROP_MIB = 2048


def _run_cmd(argv: Sequence[str], timeout: float = 4.0) -> Optional[str]:
    try:
        r = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            **windows_no_window_kwargs(),
        )
        if r.returncode != 0:
            return None
        return r.stdout
    except Exception:
        return None


def _parse_float(raw: str) -> Optional[float]:
    s = (raw or "").strip().rstrip("%").strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "UNKNOWN", "-"):
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def _parse_int(raw: str) -> Optional[int]:
    val = _parse_float(raw)
    return int(round(val)) if val is not None else None


@dataclass
class GpuProcess:
    pid: int
    process_name: str
    used_mib: int


@dataclass
class GpuInfo:
    index: int
    vendor: str
    name: str
    uuid: str = ""
    compute_cap: str = ""
    sm_arch: str = ""
    vram_total_mib: int = 0
    vram_used_mib: int = 0
    vram_free_mib: int = 0
    safe_vram_mib: int = 0
    util_pct: Optional[float] = None
    temp_c: Optional[float] = None
    power_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    clock_sm_mhz: Optional[int] = None
    clock_max_sm_mhz: Optional[int] = None
    pstate: str = ""
    driver: str = ""
    pcie_gen: Optional[int] = None
    pcie_width: Optional[int] = None
    unified_memory: bool = False
    metal_family: str = ""
    busy: bool = False
    busy_reasons: list[str] = field(default_factory=list)
    active_processes: list[GpuProcess] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareProbe:
    os_name: str
    platform_tier: str
    backend: str
    cpu_model: str
    cpu_logical: int
    cpu_physical: int
    cpu_p_cores: Optional[int]
    cpu_features: list[str]
    numa_nodes: int
    ram_total_mib: int
    ram_available_mib: int
    ram_limit_mib: Optional[int]
    effective_ram_mib: int
    safe_cpu_threads: int
    disk_seq_mb_s: Optional[float]
    disk_rand_mb_s: Optional[float]
    thermal_state: str
    gpus: list[GpuInfo]
    idle_gpu_indices: list[int]
    busy_gpu_indices: list[int]
    selected_gpus: list[int]
    probe_ms: float
    warnings: list[str] = field(default_factory=list)
    vram_limit_mib: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gpus"] = [g.to_dict() for g in self.gpus]
        return d


def _probe_ram_mib() -> tuple[int, int]:
    """Return (total_mib, available_mib) across Windows, macOS, and Linux."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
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

            st = _MemStatus()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys // MIB), int(st.ullAvailPhys // MIB)
        elif sys.platform == "darwin":
            tot_raw = _run_cmd(["sysctl", "-n", "hw.memsize"])
            total = int(tot_raw.strip()) // MIB if tot_raw and tot_raw.strip().isdigit() else 0
            vm = _run_cmd(["vm_stat"]) or ""
            m_pg = re.search(r"page size of (\d+)", vm)
            page = int(m_pg.group(1)) if m_pg else 16384
            pages = 0
            for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
                m = re.search(rf"{re.escape(key)}:\s+(\d+)", vm)
                if m:
                    pages += int(m.group(1))
            avail = (pages * page) // MIB
            if total > 0:
                return total, min(total, max(avail, 0))
        else:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
            m_tot = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.M)
            m_avl = re.search(r"^MemAvailable:\s+(\d+)\s+kB", meminfo, re.M)
            total = int(m_tot.group(1)) // 1024 if m_tot else 0
            avail = int(m_avl.group(1)) // 1024 if m_avl else total // 2
            # Respect Linux cgroup v2 memory.max when running inside a container.
            cg_max = Path("/sys/fs/cgroup/memory.max")
            if cg_max.is_file():
                raw = cg_max.read_text(encoding="utf-8", errors="replace").strip()
                if raw.isdigit():
                    lim_mib = int(raw) // MIB
                    if 0 < lim_mib < total:
                        total = lim_mib
                        avail = min(avail, total)
            return total, avail
    except Exception:
        pass
    return 0, 0


def _probe_cpu() -> tuple[str, int, int, Optional[int], list[str], int]:
    """Return (model, logical, physical, p_cores, features, numa_nodes)."""
    logical = os.cpu_count() or 4
    physical = max(1, logical // 2) if logical >= 4 else logical
    p_cores: Optional[int] = None
    model = _sysinfo.processor() or _sysinfo.machine() or "unknown"
    features: list[str] = []
    numa = 1
    try:
        if sys.platform == "darwin":
            b = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
            if b and b.strip():
                model = b.strip()
            p0 = _parse_int(_run_cmd(["sysctl", "-n", "hw.perflevel0.physicalcpu"]) or "")
            p1 = _parse_int(_run_cmd(["sysctl", "-n", "hw.perflevel1.physicalcpu"]) or "")
            phys = _parse_int(_run_cmd(["sysctl", "-n", "hw.physicalcpu"]) or "")
            if phys and phys > 0:
                physical = phys
            if p0 and p0 > 0:
                p_cores = p0
                if not phys and p1 is not None:
                    physical = p0 + p1
            if _sysinfo.machine().lower() in ("arm64", "aarch64"):
                features.append("neon")
                if re.search(r"\bM[4-9]\b", model):
                    features.append("sme")
        elif sys.platform.startswith("linux"):
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            m_name = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
            if m_name:
                model = m_name.group(1).strip()
            m_flags = re.search(r"^flags\s*:\s*(.+)$", cpuinfo, re.M)
            if m_flags:
                flag_set = set(m_flags.group(1).split())
                for feat in ("avx2", "avx512f", "avx512_vnni", "avx512_bf16", "amx_bf16"):
                    if feat in flag_set:
                        features.append(feat)
            core_pairs = set()
            phys_id = "0"
            for line in cpuinfo.splitlines():
                if line.startswith("physical id"):
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core_pairs.add((phys_id, line.split(":", 1)[1].strip()))
            if core_pairs:
                physical = len(core_pairs)
            online = Path("/sys/devices/system/node/online")
            if online.is_file():
                txt = online.read_text(encoding="utf-8", errors="replace").strip()
                if "-" in txt:
                    a, b = txt.split("-", 1)
                    if a.isdigit() and b.isdigit():
                        numa = max(1, int(b) - int(a) + 1)
                elif "," in txt:
                    numa = len([x for x in txt.split(",") if x.strip()])
        elif os.name == "nt":
            # Fast (< 5 ms) registry lookup instead of spawning PowerShell CIM (~1.5-3s).
            try:
                import winreg

                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                ) as k:
                    name_val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                    if isinstance(name_val, str) and name_val.strip():
                        model = name_val.strip()
            except Exception:
                pass
            features.append("avx2")
    except Exception:
        pass
    return model, logical, physical, p_cores, features, numa


_WIN_DESKTOP_PROCS = frozenset(
    {
        "dwm.exe",
        "csrss.exe",
        "explorer.exe",
        "shellhost.exe",
        "shellexperiencehost.exe",
        "startmenuexperiencehost.exe",
        "searchhost.exe",
        "textinputhost.exe",
        "crossdeviceresume.exe",
        "applicationframehost.exe",
        "lockapp.exe",
        "systemsettings.exe",
        "msedgewebview2.exe",
    }
)


def _is_windows_desktop_noise(proc: GpuProcess) -> bool:
    name = Path(proc.process_name.replace("\\", "/")).name.lower()
    if name in _WIN_DESKTOP_PROCS:
        return True
    # Windows WDDM reports many GUI apps in query-compute-apps with [N/A] -> 0 MiB.
    if proc.used_mib <= 0:
        return True
    return False


def _wddm_safe_vram_mib(total_mib: int, used_mib: int, is_windows: bool) -> int:
    """Compute conservative safe usable VRAM ceiling preventing WDDM shared-memory cliff."""
    if total_mib <= 0:
        return 0
    if is_windows:
        if total_mib <= 9000:
            # 8 GB WDDM card: reserve at least ~1.4 GiB for DWM/browser/driver stability.
            reserve = max(1400, int(total_mib * 0.17))
        elif total_mib <= 13000:
            reserve = max(1600, int(total_mib * 0.14))
        else:
            reserve = max(1800, int(total_mib * 0.10))
        return max(0, min(total_mib - reserve, total_mib - used_mib - 512))
    # Linux NVIDIA: reserve ~8% or 1.2 GiB for CUDA contexts, graphs, and scratch headroom.
    reserve = max(1200, int(total_mib * 0.08))
    return max(0, min(total_mib - reserve, total_mib - used_mib - 512))


def _probe_nvidia_gpus(
    run_fn: Callable[[Sequence[str], float], Optional[str]] = _run_cmd,
    is_windows: Optional[bool] = None,
) -> list[GpuInfo]:
    if is_windows is None:
        is_windows = os.name == "nt"
    smi = shutil.which("nvidia-smi")
    if not smi and run_fn is _run_cmd:
        return []
    smi_bin = smi or "nvidia-smi"
    query = (
        "index,uuid,name,compute_cap,memory.total,memory.used,memory.free,"
        "utilization.gpu,temperature.gpu,power.draw,power.limit,"
        "clocks.sm,clocks.max.sm,pstate,driver_version,"
        "pcie.link.gen.current,pcie.link.width.current"
    )
    out = run_fn([smi_bin, f"--query-gpu={query}", "--format=csv,noheader,nounits"], 4.0)
    if not out:
        return []

    # Active compute apps for Busy-GPU / Dogfood Guard.
    apps_by_uuid: dict[str, list[GpuProcess]] = {}
    apps_out = run_fn(
        [smi_bin, "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        4.0,
    )
    for line in (apps_out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and parts[0]:
            pid = _parse_int(parts[1]) or 0
            used = _parse_int(parts[3]) or 0
            apps_by_uuid.setdefault(parts[0], []).append(GpuProcess(pid=pid, process_name=parts[2], used_mib=used))

    gpus: list[GpuInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 15:
            continue
        idx = _parse_int(parts[0])
        if idx is None:
            continue
        uuid = parts[1]
        name = parts[2]
        cc = parts[3]
        sm_arch = f"sm_{cc.replace('.', '')}" if cc and "." in cc else ""
        tot = _parse_int(parts[4]) or 0
        used = _parse_int(parts[5]) or 0
        free = _parse_int(parts[6])
        if free is None:
            free = max(0, tot - used)
        util = _parse_float(parts[7])
        temp = _parse_float(parts[8])
        pw = _parse_float(parts[9])
        plim = _parse_float(parts[10])
        clk = _parse_int(parts[11])
        clk_max = _parse_int(parts[12])
        pstate = parts[13]
        driver = parts[14]
        pcie_gen = _parse_int(parts[15]) if len(parts) > 15 else None
        pcie_w = _parse_int(parts[16]) if len(parts) > 16 else None

        procs = apps_by_uuid.get(uuid, [])
        compute_procs = [p for p in procs if not (is_windows and _is_windows_desktop_noise(p))]
        reasons: list[str] = []
        if compute_procs:
            proc_desc = ", ".join(
                f"{Path(p.process_name.replace(chr(92), '/')).name}(pid={p.pid},{p.used_mib}MiB)"
                for p in compute_procs[:3]
            )
            reasons.append(f"active compute apps: {proc_desc}")
        if is_windows:
            # On Windows WDDM desktops, DWM/browser compositing can sit at 15-30% VRAM without compute load.
            if used >= max(3584, int(tot * 0.45)):
                reasons.append(f"vram_used={used}MiB")
            if util is not None and util >= 35.0:
                reasons.append(f"gpu_util={util:.0f}%")
        else:
            if used >= BUSY_VRAM_MIB_THRESHOLD:
                reasons.append(f"vram_used={used}MiB")
            if util is not None and util >= BUSY_UTIL_PCT_THRESHOLD:
                reasons.append(f"gpu_util={util:.0f}%")

        gpus.append(
            GpuInfo(
                index=idx,
                vendor="nvidia",
                name=name,
                uuid=uuid,
                compute_cap=cc,
                sm_arch=sm_arch,
                vram_total_mib=tot,
                vram_used_mib=used,
                vram_free_mib=free,
                safe_vram_mib=_wddm_safe_vram_mib(tot, used, is_windows),
                util_pct=util,
                temp_c=temp,
                power_w=pw,
                power_limit_w=plim,
                clock_sm_mhz=clk,
                clock_max_sm_mhz=clk_max,
                pstate=pstate,
                driver=driver,
                pcie_gen=pcie_gen,
                pcie_width=pcie_w,
                busy=bool(reasons),
                busy_reasons=reasons,
                active_processes=procs,
            )
        )
    return gpus


def _probe_apple_silicon(
    cpu_model: str,
    effective_ram_mib: int,
    ram_avail_mib: int,
    run_fn: Callable[[Sequence[str], float], Optional[str]] = _run_cmd,
) -> tuple[list[GpuInfo], str]:
    thermal = "nominal"
    therm_out = run_fn(["pmset", "-g", "therm"], 3.0) or ""
    low = therm_out.lower()
    if "cpu_speed_limit" in low:
        m = re.search(r"cpu_speed_limit\s*=\s*(\d+)", low)
        if m and int(m.group(1)) < 95:
            thermal = f"throttled(speed_limit={m.group(1)}%)"
    elif "warning" in low and "no thermal warning" not in low:
        thermal = "warn"

    metal_fam = "metal3"
    if re.search(r"\bM[4-9]\b", cpu_model):
        metal_fam = "metal4"
    # Unified memory safe GPU working set: ~75% of effective RAM (min reserve 3.5 GiB on <=16 GB Macs).
    reserve_mib = 3584 if effective_ram_mib <= 18432 else max(4096, int(effective_ram_mib * 0.22))
    safe_vram = max(0, effective_ram_mib - reserve_mib)
    used_est = max(0, effective_ram_mib - min(ram_avail_mib, effective_ram_mib))
    gpu = GpuInfo(
        index=0,
        vendor="apple",
        name=cpu_model,
        sm_arch=metal_fam,
        vram_total_mib=effective_ram_mib,
        vram_used_mib=used_est,
        vram_free_mib=max(0, effective_ram_mib - used_est),
        safe_vram_mib=safe_vram,
        unified_memory=True,
        metal_family=metal_fam,
        busy=False,
    )
    return [gpu], thermal


def _probe_disk_speed(directory: Optional[Path], skip: bool = False) -> tuple[Optional[float], Optional[float]]:
    """Fast (< 250ms) local scratch I/O micro-benchmark in system tempdir (never writes to model/NFS dirs)."""
    if skip:
        return None, None
    target_dir = Path(tempfile.gettempdir())
    tf_path: Optional[Path] = None
    try:
        fd, raw_name = tempfile.mkstemp(prefix="poly_diskprobe_", suffix=".bin", dir=str(target_dir))
        tf_path = Path(raw_name)
        block = os.urandom(1024 * 1024)
        total_mb = 4
        with os.fdopen(fd, "wb") as f:
            for _ in range(total_mb):
                f.write(block)
            f.flush()
            os.fsync(f.fileno())
        t0 = time.perf_counter()
        with open(tf_path, "rb", buffering=0) as f:
            while f.read(1024 * 1024):
                pass
        seq_dt = max(1e-4, time.perf_counter() - t0)
        seq_mb_s = round(total_mb / seq_dt, 1)

        t1 = time.perf_counter()
        n_reads = 64
        with open(tf_path, "rb", buffering=0) as f:
            for i in range(n_reads):
                off = ((i * 7919) % (total_mb * 256)) * 4096
                f.seek(off)
                f.read(4096)
        rand_dt = max(1e-4, time.perf_counter() - t1)
        rand_mb_s = round((n_reads * 4096 / MIB) / rand_dt, 1)
        return seq_mb_s, rand_mb_s
    except Exception:
        return None, None
    finally:
        if tf_path is not None:
            try:
                tf_path.unlink(missing_ok=True)
            except OSError:
                pass


def _compute_safe_cpu_threads(
    logical: int,
    physical: int,
    p_cores: Optional[int],
    os_name: str,
) -> int:
    """Reserve 20-30% CPU headroom so user OS / browser / Linger UI never stutters."""
    base = p_cores if (p_cores and p_cores > 0) else physical
    if base <= 2:
        return max(1, base)
    # Leave ~25% headroom (at least 1-2 cores for OS/UI).
    keep_ratio = 0.75 if os_name != "windows" else 0.72
    threads = max(2, int(round(base * keep_ratio)))
    return min(threads, max(2, logical - 2))


def classify_platform_tier(os_name: str, gpus: Sequence[GpuInfo], effective_ram_mib: int) -> tuple[str, str]:
    """Return (platform_tier, backend)."""
    if os_name == "darwin":
        if effective_ram_mib <= 18432:
            return "mac_16g", "metal"
        if effective_ram_mib <= 30720:
            return "mac_24g", "metal"
        return "mac_high_mem", "metal"
    nv = [g for g in gpus if g.vendor == "nvidia"]
    if nv:
        max_vram = max(g.vram_total_mib for g in nv)
        if os_name == "windows":
            if max_vram <= 13000:
                return "win_wddm_small", "cuda"
            return "win_wddm_large", "cuda"
        if len(nv) >= 2 and max_vram >= 40000:
            return "linux_cuda_multi_workstation", "cuda"
        if max_vram >= 20000:
            return "linux_cuda_high_vram", "cuda"
        return "linux_cuda_mid_vram", "cuda"
    return f"{os_name}_cpu", "cpu"


def probe_hardware(
    *,
    ram_limit_mib: Optional[int] = None,
    vram_limit_mib: Optional[int] = None,
    requested_gpus: Optional[Sequence[int]] = None,
    idle_only: bool = True,
    disk_probe_dir: Optional[Path] = None,
    skip_disk_bench: bool = False,
    run_fn: Callable[[Sequence[str], float], Optional[str]] = _run_cmd,
    os_override: Optional[str] = None,
) -> HardwareProbe:
    """Execute Stage 0 deep micro-probe (< 500ms, zero engine/VRAM touch)."""
    t0 = time.perf_counter()
    os_name = os_override or ("windows" if os.name == "nt" else ("darwin" if sys.platform == "darwin" else "linux"))
    ram_total, ram_avail = _probe_ram_mib()
    eff_ram = ram_total
    warnings: list[str] = []
    if ram_limit_mib is not None and ram_limit_mib > 0:
        eff_ram = min(ram_total, ram_limit_mib) if ram_total > 0 else ram_limit_mib
        ram_avail = min(ram_avail, eff_ram) if ram_avail > 0 else int(eff_ram * 0.75)
        warnings.append(f"software RAM limit simulation active: {eff_ram} MiB (host total {ram_total} MiB)")

    cpu_model, logical, physical, p_cores, features, numa = _probe_cpu()
    thermal = "nominal"
    if os_name == "darwin":
        gpus, thermal = _probe_apple_silicon(cpu_model, eff_ram, ram_avail, run_fn=run_fn)
    else:
        gpus = _probe_nvidia_gpus(run_fn=run_fn, is_windows=(os_name == "windows"))
        temps = [g.temp_c for g in gpus if g.temp_c is not None]
        if temps and max(temps) >= THERMAL_THROTTLE_TEMP_C:
            thermal = f"hot({max(temps):.0f}C)"

    if vram_limit_mib is not None and vram_limit_mib > 0 and gpus:
        for g in gpus:
            if g.vram_total_mib > vram_limit_mib:
                g.vram_total_mib = vram_limit_mib
                g.vram_free_mib = min(g.vram_free_mib, max(0, vram_limit_mib - g.vram_used_mib))
                g.safe_vram_mib = _wddm_safe_vram_mib(vram_limit_mib, min(g.vram_used_mib, 512), is_windows=(os_name == "windows"))
        warnings.append(f"software VRAM limit simulation active: {vram_limit_mib} MiB")

    tier, backend = classify_platform_tier(os_name, gpus, eff_ram)
    idle_idxs = [g.index for g in gpus if not g.busy]
    busy_idxs = [g.index for g in gpus if g.busy]

    selected: list[int] = []
    if requested_gpus:
        req_set = list(dict.fromkeys(int(i) for i in requested_gpus))
        for idx in req_set:
            g = next((x for x in gpus if x.index == idx), None)
            if g is None:
                warnings.append(f"requested GPU {idx} not found")
                continue
            if idle_only and g.busy:
                warnings.append(f"Busy-GPU Guard skipped GPU {idx}: {'; '.join(g.busy_reasons)}")
                continue
            selected.append(idx)
    else:
        if idle_only:
            selected = list(idle_idxs)
            if busy_idxs:
                warnings.append(
                    f"Busy-GPU Guard skipped occupied GPU(s) {busy_idxs}; idle GPU(s): {idle_idxs}"
                )
        else:
            selected = [g.index for g in gpus]

    if gpus and not selected:
        warnings.append("NO_IDLE_GPU_AVAILABLE: all detected GPUs are occupied by active workloads")

    seq_mb, rand_mb = _probe_disk_speed(disk_probe_dir, skip=skip_disk_bench)
    safe_threads = _compute_safe_cpu_threads(logical, physical, p_cores, os_name)
    probe_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return HardwareProbe(
        os_name=os_name,
        platform_tier=tier,
        backend=backend,
        cpu_model=cpu_model,
        cpu_logical=logical,
        cpu_physical=physical,
        cpu_p_cores=p_cores,
        cpu_features=features,
        numa_nodes=numa,
        ram_total_mib=ram_total,
        ram_available_mib=ram_avail,
        ram_limit_mib=ram_limit_mib,
        effective_ram_mib=eff_ram,
        safe_cpu_threads=safe_threads,
        disk_seq_mb_s=seq_mb,
        disk_rand_mb_s=rand_mb,
        thermal_state=thermal,
        gpus=gpus,
        idle_gpu_indices=idle_idxs,
        busy_gpu_indices=busy_idxs,
        selected_gpus=selected,
        probe_ms=probe_ms,
        warnings=warnings,
        vram_limit_mib=vram_limit_mib,
    )


def hardware_fingerprint(
    probe: HardwareProbe,
    *,
    model_path: str = "",
    engine_path: str = "",
    draft_model: str = "",
    goal: str = "agent",
    config_max_vram_mib: Optional[int] = None,
    multi_gpu: bool = False,
) -> str:
    """Stable SHA-256 fingerprint invalidated automatically on hardware, driver, engine, model, draft, or goal changes."""
    def _canon_path(raw: str) -> Optional[Path]:
        if not raw:
            return None
        p = Path(raw)
        try:
            return p.resolve() if p.exists() else p
        except OSError:
            return p

    mp = _canon_path(model_path)
    model_sig: dict[str, Any] = {"name": mp.name if mp is not None else ""}
    if mp is not None and mp.is_file():
        st = mp.stat()
        model_sig["size"] = st.st_size

    dp = _canon_path(draft_model)
    draft_sig: dict[str, Any] = {"name": dp.name if dp is not None else ""}
    if dp is not None:
        if dp.is_file():
            st = dp.stat()
            draft_sig["size"] = st.st_size
            draft_sig["mtime_ns"] = st.st_mtime_ns
        elif dp.is_dir():
            # Hash DFlash2 / DMTP directory metadata + safetensors weights so in-place updates invalidate profiles.
            d_files: list[dict[str, Any]] = []
            for fname in sorted(p.name for p in dp.iterdir() if p.is_file() and (p.name == "config.json" or p.name.endswith(".safetensors"))):
                try:
                    fst = (dp / fname).stat()
                    d_files.append({"name": fname, "size": fst.st_size, "mtime_ns": fst.st_mtime_ns})
                except OSError:
                    pass
            if d_files:
                draft_sig["files"] = d_files

    ep = _canon_path(engine_path)
    eng_sig: dict[str, Any] = {"name": ep.name if ep is not None else ""}
    if ep is not None and ep.is_file():
        st = ep.stat()
        eng_sig["size"] = st.st_size
        eng_sig["mtime_ns"] = st.st_mtime_ns
    # Deduplicated target GPU signature: hash multiple GPUs ONLY when multi-GPU split is explicitly
    # configured/active; for single-GPU default configs hash only the single primary execution GPU
    # so cli.py (idle_only=True) and launcher.py (idle_only=False) always agree on heterogeneous hosts.
    sel = [g for g in probe.gpus if g.index in probe.selected_gpus]
    if sel:
        target_gpus = sel if (multi_gpu and len(sel) >= 2) else [sel[0]]
    elif probe.gpus:
        target_gpus = [probe.gpus[0]]
    else:
        target_gpus = []
    gpu_sigs = sorted(
        {
            (g.name, g.sm_arch, g.vram_total_mib, g.driver)
            for g in target_gpus
        }
    )
    payload = {
        "os": probe.os_name,
        "tier": probe.platform_tier,
        "backend": probe.backend,
        "goal": goal or "agent",
        "cpu_model": probe.cpu_model,
        "cpu_physical": probe.cpu_physical,
        "effective_ram_mib": probe.effective_ram_mib,
        "vram_limit_mib": probe.vram_limit_mib,
        "config_max_vram_mib": config_max_vram_mib,
        "gpu_count": len(probe.gpus),
        "gpus": [
            {"name": n, "sm": s, "vram_total_mib": v, "driver": d}
            for (n, s, v, d) in gpu_sigs
        ],
        "model": model_sig,
        "draft": draft_sig,
        "engine": eng_sig,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


@dataclass
class AmbientSummary:
    samples: int = 0
    peak_vram_mib: Optional[int] = None
    min_free_ram_mib: Optional[int] = None
    peak_temp_c: Optional[float] = None
    min_clock_sm_mhz: Optional[int] = None
    max_clock_sm_mhz: Optional[int] = None
    peak_cpu_busy_pct: Optional[float] = None
    throttled: bool = False
    noisy: bool = False
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AmbientMonitor:
    """Background hardware telemetry & interference/thermal-throttle detector during benchmark runs."""

    def __init__(
        self,
        gpu_indices: Sequence[int],
        *,
        is_darwin: bool = False,
        interval_s: float = 1.5,
        baseline_vram_mib: Optional[int] = None,
        baseline_ram_avail_mib: Optional[int] = None,
        own_pids_fn: Optional[Callable[[], set[int]]] = None,
        sample_fn: Optional[Callable[[], dict[str, Any]]] = None,
    ) -> None:
        self.gpu_indices = list(gpu_indices)
        self.is_darwin = is_darwin
        self.interval_s = max(0.25, interval_s)
        self.baseline_vram_mib = baseline_vram_mib
        self.baseline_ram_avail_mib = baseline_ram_avail_mib
        self._own_pids_fn = own_pids_fn
        self._sample_fn = sample_fn
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: list[dict[str, Any]] = []
        self._prev_cpu: Optional[tuple[int, int]] = None
        self._baseline_foreign_vram_mib: Optional[int] = None

    def _read_windows_cpu_pct(self) -> Optional[float]:
        try:
            import ctypes
            from ctypes import wintypes

            idle_ft = wintypes.FILETIME()
            kernel_ft = wintypes.FILETIME()
            user_ft = wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle_ft), ctypes.byref(kernel_ft), ctypes.byref(user_ft)
            ):
                return None

            def _u64(ft: Any) -> int:
                return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)

            idle = _u64(idle_ft)
            total = _u64(kernel_ft) + _u64(user_ft)
            if self._prev_cpu is None:
                self._prev_cpu = (idle, total)
                return None
            d_idle = idle - self._prev_cpu[0]
            d_total = total - self._prev_cpu[1]
            self._prev_cpu = (idle, total)
            if d_total <= 0:
                return None
            return max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_total)))
        except Exception:
            return None

    def _read_linux_cpu_pct(self) -> Optional[float]:
        try:
            parts = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:]
            vals = [int(x) for x in parts[:8]]
            idle = vals[3] + vals[4]
            total = sum(vals)
            if self._prev_cpu is None:
                self._prev_cpu = (idle, total)
                return None
            d_idle = idle - self._prev_cpu[0]
            d_total = total - self._prev_cpu[1]
            self._prev_cpu = (idle, total)
            if d_total <= 0:
                return None
            return max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_total)))
        except Exception:
            return None

    def _default_sample(self) -> dict[str, Any]:
        sample: dict[str, Any] = {}
        _, ram_avail = _probe_ram_mib()
        if ram_avail > 0:
            sample["ram_avail_mib"] = ram_avail
        if sys.platform.startswith("linux"):
            cpu = self._read_linux_cpu_pct()
            if cpu is not None:
                sample["cpu_busy_pct"] = cpu
        elif os.name == "nt":
            cpu = self._read_windows_cpu_pct()
            if cpu is not None:
                sample["cpu_busy_pct"] = cpu
        elif self.is_darwin:
            try:
                load1 = os.getloadavg()[0]
                cores = max(1, os.cpu_count() or 1)
                sample["cpu_busy_pct"] = round(min(100.0, (load1 / cores) * 100.0), 1)
            except Exception:
                pass
        if self.is_darwin:
            therm = _run_cmd(["pmset", "-g", "therm"], 2.0) or ""
            m = re.search(r"cpu_speed_limit\s*=\s*(\d+)", therm.lower())
            if m and int(m.group(1)) < 95:
                sample["apple_speed_limit"] = int(m.group(1))
        elif self.gpu_indices and shutil.which("nvidia-smi"):
            id_arg = f"--id={','.join(str(i) for i in self.gpu_indices)}"
            out = _run_cmd(
                [
                    "nvidia-smi",
                    id_arg,
                    "--query-gpu=uuid,memory.used,temperature.gpu,clocks.sm,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                2.5,
            )
            vram_per_gpu: list[int] = []
            uuids: set[str] = set()
            temps: list[float] = []
            clks: list[int] = []
            utils: list[float] = []
            for line in (out or "").splitlines():
                p = [x.strip() for x in line.split(",")]
                if len(p) >= 5:
                    if p[0]:
                        uuids.add(p[0])
                    v = _parse_int(p[1])
                    t = _parse_float(p[2])
                    c = _parse_int(p[3])
                    u = _parse_float(p[4])
                    if v is not None:
                        vram_per_gpu.append(v)
                    if t is not None:
                        temps.append(t)
                    if c is not None and c > 0:
                        clks.append(c)
                    if u is not None:
                        utils.append(u)
            if vram_per_gpu:
                # Track per-GPU peak (not sum across cards) so multi-GPU splits compare cleanly against per-card safe ceiling.
                sample["vram_used_mib"] = max(vram_per_gpu)
            if temps:
                sample["temp_c"] = max(temps)
            if clks:
                sample["clock_sm_mhz"] = min(clks)
            if utils:
                sample["gpu_util_pct"] = max(utils)
            # Detect foreign compute processes appearing on monitored GPUs mid-run.
            # Union own_pids BEFORE and AFTER nvidia-smi to close the TOCTOU window where
            # server.py forks strata-poly and allocates VRAM while nvidia-smi is executing.
            if uuids and self._own_pids_fn is not None:
                own_before = set(self._own_pids_fn() or ())
                if own_before:
                    apps = _run_cmd(
                        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
                        2.0,
                    )
                    own_pids = own_before | set(self._own_pids_fn() or ())
                    foreign_mib = 0
                    for line in (apps or "").splitlines():
                        ap = [x.strip() for x in line.split(",")]
                        if len(ap) >= 3 and ap[0] in uuids:
                            pid = _parse_int(ap[1]) or 0
                            mem = _parse_int(ap[2]) or 0
                            if pid > 0 and mem > 0 and pid not in own_pids:
                                foreign_mib += mem
                    if self._baseline_foreign_vram_mib is None:
                        self._baseline_foreign_vram_mib = foreign_mib
                    elif foreign_mib - self._baseline_foreign_vram_mib > 0:
                        sample["external_vram_delta_mib"] = foreign_mib - self._baseline_foreign_vram_mib
        return sample

    def _loop(self) -> None:
        fn = self._sample_fn or self._default_sample
        while not self._stop.is_set():
            try:
                s = fn()
                if s:
                    self._samples.append(s)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> "AmbientMonitor":
        self._stop.clear()
        self._samples.clear()
        self._thread = threading.Thread(target=self._loop, name="autotune-ambient", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> AmbientSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        return self.summarize()

    def summarize(self) -> AmbientSummary:
        out = AmbientSummary(samples=len(self._samples))
        if not self._samples:
            return out
        vrams = [s["vram_used_mib"] for s in self._samples if "vram_used_mib" in s]
        rams = [s["ram_avail_mib"] for s in self._samples if "ram_avail_mib" in s]
        temps = [s["temp_c"] for s in self._samples if "temp_c" in s]
        # Only compare SM clocks while GPU is actively computing (avoids false positives from P8 idle clocks during disk load).
        has_util = any("gpu_util_pct" in s for s in self._samples)
        if has_util:
            clks = [s["clock_sm_mhz"] for s in self._samples if "clock_sm_mhz" in s and s.get("gpu_util_pct", 0.0) >= 50.0]
        else:
            clks = [s["clock_sm_mhz"] for s in self._samples if "clock_sm_mhz" in s]
        cpus = [s["cpu_busy_pct"] for s in self._samples if "cpu_busy_pct" in s]
        apple_lims = [s["apple_speed_limit"] for s in self._samples if "apple_speed_limit" in s]
        ext_vram = [s["external_vram_delta_mib"] for s in self._samples if "external_vram_delta_mib" in s]

        if vrams:
            out.peak_vram_mib = max(vrams)
        if rams:
            out.min_free_ram_mib = min(rams)
        if temps:
            out.peak_temp_c = max(temps)
        if clks:
            out.min_clock_sm_mhz = min(clks)
            out.max_clock_sm_mhz = max(clks)
        if cpus:
            out.peak_cpu_busy_pct = round(max(cpus), 1)

        if out.peak_temp_c is not None and out.peak_temp_c >= THERMAL_THROTTLE_TEMP_C:
            out.throttled = True
            out.reasons.append(f"gpu_temp={out.peak_temp_c:.0f}C>={THERMAL_THROTTLE_TEMP_C:.0f}C")
        if (
            len(clks) >= 2
            and out.max_clock_sm_mhz is not None
            and out.min_clock_sm_mhz is not None
            and out.max_clock_sm_mhz >= 1200
            and out.min_clock_sm_mhz < int(out.max_clock_sm_mhz * CLOCK_DROP_THROTTLE_RATIO)
        ):
            out.throttled = True
            out.reasons.append(f"sm_clock_drop={out.max_clock_sm_mhz}->{out.min_clock_sm_mhz}MHz")
        if apple_lims:
            out.throttled = True
            out.reasons.append(f"apple_thermal_speed_limit={min(apple_lims)}%")
        if (
            self.baseline_ram_avail_mib is not None
            and out.min_free_ram_mib is not None
            and (self.baseline_ram_avail_mib - out.min_free_ram_mib) > AMBIENT_RAM_DROP_MIB
            and out.min_free_ram_mib < 2048
        ):
            out.noisy = True
            out.reasons.append(f"ram_pressure(min_free={out.min_free_ram_mib}MiB)")
        if ext_vram and max(ext_vram) > AMBIENT_VRAM_SPIKE_MIB:
            out.noisy = True
            out.reasons.append(f"external_vram_spike=+{max(ext_vram)}MiB")
        high_cpu = [c for c in cpus if c >= AMBIENT_CPU_SPIKE_PCT]
        if len(high_cpu) >= 2 or (len(cpus) <= 2 and high_cpu):
            out.noisy = True
            out.reasons.append(f"host_cpu_busy={out.peak_cpu_busy_pct:.0f}%")
        return out

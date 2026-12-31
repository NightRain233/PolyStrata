#!/usr/bin/env python3
"""Guard Linux AMD HIP packages against known-broken ROCm/ROCR runtimes and probe real HIP init.

Static checks (offline, cross-platform, stdlib only):
  * Rejects any staged or archived `libhsa-runtime64.so*` matching a known-broken SHA-256 or
    embedded `ROCR BUILD ID` commit prefix (e.g., ROCm 7.14.0a nightly ROCR `1b2a555677`, which
    SIGSEGVs inside `GpuAgent::InitDma()` on the first `hsa_init()` call).

Runtime probe (`--hip-probe`, Linux):
  * Runs an isolated `env -i` child Python process with `LD_LIBRARY_PATH` strictly scoped to the
    staged package library directory (never `/opt/rocm`), loads bundled `libhsa-runtime64.so*` and
    `libamdhip64.so*`, and invokes `hsa_init()` + `hipGetDeviceCount()` + `hipRuntimeGetVersion()`
    + `hsa_shut_down()`. Skips cleanly when `/dev/kfd` is absent unless `--require-gpu` is set.

Usage:
    python3 tools/packaging/hip_runtime_check.py <folder-or-file> [...] [--hip-probe] [--require-gpu]
    python3 tools/packaging/hip_runtime_check.py --archive <pkg.tar.gz> [--json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import os
import re
import subprocess
import sys
import tarfile
import zlib
from pathlib import Path
from typing import Iterable

#: Known-broken `libhsa-runtime64.so*` SHA-256 digests (lowercase hex) -> human reason.
DENYLIST_HSA_SHA256: dict[str, str] = {
    "d2ae6b8efdee8d7d7c118008d2eb706ce803906dedfb1ce2faac3c8da0be4a67": (
        "ROCm 7.14.0a20260612 nightly libhsa-runtime64.so.1 (ROCR 1b2a555677: SIGSEGV in "
        "GpuAgent::InitDma on hsa_init)"
    ),
}

#: Known-broken ROCR git commit prefixes embedded in `ROCR BUILD ID: "..."` -> human reason.
#: Catches both raw and patchelf-modified copies whose file SHA-256 changed.
DENYLIST_ROCR_COMMITS: dict[str, str] = {
    "1b2a5556": (
        "ROCm 7.14.0a20260609..20260612 nightly ROCR commit 1b2a555677 (SIGSEGV in "
        "GpuAgent::InitDma on hsa_init)"
    ),
}

ROCR_BUILD_ID_RE = re.compile(rb'ROCR BUILD ID:\s*"([^"\r\n]+)"')
HIP_SONAME_MAJOR_RE = re.compile(r"libamdhip64\.so\.\d+")
HSA_LIB_PREFIX = "libhsa-runtime64.so"
HIP_LIB_PREFIX = "libamdhip64.so"
MAX_HSA_MEMBER_BYTES = 128 * 1024 * 1024
HIP_ERROR_NO_DEVICE = 100


def is_hsa_runtime_name(name: str) -> bool:
    base = Path(name).name
    return base == HSA_LIB_PREFIX or base.startswith(HSA_LIB_PREFIX + ".")


def is_hip_runtime_name(name: str) -> bool:
    base = Path(name).name
    return base == HIP_LIB_PREFIX or base.startswith(HIP_LIB_PREFIX + ".")


def extract_rocr_build_ids(data: bytes) -> list[str]:
    """Return unique embedded `ROCR BUILD ID: "..."` strings found in `data`."""
    seen: list[str] = []
    for match in ROCR_BUILD_ID_RE.finditer(data):
        val = match.group(1).decode("utf-8", "replace").strip()
        if val and val not in seen:
            seen.append(val)
    return seen


def check_hsa_bytes(label: str, data: bytes) -> list[str]:
    """Check one `libhsa-runtime64.so*` image's raw bytes against the broken-runtime denylists."""
    problems: list[str] = []
    digest = hashlib.sha256(data).hexdigest().lower()
    if digest in DENYLIST_HSA_SHA256:
        problems.append(
            f"{label}: denylisted SHA-256 {digest[:16]}... ({DENYLIST_HSA_SHA256[digest]})"
        )
    for bid in extract_rocr_build_ids(data):
        low = bid.lower()
        for prefix, reason in DENYLIST_ROCR_COMMITS.items():
            if prefix in low:
                problems.append(
                    f"{label}: denylisted ROCR BUILD ID {bid!r} matching {prefix} ({reason})"
                )
    return problems


def _read_bounded_file(label: str, real_path: Path) -> tuple[bytes | None, list[str]]:
    try:
        size = real_path.stat().st_size
    except OSError as exc:
        return None, [f"{label}: cannot stat file ({exc})"]
    if size > MAX_HSA_MEMBER_BYTES:
        return None, [f"{label}: file size {size} exceeds {MAX_HSA_MEMBER_BYTES} byte safety bound"]
    try:
        return real_path.read_bytes(), []
    except OSError as exc:
        return None, [f"{label}: cannot read file ({exc})"]


def check_file(path: Path) -> list[str]:
    """Check a single `libhsa-runtime64.so*` file or symlink on disk (fail-closed on missing/broken)."""
    p = Path(path)
    try:
        if p.is_symlink() and not p.exists():
            return [f"hip_runtime_check: broken symlink: {p}"]
        if not p.exists():
            return [f"hip_runtime_check: file not found: {p}"]
        real = p.resolve(strict=True)
    except OSError as exc:
        return [f"hip_runtime_check: cannot resolve {p}: {exc}"]
    if not real.is_file():
        return [f"hip_runtime_check: not a regular file: {p}"]
    data, errs = _read_bounded_file(str(p), real)
    if errs or data is None:
        return errs
    return check_hsa_bytes(str(p), data)


def check_folder(folder: Path) -> list[str]:
    """Recursively check all `libhsa-runtime64.so*` files and symlinks inside `folder`."""
    root = Path(folder)
    if not root.is_dir():
        return [f"hip_runtime_check: folder not found: {root}"]
    problems: list[str] = []
    seen_real: set[Path] = set()
    for p in sorted(root.rglob("*")):
        if not is_hsa_runtime_name(p.name):
            continue
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            try:
                real = p.resolve(strict=True)
            except OSError as exc:
                problems.append(f"{rel}: broken symlink ({exc})")
                continue
            if not real.is_file():
                problems.append(f"{rel}: symlink does not target a regular file")
                continue
        elif p.is_file():
            try:
                real = p.resolve(strict=True)
            except OSError as exc:
                problems.append(f"{rel}: cannot resolve file ({exc})")
                continue
        else:
            continue
        if real in seen_real:
            continue
        seen_real.add(real)
        data, errs = _read_bounded_file(rel, real)
        if errs or data is None:
            problems.extend(errs)
            continue
        problems.extend(check_hsa_bytes(rel, data))
    return problems


def check_archive(archive_path: Path) -> list[str]:
    """Inspect a `.tar.gz` / `.tar` release archive without extracting files to disk."""
    arc = Path(archive_path)
    if not arc.is_file():
        return [f"hip_runtime_check: archive not found: {arc}"]
    problems: list[str] = []
    try:
        with tarfile.open(arc, "r:*") as tf:
            for member in tf.getmembers():
                if not is_hsa_runtime_name(member.name):
                    continue
                if member.issym() or member.islnk():
                    link = member.linkname or ""
                    norm_link = link.replace("\\", "/")
                    norm_parts = [part for part in norm_link.split("/") if part]
                    if norm_link.startswith("/") or ".." in norm_parts or not is_hsa_runtime_name(norm_link):
                        problems.append(
                            f"{member.name}: unsafe HSA archive link target {link!r}"
                        )
                    continue
                if not member.isfile():
                    continue
                if member.size > MAX_HSA_MEMBER_BYTES:
                    problems.append(
                        f"{member.name}: archive member size {member.size} exceeds "
                        f"{MAX_HSA_MEMBER_BYTES} byte safety bound"
                    )
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                data = fh.read(MAX_HSA_MEMBER_BYTES + 1)
                if len(data) > MAX_HSA_MEMBER_BYTES:
                    problems.append(
                        f"{member.name}: archive stream exceeded {MAX_HSA_MEMBER_BYTES} byte safety bound"
                    )
                    continue
                problems.extend(check_hsa_bytes(member.name, data))
    except (tarfile.TarError, OSError, EOFError, zlib.error, lzma.LZMAError) as exc:
        return [f"hip_runtime_check: failed to read archive {arc}: {exc}"]
    return problems


def _find_bundled_libs(folder: Path) -> tuple[list[Path], Path | None, Path | None]:
    lib_dirs: list[Path] = []
    hsa_lib: Path | None = None
    hip_lib: Path | None = None
    for p in sorted(folder.rglob("*")):
        if not (p.is_file() or p.is_symlink()):
            continue
        if is_hsa_runtime_name(p.name):
            if p.parent not in lib_dirs:
                lib_dirs.append(p.parent)
            if hsa_lib is None or p.name == "libhsa-runtime64.so.1":
                hsa_lib = p
        elif is_hip_runtime_name(p.name):
            if p.parent not in lib_dirs:
                lib_dirs.append(p.parent)
            if hip_lib is None or HIP_SONAME_MAJOR_RE.fullmatch(p.name):
                hip_lib = p
    return lib_dirs, hsa_lib, hip_lib


_PROBE_CHILD = r"""
import ctypes, json, sys
hsa_path, hip_path = sys.argv[1], sys.argv[2]
HIP_ERROR_NO_DEVICE = 100
out = {"ok": False, "no_device": False}
hsa = ctypes.CDLL(hsa_path, mode=ctypes.RTLD_GLOBAL)
hsa.hsa_init.restype = ctypes.c_int
hsa.hsa_shut_down.restype = ctypes.c_int
st = int(hsa.hsa_init())
out["hsa_init"] = st
if st != 0:
    print(json.dumps(out))
    sys.exit(2)
try:
    hip = ctypes.CDLL(hip_path, mode=ctypes.RTLD_GLOBAL)
    hip.hipGetDeviceCount.restype = ctypes.c_int
    hip.hipRuntimeGetVersion.restype = ctypes.c_int
    cnt = ctypes.c_int(-1)
    rc_cnt = int(hip.hipGetDeviceCount(ctypes.byref(cnt)))
    ver = ctypes.c_int(0)
    rc_ver = int(hip.hipRuntimeGetVersion(ctypes.byref(ver)))
    out["hip_get_device_count_rc"] = rc_cnt
    out["device_count"] = int(cnt.value)
    out["hip_runtime_version_rc"] = rc_ver
    out["hip_runtime_version"] = int(ver.value)
    ver_ok = (rc_ver == 0 and int(ver.value) > 0)
    out["ok"] = bool(ver_ok and rc_cnt == 0 and int(cnt.value) >= 0)
    out["no_device"] = bool(ver_ok and rc_cnt == HIP_ERROR_NO_DEVICE)
finally:
    hsa.hsa_shut_down()
print(json.dumps(out))
"""


def _is_posix() -> bool:
    return os.name == "posix"


def probe_folder(
    folder: Path,
    *,
    require_gpu: bool = False,
    kfd_path: Path = Path("/dev/kfd"),
    timeout_s: float = 30.0,
) -> tuple[list[str], dict[str, object]]:
    """Run an isolated `env -i` `hsa_init()` + `hipGetDeviceCount()` probe against staged ROCm libs."""
    root = Path(folder)
    if not _is_posix() or not kfd_path.exists():
        info: dict[str, object] = {"ok": False, "skipped_no_kfd": True}
        if require_gpu:
            return [f"--hip-probe --require-gpu: {kfd_path} not accessible on this host"], info
        return [], info

    lib_dirs, hsa_lib, hip_lib = _find_bundled_libs(root)
    if hsa_lib is None or hip_lib is None:
        msg = (
            f"--hip-probe: missing bundled ROCm runtime under {root} "
            f"(hsa={hsa_lib}, hip={hip_lib})"
        )
        return [msg], {"ok": False}

    ld_path = os.pathsep.join(str(d) for d in lib_dirs)
    env = {"LD_LIBRARY_PATH": ld_path, "PATH": "/usr/bin:/bin"}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PROBE_CHILD, str(hsa_lib), str(hip_lib)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return [f"--hip-probe: timed out after {timeout_s:.0f}s in isolated hsa_init/hipGetDeviceCount"], {"ok": False}

    if proc.returncode < 0:
        sig = -proc.returncode
        return [
            f"--hip-probe: child crashed with signal {sig} during hsa_init/hipGetDeviceCount "
            f"(stderr={proc.stderr.strip()[:300]})"
        ], {"ok": False, "signal": sig}

    try:
        parsed = json.loads(proc.stdout.strip() or "{}")
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        info = parsed
    else:
        info = {"ok": False, "raw_stdout": proc.stdout.strip()[:300]}

    problems: list[str] = []
    probe_ok = bool(info.get("ok")) or (not require_gpu and bool(info.get("no_device")))
    if proc.returncode != 0 or not probe_ok:
        problems.append(
            f"--hip-probe: failed (rc={proc.returncode}, info={info}, stderr={proc.stderr.strip()[:300]})"
        )
    elif require_gpu and int(info.get("device_count", 0)) <= 0:
        problems.append(f"--hip-probe --require-gpu: expected >= 1 HIP GPU, found {info.get('device_count')}")
    return problems, info


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", help="Staged HIP directories or libhsa-runtime64.so* files to check")
    ap.add_argument("--archive", action="append", default=[], help="HIP release .tar.gz archive(s) to check offline")
    ap.add_argument("--hip-probe", action="store_true", help="Run isolated env -i hsa_init + hipGetDeviceCount probe")
    ap.add_argument("--require-gpu", action="store_true", help="Implies --hip-probe; fail if /dev/kfd is absent or 0 HIP GPUs are found")
    ap.add_argument("--json", action="store_true", help="Emit JSON result")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not args.targets and not args.archive:
        ap.error("specify at least one target folder/file or --archive")

    effective_probe = bool(args.hip_probe or args.require_gpu)
    problems: list[str] = []
    probes: list[dict[str, object]] = []
    probed_dirs = 0
    for t in args.targets:
        p = Path(t)
        if p.is_dir():
            problems.extend(check_folder(p))
            if effective_probe:
                pb, info = probe_folder(p, require_gpu=args.require_gpu)
                problems.extend(pb)
                probes.append({"target": str(p), **info})
                probed_dirs += 1
        else:
            problems.extend(check_file(p))
    for arc in args.archive:
        problems.extend(check_archive(Path(arc)))
    if effective_probe and probed_dirs == 0:
        problems.append("--hip-probe requires at least one existing staged directory target")

    if args.json:
        print(json.dumps({"ok": not problems, "problems": problems, "probes": probes}, indent=2))
    else:
        for msg in problems:
            print(f"ERROR: {msg}", file=sys.stderr)
        if not problems:
            print("hip_runtime_check: OK")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

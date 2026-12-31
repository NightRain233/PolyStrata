#!/usr/bin/env python3
"""Build and package Linux x86_64 AMD HIP strata-poly release tarballs, split by GPU family.

Matches `terminal/setup.py`'s `get_poly_prebuilt_hip()` / `POLY_HIP_FAMILIES` / `POLY_HIP_ASSET`
contract:

    strata-poly-linux-x64-hip-<family>-<src>.tar.gz

where `<src>` is `setup.source_hash(setup.ENGINE_SOURCES)`. Vision stays `"none"` for HIP
`strata-poly`, and each family archive stays under GitHub's 2 GiB per-asset limit.

Usage:
    python3 tools/packaging/make_poly_hip_linux_release.py --family rdna4 --rocm-root /opt/rocm --out dist
    python3 tools/packaging/make_poly_hip_linux_release.py --families rdna4,rdna3 --rocm-root /opt/rocm --out dist --json
    python3 tools/packaging/make_poly_hip_linux_release.py --family rdna4 --out dist --dry-run --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
from pathlib import Path
from typing import Callable, Mapping, Sequence

PACKAGING_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGING_DIR.parents[1]
TERMINAL_DIR = REPO_ROOT / "terminal"
TOOLS_DIR = TERMINAL_DIR / "tools"

for _p in (str(TERMINAL_DIR), str(TOOLS_DIR), str(PACKAGING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import binary_deps  # noqa: E402
import hip_runtime_check  # noqa: E402
import package_polystrata_bundle as pb  # noqa: E402
import poly_build_cache as pbc  # noqa: E402
import setup  # noqa: E402

TWO_GIB = 2 * 1024**3
ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EM_X86_64 = 62
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
COLLECT_LIBS_SCRIPT = PACKAGING_DIR / "collect_libs.py"
STAGE_TUNING_SCRIPT = PACKAGING_DIR / "stage_tuning.py"
DEFAULT_PROFILE = TERMINAL_DIR / "data" / "profiles" / "qwen4exp-40x256.prof"
POLY_HIP_FAMILIES: dict[str, tuple[str, ...]] = {
    str(k): tuple(str(a) for a in v) for k, v in setup.POLY_HIP_FAMILIES.items()
}


def asset_name(family: str, src: str | None = None) -> str:
    """Return the Linux x86_64 HIP release archive filename for `family`."""
    fam = validate_family(family)
    src_hash = src if src is not None else setup.source_hash(setup.ENGINE_SOURCES)
    return f"strata-poly-linux-x64-hip-{fam}-{src_hash}.tar.gz"


def bundle_platform_name(family: str) -> str:
    """Return the self-contained installer platform slug for Linux x86_64 HIP `family`."""
    return f"linux-x86_64-hip-{validate_family(family)}"


def bundle_asset_name(family: str) -> str:
    """Return the self-contained installer bundle archive filename for Linux x86_64 HIP `family`."""
    return pb.PLATFORM_SPECS[bundle_platform_name(family)]["archive_name"]


def validate_family(family: str) -> str:
    fam = str(family).strip().lower()
    if fam not in POLY_HIP_FAMILIES:
        valid = ", ".join(POLY_HIP_FAMILIES)
        raise ValueError(f"unknown HIP family {family!r}; valid families: {valid}")
    return fam


def parse_families(spec: str | Sequence[str] | None) -> list[str]:
    """Parse one or more family names (comma/semicolon/space separated) and validate against setup.POLY_HIP_FAMILIES."""
    if spec is None:
        return list(POLY_HIP_FAMILIES)
    tokens: list[str] = []
    items = [spec] if isinstance(spec, str) else list(spec)
    for item in items:
        for tok in re.split(r"[;, \t]+", str(item)):
            cleaned = tok.strip().lower()
            if cleaned:
                tokens.append(cleaned)
    if not tokens:
        return list(POLY_HIP_FAMILIES)
    bad = [f for f in tokens if f not in POLY_HIP_FAMILIES]
    if bad:
        valid = ", ".join(POLY_HIP_FAMILIES)
        raise ValueError(f"unknown HIP family {', '.join(bad)}; valid families: {valid}")
    return list(dict.fromkeys(tokens))


def detect_rocm_bitcode(rocm_root: Path) -> Path:
    """Return the first existing AMDGCN bitcode directory under `rocm_root`, or the standard default path."""
    root = Path(rocm_root)
    candidates = (
        root / "lib" / "llvm" / "amdgcn" / "bitcode",
        root / "amdgcn" / "bitcode",
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def detect_rocm_version(rocm_root: Path, explicit: str | None = None) -> str:
    """Read the ROCm version from `--rocm-version` or `<rocm>/.info/version*`."""
    if explicit and explicit.strip():
        return explicit.strip()
    root = Path(rocm_root)
    for rel in (".info/version", ".info/version-dev"):
        info = root / rel
        try:
            if info.is_file():
                for line in info.read_text(encoding="utf-8", errors="replace").splitlines():
                    val = line.strip()
                    if val:
                        return val
        except OSError:
            continue
    return "unknown"


def detect_commit(explicit: str | None = None, repo_root: Path = REPO_ROOT) -> str:
    """Return a validated 40-hex commit SHA or `'unknown'`."""
    if explicit is not None and explicit.strip():
        cand = explicit.strip().lower()
        if cand != "unknown" and not HEX40_RE.fullmatch(cand):
            raise ValueError(f"invalid --commit (expected 40-hex SHA or 'unknown'): {explicit!r}")
        return cand
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().lower()
        if HEX40_RE.fullmatch(out):
            return out
    except (OSError, subprocess.CalledProcessError):
        pass
    return "unknown"


def check_engine_sources_clean(repo_root: Path = REPO_ROOT) -> None:
    """Refuse to build from dirty or untracked files inside `setup.ENGINE_SOURCES`."""
    eng = Path(repo_root) / "engine"
    parts = [str(eng / p) for p in setup.ENGINE_SOURCES]
    res = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--ignored", "--", *parts],
        capture_output=True, text=True, check=True,
    )
    if res.stdout.strip():
        raise SystemExit("the engine sources are not those of a commit:\n" + res.stdout)


def resolve_hip_launcher(
    mode: str | None,
    *,
    which: Callable[[str], str | None] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, list[str]]:
    """Resolve compiler launcher for Linux HIP builds, refusing sccache and preferring ccache in auto mode."""
    which_fn = shutil.which if which is None else which
    env_map = os.environ if env is None else env
    raw = mode.strip() if mode is not None else ""
    if not raw:
        raw = str(env_map.get("STRATA_POLY_COMPILER_LAUNCHER", "")).strip()
    if not raw:
        raw = "auto"

    if pbc.is_sccache_launcher(raw):
        raise SystemExit(
            f"compiler launcher '{raw}' is not supported for Linux HIP release builds; use 'ccache', 'none', or 'auto'"
        )

    # Hide sccache during auto-discovery so auto strictly prefers ccache or falls back to no launcher.
    filtered_which = (lambda name: None if name.lower() == "sccache" else which_fn(name)) if raw.lower() == "auto" else which_fn
    resolved, defs = pbc.resolve_compiler_launcher(raw, backend="hip", which=filtered_which, env=env_map)
    if resolved and pbc.is_sccache_launcher(resolved):
        raise SystemExit(
            f"resolved compiler launcher '{resolved}' is sccache, which is refused for Linux HIP release builds"
        )
    return resolved, defs


def build_cmake_defs(
    archs: Sequence[str],
    rocm_root: Path,
    *,
    minimal_upstream: bool = True,
    hip_offload_compress: bool = True,
    compiler_launcher: str | None = "auto",
    launcher_defs: Sequence[str] | None = None,
) -> list[str]:
    """Return CMake `-D...` definitions for building Linux x86_64 HIP `strata-poly`."""
    arch_list = [str(a).strip().lower() for a in archs if str(a).strip()]
    if not arch_list:
        raise ValueError("archs must be non-empty")

    rocm = Path(rocm_root)
    rocm_s = rocm.as_posix().rstrip("/")
    clang_c = rocm / "llvm" / "bin" / "clang"
    clang_cxx = rocm / "llvm" / "bin" / "clang++"
    bitcode = detect_rocm_bitcode(rocm)

    prefix_parts = [rocm_s]
    sysdeps = rocm / "lib" / "rocm_sysdeps"
    if sysdeps.is_dir():
        prefix_parts.append(sysdeps.as_posix().rstrip("/"))

    if launcher_defs is None:
        _, resolved_launcher_defs = resolve_hip_launcher(compiler_launcher)
    else:
        resolved_launcher_defs = list(launcher_defs)

    return [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_HIP=ON",
        "-DSTRATA_ENABLE_CUDA=OFF",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_PORTABLE=ON",
        f"-DSTRATA_POLY_MINIMAL_UPSTREAM={'ON' if minimal_upstream else 'OFF'}",
        f"-DSTRATA_POLY_HIP_OFFLOAD_COMPRESS={'ON' if hip_offload_compress else 'OFF'}",
        "-DGGML_CCACHE=OFF",
        "-DCMAKE_HIP_ARCHITECTURES=" + ";".join(arch_list),
        f"-DCMAKE_C_COMPILER={clang_c.as_posix()}",
        f"-DCMAKE_CXX_COMPILER={clang_cxx.as_posix()}",
        f"-DCMAKE_HIP_COMPILER={clang_cxx.as_posix()}",
        f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm_s}",
        "-DCMAKE_PREFIX_PATH=" + ";".join(prefix_parts),
        f"-DCMAKE_HIP_FLAGS=--rocm-path={rocm_s} --rocm-device-lib-path={bitcode.as_posix()}",
        "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,'$ORIGIN:$ORIGIN/rocm/lib' -Wl,--enable-new-dtags",
        *resolved_launcher_defs,
    ]


def validate_elf_binary(path: Path) -> None:
    """Ensure `path` exists, is non-empty, starts with ELF magic, and is ELF64 x86_64 when header is complete."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"strata-poly binary not found: {p}")
    size = p.stat().st_size
    if size < 4:
        raise ValueError(f"strata-poly binary is too small or empty ({size} bytes): {p}")
    with p.open("rb") as fh:
        head = fh.read(20)
    if head[:4] != ELF_MAGIC:
        raise ValueError(f"strata-poly binary is not an ELF file: {p}")
    if len(head) >= 20:
        ei_class = head[4]
        ei_data = head[5]
        endian = "<" if ei_data == ELFDATA2LSB else ">"
        e_machine = struct.unpack_from(endian + "H", head, 18)[0]
        if ei_class != ELFCLASS64 or e_machine != EM_X86_64:
            raise ValueError(
                f"strata-poly binary is not ELF64 x86_64 (class={ei_class}, machine={e_machine}): {p}"
            )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_text_atomic(path: Path, content: str) -> None:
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


def _rocm_env(rocm_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    rocm_s = str(rocm_root)
    env.update({
        "HIP_PLATFORM": "amd",
        "HIP_COMPILER": "clang",
        "HIP_RUNTIME": "rocclr",
        "ROCM_PATH": rocm_s,
        "HIP_PATH": rocm_s,
    })
    return env


def _build_strata_poly(
    family: str,
    archs: Sequence[str],
    rocm_root: Path,
    build_dir: Path,
    *,
    minimal_upstream: bool,
    hip_offload_compress: bool,
    compiler_launcher: str | None,
    jobs: int,
    clean: bool,
) -> Path:
    clang_c = rocm_root / "llvm" / "bin" / "clang"
    clang_cxx = rocm_root / "llvm" / "bin" / "clang++"
    for tool in (clang_c, clang_cxx):
        if not tool.is_file():
            raise FileNotFoundError(f"ROCm compiler missing: {tool}")
    bitcode = detect_rocm_bitcode(rocm_root)
    if not bitcode.is_dir():
        raise FileNotFoundError(f"ROCm AMDGCN bitcode directory missing under {rocm_root}")

    if clean and build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    cmake_defs = build_cmake_defs(
        archs,
        rocm_root,
        minimal_upstream=minimal_upstream,
        hip_offload_compress=hip_offload_compress,
        compiler_launcher=compiler_launcher,
    )
    env = _rocm_env(rocm_root)
    cfg_cmd = ["cmake", "-G", "Ninja", "-S", str(setup.engine_src()), "-B", str(build_dir), *cmake_defs]
    print(f"[{family}] Configuring: {' '.join(cfg_cmd)}", flush=True)
    subprocess.run(cfg_cmd, check=True, env=env)

    build_cmd = ["cmake", "--build", str(build_dir), "--target", "strata-poly", "-j", str(jobs)]
    print(f"[{family}] Building: {' '.join(build_cmd)}", flush=True)
    subprocess.run(build_cmd, check=True, env=env)

    built = build_dir / "strata-poly"
    validate_elf_binary(built)
    return built


def _collect_rocm_libs(staged_bin: Path, rocm_root: Path, stage_dir: Path, archs: Sequence[str]) -> None:
    lib_out = stage_dir / "rocm" / "lib"
    lib_out.mkdir(parents=True, exist_ok=True)
    search_dirs = [rocm_root / "lib"]
    for opt in (
        rocm_root / "lib" / "llvm" / "lib",
        rocm_root / "lib" / "llvm" / "lib" / "x86_64-unknown-linux-gnu",
        rocm_root / "lib" / "rocm_sysdeps" / "lib",
    ):
        if opt.is_dir():
            search_dirs.append(opt)

    cmd = [sys.executable, str(COLLECT_LIBS_SCRIPT), "--binary", str(staged_bin)]
    for sdir in search_dirs:
        cmd.extend(["--search", str(sdir)])
    cmd.extend([
        "--also", "libamd_comgr.so*",
        "--also", "libhiprtc*.so*",
        "--out", str(lib_out),
    ])

    rocblas_lib = rocm_root / "lib" / "rocblas" / "library"
    if rocblas_lib.is_dir():
        cmd.extend(["--data", f"{rocblas_lib}=rocblas/library"])
    else:
        print(f"WARNING: rocBLAS library directory not found: {rocblas_lib}", file=sys.stderr)

    hipblaslt_lib = rocm_root / "lib" / "hipblaslt" / "library"
    if hipblaslt_lib.is_dir():
        cmd.extend(["--data", f"{hipblaslt_lib}=hipblaslt/library"])

    cmd.extend(["--data-arch", ",".join(archs)])
    subprocess.run(cmd, check=True, env=_rocm_env(rocm_root))


def _copy_kpack_files(rocm_root: Path, stage_dir: Path, archs: Sequence[str]) -> list[str]:
    """Copy `.kpack/blas_lib_<arch>.kpack` into `<stage>/kpack/` when present (ROCm 10.x layout)."""
    kp_candidates: list[Path] = []
    rocblas_so = rocm_root / "lib" / "librocblas.so.5"
    if rocblas_so.exists():
        kp_candidates.append(rocblas_so.resolve().parent.parent / ".kpack")
    kp_candidates.append(rocm_root / ".kpack")

    kp_dirs: list[Path] = []
    seen: set[Path] = set()
    for cand in kp_candidates:
        if cand.is_dir():
            real = cand.resolve()
            if real not in seen:
                seen.add(real)
                kp_dirs.append(real)

    copied: list[str] = []
    for arch in archs:
        for kp_dir in kp_dirs:
            src = kp_dir / f"blas_lib_{arch}.kpack"
            if src.is_file():
                dest_dir = stage_dir / "kpack"
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest_dir / src.name)
                copied.append(src.name)
                break
    return copied


def _patch_rpaths(stage_dir: Path, staged_bin: Path) -> None:
    patchelf = shutil.which("patchelf")
    if not patchelf:
        raise RuntimeError("patchelf is required to set relocatable RUNPATH on Linux HIP packages")
    lib_dir = stage_dir / "rocm" / "lib"
    if lib_dir.is_dir():
        for entry in sorted(lib_dir.iterdir()):
            if entry.is_symlink() or not entry.is_file():
                continue
            name = entry.name
            if name.endswith(".so") or ".so." in name:
                subprocess.run([patchelf, "--set-rpath", "$ORIGIN", str(entry)], check=True)
    subprocess.run([patchelf, "--set-rpath", "$ORIGIN:$ORIGIN/rocm/lib", str(staged_bin)], check=True)


def _stage_tuning_tables(rocm_root: Path, stage_dir: Path, archs: Sequence[str], *, require_tuning: bool) -> None:
    header = rocm_root / "include" / "hipblaslt" / "hipblaslt-version.h"
    if not header.is_file():
        msg = f"hipBLASLt version header missing ({header}); leaving hipblaslt_version=null"
        if require_tuning:
            raise FileNotFoundError(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
        return
    cmd = [
        sys.executable, str(STAGE_TUNING_SCRIPT),
        "--stage", str(stage_dir),
        "--archs", " ".join(archs),
        "--rocm", str(rocm_root),
    ]
    subprocess.run(cmd, check=True)


def _validate_arcname(rel: str) -> str:
    if not rel or rel.startswith("/") or rel.startswith("\\") or "\\" in rel:
        raise ValueError(f"unsafe archive member path: {rel!r}")
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unsafe archive member path: {rel!r}")
    return rel


def _add_regular_files_to_tar(tf: tarfile.TarFile, stage_dir: Path) -> None:
    root = stage_dir.resolve()
    entries: list[tuple[str, Path]] = []
    for p in stage_dir.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"refusing to pack symlink in HIP archive: {p}")
        if not p.is_file():
            continue
        rel = _validate_arcname(p.relative_to(stage_dir).as_posix())
        if not p.resolve().is_relative_to(root):
            raise ValueError(f"refusing to pack file escaping stage dir: {p}")
        entries.append((rel, p))
    entries.sort(key=lambda item: item[0])
    if not entries:
        raise ValueError(f"stage directory has no regular files to archive: {stage_dir}")

    for rel, p in entries:
        st = p.stat()
        ti = tarfile.TarInfo(name=rel)
        ti.size = st.st_size
        ti.mode = stat.S_IMODE(st.st_mode)
        ti.mtime = 0
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        ti.type = tarfile.REGTYPE
        with p.open("rb") as fh:
            tf.addfile(ti, fh)


def _pack_tar_gz_pigz(stage_dir: Path, tmp_path: Path, *, pigz_bin: str, jobs: int) -> None:
    cmd = [pigz_bin, "-1", "-p", str(max(1, jobs)), "-c"]
    with tmp_path.open("wb") as out_fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out_fh, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None
        stderr_chunks: list[bytes] = []

        def _drain() -> None:
            assert proc.stderr is not None
            try:
                stderr_chunks.append(proc.stderr.read())
            finally:
                proc.stderr.close()

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        write_exc: BaseException | None = None
        try:
            with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
                _add_regular_files_to_tar(tf, stage_dir)
        except BaseException as exc:
            write_exc = exc
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            rc = proc.wait()
            t.join(timeout=5)
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        if write_exc is not None:
            if rc != 0 and stderr_text:
                raise RuntimeError(f"pigz failed (exit {rc}): {stderr_text}") from write_exc
            raise write_exc
        if rc != 0:
            raise RuntimeError(f"pigz failed (exit {rc}): {stderr_text or 'no stderr output'}")


def _pack_stage_tar_gz(stage_dir: Path, archive_path: Path, *, jobs: int) -> str:
    """Pack regular files under `stage_dir` deterministically into `archive_path` and verify closure."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = archive_path.with_name(f".{archive_path.name}.tmp")
    tmp_path.unlink(missing_ok=True)
    pigz_bin = shutil.which("pigz")
    try:
        if pigz_bin:
            _pack_tar_gz_pigz(stage_dir, tmp_path, pigz_bin=pigz_bin, jobs=jobs)
            backend = "pigz"
        else:
            with tarfile.open(tmp_path, "w:gz", compresslevel=1) as tf:
                _add_regular_files_to_tar(tf, stage_dir)
            backend = "tarfile"

        size = tmp_path.stat().st_size
        if size >= TWO_GIB:
            raise RuntimeError(
                f"{archive_path.name} is {size} bytes, exceeding GitHub's 2 GiB ({TWO_GIB} bytes) per-asset limit"
            )

        uncovered = binary_deps.archive_uncovered(tmp_path)
        if uncovered:
            detail = ", ".join(f"{rel} -> {dep}" for rel, dep in uncovered[:10])
            more = f" (+{len(uncovered) - 10} more)" if len(uncovered) > 10 else ""
            raise RuntimeError(f"archive has uncovered ELF dependencies: {detail}{more}")

        os.replace(tmp_path, archive_path)
        return backend
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def build_metadata(
    *,
    family: str,
    archs: Sequence[str],
    rocm_version: str,
    src_hash: str,
    commit: str,
    tag: str = "",
) -> dict[str, object]:
    """Construct the `BUILD.json` payload matching `setup._poly_hip_matches()`."""
    meta: dict[str, object] = {
        "source": "release-hip",
        "backend": "hip",
        "platform": "linux-x64",
        "family": family,
        "version": setup.source_version(),
        "archs": list(archs),
        "rocm": rocm_version,
        "hipblaslt_version": None,
        "vision": "none",
        "lib_dirs": ["rocm/lib"],
        "src": src_hash,
        "commit": commit,
        "portable": True,
    }
    if tag:
        meta["polystrata"] = tag
    return meta


def package_family(
    family: str,
    *,
    rocm_root: Path,
    out_dir: Path,
    build_dir: Path | None = None,
    rocm_version: str | None = None,
    tag: str = "",
    commit: str | None = None,
    jobs: int | None = None,
    minimal_upstream: bool = True,
    hip_offload_compress: bool = True,
    compiler_launcher: str | None = "auto",
    clean: bool = False,
    stage_only: bool = False,
    require_tuning: bool = False,
    src_hash: str | None = None,
    build_bundle: bool = False,
    bundle_out_dir: Path | None = None,
    bundle_version: str | None = None,
    bundle_python_dir: Path | None = None,
    bundle_python_cache: Path | None = None,
    bundle_wheelhouse: Path | None = None,
    bundle_skip_python: bool = False,
    bundle_skip_deps: bool = False,
    hip_probe: bool = False,
    require_gpu: bool = False,
    collect_libs_fn: Callable[[Path, Path, Path, Sequence[str]], None] | None = None,
    stage_tuning_fn: Callable[..., None] | None = None,
    patch_rpaths_fn: Callable[[Path, Path], None] | None = None,
) -> dict[str, object]:
    """Build (unless `stage_only`), stage, verify, and archive one Linux HIP family."""
    fam = validate_family(family)
    archs = list(POLY_HIP_FAMILIES[fam])
    eff_src = src_hash if src_hash is not None else setup.source_hash(setup.ENGINE_SOURCES)
    eff_commit = detect_commit(commit)
    eff_rocm = Path(rocm_root)
    eff_rocm_ver = detect_rocm_version(eff_rocm, rocm_version)
    eff_jobs = jobs if jobs is not None else max(1, os.cpu_count() or 1)
    if isinstance(eff_jobs, bool) or not isinstance(eff_jobs, int) or eff_jobs < 1:
        raise ValueError(f"--jobs must be an integer >= 1 (got {jobs!r})")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    bdir = Path(build_dir) if build_dir is not None else out_path / f"build-hip-{fam}"

    if stage_only:
        built_bin = bdir / "strata-poly"
        validate_elf_binary(built_bin)
    else:
        built_bin = _build_strata_poly(
            fam,
            archs,
            eff_rocm,
            bdir,
            minimal_upstream=minimal_upstream,
            hip_offload_compress=hip_offload_compress,
            compiler_launcher=compiler_launcher,
            jobs=eff_jobs,
            clean=clean,
        )

    stage_dir = out_path / f"stage-hip-{fam}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    staged_bin = stage_dir / "strata-poly"
    shutil.copy2(built_bin, staged_bin)
    validate_elf_binary(staged_bin)

    strip_bin = shutil.which("strip")
    if strip_bin and not stage_only:
        subprocess.run([strip_bin, "--strip-unneeded", str(staged_bin)], check=True)
    os.chmod(staged_bin, 0o755)

    collector = _collect_rocm_libs if collect_libs_fn is None else collect_libs_fn
    collector(staged_bin, eff_rocm, stage_dir, archs)

    copied_kpack = _copy_kpack_files(eff_rocm, stage_dir, archs)

    rpath_patcher = _patch_rpaths if patch_rpaths_fn is None else patch_rpaths_fn
    rpath_patcher(stage_dir, staged_bin)

    bad_hsa = hip_runtime_check.check_folder(stage_dir)
    if bad_hsa:
        raise RuntimeError(
            "refusing to package Linux HIP release with known-broken ROCm runtime:\n  "
            + "\n  ".join(bad_hsa)
        )
    hip_probe_info: dict[str, object] | None = None
    if hip_probe or require_gpu:
        probe_bad, hip_probe_info = hip_runtime_check.probe_folder(stage_dir, require_gpu=require_gpu)
        if probe_bad:
            raise RuntimeError(
                "Linux HIP --hip-probe failed on staged ROCm runtime:\n  " + "\n  ".join(probe_bad)
            )

    if DEFAULT_PROFILE.is_file():
        prof_dir = stage_dir / "profiles"
        prof_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DEFAULT_PROFILE, prof_dir / DEFAULT_PROFILE.name)

    meta = build_metadata(
        family=fam,
        archs=archs,
        rocm_version=eff_rocm_ver,
        src_hash=eff_src,
        commit=eff_commit,
        tag=tag.strip(),
    )
    build_json_path = stage_dir / "BUILD.json"
    build_json_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")

    tuner = _stage_tuning_tables if stage_tuning_fn is None else stage_tuning_fn
    tuner(eff_rocm, stage_dir, archs, require_tuning=require_tuning)

    final_meta = json.loads(build_json_path.read_text(encoding="utf-8"))
    archive_path = out_path / asset_name(fam, eff_src)
    gzip_backend = _pack_stage_tar_gz(stage_dir, archive_path, jobs=eff_jobs)

    digest = sha256_file(archive_path)
    sha_path = archive_path.with_name(archive_path.name + ".sha256")
    _write_text_atomic(sha_path, f"{digest}  {archive_path.name}\n")

    bundle_info: dict[str, object] | None = None
    if build_bundle:
        bundle_info = pb.build_polystrata_bundle(
            bundle_platform_name(fam),
            stage_dir,
            Path(bundle_out_dir) if bundle_out_dir is not None else out_path,
            REPO_ROOT,
            version=bundle_version or tag.strip() or None,
            python_dir=bundle_python_dir,
            python_cache=bundle_python_cache,
            skip_python=bundle_skip_python,
            skip_deps=bundle_skip_deps,
            wheelhouse=bundle_wheelhouse,
            engine_tree=True,
            write_manifest=False,
            commit=eff_commit,
        )

    out_rec: dict[str, object] = {
        "family": fam,
        "archs": archs,
        "src": eff_src,
        "rocm": eff_rocm_ver,
        "hipblaslt_version": final_meta.get("hipblaslt_version"),
        "kpack": copied_kpack,
        "gzip_backend": gzip_backend,
        "stage_dir": str(stage_dir),
        "archive": str(archive_path),
        "sha256_file": str(sha_path),
        "sha256": digest,
        "bytes": archive_path.stat().st_size,
        "build_json": final_meta,
    }
    if bundle_info is not None:
        out_rec["bundle"] = bundle_info
    if hip_probe_info is not None:
        out_rec["hip_probe"] = hip_probe_info
    return out_rec


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--family",
        action="append",
        default=[],
        help=f"HIP GPU family to build (repeatable or comma-separated: {', '.join(POLY_HIP_FAMILIES)})",
    )
    ap.add_argument(
        "--families",
        default=None,
        help=f"Comma-separated HIP GPU families (default: all 5: {', '.join(POLY_HIP_FAMILIES)})",
    )
    ap.add_argument("--rocm-root", type=Path, default=Path("/opt/rocm"), help="ROCm installation root")
    ap.add_argument("--rocm-version", default=None, help="Explicit ROCm version string for BUILD.json")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for stage folders, archives, and .sha256")
    ap.add_argument("--build-dir", type=Path, default=None, help="Explicit CMake build dir (single family only)")
    ap.add_argument("--tag", default="", help="PolyStrata release tag recorded in BUILD.json")
    ap.add_argument("--commit", default=None, help="40-hex commit SHA recorded in BUILD.json")
    ap.add_argument("--jobs", type=int, default=None, help="Parallel build/compression jobs (default: cpu count)")
    ap.add_argument(
        "--compiler-launcher",
        default="auto",
        help="Compiler launcher: auto|none|ccache|<path> (default: auto; sccache is refused)",
    )
    ap.add_argument(
        "--minimal-upstream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable -DSTRATA_POLY_MINIMAL_UPSTREAM=ON (default: on)",
    )
    ap.add_argument(
        "--hip-offload-compress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable -DSTRATA_POLY_HIP_OFFLOAD_COMPRESS=ON (default: on)",
    )
    ap.add_argument("--clean", action="store_true", help="Remove existing family build dir before configuring")
    ap.add_argument("--stage-only", action="store_true", help="Skip compile and stage from existing build dir")
    ap.add_argument("--skip-clean-check", action="store_true", help="Skip git clean check for ENGINE_SOURCES")
    ap.add_argument("--require-tuning", action="store_true", help="Fail if hipblaslt-version.h is missing")
    ap.add_argument(
        "--hip-probe",
        action="store_true",
        help="Run isolated env -i hsa_init() + hipGetDeviceCount() probe against staged ROCm libs when /dev/kfd exists",
    )
    ap.add_argument(
        "--require-gpu",
        action="store_true",
        help="Implies --hip-probe: fail if /dev/kfd is absent or 0 HIP GPUs are detected",
    )
    ap.add_argument(
        "--bundle",
        action="store_true",
        help="Also build self-contained polystrata-linux-x86_64-hip-<family>.tar.gz installer bundle(s)",
    )
    ap.add_argument("--bundle-out", type=Path, default=None, help="Output directory for self-contained bundles (default: --out)")
    ap.add_argument("--bundle-version", default=None, help="Version recorded in self-contained bundle VERSION/BUILD.json")
    ap.add_argument("--python-runtime", type=Path, default=None, help="Standalone CPython dir/archive for --bundle")
    ap.add_argument("--python-cache", type=Path, default=None, help="Cache dir for pinned CPython download in --bundle")
    ap.add_argument("--wheelhouse", type=Path, default=None, help="Offline wheelhouse for locked deps in --bundle")
    ap.add_argument("--skip-python", action="store_true", help="With --bundle: omit bundled CPython runtime")
    ap.add_argument("--skip-deps", action="store_true", help="With --bundle: skip locked wheel install")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved build plan without compiling or packing")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    spec: list[str] = list(args.family)
    if args.families:
        spec.append(args.families)
    try:
        families = parse_families(spec if spec else None)
    except ValueError as exc:
        print(f"make_poly_hip_linux_release: {exc}", file=sys.stderr)
        return 2

    if args.build_dir is not None and len(families) != 1:
        print("make_poly_hip_linux_release: --build-dir can only be used with a single family", file=sys.stderr)
        return 2

    if args.jobs is not None and args.jobs < 1:
        print(f"make_poly_hip_linux_release: --jobs must be >= 1 (got {args.jobs})", file=sys.stderr)
        return 2

    eff_src = setup.source_hash(setup.ENGINE_SOURCES)
    try:
        eff_commit = detect_commit(args.commit)
    except ValueError as exc:
        print(f"make_poly_hip_linux_release: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        eff_rocm = Path(args.rocm_root)
        eff_rocm_ver = detect_rocm_version(eff_rocm, args.rocm_version)
        eff_jobs = args.jobs if args.jobs is not None else max(1, os.cpu_count() or 1)
        launcher_path, launcher_defs = resolve_hip_launcher(args.compiler_launcher)
        plan = []
        for fam in families:
            archs = list(POLY_HIP_FAMILIES[fam])
            bdir = Path(args.build_dir) if args.build_dir is not None else Path(args.out) / f"build-hip-{fam}"
            cmake_defs = build_cmake_defs(
                archs,
                eff_rocm,
                minimal_upstream=args.minimal_upstream,
                hip_offload_compress=args.hip_offload_compress,
                launcher_defs=launcher_defs,
            )
            plan_item: dict[str, object] = {
                "family": fam,
                "archs": archs,
                "asset": asset_name(fam, eff_src),
                "archive_path": str(Path(args.out) / asset_name(fam, eff_src)),
                "build_dir": str(bdir),
                "stage_dir": str(Path(args.out) / f"stage-hip-{fam}"),
                "rocm_root": str(eff_rocm),
                "rocm_version": eff_rocm_ver,
                "jobs": eff_jobs,
                "compiler_launcher": launcher_path,
                "cmake_defs": cmake_defs,
                "build_json": build_metadata(
                    family=fam,
                    archs=archs,
                    rocm_version=eff_rocm_ver,
                    src_hash=eff_src,
                    commit=eff_commit,
                    tag=args.tag.strip(),
                ),
            }
            if args.bundle:
                b_out = Path(args.bundle_out) if args.bundle_out is not None else Path(args.out)
                plan_item["bundle_platform"] = bundle_platform_name(fam)
                plan_item["bundle_asset"] = bundle_asset_name(fam)
                plan_item["bundle_archive_path"] = str(b_out / bundle_asset_name(fam))
            plan.append(plan_item)
        payload = {"dry_run": True, "src": eff_src, "commit": eff_commit, "families": plan}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            for item in plan:
                print(f"[dry-run] {item['family']} ({', '.join(item['archs'])}) -> {item['asset']}")
        return 0

    if not args.skip_clean_check:
        check_engine_sources_clean()

    results = []
    for fam in families:
        res = package_family(
            fam,
            rocm_root=args.rocm_root,
            out_dir=args.out,
            build_dir=args.build_dir,
            rocm_version=args.rocm_version,
            tag=args.tag,
            commit=eff_commit,
            jobs=args.jobs,
            minimal_upstream=args.minimal_upstream,
            hip_offload_compress=args.hip_offload_compress,
            compiler_launcher=args.compiler_launcher,
            clean=args.clean,
            stage_only=args.stage_only,
            require_tuning=args.require_tuning,
            src_hash=eff_src,
            build_bundle=args.bundle,
            bundle_out_dir=args.bundle_out,
            bundle_version=args.bundle_version,
            bundle_python_dir=args.python_runtime,
            bundle_python_cache=args.python_cache,
            bundle_wheelhouse=args.wheelhouse,
            bundle_skip_python=args.skip_python,
            bundle_skip_deps=args.skip_deps,
            hip_probe=args.hip_probe,
            require_gpu=args.require_gpu,
        )
        results.append(res)

    if args.json:
        print(json.dumps({"dry_run": False, "src": eff_src, "commit": eff_commit, "families": results}, indent=2))
    else:
        for res in results:
            print(f"{res['archive']}\n  {res['bytes']:,} bytes, sha256 {res['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

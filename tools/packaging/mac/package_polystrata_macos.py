#!/usr/bin/env python3
"""Build and strictly verify the self-contained PolyStrata macOS arm64 tarball.

Build mode (default):
    python3 tools/packaging/mac/package_polystrata_macos.py \\
        --engine-dir /path/to/engine-bins --out /path/to/out [--version 0.2.20] \\
        [--python-dir /path/to/python | --skip-python] [--skip-deps] [--flat]

Verify mode:
    python3 tools/packaging/mac/package_polystrata_macos.py \\
        --verify /path/to/polystrata-macos-arm64.tar.gz [--no-require-python] [--json]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

MAC_DIR = Path(__file__).resolve().parent
PACKAGING_DIR = MAC_DIR.parent
REPO_ROOT_DEFAULT = MAC_DIR.parents[2]
for _p in (str(MAC_DIR), str(PACKAGING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import package_terminal as pt  # noqa: E402
import verify_poly_archive as vpa  # noqa: E402

PLATFORM = "macos-arm64"
PYTHON_TARGET = "darwin-arm64"
ARCHIVE_NAME = "polystrata-macos-arm64.tar.gz"
MAX_ARCHIVE_BYTES = vpa.MAX_ARCHIVE_BYTES
QUANT_HEADER_REL = vpa.QUANT_HEADER_REL
METAL_SRC_REL = vpa.METAL_SRC_REL
COMPLETIONS_REL = Path("tools/packaging/completions")
_QUANT_HEADER_RE = vpa._QUANT_HEADER_RE
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")

COMPLETION_FILES = ("polystrata.bash", "_polystrata", "polystrata.fish")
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

REQUIRED_FILES = (
    "bin/polystrata",
    "engine/strata-poly",
    "engine/strata-vision",
    "engine/metal/strata-quant-common.h",
    "terminal/polystrata.py",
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

REQUIRED_EXECUTABLES = ("bin/polystrata", "engine/strata-poly", "engine/strata-vision")

LAUNCHER_SCRIPT = """#!/bin/sh
# Self-contained PolyStrata launcher for macOS arm64.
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
      /opt/homebrew/bin/python3 \\
      /usr/local/bin/python3 \\
      /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \\
      /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \\
      /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \\
      /Library/Frameworks/Python.framework/Versions/3.10/bin/python3; do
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


def _is_ignored_name(name: str) -> bool:
    return (
        name in ("__pycache__", ".DS_Store", "__MACOSX")
        or name.startswith("._")
        or name.endswith((".pyc", ".pyo"))
    )


def _copy_ignore(_directory: str, names: list[str]) -> set[str]:
    return {n for n in names if _is_ignored_name(n)}


def _is_serve_test_name(name: str) -> bool:
    return (
        name == "tests"
        or name.startswith("test_")
        or name.endswith(("_test.py", "_test.js", "_test.mjs", ".test.js", ".test.mjs"))
    )


def _serve_ignore(_directory: str, names: list[str]) -> set[str]:
    return {n for n in names if _is_ignored_name(n) or _is_serve_test_name(n)}


def _extract_tar_safely(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        members = tf.getmembers()
        for member in members:
            raw = member.name.replace("\\", "/")
            if raw.startswith("/") or ".." in [s for s in raw.split("/") if s]:
                raise ValueError(f"unsafe member path in {archive_path}: {member.name}")
            if member.islnk():
                raise ValueError(f"hardlink not allowed in {archive_path}: {member.name}")
            if member.issym():
                if member.linkname.startswith("/") or "\\" in member.linkname:
                    raise ValueError(f"unsafe symlink in {archive_path}: {member.name} -> {member.linkname}")
                parent = posixpath.dirname(raw.lstrip("./"))
                resolved = posixpath.normpath(posixpath.join(parent, member.linkname))
                if resolved == ".." or resolved.startswith("../"):
                    raise ValueError(f"escaping symlink in {archive_path}: {member.name} -> {member.linkname}")
            target = (dest_resolved / raw).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise ValueError(f"member escapes extraction root: {member.name}")
        for member in members:
            if any(_is_ignored_name(part) for part in member.name.replace("\\", "/").split("/") if part):
                continue
            tf.extract(member, path=dest_dir, set_attrs=True)


def _stage_python(
    stage_root: Path,
    staging_parent: Path,
    python_dir: Path | None,
    python_cache: Path | None,
    skip_python: bool,
    skip_deps: bool,
    wheelhouse: Path | None = None,
) -> tuple[bool, bool, dict]:
    pin = dict(pt.PYTHON_PINS[PYTHON_TARGET])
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
        if not src.is_dir():
            raise FileNotFoundError(f"--python-dir does not exist or is not a directory: {src}")
        if (src / "bin" / "python3").exists() or (src / "bin" / "python3").is_symlink():
            copy_src = src
        elif (src / "python" / "bin" / "python3").exists() or (src / "python" / "bin" / "python3").is_symlink():
            copy_src = src / "python"
        else:
            raise FileNotFoundError(f"--python-dir does not contain bin/python3: {src}")
        shutil.copytree(copy_src, dest_py, symlinks=True, ignore=_copy_ignore)
    else:
        cache = python_cache.resolve() if python_cache else Path(tempfile.gettempdir()) / "polystrata-packaging-cache"
        cache.mkdir(parents=True, exist_ok=True)
        py_archive = pt.fetch_python(PYTHON_TARGET, cache)
        _extract_tar_safely(py_archive, stage_root)

    py_bin = dest_py / "bin" / "python3"
    if not (py_bin.exists() or py_bin.is_symlink()):
        raise FileNotFoundError(f"staged python runtime missing bin/python3 at {py_bin}")
    if py_bin.is_file() and not py_bin.is_symlink():
        py_bin.chmod(py_bin.stat().st_mode | 0o755)

    deps_installed = False
    if not skip_deps:
        try:
            current_target = pt.host_target()
        except SystemExit:
            current_target = sys.platform
        if current_target != PYTHON_TARGET:
            raise RuntimeError(
                f"installing locked {PYTHON_TARGET} wheels requires a {PYTHON_TARGET} host "
                f"(current host: {current_target}); pass --skip-deps for cross-platform layout checks"
            )
        lock_file = pt.lock_for(PYTHON_TARGET)
        pt.install_locked(py_bin, lock_file, stage_root, wheelhouse.resolve() if wheelhouse else None)
        pt.drop_build_path_launchers(stage_root, staging_parent, PYTHON_TARGET)
        pt.drop_pip(stage_root, PYTHON_TARGET)
        pt.add_sitecustomize(stage_root, PYTHON_TARGET)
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


def _write_deterministic_tar_gz(source_root: Path, out_path: Path, top_prefix: str) -> None:
    entries: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(source_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not _is_ignored_name(d))
        filenames = sorted(f for f in filenames if not _is_ignored_name(f))
        cur = Path(dirpath)
        rel_dir = cur.relative_to(source_root).as_posix()
        if rel_dir != ".":
            entries.append((f"{top_prefix}/{rel_dir}" if top_prefix else rel_dir, cur))
        elif top_prefix:
            entries.append((top_prefix, cur))
        for fname in filenames:
            fpath = cur / fname
            rel_file = fpath.relative_to(source_root).as_posix()
            entries.append((f"{top_prefix}/{rel_file}" if top_prefix else rel_file, fpath))

    entries.sort(key=lambda item: item[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        with tmp_path.open("wb") as raw, \
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz, \
                tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for arcname, fspath in entries:
                st = os.lstat(fspath)
                ti = tarfile.TarInfo(name=arcname)
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                if stat.S_ISLNK(st.st_mode):
                    ti.type = tarfile.SYMTYPE
                    ti.linkname = os.readlink(fspath)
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
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def build_polystrata_macos_archive(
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
    flat: bool = False,
    commit: str | None = None,
) -> dict:
    repo_root = repo_root.resolve()
    engine_dir = engine_dir.resolve()
    out_dir = out_dir.resolve()

    ver = (version or detect_version(repo_root)).strip().lstrip("v")
    if not _VERSION_RE.match(ver) or ".." in ver:
        raise ValueError(f"invalid version string: {ver!r}")

    for binary in ("strata-poly", "strata-vision"):
        bin_path = engine_dir / binary
        if not bin_path.is_file():
            raise FileNotFoundError(f"missing required engine binary: {bin_path}")

    quant_src = repo_root / QUANT_HEADER_REL
    if not quant_src.is_file():
        raise FileNotFoundError(f"missing quant header in repository: {quant_src}")
    quant_bytes = quant_src.read_bytes()
    if not _QUANT_HEADER_RE.search(quant_bytes):
        raise ValueError(f"quant header is not full header text (missing #ifndef GGML_COMMON_DECL): {quant_src}")

    metal_dir = repo_root / METAL_SRC_REL
    metal_files = sorted(metal_dir.glob("*.metal"))
    if not metal_files:
        raise FileNotFoundError(f"no .metal shaders found in {metal_dir}")

    comp_dir = repo_root / COMPLETIONS_REL
    for cname in COMPLETION_FILES:
        if not (comp_dir / cname).is_file():
            raise FileNotFoundError(f"missing shell completion file: {comp_dir / cname}")

    license_src = repo_root / "LICENSE"
    if not license_src.is_file():
        raise FileNotFoundError(f"missing LICENSE at {license_src}")

    term_src = repo_root / "terminal"
    for req_term in ("polystrata.py", "requirements.txt"):
        if not (term_src / req_term).is_file():
            raise FileNotFoundError(f"missing terminal file: {term_src / req_term}")

    with tempfile.TemporaryDirectory(prefix="polystrata-macos-stage-") as td:
        staging_parent = Path(td)
        stage = staging_parent / "bundle"
        stage.mkdir(parents=True)

        # 1. Python runtime (+ locked wheel install when not skipped)
        python_bundled, deps_installed, python_meta = _stage_python(
            stage, staging_parent, python_dir, python_cache, skip_python, skip_deps, wheelhouse,
        )

        # 2. bin/polystrata launcher
        bin_dir = stage / "bin"
        bin_dir.mkdir(parents=True)
        launcher = bin_dir / "polystrata"
        launcher.write_text(LAUNCHER_SCRIPT, encoding="utf-8", newline="\n")
        launcher.chmod(0o755)

        # 3. engine binaries + Metal shaders + quant header
        eng_out = stage / "engine"
        metal_out = eng_out / "metal"
        metal_out.mkdir(parents=True)
        for binary in ("strata-poly", "strata-vision"):
            dst = eng_out / binary
            shutil.copy2(engine_dir / binary, dst)
            dst.chmod(0o755)
        for mf in metal_files:
            shutil.copy2(mf, metal_out / mf.name)
            (metal_out / mf.name).chmod(0o644)
        qh_dst = metal_out / "strata-quant-common.h"
        qh_dst.write_bytes(quant_bytes)
        qh_dst.chmod(0o644)

        # 4. terminal code (with transitive local tools imports such as highlight.py, terminal/data, and no serve tests)
        term_out = stage / "terminal"
        term_out.mkdir(parents=True)
        shutil.copy2(term_src / "polystrata.py", term_out / "polystrata.py")
        shutil.copy2(term_src / "requirements.txt", term_out / "requirements.txt")
        if (term_src / "polystrata_cli").is_dir():
            shutil.copytree(term_src / "polystrata_cli", term_out / "polystrata_cli", ignore=_copy_ignore)
        for sub in TERMINAL_CORE_DIRS:
            src_sub = term_src / sub
            if not src_sub.is_dir():
                raise FileNotFoundError(f"missing terminal directory: {src_sub}")
            ign = _serve_ignore if sub == "serve" else _copy_ignore
            shutil.copytree(src_sub, term_out / sub, ignore=ign)
        if (term_src / "data").is_dir():
            shutil.copytree(term_src / "data", term_out / "data", ignore=_copy_ignore)

        seed_tools = tuple(name for name in TERMINAL_SEED_TOOLS if (term_src / "tools" / f"{name}.py").is_file())
        resolved_tools = pt.local_imports(term_src, seed_tools)
        tools_out = term_out / "tools"
        tools_out.mkdir(parents=True)
        for mod_name in resolved_tools:
            src_tool = term_src / "tools" / f"{mod_name}.py"
            dst_tool = tools_out / f"{mod_name}.py"
            dst_tool.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_tool, dst_tool)

        # 5. shell completions
        comp_out = stage / "share" / "completions"
        comp_out.mkdir(parents=True)
        for cname in COMPLETION_FILES:
            dst = comp_out / cname
            shutil.copy2(comp_dir / cname, dst)
            dst.chmod(0o644)

        # 6. VERSION, LICENSE, BUILD.json
        (stage / "VERSION").write_text(f"{ver}\n", encoding="utf-8", newline="\n")
        shutil.copy2(license_src, stage / "LICENSE")
        build_meta = {
            "name": "polystrata",
            "version": ver,
            "platform": PLATFORM,
            "commit": detect_commit(repo_root, commit),
            "python_bundled": python_bundled,
            "deps_installed": deps_installed,
            "python": python_meta,
            "metal_shader_count": len(metal_files),
            "strata_quant_common_h_sha256": hashlib.sha256(quant_bytes).hexdigest(),
            "terminal_tools": resolved_tools,
            "completions": list(COMPLETION_FILES),
        }
        (stage / "BUILD.json").write_text(
            json.dumps(build_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
        )

        # 7. Deterministic tar.gz + .sha256 + manifest
        out_dir.mkdir(parents=True, exist_ok=True)
        archive_path = out_dir / ARCHIVE_NAME
        top_prefix = "" if flat else f"polystrata-{ver}-{PLATFORM}"
        _write_deterministic_tar_gz(stage, archive_path, top_prefix)

    digest = sha256_file(archive_path)
    size_bytes = archive_path.stat().st_size
    sha_path = out_dir / f"{ARCHIVE_NAME}.sha256"
    sha_path.write_text(f"{digest}  {ARCHIVE_NAME}\n", encoding="utf-8", newline="\n")
    manifest_line = f"{PLATFORM} {ver} {ARCHIVE_NAME} {digest} {size_bytes}\n"
    manifest_path = out_dir / "polystrata-manifest.txt"
    manifest_path.write_text(manifest_line, encoding="utf-8", newline="\n")

    ok, errors, verify_info = verify_polystrata_macos_archive(
        archive_path, repo_root, require_python=python_bundled,
    )
    if not ok:
        raise RuntimeError(f"built archive failed strict verification: {errors}")

    return {
        "archive": str(archive_path),
        "sha256_file": str(sha_path),
        "manifest_file": str(manifest_path),
        "manifest_line": manifest_line.strip(),
        "version": ver,
        "platform": PLATFORM,
        "sha256": digest,
        "bytes": size_bytes,
        "python_bundled": python_bundled,
        "deps_installed": deps_installed,
        "verify": verify_info,
    }


def _has_traversal(raw_name: str) -> bool:
    if not raw_name:
        return False
    if raw_name.startswith("/") or "\\" in raw_name:
        return True
    return ".." in [p for p in raw_name.split("/") if p]


def _resolve_symlink_inside(rel_member: str, linkname: str) -> str | None:
    if not linkname or linkname.startswith("/") or "\\" in linkname:
        return None
    parent = posixpath.dirname(rel_member)
    resolved = posixpath.normpath(posixpath.join(parent, linkname) if parent else linkname)
    if resolved in (".", "..") or resolved.startswith("../") or resolved.startswith("/"):
        return None
    return resolved


def verify_polystrata_macos_archive(
    archive_path: Path,
    repo_root: Path = REPO_ROOT_DEFAULT,
    *,
    require_python: bool = True,
) -> tuple[bool, list[str], dict]:
    """Strictly verify a PolyStrata macOS arm64 .tar.gz archive directly via tarfile."""
    archive_path = Path(archive_path)
    repo_root = Path(repo_root)
    errors: list[str] = []
    info: dict = {"archive": str(archive_path), "require_python": require_python}

    if not archive_path.is_file():
        return False, [f"archive not found: {archive_path}"], info

    size_bytes = archive_path.stat().st_size
    info["bytes"] = size_bytes
    if size_bytes >= MAX_ARCHIVE_BYTES:
        errors.append(f"archive exceeds 2 GiB limit ({size_bytes} bytes)")

    quant_src = repo_root / QUANT_HEADER_REL
    if not quant_src.is_file():
        errors.append(f"repo quant header missing: {quant_src}")
        quant_bytes = None
    else:
        quant_bytes = quant_src.read_bytes()
        if not _QUANT_HEADER_RE.search(quant_bytes):
            errors.append(f"repo quant header is not full header text: {quant_src}")

    metal_dir = repo_root / METAL_SRC_REL
    expected_metals = sorted(p.name for p in metal_dir.glob("*.metal")) if metal_dir.is_dir() else []
    if not expected_metals:
        errors.append(f"no .metal sources found under {metal_dir}")

    raw_members: list[tuple[str, tarfile.TarInfo]] = []
    traversal: list[str] = []
    appledouble: list[str] = []
    junk_files: list[str] = []
    hardlinks: list[str] = []

    try:
        tf_ctx = tarfile.open(archive_path, "r:gz")
    except (OSError, tarfile.TarError) as exc:
        return False, [f"cannot open archive as tar.gz: {exc}"], info

    with tf_ctx as tf:
        for member in tf.getmembers():
            if _has_traversal(member.name):
                traversal.append(member.name)
            norm = vpa._norm_member(member.name)
            if not norm:
                continue
            parts = norm.split("/")
            base = parts[-1]
            if base.startswith("._") or "__MACOSX" in parts:
                appledouble.append(norm)
            elif base == ".DS_Store" or "__pycache__" in parts or base.endswith((".pyc", ".pyo")):
                junk_files.append(norm)
            if member.islnk():
                hardlinks.append(norm)
            raw_members.append((norm, member))

        if traversal:
            errors.append(f"path traversal entries found ({len(traversal)}): {traversal[:5]}")
        if appledouble:
            errors.append(f"AppleDouble entries found ({len(appledouble)}): {appledouble[:5]}")
        if junk_files:
            errors.append(f"disallowed cache/metadata entries found ({len(junk_files)}): {junk_files[:5]}")
        if hardlinks:
            errors.append(f"hardlink entries found ({len(hardlinks)}): {hardlinks[:5]}")

        top_segments = {norm.split("/", 1)[0] for norm, _ in raw_members}
        prefix = ""
        if len(top_segments) == 1:
            candidate = next(iter(top_segments))
            if any("/" in norm for norm, _ in raw_members) and candidate not in ("bin", "engine", "terminal", "python", "share"):
                prefix = candidate + "/"
        info["top_prefix"] = prefix.rstrip("/")

        files_in_tar: dict[str, tarfile.TarInfo] = {}
        symlinks_in_tar: dict[str, str] = {}
        escaping_symlinks: list[str] = []

        for norm, member in raw_members:
            rel = norm[len(prefix):] if prefix and norm.startswith(prefix) else ("" if prefix and norm == prefix.rstrip("/") else norm)
            if not rel:
                continue
            if member.isfile():
                files_in_tar[rel] = member
            elif member.issym():
                if _resolve_symlink_inside(norm, member.linkname) is None or _resolve_symlink_inside(rel, member.linkname) is None:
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
            errors.append(f"escaping symlink entries found ({len(escaping_symlinks)}): {escaping_symlinks[:5]}")

        for req in REQUIRED_FILES:
            if req not in files_in_tar:
                errors.append(f"missing required archive entry: {req}")

        for exe in REQUIRED_EXECUTABLES:
            m = files_in_tar.get(exe)
            if m is not None and (m.mode & 0o111) == 0:
                errors.append(f"required executable missing +x permission bit: {exe} (mode={oct(m.mode)})")

        serve_tests = [
            k for k in files_in_tar
            if k.startswith("terminal/serve/") and _is_serve_test_name(k.rsplit("/", 1)[-1])
        ]
        if serve_tests:
            errors.append(f"unexpected test files under terminal/serve/: {serve_tests[:5]}")

        bundled_metals = sorted(
            k.split("/", 2)[2]
            for k in files_in_tar
            if k.startswith("engine/metal/") and k.endswith(".metal") and k.count("/") == 2
        )
        info["metal_files_bundled"] = len(bundled_metals)
        missing_metals = [m for m in expected_metals if f"engine/metal/{m}" not in files_in_tar]
        if missing_metals:
            errors.append(f"missing Metal shader(s) under engine/metal/: {missing_metals[:10]}")

        qh_member = files_in_tar.get("engine/metal/strata-quant-common.h")
        if qh_member is not None:
            fh = tf.extractfile(qh_member)
            qh_data = fh.read() if fh is not None else b""
            info["strata_quant_common_h_bytes"] = len(qh_data)
            info["strata_quant_common_h_sha256"] = hashlib.sha256(qh_data).hexdigest()
            if not _QUANT_HEADER_RE.search(qh_data):
                errors.append("engine/metal/strata-quant-common.h is not full quant header text")
            elif quant_bytes is not None and qh_data != quant_bytes:
                errors.append("engine/metal/strata-quant-common.h differs from engine/include/strata/quant/strata-quant-common.h")
            info["strata_quant_common_h_bundled"] = bool(_QUANT_HEADER_RE.search(qh_data)) and (
                quant_bytes is None or qh_data == quant_bytes
            )
        else:
            info["strata_quant_common_h_bundled"] = False

        build_json: dict | None = None
        bj_member = files_in_tar.get("BUILD.json")
        if bj_member is not None:
            fh = tf.extractfile(bj_member)
            try:
                build_json = json.loads((fh.read() if fh is not None else b"").decode("utf-8"))
                if not isinstance(build_json, dict):
                    errors.append("BUILD.json root must be a JSON object")
                    build_json = None
                else:
                    info["build_json"] = build_json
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

    return len(errors) == 0, errors, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or strictly verify the self-contained PolyStrata macOS arm64 tarball.")
    ap.add_argument("--verify", type=Path, default=None, help="Verify an existing polystrata-macos-arm64.tar.gz archive")
    ap.add_argument("--engine-dir", type=Path, default=None, help="Directory holding strata-poly and strata-vision binaries")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for tarball, .sha256, and manifest")
    ap.add_argument("--repo", type=Path, default=REPO_ROOT_DEFAULT, help="PolyStrata repository root")
    ap.add_argument("--version", default=None, help="Release version string (default: inferred from repo)")
    ap.add_argument("--python-dir", type=Path, default=None, help="Existing standalone CPython directory to bundle")
    ap.add_argument("--python-cache", type=Path, default=None, help="Cache directory for pinned CPython download")
    ap.add_argument("--wheelhouse", type=Path, default=None, help="Offline wheelhouse for locked runtime deps")
    ap.add_argument("--skip-python", action="store_true", help="Omit bundled Python runtime (layout/CI test only)")
    ap.add_argument("--skip-deps", action="store_true", help="Skip locked wheel installation into bundled Python (layout/cross-platform tests only)")
    ap.add_argument("--no-require-python", action="store_true", help="With --verify: do not require python/bin/python3")
    ap.add_argument("--flat", action="store_true", help="Do not wrap archive entries in a top-level polystrata-<ver>-macos-arm64/ directory")
    ap.add_argument("--commit", default=None, help="Build commit SHA recorded in BUILD.json")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    if args.verify is not None:
        ok, errors, info = verify_polystrata_macos_archive(
            args.verify, args.repo, require_python=not args.no_require_python,
        )
        if args.json:
            print(json.dumps({"ok": ok, "errors": errors, "info": info}, indent=2))
        else:
            status = "PASS" if ok else "FAIL"
            print(
                f"[{status}] {args.verify.name}: files={info.get('file_count', 0)} "
                f"metals={info.get('metal_files_bundled', 0)} "
                f"quant_h={info.get('strata_quant_common_h_bundled', False)}"
            )
            for err in errors:
                print(f"  ERROR: {err}", file=sys.stderr)
        return 0 if ok else 1

    if args.engine_dir is None or args.out is None:
        ap.error("--engine-dir and --out are required unless --verify is passed")

    result = build_polystrata_macos_archive(
        args.engine_dir,
        args.out,
        args.repo,
        version=args.version,
        python_dir=args.python_dir,
        python_cache=args.python_cache,
        skip_python=args.skip_python,
        skip_deps=args.skip_deps,
        wheelhouse=args.wheelhouse,
        flat=args.flat,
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

"""Safe self-updater (`polystrata update`) and non-blocking startup update notifications."""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import ntpath
import os
import posixpath
import re
import shutil
import socket
import stat
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Mapping, Sequence

from strata_control import paths as control_paths
from strata_control import sysinfo

from .probe import is_loopback_host

DEFAULT_RELEASE_API = "https://api.github.com/repos/simplexai-labs/PolyStrata/releases/latest"
DEFAULT_RELEASE_TAG_API = "https://api.github.com/repos/simplexai-labs/PolyStrata/releases/tags/{tag}"
MAX_EXTRACT_FILES = 50_000
MAX_EXTRACT_BYTES = 2 * 1024 * 1024 * 1024
UPDATE_CHECK_TTL_S = 86_400
_BG_CHECK_TIMEOUT_S = 1.5
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_VERSION_RE = re.compile(
    r"^[vV]?(\d+(?:\.\d+)*)(?!\.\d)(?:([-._])([0-9A-Za-z][0-9A-Za-z._-]*)|([A-Za-z][0-9A-Za-z._-]*))?$",
    re.ASCII,
)
_POLY_SUFFIX_RE = re.compile(
    r"^poly\.(\d+(?:\.\d+)*)(?!\.\d)(?:[-._]([0-9A-Za-z][0-9A-Za-z._-]*))?$",
    re.ASCII,
)
_BUILD_META_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]*$", re.ASCII)
_PRE_TOKEN_RE = re.compile(r"\d+|[^\d._-]+", re.ASCII)
_SAFE_VERSION_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._+-]{0,63}$")
_HOMEBREW_PREFIXES = (
    "/opt/homebrew/",
    "/usr/local/Cellar/",
    "/usr/local/opt/",
    "/home/linuxbrew/.linuxbrew/",
)
_CHECKSUM_ASSET_NAMES = frozenset(
    {"sha256sums.txt", "checksums.txt", "install-manifest.txt", "polystrata-manifest.txt"}
)
_MANIFEST_ASSET_NAMES = frozenset({"polystrata-manifest.txt", "install-manifest.txt"})
_ENGINE_ASSET_MARKERS = ("-engine-", "strata-engine", "-dsv41-", "-cuda", "-hip", "-metal", "-sycl", "-rocm")
_MAX_ZIP_SYMLINK_BYTES = 4096
_ENTRYPOINT_CANDIDATES = (
    Path("bin/polystrata"),
    Path("bin/polystrata.cmd"),
    Path("bin/polystrata.exe"),
    Path("polystrata.py"),
    Path("terminal/polystrata.py"),
)


class UpdateError(RuntimeError):
    """Structured error raised during update discovery, verification, extraction, or switch."""

    def __init__(self, kind: str, message: str, *, exit_code: int = 5) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.exit_code = exit_code


@dataclass(frozen=True)
class InstallOrigin:
    """Detected installation channel for a PolyStrata entrypoint or target directory."""

    kind: str  # "homebrew" | "git" | "script"
    path: Path
    reason: str
    hint: str = ""


@dataclass(frozen=True)
class ReleaseAsset:
    """Resolved release metadata and mandatory SHA-256 checksum for a target platform."""

    version: str
    tag: str
    asset_name: str
    download_url: str
    sha256: str
    release_page: str = ""


@dataclass
class UpdateResult:
    """Outcome returned by :func:`perform_update`."""

    status: str  # "updated" | "up_to_date" | "available"
    current_version: str | None
    target_version: str
    install_dir: Path
    bin_dir: Path | None = None
    active_path: Path | None = None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "current_version": self.current_version,
            "target_version": self.target_version,
            "install_dir": str(self.install_dir),
            "bin_dir": str(self.bin_dir) if self.bin_dir else None,
            "active_path": str(self.active_path) if self.active_path else None,
            "message": self.message,
        }


def _truthy(val: str | None) -> bool:
    return str(val or "").strip().lower() not in ("", "0", "false", "no", "off")


def normalize_version(version: str) -> str:
    return (version or "").strip().lstrip("vV")


def _strip_trailing_zeros(nums: tuple[int, ...]) -> tuple[int, ...]:
    end = len(nums)
    while end > 1 and nums[end - 1] == 0:
        end -= 1
    return nums[:end]


def _tokenize_prerelease(pre: str) -> tuple[tuple[int, int, str], ...]:
    tokens: list[tuple[int, int, str]] = []
    for tok in _PRE_TOKEN_RE.findall(pre.lower()):
        if tok.isdigit():
            tokens.append((0, int(tok), ""))
        else:
            tokens.append((1, 0, tok))
    return tuple(tokens)


def parse_version(
    version: str,
) -> tuple[tuple[int, ...], int, tuple[int, ...], int, tuple[tuple[int, int, str], ...]]:
    """Parse a version string into a homogeneous total-order key.

    Ordering tiers for the same numeric base ``nums``:
      - ``-1``: invalid / unparseable
      - ``0``:  prerelease (e.g. ``0.2.20-rc.1``)
      - ``1``:  base upstream release (e.g. ``0.2.20``)
      - ``2``:  PolyStrata release channel on top of base (e.g. ``0.2.20-poly.20``)
    """
    cleaned = (version or "").strip()
    if not cleaned:
        return ((0,), -1, (), 0, _tokenize_prerelease(cleaned))
    if "+" in cleaned:
        base_no_build, build_meta = cleaned.split("+", 1)
        if not base_no_build or not _BUILD_META_RE.fullmatch(build_meta):
            return ((0,), -1, (), 0, _tokenize_prerelease(cleaned))
    else:
        base_no_build = cleaned
    m = _VERSION_RE.match(base_no_build)
    if not m:
        return ((0,), -1, (), 0, _tokenize_prerelease(cleaned))
    nums = _strip_trailing_zeros(tuple(int(p) for p in m.group(1).split(".")))
    sep = m.group(2) or ""
    suffix = (m.group(3) or m.group(4) or "").strip().lower()
    if not suffix:
        return (nums, 1, (), 1, ())
    if sep:
        pm = _POLY_SUFFIX_RE.match(suffix)
        if pm:
            poly_nums = _strip_trailing_zeros(tuple(int(p) for p in pm.group(1).split(".")))
            poly_pre = (pm.group(2) or "").strip()
            final = 0 if poly_pre else 1
            pre = _tokenize_prerelease(poly_pre) if poly_pre else ()
            return (nums, 2, poly_nums, final, pre)
    return (nums, 0, (), 0, _tokenize_prerelease(suffix))


def is_newer_version(candidate: str, current: str) -> bool:
    """Return True when *candidate* is strictly newer than *current*."""
    c = parse_version(candidate)
    u = parse_version(current)
    if c[1] < 0:
        return False
    if u[1] < 0:
        return True
    return c > u


def _infer_install_dir_lexical(expanded: str, *, windows: bool) -> Path | None:
    use_nt = windows and (os.name == "nt" or "\\" in expanded or bool(_DRIVE_RE.match(expanded)))
    if use_nt:
        norm = ntpath.normpath(expanded)
        p = PureWindowsPath(norm)
        if not p.is_absolute() or len(p.parts) < 4:
            return None
        if p.parent.name.lower() != "versions":
            return None
        ver = p.name
        if not ver or ".." in ver or not _SAFE_VERSION_RE.match(ver):
            return None
        install_root = p.parent.parent
        if install_root == install_root.parent or install_root.name in ("", ".", ".."):
            return None
        return Path(str(install_root))

    norm = posixpath.normpath(expanded)
    if norm.startswith("//"):
        return None
    p_posix = PurePosixPath(norm)
    if not p_posix.is_absolute() or len(p_posix.parts) < 4:
        return None
    parent_name = p_posix.parent.name
    if (parent_name.lower() != "versions") if windows else (parent_name != "versions"):
        return None
    ver = p_posix.name
    if not ver or ".." in ver or not _SAFE_VERSION_RE.match(ver):
        return None
    install_root_posix = p_posix.parent.parent
    if install_root_posix == install_root_posix.parent or install_root_posix.name in ("", ".", ".."):
        return None
    return Path(str(install_root_posix))


def _infer_install_dir_from_bundle_root(
    raw_bundle: str | None,
    *,
    windows: bool,
    home: Path | None = None,
) -> Path | None:
    """Infer `<install_dir>` when `POLYSTRATA_BUNDLE_ROOT` points to `<install_dir>/versions/<ver>`
    (directly or via a real `<install_dir>/current` symlink / NTFS junction)."""
    raw = (raw_bundle or "").strip()
    if not raw or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        return None
    if raw.startswith("~"):
        if home is not None and (raw == "~" or raw.startswith(("~/", "~\\"))):
            expanded = str(home) + raw[1:]
        else:
            expanded = os.path.expanduser(raw)
    else:
        expanded = raw

    inferred = _infer_install_dir_lexical(expanded, windows=windows)
    if inferred is not None:
        return inferred

    # Windows `polystrata.cmd` / NTFS junction `current -> versions/<ver>` (and POSIX `current`
    # symlinks) may pass `<install_dir>/current` without dereferencing. Only probe the filesystem
    # when the path is absolute and actually exists on disk.
    use_nt = windows and (os.name == "nt" or "\\" in expanded or bool(_DRIVE_RE.match(expanded)))
    is_abs = PureWindowsPath(expanded).is_absolute() if use_nt else PurePosixPath(expanded).is_absolute()
    if not is_abs:
        return None
    try:
        if not os.path.exists(expanded):
            return None
        resolved = os.path.realpath(expanded)
    except OSError:
        return None
    if use_nt and resolved.startswith("\\\\?\\") and not expanded.startswith("\\\\?\\"):
        if resolved.startswith("\\\\?\\UNC\\"):
            resolved = "\\\\" + resolved[8:]
        elif len(resolved) >= 6 and resolved[5] == ":":
            resolved = resolved[4:]
    if not resolved or resolved == expanded:
        return None
    return _infer_install_dir_lexical(resolved, windows=windows)


def default_install_dir(
    env: Mapping[str, str] | None = None,
    *,
    windows: bool | None = None,
    home: Path | None = None,
) -> Path:
    """Return PolyStrata's isolated program installation root (never user model/config dirs)."""
    env_map = os.environ if env is None else env
    override = (env_map.get("POLYSTRATA_INSTALL_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    is_win = (os.name == "nt") if windows is None else windows
    home_dir = Path.home() if home is None else home
    inferred = _infer_install_dir_from_bundle_root(
        env_map.get("POLYSTRATA_BUNDLE_ROOT"), windows=is_win, home=home_dir
    )
    if inferred is not None:
        return inferred
    if is_win:
        local = (env_map.get("LOCALAPPDATA") or "").strip() or str(home_dir / "AppData" / "Local")
        return Path(local) / "PolyStrata"
    xdg_data = (env_map.get("XDG_DATA_HOME") or "").strip() or str(home_dir / ".local" / "share")
    return Path(xdg_data) / "polystrata"


def default_bin_dir(
    install_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    *,
    windows: bool | None = None,
    home: Path | None = None,
) -> Path:
    """Return the user-facing shim/symlink directory for the `polystrata` command."""
    env_map = os.environ if env is None else env
    override = (env_map.get("POLYSTRATA_BIN_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    is_win = (os.name == "nt") if windows is None else windows
    home_dir = Path.home() if home is None else home
    if is_win:
        base = install_dir or default_install_dir(env_map, windows=True, home=home_dir)
        return base / "current" / "bin"
    return home_dir / ".local" / "bin"


def update_check_cache_path(
    env: Mapping[str, str] | None = None,
    *,
    windows: bool | None = None,
    home: Path | None = None,
) -> Path:
    """Return the per-user state cache file path for non-blocking startup update checks."""
    return control_paths.state_base(environ=env, windows=windows, home=home) / "update-check.json"


def _posix_str(path: Path) -> str:
    return path.as_posix()


def _is_homebrew_path(path: Path) -> bool:
    raw = _posix_str(path)
    for prefix in _HOMEBREW_PREFIXES:
        if raw.startswith(prefix) or raw.rstrip("/") == prefix.rstrip("/"):
            return True
    parts = [p for p in path.parts if p]
    if "Cellar" in parts and "polystrata" in raw.lower():
        return True
    return False


def _is_non_repo_container(candidate: Path) -> bool:
    """Return True for broad system/user container roots (/, /tmp, $HOME) unless they directly hold PolyStrata source."""
    if (candidate / "terminal" / "polystrata.py").is_file():
        return False
    if candidate == candidate.parent:
        return True
    posix = candidate.as_posix().rstrip("/")
    if posix in ("", "/tmp", "/var/tmp", "/private/tmp"):
        return True
    for special_fn in (lambda: Path(tempfile.gettempdir()), Path.home):
        try:
            if candidate.resolve() == special_fn().resolve():
                return True
        except OSError:
            pass
    return False


def _find_git_root(path: Path) -> Path | None:
    cur = path if path.is_dir() else path.parent
    for candidate in (cur, *cur.parents):
        if _is_non_repo_container(candidate):
            continue
        if (candidate / ".git").exists():
            return candidate
    return None


def detect_install_origin(entry_path: Path | None = None) -> InstallOrigin:
    """Detect whether *entry_path* belongs to Homebrew, a Git checkout, or a standalone install."""
    raw = Path(entry_path) if entry_path is not None else Path(__file__)
    candidates = [raw]
    try:
        resolved = Path(os.path.realpath(str(raw)))
        if resolved != raw:
            candidates.append(resolved)
    except OSError:
        pass

    for cand in candidates:
        if _is_homebrew_path(cand):
            return InstallOrigin(
                kind="homebrew",
                path=cand,
                reason=f"PolyStrata appears to be managed by Homebrew ({cand}).",
                hint="brew upgrade polystrata",
            )

    for cand in candidates:
        git_root = _find_git_root(cand)
        if git_root is not None:
            return InstallOrigin(
                kind="git",
                path=git_root,
                reason=f"PolyStrata is running from a Git checkout ({git_root}).",
                hint="git pull",
            )

    return InstallOrigin(kind="script", path=candidates[-1], reason="Standalone script installation.")


def _assert_updatable_origin(origin: InstallOrigin) -> None:
    if origin.kind == "homebrew":
        raise UpdateError(
            "managed_by_homebrew",
            f"{origin.reason} Refusing self-update; upgrade via `{origin.hint}` instead.",
            exit_code=5,
        )
    if origin.kind == "git":
        raise UpdateError(
            "managed_by_git",
            f"{origin.reason} Refusing self-update; update the repository via `{origin.hint}` instead.",
            exit_code=5,
        )


def platform_target_spec(os_name: str | None = None, arch: str | None = None) -> tuple[tuple[str, ...], str]:
    """Return ``(candidate_platform_tags, archive_extension)`` for the current or mocked host."""
    sys_low = (os_name or sysinfo.system()).strip().lower()
    arch_low = (arch or sysinfo.machine()).strip().lower()
    if sys_low == "darwin":
        if arch_low in ("arm64", "aarch64"):
            return (("darwin-arm64", "macos-arm64"), ".tar.gz")
        raise UpdateError("unsupported_platform", f"Unsupported macOS architecture: {arch_low}", exit_code=5)
    if sys_low == "linux":
        if arch_low in ("x86_64", "amd64"):
            return (("linux-x86_64", "linux-x64"), ".tar.gz")
        if arch_low in ("aarch64", "arm64"):
            return (("linux-aarch64", "linux-arm64"), ".tar.gz")
        raise UpdateError("unsupported_platform", f"Unsupported Linux architecture: {arch_low}", exit_code=5)
    if sys_low == "windows":
        if arch_low in ("amd64", "x86_64"):
            return (("windows-x86_64", "windows-x64"), ".zip")
        raise UpdateError("unsupported_platform", f"Unsupported Windows architecture: {arch_low}", exit_code=5)
    raise UpdateError("unsupported_platform", f"Unsupported OS/architecture: {sys_low}/{arch_low}", exit_code=5)


def validate_download_url(url: str, *, allow_local_http: bool = False) -> str:
    """Ensure download URLs use HTTPS unless loopback HTTP is explicitly authorized for testing."""
    parsed = urllib.parse.urlsplit((url or "").strip())
    scheme = parsed.scheme.lower()
    if scheme == "https" and parsed.netloc:
        return url.strip()
    if allow_local_http and scheme == "http" and is_loopback_host(parsed.hostname or ""):
        return url.strip()
    if allow_local_http and scheme == "file" and parsed.path:
        return url.strip()
    raise UpdateError(
        "insecure_url",
        f"Refusing insecure non-HTTPS URL: {url!r}. Only HTTPS release downloads are allowed.",
        exit_code=5,
    )


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect hop against download URL policy and forbid HTTPS downgrades."""

    def __init__(self, *, allow_local_http: bool) -> None:
        super().__init__()
        self.allow_local_http = allow_local_http

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        orig_scheme = urllib.parse.urlsplit(req.full_url).scheme.lower()
        dest_scheme = urllib.parse.urlsplit(resolved).scheme.lower()
        try:
            if orig_scheme == "https" and dest_scheme != "https":
                raise UpdateError(
                    "insecure_url",
                    f"Refusing HTTPS downgrade redirect from {req.full_url!r} to {resolved!r}.",
                    exit_code=5,
                )
            if dest_scheme == "file":
                raise UpdateError(
                    "insecure_url",
                    f"Refusing HTTP redirect to file:// URL: {resolved!r}.",
                    exit_code=5,
                )
            validate_download_url(resolved, allow_local_http=self.allow_local_http)
        except BaseException:
            if fp is not None:
                try:
                    fp.close()
                except OSError:
                    pass
            raise
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _is_local_release_source(release_url: str | None) -> bool:
    """Return True only for local directories, file:// URLs, or loopback http:// sources."""
    raw = (release_url or "").strip()
    if not raw:
        return False
    parsed = urllib.parse.urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme == "file":
        return True
    if scheme == "http":
        return is_loopback_host(parsed.hostname or "")
    if scheme == "https":
        return False
    if not scheme or len(scheme) == 1:
        return Path(raw).is_dir()
    return False


def _resolve_local_asset_path(base_dir: Path, raw_ref: str, fallback_name: str) -> Path:
    base_real = base_dir.resolve()
    ref = (raw_ref or "").strip() or fallback_name
    if ref.startswith("file://"):
        parsed = urllib.parse.urlsplit(ref)
        cand = Path(urllib.request.url2pathname(parsed.path)).resolve()
    else:
        cand = (base_real / ref).resolve()
    try:
        cand.relative_to(base_real)
    except ValueError as exc:
        raise UpdateError(
            "insecure_url",
            f"Local release reference escapes release directory: {ref!r}.",
            exit_code=5,
        ) from exc
    return cand


def _open_url(url: str, *, timeout: float = 20.0, allow_local_http: bool = False) -> Any:
    safe_url = validate_download_url(url, allow_local_http=allow_local_http)
    parsed = urllib.parse.urlsplit(safe_url)
    handlers: list[Any] = [_SafeRedirectHandler(allow_local_http=allow_local_http)]
    if parsed.scheme == "http" and is_loopback_host(parsed.hostname or ""):
        handlers.insert(0, urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(
        safe_url,
        headers={"Accept": "application/vnd.github+json, application/json", "User-Agent": "PolyStrata-Updater"},
        method="GET",
    )
    return opener.open(req, timeout=timeout)


def _fetch_text(url: str, *, timeout: float = 20.0, allow_local_http: bool = False) -> str:
    try:
        with _open_url(url, timeout=timeout, allow_local_http=allow_local_http) as resp:
            return resp.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
        raise UpdateError("network_error", f"Failed to fetch {url}: {exc}", exit_code=5) from exc


def _validate_version_string(version: str) -> str:
    if (
        not version
        or ".." in version
        or "/" in version
        or "\\" in version
        or not _SAFE_VERSION_RE.match(version)
    ):
        raise UpdateError(
            "invalid_release",
            f"Unsafe or malformed release version string: {version!r}.",
            exit_code=5,
        )
    return version


def _parse_checksums(text: str) -> dict[str, str]:
    table: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if m:
            digest = m.group(1).lower()
            name = m.group(2).strip().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
            table[name] = digest
            continue
        m2 = re.match(r"^([^\s:=]+)\s*[:=]\s*([0-9a-fA-F]{64})$", line)
        if m2:
            name = m2.group(1).strip().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
            table[name] = m2.group(2).lower()
            continue
        parts = line.split()
        if len(parts) >= 4 and _HEX64_RE.match(parts[3]):
            name = parts[2].strip().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
            if name:
                table[name] = parts[3].lower()
    return table


def _resolve_release_from_dir(
    release_dir: Path,
    *,
    tags: tuple[str, ...],
    ext: str,
    requested_version: str | None = None,
) -> ReleaseAsset:
    manifest_file = next((release_dir / n for n in ("release.json", "manifest.json") if (release_dir / n).is_file()), None)
    if manifest_file is None:
        raise UpdateError("invalid_release", f"No release.json or manifest.json found in {release_dir}", exit_code=5)
    try:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UpdateError("invalid_release", f"Invalid release manifest in {manifest_file}: {exc}", exit_code=5) from exc
    return _select_release_asset(
        payload,
        tags=tags,
        ext=ext,
        allow_local_http=True,
        local_base_dir=release_dir,
        requested_version=requested_version,
    )


def _parse_manifest_rows(text: str) -> list[tuple[str, str, str, str]]:
    """Parse `<platform> <version> <filename> <sha256> [bytes]` rows from a PolyStrata manifest."""
    rows: list[tuple[str, str, str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 4 and _HEX64_RE.match(parts[3]):
            plat = parts[0].strip().lower()
            ver = parts[1].strip()
            name = parts[2].strip().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
            if plat and name:
                rows.append((plat, ver, name, parts[3].lower()))
    return rows


def _is_engine_asset_name(name: str) -> bool:
    low = name.lower()
    return any(marker in low for marker in _ENGINE_ASSET_MARKERS)


def _read_checksum_asset_text(
    c_item: Mapping[str, Any],
    *,
    allow_local_http: bool,
    local_base_dir: Path | None,
    timeout: float,
) -> str:
    c_name = str(c_item.get("name") or "").strip()
    c_url_raw = str(c_item.get("browser_download_url") or c_item.get("url") or "").strip()
    if local_base_dir is not None and not c_url_raw.startswith(("http://", "https://")):
        c_path = _resolve_local_asset_path(local_base_dir, c_url_raw, c_name)
        return c_path.read_text(encoding="utf-8") if c_path.is_file() else ""
    return _fetch_text(c_url_raw, timeout=timeout, allow_local_http=allow_local_http)


def _select_release_asset(
    payload: Mapping[str, Any],
    *,
    tags: tuple[str, ...],
    ext: str,
    allow_local_http: bool,
    local_base_dir: Path | None = None,
    requested_version: str | None = None,
    timeout: float = 20.0,
) -> ReleaseAsset:
    raw_tag = str(payload.get("tag_name") or payload.get("version") or "").strip()
    if not raw_tag:
        raise UpdateError("invalid_release", "Release metadata is missing tag_name/version.", exit_code=5)
    version = _validate_version_string(normalize_version(raw_tag))
    if requested_version:
        req_ver = _validate_version_string(normalize_version(requested_version))
        if req_ver != version:
            raise UpdateError(
                "version_mismatch",
                f"Requested version {requested_version!r} did not match release version {version!r}.",
                exit_code=5,
            )

    assets = payload.get("assets")
    if not isinstance(assets, list):
        single_url = str(payload.get("url") or payload.get("download_url") or "").strip()
        single_name = str(payload.get("name") or single_url.rsplit("/", 1)[-1]).strip()
        assets = (
            [{"name": single_name, "url": single_url, "sha256": payload.get("sha256")}]
            if single_url
            else []
        )

    checksum_assets: list[Mapping[str, Any]] = []
    archive_assets: list[Mapping[str, Any]] = []
    assets_by_name: dict[str, Mapping[str, Any]] = {}
    for item in assets:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        low = name.lower()
        if low in _CHECKSUM_ASSET_NAMES or low.endswith(".sha256"):
            checksum_assets.append(item)
            continue
        archive_assets.append(item)
        assets_by_name[name] = item

    chosen: Mapping[str, Any] | None = None
    manifest_sha = ""
    cached_checksum_texts: dict[int, str] = {}

    # 1. Prefer authoritative manifest selection when polystrata-manifest.txt / install-manifest.txt is present.
    for idx, c_item in enumerate(checksum_assets):
        c_name = str(c_item.get("name") or "").strip().lower()
        if c_name not in _MANIFEST_ASSET_NAMES:
            continue
        text = _read_checksum_asset_text(
            c_item, allow_local_http=allow_local_http, local_base_dir=local_base_dir, timeout=timeout
        )
        cached_checksum_texts[idx] = text
        rows = _parse_manifest_rows(text)
        for tag in tags:
            for plat, _mver, fname, digest in rows:
                if plat == tag and fname.lower().endswith(ext) and fname in assets_by_name:
                    chosen = assets_by_name[fname]
                    manifest_sha = digest
                    break
            if chosen is not None:
                break
        if chosen is not None:
            break

    # 2. Fallback: match platform tag + extension while excluding engine/backend packs and preferring polystrata-*.
    if chosen is None:
        preferred: list[Mapping[str, Any]] = []
        fallback: list[Mapping[str, Any]] = []
        for item in archive_assets:
            name = str(item.get("name") or "").strip()
            low = name.lower()
            if not (low.endswith(ext) and any(t in low for t in tags)):
                continue
            if _is_engine_asset_name(name):
                continue
            if low.startswith("polystrata-"):
                preferred.append(item)
            else:
                fallback.append(item)
        pool = preferred or fallback
        if pool:
            chosen = pool[0]

    if chosen is None:
        raise UpdateError(
            "asset_not_found",
            f"No release package matching {'/'.join(tags)} ({ext}) found in release {raw_tag}.",
            exit_code=5,
        )

    asset_name = str(chosen.get("name") or "").strip()
    raw_dl = str(chosen.get("browser_download_url") or chosen.get("url") or "").strip()
    if local_base_dir is not None and not raw_dl.startswith(("http://", "https://")):
        dl_url = _resolve_local_asset_path(local_base_dir, raw_dl, asset_name).as_uri()
    else:
        dl_url = validate_download_url(raw_dl, allow_local_http=allow_local_http)

    expected_sha = manifest_sha or str(chosen.get("sha256") or "").strip().lower()
    if not _HEX64_RE.match(expected_sha):
        expected_sha = ""
        for idx, c_item in enumerate(checksum_assets):
            c_name = str(c_item.get("name") or "").strip()
            text = cached_checksum_texts.get(idx)
            if text is None:
                text = _read_checksum_asset_text(
                    c_item, allow_local_http=allow_local_http, local_base_dir=local_base_dir, timeout=timeout
                )
            if c_name.lower() == f"{asset_name.lower()}.sha256":
                first = (text.strip().split() or [""])[0].lower()
                if _HEX64_RE.match(first):
                    expected_sha = first
                    break
            table = _parse_checksums(text)
            if asset_name in table:
                expected_sha = table[asset_name]
                break

    if not _HEX64_RE.match(expected_sha):
        raise UpdateError(
            "missing_checksum",
            f"Release {raw_tag} does not include a valid SHA-256 checksum for {asset_name}; refusing unverified update.",
            exit_code=5,
        )

    return ReleaseAsset(
        version=version,
        tag=raw_tag,
        asset_name=asset_name,
        download_url=dl_url,
        sha256=expected_sha,
        release_page=str(payload.get("html_url") or ""),
    )


def fetch_release_asset(
    *,
    requested_version: str | None = None,
    release_url: str | None = None,
    os_name: str | None = None,
    arch: str | None = None,
    timeout: float = 20.0,
) -> ReleaseAsset:
    """Query release metadata and return the platform-matched ReleaseAsset with mandatory SHA-256."""
    tags, ext = platform_target_spec(os_name=os_name, arch=arch)
    custom = (release_url or "").strip()
    if custom:
        cand_path = Path(custom)
        if not custom.startswith(("http://", "https://", "file://")) and cand_path.is_dir():
            return _resolve_release_from_dir(cand_path, tags=tags, ext=ext, requested_version=requested_version)
        api_url = custom
        allow_local_http = _is_local_release_source(custom)
    else:
        if requested_version:
            tag = requested_version if requested_version.startswith(("v", "V")) else f"v{requested_version}"
            api_url = DEFAULT_RELEASE_TAG_API.format(tag=urllib.parse.quote(tag, safe=""))
        else:
            api_url = DEFAULT_RELEASE_API
        allow_local_http = False

    body = _fetch_text(api_url, timeout=timeout, allow_local_http=allow_local_http)
    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise UpdateError("invalid_release", f"Release endpoint returned invalid JSON: {exc}", exit_code=5) from exc
    if not isinstance(payload, Mapping):
        raise UpdateError("invalid_release", "Release metadata JSON must be an object.", exit_code=5)
    return _select_release_asset(
        payload,
        tags=tags,
        ext=ext,
        allow_local_http=allow_local_http,
        requested_version=requested_version,
        timeout=timeout,
    )


def _download_and_verify(
    asset: ReleaseAsset,
    dest_file: Path,
    *,
    allow_local_http: bool,
    timeout: float = 120.0,
    max_bytes: int = MAX_EXTRACT_BYTES,
) -> None:
    hasher = hashlib.sha256()
    downloaded = 0
    try:
        with _open_url(asset.download_url, timeout=timeout, allow_local_http=allow_local_http) as resp:
            with open(dest_file, "wb") as fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > max_bytes:
                        raise UpdateError(
                            "download_too_large",
                            f"Download for {asset.asset_name} exceeds maximum allowed size ({max_bytes} bytes).",
                            exit_code=5,
                        )
                    hasher.update(chunk)
                    fh.write(chunk)
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
        raise UpdateError("download_failed", f"Failed to download {asset.asset_name}: {exc}", exit_code=5) from exc

    actual = hasher.hexdigest().lower()
    if not hmac.compare_digest(actual, asset.sha256.lower()):
        raise UpdateError(
            "checksum_mismatch",
            f"SHA-256 mismatch for {asset.asset_name}: expected {asset.sha256}, got {actual}.",
            exit_code=5,
        )


def _validate_member_relpath(raw_name: str, dest_real: Path) -> PurePosixPath | None:
    if not raw_name or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_name):
        raise UpdateError("unsafe_archive", f"Unsafe archive entry path: {raw_name!r}", exit_code=5)
    if raw_name.startswith(("/", "\\")) or _DRIVE_RE.match(raw_name):
        raise UpdateError("unsafe_archive", f"Absolute or drive-qualified archive path rejected: {raw_name!r}", exit_code=5)
    parts = [p for p in re.split(r"[/\\]+", raw_name) if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise UpdateError("unsafe_archive", f"Path traversal entry rejected: {raw_name!r}", exit_code=5)
    if not parts:
        return None
    rel = PurePosixPath(*parts)
    candidate = (dest_real / Path(*rel.parts)).resolve()
    try:
        candidate.relative_to(dest_real)
    except ValueError as exc:
        raise UpdateError("unsafe_archive", f"Archive entry escapes destination: {raw_name!r}", exit_code=5) from exc
    return rel


def _validate_symlink_target(rel_link: PurePosixPath, link_target: str, dest_real: Path) -> str:
    if not link_target or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in link_target):
        raise UpdateError("unsafe_archive", f"Unsafe symlink target in archive: {link_target!r}", exit_code=5)
    if link_target.startswith(("/", "\\")) or _DRIVE_RE.match(link_target):
        raise UpdateError("unsafe_archive", f"Absolute symlink target rejected: {link_target!r}", exit_code=5)
    norm = posixpath.normpath(posixpath.join(rel_link.parent.as_posix(), link_target.replace("\\", "/")))
    if norm == ".." or norm.startswith("../") or norm.startswith("/"):
        raise UpdateError("unsafe_archive", f"Escaping symlink target rejected: {rel_link} -> {link_target}", exit_code=5)
    target_abs = (dest_real / Path(*PurePosixPath(norm).parts)).resolve() if norm != "." else dest_real
    try:
        target_abs.relative_to(dest_real)
    except ValueError as exc:
        raise UpdateError("unsafe_archive", f"Symlink escapes destination: {rel_link} -> {link_target}", exit_code=5) from exc
    return link_target


def _assert_no_symlink_ancestors(target: Path, dest_real: Path) -> None:
    rel = target.relative_to(dest_real)
    cur = dest_real
    for part in rel.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise UpdateError("unsafe_archive", f"Archive writes through symlink directory: {cur}", exit_code=5)


def _check_against_declared_symlinks_ci(
    rel: PurePosixPath,
    *,
    is_sym: bool,
    declared_symlinks_ci: set[str],
) -> None:
    key = rel.as_posix().lower()
    if not is_sym and key in declared_symlinks_ci:
        raise UpdateError("unsafe_archive", f"Archive entry collides with symlink path: {rel}", exit_code=5)
    for parent in rel.parents:
        if parent.as_posix().lower() in declared_symlinks_ci:
            raise UpdateError("unsafe_archive", f"Archive entry traverses declared symlink: {rel}", exit_code=5)


def _open_regular_nofollow(target: Path) -> Any:
    if target.is_symlink():
        raise UpdateError("unsafe_archive", f"Refusing to write through symlink: {target}", exit_code=5)
    if os.name == "nt":
        return open(target, "wb")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(target), flags, 0o600)
    except OSError as exc:
        raise UpdateError("unsafe_archive", f"Refusing unsafe file write at {target}: {exc}", exit_code=5) from exc
    return os.fdopen(fd, "wb")


def _audit_extracted_symlinks(content_root: Path) -> None:
    """Ensure every symlink inside *content_root* resolves strictly within *content_root*."""
    root_real = content_root.resolve()
    for dirpath, dirnames, filenames in os.walk(content_root, followlinks=False):
        cur_dir = Path(dirpath)
        for name in (*dirnames, *filenames):
            entry = cur_dir / name
            if not entry.is_symlink():
                continue
            link_target = os.readlink(entry)
            rel_entry = PurePosixPath(*entry.relative_to(content_root).parts)
            _validate_symlink_target(rel_entry, link_target, root_real)
            resolved = (entry.parent / link_target).resolve()
            try:
                resolved.relative_to(root_real)
            except ValueError as exc:
                raise UpdateError(
                    "unsafe_archive",
                    f"Extracted symlink escapes package root: {rel_entry} -> {link_target}",
                    exit_code=5,
                ) from exc


def safe_extract_archive(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_files: int = MAX_EXTRACT_FILES,
    max_bytes: int = MAX_EXTRACT_BYTES,
) -> Path:
    """Two-phase hardened extraction for .tar.gz/.tar and .zip archives; returns validated content root."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_real = dest_dir.resolve()
    name_low = archive_path.name.lower()

    if name_low.endswith(".zip"):
        _safe_extract_zip(archive_path, dest_real, max_files=max_files, max_bytes=max_bytes)
    elif name_low.endswith((".tar.gz", ".tgz", ".tar")):
        _safe_extract_tar(archive_path, dest_real, max_files=max_files, max_bytes=max_bytes)
    else:
        raise UpdateError("unsupported_archive", f"Unsupported archive format: {archive_path.name}", exit_code=5)

    children = [p for p in dest_real.iterdir() if p.name != "__MACOSX"]
    content_root = children[0] if (len(children) == 1 and children[0].is_dir() and not children[0].is_symlink()) else dest_real

    _audit_extracted_symlinks(content_root)

    has_entry = any((content_root / cand).is_file() for cand in _ENTRYPOINT_CANDIDATES)
    if not has_entry:
        raise UpdateError(
            "invalid_package",
            "Extracted release package does not contain a valid PolyStrata entrypoint.",
            exit_code=5,
        )
    return content_root


def _safe_extract_tar(archive_path: Path, dest_real: Path, *, max_files: int, max_bytes: int) -> None:
    try:
        tf = tarfile.open(archive_path, "r:*")
    except (tarfile.TarError, OSError) as exc:
        raise UpdateError("corrupt_archive", f"Failed to open tar archive: {exc}", exit_code=5) from exc

    with tf:
        members = tf.getmembers()
        if len(members) > max_files:
            raise UpdateError("archive_too_large", f"Archive exceeds max file count ({max_files}).", exit_code=5)

        validated: list[tuple[tarfile.TarInfo, PurePosixPath | None]] = []
        declared_symlinks_ci: set[str] = set()
        declared_non_symlinks_ci: set[str] = set()
        est_bytes = 0
        for m in members:
            if m.islnk() or m.ischr() or m.isblk() or m.isfifo() or m.isdev():
                raise UpdateError("unsafe_archive", f"Unsupported tar member type rejected: {m.name!r}", exit_code=5)
            if not (m.isdir() or m.isreg() or m.issym()):
                raise UpdateError("unsafe_archive", f"Unsupported tar member rejected: {m.name!r}", exit_code=5)
            rel = _validate_member_relpath(m.name, dest_real)
            if m.isreg():
                if m.size < 0:
                    raise UpdateError("unsafe_archive", f"Negative member size: {m.name!r}", exit_code=5)
                est_bytes += m.size
                if est_bytes > max_bytes:
                    raise UpdateError("archive_too_large", f"Archive exceeds max extracted size ({max_bytes} bytes).", exit_code=5)
            if m.issym():
                if rel is None:
                    raise UpdateError("unsafe_archive", "Symlink at archive root rejected.", exit_code=5)
                _validate_symlink_target(rel, m.linkname, dest_real)
                key = rel.as_posix().lower()
                if key in declared_symlinks_ci or key in declared_non_symlinks_ci:
                    raise UpdateError("unsafe_archive", f"Conflicting symlink path in archive: {rel}", exit_code=5)
                declared_symlinks_ci.add(key)
            elif rel is not None:
                key = rel.as_posix().lower()
                if key in declared_symlinks_ci:
                    raise UpdateError("unsafe_archive", f"Archive entry collides with symlink path: {rel}", exit_code=5)
                declared_non_symlinks_ci.add(key)
            validated.append((m, rel))

        for m, rel in validated:
            if rel is not None:
                _check_against_declared_symlinks_ci(rel, is_sym=m.issym(), declared_symlinks_ci=declared_symlinks_ci)

        written_bytes = 0
        for m, rel in validated:
            if rel is None:
                continue
            target = dest_real / Path(*rel.parts)
            _assert_no_symlink_ancestors(target, dest_real)
            safe_mode = m.mode & 0o777
            if m.isdir():
                if target.is_symlink():
                    raise UpdateError("unsafe_archive", f"Directory entry collides with symlink: {target}", exit_code=5)
                target.mkdir(parents=True, exist_ok=True)
                try:
                    os.chmod(target, safe_mode or 0o755)
                except OSError:
                    pass
            elif m.issym():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    raise UpdateError("unsafe_archive", f"Refusing to overwrite existing path with symlink: {target}", exit_code=5)
                os.symlink(m.linkname, target)
            elif m.isreg():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    continue
                with src, _open_regular_nofollow(target) as dst:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        written_bytes += len(chunk)
                        if written_bytes > max_bytes:
                            raise UpdateError("archive_too_large", "Archive exceeded max extracted bytes.", exit_code=5)
                        dst.write(chunk)
                try:
                    os.chmod(target, safe_mode or 0o644)
                except OSError:
                    pass


def _safe_extract_zip(archive_path: Path, dest_real: Path, *, max_files: int, max_bytes: int) -> None:
    try:
        zf = zipfile.ZipFile(archive_path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise UpdateError("corrupt_archive", f"Failed to open zip archive: {exc}", exit_code=5) from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise UpdateError("archive_too_large", f"Archive exceeds max file count ({max_files}).", exit_code=5)

        validated: list[tuple[zipfile.ZipInfo, PurePosixPath | None, bool, str]] = []
        declared_symlinks_ci: set[str] = set()
        declared_non_symlinks_ci: set[str] = set()
        est_bytes = 0
        for info in infos:
            rel = _validate_member_relpath(info.filename, dest_real)
            unix_mode = info.external_attr >> 16
            is_sym = stat.S_ISLNK(unix_mode)
            link_target = ""
            if is_sym:
                if rel is None:
                    raise UpdateError("unsafe_archive", "Symlink at zip root rejected.", exit_code=5)
                with zf.open(info, "r") as s:
                    raw_link = s.read(_MAX_ZIP_SYMLINK_BYTES + 1)
                if len(raw_link) > _MAX_ZIP_SYMLINK_BYTES:
                    raise UpdateError(
                        "archive_too_large",
                        f"Zip symlink target exceeds {_MAX_ZIP_SYMLINK_BYTES} bytes: {info.filename!r}",
                        exit_code=5,
                    )
                try:
                    link_target = raw_link.decode("utf-8", "strict")
                except UnicodeDecodeError as exc:
                    raise UpdateError(
                        "unsafe_archive",
                        f"Non-UTF-8 zip symlink target rejected: {info.filename!r}",
                        exit_code=5,
                    ) from exc
                _validate_symlink_target(rel, link_target, dest_real)
                key = rel.as_posix().lower()
                if key in declared_symlinks_ci or key in declared_non_symlinks_ci:
                    raise UpdateError("unsafe_archive", f"Conflicting symlink path in zip archive: {rel}", exit_code=5)
                declared_symlinks_ci.add(key)
            else:
                if not info.is_dir():
                    if info.file_size < 0:
                        raise UpdateError("unsafe_archive", f"Negative zip member size: {info.filename!r}", exit_code=5)
                    est_bytes += info.file_size
                    if est_bytes > max_bytes:
                        raise UpdateError("archive_too_large", f"Archive exceeds max extracted size ({max_bytes} bytes).", exit_code=5)
                if rel is not None:
                    key = rel.as_posix().lower()
                    if key in declared_symlinks_ci:
                        raise UpdateError("unsafe_archive", f"Zip entry collides with symlink path: {rel}", exit_code=5)
                    declared_non_symlinks_ci.add(key)
            validated.append((info, rel, is_sym, link_target))

        for _, rel, is_sym, _ in validated:
            if rel is not None:
                _check_against_declared_symlinks_ci(rel, is_sym=is_sym, declared_symlinks_ci=declared_symlinks_ci)

        written_bytes = 0
        for info, rel, is_sym, link_target in validated:
            if rel is None:
                continue
            target = dest_real / Path(*rel.parts)
            _assert_no_symlink_ancestors(target, dest_real)
            unix_mode = (info.external_attr >> 16) & 0o777
            if info.is_dir():
                if target.is_symlink():
                    raise UpdateError("unsafe_archive", f"Directory entry collides with symlink: {target}", exit_code=5)
                target.mkdir(parents=True, exist_ok=True)
            elif is_sym:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    raise UpdateError("unsafe_archive", f"Refusing to overwrite existing path with symlink: {target}", exit_code=5)
                os.symlink(link_target, target)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, _open_regular_nofollow(target) as dst:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        written_bytes += len(chunk)
                        if written_bytes > max_bytes:
                            raise UpdateError("archive_too_large", "Zip archive exceeded max extracted bytes.", exit_code=5)
                        dst.write(chunk)
                if unix_mode:
                    try:
                        os.chmod(target, unix_mode)
                    except OSError:
                        pass


class _UpdateLock:
    """Cross-platform non-blocking exclusive file lock for self-updates."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self._fh: Any = None

    def __enter__(self) -> _UpdateLock:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.lock_path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0, os.SEEK_END)
                if self._fh.tell() == 0:
                    self._fh.write(b"0")
                    self._fh.flush()
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._fh.close()
            self._fh = None
            raise UpdateError("update_in_progress", "Another PolyStrata update is already running.", exit_code=5) from exc
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._fh.close()
            self._fh = None


def cleanup_stale_old_files(directory: Path) -> None:
    """Best-effort cleanup of leftover `<name>.old.<pid>` files after Windows executable swaps."""
    if not directory.is_dir():
        return
    for item in directory.glob("*.old.*"):
        try:
            if item.is_file() or item.is_symlink():
                item.unlink()
        except OSError:
            pass


def replace_locked_executable(
    target: Path,
    new_bytes: bytes,
    *,
    pid: int | None = None,
    replace_fn: Callable[[Path, Path], None] | None = None,
) -> Path | None:
    """Atomically replace *target*, renaming a running/locked Windows `.exe` aside to `.old.<pid>`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    cleanup_stale_old_files(target.parent)
    do_replace = os.replace if replace_fn is None else replace_fn
    tmp = target.with_name(f"{target.name}.new.{uuid.uuid4().hex[:8]}")
    tmp.write_bytes(new_bytes)
    backup: Path | None = None
    try:
        try:
            do_replace(tmp, target)
            return None
        except PermissionError:
            tag = str(pid if pid is not None else os.getpid())
            backup = target.with_name(f"{target.name}.old.{tag}")
            if backup.exists():
                backup = target.with_name(f"{target.name}.old.{tag}.{uuid.uuid4().hex[:6]}")
            os.replace(target, backup)
            try:
                do_replace(tmp, target)
            except BaseException:
                try:
                    if backup.exists() and not target.exists():
                        os.replace(backup, target)
                except OSError:
                    pass
                raise
            return backup
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _installed_version(install_dir: Path) -> str | None:
    from . import _read_version_file

    current = install_dir / "current"
    try:
        if current.is_symlink():
            link = Path(os.readlink(current))
            if link.parent.name == "versions" and link.name:
                norm = normalize_version(link.name)
                if norm:
                    return norm
    except OSError:
        pass
    ptr = current / "current.txt"
    if ptr.is_file():
        try:
            if ptr.stat().st_size <= 4096:
                text = ptr.read_text(encoding="utf-8-sig")
                for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
                    line = raw_line.strip(" \t")
                    if not line:
                        continue
                    if any(ord(ch) < 32 or ord(ch) == 127 for ch in line):
                        break
                    norm = normalize_version(Path(line.replace("\\", "/")).name)
                    if norm:
                        return norm
                    break
        except (OSError, ValueError, UnicodeDecodeError):
            pass
    raw_ver = _read_version_file(current / "VERSION")
    if raw_ver:
        norm = normalize_version(raw_ver)
        if norm:
            return norm
    return None


def _atomic_symlink_replace(
    link_path: Path,
    target: Path | str,
    *,
    _is_windows: bool | None = None,
) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.parent / f".{link_path.name}.tmp-{uuid.uuid4().hex[:8]}"
    is_win_host = (os.name == "nt") if _is_windows is None else _is_windows
    try:
        os.symlink(str(target), tmp_link)
        try:
            os.replace(tmp_link, link_path)
        except PermissionError:
            # Windows MoveFileExW(MOVEFILE_REPLACE_EXISTING) fails with WinError 5
            # when overwriting an existing directory symlink. Move the old symlink
            # aside first, swap the new one in, and restore on failure.
            if not is_win_host or not link_path.is_symlink():
                raise
            old_link = link_path.parent / f".{link_path.name}.old-{uuid.uuid4().hex[:8]}"
            os.replace(link_path, old_link)
            try:
                os.replace(tmp_link, link_path)
            except BaseException:
                try:
                    os.replace(old_link, link_path)
                except OSError:
                    pass
                raise
            try:
                _remove_reparse_pointer(old_link, _is_windows=is_win_host)
            except OSError:
                pass
    finally:
        if tmp_link.is_symlink() or tmp_link.exists():
            try:
                _remove_reparse_pointer(tmp_link, _is_windows=is_win_host)
            except OSError:
                pass


def _default_post_switch_check(active_dir: Path) -> None:
    if not active_dir.exists():
        raise UpdateError("verify_failed", f"Active installation pointer does not exist: {active_dir}", exit_code=5)
    ptr = active_dir / "current.txt"
    check_root = active_dir
    if not active_dir.is_symlink() and ptr.is_file():
        rel = ptr.read_text(encoding="utf-8").strip()
        if rel:
            check_root = (active_dir.parent / rel).resolve()
    if not any((check_root / cand).is_file() for cand in _ENTRYPOINT_CANDIDATES):
        raise UpdateError("verify_failed", f"No PolyStrata entrypoint found under {check_root}.", exit_code=5)


def _find_entrypoint_in(root: Path) -> Path | None:
    for cand in _ENTRYPOINT_CANDIDATES:
        full = root / cand
        if full.is_file():
            return cand
    return None


def _is_reparse_point(path: Path) -> bool:
    if path.is_symlink():
        return True
    if os.name == "nt":
        try:
            st = os.lstat(path)
            return bool(getattr(st, "st_file_attributes", 0) & 0x0400)
        except OSError:
            return False
    return False


def _remove_reparse_pointer(path: Path, *, _is_windows: bool | None = None) -> None:
    is_win_host = (os.name == "nt") if _is_windows is None else _is_windows
    if path.is_dir() and not path.is_symlink():
        if not _is_reparse_point(path):
            raise OSError(f"Refusing to remove non-reparse directory: {path}")
        os.rmdir(path)
    else:
        try:
            path.unlink()
        except PermissionError:
            if is_win_host and _is_reparse_point(path):
                os.rmdir(path)
            else:
                raise


def _render_windows_cmd(target_version: str, entry_rel: Path) -> str:
    entry_win = str(entry_rel).replace("/", "\\")
    target_expr = f"%~dp0..\\..\\versions\\{target_version}\\{entry_win}"
    suffix = entry_rel.suffix.lower()
    if suffix in (".cmd", ".bat"):
        return f'@echo off\r\nsetlocal\r\ncall "{target_expr}" %*\r\nexit /b %ERRORLEVEL%\r\n'
    if suffix == ".py":
        py_expr = f"%~dp0..\\..\\versions\\{target_version}\\python\\python.exe"
        return (
            "@echo off\r\n"
            "setlocal\r\n"
            f'if exist "{py_expr}" goto :bundled\r\n'
            'py -3 -c "import sys" >nul 2>nul\r\n'
            "if not errorlevel 1 goto :pylauncher\r\n"
            f'python "{target_expr}" %*\r\n'
            "exit /b %ERRORLEVEL%\r\n"
            ":bundled\r\n"
            'set "PYTHONNOUSERSITE=1"\r\n'
            'set "PYTHONHOME="\r\n'
            'set "PYTHONPATH="\r\n'
            f'"{py_expr}" "{target_expr}" %*\r\n'
            "exit /b %ERRORLEVEL%\r\n"
            ":pylauncher\r\n"
            f'py -3 "{target_expr}" %*\r\n'
            "exit /b %ERRORLEVEL%\r\n"
        )
    return f'@echo off\r\nsetlocal\r\n"{target_expr}" %*\r\nexit /b %ERRORLEVEL%\r\n'


def _switch_windows_current(install_dir: Path, target_version: str, *, bin_dir: Path | None = None) -> Path:
    current = install_dir / "current"
    if _is_reparse_point(current):
        _remove_reparse_pointer(current)
    default_win_bin = current / "bin"
    default_win_bin.mkdir(parents=True, exist_ok=True)
    cleanup_stale_old_files(default_win_bin)

    rel_target = Path("versions") / target_version
    ptr_tmp = current / f".current.txt.tmp-{uuid.uuid4().hex[:8]}"
    ptr_tmp.write_text(str(rel_target) + "\n", encoding="utf-8")
    os.replace(ptr_tmp, current / "current.txt")

    entry_rel = _find_entrypoint_in(install_dir / rel_target) or Path("polystrata.py")
    cmd_body = _render_windows_cmd(target_version, entry_rel)
    cmd_path = default_win_bin / "polystrata.cmd"
    replace_locked_executable(cmd_path, cmd_body.encode("utf-8"))

    if bin_dir is not None:
        resolved_bin = bin_dir.expanduser().resolve()
        if resolved_bin != default_win_bin.resolve():
            resolved_bin.mkdir(parents=True, exist_ok=True)
            fwd_target = str(cmd_path.resolve()).replace("/", "\\")
            fwd_body = f'@echo off\r\nsetlocal\r\ncall "{fwd_target}" %*\r\nexit /b %ERRORLEVEL%\r\n'
            replace_locked_executable(resolved_bin / "polystrata.cmd", fwd_body.encode("utf-8"))
    return current


def perform_update(
    *,
    requested_version: str | None = None,
    check_only: bool = False,
    force: bool = False,
    install_dir: Path | None = None,
    bin_dir: Path | None = None,
    release_url: str | None = None,
    entry_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    os_name: str | None = None,
    arch: str | None = None,
    post_switch_check: Callable[[Path], None] | None = None,
    windows: bool | None = None,
) -> UpdateResult:
    """Execute a verified, atomic, rollback-safe PolyStrata self-update."""
    env_map = os.environ if env is None else env
    is_win = (os.name == "nt") if windows is None else windows

    if install_dir is None:
        _assert_updatable_origin(detect_install_origin(entry_path))
        raw_install_dir = default_install_dir(env_map, windows=is_win)
    else:
        raw_install_dir = Path(install_dir).expanduser()
    _assert_updatable_origin(detect_install_origin(raw_install_dir))
    target_install_dir = raw_install_dir.resolve()

    raw_bin_dir = (
        Path(bin_dir).expanduser()
        if bin_dir is not None
        else default_bin_dir(target_install_dir, env_map, windows=is_win)
    )
    target_bin_dir = raw_bin_dir.resolve()

    effective_release_url = (
        release_url
        if release_url is not None
        else (env_map.get("POLYSTRATA_RELEASE_URL") or "").strip() or None
    )
    allow_local_http = _is_local_release_source(effective_release_url)

    asset = fetch_release_asset(
        requested_version=requested_version,
        release_url=effective_release_url,
        os_name=os_name,
        arch=arch,
    )

    installed_ver = _installed_version(target_install_dir)
    target_ver = asset.version
    current_path = target_install_dir / "current"

    if installed_ver is not None and not force:
        if normalize_version(installed_ver) == normalize_version(target_ver) or (
            requested_version is None and not is_newer_version(target_ver, installed_ver)
        ):
            return UpdateResult(
                status="up_to_date",
                current_version=installed_ver,
                target_version=target_ver,
                install_dir=target_install_dir,
                bin_dir=target_bin_dir,
                active_path=current_path if current_path.exists() or current_path.is_symlink() else None,
                message=f"PolyStrata {installed_ver} is already up to date.",
            )

    if check_only:
        return UpdateResult(
            status="available",
            current_version=installed_ver,
            target_version=target_ver,
            install_dir=target_install_dir,
            bin_dir=target_bin_dir,
            active_path=current_path if current_path.exists() or current_path.is_symlink() else None,
            message=f"PolyStrata {target_ver} is available (installed: {installed_ver or 'none'}).",
        )

    if not is_win and current_path.exists() and not current_path.is_symlink():
        raise UpdateError(
            "invalid_install_layout",
            f"Expected {current_path} to be a symlink, but found a non-symlink file or directory.",
            exit_code=5,
        )

    bin_link = target_bin_dir / "polystrata"
    if not is_win and bin_link.is_dir() and not bin_link.is_symlink():
        raise UpdateError(
            "invalid_install_layout",
            f"Expected {bin_link} to be a symlink or file, but found a directory.",
            exit_code=5,
        )

    versions_dir = target_install_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    _, ext = platform_target_spec(os_name=os_name, arch=arch)

    with _UpdateLock(versions_dir / ".update.lock"):
        staging_dir = versions_dir / f".staging-{uuid.uuid4().hex[:10]}"
        staging_dir.mkdir(parents=True, exist_ok=True)
        backup_dir: Path | None = None
        bin_backup: Path | None = None
        win_custom_cmd_backup: Path | None = None
        version_dir = versions_dir / target_ver
        placed_version_dir = False
        switched = False

        prev_current_link: str | None = None
        prev_current_ptr: str | None = None
        prev_bin_link: str | None = None
        custom_win_cmd: Path | None = (
            target_bin_dir / "polystrata.cmd"
            if is_win and target_bin_dir != (current_path / "bin").resolve()
            else None
        )

        if current_path.is_symlink():
            prev_current_link = os.readlink(current_path)
        elif (current_path / "current.txt").is_file():
            prev_current_ptr = (current_path / "current.txt").read_text(encoding="utf-8")
        if bin_link.is_symlink():
            prev_bin_link = os.readlink(bin_link)

        try:
            archive_file = staging_dir / f"download{ext}"
            _download_and_verify(asset, archive_file, allow_local_http=allow_local_http)
            extract_dir = staging_dir / "extracted"
            content_root = safe_extract_archive(archive_file, extract_dir)
            if not (content_root / "VERSION").is_file():
                (content_root / "VERSION").write_text(target_ver + "\n", encoding="utf-8")

            if version_dir.exists():
                backup_dir = versions_dir / f".backup-{target_ver}-{uuid.uuid4().hex[:8]}"
                try:
                    os.replace(version_dir, backup_dir)
                except PermissionError as exc:
                    backup_dir = None
                    raise UpdateError(
                        "version_in_use",
                        f"Cannot replace {version_dir} because files are in use; close running PolyStrata processes and retry.",
                        exit_code=5,
                    ) from exc

            os.replace(content_root, version_dir)
            placed_version_dir = True

            if not is_win and bin_link.exists() and not bin_link.is_symlink():
                bin_backup = bin_link.with_name(f".{bin_link.name}.backup-{uuid.uuid4().hex[:8]}")
                os.replace(bin_link, bin_backup)
            if custom_win_cmd is not None and custom_win_cmd.is_file():
                win_custom_cmd_backup = custom_win_cmd.with_name(f".polystrata.cmd.backup-{uuid.uuid4().hex[:8]}")
                shutil.copy2(custom_win_cmd, win_custom_cmd_backup)

            switched = True
            if is_win:
                _switch_windows_current(target_install_dir, target_ver, bin_dir=target_bin_dir)
            else:
                _atomic_symlink_replace(current_path, Path("versions") / target_ver)
                entry_rel = _find_entrypoint_in(version_dir)
                if entry_rel is not None:
                    _atomic_symlink_replace(bin_link, current_path / entry_rel)

            verifier = post_switch_check or _default_post_switch_check
            verifier(current_path)

            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            if bin_backup is not None and bin_backup.exists():
                try:
                    bin_backup.unlink()
                except OSError:
                    pass
            if win_custom_cmd_backup is not None and win_custom_cmd_backup.exists():
                try:
                    win_custom_cmd_backup.unlink()
                except OSError:
                    pass
            return UpdateResult(
                status="updated",
                current_version=installed_ver,
                target_version=target_ver,
                install_dir=target_install_dir,
                bin_dir=target_bin_dir,
                active_path=current_path,
                message=f"Updated PolyStrata from {installed_ver or 'none'} to {target_ver}.",
            )
        except BaseException:
            # Step 1: restore version directories BEFORE restoring current/bin pointers.
            if placed_version_dir and version_dir.exists():
                shutil.rmtree(version_dir, ignore_errors=True)
            if backup_dir is not None and backup_dir.exists():
                try:
                    os.replace(backup_dir, version_dir)
                except OSError:
                    pass

            # Step 2: restore pointers and user bin shims (or clean first-install artifacts).
            if switched:
                if not is_win:
                    if prev_current_link is not None:
                        _atomic_symlink_replace(current_path, prev_current_link)
                    elif current_path.is_symlink():
                        try:
                            _remove_reparse_pointer(current_path)
                        except OSError:
                            pass
                    if prev_bin_link is not None:
                        _atomic_symlink_replace(bin_link, prev_bin_link)
                    elif bin_backup is not None and bin_backup.exists():
                        try:
                            os.replace(bin_backup, bin_link)
                        except OSError:
                            pass
                    elif bin_link.is_symlink():
                        try:
                            bin_link.unlink()
                        except OSError:
                            pass
                else:
                    if prev_current_ptr is not None:
                        prev_ver = Path(prev_current_ptr.strip()).name
                        if prev_ver:
                            try:
                                _switch_windows_current(target_install_dir, prev_ver, bin_dir=target_bin_dir)
                            except OSError:
                                pass
                    else:
                        for p in (current_path / "current.txt", current_path / "bin" / "polystrata.cmd"):
                            try:
                                if p.exists():
                                    p.unlink()
                            except OSError:
                                pass
                        if custom_win_cmd is not None:
                            if win_custom_cmd_backup is not None and win_custom_cmd_backup.exists():
                                try:
                                    os.replace(win_custom_cmd_backup, custom_win_cmd)
                                except OSError:
                                    pass
                            elif custom_win_cmd.exists():
                                try:
                                    custom_win_cmd.unlink()
                                except OSError:
                                    pass
            elif bin_backup is not None and bin_backup.exists() and not bin_link.exists():
                try:
                    os.replace(bin_backup, bin_link)
                except OSError:
                    pass
            if win_custom_cmd_backup is not None and win_custom_cmd_backup.exists():
                try:
                    win_custom_cmd_backup.unlink()
                except OSError:
                    pass
            raise
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)


def _default_bg_fetch(url: str, timeout: float) -> dict[str, Any] | None:
    parsed = urllib.parse.urlsplit(url)
    allow_local = parsed.scheme == "http" and is_loopback_host(parsed.hostname or "")
    try:
        text = _fetch_text(url, timeout=timeout, allow_local_http=allow_local)
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _refresh_cache_background(
    cache_file: Path,
    current: str,
    url: str,
    fetcher: Callable[[str, float], dict[str, Any] | None],
) -> None:
    try:
        payload = fetcher(url, _BG_CHECK_TIMEOUT_S)
        if not isinstance(payload, Mapping):
            return
        raw_tag = str(payload.get("tag_name") or payload.get("version") or "").strip()
        if not raw_tag:
            return
        record = {
            "checked_at": time.time(),
            "latest_version": normalize_version(raw_tag),
            "current_version": normalize_version(current),
            "release_url": str(payload.get("html_url") or url),
        }
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_name(f".{cache_file.name}.tmp-{uuid.uuid4().hex[:8]}")
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, cache_file)
    except Exception:
        return


def maybe_notify_update(
    current_version: str | None = None,
    *,
    command: str = "",
    as_json: bool = False,
    env: Mapping[str, str] | None = None,
    cache_path: Path | None = None,
    is_tty: bool | None = None,
    now: float | None = None,
    ttl_s: int = UPDATE_CHECK_TTL_S,
    release_url: str | None = None,
    stream: Any = None,
    fetcher: Callable[[str, float], dict[str, Any] | None] | None = None,
) -> str | None:
    """Emit a cached one-line update notice or trigger a non-blocking daemon refresh."""
    env_map = os.environ if env is None else env
    if (
        command == "update"
        or as_json
        or _truthy(env_map.get("POLYSTRATA_NO_UPDATE_CHECK"))
        or _truthy(env_map.get("CI"))
    ):
        return None

    err_stream = sys.stderr if stream is None else stream
    tty = bool(getattr(err_stream, "isatty", lambda: False)()) if is_tty is None else bool(is_tty)
    if not tty:
        return None

    if current_version:
        cur_ver = normalize_version(current_version)
    else:
        from . import product_version

        cur_ver = normalize_version(product_version(env=env_map))

    cache_file = cache_path or update_check_cache_path(env=env_map)
    now_ts = time.time() if now is None else float(now)

    try:
        if cache_file.is_file():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, Mapping) and isinstance(data.get("checked_at"), (int, float)):
                age = now_ts - float(data["checked_at"])
                if 0 <= age < ttl_s:
                    latest = normalize_version(str(data.get("latest_version") or ""))
                    if latest and is_newer_version(latest, cur_ver):
                        msg = (
                            f"PolyStrata {latest} is available (current: {cur_ver}). "
                            "Run `polystrata update` to upgrade."
                        )
                        try:
                            err_stream.write(msg + "\n")
                        except OSError:
                            pass
                        return msg
                    return None
    except (OSError, ValueError):
        pass

    target_url = (
        (release_url or "").strip()
        or (env_map.get("POLYSTRATA_RELEASE_URL") or "").strip()
        or DEFAULT_RELEASE_API
    )
    bg_fetcher = fetcher or _default_bg_fetch
    thread = threading.Thread(
        target=_refresh_cache_background,
        args=(cache_file, cur_ver, target_url, bg_fetcher),
        name="polystrata-update-check",
        daemon=True,
    )
    thread.start()
    return None


def run_update_cli(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    entry_path: Path | None = None,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    """CLI entrypoint for `polystrata update`."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    ap = argparse.ArgumentParser(
        prog="polystrata update",
        description="Safely update a script-installed PolyStrata binary installation with SHA-256 verification.",
    )
    ap.add_argument("--version", dest="target_version", help="Install a specific PolyStrata release version")
    ap.add_argument("--check", action="store_true", help="Check whether a newer version is available without installing")
    ap.add_argument("--force", action="store_true", help="Reinstall even if the target version is already active")
    ap.add_argument("--install-dir", type=Path, help="Override the PolyStrata program install directory")
    ap.add_argument("--bin-dir", type=Path, help="Override the user command symlink directory")
    ap.add_argument("--release-url", help="Override the release metadata URL or local directory")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    try:
        ns = ap.parse_args(list(argv))
    except SystemExit as exc:
        return int(exc.code or 0)

    try:
        result = perform_update(
            requested_version=ns.target_version,
            check_only=ns.check,
            force=ns.force,
            install_dir=ns.install_dir,
            bin_dir=ns.bin_dir,
            release_url=ns.release_url,
            entry_path=entry_path,
            env=env,
        )
    except UpdateError as exc:
        if ns.as_json:
            out_stream.write(json.dumps({"ok": False, "error": exc.kind, "message": exc.message}, indent=2) + "\n")
        else:
            err_stream.write(f"polystrata update: {exc.message}\n")
        return exc.exit_code
    except OSError as exc:
        if ns.as_json:
            out_stream.write(json.dumps({"ok": False, "error": "io_error", "message": str(exc)}, indent=2) + "\n")
        else:
            err_stream.write(f"polystrata update: I/O error: {exc}\n")
        return 5

    if ns.as_json:
        out_stream.write(json.dumps({"ok": True, **result.to_dict()}, indent=2) + "\n")
    else:
        out_stream.write(result.message + "\n")
    return 0

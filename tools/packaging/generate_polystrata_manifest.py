#!/usr/bin/env python3
"""Generate unified cross-platform `polystrata-manifest.txt` and `SHA256SUMS.txt`.

Scans a directory of built PolyStrata release archives (`polystrata-macos-arm64.tar.gz`,
`polystrata-linux-x86_64.tar.gz`, `polystrata-linux-aarch64.tar.gz`,
`polystrata-windows-x86_64.zip`, or versioned equivalents) and emits:

  - `polystrata-manifest.txt`: `<platform> <version> <filename> <sha256> <bytes>`
    ordered canonically (`macos-arm64`, `linux-x86_64`, `linux-aarch64`, `windows-x86_64`)
  - `SHA256SUMS.txt`: `<sha256>  <filename>` sorted by filename

Output formats are strictly compatible with:
  - `tools/packaging/polystrata-install.sh`
  - `tools/packaging/polystrata-install.ps1`
  - `.github/workflows/sign-macos-polystrata.yml`
  - `.github/workflows/homebrew-tap.yml`
  - `terminal/polystrata_cli/updater.py`

Usage:
    python3 tools/packaging/generate_polystrata_manifest.py --dir /path/to/dist \\
        [--version 0.2.20] [--out-dir /path/to/dist] [--base-url https://...] \\
        [--require-all] [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

PACKAGING_DIR = Path(__file__).resolve().parent
REPO_ROOT_DEFAULT = PACKAGING_DIR.parents[1]
if str(PACKAGING_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGING_DIR))

import package_polystrata_bundle as pb  # noqa: E402

PLATFORM_ORDER: tuple[str, ...] = pb.PLATFORM_ORDER
ALL_PLATFORM_ORDER: tuple[str, ...] = pb.ALL_PLATFORM_ORDER
PLATFORM_EXT: dict[str, str] = {
    plat: pb.PLATFORM_SPECS[plat]["archive_ext"] for plat in ALL_PLATFORM_ORDER
}
CANONICAL_ARCHIVE_NAME: dict[str, str] = {
    plat: pb.PLATFORM_SPECS[plat]["archive_name"] for plat in ALL_PLATFORM_ORDER
}

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")

IGNORED_EXACT_NAMES = frozenset({
    "polystrata-manifest.txt",
    "SHA256SUMS.txt",
    "polystrata-install.sh",
    "polystrata-install.ps1",
    ".DS_Store",
})


def is_safe_token(token: str) -> bool:
    return bool(token) and token not in (".", "..") and ".." not in token and bool(_SAFE_TOKEN_RE.match(token))


def parse_archive_filename(filename: str) -> tuple[str, str | None] | None:
    """Parse a release archive filename into `(platform, embedded_version_or_None)`.

    Accepts canonical (`polystrata-<platform><ext>`) and versioned
    (`polystrata-<ver>-<platform><ext>`) names for the core platforms and optional AMD HIP family bundles.
    Returns `None` for any unknown platform, wrong extension, or malformed name.
    """
    if not is_safe_token(filename):
        return None
    for plat in sorted(ALL_PLATFORM_ORDER, key=len, reverse=True):
        ext = PLATFORM_EXT[plat]
        canonical = CANONICAL_ARCHIVE_NAME[plat]
        if filename == canonical:
            return plat, None
        suffix = f"-{plat}{ext}"
        if filename.startswith("polystrata-") and filename.endswith(suffix):
            raw_ver = filename[len("polystrata-"):-len(suffix)]
            ver = raw_ver.lstrip("v")
            if raw_ver and ver and _VERSION_RE.match(ver) and ".." not in ver:
                return plat, ver
    return None


def _is_ignored_dir_entry(name: str) -> bool:
    return name in IGNORED_EXACT_NAMES or name.lower().endswith(".sha256")


def _read_embedded_version(archive_path: Path, platform: str) -> str | None:
    """Inspect top-level or 1-dir-deep `VERSION` inside an archive if readable."""
    try:
        if PLATFORM_EXT[platform] == ".zip":
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    norm = pb._norm_member(info.filename)
                    if not norm:
                        continue
                    parts = norm.split("/")
                    if parts[-1] == "VERSION" and len(parts) <= 2:
                        with zf.open(info, "r") as fh:
                            raw = fh.read(256).decode("utf-8", errors="replace")
                        first = raw.splitlines()[0].strip().lstrip("v") if raw.splitlines() else ""
                        if first and _VERSION_RE.match(first) and ".." not in first:
                            return first
        else:
            with tarfile.open(archive_path, "r:gz") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    norm = pb._norm_member(member.name)
                    if not norm:
                        continue
                    parts = norm.split("/")
                    if parts[-1] == "VERSION" and len(parts) <= 2:
                        fh = tf.extractfile(member)
                        raw = (fh.read(256) if fh is not None else b"").decode("utf-8", errors="replace")
                        first = raw.splitlines()[0].strip().lstrip("v") if raw.splitlines() else ""
                        if first and _VERSION_RE.match(first) and ".." not in first:
                            return first
    except (OSError, tarfile.TarError, zipfile.BadZipFile):
        return None
    return None


def _validate_base_url(base_url: str | None) -> str | None:
    if base_url is None:
        return None
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("--base-url must not be empty")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"invalid --base-url (expected http(s)://host/...): {base_url!r}")
    return cleaned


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


def generate_manifests(
    release_dir: Path,
    *,
    out_dir: Path | None = None,
    version: str | None = None,
    base_url: str | None = None,
    require_platforms: tuple[str, ...] | list[str] | None = None,
    require_all: bool = False,
    repo_root: Path = REPO_ROOT_DEFAULT,
) -> dict[str, Any]:
    """Scan `release_dir` and atomically emit `polystrata-manifest.txt` and `SHA256SUMS.txt`."""
    release_dir = Path(release_dir).resolve()
    if not release_dir.is_dir():
        raise FileNotFoundError(f"release directory does not exist: {release_dir}")

    dest_dir = Path(out_dir).resolve() if out_dir is not None else release_dir
    clean_base_url = _validate_base_url(base_url)

    explicit_ver: str | None = None
    if version is not None:
        explicit_ver = version.strip().lstrip("v")
        if not explicit_ver or not _VERSION_RE.match(explicit_ver) or ".." in explicit_ver:
            raise ValueError(f"invalid --version value: {version!r}")

    required_set: set[str] = set()
    if require_all:
        required_set.update(PLATFORM_ORDER)
    for req_p in (require_platforms or ()):
        if req_p not in PLATFORM_EXT:
            raise ValueError(f"unknown required platform {req_p!r}; expected one of {', '.join(ALL_PLATFORM_ORDER)}")
        required_set.add(req_p)

    by_platform: dict[str, tuple[Path, str | None]] = {}
    for entry in sorted(release_dir.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and not entry.is_symlink():
            continue
        if _is_ignored_dir_entry(entry.name):
            continue
        if not entry.is_file():
            raise ValueError(f"unreadable or broken entry in {release_dir}: {entry.name}")

        parsed = parse_archive_filename(entry.name)
        if parsed is None:
            expected = ", ".join(CANONICAL_ARCHIVE_NAME[p] for p in ALL_PLATFORM_ORDER)
            raise ValueError(
                f"unknown or unsupported platform archive {entry.name!r} in {release_dir} "
                f"(expected one of: {expected})"
            )
        plat, fname_ver = parsed
        if plat in by_platform:
            prev_path, _ = by_platform[plat]
            raise ValueError(
                f"duplicate archive for platform {plat}: {prev_path.name!r} and {entry.name!r}"
            )
        size_bytes = entry.stat().st_size
        if size_bytes <= 0:
            raise ValueError(f"archive is empty (0 bytes): {entry.name}")
        by_platform[plat] = (entry, fname_ver)

    if not by_platform:
        raise ValueError(f"no PolyStrata release archives found in {release_dir}")

    missing_required = [p for p in ALL_PLATFORM_ORDER if p in required_set and p not in by_platform]
    if missing_required:
        raise ValueError(f"missing required platform archive(s): {', '.join(missing_required)}")

    # Resolve & cross-check release version across all discovered archives.
    discovered_versions: dict[str, str] = {}
    for plat in ALL_PLATFORM_ORDER:
        if plat not in by_platform:
            continue
        path, fname_ver = by_platform[plat]
        embedded_ver = _read_embedded_version(path, plat)
        if fname_ver and embedded_ver and fname_ver != embedded_ver:
            raise ValueError(
                f"version mismatch in {path.name}: filename says {fname_ver!r}, internal VERSION says {embedded_ver!r}"
            )
        inferred = embedded_ver or fname_ver
        if explicit_ver is not None and inferred is not None and inferred != explicit_ver:
            raise ValueError(
                f"version mismatch for {path.name}: archive reports {inferred!r}, --version is {explicit_ver!r}"
            )
        if inferred is not None:
            discovered_versions[path.name] = inferred

    if explicit_ver is not None:
        resolved_version = explicit_ver
    else:
        unique_versions = sorted(set(discovered_versions.values()))
        if len(unique_versions) > 1:
            detail = ", ".join(f"{k}={v}" for k, v in sorted(discovered_versions.items()))
            raise ValueError(f"conflicting versions across release archives ({detail}); pass --version or rebuild")
        if len(unique_versions) == 1:
            resolved_version = unique_versions[0]
        else:
            resolved_version = pb.detect_version(repo_root)
            if not resolved_version or not _VERSION_RE.match(resolved_version) or ".." in resolved_version:
                raise ValueError("could not determine release version from archives or repository; pass --version")

    records: list[dict[str, Any]] = []
    for plat in ALL_PLATFORM_ORDER:
        if plat not in by_platform:
            continue
        path, _ = by_platform[plat]
        digest = pb.sha256_file(path).lower()
        size_bytes = path.stat().st_size
        rec: dict[str, Any] = {
            "platform": plat,
            "version": resolved_version,
            "filename": path.name,
            "sha256": digest,
            "bytes": size_bytes,
        }
        if clean_base_url is not None:
            rec["url"] = f"{clean_base_url}/{path.name}"
        records.append(rec)

    manifest_lines = [
        f"{r['platform']} {r['version']} {r['filename']} {r['sha256']} {r['bytes']}"
        for r in records
    ]
    sha256_lines = [
        f"{r['sha256']}  {r['filename']}"
        for r in sorted(records, key=lambda item: item["filename"])
    ]

    manifest_path = dest_dir / "polystrata-manifest.txt"
    sha256sums_path = dest_dir / "SHA256SUMS.txt"
    _write_text_atomic(manifest_path, "\n".join(manifest_lines) + "\n")
    _write_text_atomic(sha256sums_path, "\n".join(sha256_lines) + "\n")

    return {
        "version": resolved_version,
        "release_dir": str(release_dir),
        "manifest_file": str(manifest_path),
        "sha256sums_file": str(sha256sums_path),
        "base_url": clean_base_url,
        "platforms": [r["platform"] for r in records],
        "assets": records,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate cross-platform polystrata-manifest.txt and SHA256SUMS.txt for release archives.",
    )
    ap.add_argument("--dir", required=True, type=Path, help="Directory containing built PolyStrata release archives")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for manifest and SHA256SUMS.txt (default: --dir)")
    ap.add_argument("--version", default=None, help="Release version string (default: inferred and verified from archives)")
    ap.add_argument("--base-url", default=None, help="Optional release download base URL (recorded in --json output)")
    ap.add_argument(
        "--require-platform",
        action="append",
        choices=list(ALL_PLATFORM_ORDER),
        default=[],
        help="Require a specific platform archive to be present (repeatable)",
    )
    ap.add_argument("--require-all", action="store_true", help="Require all 4 platforms to be present")
    ap.add_argument("--repo", type=Path, default=REPO_ROOT_DEFAULT, help="PolyStrata repository root (fallback version detection)")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args(argv)

    try:
        result = generate_manifests(
            args.dir,
            out_dir=args.out_dir,
            version=args.version,
            base_url=args.base_url,
            require_platforms=args.require_platform,
            require_all=args.require_all,
            repo_root=args.repo,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"generate_polystrata_manifest: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        plats = ", ".join(result["platforms"])
        print(
            f"Generated {result['manifest_file']} and {result['sha256sums_file']} "
            f"(version={result['version']}, platforms={plats})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

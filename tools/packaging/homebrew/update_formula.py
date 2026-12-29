#!/usr/bin/env python3
"""Deterministically render or update the PolyStrata Homebrew Formula.

Examples:
    python3 tools/packaging/homebrew/update_formula.py --version 0.2.21 --sha256 <64-hex> --dry-run
    python3 tools/packaging/homebrew/update_formula.py --version 0.2.21 --sha256 <64-hex> --formula Formula/polystrata.rb
    python3 tools/packaging/homebrew/update_formula.py --version 0.2.21 --sha256 <64-hex> --check
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import urllib.parse
from pathlib import Path

DEFAULT_FORMULA = Path(__file__).resolve().parent / "Formula" / "polystrata.rb"
DEFAULT_RELEASE_REPO = "simplexai-labs/PolyStrata"
DEFAULT_ARCHIVE_NAME = "polystrata-macos-arm64.tar.gz"

_VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_URL_LINE_RE = re.compile(r'^([ \t]*url\s+")[^"]+(".*)$', re.MULTILINE)
_VERSION_LINE_RE = re.compile(r'^([ \t]*version\s+")[^"]+(".*)$', re.MULTILINE)
_SHA256_LINE_RE = re.compile(r'^([ \t]*sha256\s+")[^"]+(".*)$', re.MULTILINE)


def validate_version(raw: str) -> str:
    ver = raw.strip()
    if ver.startswith("v"):
        ver = ver[1:]
    if not _VERSION_RE.fullmatch(ver) or ".." in ver:
        raise ValueError(f"invalid release version: {raw!r} (expected semver like 0.2.20)")
    return ver


def validate_sha256(raw: str) -> str:
    digest = raw.strip().lower()
    if not _SHA256_RE.fullmatch(digest):
        raise ValueError(f"invalid sha256 digest: {raw!r} (expected 64 lowercase hex characters)")
    return digest


def validate_url(raw: str) -> str:
    url = raw.strip()
    if not url.startswith("https://"):
        raise ValueError(f"formula url must use https://: {raw!r}")
    if any(ch in url for ch in ('"', "'", "\\", "#", "\n", "\r", " ", "\t")):
        raise ValueError(f"formula url contains unsafe characters: {raw!r}")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc or not parsed.path or parsed.path == "/":
        raise ValueError(f"invalid https formula url: {raw!r}")
    return url


def default_release_url(version: str, tag: str | None = None, repo: str = DEFAULT_RELEASE_REPO) -> str:
    resolved_tag = (tag.strip() if tag else f"v{version}")
    if any(ch in resolved_tag for ch in ('/', '\\', '..', '"', "'", ' ', '\n', '\r')):
        raise ValueError(f"invalid release tag: {resolved_tag!r}")
    return validate_url(f"https://github.com/{repo}/releases/download/{resolved_tag}/{DEFAULT_ARCHIVE_NAME}")


def render_formula(template_text: str, *, version: str, url: str, sha256: str) -> str:
    ver = validate_version(version)
    clean_url = validate_url(url)
    digest = validate_sha256(sha256)

    updated, n_url = _URL_LINE_RE.subn(lambda m: f"{m.group(1)}{clean_url}{m.group(2)}", template_text, count=1)
    if n_url != 1:
        raise ValueError("formula template is missing a `url \"...\"` declaration")
    updated, n_ver = _VERSION_LINE_RE.subn(lambda m: f"{m.group(1)}{ver}{m.group(2)}", updated, count=1)
    if n_ver != 1:
        raise ValueError("formula template is missing a `version \"...\"` declaration")
    updated, n_sha = _SHA256_LINE_RE.subn(lambda m: f"{m.group(1)}{digest}{m.group(2)}", updated, count=1)
    if n_sha != 1:
        raise ValueError("formula template is missing a `sha256 \"...\"` declaration")
    return updated


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Update version, url, and sha256 in the PolyStrata Homebrew Formula.")
    ap.add_argument("--formula", type=Path, default=DEFAULT_FORMULA, help="Input Formula .rb file")
    ap.add_argument("--out", type=Path, default=None, help="Output path (default: update --formula in place)")
    ap.add_argument("--version", required=True, help="Release version (e.g. 0.2.20 or v0.2.20)")
    ap.add_argument("--tag", default=None, help="Release tag for default URL (default: v<version>)")
    ap.add_argument("--url", default=None, help="Explicit https:// tarball URL")
    ap.add_argument("--sha256", required=True, help="64-character hex SHA-256 of polystrata-macos-arm64.tar.gz")
    ap.add_argument("--dry-run", action="store_true", help="Print rendered Formula to stdout without writing")
    ap.add_argument("--check", action="store_true", help="Exit 0 iff --formula already matches rendered output")
    args = ap.parse_args(argv)

    if not args.formula.is_file():
        print(f"update_formula: formula not found: {args.formula}", file=sys.stderr)
        return 2

    try:
        ver = validate_version(args.version)
        url = validate_url(args.url) if args.url else default_release_url(ver, args.tag)
        digest = validate_sha256(args.sha256)
        original = args.formula.read_text(encoding="utf-8")
        rendered = render_formula(original, version=ver, url=url, sha256=digest)
    except ValueError as exc:
        print(f"update_formula: {exc}", file=sys.stderr)
        return 2

    if args.check:
        if original == rendered:
            return 0
        print(f"update_formula: {args.formula} is out of date for version {ver}", file=sys.stderr)
        return 1

    if args.dry_run:
        sys.stdout.write(rendered)
        return 0

    target = args.out if args.out is not None else args.formula
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(rendered, encoding="utf-8", newline="\n")
    os.replace(tmp, target)
    print(f"Updated {target} -> version={ver} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Strict tar-level verifier for macOS arm64 strata-poly release archives.

Checks the actual `.tar.gz` entries directly via `tarfile` (never trusting local staging dirs):
  - required top-level files (`strata-poly`, `strata-vision`, `BUILD.json`, `LICENSE`, `profiles/qwen4exp-40x256.prof`)
  - optional top-level `strata-omni` (verified for `+x` permission and arm64 Mach-O header when present)
  - every `.metal` shader from `engine/metal/src/poly/metal/` bundled under `metal/`
  - `metal/strata-quant-common.h` present, full header text (starts with `#ifndef GGML_COMMON_DECL`, not forwarder),
    and byte-identical to `engine/include/strata/quant/strata-quant-common.h`
  - zero AppleDouble (`._*`) entries and zero symlinks/hardlinks
  - archive size strictly under 2 GiB
  - optional `BUILD.json` checks for `commit`, `src`, `vision_src`, and `omni_src`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
QUANT_HEADER_REL = Path("engine/include/strata/quant/strata-quant-common.h")
METAL_SRC_REL = Path("engine/metal/src/poly")
_QUANT_HEADER_RE = re.compile(rb"(?m)^#ifndef GGML_COMMON_DECL\r?$")
REQUIRED_FILES = (
    "strata-poly",
    "strata-vision",
    "BUILD.json",
    "LICENSE",
    "profiles/qwen4exp-40x256.prof",
    "metal/strata-quant-common.h",
)
OPTIONAL_EXECUTABLES = ("strata-omni",)

_MH_MAGIC_64_LE = b"\xcf\xfa\xed\xfe"
_FAT_MAGIC_BE = b"\xca\xfe\xba\xbe"
_FAT_MAGIC_64_BE = b"\xca\xfe\xba\xbf"
_CPU_TYPE_ARM64 = 0x0100000C


def validate_arm64_macho_bytes(data: bytes, label: str) -> str | None:
    """Validate that `data` starts with a macOS arm64 64-bit Mach-O (or universal fat Mach-O with arm64 slice)."""
    if len(data) < 8:
        return f"{label}: expected macOS arm64 Mach-O binary, got {len(data)} bytes"
    magic = data[:4]
    if magic == _MH_MAGIC_64_LE:
        cputype = int.from_bytes(data[4:8], "little")
        if cputype != _CPU_TYPE_ARM64:
            return f"{label}: expected arm64 Mach-O (cputype=0x{_CPU_TYPE_ARM64:08x}), got 0x{cputype:08x}"
        return None
    if magic in (_FAT_MAGIC_BE, _FAT_MAGIC_64_BE):
        nfat = int.from_bytes(data[4:8], "big")
        entry_size = 20 if magic == _FAT_MAGIC_BE else 32
        if not (1 <= nfat <= 20) or 8 + entry_size * nfat > len(data):
            return f"{label}: invalid universal Mach-O header (nfat={nfat})"
        for idx in range(nfat):
            cputype = int.from_bytes(data[8 + entry_size * idx : 12 + entry_size * idx], "big")
            if cputype == _CPU_TYPE_ARM64:
                return None
        return f"{label}: universal Mach-O does not contain an arm64 slice"
    if magic == b"\x7fELF":
        kind = "Linux ELF binary"
    elif data[:2] == b"MZ":
        kind = "Windows PE/MZ executable"
    elif data[:2] == b"#!":
        kind = "script (#!)"
    else:
        kind = f"magic={magic!r}"
    return f"{label}: expected macOS arm64 Mach-O binary, got {kind}"


def _norm_member(name: str) -> str:
    n = name.replace("\\", "/")
    while n.startswith("./"):
        n = n[2:]
    return n.rstrip("/")


def verify_poly_mac_archive(
    archive_path: Path,
    repo_root: Path,
    *,
    expected_commit: str | None = None,
    expected_src: str | None = None,
    expected_vision_src: str | None = None,
    expected_omni_src: str | None = None,
) -> tuple[bool, list[str], dict]:
    errors: list[str] = []
    info: dict = {"archive": str(archive_path)}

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

    files_in_tar: dict[str, tarfile.TarInfo] = {}
    appledouble: list[str] = []
    links: list[str] = []
    build_json: dict | None = None

    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            norm = _norm_member(member.name)
            if not norm:
                continue
            base = norm.rsplit("/", 1)[-1]
            if base.startswith("._") or "__MACOSX" in norm.split("/"):
                appledouble.append(norm)
            if member.issym() or member.islnk():
                links.append(norm)
            if member.isfile():
                files_in_tar[norm] = member

        info["file_count"] = len(files_in_tar)
        info["appledouble_count"] = len(appledouble)
        info["link_count"] = len(links)
        if appledouble:
            errors.append(f"AppleDouble entries found ({len(appledouble)}): {appledouble[:5]}")
        if links:
            errors.append(f"symlink/hardlink entries found ({len(links)}): {links[:5]}")

        for req in REQUIRED_FILES:
            if req not in files_in_tar:
                errors.append(f"missing required archive entry: {req}")

        info["omni_bundled"] = "strata-omni" in files_in_tar
        for opt_exe in OPTIONAL_EXECUTABLES:
            opt_member = files_in_tar.get(opt_exe)
            if opt_member is not None:
                if (opt_member.mode & 0o111) == 0:
                    errors.append(
                        f"optional executable missing +x permission bit: {opt_exe} (mode={oct(opt_member.mode)})"
                    )
                fh = tf.extractfile(opt_member)
                head = fh.read(4096) if fh is not None else b""
                err = validate_arm64_macho_bytes(head, opt_exe)
                if err:
                    errors.append(err)

        bundled_metals = sorted(
            k.split("/", 1)[1] for k in files_in_tar if k.startswith("metal/") and k.endswith(".metal")
        )
        info["metal_files_bundled"] = len(bundled_metals)
        missing_metals = [m for m in expected_metals if f"metal/{m}" not in files_in_tar]
        if missing_metals:
            errors.append(f"missing Metal shader(s) under metal/: {missing_metals}")

        qh_member = files_in_tar.get("metal/strata-quant-common.h")
        if qh_member is not None:
            fh = tf.extractfile(qh_member)
            qh_data = fh.read() if fh is not None else b""
            info["strata_quant_common_h_bytes"] = len(qh_data)
            info["strata_quant_common_h_sha256"] = hashlib.sha256(qh_data).hexdigest()
            if not _QUANT_HEADER_RE.search(qh_data):
                errors.append(
                    "metal/strata-quant-common.h is not full quant header text (looks like forwarder or truncated)"
                )
            elif quant_bytes is not None and qh_data != quant_bytes:
                errors.append("metal/strata-quant-common.h content differs from engine/include/strata/quant/strata-quant-common.h")
            info["strata_quant_common_h_bundled"] = (
                bool(_QUANT_HEADER_RE.search(qh_data)) and (quant_bytes is None or qh_data == quant_bytes)
            )
        else:
            info["strata_quant_common_h_bundled"] = False

        bj_member = files_in_tar.get("BUILD.json")
        if bj_member is not None:
            fh = tf.extractfile(bj_member)
            try:
                build_json = json.loads((fh.read() if fh is not None else b"").decode("utf-8"))
                info["build_json"] = build_json
            except Exception as exc:
                errors.append(f"invalid BUILD.json: {exc}")

    if build_json is not None:
        if expected_commit and build_json.get("commit") != expected_commit:
            errors.append(f"BUILD.json commit mismatch: got {build_json.get('commit')!r}, expected {expected_commit!r}")
        if expected_src and build_json.get("src") != expected_src:
            errors.append(f"BUILD.json src mismatch: got {build_json.get('src')!r}, expected {expected_src!r}")
        if expected_vision_src and build_json.get("vision_src") != expected_vision_src:
            errors.append(
                f"BUILD.json vision_src mismatch: got {build_json.get('vision_src')!r}, expected {expected_vision_src!r}"
            )
        if expected_omni_src and build_json.get("omni_src") != expected_omni_src:
            errors.append(
                f"BUILD.json omni_src mismatch: got {build_json.get('omni_src')!r}, expected {expected_omni_src!r}"
            )
        if "omni_source_hash" in build_json and build_json.get("omni_source_hash") != build_json.get("omni_src"):
            errors.append(
                f"BUILD.json omni_source_hash {build_json.get('omni_source_hash')!r} != omni_src {build_json.get('omni_src')!r}"
            )

    return len(errors) == 0, errors, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify macOS arm64 strata-poly release tarball strictly via tarfile.")
    ap.add_argument("archive", type=Path, help="Path to strata-poly-macos-arm64-*.tar.gz")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3], help="PolyStrata repo root")
    ap.add_argument("--expected-commit", default=None)
    ap.add_argument("--expected-src", default=None)
    ap.add_argument("--expected-vision-src", default=None)
    ap.add_argument("--expected-omni-src", default=None)
    ap.add_argument("--json", action="store_true", help="Print JSON summary")
    args = ap.parse_args(argv)

    ok, errors, info = verify_poly_mac_archive(
        args.archive,
        args.repo,
        expected_commit=args.expected_commit,
        expected_src=args.expected_src,
        expected_vision_src=args.expected_vision_src,
        expected_omni_src=args.expected_omni_src,
    )
    if args.json:
        print(json.dumps({"ok": ok, "errors": errors, "info": info}, indent=2))
    else:
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {args.archive.name}: files={info.get('file_count', 0)} "
            f"metals={info.get('metal_files_bundled', 0)} "
            f"quant_h={info.get('strata_quant_common_h_bundled', False)}"
        )
        for err in errors:
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

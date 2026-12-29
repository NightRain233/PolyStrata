#!/usr/bin/env python3
"""Cross-platform Mach-O code signing for PolyStrata macOS arm64 tarballs via rcodesign.

Runs on Linux (ubuntu-24.04) or macOS using only the Python standard library:
  - Scans a .tar.gz archive for signable thin 64-bit (0xFEEDFACF, excluding MH_OBJECT/MH_CORE)
    and universal fat (0xCAFEBABE) Mach-O files.
  - Parses LC_CODE_SIGNATURE to verify whether each Mach-O carries a Developer ID signature
    (hardened runtime 0x10000, non-ad-hoc 0x2, non-empty CMS blob).
  - By default re-signs EVERY signable Mach-O in the archive with the same Developer ID and
    explicit per-binary `--binary-identifier` so Hardened Runtime Library Validation never
    rejects mixed Team IDs between bundled CPython / dylibs / engine executables.
    Pass `--skip-already-signed` to opt out of re-signing already Developer ID signed files.
  - Deterministically repacks the .tar.gz and writes an updated `<archive>.sha256`.
  - Supports `--dry-run` (no certificate or rcodesign binary required) to inspect Mach-O files
    and output JSON statistics for CI and tests.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Callable

THIN_64_MAGIC = b"\xcf\xfa\xed\xfe"  # MH_MAGIC_64 (little-endian)
FAT_MAGIC = b"\xca\xfe\xba\xbe"      # FAT_MAGIC (big-endian)
MACHO_MAGIC = {THIN_64_MAGIC, FAT_MAGIC}

MH_OBJECT = 0x1
MH_CORE = 0x4
_EXCLUDED_FILETYPES = frozenset({MH_OBJECT, MH_CORE})

LC_CODE_SIGNATURE = 0x1D
CSMAGIC_EMBEDDED_SIGNATURE = 0xFADE0CC0
CSSLOT_CODEDIRECTORY = 0
CSSLOT_SIGNATURESLOT = 0x10000
CS_ADHOC = 0x2
CS_RUNTIME = 0x10000

IDENTIFIER_PREFIX = "com.simplexai.polystrata"


def _be32(data: bytes, at: int) -> int:
    if at < 0 or at + 4 > len(data):
        return 0
    return int.from_bytes(data[at:at + 4], "big")


def _le32(data: bytes, at: int) -> int:
    if at < 0 or at + 4 > len(data):
        return 0
    return int.from_bytes(data[at:at + 4], "little")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_signable_thin64(image: bytes) -> bool:
    if len(image) < 32 or image[:4] != THIN_64_MAGIC:
        return False
    filetype = _le32(image, 12)
    return filetype != 0 and filetype not in _EXCLUDED_FILETYPES


def is_macho(data: bytes) -> bool:
    """Return True if data is a signable thin 64-bit or fat Mach-O (excluding MH_OBJECT/MH_CORE and Java .class)."""
    if len(data) < 32:
        return False
    magic = data[:4]
    if magic == THIN_64_MAGIC:
        return _is_signable_thin64(data)
    if magic == FAT_MAGIC:
        nfat = _be32(data, 4)
        if not (1 <= nfat <= 20) or 8 + 20 * nfat > len(data):
            return False
        for index in range(nfat):
            at = 8 + 20 * index
            offset = _be32(data, at + 8)
            size = _be32(data, at + 12)
            if size < 32 or offset + size > len(data):
                return False
            if not _is_signable_thin64(data[offset:offset + size]):
                return False
        return True
    return False


def binary_identifier_for(member_name: str) -> str:
    """Build a deterministic reverse-DNS Code Directory identifier preserving binary basename."""
    base = Path(member_name.replace("\\", "/")).name or "binary"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip(".-") or "binary"
    return f"{IDENTIFIER_PREFIX}.{stem}"


def developer_id_signed(data: bytes) -> bool:
    """Return True iff every Mach-O slice has a non-ad-hoc Developer ID signature
    with the hardened runtime flag (0x10000) and a non-empty CMS signature blob."""
    if not is_macho(data):
        return False

    images: list[bytes] = []
    if data[:4] == FAT_MAGIC:
        nfat = _be32(data, 4)
        for index in range(nfat):
            at = 8 + 20 * index
            offset = _be32(data, at + 8)
            size = _be32(data, at + 12)
            images.append(data[offset:offset + size])
    else:
        images.append(data)

    for image in images:
        ncmds = _le32(image, 16)
        signature = b""
        cursor = 32
        for _ in range(ncmds):
            if cursor + 8 > len(image):
                return False
            cmd = _le32(image, cursor)
            cmdsize = _le32(image, cursor + 4)
            if cmdsize < 8 or cursor + cmdsize > len(image):
                return False
            if cmd == LC_CODE_SIGNATURE:
                if cmdsize < 16:
                    return False
                start = _le32(image, cursor + 8)
                sig_size = _le32(image, cursor + 12)
                if start + sig_size > len(image):
                    return False
                signature = image[start:start + sig_size]
            cursor += cmdsize

        if len(signature) < 12 or _be32(signature, 0) != CSMAGIC_EMBEDDED_SIGNATURE:
            return False
        count = _be32(signature, 8)
        if count == 0 or 12 + 8 * count > len(signature):
            return False
        blobs: dict[int, bytes] = {}
        for index in range(count):
            blob_type = _be32(signature, 12 + 8 * index)
            blob_off = _be32(signature, 16 + 8 * index)
            if blob_off >= len(signature):
                return False
            blobs[blob_type] = signature[blob_off:]

        cd = blobs.get(CSSLOT_CODEDIRECTORY, b"")
        cms = blobs.get(CSSLOT_SIGNATURESLOT, b"")
        if len(cd) < 16 or len(cms) < 8:
            return False
        flags = _be32(cd, 12)
        cms_len = _be32(cms, 4)
        if (flags & CS_ADHOC) != 0 or (flags & CS_RUNTIME) == 0 or cms_len <= 8:
            return False

    return True


def scan_archive(archive_path: Path) -> dict:
    """Inspect all signable Mach-O regular files inside a tar.gz archive without modifying it."""
    archive_path = Path(archive_path)
    signed: list[str] = []
    unsigned: list[str] = []
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            data = fh.read()
            if not is_macho(data):
                continue
            if developer_id_signed(data):
                signed.append(member.name)
            else:
                unsigned.append(member.name)
    return {
        "archive": str(archive_path),
        "total_macho": len(signed) + len(unsigned),
        "signed_count": len(signed),
        "unsigned_count": len(unsigned),
        "signed": signed,
        "unsigned": unsigned,
    }


def make_rcodesign_signer(
    rcodesign: str,
    developer_id: Path,
    password_file: Path,
    work_dir: Path,
) -> Callable[[str, bytes], bytes]:
    """Return a signer callback that invokes rcodesign preserving binary basename and identifier."""
    def _sign(name: str, data: bytes) -> bytes:
        base = Path(name.replace("\\", "/")).name
        safe_base = re.sub(r"[^A-Za-z0-9._+-]+", "_", base) or "binary"
        identifier = binary_identifier_for(name)
        bin_dir = Path(tempfile.mkdtemp(prefix="bin-", dir=str(work_dir)))
        binary = bin_dir / safe_base
        try:
            binary.write_bytes(data)
            binary.chmod(0o755)
            subprocess.run(
                [
                    rcodesign,
                    "sign",
                    "--p12-file", str(developer_id),
                    "--p12-password-file", str(password_file),
                    "--for-notarization",
                    "--code-signature-flags", "runtime",
                    "--binary-identifier", identifier,
                    str(binary),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            signed_bytes = binary.read_bytes()
        finally:
            shutil.rmtree(bin_dir, ignore_errors=True)
        if not developer_id_signed(signed_bytes):
            raise RuntimeError(f"rcodesign left {name} without a valid Developer ID hardened-runtime signature")
        return signed_bytes

    return _sign


def sign_archive(
    source: Path,
    output: Path,
    sign_fn: Callable[[str, bytes], bytes],
    *,
    force_resign: bool = True,
) -> dict:
    """Deterministically repack source tar.gz to output, signing Mach-O members.

    When force_resign is True (default), every signable Mach-O is re-signed under the caller's
    Team ID so Hardened Runtime Library Validation does not reject mixed third-party Team IDs.
    """
    source = Path(source).resolve()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    signed_now: list[str] = []
    already_signed: list[str] = []

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=".sign-archive-", suffix=".tar.gz", dir=str(output.parent))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        with tarfile.open(source, "r:gz") as tar_in, \
                tmp_path.open("wb") as raw_out, \
                gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz_out, \
                tarfile.open(fileobj=gz_out, mode="w", format=tar_in.format) as tar_out:
            for member in tar_in.getmembers():
                if member.isfile():
                    fh = tar_in.extractfile(member)
                    data = fh.read() if fh is not None else b""
                    if is_macho(data):
                        if not force_resign and developer_id_signed(data):
                            already_signed.append(member.name)
                        else:
                            new_data = sign_fn(member.name, data)
                            if not developer_id_signed(new_data):
                                raise RuntimeError(
                                    f"signer produced invalid Developer ID signature for {member.name}"
                                )
                            data = new_data
                            member.size = len(data)
                            signed_now.append(member.name)
                    tar_out.addfile(member, io.BytesIO(data))
                else:
                    tar_out.addfile(member)
        os.replace(tmp_path, output)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    digest = sha256_file(output)
    sha_path = Path(f"{output}.sha256")
    tmp_sha = Path(f"{output}.sha256.tmp")
    tmp_sha.write_text(f"{digest}  {output.name}\n", encoding="utf-8", newline="\n")
    os.replace(tmp_sha, sha_path)

    return {
        "archive": str(source),
        "output": str(output),
        "sha256_file": str(sha_path),
        "sha256": digest,
        "bytes": output.stat().st_size,
        "force_resign": force_resign,
        "total_macho": len(signed_now) + len(already_signed),
        "signed_now_count": len(signed_now),
        "already_signed_count": len(already_signed),
        "signed_now": signed_now,
        "already_signed": already_signed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sign Mach-O files inside a PolyStrata macOS arm64 tar.gz archive using rcodesign.")
    ap.add_argument("archive", type=Path, help="Input .tar.gz archive")
    ap.add_argument("--output", type=Path, default=None, help="Output .tar.gz path (default: update archive in place)")
    ap.add_argument("--developer-id", type=Path, default=None, help="Developer ID Application certificate (.p12)")
    ap.add_argument("--password-file", type=Path, default=None, help="File containing the .p12 password")
    ap.add_argument("--rcodesign", default=shutil.which("rcodesign") or "rcodesign", help="Path to rcodesign executable")
    ap.add_argument("--skip-already-signed", action="store_true", help="Keep existing Developer ID signatures instead of uniformly re-signing all Mach-O files")
    ap.add_argument("--dry-run", action="store_true", help="Scan Mach-O members and emit JSON without signing")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    if not args.archive.is_file():
        print(f"sign_polystrata_macos: archive not found: {args.archive}", file=sys.stderr)
        return 2

    if args.dry_run:
        report = scan_archive(args.archive)
        report["dry_run"] = True
        report["force_resign"] = not args.skip_already_signed
        print(json.dumps(report, indent=2))
        return 0

    if args.developer_id is None or args.password_file is None:
        ap.error("--developer-id and --password-file are required unless --dry-run is set")
    if not args.developer_id.is_file():
        print(f"sign_polystrata_macos: certificate not found: {args.developer_id}", file=sys.stderr)
        return 2
    if not args.password_file.is_file():
        print(f"sign_polystrata_macos: password file not found: {args.password_file}", file=sys.stderr)
        return 2

    out_path = args.output if args.output is not None else args.archive
    with tempfile.TemporaryDirectory(prefix="polystrata-sign-") as work:
        signer = make_rcodesign_signer(args.rcodesign, args.developer_id, args.password_file, Path(work))
        result = sign_archive(args.archive, out_path, signer, force_resign=not args.skip_already_signed)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Signed {result['output']}: signed_now={result['signed_now_count']} "
            f"already_signed={result['already_signed_count']} sha256={result['sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

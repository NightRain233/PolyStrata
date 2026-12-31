"""Unit tests for tools/packaging/mac/verify_poly_archive.py."""
from __future__ import annotations

import io
import json
import struct
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "packaging" / "mac"))

import verify_poly_archive as vpa  # noqa: E402


def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int = 0o644) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mode = mode
    tf.addfile(ti, io.BytesIO(data))


def _make_arm64_macho() -> bytes:
    return b"\xcf\xfa\xed\xfe" + struct.pack("<IIIIIII", 0x0100000C, 0, 2, 0, 0, 0, 0)


def _make_fat_arm64_macho() -> bytes:
    arm64_slice = _make_arm64_macho()
    return b"\xca\xfe\xba\xbe" + struct.pack(">I", 1) + struct.pack(">IIIII", 0x0100000C, 0, 28, len(arm64_slice), 0) + arm64_slice


class VerifyPolyMacArchiveTests(unittest.TestCase):
    def _build_archive(
        self,
        out_path: Path,
        *,
        include_quant_header: bool = True,
        quant_header_override: bytes | None = None,
        add_appledouble: bool = False,
        add_symlink: bool = False,
        build_json: dict | None = None,
        omni_bytes: bytes | None = None,
        omni_mode: int = 0o755,
    ) -> None:
        quant_bytes = (REPO_ROOT / vpa.QUANT_HEADER_REL).read_bytes()
        metal_files = sorted((REPO_ROOT / vpa.METAL_SRC_REL).glob("*.metal"))
        bj = build_json or {"commit": "abc123", "src": "1111", "vision_src": "2222"}

        with tarfile.open(out_path, "w:gz") as tf:
            _add_bytes(tf, "./strata-poly", b"macho")
            _add_bytes(tf, "./strata-vision", b"macho")
            if omni_bytes is not None:
                _add_bytes(tf, "./strata-omni", omni_bytes, mode=omni_mode)
            _add_bytes(tf, "./LICENSE", b"MIT\n")
            _add_bytes(tf, "./BUILD.json", json.dumps(bj).encode("utf-8"))
            _add_bytes(tf, "./profiles/qwen4exp-40x256.prof", b"prof")
            for mf in metal_files:
                _add_bytes(tf, f"./metal/{mf.name}", b"// metal\n")
            if include_quant_header:
                _add_bytes(
                    tf,
                    "./metal/strata-quant-common.h",
                    quant_bytes if quant_header_override is None else quant_header_override,
                )
            if add_appledouble:
                _add_bytes(tf, "./metal/._qwen4.metal", b"junk")
            if add_symlink:
                ti = tarfile.TarInfo(name="./metal/link.metal")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "qwen4.metal"
                tf.addfile(ti)

    def test_valid_archive_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "ok.tar.gz"
            self._build_archive(arc)
            ok, errs, info = vpa.verify_poly_mac_archive(
                arc, REPO_ROOT, expected_commit="abc123", expected_src="1111", expected_vision_src="2222"
            )
            self.assertTrue(ok, errs)
            self.assertEqual(errs, [])
            self.assertTrue(info["strata_quant_common_h_bundled"])

    def test_missing_quant_header_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "missing_qh.tar.gz"
            self._build_archive(arc, include_quant_header=False)
            ok, errs, info = vpa.verify_poly_mac_archive(arc, REPO_ROOT)
            self.assertFalse(ok)
            self.assertFalse(info["strata_quant_common_h_bundled"])
            self.assertTrue(any("metal/strata-quant-common.h" in e for e in errs), errs)

    def test_forwarder_quant_header_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "fwd_qh.tar.gz"
            self._build_archive(arc, quant_header_override=b'#include "../../include/strata/quant/strata-quant-common.h"\n')
            ok, errs, _ = vpa.verify_poly_mac_archive(arc, REPO_ROOT)
            self.assertFalse(ok)
            self.assertTrue(any("not full quant header text" in e for e in errs), errs)

    def test_appledouble_and_symlink_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "bad_meta.tar.gz"
            self._build_archive(arc, add_appledouble=True, add_symlink=True)
            ok, errs, _ = vpa.verify_poly_mac_archive(arc, REPO_ROOT)
            self.assertFalse(ok)
            self.assertTrue(any("AppleDouble" in e for e in errs), errs)
            self.assertTrue(any("symlink" in e for e in errs), errs)

    def test_optional_strata_omni_accepted_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Without strata-omni -> passes with omni_bundled=False
            arc_no_omni = Path(td) / "no_omni.tar.gz"
            self._build_archive(arc_no_omni)
            ok0, errs0, info0 = vpa.verify_poly_mac_archive(arc_no_omni, REPO_ROOT)
            self.assertTrue(ok0, errs0)
            self.assertFalse(info0["omni_bundled"])

            # 2. With valid +x arm64 thin Mach-O strata-omni and omni_src in BUILD.json -> passes
            arc_thin = Path(td) / "with_omni_thin.tar.gz"
            bj = {
                "commit": "abc123",
                "src": "1111",
                "vision_src": "2222",
                "omni_src": "3333",
                "omni_source_hash": "3333",
            }
            self._build_archive(arc_thin, build_json=bj, omni_bytes=_make_arm64_macho(), omni_mode=0o755)
            ok1, errs1, info1 = vpa.verify_poly_mac_archive(
                arc_thin, REPO_ROOT, expected_commit="abc123", expected_src="1111",
                expected_vision_src="2222", expected_omni_src="3333",
            )
            self.assertTrue(ok1, errs1)
            self.assertTrue(info1["omni_bundled"])

            # 3. With valid +x universal fat Mach-O containing arm64 slice -> passes
            arc_fat = Path(td) / "with_omni_fat.tar.gz"
            self._build_archive(arc_fat, omni_bytes=_make_fat_arm64_macho(), omni_mode=0o755)
            ok_fat, errs_fat, info_fat = vpa.verify_poly_mac_archive(arc_fat, REPO_ROOT)
            self.assertTrue(ok_fat, errs_fat)
            self.assertTrue(info_fat["omni_bundled"])

            # 4. strata-omni missing +x permission fails
            arc_no_exec = Path(td) / "omni_no_exec.tar.gz"
            self._build_archive(arc_no_exec, omni_bytes=_make_arm64_macho(), omni_mode=0o644)
            ok_nx, errs_nx, _ = vpa.verify_poly_mac_archive(arc_no_exec, REPO_ROOT)
            self.assertFalse(ok_nx)
            self.assertTrue(any("strata-omni" in e and "+x" in e for e in errs_nx), errs_nx)

            # 5. strata-omni with ELF magic fails arm64 Mach-O validation
            arc_elf = Path(td) / "omni_elf.tar.gz"
            self._build_archive(arc_elf, omni_bytes=b"\x7fELF" + b"\x00" * 32, omni_mode=0o755)
            ok_elf, errs_elf, _ = vpa.verify_poly_mac_archive(arc_elf, REPO_ROOT)
            self.assertFalse(ok_elf)
            self.assertTrue(any("strata-omni" in e and "Linux ELF" in e for e in errs_elf), errs_elf)


if __name__ == "__main__":
    unittest.main()

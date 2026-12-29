#!/usr/bin/env python3
"""Offline unit tests for tools/check_metal_coherence.py (synthetic LLVM/AIR IR + MTLB)."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_metal_coherence as cmc  # noqa: E402


IR_CLEAN_TG_ONLY = """\
; Pure threadgroup barrier kernel (mem_flags=2 -> mem_threadgroup only)
define void @k_clean_tg(ptr addrspace(1) %buf, i32 %tid) {
entry:
  %p = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %tid
  %v = load float, ptr addrspace(1) %p, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  store float %v, ptr addrspace(1) %p, align 4
  ret void
}
declare void @air.wg.barrier(i32, i32)
!air.kernel = !{!0}
!0 = !{ptr @k_clean_tg}
"""

IR_CLEAN_COHERENT_INTERPROC = """\
%struct.Args = type { ptr addrspace(1), ptr addrspace(1), ptr addrspace(1) }

define weak_odr void @k_clean_coherent(ptr addrspace(2) %a, i32 %tid) {
entry:
  %f_out = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 0
  %out_p = load ptr addrspace(1), ptr addrspace(2) %f_out, align 8
  %f_coh = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 1
  %coh_p = load ptr addrspace(1), ptr addrspace(2) %f_coh, align 8
  %slot = getelementptr inbounds float, ptr addrspace(1) %coh_p, i32 %tid
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %slot)
  tail call fastcc void @_helper_epilogue(ptr addrspace(2) %a, i32 %tid)
  %o = getelementptr inbounds float, ptr addrspace(1) %out_p, i32 %tid
  store float 2.0, ptr addrspace(1) %o, align 4
  ret void
}

define internal fastcc void @_helper_epilogue(ptr addrspace(2) %a, i32 %tid) {
entry:
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  tail call void @air.wg.barrier(i32 1, i32 1)
  %f_flag = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 2
  %flag_p = load ptr addrspace(1), ptr addrspace(2) %f_flag, align 8
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag_p, i32 1, i32 0, i32 2, i1 true)
  tail call void @air.wg.barrier(i32 2, i32 1)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %f_coh = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 1
  %coh_p = load ptr addrspace(1), ptr addrspace(2) %f_coh, align 8
  %slot = getelementptr inbounds float, ptr addrspace(1) %coh_p, i32 %tid
  %val = tail call float @air.load.device_coherent.f32.p1f32(ptr addrspace(1) %slot)
  ret void
}

declare void @air.store.device_coherent.f32.p1f32(float, ptr addrspace(1))
declare float @air.load.device_coherent.f32.p1f32(ptr addrspace(1))
declare void @air.atomic.fence(i32, i32, i32)
declare void @air.wg.barrier(i32, i32)
declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)
!air.kernel = !{!0}
!0 = !{ptr @k_clean_coherent}
"""

IR_MISSING_COHERENT_AIR = """\
define void @k_missing_coherent(ptr addrspace(1) %buf, ptr addrspace(1) %flag, i32 %tid) {
entry:
  %p = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %tid
  store float 1.0, ptr addrspace(1) %p, align 4
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  %v = load float, ptr addrspace(1) %p, align 4
  ret void
}
"""

IR_MISSING_COHERENT_LLVM_ATOMIC = """\
define void @k_llvm_atomic_no_coh(ptr addrspace(1) %buf, ptr addrspace(1) %flag) {
entry:
  store float 1.0, ptr addrspace(1) %buf, align 4
  fence syncscope("device") seq_cst
  %prev = atomicrmw add ptr addrspace(1) %flag, i32 1 monotonic
  ret void
}
"""

IR_MISSING_COHERENT_DEV_BARRIER = """\
define void @k_dev_barrier_no_coh(ptr addrspace(1) %buf) {
entry:
  %v = load float, ptr addrspace(1) %buf, align 4
  tail call void @air.wg.barrier(i32 1, i32 1)
  store float %v, ptr addrspace(1) %buf, align 4
  ret void
}
"""

IR_MISSING_FENCE = """\
define void @k_missing_fence(ptr addrspace(1) %coh, ptr addrspace(1) %flag) {
entry:
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %coh)
  ; Threadgroup-only fence (scope=1) is NOT sufficient across threadgroups / dies!
  tail call void @air.atomic.fence(i32 1, i32 5, i32 1)
  tail call void @air.wg.barrier(i32 2, i32 1)
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  %v = tail call float @air.load.device_coherent.f32.p1f32(ptr addrspace(1) %coh)
  ret void
}
"""

IR_COHERENT_STRIP_BITCAST = """\
define void @k_strip_bitcast(ptr addrspace(1) %coh, ptr addrspace(1) %flag) {
entry:
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) noundef nonnull writeonly align 4 captures(none) dereferenceable(4) %coh)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  %stripped = bitcast ptr addrspace(1) %coh to ptr addrspace(1)
  %bad_v = load float, ptr addrspace(1) %stripped, align 4
  %ok_v = tail call float @air.load.device_coherent.f32.p1f32(ptr addrspace(1) noundef nonnull readonly align 4 captures(none) dereferenceable(4) %coh)
  ret void
}
"""

IR_COHERENT_STRIP_STRUCT_ALIAS = """\
%struct.Args = type { ptr addrspace(1), ptr addrspace(1) }

define void @k_strip_struct_alias(ptr addrspace(2) %a) {
entry:
  %f0 = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 0
  %p0 = load ptr addrspace(1), ptr addrspace(2) %f0, align 8
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %p0)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %f1 = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 1
  %p1 = load ptr addrspace(1), ptr addrspace(2) %f1, align 8
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %p1, i32 1, i32 0, i32 2, i1 true)
  %f0_again = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 0
  %p0_bad = load ptr addrspace(1), ptr addrspace(2) %f0_again, align 8
  %v_bad = load float, ptr addrspace(1) %p0_bad, align 4
  ret void
}
"""

IR_ASYMMETRIC_COHERENT = """\
define void @k_asym_coherent(ptr addrspace(1) %coh, ptr addrspace(1) %flag) {
entry:
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %coh)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  ret void
}
"""


def _build_synthetic_mtlb(entries: list[tuple[str, bytes]]) -> bytes:
    """Build a minimal valid MTLB container holding (kernel_name, bitcode_blob) pairs."""
    func_list = bytearray(struct.pack("<I", len(entries)))
    bc_stream = bytearray()
    for name, blob in entries:
        bc_rel = len(bc_stream)
        bc_stream.extend(blob)
        rec = bytearray()
        name_b = name.encode("utf-8") + b"\x00"
        rec += b"NAME" + struct.pack("<H", len(name_b)) + name_b
        rec += b"OFFT" + struct.pack("<H", 24) + struct.pack("<QQQ", 0, 0, bc_rel)
        rec += b"MDSZ" + struct.pack("<H", 8) + struct.pack("<Q", len(blob))
        rec += b"ENDT"
        func_list += struct.pack("<I", 4 + len(rec)) + rec

    func_off = 88
    # Match Apple MTLB layout: func_sz is the byte length of the function records after u32 n_funcs.
    func_sz = len(func_list) - 4
    bc_off = func_off + len(func_list)
    bc_sz = len(bc_stream)
    total_sz = bc_off + bc_sz

    hdr = bytearray(b"MTLB")
    hdr += struct.pack("<HHHHHH", 1, 2, 0, 0, 0, 0)  # bytes 4..16
    hdr += struct.pack("<Q", total_sz)               # 16: file_size
    hdr += struct.pack("<QQ", func_off, func_sz)     # 24..40: func_list
    hdr += struct.pack("<QQ", bc_off, 0)             # 40..56: pub_md
    hdr += struct.pack("<QQ", bc_off, 0)             # 56..72: priv_md
    hdr += struct.pack("<QQ", bc_off, bc_sz)         # 72..88: bitcode
    assert len(hdr) == 88
    return b"\xcb\xfe\xba\xbe" + b"\x00" * 44 + bytes(hdr) + bytes(func_list) + bytes(bc_stream)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cmc.main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestCheckMetalCoherence(unittest.TestCase):
    def test_clean_tg_and_interproc_coherent_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "tg_only.ll"
            p2 = Path(tmp) / "coherent.ll"
            p1.write_text(IR_CLEAN_TG_ONLY, encoding="utf-8")
            p2.write_text(IR_CLEAN_COHERENT_INTERPROC, encoding="utf-8")

            res = cmc.run_check([Path(tmp)], exemptions={}, strict=True)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["exit_code"], 0)
            self.assertEqual(res["kernels_checked"], 2)
            self.assertEqual(res["violations"], [])
            self.assertEqual(res["stale_exemptions"], [])

            coh_rep = next(r for r in res["reports"] if r["kernel"] == "k_clean_coherent")
            self.assertEqual(coh_rep["device_atomics"], ["@air.atomic.global.add.u.i32"])
            self.assertEqual(coh_rep["device_fences"], ["@air.atomic.fence(mem=1,order=5,scope=2)"])
            self.assertEqual(len(coh_rep["coherent_ops"]), 2)

    def test_missing_coherent_device_hazards_fail(self) -> None:
        for name, ir in (
            ("air_atomic", IR_MISSING_COHERENT_AIR),
            ("llvm_atomicrmw", IR_MISSING_COHERENT_LLVM_ATOMIC),
            ("dev_barrier", IR_MISSING_COHERENT_DEV_BARRIER),
        ):
            with self.subTest(case=name):
                reps = cmc.analyze_llvm_ir(ir, exemptions={})
                self.assertEqual(len(reps), 1)
                codes = {h["code"] for h in reps[0].hazards}
                self.assertIn("MISSING_COHERENT_DEVICE", codes, reps[0].hazards)

    def test_missing_device_fence_fails_even_with_tg_scope_fence(self) -> None:
        reps = cmc.analyze_llvm_ir(IR_MISSING_FENCE, exemptions={})
        self.assertEqual(len(reps), 1)
        codes = {h["code"] for h in reps[0].hazards}
        self.assertIn("MISSING_DEVICE_FENCE", codes, reps[0].hazards)
        self.assertNotIn("MISSING_COHERENT_DEVICE", codes)

    def test_coherent_strip_bitcast_and_struct_alias_fail(self) -> None:
        for name, ir in (
            ("bitcast", IR_COHERENT_STRIP_BITCAST),
            ("struct_alias", IR_COHERENT_STRIP_STRUCT_ALIAS),
        ):
            with self.subTest(case=name):
                reps = cmc.analyze_llvm_ir(ir, exemptions={})
                self.assertEqual(len(reps), 1)
                codes = {h["code"] for h in reps[0].hazards}
                self.assertIn("COHERENT_STRIP_CAST", codes, reps[0].hazards)

    def test_asymmetric_coherent_rw_warns_default_and_fails_strict(self) -> None:
        reps_default = cmc.analyze_llvm_ir(IR_ASYMMETRIC_COHERENT, exemptions={}, strict=False)
        self.assertEqual(reps_default[0].hazards, [])
        self.assertEqual([w["code"] for w in reps_default[0].warnings], ["ASYMMETRIC_COHERENT_RW"])

        reps_strict = cmc.analyze_llvm_ir(IR_ASYMMETRIC_COHERENT, exemptions={}, strict=True)
        self.assertEqual([h["code"] for h in reps_strict[0].hazards], ["ASYMMETRIC_COHERENT_RW"])

    def test_shrink_only_own_exemption_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_ll = Path(tmp) / "bad.ll"
            good_ll = Path(tmp) / "good.ll"
            bad_ll.write_text(IR_MISSING_COHERENT_AIR, encoding="utf-8")
            good_ll.write_text(IR_CLEAN_COHERENT_INTERPROC, encoding="utf-8")

            ex_path = Path(tmp) / "own.json"
            ex_path.write_text(
                json.dumps(
                    {
                        "k_missing_coherent": "audited single-dispatch exception",
                        "k_unseen_other": "lives in another shader library",
                    }
                ),
                encoding="utf-8",
            )

            # Active exemption passes; unseen exemption does not false-fail
            rc, out, _ = _run_cli(["--air", str(bad_ll), "--exemptions", str(ex_path), "-v"])
            self.assertEqual(rc, 0, out)
            self.assertIn("PASS", out)
            self.assertIn("[EXEMPT] k_missing_coherent", out)

            # Clean kernel still listed in OWN -> MUST FAIL (shrink-only!)
            stale_ex = Path(tmp) / "stale.json"
            stale_ex.write_text(
                json.dumps({"k_clean_coherent": "old exemption after fix"}),
                encoding="utf-8",
            )
            rc_stale, out_stale, _ = _run_cli(
                ["--air", str(good_ll), "--exemptions", str(stale_ex)]
            )
            self.assertEqual(rc_stale, 1, out_stale)
            self.assertIn("STALE_EXEMPTION", out_stale)
            self.assertIn("k_clean_coherent", out_stale)

    def test_mtlb_container_extraction_and_disassembly(self) -> None:
        blob_ok = b"BC\xc0\xdeFAKE_OK"
        blob_bad = b"BC\xc0\xdeFAKE_BAD"
        # Single-kernel MTLB must extract cleanly (func_sz == entry_size without 4-byte count)
        single = _build_synthetic_mtlb([("k_clean_tg", blob_ok)])
        self.assertEqual(cmc.extract_mtlb_bitcode_blobs(single), [("k_clean_tg", blob_ok)])

        archive = _build_synthetic_mtlb([("k_clean_tg", blob_ok), ("k_missing_coherent", blob_bad)])
        blobs = cmc.extract_mtlb_bitcode_blobs(archive)
        self.assertEqual(blobs, [("k_clean_tg", blob_ok), ("k_missing_coherent", blob_bad)])

        with tempfile.TemporaryDirectory() as tmp:
            arc_path = Path(tmp) / "test.mtlarc"
            arc_path.write_bytes(archive)

            def _fake_disasm(blob: bytes, _tool: object, **_kw: object) -> tuple[str | None, str | None]:
                if blob == blob_ok:
                    return IR_CLEAN_TG_ONLY, None
                if blob == blob_bad:
                    return IR_MISSING_COHERENT_AIR, None
                return None, "unexpected blob"

            with (
                mock.patch.object(cmc, "find_disassembler", return_value=("llvm-dis", ["llvm-dis"])),
                mock.patch.object(cmc, "disassemble_air_bytes", side_effect=_fake_disasm),
            ):
                res = cmc.run_check([arc_path], exemptions={})
                self.assertFalse(res["ok"])
                self.assertEqual(res["exit_code"], 1)
                self.assertEqual(res["kernels_checked"], 2)
                self.assertEqual([v["kernel"] for v in res["violations"]], ["k_missing_coherent"])

    def test_non_macos_graceful_handling_and_strict_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            air_bin = Path(tmp) / "sample.air"
            air_bin.write_bytes(b"BC\xc0\xde\x00\x01\x02\x03")
            ll_txt = Path(tmp) / "sample.ll"
            ll_txt.write_text(IR_CLEAN_TG_ONLY, encoding="utf-8")

            with (
                mock.patch.object(sys, "platform", "linux"),
                mock.patch.object(cmc, "find_disassembler", return_value=None),
            ):
                # Text .ll still runs natively on Linux without any disassembler
                rc_ll, out_ll, _ = _run_cli(["--air", str(ll_txt)])
                self.assertEqual(rc_ll, 0, out_ll)
                self.assertIn("kernels=1", out_ll)

                # Binary .air gracefully skips on non-macOS when no tool is installed
                rc_skip, out_skip, _ = _run_cli(["--air", str(air_bin)])
                self.assertEqual(rc_skip, 0, out_skip)
                self.assertIn("SKIP", out_skip)

                # --strict refuses to silently skip binary artifacts
                rc_strict, out_strict, _ = _run_cli(["--air", str(air_bin), "--strict"])
                self.assertEqual(rc_strict, 1, out_strict)
                self.assertIn("--strict: no Metal AIR disassembler", out_strict)

    def test_cli_list_exemptions_and_usage_errors(self) -> None:
        rc_ls, out_ls, _ = _run_cli(["--list-exemptions", "--json"])
        self.assertEqual(rc_ls, 0)
        parsed = json.loads(out_ls)
        self.assertEqual(parsed["count"], len(cmc.OWN))
        self.assertIn("poly_rope", parsed["exemptions"])

        # Missing --air -> exit 2
        rc_noarg, _, err_noarg = _run_cli([])
        self.assertEqual(rc_noarg, 2)
        self.assertIn("missing required --air", err_noarg)

        # Nonexistent path -> exit 2
        rc_miss, out_miss, _ = _run_cli(["--air", "/nonexistent/path/to/kernel.air"])
        self.assertEqual(rc_miss, 2)
        self.assertIn("does not exist", out_miss)

        # Invalid exemptions JSON -> exit 2
        with tempfile.TemporaryDirectory() as tmp:
            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            rc_badj, _, err_badj = _run_cli(["--exemptions", str(bad_json), "--list-exemptions"])
            self.assertEqual(rc_badj, 2)
            self.assertIn("cannot read exemptions file", err_badj)


if __name__ == "__main__":
    unittest.main()

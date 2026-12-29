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

    def test_p0_strict_fence_scope_and_order_and_mem_barrier(self) -> None:
        # scope=4 (simdgroup), order=0 (relaxed), order=1 (consume), and mem.barrier scope=1/4 MUST fail!
        weak_fences = [
            ("simdgroup_scope4", "tail call void @air.atomic.fence(i32 1, i32 5, i32 4)"),
            ("relaxed_order0", "tail call void @air.atomic.fence(i32 1, i32 0, i32 2)"),
            ("consume_order1", "tail call void @air.atomic.fence(i32 1, i32 1, i32 2)"),
            ("mem_barrier_tg_scope1", "tail call void @air.mem.barrier(i32 1, i32 1)"),
            ("mem_barrier_sg_scope4", "tail call void @air.mem.barrier(i32 1, i32 4)"),
        ]
        for label, fence_inst in weak_fences:
            with self.subTest(case=label):
                ir = f"""\
define void @k_{label}(ptr addrspace(1) %coh, ptr addrspace(1) %flag) {{
entry:
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %coh)
  {fence_inst}
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  %v = tail call float @air.load.device_coherent.f32.p1f32(ptr addrspace(1) %coh)
  ret void
}}
"""
                reps = cmc.analyze_llvm_ir(ir, exemptions={})
                codes = {h["code"] for h in reps[0].hazards}
                self.assertIn("MISSING_DEVICE_FENCE", codes, f"{label}: {reps[0].hazards}")

        # Valid device-scope fences: order=2 (acquire), scope=2 (device) and mem.barrier(1, 2) MUST pass!
        for label, fence_inst in (
            ("acquire_dev_scope2", "tail call void @air.atomic.fence(i32 1, i32 2, i32 2)"),
            ("mem_barrier_dev_scope2", "tail call void @air.mem.barrier(i32 1, i32 2)"),
        ):
            with self.subTest(valid=label):
                ir = f"""\
define void @k_{label}(ptr addrspace(1) %coh, ptr addrspace(1) %flag) {{
entry:
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %coh)
  {fence_inst}
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  %v = tail call float @air.load.device_coherent.f32.p1f32(ptr addrspace(1) %coh)
  ret void
}}
"""
                reps = cmc.analyze_llvm_ir(ir, exemptions={})
                self.assertEqual(reps[0].hazards, [], f"{label}: {reps[0].hazards}")

    def test_p0_const_struct_gep_metadata_bitcast_and_field0_aliasing(self) -> None:
        # 1. Trailing !tbaa metadata + multi-index GEP + addrspace(2) bitcast propagation
        ir_gep_bitcast = """\
%struct.Inner = type { ptr addrspace(1), ptr addrspace(1) }
%struct.Args = type { ptr addrspace(1), %struct.Inner, ptr addrspace(1) }

define void @k_gep_meta_bitcast(ptr addrspace(2) %a) {
entry:
  %f1 = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 1, i32 1, !tbaa !78
  %p_coh = load ptr addrspace(1), ptr addrspace(2) %f1, align 8, !tbaa !79
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %p_coh)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %f_flag = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 2, !tbaa !80
  %flag = load ptr addrspace(1), ptr addrspace(2) %f_flag, align 8
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  %f1_dup = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 1, i32 1, !dbg !12
  %f1_bc = bitcast ptr addrspace(2) %f1_dup to ptr addrspace(2)
  %p_bad = load ptr addrspace(1), ptr addrspace(2) %f1_bc, align 8
  %v_bad = load float, ptr addrspace(1) %p_bad, align 4
  ret void
}
"""
        reps1 = cmc.analyze_llvm_ir(ir_gep_bitcast, exemptions={})
        self.assertIn("COHERENT_STRIP_CAST", {h["code"] for h in reps1[0].hazards}, reps1[0].hazards)

        # 2. Direct field-0 load from %a (or bitcast %a) aliases explicit GEP (0, 0)
        ir_field0 = """\
%struct.Args = type { ptr addrspace(1), ptr addrspace(1) }

define void @k_field0_alias(ptr addrspace(2) %a) {
entry:
  %a_bc = bitcast ptr addrspace(2) %a to ptr addrspace(2)
  %p0_coh = load ptr addrspace(1), ptr addrspace(2) %a_bc, align 8
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %p0_coh)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %f_flag = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 1
  %flag = load ptr addrspace(1), ptr addrspace(2) %f_flag, align 8
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  %f0 = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 0
  %p0_bad = load ptr addrspace(1), ptr addrspace(2) %f0, align 8
  %v = load float, ptr addrspace(1) %p0_bad, align 4
  ret void
}
"""
        reps2 = cmc.analyze_llvm_ir(ir_field0, exemptions={})
        self.assertIn("COHERENT_STRIP_CAST", {h["code"] for h in reps2[0].hazards}, reps2[0].hazards)

        # 3. Distinct fields (field 0 direct vs field 1 GEP) MUST NOT false-positive
        ir_distinct = """\
%struct.Args = type { ptr addrspace(1), ptr addrspace(1), ptr addrspace(1) }

define void @k_distinct_fields(ptr addrspace(2) %a) {
entry:
  %p0_coh = load ptr addrspace(1), ptr addrspace(2) %a, align 8
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %p0_coh)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %f2 = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 2
  %flag = load ptr addrspace(1), ptr addrspace(2) %f2, align 8
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  %v_ok = tail call float @air.load.device_coherent.f32.p1f32(ptr addrspace(1) %p0_coh)
  %f1 = getelementptr inbounds %struct.Args, ptr addrspace(2) %a, i64 0, i32 1
  %p1_out = load ptr addrspace(1), ptr addrspace(2) %f1, align 8
  store float %v_ok, ptr addrspace(1) %p1_out, align 4
  ret void
}
"""
        reps3 = cmc.analyze_llvm_ir(ir_distinct, exemptions={})
        self.assertEqual(reps3[0].hazards, [], reps3[0].hazards)

    def test_p1_multiline_define_scoped_ssa_isolation_phi_select_and_interproc_taint(self) -> None:
        # 1. Multi-line define + function-scoped %0 isolation (no cross-function %0 collision)
        ir_iso = """\
define void @k_scoped_iso(
    ptr addrspace(1) align 4 %coh,
    ptr addrspace(1) align 4 %out,
    ptr addrspace(1) align 4 %flag) {
entry:
  %0 = getelementptr inbounds float, ptr addrspace(1) %coh, i64 0
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %0)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  %v = tail call float @air.load.device_coherent.f32.p1f32(ptr addrspace(1) %0)
  tail call fastcc void @_helper_out(ptr addrspace(1) %out, float %v)
  ret void
}

define internal fastcc void @_helper_out(ptr addrspace(1) %dst, float %val) {
entry:
  %0 = getelementptr inbounds float, ptr addrspace(1) %dst, i64 0
  store float %val, ptr addrspace(1) %0, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @k_scoped_iso}
"""
        reps_iso = cmc.analyze_llvm_ir(ir_iso, exemptions={})
        self.assertEqual(len(reps_iso), 1)
        self.assertEqual(reps_iso[0].hazards, [], reps_iso[0].hazards)

        # 2. Inter-procedural arg->param propagation catches helper stripping coherent pointer
        ir_interproc_bad = """\
define void @k_interproc_strip(ptr addrspace(1) %coh, ptr addrspace(1) %flag) {
entry:
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %coh)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  tail call fastcc void @_bad_reader(ptr addrspace(1) %coh)
  ret void
}

define internal fastcc void @_bad_reader(ptr addrspace(1) %renamed_ptr) {
entry:
  %bad = load float, ptr addrspace(1) %renamed_ptr, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @k_interproc_strip}
"""
        reps_bad = cmc.analyze_llvm_ir(ir_interproc_bad, exemptions={})
        self.assertIn("COHERENT_STRIP_CAST", {h["code"] for h in reps_bad[0].hazards}, reps_bad[0].hazards)

        # 3. phi and select pointer propagation catches non-coherent alias through CFG merge
        ir_phi_sel = """\
define void @k_phi_select(ptr addrspace(1) %coh, ptr addrspace(1) %other, ptr addrspace(1) %flag, i1 %c) {
entry:
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %coh)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  %sel = select i1 %c, ptr addrspace(1) %coh, ptr addrspace(1) %other
  br label %merge
merge:
  %merged = phi ptr addrspace(1) [ %sel, %entry ]
  %bad = load float, ptr addrspace(1) %merged, align 4
  ret void
}
"""
        reps_phi = cmc.analyze_llvm_ir(ir_phi_sel, exemptions={})
        self.assertIn("COHERENT_STRIP_CAST", {h["code"] for h in reps_phi[0].hazards}, reps_phi[0].hazards)

    def test_p1_vector_literal_store_and_struct_load_with_commas(self) -> None:
        ir_vec_store = """\
define void @k_vec_store(ptr addrspace(1) %buf, ptr addrspace(1) %flag) {
entry:
  store <4 x float> <float 1.0, float 2.0, float 3.0, float 4.0>, ptr addrspace(1) %buf, align 16
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  ret void
}
"""
        reps_vs = cmc.analyze_llvm_ir(ir_vec_store, exemptions={})
        self.assertEqual(reps_vs[0].non_coherent_device_stores, 1)
        self.assertIn("MISSING_COHERENT_DEVICE", {h["code"] for h in reps_vs[0].hazards})

        ir_struct_load = """\
define void @k_struct_load(ptr addrspace(1) %buf, ptr addrspace(1) %flag) {
entry:
  %v = load { float, float }, ptr addrspace(1) %buf, align 4
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag, i32 1, i32 0, i32 2, i1 true)
  ret void
}
"""
        reps_sl = cmc.analyze_llvm_ir(ir_struct_load, exemptions={})
        self.assertEqual(reps_sl[0].non_coherent_device_loads, 1)
        self.assertIn("MISSING_COHERENT_DEVICE", {h["code"] for h in reps_sl[0].hazards})

    def test_p2_invalid_or_directory_disassembler_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            air_bin = Path(tmp) / "sample.air"
            air_bin.write_bytes(b"BC\xc0\xde\x00\x01\x02\x03")

            # Missing path -> exit 2 (never silent SKIP exit 0)
            rc_missing, out_missing, _ = _run_cli(
                ["--air", str(air_bin), "--disassembler", str(Path(tmp) / "nope_dis")]
            )
            self.assertEqual(rc_missing, 2, out_missing)
            self.assertIn("invalid --disassembler", out_missing)

            # Directory path (has execute bit on POSIX!) -> MUST exit 2
            rc_dir, out_dir, _ = _run_cli(["--air", str(air_bin), "--disassembler", tmp])
            self.assertEqual(rc_dir, 2, out_dir)
            self.assertIn("invalid --disassembler", out_dir)

    def test_p1_const_struct_dynamic_gep_no_field0_collision_and_same_slot_strip(self) -> None:
        # (a) Field-0 coherent + Field-1 dynamic-index GEP non-coherent -> MUST PASS (0 false positives).
        ir_no_collision = """\
%struct.DynArgs = type { ptr addrspace(1), [8 x ptr addrspace(1)], ptr addrspace(1) }
define void @k_dyn_no_collision(ptr addrspace(2) %a, i64 %slot) {
entry:
  %f0_p = load ptr addrspace(1), ptr addrspace(2) %a, align 8
  tail call void @air.store.device_coherent.f32.p1f32(float 1.0, ptr addrspace(1) %f0_p)
  %f0_v = tail call float @air.load.device_coherent.f32.p1f32(ptr addrspace(1) %f0_p)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %flag_gep = getelementptr inbounds %struct.DynArgs, ptr addrspace(2) %a, i64 0, i32 2
  %flag_p = load ptr addrspace(1), ptr addrspace(2) %flag_gep, align 8
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag_p, i32 1, i32 0, i32 2, i1 true)
  %f1_dyn = getelementptr inbounds %struct.DynArgs, ptr addrspace(2) %a, i64 0, i32 1, i64 %slot
  %f1_bc = bitcast ptr addrspace(2) %f1_dyn to ptr addrspace(2)
  %f1_p = load ptr addrspace(1), ptr addrspace(2) %f1_bc, align 8, !tbaa !4
  %plain1 = load float, ptr addrspace(1) %f1_p, align 4
  %f1_base = getelementptr inbounds %struct.DynArgs, ptr addrspace(2) %a, i64 0, i32 1
  %f1_chained = getelementptr inbounds [8 x ptr addrspace(1)], ptr addrspace(2) %f1_base, i64 0, i64 %slot
  %f1_cp = load ptr addrspace(1), ptr addrspace(2) %f1_chained, align 8
  store float %plain1, ptr addrspace(1) %f1_cp, align 4
  ret void
}
"""
        reps_ok = cmc.analyze_llvm_ir(ir_no_collision, exemptions={}, strict=True)
        self.assertEqual(len(reps_ok), 1)
        self.assertEqual(reps_ok[0].hazards, [], reps_ok[0].hazards)

        # (b) Same field-1 same dynamic slot %slot: coherent store via direct GEP + non-coherent load
        #     via chained GEP MUST still trigger COHERENT_STRIP_CAST with preserved 1.dyn:...:%slot key.
        ir_same_slot_strip = """\
%struct.DynArgs = type { ptr addrspace(1), [8 x ptr addrspace(1)], ptr addrspace(1) }
define void @k_dyn_same_slot_strip(ptr addrspace(2) %a, i64 %slot) {
entry:
  %f1_dyn = getelementptr inbounds %struct.DynArgs, ptr addrspace(2) %a, i64 0, i32 1, i64 %slot
  %f1_p_coh = load ptr addrspace(1), ptr addrspace(2) %f1_dyn, align 8
  tail call void @air.store.device_coherent.f32.p1f32(float 2.0, ptr addrspace(1) %f1_p_coh)
  tail call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %flag_gep = getelementptr inbounds %struct.DynArgs, ptr addrspace(2) %a, i64 0, i32 2
  %flag_p = load ptr addrspace(1), ptr addrspace(2) %flag_gep, align 8
  %old = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %flag_p, i32 1, i32 0, i32 2, i1 true)
  %f1_base = getelementptr inbounds %struct.DynArgs, ptr addrspace(2) %a, i64 0, i32 1
  %f1_chained = getelementptr inbounds [8 x ptr addrspace(1)], ptr addrspace(2) %f1_base, i64 0, i64 %slot
  %f1_p_plain = load ptr addrspace(1), ptr addrspace(2) %f1_chained, align 8
  %bad = load float, ptr addrspace(1) %f1_p_plain, align 4
  ret void
}
"""
        reps_bad = cmc.analyze_llvm_ir(ir_same_slot_strip, exemptions={})
        self.assertEqual(len(reps_bad), 1)
        codes = {h["code"] for h in reps_bad[0].hazards}
        self.assertIn("COHERENT_STRIP_CAST", codes, reps_bad[0].hazards)
        strip_msgs = " ".join(reps_bad[0].coherent_strip_hazards)
        self.assertIn("1.dyn:k_dyn_same_slot_strip:%slot", strip_msgs)


if __name__ == "__main__":
    unittest.main()

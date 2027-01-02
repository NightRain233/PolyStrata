#!/usr/bin/env python3
"""Offline unit tests for tools/check_poly_arch.py (balanced architecture redline gate)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_poly_arch as cpa  # noqa: E402


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
    )
    return env


def _write(root: Path, rel: str, text: str) -> Path:
    fp = root / rel
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(text, encoding="utf-8")
    return fp


def _init_synth_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=_git_env())
    _write(root, "engine/src/core.cpp", "// upstream core\n")
    _write(root, "engine/include/strata/core.hpp", "#pragma once\n")
    _write(root, "engine/cmake/strata_gpu_engine.cmake", "# upstream cmake\n")
    _write(root, "engine/cmake/strata_poly.cmake", "# poly cmake\n")
    _write(root, "engine/src/poly/engine.cpp", "// engine\n" * 10)
    _write(root, "engine/src/poly/qwen4.cpp", "// qwen4\n" * 10)
    _write(root, "engine/src/poly/qwen4.cu", "// qwen4 cu\n" * 10)
    _write(root, "engine/src/poly/main.cpp", "// main\n" * 10)
    _write(root, "engine/metal/src/poly/qwen4.metal", "// qwen4 metal\n" * 10)
    _write(root, "engine/metal/src/poly/hw_topo.cpp", 'const char* x = std::getenv("STRATA_A");\n')
    _write(root, "engine/src/poly/cuda_hw_topo.hpp", '#pragma once\n// central topo\n')
    _write(root, "engine/metal/src/gpu/runtime.cpp", "void f() { cb->useResidencySet(rs); }\n")
    _write(root, "terminal/serve/server.py", "# server\n" * 10)
    _write(
        root,
        "terminal/setup.py",
        'from pathlib import Path\nP = Path("tools") / "ok_script.py"\n',
    )
    _write(root, "terminal/tools/ok_script.py", "# bundled tool\n")
    _write(
        root,
        "tools/packaging/package_terminal.py",
        (
            'TOOLS_SUBSET = ()\n'
            'INSTALLER_FILES = ("setup.py",)\n'
            'INSTALLER_TOOLS = ()\n'
            'INSTALLER_SCRIPTS = ("ok_script",)\n'
        ),
    )
    _write(
        root,
        "terminal/data/settings-register.json",
        json.dumps(
            {
                "version": 1,
                "settings": [
                    {
                        "name": "STRATA_POLY_A",
                        "reads": [{"file": "engine/src/poly/engine.cpp"}],
                    }
                ],
            }
        ),
    )
    subprocess.run(["git", "add", "."], cwd=root, check=True, env=_git_env())
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=root, check=True, env=_git_env())
    subprocess.run(["git", "branch", "-M", "main"], cwd=root, check=True, env=_git_env())


def _build_synthetic_elf64(sections: list[tuple[str, int, int, int]]) -> bytes:
    """Build a minimal valid little-endian ELF64 relocatable object with given sections.

    Each section tuple is (name, sh_type, sh_flags, declared_sh_size).
    """
    shstrtab = bytearray(b"\x00")
    sec_entries: list[tuple[int, int, int, int, int]] = [(0, 0, 0, 0, 0)]
    for name, sh_type, sh_flags, sh_size in sections:
        off = len(shstrtab)
        shstrtab += name.encode("ascii") + b"\x00"
        sec_entries.append((off, sh_type, sh_flags, 0, sh_size))
    shstr_name_off = len(shstrtab)
    shstrtab += b".shstrtab\x00"

    shstr_file_off = 64
    shstr_sz = len(shstrtab)
    sec_entries.append((shstr_name_off, 3, 0, shstr_file_off, shstr_sz))  # SHT_STRTAB = 3

    shoff = (shstr_file_off + shstr_sz + 7) & ~7
    pad = b"\x00" * (shoff - (shstr_file_off + shstr_sz))
    shnum = len(sec_entries)
    shstrndx = shnum - 1

    # ELF64 header (64 bytes)
    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\x00" * 8
    ehdr = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        1,          # ET_REL
        62,         # EM_X86_64
        1,          # EV_CURRENT
        0,          # e_entry
        0,          # e_phoff
        shoff,      # e_shoff
        0,          # e_flags
        64,         # e_ehsize
        0,          # e_phentsize
        0,          # e_phnum
        64,         # e_shentsize
        shnum,      # e_shnum
        shstrndx,   # e_shstrndx
    )
    assert len(ehdr) == 64

    shdrs = bytearray()
    for name_off, sh_type, sh_flags, file_off, sh_size in sec_entries:
        shdrs += struct.pack(
            "<IIQQQQIIQQ",
            name_off, sh_type, sh_flags, 0, file_off, sh_size, 0, 0, 1, 0
        )
    return ehdr + bytes(shstrtab) + pad + bytes(shdrs)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cpa.main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestCheckPolyArch(unittest.TestCase):
    def test_clean_synthetic_repo_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)

            res = cpa.run_all_checks(root, base_ref="main")
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["exit_code"], 0)
            self.assertEqual(res["failures"], [])

    def test_check1_upstream_strata_core_diff_blocks_core_and_allows_poly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)

            # Allowed poly cmake & poly src edits pass Check 1
            _write(root, "engine/cmake/strata_poly.cmake", "# poly cmake updated\n")
            _write(root, "engine/src/poly/new_helper.cpp", "// helper\n")
            res_ok = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(res_ok["checks"]["upstream_strata_core_diff"]["status"], "PASS")

            # Editing upstream engine/src/, engine/include/, or upstream engine/cmake/ FAILS Check 1
            _write(root, "engine/src/core.cpp", "// modified upstream\n")
            _write(root, "engine/include/strata/core.hpp", "#pragma once\n// bad\n")
            _write(root, "engine/cmake/strata_gpu_engine.cmake", "# modified\n")
            res_bad = cpa.run_all_checks(root, base_ref="main")
            self.assertFalse(res_bad["ok"])
            c1 = res_bad["checks"]["upstream_strata_core_diff"]
            self.assertEqual(c1["status"], "FAIL")
            self.assertEqual(
                c1["violations"],
                [
                    "engine/cmake/strata_gpu_engine.cmake",
                    "engine/include/strata/core.hpp",
                    "engine/src/core.cpp",
                ],
            )

    def test_check2_dual_track_top6_caps_and_new_file_2500_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)

            # New source file at 2,500 LOC passes; at 2,501 LOC FAILS
            _write(root, "engine/src/poly/big_new.cpp", "// x\n" * 2500)
            self.assertEqual(
                cpa.run_all_checks(root, base_ref="main")["checks"]["dual_track_file_size_ratchet"]["status"],
                "PASS",
            )
            _write(root, "engine/src/poly/big_new.cpp", "// x\n" * 2501)
            res_new = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(res_new["checks"]["dual_track_file_size_ratchet"]["status"], "FAIL")
            self.assertIn("exceeds 2500 LOC cap", " ".join(res_new["checks"]["dual_track_file_size_ratchet"]["errors"]))

            # Remove big_new.cpp; test over-cap baseline allowlist growth rejection on qwen4.metal
            (root / "engine/src/poly/big_new.cpp").unlink()
            _write(root, "engine/metal/src/poly/qwen4.metal", "// m\n" * 13300)
            subprocess.run(["git", "add", "engine/metal/src/poly/qwen4.metal"], cwd=root, check=True, env=_git_env())
            subprocess.run(["git", "commit", "-q", "-m", "base qwen4.metal"], cwd=root, check=True, env=_git_env())
            with mock.patch.dict(cpa.TOP6_BASELINE_ALLOWLIST, {"engine/metal/src/poly/qwen4.metal": 13356}, clear=False):
                # Same size as base (13300 <= 13356 allowlist) passes default, fails --strict-caps
                self.assertEqual(
                    cpa.run_all_checks(root, base_ref="HEAD")["checks"]["dual_track_file_size_ratchet"]["status"],
                    "PASS",
                )
                self.assertEqual(
                    cpa.run_all_checks(root, base_ref="HEAD", strict_caps=True)["checks"]["dual_track_file_size_ratchet"]["status"],
                    "FAIL",
                )
                # Growing over-cap file even by +1 line (13300 -> 13301) FAILS under --base!
                _write(root, "engine/metal/src/poly/qwen4.metal", "// m\n" * 13301)
                res_grow = cpa.run_all_checks(root, base_ref="HEAD")
                self.assertEqual(res_grow["checks"]["dual_track_file_size_ratchet"]["status"], "FAIL")
                self.assertIn("over-cap Top-6 file grew", " ".join(res_grow["checks"]["dual_track_file_size_ratchet"]["errors"]))

    def test_check3_raw_getenv_diff_and_total_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)

            # Adding getenv() in central topo hw_topo.cpp is allowed (while total <= 210)
            _write(
                root,
                "engine/metal/src/poly/hw_topo.cpp",
                'const char* a = std::getenv("STRATA_A");\nconst char* b = getenv("STRATA_B");\n',
            )
            self.assertEqual(
                cpa.run_all_checks(root, base_ref="main")["checks"]["raw_getenv_ratchet"]["status"],
                "PASS",
            )

            # Adding raw getenv() in non-central engine.cpp FAILS
            _write(root, "engine/src/poly/engine.cpp", 'const char* bad = std::getenv("STRATA_NEW");\n')
            res_bad = cpa.run_all_checks(root, base_ref="main")
            c3 = res_bad["checks"]["raw_getenv_ratchet"]
            self.assertEqual(c3["status"], "FAIL")
            self.assertIn("outside central topo", " ".join(c3["errors"]))

            # Commented-out getenv() does NOT false-trigger
            _write(root, "engine/src/poly/engine.cpp", '// std::getenv("IGNORED")\n/* getenv("ALSO_IGNORED") */\n')
            self.assertEqual(
                cpa.run_all_checks(root, base_ref="main")["checks"]["raw_getenv_ratchet"]["status"],
                "PASS",
            )

            # Exceeding global cap (211) FAILS even inside central topo
            _write(
                root,
                "engine/metal/src/poly/hw_topo.cpp",
                'const char* x = getenv("STRATA_X");\n' * (cpa.RAW_GETENV_CAP + 1),
            )
            res_cap = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(res_cap["checks"]["raw_getenv_ratchet"]["status"], "FAIL")
            self.assertIn("exceeds monotonic cap", " ".join(res_cap["checks"]["raw_getenv_ratchet"]["errors"]))

    def test_check4_heavy_headers_in_shared_hpp_cuh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)

            # Commented heavy include is ignored
            _write(root, "engine/src/poly/new_hdr.hpp", "#pragma once\n// #include <chrono>\n")
            self.assertEqual(cpa.check_heavy_headers(root)["status"], "PASS")

            # New heavy includes in .hpp and .cuh FAIL
            _write(root, "engine/src/poly/new_hdr.hpp", "#pragma once\n#include <chrono>\n#include <regex>\n")
            _write(root, "engine/src/poly/new_kern.cuh", '#pragma once\n#include "nvtx3/nvToolsExt.h"\n')
            res = cpa.check_heavy_headers(root)
            self.assertEqual(res["status"], "FAIL")
            joined = " | ".join(res["errors"])
            self.assertIn("<chrono>", joined)
            self.assertIn("<regex>", joined)
            self.assertIn("nvtx3/nvToolsExt.h", joined)

            # Allowlisted pre-existing header/include pair passes
            (root / "engine/src/poly/new_hdr.hpp").unlink()
            (root / "engine/src/poly/new_kern.cuh").unlink()
            _write(root, "engine/src/poly/runtime.hpp", "#pragma once\n#include <chrono>\n")
            self.assertEqual(cpa.check_heavy_headers(root)["status"], "PASS")

    def test_check5_chip_magic_residency_installer_scripts_and_switch_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)

            # 5a: scattered chip magic in engine.cpp FAILS (while central hw_topo.cpp is allowed)
            _write(
                root,
                "engine/src/poly/engine.cpp",
                'bool is_u = (device_name.find("Apple M5 Ultra") != std::string::npos);\n'
                'if (total_vram_bytes <= 8589934592ULL) {}\n',
            )
            res_chip = cpa.run_all_checks(root, base_ref="main")
            c5 = res_chip["checks"]["hygiene_and_regressions"]
            self.assertEqual(c5["status"], "FAIL")
            self.assertGreaterEqual(len(c5["chip_magic_violations"]), 2)
            _write(root, "engine/src/poly/engine.cpp", "// clean\n")

            # 5b: global queue addResidencySet regression in gpu/runtime.cpp AND poly residency set FAIL
            _write(
                root,
                "engine/metal/src/gpu/runtime.cpp",
                "void f() { s->q->addResidencySet(r.rs); }\n",
            )
            _write(
                root,
                "engine/metal/src/poly/bad_res.cpp",
                "void g() { auto* rs = dev->newResidencySet(d, &e); }\n",
            )
            res_res = cpa.run_all_checks(root, base_ref="main")
            c5_res = res_res["checks"]["hygiene_and_regressions"]
            self.assertEqual(c5_res["status"], "FAIL")
            self.assertEqual(len(c5_res["residency_violations"]), 2)
            _write(root, "engine/metal/src/gpu/runtime.cpp", "void f() { cb->useResidencySet(rs); }\n")
            (root / "engine/metal/src/poly/bad_res.cpp").unlink()

            # 5b allowlist: mtl4_backend.mm permits per-CB residency, blocks queue addResidencySet:,
            # and runtime_poly.cpp remains blocked for newResidencySet.
            _write(
                root,
                "engine/metal/src/poly/mtl4_backend.mm",
                "void g() { auto* rs = [dev newResidencySetWithDescriptor:d error:&e]; [cb useResidencySet:rs]; }\n",
            )
            res_m4_ok = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(res_m4_ok["checks"]["hygiene_and_regressions"]["residency_violations"], [])
            _write(
                root,
                "engine/metal/src/poly/mtl4_backend.mm",
                "void g() { [q4 addResidencySet:rs]; }\n",
            )
            res_m4_bad = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(len(res_m4_bad["checks"]["hygiene_and_regressions"]["residency_violations"]), 1)
            _write(
                root,
                "engine/metal/src/poly/mtl4_backend.mm",
                "void g() { [q4 addResidencySets:sets count:1]; }\n",
            )
            res_m4_bad_plural = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(len(res_m4_bad_plural["checks"]["hygiene_and_regressions"]["residency_violations"]), 1)
            (root / "engine/metal/src/poly/mtl4_backend.mm").unlink()
            _write(
                root,
                "engine/metal/src/poly/runtime_poly.cpp",
                "void g() { auto* rs = dev->newResidencySet(d, &e); }\n",
            )
            res_rp_bad = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(len(res_rp_bad["checks"]["hygiene_and_regressions"]["residency_violations"]), 1)
            (root / "engine/metal/src/poly/runtime_poly.cpp").unlink()

            # 5c: unbundled by-path script in setup.py FAILS (both ROOT / "tools" / ... and Path("tools") / ...)
            _write(
                root,
                "terminal/setup.py",
                (
                    'from pathlib import Path\n'
                    'ROOT = Path(".")\n'
                    'A = ROOT / "tools" / "ok_script.py"\n'
                    'B = ROOT / "tools" / "missing_tool.py"\n'
                    'C = Path("tools") / "missing_tool2.py"\n'
                ),
            )
            res_inst = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(res_inst["checks"]["hygiene_and_regressions"]["status"], "FAIL")
            inst_errs = " ".join(res_inst["checks"]["hygiene_and_regressions"]["errors"])
            self.assertIn("tools/missing_tool.py", inst_errs)
            self.assertIn("tools/missing_tool2.py", inst_errs)
            _write(root, "terminal/setup.py", 'from pathlib import Path\nP = Path("tools") / "ok_script.py"\n')

            # 5d: poly_only switch count > 765 FAILS
            too_many = [
                {"name": f"STRATA_P_{i}", "reads": [{"file": "engine/src/poly/engine.cpp"}]}
                for i in range(cpa.POLY_ONLY_SWITCHES_CAP + 1)
            ]
            _write(
                root,
                "terminal/data/settings-register.json",
                json.dumps({"version": 1, "settings": too_many}),
            )
            res_sw = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(res_sw["checks"]["hygiene_and_regressions"]["status"], "FAIL")
            self.assertIn("exceeds monotonic cap", " ".join(res_sw["checks"]["hygiene_and_regressions"]["errors"]))

    def test_check6_cu_obj_elf_text_size_pass_warn_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            obj_dir = Path(tmp) / "objs"
            obj_dir.mkdir()
            mib = 1024 * 1024

            # Small object: 2 MiB .text -> PASS
            (obj_dir / "small.cu.o").write_bytes(
                _build_synthetic_elf64([(".text", 1, 0x6, 2 * mib)])
            )
            c6_ok = cpa.check_cu_obj_text_sizes([obj_dir])
            self.assertEqual(c6_ok["status"], "PASS")
            self.assertEqual(c6_ok["objects_checked"], 1)
            self.assertEqual(c6_ok["warnings"], [])

            # Medium object: 6 MiB .text + 4 MiB .text.startup = 10 MiB -> WARN (PASS default, FAIL --fail-on-warn)
            (obj_dir / "med.cu.o").write_bytes(
                _build_synthetic_elf64(
                    [(".text", 1, 0x6, 6 * mib), (".text.startup", 1, 0x6, 4 * mib)]
                )
            )
            c6_warn = cpa.check_cu_obj_text_sizes([obj_dir])
            self.assertEqual(c6_warn["status"], "PASS")
            self.assertEqual(len(c6_warn["warnings"]), 1)
            self.assertIn("med.cu.o", c6_warn["warnings"][0])

            c6_warn_strict = cpa.check_cu_obj_text_sizes([obj_dir], fail_on_warn=True)
            self.assertEqual(c6_warn_strict["status"], "FAIL")

            # Huge object: 18 MiB .text -> FAIL
            (obj_dir / "huge.cu.o").write_bytes(
                _build_synthetic_elf64([(".text", 1, 0x6, 18 * mib)])
            )
            c6_fail = cpa.check_cu_obj_text_sizes([obj_dir])
            self.assertEqual(c6_fail["status"], "FAIL")
            self.assertIn("huge.cu.o", " ".join(c6_fail["errors"]))

    def test_live_repo_passes_cleanly_via_cli(self) -> None:
        rc, out, err = _run_cli(["--repo-root", str(REPO_ROOT), "--json"])
        self.assertEqual(rc, 0, f"stderr={err}\nstdout={out}")
        parsed = json.loads(out)
        self.assertTrue(parsed["ok"], parsed)
        self.assertEqual(parsed["checks"]["raw_getenv_ratchet"]["status"], "PASS")
        self.assertEqual(parsed["checks"]["heavy_header_guard"]["status"], "PASS")
        self.assertEqual(parsed["checks"]["hygiene_and_regressions"]["status"], "PASS")

    def test_p0_elf64_and_elf32_shn_xindex_reads_sh_link_and_validates_strtab(self) -> None:
        mib = 1024 * 1024

        # Build ELF64 with SHN_XINDEX (e_shnum=0, e_shstrndx=0xFFFF):
        # shdr[0].sh_size = 3 (total sections), shdr[0].sh_link (+40) = 2 (.shstrtab),
        # shdr[0].sh_info (+44) = 1 (POISONED non-strtab .text index!).
        shstrtab = b"\x00.text\x00.shstrtab\x00"
        shstr_off = 64
        shoff = (shstr_off + len(shstrtab) + 7) & ~7
        pad = b"\x00" * (shoff - (shstr_off + len(shstrtab)))
        ehdr64 = b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\x00" * 8 + struct.pack(
            "<HHIQQQIHHHHHH",
            1, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64,
            0,       # e_shnum == 0 -> read shdr[0].sh_size
            0xFFFF,  # e_shstrndx == SHN_XINDEX -> read shdr[0].sh_link (+40)
        )
        shdr0 = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 3, 2, 1, 0, 0)        # sh_link=2, sh_info=1 (poison)
        shdr1 = struct.pack("<IIQQQQIIQQ", 1, 1, 0x6, 0, 0, 20 * mib, 0, 0, 1, 0)  # .text 20 MiB
        shdr2 = struct.pack("<IIQQQQIIQQ", 7, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)  # SHT_STRTAB
        elf64_xindex = ehdr64 + shstrtab + pad + shdr0 + shdr1 + shdr2
        self.assertEqual(cpa.parse_elf_text_size(elf64_xindex), 20 * mib)

        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "xindex_big.cu.o"
            obj.write_bytes(elf64_xindex)
            c6 = cpa.check_cu_obj_text_sizes([obj])
            self.assertEqual(c6["status"], "FAIL")
            self.assertIn("20.00 MiB", " ".join(c6["errors"]))

        # ELF32 SHN_XINDEX: sh_size (+20) = 3, sh_link (+24) = 2, sh_info (+28) = 1 (poison)
        shstr_off32 = 52
        shoff32 = (shstr_off32 + len(shstrtab) + 3) & ~3
        pad32 = b"\x00" * (shoff32 - (shstr_off32 + len(shstrtab)))
        ehdr32 = b"\x7fELF" + bytes([1, 1, 1, 0]) + b"\x00" * 8 + struct.pack(
            "<HHIIIIIHHHHHH",
            1, 3, 1, 0, 0, shoff32, 0, 52, 0, 0, 40,
            0, 0xFFFF,
        )
        s0_32 = struct.pack("<IIIIIIIIII", 0, 0, 0, 0, 0, 3, 2, 1, 0, 0)
        s1_32 = struct.pack("<IIIIIIIIII", 1, 1, 0x6, 0, 0, 9 * mib, 0, 0, 1, 0)
        s2_32 = struct.pack("<IIIIIIIIII", 7, 3, 0, 0, shstr_off32, len(shstrtab), 0, 0, 1, 0)
        elf32_xindex = ehdr32 + shstrtab + pad32 + s0_32 + s1_32 + s2_32
        self.assertEqual(cpa.parse_elf_text_size(elf32_xindex), 9 * mib)

        # Non-SHT_STRTAB section at shstrndx MUST return None (to trigger size/readelf fallback)
        shdr2_bad = struct.pack("<IIQQQQIIQQ", 7, 1, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)  # PROGBITS, not STRTAB
        elf64_bad_strtab = ehdr64 + shstrtab + pad + shdr0 + shdr1 + shdr2_bad
        self.assertIsNone(cpa.parse_elf_text_size(elf64_bad_strtab))

    def test_p1_check1_metal_and_sycl_upstream_core_boundaries(self) -> None:
        forbidden = [
            "engine/src/core.cpp",
            "engine/include/strata/engine.h",
            "engine/cmake/strata_gpu_engine.cmake",
            "engine/metal/src/engine/stream.cpp",
            "engine/metal/src/q36/foo.cpp",
            "engine/metal/kernels/moe.metal",
            "engine/metal/src/mtl_rt.mm",
            "engine/metal/src/mtl_rt.h",
            "engine/metal/tests/gemv_parity.cpp",
            "engine/metal/include/metal_compat/cuda.h",
            "engine/sycl/CMakeLists.txt",
            "engine/sycl/src/core/foo.cpp",
            "engine/sycl/src/kernels/gemv_parity.cpp",
            "engine/sycl/include/dpct/dpct.hpp",
            "engine/sycl/include/strata/sycl_queue.hpp",
        ]
        allowed = [
            "engine/src/poly/engine.cpp",
            "engine/cmake/strata_poly.cmake",
            "engine/cmake/poly_kernel_stack.cmake",
            "engine/metal/CMakeLists.txt",
            "engine/metal/src/poly/qwen4.metal",
            "engine/metal/poly_tests/hw_topo_test.cpp",
            "engine/metal/include/strata/poly/foo.hpp",
            "engine/metal/src/gpu/runtime.cpp",
            "engine/sycl/src/poly/qwen4.cpp",
            "engine/sycl/poly_tests/mmq_test.cpp",
            "engine/sycl/include/poly_compat/cuda_runtime.h",
            "engine/sycl/cmake/strata_poly_sycl.cmake",
            "engine/sycl/tools/gen_poly_unported.py",
        ]
        for p in forbidden:
            self.assertTrue(cpa.is_upstream_strata_core_path(p), f"expected forbidden: {p}")
        for p in allowed:
            self.assertFalse(cpa.is_upstream_strata_core_path(p), f"expected allowed: {p}")

    def test_p1_check5a_allows_nonzero_validity_guards_and_blocks_tier_magic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)

            # Routine validity / non-zero guards MUST PASS
            _write(
                root,
                "engine/src/poly/engine.cpp",
                (
                    "if (total_vram_bytes > 0 && sm_count >= 1 && gpu_cores != 0) {}\n"
                    "if (host_ram_bytes == 0 || totalGlobalMem <= 0 || sm_count <= 1) return;\n"
                ),
            )
            res_ok = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(res_ok["checks"]["hygiene_and_regressions"]["status"], "PASS", res_ok)

            # Real hardware-tier threshold magic MUST FAIL
            for bad_line in (
                "if (total_vram_bytes <= 8589934592ULL) {}\n",
                "if (gpu_cores >= 32) {}\n",
                "if (host_ram_bytes < (1ULL << 34)) {}\n",
            ):
                with self.subTest(bad_line=bad_line.strip()):
                    _write(root, "engine/src/poly/engine.cpp", bad_line)
                    res_bad = cpa.run_all_checks(root, base_ref="main")
                    c5 = res_bad["checks"]["hygiene_and_regressions"]
                    self.assertEqual(c5["status"], "FAIL", c5)
                    self.assertTrue(c5["chip_magic_violations"])

    def test_p1_git_non_ascii_path_quotepath_and_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)

            # Create a non-ASCII source file under engine/src/poly/ (unquoted UTF-8 path)
            non_ascii_rel = "engine/src/poly/辅助_helper.cpp"
            _write(root, non_ascii_rel, 'const char* x = std::getenv("STRATA_BAD_UTF8");\n')
            subprocess.run(["git", "add", non_ascii_rel], cwd=root, check=True, env=_git_env())

            res = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(res["checks"]["raw_getenv_ratchet"]["status"], "FAIL")
            self.assertIn(non_ascii_rel, " ".join(res["checks"]["raw_getenv_ratchet"]["errors"]))

    def test_p2_strip_comments_preserves_glob_strings_and_check5c_ignores_docstring_imports(self) -> None:
        # 1. String literal containing /* must NOT swallow subsequent getenv() or #include <chrono>
        src = (
            'const char* glob = "models/*.gguf";\n'
            'const char* bad = std::getenv("STRATA_AFTER_GLOB");\n'
            'const char* url = "https://example.com/a";\n'
            '#include <chrono>\n'
        )
        stripped = cpa._strip_cpp_comments(src)
        self.assertIn('std::getenv("STRATA_AFTER_GLOB")', stripped)
        self.assertIn("#include <chrono>", stripped)

        # 2. Check 5c uses AST (not regex) for setup_tool_imports:
        #    - `import doc_only_tool` inside a docstring is NOT auto-bundled -> by-path ref MUST FAIL
        #    - real code-level `import doc_only_tool` IS auto-bundled -> by-path ref MUST PASS
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)
            _write(root, "terminal/tools/doc_only_tool.py", "# exists on disk\n")
            _write(
                root,
                "terminal/setup.py",
                (
                    '"""Example usage:\n'
                    'import doc_only_tool\n'
                    '"""\n'
                    'from pathlib import Path\n'
                    'ROOT = Path(".")\n'
                    'A = ROOT / "tools" / "ok_script.py"\n'
                    'B = ROOT / "tools" / "doc_only_tool.py"\n'
                ),
            )
            res_doc = cpa.run_all_checks(root, base_ref="main")
            c5_doc = res_doc["checks"]["hygiene_and_regressions"]
            self.assertEqual(c5_doc["status"], "FAIL", c5_doc)
            self.assertIn("tools/doc_only_tool.py", " ".join(c5_doc["errors"]))

            _write(
                root,
                "terminal/setup.py",
                (
                    'import doc_only_tool\n'
                    'from pathlib import Path\n'
                    'ROOT = Path(".")\n'
                    'A = ROOT / "tools" / "ok_script.py"\n'
                    'B = ROOT / "tools" / "doc_only_tool.py"\n'
                ),
            )
            res_real = cpa.run_all_checks(root, base_ref="main")
            c5_real = res_real["checks"]["hygiene_and_regressions"]
            self.assertEqual(c5_real["status"], "PASS", c5_real)

    def test_p2_shallow_or_unrelated_merge_base_fallback_emits_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)

            # Create an orphan branch with unrelated history so `git merge-base main HEAD` fails
            subprocess.run(["git", "checkout", "-q", "--orphan", "orphan_branch"], cwd=root, check=True, env=_git_env())
            subprocess.run(["git", "commit", "-q", "-m", "orphan root"], cwd=root, check=True, env=_git_env())

            res = cpa.run_all_checks(root, base_ref="main")
            self.assertTrue(res["merge_base_fallback"], res)
            self.assertTrue(any("merge-base" in w for w in res["warnings"]), res["warnings"])
            human = cpa.format_human_report(res)
            self.assertIn("[WARN] git merge-base main HEAD failed", human)

    def test_check5e_banned_default_on_toggles_guard(self) -> None:
        # Live repo Check 5 passes with both guarded defaults disabled.
        live_c5 = cpa.check_hygiene_regressions(REPO_ROOT)
        self.assertEqual(live_c5["status"], "PASS", live_c5)
        self.assertEqual(live_c5["banned_default_toggle_violations"], [])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _init_synth_repo(root)

            # Safe defaults, comments, equality comparisons, and explicit env overrides MUST PASS.
            _write(
                root,
                "engine/metal/src/poly/hw_topo.cpp",
                (
                    "// d.moe_gu_f16_k256 = true;\n"
                    "/* d.moe_gu_f16_k256 = true; */\n"
                    "void f(MetalTierDefaults& d) {\n"
                    "    d.moe_gu_f16_k256 = false;\n"
                    "    if (d.moe_gu_f16_k256 == true) {}\n"
                    '    if (std::getenv("STRATA_METAL_MOE_GU_F16_K256")) d.moe_gu_f16_k256 = true;\n'
                    "}\n"
                ),
            )
            _write(
                root,
                "engine/src/poly/cuda_hw_topo.hpp",
                (
                    "#pragma once\n"
                    "// d.solo_leviathan_dcut = true;\n"
                    "/*\n d.solo_leviathan_dcut = true;\n*/\n"
                    "inline void g(CudaTierDefaults& d) {\n"
                    "    d.solo_leviathan_dcut = false;\n"
                    "    if (d.solo_leviathan_dcut == true) {}\n"
                    "}\n"
                ),
            )
            res_ok = cpa.run_all_checks(root, base_ref="main")
            self.assertEqual(res_ok["checks"]["hygiene_and_regressions"]["status"], "PASS", res_ok)

            # Flipping d.moe_gu_f16_k256 = true; MUST FAIL with actionable error.
            _write(
                root,
                "engine/metal/src/poly/hw_topo.cpp",
                "void f(MetalTierDefaults& d) {\n    d.moe_gu_f16_k256 = true;\n}\n",
            )
            res_m = cpa.run_all_checks(root, base_ref="main")
            c5_m = res_m["checks"]["hygiene_and_regressions"]
            self.assertEqual(c5_m["status"], "FAIL", c5_m)
            self.assertEqual(len(c5_m["banned_default_toggle_violations"]), 1)
            self.assertIn("moe_gu_f16_k256", c5_m["banned_default_toggle_violations"][0])
            self.assertIn("hw_topo.cpp:2", c5_m["banned_default_toggle_violations"][0])

            # Empty exemption tag (no evidence) MUST still FAIL; signed-off tag MUST PASS.
            _write(
                root,
                "engine/metal/src/poly/hw_topo.cpp",
                "void f(MetalTierDefaults& d) {\n"
                "    d.moe_gu_f16_k256 = true;  // arch-guard-exempt(default-toggle):\n"
                "}\n",
            )
            self.assertEqual(
                cpa.run_all_checks(root, base_ref="main")["checks"]["hygiene_and_regressions"]["status"],
                "FAIL",
            )
            _write(
                root,
                "engine/metal/src/poly/hw_topo.cpp",
                "void f(MetalTierDefaults& d) {\n"
                "    d.moe_gu_f16_k256 = true;  // arch-guard-exempt(default-toggle): PR#9999 quality-verified\n"
                "}\n",
            )
            self.assertEqual(
                cpa.run_all_checks(root, base_ref="main")["checks"]["hygiene_and_regressions"]["status"],
                "PASS",
            )

            # Flipping d.solo_leviathan_dcut = true (including multiline) MUST FAIL.
            _write(
                root,
                "engine/src/poly/cuda_hw_topo.hpp",
                "#pragma once\ninline void g(CudaTierDefaults& d) {\n    d.solo_leviathan_dcut =\n        true;\n}\n",
            )
            res_c = cpa.run_all_checks(root, base_ref="main")
            c5_c = res_c["checks"]["hygiene_and_regressions"]
            self.assertEqual(c5_c["status"], "FAIL", c5_c)
            self.assertEqual(len(c5_c["banned_default_toggle_violations"]), 1)
            self.assertIn("solo_leviathan_dcut", c5_c["banned_default_toggle_violations"][0])
            self.assertIn("cuda_hw_topo.hpp:3", c5_c["banned_default_toggle_violations"][0])

            # Hardening against non-literal / compound / initializer / method-return bypasses:
            _write(root, "engine/metal/src/poly/hw_topo.cpp", "void f(MetalTierDefaults& d) { d.moe_gu_f16_k256 = 0; }\n")
            _write(root, "engine/src/poly/cuda_hw_topo.hpp", "#pragma once\nstruct C { bool solo_leviathan_dcut = false; };\n")
            _write(root, "engine/metal/src/poly/hw_topo.hpp", "#pragma once\nstruct M { bool moe_gu_f16_k256 = false; };\n")
            _write(root, "engine/src/poly/muse_glimmer.cpp", "bool MuseGlimmer::default_solo_leviathan_dcut() const noexcept { return false; }\n")
            self.assertEqual(
                cpa.run_all_checks(root, base_ref="main")["checks"]["hygiene_and_regressions"]["status"],
                "PASS",
            )

            # 1) hw_topo.hpp struct member default initializer (= true / = 1 / {true}) MUST FAIL.
            for bad_hdr in (
                "#pragma once\nstruct M { bool moe_gu_f16_k256 = true; };\n",
                "#pragma once\nstruct M { bool moe_gu_f16_k256 = 1; };\n",
                "#pragma once\nstruct M { bool moe_gu_f16_k256{true}; };\n",
            ):
                with self.subTest(bad_hdr=bad_hdr.strip()):
                    _write(root, "engine/metal/src/poly/hw_topo.hpp", bad_hdr)
                    c5 = cpa.run_all_checks(root, base_ref="main")["checks"]["hygiene_and_regressions"]
                    self.assertEqual(c5["status"], "FAIL", c5)
                    self.assertTrue(c5["banned_default_toggle_violations"])
            _write(root, "engine/metal/src/poly/hw_topo.hpp", "#pragma once\nstruct M { bool moe_gu_f16_k256 = false; };\n")

            # 2) Expression / parenthesized / compound assignments MUST FAIL.
            for bad_expr in (
                "void f(MetalTierDefaults& d) { d.moe_gu_f16_k256 = !ctx.dump; }\n",
                "void f(MetalTierDefaults& d) { d.moe_gu_f16_k256 = (true); }\n",
                "void f(MetalTierDefaults& d) { d.moe_gu_f16_k256 = 1; }\n",
                "void f(MetalTierDefaults& d) { d.moe_gu_f16_k256 |= true; }\n",
                "void f(MetalTierDefaults& d) { d.moe_gu_f16_k256 ^= 1; }\n",
                "void f(MetalTierDefaults& d) { d.moe_gu_f16_k256 = ultra_96g; }\n",
            ):
                with self.subTest(bad_expr=bad_expr.strip()):
                    _write(root, "engine/metal/src/poly/hw_topo.cpp", bad_expr)
                    c5 = cpa.run_all_checks(root, base_ref="main")["checks"]["hygiene_and_regressions"]
                    self.assertEqual(c5["status"], "FAIL", c5)
                    self.assertTrue(c5["banned_default_toggle_violations"])
            _write(root, "engine/metal/src/poly/hw_topo.cpp", "void f(MetalTierDefaults& d) { d.moe_gu_f16_k256 = false; }\n")

            # 3) cuda_hw_topo.hpp expression RHS (= !ctx.is_muse_glimmer) MUST FAIL.
            _write(
                root,
                "engine/src/poly/cuda_hw_topo.hpp",
                "#pragma once\ninline void g(CudaTierDefaults& d) { d.solo_leviathan_dcut = !ctx.is_muse_glimmer; }\n",
            )
            c5_expr = cpa.run_all_checks(root, base_ref="main")["checks"]["hygiene_and_regressions"]
            self.assertEqual(c5_expr["status"], "FAIL", c5_expr)
            self.assertIn("solo_leviathan_dcut", c5_expr["banned_default_toggle_violations"][0])
            _write(root, "engine/src/poly/cuda_hw_topo.hpp", "#pragma once\nstruct C { bool solo_leviathan_dcut = false; };\n")

            # 4) muse_glimmer.cpp default_solo_leviathan_dcut() non-false return MUST FAIL; exempted PASSES.
            for bad_ret in (
                "bool MuseGlimmer::default_solo_leviathan_dcut() const noexcept { return true; }\n",
                "bool MuseGlimmer::default_solo_leviathan_dcut() const noexcept { return !nvfp4_sm120_plan_active(); }\n",
                "bool MuseGlimmer::default_solo_leviathan_dcut() const noexcept { return 1; }\n",
            ):
                with self.subTest(bad_ret=bad_ret.strip()):
                    _write(root, "engine/src/poly/muse_glimmer.cpp", bad_ret)
                    c5 = cpa.run_all_checks(root, base_ref="main")["checks"]["hygiene_and_regressions"]
                    self.assertEqual(c5["status"], "FAIL", c5)
                    self.assertIn("default_solo_leviathan_dcut", c5["banned_default_toggle_violations"][0])
            _write(
                root,
                "engine/src/poly/muse_glimmer.cpp",
                "bool MuseGlimmer::default_solo_leviathan_dcut() const noexcept {\n"
                "    return true;  // arch-guard-exempt(default-toggle): PR#9999 quality-verified\n"
                "}\n",
            )
            self.assertEqual(
                cpa.run_all_checks(root, base_ref="main")["checks"]["hygiene_and_regressions"]["status"],
                "PASS",
            )


if __name__ == "__main__":
    unittest.main()

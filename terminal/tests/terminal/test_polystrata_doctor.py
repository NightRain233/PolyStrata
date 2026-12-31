"""Cross-platform unit tests for `polystrata doctor`."""
from __future__ import annotations

import ast
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from polystrata_cli import doctor as doctor_mod  # noqa: E402
from polystrata_cli.doctor import DoctorEnv, format_doctor_text, run_doctor, run_doctor_cli  # noqa: E402
from polystrata_cli.probe import ProbeError, ServerCapabilities  # noqa: E402


def _make_base_env(**overrides) -> DoctorEnv:
    defaults = dict(
        os_name=lambda: "Linux",
        os_release=lambda: "6.8.0",
        os_version=lambda: "#1 SMP",
        machine=lambda: "x86_64",
        processor=lambda: "AMD EPYC",
        python_version=lambda: "3.12.2",
        cpu_count=lambda: 16,
        environ={},
        run_cmd=lambda cmd, timeout=5.0: (1, "", "not found"),
        which=lambda name: None,
        read_text=lambda p: None,
        read_bytes=lambda p: None,
        path_exists=lambda p: False,
        is_file=lambda p: False,
        is_dir=lambda p: False,
        access=lambda p, mode: False,
        glob_paths=lambda base, pat: [],
        find_spec=lambda mod: object(),
        psutil_vmem=lambda: (32 * 1024**3, 24 * 1024**3),
        windows_memory=lambda: None,
        probe_fn=lambda *a, **kw: (_ for _ in ()).throw(ProbeError("unreachable", "offline", exit_code=3)),
        search_roots=[Path("/opt/polystrata/current")],
    )
    defaults.update(overrides)
    return DoctorEnv(**defaults)


class TestDoctorCrossPlatform(unittest.TestCase):
    def test_macos_apple_silicon_ok(self) -> None:
        def _run_cmd(cmd, timeout=5.0):
            if cmd == ["sysctl", "-n", "machdep.cpu.brand_string"]:
                return 0, "Apple M4\n", ""
            if cmd == ["system_profiler", "SPDisplaysDataType"]:
                return 0, "Chipset Model: Apple M4\nTotal Number of Cores: 10\n", ""
            return 1, "", ""

        env = _make_base_env(
            os_name=lambda: "Darwin",
            os_release=lambda: "24.3.0",
            machine=lambda: "arm64",
            processor=lambda: "arm",
            psutil_vmem=lambda: (16 * 1024**3, 10 * 1024**3),
            run_cmd=_run_cmd,
            is_file=lambda p: p.as_posix() in (
                "/opt/polystrata/current/strata-poly",
                "/opt/polystrata/current/metal/strata-quant-common.h",
            ),
            glob_paths=lambda base, pat: (
                [Path("/opt/polystrata/current/metal/poly.metal")]
                if base == Path("/opt/polystrata/current/metal") and pat == "*.metal"
                else []
            ),
        )
        report = run_doctor(env=env)
        self.assertTrue(report.ok)
        by_name = {c.name: c for c in report.checks}
        self.assertEqual(by_name["system"].status, "ok")
        self.assertEqual(by_name["gpu"].status, "ok")
        self.assertEqual(by_name["gpu"].details["backend"], "metal")
        self.assertEqual(by_name["gpu"].details["unified_memory_gib"], 16.0)
        self.assertEqual(by_name["gpu"].details["gpu_cores"], 10)
        self.assertEqual(by_name["binaries"].status, "ok")
        self.assertEqual(by_name["server"].status, "info")

    def test_macos_intel_fails(self) -> None:
        env = _make_base_env(
            os_name=lambda: "Darwin",
            os_release=lambda: "23.6.0",
            machine=lambda: "x86_64",
        )
        out = io.StringIO()
        rc = run_doctor_cli(["--json"], env=env, stdout=out)
        self.assertEqual(rc, 1)
        data = json.loads(out.getvalue())
        self.assertEqual(data["schema_version"], 1)
        self.assertFalse(data["ok"])
        by_name = {c["name"]: c for c in data["checks"]}
        self.assertEqual(by_name["system"]["status"], "fail")
        self.assertEqual(by_name["gpu"]["status"], "fail")

    def test_linux_nvidia_with_cublas_and_runtime_libs(self) -> None:
        def _run_cmd(cmd, timeout=5.0):
            if cmd[0] == "nvidia-smi":
                return 0, "NVIDIA GeForce RTX 4090, 24564, 560.35.03\n", ""
            if cmd == ["ldconfig", "-p"]:
                return (
                    0,
                    "libcublas.so.12 => /usr/local/cuda/lib64/libcublas.so.12\n"
                    "libatomic.so.1 => /usr/lib/x86_64-linux-gnu/libatomic.so.1\n"
                    "libgomp.so.1 => /usr/lib/x86_64-linux-gnu/libgomp.so.1\n"
                    "libstdc++.so.6 => /usr/lib/x86_64-linux-gnu/libstdc++.so.6\n",
                    "",
                )
            return 1, "", ""

        env = _make_base_env(
            run_cmd=_run_cmd,
            is_file=lambda p: p.as_posix() == "/opt/polystrata/current/strata-poly",
        )
        report = run_doctor(env=env)
        self.assertTrue(report.ok)
        by_name = {c.name: c for c in report.checks}
        self.assertEqual(by_name["gpu"].status, "ok")
        self.assertEqual(by_name["gpu"].details["nvidia"]["driver_version"], "560.35.03")
        self.assertTrue(by_name["gpu"].details["nvidia"]["cublas_found"])
        self.assertEqual(by_name["binaries"].status, "ok")

    def test_linux_nvidia_unified_memory_na_vram(self) -> None:
        def _run_cmd(cmd, timeout=5.0):
            if cmd[0] == "nvidia-smi":
                return 0, "NVIDIA GB10, [N/A], 575.51.02\n", ""
            if cmd == ["ldconfig", "-p"]:
                return 0, "libcublas.so.12\nlibatomic.so.1\nlibgomp.so.1\nlibstdc++.so.6\n", ""
            return 1, "", ""

        env = _make_base_env(run_cmd=_run_cmd, is_file=lambda p: p.as_posix() == "/opt/polystrata/current/strata-poly")
        report = run_doctor(env=env)
        gpu = {c.name: c for c in report.checks}["gpu"]
        self.assertEqual(gpu.status, "ok")
        self.assertIsNone(gpu.details["nvidia"]["gpus"][0]["vram_gib"])
        self.assertIsNone(gpu.details["nvidia"]["total_vram_gib"])
        self.assertIn("unified/shared VRAM", gpu.summary)
        self.assertNotIn("0.0 GiB", gpu.summary)

    def test_linux_amd_rocm_missing_kfd_permissions(self) -> None:
        def _run_cmd(cmd, timeout=5.0):
            if cmd == ["rocminfo"]:
                return 0, "Name: gfx1100\nMarketing Name: AMD Radeon RX 7900 XTX\n", ""
            if cmd == ["ldconfig", "-p"]:
                return 0, "libatomic.so.1\nlibgomp.so.1\nlibstdc++.so.6\n", ""
            return 1, "", ""

        env = _make_base_env(
            run_cmd=_run_cmd,
            path_exists=lambda p: p == Path("/dev/kfd"),
            glob_paths=lambda base, pat: [Path("/dev/dri/renderD128")] if base == Path("/dev/dri") else [],
            access=lambda p, mode: False,
            is_file=lambda p: p.as_posix() == "/opt/polystrata/current/strata-poly",
        )
        report = run_doctor(env=env)
        self.assertTrue(report.ok)
        by_name = {c.name: c for c in report.checks}
        self.assertEqual(by_name["gpu"].status, "warn")
        self.assertIn("gfx1100", by_name["gpu"].details["rocm"]["gfx_archs"])
        self.assertTrue(any("usermod -aG render,video" in r for r in report.remediations))

    def test_windows_nvidia_and_arm64_warning(self) -> None:
        def _run_cmd(cmd, timeout=5.0):
            if cmd[0] == "nvidia-smi":
                return 0, "NVIDIA RTX 4080, 16384, 566.14\n", ""
            return 1, "", ""

        env = _make_base_env(
            os_name=lambda: "Windows",
            os_release=lambda: "11",
            machine=lambda: "AMD64",
            psutil_vmem=lambda: None,
            windows_memory=lambda: (64 * 1024**3, 48 * 1024**3),
            run_cmd=_run_cmd,
            is_file=lambda p: str(p).endswith("strata-poly.exe"),
            glob_paths=lambda base, pat: [base / "cublas64_12.dll"] if pat == "cublas64_*.dll" else [],
            environ={"CUDA_PATH": r"C:\CUDA"},
        )
        report = run_doctor(env=env)
        self.assertTrue(report.ok)
        by_name = {c.name: c for c in report.checks}
        self.assertEqual(by_name["cpu_memory"].details["memory_total_gib"], 64.0)
        self.assertEqual(by_name["gpu"].status, "ok")
        self.assertTrue(by_name["gpu"].details["nvidia"]["cublas_found"])

        arm_env = _make_base_env(os_name=lambda: "Windows", os_release=lambda: "11", machine=lambda: "ARM64")
        arm_rep = run_doctor(env=arm_env)
        self.assertEqual({c.name: c for c in arm_rep.checks}["system"].status, "warn")

    def test_no_gpu_missing_libs_deps_and_proxy_warning(self) -> None:
        env = _make_base_env(
            environ={"HTTP_PROXY": "http://proxy.example:3128", "NO_PROXY": "localhost"},
            find_spec=lambda mod: None if mod in ("jinja2", "textual") else object(),
            psutil_vmem=lambda: (4 * 1024**3, 2 * 1024**3),
        )
        report = run_doctor(env=env)
        self.assertFalse(report.ok)
        by_name = {c.name: c for c in report.checks}
        self.assertEqual(by_name["cpu_memory"].status, "warn")
        self.assertEqual(by_name["gpu"].status, "warn")
        self.assertEqual(by_name["binaries"].status, "fail")
        self.assertTrue(any("apt install" in r and "dnf install" in r and "pacman -S" in r for r in report.remediations))
        self.assertEqual(by_name["dependencies"].status, "warn")
        self.assertTrue(by_name["dependencies"].details["proxy_warning"])
        self.assertIn("jinja2", by_name["dependencies"].details["missing_core"])
        text = format_doctor_text(report)
        self.assertIn("[FAIL]", text)
        self.assertIn("[WARN]", text)
        self.assertIn("Suggested fixes:", text)

    def test_server_running_vs_required_failure(self) -> None:
        running_caps = ServerCapabilities(
            root_url="http://127.0.0.1:8080",
            v1_url="http://127.0.0.1:8080/v1",
            api_key="",
            model_id="glm-5.3-flash",
            max_context=131072,
            context_reported=True,
            vision=True,
            reasoning=True,
            reasoning_efforts=["low", "high"],
        )
        ok_env = _make_base_env(
            run_cmd=lambda cmd, timeout=5.0: (
                (0, "libatomic.so.1\nlibgomp.so.1\nlibstdc++.so.6\n", "") if cmd[0] == "ldconfig" else (1, "", "")
            ),
            is_file=lambda p: p.as_posix() == "/opt/polystrata/current/strata-poly",
            probe_fn=lambda *a, **kw: running_caps,
        )
        rep = run_doctor(env=ok_env)
        self.assertTrue(rep.ok)
        srv = {c.name: c for c in rep.checks}["server"]
        self.assertEqual(srv.status, "ok")
        self.assertIn("glm-5.3-flash", srv.summary)
        self.assertIn("vision", srv.summary)
        self.assertIn("reasoning", srv.summary)

        down_env = _make_base_env(
            run_cmd=lambda cmd, timeout=5.0: (
                (0, "libatomic.so.1\nlibgomp.so.1\nlibstdc++.so.6\n", "") if cmd[0] == "ldconfig" else (1, "", "")
            ),
            is_file=lambda p: p.as_posix() == "/opt/polystrata/current/strata-poly",
        )
        out_opt = io.StringIO()
        self.assertEqual(run_doctor_cli(["--json"], env=down_env, stdout=out_opt), 0)
        out_req = io.StringIO()
        self.assertEqual(run_doctor_cli(["--require-server", "--json"], env=down_env, stdout=out_req), 1)
        data = json.loads(out_req.getvalue())
        self.assertFalse(data["ok"])
        self.assertEqual({c["name"]: c for c in data["checks"]}["server"]["status"], "fail")

    def test_metal_shader_layouts_windows_subdir_cublas_and_default_port_warn(self) -> None:
        # 1. Official Mac engine pack layout (`kernels/*.metal` + `strata-quant-common.h`) and source tree layout
        for layout_name, files, globs in (
            (
                "kernels",
                {"/opt/ps/strata-poly", "/opt/ps/strata-quant-common.h"},
                {(Path("/opt/ps/kernels"), "*.metal"): [Path("/opt/ps/kernels/q.metal")]},
            ),
            (
                "engine-msl",
                {"/opt/ps/strata-poly", "/opt/ps/strata-quant-common.h"},
                {(Path("/opt/ps/engine-msl"), "*.metal"): [Path("/opt/ps/engine-msl/m.metal")]},
            ),
            (
                "source-tree",
                {"/opt/ps/engine/build/strata-poly", "/opt/ps/engine/include/strata/quant/strata-quant-common.h"},
                {(Path("/opt/ps/engine/metal/src/poly"), "*.metal"): [Path("/opt/ps/engine/metal/src/poly/p.metal")]},
            ),
        ):
            with self.subTest(layout=layout_name):
                env_mac = _make_base_env(
                    os_name=lambda: "Darwin",
                    machine=lambda: "arm64",
                    search_roots=[Path("/opt/ps"), Path("/opt/ps/engine/build")],
                    is_file=lambda p, _f=files: p.as_posix() in _f,
                    glob_paths=lambda base, pat, _g=globs: _g.get((base, pat), []),
                )
                rep = run_doctor(env=env_mac)
                bins = {c.name: c for c in rep.checks}["binaries"]
                self.assertEqual(bins.status, "ok", bins.details)
                self.assertTrue(bins.details["metal_shaders"]["found"])
                self.assertEqual(bins.details["metal_shaders"]["layout"], layout_name)

        # 2. Windows current.txt pointer + subdir cublas64_*.dll under components/engine/<ver>/
        win_base = Path("/win/PolyStrata")
        win_ver = win_base / "versions" / "0.2.20"
        win_eng_sub = win_base / "components" / "engine" / "0.1.66"
        env_win = _make_base_env(
            os_name=lambda: "Windows",
            os_release=lambda: "11",
            machine=lambda: "AMD64",
            search_roots=None,
            environ={"LOCALAPPDATA": "/win"},
            read_text=lambda p: "versions\\0.2.20\n" if p == win_base / "current" / "current.txt" else None,
            is_file=lambda p: p == win_ver / "bin" / "strata-poly.exe",
            is_dir=lambda p: p == win_eng_sub,
            glob_paths=lambda base, pat: (
                [win_eng_sub]
                if base == win_base / "components" / "engine" and pat == "*"
                else ([win_eng_sub / "cublas64_12.dll"] if base == win_eng_sub and pat == "cublas64_*.dll" else [])
            ),
            run_cmd=lambda cmd, timeout=5.0: (
                (0, "NVIDIA RTX 4090, 24564, 566.14\n", "") if cmd[0] == "nvidia-smi" else (1, "", "")
            ),
        )
        rep_win = run_doctor(env=env_win)
        by_name_win = {c.name: c for c in rep_win.checks}
        self.assertEqual(by_name_win["binaries"].status, "ok")
        self.assertTrue(by_name_win["gpu"].details["nvidia"]["cublas_found"])

        # 3. Default port occupied by non-PolyStrata service -> warn (exit 0); explicit --port -> fail (exit 1)
        occ_env = _make_base_env(
            run_cmd=lambda cmd, timeout=5.0: (
                (0, "libatomic.so.1\nlibgomp.so.1\nlibstdc++.so.6\n", "") if cmd[0] == "ldconfig" else (1, "", "")
            ),
            is_file=lambda p: p.as_posix() == "/opt/polystrata/current/strata-poly",
            probe_fn=lambda *a, **kw: (_ for _ in ()).throw(ProbeError("not_polystrata", "not polystrata", exit_code=3)),
        )
        out_def = io.StringIO()
        self.assertEqual(run_doctor_cli(["--json"], env=occ_env, stdout=out_def), 0)
        def_data = json.loads(out_def.getvalue())
        self.assertTrue(def_data["ok"])
        self.assertEqual({c["name"]: c for c in def_data["checks"]}["server"]["status"], "warn")

        out_exp = io.StringIO()
        self.assertEqual(run_doctor_cli(["--port", "8080", "--json"], env=occ_env, stdout=out_exp), 1)
        exp_data = json.loads(out_exp.getvalue())
        self.assertFalse(exp_data["ok"])
        self.assertEqual({c["name"]: c for c in exp_data["checks"]}["server"]["status"], "fail")


def _build_elf64_needed(needed: list[str], e_machine: int = 62) -> bytes:
    dynstr = bytearray(b"\x00")
    offsets: list[int] = []
    for name in needed:
        offsets.append(len(dynstr))
        dynstr.extend(name.encode("ascii") + b"\x00")
    dynstr_off = 64
    dyn_off = (dynstr_off + len(dynstr) + 7) & ~7
    dyn = bytearray()
    for off in offsets:
        dyn.extend(struct.pack("<qQ", 1, off))
    dyn.extend(struct.pack("<qQ", 0, 0))
    shoff = (dyn_off + len(dyn) + 7) & ~7

    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\x00" * 8
    ehdr = e_ident + struct.pack("<HHIQQQIHHHHHH", 2, e_machine, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 3, 0)
    sh_null = b"\x00" * 64
    sh_dynstr = struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, dynstr_off, len(dynstr), 0, 0, 1, 0)
    sh_dynamic = struct.pack("<IIQQQQIIQQ", 0, 6, 0, 0, dyn_off, len(dyn), 1, 0, 8, 16)
    buf = bytearray(ehdr)
    buf.extend(dynstr)
    buf.extend(b"\x00" * (dyn_off - len(buf)))
    buf.extend(dyn)
    buf.extend(b"\x00" * (shoff - len(buf)))
    buf.extend(sh_null)
    buf.extend(sh_dynstr)
    buf.extend(sh_dynamic)
    return bytes(buf)


def _build_pe64_imports(imports: list[str], machine: int = 0x8664) -> bytes:
    dos = bytearray(0x40)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)
    opt_size = 0xF0
    coff = b"PE\x00\x00" + struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, opt_size, 0x0022)
    va = 0x1000
    raw_off = 0x200
    desc_bytes = (len(imports) + 1) * 20
    str_blob = bytearray()
    name_rvas: list[int] = []
    for dll in imports:
        name_rvas.append(va + desc_bytes + len(str_blob))
        str_blob.extend(dll.encode("ascii") + b"\x00")
    sec_data = bytearray()
    for rva in name_rvas:
        sec_data.extend(struct.pack("<IIIII", 0, 0, 0, rva, 0))
    sec_data.extend(b"\x00" * 20)
    sec_data.extend(str_blob)
    raw_size = ((len(sec_data) + 0x1FF) // 0x200) * 0x200 or 0x200
    sec_padded = bytes(sec_data) + b"\x00" * (raw_size - len(sec_data))
    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, 0x20B)
    struct.pack_into("<I", opt, 108, 16)
    struct.pack_into("<II", opt, 112 + 8, va, desc_bytes)
    sec_hdr = bytearray(40)
    sec_hdr[0:6] = b".idata"
    struct.pack_into("<IIII", sec_hdr, 8, len(sec_data), va, raw_size, raw_off)
    header = bytes(dos) + coff + bytes(opt) + bytes(sec_hdr)
    return header + b"\x00" * (raw_off - len(header)) + sec_padded


class TestDoctorCudaMajorMatching(unittest.TestCase):
    def test_doctor_has_zero_tools_packaging_imports(self) -> None:
        doctor_src = (TERMINAL_DIR / "polystrata_cli" / "doctor.py").read_text(encoding="utf-8")
        tree = ast.parse(doctor_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("binary_deps", alias.name)
                    self.assertFalse(alias.name.startswith("tools."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn("binary_deps", mod)
                self.assertFalse(mod.startswith("tools"))

    def test_linux_cuda13_elf_rejects_host_cublas12_and_passes_with_cublas13(self) -> None:
        eng_dir = Path("/opt/polystrata/versions/0.2.20-poly.19/engine")
        eng_bin = eng_dir / "strata-poly"
        elf_cuda13 = _build_elf64_needed(["libc.so.6", "libcuda.so.1", "libcublas.so.13"])

        def _run_cmd_cu12_only(cmd, timeout=5.0):
            if cmd[0] == "nvidia-smi":
                return 0, "NVIDIA GeForce RTX 4090, 24564, 580.65.06\n", ""
            if cmd == ["ldconfig", "-p"]:
                return (
                    0,
                    "libcublas.so.12 => /usr/lib/x86_64-linux-gnu/libcublas.so.12\n"
                    "libatomic.so.1 => /usr/lib/x86_64-linux-gnu/libatomic.so.1\n"
                    "libgomp.so.1 => /usr/lib/x86_64-linux-gnu/libgomp.so.1\n"
                    "libstdc++.so.6 => /usr/lib/x86_64-linux-gnu/libstdc++.so.6\n",
                    "",
                )
            return 1, "", ""

        # Host has ONLY libcublas.so.12 -> MUST fail with cublas_found=False and report.ok=False
        env_fail = _make_base_env(
            search_roots=[eng_dir],
            run_cmd=_run_cmd_cu12_only,
            is_file=lambda p: p == eng_bin,
            read_bytes=lambda p: elf_cuda13 if p == eng_bin else None,
        )
        out_fail = io.StringIO()
        rc_fail = run_doctor_cli(["--json"], env=env_fail, stdout=out_fail)
        self.assertEqual(rc_fail, 1)
        data_fail = json.loads(out_fail.getvalue())
        self.assertFalse(data_fail["ok"])
        gpu_fail = {c["name"]: c for c in data_fail["checks"]}["gpu"]
        self.assertEqual(gpu_fail["status"], "fail")
        self.assertFalse(gpu_fail["details"]["nvidia"]["cublas_found"])
        self.assertEqual(gpu_fail["details"]["nvidia"]["cublas_required"], "libcublas.so.13")
        self.assertEqual(gpu_fail["details"]["nvidia"]["cublas_found_versions"], ["libcublas.so.12"])
        self.assertIn("libcublas.so.13", gpu_fail["summary"])
        self.assertTrue(any("libcublas.so.13" in r and "CUDA 13" in r for r in data_fail["remediations"]))

        # Add libcublas.so.13 beside engine/strata-poly -> MUST turn OK even though host ldconfig only has .12
        bundled_cublas13 = eng_dir / "libcublas.so.13"
        env_ok = _make_base_env(
            search_roots=[eng_dir],
            run_cmd=_run_cmd_cu12_only,
            is_file=lambda p: p in (eng_bin, bundled_cublas13),
            read_bytes=lambda p: elf_cuda13 if p == eng_bin else None,
        )
        rep_ok = run_doctor(env=env_ok)
        self.assertTrue(rep_ok.ok)
        gpu_ok = {c.name: c for c in rep_ok.checks}["gpu"]
        self.assertEqual(gpu_ok.status, "ok")
        self.assertTrue(gpu_ok.details["nvidia"]["cublas_found"])
        self.assertEqual(gpu_ok.details["nvidia"]["cublas_required"], "libcublas.so.13")

    def test_linux_build_json_cuda13_fallback_rejects_cublas12_and_passes_with_cublas13(self) -> None:
        eng_dir = Path("/opt/polystrata/current/engine")
        eng_bin = eng_dir / "strata-poly"
        bj_path = eng_dir / "BUILD.json"

        def _make_run_cmd(has_13: bool):
            def _run(cmd, timeout=5.0):
                if cmd[0] == "nvidia-smi":
                    return 0, "NVIDIA RTX 5090, 32768, 580.65.06\n", ""
                if cmd == ["ldconfig", "-p"]:
                    lines = [
                        "libcublas.so.12 => /usr/lib/x86_64-linux-gnu/libcublas.so.12",
                        "libatomic.so.1 => /usr/lib/x86_64-linux-gnu/libatomic.so.1",
                        "libgomp.so.1 => /usr/lib/x86_64-linux-gnu/libgomp.so.1",
                        "libstdc++.so.6 => /usr/lib/x86_64-linux-gnu/libstdc++.so.6",
                    ]
                    if has_13:
                        lines.append("libcublas.so.13 => /usr/local/cuda-13.0/lib64/libcublas.so.13")
                    return 0, "\n".join(lines) + "\n", ""
                return 1, "", ""
            return _run

        env_miss = _make_base_env(
            search_roots=[eng_dir],
            run_cmd=_make_run_cmd(False),
            is_file=lambda p: p in (eng_bin, bj_path),
            read_text=lambda p: '{"cuda": "13.0"}' if p == bj_path else None,
            read_bytes=lambda p: b"not-an-elf",
        )
        rep_miss = run_doctor(env=env_miss)
        self.assertFalse(rep_miss.ok)
        gpu_miss = {c.name: c for c in rep_miss.checks}["gpu"]
        self.assertEqual(gpu_miss.status, "fail")
        self.assertFalse(gpu_miss.details["nvidia"]["cublas_found"])
        self.assertEqual(gpu_miss.details["nvidia"]["cublas_required"], "libcublas.so.13")

        env_hit = _make_base_env(
            search_roots=[eng_dir],
            run_cmd=_make_run_cmd(True),
            is_file=lambda p: p in (eng_bin, bj_path),
            read_text=lambda p: '{"cuda": "13.0"}' if p == bj_path else None,
            read_bytes=lambda p: b"not-an-elf",
        )
        rep_hit = run_doctor(env=env_hit)
        self.assertTrue(rep_hit.ok)
        gpu_hit = {c.name: c for c in rep_hit.checks}["gpu"]
        self.assertEqual(gpu_hit.status, "ok")
        self.assertTrue(gpu_hit.details["nvidia"]["cublas_found"])

    def test_windows_cuda13_pe_and_build_json_reject_cublas12_and_pass_with_cublas13(self) -> None:
        eng_dir = Path("/win/PolyStrata/versions/0.2.20-poly.19/engine")
        eng_bin = eng_dir / "strata-poly.exe"
        pe_cuda13 = _build_pe64_imports(["KERNEL32.dll", "nvcuda.dll", "cublas64_13.dll"])

        def _win_nvidia(cmd, timeout=5.0):
            if cmd[0] == "nvidia-smi":
                return 0, "NVIDIA GeForce RTX 4090, 24564, 580.88\n", ""
            return 1, "", ""

        # Windows host with ONLY cublas64_12.dll -> MUST fail
        env_win_fail = _make_base_env(
            os_name=lambda: "Windows",
            os_release=lambda: "11",
            machine=lambda: "AMD64",
            search_roots=[eng_dir],
            environ={"CUDA_PATH": "/cuda12"},
            run_cmd=_win_nvidia,
            is_file=lambda p: p == eng_bin,
            read_bytes=lambda p: pe_cuda13 if p == eng_bin else None,
            glob_paths=lambda base, pat: (
                [base / "cublas64_12.dll"]
                if base == Path("/cuda12/bin") and pat == "cublas64_*.dll"
                else []
            ),
        )
        rep_wf = run_doctor(env=env_win_fail)
        self.assertFalse(rep_wf.ok)
        gpu_wf = {c.name: c for c in rep_wf.checks}["gpu"]
        self.assertEqual(gpu_wf.status, "fail")
        self.assertFalse(gpu_wf.details["nvidia"]["cublas_found"])
        self.assertEqual(gpu_wf.details["nvidia"]["cublas_required"], "cublas64_13.dll")
        self.assertEqual(gpu_wf.details["nvidia"]["cublas_found_versions"], ["cublas64_12.dll"])

        # Add cublas64_13.dll beside engine/strata-poly.exe -> MUST turn OK
        win_cublas13 = eng_dir / "cublas64_13.dll"
        env_win_ok = _make_base_env(
            os_name=lambda: "Windows",
            os_release=lambda: "11",
            machine=lambda: "AMD64",
            search_roots=[eng_dir],
            environ={"CUDA_PATH": "/cuda12"},
            run_cmd=_win_nvidia,
            is_file=lambda p: p in (eng_bin, win_cublas13),
            read_bytes=lambda p: pe_cuda13 if p == eng_bin else None,
            glob_paths=lambda base, pat: (
                [base / "cublas64_12.dll"]
                if base == Path("/cuda12/bin") and pat == "cublas64_*.dll"
                else ([win_cublas13] if base == eng_dir and pat == "cublas64_*.dll" else [])
            ),
        )
        rep_wo = run_doctor(env=env_win_ok)
        self.assertTrue(rep_wo.ok)
        gpu_wo = {c.name: c for c in rep_wo.checks}["gpu"]
        self.assertEqual(gpu_wo.status, "ok")
        self.assertTrue(gpu_wo.details["nvidia"]["cublas_found"])

    def test_linux_missing_cudart13_and_bundle_root_env_discovery(self) -> None:
        bundle_root = Path("/custom/polystrata/versions/0.2.20-poly.19")
        eng_dir = bundle_root / "engine"
        eng_bin = eng_dir / "strata-poly"
        elf_both = _build_elf64_needed(["libc.so.6", "libcuda.so.1", "libcublas.so.13", "libcudart.so.13"])

        def _run_cmd(cmd, timeout=5.0):
            if cmd[0] == "nvidia-smi":
                return 0, "NVIDIA RTX 4090, 24564, 580.65.06\n", ""
            if cmd == ["ldconfig", "-p"]:
                return 0, "libatomic.so.1\nlibgomp.so.1\nlibstdc++.so.6\n", ""
            return 1, "", ""

        # Engine has libcublas.so.13 but lacks libcudart.so.13 -> MUST fail naming libcudart.so.13
        env_partial = _make_base_env(
            search_roots=None,
            environ={"POLYSTRATA_BUNDLE_ROOT": str(bundle_root)},
            run_cmd=_run_cmd,
            is_file=lambda p: p in (eng_bin, eng_dir / "libcublas.so.13"),
            read_bytes=lambda p: elf_both if p == eng_bin else None,
        )
        rep_p = run_doctor(env=env_partial)
        self.assertFalse(rep_p.ok)
        gpu_p = {c.name: c for c in rep_p.checks}["gpu"]
        self.assertEqual(gpu_p.status, "fail")
        self.assertEqual(gpu_p.details["nvidia"]["missing_cuda_libs"], ["libcudart.so.13"])

        # Add libcudart.so.13 beside engine/strata-poly -> turns OK
        env_full = _make_base_env(
            search_roots=None,
            environ={"POLYSTRATA_BUNDLE_ROOT": str(bundle_root)},
            run_cmd=_run_cmd,
            is_file=lambda p: p in (eng_bin, eng_dir / "libcublas.so.13", eng_dir / "libcudart.so.13"),
            read_bytes=lambda p: elf_both if p == eng_bin else None,
        )
        rep_f = run_doctor(env=env_full)
        self.assertTrue(rep_f.ok)
        gpu_f = {c.name: c for c in rep_f.checks}["gpu"]
        self.assertEqual(gpu_f.status, "ok")
        self.assertEqual(gpu_f.details["nvidia"]["missing_cuda_libs"], [])

    def test_seek_stream_avoids_full_read_bytes_and_preserves_pe_imports_on_bad_delay_load(self) -> None:
        # 1. [HIGH #1] Real on-disk >4 MiB ELF binary uses bounded seek I/O without ever calling Path.read_bytes()
        with tempfile.TemporaryDirectory(prefix="ps-doc-seek-") as td:
            eng_dir = Path(td)
            eng_bin = eng_dir / "strata-poly"
            big_elf = _build_elf64_needed(["libc.so.6", "libcuda.so.1", "libcublas.so.13"]) + (b"\x00" * (4 * 1024 * 1024))
            eng_bin.write_bytes(big_elf)

            def _run_cmd(cmd, timeout=5.0):
                if cmd[0] == "nvidia-smi":
                    return 0, "NVIDIA RTX 4090, 24564, 580.65.06\n", ""
                if cmd == ["ldconfig", "-p"]:
                    return 0, "libcublas.so.12\nlibatomic.so.1\nlibgomp.so.1\nlibstdc++.so.6\n", ""
                return 1, "", ""

            # Use default _default_read_bytes + real filesystem probes for eng_bin; forbid Path.read_bytes()
            env_real = _make_base_env(
                search_roots=[eng_dir],
                run_cmd=_run_cmd,
                read_bytes=doctor_mod._default_read_bytes,
                is_file=lambda p: p.is_file(),
                path_exists=lambda p: p.exists(),
                glob_paths=lambda base, pat: sorted(base.glob(pat)) if base.is_dir() else [],
            )
            with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("must not read whole binary")):
                rep = run_doctor(env=env_real)
            self.assertFalse(rep.ok)
            gpu = {c.name: c for c in rep.checks}["gpu"]
            self.assertEqual(gpu.status, "fail")
            self.assertEqual(gpu.details["nvidia"]["cublas_required"], "libcublas.so.13")

        # 2. [HIGH #1] PE with broken delay-load RVA MUST NOT drop already-parsed main Import Table
        pe_bad_delay = bytearray(_build_pe64_imports(["KERNEL32.dll", "cublas64_13.dll"]))
        struct.pack_into("<II", pe_bad_delay, 0x58 + 112 + 13 * 8, 0x99990000, 32)
        imps = doctor_mod._pe_imports_from_bytes(bytes(pe_bad_delay))
        self.assertIn("cublas64_13.dll", imps)

    def test_build_json_abs_lib_dirs_backend_filter_and_minor_cuda_versions(self) -> None:
        # 1. [MEDIUM #7] BUILD.json with absolute lib_dirs finds /opt/cuda-13.1/lib64 directly (not joined onto eng_dir)
        eng_dir = Path("/opt/polystrata/current/engine")
        eng_bin = eng_dir / "strata-poly"
        bj_path = eng_dir / "BUILD.json"
        elf_cu13 = _build_elf64_needed(["libc.so.6", "libcublas.so.13"])

        def _run_cu12(cmd, timeout=5.0):
            if cmd[0] == "nvidia-smi":
                return 0, "NVIDIA RTX 4090, 24564, 580.65.06\n", ""
            if cmd == ["ldconfig", "-p"]:
                return 0, "libcublas.so.12\nlibatomic.so.1\nlibgomp.so.1\nlibstdc++.so.6\n", ""
            return 1, "", ""

        abs_cublas = Path("/opt/cuda-13.1/lib64/libcublas.so.13")
        env_abs = _make_base_env(
            search_roots=[eng_dir],
            run_cmd=_run_cu12,
            is_file=lambda p: p in (eng_bin, bj_path, abs_cublas),
            read_text=lambda p: '{"backend": "cuda", "lib_dirs": ["/opt/cuda-13.1/lib64"]}' if p == bj_path else None,
            read_bytes=lambda p: elf_cu13 if p == eng_bin else None,
        )
        rep_abs = run_doctor(env=env_abs)
        self.assertTrue(rep_abs.ok)
        self.assertTrue({c.name: c for c in rep_abs.checks}["gpu"].details["nvidia"]["cublas_found"])

        # 2. [MEDIUM #7] BUILD.json with non-cuda backend (e.g. "hip") ignores stale "cuda" fallback key
        env_hip_bj = _make_base_env(
            search_roots=[eng_dir],
            run_cmd=_run_cu12,
            is_file=lambda p: p in (eng_bin, bj_path),
            read_text=lambda p: '{"backend": "hip", "cuda": "13.0"}' if p == bj_path else None,
            read_bytes=lambda p: b"not-an-elf",
        )
        rep_hip_bj = run_doctor(env=env_hip_bj)
        gpu_hip_bj = {c.name: c for c in rep_hip_bj.checks}["gpu"]
        self.assertIsNone(gpu_hip_bj.details["nvidia"]["cublas_required"])
        self.assertTrue(rep_hip_bj.ok)

        # 3. [MEDIUM #7] Linux /usr/local/cuda-13.1/lib64 glob and Windows CUDA_PATH_V13_1 env var both detected
        lin_minor_cublas = Path("/usr/local/cuda-13.1/lib64/libcublas.so.13")
        env_lin_minor = _make_base_env(
            search_roots=[eng_dir],
            run_cmd=_run_cu12,
            is_file=lambda p: p in (eng_bin, lin_minor_cublas),
            read_bytes=lambda p: elf_cu13 if p == eng_bin else None,
            glob_paths=lambda base, pat: (
                [Path("/usr/local/cuda-13.1")] if base == Path("/usr/local") and pat == "cuda-13*" else []
            ),
        )
        rep_lm = run_doctor(env=env_lin_minor)
        self.assertTrue(rep_lm.ok)
        self.assertTrue({c.name: c for c in rep_lm.checks}["gpu"].details["nvidia"]["cublas_found"])

        win_eng = Path("/win/engine/strata-poly.exe")
        pe_cu13 = _build_pe64_imports(["KERNEL32.dll", "cublas64_13.dll"])
        env_win_minor = _make_base_env(
            os_name=lambda: "Windows",
            os_release=lambda: "11",
            machine=lambda: "AMD64",
            search_roots=[win_eng.parent],
            environ={"CUDA_PATH_V13_1": "/cuda13_1"},
            run_cmd=lambda cmd, timeout=5.0: (
                (0, "NVIDIA RTX 4090, 24564, 580.88\n", "") if cmd[0] == "nvidia-smi" else (1, "", "")
            ),
            is_file=lambda p: p in (win_eng, Path("/cuda13_1/bin/x64/cublas64_13.dll")),
            read_bytes=lambda p: pe_cu13 if p == win_eng else None,
        )
        rep_wm = run_doctor(env=env_win_minor)
        self.assertTrue(rep_wm.ok)
        self.assertTrue({c.name: c for c in rep_wm.checks}["gpu"].details["nvidia"]["cublas_found"])

        # 4. _resolve_build_lib_dirs preserves POSIX /abs and Windows C:\abs paths while containing relative paths
        resolved_ldirs = doctor_mod._resolve_build_lib_dirs(
            Path("/opt/polystrata/current/engine"),
            ["/opt/cuda-13.1/lib64", r"C:\CUDA\v13.1\bin\x64", "rocm/bin", "../escape"],
        )
        self.assertEqual(
            resolved_ldirs,
            [
                Path("/opt/cuda-13.1/lib64"),
                Path(r"C:\CUDA\v13.1\bin\x64"),
                Path("/opt/polystrata/current/engine/rocm/bin"),
            ],
        )


if __name__ == "__main__":
    unittest.main()

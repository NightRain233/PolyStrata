"""Cross-platform unit tests for `polystrata doctor`."""
from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

TERMINAL_DIR = Path(__file__).resolve().parents[2]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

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


if __name__ == "__main__":
    unittest.main()

"""#3219: sycl/tools/build.sh stops before the long compile when this image's ocloc is the one that crashes on the Battlemage int8 kernels,
and I8_ESIMD=OFF reaches cmake. A fake ocloc and a fake cmake stand in for the oneAPI image; skipped without bash."""
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_SH = ROOT.parent / "engine" / "sycl" / "tools" / "build.sh"


def _find_working_bash():
    candidates = []
    if os.name == "nt":
        for p in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"):
            if Path(p).is_file():
                candidates.append(p)
    found = shutil.which("bash")
    if found and found not in candidates:
        candidates.append(found)
    for cand in candidates:
        try:
            r = subprocess.run([cand, "-c", "exit 0"], capture_output=True, timeout=10)
            if r.returncode == 0:
                return cand
        except (OSError, subprocess.SubprocessError):
            continue
    return None


BASH = _find_working_bash()


@unittest.skipUnless(BASH, "needs working bash")
class BuildGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.bin = Path(self.tmp.name) / "bin"
        self.bin.mkdir()
        self.log = Path(self.tmp.name) / "cmake.log"
        (self.bin / "cmake").write_text('#!/bin/sh\necho "cmake $*" >> "%s"\nexit 0\n' % self.log.as_posix(), encoding="utf-8", newline="\n")
        self.build = Path(self.tmp.name) / "b"

    def tearDown(self):
        self.tmp.cleanup()

    def ocloc(self, version):
        path = self.bin / "ocloc"
        path.write_text('#!/bin/sh\necho "Intel(R) Compute Runtime ocloc %s"\n' % version, encoding="utf-8", newline="\n")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
        (self.bin / "cmake").chmod(0o755)

    def run_build(self, **env):
        (self.bin / "cmake").chmod(0o755)
        merged = dict(os.environ, PATH=self.bin.as_posix() + os.pathsep + os.environ["PATH"], REPO=ROOT.as_posix(),
                      BUILD_DIR=self.build.as_posix())
        for key in ("AOT", "I8_ESIMD", "ALLOW_BAD_OCLOC"):
            merged.pop(key, None)
        merged.update(env)
        return subprocess.run(
            [BASH, BUILD_SH.as_posix(), "strata"],
            env=merged,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )

    def test_known_bad_ocloc_stops_a_battlemage_aot_build(self):
        self.ocloc("26.22.38646.4")
        r = self.run_build(AOT="bmg-g31")
        self.assertEqual(r.returncode, 2, r.stderr)
        for word in ("26.22.38646.4", "docker build --pull", "I8_ESIMD=OFF", "ALLOW_BAD_OCLOC=1"):
            self.assertIn(word, r.stderr)
        self.assertFalse(self.log.exists(), "cmake never started")

    def test_other_versions_other_devices_and_the_switches_go_on(self):
        self.ocloc("26.31.39395.14")
        r = self.run_build(AOT="bmg-g31")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("-DSTRATA_SYCL_I8_ESIMD=AUTO", self.log.read_text(encoding="utf-8"))
        self.log.unlink()
        self.ocloc("26.22.38646.4")
        self.assertEqual(self.run_build(AOT="acm-g10").returncode, 0)              # not a Battlemage build
        self.assertEqual(self.run_build().returncode, 0)                           # the JIT build
        self.assertEqual(self.run_build(AOT="bmg-g31", ALLOW_BAD_OCLOC="1").returncode, 0)
        self.log.unlink()
        r = self.run_build(AOT="bmg-g31", I8_ESIMD="OFF")                          # the workaround: stubs, no check needed
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("-DSTRATA_SYCL_I8_ESIMD=OFF", self.log.read_text(encoding="utf-8"))

    def test_the_cmake_switch_is_declared(self):
        text = (ROOT.parent / "engine" / "sycl" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('set(STRATA_SYCL_I8_ESIMD "AUTO" CACHE STRING', text)
        self.assertIn("add_compile_definitions(STRATA_I8_NO_ESIMD=1)", text)


class PolySyclAlchemistGuard(unittest.TestCase):
    """#775: strata-poly SYCL isolates Xe2-only SPIR-V extensions per kernel and gates them on hardware capability."""

    def test_per_kernel_device_code_split_on_compile_and_link(self):
        cmake = (ROOT.parent / "engine" / "sycl" / "cmake" / "strata_poly_sycl.cmake").read_text(encoding="utf-8")
        self.assertIn("set(_poly_sycl_flags -fsycl -fsycl-device-code-split=per_kernel)", cmake)
        self.assertIn("set(_poly_sycl_link -fsycl -fsycl-device-code-split=per_kernel -fsycl-targets=spir64_gen,spir64", cmake)
        self.assertIn("set(_poly_sycl_link -fsycl -fsycl-device-code-split=per_kernel)", cmake)

    def test_every_2d_block_load_file_checks_xe2_capability(self):
        poly_sycl_dir = ROOT.parent / "engine" / "sycl" / "src" / "poly"
        checked = []
        for cpp in sorted(poly_sycl_dir.glob("*.cpp")):
            text = cpp.read_text(encoding="utf-8")
            if "__spirv_Subgroup2DBlockLoad" in text:
                checked.append(cpp.name)
                self.assertIn('#include "xe.hpp"', text, f"{cpp.name} must include xe.hpp")
                has_gate = any(
                    sym in text
                    for sym in ("has_2d_block_io", "xe2_2d_block_supported", "resolve_default_on_xe2", "resolve_opt_in_xe2")
                )
                self.assertTrue(has_gate, f"{cpp.name} uses 2D block loads without an Xe2 capability gate")
        self.assertGreaterEqual(len(checked), 4, f"expected >=4 SYCL 2D-block files, saw {checked}")

    def test_xe_capability_probe_caches_and_handles_ptl(self):
        xe_hpp = (ROOT.parent / "engine" / "sycl" / "src" / "poly" / "xe.hpp").read_text(encoding="utf-8")
        self.assertIn("intel_gpu_ptl_h", xe_hpp)
        self.assertIn("intel_gpu_ptl_u", xe_hpp)
        self.assertIn("thread_local std::optional<sycl::device>", xe_hpp)
        self.assertIn("static const int override_gen", xe_hpp)


if __name__ == "__main__":
    unittest.main()

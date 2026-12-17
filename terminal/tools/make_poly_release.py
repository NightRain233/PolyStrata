"""The ready-made strata-poly for Windows: strata-poly.exe and the image encoder strata-vision.exe, built for other
PCs (STRATA_PORTABLE: the CPU code for AVX2, the MSVC runtime linked in) and for every card from RTX 20 to RTX 50
with CUDA 13.0, the version of the CUDA libraries setup.py installs from pip.  They are zipped with a BUILD.json under
the name setup.py asks the latest release for (poly_asset()), which carries the source_hash() of their source.  The
same definitions as setup's own build (build_engine_poly()): no llama.cpp unless STRATA_GGML_DIR names one.

Run it from terminal\\ on a clean checkout of the commit the release is made from, with setup's Python:

    .venv\\Scripts\\python.exe tools\\make_poly_release.py OUT_DIR [--reuse-build]

and upload OUT_DIR\\strata-poly-windows-x64-<source>.zip to that release.  setup.py checks the download against the
SHA-256 GitHub publishes for the asset.  By default build-poly is wiped before compiling so a release zip never links
stale incremental objects from an earlier header layout (#439, #448, #492); pass --reuse-build for fingerprint-checked
incremental iteration, or --reuse-engine-from / --reuse-vision-from to reuse verified zero-diff release binaries."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Mapping, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
for _p in (str(ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import poly_build_cache as pbc  # noqa: E402
import setup  # noqa: E402

ARCHS = [75, 80, 86, 89, 120]   # RTX 20, A100 and A-series, RTX 30, RTX 40, RTX 50


def prepare_poly_build_dir(poly: Path, reuse_build: bool) -> None:
    """Clean build-poly by default before a release build so stale incremental objects cannot be linked."""
    if not reuse_build and poly.exists():
        shutil.rmtree(poly)
    poly.mkdir(parents=True, exist_ok=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path, help="output directory for build folders and release zip")
    ap.add_argument("--clean", action="store_true",
                    help="force wipe build folders before compiling (overrides --reuse-build)")
    ap.add_argument("--reuse-build", action="store_true",
                    help="reuse existing build folders when the build fingerprint strictly matches")
    ap.add_argument("--minimal-upstream", action=argparse.BooleanOptionalAction, default=True,
                    help="build strata-poly against minimal upstream kernels (default: on)")
    ap.add_argument("--jobs", type=int, default=None,
                    help="Ninja parallel build jobs (-j); defaults to logical CPU count")
    ap.add_argument("--nvcc-threads", type=int, default=None,
                    help="nvcc --threads=N for multi-arch CUDA targets (0 disables; default: auto)")
    ap.add_argument("--gpu-job-pool", type=int, default=None,
                    help="Ninja compile job pool size for heavy GPU targets (0 disables; default: auto)")
    ap.add_argument("--compiler-launcher", default=None,
                    help="compiler cache launcher: auto|none|ccache|sccache|<path> (default: env or auto)")
    ap.add_argument("--msvc-z7", action=argparse.BooleanOptionalAction, default=None,
                    help="use /Z7 embedded debug info instead of /Zi on MSVC Release (default: auto when launcher active)")
    ap.add_argument("--reuse-engine-from", type=Path, default=None,
                    help="zip/tar.gz/dir from a prior release to reuse strata-poly.exe if source hash & metadata match")
    ap.add_argument("--reuse-vision-from", type=Path, default=None,
                    help="zip/tar.gz/dir from a prior release to reuse strata-vision.exe if vision hash & metadata match")
    ap.add_argument("--reuse-strict", action="store_true",
                    help="fail instead of falling back to compiling when --reuse-*-from does not match")
    return ap.parse_args(argv)


def resolve_msvc_z7(flag: bool | None, *, is_windows: bool, launcher: str | None) -> bool:
    if flag is not None:
        return bool(flag)
    return bool(is_windows and launcher is not None)


def build_engine_cmake_defs(
    nvcc: Path,
    *,
    archs: Sequence[int] = ARCHS,
    minimal_upstream: bool = True,
    nvcc_threads: int = 0,
    gpu_job_pool: int = 0,
    launcher_defs: Sequence[str] = (),
    msvc_z7: bool = False,
    ggml_defs: Sequence[str] | None = None,
) -> list[str]:
    extra_ggml = list(setup.ggml_defs(setup.llama_override())) if ggml_defs is None else list(ggml_defs)
    defs = [
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        *extra_ggml,
        "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(f"{a}-real" for a in archs),
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        *setup.toolkit_root_defs(nvcc),
        "-DSTRATA_PORTABLE=ON",
    ]
    if minimal_upstream:
        defs.append("-DSTRATA_POLY_MINIMAL_UPSTREAM=ON")
    if nvcc_threads > 0:
        defs.append(f"-DSTRATA_POLY_NVCC_THREADS={nvcc_threads}")
    if gpu_job_pool > 0:
        defs.append(f"-DSTRATA_POLY_GPU_JOB_POOL={gpu_job_pool}")
    if msvc_z7:
        defs.append("-DSTRATA_POLY_MSVC_Z7=ON")
    defs.extend(launcher_defs)
    return defs


def build_vision_cmake_defs(
    nvcc: Path,
    *,
    archs: Sequence[int] = ARCHS,
    launcher_defs: Sequence[str] = (),
) -> list[str]:
    defs = [
        "-DSTRATA_VISION_CUDA=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(f"{a}-real" for a in archs),
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        *setup.toolkit_root_defs(nvcc),
        "-DSTRATA_PORTABLE=ON",
    ]
    defs.extend(launcher_defs)
    return defs


def smoke_env(
    nvcc: Path,
    *,
    base_env: Mapping[str, str] | None = None,
    runtime_dirs: Sequence[Path] | None = None,
) -> dict[str, str]:
    """Return environment with CUDA 13 runtime DLL directories prepended to PATH for smoke checks."""
    env = dict(os.environ if base_env is None else base_env)
    dirs = list(pbc.discover_windows_cuda_runtime_dirs(nvcc, env=env) if runtime_dirs is None else runtime_dirs)
    if not dirs:
        return env
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    existing = env.get(path_key, "")
    existing_parts = [p for p in existing.split(os.pathsep) if p]
    seen = {os.path.normcase(os.path.normpath(p)) for p in existing_parts}
    prepend: list[str] = []
    for d in dirs:
        ds = str(d)
        key = os.path.normcase(os.path.normpath(ds))
        if key not in seen:
            seen.add(key)
            prepend.append(ds)
    if prepend:
        env[path_key] = os.pathsep.join([*prepend, *existing_parts])
    return env


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not setup.WIN:
        sys.exit(__doc__)
    out = args.out_dir.resolve()
    # the hash covers every file under these paths (source_hash(): tools/ under terminal\, the rest under the engine's
    # tree), so a file git does not have would name a source no clone has
    parts = [str((ROOT if p.startswith("tools/") else setup.engine_src()) / p) for p in (*setup.ENGINE_SOURCES, *setup.VISION_SOURCES)]
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--ignored", "--", *parts],
                           capture_output=True, text=True).stdout
    if dirty.strip():
        sys.exit("the engine sources are not those of a commit:\n" + dirty)
    nvcc, cuda_v = setup.find_nvcc()
    if cuda_v != (13, 0):
        sys.exit(f"CUDA 13.0's nvcc is needed (pip's libraries are 13.0); found {cuda_v}")

    jobs, nvcc_threads, gpu_job_pool = pbc.resolve_build_parallelism(
        os.cpu_count(),
        backend="cuda",
        arch_count=len(ARCHS),
        jobs=args.jobs,
        gpu_threads=args.nvcc_threads,
        gpu_job_pool=args.gpu_job_pool,
    )
    launcher, launcher_defs = pbc.resolve_compiler_launcher(args.compiler_launcher, backend="cuda")
    if pbc.is_sccache_launcher(launcher):
        print("  compiler launcher: sccache (C/C++ only; CUDA launcher skipped per #6172)")
    elif launcher:
        print(f"  compiler launcher: {launcher}")
    use_z7 = resolve_msvc_z7(args.msvc_z7, is_windows=setup.WIN, launcher=launcher)

    src = setup.source_hash(setup.ENGINE_SOURCES)
    vsrc = setup.source_hash(setup.VISION_SOURCES)
    cuda_str = f"{cuda_v[0]}.{cuda_v[1]}"
    poly, vis = out / "build-poly", out / "build-vision"   # GBs of CUDA objects for five cards: on OUT_DIR's disk
    reused_engine_exe = out / "reused-poly" / setup.POLY_EXE
    reused_vision_exe = out / "reused-vision" / setup.VEXE

    engine_reused = False
    if args.reuse_engine_from is not None:
        engine_reused, reason = pbc.try_reuse_binary(
            args.reuse_engine_from,
            kind="engine",
            binary_name=setup.POLY_EXE,
            expected_src=src,
            expected_platform="windows-x64",
            expected_backend="cuda",
            expected_archs=ARCHS,
            expected_toolkit=cuda_str,
            expected_portable=True,
            dest=reused_engine_exe,
            strict=args.reuse_strict,
        )
        print(f"  [engine reuse] {'OK' if engine_reused else 'MISS'}: {reason}")

    vision_reused = False
    if args.reuse_vision_from is not None:
        vision_reused, reason = pbc.try_reuse_binary(
            args.reuse_vision_from,
            kind="vision",
            binary_name=setup.VEXE,
            expected_src=vsrc,
            expected_platform="windows-x64",
            expected_backend="cuda",
            expected_archs=ARCHS,
            expected_toolkit=cuda_str,
            expected_portable=True,
            dest=reused_vision_exe,
            strict=args.reuse_strict,
        )
        print(f"  [vision reuse] {'OK' if vision_reused else 'MISS'}: {reason}")

    engine_exe = reused_engine_exe if engine_reused else poly / setup.POLY_EXE
    vision_exe = reused_vision_exe if vision_reused else vis / "bin" / setup.VEXE

    vcvars = setup.find_vcvars(cuda_v) if (not engine_reused or not vision_reused) else None
    reuse_build = bool(args.reuse_build and not args.clean)
    compiler_id = f"nvcc-{cuda_str}:{nvcc}|vcvars:{vcvars}"

    if not engine_reused:
        engine_defs = build_engine_cmake_defs(
            nvcc,
            archs=ARCHS,
            minimal_upstream=args.minimal_upstream,
            nvcc_threads=nvcc_threads,
            gpu_job_pool=gpu_job_pool,
            launcher_defs=launcher_defs,
            msvc_z7=use_z7,
        )
        engine_fp = pbc.build_fingerprint(
            target="strata-poly",
            platform_name="windows-x64",
            backend="cuda",
            archs=ARCHS,
            compiler_id=compiler_id,
            cmake_defs=engine_defs,
            launcher=launcher,
            msvc_z7=use_z7,
        )
        reused_dir, dir_reason = pbc.prepare_fingerprinted_build_dir(
            poly, engine_fp, clean=args.clean, reuse_build=reuse_build
        )
        print(f"  [build-poly] {'reusing' if reused_dir else 'fresh'}: {dir_reason}")
        setup.cmake_build(setup.engine_src(), poly, "strata-poly", engine_defs, vcvars, poly / "build.bat", jobs=jobs)
        pbc.mark_build_fingerprint(poly, engine_fp, "built")

    if not vision_reused:
        vision_defs = build_vision_cmake_defs(nvcc, archs=ARCHS, launcher_defs=launcher_defs)
        vision_fp = pbc.build_fingerprint(
            target="strata-vision",
            platform_name="windows-x64",
            backend="cuda",
            archs=ARCHS,
            compiler_id=compiler_id,
            cmake_defs=vision_defs,
            launcher=launcher,
            msvc_z7=False,
        )
        reused_vdir, vdir_reason = pbc.prepare_fingerprinted_build_dir(
            vis, vision_fp, clean=args.clean, reuse_build=reuse_build
        )
        print(f"  [build-vision] {'reusing' if reused_vdir else 'fresh'}: {vdir_reason}")
        setup.cmake_build(ROOT / "tools" / "vision", vis, "strata-vision", vision_defs, vcvars, vis / "build.bat", jobs=jobs)
        pbc.mark_build_fingerprint(vis, vision_fp, "built")

    # Sanity-check that the built (or reused) binary launches cleanly before packaging (strata-poly --help exits 2).
    chk = subprocess.run([str(engine_exe), "--help"], capture_output=True, text=True, env=smoke_env(nvcc))
    if chk.returncode not in (0, 2):
        sys.exit(f"{engine_exe} --help failed (exit {chk.returncode}):\n{chk.stderr}")

    meta = {"source": "release", "version": setup.source_version(), "archs": ARCHS, "cuda": cuda_str,
            "src": src, "vision": "gpu", "vision_src": vsrc}
    out.mkdir(parents=True, exist_ok=True)
    z = out / setup.poly_asset()
    prof = ROOT / "data" / "profiles" / "qwen4exp-40x256.prof"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.write(engine_exe, setup.POLY_EXE)
        f.write(vision_exe, setup.VEXE)
        if prof.is_file():
            f.write(prof, "profiles/qwen4exp-40x256.prof")
        f.writestr("BUILD.json", json.dumps(meta, indent=1))
    print(f"{z}\n  {z.stat().st_size:,} bytes, sha256 {hashlib.sha256(z.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

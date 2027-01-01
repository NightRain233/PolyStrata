# Strata packaging: targets, recipes and locks

This page is for developers who build the Terminal archive and the engine packages. To install Strata, use
[docs/INSTALL.md](../../docs/INSTALL.md). It describes the current release (Terminal 0.2.20, Control 0.1.66, engines 0.1.66).
How packages are signed and published is in [UPDATES.md](UPDATES.md), and the package format is in [ENGINE-COMPONENT.md](ENGINE-COMPONENT.md).

Release assets show what was published; the platform guides and retained reports show what was tested. A published package does not
qualify every GPU, model or feature on its platform.

## Quick start

| I want to | See |
| --- | --- |
| Build an engine package | [ENGINE-COMPONENT.md](ENGINE-COMPONENT.md#building-a-package) |
| Build the Terminal archive | [The Terminal archive](#the-terminal-archive) |
| Build self-contained PolyStrata release bundles & manifest | [PolyStrata release bundles and manifest](#polystrata-release-bundles-and-manifest) |
| Publish a PolyStrata distribution release (Pre-release → macOS sign/notarize → Publish → Homebrew) | [RELEASE_RUNBOOK.md](RELEASE_RUNBOOK.md) |
| Sign and publish a release | [UPDATES.md](UPDATES.md#releasing) |
| Test an update against a local feed | [UPDATES.md](UPDATES.md#testing-locally) |

## The target matrix

Each row is an OS, CPU ABI and backend. A row is `qualified` only after the acceptance checklist
([below](#what-a-platform-must-produce-before-it-is-qualified)) has run on it.

| Target | Engine package recipe | Status |
| --- | --- | --- |
| `macos-arm64-metal` | Metal `strata`, bundled with `strata-vision` (`packaging/build_vision_mac.sh`) | Built. Inference measurements are in [MAC.md](../../docs/MAC.md). Signing: `packaging/mac/sign-and-notarize.sh` ([mac/README.md](mac/README.md)). |
| `darwin-arm64` Terminal | a self-contained `.tar.gz` (any engine) | Built and verified. Runs from a moved directory with no system Python. |
| `windows-x86_64-cuda` | `cuda13` and `cuda12` | Built and tested with a real model on a Windows PC with an NVIDIA card. |
| `windows-x86_64-hip` | `tools/hip/build_windows.bat` | Published. Strix Halo inference is recorded in [STRIX_HALO.md](../../docs/STRIX_HALO.md). This does not qualify every discrete Radeon card ([AMD_HIP.md](../../docs/AMD_HIP.md)). |
| `linux-x86_64-cuda` | `packaging/build_cuda_linux.sh`, built in a glibc 2.35 chroot | `cuda13` built and tested on RTX 3060 and RTX A4000 (a real model, a picture). `cuda12` built. |
| `linux-x86_64-hip` | `packaging/build_hip_linux.sh` | `rx9070` (gfx1200 / gfx1201) built and tested on a Radeon AI PRO R9700. `rx7900` (gfx1100 / 1101 / 1102) built, not run on an RX 7000 card. `rx6000` (gfx1030 / 1031) built, not tested on a real RX 6000 card. |
| `linux-aarch64-cuda` | `packaging/build_cuda_linux_aarch64.sh`, built on the DGX Spark (`cuda13`, `sm_121`) | The engine package and the Terminal archive built and tested on one DGX Spark ([DGX_SPARK_LINUX.md](../../docs/DGX_SPARK_LINUX.md)). Not tried on any other arm64 machine. |
| `linux-x86_64-sycl` | `packaging/build_sycl_linux.sh` (one JIT package for Alchemist and Battlemage) | Engine package built and tested on an Arc A750. Battlemage is supported and untested by us. |
| `windows-x86_64-sycl` | none | Gated. No native Windows SYCL path exists upstream. |
| `macos-x86_64-*` | none | Unsupported. The macOS engine is Apple Silicon only. |

The Python contracts, the owner transport, the checks and the engine build recipes are portable.

## The engine package at run time

Engines live in the per-user component folder, after the package is checked against its manifest
(`%LOCALAPPDATA%\Strata\components`, `$XDG_DATA_HOME/strata/components`, or `STRATA_COMPONENTS_DIR`), where Control finds any
engine that `strata update` installed:

    components/engine/<version>-<platform>-<backend>[-<variant>]/
        engine-component.json     the manifest (see ENGINE-COMPONENT.md)
        strata[.exe]  *.dll | *.so   the binary and the GPU runtime libraries beside it

A run config names it as `"exe": "component:strata-engine"`. At start, `strata_control/engine_component.py` picks the package for this PC
(platform, then the backend its GPU needs, found with nvidia-smi, rocminfo or sycl-ls, or `STRATA_ENGINE_BACKEND`), checks every
file's size and SHA-256 and puts the package folder first on the library path. A mismatch is `EngineIntegrityError` and nothing starts.

When no package matches, `strata serve` ends with exit 5 and "No engine for this PC was found". It never fetches. Before that point
everything is a warning: `strata launch` says it could not find an engine, asks whether to go on, downloads the model and ends with
the next step (exit 0, nothing started). `packaging/package_engine.py` makes a local package from a build folder.

**No acquisition at run time.** `STRATA_NO_ACQUIRE=1` makes `strata_control/acquisition.py` refuse pip, downloads and compiles.
Models the user chooses to download are a separate, explicit action.

## The Terminal archive

The Terminal bundles a private Python and its dependencies for `windows-x86_64`, `linux-x86_64`, `linux-aarch64` (DGX Spark) and `darwin-arm64`
(`package_terminal.py --target ...`, built on the target OS).

- The interpreter is python-build-standalone CPython 3.12.15, digest-checked at build time.
- Packages come from `packaging/locks/runtime-<target>-cp312.txt` and are installed with
  `pip install --require-hashes --no-deps --only-binary=:all:` at build time only. `lock_wheels.py` makes the lock; review its diff when a pin changes.
- Wrappers: `bin/strata.cmd` and `bin/strata-direct.ps1` on Windows (never a `strata.ps1`: PowerShell would run it before `strata.cmd`, and the default execution policy refuses it), `bin/strata` on POSIX. `START-HERE.bat`, `SETUP.bat`, `UPDATE.bat`, `setup.sh`
  and `update.sh` use a `python/` folder beside them when there is one.
- `smoke_terminal.py <archive>` extracts an archive into a clean environment (a path with a space, a PATH with no Python) and runs
  `--version`, `doctor`, `profile list`, `install` and `serve --engine mock`.
- Check each archive's `BUNDLE.json` and lock digests. An old archive is not upgraded when the source lock changes.

## What a platform must produce before it is qualified

1. The owner transport works: one owner per installation, a second client attaches, a stale owner can be recovered, and no client can stop a process it does not own.
2. Real inference on a supported pack, with the engine build hash and the model hashes recorded.
3. A qualification run on that platform, with raw evidence kept. The Mac-first run in October 2026 is the earlier example: [history/docs/work/QUALIFICATION-KIT.md](../../docs/history/docs/work/QUALIFICATION-KIT.md).

## Release checks and gaps

- CI covers scripts, Terminal checks, Metal builds and Docker images ([.github/workflows](../../.github/workflows)). It does not replace native
  packaging, signing or real-GPU acceptance on every target. Some recipes still run by hand.
- Signing needs the owner's credentials, which are never in this tree. The feed and every engine package are signed with the feed key
  (`feed_tool.py`, [UPDATES.md](UPDATES.md)). The Mac Terminal archive and Mac engine packages are signed and notarised on a Mac that
  holds the Developer ID certificate.
- Check the licenses and provenance of bundled fonts and assets when packaging. The early D05 checklist lacked redistribution evidence;
  treat that as an open checklist finding, not an audit of every release asset.

## History / older measurements

- **Repository size:** the desktop app's build output and its Node sidecar were briefly committed, which left about 324 MB in the git
  object store. History was not rewritten.
- **Mac packaging tests:** the first DMG self-test (8/8) and the engine's 17 kernel-parity suites ran on an Apple M4 GPU in a 16 GiB Mac, with service stand-ins for signing.
  Later inference measurements on larger Macs are in [MAC.md](../../docs/MAC.md).
- **Intel Arc:** official since 0.1.40.2. The 2026-10 B70 tests used the source build, not the engine package. `sycl/setup_intel.py` (Docker) remains the source-build route.

### Windows AMD HIP incremental engine archive

The Windows HIP release builder takes the last published full ZIPs in a separate directory:

```powershell
python terminal/tools/make_poly_hip_release.py dist --delta-from previous-release
```

For full ZIPs already built, add `--delta-only` to run this packaging step on any OS. The output directory must
hold one target full ZIP per GPU family. Use `--families rdna4,rdna3` to work on a subset.

The builder emits `.from-<source>.delta.zip` companions next to each full ZIP when the family and architectures
match and every file except `strata-poly.exe` and `BUILD.json` is identical. It leaves the full ZIP available
for new installs, older bases, runtime changes, or a failed delta. Attach the full ZIPs and the listed companions
to the same GitHub release. Setup selects the companion for the installed source from GitHub's asset list and
verifies its published size and SHA-256.

For an offline rehearsal, serve the output directory over loopback HTTP (or point `STRATA_POLY_PREBUILT_URL` at
the local directory). The builder's `release-assets.json` provides the same asset name, size, and checksum fields
as GitHub. That file is for local rehearsal. GitHub releases use GitHub's own metadata. The builder does not upload
or publish any files.

## PolyStrata release bundles and manifest

`tools/packaging/package_polystrata_bundle.py` builds and verifies the self-contained release archives consumed by
`polystrata-install.sh` (Linux and macOS) and `polystrata-install.ps1` (Windows). All four platforms share the same
bundle layout (`bin/`, `engine/`, `terminal/`, `share/completions/`, optional `python/`, `VERSION`, `BUILD.json`,
`LICENSE`) and filter local compiled/cache leftovers (`*.so`, `*.pyd`, `*.dylib`, `*.dll`, `*.o`, `*.a`,
`__pycache__`, `.pytest_cache`, `*.egg-info`) out of `terminal/` without touching bundled `python/` or `engine/`
libraries.

Build one bundle per platform (pass `--python-runtime <dir-or-archive>` to embed a local CPython runtime, or
`--skip-python` to fall back to system Python 3.10+ on the target host):

```bash
# Linux x86_64 -> dist/polystrata-linux-x86_64.tar.gz (+ .sha256)
python3 tools/packaging/package_polystrata_bundle.py \
  --platform linux-x86_64 --engine-dir /path/to/linux-x86_64-engine --out dist --no-manifest

# Linux aarch64 (GB10 / Grace / ARM64) -> dist/polystrata-linux-aarch64.tar.gz (+ .sha256)
python3 tools/packaging/package_polystrata_bundle.py \
  --platform linux-aarch64 --engine-dir /path/to/linux-aarch64-engine --out dist --no-manifest

# Windows x86_64 -> dist/polystrata-windows-x86_64.zip (+ .sha256)
python3 tools/packaging/package_polystrata_bundle.py \
  --platform windows-x86_64 --engine-dir /path/to/windows-x86_64-engine --out dist --no-manifest

# macOS arm64 -> dist/polystrata-macos-arm64.tar.gz (+ .sha256)
python3 tools/packaging/package_polystrata_bundle.py \
  --platform macos-arm64 --engine-dir /path/to/macos-arm64-engine --out dist --no-manifest
```

Verify any built bundle archive directly without unpacking:

```bash
python3 tools/packaging/package_polystrata_bundle.py --verify dist/polystrata-linux-x86_64.tar.gz
python3 tools/packaging/package_polystrata_bundle.py --verify dist/polystrata-windows-x86_64.zip
```

Generate the unified `polystrata-manifest.txt` and `SHA256SUMS.txt` across all built bundles in `dist/` (works on
partial or full platform sets; add `--require-all` to enforce all four platforms):

```bash
python3 tools/packaging/generate_polystrata_manifest.py --dir dist --version 0.2.20
```

Re-running `generate_polystrata_manifest.py` over the same directory is idempotent: it ignores existing `.sha256`
sidecars, `polystrata-manifest.txt`, `SHA256SUMS.txt`, and installer scripts, and rejects unknown or duplicate
platform archives. The emitted files match `polystrata-install.sh`, `polystrata-install.ps1`,
`.github/workflows/sign-macos-polystrata.yml`, and `.github/workflows/homebrew-tap.yml`.

### Release acceptance and release notes

`tools/packaging/release_accept.py` is a zero-dependency Python CLI for isolated release verification and release notes
generation on macOS, Linux, and Windows. It reuses `tools/packaging/binary_deps.py` and runs checks in a stripped stock
OS environment (no `STRATA_*`, `POLYSTRATA_*`, `CUDA_*`, `LD_LIBRARY_PATH`, `DYLD_*`, or `PYTHONPATH` overrides):

```bash
# 1. Check host RAM/swap/GPU idle state (exits 2 if an explicit threshold fails)
python3 tools/packaging/release_accept.py preflight --min-free-ram-gib 12 --out-json preflight.json

# 2. Verify an installed bundle (archive checksums, binary_deps, CLI doctor/update, engine smoke, OS runtime checks)
python3 tools/packaging/release_accept.py verify \
  --install-dir /path/to/polystrata --expected-version 0.2.20 \
  --archive dist/polystrata-macos-arm64.tar.gz --manifest dist/polystrata-manifest.txt \
  --check-metal4-weak --out-json verify.json

# 3. Render Two-Tier Pyramid release notes from structured JSON inputs (--example-schema prints the template)
python3 tools/packaging/release_accept.py render-notes --example-schema
python3 tools/packaging/release_accept.py render-notes \
  --tag v0.2.20 --commit <40-hex-sha> --prev-tag v0.2.19 \
  --input results.json --manifest dist/polystrata-manifest.txt --out RELEASE_NOTES.md --strict
```

Run its unit tests without a GPU or network:

```bash
python3 -m unittest tools/packaging/test_release_accept.py -v
```

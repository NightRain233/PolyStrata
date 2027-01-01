# PolyStrata Release Runbook (Distribution Bundles, macOS Signing & Homebrew)

This runbook covers the maintainer steps for publishing a PolyStrata distribution release that serves the one-line
installers (`polystrata-install.sh`, `polystrata-install.ps1`), the self-contained CLI/engine archives, macOS Developer
ID signing + Apple notarization, and automatic Homebrew tap updates.

For engine-component packaging, signed update feeds, and Windows HIP delta builds, see [README.md](README.md) and
[UPDATES.md](UPDATES.md).

## 0. One-click parallel cloud release (`release-polystrata.yml`)

For routine releases, prefer the `workflow_dispatch`-only workflow
[.github/workflows/release-polystrata.yml](../../.github/workflows/release-polystrata.yml). It builds all 4 default
release platforms in parallel — Linux x86_64 CUDA 13, Linux aarch64 CUDA 13 (NVIDIA DGX Spark GB10, `sm_121`, on
`ubuntu-24.04-arm` inside `nvidia/cuda:13.0.2-devel-ubuntu24.04` when `include_linux_aarch64=true`, the default),
macOS arm64 Metal (on `macos-26` with the macOS 26 SDK so native Metal 4 `STRATA_POLY_HAVE_MTL4_SDK=1` is compiled in
with weak-external Metal 4 symbols while preserving `min_macos=15.0`), and Windows x86_64 CUDA 13 — plus (when `include_linux_hip=true`) all 5 Linux x86_64 AMD HIP
`strata-poly` families. As soon as `build-macos-metal` uploads its unsigned `raw-macos-metal` artifact, a dedicated
parallel `sign-macos` job signs and optionally notarizes `polystrata-macos-arm64.tar.gz` alongside the Linux/Windows
builds and republishes it as `dist-macos-metal` — isolating Apple signing/notarization secrets from `assemble`, which
then pulls `dist-*`, generates `polystrata-manifest.txt` and `SHA256SUMS.txt`, and verifies every checksum before
upload.

1. **Routine releases — go straight to Pre-release (`dry_run=false`):** skip `dry_run=true` on routine releases
   (saving ~1 hour of duplicate cloud builds). Because `dry_run=false` creates or updates a GitHub **Pre-release**
   (`--prerelease --latest=false`), it never overwrites an already-published non-prerelease tag, never touches
   `releases/latest`, and `homebrew-tap.yml` skips it until you explicitly promote the release in Step 3 below.
   `include_linux_aarch64` defaults to `true` (so `polystrata-install.sh` covers `macos-arm64`, `linux-x86_64`,
   `linux-aarch64`, and `windows-x86_64`) and `include_linux_hip` defaults to `false` to protect shared org runner
   slots (pass `-f include_linux_hip=true` for full releases that include all 5 Linux AMD HIP families, running with
   `max-parallel: 3` in two `3+2` waves mostly overlapped with the Windows CUDA build):
   ```bash
   gh workflow run release-polystrata.yml \
     --repo simplexai-labs/PolyStrata \
     -f release_tag=vX.Y.Z-poly.N \
     -f ref=main \
     -f include_linux_aarch64=true \
     -f include_linux_hip=false \
     -f run_macos_sign=true \
     -f dry_run=false
   ```
2. **Optional rehearsal (`dry_run=true`):** run this **only when `.github/workflows/release-polystrata.yml` or
   packaging scripts changed**. It builds the same matrix, runs the macOS signing Mach-O dry-run inventory, and
   assembles verified manifests without creating a GitHub Release:
   ```bash
   gh workflow run release-polystrata.yml \
     --repo simplexai-labs/PolyStrata \
     -f release_tag=vX.Y.Z-poly.N \
     -f ref=main \
     -f include_linux_aarch64=true \
     -f include_linux_hip=false \
     -f run_macos_sign=true \
     -f dry_run=true
   ```

### Fast Release Gate (~15–20 min), benchmark hygiene & LAN staging

Decouple the pre-promotion **Release Gate** from deep multi-competitor benchmarks so releases are not blocked on
multi-hour comparison sweeps:

- **Mandatory pre-promotion Release Gate (~15–20 min):** verify the signed Pre-release on **4 representative hosts** —
  a high-RAM Apple Silicon Mac, a non-Ultra Apple Silicon Mac, a Linux CUDA 13 host (plus a real DGX Spark GB10
  `sm_121` host when `include_linux_aarch64=true` since `ubuntu-24.04-arm` has no GPU), and a Windows 11 CUDA 13 host.
  On each host, confirm:
  1. clean isolated install (`polystrata-install.sh` / `polystrata-install.ps1`),
  2. macOS Developer ID signing + Apple notarization (`Apple notarization verdict: Accepted` and `spctl --assess -vv --type execute`),
  3. stripped-`PATH` / `env -i` zero missing shared libraries (`ldd` / `otool -L` / `binary_deps`),
  4. `polystrata --version`, `polystrata doctor`, and `polystrata update --check`,
  5. core text / vision / omni (`strata-poly`, `strata-vision`, `strata-omni`) live GPU smoke, and
  6. key longitudinal `prev vs new` checks plus manifest/checksum parity (`polystrata-manifest.txt`, `SHA256SUMS.txt`,
     `*.sha256`).
- **Async multi-competitor showdowns:** run deep multi-engine benchmarks asynchronously outside the release critical
  path and add their results to Release Notes (Tier 2) or benchmark docs once finished.
- **Benchmark hygiene & parity rules:**
  - Verify idle RAM and free VRAM before every run (Linux `MemAvailable` in `/proc/meminfo` and `nvidia-smi`; macOS
    `memory_pressure` / swap with heavy desktop apps closed; Windows free RAM and `nvidia-smi`).
  - Match speculative decoding modes symmetrically (for example, `--draft dflash2` vs DFlash2-enabled competitors, or
    non-speculative vs non-speculative) and disclose any cross-quant or flag differences in a collapsible `<details>`
    block.
- **Optional LAN HTTP mirror for multi-host Pre-release checks:** download the Pre-release once to a staging folder,
  serve it over LAN, and point each host's installer at `POLYSTRATA_RELEASE_URL` (all SHA-256 checks against
  `polystrata-manifest.txt` still run identically):
  ```bash
  mkdir -p /tmp/polystrata-stage
  gh release download vX.Y.Z-poly.N --repo simplexai-labs/PolyStrata --dir /tmp/polystrata-stage
  python3 -m http.server 8000 --directory /tmp/polystrata-stage

  # macOS / Linux test hosts
  curl -fsSL "http://<lan-host>:8000/polystrata-install.sh" | \
    POLYSTRATA_RELEASE_URL="http://<lan-host>:8000" sh
  ```
  ```powershell
  # Windows PowerShell test host
  $env:POLYSTRATA_RELEASE_URL = 'http://<lan-host>:8000'
  irm "$env:POLYSTRATA_RELEASE_URL/polystrata-install.ps1" | iex
  ```
- **Release Notes template:** use the Two-Tier Pyramid template in
  [`.agents/skills/polystrata-release/SKILL.md`](../../.agents/skills/polystrata-release/SKILL.md) (1-sentence
  positioning + 5 hardware-specific highlights → Tier 1 longitudinal `prev → new` tables → Tier 2 balanced competitor
  scenarios → collapsible `<details>` methodology → `What's New`, `Install & Upgrade`, `Verification Scope & Known
  Limits`, `Included Assets` distinguishing `polystrata-*` self-contained bundles vs `strata-poly-*` engine-only
  archives, and `Credits`).

### Linux x86_64 AMD HIP 5-family builder

`build-linux-hip` runs [make_poly_hip_linux_release.py](make_poly_hip_linux_release.py) in a 5-way matrix (`max-parallel: 3`,
two `3+2` waves) matching `terminal/setup.py`'s `POLY_HIP_FAMILIES` (`rdna4`, `rdna3`, `igpu`, `rdna2`, `rdna1`) inside
`rocm/dev-ubuntu-24.04:7.2.4-complete`. Each job emits `strata-poly-linux-x64-hip-<family>-<src>.tar.gz` plus its
`.sha256` sidecar, enforces `binary_deps.archive_uncovered()`, and rejects archives at or above GitHub's 2 GiB limit.

```bash
python3 tools/packaging/make_poly_hip_linux_release.py \
  --family rdna4 --rocm-root /opt/rocm --out dist --tag vX.Y.Z-poly.N
```

### Windows AMD HIP 5-family separation note

Hosted `windows-2022` runners do not ship the AMD ROCm/HIP Windows SDK, so `release-polystrata.yml` does not build
Windows AMD HIP family archives. Do not block fast CUDA/Metal/Linux-HIP patch releases on them: document in the release
notes whether Windows HIP packs carry over from the previous release, and upload newly built archives later from a
Windows host with ROCm installed using:

```bash
gh release upload vX.Y.Z-poly.N --repo simplexai-labs/PolyStrata --clobber \
  strata-poly-windows-x64-hip-rdna4-*.zip \
  strata-poly-windows-x64-hip-rdna3-*.zip \
  strata-poly-windows-x64-hip-igpu-*.zip \
  strata-poly-windows-x64-hip-rdna2-*.zip \
  strata-poly-windows-x64-hip-rdna1-*.zip
```

The manual steps below remain available for off-pipeline releases, re-signing an existing pre-release, or rollback.

## 1. Required release asset checklist

Every distribution release tag (`vX.Y.Z`) must attach the complete set of files below before publishing:

| Asset | Role |
| --- | --- |
| `polystrata-install.sh` | One-line POSIX installer (Linux `x86_64` / `aarch64` and macOS `arm64`, copied from [polystrata-install.sh](polystrata-install.sh)) |
| `polystrata-install.ps1` | One-line Windows PowerShell installer (`x86_64`, copied from [polystrata-install.ps1](polystrata-install.ps1)) |
| `polystrata-macos-arm64.tar.gz` + `.sha256` | Self-contained macOS Apple Silicon (`arm64`) bundle + checksum sidecar |
| `polystrata-linux-x86_64.tar.gz` + `.sha256` | Self-contained Linux `x86_64` bundle + checksum sidecar |
| `polystrata-linux-aarch64.tar.gz` + `.sha256` | Self-contained Linux `aarch64` bundle + checksum sidecar |
| `polystrata-windows-x86_64.zip` + `.sha256` | Self-contained Windows `x86_64` bundle + checksum sidecar |
| `polystrata-manifest.txt` | Unified installer manifest (`<platform> <version> <filename> <sha256> <bytes>`) |
| `SHA256SUMS.txt` | Standard SHA-256 checksum file (`<sha256>  <filename>`) covering all archives and installers |

`polystrata-manifest.txt` must contain one non-comment line per platform:

```text
# platform version filename sha256 bytes
macos-arm64 0.2.20 polystrata-macos-arm64.tar.gz <64-hex-sha256> <bytes>
linux-x86_64 0.2.20 polystrata-linux-x86_64.tar.gz <64-hex-sha256> <bytes>
linux-aarch64 0.2.20 polystrata-linux-aarch64.tar.gz <64-hex-sha256> <bytes>
windows-x86_64 0.2.20 polystrata-windows-x86_64.zip <64-hex-sha256> <bytes>
```

Keep `polystrata-manifest.txt`, `SHA256SUMS.txt`, and each `<archive>.sha256` strictly consistent (lowercase 64-hex
SHA-256 digests and exact byte sizes).

## 2. Clean-checkout packaging hygiene

Always build and pack every release archive from a **clean checkout or dedicated `git worktree`** at the exact release
commit (`git status --short` must be empty). Never package directly out of a dirty development checkout.

Before uploading any archive, verify:

1. **Zero stray development files:** confirm archives contain no `.pytest_cache/`, `__pycache__/`, `*.pyc`, local
   scratch `*.so` / `*.dylib` / `*.dll` builds, `.DS_Store`, `._*` AppleDouble entries, local `strata-*.json` run
   configs, or log files.
2. **CUDA 13 runtime libraries (Windows & Linux bundles):**
   Self-contained `polystrata-windows-x86_64.zip` and `polystrata-linux-x86_64.tar.gz` / `linux-aarch64` CUDA 13
   bundles must carry the CUDA 13 runtime libraries imported by `engine/strata-poly` and `engine/strata-vision`
   (`cublas64_13.dll` and `cublasLt64_13.dll` on Windows — MSVC statically links `cudart_static.lib`, so
   `cudart64_13.dll` is only bundled when dynamically imported by the executables, matching `v0.2.20-poly.19` and
   `binary_deps.uncovered()`; `libcublas.so.13`, `libcublasLt.so.13`, `libcudart.so.13` on Linux) inside `engine/` so
   clean hosts and CUDA 12 Linux hosts can start the engine without installing the CUDA 13 Toolkit:
   - **Preferred (local CUDA 13 Toolkit or library folder):** pass `--cuda-lib-dir <dir>` (repeatable) to
     `package_polystrata_bundle.py` to copy missing runtime libraries directly into `engine/` (materialized as regular
     files on Linux so there are zero `..` or dangling symlinks):
     ```bash
     # Linux x86_64
     python3 tools/packaging/package_polystrata_bundle.py \
       --platform linux-x86_64 --engine-dir /path/to/linux-engine --out dist \
       --cuda-lib-dir /usr/local/cuda-13.0/lib64

     # Linux aarch64 (DGX Spark GB10, sm_121)
     python3 tools/packaging/package_polystrata_bundle.py \
       --platform linux-aarch64 --engine-dir /path/to/linux-aarch64-engine --out dist \
       --cuda-lib-dir /usr/local/cuda/lib64

     # Windows x86_64
     python3 tools/packaging/package_polystrata_bundle.py \
       --platform windows-x86_64 --engine-dir C:\path\to\win-engine --out dist \
       --cuda-lib-dir "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64"
     ```
   - **Offline wheelhouse / build-time CUDA 13 wheels:** pass `--cuda-wheel-dir <dir>` containing pre-downloaded
     `nvidia-cublas==13.0.2.14` and `nvidia-cuda-runtime==13.0.96` wheels, or pass `--fetch-cuda-wheels` to download
     those pinned wheels at build time (bounded by [constraints-cuda13.0.txt](constraints-cuda13.0.txt)) and extract
     the needed libraries into `engine/`.
3. **Archive structure & dependency integrity gates:**
   - **Linux & Windows bundles (`verify_polystrata_bundle()` hard gate):**
     ```bash
     python3 tools/packaging/package_polystrata_bundle.py --verify polystrata-linux-x86_64.tar.gz
     python3 tools/packaging/package_polystrata_bundle.py --verify polystrata-linux-aarch64.tar.gz --platform linux-aarch64
     python3 tools/packaging/package_polystrata_bundle.py --verify polystrata-windows-x86_64.zip
     ```
     Confirms archive layout, ELF/PE architecture, safe relative symlinks (zero `..` / dangling links), zero dev
     artifact leaks, bundled Python runtime, and enforces `binary_deps.uncovered()` across `engine/`: verification
     fails immediately if any engine binary imports a non-OS / non-driver shared library (such as `libcublas.so.13`,
     `libcudart.so.13`, `cublas64_13.dll`, or `cudart64_13.dll`) that is missing from `engine/`.
   - **macOS arm64 bundle:**
     ```bash
     python3 tools/packaging/mac/package_polystrata_macos.py \
       --verify polystrata-macos-arm64.tar.gz
     ```
     Confirms `bin/polystrata`, `engine/strata-poly`, `engine/strata-vision`, bundled CPython, all `.metal` shaders,
     verbatim `engine/metal/strata-quant-common.h`, completions, `VERSION`, `BUILD.json`, `LICENSE`, and zero path
     traversal / escaping symlinks / AppleDouble files. In `release-polystrata.yml`, `build-macos-metal` runs on
     `macos-26` (compiling `engine/metal/src/poly/mtl4_backend.mm` against the macOS 26 SDK so
     `STRATA_POLY_HAVE_MTL4_SDK=1` is enabled while `CMAKE_OSX_DEPLOYMENT_TARGET=15.0` in
     `engine/metal/CMakeLists.txt`, `terminal/tools/vision/CMakeLists.txt`, and `make_poly_release.py` for
     `strata-omni` keeps macOS 15+ compatibility) and fails closed before packaging (and before saving `ccache`) unless
     every staged macOS binary (`strata-poly`, `strata-vision`, and optional `strata-omni`) has
     `binary_deps.macho_min_os() <= 15.0` (`min_macos=15.0`) with zero strong undefined `*MTL4*` symbols in
     `LC_ALL=C nm -mu`, and `strata-poly` weak-imports all three required Metal 4 ObjC class symbols
     (`_OBJC_CLASS_$_MTL4CommandQueueDescriptor`, `_OBJC_CLASS_$_MTL4ArgumentTableDescriptor`,
     `_OBJC_CLASS_$_MTL4CommitOptions`) as `weak external`.
   - **Linux x86_64 / aarch64 CUDA 13 engine verification:**
     ```bash
     bash tools/packaging/verify_poly_linux_artifact.sh <stage-dir> [archive-path]
     TARGET_PLATFORM=linux-aarch64 bash tools/packaging/verify_poly_linux_artifact.sh <stage-dir> [archive-path]
     ```
     Confirms ELF machine (`X86-64` / `AArch64`), required CUDA SM architectures (`sm_75..sm_120` / `sm_121`),
     GLIBC/GLIBCXX ceiling (`2.34`/`3.4.30` for x86_64; `2.39`/`3.4.32` for aarch64), `DT_NEEDED` allowlist, and
     `BUILD.json` metadata.
4. **Manifest & checksum parity:** recompute `sha256sum` / `shasum -a 256` and exact byte sizes on the final upload
   directory and confirm every entry in `polystrata-manifest.txt`, `SHA256SUMS.txt`, and `*.sha256` matches.

## 3. Strict sequential release flow

Follow these four steps **in exact order**. Do **not** publish the GitHub Release before macOS signing and notarization
finish: publishing early exposes an unsigned macOS archive to `releases/latest` and triggers the Homebrew tap workflow
against the pre-signing SHA-256.

### Step 1: Create a GitHub Pre-release and upload all assets

1. Tag the frozen release commit (`vX.Y.Z`) and create a GitHub Release with **`--prerelease`** enabled:
   ```bash
   gh release create vX.Y.Z \
     --repo simplexai-labs/PolyStrata \
     --title "PolyStrata vX.Y.Z" \
     --prerelease \
     --notes-file RELEASE_NOTES.md \
     polystrata-install.sh \
     polystrata-install.ps1 \
     polystrata-macos-arm64.tar.gz \
     polystrata-macos-arm64.tar.gz.sha256 \
     polystrata-linux-x86_64.tar.gz \
     polystrata-linux-x86_64.tar.gz.sha256 \
     polystrata-linux-aarch64.tar.gz \
     polystrata-linux-aarch64.tar.gz.sha256 \
     polystrata-windows-x86_64.zip \
     polystrata-windows-x86_64.zip.sha256 \
     polystrata-manifest.txt \
     SHA256SUMS.txt
   ```
2. Confirm the release is marked **Pre-release** on GitHub. While it is a pre-release:
   - `releases/latest/download/...` still serves the previous stable release.
   - `.github/workflows/homebrew-tap.yml` automatically skips pre-releases and will not touch
     `simplexai-labs/homebrew-tap`.

### Step 2: Run `Sign macOS PolyStrata archive` with `upload=true`

1. Verify the repository Actions secrets are configured:
   - `MACOS_DEVELOPER_ID_P12_BASE64`
   - `MACOS_DEVELOPER_ID_PASSWORD`
   - `MACOS_NOTARY_KEY_JSON`
2. Trigger the workflow [sign-macos-polystrata.yml](../../.github/workflows/sign-macos-polystrata.yml) manually:
   ```bash
   gh workflow run sign-macos-polystrata.yml \
     --repo simplexai-labs/PolyStrata \
     -f release_tag=vX.Y.Z \
     -f archive_name=polystrata-macos-arm64.tar.gz \
     -f upload=true
   ```
3. Wait for the workflow run to finish completely green and confirm every step in the log:
   - `Validate macOS packaging and signing dry-run` passed.
   - `Sign archive with Developer ID` signed every Mach-O with Hardened Runtime via `rcodesign` and passed
     `package_polystrata_macos.py --verify`.
   - `Notarize signed binaries` printed **`Apple notarization verdict: Accepted`**.
   - `Upload signed archive, checksum, and updated manifests to release` completed `--clobber` upload of:
     - signed `polystrata-macos-arm64.tar.gz`,
     - updated `polystrata-macos-arm64.tar.gz.sha256`,
     - synchronized `polystrata-manifest.txt` (updated `macos-arm64` SHA-256 and byte size),
     - synchronized `SHA256SUMS.txt` (updated `polystrata-macos-arm64.tar.gz` SHA-256).
4. Spot-check the release assets to confirm the `macos-arm64` digest matches across `polystrata-macos-arm64.tar.gz.sha256`,
   `polystrata-manifest.txt`, and `SHA256SUMS.txt`.

### Step 3: Promote Pre-release to stable Publish (triggers Homebrew Tap)

Only after signing/notarization is green and the Release Gate checks have passed:

1. Promote the pre-release to a stable published release (do **not** keep **Set as a pre-release** checked):
   ```bash
   gh release edit vX.Y.Z \
     --repo simplexai-labs/PolyStrata \
     --prerelease=false \
     --latest
   ```
2. Watch the automatic `release: [published, released]` run of [homebrew-tap.yml](../../.github/workflows/homebrew-tap.yml)
   (`Update Homebrew Tap`). GitHub emits `release: released` when a pre-release is promoted to a full release (and does
   not emit `released` on release-note `edited` events). The workflow requires `HOMEBREW_TAP_TOKEN`, enforces the
   canonical `simplexai-labs/PolyStrata` repository guard and a fail-closed **`releases/latest` non-downgrade guard**
   (so promoting an older release never downgrades the tap), and automatically:
   - reads the signed `polystrata-macos-arm64.tar.gz` SHA-256 from the release,
   - renders `Formula/polystrata.rb` via [update_formula.py](homebrew/update_formula.py) from
     [Formula/polystrata.rb](homebrew/Formula/polystrata.rb),
   - validates Ruby syntax (`ruby -c`), and
   - commits and pushes `Formula/polystrata.rb` to `simplexai-labs/homebrew-tap` (`main`).
3. If the tap update needs to be re-run manually after fixing a token or transient API issue (or to intentionally roll
   back to a previous tag), dispatch it explicitly as a fallback:
   ```bash
   gh workflow run homebrew-tap.yml \
     --repo simplexai-labs/PolyStrata \
     -f release_tag=vX.Y.Z \
     -f dry_run=false
   ```

### Step 4: Post-publish verification

Verify every public install path before announcing the release:

1. **Release download endpoints return HTTP 200:**
   ```bash
   for f in polystrata-install.sh polystrata-install.ps1 polystrata-manifest.txt SHA256SUMS.txt; do
     code=$(curl -fsSLI -o /dev/null -w '%{http_code}' \
       "https://github.com/simplexai-labs/PolyStrata/releases/latest/download/$f")
     echo "$code  $f"
   done
   ```
2. **Homebrew formula matches the signed release:**
   Check `Formula/polystrata.rb` in `simplexai-labs/homebrew-tap` (`main`): `version` equals `X.Y.Z`, `url` points to
   `.../releases/download/vX.Y.Z/polystrata-macos-arm64.tar.gz`, and `sha256` equals the post-signing digest from Step 2.
3. **End-to-end install smoke checks:**
   - **macOS (Homebrew):** `brew update && brew install simplexai-labs/tap/polystrata && polystrata --version && polystrata doctor`
   - **macOS / Linux (`x86_64` & `aarch64` DGX Spark) one-line installer:**
     `curl -fsSL https://github.com/simplexai-labs/PolyStrata/releases/latest/download/polystrata-install.sh | sh` then
     `polystrata --version` and `polystrata doctor` (on DGX Spark, also confirm real GB10 `sm_121` GPU inference
     before promoting a pre-release to Latest)
   - **Windows PowerShell (one-line installer):**
     `irm https://github.com/simplexai-labs/PolyStrata/releases/latest/download/polystrata-install.ps1 | iex` then
     `polystrata --version` and `polystrata doctor`

## 4. Failure & rollback notes

- **Signing or notarization fails in Step 2:** leave the release as a **Pre-release**. Fix the archive, re-upload with
  `gh release upload vX.Y.Z ... --clobber`, and re-run `Sign macOS PolyStrata archive`. Neither `releases/latest` nor
  Homebrew is affected while the release stays a pre-release.
- **Wrong asset uploaded after Publish:** re-upload the corrected file with `--clobber`, update
  `polystrata-manifest.txt` and `SHA256SUMS.txt`, and if `polystrata-macos-arm64.tar.gz` changed, re-run Step 2
  (`sign-macos-polystrata.yml` with `upload=true`) followed by a manual `homebrew-tap.yml` dispatch (`dry_run=false`).

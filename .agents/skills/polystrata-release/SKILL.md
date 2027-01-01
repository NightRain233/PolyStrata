---
name: polystrata-release
description: PolyStrata 一键并行云端发版 SOP。覆盖发前自检清单、release-polystrata.yml 并行构建与自动 macOS 签名公证、Windows AMD HIP 5 族分离策略、Runner 扩容说明、全平台隔离真机验收矩阵、Publish 转正与 Homebrew Tap 核验、Release Notes 模板及回滚预案。
---

# PolyStrata 发版 SOP（Skill）

本手册面向维护者与 AI Agent，用于按统一、可审计、可回滚的流程执行 PolyStrata 正式/预发布版本构建与发布。

---

## 1. 发前检查清单（Pre-flight Checklist）

触发云端发版前，逐项确认以下门禁全部通过：

1. **干净工作树与目标提交**
   - 在目标发布分支/worktree 执行 `git status --short`，必须为空；确认待发 commit SHA 已推送至 `simplexai-labs/PolyStrata`。
2. **版本号核对**
   - 核对目标 tag（如 `v0.2.20-poly.20`）与 `AGENTS.md`（分发包版本）、`engine/CMakeLists.txt`（引擎版本）保持一致。
3. **零字节上游核心边界**
   ```bash
   git diff --stat <prev-tag>..HEAD -- \
     engine/src/ engine/include/ engine/metal/ engine/sycl/ engine/cmake/ \
     ':!engine/src/poly/' ':!engine/cmake/strata_poly.cmake'
   ```
   确认无非预期上游 core 改动（若有，须在 Release Notes 注明）。
4. **静态检查与 CI 状态**
   ```bash
   python3 terminal/tools/polystrata_names.py --check
   python3 tools/settings_register.py --check
   python3 tools/test_dropped_paths.py
   ```
   确认目标 commit 上仓库主 CI（含 `backends.yml`、`check.yml`、`scripts-test.yml`）全绿。
5. **GitHub Actions Secrets 核对**
   确认 `simplexai-labs/PolyStrata` 仓库已配置：
   - `MACOS_DEVELOPER_ID_P12_BASE64`（Developer ID Application `.p12` base64）
   - `MACOS_DEVELOPER_ID_PASSWORD`（`.p12` 密码）
   - `MACOS_NOTARY_KEY_JSON`（Apple Notary API Key JSON；缺省时仅做签名、跳过公证）
   - `HOMEBREW_TAP_TOKEN`（推送 `simplexai-labs/homebrew-tap` 所需 token）

---

## 2. 一键并行构建与自动苹果签名公证

使用 [`.github/workflows/release-polystrata.yml`](../../../.github/workflows/release-polystrata.yml) 并行构建全套产物并在生成统一 manifest **前**完成 macOS 签名公证。

### 2.1 输入参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `release_tag` | （必填） | 目标 tag，如 `v0.2.20-poly.20`（严格校验 semver 格式；拒绝覆盖已发布的非 prerelease tag） |
| `ref` | `main` | 待构建的分支、tag 或 40 位 commit SHA |
| `include_linux_aarch64` | `true` | 默认开启，在 `ubuntu-24.04-arm` + `nvidia/cuda:13.0.2-devel-ubuntu24.04` 容器中并行构建 Linux aarch64 CUDA 13 包（DGX Spark GB10 `sm_121`），保证 `polystrata-install.sh` 默认覆盖全部 4 平台（`macos-arm64`、`linux-x86_64`、`linux-aarch64`、`windows-x86_64`） |
| `include_linux_hip` | `false` | 默认关闭以保护组织共享 Runner 槽位；正式全量发版包含全部 5 族 Linux x86_64 AMD HIP `strata-poly` 包时显式传 `true`（`max-parallel: 3`，分 `3+2` 两波执行，基本与 Windows CUDA 构建重叠） |
| `run_macos_sign` | `true` | 是否在 `assemble` 阶段执行 macOS Developer ID 签名与公证 |
| `dry_run` | `true` | `true` 仅做全量并行构建、签名 dry-run 盘点与 manifest 组装，不创建 Release |

### 2.2 标准执行命令

**第一步：演练（`dry_run=true`，默认 `include_linux_aarch64=true`、`include_linux_hip=false`）**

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

**第二步：创建 Pre-release（`dry_run=false`，自动 `--prerelease --latest=false`）**

默认并行产出全部 4 个主平台（`macos-arm64`、`linux-x86_64`、`linux-aarch64`、`windows-x86_64`）；需要打包全部 5 族 Linux AMD HIP 时改为 `-f include_linux_hip=true`（以 `max-parallel: 3` 分 `3+2` 两波运行）：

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

流程保证：
- `build-linux-cuda13`、`build-linux-aarch64-cuda13`（`ubuntu-24.04-arm` + `nvidia/cuda:13.0.2-devel-ubuntu24.04`）、`build-macos-metal`（`macos-26`，使用 macOS 26 SDK 编译原生 Metal 4 `STRATA_POLY_HAVE_MTL4_SDK=1`，`CMAKE_OSX_DEPLOYMENT_TARGET=15.0` 保持 macOS 15+ 兼容，并在打包及保存 `ccache` 前通过 `nm -mu` 与 `binary_deps.macho_min_os()` 校验 `strata-poly` 全部 3 个必需 Metal 4 符号为 `weak external`、全部 staged macOS 二进制无强引用 `*MTL4*` 符号且 `min_macos=15.0`）、`build-windows-cuda13` 并行执行；启用 `include_linux_hip=true` 时 `build-linux-hip`（5 族 matrix，`max-parallel: 3` 分 `3+2` 两波）同步并行；
- `assemble` 严格等待全部构建完成后，先执行 macOS Developer ID 签名与公证（`Apple notarization verdict: Accepted`），再生成 4 平台统一 `polystrata-manifest.txt`、`SHA256SUMS.txt` 并执行 `sha256sum -c` 全量校验；
- `publish` 仅在 `dry_run=false` 且仓库为 `simplexai-labs/PolyStrata` 时创建/更新 Pre-release（`--prerelease --latest=false`），**绝不提前覆盖 `releases/latest` 或触发 Homebrew tap**。

### 2.3 Mac Runner 排队 / 单任务失败重跑

若某个平台（如 `macos-26` 排队超时或偶发网络波动）失败，不必重跑全量构建：

```bash
gh run rerun <run-id> --repo simplexai-labs/PolyStrata --failed
```

### 2.4 Windows AMD HIP 5 族包分离策略（重要）

> **GitHub 托管的免费 `windows-2022` Runner 默认没有安装 AMD ROCm/HIP Windows SDK。**
> 因此，快速迭代小版本（主打 NVIDIA CUDA + Apple Silicon Metal + Linux HIP 的版本）**不要被 Windows HIP 5 个包（`igpu` / `rdna1`–`rdna4`）卡住**：
>
> 1. 云端 `release-polystrata.yml` 先快速产出全套 **Windows CUDA 13 + Linux x86_64/aarch64 CUDA 13 + Linux HIP 5 族 + macOS Metal（含 Apple 签名公证）**；
> 2. 在 Release Notes 中明确标注 Windows AMD HIP 预编译包是**沿用上一版**还是**待补传**；
> 3. 当需要更新 Windows HIP 包时，在装有 ROCm SDK 的 Windows 构建机运行 `terminal/tools/make_poly_hip_release.py` 打包后按需补传到同一 Release：
>    ```bash
>    gh release upload vX.Y.Z-poly.N \
>      --repo simplexai-labs/PolyStrata \
>      --clobber \
>      strata-poly-windows-x64-hip-rdna4-*.zip \
>      strata-poly-windows-x64-hip-rdna3-*.zip \
>      strata-poly-windows-x64-hip-igpu-*.zip \
>      strata-poly-windows-x64-hip-rdna2-*.zip \
>      strata-poly-windows-x64-hip-rdna1-*.zip
>    ```

### 2.5 Runner 扩容说明

以后若觉得免费托管 4 核 Windows / Linux Runner 编译偏慢，只需修改 `.github/workflows/release-polystrata.yml` 中对应 job 的 `runs-on`（升级为 GitHub Larger Runner，或接入闲置机器作为 Self-Hosted Runner）即可无缝加速，**无需改动打包脚本或发版流程**。

### 2.6 单独重签 macOS 包

若仅需对已有 Pre-release 的 `polystrata-macos-arm64.tar.gz` 重新签名/公证，直接使用 [`.github/workflows/sign-macos-polystrata.yml`](../../../.github/workflows/sign-macos-polystrata.yml)：

```bash
gh workflow run sign-macos-polystrata.yml \
  --repo simplexai-labs/PolyStrata \
  -f release_tag=vX.Y.Z-poly.N \
  -f archive_name=polystrata-macos-arm64.tar.gz \
  -f upload=true
```

---

## 3. 全平台隔离真机验收矩阵

在将 Pre-release 转正为 Latest 前，在干净隔离环境（无构建目录环境变量、无本地工具链干扰）逐项核验：

| 平台 | 验收项 | 通过标准 |
| --- | --- | --- |
| Windows x86_64 | 一键安装器 `polystrata-install.ps1` + `engine/` 动态库 | `cublas64_13.dll`、`cublasLt64_13.dll` 齐全（Windows MSVC 静态链接 `cudart_static.lib`；仅当可执行文件动态导入时才需附带 `cudart64_13.dll`，与 `v0.2.20-poly.19` 和 `binary_deps.uncovered()` 一致）；`polystrata --version`、`polystrata doctor`、`polystrata update --check` 零缺失通过 |
| Linux x86_64 | 一键安装器 `polystrata-install.sh` + `engine/` 动态库 | `libcublas.so.13`、`libcublasLt.so.13`、`libcudart.so.13` 齐全；`polystrata doctor`、`polystrata update --check` 通过；HIP 5 族 `binary_deps.py` 零未覆盖依赖 |
| Linux aarch64（DGX Spark GB10 `sm_121`） | 一键安装器 `polystrata-install.sh` + 真机 GPU 冒烟 | 云端 `ubuntu-24.04-arm` 无 GPU，转正前必须在真实 DGX Spark 上验证 `polystrata-linux-aarch64.tar.gz` 安装、`engine/` CUDA 13 动态库、`polystrata doctor` 及 GB10 `sm_121` 真机 GPU 推理冒烟 |
| macOS arm64 | 一键安装器 `polystrata-install.sh` + Metal 4 符号/兼容性 + Gatekeeper | `macos-26` 构建门禁已验证 `strata-poly` 含全部 3 个 `weak external` Metal 4 符号（`STRATA_POLY_HAVE_MTL4_SDK=1`）、全部 staged 二进制（`strata-poly`、`strata-vision` 及可选 `strata-omni`）无强引用 `*MTL4*` 符号且 `min_macos=15.0`；`Apple notarization verdict: Accepted`；解包后 `spctl --assess -vv --type execute engine/strata-poly` 通过；`polystrata doctor` 正常 |
| Homebrew | 预检 Formula 渲染（转正前干跑） | `tools/packaging/homebrew/update_formula.py --version <ver> --sha256 <post-sign-sha256> --dry-run` 渲染并通过 `ruby -c` |
| 校验清单 | `polystrata-manifest.txt` / `SHA256SUMS.txt` / `*.sha256` | 三者对全部安装器与 4 平台 bundle（启用 `include_linux_aarch64=true` 时）的小写 64-hex SHA-256 与字节数完全一致 |

---

## 4. 转正 Publish + Homebrew Tap 核验 + 回滚预案

### 4.1 转正为正式 Latest（自动触发 Homebrew Tap）

仅当第 3 节全平台验收通过后执行：

```bash
gh release edit vX.Y.Z-poly.N \
  --repo simplexai-labs/PolyStrata \
  --prerelease=false \
  --latest
```

### 4.2 核验 `homebrew-tap.yml` 与公开端点

1. 等待 `release: [published]` 触发的 `Update Homebrew Tap` workflow 全绿。若因 token 或网络原因需手动补触发：
   ```bash
   gh workflow run homebrew-tap.yml \
     --repo simplexai-labs/PolyStrata \
     -f release_tag=vX.Y.Z-poly.N \
     -f dry_run=false
   ```
2. 核验 `releases/latest/download/...` 返回 HTTP 200：
   ```bash
   for f in polystrata-install.sh polystrata-install.ps1 polystrata-manifest.txt SHA256SUMS.txt; do
     code=$(curl -fsSLI -o /dev/null -w '%{http_code}' \
       "https://github.com/simplexai-labs/PolyStrata/releases/latest/download/$f")
     echo "$code  $f"
   done
   ```
3. 验证 Homebrew 安装与 Formula 摘要匹配签名后的 `polystrata-macos-arm64.tar.gz`：
   ```bash
   brew update && brew install simplexai-labs/tap/polystrata && polystrata --version && polystrata doctor
   ```

### 4.3 Release Notes 模板（可复制）

```markdown
## PolyStrata vX.Y.Z-poly.N

Built from commit `<40-hex-sha>`.

### Highlights
- <核心改动 1>
- <核心改动 2>

### Included Assets
- **Windows x86_64 (CUDA 13):** `polystrata-windows-x86_64.zip` + `strata-poly-windows-x64-*.zip` (includes `cublas64_13.dll`, `cublasLt64_13.dll`; `cudart` is statically linked via `cudart_static.lib` on MSVC, so `cudart64_13.dll` is bundled only when dynamically imported)
- **Linux x86_64 (CUDA 13):** `polystrata-linux-x86_64.tar.gz` + `strata-poly-linux-x64-cuda13-*.tar.gz` (includes `libcublas.so.13`, `libcublasLt.so.13`, `libcudart.so.13`)
- **Linux aarch64 (CUDA 13, DGX Spark GB10 `sm_121`):** `polystrata-linux-aarch64.tar.gz` + `strata-poly-linux-aarch64-cuda13-*.tar.gz` (includes `libcublas.so.13`, `libcublasLt.so.13`, `libcudart.so.13`)
- **Linux x86_64 (AMD HIP, 5 families):** `strata-poly-linux-x64-hip-{rdna4,rdna3,igpu,rdna2,rdna1}-*.tar.gz`
- **macOS arm64 (Metal):** `polystrata-macos-arm64.tar.gz` + `strata-poly-macos-arm64-*.tar.gz` (Developer ID signed & Apple notarized)
- **Installers & checksums:** `polystrata-install.sh`, `polystrata-install.ps1`, `polystrata-manifest.txt`, `SHA256SUMS.txt`

### Windows AMD HIP Status
- [ ] Updated and attached (`rdna4`, `rdna3`, `igpu`, `rdna2`, `rdna1`)
- [ ] Carried over from `<prev-tag>` / pending upload from a Windows host with ROCm SDK

### Verification Summary
- Windows / Linux x86_64 / Linux aarch64 (DGX Spark GB10 GPU smoke) / macOS isolated install & `polystrata doctor`:
- macOS signature & notarization verdict:
- Checksum parity (`polystrata-manifest.txt` / `SHA256SUMS.txt` / `*.sha256`):
```

### 4.4 失败与回滚预案

- **Pre-release 阶段失败（构建 / 签名 / 公证 / 校验任一失败）**：保持 `--prerelease` 状态，勿转正；`releases/latest` 与 Homebrew tap 不受影响。修复后用 `gh run rerun <run-id> --failed` 或重跑 workflow 覆盖上传。
- **Publish 后发现资产有误**：
  1. 立即将上一个健康版本重新标为 Latest（`gh release edit <prev-tag> --repo simplexai-labs/PolyStrata --latest`）；
  2. 必要时对问题版本补传修正资产（`--clobber`）并同步 `polystrata-manifest.txt`、`SHA256SUMS.txt` 与对应 `.sha256`；
  3. 若修改了 `polystrata-macos-arm64.tar.gz`，必须重跑 `sign-macos-polystrata.yml`（`upload=true`）后再手动触发 `homebrew-tap.yml`（`dry_run=false`）；
  4. 如需紧急回退 Homebrew Formula，直接向 `simplexai-labs/homebrew-tap` `main` 分支提交回滚 commit 或对 `<prev-tag>` 手动运行 `homebrew-tap.yml`。

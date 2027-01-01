---
name: polystrata-release
description: PolyStrata 快速云端发版 SOP。覆盖发前自检、常规直发 dry_run=false Pre-release、release-polystrata.yml 并行构建与自动 macOS 签名公证、Windows AMD HIP 5 族分离策略、4 主机 15–20 分钟 Release Gate 与异步竞品对标解耦、压测卫生与同口径对标规则、局域网 HTTP 镜像加速验收、release:[published,released] 自动触发 Homebrew Tap（含防降级保护）、双层金字塔 Release Notes 模板及回滚预案。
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
| `run_macos_sign` | `true` | 是否在并行任务 `sign-macos` 中执行 macOS Developer ID 签名与公证 |
| `dry_run` | `true` | `true` 仅做全量并行构建、签名 dry-run 盘点与 manifest 组装，不创建 Release |

### 2.2 标准执行命令（快速发版路径）

> **常规版本跳过 `dry_run=true`（节省约 1 小时云端构建时间）：**
> `dry_run=false` 默认严格以 `--prerelease --latest=false` 创建/更新 GitHub Pre-release，**不会**覆盖 `releases/latest`；创建 Pre-release 会触发 GitHub 的 `release: published` 事件，但 `homebrew-tap.yml` 会因 `IS_PRERELEASE=true` 直接跳过（`ready=false`，不推送 Tap），直到后续显式转正为 `Latest`（触发 `release: released`）才会更新 Homebrew Tap。
> 因此，**仅当本次改动涉及 `.github/workflows/release-polystrata.yml` 或打包脚本时才先跑 `dry_run=true` 演练**；常规版本直接运行 `dry_run=false` 生成 Pre-release 即可。

**常规首选：直接创建 Pre-release（`dry_run=false`，自动 `--prerelease --latest=false`）**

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

**仅当修改了 `release-polystrata.yml` 或打包脚本时执行（可选演练：`dry_run=true`）：**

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

流程保证：
- `build-linux-cuda13`、`build-linux-aarch64-cuda13`（`ubuntu-24.04-arm` + `nvidia/cuda:13.0.2-devel-ubuntu24.04`）、`build-macos-metal`（`macos-26`，使用 macOS 26 SDK 编译原生 Metal 4 `STRATA_POLY_HAVE_MTL4_SDK=1`，`CMAKE_OSX_DEPLOYMENT_TARGET=15.0` 保持 macOS 15+ 兼容，并在打包及保存 `ccache` 前通过 `nm -mu` 与 `binary_deps.macho_min_os()` 校验 `strata-poly` 全部 3 个必需 Metal 4 符号为 `weak external`、全部 staged macOS 二进制无强引用 `*MTL4*` 符号且 `min_macos=15.0`）、`build-windows-cuda13` 并行执行；启用 `include_linux_hip=true` 时 `build-linux-hip`（5 族 matrix，`max-parallel: 3` 分 `3+2` 两波）同步并行；
- `sign-macos`（`needs: [plan, build-macos-metal]`）在 `build-macos-metal` 上传未签名产物 `raw-macos-metal` 后立即与 Linux/Windows 构建并行执行 macOS Developer ID 签名与 Apple 公证（`Apple notarization verdict: Accepted`），验证刷新后的 `.sha256` 并以 `dist-macos-metal` 上传，结构性隔离未签名与已签名产物，且不将 Apple 签名/公证密钥暴露给 `assemble`；
- `assemble` 严格等待全部构建及 `sign-macos` 完成后，仅拉取 `dist-*` 产物生成 4 平台统一 `polystrata-manifest.txt`、`SHA256SUMS.txt` 并执行 `sha256sum -c` 全量校验（不持有 Apple 签名/公证密钥）；
- `publish` 仅在 `dry_run=false` 且仓库为 `simplexai-labs/PolyStrata` 时创建/更新 Pre-release（`--prerelease --latest=false`），**绝不提前覆盖 `releases/latest`**；此时触发的 `release: published` 事件会被 `homebrew-tap.yml` 的 `IS_PRERELEASE=true` 门禁干净跳过（`ready=false`，不推送 Homebrew tap），直到显式转正为 `Latest`（`release: released`）才执行 Tap 推送。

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

## 3. 快速 Release Gate（约 15–20 分钟）与全平台隔离验收

### 3.1 Release Gate 与深度竞品对标解耦

将发版关键路径与长耗时横向评测严格解耦，避免单次发版被数小时的多竞品矩阵阻塞：

- **转正前必过 Release Gate（约 15–20 分钟，阻塞转正）**：覆盖 **4 台代表性真机**（高内存 Apple Silicon Mac + 非 Ultra Apple Silicon Mac、Linux CUDA 13 主机、Windows 11 CUDA 13 主机；启用 `include_linux_aarch64=true` 时补充 DGX Spark GB10 `sm_121` 真机 GPU 冒烟），完成：
  1. 干净隔离安装（`polystrata-install.sh` / `polystrata-install.ps1` / 独立压缩包）；
  2. macOS Developer ID 签名、Apple 公证（`Apple notarization verdict: Accepted`）及 Gatekeeper（`spctl --assess -vv --type execute`）；
  3. 剥离 `PATH` / `env -i` 隔离依赖检查（零缺失动态库，不依赖本机 CUDA/编译器环境）；
  4. `polystrata --version`、`polystrata doctor`、`polystrata update --check`；
  5. 核心文本 / 视觉 / 全模态（`strata-poly`、`strata-vision`、`strata-omni`）真机 GPU 冒烟；
  6. 关键路径 `prev → new` 纵向回归抽检（同机、同量化、同时间窗）与校验清单一致性检查。
- **深度多竞品横向对标（发版关键路径之外，异步执行）**：覆盖多引擎（如 llama.cpp / MLX / vLLM / SGLang）的完整矩阵压测在转正关键路径之外异步跑完，完成后再补充进 Release Notes Tier 2 或独立评测文档，**不阻塞** Pre-release 转正。

### 3.2 全平台隔离真机验收矩阵

在将 Pre-release 转正为 Latest 前，在干净隔离环境（剥离 `PATH` / `env -i`，无构建目录环境变量、无本地工具链干扰）逐项核验：

| 平台 / 代表主机 | 验收项 | 通过标准 |
| --- | --- | --- |
| macOS arm64（高内存 Apple Silicon Mac + 非 Ultra Mac） | 一键安装器 `polystrata-install.sh` + Metal 4 符号/兼容性 + Gatekeeper + 核心冒烟 | `macos-26` 构建门禁已验证 `strata-poly` 含全部 3 个 `weak external` Metal 4 符号（`STRATA_POLY_HAVE_MTL4_SDK=1`）、全部 staged 二进制（`strata-poly`、`strata-vision` 及可选 `strata-omni`）无强引用 `*MTL4*` 符号且 `min_macos=15.0`；`Apple notarization verdict: Accepted`；解包后 `spctl --assess -vv --type execute engine/strata-poly` 通过；剥离 `PATH` 下 `polystrata doctor`、文本/视觉/全模态冒烟及关键 `prev → new` 回归通过 |
| Linux x86_64（CUDA 13 主机） | 一键安装器 `polystrata-install.sh` + `env -i` 动态库隔离 + 核心冒烟 | `libcublas.so.13`、`libcublasLt.so.13`、`libcudart.so.13` 齐全；`env -i PATH=/usr/bin:/bin` 下 `ldd` 零缺失；`polystrata doctor`、`polystrata update --check`、文本/视觉/全模态冒烟及关键 `prev → new` 回归通过；启用 HIP 时 5 族 `binary_deps.py` 零未覆盖依赖 |
| Linux aarch64（DGX Spark GB10 `sm_121`） | 一键安装器 `polystrata-install.sh` + 真机 GPU 冒烟 | 云端 `ubuntu-24.04-arm` 无 GPU，转正前须在真实 DGX Spark 上验证 `polystrata-linux-aarch64.tar.gz` 安装、`engine/` CUDA 13 动态库、`polystrata doctor` 及 GB10 `sm_121` 真机 GPU 推理冒烟 |
| Windows 11 x86_64（CUDA 13 主机） | 一键安装器 `polystrata-install.ps1` + 剥离 `PATH` 动态库验证 + 核心冒烟 | `cublas64_13.dll`、`cublasLt64_13.dll` 齐全（Windows MSVC 静态链接 `cudart_static.lib`；仅当可执行文件动态导入时才需附带 `cudart64_13.dll`，与 `binary_deps.uncovered()` 一致）；剥离本机 CUDA `PATH` 下 `polystrata --version`、`polystrata doctor`、`polystrata update --check` 与核心 GPU 冒烟零缺失通过 |
| Homebrew | 预检 Formula 渲染（转正前干跑） | `tools/packaging/homebrew/update_formula.py --version <ver> --sha256 <post-sign-sha256> --dry-run` 渲染并通过 `ruby -c` |
| 校验清单 | `polystrata-manifest.txt` / `SHA256SUMS.txt` / `*.sha256` | 三者对全部安装器与 4 平台 bundle（启用 `include_linux_aarch64=true` 时）的小写 64-hex SHA-256 与字节数完全一致 |

### 3.3 压测卫生与同口径对标规则

发布任何性能数据（无论是 Gate 内的 `prev → new` 还是异步竞品对标）前，必须满足以下卫生与公平性门禁：

1. **压测前检查空闲内存与显存**：
   - **Linux**：核对 `/proc/meminfo` 中的 `MemAvailable` 与 `nvidia-smi` 空闲显存，确保无后台模型/编译任务争抢；
   - **macOS**：检查 `memory_pressure` 与 `sysctl vm.swapusage`，关闭高占用桌面应用与浏览器标签页后再测；
   - **Windows**：通过 `nvidia-smi` 与任务管理器确认空闲 RAM / VRAM 充足且 GPU 空载。
2. **推测解码与配置严格对称**：
   - 推测解码模式必须成对比较（例如 `--draft dflash2` 对标开启 DFlash2 的竞品；基线非推测解码对标非推测解码），严禁单侧开启推测解码对比裸跑基线；
   - 尽量对齐量化族、上下文长度、`--max-new` 输出长度与 KV cache 配置；若存在跨量化或参数差异，必须在 Release Notes 的 `<details>` 中透明披露。
3. **可选：局域网 HTTP 镜像加速多机 Pre-release 验收**：
   多台测试机在同一局域网内验收同一 Pre-release 时，可只下载一次资产并在本地起只读静态 HTTP 服务，再通过安装器的 `POLYSTRATA_RELEASE_URL` 指向局域网镜像，避免重复拉取 GitHub 大包（安装器仍会严格按 `polystrata-manifest.txt` 校验全部 SHA-256）：
   ```bash
   # 在一台局域网主机拉取一次 Pre-release 资产并开启临时 HTTP 镜像
   mkdir -p /tmp/polystrata-stage
   gh release download vX.Y.Z-poly.N --repo simplexai-labs/PolyStrata --dir /tmp/polystrata-stage
   python3 -m http.server 8000 --directory /tmp/polystrata-stage

   # macOS / Linux 测试机指向局域网镜像
   curl -fsSL "http://<lan-host>:8000/polystrata-install.sh" | \
     POLYSTRATA_RELEASE_URL="http://<lan-host>:8000" sh
   ```
   ```powershell
   # Windows PowerShell 测试机指向局域网镜像
   $env:POLYSTRATA_RELEASE_URL = 'http://<lan-host>:8000'
   irm "$env:POLYSTRATA_RELEASE_URL/polystrata-install.ps1" | iex
   ```

---

## 4. 转正 Publish + Homebrew Tap 核验 + 回滚预案

### 4.1 转正为正式 Latest（自动触发 Homebrew Tap）

仅当第 3 节 Release Gate 全平台验收通过后执行：

```bash
gh release edit vX.Y.Z-poly.N \
  --repo simplexai-labs/PolyStrata \
  --prerelease=false \
  --latest
```

`gh release edit ... --prerelease=false --latest` 会触发 GitHub 的 `release: released` 事件，[`.github/workflows/homebrew-tap.yml`](../../../.github/workflows/homebrew-tap.yml) 已监听 `release: types: [published, released]` 并自动更新 `simplexai-labs/homebrew-tap`（编辑 Release Notes 触发的是 `edited`，不会误触发；同时工作流内置 **`releases/latest` 防降级门禁**与 `simplexai-labs/PolyStrata` 主仓库校验，确保旧版本转正或 API 瞬时异常时绝不降级 Tap）。

### 4.2 核验 `homebrew-tap.yml` 与公开端点

1. 等待 `release: [published, released]` 自动触发的 `Update Homebrew Tap` workflow 全绿。若因 token 或瞬时网络异常需手动补触发（或紧急回滚指定 tag），保留手动 `workflow_dispatch` 作为兜底：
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

### 4.3 Release Notes 模板（双层金字塔结构，可复制）

```markdown
## PolyStrata vX.Y.Z-poly.N

<1 句话定位：点明本版本的核心突破、适用硬件与最直接收益。>
Built from commit `<40-hex-sha>`.

### Highlights
- **<硬件型号，如 Apple M3 Ultra / M4 Max>:** <1 句可扫读核心收益与实测 `prev → new` 增幅>
- **<硬件型号，如 NVIDIA RTX 5090 / RTX 4090 / DGX Spark GB10>:** <1 句核心收益与实测数据>
- **<新模型或全模态能力，如 Vision / Omni (`strata-vision` / `strata-omni`)>:** <1 句核心变化>
- **<内存 / 上下文 / 推测解码，如 `--draft dflash2`>:** <1 句核心收益>
- **<打包 / 平台 / 易用性改进>:** <1 句核心变化>

### Performance — Tier 1: Longitudinal (`<prev-tag>` → `vX.Y.Z-poly.N`)

#### Apple Silicon (Metal / Metal 4)
| Host / Chip | Model & Quant | Metric | `<prev-tag>` | `vX.Y.Z-poly.N` | Delta |
| --- | --- | --- | ---: | ---: | ---: |
| <e.g., Mac Studio M3 Ultra 256 GB> | <Model / Quant> | Prefill / Decode (tok/s) | <old> | <new> | <+X%> |
| <e.g., MacBook Pro M4 16–36 GB> | <Model / Quant> | Prefill / Decode (tok/s) | <old> | <new> | <+X%> |

#### NVIDIA CUDA 13
| Host / GPU | Model & Quant | Metric | `<prev-tag>` | `vX.Y.Z-poly.N` | Delta |
| --- | --- | --- | ---: | ---: | ---: |
| <e.g., Linux x86_64 RTX 5090 32 GB> | <Model / Quant> | Prefill / Decode (tok/s) | <old> | <new> | <+X%> |
| <e.g., Windows 11 RTX 4090 24 GB / DGX Spark GB10> | <Model / Quant> | Prefill / Decode (tok/s) | <old> | <new> | <+X%> |

#### New Multimodal / Omni (`strata-vision` & `strata-omni`)
| Host / Backend | Workload | Latency / Throughput | Notes |
| --- | --- | ---: | --- |
| <e.g., Apple Silicon / CUDA 13> | <Image / Audio / Omni smoke> | <measured value> | <prompt / resolution / mode> |

### Performance — Tier 2: Focused Competitor Scenarios

> 同硬件、同推测模式对称比较（如 `--draft dflash2` 对标 DFlash2 竞品）；同时透明列出领先场景与取舍/落后场景。

| Scenario & Hardware | PolyStrata (`vX.Y.Z-poly.N`) | Competitor (`<engine @ version>`) | Takeaway (Wins & Trade-offs) |
| --- | ---: | ---: | --- |
| <Scenario A — Hardware> | <tok/s / VRAM> | <tok/s / VRAM> | **Leads:** <why PolyStrata wins here> |
| <Scenario B — Hardware> | <tok/s / VRAM> | <tok/s / VRAM> | **Trade-off:** <where competitor leads or memory/quality trade-off> |

<details>
<summary>Benchmark methodology, cross-quant notes & tuning flags</summary>

- **Hardware & software:** <exact chip/GPU, RAM/VRAM, OS, driver/CUDA/macOS SDK versions>
- **Idle-state hygiene:** verified free `MemAvailable` / `nvidia-smi` VRAM / macOS `memory_pressure` with zero competing workloads before every run.
- **Speculative decoding parity:** <exact `--draft` flags and matching competitor settings>
- **Cross-quant & tuning notes:** <explicit disclosure of any quant format differences, KV cache flags, context length, `--max-new`, and warmup runs>

</details>

### What's New
- **Engine & Backends:** <bullet>
- **Multimodal (`strata-vision` / `strata-omni`):** <bullet>
- **CLI & Packaging:** <bullet>
- **Bug Fixes:** <bullet>

### Install & Upgrade
- **macOS (Homebrew):** `brew update && brew upgrade simplexai-labs/tap/polystrata` (fresh install: `brew install simplexai-labs/tap/polystrata`)
- **macOS / Linux (`x86_64` & `aarch64`) one-line installer:**
  ```bash
  curl -fsSL https://github.com/simplexai-labs/PolyStrata/releases/latest/download/polystrata-install.sh | sh
  ```
- **Windows (`x86_64`, PowerShell 5.1+ / 7+) one-line installer:**
  ```powershell
  irm https://github.com/simplexai-labs/PolyStrata/releases/latest/download/polystrata-install.ps1 | iex
  ```
- **Existing CLI upgrade & health check:** `polystrata update` then `polystrata --version && polystrata doctor`

### Verification Scope & Known Limits
- **Verified on real hardware:** <Apple Silicon high-RAM + non-Ultra Mac, Linux CUDA 13, DGX Spark GB10 if applicable, Windows 11 CUDA 13 — isolated install, stripped-`PATH`/`env -i` zero missing libs, `doctor`, core text/vision/omni smoke, checksum parity>
- **macOS signing & notarization:** Developer ID signed; `Apple notarization verdict: Accepted`; `spctl --assess` passed; `min_macos=15.0` with weak-external Metal 4 symbols
- **Not tested / carry-over in this release:**
  - Windows AMD HIP 5-family packs: carried over from `<prev-tag>` / pending upload from a Windows host with ROCm SDK (mark actual status)
  - <any other untested GPU tiers or known limits>

### Included Assets

> **Manual download tip:** choose **`polystrata-*`** if you want the complete self-contained CLI bundle (bundled Python + `polystrata` CLI + engine + CUDA 13 runtime libs). Choose **`strata-poly-*`** only if you need the standalone engine archive for an existing install, `setup.py`, or manual binary replacement.

- **Windows x86_64 (CUDA 13):** `polystrata-windows-x86_64.zip` + `strata-poly-windows-x64-*.zip` (includes `cublas64_13.dll`, `cublasLt64_13.dll`; `cudart` is statically linked via `cudart_static.lib` on MSVC, so `cudart64_13.dll` is bundled only when dynamically imported)
- **Linux x86_64 (CUDA 13):** `polystrata-linux-x86_64.tar.gz` + `strata-poly-linux-x64-cuda13-*.tar.gz` (includes `libcublas.so.13`, `libcublasLt.so.13`, `libcudart.so.13`)
- **Linux aarch64 (CUDA 13, DGX Spark GB10 `sm_121`):** `polystrata-linux-aarch64.tar.gz` + `strata-poly-linux-aarch64-cuda13-*.tar.gz` (includes `libcublas.so.13`, `libcublasLt.so.13`, `libcudart.so.13`)
- **Linux x86_64 (AMD HIP, 5 families, when `include_linux_hip=true`):** `strata-poly-linux-x64-hip-{rdna4,rdna3,igpu,rdna2,rdna1}-*.tar.gz`
- **macOS arm64 (Metal / Metal 4):** `polystrata-macos-arm64.tar.gz` + `strata-poly-macos-arm64-*.tar.gz` (Developer ID signed & Apple notarized)
- **Installers & checksums:** `polystrata-install.sh`, `polystrata-install.ps1`, `polystrata-manifest.txt`, `SHA256SUMS.txt`

### Credits
Built on the [Strata](https://github.com/Niko1221/Strata) project. Thanks to all contributors and community hardware testers who reported measurements and regressions for this release.
```

### 4.4 失败与回滚预案

- **Pre-release 阶段失败（构建 / 签名 / 公证 / 校验任一失败）**：保持 `--prerelease` 状态，勿转正；`releases/latest` 与 Homebrew tap 不受影响。修复后用 `gh run rerun <run-id> --failed` 或重跑 workflow 覆盖上传。
- **Publish 后发现资产有误**：
  1. 立即将上一个健康版本重新标为 Latest（`gh release edit <prev-tag> --repo simplexai-labs/PolyStrata --latest`）；
  2. 必要时对问题版本补传修正资产（`--clobber`）并同步 `polystrata-manifest.txt`、`SHA256SUMS.txt` 与对应 `.sha256`；
  3. 若修改了 `polystrata-macos-arm64.tar.gz`，必须重跑 `sign-macos-polystrata.yml`（`upload=true`）后再手动触发 `homebrew-tap.yml`（`dry_run=false`）；
  4. 如需紧急回退 Homebrew Formula，直接向 `simplexai-labs/homebrew-tap` `main` 分支提交回滚 commit 或对 `<prev-tag>` 手动运行 `homebrew-tap.yml`。

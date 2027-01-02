<h1 align="center">PolyStrata</h1>

[English](README.md) · **简体中文** · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md) · [Türkçe](README.tr.md) · [한국어](README.ko.md) · [Magyar](README.hu.md)

<p align="center">独立自研的 C++/CUDA/HIP/Metal 推理引擎（非 <code>llama.cpp</code> 封装），专为普通 PC 与 Apple 芯片 Mac 上的大型 MoE 模型与 <code>/v1/realtime</code> 语音 + 视觉而设计 —— 无需另装 CUDA、免费、私密、MIT 开源。</p>

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img height="28" alt="Used by Linger" src="docs/media/used-by-linger.svg"></a></p>

<p align="center"><img src="docs/media/speed.svg" width="820" alt="PolyStrata v0.2.20-poly.20 Qwen4-35B-A3B 生成速度（统一 0–500 tok/s 比例尺）：RTX PRO 6000 492、RTX 4090 D 314、RTX 4060 Ti 104、RTX 5060 Laptop 76.7、Apple M5 Ultra 200.7、M5 Pro 106.5、M3 30.4、M5 16 GB 21.1 tok/s"></p>

<a id="install"></a>

## 安装

> **让 AI 编程助手帮你安装并自动调优：** 直接让 Claude Code、Cursor、Codex 或 Copilot 按 [docs/AI_SETUP.md](docs/AI_SETUP.md) 操作 —— 它会检查你的电脑、安装并验证合适的模型，并帮你跑完 `polystrata tune --fast`（也可搭配可选的 [MCP 服务](docs/MCP_SERVER.md)）。

### 第 1 步 — 安装 `polystrata`

**macOS（Apple 芯片，M1–M5）或 Linux（`x86_64` / `aarch64`）：**

```bash
# macOS（Homebrew）：
brew install simplexai-labs/tap/polystrata

# macOS 或 Linux（无需 sudo，强制 SHA-256 校验）：
curl -fsSL https://github.com/simplexai-labs/PolyStrata/releases/latest/download/polystrata-install.sh | sh
```

**Windows（`x86_64`，PowerShell 5.1+ / 7+，无需管理员权限）：**

```powershell
irm https://github.com/simplexai-labs/PolyStrata/releases/latest/download/polystrata-install.ps1 | iex
```

**AMD Radeon / Strix Halo：** `v0.2.20-poly.20` 包含上述 4 个核心安装包；AMD 用户请参考 [docs/AMD_HIP.md](docs/AMD_HIP.md) / [docs/STRIX_HALO.md](docs/STRIX_HALO.md)（当版本附带 HIP 包时一键脚本会自动识别）。

**下载加速（中国大陆 / 慢速网络）：** 模型下载支持设置 `HF_ENDPOINT` 镜像或加 `--source modelscope`（自动断点续传，见 [docs/INSTALL.md#options-without-questions](docs/INSTALL.md#options-without-questions)）。

**其他安装方式：** [GitHub Releases](https://github.com/simplexai-labs/PolyStrata/releases/latest) 直接下载（`tar.gz` / `.zip` + SHA-256 校验）· 源码编译（CMake、`./setup.sh` / `START-HERE.bat`）：[docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · 桌面应用：[Linger](https://github.com/simplexai-labs/linger/releases/latest) · 让 AI 帮你装：[docs/AI_SETUP.md](docs/AI_SETUP.md) · 完整文档：[docs/INSTALL.md](docs/INSTALL.md)。

### 第 2 步 — 启动模型（后台运行，无需另开终端）

```bash
# 后台下载并启动 Qwen4-35B-A3B（16 GB 内存：--family qwen4-gsq；语音+视觉：--family minicpmo）
polystrata setup --family qwen4 --yes -d

# 或在安装时顺带完成约 1–2 分钟硬件自动调优（推荐）
polystrata setup --family qwen4 --yes --autotune -d

# 或直接后台启动受支持的本地 GGUF（Qwen4、Muse-Glimmer、Qwen3.6、Gemma 4、LFM2.5、GLM 5.3、MiniCPM-o 5.5 等）
polystrata serve /path/to/model.gguf -d          # 透传引擎参数写在 -- 后，如 -- --batch 4

# 或后台启动已安装的模型
polystrata serve -d
```

随时用 `polystrata status` 查看状态、`polystrata stop` 停止服务。API 默认监听 `http://127.0.0.1:8080/v1`（仅本机访问；局域网共享请加 `--host 0.0.0.0 --api-key <secret>`）。首次加载模型将权重映射到内存/显存，可能需要 1–3 分钟。

### 第 3 步 — 为你的电脑自动调优（推荐，约 1–2 分钟）

```bash
# 探测显卡/内存、实测无损加速项并保存硬件指纹配置
polystrata tune --fast

# 仅预览将测试哪些配置，不加载模型（0 MiB 显存占用）
polystrata tune --probe-only --dry-run
```

自动调优默认保存**严格无损**（`T=0` 逐 token 一致）配置，后续每次启动通过 `--profile auto` 自动生效。想进一步压榨极限速度，可显式运行 `polystrata tune --fast --preset max-speed` 并以 `--profile max-speed` 启动。随时可用 `--profile off`（或 `STRATA_PROFILE=off`）关闭，完整说明见 [docs/AUTOTUNE.md](docs/AUTOTUNE.md)。

### 第 4 步 — 连接编程智能体或应用（同一终端）

```bash
polystrata claude     # Claude Code（不修改 ~/.claude/settings.json）
polystrata codex      # OpenAI Codex CLI（走 /v1/responses）
polystrata opencode   # OpenCode（通过临时 OPENCODE_CONFIG_CONTENT 注入）
```

由于 `-d` 在后台运行服务，你可以留在同一个终端直接执行。若已安装模型但服务未启动，`polystrata claude | codex | opencode` 会自动在后台拉起它（加 `--no-auto-start` 可禁用，用 `polystrata stop` 停止）。即使 `~/.claude/settings.json` 中已有云端 `env` 配置，`polystrata claude` 也只会在当前进程使用临时 `0600` `--settings` 覆盖，不改动磁盘原文件。任何兼容 OpenAI 或 Anthropic 的应用都可连接 `http://127.0.0.1:8080/v1`（`/v1/messages`，浏览器监控页：`http://127.0.0.1:8080`）。随时运行 `polystrata doctor` 检查环境或 `polystrata update --check` 检查更新（Homebrew 安装请用 `brew upgrade polystrata`）。

<p align="center"><img src="docs/media/claude-code-demo.gif" width="820" alt="终端里的 Claude Code，旁边是 PolyStrata 的 API Monitor"><br>
<sub>Claude Code 接 Qwen3.6-35B-A3B UD-Q3_K_M，在 8 GB 显卡的笔记本上，原速：给一个小程序加 <code>--json</code> 选项，写测试，跑测试。服务器启动时已经读过 Claude Code 的系统提示词（<code>"warm_start": true</code>）。</sub></p>

## 速度有多快？

一个 token 大约相当于 ¾ 个英文单词。每秒 60 个 token 已经比你的阅读速度还快。

- **写回答：** 对话中回复出现的速度。
- **读提示：** 读入文档、代码或聊天记录的速度。

以下为 `v0.2.20-poly.20` 发布实测（默认配置，按标注使用 `--kv q8_0` / `--kv nvfp4`）。各规格完整数据、采样条件与 NIAH 长上下文验证见对应模型页。

| 模型 | 硬件 | 规格 / 格式 | 写回答（tok/s） | 读提示（tok/s） | 上下文 / 备注 | 详情 |
| --- | --- | --- | ---: | ---: | --- | --- |
| Qwen4-35B-A3B | NVIDIA RTX 5060 Laptop（8 GB，Windows 11） | `UD-IQ2_XS`（`--kv q8_0`，MTP） | `64.1`（4K）/ `67.1`（64K）/ `76.7`（128K） | `1,110`（4K）/ `1,582`（64K）/ `969`（128K） | 峰值显存 `6.4 GiB`，`0` OOM；`GSQ-RCO-IQ3_S` 4K `100.2` 见 [qwen4.md](docs/models/qwen4.md) | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | NVIDIA RTX 4060 Ti（16 GB，Windows 11） | `UD-Q4_K_XL` / `NVFP4`（`--kv q8_0`） | `91`（4K）/ `80`（64K；`+DF2`：`95`）/ `121`（128K） | `3,182`（4K）/ `5,307`（64K；`+DF2`：`5,351`）/ `5,194`（128K） | `NVFP4` 64K：写 `104` / 读 `5,638`；`2×32K` 共享耗时 `6.79 s`（`NVFP4`）/ `7.75 s`（`UD-Q4`） | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | NVIDIA RTX 4090 D（24 GB，Linux） | `GSQ-RCO-IQ3_S` / `UD-Q4_K_XL`（`--kv nvfp4`） | `314`（64K）/ `270`（210K） | `13,268`（64K）/ `12,866`（210K） | `UD-Q4_K_XL` 部分缓存弹性 KV：64K PP `13,895` / 210K PP `14,238`（`0` OOM、`0` swap） | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | NVIDIA RTX PRO 6000 Blackwell（96 GB，Linux） | `UD-Q4_K_XL` + DFlash2 / `NVFP4`（`--kv nvfp4`） | `492`（4K）/ `399–408`（64K） | `17.5–18.2K`（4K）/ `22.8–23.1K`（64K） | 显存 `33.4 GiB`，启动 `11.3 s`；`64×256K`（`16.35M` tok，75% 共享）：单用户中位 `76.5 tok/s`、`44.6 ms` p95、`51.3 GiB` 显存、总耗时 `212.0 s` | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | NVIDIA DGX Spark（GB10，128 GB 统一内存，Linux aarch64） | `UD-Q4_K_XL` | `111.5–135.8`（128K / 10K 编程） | `5,009`（4K）/ `5,213`（64K）/ `5,000`（128K） | `C=32` 批量 MTP：`631.7 tok/s`（`+63.7%`） | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | Apple M5（16 GB）/ M3（24 GB），macOS Metal | `GSQ-RCO-IQ3_XXS`（`--kv q8_0`） | M5 16 GB：`21.1`（4K）/ `14.9`（64K）；M3 24 GB（`+DF2`）：`30.4`（4K）/ `14.2`（64K） | M3 24 GB：`280.8`（4K）/ `226.0`（64K） | M5 16 GB `0.00 MiB` swap；M3 24 GB 自动 `--ple-direct`（显存命中 `99.8%`）；M4 16 GB 实测见 [qwen4.md](docs/models/qwen4.md) | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | Apple M5 Pro（64 GB，macOS Metal） | `UD-Q4_K_XL` + DFlash2（`--kv nvfp4`） | `106.5`（4K） | `3,338`（4K） | `0.00 MiB` swap；`4×128K` 总耗时 `73.7 s`（合计 `14.4`） | [Qwen4](docs/models/qwen4.md) |
| Qwen4-35B-A3B | Apple M5 Ultra（256 GB 统一内存，macOS Metal 4） | `UD-Q4_K_XL` + DFlash2（`--kv nvfp4`） | `200.7`（4K）/ `182.5`（64K） | `11,175`（4K）/ `12,429`（64K） | macOS 26+ 默认开启原生 Metal 4；`64×256K` 75% 共享 `11,572` PP / `13,283` 合计 / `15.5 ms` p95；`4×128K` 总耗时 `24.1 s` | [Qwen4](docs/models/qwen4.md) |
| Muse-Glimmer-1.5-30B | Apple M5 Pro（64 GB）/ RTX 4090 D（24 GB）/ DGX Spark | `UD-Q4_K_XL` + DFlash2（`--kv q8_0`） | M5 Pro 32K：`33.9`；4090 D（`T=0`）：`345`（4K）/ `115`（64K）；DGX Spark：`62.8` | M5 Pro 32K：`440.6`；DGX Spark：`3,128.4` | M5 Pro `0` swap（草稿 `1.90 ms/rd`）；RTX PRO 6000 `4×4K` 最大延迟 `19.6 ms`（较 `poly.19` `-83.0%`） | [Muse-Glimmer](docs/models/muse.zh-CN.md) |

### 全双工语音与视觉（`/v1/realtime`）

MiniCPM-o 5.5 35B-A3B（`--family minicpmo`）协同运行 `strata-poly` + `strata-vision` + `strata-omni`，通过 `/v1/realtime` 提供实时语音与 1 fps 视觉交互：

| 硬件 | 首音 / 延迟 | 实时语音（Token2Wav） | 峰值内存 / Swap |
| --- | --- | --- | --- |
| **NVIDIA RTX 5060 Laptop（8 GB，Windows 11，CUDA 13）**（`mix_q3gud_im` + Vision + `strata-omni.exe`） | 首音 `828 ms`（最低 `765 ms`），打断 `63 ms`，端到端 `2.27×` 实时，`0 ms` 欠载 | `15.5×` 实时（`RTF 0.0646`） | 峰值显存 `6.29 GiB`（剩余 `1.6 GiB`），`0` OOM |
| **NVIDIA RTX 4090 D（24 GB）/ RTX PRO 6000（96 GB，Linux CUDA 13）**（`Q4_K_M` + Vision + `strata-omni`） | 4090 D：热态 `433.4–443.1 ms`（`ttfa_first_tokens=4` 时 `266.0 ms`），视觉 TTFT `0.38 s` | `28.8×`（4090 D）/ `33.4×`（PRO 6000）实时 | omni `2.34` / `2.49 GiB`（LLM+Vis `22.8` / `28.9 GiB`）；RTX 4060 Ti 16 GB：`20.7×` / `12.8 GiB` |
| **Apple M5 Pro（64 GB）/ M5（16 GB），macOS Metal**（`Q4_K_M` / `mix_q3gud_im` + `strata-omni`） | M5 Pro 64 GB：10 分钟 1 fps 浸泡 `P50 138.7 ms` / `P95 195.2 ms`，`first_audio_ms 776.8–840.7 ms`；M5 16 GB：`P50 368.3 ms` | `~14×`（M5 Pro，`RTF 0.069–0.073`）/ `~8×`（M5 16 GB，`RTF 0.117–0.129`） | M5 Pro：`0.0 MiB` swap（`20.8 + 4.0 GiB`）；M5 16 GB：文本/视觉/T2W `0` swap（`8.5 + 4.4 GiB`），60 单元 1 fps 浸泡 `+136.9 MiB` |

**在你的电脑上测速：** 运行 `polystrata benchmark --prompt-tokens 24000 --markdown`（自动连接运行中的服务并输出可复制的 Markdown 表格；测法与[和 llama.cpp 对比](docs/COMMUNITY_BENCHMARKS.md#comparing-with-llamacpp)）。完整 `/v1/realtime` 说明：[docs/REALTIME.md](docs/REALTIME.md) · 浏览器语音演示：[examples/realtime-demo/](examples/realtime-demo/README.md)。

<details>
<summary>其他已支持模型 —— 速度表（另外 14 个模型）</summary>

| 模型 | 8 GB 显卡笔记本<br>写回答 / 读提示 | RTX 4090 D<br>写回答 / 读提示 | 详情 |
| --- | ---: | ---: | --- |
| LFM2.5-24B-A2B | 86 / 4,035 | 365 / 16,669 | [LFM2.5](docs/models/lfm25.zh-CN.md) |
| Flint 40B-A2.5B | 64 / 2,643 | 166 / 6,301 | [Flint](docs/models/flint.zh-CN.md) |
| Qwen3.6-35B-A3B | 106 / 2,483 | 374 / 10,672 | [Qwen3.6](docs/models/qwen36.zh-CN.md) |
| Clover-35B-A3B-Preview | 83 / 2,242 | 250 / 9,891 | [Clover](docs/models/clover.zh-CN.md) |
| Ornith 1.5 | 87 / 2,362 | 273 / 10,038 | [Ornith](docs/models/ornith.zh-CN.md) |
| Gemma 4 26B-A4B | 92 / 2,187 | 281 / 7,575 | [Gemma 4](docs/models/gemma4.zh-CN.md) |
| Tiel Coder 35B-A3B | 89 / 2,517 | 311 / 10,774 | [Tiel Coder](docs/models/tiel.zh-CN.md) |
| MiniCPM-V 4.7 35B-A3B | 79 / 2,263 | 263 / 10,121 | [MiniCPM-V](docs/models/minicpmv.zh-CN.md) |
| Kolibri 1 | 66 / 851 | 157 / 3,276 | [Kolibri 1](docs/models/kolibri.zh-CN.md) |
| GLM 5.3 Flash | 需 32 GB 显卡 | 需 68 GB 内存 | [GLM](docs/models/glm.zh-CN.md) |
| DeepSeek V4 Flash | 需 32 GB 显卡 | 需 80 GB 内存 | [DeepSeek](docs/models/deepseek.zh-CN.md) |
| Inkling 2 Mini | 53 / 892 | 221 / 3,106 | [Inkling 2 Mini](docs/models/inkling.md) |
| Groot 19B-A3B 261023 | 97 / 2,785 | 330 / 10,919 | [Groot](docs/models/groot.md) |
| Hy4-Flash | 需 64 GB 内存 | 需 64 GB 内存 | [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) |

笔记本：RTX 4070 Laptop（8 GB）、Core i7-14700HX、32 GB 内存。工作站：RTX 4090 D（24 GB）、Xeon Gold 6330、62 GB 内存。Flint 在笔记本上用 UD-Q3_K_XL，工作站上用 UD-Q4_K_XL；Kolibri 1 两台都用 Q2_K。Qwen3.8-Flash-Next（RTX 5070 12 GB，64 GB 内存，IQ2_XS）：写 79、读 32K 提示 2,090（[Qwen3.8](docs/models/qwen38.zh-CN.md)）。Hy4-Flash（RTX 5090）：写 90–111、读 128K 提示 1,694。更多说明：[docs/BACKENDS.md#benchmark](docs/BACKENDS.md#benchmark) 与[社区数据](docs/COMMUNITY_BENCHMARKS.md#the-models-polystrata-adds)。

</details>

<details>
<summary>占多少内存（低内存与锁页细节）</summary>

`strata-poly` 不再在系统内存里重复保留已经装入显存的权重（Qwen3.6-35B-A3B 读完 32K 提示后，Windows 从 17.9 GiB 降到 13.1 GiB，Linux 从 17.8 GiB 降到 12.6 GiB）。显卡外的专家放不进空闲内存时，引擎会自动以“空闲内存减 4 GiB”为预算留住最常用专家，其余按需从 SSD 读取。可在 `strata-<model>.json` 中用 `"--ram-experts-mib", "6144"`（更小上限）、`"-1"`（全部映射）或 `"--lock-experts"`（锁在内存中）覆盖。完整实测见 [docs/BACKENDS.md#less-of-the-pcs-ram-and-vram](docs/BACKENDS.md#less-of-the-pcs-ram-and-vram)（英文）。

</details>

<p align="center"><img src="docs/media/linger-inkling-3d.gif" width="820" alt="Linger 接 PolyStrata 写出一个 3D 村庄"><br>
<sub><a href="https://github.com/simplexai-labs/linger">Linger</a> 接 PolyStrata：Inkling 2 Mini UD-Q3_K_XL 在 8 GB 显卡的笔记本上，每秒约 33 个 token，用 three.js 写出一个低多边形村庄的单文件网页，Linger 直接打开。</sub></p>

<a id="what-you-need"></a>

## 你需要什么

- **[Qwen4-35B-A3B](docs/models/qwen4.md)：** NVIDIA RTX 20–50（8 GB 起）、AMD Radeon（HIP）或 Apple 芯片（M1–M5 Metal）；内存 16–48 GB（32 GB+ 推荐 `UD-Q4_K_XL`；16 GB 起可选 GSQ-RCO）。
- **[Muse-Glimmer-1.5-30B](docs/models/muse.zh-CN.md)：** NVIDIA CUDA（4-bit GGUF / NVFP4 推荐 24 GB+ 显存）或 Apple 芯片 Metal（`Apple9`/`Apple10`，32 GB+；64 GB+ 启用校准默认配置）。当前通过本地 GGUF 或 NVFP4 权重启动。
- **[MiniCPM-o 5.5 35B-A3B](docs/REALTIME.md)：** 全双工语音 + 视觉（`/v1/realtime`）；`strata-omni` 已支持 Apple 芯片 Metal（M1–M5）与 NVIDIA CUDA（Windows/Linux，8 GB+ 显卡约占 `1.9–2.4 GiB` 副模型显存）加速，16–28 GB 内存。
- **[Qwen3.8-Flash-Next](docs/models/qwen38.zh-CN.md) 与 [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18)：** NVIDIA 或 AMD（Qwen3.8 需 12 GB+，Hy4-Flash 需 8 GB+），32–64 GB+ 内存；运行在 Strata 项目的引擎上。
- **完整模型目录与选型：** [docs/MODELS.md](docs/MODELS.md) · 多卡：[docs/MULTI_GPU.md](docs/MULTI_GPU.md) · Mac：[docs/MAC.md](docs/MAC.md) · 完整硬件要求：[docs/INSTALL.md#what-you-need](docs/INSTALL.md#what-you-need)。

<details>
<summary>全部 18 个模型兼容表</summary>

| 模型 | 显卡 | 内存（默认规格） | 硬盘 | 系统 |
| --- | --- | --- | --- | --- |
| **[Qwen4-35B-A3B](docs/models/qwen4.md)** | NVIDIA RTX 20–50（8 GB+）、AMD Radeon（HIP）、Apple 芯片（M1–M5 Metal） | 16–48 GB（`UD-IQ2_XS` / `GSQ-RCO-IQ2_S` 16 GB 起；32 GB+ 推荐 `UD-Q4_K_XL`） | 24.5–63.4 GB（Unsloth）；13.4–16.6 GB + 21.8 GB PLE（GSQ-RCO）；看图 +0.9 GB | Windows、Linux、Mac |
| **[Muse-Glimmer-1.5-30B](docs/models/muse.zh-CN.md)** | NVIDIA CUDA（推荐 24 GB+）或 Apple 芯片 Metal（`Apple9`/`Apple10`，32 GB+） | 30B 稠密权重建议完整常驻显存/统一内存 | 约 17–32 GB | Windows、Linux、Mac |
| **[MiniCPM-o 5.5 35B-A3B](docs/REALTIME.md)**（实验性，全双工语音 + 视觉） | Apple 芯片（M1–M5 Metal）与 NVIDIA CUDA（Windows/Linux，`8 GB+`；`strata-omni` 加速，约 `1.9–2.4 GiB` 副模型显存） | 约 16–28 GB（`mix_q3gud_im` 16 GB 起；32 GB+ 推荐 `Q4_K_M`） | 15.5–36.9 GB LLM + 1.1 GB 视觉 + 2.4 GB 音频/TTS/Token2Wav | Mac、Windows、Linux |
| [Qwen3.8-Flash-Next](docs/models/qwen38.zh-CN.md) | NVIDIA RTX 20–50，或 AMD RX 6800/6900、7700–7900、9060/9070、AI PRO R9700（12 GB+） | 32 GB+（64 GB 可跑全部规格） | 约 80 GB | Windows、Linux |
| [GLM 5.3 Flash](docs/models/glm.zh-CN.md) | NVIDIA RTX 20+（只在 32 GB 显卡上测过） | 配 32 GB 显卡 96 GB | 79–114 GB（SSD） | Linux |
| [DeepSeek V4 Flash](docs/models/deepseek.zh-CN.md) | NVIDIA RTX 20+（只在 32 GB 显卡上测过） | 配 32 GB 显卡 72 GB | 91 GB（SSD） | Linux |
| [LFM2.5-24B-A2B](docs/models/lfm25.zh-CN.md) | NVIDIA RTX 20+（8 GB+） | 配 8 GB 显卡约 20 GB | 11–25 GB | Windows、Linux、Mac（测试版） |
| [Flint 40B-A2.5B](docs/models/flint.zh-CN.md) | NVIDIA RTX 20+（8 GB+） | 配 8 GB 显卡约 22 GB | 18–42 GB | Windows、Linux |
| [Qwen3.6-35B-A3B](docs/models/qwen36.zh-CN.md) | NVIDIA RTX 20+（8 GB+）；AMD 测试版 | 配 8 GB 显卡约 21 GB | 13–23 GB | Windows、Linux、Mac（测试版） |
| [Clover-35B-A3B-Preview](docs/models/clover.zh-CN.md) | NVIDIA RTX 20+（8 GB+） | 配 8 GB 显卡约 20 GB | 13–21 GB | Windows、Linux |
| [Ornith 1.5](docs/models/ornith.zh-CN.md) | NVIDIA RTX 20+（8 GB+）；AMD 测试版 | 配 8 GB 显卡约 22 GB | 14–24 GB | Windows、Linux |
| [Gemma 4 26B-A4B](docs/models/gemma4.zh-CN.md) | NVIDIA RTX 20+（8 GB+）；AMD 测试版 | 配 8 GB 显卡约 18 GB | 11–17 GB | Windows、Linux |
| [Tiel Coder 35B-A3B](docs/models/tiel.zh-CN.md) | NVIDIA RTX 20+（8 GB+）；AMD 测试版 | 配 8 GB 显卡约 21 GB | 14–23 GB | Windows、Linux |
| [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.zh-CN.md) | NVIDIA RTX 20+（8 GB+）；AMD 测试版 | 配 8 GB 显卡约 25 GB | 16–29 GB | Windows、Linux |
| [Kolibri 1](docs/models/kolibri.zh-CN.md) | NVIDIA RTX 20+（8 GB+） | 配 8 GB 显卡约 33 GB | 29–48 GB | Windows、Linux |
| [Groot 19B-A3B 261023](docs/models/groot.md)（实验性） | CUDA/HIP；Q4_K_M 文字在 8 GB RTX 5060 实测（7.05 GiB 显存、21.8 GiB 内存） | 配 8 GB 显卡约 17 GB（Q4_K_M） | 12.5–20.2 GB（看图 +0.9 GB） | Windows、Linux（图片、Q6_K、Q8_0 未验证） |
| [Inkling 2 Mini](docs/models/inkling.md)（实验性） | NVIDIA 8 GB+（在 RTX 4090 D 与 8 GB RTX 4070 Laptop 跑过） | 配 8 GB 显卡约 21 GB（UD-Q4_K_XL） | 9–18 GB | Windows、Linux、Mac（测试版） |
| [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) | NVIDIA V100–RTX 50（8 GB+）；AMD RX 6000–9000 / Strix Halo；Intel Arc | 64 GB+（SQ-64）、96 GB（SQ-96）、128 GB（SQ-128） | 130–181 GB（SSD） | Windows、Linux、Mac |

内存为安装程序估算；显卡越大所需内存越少。两到三张显卡可分担同一模型（[docs/MULTI_GPU.md](docs/MULTI_GPU.md)）。

</details>

<a id="which-model-should-i-pick"></a>

## 该选哪个模型

运行 `polystrata setup`（例如 `polystrata setup --family qwen4`）时直接按回车即可采用适合你内存和显卡的推荐规格，也可以用 `--family <名称>` 和 `--model <规格>` 手动指定。

<details>
<summary>各模型默认规格与备选量化表（18 个模型）</summary>

| 模型 | 安装程序默认 | 内存更少时 | 其他规格（`--model`） |
| --- | --- | --- | --- |
| **[Qwen4-35B-A3B](docs/models/qwen4.md)** | `UD-Q4_K_XL`（32 GB+）；GSQ-RCO `IQ3_XXS`（`qwen4-gsq` / `qwen4-gsq-swift`） | `UD-IQ2_XS`、`UD-Q2_K_XL`、`UD-Q3_K_XL`、`IQ2_S`、`Q2_K_XL` | `UD-IQ4_XS`、`UD-Q6_K_XL`、`UD-Q8_K_XL`、`IQ3_S`、本地 `qwen4-nvfp4` |
| **[Muse-Glimmer-1.5-30B](docs/models/muse.zh-CN.md)** | 本地 GGUF（`Q4_K_M`、`Q8_0`）或通过 `muse_nvfp4_gguf.py` 转换的 NVFP4 | — | 见 [docs/models/muse.zh-CN.md](docs/models/muse.zh-CN.md) |
| **[MiniCPM-o 5.5 35B-A3B](docs/REALTIME.md)**（`--family minicpmo`） | `Q4_K_M`（21.2 GB） | `mix_q3gud_im`（15.5 GB） | `Q8_0`（36.9 GB） |
| [Qwen3.8-Flash-Next](docs/models/qwen38.zh-CN.md) | 32 GB：Coder；48–64 GB：IQ2_XS；96 GB+：IQ3_S | — | Q2_0、IQ3_XXS、Unsloth 4–8 bit |
| [GLM 5.3 Flash](docs/models/glm.zh-CN.md) | 3.0BIT | UD-IQ2_XXS、REAP50-Q3_K_M | — |
| [DeepSeek V4 Flash](docs/models/deepseek.zh-CN.md) | UD-IQ2_XXS | — | — |
| [LFM2.5-24B-A2B](docs/models/lfm25.zh-CN.md) | UD-Q4_K_XL | UD-Q3_K_XL | QAD-Q4_0、UD-Q6_K_XL、Q8_0 |
| [Flint 40B-A2.5B](docs/models/flint.zh-CN.md) | UD-Q4_K_XL（约 40 GB+） | UD-Q3_K_XL | UD-Q6_K_XL、Q8_0 |
| [Qwen3.6-35B-A3B](docs/models/qwen36.zh-CN.md) | UD-Q3_K_M | UD-Q2_K_XL | UD-Q4_K_M |
| [Clover-35B-A3B-Preview](docs/models/clover.zh-CN.md) | Q3_K_M | APEX-I-NANOPLUS | Q4_K_M |
| [Ornith 1.5](docs/models/ornith.zh-CN.md) | APEX-I-COMPACT | APEX-I-MINI | APEX-I-QUALITY |
| [Gemma 4 26B-A4B](docs/models/gemma4.zh-CN.md) | UD-Q3_K_M | UD-Q2_K_XL | UD-Q4_K_M、QAT-UD-Q4_K_XL |
| [Tiel Coder 35B-A3B](docs/models/tiel.zh-CN.md) | UD-Q3_K_XL | UD-IQ3_XXS | UD-Q4_K_XL |
| [MiniCPM-V 4.7 35B-A3B](docs/models/minicpmv.zh-CN.md) | Q4_K_M | mix_q3gud_im | Q6_K |
| [Kolibri 1](docs/models/kolibri.zh-CN.md) | Q4_K_M（约 48 GB+） | Q2_K | Q3_K_M |
| [Groot 19B-A3B 261023](docs/models/groot.md) | Q4_K_M | — | Q6_K、Q8_0 |
| [Inkling 2 Mini](docs/models/inkling.md) | UD-Q4_K_XL | UD-Q3_K_XL | UD-Q2_K_XL |
| [Hy4-Flash](https://github.com/Niko1221/Strata/releases/tag/v0.2.18) | SQ-64（64 GB+）、SQ-96（96 GB+）、SQ-128（128 GB+） | — | — |

</details>

## 使用方法

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img src="docs/media/linger-desktop.jpg" width="900" alt="Mac 上的 Linger：聊天室里智能体汇报进度，旁边是它们正在操作的 Chrome 窗口"></a><br>
<sub><a href="https://github.com/simplexai-labs/linger">Linger</a>：多个智能体共用一台电脑，用的是你已经登录好的浏览器。图片来自 Linger 项目。</sub></p>

- **桌面应用：** [Linger](https://github.com/simplexai-labs/linger/releases/latest)（macOS Apple 芯片、Windows、Linux）直接对接 PolyStrata 运行本地智能体。
- **后台服务与终端：** `polystrata serve -d` / `status` / `stop`、`polystrata chat`（或 `polystrata --model <name>`）、`polystrata --list-models` 和 `polystrata benchmark --prompt-tokens 24000 --markdown`（[更多](docs/INSTALL.md#the-terminal)）。
- **硬件自适应调优：** `polystrata tune --fast`（或安装时传 `--autotune`）保存已验证无损配置并通过 `--profile auto` 自动生效；可显式切到 `--profile max-speed` 或用 `--profile off` 关闭（[docs/AUTOTUNE.md](docs/AUTOTUNE.md)）。
- **浏览器监控页：** 打开 `http://127.0.0.1:8080` 查看实时 GPU/CPU/内存、**Requests**（[API 请求监视器](docs/DETAILS.md#api-request-monitor)）、**About**，并可在已安装模型之间切换。
- **API 与思考强度：** OpenAI 兼容地址为 `http://127.0.0.1:8080/v1`，Anthropic Messages 为 `/v1/messages`，OpenAI Responses 为 `/v1/responses`（[配置方法](docs/DETAILS.md#the-responses-api-and-codex-cli)），以及供 MiniCPM-o 5.5 全双工语音 + 视觉使用的 OpenAI Realtime WebSocket **`/v1/realtime`**（与原生 `/v1/duplex/ws`，[docs/REALTIME.md](docs/REALTIME.md)、[浏览器语音演示](examples/realtime-demo/README.md)）。在客户端将推理强度设为 **off**、**low**、**medium** 或 **high**。
- **局域网访问：** `polystrata serve -d --host 0.0.0.0 --api-key <secret>`。监听地址超出 `127.0.0.1` 时务必设置 API key。
- **进阶调优与目录：** 单卡 arena 可选参数见 [docs/DETAILS.md#optional-arena-tuning-on-one-card](docs/DETAILS.md#optional-arena-tuning-on-one-card)（英文）。文件位置、看图与批处理：[文件存放位置](docs/INSTALL.md#where-things-are-stored)、[docs/DETAILS.md](docs/DETAILS.md#using-it)、[docs/BATCHING.md](docs/BATCHING.md)。

## 出问题了？

- **首次启动很慢或短时间无响应。** 权重正在加载到内存/显存，通常需要 1–3 分钟。如果超过 10 分钟仍无反应，关闭其他程序或换更小的规格。
- **下载中断。** 重新运行 `polystrata setup`（源码版重新运行 `START-HERE.bat` / `./setup.sh`），会自动断点续传。
- **速度极慢、硬盘灯常亮或提示 “engine stopped unexpectedly”。** 可用内存不足。关闭浏览器等占用内存的程序，或换更小的量化规格（`Q2_0` 或 `IQ2_XS`）。
- **提示 8080 端口已被占用。** 运行 `polystrata status` / `polystrata stop` 检查，或者加上 `--port 8081`。

更多排查方法：[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) · 提交问题请附上 `strata-<model>.log`（[位置](docs/INSTALL.md#where-things-are-stored)）：[Issues](https://github.com/simplexai-labs/PolyStrata/issues) · 安全漏洞私下报告：[SECURITY.md](SECURITY.md)。

<a id="how-does-it-work"></a>

## 它是怎么工作的？

这类模型通常需要数百 GB 显存的服务器，而普通电脑只有 8–32 GB。PolyStrata 让它们装得下的办法是**把工作分摊到整台电脑上**。可以想象一个厨房：常用的东西放在台面上，其余的放在储藏室里。

**底层原理：**

- **显存常驻热专家缓存 + 分级内存/NVMe 流式调度：** 已加载到显存的权重不再在系统内存中重复占用，自动按空闲内存做预算并动态调整热专家。
- **原生 CUDA/HIP/Metal MoE 与量化内核 + 投机解码：** 内置 MTP、DFlash2 与 suffix-lookup 草稿推理。
- **持久化前缀/对话 KV 缓存与全双工多模态运行时：** `strata-poly`、`strata-vision` 以及面向 `/v1/realtime` 的 `strata-omni`。

深入阅读：[docs/DETAILS.md](docs/DETAILS.md) · [论文（PDF）](docs/paper/Strata-Paper.pdf) · 模型架构图：[docs/HOW_IT_WORKS_MODELS.zh-CN.md](docs/HOW_IT_WORKS_MODELS.zh-CN.md)。

## 基于 PolyStrata 构建

<p align="center"><a href="https://github.com/simplexai-labs/linger"><img src="https://raw.githubusercontent.com/simplexai-labs/linger/main/assets/linger-story.webp" width="820" alt="28 秒看懂 Linger：它装好本地模型、连上你的应用，把邮件和会议变成记忆，发邮件前先问你。"></a><br>
<sub>28 秒看懂 Linger：它装好本地模型、连上你的应用，把邮件和会议变成记忆，发邮件前先问你。</sub></p>

**[Linger](https://github.com/simplexai-labs/linger)** 是一个完全运行在你电脑上的开源个人智能体，本地模型跑在 PolyStrata 上。它能在你的各个应用里查找所需信息、记住重要事项，并在你不在时完成任务。[文档](https://docs.heylinger.com/) · [GitHub](https://github.com/simplexai-labs/linger)

你也基于 PolyStrata 做了东西？开一个 [issue](https://github.com/simplexai-labs/PolyStrata/issues)，我们会把它加到这里。

## 致谢与许可证

PolyStrata 由 [VecSzn](https://github.com/VecSzn) 创建，基于 Niko1221 和各位贡献者的 [Strata](https://github.com/Niko1221/Strata)，并使用了 [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) 的部分代码。常见问题：[docs/FAQ.md](docs/FAQ.md)（英文）。

- Qwen4-35B-A3B 来自 [Qwen 团队](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Unsloth、[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)、[UkisAI](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF)；可选 DFlash2 草稿模型由 [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) 与 [nxtlvltech](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B) 提供）；Muse-Glimmer-1.5-30B 来自 Meta。
- Qwen3.8-Flash-Next 来自 [Qwen 团队](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)（[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)、UkisAI Swift 1.5、Unsloth）；Hy4-Flash 来自腾讯。
- GLM 5.3 Flash（[neuralll](https://huggingface.co/neuralll/GLM-5.3-Flash-GSQ-RCO-3.0bit-Q4Kattn-GGUF)、Unsloth、patrickbdevaney）；Qwen3.6-35B-A3B（Qwen 团队）、Gemma 4（Google）和 DeepSeek V4 Flash（DeepSeek）均使用 [Unsloth](https://huggingface.co/unsloth) 的量化版本；LFM2.5-24B-A2B（[Liquid AI](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B)、Unsloth、QAD-Q4_0）；Flint 40B-A2.5B（[Recursive](https://huggingface.co/RecursiveSI/flint)、Unsloth）；Inkling 2 Mini（[Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini)、Unsloth）。
- Groot 19B-A3B 261023（GrootTeam、[bartowski](https://huggingface.co/bartowski/GrootTeam_Groot-19B-A3B-261023-GGUF)）；Kolibri 1（[Aleph Alpha](https://huggingface.co/Aleph-Alpha/Kolibri-1)、[Hob-forge](https://huggingface.co/Hob-forge/Kolibri-1-GGUF)）；Clover-35B-A3B-Preview（[DiffuSpace](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview)、[maternion](https://huggingface.co/maternion/Clover-35B-A3B-Preview-GGUF)、IsValorum 的 APEX）；Ornith 1.5（ornith-ai、[mudler](https://huggingface.co/mudler/Ornith-1.5-35B-A3B-APEX-MTP-GGUF)）；Tiel Coder 35B-A3B（[peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP)，由 [u/Sensitive_Song4219](https://www.reddit.com/r/LocalLLM/comments/1x22inc/comment/pf3r111/) 发现）；MiniCPM-V 4.7 35B-A3B（[OpenBMB](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf)，由 [iMilnb](https://github.com/iMilnb) 接入 PolyStrata）与 MiniCPM-o 5.5 35B-A3B（[OpenBMB](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf)）。

完整致谢：[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits)。PolyStrata 以 [MIT 许可证](LICENSE)开源。少数部分和每个模型有各自的许可证（[具体是哪些](docs/HOW_IT_WORKS.md#license)）。

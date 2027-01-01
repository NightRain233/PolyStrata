# Muse-Glimmer-1.5-30B

返回 [README.zh-CN.md](../../README.zh-CN.md)

**Muse-Glimmer-1.5-30B** 是 Meta 发布的 30B 稠密多模态 Transformer 模型（GGUF `general.architecture` 为 `muse-glimmer` /
`muse_glimmer`，52 层，混合滑动窗口注意力 SWA + 全局注意力，带逐头 QK-norm、sigmoid 注意力输出门控和稠密 SwiGLU FFN）。
与 PolyStrata 支持的 MoE 模型不同，它每个 token 都会激活全部 30B 参数。它支持文字和图片输入、结构化工具调用、思考力度控制，
并支持外接 DFlash2 块级草稿模型做投机解码。

> **当前状态：** `strata-poly` 已完整支持引擎、视觉、HTTP 服务以及一键安装程序（`--family muse`），覆盖
> **NVIDIA CUDA**（24 GB+ 显存；标准 GGUF 与无损 NVFP4 稠密权重）和 **Apple 芯片 Metal**（`Apple9` / `Apple10`，
> 32 GB+ 统一内存；推荐 64 GB+ 以启用校准后的 `Apple10` 默认配置）。视觉编码通过 `strata-vision` 支持 CUDA、Metal
> 和 CPU，服务端 `terminal/serve/` 完整兼容 OpenAI Chat Completions、OpenAI Responses 与 Anthropic Messages。

## 速度实测

以下各表均为同一硬件上的同窗实测对比，直接对标主流 GPU 原生推理引擎（`PP` = 读提示 / 预填充速度，单位 tokens/s；
`TG` = 写回答 / 解码速度，单位 tokens/s；`agg` / `ss` = 并发总吞吐 / 稳态吞吐，单位 tokens/s；`TTFT` = 首字延迟；
`ITL p95` = 第 95 百分位字间延迟）。每组数据均注明精确的量化格式、KV 缓存格式与草稿模型配置。

### Apple M5 Pro（20 核 GPU，64 GB 统一内存，macOS，Metal）

同窗实测使用完全相同的 `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + DFlash2（`k=15`，`T=0.6`，所有测试均为 `0.00 MiB`
swap）。`Splash 1.9.3` 使用 `--activations bf16 --disable-ane --kv-format int8`（真正的纯 GPU 无损模式；不加
`--disable-ane` 时，Splash 会将部分 FFN 以 INT8 卸载到 Apple 神经网络引擎）。`oMLX 0.8.9`（`MLX-4bit` + DFlash2）
来自同款 M5 Pro 的另一测试窗口，作为跨量化无损参考。

| 负载 | PolyStrata（0-env，`--kv q8_0`） | Splash 1.9.3（bf16，纯 GPU） | oMLX 0.8.9（MLX-4bit，参考） | 备注 |
| --- | --- | --- | --- | --- |
| `Solo 600 tok` | `422.9 PP / 176.0 TG`（`ITL p95 71.4 ms`） | `541.2 PP / 222.6 TG`（`ITL p95 62.8 ms`） | — | `0.00 MiB` swap |
| `Solo 4K` | `486.9 PP / 51.1 TG`（`ITL p95 81.8 ms`） | `499.8 PP / 77.8 TG`（`ITL p95 74.6 ms`） | `531.3 PP / 28.6 TG` | PolyStrata 解码较 oMLX `+79%`；PP 与 Splash 差距在 `2.6%` 以内 |
| `Solo 32K` | `433.4 PP / 48.0 TG`（`ITL p95 84.9 ms`） | `485.2 PP / 62.6 TG`（`ITL p95 80.2 ms`） | `434.8 PP / 30.6 TG` | PolyStrata 解码较 oMLX `+57%` |
| `4×32K` 共享前缀 | `110.5` agg / `116.0` ss（`TTFT p50/p95 935 / 996 ms`，`ITL p95 119.9 ms`） | `133.6` agg / `161.5` ss（`TTFT p50/p95 826 / 826 ms`，`ITL p95 112.1 ms`） | — | `0.00 MiB` swap |
| `8×32K` 共享前缀 | `144.5` agg / `162.7` ss（`TTFT p50/p95 1,364 / 1,366 ms`，`ITL p95 134.7 ms`） | `171.9` agg / `209.4` ss（`TTFT p50/p95 1,388 / 1,626 ms`，`ITL p95 162.1 ms`） | — | PolyStrata **TTFT p95 `-16%`**，**ITL p95 `-17%`** |
| `16×32K` 共享前缀 | `193.4` agg / `193.4` ss（`TTFT p50/p95 1,907 / 1,909 ms`，`ITL p95 86.5 ms`） | `198.8` agg / `234.5` ss（`TTFT p50/p95 1,825 / 3,420 ms`，`ITL p95 300.8 ms`） | — | PolyStrata **ITL p95 收紧 `3.5×`**，**TTFT p95 `-44%`**，`0.00 MiB` swap |

M5 Pro 独立窗口补充实测：在 `128K` 上下文（`--kv nvfp4`，M5 Pro 独立 `T=0` 窗口）下，PolyStrata 达到
`435.2 PP / 28.5 TG`、内存占用 `19.6 GiB`（`oMLX 0.8.9` 为 `385.2 PP / 35.2 TG`、`22.3 GiB`），并通过 `110K`
3-UUID 大海捞针 `3/3`。可选启用的 Apple10 Tree16 在另一组 4-seed 独立窗口中于 `solo_4k`（`T=0.6`，`0.00 MiB`
swap）达到 `54.9 TG`（同窗 `0-env` 基线为 `39.7 TG`；而在上表 2-seed 窗口中，默认 `0-env` 线性验证更快，为
`51.1 TG` 对比 Tree16 的 `48.8 TG`，因此 Tree16 保持可选开启）。

在 M5 Pro 上，Splash 1.9.3 的单路和并发总吞吐更高，而 PolyStrata 单路解码领先 `oMLX 0.8.9` `+57%` 到 `+79%`，
并在高并发共享前缀场景下保持明显更低的尾延迟（`8×32K` 下 `TTFT p95` 降 `16%`、`ITL p95` 降 `17%`；`16×32K` 下
**`ITL p95` 收紧 `3.5×`**（`86.5` 对比 `300.8 ms`）、**`TTFT p95` 降 `44%`**（`1,909` 对比 `3,420 ms`）；
以上均为 2-seed 均值，全程 `0.00 MiB` swap）。

### Apple M5 Ultra（64 核 GPU，256 GB 统一内存，macOS，Metal）

同窗 `0-env` 实测基于 `UD-Q4_K_XL`（`--kv q8_0`，DFlash2 `k=15`，`T=0.6`，`0.00 MiB` swap），对比 `Splash 1.9.2`
（`--activations bf16 --disable-ane --kv-format int8`，真正的纯 GPU 无损模式）。

| 负载 | PolyStrata（`--kv q8_0`） | Splash 1.9.2（bf16，纯 GPU） | 备注 |
| --- | --- | --- | --- |
| `Solo 4K` | `1,415.3 PP / 87.3 TG`（`ITL p95 36.9 ms`，Metal 峰值 `20.2 GiB`） | `158.7 TG`（`ITL p95 27.5 ms`） | `0.00 MiB` swap |
| `Solo 32K` | `1,563.9 PP / 101.2 TG`（`ITL p95 38.6 ms`） | `136.2 TG`（`ITL p95 29.4 ms`） | 达到 Splash 解码的 `74.3%` |
| `4×32K` 共享前缀 | `210.2` agg（`ss 240.2`，`ITL p95 43.9–50.3 ms`，Metal 峰值 `21.2 GiB`） | `324.7` agg（`ss 383.6`，`ITL p95 38.1 ms`） | `0.00 MiB` swap |
| `8×32K` 共享前缀 | `337.1` agg（`ss 380.3`，`ITL p95 54.1 ms`，Metal 峰值 `21.9 GiB`） | `473.5` agg（`ss 570.7`，`ITL p95 41.5 ms`） | `0.00 MiB` swap |
| `16×32K` 共享前缀 | `384.4` agg（`ss 440.8`，`ITL p95 37.7 ms`，Metal 峰值 `20.7 GiB`） | `560.9` agg（`ss 684.5`，`ITL p95 70.5 ms`） | PolyStrata **ITL p95 收紧 `1.87×`**（`37.7` 对比 `70.5 ms`） |

M5 Ultra 其他独立同窗实测：

- **长上下文同窗（`UD-Q4_K_XL`，`--kv q8_0`，`T=0.6`）：** `Solo 64K` 为 `1,451.9 PP / 65.3 TG`（对比 Splash 1.9.2
  `1,660.4 PP / 120.3 TG`）；`Solo 128K` 为 `1,256.6 PP / 91.2 TG`（对比 Splash 1.9.2 `1,484.6 PP / 112.0 TG`）。
- **冷启动（M5 Ultra 独立同窗实测）：** PolyStrata 就绪耗时 `3.9 s`，对比 Splash 1.9.2 的 `22.6 s`（**快 `5.8×`**）。
- **质量校验：** `RULER-KV 64K/128K` `8/8`（`100%` 通过；`1,326.3 PP / 136.8 TG`）。

在 M5 Ultra 的 64 核 GPU 上，Splash 1.9.2 目前原始吞吐领先；PolyStrata 在 `16×32K` 下 `ITL p95` **收紧 `1.87×`**
（`37.7` 对比 `70.5 ms`），启动速度快 **`5.8×`**（`3.9 s` 对比 `22.6 s`），单路与高并发均稳定保持 `0.00 MiB` swap，
并通过 `RULER-KV 64K/128K` `8/8`（`100%`）。

### NVIDIA RTX PRO 6000 Blackwell（96 GB 显存，Linux，CUDA 13）

同窗实测均开启 DFlash2 投机解码（`0-env` 默认配置）。`PolyStrata`（`NVFP4` 与 `UD-Q4_K_XL`）以及 `Basalt v0.11.0`
均以 `16/16`（`100%`）通过 `RULER-KV`。

#### NVFP4（`--kv nvfp4`）— PolyStrata 对比 Basalt v0.11.0

| 负载 | PolyStrata（`--kv nvfp4`） | Basalt v0.11.0 | 备注 |
| --- | --- | --- | --- |
| `Solo 4K` | `7,581 PP / 236.1 TG`（`38.9–41.3 GB` 显存） | `12,580 PP / 635.0 TG` | — |
| `Solo 64K` | `9,039 PP / 578.6 TG` | `11,006 PP / 802.0 TG` | — |
| `Solo 128K` | **`7,588 PP / 759.0 TG`** | `8,932 PP / 432.0 TG` | PolyStrata 解码 **`+75.7%`** |
| `Solo 256K` | `5,626 PP / 313.7 TG` | `6,542 PP / 609.1 TG` | — |
| `Concurrent 4×4K`（agg TG） | **`249.4`** | `47.2` | **`5.3×`** |
| `Concurrent 8×4K`（agg TG） | **`302.2`** | `300.0` | `+0.7%` |
| `Concurrent 4×64K`（agg TG） | **`22.0`** | `21.5` | `+2.3%` |
| `Concurrent 8×32K`（agg TG） | **`49.7`** | `47.5` | `+4.6%` |
| `Concurrent 16×32K`（agg TG） | **`59.4`** | `47.7` | **`+24.5%`** |

#### UD-Q4_K_XL（`--kv q8_0`）— PolyStrata 对比 [Strata](https://github.com/Niko1221/Strata) v0.1.94

| 负载 | PolyStrata（`--kv q8_0`） | Strata 项目 v0.1.94 | 备注 |
| --- | --- | --- | --- |
| `Solo 4K` | **`8,872 PP / 464.7 TG`**（`52.8–53.5 GB` 显存） | `11,451 PP / 318.3 TG` | PolyStrata 解码 **`+46.0%`** |
| `Solo 64K` | **`8,280 PP / 211.4 TG`** | `9,254 PP / 125.2 TG` | PolyStrata 解码 **`+68.8%`** |
| `Solo 128K` | **`8,003 PP / 488.3 TG`** | `7,192 PP / 127.0 TG` | PolyStrata PP **`+11.3%`**，解码 **`3.84×`** |
| `Solo 256K` | `6,085 PP / 464.2 TG` | — | — |
| `Concurrent`（`0-env`，agg TG） | `4×4K 162.6`、`8×4K 202.4`、`4×64K 25.2`、`8×32K 41.2`、`16×32K 53.2` tok/s | — | — |

在 `NVFP4` 下，Basalt v0.11.0 领先 `4K`、`64K` 和 `256K` 单路场景，而 PolyStrata 在 `128K` 单路解码上领先 `+75.7%`，
并赢下所有实测并发负载（`4×4K` 达 `5.3×`，`16×32K` 达 `+24.5%`）；在 `UD-Q4_K_XL` 下，PolyStrata 在 `4K–128K`
解码速度上领先 Strata 项目 v0.1.94 `+46.0%` 到 `3.84×`，并通过 `RULER-KV 16/16`（`100%`）。

### NVIDIA DGX Spark（GB10，128 GB 统一内存，Linux aarch64，CUDA 13）

同窗原生 `NVFP4` + DFlash2 实测（`0.00 MiB` swap）。`SGLang 1.0.1` 单路实测（`*`）与 `Basalt 0.11.0` 并发实测（`*`）
在同一台机器的相邻窗口测得；其余所有行（包括 `SGLang 1.0.1` 并发实测）均为同窗测量。

| 负载 | PolyStrata（`--kv nvfp4` / `q8_0`） | vLLM 0.36.0（`fp8` KV） | SGLang 1.0.1（`bf16` KV） | Basalt 0.11.0（`int8` KV） |
| --- | --- | --- | --- | --- |
| `Solo 4K`（PP / TG） | `2,086 / 49.2`（`q8_0`：`2,077 / 45.6`） | `1,423 / 45.1` | `1,170 / 37.5*` | `2,728 / 47.0` |
| `Solo 64K`（PP / TG） | `1,823 / 43.9`（`q8_0`：`1,888 / 41.1`） | `1,302 / 34.7` | `1,059 / 36.0*` | `2,698 / 48.3` |
| `Solo 128K`（PP / TG） | `1,461 / 41.3`（`q8_0`：`1,512 / 37.2`） | `1,176 / 32.7` | `977 / 42.7*` | `2,065 / 41.7` |
| `Solo 256K`（PP / TG） | `1,071 / 34.3`（`q8_0`：`1,130 / 39.4`） | `985 / 33.3` | `853 / 38.6*` | `1,525 / 35.1` |
| `单路峰值内存 / 启动` | `47.2–48.6 GiB` / `20.0 s`（`q8_0`：`47.2–50.0 GiB` / `17.0 s`） | `91.8–92.2 GiB` / `85.1 s` | `82.0–83.3 GiB*` | `43.3–46.0 GiB` / `1.0 s` |
| `4×4K` 并发（agg TG） | `123.6`（`q8_0`：`113.8`） | `399.8` | `66.5` | `56.1*` |
| `8×4K` 并发（agg TG） | `297.6`（`q8_0`；`nvfp4`：`182.0`） | `789.7` | `562.1` | `85.9*` |
| `16×4K` 并发（agg TG） | `346.4`（`q8_0`；`nvfp4`：`228.1`） | `556.8` | `575.2` | `95.0*` |
| `16×32K` 并发（agg TG） | `356.3`（`q8_0`；`nvfp4`：`337.9`） | `509.0` | `126.5` | `17.6*` |
| `64×4K` 并发（agg TG） | **`623.4`**（`nvfp4`，`61.7 GiB`） | `603.0`（`91.6 GiB`） | `355.0`（`87.0 GiB`） | `87.3*`（`58.2 GiB`） |

在 DGX Spark 上，PolyStrata 在全部四个单路预填充与解码档位均超越 `vLLM 0.36.0`（`--kv nvfp4` 预填充 `+8.7%` 到
`+46.6%`、解码 `+2.9%` 到 `+26.5%`；`--kv q8_0` 预填充 `+14.7%` 到 `+46.0%`、解码 `+1.1%` 到 `+18.4%`），
单路峰值内存接近减半（`~47–50 GiB` 对比 `92 GiB`，即 `47.2–50.0 GiB` 对比 `91.8–92.2 GiB`），单路启动快
`4.3×–5.0×`（`17.0–20.0 s` 对比 `85.1 s`）。相较 `SGLang 1.0.1`，所有单路预填充领先 `+25.6%` 到 `+78.2%`，
`4×4K` 快 `1.86×`，`16×32K` 快 `2.8×`，`64×4K` 快 `1.76×`；并发服务相比 `Basalt 0.11.0` 全线领先 `2.2×–20.3×`
（`64×4K` 达 `7.1×`，`16×32K` 达 `20.3×`）。另一方面，`Basalt 0.11.0` 在单路预填充与冷启动上最快，`vLLM 0.36.0`
和 `SGLang 1.0.1` 在 `8×4K–16×4K` 上领先（其中 `vLLM` 亦领先 `4×4K` 与 `16×32K`），而 PolyStrata 在 `64×4K`
高并发领先全部参测引擎（`623.4`、`61.7 GiB` 对比 `vLLM 0.36.0` 的 `603.0`、`91.6 GiB`，`SGLang 1.0.1` 的
`355.0`、`87.0 GiB`，以及 `Basalt 0.11.0` 的 `87.3*`、`58.2 GiB`）。

### NVIDIA RTX 4090 D（24 GB 显存，Linux，CUDA 13）

同窗实测采用 `UD-Q4_K_XL` + DFlash2（`k=15`，`T=0.6`，`0-env` 默认配置），对比 [Strata](https://github.com/Niko1221/Strata) v0.1.94
（`--kv q8_0` + DFlash2 `k=15`，`T=0.6`）。

| 负载 | PolyStrata（`--kv q8_0`） | PolyStrata（`--kv nvfp4`） | Strata 项目 v0.1.94（`--kv q8_0`） | PolyStrata 对比 Strata 项目 |
| --- | --- | --- | --- | --- |
| `Solo 4K` | `4,470 PP / 113.7 TG`（`18.5 GiB`） | `4,363 PP / 123.3 TG`（`18.5 GiB`） | `3,974 PP / 101.8 TG`（`17.7 GiB`） | **`+12.5%` PP**，**`+11.8%` TG**（`nvfp4` 下 `+21.2%`） |
| `Solo 64K` | `3,984 PP / 96.1 TG`（`19.0 GiB`） | `3,606 PP / 106.9 TG`（`18.7 GiB`） | `2,974 PP / 67.7 TG`（`17.7 GiB`） | **`+34.0%` PP**，**`+41.9%` TG**（`nvfp4` 下 `+57.8%`） |
| `Solo 128K` | `3,406 PP / 85.1 TG`（`19.4 GiB`） | — | `2,420 PP / 63.5 TG`（`18.1 GiB`） | **`+40.8%` PP**，**`+34.1%` TG** |
| `Solo 256K` | `2,638 PP / 71.0 TG`（`20.3 GiB`） | `2,026 PP / 81.4 TG`（`19.3 GiB`） | `1,763 PP / 51.2 TG`（`19.0 GiB`） | **`+49.7%` PP**，**`+38.7%` TG**（`nvfp4` 下 `+59.1%`） |
| `并发（0-env）` | `4×4K 266.1` / `4×64K 234.4` / `8×32K 344.1` / `16×4K 635.0` tok/s（`20.8–22.5 GiB` 显存） | `4×64K 223.9` / `8×32K 312.8`（`20.1–20.2 GiB`） | — | 单张 24 GB 卡可跑至 `C=16`；`RULER-KV 64K/128K` 通过 |

在单张 24 GB RTX 4090 D 上，PolyStrata 在 `4K` 到 `256K` 全上下文区间均超越 Strata 项目 v0.1.94（`--kv q8_0` 下预填充
`+12.5%` 到 `+49.7%`、解码 `+11.8%` 到 `+41.9%`，`--kv nvfp4` 解码最高 `+59.1%`），单卡最高可承载 16 路并发
（`16×4K` 达 `635.0` tok/s）并通过 `RULER-KV 64K/128K`。

## 你需要什么

Muse-Glimmer-1.5-30B 是 30B 稠密模型，要获得流畅的交互速度，建议将权重与 KV 缓存完整放入显存或 Apple 芯片统一内存中。

| | |
| --- | --- |
| **NVIDIA CUDA** | 推荐 **24 GB 及以上显存**运行 4-bit GGUF（`Q4_K_M`）或无损 NVFP4 权重；更高精度（如 `Q8_0`）、长上下文或高并发批处理建议 48–96 GB 显存。支持 `fp16`、`--kv q8_0` 和 `--kv nvfp4` KV 缓存、KV Copy-on-Write（`CoW`）共享前缀，以及单路与并发批量 DFlash2 投机解码。 |
| **Apple 芯片（Metal）** | **Apple 芯片 Mac（`Apple9` / `Apple10`，如 M4 / M5）**，建议 **32 GB+ 统一内存**运行 4-bit GGUF（`Q4_K_M`）；**64 GB+ 统一内存**默认启用校准后的 `Apple10` 内核路径（含 `Q4_K` 平面/宽矩阵内核、KV CoW 共享前缀与单路/批量 DFlash2）。 |
| **视觉（图片）** | `strata-vision` 已支持 CUDA、Metal 和 CPU 后端（`<\|patch\|>`、`<\|image_start\|>`、`<\|image_end\|>`）。 |
| **系统** | Linux、Windows（CUDA）或 macOS 15+（Apple 芯片 Metal）。 |

上述内存建议基于 30B 稠密模型规模估算（在 64 GB 统一内存的 Apple M5 Pro 上，`UD-Q4_K_XL` 配合 `--kv q8_0` 在单路与
`16×32K` 并发负载下均保持 `0.00 MiB` swap）。

## 运行 Muse-Glimmer-1.5-30B

### 一键安装

使用 `--family muse` 即可一键安装 Muse-Glimmer-1.5-30B（交互式 `./setup.sh` 和 `START-HERE.bat` 菜单也已内置
**Muse-Glimmer-1.5-30B**）：

```bash
# 交互式安装
polystrata setup --family muse
# 或直接运行 setup.py
python3 terminal/setup.py --family muse

# 非交互式安装（推荐的 4-bit 规格）
polystrata setup --family muse --model UD-Q4_K_XL --yes
```

安装程序会自动从 Hugging Face 下载全部所需文件：

- **主模型** — 从 [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
  下载 4 种 Unsloth Dynamic GGUF 规格之一：
  - `UD-Q4_K_XL`（推荐，4-bit）
  - `UD-Q3_K_XL`（内存占用最少，3-bit）
  - `UD-Q6_K_XL`（近无损，6-bit）
  - `Q8_0`（8-bit）
- **视觉编码器** — 配套的 `Q8_0` 视觉投影文件（`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`，2.1 GB），用于图片理解。
- **DFlash2 草稿模型** — 将官方 DFlash2 SafeTensors 草稿模型
  （[meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)）
  下载到 PolyStrata 数据目录下的 `drafters/muse-dflash2/`（包含 `config.json` 和 `model.safetensors`），用于投机解码。

安装时配置 KV 缓存压缩：Linux/Windows CUDA 安装器（`setup.py` / `polystrata setup`）使用 `--kv`（CUDA 默认
`--kv fp16`，可选 `--kv q8_0` 将 KV 内存占用大约减半，或在 NVIDIA CUDA SM80+ 上使用 `--kv nvfp4`）；Apple 芯片
macOS 安装器请使用 `--poly-kv`（未显式指定时默认已是 `q8_0`，可选 `--poly-kv fp16` 或 `--poly-kv nvfp4`）。直接运行
`strata-poly` 时，所有平台统一使用 `--kv`。

### 使用已有 GGUF

推荐直接使用命令行一键后台启动单个 `muse-glimmer` GGUF 文件，或直接传入已下载的模型目录：

```bash
polystrata serve /path/to/Muse-Glimmer-1.5-30B-Q4_K_M.gguf -d --kv q8_0
# 或直接传入已下载的模型目录：
polystrata serve /path/to/muse-glimmer-dir/ -d --kv q8_0
```

传入目录时，`polystrata serve` 会自动完成以下处理：

- 自动选择 `muse-glimmer` 主模型 GGUF，并自动挂载同目录下的 `mmproj` 视觉投影文件（`mmproj*.gguf`）以支持图片输入
  （仍可用 `--mmproj /path/to/mmproj.gguf` 手动指定）。
- 自动跳过不兼容的 GGUF 格式 DFlash 草稿文件（例如 `general.architecture` 为 `dflash` / `dflash2` 的
  `dflash-*.gguf`）并给出非阻塞警告，避免误选为主模型或传给 `strata-poly` 导致启动崩溃。

在 CUDA 与 Metal 上开启 DFlash2 投机解码时，`strata-poly` 读取的是 Hugging Face `safetensors` 权重，不支持 GGUF 格式的
DFlash 草稿文件（向 `--draft` 显式传入 GGUF DFlash 文件会报错退出）。`--draft` 支持以下两种形式：

- 包含 `model.safetensors` 以及带 `dflash_config` 的 `config.json` 的 Hugging Face DFlash2 目录（例如
  `--draft /path/to/dflash2-hf/`）；或
- 与带 `dflash_config` 的 `config.json` 位于同一目录下的 DFlash2 `.safetensors` 文件（例如
  `--draft /path/to/dflash2-hf/model.safetensors`）。

若模型目录内同时存在 `*dflash*.safetensors` 和带 `dflash_config` 的同目录 `config.json`，也会自动挂载；缺少该
`config.json` 的单独 `.safetensors` 草稿文件会被跳过并给出警告。

服务就绪后，可在同一终端直接接入编程智能体（`polystrata claude`、`polystrata codex`、`polystrata opencode`），
随时用 `polystrata status` / `polystrata stop` 查看或停止服务。

如需底层直接调用引擎（或编写 `terminal/strata-muse-glimmer.json` 运行配置），也可直接运行 `strata-poly`：

```bash
strata-poly --serve \
  --model /path/to/Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --max-context 32768 \
  --kv q8_0
```

加上 `--draft-model /path/to/dflash2-hf/`（或同目录配有 `config.json` 的 `/path/to/dflash2-hf/model.safetensors`）
即可在 CUDA 与 Metal 上开启单路或并发批量 DFlash2 草稿推理；不支持 GGUF 格式的 DFlash 草稿文件。

### 转换 ModelOpt NVFP4 权重（NVIDIA CUDA）

如果你本地已有 Hugging Face ModelOpt QAT NVFP4 权重目录以及一个提供元数据和分词器的 `muse-glimmer` 模板 GGUF，
可以用 `terminal/tools/muse_nvfp4_gguf.py` 无损流式转换为 PolyStrata `block_nvfp4` GGUF（仅需 Python 标准库和 `numpy`，
不依赖 PyTorch，峰值内存低于 2 GiB）：

```bash
python3 terminal/tools/muse_nvfp4_gguf.py \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --template-gguf /path/to/Muse-Glimmer-1.5-30B-template.gguf \
  --outfile /path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --verify
```

`--verify` 会逐张量比对转换后的反量化数值与原始 safetensors 完全逐比特一致（`--verify-all` 校验全部层和张量）。

## API、思考与工具调用

通过 `terminal/serve/server.py` 启动后，Muse-Glimmer-1.5-30B 完整支持 PolyStrata 的三套 API（OpenAI Chat Completions
`/v1/chat/completions`、OpenAI Responses `/v1/responses`、Anthropic Messages `/v1/messages`）以及一键 Coding Agent
启动器（`polystrata claude`、`polystrata codex`、`polystrata opencode`）：

- **分词器：** 直接从 GGUF 提取内置分词器（采用 `llama4` GPT-4o 预分词规则；即使 GGUF 声明 `tokenizer.ggml.pre = "inkling2"`
  也会按架构与模板自动正确区分）。
- **轮次边界：** 内部消息分隔符 `<|eom|>` 不会被误判为停止符，仅 `<|eot|>` 和 `<|end_of_text|>` 结束生成。
- **思考力度（`reasoning_effort`）：** 支持 `low`、`medium`、`high`、`xhigh`（传入 `off` / `none` / `minimal` 时自动映射为
  `low`，`max` 映射为 `xhigh`，以兼容模型自带的对话模板）。
- **工具调用：** 原生解析 `<atem:function_calls>`（`<atem:invoke>` / `<atem:parameter>`）为标准流式和非流式工具调用，
  并自动将历史消息中的 `tool_calls` 参数规范化为模板所需的字典对象。
- **KV 缓存格式：** `fp16`（CUDA 默认）、`q8_0`（Apple 芯片 Metal 默认）和 `nvfp4`（NVIDIA CUDA SM80+ 与 Apple 芯片
  Metal）。Linux/Windows CUDA 安装器及直接运行 `strata-poly` 统一传 `--kv`，Apple 芯片 macOS 安装器请传 `--poly-kv`。

## 引擎特性

- **混合 SWA / 全局注意力：** 滑动窗口层使用紧凑环形缓存，全局层使用可增长 KV 缓存，并在支持的 CUDA（`sm_80+`）和 Metal
  配置下启用共享前缀 KV Copy-on-Write（`CoW`）。
- **CUDA NVFP4 稠密内核：** 原生 NVFP4 稠密权重矩阵乘与 `head_dim = 128` NVFP4 KV 注意力内核。
- **Apple 芯片 Metal（`Apple9` / `Apple10`）：** 融合 `Q4_K` 解码与预填充内核、Q8/NVFP4 MPP 注意力，以及单路与并发批量
  DFlash2 投机解码。更多细节见 [docs/MAC.md](../MAC.md) 与 [docs/BACKENDS.md](../BACKENDS.md)。

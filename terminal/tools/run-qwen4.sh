#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${POLYSTRATA_PKG_DIR:-}" ]; then
  PKG_DIR="$POLYSTRATA_PKG_DIR"
else
  PKG_DIR="$SCRIPT_DIR"
fi

# Detect portable package layout (<pkg>/terminal + <pkg>/bin/strata-poly) vs repo checkout (terminal/tools/run-qwen4.sh)
if [ -d "$PKG_DIR/terminal" ] && [ -f "$PKG_DIR/terminal/serve/server.py" ]; then
  TERMINAL_DIR="$PKG_DIR/terminal"
elif [ -f "$(cd "$SCRIPT_DIR/.." && pwd)/serve/server.py" ]; then
  TERMINAL_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  TERMINAL_DIR="$PKG_DIR/terminal"
fi

if [ -n "${POLYSTRATA_BIN:-}" ]; then
  EXE_PATH="$POLYSTRATA_BIN"
elif [ -x "$PKG_DIR/bin/strata-poly" ]; then
  EXE_PATH="$PKG_DIR/bin/strata-poly"
elif [ -x "$(cd "$TERMINAL_DIR/.." && pwd)/engine/build-metal/strata-poly" ]; then
  EXE_PATH="$(cd "$TERMINAL_DIR/.." && pwd)/engine/build-metal/strata-poly"
else
  EXE_PATH="$PKG_DIR/bin/strata-poly"
fi
TOKENIZER_DIR="${POLYSTRATA_TOKENIZER:-$PKG_DIR/tokenizer}"
CACHE_DIR="$PKG_DIR/.cache"
PREFIX_DIR=""
PIN_DIR=""

MODE="multi"
MODEL_INPUT=""
PORT="8080"
HOST="127.0.0.1"
API_KEY=""
CTX_OVERRIDE=""
BATCH_OVERRIDE=""
CONV_CACHE_MIB_OVERRIDE=""
SHARED_PREFIX_MIB_OVERRIDE=""
PREFILL_BIAS_MAX="2048"
EFFORT_POSITION="start"
REASONING_BUDGET_OVERRIDE=""
SNAP_DTYPE_OVERRIDE=""
PLE_MODE_OVERRIDE=""
PROMPT_BATCH_OVERRIDE=""
USE_RADIX_PREFIX=""
STAGE_MIB_OVERRIDE=""
STAGE_FIT_FLAG=""
MOE_AGG_FLAG=""
WINDOW_OVERRIDE=""
KV_OVERRIDE=""
KV_WHOLE_FLAG="0"
DFLASH2_INPUT=""
MMPROJ_INPUT=""
VISION_TOKENS="1024"
VISION_CPU="0"
VISION_FAST_WARMUP="0"
SAVE_PROFILE=""
CLI_DRAFT_VOCAB=""
USE_QSA="1"
USE_PROFILE="1"
USE_SWAP_ADAPTIVE="1"
USE_TRACE_EVENTS="0"
USE_API_MONITOR="0"
FORCE_BASINKV="0"
DISABLE_BASINKV="0"
FORCE_LOSSLESS="0"
FORCE_FAST="0"
DRY_RUN="0"
MODEL_NAME="qwen4-35b-a3b"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
用法: ./run-qwen4.sh --model <模型目录或00001.gguf> [选项] [-- 额外透传给 strata-poly 的参数]

所有分档、三色准入与参数配方由唯一真源 `python3 -m serve.linger_profile` 统一规划。

内置模式 (--mode):
  multi            [默认] 32K 2 路并发无损配置（<48 GB 自动启用原生 --kv nvfp4 / q8_0 + bf16 快照，可用 --basinkv 切回 BasinKV 或 --no-basinkv 强制 q8_0；>=48 GB 保持无损 --kv q8_0 保留 KV CoW + 共享前缀持久化 + 对话缓存）
  linger           Linger 按实测硬件白名单自动分档模式（全档位默认 100% 无损 + 真多路并发，未测机型保守兜底不外推；可用 --batch/--context/--lossless/--force-fast 显式覆盖）:
                     - apple9-m4-16g / apple10-m5-16g (<=18 GB): 24K 2 路无损（>=4-bit 用 --kv nvfp4、<4-bit 自动升 --kv q8_0 + bf16 快照 + 512 MiB 对话缓存 + 512 MiB 共享前缀 + batch-mtp auto；加 --batch 1 回退 24K 单路 Q8_0 KV）
                     - apple9-m3-24g (24 GB): 32K 2 路无损（>=4-bit 用 --kv nvfp4、<4-bit 自动升 --kv q8_0 + bf16 快照 + 1024 MiB 对话缓存 + 512 MiB 共享前缀）
                     - apple10-pro-64g (M5 Pro 64 GB): 64K 4 路 100% 无损（--kv q8_0 保留 metal_kv_cow + 2048 MiB 对话缓存 + 2048 MiB 共享前缀）
                     - apple10-ultra-96g+ (M5 Ultra >=96 GB): 128K 8 路旗舰 100% 无损（--kv q8_0 保留 metal_kv_cow 与 uma_active_kv_reclaim + 8192 MiB 缓存 + decode_quantum=16）
                     - 未测大内存 Mac (48–95 GB / >=96 GB): 保守兜底（48–95 GB: 32K 2 路；>=96 GB: 64K 4 路），不外推实测旗舰档
  linger-batch2    强制 32K 双路防阻塞无损模式（<48 GB 用原生 --kv nvfp4 / q8_0 + bf16 快照；>=48 GB 用无损 --kv q8_0）
  single           16K 单路无损模式（开启 1024 MiB 对话缓存 + 512 MiB 共享前缀持久化，避免后台调用冲掉主会话）
  single-lossless  16K 100% 无损单路模式（严格零近似损失；保留无损 KV 缓存与默认 answer_room 动态回答预留）

常用选项:
  --model <PATH>             必填。模型目录（如 ~/models/qwen4-gsq-rco-iq3_xxs）或 *-00001-of-00002.gguf 路径
  --mode <MODE>              模式：multi | linger | linger-batch2 | single | single-lossless（默认 multi）
  --port <PORT>              监听端口（默认 8080；若与本机 Linger TeamHub 8080 同机运行，建议传 --port 18080）
  --host <ADDR>              监听地址（默认 127.0.0.1；对外监听 0.0.0.0 时强烈建议同时传 --api-key）
  --api-key <KEY>            可选 API Key（Bearer token）
  --context <N>              覆盖上下文窗口（如 24576 / 32768 / 65536 / 131072）
  --batch <N>                覆盖并发槽数（0 或 1 为单路无 batch；--mode linger M5 Pro 64G 默认 4、M5 Ultra >=96G 默认 8、其余默认 2）
  --model-name <ID>          OpenAI /v1/models 暴露的模型名（默认 qwen4-35b-a3b）
  --cache-dir <DIR>          运行配置、日志与共享前缀缓存目录（默认 <PKG_DIR>/.cache）
  --prefix-dir <DIR>         覆盖共享前缀持久化目录（默认 <CACHE_DIR>/shared-prefix）
  --pin-dir <DIR>            指定 RAM 和 SSD 前缀 pin 的持久化目录，也支持在 -- 后传入 --pin-dir=<DIR>
  --conv-cache-mib <N>       覆盖 --conversation-cache-mib（<=18 GB 2 路默认 512，48–95 GB linger 默认 2048，M5 Ultra >=96 GB 默认 8192，其余默认 1024；0 关闭）
  --shared-prefix-mib <N>    覆盖 --shared-prefix-mib（M5 Pro 64G 默认 2048，M5 Ultra >=96 GB 默认 8192，>=48 GB 兜底默认 1024/4096，其余默认 512；0 关闭）
  --prefill-bias-max <N>     覆盖 --prefill-cache-bias-max（32..4096，默认 2048，仅在 --force-fast 时生效）
  --kv <FMT>                 覆盖 --kv 格式（fp16 | q8_0 | nvfp4 | q4_0 | k8v4）
  --kv-whole                 显式预分配整段 KV 缓存（默认关闭以保留 metal_kv_cow / uma_active_kv_reclaim）
  --snap-dtype <FMT>         覆盖 --snap-dtype（f32 | fp16 | bf16；<=24 GB 开启缓存或 <48 GB 多路默认 bf16；>=48 GB 无损默认省略）
  --ple-direct               显式启用 --ple-direct（<32 GB 默认开启，>=32 GB 默认使用 --ple-mmap）
  --ple-mmap                 显式启用 --ple-mmap（>=32 GB 默认开启）
  --prompt-batch <N>         覆盖 --prompt-batch（<32 GB M1–M4 默认 256、M5+ 默认 512，>=32 GB 默认省略由引擎决定：1024，Apple10 >=64 GiB 自动 4096）
  --radix-prefix             启用动态 Radix 前缀复用（linger/linger-batch2/multi 默认开启，single/single-lossless 默认关闭）
  --no-radix-prefix          关闭动态 Radix 前缀复用（所有模式均可用）
  --stage-mib <N>            固定专家暂存缓冲区大小（正整数 MiB，不可与 --stage-fit 同用）
  --stage-fit / --no-stage-fit  启用或关闭专家暂存缓冲区自动定容（默认由引擎自动调优）
  --moe-agg / --no-moe-agg      启用或关闭跨批次专家聚合（默认由引擎自动调优）
  --window <N>               显式覆盖 --window（未指定时交由引擎 hw_topo 自动选择）
  --basinkv                  显式启用 BasinKV 稀疏 KV 卸载（覆盖默认的 --kv nvfp4 / q8_0）
  --no-basinkv               强制使用稠密 Q8_0 KV（跳过默认的 --kv nvfp4 / BasinKV）
  --dflash2 <PATH>           启用 DFlash2 草稿模型（透传 --dflash2 <PATH>；保留多路并发并省略 --batch-mtp，仅在显式传 --batch 0 或 --batch 1 时切单路）
  --mmproj <PATH>            启用视觉编码器（写入 server.py vision 配置；默认自动查找同目录或 engine/build-vision/bin/strata-vision，可用 POLYSTRATA_VISION_BIN 覆盖）
  --vision-tokens <N>        视觉编码器单图最大 token 数（正整数，默认 1024；仅在传 --mmproj 时生效）
  --vision-cpu               视觉编码器在 CPU 上运行（写入 gpu=false 与性能核线程数；仅在传 --mmproj 时生效）
  --vision-fast-warmup       开启视觉编码器快速预热（opt-in，写入 fast_warmup=true 透传 --fast-warmup；仅在传 --mmproj 时生效）
  --save-profile <PATH>      指定并持续记录热点专家统计文件（透传给 strata-poly --expert-profile，如 expert-profile-linger.txt）
  --effort-position <POS>    server JSON effort_position：Qwen4 仅支持 start（默认，使用原生模板 Turn-0 思考强度头；不支持 end）
  --reasoning-budget <N>     覆盖未指定预算时的默认思考上限 reasoning_budget_tokens（默认 0，交由 server answer_room 动态为回答预留 25% max_tokens；可显式指定正整数硬上限如 2048）
  --draft-vocab              启用零拷贝 106K 中英草稿词表（--draft-vocab-file，<=24 GB 默认开启，>=32 GB 默认关闭）
  --no-draft-vocab           关闭草稿词表（也可用环境变量 USE_DRAFT_VOCAB=0 覆盖）
  --no-qsa                   关闭 --basinkv-qsa（默认在 BasinKV 模式下开启）
  --no-swap-adaptive         关闭 <=24 GB Linger 模式自动开启的 --swap-adaptive 内存水位限流
  --trace                    开启轻量 TTRACE 事件采集（透传 --trace-events，可在 Monitor http://127.0.0.1:<PORT>/#ttrace 查看）
  --api-monitor              开启 API 请求监控面板 /api-monitor（在内存中保留最近 100 条请求的提示词与回答；默认关闭）
  --no-profile               不加载 expert-profile.txt（若同时传 --save-profile 则以 --save-profile 为准）
  --lossless                 强制无损模式（默认已全档位无损）
  --force-fast               显式开启提速近似项（dense-requant/skip-weight/cache-bias/consensus-bias，默认关闭）
  --dry-run                  仅打印自动识别的分档、准入结果、配置 JSON 与启动命令，不写入缓存目录也不启动服务
  -h, --help                 显示帮助

说明:
  * 默认 0-env 边界：脚本不再硬编码任何底层微架构/内核环境变量（如阶段排序、暂存线程或芯片特定阈值），由引擎内建 hw_topo + STRATA_METAL_AUTOTUNE 自动决定；外部手动传入的 STRATA_* 变量仍原样透传。
  * 全档位默认 100% 无损，不再自动附加 --partial-window 4、--kv-whole 或有损近似路由/重压缩开关；保留引擎默认的 metal_kv_cow 与 uma_active_kv_reclaim。
  * 启动前若本机存在 C 编译器将自动增量编译 terminal/serve/_fast_stream 加速扩展（缺失编译器时自动无缝回退纯 Python）。
  * 启动后 OpenAI/Anthropic API 地址：http://127.0.0.1:<PORT>/v1 ，Monitor 实时监控面板：http://127.0.0.1:<PORT> （瓶颈分析：/#ttrace）
EOF
}

need_val() {
  if [ "$#" -lt 2 ] || [ -z "$2" ]; then
    echo "错误: 选项 '$1' 需要参数值（运行 --help 查看用法）" >&2
    exit 2
  fi
}

# Accept both spellings before and after --. Only a non-empty value replaces an earlier path.
PASSTHROUGH=0
while [ $# -gt 0 ]; do
  if [[ "$1" == --pin-dir || "$1" == --pin-dir=* ]]; then
    if [ "$1" = "--pin-dir" ]; then
      shift
      if [ "$#" -eq 0 ]; then break; fi
      pin_value="$1"
    else
      pin_value="${1#--pin-dir=}"
    fi
    if [ -n "${pin_value//[[:space:]]/}" ]; then
      PIN_DIR="$pin_value"
    fi
    shift
    continue
  elif [ "$PASSTHROUGH" = "1" ]; then
    EXTRA_ARGS+=("$1")
    shift
    continue
  fi
  case "$1" in
    --model) need_val "$@"; MODEL_INPUT="$2"; shift 2;;
    --mode) need_val "$@"; MODE="$2"; shift 2;;
    --port) need_val "$@"; PORT="$2"; shift 2;;
    --host) need_val "$@"; HOST="$2"; shift 2;;
    --api-key) need_val "$@"; API_KEY="$2"; shift 2;;
    --context) need_val "$@"; CTX_OVERRIDE="$2"; shift 2;;
    --batch) need_val "$@"; BATCH_OVERRIDE="$2"; shift 2;;
    --model-name) need_val "$@"; MODEL_NAME="$2"; shift 2;;
    --cache-dir) need_val "$@"; CACHE_DIR="$2"; shift 2;;
    --prefix-dir) need_val "$@"; PREFIX_DIR="$2"; shift 2;;
    --conv-cache-mib) need_val "$@"; CONV_CACHE_MIB_OVERRIDE="$2"; shift 2;;
    --shared-prefix-mib) need_val "$@"; SHARED_PREFIX_MIB_OVERRIDE="$2"; shift 2;;
    --prefill-bias-max) need_val "$@"; PREFILL_BIAS_MAX="$2"; shift 2;;
    --kv) need_val "$@"; KV_OVERRIDE="$2"; shift 2;;
    --kv-whole) KV_WHOLE_FLAG="1"; shift;;
    --snap-dtype) need_val "$@"; SNAP_DTYPE_OVERRIDE="$2"; shift 2;;
    --ple-direct) PLE_MODE_OVERRIDE="direct"; shift;;
    --ple-mmap) PLE_MODE_OVERRIDE="mmap"; shift;;
    --prompt-batch) need_val "$@"; PROMPT_BATCH_OVERRIDE="$2"; shift 2;;
    --radix-prefix) USE_RADIX_PREFIX="1"; shift;;
    --no-radix-prefix) USE_RADIX_PREFIX="0"; shift;;
    --stage-mib) need_val "$@"; STAGE_MIB_OVERRIDE="$2"; shift 2;;
    --stage-fit|--no-stage-fit) STAGE_FIT_FLAG="$1"; shift;;
    --moe-agg|--no-moe-agg) MOE_AGG_FLAG="$1"; shift;;
    --window) need_val "$@"; WINDOW_OVERRIDE="$2"; shift 2;;
    --basinkv) FORCE_BASINKV="1"; DISABLE_BASINKV="0"; shift;;
    --no-basinkv) DISABLE_BASINKV="1"; FORCE_BASINKV="0"; shift;;
    --dflash2) need_val "$@"; DFLASH2_INPUT="$2"; shift 2;;
    --mmproj) need_val "$@"; MMPROJ_INPUT="$2"; shift 2;;
    --vision-tokens) need_val "$@"; VISION_TOKENS="$2"; shift 2;;
    --vision-cpu) VISION_CPU="1"; shift;;
    --vision-fast-warmup) VISION_FAST_WARMUP="1"; shift;;
    --save-profile) need_val "$@"; SAVE_PROFILE="$2"; shift 2;;
    --effort-position) need_val "$@"; EFFORT_POSITION="$2"; shift 2;;
    --reasoning-budget) need_val "$@"; REASONING_BUDGET_OVERRIDE="$2"; shift 2;;
    --draft-vocab) CLI_DRAFT_VOCAB="1"; shift;;
    --no-draft-vocab) CLI_DRAFT_VOCAB="0"; shift;;
    --no-qsa) USE_QSA="0"; shift;;
    --no-swap-adaptive) USE_SWAP_ADAPTIVE="0"; shift;;
    --trace|--trace-events) USE_TRACE_EVENTS="1"; shift;;
    --api-monitor) USE_API_MONITOR="1"; shift;;
    --no-profile) USE_PROFILE="0"; shift;;
    --lossless) FORCE_LOSSLESS="1"; shift;;
    --force-fast) FORCE_FAST="1"; shift;;
    --dry-run) DRY_RUN="1"; shift;;
    -h|--help) usage; exit 0;;
    --) PASSTHROUGH=1; shift;;
    *) echo "错误: 未知参数 '$1'（运行 --help 查看用法）" >&2; exit 2;;
  esac
done

[ -n "$MODEL_INPUT" ] || { echo "错误: 请通过 --model 指定模型目录或 00001.gguf 文件路径" >&2; usage >&2; exit 2; }

case "$MODE" in
  multi|linger|linger-batch2|single|single-lossless) ;;
  *) echo "错误: --mode 仅支持 multi | linger | linger-batch2 | single | single-lossless，收到 '$MODE'" >&2; exit 2;;
esac

if [ -n "$BATCH_OVERRIDE" ]; then
  case "$BATCH_OVERRIDE" in
    *[!0-9]*) echo "错误: --batch 必须是非负整数，收到 '$BATCH_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$PROMPT_BATCH_OVERRIDE" ]; then
  case "$PROMPT_BATCH_OVERRIDE" in
    *[!0-9]*|0) echo "错误: --prompt-batch 必须是正整数，收到 '$PROMPT_BATCH_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$STAGE_MIB_OVERRIDE" ]; then
  if ! [[ "$STAGE_MIB_OVERRIDE" =~ ^[0-9]*[1-9][0-9]*$ ]]; then
    echo "错误: --stage-mib 必须是正整数，收到 '$STAGE_MIB_OVERRIDE'" >&2
    exit 2
  fi
  if [ "$STAGE_FIT_FLAG" = "--stage-fit" ]; then
    echo "错误: --stage-mib 与 --stage-fit 互斥，不能同时指定" >&2
    exit 2
  fi
fi

if [ -n "$WINDOW_OVERRIDE" ]; then
  case "$WINDOW_OVERRIDE" in
    *[!0-9]*|0) echo "错误: --window 必须是正整数，收到 '$WINDOW_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$SNAP_DTYPE_OVERRIDE" ]; then
  case "$SNAP_DTYPE_OVERRIDE" in
    f32|fp16|bf16) ;;
    *) echo "错误: --snap-dtype 仅支持 f32 | fp16 | bf16，收到 '$SNAP_DTYPE_OVERRIDE'" >&2; exit 2;;
  esac
fi

case "$EFFORT_POSITION" in
  start) ;;
  *) echo "错误: Qwen4 的 --effort-position 仅支持 start（不支持 end），收到 '$EFFORT_POSITION'" >&2; exit 2;;
esac

case "$PREFILL_BIAS_MAX" in
  ''|*[!0-9]*) echo "错误: --prefill-bias-max 必须是 32..4096 的整数，收到 '$PREFILL_BIAS_MAX'" >&2; exit 2;;
  *)
    if [ "$PREFILL_BIAS_MAX" -lt 32 ] || [ "$PREFILL_BIAS_MAX" -gt 4096 ]; then
      echo "错误: --prefill-bias-max 必须在 32..4096 之间，收到 '$PREFILL_BIAS_MAX'" >&2; exit 2
    fi
    ;;
esac

if [ -n "$CONV_CACHE_MIB_OVERRIDE" ]; then
  case "$CONV_CACHE_MIB_OVERRIDE" in
    *[!0-9]*) echo "错误: --conv-cache-mib 必须是非负整数，收到 '$CONV_CACHE_MIB_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$REASONING_BUDGET_OVERRIDE" ]; then
  case "$REASONING_BUDGET_OVERRIDE" in
    *[!0-9]*) echo "错误: --reasoning-budget 必须是非负整数，收到 '$REASONING_BUDGET_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$SHARED_PREFIX_MIB_OVERRIDE" ]; then
  case "$SHARED_PREFIX_MIB_OVERRIDE" in
    *[!0-9]*) echo "错误: --shared-prefix-mib 必须是非负整数，收到 '$SHARED_PREFIX_MIB_OVERRIDE'" >&2; exit 2;;
  esac
fi

if ! [[ "$VISION_TOKENS" =~ ^[0-9]*[1-9][0-9]*$ ]]; then
  echo "错误: --vision-tokens 必须是正整数，收到 '$VISION_TOKENS'" >&2
  exit 2
fi

if [ -z "$PREFIX_DIR" ]; then
  PREFIX_DIR="$CACHE_DIR/shared-prefix"
fi

if [ -n "$PIN_DIR" ]; then
  # Resolve from the caller's directory before changing to TERMINAL_DIR.
  PIN_DIR="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1].strip()))' "$PIN_DIR")"
fi

if [ "$HOST" != "127.0.0.1" ] && [ "$HOST" != "localhost" ] && [ -z "$API_KEY" ]; then
  echo "警告: 监听非本机地址 ($HOST) 且未设置 --api-key，存在未授权访问风险，建议补充 --api-key！" >&2
fi

# Resolve model GGUF path & expert-profile.txt
if [ -d "$MODEL_INPUT" ]; then
  MODEL_DIR="$(cd "$MODEL_INPUT" && pwd)"
  MODEL_FILE="$(find "$MODEL_DIR" -maxdepth 1 -type f -name '*-00001-of-*.gguf' ! -iname '*mmproj*' | sort | head -n 1 || true)"
  if [ -z "$MODEL_FILE" ]; then
    MODEL_FILE="$(find "$MODEL_DIR" -maxdepth 1 -type f -name '*.gguf' ! -iname '*mmproj*' | sort | head -n 1 || true)"
  fi
  if [ -z "$MODEL_FILE" ]; then
    MODEL_FILE="$(find "$MODEL_DIR" -maxdepth 1 -type f -name '*.gguf' | sort | head -n 1 || true)"
  fi
  [ -n "$MODEL_FILE" ] || { echo "错误: 目录 '$MODEL_DIR' 下未找到 .gguf 模型文件" >&2; exit 2; }
else
  [ -f "$MODEL_INPUT" ] || { echo "错误: 模型文件不存在: '$MODEL_INPUT'" >&2; exit 2; }
  MODEL_DIR="$(cd "$(dirname "$MODEL_INPUT")" && pwd)"
  MODEL_FILE="$MODEL_DIR/$(basename "$MODEL_INPUT")"
fi

PROFILE_FILE=""
if [ -n "$SAVE_PROFILE" ]; then
  PROFILE_FILE="$(python3 -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$SAVE_PROFILE")"
elif [ "$USE_PROFILE" = "1" ]; then
  if [ -f "$MODEL_DIR/expert-profile.txt" ]; then
    PROFILE_FILE="$MODEL_DIR/expert-profile.txt"
  elif [ -f "$PKG_DIR/profiles/qwen4-expert-profile.txt" ]; then
    PROFILE_FILE="$PKG_DIR/profiles/qwen4-expert-profile.txt"
  fi
fi

# Resolve optional --dflash2 and --mmproj paths
DFLASH2_PATH=""
if [ -n "$DFLASH2_INPUT" ]; then
  DFLASH2_PATH="$(python3 -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$DFLASH2_INPUT")"
  if [ "$DRY_RUN" != "1" ] && [ ! -e "$DFLASH2_PATH" ]; then
    echo "错误: --dflash2 路径不存在: '$DFLASH2_PATH'" >&2
    exit 2
  fi
fi

MMPROJ_PATH=""
VISION_EXE=""
VISION_THREADS=""
if [ -n "$MMPROJ_INPUT" ]; then
  MMPROJ_PATH="$(python3 -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$MMPROJ_INPUT")"
  if [ "$DRY_RUN" != "1" ] && [ ! -f "$MMPROJ_PATH" ]; then
    echo "错误: --mmproj 文件不存在: '$MMPROJ_PATH'" >&2
    exit 2
  fi
  if [ -n "${POLYSTRATA_VISION_BIN:-}" ]; then
    VISION_EXE="$(python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$POLYSTRATA_VISION_BIN")"
  elif [ -x "$(dirname "$EXE_PATH")/strata-vision" ]; then
    VISION_EXE="$(cd "$(dirname "$EXE_PATH")" && pwd)/strata-vision"
  elif [ -x "$(cd "$TERMINAL_DIR/.." && pwd)/engine/build-vision/bin/strata-vision" ]; then
    VISION_EXE="$(cd "$TERMINAL_DIR/.." && pwd)/engine/build-vision/bin/strata-vision"
  else
    VISION_EXE="$(python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$PKG_DIR/bin/strata-vision")"
  fi
  if [ "$DRY_RUN" != "1" ] && [ ! -x "$VISION_EXE" ]; then
    echo "错误: 未找到可执行的视觉编码器 '$VISION_EXE'（可用 POLYSTRATA_VISION_BIN 指定，或运行 tools/packaging/build_vision_mac.sh 编译）" >&2
    exit 2
  fi
  if [ "$VISION_CPU" = "1" ]; then
    VISION_THREADS="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || true)"
    case "$VISION_THREADS" in
      ''|*[!0-9]*|0) VISION_THREADS="4" ;;
    esac
  fi
fi

# Build planner invocation args for serve.linger_profile (single source of truth)
if [ -n "${POLYSTRATA_TEST_BACKEND:-}" ]; then
  DEFAULT_BACKEND="$POLYSTRATA_TEST_BACKEND"
elif [ "$(uname -s)" = "Darwin" ] || [ -n "${POLYSTRATA_TEST_RAM_GB:-}" ] || [ -n "${POLYSTRATA_TEST_CHIP+x}" ]; then
  DEFAULT_BACKEND="metal"
else
  DEFAULT_BACKEND="auto"
fi

PLANNER_ARGS=(
  -m serve.linger_profile
  --model "$MODEL_FILE"
  --mode "$MODE"
  --backend "$DEFAULT_BACKEND"
  --allow-stub-gguf
  --allow-test-env
  --emit-launcher-json
  --exe "$EXE_PATH"
  --cwd "$TERMINAL_DIR"
  --tokenizer "$TOKENIZER_DIR"
  --model-name "$MODEL_NAME"
  --port "$PORT"
  --effort-position "$EFFORT_POSITION"
  --prefill-bias-max "$PREFILL_BIAS_MAX"
  --cache-dir "$CACHE_DIR"
  --prefix-dir "$PREFIX_DIR"
)

if [ -n "$CTX_OVERRIDE" ]; then PLANNER_ARGS+=(--context "$CTX_OVERRIDE"); fi
if [ -n "$BATCH_OVERRIDE" ]; then PLANNER_ARGS+=(--batch "$BATCH_OVERRIDE"); fi
if [ -n "$CONV_CACHE_MIB_OVERRIDE" ]; then PLANNER_ARGS+=(--conv-cache-mib "$CONV_CACHE_MIB_OVERRIDE"); fi
if [ -n "$SHARED_PREFIX_MIB_OVERRIDE" ]; then PLANNER_ARGS+=(--shared-prefix-mib "$SHARED_PREFIX_MIB_OVERRIDE"); fi
if [ -n "$KV_OVERRIDE" ]; then PLANNER_ARGS+=(--kv "$KV_OVERRIDE"); fi
if [ "$KV_WHOLE_FLAG" = "1" ]; then PLANNER_ARGS+=(--kv-whole); fi
if [ -n "$SNAP_DTYPE_OVERRIDE" ]; then PLANNER_ARGS+=(--snap-dtype "$SNAP_DTYPE_OVERRIDE"); fi
if [ "$PLE_MODE_OVERRIDE" = "direct" ]; then PLANNER_ARGS+=(--ple-direct); fi
if [ "$PLE_MODE_OVERRIDE" = "mmap" ]; then PLANNER_ARGS+=(--ple-mmap); fi
if [ -n "$PROMPT_BATCH_OVERRIDE" ]; then PLANNER_ARGS+=(--prompt-batch "$PROMPT_BATCH_OVERRIDE"); fi
if [ -n "$WINDOW_OVERRIDE" ]; then PLANNER_ARGS+=(--window "$WINDOW_OVERRIDE"); fi
if [ -n "$STAGE_MIB_OVERRIDE" ]; then PLANNER_ARGS+=(--stage-mib "$STAGE_MIB_OVERRIDE"); fi
if [ -n "$STAGE_FIT_FLAG" ]; then PLANNER_ARGS+=("$STAGE_FIT_FLAG"); fi
if [ -n "$MOE_AGG_FLAG" ]; then PLANNER_ARGS+=("$MOE_AGG_FLAG"); fi
if [ "$FORCE_BASINKV" = "1" ]; then PLANNER_ARGS+=(--basinkv); fi
if [ "$DISABLE_BASINKV" = "1" ]; then PLANNER_ARGS+=(--no-basinkv); fi
if [ "$USE_QSA" = "0" ]; then PLANNER_ARGS+=(--no-qsa); fi
if [ -n "$DFLASH2_PATH" ]; then PLANNER_ARGS+=(--dflash2 "$DFLASH2_PATH"); fi
if [ -n "$MMPROJ_PATH" ]; then
  PLANNER_ARGS+=(--mmproj "$MMPROJ_PATH" --vision-exe "$VISION_EXE" --vision-tokens "$VISION_TOKENS")
  if [ "$VISION_CPU" = "1" ]; then
    PLANNER_ARGS+=(--vision-cpu)
    if [ -n "$VISION_THREADS" ]; then PLANNER_ARGS+=(--vision-threads "$VISION_THREADS"); fi
  fi
  if [ "$VISION_FAST_WARMUP" = "1" ]; then PLANNER_ARGS+=(--vision-fast-warmup); fi
fi
if [ -n "$PROFILE_FILE" ]; then PLANNER_ARGS+=(--expert-profile "$PROFILE_FILE"); fi
if [ -n "$REASONING_BUDGET_OVERRIDE" ]; then PLANNER_ARGS+=(--reasoning-budget "$REASONING_BUDGET_OVERRIDE"); fi
if [ "$USE_RADIX_PREFIX" = "1" ]; then PLANNER_ARGS+=(--radix-prefix); fi
if [ "$USE_RADIX_PREFIX" = "0" ]; then PLANNER_ARGS+=(--no-radix-prefix); fi
if [ "$USE_SWAP_ADAPTIVE" = "0" ]; then PLANNER_ARGS+=(--no-swap-adaptive); fi
if [ "$USE_TRACE_EVENTS" = "1" ]; then PLANNER_ARGS+=(--trace); fi
if [ "$USE_API_MONITOR" = "1" ]; then PLANNER_ARGS+=(--api-monitor); fi
if [ "$FORCE_LOSSLESS" = "1" ]; then PLANNER_ARGS+=(--lossless); fi
if [ "$FORCE_FAST" = "1" ]; then PLANNER_ARGS+=(--force-fast); fi
if [ -n "$PIN_DIR" ]; then PLANNER_ARGS+=(--pin-dir "$PIN_DIR"); fi

# Draft vocab precedence: CLI (--draft-vocab / --no-draft-vocab) > USE_DRAFT_VOCAB env > tier default
EFF_DRAFT_VOCAB="${CLI_DRAFT_VOCAB:-${USE_DRAFT_VOCAB:-}}"
if [ "$EFF_DRAFT_VOCAB" = "1" ]; then
  PLANNER_ARGS+=(--draft-vocab)
elif [ "$EFF_DRAFT_VOCAB" = "0" ]; then
  PLANNER_ARGS+=(--no-draft-vocab)
fi
if [ -f "$TERMINAL_DIR/data/draft_vocab.bin" ]; then
  PLANNER_ARGS+=(--draft-vocab-file "$TERMINAL_DIR/data/draft_vocab.bin")
fi

if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  for _ea in "${EXTRA_ARGS[@]}"; do
    PLANNER_ARGS+=(--extra-arg="$_ea")
  done
fi

SCRIPT_TERMINAL_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -f "$TERMINAL_DIR/serve/linger_profile.py" ]; then
  PLANNER_TERMINAL_DIR="$TERMINAL_DIR"
else
  PLANNER_TERMINAL_DIR="$SCRIPT_TERMINAL_DIR"
fi
LAUNCHER_PAYLOAD="$(PYTHONPATH="$PLANNER_TERMINAL_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 "${PLANNER_ARGS[@]}")"

# Optional binary --help compatibility check for older strata-poly builds (--basinkv-pool-mib and Metal --kv nvfp4)
ENGINE_HELP=""
if [ -x "$EXE_PATH" ]; then
  NEEDS_HELP="$(printf '%s' "$LAUNCHER_PAYLOAD" | python3 -c '
import json, sys
d = json.load(sys.stdin)
a = d["config"]["args"]
need = ("--basinkv-pool-mib" in a) or any(a[i] == "--kv" and i + 1 < len(a) and a[i + 1] == "nvfp4" for i in range(len(a)))
print("1" if need else "0")
')"
  if [ "$NEEDS_HELP" = "1" ]; then
    ENGINE_HELP="$("$EXE_PATH" --help 2>&1 || true)"  # --help exits 2; pipefail must not see that
  fi
fi

# Extract summary fields and finalize config JSON (applying legacy binary fallbacks + log path)
EVAL_ASSIGNMENTS="$(LAUNCHER_PAYLOAD="$LAUNCHER_PAYLOAD" python3 - "$CACHE_DIR" "$PORT" "$ENGINE_HELP" "$EXE_PATH" <<'PY'
import json, os, re, shlex, sys
cache_dir, port, engine_help, exe_path = sys.argv[1:5]
data = json.loads(os.environ["LAUNCHER_PAYLOAD"])
plan = data["plan"]
cfg = data["config"]
sp = plan["strata_profile"]
args = cfg["args"]

for pg_w in (plan.get("precision_guard_warnings") or []):
    print(str(pg_w), file=sys.stderr)

if engine_help:
    if "--basinkv-pool-mib" in args and "--basinkv-pool-mib" not in engine_help:
        print("注意: 这个 strata-poly 不支持 --basinkv-pool-mib，改用 BasinKV 静态冷块池（内存占用更高）", file=sys.stderr)
        idx = args.index("--basinkv-pool-mib")
        del args[idx:idx + 2]
        sp["basinkv_pool_mib"] = None
    for i in range(len(args) - 1):
        if args[i] == "--kv" and args[i + 1] == "nvfp4" and plan.get("backend") == "metal":
            if not re.search(r"nvfp4.*Apple Silicon Metal", engine_help):
                print("注意: 这个 strata-poly 不支持 Metal 原生 --kv nvfp4，自动回退到 --kv q8_0", file=sys.stderr)
                args[i + 1] = "q8_0"
                sp["kv"] = "q8_0"
            break

eff_mode = sp["effective_mode"]
cfg_file = f"{cache_dir}/runtime-{eff_mode}-{port}.json"
log_file = f"{cache_dir}/engine-{eff_mode}-{port}.log"
cfg["log"] = log_file

ram_gib = int(round((plan.get("host") or {}).get("ram_total_mib", 0) / 1024.0))
fields = {
    "RAM_GB": str(ram_gib),
    "BACKEND": str(plan.get("backend") or cfg.get("backend") or ""),
    "EFFECTIVE_MODE": eff_mode,
    "LINGER_TIER": str(plan.get("tier_label") or ""),
    "TIER_ID": str(plan.get("tier_id") or ""),
    "MATCHED_WHITELIST": "true" if plan.get("matched_whitelist") else "false",
    "ADMISSION": str(plan.get("admission") or ""),
    "BOTTLENECK_POOL": str(plan.get("bottleneck_pool") or "none"),
    "ADMISSION_REASONS": "; ".join(str(r) for r in (plan.get("reasons") or [])),
    "CTX": str(sp["context"]),
    "PARALLEL": str(sp["parallel"]),
    "KV_FMT": str(sp["kv"]),
    "BASINKV_ACTIVE": "1" if sp["basinkv"] else "0",
    "USE_PARTIAL_OPT": "0" if sp["lossless"] else "1",
    "CONV_CACHE_MIB": str(sp["conversation_cache_mib"]),
    "SHARED_PREFIX_MIB": str(sp["shared_prefix_mib"]),
    "CONV_DISK_DIR": str(sp.get("conversation_cache_dir") or ""),
    "SNAP_DTYPE": str(sp.get("snap_dtype") or ""),
    "REASONING_BUDGET": str(sp["reasoning_budget_tokens"]),
    "CFG_FILE": cfg_file,
    "LOG_FILE": log_file,
    "STRATA_ENV_SUMMARY": "".join(
        f" {k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("STRATA_") and v != ""
    ),
    "FINAL_CFG_JSON": json.dumps(cfg, indent=2, ensure_ascii=False),
}
for k, v in fields.items():
    print(f"{k}={shlex.quote(v)}")
PY
)"
eval "$EVAL_ASSIGNMENTS"

if [ "$DRY_RUN" = "1" ]; then
  echo "=== DRY RUN ==="
  VISION_SUMMARY=""
  if [ -n "$MMPROJ_PATH" ]; then
    VISION_SUMMARY=" | MMProj: ${MMPROJ_PATH} | Vision: ${VISION_EXE} ($([ "$VISION_CPU" = "1" ] && echo "cpu, threads=${VISION_THREADS}" || echo "gpu"), max_tokens=${VISION_TOKENS}$([ "$VISION_FAST_WARMUP" = "1" ] && [ "$VISION_CPU" != "1" ] && echo ", fast_warmup" || true))"
  fi
  SLOTS_DISP="$PARALLEL"
  if [ "$SLOTS_DISP" = "0" ]; then SLOTS_DISP="1"; fi
  echo "Detected RAM: ${RAM_GB} GiB | Backend: ${BACKEND} | Mode: ${EFFECTIVE_MODE}${LINGER_TIER:+ | Tier: ${LINGER_TIER}} | TierID: ${TIER_ID} | Whitelist: ${MATCHED_WHITELIST} | Admission: ${ADMISSION} | Ctx: ${CTX} | Slots: ${SLOTS_DISP} | KV: ${KV_FMT} | BasinKV: ${BASINKV_ACTIVE} | Partial-Cache Opts: ${USE_PARTIAL_OPT} | Profile: ${PROFILE_FILE:-none}${DFLASH2_PATH:+ | DFlash2: ${DFLASH2_PATH}}${VISION_SUMMARY}"
  printf 'ENV:%s\n' "$STRATA_ENV_SUMMARY"
  echo "Config JSON ($CFG_FILE):"
  printf '%s\n' "$FINAL_CFG_JSON"
  exit 0
fi

if [ "$ADMISSION" = "red" ]; then
  echo "警告: 硬件内存准入评估为 RED（瓶颈池: ${BOTTLENECK_POOL}）— ${ADMISSION_REASONS}" >&2
fi

mkdir -p "$CACHE_DIR"
if [ -n "$PIN_DIR" ]; then
  mkdir -p "$PIN_DIR"
fi
if [ "$SHARED_PREFIX_MIB" -gt 0 ]; then
  mkdir -p "$PREFIX_DIR"
fi
if [ -n "$CONV_DISK_DIR" ]; then
  mkdir -p "$CONV_DISK_DIR"
fi
if [ -n "$SAVE_PROFILE" ] && [ -n "$PROFILE_FILE" ]; then
  mkdir -p "$(dirname "$PROFILE_FILE")"
fi
printf '%s\n' "$FINAL_CFG_JSON" > "$CFG_FILE"

# Bootstrap lightweight Python venv once for serve.server + Monitor UI
VENV_PY="$PKG_DIR/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "== 首次启动：初始化轻量 Python 运行环境 (.venv) =="
  PY_SYS=""
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys, venv; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PY_SYS="$(command -v "$c")"
      break
    fi
  done
  if [ -n "$PY_SYS" ]; then
    "$PY_SYS" -m venv "$PKG_DIR/.venv"
    "$VENV_PY" -m pip install -q --upgrade pip
    "$VENV_PY" -m pip install -q -r "$TERMINAL_DIR/requirements.txt"
  elif command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$PKG_DIR/.venv"
    uv pip install --python "$VENV_PY" -r "$TERMINAL_DIR/requirements.txt"
  else
    echo "错误: 需要 Python >= 3.10（或 uv）来运行 HTTP API 与 Monitor 面板；可用 'brew install python@3.12' 或 'brew install uv' 安装一次。" >&2
    exit 1
  fi
fi

# Best-effort build of optional CPython streaming SSE accelerator (_fast_stream.c); falls back to pure Python cleanly
if [ -f "$TERMINAL_DIR/serve/build_fast_stream.py" ]; then
  "$VENV_PY" "$TERMINAL_DIR/serve/build_fast_stream.py" --best-effort || true
fi

SLOTS_DISP="$PARALLEL"
if [ "$SLOTS_DISP" = "0" ]; then SLOTS_DISP="1"; fi
echo "============================================================"
echo " PolyStrata Qwen4 (Linger-Opt, backend=${BACKEND}) 正在启动"
echo " 模式: $EFFECTIVE_MODE${LINGER_TIER:+ [$LINGER_TIER]} | TierID: $TIER_ID (whitelist=$MATCHED_WHITELIST) | 准入: $ADMISSION"
echo " 内存识别: ${RAM_GB} GiB | 上下文: ${CTX} | 并发槽: ${SLOTS_DISP} | KV: ${KV_FMT} | BasinKV: ${BASINKV_ACTIVE} | 提速近似项: ${USE_PARTIAL_OPT}"
echo " 缓存: conv=${CONV_CACHE_MIB} MiB | prefix=${SHARED_PREFIX_MIB} MiB | snap=${SNAP_DTYPE:-f32} | effort=${EFFORT_POSITION} | budget=${REASONING_BUDGET}"
echo " 画像: ${PROFILE_FILE:-未加载（传 --save-profile PATH 可自动学习并保存）}"
echo " 模型: $MODEL_FILE"
echo " API : http://${HOST}:${PORT}/v1"
echo " 监控: http://${HOST}:${PORT}"
echo " 日志: $LOG_FILE"
echo "============================================================"

cd "$TERMINAL_DIR"
SRV_ARGS=(-m serve.server --engine strata --config "$CFG_FILE" --host "$HOST" --port "$PORT")
if [ -n "$API_KEY" ]; then
  SRV_ARGS+=(--api-key "$API_KEY")
fi
exec "$VENV_PY" "${SRV_ARGS[@]}"

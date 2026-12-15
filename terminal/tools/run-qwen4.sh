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

EXE_PATH="${POLYSTRATA_BIN:-$PKG_DIR/bin/strata-poly}"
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
EFFORT_POSITION="end"
REASONING_BUDGET_OVERRIDE=""
SNAP_DTYPE_OVERRIDE=""
CHECKPOINT_DTYPE_OVERRIDE=""
PLE_MODE_OVERRIDE=""
PROMPT_BATCH_OVERRIDE=""
STAGE_MIB_OVERRIDE=""
USE_STAGE_FIT=""
USE_MOE_AGG=""
USE_RADIX_PREFIX=""
WINDOW_OVERRIDE=""
MTP_WINDOW_OVERRIDE=""
DFLASH2_INPUT=""
MMPROJ_INPUT=""
SAVE_PROFILE=""
USE_DRAFT_VOCAB="${USE_DRAFT_VOCAB:-1}"
USE_QSA="1"
USE_PROFILE="1"
USE_SWAP_ADAPTIVE="1"
USE_TRACE_EVENTS="0"
USE_API_MONITOR="0"
FORCE_BASINKV="0"
FORCE_LOSSLESS="0"
FORCE_FAST="0"
DRY_RUN="0"
MODEL_NAME="qwen4-35b-a3b"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
用法: ./run-qwen4.sh --model <模型目录或00001.gguf> [选项] [-- 额外透传给 strata-poly 的参数]

内置模式 (--mode):
  multi            [默认] 32K 多路长上下文最佳参数（<48 GB 自动启用 BasinKV Paged+CoW+Q8_0+QSA + fp16 快照；>=48 GB 保持无损 --kv-whole --kv q8_0 + 2路并发 + 共享前缀持久化 + 对话缓存）
  linger           Linger 按内存自动分档模式（全档位默认真多路并发，推荐一键启动；可用 --batch/--context/--lossless/--force-fast 显式覆盖）:
                     - <=18 GB Mac (16/18 GB): 24K 轻量 2 路 BasinKV QSA（pool 384 MiB + fp16 快照 + 512 MiB 对话缓存 + 512 MiB 共享前缀 + batch-mtp auto + consensus-bias 0.8；加 --batch 1 回退 24K 单路极速 Q8_0 KV + 1024 MiB 对话缓存）
                     - 19–47 GB Mac (24/32/36 GB): 32K 2 路 BasinKV QSA（pool 512/768 MiB + fp16 快照 + 1024 MiB 对话缓存 + batch-mtp auto + consensus-bias 0.8，后台调用不阻塞前台）
                     - 48–95 GB Mac (48/64 GB): 64K 4 路 100% 无损（--kv-whole --kv q8_0 + 无近似项 + FP32 快照 + 2048 MiB 对话缓存 + 2048 MiB 共享前缀）
                     - >=96 GB Mac (96/128/256 GB): 128K 8 路旗舰 100% 无损（--kv-whole --kv q8_0 + 无近似项 + FP32 快照 + 8192 MiB 对话缓存 + 8192 MiB 共享前缀 + decode_quantum=16 + 思考预算默认不限）
  linger-batch2    强制 32K 双路防阻塞模式（<=18 GB 用 384 MiB BasinKV QSA + fp16；24–36 GB 用 512/768 MiB BasinKV；>=48 GB 用无损 --kv-whole --kv q8_0）
  single           16K 单路极速模式（同样开启 1024 MiB 对话缓存 + 512 MiB 共享前缀持久化，避免后台调用冲掉主会话）
  single-lossless  16K 100% 无损单路模式（关闭 requant/剪枝/偏置，严格零近似损失；仍保留无损 KV 缓存与默认 answer_room 动态回答预留）

常用选项:
  --model <PATH>             必填。模型目录（如 ~/models/qwen4-gsq-rco-iq3_xxs）或 *-00001-of-00002.gguf 路径
  --mode <MODE>              模式：multi | linger | linger-batch2 | single | single-lossless（默认 multi）
  --port <PORT>              监听端口（默认 8080；若与本机 Linger TeamHub 8080 同机运行，建议传 --port 18080）
  --host <ADDR>              监听地址（默认 127.0.0.1；对外监听 0.0.0.0 时强烈建议同时传 --api-key）
  --api-key <KEY>            可选 API Key（Bearer token）
  --context <N>              覆盖上下文窗口（如 24576 / 32768 / 65536 / 131072）
  --batch <N>                覆盖并发槽数（0 或 1 为单路无 batch；--mode linger 48–95 GB 默认 4、>=96 GB 默认 8、其余默认 2）
  --model-name <ID>          OpenAI /v1/models 暴露的模型名（默认 qwen4-35b-a3b）
  --cache-dir <DIR>          运行配置、日志与共享前缀缓存目录（默认 <PKG_DIR>/.cache）
  --prefix-dir <DIR>         覆盖共享前缀持久化目录（默认 <CACHE_DIR>/shared-prefix）
  --pin-dir <DIR>            可选：启用 Host-RAM 持久化前缀 pin 目录（默认关闭；也兼容 -- --pin-dir[=]<DIR>，自动规范为绝对路径写入配置 JSON pin_dir 与引擎 --pin-dir）
  --conv-cache-mib <N>       覆盖 --conversation-cache-mib（<=18 GB 轻量 2 路默认 512，48–95 GB linger 默认 2048，>=96 GB linger 默认 8192，其余默认 1024；0 关闭）
  --shared-prefix-mib <N>    覆盖 --shared-prefix-mib（48–95 GB linger 默认 2048，>=96 GB linger 默认 8192，>=48 GB linger-batch2 默认 1024，其余默认 512；0 关闭）
  --prefill-bias-max <N>     覆盖 --prefill-cache-bias-max（0 不限，或 32..1048576；默认 2048，避免 256 token 断崖）
  --snap-dtype <FMT>         覆盖 --snap-dtype（f32 | fp16 | bf16；<=24 GB 开启缓存或 <48 GB 多路默认 fp16；>=48 GB 无损默认 f32）
  --checkpoint-dtype <FMT>   覆盖 --checkpoint-dtype（f32 | bf16 | q8_0；<=24 GB 多路缓存默认 q8_0）
  --ple-direct               显式启用 --ple-direct（<32 GB 默认开启，>=32 GB 默认使用 --ple-mmap）
  --ple-mmap                 显式启用 --ple-mmap（>=32 GB 默认开启）
  --prompt-batch <N>         覆盖 --prompt-batch（<32 GB 默认 256，>=32 GB 默认 1024，Apple M5 >=64 GB 默认 2048）
  --stage-mib <N>            覆盖 --stage-mib（正整数 MiB，自动替代默认 --stage-fit；不可与显式 --stage-fit 同时使用）
  --stage-fit                显式启用 Metal 整层冷专家 staging 自适应扩容（默认开启；可用 --no-stage-fit 关闭）
  --no-stage-fit             关闭默认开启的 --stage-fit
  --moe-agg                  显式启用 Metal 整层跨包聚合流式 MoE（默认开启；可用 --no-moe-agg 关闭）
  --no-moe-agg               关闭默认开启的 --moe-agg
  --radix-prefix             显式启用跨轮次动态 Radix 前缀分叉点检查点与多断点复用（linger/linger-batch2/multi 默认开启，single/single-lossless 默认关闭）
  --no-radix-prefix          关闭 --radix-prefix（在所有模式下生效）
  --window <N>               覆盖 --window（<32 GB 默认 2，>=32 GB 默认省略以使用引擎默认 8）
  --mtp-window <N>           覆盖 --mtp-window（MTP 草稿窗口大小；Apple M5 系列未设置时默认导出 STRATA_POLY_MTP_WINDOW=4）
  --basinkv                  即使在 >=48 GB Mac 上也显式启用 BasinKV 稀疏 KV 卸载
  --dflash2 <PATH>           启用 DFlash2 草稿模型（透传 --dflash2 <PATH>；未显式指定 --batch 或 --batch 0 时自动切为单路以释放 7-draft 窗口）
  --mmproj <PATH>            启用视觉编码器（写入 server.py vision 配置；默认自动查找同目录 strata-vision，可用 POLYSTRATA_VISION_BIN 覆盖）
  --save-profile <PATH>      指定并持续记录热点专家统计文件（透传给 strata-poly --expert-profile，如 expert-profile-linger.txt）
  --effort-position <POS>    覆盖 server JSON effort_position：end（默认，保持 KV 前缀对齐）或 start
  --reasoning-budget <N>     覆盖未指定预算时的默认思考上限 reasoning_budget_tokens（默认 0，交由 server answer_room 动态为回答预留 25% max_tokens；可显式指定正整数硬上限如 2048）
  --draft-vocab              启用零拷贝 106K 中英草稿词表（--draft-vocab-file，MTP/DFlash2 草稿只在其中猜词；默认开启，仅占 0.41 MB）
  --no-draft-vocab           关闭默认开启的草稿词表（也可用环境变量 USE_DRAFT_VOCAB=0 关闭）
  --no-qsa                   关闭 --basinkv-qsa（默认在 BasinKV 模式下开启）
  --no-swap-adaptive         关闭 <=24 GB Linger 模式自动开启的 --swap-adaptive 内存水位限流
  --trace                    开启轻量 TTRACE 事件采集（透传 --trace-events，可在 Monitor http://127.0.0.1:<PORT>/#ttrace 查看）
  --api-monitor              开启 API 请求监控面板 /api-monitor（在内存中保留最近 100 条请求的提示词与回答；默认关闭）
  --no-profile               不加载 expert-profile.txt（若同时传 --save-profile 则以 --save-profile 为准）
  --lossless                 即使在 16–36 GB Mac 上也关闭提速近似项（dense-requant/skip-weight/cache-bias/consensus-bias）
  --force-fast               即使在 >=48 GB Mac 上也强开提速近似项
  --dry-run                  仅打印自动识别的分档、配置 JSON 与启动命令，不写入缓存目录也不启动服务
  -h, --help                 显示帮助

说明:
  * 经实测验证的 Apple Silicon Metal 自动加速（--stage-fit、--moe-agg、硬件拓扑自适应、Apple10 能力自动启用与 INT8 DqCache 等）均已默认内置于 strata-poly 引擎，本脚本不再导出冗余的 STRATA_METAL_*=1 默认环境变量，仅默认导出 Qwen4 实测 FP16 GR 加速 STRATA_METAL_GR_FUSED=1 与 STRATA_METAL_Q4_PREFILL_F16=1（引擎内保持 FP32 GR 默认，外部设 =0 可覆盖），并在 Apple M5 系列（不含 M1–M4）额外导出 Qwen4 专属加速 STRATA_METAL_QSA_DECODE_FAST=1、STRATA_METAL_DENSE_I8_MIN_N=256、STRATA_METAL_DENSE_I8_MIN_K=512、STRATA_POLY_MTP_WINDOW=4（>=64 GB 默认 --prompt-batch 2048），其余 STRATA_METAL_* / STRATA_NEON_DOT_ROWS 仅在外部显式设置时透传；设 STRATA_METAL_AUTOTUNE=0 可回退全部引擎自动调优开关，也可使用 --no-stage-fit / --no-moe-agg 或单项环境变量显式覆盖；--stage-ring 跟随 --metal-optimize 默认开启（可用 --stage-ring 0、STRATA_METAL_STAGE_RING=0 或 --no-metal-optimize 关闭）；linger / linger-batch2 / multi 模式同时默认开启 --radix-prefix（可用 --no-radix-prefix 关闭）。
  * >=32 GB Mac 自动解除小内存限制：启用 --ple-mmap、--prompt-batch 1024，并省略 --defer-rank 0 与 --window 2（释放默认 8 窗口供 3-draft MTP / 7-draft DFlash2 使用）。
  * 本脚本不设置 STRATA_POLY_STAGE_RING（--stage-ring）与 STRATA_POLY_SME_PREFILL（M4 及更新芯片的 SME2 短提示路径，设为 auto 开启），二者按引擎自身默认，需要时在启动前自行设置。
  * 所有模式默认开启 effort_position="end"、reasoning_budget_tokens=0（交由 server answer_room 动态为回答预留 25% max_tokens，仍支持 --reasoning-budget <N> 显式设限）与 3-bit 退化工具调用循环保护（STRATA_DEGENERATE_LOOP_GUARD=1）；客户端显式传参始终优先。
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

while [ $# -gt 0 ]; do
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
    --pin-dir) need_val "$@"; PIN_DIR="$2"; shift 2;;
    --conv-cache-mib) need_val "$@"; CONV_CACHE_MIB_OVERRIDE="$2"; shift 2;;
    --shared-prefix-mib) need_val "$@"; SHARED_PREFIX_MIB_OVERRIDE="$2"; shift 2;;
    --prefill-bias-max) need_val "$@"; PREFILL_BIAS_MAX="$2"; shift 2;;
    --snap-dtype) need_val "$@"; SNAP_DTYPE_OVERRIDE="$2"; shift 2;;
    --checkpoint-dtype) need_val "$@"; CHECKPOINT_DTYPE_OVERRIDE="$2"; shift 2;;
    --ple-direct) PLE_MODE_OVERRIDE="direct"; shift;;
    --ple-mmap) PLE_MODE_OVERRIDE="mmap"; shift;;
    --prompt-batch) need_val "$@"; PROMPT_BATCH_OVERRIDE="$2"; shift 2;;
    --stage-mib) need_val "$@"; STAGE_MIB_OVERRIDE="$2"; shift 2;;
    --stage-fit) USE_STAGE_FIT="1"; shift;;
    --no-stage-fit) USE_STAGE_FIT="0"; shift;;
    --moe-agg) USE_MOE_AGG="1"; shift;;
    --no-moe-agg) USE_MOE_AGG="0"; shift;;
    --radix-prefix) USE_RADIX_PREFIX="1"; shift;;
    --no-radix-prefix) USE_RADIX_PREFIX="0"; shift;;
    --window) need_val "$@"; WINDOW_OVERRIDE="$2"; shift 2;;
    --mtp-window) need_val "$@"; MTP_WINDOW_OVERRIDE="$2"; shift 2;;
    --basinkv) FORCE_BASINKV="1"; shift;;
    --dflash2) need_val "$@"; DFLASH2_INPUT="$2"; shift 2;;
    --mmproj) need_val "$@"; MMPROJ_INPUT="$2"; shift 2;;
    --save-profile) need_val "$@"; SAVE_PROFILE="$2"; shift 2;;
    --effort-position) need_val "$@"; EFFORT_POSITION="$2"; shift 2;;
    --reasoning-budget) need_val "$@"; REASONING_BUDGET_OVERRIDE="$2"; shift 2;;
    --draft-vocab) USE_DRAFT_VOCAB="1"; shift;;
    --no-draft-vocab) USE_DRAFT_VOCAB="0"; shift;;
    --no-qsa) USE_QSA="0"; shift;;
    --no-swap-adaptive) USE_SWAP_ADAPTIVE="0"; shift;;
    --trace|--trace-events) USE_TRACE_EVENTS="1"; shift;;
    --api-monitor) USE_API_MONITOR="1"; shift;;
    --no-profile) USE_PROFILE="0"; shift;;
    --lossless) FORCE_LOSSLESS="1"; shift;;
    --force-fast) FORCE_FAST="1"; shift;;
    --dry-run) DRY_RUN="1"; shift;;
    -h|--help) usage; exit 0;;
    --) shift; EXTRA_ARGS+=("$@"); break;;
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
  case "$STAGE_MIB_OVERRIDE" in
    *[!0-9]*) echo "错误: --stage-mib 必须是正整数，收到 '$STAGE_MIB_OVERRIDE'" >&2; exit 2;;
    *)
      if [ "$STAGE_MIB_OVERRIDE" -le 0 ]; then
        echo "错误: --stage-mib 必须是正整数，收到 '$STAGE_MIB_OVERRIDE'" >&2; exit 2
      fi
      ;;
  esac
fi

if [ -n "$STAGE_MIB_OVERRIDE" ] && [ "$USE_STAGE_FIT" = "1" ]; then
  echo "错误: --stage-mib 与 --stage-fit 互斥，不能同时指定" >&2
  exit 2
fi

if [ -n "$WINDOW_OVERRIDE" ]; then
  case "$WINDOW_OVERRIDE" in
    *[!0-9]*|0) echo "错误: --window 必须是正整数，收到 '$WINDOW_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$MTP_WINDOW_OVERRIDE" ]; then
  case "$MTP_WINDOW_OVERRIDE" in
    *[!0-9]*) echo "错误: --mtp-window 必须是正整数，收到 '$MTP_WINDOW_OVERRIDE'" >&2; exit 2;;
    *)
      if [ "$MTP_WINDOW_OVERRIDE" -le 0 ]; then
        echo "错误: --mtp-window 必须是正整数，收到 '$MTP_WINDOW_OVERRIDE'" >&2; exit 2
      fi
      ;;
  esac
fi

if [ -n "$SNAP_DTYPE_OVERRIDE" ]; then
  case "$SNAP_DTYPE_OVERRIDE" in
    f32|fp16|bf16) ;;
    *) echo "错误: --snap-dtype 仅支持 f32 | fp16 | bf16，收到 '$SNAP_DTYPE_OVERRIDE'" >&2; exit 2;;
  esac
fi

if [ -n "$CHECKPOINT_DTYPE_OVERRIDE" ]; then
  case "$CHECKPOINT_DTYPE_OVERRIDE" in
    f32|bf16|q8_0) ;;
    *) echo "错误: --checkpoint-dtype 仅支持 f32 | bf16 | q8_0，收到 '$CHECKPOINT_DTYPE_OVERRIDE'" >&2; exit 2;;
  esac
fi

case "$EFFORT_POSITION" in
  start|end) ;;
  *) echo "错误: --effort-position 仅支持 start | end，收到 '$EFFORT_POSITION'" >&2; exit 2;;
esac

case "$PREFILL_BIAS_MAX" in
  ''|*[!0-9]*) echo "错误: --prefill-bias-max 必须是 0（不限）或 32..1048576 的整数，收到 '$PREFILL_BIAS_MAX'" >&2; exit 2;;
  *)
    if [ "$PREFILL_BIAS_MAX" -ne 0 ] && { [ "$PREFILL_BIAS_MAX" -lt 32 ] || [ "$PREFILL_BIAS_MAX" -gt 1048576 ]; }; then
      echo "错误: --prefill-bias-max 必须是 0（不限）或 32..1048576 之间的整数，收到 '$PREFILL_BIAS_MAX'" >&2; exit 2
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

if [ -z "$PREFIX_DIR" ]; then
  PREFIX_DIR="$CACHE_DIR/shared-prefix"
fi

# Opt-in --pin-dir: accept first-class --pin-dir <DIR> and/or -- --pin-dir[=]<DIR> in EXTRA_ARGS.
# Last non-empty value wins (trailing empty or dangling --pin-dir never clobbers), all raw --pin-dir
# tokens are stripped from EXTRA_ARGS, and the final path is canonicalized to an absolute path before
# rendering runtime JSON or cd-ing into TERMINAL_DIR so Python server.py and C++ strata-poly always match.
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  FILTERED_EXTRA_ARGS=()
  extra_i=0
  while [ "$extra_i" -lt "${#EXTRA_ARGS[@]}" ]; do
    extra_arg="${EXTRA_ARGS[$extra_i]}"
    if [ "$extra_arg" = "--pin-dir" ]; then
      if [ $((extra_i + 1)) -lt "${#EXTRA_ARGS[@]}" ]; then
        extra_val="${EXTRA_ARGS[$((extra_i + 1))]}"
        if [ -n "${extra_val//[[:space:]]/}" ]; then
          PIN_DIR="$extra_val"
        fi
        extra_i=$((extra_i + 2))
        continue
      fi
      extra_i=$((extra_i + 1))
      continue
    elif [[ "$extra_arg" == --pin-dir=* ]]; then
      extra_val="${extra_arg#--pin-dir=}"
      if [ -n "${extra_val//[[:space:]]/}" ]; then
        PIN_DIR="$extra_val"
      fi
      extra_i=$((extra_i + 1))
      continue
    fi
    FILTERED_EXTRA_ARGS+=("$extra_arg")
    extra_i=$((extra_i + 1))
  done
  if [ "${#FILTERED_EXTRA_ARGS[@]}" -gt 0 ]; then
    EXTRA_ARGS=("${FILTERED_EXTRA_ARGS[@]}")
  else
    EXTRA_ARGS=()
  fi
fi

if [ -n "$PIN_DIR" ]; then
  PIN_DIR="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$PIN_DIR")"
fi

if [ "$HOST" != "127.0.0.1" ] && [ "$HOST" != "localhost" ] && [ -z "$API_KEY" ]; then
  echo "警告: 监听非本机地址 ($HOST) 且未设置 --api-key，存在未授权访问风险，建议补充 --api-key！" >&2
fi

# Resolve model GGUF path & expert-profile.txt
if [ -d "$MODEL_INPUT" ]; then
  MODEL_DIR="$(cd "$MODEL_INPUT" && pwd)"
  MODEL_FILE="$(find "$MODEL_DIR" -maxdepth 1 -type f -name '*-00001-of-*.gguf' | head -n 1 || true)"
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
if [ -n "$MMPROJ_INPUT" ]; then
  MMPROJ_PATH="$(python3 -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$MMPROJ_INPUT")"
  if [ "$DRY_RUN" != "1" ] && [ ! -f "$MMPROJ_PATH" ]; then
    echo "错误: --mmproj 文件不存在: '$MMPROJ_PATH'" >&2
    exit 2
  fi
  if [ -n "${POLYSTRATA_VISION_BIN:-}" ]; then
    VISION_EXE="$POLYSTRATA_VISION_BIN"
  elif [ -x "$(dirname "$EXE_PATH")/strata-vision" ]; then
    VISION_EXE="$(dirname "$EXE_PATH")/strata-vision"
  else
    VISION_EXE="$PKG_DIR/bin/strata-vision"
  fi
fi

# Detect Apple Silicon unified memory (GiB); allow POLYSTRATA_TEST_RAM_GB override for dry-run testing
if [ -n "${POLYSTRATA_TEST_RAM_GB:-}" ]; then
  RAM_GB="$POLYSTRATA_TEST_RAM_GB"
else
  MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 17179869184)"
  RAM_GB="$(( (MEM_BYTES + 536870912) / 1073741824 ))"
fi
if [ -n "${POLYSTRATA_TEST_CHIP:-}" ]; then
  CHIP_BRAND="$POLYSTRATA_TEST_CHIP"
else
  CHIP_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "")"
fi
IS_APPLE_M5="0"
case "$CHIP_BRAND" in
  "Apple M5"|"Apple M5 "*) IS_APPLE_M5="1" ;;
esac

USE_PARTIAL_OPT="1"
if [ "$MODE" = "single-lossless" ] || [ "$FORCE_LOSSLESS" = "1" ]; then
  USE_PARTIAL_OPT="0"
elif [ "$RAM_GB" -ge 48 ] && [ "$FORCE_FAST" != "1" ]; then
  USE_PARTIAL_OPT="0"
fi

# Proportional unified-memory host floor matching metal_poly_setup.default_min_free_mib()
if [ "$RAM_GB" -le 16 ]; then
  MIN_FREE_MIB="1024"
elif [ "$RAM_GB" -le 18 ]; then
  MIN_FREE_MIB="1152"
elif [ "$RAM_GB" -le 24 ]; then
  MIN_FREE_MIB="1536"
else
  MIN_FREE_MIB="2560"
fi

# Remove <=24 GB small-Mac crutches on >=32 GB Macs while keeping <=24 GB protections intact
if [ -n "$PROMPT_BATCH_OVERRIDE" ]; then
  PROMPT_BATCH="$PROMPT_BATCH_OVERRIDE"
elif [ "$IS_APPLE_M5" = "1" ] && [ "$RAM_GB" -ge 64 ]; then
  PROMPT_BATCH="2048"
elif [ "$RAM_GB" -ge 32 ]; then
  PROMPT_BATCH="1024"
else
  PROMPT_BATCH="256"
fi

if [ "$PLE_MODE_OVERRIDE" = "direct" ]; then
  PLE_FLAG="--ple-direct"
elif [ "$PLE_MODE_OVERRIDE" = "mmap" ]; then
  PLE_FLAG="--ple-mmap"
elif [ "$RAM_GB" -ge 32 ]; then
  PLE_FLAG="--ple-mmap"
else
  PLE_FLAG="--ple-direct"
fi

# Build strata-poly args
ARGS=(
  "--model" "$MODEL_FILE"
  "--prompt-batch" "$PROMPT_BATCH"
  "--metal-optimize"
  "--metal-memory" "balanced"
  "$PLE_FLAG"
  "--conversation-cache-min-free-mib" "$MIN_FREE_MIB"
)

if [ "$RAM_GB" -lt 32 ]; then
  ARGS+=("--defer-rank" "0")
fi

if [ -n "$WINDOW_OVERRIDE" ]; then
  ARGS+=("--window" "$WINDOW_OVERRIDE")
elif [ "$USE_PARTIAL_OPT" = "1" ] && [ "$RAM_GB" -le 24 ] && { [ "$MODE" = "linger" ] || [ "$MODE" = "linger-batch2" ] || [ "$MODE" = "multi" ]; }; then
  ARGS+=("--partial-window" "4")
elif [ "$RAM_GB" -lt 32 ]; then
  ARGS+=("--window" "2")
fi
if [ -n "$MTP_WINDOW_OVERRIDE" ]; then
  ARGS+=("--mtp-window" "$MTP_WINDOW_OVERRIDE")
fi
if [ -n "$PROFILE_FILE" ]; then
  ARGS+=("--expert-profile" "$PROFILE_FILE")
fi

if [ "$USE_DRAFT_VOCAB" = "1" ] && [ -f "$TERMINAL_DIR/data/draft_vocab.bin" ]; then
  ARGS+=("--draft-vocab-file" "$TERMINAL_DIR/data/draft_vocab.bin")
fi

DFLASH2_SOLO="0"
if [ -n "$DFLASH2_PATH" ]; then
  ARGS+=("--dflash2" "$DFLASH2_PATH")
  if [ -z "$BATCH_OVERRIDE" ] || [ "$BATCH_OVERRIDE" -eq 0 ]; then
    DFLASH2_SOLO="1"
  else
    echo "注意: --dflash2 仅在单路解码（solo window）生效；当前同时指定了 --batch ${BATCH_OVERRIDE}，并发多槽位不会使用 DFlash2（如需纯 DFlash2 加速请省略 --batch 或传 --batch 0）。" >&2
  fi
fi

SOLO_REQUESTED="0"
if [ "$DFLASH2_SOLO" = "1" ] || { [ -n "$BATCH_OVERRIDE" ] && [ "$BATCH_OVERRIDE" -le 1 ]; }; then
  SOLO_REQUESTED="1"
fi

PARALLEL="0"
DECODE_QUANTUM="8"
EFFECTIVE_MODE="$MODE"
LINGER_TIER=""

if [ "$MODE" = "linger" ]; then
  if [ "$RAM_GB" -ge 96 ]; then
    if [ "$SOLO_REQUESTED" = "1" ]; then
      EFFECTIVE_MODE="linger"
      if [ "$DFLASH2_SOLO" = "1" ]; then
        LINGER_TIER=">=96GB (128K 1-slot flagship lossless, --dflash2)"
      else
        LINGER_TIER=">=96GB (128K 1-slot flagship lossless, --batch ${BATCH_OVERRIDE} override)"
      fi
    else
      EFFECTIVE_MODE="linger-flagship-batch8"
      DECODE_QUANTUM="16"
      if [ -n "$BATCH_OVERRIDE" ] && [ "$BATCH_OVERRIDE" -ne 8 ]; then
        LINGER_TIER=">=96GB (128K ${BATCH_OVERRIDE}-slot flagship lossless, --batch ${BATCH_OVERRIDE} override)"
      else
        LINGER_TIER=">=96GB (128K 8-slot flagship lossless)"
      fi
    fi
  elif [ "$RAM_GB" -ge 48 ]; then
    if [ "$SOLO_REQUESTED" = "1" ]; then
      EFFECTIVE_MODE="linger"
      if [ "$DFLASH2_SOLO" = "1" ]; then
        LINGER_TIER="48-95GB (64K 1-slot lossless, --dflash2)"
      else
        LINGER_TIER="48-95GB (64K 1-slot lossless, --batch ${BATCH_OVERRIDE} override)"
      fi
    else
      EFFECTIVE_MODE="linger-lossless-batch4"
      if [ -n "$BATCH_OVERRIDE" ] && [ "$BATCH_OVERRIDE" -ne 4 ]; then
        LINGER_TIER="48-95GB (64K ${BATCH_OVERRIDE}-slot lossless, --batch ${BATCH_OVERRIDE} override)"
      else
        LINGER_TIER="48-95GB (64K 4-slot lossless)"
      fi
    fi
  elif [ "$RAM_GB" -gt 18 ]; then
    if [ "$SOLO_REQUESTED" = "1" ]; then
      EFFECTIVE_MODE="linger"
      if [ "$DFLASH2_SOLO" = "1" ]; then
        LINGER_TIER="24-36GB (24K 1-slot fast, --dflash2)"
      else
        LINGER_TIER="24-36GB (24K 1-slot fast, --batch ${BATCH_OVERRIDE} override)"
      fi
    else
      EFFECTIVE_MODE="linger-batch2"
      LINGER_TIER="24-36GB (32K 2-slot BasinKV)"
    fi
  else
    if [ "$SOLO_REQUESTED" = "1" ]; then
      EFFECTIVE_MODE="linger"
      if [ "$DFLASH2_SOLO" = "1" ]; then
        LINGER_TIER="<=18GB (24K 1-slot fast, --dflash2)"
      else
        LINGER_TIER="<=18GB (24K 1-slot fast, --batch ${BATCH_OVERRIDE} override)"
      fi
    else
      EFFECTIVE_MODE="linger-compact-batch2"
      if [ -n "$BATCH_OVERRIDE" ] && [ "$BATCH_OVERRIDE" -gt 2 ]; then
        LINGER_TIER="<=18GB (24K ${BATCH_OVERRIDE}-slot BasinKV compact, --batch ${BATCH_OVERRIDE} override)"
      else
        LINGER_TIER="<=18GB (24K 2-slot BasinKV compact)"
      fi
    fi
  fi
elif [ "$MODE" = "linger-batch2" ]; then
  if [ "$SOLO_REQUESTED" = "1" ]; then
    EFFECTIVE_MODE="linger"
    if [ "$RAM_GB" -ge 48 ]; then
      LINGER_TIER=">=48GB (32K 1-slot lossless, solo override)"
    elif [ "$RAM_GB" -gt 18 ]; then
      LINGER_TIER="24-36GB (24K 1-slot fast, solo override)"
    else
      LINGER_TIER="<=18GB (24K 1-slot fast, solo override)"
    fi
  elif [ "$RAM_GB" -ge 48 ]; then
    EFFECTIVE_MODE="linger-lossless-batch2"
    LINGER_TIER=">=48GB (32K 2-slot lossless)"
  elif [ "$RAM_GB" -gt 18 ]; then
    LINGER_TIER="24-36GB (32K 2-slot BasinKV)"
  else
    LINGER_TIER="<=18GB (32K 2-slot BasinKV)"
  fi
fi

if [ -n "$CONV_CACHE_MIB_OVERRIDE" ]; then
  CONV_CACHE_MIB="$CONV_CACHE_MIB_OVERRIDE"
elif [ "$MODE" = "linger" ] && [ "$RAM_GB" -ge 96 ]; then
  CONV_CACHE_MIB="8192"
elif [ "$MODE" = "linger" ] && [ "$RAM_GB" -ge 48 ]; then
  CONV_CACHE_MIB="2048"
elif [ "$EFFECTIVE_MODE" = "linger-compact-batch2" ]; then
  CONV_CACHE_MIB="512"
else
  CONV_CACHE_MIB="1024"
fi

CONV_DISK_DIR=""
if [ "$CONV_CACHE_MIB" -gt 0 ]; then
  ARGS+=("--conversation-cache-mib" "$CONV_CACHE_MIB")
  if [ -n "$CHECKPOINT_DTYPE_OVERRIDE" ]; then
    ARGS+=("--checkpoint-dtype" "$CHECKPOINT_DTYPE_OVERRIDE")
  elif [ "$USE_PARTIAL_OPT" = "1" ] && [ "$RAM_GB" -le 24 ] && { [ "$MODE" = "linger" ] || [ "$MODE" = "linger-batch2" ] || [ "$MODE" = "multi" ]; }; then
    ARGS+=("--checkpoint-dtype" "q8_0")
  fi
  if [ "$USE_PARTIAL_OPT" = "1" ] && [ "$RAM_GB" -le 24 ] && { [ "$MODE" = "linger" ] || [ "$MODE" = "linger-batch2" ] || [ "$MODE" = "multi" ]; }; then
    CONV_DISK_DIR="$CACHE_DIR/conv-disk"
    ARGS+=(
      "--park-checkpoints" "2"
      "--conversation-cache-dir" "$CONV_DISK_DIR"
      "--conversation-cache-disk-mib" "512"
    )
  fi
elif [ -n "$CHECKPOINT_DTYPE_OVERRIDE" ]; then
  ARGS+=("--checkpoint-dtype" "$CHECKPOINT_DTYPE_OVERRIDE")
fi

if [ -n "$SHARED_PREFIX_MIB_OVERRIDE" ]; then
  SHARED_PREFIX_MIB="$SHARED_PREFIX_MIB_OVERRIDE"
elif [ "$MODE" = "linger" ] && [ "$RAM_GB" -ge 96 ]; then
  SHARED_PREFIX_MIB="8192"
elif [ "$MODE" = "linger" ] && [ "$RAM_GB" -ge 48 ]; then
  SHARED_PREFIX_MIB="2048"
elif [ "$MODE" = "linger-batch2" ] && [ "$RAM_GB" -ge 48 ]; then
  SHARED_PREFIX_MIB="1024"
else
  SHARED_PREFIX_MIB="512"
fi

REASONING_BUDGET="${REASONING_BUDGET_OVERRIDE:-0}"

append_basinkv_args() {
  local pool_mib="$1"
  ARGS+=(
    "--basinkv"
    "--basinkv-index" "sphere"
    "--basinkv-kv-quant" "wht_int4"
    "--basinkv-pool-mib" "$pool_mib"
    "--basinkv-hot-quant" "q8_0"
  )
  if [ "$USE_QSA" = "1" ]; then
    ARGS+=("--basinkv-qsa")
  fi
}

default_basinkv_pool_mib() {
  if [ "$RAM_GB" -le 18 ]; then
    echo "384"
  elif [ "$RAM_GB" -le 24 ]; then
    echo "512"
  elif [ "$RAM_GB" -le 48 ]; then
    echo "768"
  else
    echo "1024"
  fi
}

append_partial_opt_args() {
  local with_consensus="$1"
  local dq_mode="q4_k"
  if [ "$RAM_GB" -le 24 ]; then
    dq_mode="q4_k+head"
  fi
  ARGS+=(
    "--dense-requant" "$dq_mode"
    "--skip-weight" "0.06"
    "--tail-renorm"
    "--cache-bias" "1.0"
    "--cache-bias-from-rank" "2"
    "--prefill-cache-bias" "1.0"
    "--prefill-cache-bias-max" "$PREFILL_BIAS_MAX"
    "--prefill-skip-weight" "0.04"
    "--prefill-prefetch"
  )
  if [ "$with_consensus" = "1" ]; then
    ARGS+=("--consensus-bias" "0.8")
  fi
}

if [ "$EFFECTIVE_MODE" = "linger-compact-batch2" ]; then
  CTX="${CTX_OVERRIDE:-24576}"
  PARALLEL="${BATCH_OVERRIDE:-2}"
  ARGS+=("--max-context" "$CTX")
  append_basinkv_args "384"
  ARGS+=("--batch-mtp" "auto")
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "1"
  fi
elif [ "$EFFECTIVE_MODE" = "multi" ] || [ "$EFFECTIVE_MODE" = "linger-batch2" ]; then
  CTX="${CTX_OVERRIDE:-32768}"
  if [ "$SOLO_REQUESTED" = "1" ]; then
    PARALLEL="0"
  else
    PARALLEL="${BATCH_OVERRIDE:-2}"
  fi
  ARGS+=("--max-context" "$CTX")
  if [ "$RAM_GB" -lt 48 ] || [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "$(default_basinkv_pool_mib)"
  else
    ARGS+=("--kv-whole" "--kv" "q8_0")
  fi
  if [ "$PARALLEL" -gt 0 ]; then
    ARGS+=("--batch-mtp" "auto")
  fi
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "$([ "$PARALLEL" -gt 0 ] && echo 1 || echo 0)"
  fi
elif [ "$EFFECTIVE_MODE" = "linger-flagship-batch8" ]; then
  CTX="${CTX_OVERRIDE:-131072}"
  PARALLEL="${BATCH_OVERRIDE:-8}"
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "1024"
  else
    ARGS+=("--kv-whole" "--kv" "q8_0")
  fi
  ARGS+=("--batch-mtp" "auto")
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "1"
  fi
elif [ "$EFFECTIVE_MODE" = "linger-lossless-batch4" ]; then
  CTX="${CTX_OVERRIDE:-65536}"
  PARALLEL="${BATCH_OVERRIDE:-4}"
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "1024"
  else
    ARGS+=("--kv-whole" "--kv" "q8_0")
  fi
  ARGS+=("--batch-mtp" "auto")
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "1"
  fi
elif [ "$EFFECTIVE_MODE" = "linger-lossless-batch2" ]; then
  CTX="${CTX_OVERRIDE:-32768}"
  PARALLEL="${BATCH_OVERRIDE:-2}"
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ]; then
    append_basinkv_args "1024"
  else
    ARGS+=("--kv-whole" "--kv" "q8_0")
  fi
  ARGS+=("--batch-mtp" "auto")
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "1"
  fi
elif [ "$EFFECTIVE_MODE" = "linger" ]; then
  if [ "$RAM_GB" -ge 96 ]; then
    CTX="${CTX_OVERRIDE:-131072}"
  elif [ "$RAM_GB" -ge 48 ]; then
    CTX="${CTX_OVERRIDE:-65536}"
  else
    CTX="${CTX_OVERRIDE:-24576}"
  fi
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ] || { [ "$RAM_GB" -lt 48 ] && [ "$CTX" -ge 32768 ]; }; then
    append_basinkv_args "$(default_basinkv_pool_mib)"
  elif [ "$RAM_GB" -ge 48 ]; then
    ARGS+=("--kv-whole" "--kv" "q8_0")
  else
    ARGS+=("--kv" "q8_0")
  fi
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "0"
  fi
else
  # single | single-lossless
  CTX="${CTX_OVERRIDE:-16384}"
  ARGS+=("--max-context" "$CTX")
  if [ "$FORCE_BASINKV" = "1" ] || { [ "$RAM_GB" -lt 48 ] && [ "$CTX" -ge 32768 ]; }; then
    append_basinkv_args "$(default_basinkv_pool_mib)"
  elif [ "$RAM_GB" -ge 48 ]; then
    ARGS+=("--kv-whole" "--kv" "q8_0")
  else
    ARGS+=("--kv" "q8_0")
  fi
  if [ "$USE_PARTIAL_OPT" = "1" ]; then
    append_partial_opt_args "0"
  fi
fi

# Enable --snap-dtype fp16 on <=24 GB Macs whenever shared-prefix or conversation caching is active,
# and in <48 GB multi/linger-batch2 modes or explicit --basinkv (>=48 GB lossless stays on FP32 snapshots)
SNAP_DTYPE="$SNAP_DTYPE_OVERRIDE"
if [ -z "$SNAP_DTYPE" ]; then
  if [ "$EFFECTIVE_MODE" = "linger-batch2" ] || [ "$EFFECTIVE_MODE" = "linger-compact-batch2" ]; then
    SNAP_DTYPE="fp16"
  elif [ "$EFFECTIVE_MODE" = "multi" ] && { [ "$RAM_GB" -lt 48 ] || [ "$FORCE_BASINKV" = "1" ]; }; then
    SNAP_DTYPE="fp16"
  elif [ "$RAM_GB" -le 24 ] && { [ "$SHARED_PREFIX_MIB" -gt 0 ] || [ "$CONV_CACHE_MIB" -gt 0 ]; }; then
    SNAP_DTYPE="fp16"
  fi
fi
if [ -n "$SNAP_DTYPE" ]; then
  ARGS+=("--snap-dtype" "$SNAP_DTYPE")
fi

# Enable --swap-adaptive for <=24 GB Macs in linger / linger-batch2 modes (engine CLI stays opt-in by default)
if [ "$USE_SWAP_ADAPTIVE" = "1" ] && [ "$RAM_GB" -le 24 ] && { [ "$MODE" = "linger" ] || [ "$MODE" = "linger-batch2" ]; }; then
  ARGS+=("--swap-adaptive")
fi

# --stage-fit and --moe-agg default ON in strata-poly on Metal (controlled by STRATA_METAL_AUTOTUNE);
# only forward explicit CLI choices so --no-* opts out and STRATA_METAL_AUTOTUNE=0 rolls back cleanly.
if [ -n "$STAGE_MIB_OVERRIDE" ]; then
  ARGS+=("--stage-mib" "$STAGE_MIB_OVERRIDE")
elif [ "$USE_STAGE_FIT" = "1" ]; then
  ARGS+=("--stage-fit")
elif [ "$USE_STAGE_FIT" = "0" ]; then
  ARGS+=("--no-stage-fit")
fi
if [ "$USE_MOE_AGG" = "1" ]; then
  ARGS+=("--moe-agg")
elif [ "$USE_MOE_AGG" = "0" ]; then
  ARGS+=("--no-moe-agg")
fi

# Dynamic Radix prefix reuse defaults ON for agent/coding multi-turn modes (linger, linger-batch2, multi)
# and OFF for single / single-lossless, with explicit --radix-prefix / --no-radix-prefix overrides.
if [ "$USE_RADIX_PREFIX" = "1" ]; then
  EFFECTIVE_RADIX_PREFIX="1"
elif [ "$USE_RADIX_PREFIX" = "0" ]; then
  EFFECTIVE_RADIX_PREFIX="0"
else
  case "$MODE" in
    linger|linger-batch2|multi) EFFECTIVE_RADIX_PREFIX="1" ;;
    *) EFFECTIVE_RADIX_PREFIX="0" ;;
  esac
fi
if [ "$EFFECTIVE_RADIX_PREFIX" = "1" ]; then
  ARGS+=("--radix-prefix")
fi

# Opt-in lightweight TTRACE control lines for GET /v1/trace and Monitor #ttrace
if [ "$USE_TRACE_EVENTS" = "1" ]; then
  ARGS+=("--trace-events")
fi

# The paged BasinKV cold-block pool (--basinkv-pool-mib) is newer than some strata-poly builds. An engine that
# does not list it in --help would stop at "unknown option", so drop the flag and run the static cold-block pool.
if [ -x "$EXE_PATH" ]; then
  for i in "${!ARGS[@]}"; do
    if [ "${ARGS[$i]}" = "--basinkv-pool-mib" ]; then
      ENGINE_HELP="$("$EXE_PATH" --help 2>&1 || true)"  # --help exits 2; pipefail must not see that
      if ! grep -q -- "--basinkv-pool-mib" <<<"$ENGINE_HELP"; then
        echo "注意: 这个 strata-poly 不支持 --basinkv-pool-mib，改用 BasinKV 静态冷块池（内存占用更高）" >&2
        ARGS=("${ARGS[@]:0:$i}" "${ARGS[@]:$((i + 2))}")
      fi
      break
    fi
  done
fi

# Enable shared-prefix persistence across ALL modes (multi, linger, linger-batch2, single, single-lossless)
if [ "$SHARED_PREFIX_MIB" -gt 0 ]; then
  ARGS+=(
    "--shared-prefix-mib" "$SHARED_PREFIX_MIB"
    "--shared-prefix-dir" "$PREFIX_DIR"
  )
fi

if [ -n "$PIN_DIR" ]; then
  ARGS+=("--pin-dir" "$PIN_DIR")
fi

if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  ARGS+=("${EXTRA_ARGS[@]}")
fi

CFG_FILE="$CACHE_DIR/runtime-${EFFECTIVE_MODE}-${PORT}.json"
LOG_FILE="$CACHE_DIR/engine-${EFFECTIVE_MODE}-${PORT}.log"

render_config_json() {
  python3 - "$EXE_PATH" "$TERMINAL_DIR" "$TOKENIZER_DIR" "$MODEL_NAME" "$EFFECTIVE_MODE" "$RAM_GB" "$PORT" \
    "$PARALLEL" "$DECODE_QUANTUM" "$SHARED_PREFIX_MIB" "$PREFIX_DIR" "$PIN_DIR" "$EFFECTIVE_RADIX_PREFIX" \
    "$USE_API_MONITOR" "$LOG_FILE" "$EFFORT_POSITION" \
    "$REASONING_BUDGET" "$DFLASH2_PATH" "$MMPROJ_PATH" "$VISION_EXE" "$MODEL_FILE" \
    "${ARGS[@]}" <<'PY'
import json, sys
(exe_path, term_dir, tok_dir, model_name, mode, ram_gb, port,
 parallel, decode_quantum, sp_mib, sp_dir, pin_dir, radix_prefix, api_monitor, log_file, effort_pos,
 budget_toks, dflash2_path, mmproj_path, vision_exe, model_file, *args) = sys.argv[1:]
cfg = {
    "exe": exe_path,
    "args": args,
    "cwd": term_dir,
    "tokenizer": tok_dir,
    "model_name": model_name,
    "display_name": f"Qwen4-35B-A3B ({mode}, {ram_gb}GB Mac, Linger-Opt)",
    "arch": "qwen4exp",
    "effort_position": effort_pos,
    "reasoning_budget_tokens": int(budget_toks),
    "log": log_file,
    "lib_dirs": [],
    "port": int(port),
    "backend": "metal",
    "open_browser": False,
}
if int(parallel) > 0:
    cfg["parallel"] = int(parallel)
    cfg["max_active_decode"] = min(int(parallel), 2) if int(ram_gb) < 48 else int(parallel)
    cfg["decode_quantum"] = int(decode_quantum)
if int(sp_mib) > 0:
    cfg["shared_prefix_mib"] = int(sp_mib)
    cfg["shared_prefix_dir"] = sp_dir
if int(radix_prefix) > 0:
    cfg["radix_prefix"] = True
if int(api_monitor) > 0:
    cfg["api_monitor"] = True
if dflash2_path:
    cfg["drafting"] = "dflash2"
if pin_dir:
    cfg["pin_dir"] = pin_dir
if mmproj_path:
    cfg["vision"] = {
        "exe": vision_exe,
        "mmproj": mmproj_path,
        "model": model_file,
        "gpu": True,
        "max_tokens": 1024,
    }
print(json.dumps(cfg, indent=2, ensure_ascii=False))
PY
}

# Qwen4 FP16 GR paths stay conservative in strata-poly (STRATA_METAL_GR_FUSED Apple10-only,
# STRATA_METAL_Q4_PREFILL_F16 opt-in, preserving FP32 GR parity in raw engine runs);
# run-qwen4.sh enables both by default for Qwen4, while caller =0 cleanly overrides.
export STRATA_METAL_GR_FUSED="${STRATA_METAL_GR_FUSED:-1}"
export STRATA_METAL_Q4_PREFILL_F16="${STRATA_METAL_Q4_PREFILL_F16:-1}"
# On Apple M5 family (Apple10), enable Qwen4-specific Wave 4 opt-in accelerations not auto-enabled in engine
# (explicit caller env or --mtp-window overrides always win).
if [ "$IS_APPLE_M5" = "1" ]; then
  if [ -z "${STRATA_METAL_QSA_DECODE_FAST+x}" ]; then export STRATA_METAL_QSA_DECODE_FAST="1"; fi
  if [ -z "${STRATA_METAL_DENSE_I8_MIN_N+x}" ]; then export STRATA_METAL_DENSE_I8_MIN_N="256"; fi
  if [ -z "${STRATA_METAL_DENSE_I8_MIN_K+x}" ]; then export STRATA_METAL_DENSE_I8_MIN_K="512"; fi
  if [ -z "$MTP_WINDOW_OVERRIDE" ] && [ -z "${STRATA_POLY_MTP_WINDOW+x}" ]; then
    export STRATA_POLY_MTP_WINDOW="4"
  fi
fi

# Other verified Apple Silicon Metal optimizations now default ON inside strata-poly;
# pass through caller-specified override variables verbatim without exporting redundant defaults.
PASSTHROUGH_ENV_VARS=(
  STRATA_METAL_AUTOTUNE
  STRATA_METAL_IQ3S_K1
  STRATA_NEON_DOT_ROWS
  STRATA_METAL_STAGE_SORT
  STRATA_METAL_STAGERS
  STRATA_METAL_MUL_AT
  STRATA_METAL_ZERO_COPY_RES
  STRATA_METAL_GDN_CHUNK
  STRATA_METAL_DQ_CACHE
  STRATA_METAL_DQ_CACHE_I8
  STRATA_METAL_DENSE_I8
  STRATA_METAL_DENSE_I8_MIN_N
  STRATA_METAL_DENSE_I8_MIN_K
  STRATA_METAL_GDN_MPP
  STRATA_METAL_QSA_SCORE_MPP
  STRATA_METAL_QSA_DECODE_FAST
  STRATA_METAL_QSA_SCORE_FAST
  STRATA_METAL_QSA_TOPK_FAST
  STRATA_METAL_QSA_ATTEND_FAST
  STRATA_METAL_BASINKV_QSA_PREFILL
  STRATA_METAL_PREFILL_FUSE
  STRATA_METAL_SERVE_WARMUP
  STRATA_METAL_MOE_AGG_WINDOW
  STRATA_METAL_MOE_DQ_MIN_ROWS
  STRATA_METAL_MOE_I8
  STRATA_METAL_MOE_I8_MIN_ROWS
  STRATA_POLY_MTP_WINDOW
  STRATA_POLY_PREFILL_COLD_MIN_WEIGHT
  STRATA_POLY_SME_PREFILL
  STRATA_POLY_SME_DISK_CAP
  STRATA_POLY_SME_MAX_REQ
  STRATA_METAL_DMTP_FAST
  STRATA_METAL_DMTP_MMA
  STRATA_METAL_DMTP_ZERO_BLIT
  STRATA_METAL_DF2_MMA
  STRATA_METAL_DF2_ZERO_BLIT
  STRATA_METAL_MTP_CHAIN
  STRATA_POLY_TREE
  STRATA_TRACE_EVENTS
)
ENV_SUMMARY="STRATA_METAL_GR_FUSED=${STRATA_METAL_GR_FUSED} STRATA_METAL_Q4_PREFILL_F16=${STRATA_METAL_Q4_PREFILL_F16}"
for env_name in "${PASSTHROUGH_ENV_VARS[@]}"; do
  if [ -n "${!env_name+x}" ]; then
    export "$env_name"
    ENV_SUMMARY="${ENV_SUMMARY:+$ENV_SUMMARY }${env_name}=${!env_name}"
  fi
done

if [ "$DRY_RUN" = "1" ]; then
  echo "=== DRY RUN ==="
  echo "Detected RAM: ${RAM_GB} GiB | Mode: ${EFFECTIVE_MODE}${LINGER_TIER:+ | Tier: ${LINGER_TIER}} | Partial-Cache Opts: ${USE_PARTIAL_OPT}${DFLASH2_PATH:+ | DFlash2: ${DFLASH2_PATH}}${MMPROJ_PATH:+ | MMProj: ${MMPROJ_PATH}}"
  echo "ENV: ${ENV_SUMMARY}"
  echo "Config JSON ($CFG_FILE):"
  render_config_json
  exit 0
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
render_config_json > "$CFG_FILE"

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

echo "============================================================"
echo " PolyStrata Apple Silicon Qwen4 (Linger-Opt) 正在启动"
echo " 模式: $EFFECTIVE_MODE${LINGER_TIER:+ [$LINGER_TIER]} | 内存识别: ${RAM_GB} GiB | 提速近似项: ${USE_PARTIAL_OPT}"
echo " 缓存: conv=${CONV_CACHE_MIB} MiB | prefix=${SHARED_PREFIX_MIB} MiB | snap=${SNAP_DTYPE:-f32} | effort=${EFFORT_POSITION} | budget=${REASONING_BUDGET}"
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

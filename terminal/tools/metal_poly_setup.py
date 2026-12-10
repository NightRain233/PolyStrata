"""Metal poly defaults, setup flags and header-only memory estimates (no model payload reads)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

from tools.gguf_reader import GGUFFile

Q8_FAMILIES = frozenset({"qwen36", "ornith", "tiel", "minicpmv", "qwen4", "inkling"})
Q4_FAMILIES = frozenset({"inkling"})
SMALL_MAC_INKLING_MAX_GB = 20.0


def is_small_mac_inkling(family, ram_gb) -> bool:
    return family == "inkling" and ram_gb is not None and 0 < ram_gb <= SMALL_MAC_INKLING_MAX_GB


def add_arguments(parser):
    parser.add_argument("--metal-optimize", action="store_true", default=None,
                        help="enable optimized strata-poly Metal kernels (default)")
    parser.add_argument("--no-metal-optimize", dest="metal_optimize", action="store_false", default=None,
                        help="disable optimized strata-poly Metal kernels")
    parser.add_argument("--metal-memory", choices=("legacy", "balanced"), default=None,
                        help="strata-poly memory policy (default balanced); omitted keeps a saved setting")
    parser.add_argument("--poly-kv", choices=("fp16", "q8_0", "q4_0"), default=None,
                        help="strata-poly KV override; default Q8 for compatible Qwen35MoE/Qwen4 models and <=20 GB Inkling Macs, otherwise FP16 (q4_0 for Inkling 2)")
    parser.add_argument("--attn-requant", choices=("off", "q5_k", "q6_k", "q5_0", "q4_0", "iq4_nl"), default=None,
                        help="Inkling 2: requantize attention matrices at load (off disables)")
    parser.add_argument("--prompt-cache", type=int, default=None,
                        help="conversation checkpoints kept in RAM (0 disables)")
    parser.add_argument("--prompt-batch", type=int, default=None,
                        help="prompt tokens read per batch")
    parser.add_argument("--no-draft", action="store_true", default=False,
                        help="disable the draft model or draft block (saved as \"mtp\": false until --mtp on)")


def requested(a):
    return any(
        getattr(a, key, None) is not None
        for key in ("metal_optimize", "metal_memory", "poly_kv", "attn_requant", "prompt_cache", "prompt_batch")
    ) or bool(getattr(a, "no_draft", False))


def validate(a, poly_families):
    if requested(a) and a.family not in poly_families:
        raise ValueError(
            "--metal-optimize, --no-metal-optimize, --metal-memory, --poly-kv, --attn-requant, "
            "--prompt-cache, --prompt-batch and --no-draft require a strata-poly --family"
        )
    kv = getattr(a, "poly_kv", None)
    if kv == "q8_0" and a.family not in Q8_FAMILIES:
        raise ValueError("--poly-kv q8_0 requires qwen36, ornith, tiel, minicpmv (Qwen35MoE), qwen4 (Qwen4) or inkling")
    if kv == "q4_0" and a.family not in Q4_FAMILIES:
        raise ValueError("--poly-kv q4_0 requires inkling")
    if getattr(a, "attn_requant", None) is not None and a.family != "inkling":
        raise ValueError("--attn-requant requires inkling")
    prompt_cache = getattr(a, "prompt_cache", None)
    if prompt_cache is not None and prompt_cache < 0:
        raise ValueError("--prompt-cache cannot be negative")
    prompt_batch = getattr(a, "prompt_batch", None)
    if prompt_batch is not None and (prompt_batch <= 0 or prompt_batch > 4096):
        raise ValueError("--prompt-batch must be between 1 and 4096")


def read_config(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def flag_value(args, flag, default=None):
    for i, value in enumerate(args):
        if value == flag and i + 1 < len(args):
            return args[i + 1]
        if value.startswith(flag + "="):
            return value[len(flag) + 1:]
    return default


def strip_flag(args, flag, *, takes_value=True):
    out = []
    i = 0
    while i < len(args):
        value = args[i]
        if value == flag:
            i += 2 if takes_value else 1
            continue
        if takes_value and value.startswith(flag + "="):
            i += 1
            continue
        out.append(value)
        i += 1
    args[:] = out


def explicit_args(a) -> list[str]:
    """Metal poly CLI flags explicitly given on this run so they beat carried user_args."""
    out = []
    optimize = getattr(a, "metal_optimize", None)
    if optimize is not None:
        out.append("--metal-optimize" if optimize else "--no-metal-optimize")
    for attr, flag in (
        ("metal_memory", "--metal-memory"),
        ("poly_kv", "--kv"),
        ("attn_requant", "--attn-requant"),
        ("prompt_cache", "--prompt-cache"),
        ("prompt_batch", "--prompt-batch"),
    ):
        value = getattr(a, attr, None)
        if value is not None:
            out.extend((flag, str(value)))
    return out


def kv_header_error(headers, kv) -> str | None:
    """Return an error reason when GGUF headers cannot support --kv q8_0/q4_0, else None."""
    if kv not in ("q8_0", "q4_0"):
        return None
    if not headers:
        if kv == "q4_0":
            return "--kv q4_0 requires a verified Inkling 2 GGUF header (key_length=128, value_length=128, relative_length=16)"
        return "--kv q8_0 requires a verified Qwen35MoE, Qwen4 or Inkling 2 GGUF header"
    meta = headers[0].metadata
    arch = meta.get("general.architecture")
    def pos_int(key):
        v = meta.get(f"{arch}.{key}") if isinstance(arch, str) else None
        return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None
    key_len = pos_int("attention.key_length")
    val_len = pos_int("attention.value_length")
    if kv == "q8_0":
        if arch in ("qwen35moe", "qwen4exp"):
            return None
        if arch in ("inkling2_loop", "inkling2") and key_len is not None and key_len % 32 == 0 and val_len == key_len:
            return None
        return "--kv q8_0 requires a verified Qwen35MoE, Qwen4 or Inkling 2 GGUF header (key_length == value_length, multiple of 32)"
    rel_len = pos_int("attention.relative_length")
    if arch in ("inkling2_loop", "inkling2") and key_len == 128 and val_len == 128 and rel_len == 16:
        return None
    return "--kv q4_0 requires a verified Inkling 2 GGUF header (key_length=128, value_length=128, relative_length=16)"


def apply_options(args, a, old, *, family=None, ram_gb=None, parallel=1):
    """Only these new controls survive a setup rerun; other setup rules stay unchanged."""
    previous = old.get("args", [])
    if not isinstance(previous, list) or not all(isinstance(x, str) for x in previous):
        previous = []
    optimize = getattr(a, "metal_optimize", None)
    if optimize is None:
        optimize = True
        for flag in previous:
            if flag in ("--metal-optimize", "--no-metal-optimize"):
                optimize = flag == "--metal-optimize"
    strip_flag(args, "--metal-optimize", takes_value=False)
    strip_flag(args, "--no-metal-optimize", takes_value=False)
    args.append("--metal-optimize" if optimize else "--no-metal-optimize")
    small_inkling = is_small_mac_inkling(family, ram_gb)
    for attr, flag, default in (
        ("metal_memory", "--metal-memory", "balanced"),
        ("poly_kv", "--kv", "q8_0" if (small_inkling and parallel < 2) else None),
        ("attn_requant", "--attn-requant", "q5_k" if small_inkling else None),
        ("prompt_cache", "--prompt-cache", 1 if small_inkling else None),
        ("prompt_batch", "--prompt-batch", 512 if small_inkling else None),
    ):
        value = getattr(a, attr, None)
        if value is None:
            value = flag_value(previous, flag, default)
        if value is not None:
            strip_flag(args, flag, takes_value=True)
            args.extend((flag, str(value)))


def read_headers(paths):
    """Unknown geometry is reported, never replaced by a catalog-size guess."""
    try:
        return [GGUFFile(Path(path)) for path in paths], None
    except (OSError, ValueError, KeyError, struct.error, OverflowError) as e:
        return [], f"GGUF header unavailable ({type(e).__name__})"


def estimate(headers, context, *, kv="fp16", memory="legacy", parallel=1, batch=None, draft=True, prompt_batch=1024):
    result = {"kv_initial_bytes": None, "kv_max_bytes": None, "recurrent_bytes": None,
              "working_bytes": None, "reason": "architecture geometry not estimated"}
    if not headers:
        result["reason"] = "GGUF geometry unavailable"
        return result
    meta = headers[0].metadata
    arch = meta.get("general.architecture")
    result["architecture"] = arch
    if arch not in ("qwen35moe", "inkling2_loop", "inkling2"):
        return result
    if not isinstance(parallel, int) or isinstance(parallel, bool) or parallel < 1 or (
            batch is not None and (not isinstance(batch, int) or isinstance(batch, bool) or batch < 0)):
        result["reason"] = "parallel slot count is not a valid integer"
        return result
    # The engine has one base sequence plus N batch slots when parallel > 1.
    slots = 1 + (batch if batch is not None else parallel if parallel > 1 else 0)
    if arch in ("inkling2_loop", "inkling2"):
        if not isinstance(prompt_batch, int) or isinstance(prompt_batch, bool) or prompt_batch <= 0:
            result["reason"] = "prompt batch size is not a valid positive integer"
            return result
        def num(*keys):
            for key in keys:
                full = arch + "." + key
                if full in meta:
                    n = meta[full]
                    return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None
            return None
        block_count = num("block_count")
        dim = num("attention.key_length")
        vdim = num("attention.value_length")
        window = num("attention.sliding_window")
        loop_start = num("loop.start", "loop.core_start")
        loop_end = num("loop.end", "loop.core_end")
        loop_count = num("loop.count", "num_loops")
        pattern = meta.get(arch + ".attention.sliding_window_pattern")
        heads_raw = meta.get(arch + ".attention.head_count_kv")
        if (not block_count or not dim or vdim != dim or not window or
                loop_start is None or loop_end is None or loop_count is None or
                loop_count < 1 or loop_start > loop_end or
                not isinstance(pattern, list) or not pattern or
                not all(isinstance(x, (bool, int)) for x in pattern)):
            result["reason"] = "Inkling 2 KV geometry incomplete"
            return result
        core = loop_end - loop_start
        if arch == "inkling2_loop":
            n_layer = block_count
            total_visits = n_layer + (loop_count - 1) * core
            if loop_end > n_layer or len(pattern) != n_layer:
                result["reason"] = "Inkling 2 KV geometry incomplete"
                return result
        else:
            # Unsloth inkling2 files store total visits in block_count; also accept unique-layer block_count
            # when pattern matches the expanded visit count.
            if len(pattern) == block_count:
                n_layer = block_count - (loop_count - 1) * core
                total_visits = block_count
            elif len(pattern) == block_count + (loop_count - 1) * core:
                n_layer = block_count
                total_visits = len(pattern)
            else:
                result["reason"] = "Inkling 2 KV geometry incomplete"
                return result
            if n_layer <= 0 or loop_end > n_layer:
                result["reason"] = "Inkling 2 KV geometry incomplete"
                return result
        if isinstance(heads_raw, int) and not isinstance(heads_raw, bool) and heads_raw > 0:
            heads_per_layer = [heads_raw] * n_layer
        elif (isinstance(heads_raw, list) and len(heads_raw) in (n_layer, total_visits) and
              all(isinstance(h, int) and not isinstance(h, bool) and h > 0 for h in heads_raw)):
            heads_per_layer = heads_raw
        else:
            result["reason"] = "Inkling 2 KV geometry incomplete"
            return result
        kv_fmt = "fp16" if kv == "auto" else kv
        if kv_fmt not in ("fp16", "q8_0", "q4_0") or (kv_fmt == "q8_0" and dim % 32 != 0) or (
                kv_fmt == "q4_0" and (dim != 128 or num("attention.relative_length") != 16)):
            result["reason"] = "Inkling 2 KV geometry incomplete"
            return result
        def row_bytes(h):
            if kv_fmt == "fp16":
                return 2 * h * dim * 2
            if kv_fmt == "q8_0":
                return 2 * h * (dim + (dim // 32) * 2)
            return 2 * h * (dim // 2 + (dim // 32) * 2)
        swa_rows = min(context, window + prompt_batch)
        full_initial = min(context, 4096) if memory == "balanced" else context
        full_max = context
        init_bytes = 0
        max_bytes = 0
        visits = 0
        for il in range(n_layer):
            passes = loop_count if loop_start <= il < loop_end else 1
            for p in range(passes):
                if il < loop_start:
                    visit_idx = il
                elif il < loop_end:
                    visit_idx = loop_start + p * core + (il - loop_start)
                else:
                    visit_idx = il + (loop_count - 1) * core
                is_swa = bool(pattern[il]) if arch == "inkling2_loop" else bool(pattern[visit_idx])
                h = heads_per_layer[il] if len(heads_per_layer) == n_layer else heads_per_layer[visit_idx]
                row = row_bytes(h)
                if is_swa:
                    init_bytes += row * swa_rows
                    max_bytes += row * swa_rows
                else:
                    init_bytes += row * full_initial
                    max_bytes += row * full_max
                visits += 1
        # Inkling2 enforces one_sequence with --kv q8_0/q4_0 (inkling2.cpp:149), and its DFlash2 drafter
        # lives in a separate SafeTensors file whose caches are not included in this GGUF KV total.
        ink_slots = 1 if kv_fmt in ("q8_0", "q4_0") else slots
        result.update(kv_initial_bytes=init_bytes * ink_slots,
                      kv_max_bytes=max_bytes * ink_slots,
                      kv_format=kv_fmt,
                      attention_layers=visits,
                      sequence_count=ink_slots,
                      draft_enabled=False,
                      reason=None)
        return result
    names = {t.name for header in headers for t in header.tensors}
    def number(key, default=None):
        n = meta.get(arch + "." + key, default)
        return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None
    count, nextn = number("block_count"), number("nextn_predict_layers", 0)
    heads, dim = number("attention.head_count_kv"), number("attention.key_length")
    if not count or nextn is None or nextn >= count or not heads or not dim or number("attention.value_length") != dim:
        result["reason"] = "Qwen35MoE KV geometry incomplete"
        return result
    if kv == "auto":
        kv = "q8_0" if dim % 32 == 0 else "fp16"
    result["kv_format"] = kv
    base = count - nextn
    draft_name = f"blk.{base}.nextn.eh_proj.weight"
    enabled = draft and draft_name in names and not any(
        f"blk.{base}.{key}" in names for key in ("nextn.embed_tokens.weight", "nextn.shared_head_head.weight"))
    layers = range(base + int(enabled))
    attn = [i for i in layers if f"blk.{i}.attn_k.weight" in names]
    gdn = [i for i in layers if f"blk.{i}.attn_qkv.weight" in names]
    if len(attn) + len(gdn) != len(layers) or kv not in ("fp16", "q8_0") or (kv == "q8_0" and dim % 32):
        result["reason"] = "Qwen35MoE layer or KV geometry incomplete"
        return result
    row = 2 * heads * (dim * 2 if kv == "fp16" else dim + (dim // 32) * 2)
    initial = min(context, 4096) if memory == "balanced" else context
    result.update(kv_initial_bytes=len(attn) * row * initial * slots,
                  kv_max_bytes=len(attn) * row * context * slots,
                  attention_layers=len(attn), sequence_count=slots, draft_enabled=enabled, reason=None)
    state, groups, rank, inner = (number(k) for k in ("ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size"))
    if not gdn:
        result["recurrent_bytes"] = 0
    elif all(v is not None and v > 0 for v in (state, groups, rank, inner)):
        result["recurrent_bytes"] = len(gdn) * (3 * (2 * groups * state + inner) + rank * state * state) * 4 * slots
    return result


def report(result, say):
    def size(value):
        return "unknown" if value is None else f"{value / (1 << 30):.3f} GiB"
    say(f"  KV allocation estimate: initially {size(result['kv_initial_bytes'])}; "
        f"at maximum context {size(result['kv_max_bytes'])}")
    if result.get("kv_format"):
        say(f"  effective KV format: {result['kv_format']}")
    if result.get("sequence_count"):
        say(f"  includes {result['sequence_count']} sequence buffer(s) and "
            f"{'an enabled' if result['draft_enabled'] else 'no'} draft block")
    say(f"  recurrent sequence state: {size(result['recurrent_bytes'])}; "
        "additional working memory (scratch, speculative snapshots, caches): unknown")
    if result.get("reason"):
        say("  " + result["reason"])
    say("  These components are not a total memory requirement; weights, expert copies, "
        "the server and macOS also need memory.")

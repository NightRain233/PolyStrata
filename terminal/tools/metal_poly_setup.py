"""Metal poly defaults, setup flags and header-only memory estimates (no model payload reads)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

from strata_control.mac_fit import parse_apple_chip
from tools.gguf_reader import GGUFFile

Q8_FAMILIES = frozenset({"qwen36", "ornith", "tiel", "minicpmv", "qwen4"})
BASINKV_FAMILIES = frozenset({"qwen4", "qwen36", "ornith", "ornith122", "tiel", "clover"})
GDN_FAMILIES = frozenset({"qwen4", "qwen36", "ornith", "ornith122", "tiel"})
POLY_PROFILES = ("lossless", "fast", "off")
_BOOL_FLAGS = frozenset({
    "--ple-direct", "--ple-mmap", "--basinkv", "--kv-sparse",
    "--tail-renorm", "--no-tail-renorm", "--basinkv-paged", "--prefill-prefetch",
})


def add_arguments(parser):
    parser.add_argument("--metal-optimize", action="store_true", default=None,
                        help="enable optimized strata-poly Metal kernels (default)")
    parser.add_argument("--no-metal-optimize", dest="metal_optimize", action="store_false", default=None,
                        help="disable optimized strata-poly Metal kernels")
    parser.add_argument("--metal-memory", choices=("legacy", "balanced"), default=None,
                        help="strata-poly memory policy (default balanced); omitted keeps a saved setting")
    parser.add_argument("--poly-kv", choices=("fp16", "q8_0"), default=None,
                        help="strata-poly KV override; default Q8 for compatible Qwen35MoE/Qwen4 models, otherwise FP16")
    parser.add_argument("--poly-profile", choices=POLY_PROFILES, default=None,
                        help="hardware-aware strata-poly auto-config profile on Apple Silicon: lossless (default), "
                             "fast (opt-in cache-bias / requant on partial-cache), or off")
    parser.add_argument("--no-draft", action="store_true", default=False,
                        help="disable the draft model or draft block (saved as \"mtp\": false until --mtp on)")


def requested(a):
    return any(getattr(a, key, None) is not None for key in ("metal_optimize", "metal_memory", "poly_kv", "poly_profile")) or bool(
        getattr(a, "no_draft", False))


def validate(a, poly_families):
    if requested(a) and a.family not in poly_families:
        raise ValueError("--metal-optimize, --no-metal-optimize, --metal-memory, --poly-kv, --poly-profile and --no-draft require a strata-poly --family")
    if getattr(a, "poly_kv", None) == "q8_0" and a.family not in Q8_FAMILIES:
        raise ValueError("--poly-kv q8_0 requires qwen36, ornith, tiel, minicpmv (Qwen35MoE) or qwen4 (Qwen4)")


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


def apply_options(args, a, old):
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
    args.append("--metal-optimize" if optimize else "--no-metal-optimize")
    for attr, flag in (("metal_memory", "--metal-memory"), ("poly_kv", "--kv")):
        value = getattr(a, attr, None)
        if value is None:
            value = flag_value(previous, flag, "balanced" if attr == "metal_memory" else None)
        if value is not None:
            args.extend((flag, str(value)))


def read_headers(paths):
    """Unknown geometry is reported, never replaced by a catalog-size guess."""
    try:
        return [GGUFFile(Path(path)) for path in paths], None
    except (OSError, ValueError, KeyError, struct.error, OverflowError) as e:
        return [], f"GGUF header unavailable ({type(e).__name__})"


def estimate(headers, context, *, kv="fp16", memory="legacy", parallel=1, batch=None, draft=True):
    result = {"kv_initial_bytes": None, "kv_max_bytes": None, "recurrent_bytes": None,
              "working_bytes": None, "reason": "architecture geometry not estimated"}
    if not headers:
        result["reason"] = "GGUF geometry unavailable"
        return result
    meta = headers[0].metadata
    arch = meta.get("general.architecture")
    result["architecture"] = arch
    if arch not in ("qwen35moe", "qwen4exp"):
        return result
    if not isinstance(parallel, int) or isinstance(parallel, bool) or parallel < 1 or (
            batch is not None and (not isinstance(batch, int) or isinstance(batch, bool) or batch < 0)):
        result["reason"] = "parallel slot count is not a valid integer"
        return result
    # The engine has one base sequence plus N batch slots when parallel > 1.
    slots = 1 + (batch if batch is not None else parallel if parallel > 1 else 0)
    names = {t.name for header in headers for t in header.tensors}
    def number(key, default=None):
        n = meta.get(arch + "." + key, default)
        return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None
    count, nextn = number("block_count"), number("nextn_predict_layers", 0)
    heads, dim = number("attention.head_count_kv"), number("attention.key_length")
    label = "Qwen35MoE" if arch == "qwen35moe" else "Qwen4"
    if not count or nextn is None or nextn >= count or not heads or not dim or number("attention.value_length") != dim:
        result["reason"] = f"{label} KV geometry incomplete"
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
    gdn = [i for i in layers if f"blk.{i}.attn_qkv.weight" in names or f"blk.{i}.attn_qkv_gate.weight" in names]
    if len(attn) + len(gdn) != len(layers) or kv not in ("fp16", "q8_0") or (kv == "q8_0" and dim % 32):
        result["reason"] = f"{label} layer or KV geometry incomplete"
        return result
    has_ple = "per_layer_token_embd.weight" in names
    row = 2 * heads * (dim * 2 if kv == "fp16" else dim + (dim // 32) * 2)
    initial = min(context, 4096) if memory == "balanced" else context
    result.update(kv_initial_bytes=len(attn) * row * initial * slots,
                  kv_max_bytes=len(attn) * row * context * slots,
                  attention_layers=len(attn), sequence_count=slots, draft_enabled=enabled,
                  has_ple=has_ple, reason=None)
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


def recommend_poly_args(info, *, family, model="", model_spec=None, context=8192, parallel=1,
                        draft=True, profile="lossless", headers=(), estimate=None,
                        metal_memory="balanced") -> dict:
    """Derive Apple Silicon hardware-aware strata-poly flags from RAM, chip class, model size and workload."""
    if profile not in POLY_PROFILES:
        raise ValueError(f"unknown poly profile {profile!r} (expected one of {', '.join(POLY_PROFILES)})")
    info = info or {}
    ram_gb = float(info.get("ram_gb") or 0.0)
    hw = parse_apple_chip(info.get("chip", ""), ram_gb=ram_gb,
                          perf_cores=info.get("perf_cores", 0),
                          gpu_cores=info.get("gpu_cores", 0))
    if ram_gb <= 0.0:
        gpu_budget_gb = 0.0
    elif ram_gb <= 24.0 and metal_memory == "balanced":
        gpu_budget_gb = ram_gb * 0.48
    elif ram_gb < 64.0:
        gpu_budget_gb = min(ram_gb * 0.75, ram_gb - max(6.0, ram_gb * 0.20))
    else:
        gpu_budget_gb = ram_gb * 0.75

    spec = model_spec or {}
    est = estimate or {}
    header_has_ple = any(t.name == "per_layer_token_embd.weight" for h in (headers or ()) for t in getattr(h, "tensors", ()))
    has_ple = bool(est.get("has_ple")) or header_has_ple or float(spec.get("ple_gb") or 0.0) > 0.0 or family == "qwen4"
    ple_gb = float(spec.get("ple_gb") or 0.0)
    if ple_gb <= 0.0 and (est.get("has_ple") or header_has_ple) and family == "qwen4":
        ple_gb = 11.52
    if "arena_gb" in spec and "dense_gb" in spec:
        active_weights_gb = float(spec["arena_gb"]) + float(spec["dense_gb"])
    elif "download_gb" in spec:
        active_weights_gb = max(0.0, float(spec["download_gb"]) - ple_gb)
    else:
        active_weights_gb = 0.0

    parallel = max(1, int(parallel or 1))
    context = max(1, int(context or 8192))
    slots = 1 + (parallel if parallel > 1 else 0)
    kv_max_bytes = est.get("kv_max_bytes")
    if isinstance(kv_max_bytes, (int, float)) and kv_max_bytes > 0:
        scale = (544.0 / 1024.0) if est.get("kv_format") == "fp16" else 1.0
        kv_q8_max_gb = (float(kv_max_bytes) * scale) / (1 << 30)
    elif family in Q8_FAMILIES or family in BASINKV_FAMILIES:
        kv_q8_max_gb = (11.0 * 544.0 * context * slots) / 1e9
    else:
        kv_q8_max_gb = 0.0

    runtime_overhead_gb = 1.5 if ram_gb <= 24.0 else 2.5
    resident_need_gb = active_weights_gb + kv_q8_max_gb + runtime_overhead_gb
    if ram_gb <= 0.0 or active_weights_gb <= 0.0:
        regime = "unknown"
    elif resident_need_gb <= gpu_budget_gb * 0.92:
        regime = "all_cached"
    elif resident_need_gb <= gpu_budget_gb * 1.15:
        regime = "tight_fit"
    else:
        regime = "partial_cache"

    base_plan = {
        "profile": profile,
        "hw": hw,
        "family": family,
        "model": model,
        "regime": regime,
        "gpu_budget_gb": round(gpu_budget_gb, 2),
        "active_weights_gb": round(active_weights_gb, 2),
        "ple_gb": round(ple_gb, 2),
        "kv_q8_max_gb": round(kv_q8_max_gb, 3),
        "resident_need_gb": round(resident_need_gb, 2),
    }
    if profile == "off":
        return {**base_plan, "args": [], "cfg_updates": {"poly_profile": "off"},
                "reasons": ["auto-config disabled (--poly-profile off)"]}

    args = []
    cfg_updates = {"poly_profile": profile}
    reasons = []

    if 0.0 < ram_gb <= 16.0:
        args += ["--conversation-cache-min-free-mib", "1024"]
        reasons.append("16 GB unified memory: proportional host RAM floor 1024 MiB")
    elif 16.0 < ram_gb <= 24.0:
        args += ["--conversation-cache-min-free-mib", "1536"]
        reasons.append("<= 24 GB unified memory: proportional host RAM floor 1536 MiB")

    if has_ple and ((0.0 < ram_gb <= 32.0) or (ram_gb > 0.0 and active_weights_gb + ple_gb + 6.0 > ram_gb)):
        args.append("--ple-direct")
        reasons.append("direct PLE reader avoids page-cache pressure on unified memory")

    kv_tight = (gpu_budget_gb > 0.0 and active_weights_gb > 0.0
                and kv_q8_max_gb > max(0.5, gpu_budget_gb - active_weights_gb - 1.5))
    use_basinkv = (family in BASINKV_FAMILIES) and (
        (regime == "partial_cache" and (context >= 32768 or parallel >= 2))
        or (regime == "tight_fit" and parallel >= 2 and context >= 32768)
        or (regime == "all_cached" and kv_tight and context >= 65536)
    )
    if use_basinkv:
        if ram_gb <= 16.0:
            pool_mib = 320 if parallel <= 2 else 480
        elif ram_gb <= 24.0:
            pool_mib = 512 if parallel <= 2 else 768
        elif ram_gb <= 48.0 and parallel <= 2:
            pool_mib = 768
        else:
            pool_mib = 1024
        args += ["--basinkv", "--basinkv-index", "sphere", "--basinkv-kv-quant", "wht_int4",
                 "--basinkv-hot-quant", "q8_0", "--basinkv-pool-mib", str(pool_mib)]
        reasons.append(f"BasinKV paged sparse KV offload (pool {pool_mib} MiB) for {regime} long/batch workload")
    elif family in Q8_FAMILIES and (regime in ("partial_cache", "tight_fit") or context >= 32768 or parallel >= 2):
        args += ["--kv", "q8_0"]
        reasons.append("Q8_0 KV cache halves attention memory footprint")

    if parallel <= 1 and draft and regime == "partial_cache" and family in GDN_FAMILIES:
        args += ["--window", "2"]
        reasons.append("partial-cache GDN single-stream: --window 2 saves rollback snapshots and cold-expert fanout")
    elif parallel >= 2 and draft and family in GDN_FAMILIES:
        args += ["--batch-mtp", "auto"]
        reasons.append("adaptive batched speculative decoding (--batch-mtp auto)")
        if regime in ("partial_cache", "tight_fit") or 0.0 < ram_gb <= 32.0:
            args += ["--snap-dtype", "fp16"]
            reasons.append("FP16 GDN rollback snapshots halve speculative state memory")

    if regime == "partial_cache":
        args += ["--defer-rank", "0"]
        reasons.append("async cold-expert deferral overlaps CPU experts with Metal GPU execution")

    if parallel >= 2 or context >= 16384:
        if 0.0 < ram_gb <= 16.0:
            sp_mib = 1024 if parallel >= 2 else 512
        elif ram_gb <= 24.0:
            sp_mib = 1024
        elif ram_gb <= 48.0:
            sp_mib = 2048
        else:
            sp_mib = 4096
        args += ["--shared-prefix-mib", str(sp_mib)]
        reasons.append(f"shared-prefix KV cache ({sp_mib} MiB)")

    if parallel >= 3 and regime in ("partial_cache", "tight_fit"):
        cfg_updates["max_active_decode"] = "auto"
        reasons.append("auto active-decode slot cap avoids memory thrash under high concurrency")

    if profile == "fast" and regime in ("partial_cache", "tight_fit"):
        if family == "qwen4" and regime == "partial_cache":
            args += ["--dense-requant", "q4_k"]
            reasons.append("fast profile: Q4_K dense requant frees VRAM for additional hot experts")
        if family in GDN_FAMILIES:
            if parallel <= 1:
                args += ["--cache-bias", "0.5", "--prefill-cache-bias", "0.5"]
                reasons.append("fast profile: single-stream VRAM cache-bias (0.5) reduces cold CPU misses")
            else:
                args += ["--cache-bias", "1.0", "--cache-bias-from-rank", "2", "--consensus-bias", "0.8",
                         "--prefill-cache-bias", "0.5", "--skip-weight", "0.06", "--tail-renorm"]
                reasons.append("fast profile: rank-gated consensus routing and tail pruning for partial-cache batch")

    return {**base_plan, "args": args, "cfg_updates": cfg_updates, "reasons": reasons}


def _has_flag(arg_list, flag):
    prefix = flag + "="
    return any(tok == flag or tok.startswith(prefix) for tok in arg_list)


def _iter_flag_groups(arg_list):
    i = 0
    n = len(arg_list)
    while i < n:
        tok = arg_list[i]
        if tok in _BOOL_FLAGS or "=" in tok or i + 1 >= n:
            yield tok, None
            i += 1
        else:
            yield tok, arg_list[i + 1]
            i += 2


def apply_auto_profile(cfg, a, old, *, info, family, model="", model_spec=None,
                       context=8192, parallel=1, draft=True, headers=(), estimate=None) -> dict:
    """Resolve --poly-profile (CLI > saved > lossless), plan flags, and merge without overriding explicit flags."""
    old = old if isinstance(old, dict) else {}
    req = getattr(a, "poly_profile", None)
    saved = old.get("poly_profile")
    if req in POLY_PROFILES:
        profile = req
    elif saved in POLY_PROFILES:
        profile = saved
    else:
        profile = "lossless"
    existing = cfg.setdefault("args", [])
    metal_memory = flag_value(existing, "--metal-memory", "balanced")
    plan = recommend_poly_args(
        info, family=family, model=model, model_spec=model_spec,
        context=context, parallel=parallel, draft=draft, profile=profile,
        headers=headers, estimate=estimate, metal_memory=metal_memory,
    )
    has_explicit_kv = _has_flag(existing, "--kv")
    has_explicit_basinkv = _has_flag(existing, "--basinkv") or _has_flag(existing, "--kv-sparse")
    has_explicit_ple = _has_flag(existing, "--ple-direct") or _has_flag(existing, "--ple-mmap")
    has_explicit_tail_renorm = _has_flag(existing, "--tail-renorm") or _has_flag(existing, "--no-tail-renorm")
    for flag, val in _iter_flag_groups(plan["args"]):
        if _has_flag(existing, flag):
            continue
        if has_explicit_kv and (flag == "--kv" or flag.startswith("--basinkv")):
            continue
        if has_explicit_basinkv and flag == "--kv":
            continue
        if has_explicit_ple and flag in ("--ple-direct", "--ple-mmap"):
            continue
        if has_explicit_tail_renorm and flag in ("--tail-renorm", "--no-tail-renorm"):
            continue
        existing.append(flag)
        if val is not None:
            existing.append(val)
    cfg["poly_profile"] = profile
    for key, val in plan["cfg_updates"].items():
        if key == "poly_profile":
            continue
        if key not in cfg and key not in old:
            cfg[key] = val
    return plan


def report_plan(plan, say):
    """Print a concise plain-English summary of the hardware-aware auto-config plan."""
    hw = plan.get("hw") or {}
    chip = hw.get("chip") or "Apple Silicon"
    ram_gb = hw.get("ram_gb") or 0.0
    gpu_family = hw.get("gpu_family") or "unknown"
    bw = hw.get("est_bandwidth_gbs") or 0
    profile = plan.get("profile", "lossless")
    regime = plan.get("regime", "unknown")
    parts = [chip]
    if ram_gb > 0:
        parts.append(f"{ram_gb:g} GB RAM")
    if gpu_family != "unknown":
        parts.append(gpu_family)
    if bw > 0:
        parts.append(f"~{bw} GB/s")
    say(f"  Hardware auto-config ({profile}): {', '.join(parts)}; residency={regime}")
    if plan.get("gpu_budget_gb") and plan.get("active_weights_gb"):
        ple_note = f" (+ {plan['ple_gb']:.1f} GiB PLE table)" if plan.get("ple_gb") else ""
        say(f"  active weights ~{plan['active_weights_gb']:.1f} GiB vs Metal budget ~{plan['gpu_budget_gb']:.1f} GiB{ple_note}")
    auto_args = plan.get("args") or []
    if auto_args:
        say("  auto flags: " + " ".join(auto_args))
    elif profile == "off":
        say("  auto flags: none (--poly-profile off)")
    else:
        say("  auto flags: none (engine defaults fit this Mac)")
    if profile == "lossless" and regime == "partial_cache":
        say("  tip: add --poly-profile fast for opt-in cache-bias / dense-requant speedups on partial-cache Macs")

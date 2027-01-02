"""Cross-platform Linger launch profile planner and three-tier admission source of truth.

Three-layer architecture:
1. ``inspect_model_gguf``: Full-shard GGUF v3 header aggregator (splits dense / expert / PLE / aux bytes
   and extracts attention / SWA / GDN / KV geometry across all discovered shards and optional ``--ple-gguf``).
2. ``probe_host_resources``: Thin, zero-subprocess host probe reusing guarded ``strata_control`` helpers
   and in-process Windows ``GlobalMemoryStatusEx``.
3. ``plan_linger_profile``: Pure, deterministic, side-effect-free profile & three-tier admission planner
   enforcing a strict hardware-tier whitelist (zero extrapolation to unmeasured SKUs) and 3+1 physical
   memory topology models (``discrete_gpu``, ``apple_uma``, ``cuda_uma``, ``cpu_only``).
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import ctypes
import json
import math
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

_TERMINAL_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_TERMINAL_ROOT), str(_TERMINAL_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve import models as _models  # noqa: E402
from serve.server_parts import precision_guard as _precision_guard  # noqa: E402
from strata_control import (  # noqa: E402
    cgroup_memory as _cgroup_memory,
    gpu_fit as _gpu_fit,
    mac_fit as _mac_fit,
    split_engine as _split_engine,
    sysinfo as _sysinfo,
    tune_machine as _tune_machine,
)
try:
    from tools.gguf_reader import GGUFFile  # noqa: E402
except ImportError:
    from gguf_reader import GGUFFile  # noqa: E402

SCHEMA_VERSION = 1

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

VALID_MODES = ("linger", "linger-batch2", "multi", "single", "single-lossless")
VALID_KV_FORMATS = ("fp16", "q8_0", "q4_0", "k8v4", "nvfp4", "int8", "int8k", "fp8", "basinkv")
VALID_SNAP_DTYPES = ("f32", "fp16", "bf16")
VALID_PLE_MODES = ("direct", "mmap")
VALID_EFFORT_POSITIONS = ("start", "end")
VALID_BOTTLENECK_POOLS = ("vram", "ram", "uma", "commit_limit", "none")
VALID_ERROR_CODES = ("missing_shards", "unsupported_arch", "unsupported_gpu_sm")

EXPERT_TENSOR_RE = re.compile(r"(?:\.ffn_(?:gate|up|down|gate_up)_exps\.weight$|\.experts\.)")
_SHARD_NAME_RE = re.compile(r"-([0-9]{5})-of-([0-9]{5})\.gguf$")
_BLK_ATTN_K_RE = re.compile(r"^blk\.(\d+)\.attn_k\.weight$")
_BLK_GDN_RE = re.compile(r"^blk\.(\d+)\.(?:attn_qkv|attn_qkv_gate)\.weight$")
_BLK_ANY_RE = re.compile(r"^blk\.(\d+)\.")
_RTX_5050_5060_RE = re.compile(r"\brtx\s*50[56]0\b")
_RTX_4060_4080_RE = re.compile(r"\brtx\s*40[678]0\b")
_RTX_4090_RE = re.compile(r"\brtx\s*4090(?:\s*d)?\b")
_DRM_CARD_RE = re.compile(r"^card\d+$")
_AUX_WEIGHT_SUFFIXES = frozenset({".safetensors", ".gguf"})

INKLING_ARCHES = frozenset({"inkling2_loop", "inkling2"})
Q8_KV_ARCHES = frozenset({
    "qwen4exp", "qwen35moe", "clover_moe", "muse-glimmer",
    "inkling2_loop", "inkling2", "kolibri1", "flint", "lfm2moe", "laguna", "nemochonk",
})
Q4_KV_ARCHES = frozenset({"qwen4exp", "qwen35moe", "clover_moe", "inkling2_loop", "inkling2"})
NVFP4_KV_ARCHES = frozenset({"qwen4exp", "muse-glimmer"})
FP8_KV_ARCHES = INKLING_ARCHES
INT8_KV_ARCHES = frozenset({"gemma4"})
BASINKV_ARCHES = frozenset({"qwen4exp", "qwen35moe", "clover_moe", "inkling2_loop", "inkling2", "nemochonk"})


# --------------------------------------------------------------------------- validation & numeric helpers

def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _req_nonneg_num(val: Any, name: str) -> float:
    if not _is_num(val) or float(val) < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {val!r}")
    return float(val)


def _req_nonneg_int(val: Any, name: str) -> int:
    if not _is_int(val) or val < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return int(val)


def _req_pos_int(val: Any, name: str) -> int:
    if not _is_int(val) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _opt_nonneg_num(val: Any, name: str) -> float | None:
    if val is None:
        return None
    return _req_nonneg_num(val, name)


def _opt_nonneg_int(val: Any, name: str) -> int | None:
    if val is None:
        return None
    return _req_nonneg_int(val, name)


def _opt_pos_int(val: Any, name: str) -> int | None:
    if val is None:
        return None
    return _req_pos_int(val, name)


def _parse_bool_env(raw: str | None) -> bool | None:
    if raw is None or not str(raw).strip():
        return None
    low = str(raw).strip().lower()
    if low in ("1", "on", "true", "yes"):
        return True
    if low in ("0", "off", "false", "no"):
        return False
    return None


def _parse_sm(raw: Any) -> tuple[int, int]:
    if isinstance(raw, (tuple, list)) and len(raw) == 2 and _is_int(raw[0]) and _is_int(raw[1]):
        return int(raw[0]), int(raw[1])
    if _is_int(raw):
        v = int(raw)
        if v <= 0:
            return 0, 0
        return v // 10, v % 10
    if isinstance(raw, str):
        s = raw.strip().lower().removeprefix("sm_")
        if not s:
            return 0, 0
        if "." in s:
            parts = s.split(".", 1)
            if parts[0].isdigit() and parts[1].isdigit():
                return int(parts[0]), int(parts[1])
        elif s.isdigit():
            v = int(s)
            return v // 10, v % 10
    return 0, 0


def _normalize_platform(raw: str | None) -> str:
    s = str(raw or "").strip().lower()
    if s in ("darwin", "macos", "mac", "osx"):
        return "darwin"
    if s in ("windows", "win32", "win", "nt"):
        return "windows"
    if s.startswith("linux"):
        return "linux"
    return s or "linux"


def _normalize_backend(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s or s == "auto":
        return None
    if s == "rocm":
        return "hip"
    if s in ("metal", "cuda", "hip", "sycl", "cpu"):
        return s
    raise ValueError(f"unsupported backend {raw!r} (expected metal, cuda, hip/rocm, sycl, or cpu)")


def _normalize_kv(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s:
        return None
    if s == "fp4":
        s = "nvfp4"
    if s not in VALID_KV_FORMATS:
        raise ValueError(f"unsupported KV format {raw!r} (expected one of {', '.join(VALID_KV_FORMATS)})")
    return s


def _default_min_free_mib(ram_total_mib: float) -> int:
    if ram_total_mib <= 0.0 or ram_total_mib >= 32768.0:
        return 2560
    return max(512, min(2560, int(round(ram_total_mib)) // 16))


def _resolve_aux_bytes(path_input: str | Path | None) -> int:
    if path_input is None:
        return 0
    raw = str(path_input).strip()
    if not raw:
        return 0
    p = Path(raw).expanduser()
    try:
        if p.is_file():
            return int(p.stat().st_size)
        if p.is_dir():
            total = 0
            for child in p.iterdir():
                if child.is_file() and child.suffix.lower() in _AUX_WEIGHT_SUFFIXES:
                    total += int(child.stat().st_size)
            return total
    except OSError:
        return 0
    return 0


# --------------------------------------------------------------------------- Layer 1: Full-shard GGUF aggregator

def _resolve_primary_gguf(model_path: str | Path) -> Path:
    p = Path(model_path).expanduser()
    if p.is_dir():
        files = [c for c in p.iterdir() if c.is_file() and c.name.lower().endswith(".gguf")]
        if not files:
            raise ValueError(f"no .gguf model files found in directory: {p}")
        non_mmproj = [c for c in files if "mmproj" not in c.name.lower()]
        pool = non_mmproj if non_mmproj else files
        first_splits = sorted(c for c in pool if re.search(r"-00001-of-[0-9]{5}\.gguf$", c.name))
        if first_splits:
            return first_splits[0]
        return sorted(pool, key=lambda c: (-int(c.stat().st_size), c.name))[0]
    if not p.is_file():
        raise ValueError(f"model file does not exist: {p}")
    return p


def _meta_int(meta: Mapping[str, Any], prefixes: Sequence[str], *keys: str) -> int | None:
    for prefix in prefixes:
        if not prefix:
            continue
        for key in keys:
            val = meta.get(f"{prefix}.{key}")
            if _is_int(val):
                return int(val)
    return None


def _meta_raw(meta: Mapping[str, Any], prefixes: Sequence[str], *keys: str) -> Any:
    for prefix in prefixes:
        if not prefix:
            continue
        for key in keys:
            full = f"{prefix}.{key}"
            if full in meta:
                return meta[full]
    return None


def _fallback_model_info(
    primary_path: Path,
    *,
    fallback_arch: str,
    parse_error: str,
    dflash2_bytes: int,
    mmproj_bytes: int,
    ple_gguf: str | Path | None,
    shards: Sequence[str | Path],
) -> dict[str, Any]:
    raw_arch = str(fallback_arch or "qwen4exp").strip()
    arch = _models.BACKENDS.get(raw_arch, raw_arch or "unknown")
    aux_bytes = dflash2_bytes + mmproj_bytes
    file_size = int(primary_path.stat().st_size) if primary_path.is_file() else 0

    if arch == "muse-glimmer":
        layers = 48
        attention_layers = 12
        swa_layers = 36
        gdn_layers = 0
        sliding_window = 4096
        heads, kv_heads, head_dim, v_head_dim = 32, 4, 128, 128
        gqa_ratio = 8
        ctx_train = 131072
        expert_count, expert_used_count = 0, 0
        is_dense = True
        has_mtp = False
        has_ple = False
        ple_direct_supported = False
        dense_non_ple_bytes = int(18.0 * GIB)
        expert_bytes = 0
        ple_bytes = 0
        ssm = {"state_size": None, "group_count": None, "time_step_rank": None, "inner_size": None}
        nvfp4_ok = True
        q8_ok = True
        supported_kv = ["fp16", "q8_0", "nvfp4"]
    else:
        layers = 41
        attention_layers = 11
        swa_layers = 0
        gdn_layers = 30
        sliding_window = None
        heads, kv_heads, head_dim, v_head_dim = 16, 2, 256, 256
        gqa_ratio = 8
        ctx_train = 262144
        expert_count, expert_used_count = 256, 8
        is_dense = False
        has_mtp = True
        has_ple = True
        ple_direct_supported = (arch == "qwen4exp")
        dense_non_ple_bytes = int(3.2 * GIB)
        expert_bytes = int(12.5 * GIB)
        ple_bytes = int(11.5 * GIB) if ple_direct_supported else 0
        ssm = {"state_size": 128, "group_count": 16, "time_step_rank": 32, "inner_size": 4096}
        nvfp4_ok = (arch == "qwen4exp")
        q8_ok = (arch in Q8_KV_ARCHES)
        supported_kv = ["fp16"]
        if q8_ok:
            supported_kv.append("q8_0")
        if arch == "qwen4exp":
            supported_kv.extend(["q4_0", "k8v4", "nvfp4"])

    kv_f16 = attention_layers * kv_heads * (head_dim + v_head_dim) * 2 if attention_layers and kv_heads and head_dim else None
    quant_str = _models._quant(primary_path.name, {})
    eff_bpw = _precision_guard.estimate_effective_bpw(quant_name=quant_str, path=primary_path, shards=shards)
    q_class = _precision_guard.quant_class(quant_name=quant_str, path=primary_path, shards=shards)
    q_tier = _precision_guard.quality_tier_for_quant(quant_name=quant_str, path=primary_path, shards=shards)
    return {
        "path": str(primary_path),
        "ple_gguf": str(Path(ple_gguf).expanduser()) if ple_gguf else None,
        "explicit_shards": [str(Path(s).expanduser()) for s in shards],
        "arch": arch,
        "raw_arch": raw_arch,
        "display_name": primary_path.stem,
        "supported": arch in _models.BACKENDS,
        "reason": "" if arch in _models.BACKENDS else f"unsupported architecture: {arch}",
        "is_dense": is_dense,
        "is_moe": not is_dense,
        "layers": layers,
        "n_layer": layers,
        "nextn_layers": 1 if has_mtp else 0,
        "attention_layers": attention_layers,
        "swa_layers": swa_layers,
        "sliding_window": sliding_window,
        "gdn_layers": gdn_layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "v_head_dim": v_head_dim,
        "relative_length": None,
        "gqa_ratio": gqa_ratio,
        "context_trained": ctx_train,
        "n_ctx_train": ctx_train,
        "expert_count": expert_count,
        "expert_used_count": expert_used_count,
        "mtp": has_mtp,
        "has_mtp": has_mtp,
        "has_ple": has_ple,
        "ple_direct_supported": ple_direct_supported,
        "ssm": ssm,
        "dense_non_ple_bytes": dense_non_ple_bytes,
        "dense_bytes": dense_non_ple_bytes,
        "expert_bytes": expert_bytes,
        "ple_bytes": ple_bytes,
        "dflash2_bytes": dflash2_bytes,
        "mmproj_bytes": mmproj_bytes,
        "aux_bytes": aux_bytes,
        "total_file_bytes": file_size,
        "quantization": quant_str,
        "tensor_types": {},
        "effective_bpw": eff_bpw,
        "quant_class": q_class,
        "quality_tier": q_tier,
        "split_count": 1,
        "split_complete": True,
        "missing_shards": [],
        "shards_found": [str(primary_path)],
        "kv_per_token_f16_bytes": kv_f16,
        "nvfp4_kv_supported": nvfp4_ok,
        "q8_kv_supported": q8_ok,
        "q4_kv_supported": bool(arch in ("qwen4exp", "qwen35moe", "clover_moe") and q8_ok),
        "supported_kv_formats": supported_kv,
        "default_kv_format": "q8_0" if (arch == "qwen35moe" and q8_ok) else "fp16",
        "header_parsed": False,
        "estimated_only": True,
        "parse_error": parse_error,
    }


def _resolve_companion_arg(raw_path: str | Path, base_dir: Path) -> str:
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return str(p)
    if p.exists():
        return str(p.resolve())
    cand = base_dir / p
    if cand.exists():
        return str(cand.resolve())
    return str(p)


def _is_ple_tensor(name: str) -> bool:
    return name == "per_layer_token_embd.weight" or name.endswith(".per_layer_token_embd.weight")


def _estimate_gguf_tensor_bytes(gf: GGUFFile) -> tuple[dict[int, int], bool]:
    """Return per-tensor byte sizes keyed by index in ``gf.tensors`` and whether any size used offset-diff fallback."""
    indexed = list(enumerate(gf.tensors))
    by_offset = sorted(indexed, key=lambda pair: (int(pair[1].offset), pair[0]))
    next_offset: dict[int, int] = {}
    offsets_sorted = [int(t.offset) for _, t in by_offset]
    file_size = int(getattr(gf, "_size", 0) or 0)
    data_start = int(getattr(gf, "data_start", 0) or 0)
    data_len = max(0, file_size - data_start)
    for pos, (orig_idx, tensor) in enumerate(by_offset):
        off = int(tensor.offset)
        nxt = data_len
        for j in range(pos + 1, len(offsets_sorted)):
            if offsets_sorted[j] > off:
                nxt = offsets_sorted[j]
                break
        next_offset[orig_idx] = nxt

    sizes: dict[int, int] = {}
    used_fallback = False
    for idx, tensor in indexed:
        exp = tensor.expected_bytes()
        if exp is not None:
            sizes[idx] = int(exp)
        else:
            sizes[idx] = max(0, next_offset[idx] - int(tensor.offset))
            used_fallback = True
    return sizes, used_fallback


def inspect_model_gguf(
    model_path: str | Path,
    *,
    ple_gguf: str | Path | None = None,
    shards: Sequence[str | Path] = (),
    dflash2_path: str | Path | None = None,
    mmproj_path: str | Path | None = None,
    allow_unparsed: bool = False,
    fallback_arch: str = "qwen4exp",
) -> dict[str, Any]:
    """Read GGUF v3 headers across every discovered shard and optional ``--ple-gguf``.

    Partitions tensor bytes strictly into four non-overlapping buckets:
    ``ple_bytes``, ``expert_bytes``, ``dense_non_ple_bytes`` (alias ``dense_bytes``), and ``aux_bytes``.
    """
    primary_path = _resolve_primary_gguf(model_path)
    dflash2_bytes = _resolve_aux_bytes(dflash2_path)
    mmproj_bytes = _resolve_aux_bytes(mmproj_path)
    aux_bytes = dflash2_bytes + mmproj_bytes

    def _dedup_key(path_obj: Path) -> str:
        try:
            return os.path.normcase(str(path_obj.resolve()))
        except OSError:
            return os.path.normcase(os.path.abspath(str(path_obj)))

    # H1: When entered from a non-first shard (e.g. 00002-of-00003), promote sibling 00001-of-NNNNN if present.
    init_shard_match = _SHARD_NAME_RE.search(primary_path.name)
    if init_shard_match and not shards:
        init_num = int(init_shard_match.group(1))
        init_total = int(init_shard_match.group(2))
        if init_num != 1 and init_total > 1:
            first_cand = primary_path.parent / f"{primary_path.name[:init_shard_match.start()]}-00001-of-{init_total:05d}.gguf"
            if first_cand.is_file():
                primary_path = first_cand

    try:
        primary_gguf = GGUFFile(primary_path)
    except (OSError, ValueError, KeyError, struct.error, OverflowError) as exc:
        if allow_unparsed:
            return _fallback_model_info(
                primary_path,
                fallback_arch=fallback_arch,
                parse_error=str(exc),
                dflash2_bytes=dflash2_bytes,
                mmproj_bytes=mmproj_bytes,
                ple_gguf=ple_gguf,
                shards=shards,
            )
        raise ValueError(f"failed to parse GGUF header '{primary_path}': {exc}") from exc

    init_meta = primary_gguf.metadata
    init_raw_arch = str(init_meta.get("general.architecture") or "")
    init_arch = _models.BACKENDS.get(init_raw_arch, init_raw_arch or "unknown")
    init_parts_meta = init_meta.get("split.count")
    init_parts_int = int(init_parts_meta) if _is_int(init_parts_meta) and init_parts_meta > 0 else 1
    init_split_no = int(init_meta.get("split.no", 0)) if _is_int(init_meta.get("split.no", 0)) else 0

    g_stub = {
        "backend": init_arch,
        "parts": init_parts_int,
        "split_no": init_split_no,
    }
    companion_args: list[str] = ["--model", str(primary_path)]
    ple_resolved_arg: str | None = None
    if ple_gguf is not None and str(ple_gguf).strip():
        ple_resolved_arg = _resolve_companion_arg(ple_gguf, primary_path.parent)
        companion_args.extend(["--ple-gguf", ple_resolved_arg])
    explicit_shard_args: list[str] = []
    for sh in shards:
        if sh is not None and str(sh).strip():
            sh_res = _resolve_companion_arg(sh, primary_path.parent)
            explicit_shard_args.append(sh_res)
            companion_args.extend(["--shard", sh_res])

    discovered = list(_models._companions(primary_path, g_stub, companion_args, primary_path.parent))
    # If caller passed --ple-gguf on a non-qwen4exp model, still include it if explicitly supplied.
    if ple_resolved_arg and init_arch != "qwen4exp":
        discovered.insert(0, Path(ple_resolved_arg))

    # models._companions returns early when entered from a non-first shard (number != 1); scan full 1..count range.
    shard_match = _SHARD_NAME_RE.search(primary_path.name)
    if shard_match and not explicit_shard_args:
        shard_num = int(shard_match.group(1))
        name_total = int(shard_match.group(2))
        if name_total > 1:
            shard_prefix = primary_path.name[:shard_match.start()]
            for idx in range(1, name_total + 1):
                if idx == shard_num:
                    continue
                sib = primary_path.parent / f"{shard_prefix}-{idx:05d}-of-{name_total:05d}.gguf"
                if init_arch == "qwen4exp" and ple_resolved_arg and idx == name_total and not sib.is_file():
                    continue
                discovered.append(sib)

    seen_keys: set[str] = set()
    existing_paths: list[Path] = []
    missing_shards: list[str] = []

    for cand in (primary_path, *discovered):
        key = _dedup_key(cand)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        if cand.is_file():
            existing_paths.append(cand)
        else:
            missing_shards.append(str(cand))

    ple_override_key = _dedup_key(Path(ple_resolved_arg)) if ple_resolved_arg else None
    parsed_entries: list[tuple[Path, GGUFFile, bool]] = [
        (primary_path, primary_gguf, ple_override_key is not None and _dedup_key(primary_path) == ple_override_key)
    ]
    for extra_path in existing_paths[1:]:
        try:
            extra_gf = GGUFFile(extra_path)
        except (OSError, ValueError, KeyError, struct.error, OverflowError) as exc:
            if allow_unparsed:
                return _fallback_model_info(
                    primary_path,
                    fallback_arch=fallback_arch,
                    parse_error=str(exc),
                    dflash2_bytes=dflash2_bytes,
                    mmproj_bytes=mmproj_bytes,
                    ple_gguf=ple_gguf,
                    shards=shards,
                )
            raise ValueError(f"failed to parse companion GGUF '{extra_path}': {exc}") from exc
        is_ple_ovr = ple_override_key is not None and _dedup_key(extra_path) == ple_override_key
        parsed_entries.append((extra_path, extra_gf, is_ple_ovr))

    # H1: If an explicit shard has split.no == 0 while primary_path did not, promote split.no == 0 to primary_path.
    primary_sno = primary_gguf.metadata.get("split.no")
    if not (_is_int(primary_sno) and int(primary_sno) == 0):
        for p_obj, gf_obj, is_ple_ovr in parsed_entries:
            if is_ple_ovr:
                continue
            sno = gf_obj.metadata.get("split.no")
            if _is_int(sno) and int(sno) == 0 and _dedup_key(p_obj) != _dedup_key(primary_path):
                old_primary = str(primary_path)
                primary_path = p_obj
                if explicit_shard_args:
                    new_key = _dedup_key(p_obj)
                    explicit_shard_args = [s for s in explicit_shard_args if _dedup_key(Path(s)) != new_key]
                    if old_primary not in explicit_shard_args:
                        explicit_shard_args.insert(0, old_primary)
                break

    # H1: Merge metadata across all parsed GGUFs sorted by split.no ascending (shard 0 priority, backfill missing keys).
    def _entry_sort_key(item: tuple[int, tuple[Path, GGUFFile, bool]]) -> tuple[int, int, int]:
        orig_idx, (_, gf_obj, is_ple_ovr) = item
        sno = gf_obj.metadata.get("split.no")
        sno_rank = int(sno) if (_is_int(sno) and not is_ple_ovr) else 10**9
        return (1 if is_ple_ovr else 0, sno_rank, orig_idx)

    meta: dict[str, Any] = {}
    for _, (_, gf_obj, _) in sorted(enumerate(parsed_entries), key=_entry_sort_key):
        for k, v in gf_obj.metadata.items():
            if k not in meta:
                meta[k] = v

    raw_arch = str(meta.get("general.architecture") or "")
    arch = _models.BACKENDS.get(raw_arch, raw_arch or "unknown")
    prefixes = tuple(dict.fromkeys(p for p in (raw_arch, arch) if p))

    parts_int = 1
    for _, gf_obj, is_ple_ovr in parsed_entries:
        pc = gf_obj.metadata.get("split.count")
        if not is_ple_ovr and _is_int(pc) and int(pc) > parts_int:
            parts_int = int(pc)
        elif is_ple_ovr and _is_int(pc) and int(pc) > parts_int:
            parts_int = int(pc)

    # H2: Explicit --ple-gguf shadows per_layer_token_embd.weight from regular model shards (avoid 2x PLE bytes).
    ple_override_has_ple = any(
        is_ple_ovr and any(_is_ple_tensor(t.name) for t in gf_obj.tensors)
        for _, gf_obj, is_ple_ovr in parsed_entries
    )

    ple_bytes = 0
    expert_bytes = 0
    dense_non_ple_bytes = 0
    merged_types: dict[str, int] = {}
    expert_type_bytes: dict[str, int] = {}
    weight_type_bytes: dict[str, int] = {}
    non_ple_type_bytes: dict[str, int] = {}
    all_names: set[str] = set()
    has_estimated_tensor_bytes = False

    for _, gf_obj, is_ple_ovr in parsed_entries:
        tensor_sizes, est_flag = _estimate_gguf_tensor_bytes(gf_obj)
        if est_flag:
            has_estimated_tensor_bytes = True
        for idx, tensor in enumerate(gf_obj.tensors):
            if not is_ple_ovr and ple_override_has_ple and _is_ple_tensor(tensor.name):
                continue
            all_names.add(tensor.name)
            merged_types[tensor.type_name] = merged_types.get(tensor.type_name, 0) + 1
            nbytes = int(tensor_sizes[idx])
            if _is_ple_tensor(tensor.name):
                ple_bytes += nbytes
            elif EXPERT_TENSOR_RE.search(tensor.name):
                expert_bytes += nbytes
                if nbytes > 0:
                    expert_type_bytes[tensor.type_name] = expert_type_bytes.get(tensor.type_name, 0) + nbytes
                    non_ple_type_bytes[tensor.type_name] = non_ple_type_bytes.get(tensor.type_name, 0) + nbytes
            else:
                dense_non_ple_bytes += nbytes
                if nbytes > 0:
                    non_ple_type_bytes[tensor.type_name] = non_ple_type_bytes.get(tensor.type_name, 0) + nbytes
                    dims = getattr(tensor, "shape", None) or getattr(tensor, "dims", ()) or ()
                    tlow = tensor.name.lower()
                    if len(dims) >= 2 and "norm" not in tlow and not tlow.endswith(".bias"):
                        weight_type_bytes[tensor.type_name] = weight_type_bytes.get(tensor.type_name, 0) + nbytes

    sorted_types = dict(sorted(merged_types.items(), key=lambda kv: -kv[1]))
    total_file_bytes = sum(int(p.stat().st_size) for p in existing_paths)

    layers = _meta_int(meta, prefixes, "block_count")
    nextn_layers = _meta_int(meta, prefixes, "nextn_predict_layers") or 0
    expert_count = _meta_int(meta, prefixes, "expert_count") or 0
    expert_used_count = _meta_int(meta, prefixes, "expert_used_count") or 0
    is_dense = bool(arch == "muse-glimmer" or (expert_bytes == 0 and expert_count == 0))
    is_moe = not is_dense

    heads = _meta_int(meta, prefixes, "attention.head_count")
    kv_heads_raw = _meta_raw(meta, prefixes, "attention.head_count_kv")
    if _is_int(kv_heads_raw) and kv_heads_raw > 0:
        kv_heads: int | None = int(kv_heads_raw)
    elif isinstance(kv_heads_raw, list):
        pos_kv = [int(v) for v in kv_heads_raw if _is_int(v) and int(v) > 0]
        kv_heads = max(pos_kv) if pos_kv else None
    elif arch == "muse-glimmer" and heads:
        kv_heads = heads
    else:
        kv_heads = None

    embd_len = _meta_int(meta, prefixes, "embedding_length")
    head_dim = _meta_int(meta, prefixes, "attention.key_length")
    if head_dim is None and embd_len and heads and heads > 0 and embd_len % heads == 0:
        head_dim = embd_len // heads
    v_head_dim = _meta_int(meta, prefixes, "attention.value_length")
    if v_head_dim is None and head_dim is not None:
        v_head_dim = head_dim
    relative_length = _meta_int(meta, prefixes, "attention.relative_length")

    gqa_ratio = (
        heads // kv_heads
        if (heads is not None and kv_heads is not None and kv_heads > 0 and heads % kv_heads == 0)
        else None
    )
    context_trained = _meta_int(meta, prefixes, "context_length")
    sliding_window = _meta_int(meta, prefixes, "attention.sliding_window")

    # Layer counts (attention vs SWA vs GDN) across all shards
    attn_ids = {int(m.group(1)) for n in all_names if (m := _BLK_ATTN_K_RE.match(n))}
    gdn_ids = {int(m.group(1)) for n in all_names if (m := _BLK_GDN_RE.match(n))}
    swa_layers = 0
    gdn_layers = len(gdn_ids)

    if arch == "muse-glimmer":
        n_layer_eff = layers or (max((int(m.group(1)) for n in all_names if (m := _BLK_ANY_RE.match(n))), default=-1) + 1)
        pattern = _meta_raw(meta, prefixes, "attention.sliding_window_pattern")
        if isinstance(pattern, list) and len(pattern) == n_layer_eff and all(isinstance(x, (bool, int)) for x in pattern):
            swa_layers = sum(1 for x in pattern if bool(x))
            attention_layers: int | None = n_layer_eff - swa_layers
        elif _is_int(pattern) and pattern > 0 and n_layer_eff > 0:
            swa_layers = sum(1 for il in range(n_layer_eff) if ((il + 1) % int(pattern)) != 0)
            attention_layers = n_layer_eff - swa_layers
        elif n_layer_eff > 0:
            # Default every 4th layer is global full-attention (matches engine/src/poly/muse_glimmer.cpp:637-656)
            swa_layers = sum(1 for il in range(n_layer_eff) if ((il + 1) % 4) != 0)
            attention_layers = n_layer_eff - swa_layers
        else:
            attention_layers = None
        gdn_layers = 0
    elif arch in ("qwen4exp", "qwen35moe", "qwen3next"):
        attention_layers = len(attn_ids) if attn_ids else None
    elif arch in INKLING_ARCHES:
        pattern = _meta_raw(meta, prefixes, "attention.sliding_window_pattern")
        if isinstance(pattern, list) and pattern and all(isinstance(x, (bool, int)) for x in pattern):
            swa_layers = sum(1 for x in pattern if bool(x))
            attention_layers = len(pattern) - swa_layers
        else:
            attention_layers = len(attn_ids) if attn_ids else layers
    else:
        if attn_ids:
            attention_layers = len(attn_ids)
        elif layers is not None:
            attention_layers = max(0, layers - gdn_layers)
        else:
            attention_layers = None

    has_mtp = bool(nextn_layers > 0 or any(".nextn." in n for n in all_names))
    has_ple = bool(ple_bytes > 0 or any(_is_ple_tensor(n) for n in all_names))
    ple_direct_supported = (arch == "qwen4exp")

    ssm = {
        "state_size": _meta_int(meta, prefixes, "ssm.state_size"),
        "group_count": _meta_int(meta, prefixes, "ssm.group_count"),
        "time_step_rank": _meta_int(meta, prefixes, "ssm.time_step_rank"),
        "inner_size": _meta_int(meta, prefixes, "ssm.inner_size"),
    }

    # H4: Verify split completeness even when split files were renamed (lacking -00001-of-NNNNN suffix).
    final_shard_match = _SHARD_NAME_RE.search(primary_path.name)
    name_parts = int(final_shard_match.group(2)) if final_shard_match else 1
    split_count = max(parts_int, name_parts)
    if explicit_shard_args:
        split_count = max(split_count, 1 + len(explicit_shard_args))

    model_entries: list[tuple[Path, GGUFFile]] = []
    ple_is_separate = False
    for p_obj, gf_obj, is_ple_ovr in parsed_entries:
        pc_obj = gf_obj.metadata.get("split.count")
        is_model_split = (not is_ple_ovr) or (_is_int(pc_obj) and int(pc_obj) > 1)
        if is_model_split:
            model_entries.append((p_obj, gf_obj))
        elif is_ple_ovr:
            ple_is_separate = True

    if parts_int > 1:
        expected_shards = (parts_int - 1) if (arch == "qwen4exp" and ple_override_has_ple and ple_is_separate) else parts_int
        model_shards_count = len(model_entries)
        has_split0 = any(_is_int(gf_obj.metadata.get("split.no")) and int(gf_obj.metadata["split.no"]) == 0 for _, gf_obj in model_entries)
        if not has_split0 and not any("-00001-of-" in m for m in missing_shards):
            missing_shards.append("missing primary shard (split.no=0)")
        if model_shards_count < expected_shards and len(missing_shards) < (expected_shards - model_shards_count):
            missing_shards.append(
                f"incomplete model split: found {model_shards_count} of {expected_shards} shard(s) (split.count={parts_int})"
            )
        split_complete = (len(missing_shards) == 0 and model_shards_count >= expected_shards and has_split0)
    else:
        split_complete = (len(missing_shards) == 0)

    supported = bool((raw_arch in _models.BACKENDS or arch in _models.BACKENDS) and split_complete)
    if not (raw_arch in _models.BACKENDS or arch in _models.BACKENDS):
        reason = f"unsupported model architecture '{raw_arch or arch}'"
    elif not split_complete:
        reason = f"missing model shard(s): {', '.join(missing_shards)}"
    else:
        reason = ""

    if (
        attention_layers is not None
        and attention_layers > 0
        and kv_heads is not None
        and kv_heads > 0
        and head_dim is not None
        and head_dim > 0
        and v_head_dim is not None
        and v_head_dim > 0
    ):
        kv_per_token_f16_bytes: int | None = int(attention_layers) * int(kv_heads) * (int(head_dim) + int(v_head_dim)) * 2
    else:
        kv_per_token_f16_bytes = None

    nvfp4_kv_supported = bool(
        arch in NVFP4_KV_ARCHES
        and head_dim is not None
        and 0 < head_dim <= 256
        and head_dim % 16 == 0
        and v_head_dim == head_dim
        and gqa_ratio is not None
        and 1 <= gqa_ratio <= 16
    )
    q8_kv_supported = bool(
        arch in Q8_KV_ARCHES
        and head_dim is not None
        and head_dim > 0
        and head_dim % 32 == 0
        and v_head_dim == head_dim
    )
    q4_kv_supported = bool(
        (arch in ("qwen4exp", "qwen35moe", "clover_moe") and q8_kv_supported)
        or (arch in INKLING_ARCHES and head_dim == 128 and v_head_dim == 128 and relative_length == 16)
    )

    supported_kv_formats: list[str] = ["fp16"]
    if q8_kv_supported:
        supported_kv_formats.append("q8_0")
    if q4_kv_supported:
        supported_kv_formats.append("q4_0")
    if arch == "qwen4exp" and q8_kv_supported:
        supported_kv_formats.append("k8v4")
    if nvfp4_kv_supported:
        supported_kv_formats.append("nvfp4")
    if arch in FP8_KV_ARCHES:
        supported_kv_formats.append("fp8")
    if arch in INT8_KV_ARCHES:
        supported_kv_formats.extend(["int8", "int8k"])

    default_kv_format = "q8_0" if (arch == "qwen35moe" and q8_kv_supported) else "fp16"

    tensor_types_for_bpw = (
        expert_type_bytes
        if (is_moe and expert_type_bytes)
        else (weight_type_bytes if weight_type_bytes else non_ple_type_bytes)
    )
    quant_str = _models._quant(primary_path.name, sorted_types)
    eff_bpw = _precision_guard.estimate_effective_bpw(
        tensor_types=tensor_types_for_bpw,
        quant_name=quant_str,
        path=primary_path,
        shards=existing_paths,
    )
    q_class = _precision_guard.quant_class(
        tensor_types=tensor_types_for_bpw,
        quant_name=quant_str,
        path=primary_path,
        shards=existing_paths,
    )
    q_tier = _precision_guard.quality_tier_for_quant(
        tensor_types=tensor_types_for_bpw,
        quant_name=quant_str,
        path=primary_path,
        shards=existing_paths,
    )

    return {
        "path": str(primary_path),
        "ple_gguf": ple_resolved_arg,
        "explicit_shards": explicit_shard_args,
        "arch": arch,
        "raw_arch": raw_arch,
        "display_name": str(meta.get("general.name") or meta.get("general.basename") or primary_path.stem),
        "supported": supported,
        "reason": reason,
        "is_dense": is_dense,
        "is_moe": is_moe,
        "layers": layers,
        "n_layer": layers,
        "nextn_layers": nextn_layers,
        "attention_layers": attention_layers,
        "swa_layers": swa_layers,
        "sliding_window": sliding_window,
        "gdn_layers": gdn_layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "v_head_dim": v_head_dim,
        "relative_length": relative_length,
        "gqa_ratio": gqa_ratio,
        "context_trained": context_trained,
        "n_ctx_train": context_trained,
        "expert_count": expert_count,
        "expert_used_count": expert_used_count,
        "mtp": has_mtp,
        "has_mtp": has_mtp,
        "has_ple": has_ple,
        "ple_direct_supported": ple_direct_supported,
        "ssm": ssm,
        "dense_non_ple_bytes": dense_non_ple_bytes,
        "dense_bytes": dense_non_ple_bytes,
        "expert_bytes": expert_bytes,
        "ple_bytes": ple_bytes,
        "dflash2_bytes": dflash2_bytes,
        "mmproj_bytes": mmproj_bytes,
        "aux_bytes": aux_bytes,
        "total_file_bytes": total_file_bytes,
        "quantization": quant_str,
        "tensor_types": tensor_types_for_bpw,
        "effective_bpw": eff_bpw,
        "quant_class": q_class,
        "quality_tier": q_tier,
        "split_count": split_count,
        "split_complete": split_complete,
        "missing_shards": missing_shards,
        "shards_found": [str(p) for p in existing_paths],
        "kv_per_token_f16_bytes": kv_per_token_f16_bytes,
        "nvfp4_kv_supported": nvfp4_kv_supported,
        "q8_kv_supported": q8_kv_supported,
        "q4_kv_supported": q4_kv_supported,
        "supported_kv_formats": supported_kv_formats,
        "default_kv_format": default_kv_format,
        "header_parsed": True,
        "estimated_only": has_estimated_tensor_bytes,
        "parse_error": None,
    }


# --------------------------------------------------------------------------- Layer 2: Thin zero-subprocess host probe

def _windows_memory_status() -> dict[str, int | None]:
    """Read Windows physical RAM and commit-charge limits in-process via GlobalMemoryStatusEx (no WMI, no subprocess)."""
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
        if kernel32 is not None and kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return {
                "ram_total_mib": int(st.ullTotalPhys // MIB),
                "ram_available_mib": int(st.ullAvailPhys // MIB),
                "commit_limit_mib": int(st.ullTotalPageFile // MIB),
                "commit_available_mib": int(st.ullAvailPageFile // MIB),
            }
    except Exception:  # noqa: BLE001
        pass
    return {
        "ram_total_mib": 0,
        "ram_available_mib": None,
        "commit_limit_mib": None,
        "commit_available_mib": None,
    }


_STRICT_APPLE_M_RE = re.compile(r"\bM([1-9][0-9]*)\b", re.IGNORECASE)
_NON_APPLE_CHIP_RE = re.compile(r"\b(?:intel|amd|ryzen|snapdragon|qualcomm|xeon|epyc)\b", re.IGNORECASE)


def _parse_apple_chip_strict(chip: str, *, ram_gb: float = 0.0, perf_cores: int = 0, gpu_cores: int = 0) -> dict[str, Any]:
    """Wrap ``mac_fit.parse_apple_chip`` while rejecting leading-zero tokens (e.g. 'Apple M05') and non-Apple CPUs."""
    raw = str(chip or "").strip()
    if not raw or _NON_APPLE_CHIP_RE.search(raw) or not _STRICT_APPLE_M_RE.search(raw):
        return {
            "chip": raw,
            "gen": 0,
            "tier": "",
            "gpu_family": "unknown",
            "ram_gb": float(ram_gb or 0.0),
            "perf_cores": int(perf_cores or 0),
            "gpu_cores": int(gpu_cores or 0),
        }
    return _mac_fit.parse_apple_chip(raw, ram_gb=ram_gb, perf_cores=perf_cores, gpu_cores=gpu_cores)


def _default_metal_working_set_mib(ram_gib: float) -> int:
    """Estimate Apple Silicon Metal working-set cap in MiB (<=16 GiB uses ~2/3 RAM to avoid false small-Mac blocks)."""
    if ram_gib <= 0.0:
        return 0
    if ram_gib <= 16.0:
        return int(round(ram_gib * 0.67 * 1024.0))
    return int(round(_mac_fit.gpu_budget_gb(ram_gib) * 1024.0 / _mac_fit.GIB_GB))


def _read_sysfs_int(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        return int(raw, 0)
    except (OSError, ValueError):
        return None


def _probe_intel_drm_cards(drm_root: str | Path = "/sys/class/drm") -> list[dict[str, Any]]:
    """Pure sysfs (zero-subprocess) probe for Intel discrete/Arc GPUs on Linux."""
    root = Path(drm_root)
    if not root.is_dir():
        return []
    cards: list[dict[str, Any]] = []
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for card_dir in entries:
        if not _DRM_CARD_RE.match(card_dir.name):
            continue
        dev_dir = card_dir / "device"
        try:
            vendor = (dev_dir / "vendor").read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if vendor != "0x8086":
            continue
        total_b = (
            _read_sysfs_int(dev_dir / "lmem_total_bytes")
            or _read_sysfs_int(dev_dir / "mem_info_vram_total")
            or _read_sysfs_int(card_dir / "gt" / "gt0" / "lmem_total_bytes")
        )
        if not total_b or total_b <= 0:
            continue
        avail_b = _read_sysfs_int(dev_dir / "lmem_avail_bytes") or _read_sysfs_int(dev_dir / "mem_info_vram_avail")
        if avail_b is None:
            used_b = _read_sysfs_int(dev_dir / "mem_info_vram_used")
            if used_b is not None:
                avail_b = max(0, total_b - used_b)
        name = "Intel Arc GPU"
        for name_file in ("product_name", "device"):
            try:
                txt = (dev_dir / name_file).read_text(encoding="utf-8").strip()
                if txt:
                    name = txt if name_file == "product_name" else f"Intel GPU ({txt})"
                    break
            except OSError:
                pass
        idx = int(card_dir.name[4:])
        cards.append({
            "index": idx,
            "name": name,
            "vram_mib": int(total_b // MIB),
            "free_mib": int(avail_b // MIB) if avail_b is not None else None,
        })
    cards.sort(key=lambda c: (-int(c["vram_mib"]), int(c["index"])))
    return cards


def _pick_best_card(cards: Sequence[Any]) -> Any | None:
    if not cards:
        return None
    return max(cards, key=lambda c: (int(getattr(c, "vram_mib", 0) or 0), -int(getattr(c, "index", 0) or 0)))


def probe_host_resources(
    *,
    backend: str | None = None,
    external_ram_reserve_mib: int = 0,
    external_vram_reserve_mib: int = 0,
    env: Mapping[str, str] | None = None,
    allow_test_env: bool = False,
) -> dict[str, Any]:
    """Probe host CPU/RAM/GPU resources using guarded ``strata_control`` helpers (zero direct subprocess calls)."""
    _sysinfo.block_wmi()
    ext_ram = _req_nonneg_int(external_ram_reserve_mib, "external_ram_reserve_mib")
    ext_vram = _req_nonneg_int(external_vram_reserve_mib, "external_vram_reserve_mib")
    req_backend = _normalize_backend(backend)
    env_map = env if env is not None else os.environ

    autotune_env = _parse_bool_env(env_map.get("STRATA_METAL_AUTOTUNE"))
    autotune_disabled = (autotune_env is False)

    test_plat = env_map.get("POLYSTRATA_TEST_PLATFORM") if allow_test_env else None
    test_backend = _normalize_backend(env_map.get("POLYSTRATA_TEST_BACKEND")) if allow_test_env else None
    test_ram_gb_raw = env_map.get("POLYSTRATA_TEST_RAM_GB") if allow_test_env else None
    test_chip_present = allow_test_env and ("POLYSTRATA_TEST_CHIP" in env_map)
    test_chip = env_map.get("POLYSTRATA_TEST_CHIP", "") if test_chip_present else None
    test_gpu_cores_raw = env_map.get("POLYSTRATA_TEST_GPU_CORES") if allow_test_env else None
    test_vram_mib_raw = env_map.get("POLYSTRATA_TEST_VRAM_MIB") if allow_test_env else None
    test_gpu_name = env_map.get("POLYSTRATA_TEST_GPU_NAME") if allow_test_env else None
    test_sm_raw = env_map.get("POLYSTRATA_TEST_SM") if allow_test_env else None
    test_wddm_raw = env_map.get("POLYSTRATA_TEST_WDDM") if allow_test_env else None

    eff_req_backend = test_backend or req_backend
    if test_plat:
        plat = _normalize_platform(test_plat)
    elif allow_test_env and (
        eff_req_backend == "metal"
        or (test_chip is not None and test_chip.strip().lower().startswith("apple"))
    ):
        plat = "darwin"
    elif allow_test_env and test_backend in ("cuda", "hip", "sycl"):
        plat = "windows" if _parse_bool_env(test_wddm_raw) is True else "linux"
    else:
        plat = _normalize_platform(_sysinfo.system())

    synthetic_mode = allow_test_env and (
        test_chip_present
        or any(
            x is not None
            for x in (
                test_plat, test_backend, test_ram_gb_raw, test_gpu_cores_raw,
                test_vram_mib_raw, test_gpu_name, test_sm_raw, test_wddm_raw,
            )
        )
    )

    arch_str = _sysinfo.machine() or ("arm64" if plat == "darwin" else "x86_64")
    chip = ""
    apple_gen = 0
    apple_tier = ""
    gpu_family = ""
    gpu_name = ""
    gpu_cores = 0
    sm_major = 0
    sm_minor = 0
    is_wddm = (plat == "windows")
    ram_total_mib = 0
    ram_available_mib: int | None = None
    vram_total_mib = 0
    vram_available_mib: int | None = None
    metal_working_set_mib = 0
    commit_limit_mib: int | None = None
    commit_available_mib: int | None = None
    perf_cores = 0
    eff_cores = 0
    physical_cores: int | None = None
    logical_cores: int | None = None
    is_hybrid: bool | None = None
    eff_backend = eff_req_backend or "cpu"
    topology = "cpu_only"

    if not synthetic_mode:
        try:
            cpu_meta = _tune_machine.cpu() or {}
            phys_raw = cpu_meta.get("physical")
            log_raw = cpu_meta.get("logical")
            if _is_int(phys_raw) and int(phys_raw) > 0:
                physical_cores = int(phys_raw)
            if _is_int(log_raw) and int(log_raw) > 0:
                logical_cores = int(log_raw)
            if cpu_meta.get("hybrid") is not None:
                is_hybrid = bool(cpu_meta.get("hybrid"))
        except Exception:
            pass

    if plat == "darwin":
        if not synthetic_mode and _sysinfo.system().lower() == "darwin":
            info = _mac_fit.mac_info()
            chip = str(info.get("chip") or "")
            ram_gb = float(info.get("ram_gb") or 0.0)
            ram_total_mib = int(round(ram_gb * 1024.0))
            perf_cores = int(info.get("perf_cores") or 0)
            arm64 = bool(info.get("arm64"))
            mem = _tune_machine.memory()
            if mem.get("total_mib"):
                ram_total_mib = int(mem["total_mib"])
            if mem.get("available_mib") is not None:
                ram_available_mib = int(mem["available_mib"])
            if arm64:
                gpu_cores = int(_mac_fit.probe_gpu_cores() or 0)
        else:
            arm64 = (eff_req_backend in (None, "metal"))

        if test_ram_gb_raw is not None and str(test_ram_gb_raw).strip():
            ram_total_mib = int(round(float(test_ram_gb_raw) * 1024.0))
            ram_available_mib = None
        elif synthetic_mode and ram_total_mib <= 0:
            ram_total_mib = 16384
        if test_chip_present:
            chip = str(test_chip or "")
        if test_gpu_cores_raw is not None and str(test_gpu_cores_raw).strip():
            gpu_cores = int(test_gpu_cores_raw)

        ram_gib = ram_total_mib / 1024.0
        parsed_chip = _parse_apple_chip_strict(chip, ram_gb=ram_gib, perf_cores=perf_cores, gpu_cores=gpu_cores)
        apple_gen = int(parsed_chip["gen"])
        apple_tier = str(parsed_chip["tier"]) if apple_gen > 0 else ""
        gpu_family = str(parsed_chip["gpu_family"]) if apple_gen > 0 else "unknown"
        gpu_name = chip or "Apple Silicon"

        if (arm64 or eff_req_backend == "metal") and eff_req_backend in (None, "metal"):
            eff_backend = "metal"
            topology = "apple_uma"
            metal_working_set_mib = _default_metal_working_set_mib(ram_gib)
            vram_total_mib = metal_working_set_mib
            vram_available_mib = (
                min(metal_working_set_mib, ram_available_mib)
                if ram_available_mib is not None
                else metal_working_set_mib
            )
            is_wddm = False
        else:
            eff_backend = eff_req_backend or "cpu"
            topology = "cpu_only"
            is_wddm = False

    elif plat == "windows":
        if not synthetic_mode and _sysinfo.is_windows():
            wmem = _windows_memory_status()
            ram_total_mib = int(wmem["ram_total_mib"] or 0)
            ram_available_mib = wmem["ram_available_mib"]
            commit_limit_mib = wmem["commit_limit_mib"]
            commit_available_mib = wmem["commit_available_mib"]
            nv_cards = _split_engine.probe_nvidia_cards() if eff_req_backend in (None, "cuda") else []
            amd_cards = _split_engine.probe_amd_cards() if (not nv_cards and eff_req_backend in (None, "hip")) else []
        else:
            nv_cards = []
            amd_cards = []

        if nv_cards:
            card = _pick_best_card(nv_cards)
            eff_backend = "cuda"
            topology = "discrete_gpu"
            is_wddm = True
            gpu_name = str(card.name or "")
            vram_total_mib = int(card.vram_mib or 0)
            vram_available_mib = int(card.free_mib) if card.free_mib is not None else vram_total_mib
            sm_major, sm_minor = _parse_sm(card.cc)
        elif amd_cards:
            card = _pick_best_card(amd_cards)
            eff_backend = "hip"
            topology = "discrete_gpu"
            is_wddm = True
            gpu_name = str(card.name or "")
            vram_total_mib = int(card.vram_mib or 0)
            vram_available_mib = int(card.free_mib) if card.free_mib is not None else vram_total_mib
        else:
            eff_backend = eff_req_backend or "cpu"
            topology = "cpu_only" if eff_backend == "cpu" else "discrete_gpu"
            is_wddm = (eff_backend != "cpu")

    else:
        # Linux (or other POSIX)
        if not synthetic_mode and _sysinfo.system().lower() == "linux":
            total_b, avail_b = _cgroup_memory.ram_bytes()
            ram_total_mib = int(total_b // MIB) if total_b else 0
            ram_available_mib = int(avail_b // MIB) if avail_b is not None else None
            nv_cards = _split_engine.probe_nvidia_cards() if eff_req_backend in (None, "cuda") else []
            amd_cards = _split_engine.probe_amd_cards() if (not nv_cards and eff_req_backend in (None, "hip")) else []
            intel_cards = _probe_intel_drm_cards() if (not nv_cards and not amd_cards and eff_req_backend in (None, "sycl")) else []
        else:
            nv_cards = []
            amd_cards = []
            intel_cards = []

        is_wddm = False
        if nv_cards:
            card = _pick_best_card(nv_cards)
            eff_backend = "cuda"
            gpu_name = str(card.name or "")
            sm_major, sm_minor = _parse_sm(card.cc)
            is_spark = _gpu_fit.is_dgx_spark_card({"name": gpu_name, "cc": f"{sm_major}.{sm_minor}"}) or (
                (sm_major, sm_minor) == (12, 1)
            )
            if is_spark:
                topology = "cuda_uma"
                vram_total_mib = max(int(card.vram_mib or 0), ram_total_mib)
                vram_available_mib = int(card.free_mib) if card.free_mib is not None else ram_available_mib
            else:
                topology = "discrete_gpu"
                vram_total_mib = int(card.vram_mib or 0)
                vram_available_mib = int(card.free_mib) if card.free_mib is not None else vram_total_mib
        elif amd_cards:
            card = _pick_best_card(amd_cards)
            eff_backend = "hip"
            gpu_name = str(card.name or "")
            topology = "discrete_gpu"
            vram_total_mib = int(card.vram_mib or 0)
            vram_available_mib = int(card.free_mib) if card.free_mib is not None else vram_total_mib
        elif intel_cards:
            icard = intel_cards[0]
            eff_backend = "sycl"
            gpu_name = str(icard["name"] or "Intel Arc GPU")
            topology = "discrete_gpu"
            vram_total_mib = int(icard["vram_mib"] or 0)
            vram_available_mib = int(icard["free_mib"]) if icard.get("free_mib") is not None else vram_total_mib
        else:
            eff_backend = eff_req_backend or "cpu"
            topology = "cpu_only" if eff_backend == "cpu" else "discrete_gpu"

    # Apply remaining explicit test-env overrides cleanly
    if allow_test_env:
        if test_ram_gb_raw is not None and str(test_ram_gb_raw).strip():
            ram_total_mib = int(round(float(test_ram_gb_raw) * 1024.0))
        if test_vram_mib_raw is not None and str(test_vram_mib_raw).strip():
            vram_total_mib = int(test_vram_mib_raw)
            vram_available_mib = vram_total_mib
        if test_gpu_name is not None:
            gpu_name = str(test_gpu_name)
        if test_sm_raw is not None and str(test_sm_raw).strip():
            sm_major, sm_minor = _parse_sm(test_sm_raw)
        if test_gpu_cores_raw is not None and str(test_gpu_cores_raw).strip():
            gpu_cores = int(test_gpu_cores_raw)
        wddm_override = _parse_bool_env(test_wddm_raw)
        if wddm_override is not None:
            is_wddm = wddm_override
        if test_backend is not None:
            eff_backend = test_backend
            if eff_backend == "metal":
                topology = "apple_uma"
                is_wddm = False
                ram_gib = ram_total_mib / 1024.0
                metal_working_set_mib = _default_metal_working_set_mib(ram_gib)
                vram_total_mib = metal_working_set_mib
            elif eff_backend == "cpu":
                topology = "cpu_only"
            elif eff_backend == "cuda" and (
                (sm_major, sm_minor) == (12, 1)
                or _gpu_fit.is_dgx_spark_card({"name": gpu_name, "cc": f"{sm_major}.{sm_minor}"})
            ):
                topology = "cuda_uma"
                vram_total_mib = max(vram_total_mib, ram_total_mib)
            else:
                topology = "discrete_gpu"

    return {
        "platform": plat,
        "arch": arch_str,
        "backend": eff_backend,
        "topology": topology,
        "chip": chip,
        "apple_gen": apple_gen,
        "apple_tier": apple_tier,
        "gpu_family": gpu_family,
        "gpu_name": gpu_name,
        "gpu_cores": gpu_cores,
        "sm_major": sm_major,
        "sm_minor": sm_minor,
        "is_wddm": bool(is_wddm),
        "is_windows": plat == "windows",
        "ram_total_mib": int(ram_total_mib),
        "ram_available_mib": int(ram_available_mib) if ram_available_mib is not None else None,
        "vram_total_mib": int(vram_total_mib),
        "vram_available_mib": int(vram_available_mib) if vram_available_mib is not None else None,
        "metal_working_set_mib": int(metal_working_set_mib),
        "commit_limit_mib": int(commit_limit_mib) if commit_limit_mib is not None else None,
        "commit_available_mib": int(commit_available_mib) if commit_available_mib is not None else None,
        "external_ram_reserve_mib": ext_ram,
        "external_vram_reserve_mib": ext_vram,
        "perf_cores": int(perf_cores),
        "eff_cores": int(eff_cores),
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "is_hybrid": is_hybrid,
        "autotune_disabled": bool(autotune_disabled),
    }


# --------------------------------------------------------------------------- Layer 3: Pure profile & admission planner

def _normalize_model_input(model_info: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(model_info, Mapping):
        raise ValueError("model_info must be a mapping")
    raw_arch = str(model_info.get("raw_arch") or model_info.get("arch") or "qwen4exp")
    arch = _models.BACKENDS.get(str(model_info.get("arch") or raw_arch), str(model_info.get("arch") or raw_arch))

    dense_raw = model_info.get("dense_non_ple_bytes")
    if dense_raw is None:
        dense_raw = model_info.get("dense_bytes", 0)
    dense_non_ple_bytes = int(round(_req_nonneg_num(dense_raw, "dense_non_ple_bytes")))
    expert_bytes = int(round(_req_nonneg_num(model_info.get("expert_bytes", 0), "expert_bytes")))
    ple_bytes = int(round(_req_nonneg_num(model_info.get("ple_bytes", 0), "ple_bytes")))
    dflash2_bytes = int(round(_req_nonneg_num(model_info.get("dflash2_bytes", 0), "dflash2_bytes")))
    mmproj_bytes = int(round(_req_nonneg_num(model_info.get("mmproj_bytes", 0), "mmproj_bytes")))
    aux_raw = model_info.get("aux_bytes")
    aux_bytes = int(round(_req_nonneg_num(aux_raw, "aux_bytes"))) if aux_raw is not None else (dflash2_bytes + mmproj_bytes)

    expert_count = _req_nonneg_int(model_info.get("expert_count") or 0, "expert_count")
    if "is_dense" in model_info:
        is_dense = bool(model_info["is_dense"])
    else:
        is_dense = bool(arch == "muse-glimmer" or (expert_bytes == 0 and expert_count == 0))
    is_moe = not is_dense

    layers = _opt_nonneg_int(model_info.get("layers", model_info.get("n_layer")), "layers")
    attention_layers = _opt_nonneg_int(model_info.get("attention_layers"), "attention_layers")
    swa_layers = _req_nonneg_int(model_info.get("swa_layers") or 0, "swa_layers")
    gdn_layers = _req_nonneg_int(model_info.get("gdn_layers") or 0, "gdn_layers")
    sliding_window = _opt_nonneg_int(model_info.get("sliding_window"), "sliding_window")
    heads = _opt_nonneg_int(model_info.get("heads"), "heads")
    kv_heads = _opt_nonneg_int(model_info.get("kv_heads"), "kv_heads")
    head_dim = _opt_nonneg_int(model_info.get("head_dim"), "head_dim")
    v_head_dim = _opt_nonneg_int(model_info.get("v_head_dim"), "v_head_dim")
    if v_head_dim is None:
        v_head_dim = head_dim
    gqa_ratio = _opt_nonneg_int(model_info.get("gqa_ratio"), "gqa_ratio")
    if gqa_ratio is None and heads and kv_heads and kv_heads > 0 and heads % kv_heads == 0:
        gqa_ratio = heads // kv_heads

    nvfp4_ok = model_info.get("nvfp4_kv_supported")
    if nvfp4_ok is None:
        nvfp4_ok = bool(
            arch in NVFP4_KV_ARCHES
            and head_dim is not None and 0 < head_dim <= 256 and head_dim % 16 == 0
            and v_head_dim == head_dim
            and gqa_ratio is not None and 1 <= gqa_ratio <= 16
        )
    q8_ok = model_info.get("q8_kv_supported")
    if q8_ok is None:
        q8_ok = bool(
            arch in Q8_KV_ARCHES
            and head_dim is not None and head_dim > 0 and head_dim % 32 == 0
            and v_head_dim == head_dim
        )
    relative_length = _opt_nonneg_int(model_info.get("relative_length"), "relative_length")
    q4_ok = model_info.get("q4_kv_supported")
    if q4_ok is None:
        q4_ok = bool(
            (arch in ("qwen4exp", "qwen35moe", "clover_moe") and q8_ok)
            or (arch in INKLING_ARCHES and head_dim == 128 and v_head_dim == 128 and relative_length == 16)
        )

    split_complete = bool(model_info.get("split_complete", True))
    missing_shards = list(model_info.get("missing_shards") or [])
    if missing_shards:
        split_complete = False
    supported = bool(model_info.get("supported", (arch in _models.BACKENDS) and split_complete)) and split_complete

    ple_direct_supported = bool(model_info.get("ple_direct_supported", arch == "qwen4exp"))
    has_ple = bool(model_info.get("has_ple", ple_bytes > 0))
    has_mtp = bool(model_info.get("has_mtp", model_info.get("mtp", False)))

    ssm_raw = model_info.get("ssm")
    ssm = dict(ssm_raw) if isinstance(ssm_raw, Mapping) else {
        "state_size": None, "group_count": None, "time_step_rank": None, "inner_size": None
    }

    raw_reason = model_info.get("reason")
    if supported:
        norm_reason = ""
    elif raw_reason:
        norm_reason = str(raw_reason)
    elif not split_complete:
        norm_reason = f"missing model shard(s): {', '.join(missing_shards)}"
    else:
        norm_reason = f"unsupported model architecture '{raw_arch or arch}'"

    raw_tt = model_info.get("tensor_types")
    norm_tt = dict(raw_tt) if isinstance(raw_tt, Mapping) else {}
    norm_shards_found = list(model_info.get("shards_found") or [])
    norm_quant = model_info.get("quantization")
    norm_meta_probe = {
        "tensor_types": norm_tt,
        "quantization": norm_quant,
        "quant_name": model_info.get("quant_name"),
        "model": model_info.get("model"),
        "path": model_info.get("path"),
        "display_name": str(model_info.get("display_name") or arch),
        "shards_found": norm_shards_found,
        "family": model_info.get("family"),
        "effective_bpw": model_info.get("effective_bpw"),
    }
    norm_eff_bpw = _precision_guard.estimate_effective_bpw(norm_meta_probe)
    norm_q_class = _precision_guard.quant_class(norm_meta_probe)
    norm_q_tier = _precision_guard.quality_tier_for_quant(norm_meta_probe)

    return {
        "path": model_info.get("path"),
        "ple_gguf": model_info.get("ple_gguf"),
        "explicit_shards": list(model_info.get("explicit_shards") or []),
        "arch": arch,
        "raw_arch": raw_arch,
        "display_name": str(model_info.get("display_name") or arch),
        "supported": supported,
        "reason": norm_reason,
        "is_dense": is_dense,
        "is_moe": is_moe,
        "layers": layers,
        "n_layer": layers,
        "nextn_layers": _req_nonneg_int(model_info.get("nextn_layers") or 0, "nextn_layers"),
        "attention_layers": attention_layers,
        "swa_layers": swa_layers,
        "sliding_window": sliding_window,
        "gdn_layers": gdn_layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "v_head_dim": v_head_dim,
        "relative_length": relative_length,
        "gqa_ratio": gqa_ratio,
        "context_trained": _opt_nonneg_int(model_info.get("context_trained", model_info.get("n_ctx_train")), "context_trained"),
        "expert_count": expert_count,
        "expert_used_count": _req_nonneg_int(model_info.get("expert_used_count") or 0, "expert_used_count"),
        "mtp": has_mtp,
        "has_mtp": has_mtp,
        "has_ple": has_ple,
        "ple_direct_supported": ple_direct_supported,
        "ssm": ssm,
        "dense_non_ple_bytes": dense_non_ple_bytes,
        "dense_bytes": dense_non_ple_bytes,
        "expert_bytes": expert_bytes,
        "ple_bytes": ple_bytes,
        "dflash2_bytes": dflash2_bytes,
        "mmproj_bytes": mmproj_bytes,
        "aux_bytes": aux_bytes,
        "total_file_bytes": int(round(_req_nonneg_num(model_info.get("total_file_bytes", 0), "total_file_bytes"))),
        "quantization": norm_quant,
        "tensor_types": norm_tt,
        "effective_bpw": norm_eff_bpw,
        "quant_class": norm_q_class,
        "quality_tier": norm_q_tier,
        "split_count": _req_nonneg_int(model_info.get("split_count") or 1, "split_count"),
        "split_complete": split_complete,
        "missing_shards": missing_shards,
        "shards_found": norm_shards_found,
        "nvfp4_kv_supported": bool(nvfp4_ok),
        "q8_kv_supported": bool(q8_ok),
        "q4_kv_supported": bool(q4_ok),
        "header_parsed": bool(model_info.get("header_parsed", True)),
        "estimated_only": bool(model_info.get("estimated_only", False)),
    }


def _normalize_host_input(host_info: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(host_info, Mapping):
        raise ValueError("host_info must be a mapping")

    plat = _normalize_platform(host_info.get("platform") or ("darwin" if host_info.get("backend") == "metal" else "linux"))
    raw_backend = host_info.get("backend")
    backend = _normalize_backend(raw_backend) or ("metal" if plat == "darwin" else "cpu")

    if "ram_total_mib" in host_info and host_info["ram_total_mib"] is not None:
        ram_total_mib = _req_nonneg_num(host_info["ram_total_mib"], "ram_total_mib")
    elif "ram_gb" in host_info and host_info["ram_gb"] is not None:
        ram_total_mib = _req_nonneg_num(host_info["ram_gb"], "ram_gb") * 1024.0
    elif "ram_gib" in host_info and host_info["ram_gib"] is not None:
        ram_total_mib = _req_nonneg_num(host_info["ram_gib"], "ram_gib") * 1024.0
    else:
        ram_total_mib = 0.0

    ram_available_mib = _opt_nonneg_num(host_info.get("ram_available_mib"), "ram_available_mib")
    if ram_available_mib is None and host_info.get("ram_available_gb") is not None:
        ram_available_mib = _req_nonneg_num(host_info["ram_available_gb"], "ram_available_gb") * 1024.0

    if "vram_total_mib" in host_info and host_info["vram_total_mib"] is not None:
        vram_total_mib = _req_nonneg_num(host_info["vram_total_mib"], "vram_total_mib")
    elif "vram_gb" in host_info and host_info["vram_gb"] is not None:
        vram_total_mib = _req_nonneg_num(host_info["vram_gb"], "vram_gb") * 1024.0
    elif "vram_gib" in host_info and host_info["vram_gib"] is not None:
        vram_total_mib = _req_nonneg_num(host_info["vram_gib"], "vram_gib") * 1024.0
    else:
        vram_total_mib = 0.0

    vram_available_mib = _opt_nonneg_num(host_info.get("vram_available_mib"), "vram_available_mib")
    commit_limit_mib = _opt_nonneg_num(host_info.get("commit_limit_mib"), "commit_limit_mib")
    commit_available_mib = _opt_nonneg_num(host_info.get("commit_available_mib"), "commit_available_mib")
    ext_ram = _req_nonneg_num(host_info.get("external_ram_reserve_mib", 0), "external_ram_reserve_mib")
    ext_vram = _req_nonneg_num(host_info.get("external_vram_reserve_mib", 0), "external_vram_reserve_mib")

    chip = str(host_info.get("chip") or "")
    gpu_name = str(host_info.get("gpu_name") or "")
    gpu_cores = _req_nonneg_int(host_info.get("gpu_cores", host_info.get("sm_count", 0)) or 0, "gpu_cores")
    perf_cores = _req_nonneg_int(host_info.get("perf_cores", 0) or 0, "perf_cores")
    eff_cores = _req_nonneg_int(host_info.get("eff_cores", 0) or 0, "eff_cores")
    physical_cores = _opt_nonneg_int(host_info.get("physical_cores"), "physical_cores")
    logical_cores = _opt_nonneg_int(host_info.get("logical_cores"), "logical_cores")
    raw_hybrid = host_info.get("is_hybrid")
    if raw_hybrid is not None and not isinstance(raw_hybrid, bool):
        raise ValueError(f"is_hybrid must be bool or None, got {raw_hybrid!r}")
    is_hybrid: bool | None = raw_hybrid

    if "sm_major" in host_info and host_info["sm_major"] is not None:
        sm_major = _req_nonneg_int(host_info["sm_major"], "sm_major")
        sm_minor = _req_nonneg_int(host_info.get("sm_minor", 0) or 0, "sm_minor")
    elif host_info.get("sm") is not None:
        sm_major, sm_minor = _parse_sm(host_info["sm"])
    else:
        sm_major, sm_minor = 0, 0

    ram_gib = ram_total_mib / 1024.0
    parsed_apple = _parse_apple_chip_strict(chip, ram_gb=ram_gib, perf_cores=perf_cores, gpu_cores=gpu_cores)
    apple_gen = _req_nonneg_int(host_info.get("apple_gen", parsed_apple["gen"]) or 0, "apple_gen")
    apple_tier = str(host_info.get("apple_tier") or (parsed_apple["tier"] if apple_gen > 0 else ""))
    gpu_family = str(host_info.get("gpu_family") or (parsed_apple["gpu_family"] if apple_gen > 0 else ""))

    is_windows = bool(host_info.get("is_windows", plat == "windows"))
    is_wddm = bool(host_info.get("is_wddm", is_windows and backend in ("cuda", "hip", "sycl")))

    raw_topo = host_info.get("topology")
    if raw_topo:
        topology = str(raw_topo)
    elif backend == "metal":
        topology = "apple_uma"
    elif backend == "cpu":
        topology = "cpu_only"
    elif backend == "cuda" and (
        (sm_major, sm_minor) == (12, 1)
        or _gpu_fit.is_dgx_spark_card({"name": gpu_name, "cc": f"{sm_major}.{sm_minor}"})
    ):
        topology = "cuda_uma"
    else:
        topology = "discrete_gpu"

    if topology == "apple_uma":
        ws_raw = host_info.get("metal_working_set_mib")
        if ws_raw is not None and _req_nonneg_num(ws_raw, "metal_working_set_mib") > 0:
            metal_working_set_mib = float(ws_raw)
        elif ram_gib > 0.0:
            metal_working_set_mib = float(_default_metal_working_set_mib(ram_gib))
        else:
            metal_working_set_mib = 0.0
        if vram_total_mib <= 0.0:
            vram_total_mib = metal_working_set_mib
    else:
        metal_working_set_mib = _req_nonneg_num(host_info.get("metal_working_set_mib", 0) or 0, "metal_working_set_mib")

    if topology == "cuda_uma":
        vram_total_mib = max(vram_total_mib, ram_total_mib)

    return {
        "platform": plat,
        "arch": str(host_info.get("arch") or ("arm64" if plat == "darwin" else "x86_64")),
        "backend": backend,
        "topology": topology,
        "chip": chip,
        "apple_gen": apple_gen,
        "apple_tier": apple_tier,
        "gpu_family": gpu_family,
        "gpu_name": gpu_name,
        "gpu_cores": gpu_cores,
        "sm_major": sm_major,
        "sm_minor": sm_minor,
        "is_wddm": is_wddm,
        "is_windows": is_windows,
        "ram_total_mib": int(round(ram_total_mib)),
        "ram_available_mib": int(round(ram_available_mib)) if ram_available_mib is not None else None,
        "vram_total_mib": int(round(vram_total_mib)),
        "vram_available_mib": int(round(vram_available_mib)) if vram_available_mib is not None else None,
        "metal_working_set_mib": int(round(metal_working_set_mib)),
        "commit_limit_mib": int(round(commit_limit_mib)) if commit_limit_mib is not None else None,
        "commit_available_mib": int(round(commit_available_mib)) if commit_available_mib is not None else None,
        "external_ram_reserve_mib": int(round(ext_ram)),
        "external_vram_reserve_mib": int(round(ext_vram)),
        "perf_cores": perf_cores,
        "eff_cores": eff_cores,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "is_hybrid": is_hybrid,
        "autotune_disabled": bool(host_info.get("autotune_disabled", False)),
    }


def _kv_row_bytes(kv_fmt: str, kv_heads: int, head_dim: int, v_head_dim: int) -> int:
    if kv_heads <= 0 or head_dim <= 0 or v_head_dim <= 0:
        return 0
    if kv_fmt == "fp16":
        return kv_heads * (head_dim + v_head_dim) * 2
    if kv_fmt in ("q8_0", "int8"):
        k_blk = (head_dim + 31) // 32
        v_blk = (v_head_dim + 31) // 32
        return kv_heads * ((head_dim + k_blk * 2) + (v_head_dim + v_blk * 2))
    if kv_fmt in ("nvfp4", "q4_0"):
        k_blk = (head_dim + 31) // 32
        v_blk = (v_head_dim + 31) // 32
        return kv_heads * (k_blk * 18 + v_blk * 18)
    if kv_fmt == "k8v4":
        k_blk = (head_dim + 31) // 32
        v_blk = (v_head_dim + 31) // 32
        return kv_heads * ((head_dim + k_blk * 2) + v_blk * 18)
    if kv_fmt == "int8k":
        k_blk = (head_dim + 31) // 32
        return kv_heads * ((head_dim + k_blk * 2) + v_head_dim * 2)
    if kv_fmt == "fp8":
        return kv_heads * (head_dim + v_head_dim)
    return kv_heads * (head_dim + v_head_dim) * 2


def _best_kv_decision(
    model: Mapping[str, Any],
    backend: str,
    sm: tuple[int, int],
    prefer: str,
    *,
    matched_whitelist: bool = True,
) -> dict[str, Any]:
    """Delegate auto KV format selection to the shared precision_guard kernel (Invariant B1)."""
    return _precision_guard.resolve_auto_kv(
        model,
        backend=backend,
        sm=sm,
        prefer_kv=prefer,
        matched_whitelist=matched_whitelist,
        nvfp4_kv_supported=bool(model["nvfp4_kv_supported"]),
        q8_kv_supported=bool(model["q8_kv_supported"]),
    )


def _best_kv(
    model: Mapping[str, Any],
    backend: str,
    sm: tuple[int, int],
    prefer: str,
    *,
    matched_whitelist: bool = True,
) -> str:
    return str(_best_kv_decision(model, backend, sm, prefer, matched_whitelist=matched_whitelist)["kv"])


def _validate_explicit_kv(kv_ovr: str, model: Mapping[str, Any], backend: str, sm: tuple[int, int]) -> None:
    """Validate an explicit ``--kv`` override against engine.cpp architecture & backend rules."""
    arch = str(model["arch"])
    if kv_ovr == "fp16":
        return
    if kv_ovr == "q8_0":
        if not model["q8_kv_supported"]:
            raise ValueError(f"--kv q8_0 is not supported for arch={arch!r} with current head geometry")
        return
    if kv_ovr == "q4_0":
        if not model["q4_kv_supported"]:
            raise ValueError(f"--kv q4_0 is not supported for arch={arch!r} with current head geometry")
        return
    if kv_ovr == "k8v4":
        if arch != "qwen4exp" or backend not in ("cuda", "hip", "metal"):
            raise ValueError(f"--kv k8v4 requires arch='qwen4exp' on cuda/hip/metal (got arch={arch!r}, backend={backend!r})")
        return
    if kv_ovr == "nvfp4":
        if not (
            backend in ("metal", "cuda")
            and model["nvfp4_kv_supported"]
            and (backend == "metal" or sm == (0, 0) or sm >= (8, 0))
        ):
            raise ValueError(f"--kv nvfp4 is not supported for backend={backend!r}, arch={arch!r}, sm={sm}")
        return
    if kv_ovr in ("int8", "int8k"):
        if arch not in INT8_KV_ARCHES:
            raise ValueError(f"--kv {kv_ovr} is supported only for gemma4 (got arch={arch!r})")
        return
    if kv_ovr == "fp8":
        if arch not in FP8_KV_ARCHES:
            raise ValueError(f"--kv fp8 is supported only for Inkling 2 (got arch={arch!r})")
        return
    raise ValueError(f"unsupported explicit --kv format {kv_ovr!r}")


def _default_basinkv_pool_mib(ram_gib: float) -> int:
    if ram_gib <= 18.5:
        return 384
    if ram_gib <= 25.0:
        return 512
    if ram_gib <= 48.0:
        return 768
    return 1024


def _tier_spec(
    tier_id: str,
    *,
    tier_label: str | None = None,
    matched_whitelist: bool = False,
    ctx: int = 32768,
    parallel: int = 2,
    max_active_decode: int | None = None,
    decode_quantum: int = 8,
    kv: str = "q8_0",
    kv_whole: bool = False,
    kv_block_cache: bool = False,
    snap_dtype: str | None = None,
    ple_mode: str | None = None,
    prompt_batch: int | None = None,
    conv: int = 1024,
    sp: int = 512,
    min_free: int = 2560,
    swap_adaptive: bool = False,
    radix_prefix: bool = True,
    draft_vocab: bool = False,
    conv_disk_mib: int = 0,
    park_checkpoints: int = 0,
    dflash2_concurrent: bool = False,
    lossless: bool = True,
    effective_linger_mode: str = "linger-batch2",
    kv_guard_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "tier_id": tier_id,
        "tier_label": tier_id if tier_label is None else tier_label,
        "matched_whitelist": matched_whitelist,
        "ctx": ctx,
        "parallel": parallel,
        "max_active_decode": parallel if max_active_decode is None else max_active_decode,
        "decode_quantum": decode_quantum,
        "kv": kv,
        "kv_whole": kv_whole,
        "kv_block_cache": kv_block_cache,
        "snap_dtype": snap_dtype,
        "ple_mode": ple_mode,
        "prompt_batch": prompt_batch,
        "conv": conv,
        "sp": sp,
        "min_free": min_free,
        "swap_adaptive": swap_adaptive,
        "radix_prefix": radix_prefix,
        "draft_vocab": draft_vocab,
        "conv_disk_mib": conv_disk_mib,
        "park_checkpoints": park_checkpoints,
        "dflash2_concurrent": dflash2_concurrent,
        "lossless": lossless,
        "effective_linger_mode": effective_linger_mode,
        "kv_guard_reason": kv_guard_reason,
    }


def _select_hardware_tier(
    model: Mapping[str, Any],
    host: Mapping[str, Any],
    *,
    all_weights_resident: bool,
) -> dict[str, Any]:
    """Match one of the 10 hardware-verified whitelist tiers, or return a conservative unmeasured fallback."""
    backend = host["backend"]
    topology = host["topology"]
    ram_mib = float(host["ram_total_mib"])
    vram_mib = float(host["vram_total_mib"])
    ram_gib = ram_mib / 1024.0
    vram_gib = vram_mib / 1024.0
    gen = int(host["apple_gen"])
    tier = str(host["apple_tier"])
    cores = int(host["gpu_cores"])
    sm = (int(host["sm_major"]), int(host["sm_minor"]))
    gpu_low = str(host["gpu_name"]).lower()
    is_win = bool(host["is_windows"])
    is_wddm = bool(host["is_wddm"])
    autotune_off = bool(host["autotune_disabled"])
    is_qwen4 = (model["arch"] == "qwen4exp")
    ple_ok = bool(model["ple_direct_supported"])
    ple_direct = "direct" if ple_ok else None
    ple_mmap = "mmap" if ple_ok else None

    def _pick_kv(eff_sm: tuple[int, int], prefer: str, *, whitelist: bool = True) -> tuple[str, str | None]:
        dec = _best_kv_decision(model, backend, eff_sm, prefer, matched_whitelist=whitelist)
        return str(dec["kv"]), dec.get("reason")

    def _auto_snap(eff_sm: tuple[int, int] | None = None, *, want_compact: bool = True, resident: bool | None = None) -> str | None:
        return _precision_guard.resolve_auto_snap_dtype(
            arch=model["arch"],
            backend=backend,
            sm=sm if eff_sm is None else eff_sm,
            ram_gib=ram_gib,
            vram_gib=vram_gib,
            all_weights_resident=all_weights_resident if resident is None else resident,
            want_compact=want_compact,
        )["snap_dtype"]

    auto_draft_vocab = bool(
        _precision_guard.resolve_auto_draft_vocab(
            arch=model["arch"],
            topology=topology,
            vram_gib=vram_gib,
            ram_gib=ram_gib,
            all_weights_resident=all_weights_resident,
            draft_enabled=bool(model["has_mtp"] or (not model["header_parsed"] and is_qwen4)),
        )["enabled"]
    )

    # ---- Apple Silicon Metal (5 verified whitelist tiers + 4 conservative fallbacks) ----
    if backend == "metal" and topology == "apple_uma":
        wl_id = _precision_guard.match_apple_silicon_whitelist_tier(gen, tier, ram_gib, cores)
        # 1. apple9-m4-16g (base M4 only; excludes M4 Pro 16-core)
        if wl_id == "apple9-m4-16g":
            kv_pick, kv_reason = _pick_kv(sm, "nvfp4", whitelist=True)
            return _tier_spec(
                "apple9-m4-16g", tier_label="<=18GB", matched_whitelist=True,
                ctx=24576, kv=kv_pick, kv_guard_reason=kv_reason, snap_dtype=_auto_snap(),
                ple_mode=ple_direct, prompt_batch=256, conv=512, sp=512,
                min_free=_default_min_free_mib(ram_mib), swap_adaptive=True, draft_vocab=auto_draft_vocab,
                conv_disk_mib=512, park_checkpoints=2, effective_linger_mode="linger-compact-batch2",
            )
        # 2. apple10-m5-16g
        if wl_id == "apple10-m5-16g":
            kv_pick, kv_reason = _pick_kv(sm, "nvfp4", whitelist=True)
            return _tier_spec(
                "apple10-m5-16g", tier_label="<=18GB", matched_whitelist=True,
                ctx=24576, kv=kv_pick, kv_guard_reason=kv_reason, snap_dtype=_auto_snap(),
                ple_mode=ple_direct, prompt_batch=256 if autotune_off else 512, conv=512, sp=512,
                min_free=_default_min_free_mib(ram_mib), swap_adaptive=True, draft_vocab=auto_draft_vocab,
                conv_disk_mib=512, park_checkpoints=2, effective_linger_mode="linger-compact-batch2",
            )
        # 3. apple9-m3-24g (base M3 only; excludes M3 Pro 24G)
        if wl_id == "apple9-m3-24g":
            kv_pick, kv_reason = _pick_kv(sm, "nvfp4", whitelist=True)
            return _tier_spec(
                "apple9-m3-24g", tier_label="24-36GB", matched_whitelist=True,
                ctx=32768, kv=kv_pick, kv_guard_reason=kv_reason, snap_dtype=_auto_snap(),
                ple_mode=ple_direct, prompt_batch=256, conv=1024, sp=512,
                min_free=_default_min_free_mib(ram_mib), swap_adaptive=True, draft_vocab=auto_draft_vocab,
                conv_disk_mib=512, park_checkpoints=2, effective_linger_mode="linger-batch2",
            )
        # 4. apple10-pro-64g
        if wl_id == "apple10-pro-64g":
            kv_pick, kv_reason = _pick_kv(sm, "q8_0", whitelist=True)
            return _tier_spec(
                "apple10-pro-64g", tier_label="48-95GB", matched_whitelist=True,
                ctx=65536, parallel=4, kv=kv_pick, kv_guard_reason=kv_reason,
                ple_mode=ple_mmap, conv=2048, sp=2048, dflash2_concurrent=True,
                effective_linger_mode="linger-lossless-batch4",
            )
        # 5. apple10-ultra-96g+ (excludes M5 Max 128G 48-core)
        if wl_id == "apple10-ultra-96g+":
            kv_pick, kv_reason = _pick_kv(sm, "q8_0", whitelist=True)
            return _tier_spec(
                "apple10-ultra-96g+", tier_label=">=96GB", matched_whitelist=True,
                ctx=131072, parallel=8, decode_quantum=16, kv=kv_pick, kv_guard_reason=kv_reason,
                ple_mode=ple_mmap, conv=8192, sp=8192, dflash2_concurrent=True,
                effective_linger_mode="linger-flagship-batch8",
            )

        # Unmeasured Apple Silicon fallbacks (zero extrapolation: NEVER auto-enable --kv nvfp4)
        if ram_gib <= 18.5:
            kv_pick, kv_reason = _pick_kv(sm, "nvfp4", whitelist=False)
            return _tier_spec(
                "apple-uma-fallback-le18g", tier_label="<=18GB",
                ctx=24576, kv=kv_pick, kv_guard_reason=kv_reason, snap_dtype=_auto_snap(),
                ple_mode=ple_direct, prompt_batch=512 if (not autotune_off and gen >= 5) else 256,
                conv=512, sp=512, min_free=_default_min_free_mib(ram_mib) if ram_mib > 0 else 1024,
                swap_adaptive=True, draft_vocab=auto_draft_vocab, conv_disk_mib=512, park_checkpoints=2,
                effective_linger_mode="linger-compact-batch2",
            )
        if ram_gib < 48.0:
            pb_mid = (512 if (not autotune_off and gen >= 5) else 256) if ram_gib < 32.0 else None
            kv_pick, kv_reason = _pick_kv(sm, "nvfp4", whitelist=False)
            return _tier_spec(
                "apple-uma-fallback-19to47g", tier_label="24-36GB",
                ctx=32768, kv=kv_pick, kv_guard_reason=kv_reason, snap_dtype=_auto_snap(),
                ple_mode=(ple_direct if ram_gib < 32.0 else ple_mmap), prompt_batch=pb_mid,
                conv=1024, sp=512, min_free=_default_min_free_mib(ram_mib),
                swap_adaptive=(ram_gib <= 24.0), draft_vocab=auto_draft_vocab,
                conv_disk_mib=512 if ram_gib <= 24.0 else 0, park_checkpoints=2 if ram_gib <= 24.0 else 0,
                effective_linger_mode="linger-batch2",
            )
        if ram_gib < 96.0:
            kv_pick, kv_reason = _pick_kv(sm, "q8_0", whitelist=False)
            return _tier_spec(
                "apple-uma-fallback-48to95g", tier_label="48-95GB",
                ctx=32768, kv=kv_pick, kv_guard_reason=kv_reason,
                ple_mode=ple_mmap, conv=2048, sp=1024, effective_linger_mode="linger-lossless-batch2",
            )
        kv_pick, kv_reason = _pick_kv(sm, "q8_0", whitelist=False)
        return _tier_spec(
            "apple-uma-fallback-ge96g", tier_label=">=96GB",
            ctx=65536, parallel=4, kv=kv_pick, kv_guard_reason=kv_reason,
            ple_mode=ple_mmap, conv=4096, sp=4096, effective_linger_mode="linger-lossless-batch4",
        )

    # ---- CUDA (5 verified whitelist tiers + conservative UMA / discrete fallbacks) ----
    if backend == "cuda":
        # 6. sm120-8g-wddm-32g
        if (
            (is_win or is_wddm)
            and (sm == (12, 0) or (sm == (0, 0) and bool(_RTX_5050_5060_RE.search(gpu_low))))
            and 7.0 <= vram_gib <= 10.0
            and ram_gib >= 28.0
        ):
            kv_pick, kv_reason = _pick_kv((12, 0), "nvfp4", whitelist=True)
            return _tier_spec(
                "sm120-8g-wddm-32g", matched_whitelist=True,
                ctx=32768, kv=kv_pick, kv_guard_reason=kv_reason,
                kv_block_cache=is_qwen4, snap_dtype=_auto_snap((12, 0)), ple_mode=ple_direct,
                conv=1024, sp=512, draft_vocab=auto_draft_vocab,
            )
        # 7. sm89-16g-wddm-32g
        if (
            (is_win or is_wddm)
            and (sm == (8, 9) or (sm == (0, 0) and bool(_RTX_4060_4080_RE.search(gpu_low))))
            and 14.0 <= vram_gib <= 18.0
            and ram_gib >= 28.0
        ):
            kv_pick, kv_reason = _pick_kv((8, 9), "nvfp4", whitelist=True)
            return _tier_spec(
                "sm89-16g-wddm-32g", matched_whitelist=True,
                ctx=32768, kv=kv_pick, kv_guard_reason=kv_reason,
                kv_block_cache=bool(is_qwen4 and not all_weights_resident),
                snap_dtype=_auto_snap((8, 9)), ple_mode=ple_direct, conv=1024, sp=1024,
                draft_vocab=auto_draft_vocab,
            )
        # 8. sm89-24g-linux-resident / sm89-24g-linux-partial (positive whitelist: >=100 SM or explicit RTX 4090/4090D)
        if (
            not is_win
            and not is_wddm
            and (sm == (8, 9) or (sm == (0, 0) and bool(_RTX_4090_RE.search(gpu_low))))
            and 20.0 <= vram_gib <= 28.0
            and (cores >= 100 or (cores == 0 and bool(_RTX_4090_RE.search(gpu_low))))
        ):
            ple_24g = ple_direct if ram_gib < 48.0 else ple_mmap
            kv_pick, kv_reason = _pick_kv((8, 9), "nvfp4", whitelist=True)
            if all_weights_resident:
                return _tier_spec(
                    "sm89-24g-linux-resident", matched_whitelist=True,
                    ctx=65536, parallel=4, kv=kv_pick, kv_guard_reason=kv_reason,
                    ple_mode=ple_24g, conv=2048, sp=1024, dflash2_concurrent=True,
                    effective_linger_mode="linger-lossless-batch4",
                )
            return _tier_spec(
                "sm89-24g-linux-partial", matched_whitelist=True,
                ctx=65536, kv=kv_pick, kv_guard_reason=kv_reason,
                kv_block_cache=is_qwen4, snap_dtype=_auto_snap((8, 9)), ple_mode=ple_24g, conv=2048, sp=1024,
            )
        # 9. sm120-96g-linux
        if (
            not is_win
            and not is_wddm
            and (sm == (12, 0) or (sm == (0, 0) and ("pro 6000" in gpu_low or "blackwell" in gpu_low)))
            and vram_gib >= 80.0
        ):
            kv_pick, kv_reason = _pick_kv((12, 0), "q8_0", whitelist=True)
            return _tier_spec(
                "sm120-96g-linux", matched_whitelist=True,
                ctx=131072, parallel=8, decode_quantum=16, kv=kv_pick, kv_guard_reason=kv_reason,
                ple_mode=ple_mmap, conv=8192, sp=8192, dflash2_concurrent=True,
                effective_linger_mode="linger-flagship-batch8",
            )
        # 10. sm121-gb10-128g-uma (strict SM 12.1 / GB10 check; excludes non-GB10 UMA e.g. GH200 sm_90)
        if (
            not is_win
            and not is_wddm
            and (
                sm == (12, 1)
                or (sm == (0, 0) and _gpu_fit.is_dgx_spark_card({"name": host["gpu_name"], "cc": "0.0"}))
            )
            and vram_gib >= 100.0
            and ram_gib >= 100.0
        ):
            kv_pick, kv_reason = _pick_kv((12, 1), "q8_0", whitelist=True)
            return _tier_spec(
                "sm121-gb10-128g-uma", matched_whitelist=True,
                ctx=131072, parallel=8, decode_quantum=16, kv=kv_pick, kv_guard_reason=kv_reason,
                ple_mode=ple_mmap, conv=8192, sp=8192, dflash2_concurrent=True,
                effective_linger_mode="linger-flagship-batch8",
            )

        # Unmeasured CUDA UMA fallback (zero extrapolation: NEVER auto-enable --kv nvfp4)
        if topology == "cuda_uma":
            pool_gib = max(vram_gib, ram_gib)
            if pool_gib < 64.0:
                band, ctx, par, conv, sp = "lt64g", 32768, 2, 2048, 1024
            elif pool_gib < 100.0:
                band, ctx, par, conv, sp = "64to99g", 65536, 4, 4096, 2048
            else:
                band, ctx, par, conv, sp = "ge100g", 65536, 4, 4096, 2048
            kv_pick, kv_reason = _pick_kv(sm, "q8_0", whitelist=False)
            return _tier_spec(
                f"cuda-uma-fallback-{band}", ctx=ctx, parallel=par,
                kv=kv_pick, kv_guard_reason=kv_reason, ple_mode=ple_mmap, conv=conv, sp=sp,
                effective_linger_mode="linger-lossless-batch4" if par >= 4 else "linger-batch2",
            )

        # Unmeasured CUDA discrete fallback (zero extrapolation: ALWAYS q8_0, NEVER auto --kv nvfp4)
        if vram_gib < 10.0:
            band, ctx, par, conv, sp = "le10g", 16384, 2, 512, 512
            bc, snap, ple_m = is_qwen4, _auto_snap(sm), ple_direct
        elif vram_gib < 20.0:
            band, ctx, par, conv, sp = "10to20g", 32768, 2, 1024, 512
            bc = bool(is_qwen4 and not all_weights_resident)
            snap, ple_m = _auto_snap(sm), (ple_direct if ram_gib < 48.0 else ple_mmap)
        elif vram_gib < 48.0:
            band, ctx, par, conv, sp = "20to48g", 32768, 2, 2048, 1024
            bc = bool(is_qwen4 and not all_weights_resident)
            snap = _auto_snap(sm, want_compact=not all_weights_resident)
            ple_m = ple_direct if ram_gib < 48.0 else ple_mmap
        else:
            band, ctx, par, conv, sp = "ge48g", 65536, 4, 4096, 2048
            bc, snap, ple_m = False, None, ple_mmap
        kv_pick, kv_reason = _pick_kv(sm, "q8_0", whitelist=False)
        return _tier_spec(
            f"cuda-discrete-fallback-{band}", ctx=ctx, parallel=par,
            kv=kv_pick, kv_guard_reason=kv_reason, kv_block_cache=bc, snap_dtype=snap,
            ple_mode=ple_m, conv=conv, sp=sp, draft_vocab=auto_draft_vocab,
            effective_linger_mode="linger-lossless-batch4" if par >= 4 else "linger-batch2",
        )

    # ---- ROCm / HIP conservative fallback (never --metal-* or --kv nvfp4) ----
    if backend == "hip":
        if vram_gib < 16.0:
            band, ctx, par, conv, sp = "le16g", 16384, 2, 1024, 512
        elif vram_gib < 48.0:
            band, ctx, par, conv, sp = "16to48g", 32768, 2, 2048, 1024
        else:
            band, ctx, par, conv, sp = "ge48g", 65536, 4, 4096, 2048
        kv_pick, kv_reason = _pick_kv((0, 0), "q8_0", whitelist=False)
        return _tier_spec(
            f"rocm-fallback-{band}", ctx=ctx, parallel=par,
            kv=kv_pick, kv_guard_reason=kv_reason,
            kv_block_cache=bool(is_qwen4 and not all_weights_resident),
            snap_dtype=_auto_snap((0, 0), want_compact=not all_weights_resident),
            ple_mode=(ple_direct if ram_gib < 48.0 else ple_mmap), conv=conv, sp=sp,
            draft_vocab=auto_draft_vocab,
            effective_linger_mode="linger-lossless-batch4" if par >= 4 else "linger-batch2",
        )

    # ---- SYCL conservative fallback (never --metal-* or --kv nvfp4) ----
    if backend == "sycl":
        band = "le16g" if vram_gib < 16.0 else "gt16g"
        kv_pick, kv_reason = _pick_kv((0, 0), "q8_0", whitelist=False)
        return _tier_spec(
            f"sycl-fallback-{band}", ctx=16384 if vram_gib < 16.0 else 32768,
            kv=kv_pick, kv_guard_reason=kv_reason, snap_dtype=_auto_snap((0, 0)),
            ple_mode=ple_direct, conv=1024, sp=512, draft_vocab=auto_draft_vocab,
        )

    # ---- CPU-only fallback ----
    kv_pick, kv_reason = _pick_kv((0, 0), "q8_0", whitelist=False)
    return _tier_spec(
        "cpu-fallback", ctx=16384, parallel=0, max_active_decode=0,
        kv=kv_pick, kv_guard_reason=kv_reason, ple_mode=ple_direct,
        conv=512, sp=512, min_free=_default_min_free_mib(ram_mib),
        radix_prefix=False, effective_linger_mode="linger",
    )


def _min_startup_dict(
    *,
    vram: float = 0.0,
    ram: float = 0.0,
    uma: float = 0.0,
    commit_limit: float = 0.0,
) -> dict[str, int]:
    return {
        "vram": int(math.ceil(max(0.0, vram))),
        "ram": int(math.ceil(max(0.0, ram))),
        "uma": int(math.ceil(max(0.0, uma))),
        "commit_limit": int(math.ceil(max(0.0, commit_limit))),
    }


def _ple_ram_bounds(model: Mapping[str, Any], ple_mib: float, mode_str: str | None) -> tuple[float, float]:
    """Return ``(ple_min_mib, ple_target_mib)`` accounting for ``--ple-direct`` vs lazy clean ``--ple-mmap`` pages."""
    if not model["has_ple"] or ple_mib <= 0.0:
        return (0.0, 0.0)
    if mode_str == "direct":
        return (0.0, 0.0)
    return (min(ple_mib, 512.0), ple_mib)


def _calc_vram_reserve_mib(host: Mapping[str, Any], topology: str, vram_reserve_ovr: int | None) -> float:
    """Compute effective discrete VRAM safety reserve (aligned with cuda_hw_topo.hpp WDDM/Linux floor)."""
    if topology != "discrete_gpu":
        return float(vram_reserve_ovr) if vram_reserve_ovr is not None else 0.0
    if host["is_wddm"]:
        base = 512.0 if host["vram_available_mib"] is not None else 768.0
        return max(base, float(vram_reserve_ovr)) if vram_reserve_ovr is not None else base
    base = max(256.0, min(768.0, float(host["vram_total_mib"]) / 32.0))
    return float(vram_reserve_ovr) if vram_reserve_ovr is not None else base


def _admit_result(
    *,
    admission: str,
    bottleneck_pool: str,
    offload_mode: str,
    min_startup_dict: dict[str, int],
    primary_min_mib_int: int,
    target_total_mib: float,
    memory_bytes: int,
    host_ram_bytes: int,
    load_need_mib_int: int,
    load_free_mib: float,
    vram_budget_mib: float,
    ram_budget_mib: float,
    ple_mode: str | None,
    ple_min_mib: float,
    ple_target_mib: float,
    ram_experts_mib: int | None = None,
) -> dict[str, Any]:
    return {
        "admission": admission,
        "bottleneck_pool": bottleneck_pool,
        "offload_mode": offload_mode,
        "min_startup_dict": min_startup_dict,
        "primary_min_mib_int": primary_min_mib_int,
        "target_total_mib": target_total_mib,
        "memory_bytes": memory_bytes,
        "host_ram_bytes": host_ram_bytes,
        "load_need_mib_int": load_need_mib_int,
        "load_free_mib": load_free_mib,
        "vram_budget_mib": vram_budget_mib,
        "ram_budget_mib": ram_budget_mib,
        "ple_mode": ple_mode,
        "ple_min_mib": ple_min_mib,
        "ple_target_mib": ple_target_mib,
        "ram_experts_mib": ram_experts_mib,
    }


def _admit_precheck(
    model: Mapping[str, Any],
    host: Mapping[str, Any],
    mem: Mapping[str, float],
    *,
    error_code: str,
    ple_mode: str | None,
    reasons: list[str],
) -> dict[str, Any]:
    """Structural non-memory hard RED pre-check (missing shards, unsupported arch, or CUDA SM < 7.5)."""
    topology = host["topology"]
    sm = (int(host["sm_major"]), int(host["sm_minor"]))
    ple_min_mib, ple_target_mib = _ple_ram_bounds(model, mem["ple_mib"], ple_mode)
    if error_code == "missing_shards":
        reasons.append(f"model split is incomplete; missing shard(s): {', '.join(model['missing_shards'])}")
    elif error_code == "unsupported_arch":
        reasons.append(model["reason"] or f"unsupported model architecture '{model['arch']}'")
    else:
        reasons.append(f"CUDA GPU compute capability sm_{sm[0]}{sm[1]} is below minimum supported sm_75")

    base_vram_min = (
        mem["dense_non_ple_mib"] + mem["min_working_expert_vram_mib"] + mem["kv_vram_min_mib"]
        + mem["recurrent_min_mib"] + mem["aux_vram_mib"] + mem["runtime_vram_mib"] + mem["vram_reserve_mib"]
    )
    base_ram_min = (
        ple_min_mib + mem["kv_ram_min_mib"] + mem["aux_ram_mib"] + mem["runtime_ram_mib"]
        + (256.0 if model["is_moe"] else 0.0)
    )
    base_target_union = (
        mem["dense_non_ple_mib"] + mem["expert_mib"] + ple_target_mib + mem["kv_vram_peak_mib"] + mem["kv_ram_peak_mib"]
        + mem["recurrent_peak_mib"] + mem["aux_vram_mib"] + mem["aux_ram_mib"] + mem["runtime_vram_mib"]
        + mem["runtime_ram_mib"] + mem["vram_reserve_mib"]
    )
    if topology == "discrete_gpu":
        min_startup_dict = _min_startup_dict(
            vram=base_vram_min, ram=base_ram_min,
            commit_limit=(base_vram_min + base_ram_min) if host["is_windows"] else 0.0,
        )
        primary_min_mib_int = min_startup_dict["vram"]
        vram_target_est = (
            mem["dense_non_ple_mib"] + mem["expert_mib"] + mem["kv_vram_peak_mib"] + mem["recurrent_peak_mib"]
            + mem["aux_vram_mib"] + mem["runtime_vram_mib"] + mem["vram_reserve_mib"]
        )
        memory_bytes = int(math.ceil(vram_target_est)) * MIB
        host_ram_bytes = int(math.ceil(ple_target_mib + mem["kv_ram_peak_mib"] + mem["aux_ram_mib"] + mem["runtime_ram_mib"])) * MIB
    elif topology == "apple_uma":
        uma_min_est = base_vram_min + ple_min_mib + mem["aux_ram_mib"] + mem["runtime_ram_mib"]
        min_startup_dict = _min_startup_dict(vram=base_vram_min, uma=uma_min_est)
        primary_min_mib_int = min_startup_dict["uma"]
        memory_bytes = int(math.ceil(base_target_union)) * MIB
        host_ram_bytes = 0
    elif topology == "cuda_uma":
        uma_min_est = base_vram_min + ple_min_mib + mem["aux_ram_mib"] + mem["runtime_ram_mib"]
        min_startup_dict = _min_startup_dict(uma=uma_min_est)
        primary_min_mib_int = min_startup_dict["uma"]
        memory_bytes = int(math.ceil(base_target_union)) * MIB
        host_ram_bytes = 0
    else:
        cpu_min_est = (
            mem["dense_non_ple_mib"] + mem["min_working_expert_vram_mib"] + mem["kv_vram_min_mib"]
            + mem["recurrent_min_mib"] + ple_min_mib + mem["aux_mib"] + mem["runtime_ram_mib"]
        )
        min_startup_dict = _min_startup_dict(ram=cpu_min_est)
        primary_min_mib_int = min_startup_dict["ram"]
        memory_bytes = int(math.ceil(base_target_union)) * MIB
        host_ram_bytes = memory_bytes

    return _admit_result(
        admission="red", bottleneck_pool="none", offload_mode="blocked",
        min_startup_dict=min_startup_dict, primary_min_mib_int=primary_min_mib_int,
        target_total_mib=base_target_union, memory_bytes=memory_bytes, host_ram_bytes=host_ram_bytes,
        load_need_mib_int=primary_min_mib_int, load_free_mib=0.0, vram_budget_mib=0.0, ram_budget_mib=0.0,
        ple_mode=ple_mode, ple_min_mib=ple_min_mib, ple_target_mib=ple_target_mib,
    )


def _admit_discrete_gpu(
    model: Mapping[str, Any],
    host: Mapping[str, Any],
    mem: Mapping[str, float],
    *,
    ple_mode: str | None,
    ple_ovr: str | None,
    reasons: list[str],
) -> dict[str, Any]:
    """Topology 1: Discrete GPU with separate VRAM pool, Host RAM pool, and optional Windows commit limit."""
    vram_total_mib = float(host["vram_total_mib"])
    ram_total_mib = float(host["ram_total_mib"])
    ext_vram_mib = float(host["external_vram_reserve_mib"])
    ext_ram_mib = float(host["external_ram_reserve_mib"])

    dense_non_ple_mib = mem["dense_non_ple_mib"]
    expert_mib = mem["expert_mib"]
    ple_mib = mem["ple_mib"]
    aux_vram_mib = mem["aux_vram_mib"]
    aux_ram_mib = mem["aux_ram_mib"]
    kv_vram_min_mib = mem["kv_vram_min_mib"]
    kv_vram_peak_mib = mem["kv_vram_peak_mib"]
    kv_ram_peak_mib = mem["kv_ram_peak_mib"]
    recurrent_min_mib = mem["recurrent_min_mib"]
    recurrent_peak_mib = mem["recurrent_peak_mib"]
    runtime_vram_mib = mem["runtime_vram_mib"]
    runtime_ram_mib = mem["runtime_ram_mib"]
    min_working_expert_vram_mib = mem["min_working_expert_vram_mib"]
    vram_reserve_mib = mem["vram_reserve_mib"]

    ple_min_mib, ple_target_mib = _ple_ram_bounds(model, ple_mib, ple_mode)
    ram_experts_mib: int | None = None

    vram_usable_total = max(0.0, vram_total_mib - ext_vram_mib)
    if host["vram_available_mib"] is not None:
        vram_avail_eff = max(0.0, float(host["vram_available_mib"]) - ext_vram_mib)
        vram_budget_mib = min(vram_usable_total, vram_avail_eff)
    else:
        vram_budget_mib = vram_usable_total

    vram_min_mib = (
        dense_non_ple_mib
        + min_working_expert_vram_mib
        + kv_vram_min_mib
        + recurrent_min_mib
        + aux_vram_mib
        + runtime_vram_mib
        + vram_reserve_mib
    )
    vram_target_mib = (
        dense_non_ple_mib
        + expert_mib
        + kv_vram_peak_mib
        + recurrent_peak_mib
        + aux_vram_mib
        + runtime_vram_mib
        + vram_reserve_mib
    )

    os_ram_reserve = 4096.0 if ram_total_mib >= 12288.0 else 2048.0
    ram_budget_total = max(0.0, ram_total_mib - os_ram_reserve - ext_ram_mib)
    if host["ram_available_mib"] is not None:
        ram_avail_eff = max(0.0, float(host["ram_available_mib"]) - 1024.0 - ext_ram_mib)
        ram_budget_mib = min(ram_budget_total, ram_avail_eff)
    else:
        ram_budget_mib = ram_budget_total

    vram_expert_room = max(
        0.0,
        vram_budget_mib
        - (dense_non_ple_mib + kv_vram_min_mib + recurrent_min_mib + aux_vram_mib + runtime_vram_mib + vram_reserve_mib),
    )
    cold_expert_mib = max(0.0, expert_mib - vram_expert_room) if model["is_moe"] else 0.0

    # Auto-promote --ple-direct on MoE when warm Host RAM footprint exceeds usable RAM budget
    if (
        model["is_moe"]
        and model["ple_direct_supported"]
        and ple_mode != "direct"
        and ple_ovr is None
        and (cold_expert_mib + ple_target_mib + kv_ram_peak_mib + aux_ram_mib + runtime_ram_mib) > ram_budget_mib
    ):
        ple_mode = "direct"
        ple_min_mib, ple_target_mib = _ple_ram_bounds(model, ple_mib, ple_mode)
        reasons.append("enabled --ple-direct to relieve host RAM pressure")

    # Elastic --ram-experts-mib ladder (None -> 5632 -> 2048 -> 0) for MoE cold experts under tight RAM
    ram_base_fixed = ple_min_mib + aux_ram_mib + runtime_ram_mib + min(kv_ram_peak_mib, 2048.0)
    ram_for_cold = ram_budget_mib - ram_base_fixed
    if model["is_moe"] and cold_expert_mib > 0.0 and cold_expert_mib > ram_for_cold:
        if ram_for_cold >= 5632.0:
            ram_experts_mib = 5632
            reasons.append("capped cold expert host RAM pool to --ram-experts-mib 5632")
        elif ram_for_cold >= 2048.0:
            ram_experts_mib = 2048
            reasons.append("capped cold expert host RAM pool to --ram-experts-mib 2048")
        elif ram_for_cold >= 512.0:
            ram_experts_mib = 0
            reasons.append("switched cold experts to SSD streaming (--ram-experts-mib 0) under tight host RAM")
        else:
            ram_experts_mib = 0

    ram_min_startup_mib = (
        ple_min_mib + mem["kv_ram_min_mib"] + aux_ram_mib + runtime_ram_mib + (256.0 if model["is_moe"] else 0.0)
    )
    ram_target_mib = cold_expert_mib + ple_target_mib + kv_ram_peak_mib + aux_ram_mib + runtime_ram_mib

    # Union total footprint across VRAM + RAM (never double-counting cold experts)
    target_total_mib = (
        dense_non_ple_mib
        + expert_mib
        + ple_target_mib
        + kv_vram_peak_mib
        + kv_ram_peak_mib
        + recurrent_peak_mib
        + aux_vram_mib
        + aux_ram_mib
        + runtime_vram_mib
        + runtime_ram_mib
        + vram_reserve_mib
    )

    commit_shortfall = False
    commit_min_mib = 0.0
    eff_commit_mib = 0.0
    if host["is_windows"]:
        ram_pool_commit = (
            float(ram_experts_mib)
            if ram_experts_mib is not None
            else min(cold_expert_mib, max(0.0, ram_for_cold))
        )
        commit_min_mib = vram_min_mib + ram_min_startup_mib + (ram_pool_commit if model["is_moe"] else 0.0)
        if host["commit_available_mib"] is not None:
            eff_commit_mib = max(0.0, float(host["commit_available_mib"]) - ext_ram_mib)
            if eff_commit_mib < commit_min_mib and model["is_moe"] and ram_experts_mib != 0:
                base_commit_min = vram_min_mib + ram_min_startup_mib
                if eff_commit_mib >= base_commit_min:
                    ram_experts_mib = 0
                    commit_min_mib = base_commit_min
                    reasons.append("reduced cold expert RAM pool to 0 to stay within Windows commit limit")
                else:
                    commit_shortfall = True
            elif eff_commit_mib < commit_min_mib:
                commit_shortfall = True

    min_startup_dict = _min_startup_dict(
        vram=vram_min_mib,
        ram=ram_min_startup_mib,
        uma=0.0,
        commit_limit=commit_min_mib if host["is_windows"] else 0.0,
    )
    primary_min_mib_int = min_startup_dict["vram"]
    memory_bytes = int(math.ceil(vram_target_mib)) * MIB
    host_ram_bytes = int(math.ceil(ram_target_mib)) * MIB

    if vram_budget_mib < vram_min_mib:
        admission = "red"
        bottleneck_pool = "vram"
        offload_mode = "blocked"
        load_need_mib_int = min_startup_dict["vram"]
        load_free_mib = vram_budget_mib
        reasons.append(
            f"insufficient GPU VRAM: need >= {vram_min_mib:.0f} MiB to start ({'dense' if model['is_dense'] else 'MoE'}), "
            f"usable VRAM is {vram_budget_mib:.0f} MiB"
        )
    elif ram_budget_mib < ram_min_startup_mib:
        admission = "red"
        bottleneck_pool = "ram"
        offload_mode = "blocked"
        load_need_mib_int = min_startup_dict["ram"]
        load_free_mib = ram_budget_mib
        reasons.append(
            f"insufficient host RAM: need >= {ram_min_startup_mib:.0f} MiB, usable RAM is {ram_budget_mib:.0f} MiB"
        )
    elif commit_shortfall:
        admission = "red"
        bottleneck_pool = "commit_limit"
        offload_mode = "blocked"
        load_need_mib_int = min_startup_dict["commit_limit"]
        load_free_mib = eff_commit_mib
        reasons.append(
            f"insufficient Windows commit limit: need >= {commit_min_mib:.0f} MiB, "
            f"available commit is {eff_commit_mib:.0f} MiB"
        )
    elif vram_budget_mib >= vram_target_mib and ram_budget_mib >= ram_target_mib:
        admission = "green"
        bottleneck_pool = "none"
        offload_mode = "full_gpu"
        load_need_mib_int = int(math.ceil(vram_target_mib))
        load_free_mib = vram_budget_mib
        reasons.append("model weights and peak multi-slot KV fit fully in GPU VRAM and host RAM")
    else:
        admission = "yellow"
        if vram_budget_mib < vram_target_mib:
            bottleneck_pool = "vram"
            load_need_mib_int = min_startup_dict["vram"]
            load_free_mib = vram_budget_mib
        else:
            bottleneck_pool = "ram"
            load_need_mib_int = min_startup_dict["ram"]
            load_free_mib = ram_budget_mib
        if model["is_dense"]:
            offload_mode = "full_gpu"
            reasons.append("dense weights fit in VRAM, but peak multi-slot KV headroom is tight")
        elif ram_experts_mib is not None or cold_expert_mib > max(0.0, ram_for_cold):
            offload_mode = "ssd_streaming"
            reasons.append("MoE cold experts stream from host RAM/SSD under partial VRAM residency")
        else:
            offload_mode = "hybrid_ram"
            reasons.append("MoE runs in GPU + host RAM hybrid residency")

    return _admit_result(
        admission=admission, bottleneck_pool=bottleneck_pool, offload_mode=offload_mode,
        min_startup_dict=min_startup_dict, primary_min_mib_int=primary_min_mib_int,
        target_total_mib=target_total_mib, memory_bytes=memory_bytes, host_ram_bytes=host_ram_bytes,
        load_need_mib_int=load_need_mib_int, load_free_mib=load_free_mib,
        vram_budget_mib=vram_budget_mib, ram_budget_mib=ram_budget_mib,
        ple_mode=ple_mode, ple_min_mib=ple_min_mib, ple_target_mib=ple_target_mib, ram_experts_mib=ram_experts_mib,
    )


def _admit_apple_uma(
    model: Mapping[str, Any],
    host: Mapping[str, Any],
    mem: Mapping[str, float],
    *,
    ple_mode: str | None,
    ple_ovr: str | None,
    reasons: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    """Topology 2: Apple Silicon unified memory (aligned with engine/src/poly/metal_balanced_budget.hpp)."""
    ram_total_mib = float(host["ram_total_mib"])
    ram_gib = ram_total_mib / 1024.0
    ext_total_mib = float(host["external_ram_reserve_mib"]) + float(host["external_vram_reserve_mib"])

    dense_non_ple_mib = mem["dense_non_ple_mib"]
    expert_mib = mem["expert_mib"]
    ple_mib = mem["ple_mib"]
    aux_vram_mib = mem["aux_vram_mib"]
    aux_ram_mib = mem["aux_ram_mib"]
    kv_vram_min_mib = mem["kv_vram_min_mib"]
    kv_vram_peak_mib = mem["kv_vram_peak_mib"]
    kv_ram_peak_mib = mem["kv_ram_peak_mib"]
    recurrent_min_mib = mem["recurrent_min_mib"]
    recurrent_peak_mib = mem["recurrent_peak_mib"]
    runtime_vram_mib = mem["runtime_vram_mib"]
    runtime_ram_mib = mem["runtime_ram_mib"]
    min_working_expert_vram_mib = mem["min_working_expert_vram_mib"]

    ple_min_mib, ple_target_mib = _ple_ram_bounds(model, ple_mib, ple_mode)

    if ram_total_mib <= 16384.0:
        host_reserve_mib = 1536.0
    elif ram_total_mib <= 24576.0:
        host_reserve_mib = max(1536.0, min(4096.0, ram_total_mib / 8.0))
    else:
        host_reserve_mib = 4096.0

    ws_mib = float(host["metal_working_set_mib"])
    if ws_mib <= 0.0 and ram_gib > 0.0:
        ws_mib = float(_default_metal_working_set_mib(ram_gib))

    if ram_total_mib <= 24576.0:
        small_cap_mib = ram_total_mib * 0.48
        uma_gpu_budget_mib = max(0.0, min(small_cap_mib, ws_mib if ws_mib > 0 else small_cap_mib) - ext_total_mib)
    else:
        uma_gpu_budget_mib = max(0.0, min(ws_mib, max(0.0, ram_total_mib - host_reserve_mib)) - ext_total_mib)

    uma_total_budget_mib = max(0.0, ram_total_mib - host_reserve_mib - ext_total_mib)

    uma_gpu_min_mib = (
        dense_non_ple_mib
        + min_working_expert_vram_mib
        + kv_vram_min_mib
        + recurrent_min_mib
        + aux_vram_mib
        + runtime_vram_mib
    )
    uma_total_min_mib = uma_gpu_min_mib + ple_min_mib + aux_ram_mib + runtime_ram_mib

    # Auto-promote --ple-direct if mmap PLE causes the minimum startup footprint to exceed unified budget
    if (
        model["is_moe"]
        and model["ple_direct_supported"]
        and ple_mode != "direct"
        and ple_ovr is None
        and uma_total_min_mib > uma_total_budget_mib
    ):
        ple_mode = "direct"
        ple_min_mib, ple_target_mib = _ple_ram_bounds(model, ple_mib, ple_mode)
        uma_total_min_mib = uma_gpu_min_mib + ple_min_mib + aux_ram_mib + runtime_ram_mib
        reasons.append("enabled --ple-direct to stay within unified memory budget")

    uma_gpu_target_mib = (
        dense_non_ple_mib
        + expert_mib
        + kv_vram_peak_mib
        + recurrent_peak_mib
        + aux_vram_mib
        + runtime_vram_mib
    )
    uma_total_target_mib = uma_gpu_target_mib + ple_target_mib + kv_ram_peak_mib + aux_ram_mib + runtime_ram_mib

    min_startup_dict = _min_startup_dict(vram=uma_gpu_min_mib, ram=0.0, uma=uma_total_min_mib, commit_limit=0.0)
    primary_min_mib_int = min_startup_dict["uma"]
    memory_bytes = int(math.ceil(uma_total_target_mib)) * MIB

    live_avail_mib = (
        max(0.0, float(host["ram_available_mib"]) - ext_total_mib)
        if host["ram_available_mib"] is not None
        else None
    )
    # On <=24 GiB macOS desktops, XNU reclaims inactive/compressed pages lazily; only fail on severe starvation (<1 GiB)
    severe_live_starvation = (
        live_avail_mib is not None
        and (
            (ram_total_mib <= 24576.0 and live_avail_mib < min(uma_total_min_mib, 1024.0))
            or (ram_total_mib > 24576.0 and live_avail_mib < uma_total_min_mib)
        )
    )
    if live_avail_mib is not None and live_avail_mib < uma_total_min_mib and not severe_live_starvation:
        warnings.append(
            f"macOS live free RAM is low ({live_avail_mib:.0f} MiB); startup relies on XNU reclaiming inactive/compressed pages"
        )

    if uma_gpu_budget_mib < uma_gpu_min_mib or uma_total_budget_mib < uma_total_min_mib or severe_live_starvation:
        admission = "red"
        bottleneck_pool = "uma"
        offload_mode = "blocked"
        if uma_gpu_budget_mib < uma_gpu_min_mib:
            # L4: Compare Metal GPU working-set floor against Metal GPU budget in the same pool.
            load_need_mib_int = min_startup_dict["vram"]
            load_free_mib = uma_gpu_budget_mib
        elif severe_live_starvation and live_avail_mib is not None:
            load_need_mib_int = min_startup_dict["uma"]
            load_free_mib = live_avail_mib
        else:
            load_need_mib_int = min_startup_dict["uma"]
            load_free_mib = uma_total_budget_mib
        reasons.append(
            f"insufficient Apple unified memory: need >= {load_need_mib_int} MiB ({'dense' if model['is_dense'] else 'MoE'}), "
            f"usable Metal budget is {load_free_mib:.0f} MiB"
        )
    elif (
        uma_gpu_budget_mib >= uma_gpu_target_mib
        and uma_total_budget_mib >= uma_total_target_mib
        and (live_avail_mib is None or ram_total_mib <= 24576.0 or live_avail_mib >= uma_total_target_mib)
    ):
        admission = "green"
        bottleneck_pool = "none"
        offload_mode = "full_gpu"
        load_need_mib_int = int(math.ceil(uma_total_target_mib))
        load_free_mib = min(uma_gpu_budget_mib, uma_total_budget_mib)
        reasons.append("model weights and peak multi-slot KV fit comfortably in Apple unified memory")
    else:
        admission = "yellow"
        bottleneck_pool = "uma"
        load_need_mib_int = min_startup_dict["uma"]
        load_free_mib = uma_total_budget_mib
        if model["is_dense"]:
            offload_mode = "full_gpu"
            reasons.append("dense weights fit in Metal working set, but peak multi-slot KV is tight")
        else:
            offload_mode = "ssd_streaming"
            reasons.append("MoE runs with bounded Metal working set and SSD streaming for cold experts")

    return _admit_result(
        admission=admission, bottleneck_pool=bottleneck_pool, offload_mode=offload_mode,
        min_startup_dict=min_startup_dict, primary_min_mib_int=primary_min_mib_int,
        target_total_mib=uma_total_target_mib, memory_bytes=memory_bytes, host_ram_bytes=0,
        load_need_mib_int=load_need_mib_int, load_free_mib=load_free_mib,
        vram_budget_mib=uma_gpu_budget_mib, ram_budget_mib=uma_total_budget_mib,
        ple_mode=ple_mode, ple_min_mib=ple_min_mib, ple_target_mib=ple_target_mib,
    )


def _admit_cuda_uma(
    model: Mapping[str, Any],
    host: Mapping[str, Any],
    mem: Mapping[str, float],
    *,
    ple_mode: str | None,
    reasons: list[str],
) -> dict[str, Any]:
    """Topology 3: Linux CUDA UMA (e.g. DGX Spark GB10 128 GiB), aligned with cuda_uma_effective_free_bytes."""
    pool_total_mib = float(max(float(host["vram_total_mib"]), float(host["ram_total_mib"])))
    os_reserve_mib = 8192.0
    ext_total_mib = float(host["external_ram_reserve_mib"]) + float(host["external_vram_reserve_mib"])

    avail_cands = [float(x) for x in (host["vram_available_mib"], host["ram_available_mib"]) if x is not None]
    if avail_cands:
        eff_free_mib = min(pool_total_mib, max(avail_cands))
        pool_budget_mib = max(0.0, min(pool_total_mib - os_reserve_mib, eff_free_mib) - ext_total_mib)
    else:
        pool_budget_mib = max(0.0, pool_total_mib - os_reserve_mib - ext_total_mib)

    ple_min_mib, ple_target_mib = _ple_ram_bounds(model, mem["ple_mib"], ple_mode)
    cuda_uma_min_mib = (
        mem["dense_non_ple_mib"]
        + mem["min_working_expert_vram_mib"]
        + mem["kv_vram_min_mib"]
        + mem["recurrent_min_mib"]
        + ple_min_mib
        + mem["aux_vram_mib"]
        + mem["aux_ram_mib"]
        + mem["runtime_vram_mib"]
        + mem["runtime_ram_mib"]
    )
    target_total_mib = (
        mem["dense_non_ple_mib"]
        + mem["expert_mib"]
        + mem["kv_vram_peak_mib"]
        + mem["kv_ram_peak_mib"]
        + mem["recurrent_peak_mib"]
        + ple_target_mib
        + mem["aux_vram_mib"]
        + mem["aux_ram_mib"]
        + mem["runtime_vram_mib"]
        + mem["runtime_ram_mib"]
    )
    min_startup_dict = _min_startup_dict(vram=0.0, ram=0.0, uma=cuda_uma_min_mib, commit_limit=0.0)
    primary_min_mib_int = min_startup_dict["uma"]
    memory_bytes = int(math.ceil(target_total_mib)) * MIB

    if pool_budget_mib < cuda_uma_min_mib:
        admission = "red"
        bottleneck_pool = "uma"
        offload_mode = "blocked"
        load_need_mib_int = min_startup_dict["uma"]
        reasons.append(
            f"insufficient CUDA unified memory: need >= {cuda_uma_min_mib:.0f} MiB, usable pool is {pool_budget_mib:.0f} MiB"
        )
    elif pool_budget_mib >= target_total_mib:
        admission = "green"
        bottleneck_pool = "none"
        offload_mode = "full_gpu"
        load_need_mib_int = int(math.ceil(target_total_mib))
        reasons.append("model weights and peak multi-slot KV fit fully in CUDA unified memory")
    else:
        admission = "yellow"
        bottleneck_pool = "uma"
        load_need_mib_int = min_startup_dict["uma"]
        offload_mode = "full_gpu" if model["is_dense"] else "ssd_streaming"
        reasons.append("model fits in CUDA unified memory with degraded headroom")

    return _admit_result(
        admission=admission, bottleneck_pool=bottleneck_pool, offload_mode=offload_mode,
        min_startup_dict=min_startup_dict, primary_min_mib_int=primary_min_mib_int,
        target_total_mib=target_total_mib, memory_bytes=memory_bytes, host_ram_bytes=0,
        load_need_mib_int=load_need_mib_int, load_free_mib=pool_budget_mib,
        vram_budget_mib=pool_budget_mib, ram_budget_mib=pool_budget_mib,
        ple_mode=ple_mode, ple_min_mib=ple_min_mib, ple_target_mib=ple_target_mib,
    )


def _admit_cpu_only(
    model: Mapping[str, Any],
    host: Mapping[str, Any],
    mem: Mapping[str, float],
    *,
    ple_mode: str | None,
    reasons: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    """Topology 4: CPU-only single RAM pool; runnable is always yellow (never green without GPU acceleration)."""
    ram_total_mib = float(host["ram_total_mib"])
    os_reserve_mib = 4096.0 if ram_total_mib >= 24576.0 else 2048.0
    ext_total_mib = float(host["external_ram_reserve_mib"]) + float(host["external_vram_reserve_mib"])
    ram_budget_mib = max(0.0, ram_total_mib - os_reserve_mib - ext_total_mib)
    if host["ram_available_mib"] is not None:
        ram_budget_mib = min(ram_budget_mib, max(0.0, float(host["ram_available_mib"]) - ext_total_mib))

    ple_min_mib, ple_target_mib = _ple_ram_bounds(model, mem["ple_mib"], ple_mode)
    cpu_min_mib = (
        mem["dense_non_ple_mib"]
        + mem["min_working_expert_vram_mib"]
        + mem["kv_vram_min_mib"]
        + mem["recurrent_min_mib"]
        + ple_min_mib
        + mem["aux_mib"]
        + mem["runtime_ram_mib"]
    )
    target_total_mib = (
        mem["dense_non_ple_mib"]
        + mem["expert_mib"]
        + mem["kv_vram_peak_mib"]
        + mem["kv_ram_peak_mib"]
        + mem["recurrent_peak_mib"]
        + ple_target_mib
        + mem["aux_mib"]
        + mem["runtime_ram_mib"]
    )
    min_startup_dict = _min_startup_dict(vram=0.0, ram=cpu_min_mib, uma=0.0, commit_limit=0.0)
    primary_min_mib_int = min_startup_dict["ram"]
    memory_bytes = int(math.ceil(target_total_mib)) * MIB

    if ram_budget_mib < cpu_min_mib:
        admission = "red"
        bottleneck_pool = "ram"
        offload_mode = "blocked"
        reasons.append(
            f"insufficient RAM for CPU-only execution: need >= {cpu_min_mib:.0f} MiB, usable RAM is {ram_budget_mib:.0f} MiB"
        )
    else:
        admission = "yellow"
        bottleneck_pool = "none"
        offload_mode = "cpu_only"
        reasons.append("no supported GPU detected; running in CPU-only mode (degraded performance)")
        warnings.append("CPU-only fallback: no GPU acceleration available")

    return _admit_result(
        admission=admission, bottleneck_pool=bottleneck_pool, offload_mode=offload_mode,
        min_startup_dict=min_startup_dict, primary_min_mib_int=primary_min_mib_int,
        target_total_mib=target_total_mib, memory_bytes=memory_bytes, host_ram_bytes=memory_bytes,
        load_need_mib_int=min_startup_dict["ram"], load_free_mib=ram_budget_mib,
        vram_budget_mib=0.0, ram_budget_mib=ram_budget_mib,
        ple_mode=ple_mode, ple_min_mib=ple_min_mib, ple_target_mib=ple_target_mib,
    )


def plan_linger_profile(
    model_info: Mapping[str, Any],
    host_info: Mapping[str, Any],
    *,
    mode: str = "linger",
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure, deterministic Linger launch-profile and three-tier admission planner.

    Performs zero disk I/O, reads zero environment variables, and never mutates input mappings.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"unsupported mode {mode!r} (expected one of {', '.join(VALID_MODES)})")

    model = _normalize_model_input(model_info)
    host = _normalize_host_input(host_info)
    ovr = dict(overrides) if overrides is not None else {}

    # Validate overrides up front
    ctx_ovr = _opt_pos_int(ovr.get("context"), "context")
    batch_ovr = _opt_nonneg_int(ovr.get("batch"), "batch")
    conv_ovr = _opt_nonneg_int(ovr.get("conv_cache_mib"), "conv_cache_mib")
    sp_ovr = _opt_nonneg_int(ovr.get("shared_prefix_mib"), "shared_prefix_mib")
    pb_ovr = _opt_pos_int(ovr.get("prompt_batch"), "prompt_batch")
    win_ovr = _opt_pos_int(ovr.get("window"), "window")
    stage_mib_ovr = _opt_pos_int(ovr.get("stage_mib"), "stage_mib")
    vram_reserve_ovr = _opt_nonneg_int(ovr.get("vram_reserve_mib"), "vram_reserve_mib")
    if vram_reserve_ovr is not None and vram_reserve_ovr < 256:
        raise ValueError(f"vram_reserve_mib must be >= 256, got {vram_reserve_ovr}")
    stage_fit_ovr = ovr.get("stage_fit")
    if stage_fit_ovr is not None and not isinstance(stage_fit_ovr, bool):
        raise ValueError(f"stage_fit must be bool or None, got {stage_fit_ovr!r}")
    if stage_mib_ovr is not None and stage_fit_ovr is True:
        raise ValueError("--stage-mib and --stage-fit are mutually exclusive")
    moe_agg_ovr = ovr.get("moe_agg")
    if moe_agg_ovr is not None and not isinstance(moe_agg_ovr, bool):
        raise ValueError(f"moe_agg must be bool or None, got {moe_agg_ovr!r}")

    prefill_bias_max = _opt_nonneg_int(ovr.get("prefill_bias_max"), "prefill_bias_max")
    if prefill_bias_max is None:
        prefill_bias_max = 2048
    elif prefill_bias_max < 32 or prefill_bias_max > 4096:
        raise ValueError(f"prefill_bias_max must be between 32 and 4096, got {prefill_bias_max}")

    reasoning_budget = _opt_nonneg_int(ovr.get("reasoning_budget"), "reasoning_budget")
    if reasoning_budget is None:
        reasoning_budget = 0

    effort_position = str(ovr.get("effort_position") or "start").strip().lower()
    if effort_position not in VALID_EFFORT_POSITIONS:
        raise ValueError(f"effort_position must be 'start' or 'end', got {effort_position!r}")
    if effort_position == "end" and model["arch"] == "qwen4exp":
        raise ValueError("effort_position 'end' is not supported for qwen4exp; use 'start'")

    kv_ovr = _normalize_kv(ovr.get("kv"))
    kv_whole_ovr = bool(ovr.get("kv_whole", False))
    force_basinkv = bool(ovr.get("basinkv", False))
    disable_basinkv = bool(ovr.get("no_basinkv", False))
    use_qsa = bool(ovr.get("use_qsa", True))
    if ovr.get("no_qsa"):
        use_qsa = False

    snap_ovr = ovr.get("snap_dtype")
    if snap_ovr is not None:
        snap_ovr = str(snap_ovr).strip().lower()
        if snap_ovr not in VALID_SNAP_DTYPES:
            raise ValueError(f"snap_dtype must be one of {', '.join(VALID_SNAP_DTYPES)}, got {snap_ovr!r}")

    ple_ovr = ovr.get("ple_mode")
    if ple_ovr is not None:
        ple_ovr = str(ple_ovr).strip().lower()
        if ple_ovr not in VALID_PLE_MODES:
            raise ValueError(f"ple_mode must be 'direct' or 'mmap', got {ple_ovr!r}")

    force_lossless = bool(ovr.get("lossless", False))
    force_fast = bool(ovr.get("force_fast", False))
    radix_ovr = ovr.get("radix_prefix")
    if radix_ovr is not None and not isinstance(radix_ovr, bool):
        raise ValueError(f"radix_prefix must be bool or None, got {radix_ovr!r}")
    swap_adaptive_ovr = ovr.get("swap_adaptive")
    if swap_adaptive_ovr is not None and not isinstance(swap_adaptive_ovr, bool):
        raise ValueError(f"swap_adaptive must be bool or None, got {swap_adaptive_ovr!r}")
    if ovr.get("no_swap_adaptive"):
        swap_adaptive_ovr = False
    draft_vocab_ovr = ovr.get("draft_vocab")
    if draft_vocab_ovr is not None and not isinstance(draft_vocab_ovr, bool):
        raise ValueError(f"draft_vocab must be bool or None, got {draft_vocab_ovr!r}")
    threads_ovr = _opt_pos_int(ovr.get("threads"), "threads")

    dflash2_path = str(ovr.get("dflash2") or "").strip() or None
    draft_vocab_file = str(ovr.get("draft_vocab_file") or "").strip() or None
    expert_profile = str(ovr.get("expert_profile") or "").strip() or None
    cache_dir = str(ovr.get("cache_dir") or "").strip() or None
    prefix_dir = str(ovr.get("prefix_dir") or "").strip() or None
    pin_dir = str(ovr.get("pin_dir") or "").strip() or None
    vision_cpu = bool(ovr.get("vision_cpu", False))
    trace_events = bool(ovr.get("trace", False))
    extra_args = [str(a) for a in (ovr.get("extra_args") or ())]

    # Apply any override external reserves onto host copy
    if "external_ram_reserve_mib" in ovr and ovr["external_ram_reserve_mib"] is not None:
        host["external_ram_reserve_mib"] = _req_nonneg_int(ovr["external_ram_reserve_mib"], "external_ram_reserve_mib")
    if "external_vram_reserve_mib" in ovr and ovr["external_vram_reserve_mib"] is not None:
        host["external_vram_reserve_mib"] = _req_nonneg_int(ovr["external_vram_reserve_mib"], "external_vram_reserve_mib")

    # Compute raw model sizes (MiB)
    dense_non_ple_mib = model["dense_non_ple_bytes"] / float(MIB)
    expert_mib = model["expert_bytes"] / float(MIB)
    ple_mib = model["ple_bytes"] / float(MIB)
    dflash2_mib = model["dflash2_bytes"] / float(MIB)
    mmproj_mib = model["mmproj_bytes"] / float(MIB)
    aux_mib = model["aux_bytes"] / float(MIB)
    aux_vram_mib = dflash2_mib + (0.0 if vision_cpu else mmproj_mib)
    aux_ram_mib = mmproj_mib if vision_cpu else 0.0

    backend = host["backend"]
    topology = host["topology"]
    ram_total_mib = float(host["ram_total_mib"])
    vram_total_mib = float(host["vram_total_mib"])
    ext_ram_mib = float(host["external_ram_reserve_mib"])
    ext_vram_mib = float(host["external_vram_reserve_mib"])
    ram_gib = ram_total_mib / 1024.0
    sm = (int(host["sm_major"]), int(host["sm_minor"]))

    # Preliminary full-residency estimate (L3: includes reserve + runtime + 2 GiB KV/working headroom)
    prelim_vram_room = max(0.0, vram_total_mib - ext_vram_mib)
    if host["vram_available_mib"] is not None and topology == "discrete_gpu":
        prelim_vram_room = min(prelim_vram_room, max(0.0, float(host["vram_available_mib"]) - ext_vram_mib))
    prelim_vram_reserve = _calc_vram_reserve_mib(host, topology, vram_reserve_ovr)
    if topology == "cpu_only":
        prelim_runtime_vram = 0.0
    elif topology == "discrete_gpu":
        prelim_runtime_vram = 512.0 if vram_total_mib <= 10240.0 else 768.0
    elif topology == "apple_uma":
        prelim_runtime_vram = 512.0 if ram_total_mib <= 25600.0 else 1024.0
    else:
        prelim_runtime_vram = 1024.0
    prelim_need_mib = dense_non_ple_mib + expert_mib + aux_vram_mib + prelim_vram_reserve + prelim_runtime_vram + 2048.0
    all_weights_resident = (prelim_vram_room >= prelim_need_mib) if vram_total_mib > 0 else False

    tier_cfg = _select_hardware_tier(model, host, all_weights_resident=all_weights_resident)
    tier_id = tier_cfg["tier_id"]
    tier_label = tier_cfg["tier_label"]
    matched_whitelist = bool(tier_cfg["matched_whitelist"])

    reasons: list[str] = []
    warnings: list[str] = []
    precision_guard_warnings: list[str] = []
    if matched_whitelist:
        reasons.append(f"matched hardware-verified whitelist tier '{tier_id}'")
    else:
        reasons.append(f"using conservative fallback tier '{tier_id}' (unmeasured hardware; zero extrapolation)")
        warnings.append(f"unmeasured hardware profile '{tier_id}': using conservative lossless defaults")
    if tier_cfg.get("kv_guard_reason"):
        reasons.append(str(tier_cfg["kv_guard_reason"]))

    vram_gib = vram_total_mib / 1024.0

    def _add_reason(msg: str | None) -> None:
        if msg and msg not in reasons:
            reasons.append(msg)

    def _add_pg_warn(msg: str | None) -> None:
        if msg:
            if msg not in warnings:
                warnings.append(msg)
            if msg not in precision_guard_warnings:
                precision_guard_warnings.append(msg)

    def _plan_auto_kv(prefer: str) -> str:
        dec = _best_kv_decision(model, backend, sm, prefer, matched_whitelist=matched_whitelist)
        _add_reason(dec.get("reason"))
        return str(dec["kv"])

    def _plan_auto_snap(*, want_compact: bool = True, resident: bool | None = None) -> str | None:
        return _precision_guard.resolve_auto_snap_dtype(
            arch=model["arch"],
            backend=backend,
            sm=sm,
            ram_gib=ram_gib,
            vram_gib=vram_gib,
            all_weights_resident=all_weights_resident if resident is None else resident,
            want_compact=want_compact,
        )["snap_dtype"]

    # Resolve mode-specific parameters from tier defaults + explicit overrides
    solo_requested = (batch_ovr is not None and batch_ovr <= 1)
    ctx = int(tier_cfg["ctx"])
    parallel = int(tier_cfg["parallel"])
    max_active_decode = int(tier_cfg["max_active_decode"])
    decode_quantum = int(tier_cfg["decode_quantum"])
    kv_fmt = str(tier_cfg["kv"])
    kv_whole = bool(tier_cfg["kv_whole"])
    kv_block_cache = bool(tier_cfg["kv_block_cache"])
    snap_dtype = tier_cfg["snap_dtype"]
    ple_mode = tier_cfg["ple_mode"]
    prompt_batch = tier_cfg["prompt_batch"]
    conv_mib = int(tier_cfg["conv"])
    sp_mib = int(tier_cfg["sp"])
    min_free_mib = int(tier_cfg["min_free"])
    swap_adaptive = bool(tier_cfg["swap_adaptive"])
    radix_prefix = bool(tier_cfg["radix_prefix"])
    draft_vocab_on = bool(tier_cfg["draft_vocab"])
    conv_disk_mib = int(tier_cfg["conv_disk_mib"])
    park_checkpoints = int(tier_cfg["park_checkpoints"])
    effective_mode = str(tier_cfg["effective_linger_mode"])

    is_qwen4 = (model["arch"] == "qwen4exp")
    is_muse = (model["arch"] == "muse-glimmer")

    if mode == "linger":
        if solo_requested:
            effective_mode = "linger"
            parallel = 0
            max_active_decode = 0
            decode_quantum = 8
            if ram_gib <= 18.5 and conv_ovr is None:
                conv_mib = 1024
            # Solo short-context (<32K) on <48 GiB Apple Silicon prefers Q8_0 unless user forces nvfp4/basinkv
            eff_ctx_check = ctx_ovr if ctx_ovr is not None else ctx
            if backend == "metal" and ram_gib < 48.0 and eff_ctx_check < 32768 and kv_ovr is None and not force_basinkv:
                kv_fmt = _plan_auto_kv("q8_0")
        elif batch_ovr is not None:
            parallel = batch_ovr
            max_active_decode = min(parallel, 2) if (backend == "metal" and ram_gib < 48.0) else parallel
    elif mode == "linger-batch2":
        ctx = 32768
        if solo_requested:
            effective_mode = "linger"
            parallel = 0
            max_active_decode = 0
        else:
            effective_mode = "linger-lossless-batch2" if (backend == "metal" and ram_gib >= 48.0) else "linger-batch2"
            parallel = batch_ovr if batch_ovr is not None else 2
            max_active_decode = min(parallel, 2) if (backend == "metal" and ram_gib < 48.0) else parallel
        decode_quantum = 8
        conv_mib = 1024
        sp_mib = 1024 if (backend == "metal" and ram_gib >= 48.0) else 512
        if backend == "metal" and ram_gib >= 48.0:
            kv_fmt = _plan_auto_kv("q8_0")
        else:
            kv_fmt = _plan_auto_kv("nvfp4" if backend in ("metal", "cuda") else "q8_0")
        radix_prefix = True
        swap_adaptive = (backend == "metal" and ram_gib <= 24.0)
        snap_dtype = _plan_auto_snap(want_compact=(backend != "metal" or ram_gib < 48.0))
    elif mode == "multi":
        effective_mode = "multi"
        ctx = 32768
        if solo_requested:
            parallel = 0
            max_active_decode = 0
        else:
            parallel = batch_ovr if batch_ovr is not None else 2
            max_active_decode = min(parallel, 2) if (backend == "metal" and ram_gib < 48.0) else parallel
        decode_quantum = 8
        conv_mib = 1024
        sp_mib = 512
        if backend == "metal" and ram_gib >= 48.0:
            kv_fmt = _plan_auto_kv("q8_0")
        else:
            kv_fmt = _plan_auto_kv("nvfp4" if backend in ("metal", "cuda") else "q8_0")
        radix_prefix = True
        swap_adaptive = False
        snap_dtype = _plan_auto_snap(want_compact=(backend != "metal" or ram_gib < 48.0))
    else:
        # single | single-lossless
        effective_mode = mode
        ctx = 16384
        parallel = 0
        max_active_decode = 0
        decode_quantum = 8
        conv_mib = 1024
        sp_mib = 512
        eff_ctx_check = ctx_ovr if ctx_ovr is not None else ctx
        if backend in ("metal", "cuda") and ram_gib < 48.0 and eff_ctx_check >= 32768:
            kv_fmt = _plan_auto_kv("nvfp4")
        else:
            kv_fmt = _plan_auto_kv("q8_0")
        radix_prefix = False
        swap_adaptive = False
        conv_disk_mib = 0
        park_checkpoints = 0
        kv_block_cache = False
        snap_dtype = _plan_auto_snap(want_compact=(backend == "metal" and ram_gib <= 24.0))

    if ctx_ovr is not None:
        ctx = ctx_ovr
    if conv_ovr is not None:
        conv_mib = conv_ovr
    if sp_ovr is not None:
        sp_mib = sp_ovr
    if pb_ovr is not None:
        prompt_batch = pb_ovr
    if ple_ovr is not None:
        ple_mode = ple_ovr if model["ple_direct_supported"] else None
    if snap_ovr is not None:
        snap_res = _precision_guard.resolve_auto_snap_dtype(
            arch=model["arch"],
            backend=backend,
            sm=sm,
            ram_gib=ram_gib,
            vram_gib=vram_gib,
            all_weights_resident=all_weights_resident,
            explicit_snap_dtype=snap_ovr,
        )
        snap_dtype = snap_res["snap_dtype"]
        for w in snap_res["warnings"]:
            _add_pg_warn(w)
    if radix_ovr is not None:
        radix_prefix = radix_ovr
    if swap_adaptive_ovr is not None:
        swap_adaptive = swap_adaptive_ovr
    has_draft_vocab_cap = any(
        tok == "--draft-vocab" or tok.startswith("--draft-vocab=") for tok in extra_args
    )
    no_draft_extra = ("--no-draft" in extra_args)
    draft_active_for_vocab = (not no_draft_extra) and (
        bool(dflash2_path) or bool(model["has_mtp"]) or (not model["header_parsed"] and is_qwen4)
    )
    dv_dec = _precision_guard.resolve_auto_draft_vocab(
        arch=model["arch"],
        topology=topology,
        vram_gib=vram_gib,
        ram_gib=ram_gib,
        all_weights_resident=all_weights_resident,
        draft_enabled=draft_active_for_vocab,
        has_draft_vocab_cap=has_draft_vocab_cap,
        explicit_draft_vocab=draft_vocab_ovr,
    )
    draft_vocab_on = bool(dv_dec["enabled"])
    if draft_vocab_on and dv_dec.get("reason"):
        _add_reason(str(dv_dec["reason"]))

    has_extra_threads = any(
        tok == "--threads" or tok.startswith("--threads=") for tok in extra_args
    )
    if threads_ovr is not None:
        threads_val: int | None = threads_ovr
    elif has_extra_threads:
        threads_val = None
    else:
        threads_val = _precision_guard.resolve_default_cpu_threads(
            physical_cores=host["physical_cores"],
            logical_cores=host["logical_cores"],
            perf_cores=host["perf_cores"] or None,
            eff_cores=host["eff_cores"] or None,
            is_hybrid=host["is_hybrid"],
        )

    # Lossless default across ALL tiers; lossy partial-cache opts require explicit --force-fast
    lossless = True
    if force_fast and not force_lossless and mode != "single-lossless":
        lossless = False

    # KV format / BasinKV overrides (H3: aligned with engine/src/poly/engine.cpp:6083-6155)
    basinkv_active = False
    basinkv_pool_mib: int | None = None
    basinkv_hot_quant: str | None = None
    if kv_ovr == "basinkv" or (force_basinkv and not disable_basinkv):
        if backend not in ("cuda", "hip", "metal"):
            warnings.append(f"BasinKV requires CUDA, HIP, or Metal backend (got '{backend}'); keeping --kv {kv_fmt}")
        elif model["arch"] not in BASINKV_ARCHES:
            warnings.append(f"BasinKV is not supported for architecture '{model['arch']}'; keeping --kv {kv_fmt}")
        elif model["arch"] in INKLING_ARCHES and bool(dflash2_path):
            warnings.append(f"BasinKV cannot be combined with --dflash2 on '{model['arch']}'; keeping --kv {kv_fmt}")
        else:
            basinkv_active = True
            kv_fmt = "basinkv"
            basinkv_pool_mib = (
                _default_basinkv_pool_mib(ram_gib if ram_gib > 0 else 16.0)
                if (backend in ("cuda", "metal") and model["arch"] not in INKLING_ARCHES)
                else None
            )
            basinkv_hot_quant = (
                "q8_0"
                if (model["arch"] not in INKLING_ARCHES and model["arch"] != "nemochonk")
                else None
            )
            kv_whole = False
            kv_block_cache = False
            if is_qwen4 and snap_ovr is None:
                snap_dtype = _plan_auto_snap(want_compact=True, resident=False)
    elif kv_ovr is not None:
        _validate_explicit_kv(kv_ovr, model, backend, sm)
        kv_res = _precision_guard.resolve_auto_kv(model, backend=backend, sm=sm, explicit_kv=kv_ovr)
        kv_fmt = str(kv_res["kv"])
        for w in kv_res["warnings"]:
            _add_pg_warn(w)
    elif disable_basinkv:
        kv_fmt = _plan_auto_kv("q8_0")

    if kv_whole_ovr and not basinkv_active:
        kv_whole = True
        kv_block_cache = False

    # Enforce strict snap_dtype suppression when both caches and batch speculation are off
    if snap_ovr is None and snap_dtype is not None:
        if not is_qwen4:
            snap_dtype = None
        elif conv_mib == 0 and sp_mib == 0 and parallel == 0 and not basinkv_active:
            snap_dtype = None

    # H3: Strict --kv-block-cache guard aligned with engine.cpp & cli_options.cpp
    if kv_block_cache:
        block_cache_ok = (
            is_qwen4
            and not kv_whole
            and not basinkv_active
            and (
                (backend in ("cuda", "hip") and kv_fmt in ("fp16", "q8_0", "q4_0", "k8v4", "nvfp4"))
                or (backend == "metal" and kv_fmt in ("fp16", "q8_0", "nvfp4"))
            )
        )
        if not block_cache_ok:
            kv_block_cache = False

    # Only allow --swap-adaptive on Metal
    if backend != "metal":
        swap_adaptive = False

    # Drafting policy: --dflash2 does NOT force solo; only explicit --batch 0/1 makes it solo!
    if dflash2_path:
        drafting: str | None = "dflash2"
        if parallel > 0 and not tier_cfg["dflash2_concurrent"]:
            warnings.append(
                f"concurrent --dflash2 with parallel={parallel} is not verified on tier '{tier_id}'; "
                "keeping requested multi-slot concurrency (pass --batch 1 for solo)"
            )
    elif model["has_mtp"]:
        drafting = "mtp"
    else:
        drafting = None

    # ---- Memory estimation (KV + recurrent + overhead) ----
    eff_slots = max(1, parallel) if parallel > 0 else 1
    attn_layers = int(model["attention_layers"] or 0)
    swa_layers = int(model["swa_layers"] or 0)
    gdn_layers = int(model["gdn_layers"] or 0)
    kv_heads = int(model["kv_heads"] or 0)
    head_dim = int(model["head_dim"] or 0)
    v_head_dim = int(model["v_head_dim"] or head_dim)

    eff_kv_for_size = "q8_0" if basinkv_active else kv_fmt
    row_b = _kv_row_bytes(eff_kv_for_size, kv_heads, head_dim, v_head_dim)
    swa_win_rows = min(ctx, (int(model["sliding_window"] or 4096)) + int(prompt_batch or 1024))

    kv_ram_min_mib = 0.0
    if basinkv_active:
        hot_rows = min(ctx, 2048)
        kv_vram_min_mib = (attn_layers * row_b * min(hot_rows, 2048)) / float(MIB)
        kv_vram_peak_mib = (attn_layers * row_b * hot_rows * eff_slots) / float(MIB)
        kv_ram_peak_mib = float(basinkv_pool_mib or 512) + float(conv_mib) + float(sp_mib)
    elif kv_block_cache:
        # Bounded GPU block cache (~4096 4-cell blocks = 16384 cells max; M3: host RAM mirrors full slot KV)
        init_rows = min(ctx, 4096)
        cache_rows = min(ctx, 16384)
        kv_vram_min_mib = (attn_layers * row_b * init_rows) / float(MIB)
        kv_vram_peak_mib = (attn_layers * row_b * cache_rows) / float(MIB)
        kv_ram_min_mib = (attn_layers * row_b * ctx * eff_slots) / float(MIB)
        kv_ram_peak_mib = kv_ram_min_mib + float(conv_mib) + float(sp_mib)
    else:
        init_rows = min(ctx, 4096)
        swa_init_rows = min(swa_win_rows, 4096)
        kv_vram_min_mib = (attn_layers * row_b * init_rows + swa_layers * row_b * swa_init_rows) / float(MIB)
        kv_vram_peak_mib = (
            (attn_layers * row_b * ctx + swa_layers * row_b * swa_win_rows) * eff_slots
        ) / float(MIB)
        kv_ram_peak_mib = float(conv_mib) + float(sp_mib)

    ssm = model["ssm"]
    if gdn_layers > 0 and all(_is_int(ssm.get(k)) and int(ssm[k]) > 0 for k in ("state_size", "group_count", "time_step_rank", "inner_size")):
        st_sz = int(ssm["state_size"])
        grp = int(ssm["group_count"])
        rk = int(ssm["time_step_rank"])
        inn = int(ssm["inner_size"])
        rec_one_b = gdn_layers * (3 * (2 * grp * st_sz + inn) + rk * st_sz * st_sz) * 4
        recurrent_min_mib = rec_one_b / float(MIB)
        recurrent_peak_mib = (rec_one_b * (eff_slots + (1 if eff_slots > 1 else 0))) / float(MIB)
    else:
        recurrent_min_mib = 0.0
        recurrent_peak_mib = 0.0

    if topology == "cpu_only":
        runtime_vram_mib = 0.0
    elif topology == "discrete_gpu":
        runtime_vram_mib = 512.0 if vram_total_mib <= 10240.0 else 768.0
    elif topology == "apple_uma":
        runtime_vram_mib = 512.0 if ram_total_mib <= 25600.0 else 1024.0
    else:
        runtime_vram_mib = 1024.0
    runtime_ram_mib = 512.0

    min_working_expert_vram_mib = min(expert_mib, 512.0) if model["is_moe"] else 0.0
    vram_reserve_mib = _calc_vram_reserve_mib(host, topology, vram_reserve_ovr)
    mem_ctx = {
        "dense_non_ple_mib": dense_non_ple_mib,
        "expert_mib": expert_mib,
        "ple_mib": ple_mib,
        "aux_vram_mib": aux_vram_mib,
        "aux_ram_mib": aux_ram_mib,
        "aux_mib": aux_mib,
        "kv_vram_min_mib": kv_vram_min_mib,
        "kv_vram_peak_mib": kv_vram_peak_mib,
        "kv_ram_min_mib": kv_ram_min_mib,
        "kv_ram_peak_mib": kv_ram_peak_mib,
        "recurrent_min_mib": recurrent_min_mib,
        "recurrent_peak_mib": recurrent_peak_mib,
        "runtime_vram_mib": runtime_vram_mib,
        "runtime_ram_mib": runtime_ram_mib,
        "min_working_expert_vram_mib": min_working_expert_vram_mib,
        "vram_reserve_mib": vram_reserve_mib,
    }

    # ---- Three-color admission across 3+1 physical memory topologies ----
    error_code: str | None = None
    if not model["split_complete"]:
        error_code = "missing_shards"
    elif not model["supported"]:
        error_code = "unsupported_arch"
    elif backend == "cuda" and sm[0] > 0 and sm < (7, 5):
        error_code = "unsupported_gpu_sm"

    if error_code is not None:
        adm = _admit_precheck(model, host, mem_ctx, error_code=error_code, ple_mode=ple_mode, reasons=reasons)
    elif topology == "discrete_gpu":
        adm = _admit_discrete_gpu(model, host, mem_ctx, ple_mode=ple_mode, ple_ovr=ple_ovr, reasons=reasons)
    elif topology == "apple_uma":
        adm = _admit_apple_uma(
            model, host, mem_ctx, ple_mode=ple_mode, ple_ovr=ple_ovr, reasons=reasons, warnings=warnings
        )
    elif topology == "cuda_uma":
        adm = _admit_cuda_uma(model, host, mem_ctx, ple_mode=ple_mode, reasons=reasons)
    else:
        adm = _admit_cpu_only(model, host, mem_ctx, ple_mode=ple_mode, reasons=reasons, warnings=warnings)

    admission = str(adm["admission"])
    bottleneck_pool = str(adm["bottleneck_pool"])
    offload_mode = str(adm["offload_mode"])
    min_startup_dict = dict(adm["min_startup_dict"])
    primary_min_mib_int = int(adm["primary_min_mib_int"])
    target_total_mib = float(adm["target_total_mib"])
    memory_bytes = int(adm["memory_bytes"])
    host_ram_bytes = int(adm["host_ram_bytes"])
    load_need_mib_int = int(adm["load_need_mib_int"])
    load_free_mib = float(adm["load_free_mib"])
    vram_budget_mib = float(adm["vram_budget_mib"])
    ram_budget_mib = float(adm["ram_budget_mib"])
    ple_mode = adm["ple_mode"]
    ple_min_mib = float(adm["ple_min_mib"])
    ple_target_mib = float(adm["ple_target_mib"])
    ram_experts_mib = adm["ram_experts_mib"]

    # ---- Build strictly validated strata-poly CLI args ----
    args: list[str] = []
    if model.get("path"):
        args.extend(["--model", str(model["path"])])
    if model.get("ple_gguf") and model["ple_direct_supported"]:
        args.extend(["--ple-gguf", str(model["ple_gguf"])])
    for sh in model.get("explicit_shards") or ():
        args.extend(["--shard", str(sh)])

    if backend == "metal":
        args.extend(["--metal-optimize", "--metal-memory", "balanced"])
    elif backend == "cpu":
        args.append("--no-gpu-experts")

    if vram_reserve_ovr is not None:
        args.extend(["--vram-reserve-mib", str(vram_reserve_ovr)])

    if ple_mode == "direct" and model["ple_direct_supported"]:
        args.append("--ple-direct")
    elif ple_mode == "mmap" and model["ple_direct_supported"]:
        args.append("--ple-mmap")

    args.extend(["--conversation-cache-min-free-mib", str(min_free_mib)])

    if prompt_batch is not None:
        args.extend(["--prompt-batch", str(prompt_batch)])
    if stage_mib_ovr is not None:
        args.extend(["--stage-mib", str(stage_mib_ovr)])
    if stage_fit_ovr is True:
        args.append("--stage-fit")
    elif stage_fit_ovr is False:
        args.append("--no-stage-fit")
    if moe_agg_ovr is True:
        args.append("--moe-agg")
    elif moe_agg_ovr is False:
        args.append("--no-moe-agg")
    if win_ovr is not None:
        args.extend(["--window", str(win_ovr)])
    if expert_profile:
        args.extend(["--expert-profile", expert_profile])
    if threads_val is not None:
        args.extend(["--threads", str(threads_val)])
    if draft_vocab_on and is_qwen4:
        if draft_vocab_file:
            if Path(draft_vocab_file).is_file():
                args.extend(["--draft-vocab-file", draft_vocab_file])
            else:
                draft_vocab_on = False
                _add_pg_warn(_precision_guard.format_missing_draft_vocab_warning(draft_vocab_file))
    if dflash2_path:
        args.extend(["--dflash2", dflash2_path])

    conv_disk_dir: str | None = None
    if conv_mib > 0:
        args.extend(["--conversation-cache-mib", str(conv_mib)])
        if park_checkpoints >= 2:
            args.extend(["--park-checkpoints", str(park_checkpoints)])
        if conv_disk_mib > 0 and cache_dir:
            conv_disk_dir = str(Path(cache_dir) / "conv-disk")
            if not lossless:
                args.extend(["--checkpoint-dtype", "bf16"])
            args.extend([
                "--conversation-cache-dir", conv_disk_dir,
                "--conversation-cache-disk-mib", str(conv_disk_mib),
            ])

    args.extend(["--max-context", str(ctx)])

    if basinkv_active:
        args.extend([
            "--basinkv",
            "--basinkv-index", "sphere",
            "--basinkv-kv-quant", "wht_int4",
        ])
        if basinkv_pool_mib is not None:
            args.extend(["--basinkv-pool-mib", str(basinkv_pool_mib)])
        if basinkv_hot_quant:
            args.extend(["--basinkv-hot-quant", basinkv_hot_quant])
        if use_qsa and is_qwen4:
            args.append("--basinkv-qsa")
    else:
        if kv_whole:
            args.append("--kv-whole")
        args.extend(["--kv", kv_fmt])
        if kv_block_cache and is_qwen4 and not kv_whole:
            args.append("--kv-block-cache")

    if (
        parallel > 0
        and not dflash2_path
        and not is_muse
        and (model["has_mtp"] or (not model["header_parsed"] and model["arch"] in ("qwen4exp", "qwen35moe")))
    ):
        args.extend(["--batch-mtp", "auto"])

    if ram_experts_mib is not None and model["is_moe"]:
        args.extend(["--ram-experts-mib", str(ram_experts_mib)])

    # Opt-in fast/approximate flags ONLY when explicitly requested via --force-fast
    if not lossless and model["is_moe"] and model["arch"] in ("qwen4exp", "qwen35moe"):
        if is_qwen4:
            args.extend(["--dense-requant", "q4_k"])
        args.extend([
            "--skip-weight", "0.06",
            "--tail-renorm",
            "--cache-bias", "1.0",
            "--cache-bias-from-rank", "2",
            "--prefill-cache-bias", "1.0",
            "--prefill-cache-bias-max", str(prefill_bias_max),
            "--prefill-skip-weight", "0.04",
            "--prefill-prefetch",
        ])
        if parallel > 0:
            args.extend(["--consensus-bias", "0.8"])

    if snap_dtype and is_qwen4:
        args.extend(["--snap-dtype", snap_dtype])
    if swap_adaptive and backend == "metal":
        args.append("--swap-adaptive")
    if radix_prefix:
        args.append("--radix-prefix")
    if trace_events:
        args.append("--trace-events")
    if sp_mib > 0:
        args.extend(["--shared-prefix-mib", str(sp_mib)])
        if prefix_dir:
            args.extend(["--shared-prefix-dir", prefix_dir])
    if pin_dir:
        args.extend(["--pin-dir", pin_dir])
    if extra_args:
        args.extend(extra_args)

    admission_tier = 1 if admission == "green" else (2 if admission == "yellow" else 3)
    fits_now = (admission != "red")
    degraded = (admission == "yellow")
    memory_pressure_warning = bool(degraded or any("live free RAM" in w for w in warnings))

    target_total_int = int(math.ceil(target_total_mib))
    minimum_memory_bytes = primary_min_mib_int * MIB
    load_need_bytes = load_need_mib_int * MIB
    load_free_bytes = int(max(0, math.floor(load_free_mib))) * MIB
    minimum_unlock_bytes = 0 if (fits_now or bottleneck_pool == "none") else max(0, load_need_bytes - load_free_bytes)

    memory_breakdown_mib = {
        "dense_non_ple_mib": round(dense_non_ple_mib, 1),
        "expert_mib": round(expert_mib, 1),
        "ple_mib": round(ple_mib, 1),
        "ple_min_mib": round(ple_min_mib, 1),
        "ple_target_mib": round(ple_target_mib, 1),
        "aux_mib": round(aux_mib, 1),
        "aux_vram_mib": round(aux_vram_mib, 1),
        "aux_ram_mib": round(aux_ram_mib, 1),
        "kv_vram_min_mib": round(kv_vram_min_mib, 1),
        "kv_vram_peak_mib": round(kv_vram_peak_mib, 1),
        "kv_ram_min_mib": round(kv_ram_min_mib, 1),
        "kv_ram_peak_mib": round(kv_ram_peak_mib, 1),
        "recurrent_min_mib": round(recurrent_min_mib, 1),
        "recurrent_peak_mib": round(recurrent_peak_mib, 1),
        "runtime_overhead_vram_mib": round(runtime_vram_mib, 1),
        "runtime_overhead_ram_mib": round(runtime_ram_mib, 1),
        "vram_reserve_mib": round(vram_reserve_mib, 1),
        "primary_min_startup_mib": primary_min_mib_int,
        "target_total_mib": target_total_int,
        "vram_budget_mib": round(vram_budget_mib, 1),
        "ram_budget_mib": round(ram_budget_mib, 1),
        "external_ram_reserve_mib": int(host["external_ram_reserve_mib"]),
        "external_vram_reserve_mib": int(host["external_vram_reserve_mib"]),
    }

    strata_profile = {
        "arch": model["arch"],
        "backend": backend,
        "mode": mode,
        "effective_mode": effective_mode,
        "context": ctx,
        "max_context": ctx,
        "parallel": parallel,
        "max_active_decode": max_active_decode,
        "decode_quantum": decode_quantum,
        "kv": kv_fmt,
        "kv_whole": kv_whole,
        "kv_block_cache": kv_block_cache,
        "basinkv": basinkv_active,
        "basinkv_pool_mib": basinkv_pool_mib,
        "basinkv_qsa": bool(basinkv_active and use_qsa and is_qwen4),
        "lossless": lossless,
        "metal_memory": "balanced" if backend == "metal" else None,
        "vram_reserve_mib": vram_reserve_ovr,
        "snap_dtype": snap_dtype,
        "ple_mode": ple_mode,
        "prompt_batch": prompt_batch,
        "window": win_ovr,
        "conversation_cache_mib": conv_mib,
        "conversation_cache_disk_mib": conv_disk_mib if conv_mib > 0 else 0,
        "conversation_cache_dir": conv_disk_dir,
        "park_checkpoints": park_checkpoints if conv_mib > 0 else 0,
        "shared_prefix_mib": sp_mib,
        "shared_prefix_dir": prefix_dir if sp_mib > 0 else None,
        "min_free_mib": min_free_mib,
        "swap_adaptive": swap_adaptive,
        "radix_prefix": radix_prefix,
        "draft_vocab": draft_vocab_on,
        "threads": threads_val,
        "drafting": drafting,
        "batch_mtp": "auto" if "--batch-mtp" in args else None,
        "dflash2_concurrent": bool(tier_cfg["dflash2_concurrent"]),
        "ram_experts_mib": ram_experts_mib,
        "effort_position": effort_position,
        "reasoning_budget_tokens": reasoning_budget,
        "quant_class": model["quant_class"],
        "effective_bpw": model["effective_bpw"],
        "args": args,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "effective_mode": effective_mode,
        "tier_id": tier_id,
        "tier_label": tier_label,
        "matched_whitelist": matched_whitelist,
        "backend": backend,
        "topology": topology,
        "admission": admission,
        "admission_tier": admission_tier,
        "fits_now": fits_now,
        "degraded": degraded,
        "memory_pressure_warning": memory_pressure_warning,
        "offload_mode": offload_mode,
        "bottleneck_pool": bottleneck_pool,
        "error_code": error_code,
        "quant_class": model["quant_class"],
        "effective_bpw": model["effective_bpw"],
        "min_startup_mib": min_startup_dict,
        "memory_breakdown_mib": memory_breakdown_mib,
        "memory_bytes": memory_bytes,
        "minimum_memory_bytes": minimum_memory_bytes,
        "target_memory_bytes": target_total_int * MIB,
        "host_ram_bytes": host_ram_bytes,
        "load_need_bytes": load_need_bytes,
        "load_free_bytes": load_free_bytes,
        "minimum_unlock_bytes": minimum_unlock_bytes,
        "model": model,
        "host": host,
        "reasons": reasons,
        "warnings": warnings,
        "precision_guard_warnings": precision_guard_warnings,
        "strata_profile": strata_profile,
        "env": {},
    }


def _default_qwen4_model_summary() -> dict[str, Any]:
    return {
        "arch": "qwen4exp",
        "raw_arch": "qwen4exp",
        "display_name": "Qwen4-35B-A3B",
        "supported": True,
        "reason": "",
        "is_dense": False,
        "is_moe": True,
        "layers": 41,
        "nextn_layers": 1,
        "attention_layers": 11,
        "swa_layers": 0,
        "gdn_layers": 30,
        "heads": 16,
        "kv_heads": 2,
        "head_dim": 256,
        "v_head_dim": 256,
        "gqa_ratio": 8,
        "context_trained": 262144,
        "expert_count": 256,
        "expert_used_count": 8,
        "has_mtp": True,
        "has_ple": True,
        "ple_direct_supported": True,
        "ssm": {"state_size": 128, "group_count": 16, "time_step_rank": 32, "inner_size": 4096},
        "dense_non_ple_bytes": int(3.2 * GIB),
        "expert_bytes": int(12.5 * GIB),
        "ple_bytes": int(11.5 * GIB),
        "aux_bytes": 0,
        "split_complete": True,
        "nvfp4_kv_supported": True,
        "q8_kv_supported": True,
    }


def recommend_linger_tier(
    ram_gb: float,
    *,
    chip: str = "",
    gpu_cores: int = 0,
    model_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Single source of truth for Apple Silicon Linger tier recommendations."""
    ram_val = float(ram_gb or 0.0)
    if ram_val < 0.0 or not math.isfinite(ram_val):
        raise ValueError(f"ram_gb must be a finite non-negative number, got {ram_gb!r}")
    host_info = {
        "platform": "darwin",
        "backend": "metal",
        "topology": "apple_uma",
        "chip": str(chip or ""),
        "gpu_cores": int(gpu_cores or 0),
        "ram_total_mib": int(round(ram_val * 1024.0)),
    }
    model = model_info if model_info is not None else _default_qwen4_model_summary()
    plan = plan_linger_profile(model, host_info, mode="linger")
    sp = plan["strata_profile"]
    return {
        "tier": plan["tier_label"],
        "tier_id": plan["tier_id"],
        "matched_whitelist": plan["matched_whitelist"],
        "admission": plan["admission"],
        "mode": sp["effective_mode"],
        "context": sp["context"],
        "parallel": sp["parallel"],
        "max_active_decode": sp["max_active_decode"],
        "decode_quantum": sp["decode_quantum"],
        "kv": sp["kv"],
        "kv_whole": sp["kv_whole"],
        "basinkv_pool_mib": sp["basinkv_pool_mib"],
        "lossless": sp["lossless"],
        "snap_dtype": sp["snap_dtype"],
        "ple_mode": sp["ple_mode"],
        "prompt_batch": sp["prompt_batch"],
        "shared_prefix_mib": sp["shared_prefix_mib"],
        "conversation_cache_mib": sp["conversation_cache_mib"],
        "min_free_mib": sp["min_free_mib"],
        "swap_adaptive": sp["swap_adaptive"],
        "effort_position": sp["effort_position"],
        "reasoning_budget_tokens": sp["reasoning_budget_tokens"],
    }


def render_server_config(
    plan: Mapping[str, Any],
    *,
    exe: str | Path,
    cwd: str | Path,
    tokenizer: str | Path,
    model_name: str,
    port: int = 8080,
    log: str | Path | None = None,
    prefix_dir: str | Path | None = None,
    pin_dir: str | Path | None = None,
    api_monitor: bool = False,
    mmproj: str | Path | None = None,
    vision_exe: str | Path | None = None,
    vision_tokens: int = 1024,
    vision_cpu: bool = False,
    vision_threads: int | None = None,
    vision_fast_warmup: bool = False,
    extra_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Render a ``serve.server`` runtime JSON config directly from a planned profile."""
    sp = plan["strata_profile"]
    args = list(sp["args"])
    if extra_args:
        args.extend(str(a) for a in extra_args)

    ram_mib = int((plan.get("host") or {}).get("ram_total_mib") or 0)
    ram_gb_label = int(round(ram_mib / 1024.0)) if ram_mib > 0 else 0
    model_display = str((plan.get("model") or {}).get("display_name") or model_name)
    backend = str(plan.get("backend") or sp.get("backend") or "metal")
    hw_tag = f"{ram_gb_label}GB Mac" if backend == "metal" else str(plan.get("tier_id") or backend)

    cfg: dict[str, Any] = {
        "exe": str(exe),
        "args": args,
        "cwd": str(cwd),
        "tokenizer": str(tokenizer),
        "model_name": str(model_name),
        "display_name": f"{model_display} ({sp['effective_mode']}, {hw_tag}, Linger-Opt)",
        "arch": str(sp["arch"]),
        "effort_position": str(sp["effort_position"]),
        "reasoning_budget_tokens": int(sp["reasoning_budget_tokens"]),
        "lib_dirs": [],
        "port": int(port),
        "backend": backend,
        "open_browser": False,
    }
    if log:
        cfg["log"] = str(log)
    if int(sp["parallel"]) > 0:
        cfg["parallel"] = int(sp["parallel"])
        cfg["max_active_decode"] = int(sp["max_active_decode"])
        cfg["decode_quantum"] = int(sp["decode_quantum"])
    if int(sp["shared_prefix_mib"]) > 0:
        cfg["shared_prefix_mib"] = int(sp["shared_prefix_mib"])
        sp_dir = str(prefix_dir) if prefix_dir else sp.get("shared_prefix_dir")
        if sp_dir:
            cfg["shared_prefix_dir"] = str(sp_dir)
    if api_monitor:
        cfg["api_monitor"] = True
    if "--radix-prefix" in args:
        cfg["radix_prefix"] = True
    if sp.get("drafting") == "dflash2":
        cfg["drafting"] = "dflash2"
    if pin_dir:
        cfg["pin_dir"] = str(pin_dir)
    if mmproj:
        model_file = str((plan.get("model") or {}).get("path") or "")
        vision_cfg: dict[str, Any] = {
            "exe": str(vision_exe or ""),
            "mmproj": str(mmproj),
            "model": model_file,
            "gpu": not bool(vision_cpu),
            "max_tokens": _req_pos_int(vision_tokens, "vision_tokens"),
        }
        if vision_cpu and vision_threads:
            vision_cfg["threads"] = _req_pos_int(vision_threads, "vision_threads")
        if vision_fast_warmup and not vision_cpu:
            vision_cfg["fast_warmup"] = True
        cfg["vision"] = vision_cfg
    env_map = plan.get("env")
    if isinstance(env_map, Mapping) and env_map:
        cfg["env"] = dict(env_map)
    return cfg


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- CLI entry point

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m serve.linger_profile",
        description="Cross-platform Linger launch profile & three-tier admission planner",
    )
    p.add_argument("--model", required=True, help="Model directory or primary .gguf file path")
    p.add_argument("--mode", default="linger", choices=VALID_MODES, help="Launch mode (default: linger)")
    p.add_argument("--json", dest="emit_json", action="store_true", help="Print full plan JSON")
    p.add_argument("--emit-config-json", action="store_true", help="Print serve.server config JSON")
    p.add_argument("--emit-launcher-json", action="store_true", help="Print combined {plan, config} JSON")
    p.add_argument("--write-profile", default=None, help="Atomically write strata-profile JSON to path")
    p.add_argument("--ple-gguf", default=None, help="Standalone PLE GGUF path")
    p.add_argument("--shard", action="append", default=[], help="Additional GGUF shard path (repeatable)")
    p.add_argument("--dflash2", default=None, help="DFlash2 drafter path")
    p.add_argument("--mmproj", default=None, help="Multimodal projector GGUF path")
    p.add_argument("--vision-cpu", action="store_true", help="Run vision encoder on CPU")
    p.add_argument("--vision-tokens", type=int, default=1024, help="Max vision tokens per image")
    p.add_argument("--vision-fast-warmup", action="store_true", help="Enable vision fast warmup")
    p.add_argument("--vision-exe", default=None, help="Vision encoder executable path")
    p.add_argument("--vision-threads", type=int, default=None, help="CPU threads for --vision-cpu")
    p.add_argument("--context", type=int, default=None, help="Override max context length")
    p.add_argument("--batch", type=int, default=None, help="Override parallel slot count (0 or 1 = solo)")
    p.add_argument("--lossless", action="store_true", help="Force lossless mode")
    p.add_argument("--force-fast", action="store_true", help="Opt in to partial-cache approximation speedups")
    p.add_argument("--basinkv", dest="basinkv_flag", action="store_true", default=None, help="Enable BasinKV")
    p.add_argument("--no-basinkv", dest="basinkv_flag", action="store_false", default=None, help="Disable BasinKV/NVFP4 auto")
    p.add_argument("--no-qsa", action="store_true", help="Disable --basinkv-qsa")
    p.add_argument("--kv", default=None, help="Override KV format")
    p.add_argument("--kv-whole", action="store_true", help="Pre-allocate whole KV cache in VRAM")
    p.add_argument("--snap-dtype", default=None, help="Override --snap-dtype (f32|fp16|bf16)")
    p.add_argument("--ple-direct", dest="ple_mode", action="store_const", const="direct", default=None)
    p.add_argument("--ple-mmap", dest="ple_mode", action="store_const", const="mmap", default=None)
    p.add_argument("--prompt-batch", type=int, default=None, help="Override --prompt-batch")
    p.add_argument("--window", type=int, default=None, help="Override --window")
    p.add_argument("--stage-mib", type=int, default=None, help="Fixed staging buffer size in MiB")
    p.add_argument("--stage-fit", dest="stage_fit", action="store_true", default=None)
    p.add_argument("--no-stage-fit", dest="stage_fit", action="store_false", default=None)
    p.add_argument("--moe-agg", dest="moe_agg", action="store_true", default=None)
    p.add_argument("--no-moe-agg", dest="moe_agg", action="store_false", default=None)
    p.add_argument("--conv-cache-mib", type=int, default=None, help="Override --conversation-cache-mib")
    p.add_argument("--shared-prefix-mib", type=int, default=None, help="Override --shared-prefix-mib")
    p.add_argument("--prefill-bias-max", type=int, default=2048, help="Override --prefill-cache-bias-max")
    p.add_argument("--cache-dir", default=None, help="Cache directory for runtime artifacts")
    p.add_argument("--prefix-dir", default=None, help="Shared-prefix cache directory")
    p.add_argument("--pin-dir", default=None, help="Pinned prefix directory")
    p.add_argument("--radix-prefix", dest="radix_prefix", action="store_true", default=None)
    p.add_argument("--no-radix-prefix", dest="radix_prefix", action="store_false", default=None)
    p.add_argument("--no-swap-adaptive", action="store_true", help="Disable --swap-adaptive")
    p.add_argument("--draft-vocab", dest="draft_vocab", action="store_true", default=None)
    p.add_argument("--no-draft-vocab", dest="draft_vocab", action="store_false", default=None)
    p.add_argument("--draft-vocab-file", default=None, help="Curated draft vocab file path")
    p.add_argument("--threads", type=int, default=None, help="Override CPU expert thread count (--threads)")
    p.add_argument("--expert-profile", default=None, help="Expert profile file path")
    p.add_argument("--trace", action="store_true", help="Enable --trace-events")
    p.add_argument("--api-monitor", action="store_true", help="Enable API monitor in server config")
    p.add_argument("--effort-position", default="start", help="Server effort_position (start; end unsupported for qwen4exp)")
    p.add_argument("--reasoning-budget", type=int, default=0, help="Default reasoning_budget_tokens (0 = server auto)")
    p.add_argument("--external-ram-reserve-mib", type=int, default=0, help="External RAM reserve in MiB")
    p.add_argument("--external-vram-reserve-mib", type=int, default=0, help="External VRAM reserve in MiB")
    p.add_argument("--vram-reserve-mib", type=int, default=None, help="Explicit --vram-reserve-mib override (>= 256)")
    p.add_argument("--host-json", default=None, help="Host resource JSON file path or inline JSON object")
    p.add_argument("--backend", default=None, help="Override probed backend (metal|cuda|hip|rocm|sycl|cpu)")
    p.add_argument("--allow-stub-gguf", action="store_true", help="Allow unparsed/stub GGUF headers (e.g. dry-run)")
    p.add_argument("--allow-test-env", action="store_true", help="Honor POLYSTRATA_TEST_* environment overrides")
    p.add_argument("--exe", default="strata-poly", help="Engine executable path for rendered server config")
    p.add_argument("--cwd", default=str(_TERMINAL_ROOT), help="Working directory for rendered server config")
    p.add_argument("--tokenizer", default="", help="Tokenizer directory for rendered server config")
    p.add_argument("--model-name", default="qwen4-35b-a3b", help="Exposed model_name for rendered server config")
    p.add_argument("--port", type=int, default=8080, help="Server HTTP port")
    p.add_argument("--log", default=None, help="Engine log file path")
    p.add_argument("--extra-arg", action="append", default=[], help="Extra engine CLI argument (repeatable)")
    return p


def _load_host_json(raw: str) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("{"):
        data = json.loads(s)
    else:
        data = json.loads(Path(s).expanduser().read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("--host-json must decode to a JSON object")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    try:
        ns = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        if ns.vision_tokens <= 0:
            raise ValueError(f"--vision-tokens must be positive, got {ns.vision_tokens}")
        model_info = inspect_model_gguf(
            ns.model,
            ple_gguf=ns.ple_gguf,
            shards=ns.shard,
            dflash2_path=ns.dflash2,
            mmproj_path=ns.mmproj,
            allow_unparsed=ns.allow_stub_gguf,
        )
        if ns.host_json:
            host_info = _load_host_json(ns.host_json)
            if ns.external_ram_reserve_mib:
                host_info["external_ram_reserve_mib"] = ns.external_ram_reserve_mib
            if ns.external_vram_reserve_mib:
                host_info["external_vram_reserve_mib"] = ns.external_vram_reserve_mib
        else:
            host_info = probe_host_resources(
                backend=ns.backend,
                external_ram_reserve_mib=ns.external_ram_reserve_mib,
                external_vram_reserve_mib=ns.external_vram_reserve_mib,
                allow_test_env=ns.allow_test_env,
            )

        overrides: dict[str, Any] = {
            "context": ns.context,
            "batch": ns.batch,
            "lossless": ns.lossless,
            "force_fast": ns.force_fast,
            "basinkv": ns.basinkv_flag is True,
            "no_basinkv": ns.basinkv_flag is False,
            "no_qsa": ns.no_qsa,
            "kv": ns.kv,
            "kv_whole": ns.kv_whole,
            "snap_dtype": ns.snap_dtype,
            "ple_mode": ns.ple_mode,
            "prompt_batch": ns.prompt_batch,
            "window": ns.window,
            "stage_mib": ns.stage_mib,
            "vram_reserve_mib": ns.vram_reserve_mib,
            "stage_fit": ns.stage_fit,
            "moe_agg": ns.moe_agg,
            "conv_cache_mib": ns.conv_cache_mib,
            "shared_prefix_mib": ns.shared_prefix_mib,
            "prefill_bias_max": ns.prefill_bias_max,
            "cache_dir": ns.cache_dir,
            "prefix_dir": ns.prefix_dir,
            "pin_dir": ns.pin_dir,
            "radix_prefix": ns.radix_prefix,
            "no_swap_adaptive": ns.no_swap_adaptive,
            "draft_vocab": ns.draft_vocab,
            "draft_vocab_file": ns.draft_vocab_file,
            "threads": ns.threads,
            "expert_profile": ns.expert_profile,
            "dflash2": ns.dflash2,
            "vision_cpu": ns.vision_cpu,
            "trace": ns.trace,
            "effort_position": ns.effort_position,
            "reasoning_budget": ns.reasoning_budget,
            "extra_args": ns.extra_arg,
        }
        plan = plan_linger_profile(model_info, host_info, mode=ns.mode, overrides=overrides)
        if ns.write_profile:
            _atomic_write_json(Path(ns.write_profile).expanduser(), plan)

        if ns.emit_config_json or ns.emit_launcher_json:
            cfg = render_server_config(
                plan,
                exe=ns.exe,
                cwd=ns.cwd,
                tokenizer=ns.tokenizer,
                model_name=ns.model_name,
                port=ns.port,
                log=ns.log,
                prefix_dir=ns.prefix_dir,
                pin_dir=ns.pin_dir,
                api_monitor=ns.api_monitor,
                mmproj=ns.mmproj,
                vision_exe=ns.vision_exe,
                vision_tokens=ns.vision_tokens,
                vision_cpu=ns.vision_cpu,
                vision_threads=ns.vision_threads,
                vision_fast_warmup=ns.vision_fast_warmup,
            )
            if ns.emit_launcher_json:
                print(json.dumps({"plan": plan, "config": cfg}, indent=2, ensure_ascii=False))
            else:
                print(json.dumps(cfg, indent=2, ensure_ascii=False))
        elif ns.emit_json or not ns.write_profile:
            print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"linger_profile error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

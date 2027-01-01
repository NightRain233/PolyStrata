"""Stage 1: Physics-guided tier pruning, dual-track candidate planner, and Stage 1.5 joint composer.

Auto-Tuner v2 searches the real high-leverage `strata-poly` speed knobs instead of 3 conservative flags:
1. `best_lossless` (quality_tier="lossless", strict T=0 parity):
   - Auto-discovered companion DFlash2 / MTP drafters (`--dflash2` / `--draft-model`)
   - Speculative tuning: `--no-draft` (when drafting hurts on tight VRAM), `--window` (4/8/16),
     `--partial-window` (4/8 on Metal), `--mtp-window` (4/8), `--draft-screen`, `--draft-head-q4`, `--leviathan`
   - I/O & memory: `--ple-direct`, `--prefill-prefetch`, `--vram-pool`, multi-level `--vram-reserve-mib`,
     `--ram-experts-mib` (16 GB sim), POSIX `--pool-uncached`, Mac `--swap-adaptive`, `--kv-block-cache` (>8K Qwen4)
   - Compute & threading: multi-level `--prompt-batch` (1024/2048/4096), multi-level `--threads` (>=25% headroom),
     Linux `--pin-workers auto`, multi-GPU `--layer-split auto`
2. `best_max_speed` (quality_tier="max_speed", explicit quality disclosure & coherence/JSON/B0-overlap gate):
   - `--kv q8_0`, `--kv k8v4`, `--kv nvfp4`, `--basinkv --basinkv-hot-quant q8_0`, `--hc-fp8` (SM89+)
   - Automatically composes top orthogonal Rung-1 lossless + max-speed winners in Stage 1.5 (zero grid explosion).
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from serve.autotune.probe import HardwareProbe
from serve.autotune.store import merge_cli_args
from strata_control.childenv import quiet_crash_env, windows_no_window_kwargs


@dataclass
class Candidate:
    id: str
    label: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    is_baseline: bool = False
    is_degrade_safe: bool = False
    lossless: bool = True
    quality_tier: str = "lossless"  # lossless | max_speed
    category: str = "general"       # baseline | draft | io | memory | prefill | threads | kv_quant | sm89_opt | multi_gpu | joint
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.lossless and self.quality_tier == "lossless":
            self.quality_tier = "max_speed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def candidate_dedup_key(
    args: Sequence[str],
    env: Optional[Mapping[str, str]] = None,
) -> tuple[str, ...]:
    """Canonical dedup key covering CLI args and optional env overrides.

    Returns `tuple(args)` when `env` is empty/None for backward compatibility with callers
    and tests seeding `existing_arg_keys` via `{tuple(c.args)}`.
    """
    base = tuple(str(a) for a in args)
    if not env:
        return base
    return (
        *base,
        "__ENV__",
        *(f"{k}={v}" for k, v in sorted((str(k), str(v)) for k, v in env.items())),
    )


def discover_supported_flags(engine_path: Optional[str]) -> set[str]:
    """Query `strata-poly --help` once to guarantee we never emit an unknown CLI flag."""
    if not engine_path or not Path(engine_path).is_file():
        return set()
    try:
        r = subprocess.run(
            [engine_path, "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=6.0,
            env=quiet_crash_env(dict(os.environ)),
            **windows_no_window_kwargs(),
        )
        text = (r.stdout or "") + "\n" + (r.stderr or "")
        return set(re.findall(r"--[a-z0-9][a-z0-9-]*", text))
    except Exception:
        return set()


def _flags_supported(args: Sequence[str], supported: set[str]) -> bool:
    if not supported:
        return True
    for tok in args:
        if tok.startswith("--") and tok.split("=", 1)[0] not in supported:
            return False
    return True


def _detect_model_family(model_path: str) -> str:
    low = Path(model_path).name.lower() if model_path else ""
    if "nemochonk" in low:
        return "nemochonk"
    if "qwen4" in low or "qwen3.6" in low or "qwen36" in low:
        return "qwen4"
    if "inkling" in low:
        return "inkling"
    if "gemma4" in low or "gemma-4" in low:
        return "gemma4"
    if "muse" in low:
        return "muse"
    if "glm" in low:
        return "glm"
    if "deepseek" in low or "dsv4" in low:
        return "deepseek"
    return "generic"


def _budget_base_args(probe: HardwareProbe, supported: set[str]) -> list[str]:
    """Enforce simulated `--ram-limit-mb` and `--vram-limit-mb` physically on B0 and all candidates."""
    out: list[str] = []
    if probe.ram_limit_mib and probe.ram_limit_mib > 0:
        expert_cap = max(2048, probe.effective_ram_mib - 3584)
        if "--ram-experts-mib" in supported or not supported:
            out.extend(["--ram-experts-mib", str(expert_cap)])
    if probe.vram_limit_mib and probe.vram_limit_mib > 0:
        # Leave ~768 MiB below requested VRAM cap for CUDA runtime/cuBLAS context so peak nvidia-smi stays <= cap.
        vram_cap = max(2048, probe.vram_limit_mib - 768) if probe.vram_limit_mib >= 4096 else probe.vram_limit_mib
        if "--max-vram-mib" in supported or not supported:
            out.extend(["--max-vram-mib", str(vram_cap)])
    return out


def _gpu_sm_at_least(probe: HardwareProbe, major: int, minor: int) -> bool:
    target = [g for g in probe.gpus if g.index in probe.selected_gpus] or list(probe.gpus)
    for g in target:
        parts = (g.compute_cap or "").split(".")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            if (int(parts[0]), int(parts[1])) >= (major, minor):
                return True
    return False


def _thread_levels(probe: HardwareProbe) -> list[int]:
    """Generate 1-2 safe CPU thread alternatives while always reserving >= 20-25% CPU headroom."""
    safe = probe.safe_cpu_threads
    ceiling = max(2, int(round(probe.cpu_logical * 0.78)))
    levels: list[int] = [safe]
    if probe.os_name == "linux" and probe.cpu_physical >= 8:
        alt_hi = min(ceiling, max(safe + 2, int(round(probe.cpu_physical * 0.85))))
        if alt_hi != safe and alt_hi <= ceiling:
            levels.append(alt_hi)
    elif probe.cpu_physical >= 6:
        alt_lo = max(2, int(round(safe * 0.75)))
        if alt_lo != safe:
            levels.append(alt_lo)
    return levels


def plan_candidates(
    probe: HardwareProbe,
    *,
    model_path: str = "",
    engine_path: Optional[str] = None,
    supported_flags: Optional[set[str]] = None,
    mode: str = "balanced",
    goal: str = "agent",
    preset: str = "balanced",
    max_context: int = 8192,
    has_draft_model: bool = False,
    discovered_drafts: Optional[Sequence[str]] = None,
    discovered_draft_kinds: Optional[Mapping[str, str]] = None,
    has_ple_gguf: bool = False,
    allow_kv_quant: Optional[bool] = None,
) -> list[Candidate]:
    """Build a physics-pruned, dual-track candidate plan starting with baseline `B0`.

    Presets:
    - `lossless`: strictly lossless candidates only (`quality_tier="lossless"`).
    - `balanced` (default): includes BOTH lossless and max-speed candidates so the user sees
      real before/after for `best_lossless` and `best_max_speed` (never silently degrades quality).
    - `max-speed`: includes both tracks and prefers verified `best_max_speed` as active winner.
    """
    # Backward compatibility: explicit allow_kv_quant overrides preset inclusion when supplied.
    if allow_kv_quant is not None:
        include_max_speed = bool(allow_kv_quant)
    else:
        include_max_speed = preset in ("balanced", "max-speed", "max_speed")

    supported = supported_flags if supported_flags is not None else discover_supported_flags(engine_path)
    family = _detect_model_family(model_path)
    base_cap = _budget_base_args(probe, supported)
    safe_t = str(probe.safe_cpu_threads)
    thread_alts = _thread_levels(probe)
    tight_ram = probe.effective_ram_mib > 0 and probe.effective_ram_mib <= 18432
    sel_gpu = next((g for g in probe.gpus if g.index in probe.selected_gpus), probe.gpus[0] if probe.gpus else None)
    small_vram = bool(sel_gpu and not sel_gpu.unified_memory and sel_gpu.vram_total_mib <= 13000)
    long_ctx = max_context >= 12288

    kv_block_args: Optional[list[str]] = None
    if family == "qwen4" and max_context > 8192:
        kv_block_args = ["--kv-block-cache", "1024"] if max_context <= 20480 else ["--kv-block-cache"]

    candidates: list[Candidate] = [
        Candidate(
            id="B0",
            label="Baseline (default)",
            args=list(base_cap),
            env={},
            is_baseline=True,
            lossless=True,
            quality_tier="lossless",
            category="baseline",
            notes="Unmodified default configuration (reference baseline).",
        )
    ]

    lossless_pool: list[Candidate] = []
    max_speed_pool: list[Candidate] = []
    tier = probe.platform_tier
    draft_list = [str(p) for p in (discovered_drafts or ()) if str(p)]
    draft_kinds = dict(discovered_draft_kinds or {})
    is_cuda_or_hip = probe.backend in ("cuda", "hip")
    is_qwen4 = family == "qwen4"
    is_nemochonk = family == "nemochonk"

    # =========================================================================
    # 1. Speculative / Drafting High-Leverage Arms (Lossless at T=0!)
    # =========================================================================
    if not has_draft_model and draft_list:
        dpath = draft_list[0]
        dkind = draft_kinds.get(dpath, "dflash2" if is_qwen4 else "mtp_gguf")
        dflag = "--dflash2" if (dkind == "dflash2" and ("--dflash2" in supported or not supported)) else "--draft-model"
        dname = Path(dpath).name
        if dkind == "dflash2":
            w_args = [dflag, dpath, "--window", "8"]
            if is_cuda_or_hip and ("--draft-screen" in supported or not supported):
                w_args.append("--draft-screen")
            lossless_pool.append(
                Candidate(
                    id="draft_dflash2_w8",
                    label=f"Auto DFlash2 ({dname}) window=8",
                    args=w_args + base_cap,
                    lossless=True,
                    category="draft",
                    notes="Auto-discovered DFlash2 speculative drafter (huge lossless decode speedup).",
                )
            )
            if mode != "fast":
                lossless_pool.append(
                    Candidate(
                        id="draft_dflash2_w16",
                        label=f"Auto DFlash2 ({dname}) window=16",
                        args=[dflag, dpath, "--window", "16"] + base_cap,
                        lossless=True,
                        category="draft",
                        notes="Wide DFlash2 verification window for high-acceptance code/agent text.",
                    )
                )
        elif dkind == "dmtp":
            dm_flag = "--dmtp" if ("--dmtp" in supported or not supported) else "--draft-model"
            lossless_pool.append(
                Candidate(
                    id="draft_dmtp_auto",
                    label=f"Auto companion DMTP drafter ({dname})",
                    args=[dm_flag, dpath] + base_cap,
                    lossless=True,
                    category="draft",
                    notes="Auto-discovered companion DMTP drafter (lossless speculative decode).",
                )
            )
        else:
            lossless_pool.append(
                Candidate(
                    id="draft_mtp_auto",
                    label=f"Auto companion MTP drafter ({dname})",
                    args=["--draft-model", dpath] + base_cap,
                    lossless=True,
                    category="draft",
                    notes="Auto-discovered companion MTP draft block (lossless speculative decode).",
                )
            )
    elif has_draft_model:
        if is_cuda_or_hip and is_qwen4:
            lossless_pool.append(
                Candidate(
                    id="draft_screen_w8",
                    label="Draft-screen 2-bit shortlist + window=8",
                    args=["--draft-screen", "--window", "8"] + base_cap,
                    lossless=True,
                    category="draft",
                    notes="Fast 2-bit shortlist + exact rescoring draft head (target head untouched).",
                )
            )
        if not small_vram:
            lossless_pool.append(
                Candidate(
                    id="draft_win_16" if is_qwen4 else "draft_mtp_w8",
                    label="Wider speculative window" + ("=16" if is_qwen4 else " mtp-window=8"),
                    args=(["--window", "16"] if is_qwen4 else ["--mtp-window", "8"]) + base_cap,
                    lossless=True,
                    category="draft",
                    notes="Widens speculative draft window when VRAM hit rate is high.",
                )
            )
        else:
            lossless_pool.append(
                Candidate(
                    id="draft_win_4",
                    label="Compact speculative window=4 (small VRAM)",
                    args=["--window", "4"] + base_cap,
                    lossless=True,
                    category="draft",
                    notes="Reduces draft verify pressure on 8-12 GB VRAM cards.",
                )
            )
        if small_vram or tight_ram:
            lossless_pool.append(
                Candidate(
                    id="draft_off_vram_save",
                    label="Disable draft (--no-draft) to free VRAM for experts",
                    args=["--no-draft"] + base_cap,
                    is_degrade_safe=True,
                    lossless=True,
                    category="draft",
                    notes="Tests whether freeing draft VRAM for routed experts beats drafting under tight memory.",
                )
            )
    else:
        # Native in-GGUF MTP models (e.g. Qwen4 / Qwen3.6 / GLM): test MTP window & draft-screen!
        if is_qwen4 and is_cuda_or_hip:
            lossless_pool.append(
                Candidate(
                    id="mtp_screen_w8",
                    label="MTP window=8 + draft-screen shortlist",
                    args=["--mtp-window", "8", "--draft-screen"] + base_cap,
                    lossless=True,
                    category="draft",
                    notes="Accelerates native MTP draft head with exact rescoring.",
                )
            )
        if small_vram and (is_qwen4 or family in ("glm", "inkling")):
            lossless_pool.append(
                Candidate(
                    id="mtp_off_vram_save",
                    label="Disable native MTP (--no-draft) to expand expert cache",
                    args=["--no-draft"] + base_cap,
                    is_degrade_safe=True,
                    lossless=True,
                    category="draft",
                    notes="On tight 8 GB cards, reclaiming MTP VRAM for experts can win at low acceptance.",
                )
            )

    # =========================================================================
    # 2. Platform-Specific Lossless Memory, I/O, Prefill & Threading Arms
    # =========================================================================
    if tier in ("win_wddm_small", "win_wddm_large"):
        wddm_safe_res = 1400 if (sel_gpu and sel_gpu.vram_total_mib <= 9000) else 1600
        wddm_tight_res = 768 if (sel_gpu and sel_gpu.vram_total_mib <= 9000) else 1024

        if has_ple_gguf or is_qwen4:
            lossless_pool.append(
                Candidate(
                    id="win_ple_direct_p2048",
                    label="Direct PLE I/O + prompt-batch 2048 + safe threads",
                    args=["--ple-direct", "--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                    lossless=True,
                    category="io",
                    notes="Eliminates Windows page-cache stalls on Qwen4 11 GB PLE table + widens prefill.",
                )
            )
        lossless_pool.append(
            Candidate(
                id="win_vram_pool_safe",
                label=f"WDDM VMM pool + reserve={wddm_safe_res} MiB + safe threads",
                args=["--vram-pool", "--vram-reserve-mib", str(wddm_safe_res), "--threads", safe_t] + base_cap,
                is_degrade_safe=True,
                lossless=True,
                category="memory",
                notes="Dynamic 2 MiB VMM pool avoiding WDDM shared-GPU spillover cliff.",
            )
        )
        lossless_pool.append(
            Candidate(
                id="win_vram_pool_tight",
                label=f"WDDM VMM pool + compact reserve={wddm_tight_res} MiB",
                args=["--vram-pool", "--vram-reserve-mib", str(wddm_tight_res), "--threads", safe_t] + base_cap,
                lossless=True,
                category="memory",
                notes="Reclaims extra VRAM for hot GPU experts when desktop VRAM is quiet.",
            )
        )
        if kv_block_args:
            lossless_pool.append(
                Candidate(
                    id="win_kv_block_safe",
                    label="WDDM bit-exact KV block-cache + safe reserve (>8K)",
                    args=[*kv_block_args, "--vram-reserve-mib", str(wddm_safe_res), "--threads", safe_t] + base_cap,
                    is_degrade_safe=True,
                    lossless=True,
                    category="memory",
                    notes="Bit-exact KV block offload reclaiming VRAM for experts on long contexts.",
                )
            )
        lossless_pool.append(
            Candidate(
                id="win_prompt_2048",
                label="Prefill prompt-batch 2048 + safe threads",
                args=["--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                lossless=True,
                category="prefill",
                notes="Higher GPU utilization on long agent prompts while keeping desktop responsive.",
            )
        )
        if tight_ram:
            w16 = ["--vram-pool", "--vram-reserve-mib", str(wddm_safe_res), "--threads", safe_t] + base_cap
            if has_ple_gguf or is_qwen4:
                w16 = ["--ple-direct"] + w16
            lossless_pool.insert(
                0,
                Candidate(
                    id="win_16g_vram_safe",
                    label="16 GB RAM WDDM VMM pool + PLE direct + safe reserve",
                    args=w16,
                    is_degrade_safe=True,
                    lossless=True,
                    category="memory",
                    notes="Prevents WDDM shared-GPU spillover and page-file thrashing under 16 GB RAM cap.",
                ),
            )

    elif tier.startswith("mac_"):
        if tight_ram:
            lossless_pool.append(
                Candidate(
                    id="mac_16g_swap_ple",
                    label="16 GB Mac adaptive swap + PLE direct + uncached pool",
                    args=["--swap-adaptive", "--ple-direct", "--pool-uncached", "--threads", safe_t] + base_cap,
                    is_degrade_safe=True,
                    lossless=True,
                    category="memory",
                    notes="Prevents macOS unified-memory swap stalls under 16 GB cap.",
                )
            )
        elif tier == "mac_24g":
            model_low = Path(model_path).name.lower() if model_path else ""
            is_qwen4_ple = bool(has_ple_gguf or (is_qwen4 and "qwen4" in model_low))
            use_ple_direct = bool(is_qwen4_ple and (not supported or "--ple-direct" in supported))
            m24_args = (["--ple-direct"] if use_ple_direct else []) + ["--threads", safe_t] + base_cap
            m24_env: dict[str, str] = {
                "STRATA_METAL_AIMD_UMA": "1",
                "STRATA_METAL_DISK_KV_DIRECT_MOUNT": "1",
                "STRATA_METAL_KV_COLD_INTERLEAVE": "1",
                "STRATA_METAL_FAST_LOAD": "1",
                "STRATA_METAL_GROW_FAST_LOAD": "1",
                "STRATA_METAL_HK_FLAT_PREFILL": "1",
                "STRATA_METAL_MMQ_SIZED_ALLOC": "1",
                "STRATA_METAL_END_READ_STAGE_FREE": "1",
                "STRATA_METAL_END_READ_UNCLAMP": "1",
                "STRATA_METAL_MOE_AGG_WINDOW": "12288",
                "STRATA_METAL_PARTIAL_AUTO_WINDOW": "3",
                "STRATA_POLY_BCO_WARM_RESUME": "1",
            }
            if use_ple_direct:
                m24_env["STRATA_PLE_GLOBAL_PREFETCH"] = "1"
            lossless_pool.append(
                Candidate(
                    id="mac_24g_aimd_memory_layer",
                    label="24 GB Mac closed-loop AIMD UMA + direct-mount KV + fast-load memory layer",
                    args=m24_args,
                    env=m24_env,
                    is_degrade_safe=True,
                    lossless=True,
                    quality_tier="lossless",
                    category="memory",
                    notes="Probes the orthogonal 24 GB closed-loop UMA memory layer on Apple Silicon Macs.",
                )
            )
        lossless_pool.append(
            Candidate(
                id="mac_prompt_2048_prefetch",
                label="Metal prompt-batch 2048 + F_RDADVISE prefill-prefetch",
                args=["--prompt-batch", "2048", "--prefill-prefetch", "--threads", safe_t] + base_cap,
                lossless=True,
                category="prefill",
                notes="Wider Metal prefill overlapped with async SSD page prefetch.",
            )
        )
        if not tight_ram:
            if tier == "mac_high_mem":
                lossless_pool.append(
                    Candidate(
                        id="mac_prompt_4096",
                        label="Metal prompt-batch 4096 + P-core safe threads",
                        args=["--prompt-batch", "4096", "--threads", safe_t] + base_cap,
                        lossless=True,
                        category="prefill",
                        notes="High-bandwidth Apple Silicon unified-memory prefill batching.",
                    )
                )
            if has_ple_gguf or is_qwen4:
                lossless_pool.append(
                    Candidate(
                        id="mac_ple_direct_p2048",
                        label="Metal F_NOCACHE PLE direct + prompt-batch 2048",
                        args=["--ple-direct", "--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                        lossless=True,
                        category="io",
                        notes="Unbuffered PLE reads eliminating macOS unified-memory cache eviction.",
                    )
                )
            if tier != "mac_24g" or mode != "fast":
                lossless_pool.append(
                    Candidate(
                        id="mac_partial_w4",
                        label="Metal adaptive partial-window=4 + safe threads",
                        args=["--partial-window", "4", "--threads", safe_t] + base_cap,
                        lossless=True,
                        category="draft",
                        notes="Widens Metal speculative draft window from 2 to 4.",
                    )
                )
            if tier == "mac_high_mem" and mode != "fast":
                lossless_pool.append(
                    Candidate(
                        id="mac_partial_w8",
                        label="Metal adaptive partial-window=8 + safe threads",
                        args=["--partial-window", "8", "--threads", safe_t] + base_cap,
                        lossless=True,
                        category="draft",
                        notes="Max adaptive Metal speculative draft window for high-RAM Macs.",
                    )
                )
        if kv_block_args:
            lossless_pool.append(
                Candidate(
                    id="mac_kv_block_safe",
                    label="Metal bit-exact KV block-cache (>8K context)",
                    args=["--kv", "fp16", *kv_block_args, "--threads", safe_t] + base_cap,
                    is_degrade_safe=True,
                    lossless=True,
                    category="memory",
                    notes="Protects unified memory headroom under long-context workloads.",
                )
            )

    elif tier.startswith("linux_cuda_"):
        if tight_ram:
            lossless_pool.append(
                Candidate(
                    id="cuda_16g_uncached",
                    label="16 GB RAM O_DIRECT pool + PLE direct + VMM pool",
                    args=["--pool-uncached", "--ple-direct", "--vram-pool", "--vram-reserve-mib", "1024", "--threads", safe_t] + base_cap,
                    is_degrade_safe=True,
                    lossless=True,
                    category="memory",
                    notes="Bounded O_DIRECT host RAM pool + VMM VRAM pool under 16 GB simulation.",
                )
            )
        if has_ple_gguf or is_qwen4:
            lossless_pool.append(
                Candidate(
                    id="cuda_ple_direct_prefetch",
                    label="PLE direct + prefill-prefetch + prompt-batch 2048",
                    args=["--ple-direct", "--prefill-prefetch", "--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                    lossless=True,
                    category="io",
                    notes="Direct PLE reads + POSIX madvise prefetch overlapping cold-expert staging.",
                )
            )
        lossless_pool.append(
            Candidate(
                id="cuda_p2048_pin",
                label="Prefill prompt-batch 2048 + P-core pin-workers auto",
                args=["--prompt-batch", "2048", "--pin-workers", "auto", "--threads", safe_t] + base_cap,
                lossless=True,
                category="prefill",
                notes="Widens prompt batch and pins CPU MoE threads to P-cores.",
            )
        )
        if not small_vram and mode != "fast":
            lossless_pool.append(
                Candidate(
                    id="cuda_p4096_pin",
                    label="Prefill prompt-batch 4096 + pin-workers auto",
                    args=["--prompt-batch", "4096", "--pin-workers", "auto", "--threads", safe_t] + base_cap,
                    lossless=True,
                    category="prefill",
                    notes="Wide 4096 prompt batch for high-VRAM CUDA cards.",
                )
            )
        res_tight = "512" if not small_vram else "768"
        lossless_pool.append(
            Candidate(
                id="cuda_vram_pool_tight",
                label=f"CUDA VMM vram-pool + compact reserve={res_tight} MiB",
                args=["--vram-pool", "--vram-reserve-mib", res_tight, "--threads", safe_t] + base_cap,
                is_degrade_safe=True,
                lossless=True,
                category="memory",
                notes="Dynamic 2 MiB VMM pool sharing VRAM cleanly between experts and KV.",
            )
        )
        if kv_block_args:
            lossless_pool.append(
                Candidate(
                    id="cuda_kv_block_safe",
                    label="Bit-exact KV block-cache + VMM pool (>8K context)",
                    args=[*kv_block_args, "--vram-pool", "--threads", safe_t] + base_cap,
                    is_degrade_safe=True,
                    lossless=True,
                    category="memory",
                    notes="Reclaims long-context KV VRAM back to routed experts with 0-bit KV loss.",
                )
            )
        if len(thread_alts) >= 2:
            lossless_pool.append(
                Candidate(
                    id=f"cuda_threads_{thread_alts[1]}",
                    label=f"CPU MoE threads={thread_alts[1]} + pin-workers auto",
                    args=["--threads", str(thread_alts[1]), "--pin-workers", "auto"] + base_cap,
                    lossless=True,
                    category="threads",
                    notes="Tests higher safe CPU thread count while keeping >=22% OS headroom.",
                )
            )
        if len(probe.selected_gpus) >= 2 and probe.backend == "cuda":
            lossless_pool.append(
                Candidate(
                    id="cuda_multi_gpu_auto",
                    label="Multi-GPU layer-split auto + prompt-batch 2048",
                    args=["--layer-split", "auto", "--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                    lossless=True,
                    category="multi_gpu",
                    notes="Splits layers across multiple idle GPUs.",
                )
            )
        if (has_draft_model or draft_list) and mode == "full":
            lossless_pool.append(
                Candidate(
                    id="cuda_leviathan_p2048",
                    label="Leviathan lossless spec decode + prompt-batch 2048",
                    args=["--leviathan", "--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                    lossless=True,
                    category="draft",
                    notes="Exact lossless speculative sampling for T>0 workloads.",
                )
            )

    else:
        # Generic CPU / HIP / SYCL fallback
        lossless_pool.append(
            Candidate(
                id="generic_prompt_2048",
                label="Prompt-batch 2048 + safe CPU threads",
                args=["--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                lossless=True,
                category="prefill",
                notes="Higher prompt batching with 25% CPU headroom.",
            )
        )
        if probe.os_name == "linux":
            lossless_pool.append(
                Candidate(
                    id="generic_pin_workers",
                    label="P-core worker pinning + prompt-batch 2048",
                    args=["--pin-workers", "auto", "--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                    lossless=True,
                    category="threads",
                    notes="Pins CPU worker threads to performance cores on Linux.",
                )
            )
        if has_ple_gguf or is_qwen4:
            lossless_pool.append(
                Candidate(
                    id="generic_ple_direct",
                    label="Direct unbuffered PLE I/O + safe threads",
                    args=["--ple-direct", "--threads", safe_t] + base_cap,
                    is_degrade_safe=True,
                    lossless=True,
                    category="io",
                    notes="Bypasses host page-cache contention for Qwen4 PLE lookups.",
                )
            )

    # =========================================================================
    # 3. Max-Speed Track (Explicit Quality Boundary: KV quant / BasinKV / FP8 HC)
    # =========================================================================
    if include_max_speed and not is_nemochonk:
        # KV q8_0: works across Qwen4, Qwen3.6, Inkling, Flint, etc. (halves KV VRAM -> more hot experts!)
        kv_base_extra: list[str] = ["--vram-pool"] if (is_cuda_or_hip and (small_vram or long_ctx)) else []
        if tier in ("win_wddm_small", "win_wddm_large"):
            res = "1400" if (sel_gpu and sel_gpu.vram_total_mib <= 9000) else "1600"
            kv_base_extra = ["--vram-pool", "--vram-reserve-mib", res]

        max_speed_pool.append(
            Candidate(
                id="speed_kv_q8",
                label="KV q8_0 + pool/batch (halves KV VRAM, frees expert slots)",
                args=["--kv", "q8_0", *kv_base_extra, "--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                is_degrade_safe=True,
                lossless=False,
                quality_tier="max_speed",
                category="kv_quant",
                notes="8-bit KV cache (~50% KV VRAM savings; prevents long-context KV crowding out routed experts).",
            )
        )
        # BasinKV hot-slab q8_0 for tight VRAM/RAM or long contexts (>= 12K) on non-Darwin backends
        # (non-QSA BasinKV is gated off on macOS Metal in setup.py due to unified-memory overhead).
        if (tight_ram or small_vram or long_ctx) and probe.os_name != "darwin":
            max_speed_pool.append(
                Candidate(
                    id="speed_basinkv_q8",
                    label="BasinKV sparse offload + hot-slab q8_0 (long-ctx / 8G-16G)",
                    args=["--basinkv", "--basinkv-hot-quant", "q8_0", "--threads", safe_t] + base_cap,
                    is_degrade_safe=True,
                    lossless=False,
                    quality_tier="max_speed",
                    category="kv_quant",
                    notes="Bounds active VRAM KV slab to 2K hot tokens so 16K-28K contexts keep full expert cache.",
                )
            )
        if is_qwen4:
            # Native NVFP4 KV on SM80+ CUDA and Apple Silicon Metal (~47% smaller than q8_0!).
            if (probe.backend == "cuda" and _gpu_sm_at_least(probe, 8, 0)) or probe.backend == "metal":
                nv_args = ["--kv", "nvfp4", *kv_base_extra, "--prompt-batch", "2048", "--threads", safe_t]
                if probe.backend == "cuda" and _gpu_sm_at_least(probe, 8, 9):
                    nv_args.append("--hc-fp8")
                max_speed_pool.append(
                    Candidate(
                        id="speed_kv_nvfp4",
                        label="KV nvfp4" + (" + FP8 HC (SM89+)" if "--hc-fp8" in nv_args else "") + " max-expert cache",
                        args=nv_args + base_cap,
                        is_degrade_safe=True,
                        lossless=False,
                        quality_tier="max_speed",
                        category="kv_quant",
                        notes="Ultra-compact E2M1 KV cache maximizing hot VRAM expert slots on 8G-24G & Apple Silicon.",
                    )
                )
            # Asymmetric k8v4 (K=Q8_0, V=Q4_0) works on CUDA, HIP, and Metal.
            max_speed_pool.append(
                Candidate(
                    id="speed_kv_k8v4",
                    label="Asymmetric KV k8v4 (Q8 keys + Q4 values)",
                    args=["--kv", "k8v4", *kv_base_extra, "--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                    is_degrade_safe=True,
                    lossless=False,
                    quality_tier="max_speed",
                    category="kv_quant",
                    notes="High-accuracy asymmetric KV freeing extra VRAM for routed experts on 8-24 GB cards.",
                )
            )
            # SM89+ CUDA FP8 Hyper-Connection paired with q8_0 KV (higher KV precision than nvfp4).
            if probe.backend == "cuda" and _gpu_sm_at_least(probe, 8, 9):
                max_speed_pool.append(
                    Candidate(
                        id="speed_q8_hcfp8",
                        label="KV q8_0 + FP8 Hyper-Connection (SM89+)",
                        args=["--kv", "q8_0", "--hc-fp8", *kv_base_extra, "--prompt-batch", "2048", "--threads", safe_t] + base_cap,
                        lossless=False,
                        quality_tier="max_speed",
                        category="sm89_opt",
                        notes="Row-scaled FP8 E4M3 HC rows + Q8 KV freeing VRAM for routed experts.",
                    )
                )
    elif include_max_speed and is_nemochonk and is_cuda_or_hip:
        # NemoChonk uses FP16/Q8 DSA KV + draft-head-q4; avoid unsupported --basinkv/--hc-fp8.
        max_speed_pool.append(
            Candidate(
                id="speed_nemo_kv_q8",
                label="NemoChonk KV q8_0 + VMM pool",
                args=["--kv", "q8_0", "--vram-pool", "--threads", safe_t] + base_cap,
                is_degrade_safe=True,
                lossless=False,
                quality_tier="max_speed",
                category="kv_quant",
                notes="Halves DSA KV footprint for long NemoChonk contexts.",
            )
        )

    # Budget caps per track (keeps fast <= 60-120s and balanced <= 2-4m while testing ALL key dimensions!).
    ll_cap = 4 if mode == "fast" else (6 if mode == "balanced" else 9)
    ms_cap = (3 if mode == "fast" else (4 if mode == "balanced" else 6)) if include_max_speed else 0

    seen_args: set[tuple[str, ...]] = {candidate_dedup_key(candidates[0].args, candidates[0].env)}

    def _emit_pool(pool: Sequence[Candidate], cap: int) -> None:
        added = 0
        for cand in pool:
            if added >= cap:
                break
            if not _flags_supported(cand.args, supported):
                continue
            key = candidate_dedup_key(cand.args, cand.env)
            if key in seen_args:
                continue
            seen_args.add(key)
            candidates.append(cand)
            added += 1

    _emit_pool(lossless_pool, ll_cap)
    _emit_pool(max_speed_pool, ms_cap)
    return candidates


def synthesize_joint_candidates(
    survivors: Sequence[tuple[float, Candidate]],
    *,
    existing_arg_keys: set[tuple[str, ...]],
    supported_flags: Optional[set[str]] = None,
) -> list[Candidate]:
    """Stage 1.5: Compose 1-2 joint synergy candidates from top orthogonal Rung-1 winners.

    Avoids O(N^k) grid explosion while capturing real multi-knob wins such as
    `(auto DFlash2) + (--ple-direct / --vram-pool / --prompt-batch 2048) + (--kv nvfp4 / --hc-fp8)`.
    """
    supported = supported_flags or set()
    ll_wins = [(sc, c) for sc, c in survivors if c.lossless and sc > 1.005]
    ms_wins = [(sc, c) for sc, c in survivors if not c.lossless and sc >= 0.96]
    ll_wins.sort(key=lambda x: x[0], reverse=True)
    ms_wins.sort(key=lambda x: x[0], reverse=True)

    synthesized: list[Candidate] = []

    # 1) Joint lossless: combine top lossless arms from distinct categories (e.g. draft + io/memory/prefill).
    picked_ll: list[Candidate] = []
    used_cats: set[str] = set()
    for _sc, c in ll_wins:
        if c.category not in used_cats:
            picked_ll.append(c)
            used_cats.add(c.category)
        if len(picked_ll) >= 3:
            break
    if len(picked_ll) >= 2:
        merged_ll: list[str] = []
        merged_ll_env: dict[str, str] = {}
        for c in reversed(picked_ll):  # Highest-scoring candidate wins any flag or env overlap
            merged_ll = merge_cli_args(merged_ll, c.args)
            if c.env:
                merged_ll_env.update({str(k): str(v) for k, v in c.env.items()})
        key = candidate_dedup_key(merged_ll, merged_ll_env)
        if key not in existing_arg_keys and _flags_supported(merged_ll, supported):
            existing_arg_keys.add(key)
            synthesized.append(
                Candidate(
                    id="joint_lossless",
                    label="Joint lossless (" + " + ".join(c.id for c in picked_ll) + ")",
                    args=merged_ll,
                    env=merged_ll_env,
                    is_degrade_safe=any(c.is_degrade_safe for c in picked_ll),
                    lossless=True,
                    quality_tier="lossless",
                    category="joint",
                    notes="Auto-composed from top orthogonal lossless Rung-1 winners.",
                )
            )

    # 2) Joint max-speed: combine top lossless synergy (especially drafting + I/O) with top max-speed KV/HC arm!
    if ms_wins and (picked_ll or ll_wins):
        top_ms = ms_wins[0][1]
        base_ll = synthesized[0] if synthesized else ll_wins[0][1]
        # Avoid pairing --no-draft with max-speed if a real drafter arm exists in ll_wins.
        if "--no-draft" in base_ll.args:
            non_nodraft = [c for _, c in ll_wins if "--no-draft" not in c.args]
            if non_nodraft:
                base_ll = non_nodraft[0]
        merged_ms = merge_cli_args(base_ll.args, top_ms.args)
        merged_ms_env: dict[str, str] = {
            **{str(k): str(v) for k, v in (base_ll.env or {}).items()},
            **{str(k): str(v) for k, v in (top_ms.env or {}).items()},
        }
        key = candidate_dedup_key(merged_ms, merged_ms_env)
        if key not in existing_arg_keys and _flags_supported(merged_ms, supported):
            existing_arg_keys.add(key)
            synthesized.append(
                Candidate(
                    id="joint_max_speed",
                    label=f"Joint max-speed ({base_ll.id} + {top_ms.id})",
                    args=merged_ms,
                    env=merged_ms_env,
                    is_degrade_safe=top_ms.is_degrade_safe,
                    lossless=False,
                    quality_tier="max_speed",
                    category="joint",
                    notes="Auto-composed top lossless + KV/FP8 max-speed synergy arm.",
                )
            )

    return synthesized

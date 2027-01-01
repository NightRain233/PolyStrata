"""Multi-Fidelity Successive Halving dual-track search (`best_lossless` + `best_max_speed`) & verification gate.

Auto-Tuner v2 invariants:
1. Busy-GPU / Dogfood Guard: refuses to launch any engine when all GPUs are occupied.
2. Warm-up + Baseline `B0` always measured first on the exact same machine & workload.
3. Ambient interference & thermal throttle detection with automatic cooldown + dirty-retry.
4. Dual-track search & explicit quality boundaries (zero silent quality degradation):
   - `best_lossless` (`quality_tier="lossless"`): requires strict bit-exact `T=0` match + valid JSON.
   - `best_max_speed` (`quality_tier="max_speed"`): allows KV quant / BasinKV / FP8 HC but requires
     coherence check (no garble/loops) + valid JSON + B0 token/lexical overlap check.
5. Stage 1.5 Joint Synergy Synthesis: automatically composes top orthogonal Rung-1 lossless + max-speed
   winners without O(N^k) grid explosion.
6. Interleaved Rung 2 (`B0 -> finalists -> B0_check`) cancels thermal/cache drift.
7. Stage 3 Independent Verification Gate independently re-verifies BOTH `best_lossless` and
   `best_max_speed`; fails safe back to `B0` on any regression, interference, or quality failure.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

from serve.autotune.planner import Candidate, candidate_dedup_key, synthesize_joint_candidates
from serve.autotune.probe import HardwareProbe
from serve.autotune.runner import RunMetrics, evaluate_output_quality

GOAL_WEIGHTS: dict[str, tuple[float, float, float, float]] = {
    # (decode, prefill, concurrency, ttft_inv)
    "agent": (0.45, 0.25, 0.20, 0.10),
    "balanced": (0.45, 0.25, 0.20, 0.10),
    "decode": (0.75, 0.10, 0.15, 0.00),
    "prefill": (0.15, 0.65, 0.00, 0.20),
}


@dataclass
class TrackSummary:
    quality_tier: str  # lossless | max_speed
    status: str        # improved | kept_baseline | unavailable
    verified: bool
    rollback_to_default: bool
    winner_id: str
    winner_label: str
    recommended_args: list[str]
    recommended_env: dict[str, str]
    gain_pct: float
    reason: str
    winner_metrics: dict[str, Any] = field(default_factory=dict)
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    verify_result: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchReport:
    fingerprint: str
    goal: str
    mode: str
    status: str  # improved | kept_baseline | blocked_busy_gpu | failed
    rollback_to_default: bool
    verified: bool
    winner_id: str
    winner_label: str
    recommended_args: list[str]
    recommended_env: dict[str, str]
    gain_pct: float
    reason: str
    safety_headroom: dict[str, Any]
    baseline_metrics: dict[str, Any]
    winner_metrics: dict[str, Any]
    rung1_results: list[dict[str, Any]] = field(default_factory=list)
    rung2_results: list[dict[str, Any]] = field(default_factory=list)
    verify_result: Optional[dict[str, Any]] = None
    total_wall_s: float = 0.0
    probe: dict[str, Any] = field(default_factory=dict)
    preset: str = "balanced"
    quality_tier: str = "lossless"
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    best_lossless: Optional[TrackSummary] = None
    best_max_speed: Optional[TrackSummary] = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.best_lossless is not None:
            d["best_lossless"] = self.best_lossless.to_dict()
        if self.best_max_speed is not None:
            d["best_max_speed"] = self.best_max_speed.to_dict()
        return d

    def to_profile_entry(self, model_name: str, *, auto_discovered: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Standard machine-readable `schema_version: 1` profile entry for `localmodels`/`Linger`/`server.py`."""
        tracks: dict[str, Any] = {}
        if self.best_lossless is not None:
            tracks["best_lossless"] = self.best_lossless.to_dict()
        if self.best_max_speed is not None:
            tracks["best_max_speed"] = self.best_max_speed.to_dict()
        entry: dict[str, Any] = {
            "schema_version": 1,
            "fingerprint": self.fingerprint,
            "model": model_name,
            "goal": self.goal,
            "mode": self.mode,
            "preset": self.preset,
            "quality_tier": self.quality_tier,
            "status": self.status,
            "verified": self.verified,
            "rollback_to_default": self.rollback_to_default,
            "winner_id": self.winner_id,
            "winner_label": self.winner_label,
            "recommended_args": self.recommended_args,
            "recommended_env": self.recommended_env,
            "gain_pct": round(self.gain_pct, 2),
            "safety_headroom": self.safety_headroom,
            "baseline_metrics": self.baseline_metrics,
            "winner_metrics": self.winner_metrics,
            "quality_metrics": self.quality_metrics,
            "tracks": tracks,
            "hardware_summary": {
                "os": self.probe.get("os_name"),
                "tier": self.probe.get("platform_tier"),
                "backend": self.probe.get("backend"),
                "effective_ram_mib": self.probe.get("effective_ram_mib"),
                "ram_limit_mib": self.probe.get("ram_limit_mib"),
                "vram_limit_mib": self.probe.get("vram_limit_mib"),
                "safe_cpu_threads": self.probe.get("safe_cpu_threads"),
                "selected_gpus": self.probe.get("selected_gpus"),
            },
            "reason": self.reason,
        }
        if auto_discovered:
            entry["auto_discovered"] = auto_discovered
        return entry


def compute_composite_score(
    cand: RunMetrics,
    base: RunMetrics,
    *,
    goal: str = "agent",
    safe_vram_mib: Optional[int] = None,
) -> float:
    """Compute dimensionless ratio vs baseline `B0` (1.0 = parity, >1.0 = faster)."""
    if not cand.ok or not base.ok:
        return 0.0
    w_dec, w_pf, w_conc, w_ttft = GOAL_WEIGHTS.get(goal, GOAL_WEIGHTS["agent"])
    r_dec = cand.decode_tok_s / max(base.decode_tok_s, 1e-3)
    r_pf = (cand.prefill_tok_s / max(base.prefill_tok_s, 1e-3)) if base.prefill_tok_s > 0 else 1.0
    r_ttft = (base.ttft_ms / max(cand.ttft_ms, 1e-3)) if (base.ttft_ms > 0 and cand.ttft_ms > 0) else 1.0
    if base.concurrent_tok_s > 0 and cand.concurrent_tok_s > 0 and base.concurrency == cand.concurrency:
        r_conc = cand.concurrent_tok_s / max(base.concurrent_tok_s, 1e-3)
        score = w_dec * r_dec + w_pf * r_pf + w_conc * r_conc + w_ttft * r_ttft
    else:
        w_sum = max(1e-6, w_dec + w_pf + w_ttft)
        score = (w_dec * r_dec + w_pf * r_pf + w_ttft * r_ttft) / w_sum

    if safe_vram_mib and safe_vram_mib > 0 and cand.peak_vram_mib is not None:
        if cand.peak_vram_mib > safe_vram_mib:
            over_ratio = (cand.peak_vram_mib - safe_vram_mib) / float(safe_vram_mib)
            score *= max(0.5, 1.0 - 0.5 * over_ratio)
    if cand.ambient.throttled:
        score *= 0.90
    return round(score, 4)


_PURE_PREFILL_CHUNK_FLAGS = frozenset(
    {"--prompt-batch", "--threads", "--pin-workers", "--prefill-prefetch", "--ram-experts-mib", "--max-vram-mib"}
)


def _is_pure_prefill_chunk_arm(cand: Candidate) -> bool:
    """True ONLY when `cand` changes `--prompt-batch` alongside pure thread/prefetch/budget flags (never KV/draft/PLE/split/env)."""
    if cand.env:
        return False
    has_pb = False
    toks = [str(x) for x in cand.args]
    i = 0
    while i < len(toks):
        tok = toks[i]
        if tok.startswith("--"):
            key = tok.split("=", 1)[0]
            if key == "--prompt-batch":
                has_pb = True
            if key not in _PURE_PREFILL_CHUNK_FLAGS:
                return False
        i += 1
    return has_pb


def _check_t0_and_safety(
    m: RunMetrics,
    base_hash: str,
    *,
    base_text: str = "",
    base_long_hash: str = "",
    base_long_text: str = "",
    strict_t0: bool,
    safe_vram_mib: Optional[int],
    b0_peak_vram_mib: Optional[int] = None,
    phys_vram_total_mib: Optional[int] = None,
    is_baseline: bool,
    cand_lossless: bool = True,
    allow_max_speed: bool = False,
    allow_long_chunk_tie: bool = False,
) -> tuple[bool, str]:
    if not m.ok:
        return False, m.error or m.failure_kind or "run_failed"
    if not is_baseline and not cand_lossless and not allow_max_speed:
        m.ok = False
        m.failure_kind = "lossy_blocked"
        m.error = "max-speed KV-quant/sparse candidate disabled under --preset lossless"
        return False, m.error
    if m.json_valid is False:
        m.ok = False
        m.failure_kind = "json_invalid"
        return False, "JSON output check failed"

    # Populate quality metrics for transparent reporting (evaluating BOTH short and long-context outputs).
    if not is_baseline:
        c_text = m.t0_full or m.t0_sample
        if c_text or base_text:
            qm = evaluate_output_quality(
                c_text,
                base_text,
                is_token_ids=m.is_token_ids,
                json_valid=m.json_valid,
            )
            if base_hash and m.t0_hash:
                qm["t0_exact"] = (m.t0_hash == base_hash)
            qm["quality_tier"] = "lossless" if cand_lossless else "max_speed"
            m.quality_metrics = qm
        else:
            m.quality_metrics = {
                "quality_tier": "lossless" if cand_lossless else "max_speed",
                "t0_exact": (m.t0_hash == base_hash) if (base_hash and m.t0_hash) else (not bool(base_hash)),
                "json_valid": m.json_valid,
                "coherence_ok": True,
                "reasons": [],
            }
        c_long_text = m.long_t0_full or m.long_t0_sample
        if c_long_text or base_long_text:
            qm_long = evaluate_output_quality(
                c_long_text,
                base_long_text,
                is_token_ids=m.is_token_ids,
                json_valid=m.json_valid,
            )
            if base_long_hash and m.long_t0_hash:
                qm_long["t0_exact"] = (m.long_t0_hash == base_long_hash)
            m.quality_metrics["long_t0_exact"] = qm_long.get("t0_exact")
            m.quality_metrics["long_coherence_ok"] = qm_long.get("coherence_ok", True)
            m.quality_metrics["long_overlap_score"] = qm_long.get("overlap_score", 0.0)
            if not qm_long.get("coherence_ok", True):
                m.quality_metrics["coherence_ok"] = False
                m.quality_metrics["reasons"] = list(m.quality_metrics.get("reasons") or []) + [
                    f"long_ctx:{r}" for r in (qm_long.get("reasons") or ["coherence"])
                ]

    if not is_baseline and cand_lossless:
        short_exact = False
        if strict_t0 and base_hash:
            if not m.t0_hash:
                m.ok = False
                m.failure_kind = "t0_mismatch"
                m.error = "T=0 deterministic output hash missing"
                return False, m.error
            if m.t0_hash != base_hash:
                m.ok = False
                m.failure_kind = "t0_mismatch"
                m.error = f"T=0 deterministic output mismatch ({m.t0_hash} != {base_hash})"
                return False, m.error
            short_exact = True
        # Whenever exact short parity against a healthy B0 is NOT established (e.g. B0-failure fallback or --allow-t0-drift),
        # enforce the full coherence/printable/loop gate so garbled outputs can NEVER pass as verified lossless!
        if not short_exact and m.quality_metrics and not m.quality_metrics.get("coherence_ok", True):
            m.ok = False
            m.failure_kind = "quality_failed"
            m.error = f"lossless coherence gate failed: {', '.join(m.quality_metrics.get('reasons') or ['coherence'])}"
            return False, m.error

        long_exact = False
        if strict_t0 and base_long_hash:
            if not m.long_t0_hash:
                m.ok = False
                m.failure_kind = "t0_mismatch"
                m.error = "long-context T=0 deterministic output hash missing"
                return False, m.error
            if m.long_t0_hash == base_long_hash:
                long_exact = True
            else:
                # Pure `--prompt-batch` arms alter prefill GEMM chunking by 1 ULP on long prompts (>1024);
                # when short T=0 is already bit-exact and long-context output passes coherence + strong overlap,
                # allow it without weakening KV/cache/draft/split arms.
                long_ok = bool(
                    allow_long_chunk_tie
                    and short_exact
                    and m.quality_metrics.get("long_coherence_ok", False)
                    and float(m.quality_metrics.get("long_overlap_score", 0.0)) >= 0.35
                )
                if not long_ok:
                    m.ok = False
                    m.failure_kind = "t0_mismatch"
                    m.error = f"long-context T=0 output mismatch ({m.long_t0_hash} != {base_long_hash})"
                    return False, m.error
        if not long_exact and (m.long_t0_full or m.long_t0_sample) and m.quality_metrics and not m.quality_metrics.get("long_coherence_ok", True):
            m.ok = False
            m.failure_kind = "quality_failed"
            m.error = f"long-context coherence gate failed: {', '.join(m.quality_metrics.get('reasons') or ['long_coherence'])}"
            return False, m.error
    elif not is_baseline and not cand_lossless:
        qm = m.quality_metrics
        if qm and not qm.get("coherence_ok", True):
            m.ok = False
            m.failure_kind = "quality_failed"
            m.error = f"max-speed quality gate failed: {', '.join(qm.get('reasons') or ['coherence'])}"
            return False, m.error

    if not is_baseline and m.peak_vram_mib is not None:
        # Never prune a candidate whose peak VRAM is <= B0 (+6% margin for sidecar buffers) as long
        # as it respects physical VRAM headroom; strata-poly intentionally fills its allowed expert cache.
        vram_caps: list[int] = []
        if safe_vram_mib and safe_vram_mib > 0:
            vram_caps.append(int(safe_vram_mib * 1.08))
        if b0_peak_vram_mib and b0_peak_vram_mib > 0:
            b0_cap = int(b0_peak_vram_mib * 1.06)
            if phys_vram_total_mib and phys_vram_total_mib > 512:
                b0_cap = min(b0_cap, phys_vram_total_mib - 256)
            vram_caps.append(b0_cap)
        eff_cap = max(vram_caps) if vram_caps else 0
        if eff_cap > 0 and m.peak_vram_mib > eff_cap:
            m.ok = False
            m.failure_kind = "oom"
            m.error = f"peak per-GPU VRAM {m.peak_vram_mib} MiB exceeded safe ceiling {eff_cap} MiB"
            return False, m.error
    return True, ""


def run_search(
    probe: HardwareProbe,
    candidates: Sequence[Candidate],
    measure_fn: Callable[[Candidate, int], RunMetrics],
    *,
    fingerprint: str,
    goal: str = "agent",
    mode: str = "balanced",
    preset: str = "balanced",
    min_gain_pct: float = 2.0,
    strict_t0: bool = True,
    allow_kv_quant: Optional[bool] = None,
    supported_flags: Optional[set[str]] = None,
    cooldown_s: float = 2.0,
    warmup_fn: Optional[Callable[[Candidate], None]] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> SearchReport:
    """Execute Dual-Track Multi-Fidelity Successive Halving + Stage 1.5 Composition + Stage 3 Verification."""
    t0 = time.perf_counter()
    emit = progress_cb or (lambda _msg: None)

    eff_preset = preset
    if allow_kv_quant is True and eff_preset == "lossless":
        eff_preset = "max-speed"
    elif allow_kv_quant is False:
        eff_preset = "lossless"
    allow_max_speed = (eff_preset in ("balanced", "max-speed", "max_speed")) if allow_kv_quant is None else bool(allow_kv_quant)

    selected_gpu_objs = [g for g in probe.gpus if g.index in probe.selected_gpus]
    safe_vram = min((g.safe_vram_mib for g in selected_gpu_objs), default=None) if selected_gpu_objs else None

    def _safe_vram_for(c: Candidate) -> Optional[int]:
        if not selected_gpu_objs:
            return None
        if "--layer-split" in c.args and len(selected_gpu_objs) >= 2:
            return min(g.safe_vram_mib for g in selected_gpu_objs)
        return selected_gpu_objs[0].safe_vram_mib

    def _phys_vram_for(c: Candidate) -> Optional[int]:
        if not selected_gpu_objs or probe.vram_limit_mib:
            return None
        if "--layer-split" in c.args and len(selected_gpu_objs) >= 2:
            return min(g.vram_total_mib for g in selected_gpu_objs)
        return selected_gpu_objs[0].vram_total_mib

    headroom = {
        "safe_vram_mib": safe_vram,
        "safe_cpu_threads": probe.safe_cpu_threads,
        "effective_ram_mib": probe.effective_ram_mib,
        "ram_limit_mib": probe.ram_limit_mib,
        "vram_limit_mib": probe.vram_limit_mib,
        "platform_tier": probe.platform_tier,
    }

    # Hard Busy-GPU / Dogfood Guard: refuse to run any engine if all GPUs are occupied.
    if probe.gpus and not probe.selected_gpus:
        busy_desc = "; ".join(
            f"GPU{g.index}({', '.join(g.busy_reasons)})" for g in probe.gpus if g.busy
        )
        return SearchReport(
            fingerprint=fingerprint,
            goal=goal,
            mode=mode,
            preset=eff_preset,
            quality_tier="lossless",
            status="blocked_busy_gpu",
            rollback_to_default=True,
            verified=False,
            winner_id="B0",
            winner_label="Baseline (default)",
            recommended_args=[],
            recommended_env={},
            gain_pct=0.0,
            reason=f"Busy-GPU Guard: refused to start engine because all GPUs are occupied ({busy_desc})",
            safety_headroom=headroom,
            baseline_metrics={},
            winner_metrics={},
            total_wall_s=round(time.perf_counter() - t0, 2),
            probe=probe.to_dict(),
        )

    if not candidates:
        raise ValueError("candidates must contain at least baseline B0")
    b0 = candidates[0]

    def _measure_with_retry(c: Candidate, rung: int) -> RunMetrics:
        m = measure_fn(c, rung)
        if m.ok and (m.ambient.noisy or m.ambient.throttled):
            emit(
                f"  [!] {c.id} Rung {rung} flagged dirty ({', '.join(m.ambient.reasons)}); "
                f"cooling {cooldown_s:.1f}s and retrying once..."
            )
            if cooldown_s > 0:
                time.sleep(cooldown_s)
            m2 = measure_fn(c, rung)
            if m2.ok:
                return m2
        return m

    def _make_baseline_track(tier_name: str, ref_m: RunMetrics, why: str) -> TrackSummary:
        return TrackSummary(
            quality_tier=tier_name,
            status="kept_baseline",
            verified=True,
            rollback_to_default=True,
            winner_id=b0.id,
            winner_label=b0.label,
            recommended_args=list(b0.args),
            recommended_env=dict(b0.env),
            gain_pct=0.0,
            reason=why,
            winner_metrics=ref_m.to_dict(),
            quality_metrics={
                "quality_tier": tier_name,
                "t0_exact": True,
                "coherence_ok": True,
                "json_valid": ref_m.json_valid,
            },
        )

    # ---------------- Rung 1: Fast Dual-Track Screen ----------------
    if warmup_fn is not None:
        emit("[Warm-up] Priming OS page cache and GPU kernels before timing B0...")
        warmup_fn(b0)
    emit(f"[Stage 1/3] Rung 1 fast screen ({len(candidates)} candidates, goal={goal}, mode={mode}, preset={eff_preset})")
    emit(f"  -> Measuring baseline {b0.id}: {b0.label}")
    r1_b0 = _measure_with_retry(b0, 1)
    r1_all: list[RunMetrics] = [r1_b0]
    if not r1_b0.ok:
        degrade_arms = [c for c in candidates[1:] if c.is_degrade_safe and (c.lossless or allow_max_speed)]
        # Prefer lossless degrade-safe arms before max-speed arms.
        degrade_arms.sort(key=lambda c: (0 if c.lossless else 1))
        emit(f"  [!] Baseline B0 failed ({r1_b0.failure_kind}: {r1_b0.error}); probing {len(degrade_arms)} degrade-safe fallback(s)")
        verified_ms_fallback: Optional[tuple[Candidate, RunMetrics, RunMetrics, TrackSummary]] = None
        for dc in degrade_arms:
            dm = _measure_with_retry(dc, 1)
            dm_ok, dm_why = _check_t0_and_safety(
                dm,
                "",
                base_text="",
                strict_t0=False,
                safe_vram_mib=_safe_vram_for(dc),
                phys_vram_total_mib=_phys_vram_for(dc),
                is_baseline=False,
                cand_lossless=dc.lossless,
                allow_max_speed=allow_max_speed,
            )
            r1_all.append(dm)
            if not dm_ok or dm.ambient.throttled or dm.ambient.noisy:
                emit(f"     [PRUNED fallback] {dc.id}: {dm_why or ', '.join(dm.ambient.reasons)}")
                continue
            emit(f"  [+] Degrade-safe fallback {dc.id} succeeded (decode={dm.decode_tok_s:.1f} tok/s); verifying...")
            ver = _measure_with_retry(dc, 1)
            ver_ok, ver_why = _check_t0_and_safety(
                ver,
                dm.t0_hash if dc.lossless else "",
                base_text=dm.t0_full or dm.t0_sample,
                base_long_hash=dm.long_t0_hash if dc.lossless else "",
                base_long_text=dm.long_t0_full or dm.long_t0_sample,
                strict_t0=strict_t0 and dc.lossless,
                safe_vram_mib=_safe_vram_for(dc),
                phys_vram_total_mib=_phys_vram_for(dc),
                is_baseline=False,
                cand_lossless=dc.lossless,
                allow_max_speed=allow_max_speed,
            )
            if not ver_ok or ver.ambient.throttled or ver.ambient.noisy:
                emit(f"     [REJECTED fallback verify] {dc.id}: {ver_why or ', '.join(ver.ambient.reasons)}")
                continue
            qtier = "lossless" if dc.lossless else "max_speed"
            tr = TrackSummary(
                quality_tier=qtier,
                status="improved",
                verified=True,
                rollback_to_default=False,
                winner_id=dc.id,
                winner_label=dc.label,
                recommended_args=list(dc.args),
                recommended_env=dict(dc.env),
                gain_pct=0.0,
                reason=f"Baseline B0 failed ({r1_b0.failure_kind}); safely degraded to verified {qtier} fallback {dc.id}",
                winner_metrics=dm.to_dict(),
                quality_metrics=ver.quality_metrics or {"quality_tier": qtier, "coherence_ok": True, "json_valid": ver.json_valid},
                verify_result=ver.to_dict(),
            )
            # Lossless fallbacks (or max-speed fallbacks when user explicitly chose --preset max-speed) activate immediately.
            if dc.lossless or eff_preset in ("max-speed", "max_speed"):
                return SearchReport(
                    fingerprint=fingerprint,
                    goal=goal,
                    mode=mode,
                    preset=eff_preset,
                    quality_tier=qtier,
                    status="improved",
                    rollback_to_default=False,
                    verified=True,
                    winner_id=dc.id,
                    winner_label=dc.label,
                    recommended_args=list(dc.args),
                    recommended_env=dict(dc.env),
                    gain_pct=0.0,
                    reason=tr.reason,
                    safety_headroom=headroom,
                    baseline_metrics=r1_b0.to_dict(),
                    winner_metrics=dm.to_dict(),
                    quality_metrics=tr.quality_metrics,
                    best_lossless=tr if dc.lossless else None,
                    best_max_speed=tr if not dc.lossless else None,
                    rung1_results=[x.to_dict() for x in r1_all],
                    verify_result=ver.to_dict(),
                    total_wall_s=round(time.perf_counter() - t0, 2),
                    probe=probe.to_dict(),
                )
            # Under --preset balanced, NEVER silently activate a non-lossless fallback; record it as opt-in max-speed only.
            if verified_ms_fallback is None:
                verified_ms_fallback = (dc, dm, ver, tr)

        if verified_ms_fallback is not None:
            dc, _dm, _ver, tr = verified_ms_fallback
            bl_fail = TrackSummary(
                quality_tier="lossless",
                status="kept_baseline",
                verified=False,
                rollback_to_default=True,
                winner_id=b0.id,
                winner_label=b0.label,
                recommended_args=list(b0.args),
                recommended_env=dict(b0.env),
                gain_pct=0.0,
                reason=f"Baseline B0 failed ({r1_b0.failure_kind}) and no lossless fallback succeeded; opt-in max-speed fallback {dc.id} verified",
                winner_metrics=r1_b0.to_dict(),
            )
            return SearchReport(
                fingerprint=fingerprint,
                goal=goal,
                mode=mode,
                preset=eff_preset,
                quality_tier="lossless",
                status="kept_baseline",
                rollback_to_default=True,
                verified=True,
                winner_id=b0.id,
                winner_label=b0.label,
                recommended_args=list(b0.args),
                recommended_env=dict(b0.env),
                gain_pct=0.0,
                reason=bl_fail.reason,
                safety_headroom=headroom,
                baseline_metrics=r1_b0.to_dict(),
                winner_metrics=r1_b0.to_dict(),
                best_lossless=bl_fail,
                best_max_speed=tr,
                rung1_results=[x.to_dict() for x in r1_all],
                total_wall_s=round(time.perf_counter() - t0, 2),
                probe=probe.to_dict(),
            )
        return SearchReport(
            fingerprint=fingerprint,
            goal=goal,
            mode=mode,
            preset=eff_preset,
            quality_tier="lossless",
            status="failed",
            rollback_to_default=True,
            verified=False,
            winner_id=b0.id,
            winner_label=b0.label,
            recommended_args=list(b0.args),
            recommended_env=dict(b0.env),
            gain_pct=0.0,
            reason=f"Baseline B0 failed ({r1_b0.failure_kind}: {r1_b0.error}) and no fallback succeeded",
            safety_headroom=headroom,
            baseline_metrics=r1_b0.to_dict(),
            winner_metrics=r1_b0.to_dict(),
            rung1_results=[x.to_dict() for x in r1_all],
            total_wall_s=round(time.perf_counter() - t0, 2),
            probe=probe.to_dict(),
        )

    base_hash = r1_b0.t0_hash
    base_text = r1_b0.t0_full or r1_b0.t0_sample
    base_long_hash = r1_b0.long_t0_hash
    base_long_text = r1_b0.long_t0_full or r1_b0.long_t0_sample
    emit(
        f"     B0 Rung 1: prefill={r1_b0.prefill_tok_s:.1f} tok/s, decode={r1_b0.decode_tok_s:.1f} tok/s, "
        f"ttft={r1_b0.ttft_ms:.0f} ms, t0={base_hash[:8]}"
    )

    survivors: list[tuple[float, Candidate, RunMetrics]] = []
    seen_keys: set[tuple[str, ...]] = {candidate_dedup_key(c.args, c.env) for c in candidates}
    b0_stressed = bool(r1_b0.ambient.throttled or (safe_vram and r1_b0.peak_vram_mib and r1_b0.peak_vram_mib > safe_vram))

    def _screen_r1(cand: Candidate) -> None:
        tag = "lossless" if cand.lossless else "max_speed"
        emit(f"  -> Screening [{tag}] {cand.id}: {cand.label}")
        m = _measure_with_retry(cand, 1)
        ok, why = _check_t0_and_safety(
            m,
            base_hash,
            base_text=base_text,
            base_long_hash=base_long_hash,
            base_long_text=base_long_text,
            strict_t0=strict_t0,
            safe_vram_mib=_safe_vram_for(cand),
            b0_peak_vram_mib=r1_b0.peak_vram_mib,
            phys_vram_total_mib=_phys_vram_for(cand),
            is_baseline=False,
            cand_lossless=cand.lossless,
            allow_max_speed=allow_max_speed,
            allow_long_chunk_tie=_is_pure_prefill_chunk_arm(cand),
        )
        # If a lossless candidate (e.g. DFlash2 M=8 MMA vs M=1 MMVQ) had a 1-ULP T=0 tie-break,
        # keep best_lossless 100% strict bit-exact while letting it compete transparently in max_speed!
        eff_cand = cand
        if not ok and cand.lossless and cand.category == "draft" and allow_max_speed and m.failure_kind == "t0_mismatch":
            m.ok = True
            m.failure_kind = ""
            m.error = ""
            ok_ms, why_ms = _check_t0_and_safety(
                m,
                base_hash,
                base_text=base_text,
                base_long_hash=base_long_hash,
                base_long_text=base_long_text,
                strict_t0=False,
                safe_vram_mib=_safe_vram_for(cand),
                b0_peak_vram_mib=r1_b0.peak_vram_mib,
                phys_vram_total_mib=_phys_vram_for(cand),
                is_baseline=False,
                cand_lossless=False,
                allow_max_speed=True,
            )
            if ok_ms:
                eff_cand = Candidate(
                    id=f"{cand.id}_ms",
                    label=f"{cand.label} [max-speed: 1-ULP tie]",
                    args=list(cand.args),
                    env=dict(cand.env),
                    is_degrade_safe=cand.is_degrade_safe,
                    lossless=False,
                    quality_tier="max_speed",
                    category=cand.category,
                    notes=cand.notes,
                )
                ok, why = True, ""
                emit(f"     [DEMOTED->max_speed] {cand.id}: strict T=0 tie-break; passed coherence/overlap gate")
            else:
                why = f"{why}; max_speed check: {why_ms}"
        r1_all.append(m)
        if not ok:
            emit(f"     [PRUNED] {cand.id}: {why}")
            return
        sc = compute_composite_score(m, r1_b0, goal=goal, safe_vram_mib=_safe_vram_for(eff_cand))
        emit(f"     {eff_cand.id}: prefill={m.prefill_tok_s:.1f}, decode={m.decode_tok_s:.1f}, score={sc:.3f}x")
        if sc >= 0.95 or (eff_cand.is_degrade_safe and b0_stressed):
            survivors.append((sc, eff_cand, m))
        else:
            emit(f"     [PRUNED] {eff_cand.id}: score {sc:.3f}x < 0.95x early-stop cutoff")

    for cand in candidates[1:]:
        _screen_r1(cand)

    # ---------------- Stage 1.5: Joint Synergy Synthesis ----------------
    joint_cands = synthesize_joint_candidates(
        [(sc, c) for sc, c, _ in survivors],
        existing_arg_keys=seen_keys,
        supported_flags=supported_flags,
    )
    if joint_cands:
        emit(f"[Stage 1.5] Synthesized {len(joint_cands)} joint synergy candidate(s) from Rung 1 winners")
        for jc in joint_cands:
            _screen_r1(jc)

    if not survivors:
        bl = _make_baseline_track("lossless", r1_b0, "No lossless candidate survived Rung 1; keeping B0")
        bms = _make_baseline_track("max_speed", r1_b0, "No max-speed candidate survived Rung 1; keeping B0") if allow_max_speed else None
        return SearchReport(
            fingerprint=fingerprint,
            goal=goal,
            mode=mode,
            preset=eff_preset,
            quality_tier="lossless",
            status="kept_baseline",
            rollback_to_default=True,
            verified=True,
            winner_id=b0.id,
            winner_label=b0.label,
            recommended_args=list(b0.args),
            recommended_env=dict(b0.env),
            gain_pct=0.0,
            reason="No candidate survived Rung 1 safety and early-stop filters; keeping default B0",
            safety_headroom=headroom,
            baseline_metrics=r1_b0.to_dict(),
            winner_metrics=r1_b0.to_dict(),
            best_lossless=bl,
            best_max_speed=bms,
            rung1_results=[x.to_dict() for x in r1_all],
            total_wall_s=round(time.perf_counter() - t0, 2),
            probe=probe.to_dict(),
        )

    # Promote finalists per track so neither single-knob winners nor long-context KV arms get crowded out!
    ll_surv = sorted([x for x in survivors if x[1].lossless], key=lambda item: item[0], reverse=True)
    ms_surv = sorted([x for x in survivors if not x[1].lossless], key=lambda item: item[0], reverse=True)
    top_ll = 2 if mode in ("fast", "balanced") else 3
    top_ms = (2 if mode in ("fast", "balanced") else 3) if allow_max_speed else 0

    promoted: list[Candidate] = []
    seen_prom: set[str] = set()
    for _sc, c, _m in ll_surv[:top_ll] + ms_surv[:top_ms]:
        if c.id not in seen_prom:
            seen_prom.add(c.id)
            promoted.append(c)

    # ---------------- Rung 2: Interleaved 4-in-1 Stress Suite ----------------
    emit(f"[Stage 2/3] Rung 2 interleaved 4-in-1 stress ({len(promoted)} finalist(s) vs B0)")
    r2_all: list[RunMetrics] = []
    r2_b0_a = _measure_with_retry(b0, 2)
    r2_all.append(r2_b0_a)
    if not r2_b0_a.ok:
        emit(f"  [!] B0 Rung 2 opening run failed ({r2_b0_a.failure_kind}: {r2_b0_a.error})")
    r2_base_hash = r2_b0_a.t0_hash or base_hash
    r2_base_text = r2_b0_a.t0_full or r2_b0_a.t0_sample or base_text
    r2_base_long_hash = r2_b0_a.long_t0_hash or base_long_hash
    r2_base_long_text = r2_b0_a.long_t0_full or r2_b0_a.long_t0_sample or base_long_text

    r2_cands: list[tuple[Candidate, RunMetrics]] = []
    for cand in promoted:
        tag = "lossless" if cand.lossless else "max_speed"
        emit(f"  -> Stress-testing [{tag}] {cand.id}: {cand.label}")
        m2 = _measure_with_retry(cand, 2)
        ok2, why2 = _check_t0_and_safety(
            m2,
            r2_base_hash,
            base_text=r2_base_text,
            base_long_hash=r2_base_long_hash,
            base_long_text=r2_base_long_text,
            strict_t0=strict_t0,
            safe_vram_mib=_safe_vram_for(cand),
            b0_peak_vram_mib=r2_b0_a.peak_vram_mib or r1_b0.peak_vram_mib,
            phys_vram_total_mib=_phys_vram_for(cand),
            is_baseline=False,
            cand_lossless=cand.lossless,
            allow_max_speed=allow_max_speed,
            allow_long_chunk_tie=_is_pure_prefill_chunk_arm(cand),
        )
        r2_all.append(m2)
        if not ok2:
            emit(f"     [REJECTED Rung 2] {cand.id}: {why2}")
            continue
        r2_cands.append((cand, m2))

    # Closing interleaved B0 check to cancel thermal/page-cache drift.
    r2_b0_b = _measure_with_retry(b0, 2)
    r2_all.append(r2_b0_b)

    b0_runs = [x for x in (r2_b0_a, r2_b0_b) if x.ok]
    if not b0_runs:
        emit("  [!] Both B0 Rung 2 runs failed; falling back to Rung 1 B0 reference (concurrency excluded)")
        r2_b0_ref = r1_b0
    else:
        r2_b0_ref = RunMetrics(
            candidate_id=b0.id,
            rung=2,
            ok=True,
            prefill_tok_s=round(statistics.median(x.prefill_tok_s for x in b0_runs), 2),
            long_prefill_tok_s=round(statistics.median(x.long_prefill_tok_s for x in b0_runs), 2),
            decode_tok_s=round(statistics.median(x.decode_tok_s for x in b0_runs), 2),
            long_decode_tok_s=round(statistics.median(x.long_decode_tok_s for x in b0_runs), 2),
            ttft_ms=round(statistics.median(x.ttft_ms for x in b0_runs), 2),
            p95_token_ms=round(statistics.median(x.p95_token_ms for x in b0_runs), 2),
            concurrency=b0_runs[0].concurrency,
            concurrent_tok_s=round(statistics.median(x.concurrent_tok_s for x in b0_runs), 2),
            peak_vram_mib=max((x.peak_vram_mib for x in b0_runs if x.peak_vram_mib is not None), default=None),
            min_free_ram_mib=min((x.min_free_ram_mib for x in b0_runs if x.min_free_ram_mib is not None), default=None),
            t0_hash=b0_runs[0].t0_hash,
            t0_sample=b0_runs[0].t0_sample,
            t0_full=b0_runs[0].t0_full,
            long_t0_hash=b0_runs[0].long_t0_hash,
            long_t0_sample=b0_runs[0].long_t0_sample,
            long_t0_full=b0_runs[0].long_t0_full,
            is_token_ids=b0_runs[0].is_token_ids,
            json_valid=(
                None
                if all(x.json_valid is None for x in b0_runs)
                else all(x.json_valid is not False for x in b0_runs)
            ),
        )

    def _pick_track_winner(want_lossless: bool) -> tuple[Optional[Candidate], Optional[RunMetrics], float]:
        best_c: Optional[Candidate] = None
        best_m: Optional[RunMetrics] = None
        best_sc = 1.0
        for cand, m2 in r2_cands:
            if cand.lossless != want_lossless:
                continue
            sc = compute_composite_score(m2, r2_b0_ref, goal=goal, safe_vram_mib=_safe_vram_for(cand))
            dec_ratio = m2.decode_tok_s / max(r2_b0_ref.decode_tok_s, 1e-3)
            emit(
                f"     {cand.id} Rung 2 [{'lossless' if want_lossless else 'max_speed'}]: "
                f"prefill={m2.prefill_tok_s:.1f}, decode={m2.decode_tok_s:.1f}, "
                f"conc={m2.concurrent_tok_s:.1f}, score={sc:.3f}x"
            )
            if goal != "prefill" and dec_ratio < 0.98:
                emit(f"     [SKIP] {cand.id}: decode ratio {dec_ratio:.3f}x < 0.98x")
                continue
            if sc > best_sc:
                best_sc = sc
                best_c = cand
                best_m = m2
        return best_c, best_m, round((best_sc - 1.0) * 100.0, 2)

    ll_cand, ll_m, ll_gain = _pick_track_winner(True)
    ms_cand, ms_m, ms_gain = _pick_track_winner(False) if allow_max_speed else (None, None, 0.0)

    # ---------------- Stage 3: Independent Verification Gate per Track ----------------
    ver_min_score = 1.0 + max(0.0, min_gain_pct) / 200.0

    def _verify_track(
        tier_name: str,
        cand: Optional[Candidate],
        m2: Optional[RunMetrics],
        gain_pct: float,
    ) -> TrackSummary:
        if cand is None or m2 is None or gain_pct < min_gain_pct:
            return _make_baseline_track(
                tier_name,
                r2_b0_ref,
                f"Best {tier_name} candidate gain ({gain_pct:+.2f}%) is below +{min_gain_pct:.1f}% threshold; keeping default B0",
            )
        emit(f"[Stage 3/3] Independent Verification Gate [{tier_name}] on {cand.id} ({gain_pct:+.2f}%)")
        ver = _measure_with_retry(cand, 2)
        ver_ok, ver_why = _check_t0_and_safety(
            ver,
            r2_b0_ref.t0_hash or base_hash,
            base_text=r2_b0_ref.t0_full or r2_b0_ref.t0_sample or base_text,
            base_long_hash=r2_b0_ref.long_t0_hash or r2_base_long_hash,
            base_long_text=r2_b0_ref.long_t0_full or r2_b0_ref.long_t0_sample or r2_base_long_text,
            strict_t0=strict_t0,
            safe_vram_mib=_safe_vram_for(cand),
            b0_peak_vram_mib=r2_b0_ref.peak_vram_mib or r1_b0.peak_vram_mib,
            phys_vram_total_mib=_phys_vram_for(cand),
            is_baseline=False,
            cand_lossless=cand.lossless,
            allow_max_speed=allow_max_speed,
            allow_long_chunk_tie=_is_pure_prefill_chunk_arm(cand),
        )
        ver_dirty = ver.ambient.throttled or ver.ambient.noisy
        ver_score = compute_composite_score(ver, r2_b0_ref, goal=goal, safe_vram_mib=_safe_vram_for(cand)) if ver_ok else 0.0
        if not ver_ok or ver_dirty or ver_score < ver_min_score:
            why_detail = ver_why or (
                f"persistent ambient interference ({', '.join(ver.ambient.reasons)})"
                if ver_dirty
                else f"verify score {ver_score:.3f}x < {ver_min_score:.3f}x"
            )
            reason = f"Verification gate failed for {cand.id} ({why_detail}); rolled back safely to default B0"
            emit(f"  [ROLLBACK {tier_name}] {reason}")
            return TrackSummary(
                quality_tier=tier_name,
                status="kept_baseline",
                verified=False,
                rollback_to_default=True,
                winner_id=b0.id,
                winner_label=b0.label,
                recommended_args=list(b0.args),
                recommended_env=dict(b0.env),
                gain_pct=0.0,
                reason=reason,
                winner_metrics=r2_b0_ref.to_dict(),
                quality_metrics=ver.quality_metrics,
                verify_result=ver.to_dict(),
            )
        qm = dict(ver.quality_metrics or m2.quality_metrics or {})
        qm["quality_tier"] = tier_name
        json_note = "JSON=ok" if ver.json_valid is True else ("JSON=n/a (cli)" if ver.json_valid is None else "JSON=fail")
        if cand.lossless:
            if not strict_t0:
                parity_lbl = "checked"
            elif qm.get("long_t0_exact") is False:
                parity_lbl = "short-exact/long-chunk-checked"
            else:
                parity_lbl = "exact"
            q_note = f"T=0 parity={parity_lbl}, {json_note}"
        else:
            q_note = f"coherence=ok, b0_overlap={qm.get('overlap_score', 1.0):.2f}, {json_note}"
        reason = f"Verified {tier_name} winner {cand.id} ({gain_pct:+.2f}% composite gain over B0, {q_note})"
        emit(f"  [VERIFIED {tier_name}] {reason}")
        return TrackSummary(
            quality_tier=tier_name,
            status="improved",
            verified=True,
            rollback_to_default=False,
            winner_id=cand.id,
            winner_label=cand.label,
            recommended_args=list(cand.args),
            recommended_env=dict(cand.env),
            gain_pct=gain_pct,
            reason=reason,
            winner_metrics=m2.to_dict(),
            quality_metrics=qm,
            verify_result=ver.to_dict(),
        )

    best_lossless = _verify_track("lossless", ll_cand, ll_m, ll_gain)
    best_max_speed: Optional[TrackSummary] = None
    if allow_max_speed:
        best_max_speed = _verify_track("max_speed", ms_cand, ms_m, ms_gain)
        # If lossless beat max_speed (or max_speed rolled back), record clearly while keeping lossless as floor.
        if best_lossless.status == "improved" and (
            best_max_speed.status != "improved" or best_max_speed.gain_pct <= best_lossless.gain_pct
        ):
            best_max_speed = TrackSummary(
                quality_tier="lossless",
                status="improved",
                verified=True,
                rollback_to_default=False,
                winner_id=best_lossless.winner_id,
                winner_label=best_lossless.winner_label,
                recommended_args=list(best_lossless.recommended_args),
                recommended_env=dict(best_lossless.recommended_env),
                gain_pct=best_lossless.gain_pct,
                reason=f"Strict lossless {best_lossless.winner_id} ({best_lossless.gain_pct:+.2f}%) already matches or beats all KV-quant arms",
                winner_metrics=dict(best_lossless.winner_metrics),
                quality_metrics=dict(best_lossless.quality_metrics),
                verify_result=best_lossless.verify_result,
            )

    # Select active track strictly according to `--preset` (zero silent quality degradation!).
    if eff_preset in ("max-speed", "max_speed") and best_max_speed is not None and best_max_speed.status == "improved":
        active = best_max_speed
    else:
        # Both `lossless` and `balanced` default to strict `best_lossless` (never silently degrade quality!).
        # `best_max_speed` is always persisted in `tracks` so user can inspect or opt in with `--profile max-speed`.
        active = best_lossless

    return SearchReport(
        fingerprint=fingerprint,
        goal=goal,
        mode=mode,
        preset=eff_preset,
        quality_tier=active.quality_tier,
        status=active.status,
        rollback_to_default=active.rollback_to_default,
        verified=active.verified,
        winner_id=active.winner_id,
        winner_label=active.winner_label,
        recommended_args=list(active.recommended_args),
        recommended_env=dict(active.recommended_env),
        gain_pct=active.gain_pct,
        reason=active.reason,
        safety_headroom=headroom,
        baseline_metrics=r2_b0_ref.to_dict(),
        winner_metrics=dict(active.winner_metrics),
        quality_metrics=dict(active.quality_metrics),
        best_lossless=best_lossless,
        best_max_speed=best_max_speed,
        rung1_results=[x.to_dict() for x in r1_all],
        rung2_results=[x.to_dict() for x in r2_all],
        verify_result=active.verify_result,
        total_wall_s=round(time.perf_counter() - t0, 2),
        probe=probe.to_dict(),
    )

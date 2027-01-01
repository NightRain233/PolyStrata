"""One-command CLI for PolyStrata Auto-Tuner v2 (`polystrata tune` / `tools/autotune.py`).

Supports zero-arg auto-discovery of installed `strata-*.json` configs and companion DFlash2/MTP
drafters, dual-track optimization (`best_lossless` + `best_max_speed`), `--preset`, `--ram-limit-mb`,
`--vram-limit-mb`, Busy-GPU Guard, and machine-readable JSON for `localmodels`/`Linger`.
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import contextlib
import json
import os
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from serve.autotune.planner import discover_supported_flags, plan_candidates
from serve.autotune.probe import HardwareProbe, hardware_fingerprint, probe_hardware
from serve.autotune.runner import EngineRunner
from serve.autotune.search import SearchReport, TrackSummary, run_search
from serve.autotune.store import (
    DEFAULT_PROFILE_PATH,
    ProfileStore,
    discover_companion_assets,
    discover_installed_config,
    resolve_config_paths,
)


@contextlib.contextmanager
def _gpu_flocks(lock_paths: Sequence[Path], *, quiet: bool = False) -> Iterator[None]:
    """POSIX flock guard on shared Linux GPU servers (sorted acquisition, no truncation); no-op on Windows."""
    if not lock_paths or os.name == "nt":
        yield
        return
    import fcntl

    ordered = sorted({Path(p) for p in lock_paths}, key=str)
    handles: list[Any] = []
    try:
        for lp in ordered:
            lp.parent.mkdir(parents=True, exist_ok=True)
            f = open(lp, "a+")
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if not quiet:
                    print(f"[Lock] Waiting for GPU lock {lp} ...", flush=True)
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            handles.append(f)
        yield
    finally:
        for f in reversed(handles):
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                f.close()
            except OSError:
                pass


def _fmt_num(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v) if v is not None else "-"


def _fmt_delta(bv: Any, wv: Any, *, invert: bool = False) -> str:
    if isinstance(bv, (int, float)) and isinstance(wv, (int, float)) and bv > 0:
        pct = ((wv - bv) / bv) * 100.0
        if invert:
            pct = -pct
        return f"{pct:+.1f}%"
    return "-"


def _format_comparison_table(report: SearchReport) -> str:
    b = report.baseline_metrics or {}
    ll: Optional[TrackSummary] = report.best_lossless
    ms: Optional[TrackSummary] = report.best_max_speed
    show_dual = (
        ll is not None
        and ms is not None
        and ms.winner_id != ll.winner_id
        and ms.status == "improved"
    )

    if show_dual and ll is not None and ms is not None:
        wm_ll = ll.winner_metrics or {}
        wm_ms = ms.winner_metrics or {}
        lines = [
            f"| Metric | Baseline (B0) | Lossless ({ll.winner_id}) | Max-Speed ({ms.winner_id}) |",
            "|---|---:|---:|---:|",
        ]
        for name, key, inv in (
            ("Prefill (tok/s)", "prefill_tok_s", False),
            ("Decode (tok/s)", "decode_tok_s", False),
            ("Concurrent (tok/s)", "concurrent_tok_s", False),
            ("TTFT (ms)", "ttft_ms", True),
            ("Peak VRAM (MiB)", "peak_vram_mib", False),
        ):
            bv, lv, mv = b.get(key), wm_ll.get(key), wm_ms.get(key)
            if bv is None and lv is None and mv is None:
                continue
            l_cell = f"{_fmt_num(lv)} ({_fmt_delta(bv, lv, invert=inv)})" if lv is not None else "-"
            m_cell = f"{_fmt_num(mv)} ({_fmt_delta(bv, mv, invert=inv)})" if mv is not None else "-"
            lines.append(f"| {name} | {_fmt_num(bv)} | {l_cell} | {m_cell} |")
        return "\n".join(lines)

    w = report.winner_metrics or {}
    rows = [
        ("Prefill (tok/s)", b.get("prefill_tok_s"), w.get("prefill_tok_s"), False),
        ("Decode (tok/s)", b.get("decode_tok_s"), w.get("decode_tok_s"), False),
        ("Concurrent (tok/s)", b.get("concurrent_tok_s"), w.get("concurrent_tok_s"), False),
        ("TTFT (ms)", b.get("ttft_ms"), w.get("ttft_ms"), True),
        ("Peak VRAM (MiB)", b.get("peak_vram_mib"), w.get("peak_vram_mib"), False),
    ]
    lines = [
        f"| Metric | Baseline (B0) | Winner ({report.winner_id}) | Delta |",
        "|---|---:|---:|---:|",
    ]
    for name, bv, wv, inv in rows:
        if bv is None and wv is None:
            continue
        lines.append(f"| {name} | {_fmt_num(bv)} | {_fmt_num(wv)} | {_fmt_delta(bv, wv, invert=inv)} |")
    return "\n".join(lines)


def _format_probe_summary(probe: HardwareProbe) -> str:
    lines = [
        f"Platform : {probe.os_name} ({probe.platform_tier}, backend={probe.backend})",
        f"CPU      : {probe.cpu_model} ({probe.cpu_physical}C/{probe.cpu_logical}T, safe_threads={probe.safe_cpu_threads})",
        f"RAM      : {probe.effective_ram_mib} MiB effective (host {probe.ram_total_mib} MiB, avail {probe.ram_available_mib} MiB)",
        f"Thermal  : {probe.thermal_state} | Probe: {probe.probe_ms:.0f} ms",
    ]
    if probe.disk_seq_mb_s is not None:
        lines.append(f"Disk I/O : seq {probe.disk_seq_mb_s:.0f} MB/s, rand4k {probe.disk_rand_mb_s or 0:.0f} MB/s")
    for g in probe.gpus:
        state = "BUSY" if g.busy else "IDLE"
        extra = f" [{'; '.join(g.busy_reasons)}]" if g.busy_reasons else ""
        lines.append(
            f"GPU {g.index}    : {g.name} ({g.sm_arch or g.vendor}) "
            f"{g.vram_used_mib}/{g.vram_total_mib} MiB (safe={g.safe_vram_mib} MiB) [{state}]{extra}"
        )
    lines.append(f"Selected : GPUs={probe.selected_gpus} (idle={probe.idle_gpu_indices}, busy={probe.busy_gpu_indices})")
    for w in probe.warnings:
        lines.append(f"Warning  : {w}")
    return "\n".join(lines)


def _format_env_inline(env: Optional[Mapping[str, str]]) -> str:
    if not env:
        return ""
    return " ".join(f"{k}={v}" for k, v in sorted((str(k), str(v)) for k, v in env.items()))


def _write_markdown_report(path: Path, report: SearchReport, saved_path: Optional[Path]) -> None:
    active_env = _format_env_inline(report.recommended_env)
    lines = [
        f"# PolyStrata Autotune v2 Report ({report.winner_id})",
        "",
        f"- **Status**: `{report.status}` (preset=`{report.preset}`, quality_tier=`{report.quality_tier}`, verified=`{report.verified}`, rollback=`{report.rollback_to_default}`)",
        f"- **Fingerprint**: `{report.fingerprint}`",
        f"- **Goal / Mode**: `{report.goal}` / `{report.mode}` ({report.total_wall_s:.1f}s)",
        f"- **Active Args**: `{' '.join(report.recommended_args) or '(default)'}`",
    ]
    if active_env:
        lines.append(f"- **Active Env**: `{active_env}`")
    lines.append(f"- **Reason**: {report.reason}")
    if report.best_lossless is not None:
        ll_env = _format_env_inline(report.best_lossless.recommended_env)
        ll_env_suffix = f" env=`{ll_env}`" if ll_env else ""
        lines.append(
            f"- **best_lossless**: `{report.best_lossless.winner_id}` ({report.best_lossless.gain_pct:+.1f}%) "
            f"`{' '.join(report.best_lossless.recommended_args) or '(default)'}`{ll_env_suffix}"
        )
    if report.best_max_speed is not None:
        ms_env = _format_env_inline(report.best_max_speed.recommended_env)
        ms_env_suffix = f" env=`{ms_env}`" if ms_env else ""
        lines.append(
            f"- **best_max_speed**: `{report.best_max_speed.winner_id}` ({report.best_max_speed.gain_pct:+.1f}%, "
            f"tier=`{report.best_max_speed.quality_tier}`) `{' '.join(report.best_max_speed.recommended_args) or '(default)'}`{ms_env_suffix}"
        )
    if saved_path:
        lines.append(f"- **Profile Saved**: `{saved_path}` (auto-applied on next `server.py` start)")
    lines.extend(["", "## Before / After", "", _format_comparison_table(report), ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="polystrata tune",
        description="Lightweight, zero-dependency Auto-Tuner v2 for PolyStrata (auto-discovers installed models).",
    )
    ap.add_argument("--probe-only", action="store_true", help="Run Stage 0 hardware probe only (zero VRAM touch)")
    ap.add_argument("--dry-run", action="store_true", help="Probe + print pruned candidate plan without launching engines")
    ap.add_argument("--fast", action="store_true", help="60-120s fast convergence preset (alias for --mode fast)")
    ap.add_argument("--mode", choices=("fast", "balanced", "full"), default="balanced",
                    help="fast (60-120s), balanced (default, 2-4m), full (5-8m full stress)")
    ap.add_argument("--preset", choices=("lossless", "balanced", "max-speed"), default="balanced",
                    help="lossless (strict T=0 only), balanced (default: compare both tracks, activate lossless), "
                         "max-speed (activate verified KV-quant/FP8 fastest track)")
    ap.add_argument("--goal", choices=("agent", "balanced", "decode", "prefill"), default="agent",
                    help="Optimization objective (default: agent)")
    ap.add_argument("--model-name", default=None, help="Installed model name filter for zero-arg auto-discovery")
    ap.add_argument("--engine", default=None, help="Path to strata-poly executable (auto-discovered if omitted)")
    ap.add_argument("--model", default=None, help="Path to local GGUF model file (auto-discovered if omitted)")
    ap.add_argument("--draft-model", default=None, help="Optional explicit MTP/DFlash2 draft path")
    ap.add_argument("--no-auto-draft", action="store_true", help="Do not auto-discover companion DFlash2/MTP drafters")
    ap.add_argument("--config", default=None, help="Optional server.py strata-*.json config (auto-discovered if omitted)")
    ap.add_argument("--max-context", type=int, default=None, help="Context size for tuning runs (default: from config or 8192)")
    ap.add_argument("--ram-limit-mb", type=int, default=None,
                    help="Software RAM cap in MiB to simulate low-RAM machines (e.g. 16384 for 16 GB)")
    ap.add_argument("--vram-limit-mb", type=int, default=None,
                    help="Software per-GPU VRAM cap in MiB via --max-vram-mib (e.g. 8192 to simulate 8 GB card)")
    ap.add_argument("--gpu", default=None, help="Comma-separated GPU index(es), e.g. 0 or 0,1")
    ap.add_argument("--idle-only", dest="idle_only", action="store_true", default=True,
                    help="Skip occupied GPUs via Busy-GPU / Dogfood Guard (default: on)")
    ap.add_argument("--allow-busy-gpu", dest="idle_only", action="store_false",
                    help="Allow selecting a GPU with active compute apps (not recommended on shared servers)")
    ap.add_argument("--gpu-lock", default=None, help="Optional Linux flock path around GPU runs")
    ap.add_argument("--workload", default=None, help="Optional external workload script/module (e.g. LingerBench)")
    ap.add_argument("--min-gain-pct", type=float, default=2.0,
                    help="Minimum composite gain %% required to replace default B0 (default: 2.0)")
    ap.add_argument("--allow-kv-quant", action="store_true",
                    help="Compatibility alias for --preset max-speed (activates verified KV-quant/FP8 track)")
    ap.add_argument("--allow-t0-drift", action="store_true",
                    help="Allow placement-dependent minor T=0 token ties instead of strict bit-exact T=0 match")
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-run hard timeout in seconds (default: 180)")
    ap.add_argument("--skip-disk-bench", action="store_true", help="Skip local disk micro-benchmark in Stage 0")
    ap.add_argument("--profile-path", default=None, help=f"Profile store JSON path (default: {DEFAULT_PROFILE_PATH})")
    ap.add_argument("--no-save", action="store_true", help="Do not write profile store")
    ap.add_argument("--report-md", default=None, help="Optional Markdown report output path")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON output for localmodels/Linger")
    return ap


def run_tune_cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    mode = "fast" if args.fast else args.mode
    preset = "max-speed" if args.allow_kv_quant else args.preset
    req_gpus = [int(x.strip()) for x in args.gpu.split(",") if x.strip()] if args.gpu else None

    terminal_root = Path(__file__).resolve().parents[2]
    config_path = args.config
    auto_discovered: dict[str, Any] = {}

    # Zero-arg auto-discovery: find local installed strata-*.json if neither --config nor (--engine & --model) given.
    if not config_path and not (args.engine and args.model) and not args.probe_only:
        found_cfg = discover_installed_config(terminal_root, model_query=args.model_name)
        if found_cfg is not None:
            config_path = str(found_cfg)
            auto_discovered["config"] = config_path

    model_path = args.model or ""
    engine_path = args.engine or ""
    # Baseline configured draft model (hashed into fingerprint BEFORE auto-discovery so server.py always matches!).
    baseline_draft = args.draft_model or ""
    has_ple = False
    cfg_gpus: Optional[list[int]] = None
    cfg_max_context: Optional[int] = None
    cfg_max_vram_mib: Optional[int] = None
    cfg_has_layer_split = False
    if config_path and Path(config_path).is_file():
        try:
            cfg = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
            paths = resolve_config_paths(cfg, config_path)
            engine_path = engine_path or paths["exe"]
            model_path = model_path or paths["model"]
            baseline_draft = baseline_draft or paths["draft_model"]
            has_ple = bool(paths["has_ple"])
            cfg_gpus = paths.get("gpus")
            cfg_max_context = paths.get("max_context")
            cfg_max_vram_mib = paths.get("config_max_vram_mib")
            cfg_has_layer_split = bool(paths.get("has_layer_split"))
        except Exception:
            pass

    eff_req_gpus = req_gpus if req_gpus is not None else cfg_gpus
    eff_max_context = args.max_context if args.max_context is not None else (cfg_max_context or 8192)
    preserve_multi_gpu = bool((eff_req_gpus and len(eff_req_gpus) >= 2) or cfg_has_layer_split)

    # Auto-discover companion DFlash2/MTP drafters and PLE shard near model_path.
    discovered_drafts: list[str] = []
    discovered_draft_kinds: dict[str, str] = {}
    if model_path and not args.no_auto_draft:
        comp = discover_companion_assets(model_path)
        if comp["has_ple"]:
            has_ple = True
            if comp.get("ple_gguf"):
                auto_discovered["ple_gguf"] = comp["ple_gguf"]
            elif comp.get("ple_shard"):
                auto_discovered["ple_shard"] = comp["ple_shard"]
        if not baseline_draft and comp["draft_models"]:
            discovered_drafts = list(comp["draft_models"])
            discovered_draft_kinds = dict(comp["draft_kind"])
            auto_discovered["draft_models"] = discovered_drafts

    probe = probe_hardware(
        ram_limit_mib=args.ram_limit_mb,
        vram_limit_mib=args.vram_limit_mb,
        requested_gpus=eff_req_gpus,
        idle_only=args.idle_only,
        skip_disk_bench=args.skip_disk_bench or args.probe_only,
    )
    fp = hardware_fingerprint(
        probe,
        model_path=model_path,
        engine_path=engine_path,
        draft_model=baseline_draft,
        goal=args.goal,
        config_max_vram_mib=cfg_max_vram_mib,
        multi_gpu=preserve_multi_gpu,
    )
    supported_flags = discover_supported_flags(engine_path or None)
    candidates = plan_candidates(
        probe,
        model_path=model_path,
        engine_path=engine_path or None,
        supported_flags=supported_flags,
        mode=mode,
        goal=args.goal,
        preset=preset,
        max_context=eff_max_context,
        has_draft_model=bool(baseline_draft),
        discovered_drafts=discovered_drafts,
        discovered_draft_kinds=discovered_draft_kinds,
        has_ple_gguf=has_ple,
    )

    if args.probe_only or args.dry_run:
        payload: dict[str, Any] = {
            "schema_version": 1,
            "ok": True,
            "mode": "probe_only" if args.probe_only else "dry_run",
            "preset": preset,
            "fingerprint": fp,
            "auto_discovered": auto_discovered,
            "probe": probe.to_dict(),
            "busy_gpu_blocked": bool(probe.gpus and not probe.selected_gpus),
            "candidates": [c.to_dict() for c in candidates],
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(_format_probe_summary(probe))
            print(f"Fingerprint: {fp} | Preset: {preset}")
            if auto_discovered:
                print(f"Auto-found : {auto_discovered}")
            if args.dry_run:
                print(f"\nPlanned candidates ({len(candidates)}, mode={mode}, goal={args.goal}, preset={preset}):")
                for c in candidates:
                    env_str = _format_env_inline(c.env)
                    env_part = f"  env={env_str}" if env_str else ""
                    print(f"  - [{c.quality_tier}] {c.id}: {c.label}  args={' '.join(c.args) or '(default)'}{env_part}")
            if payload["busy_gpu_blocked"]:
                print("\n[SAFEGUARD] Busy-GPU / Dogfood Guard active: all GPUs occupied; zero engines would be launched.")
        return 0

    if not args.json:
        print(_format_probe_summary(probe), flush=True)
        print(f"Fingerprint: {fp} | Preset: {preset}", flush=True)
        if auto_discovered:
            print(f"Auto-found : {auto_discovered}", flush=True)
        print("", flush=True)

    lock_paths: list[Path] = []
    if probe.gpus and not probe.selected_gpus:
        lock_paths = []
    elif args.gpu_lock:
        lock_paths = [Path(args.gpu_lock)]
    elif probe.os_name == "linux" and probe.selected_gpus:
        lock_paths = [Path(f"/tmp/poly_autotune_gpu{idx}.lock") for idx in probe.selected_gpus]

    runner = EngineRunner(
        probe,
        engine_path=engine_path or None,
        model_path=model_path or None,
        draft_model=baseline_draft or None,
        config_path=config_path,
        max_context=eff_max_context,
        mode=mode,
        workload_path=Path(args.workload) if args.workload else None,
        preserve_multi_gpu=preserve_multi_gpu,
        timeout_s=args.timeout,
    )
    try:
        with _gpu_flocks(lock_paths, quiet=args.json):
            report = run_search(
                probe,
                candidates,
                runner.run_candidate,
                fingerprint=fp,
                goal=args.goal,
                mode=mode,
                preset=preset,
                min_gain_pct=args.min_gain_pct,
                strict_t0=not args.allow_t0_drift,
                supported_flags=supported_flags,
                warmup_fn=runner.warmup,
                progress_cb=(None if args.json else (lambda s: print(s, flush=True))),
            )
    finally:
        runner.close()

    saved_path: Optional[Path] = None
    if not args.no_save and report.status in ("improved", "kept_baseline"):
        store = ProfileStore(Path(args.profile_path) if args.profile_path else None)
        model_label = Path(model_path).name if model_path else (Path(config_path).stem if config_path else "unknown")
        saved_path = store.save(fp, report.to_profile_entry(model_label, auto_discovered=auto_discovered or None))

    if args.report_md:
        _write_markdown_report(Path(args.report_md), report, saved_path)

    if args.json:
        out = report.to_dict()
        out["auto_discovered"] = auto_discovered
        out["profile_path"] = str(saved_path) if saved_path else None
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print("\n" + _format_comparison_table(report))
        print(f"\nStatus : {report.status} | Preset: {report.preset} | Tier: {report.quality_tier}")
        print(f"Reason : {report.reason}")
        active_env = _format_env_inline(report.recommended_env)
        active_env_part = f"  env={active_env}" if active_env else ""
        print(f"Active : {' '.join(report.recommended_args) or '(default)'}{active_env_part}")
        if (
            report.best_max_speed is not None
            and report.best_max_speed.status == "improved"
            and report.best_max_speed.winner_id != report.winner_id
        ):
            ms_env = _format_env_inline(report.best_max_speed.recommended_env)
            ms_env_part = f"  env={ms_env}" if ms_env else ""
            print(
                f"MaxSpd : {report.best_max_speed.winner_id} ({report.best_max_speed.gain_pct:+.1f}%, "
                f"opt-in: server.py --profile max-speed) -> "
                f"{' '.join(report.best_max_speed.recommended_args) or '(default)'}{ms_env_part}"
            )
        if saved_path:
            print(f"Profile: {saved_path} (auto-applied on next server start; disable with --profile off)")

    return 0 if report.status in ("improved", "kept_baseline", "blocked_busy_gpu") else 1


if __name__ == "__main__":
    raise SystemExit(run_tune_cli())

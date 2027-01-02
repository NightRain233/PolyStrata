"""Moved out of serve/server.py (file split): server launch, startup defaults, CLI entry, and shutdown.
`serve.server` imports these names back, so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from serve.server_parts.base import _srv
from strata_control.childenv import windows_no_window_kwargs


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def machine_ip() -> str | None:
    """The PC's real network IP (what another device types in): its IPv4 addresses on the networks, without loopback
    or link-local. None when the machine has none (only loopback, or only IPv6)."""
    ips = _srv().lan_addresses()
    return ", ".join(ips) if ips else None


def host_names_for(bind_host: str, allowed_hosts=(), trusted_origins=()) -> set[str]:
    """Every name this server answers to besides an IP address: localhost, the address it listens on, the config's
    allowed_hosts and trusted_origins' hosts, and - listening beyond this PC (0.0.0.0 or a LAN address) - this PC's
    name and LAN addresses (the LAN addresses matter for the Origin check, which takes no IP on trust)."""
    names = set(_srv().LOOPBACK_NAMES)
    bind = _srv().host_name(bind_host)
    if bind and bind not in ("0.0.0.0", "::"):
        names.add(bind)
    if bind not in _srv().LOOPBACK_NAMES:
        try:
            pc = _srv().socket.gethostname().lower()
            names.update((pc, pc + ".local"))
        except OSError:
            pass
        names.update(("host.docker.internal", *_srv().lan_addresses()))
    names.update(x for x in allowed_hosts if x != "*")
    names.update(filter(None, (_srv().host_name(o.split("://", 1)[-1]) for o in trusted_origins)))
    return names


def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.host_names = _srv().host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    svc.server_ip = _srv().machine_ip()                       # About > This PC: the PC's real IP, worked out once at start
    svc.start_telemetry()
    httpd = _srv().Server((host, port), _srv().make_handler(svc))
    httpd.svc = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def start_engine_or_fallback(cfg: dict, exe: str, effort_end: list[str] | None, env: dict, lazy: bool, tok, *, offline: bool = False,
                             batch_telemetry=None):
    """Start the run config's engine. A config written for the all-cards split engine (strata_control/split_engine.py) carries the
    normal layer-split config under "split_fallback": if that engine refuses or fails to come up, say so in one plain line and start the
    normal one instead, so a start never fails because of the option. Any other config starts exactly as before."""
    fb = cfg.get("split_fallback")
    exact_top_k = _srv().configured_exact_top_k(cfg)
    try:
        return _srv().StrataEngine(exe, _srv().engine_args(cfg, exe) + (effort_end or []), cwd=cfg.get("cwd"), log=cfg.get("log"), env=env, lazy=lazy,
                            retry_args=_srv().mtp_retry_args(cfg, exe, effort_end), retry_vram_args=_srv().nodraft_retry_args(cfg, exe, effort_end),
                            exact_top_k=exact_top_k)
    except Exception as e:
        if not isinstance(fb, dict) or not fb.get("exe"):
            raise
        msg = str(e).strip()
        why = msg.splitlines()[0][:200] if msg else type(e).__name__
        # the engine's own reason ("sfnx: failed: ..." in its log tail, which the exception carries) is what a person needs to read
        own = next((ln.split("sfnx: failed: ", 1)[1].strip() for ln in reversed(msg.splitlines()) if "sfnx: failed: " in ln), "")
        if own:
            why = own[:300]
        log = cfg.get("log")
        if log:                                     # the normal engine writes the same log file: keep the split engine's
            try:
                _srv().os.replace(log, str(log) + ".split-engine")
            except OSError:
                pass
        print(f"[strata] The all-cards split engine could not start ({why}). Starting the normal layer split instead.", flush=True)
    cfg2 = {k: v for k, v in cfg.items() if k not in _srv().SPLIT_KEYS + ("exe", "args", "env", "layer_split", "replicas", "user_args", "drafting")}
    cfg2.update(fb)
    cfg2 = _srv().with_component_engine(cfg2)
    if _srv().engine_component.is_reference(cfg2["exe"]):
        exe2 = _srv()._component_exe(cfg2["exe"], cfg2)
    else:
        exe2 = cfg2["exe"] if _srv().os.path.isabs(cfg2["exe"]) else _srv().os.path.abspath(_srv().os.path.join(cfg2.get("cwd") or ".", cfg2["exe"]))
    env2 = _srv().child_env(cfg2, offline=offline)
    _srv().configure_batch_telemetry_env(env2, cfg2, batch_telemetry)
    effort2 = _srv().effort_end_args(cfg2, exe2, tok)
    engine = _srv().StrataEngine(exe2, _srv().engine_args(cfg2, exe2) + (effort2 or []), cwd=cfg2.get("cwd"), log=cfg2.get("log"), env=env2, lazy=lazy,
                          retry_args=_srv().mtp_retry_args(cfg2, exe2, effort2), retry_vram_args=_srv().nodraft_retry_args(cfg2, exe2, effort2),
                          exact_top_k=_srv().configured_exact_top_k(cfg2))
    with getattr(engine, "_info_lock", contextlib.nullcontext()):
        engine.info = {**engine.info, "split_fallback": True}
    return engine


def _resolved_conv_disk_dir(cfg: dict) -> str | None:
    """Resolve the effective `.bcs` conversation disk directory for a per-engine config without spawning."""
    env = dict(_srv().os.environ)
    for k, v in (cfg.get("env") or {}).items():
        env[str(k)] = str(v)
    raw = cfg.get("conversation_cache_disk_dir")
    if isinstance(raw, str) and raw.strip():
        env["STRATA_POLY_CONV_DISK_DIR"] = raw.strip()
    _, ddir = _srv().engine_spill_budget([str(a) for a in (cfg.get("args") or ())], env, cfg.get("cwd"))
    return ddir


def start_replicas(cfg: dict, groups: list[list[int]], exe: str, effort_end: list[str], lazy: bool,
                   *, offline: bool = False):
    """Opt-in data-parallel replicas (serve/replicas.py): one StrataEngine per card group, each with its own cards, log
    and CPU cores, started together; the ReplicaEngine in front spreads the requests."""
    from serve import replicas as rp
    n = len(groups)
    cpus = rp.cpu_sets(n, cfg.get("replica_cpus") is not False)
    print(f"[strata] {n} replicas on the cards {' | '.join(','.join(map(str, g)) for g in groups)}"
          f"{' (own CPU cores each)' if cpus else ''}: requests go to the least busy one, a conversation back to its own",
          flush=True)
    engines: list = [None] * n
    errors: list = []
    arena, arena_note = rp.shared_arena_plan(cfg, n)         # opt-in: one copy of the experts in RAM for all replicas
    if arena_note:
        print(f"[strata] {arena_note}", flush=True)
    seen_disk_dirs: dict[str, int] = {}
    for i in range(n):
        ddir = _resolved_conv_disk_dir(rp.replica_cfg(cfg, i, groups[i]))
        if ddir:
            key = _srv()._conv_dir_key(ddir)
            if key in seen_disk_dirs:
                rp.remove_arena(arena)
                raise SystemExit(
                    f"[strata] config: replicas {seen_disk_dirs[key]} and {i} resolve to the same "
                    f"conversation disk cache directory ({ddir}); each replica needs its own directory"
                )
            seen_disk_dirs[key] = i

    def one(i: int):
        rc = rp.replica_cfg(cfg, i, groups[i])
        if arena:
            rc["args"] = list(rc["args"]) + ["--shared-expert-arena", arena]
        try:
            engines[i] = _srv().StrataEngine(exe, _srv().engine_args(rc, exe) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                      env=_srv().child_env(rc, offline=offline), lazy=lazy, cpus=cpus[i] if cpus else None,
                                      retry_args=_srv().mtp_retry_args(rc, exe, effort_end), retry_vram_args=_srv().nodraft_retry_args(rc, exe, effort_end),
                                      exact_top_k=_srv().configured_exact_top_k(rc))
        except BaseException as e:        # noqa: BLE001
            errors.append((i, e))
    rc0 = rp.replica_cfg(cfg, 0, groups[0])
    _srv().warn_budget_over_ram(_srv().engine_args(rc0, announce=False) if "args" in rc0 else [])
    if _srv().os.environ.get("STRATA_REPLICA_START", "") == "serial":
        for i in range(n):
            one(i)
    else:
        ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if errors and arena and len(errors) < n:
        # a replica that died while it was reading the experts into the shared arena (or any other one that failed) while
        # another one is up: the living engine took the read over (the state word in the arena), so start the failed ones
        # once more on the same arena instead of giving up the sharing
        failed = sorted(i for i, _ in errors)
        errors.clear()
        print(f"[strata] replica(s) {', '.join(map(str, failed))} did not start; starting again on the shared expert arena",
              flush=True)
        for i in failed:
            one(i)
    if errors:
        for e in engines:
            if e is not None:
                try:
                    e.close()
                except Exception:        # noqa: BLE001
                    pass
        rp.remove_arena(arena)
        i, e = errors[0]
        if arena:       # a shared arena that could not be made (no room in /dev/shm, a file of another pack): as before
            print(f"[strata] replica {i} did not start with the shared expert arena ({e}); starting every replica with "
                  "its own copy of the experts instead", flush=True)
            return _srv().start_replicas({**cfg, "replica_shared_arena": False}, groups, exe, effort_end, lazy, offline=offline)
        raise SystemExit(f"[strata] replica {i} did not start: {e}")
    load = int(cfg.get("replica_load_tokens") or rp.LOAD_TOKENS)
    eng = rp.ReplicaEngine(engines, load_tokens=load)
    if arena:
        eng.__dict__["arena_file"] = arena
        import atexit
        atexit.register(rp.remove_arena, arena)             # (a killed server leaves the file: the next start sweeps it)
    return eng


def start_split(cfg: dict, spec: dict, exe: str, effort_end: list[str], lazy: bool, *, offline: bool = False):
    """Opt-in split serving (serve/split.py): a prefill engine and a decode engine, one card each, the same model and the
    same session settings.  Started one after the other, so a shared expert arena is filled once; the SplitEngine in
    front hands a long prompt from the first to the second."""
    from serve import split as sp
    sp.check_cfg(cfg, spec)
    p_dir = _resolved_conv_disk_dir(sp.role_cfg(cfg, spec, "prefill"))
    d_dir = _resolved_conv_disk_dir(sp.role_cfg(cfg, spec, "decode"))
    if p_dir and d_dir and _srv()._conv_dir_key(p_dir) == _srv()._conv_dir_key(d_dir):
        raise SystemExit(
            f"[strata] config: split_serve prefill and decode resolve to the same conversation disk cache "
            f"directory ({p_dir}); each engine needs its own directory"
        )
    arena, arena_note = sp.arena_path(cfg, spec)
    work = sp.session_dir(spec)
    print(f"[strata] split serving: the prompt is read on card {spec['prefill_gpu']}, the answer is made on card "
          f"{spec['decode_gpu']} (prompts with {spec['min_prompt_tokens']}+ new tokens are handed over); {arena_note}",
          flush=True)
    engines = {}
    try:
        for role in ("prefill", "decode"):
            rc = sp.role_cfg(cfg, spec, role)
            if arena:
                rc["args"] = list(rc["args"]) + ["--shared-expert-arena", arena]
            if role == "prefill":
                _srv().warn_budget_over_ram(_srv().engine_args(rc, announce=False) if "args" in rc else [])
            engines[role] = _srv().StrataEngine(exe, _srv().engine_args(rc, exe) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                         env=_srv().child_env(rc, offline=offline), lazy=lazy, retry_args=_srv().mtp_retry_args(rc, exe, effort_end), retry_vram_args=_srv().nodraft_retry_args(rc, exe, effort_end),
                                         exact_top_k=_srv().configured_exact_top_k(rc))
    except BaseException:
        for e in engines.values():
            try:
                e.close()
            except Exception:        # noqa: BLE001
                pass
        _srv().shutil.rmtree(work, ignore_errors=True)
        raise
    return sp.SplitEngine(engines["prefill"], engines["decode"], min_tokens=spec["min_prompt_tokens"], work_dir=work,
                          arena_file=arena)


#: AMD (HIP): the rule works there (the HIP reader starts on the first picture, +5.4 s on an R9700, and stops when idle) but is OFF by default: with no shrinking
#: expert cache on HIP the room has to stay in the reserve, so the engine gets no more slots (R9700, Qwen UD-Q4_K_XL: 7,959 against 7,943 with the reader on the card).
#: "elastic": true in the vision section asks for it.  Set True if the expert cache can give its room on HIP.
VISION_ON_DEMAND_AMD_BY_DEFAULT = False
#: Owner 11-11: on NVIDIA the on-demand reader holds no room back before the first picture (apply_vision_defaults); the shrinking expert cache
#: makes it.  In the resident RAM mode, where the cache cannot resize, the engine keeps the reader's room in its reserve itself
#: (include/strata/core/reader_room.hpp).
VISION_NO_RESERVE_BY_DEFAULT = True


DARWIN_SMALL_RAM_VISION_MAX_BYTES = 24 * (1 << 30)
CUDA_PREENCODE_RESIDENT_MIN_VRAM_MIB = 30 * 1024


def _poly_state_arena_budgets(cfg: dict) -> tuple[float | None, float | None]:
    """Return `(vram_mib, unified_ram_mib)` for opt-in `poly_state_arena_policy`."""
    if _srv().gpu_all_off(cfg):
        return None, None
    backend = str(cfg.get("backend") or ("metal" if _srv().sys.platform == "darwin" else "cuda")).strip().lower()
    if backend == "metal" and _srv().sys.platform == "darwin":
        ram = _srv()._darwin_total_ram_bytes()
        return None, (float(ram) / float(1 << 20)) if ram else None
    if backend == "cuda" and _srv().sys.platform != "darwin":
        mib = _srv()._cuda_gpu_total_mib(cfg)
        return (float(mib) if mib else None), None
    return None, None


def _darwin_total_ram_bytes() -> int | None:
    """Total physical host RAM in bytes on macOS, or None when unavailable."""
    if _srv().sys.platform != "darwin":
        return None
    try:
        page_size = int(_srv().os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(_srv().os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except (AttributeError, OSError, ValueError):
        pass
    return None


WIN_SM120_8G_VRAM_MIN_MIB = 7 * 1024
WIN_SM120_8G_VRAM_MAX_MIB = 10 * 1024
WIN_SM120_8G_MIN_HOST_RAM_GIB = 28.0
WIN_SM120_8G_LOW_RAM_MIN_HOST_RAM_GIB = 12.0
_CUDA_MULTI_GPU_ARGS = (
    "--layer-split",
    "--peer-device",
    "--expert-gpu",
    "--expert-cache-device1",
    "--expert-cache-device2",
    "--expert-cache-device3",
)


def _effective_env(cfg: dict | None, env: dict | None) -> dict | None:
    if env is not None:
        return env
    if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict):
        return cfg["env"]
    return None


def _cfg_gpu_list(cfg: dict | None) -> list[int]:
    """GPU index list for a run config; ignores vision sub-config boolean `gpu=True/False`."""
    if not isinstance(cfg, dict) or isinstance(cfg.get("gpu"), bool):
        return []
    return _srv().gpu_list(cfg)


def _cuda_visible_devices(cfg: dict, env: dict | None = None) -> tuple[bool, list[str]]:
    """Effective CUDA_VISIBLE_DEVICES matching child_env precedence (cfg['env'] > env > os.environ)."""
    cfg_env = cfg.get("env") if isinstance(cfg, dict) and isinstance(cfg.get("env"), dict) else {}
    if "CUDA_VISIBLE_DEVICES" in cfg_env:
        raw = str(cfg_env["CUDA_VISIBLE_DEVICES"] or "").strip()
        return True, [t.strip() for t in raw.split(",") if t.strip()]
    if isinstance(env, dict) and "CUDA_VISIBLE_DEVICES" in env:
        raw = str(env["CUDA_VISIBLE_DEVICES"] or "").strip()
        return True, [t.strip() for t in raw.split(",") if t.strip()]
    if "CUDA_VISIBLE_DEVICES" in _srv().os.environ:
        raw = str(_srv().os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
        return True, [t.strip() for t in raw.split(",") if t.strip()]
    return False, []


def _cuda_gpu_info(cfg: dict, env: dict | None = None) -> dict | None:
    """Probe the configured NVIDIA GPU via nvidia-smi: total_mib, and on Windows compute_cap + driver_model."""
    if _srv().sys.platform == "darwin":
        return None
    try:
        selector: str | None = None
        if isinstance(cfg, dict) and cfg.get("cuda_device") is not None:
            raw_cd = str(cfg["cuda_device"]).strip()
            if raw_cd:
                selector = raw_cd
        if selector is None:
            gpus = _srv()._cfg_gpu_list(cfg)
            if gpus:
                selector = str(gpus[0])
            else:
                cvd_set, cvd_tokens = _srv()._cuda_visible_devices(cfg, env=env)
                if cvd_set:
                    if not cvd_tokens or cvd_tokens[0].lower() in ("-1", "none"):
                        return None
                    selector = cvd_tokens[0]
                else:
                    selector = "0"
        query = "memory.total,compute_cap,driver_model.current" if _srv().sys.platform == "win32" else "memory.total"
        r = subprocess.run(
            ["nvidia-smi", "-i", selector, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, stdin=subprocess.DEVNULL, text=True, errors="replace", timeout=5,
            **windows_no_window_kwargs(),
        )
        if r.returncode != 0:
            return None
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
        if not lines:
            return None
        parts = [p.strip() for p in lines[0].split(",")]
        total_mib = int(round(float(parts[0])))
        if total_mib <= 0:
            return None
        compute_cap: tuple[int, int] | None = None
        if len(parts) >= 2 and "." in parts[1]:
            maj_s, min_s = parts[1].split(".", 1)
            try:
                compute_cap = (int(maj_s.strip()), int(min_s.strip()))
            except ValueError:
                compute_cap = None
        driver_model = parts[2].upper() if len(parts) >= 3 and parts[2] else None
        return {"total_mib": total_mib, "compute_cap": compute_cap, "driver_model": driver_model}
    except Exception:
        return None


def _cuda_gpu_total_mib(cfg: dict) -> int | None:
    """Total VRAM in MiB of the configured NVIDIA GPU via nvidia-smi, or None when unavailable."""
    info = _srv()._cuda_gpu_info(cfg)
    return info["total_mib"] if info else None


def _win8g_vision_default_allowed(cfg: dict, vcfg: dict | None = None) -> bool:
    """True when a top-level run config (and optional vision sub-config) is eligible for
    Windows 8 GiB sm_120 WDDM vision defaults (single-GPU strata-poly CUDA, no split/replicas/pinned cuda_device)."""
    if not isinstance(cfg, dict):
        return False
    if not _srv().poly_engine(cfg):
        return False
    if cfg.get("backend") not in (None, "cuda"):
        return False
    if cfg.get("replicas") or cfg.get("split_serve"):
        return False
    try:
        gpus = _srv()._cfg_gpu_list(cfg)
    except (TypeError, ValueError):
        return False
    if len(gpus) > 1:
        return False
    if "args" in cfg and _srv().layer_split_of(cfg):
        return False
    vis = vcfg if isinstance(vcfg, dict) else (cfg.get("vision") if isinstance(cfg.get("vision"), dict) else None)
    if vis and vis.get("cuda_device") is not None:
        return False
    if any(str(a).split("=", 1)[0] in _srv()._CUDA_MULTI_GPU_ARGS for a in (cfg.get("args") or ())):
        return False
    return True


def _is_win_sm120_8g_wddm_gpu(cfg: dict | None = None, env: dict | None = None, *, _info_out: list | None = None) -> bool:
    """Strict hardware-tier whitelist matching engine/src/poly/cuda_hw_topo.hpp:is_cuda_sm120_8g_wddm_tier
    (and opt-in is_cuda_sm120_8g_wddm_16g_tier under STRATA_CUDA_WIN8G_LOW_RAM=1).
    Fail-closed on any missing or unknown field; zero subprocess calls off Windows."""
    if _srv().sys.platform != "win32":
        return False
    eff_env = _srv()._effective_env(cfg, env)
    if _srv()._cuda_autotune_off(eff_env):
        return False
    if _srv().vision_reader.shared_memory_nvidia_host():
        return False
    if isinstance(cfg, dict):
        if cfg.get("backend") not in (None, "cuda"):
            return False
        if cfg.get("replicas") or cfg.get("split_serve"):
            return False
        if isinstance(cfg.get("vision"), dict) and cfg["vision"].get("cuda_device") is not None:
            return False
        try:
            gpus = _srv()._cfg_gpu_list(cfg)
        except (TypeError, ValueError):
            return False
        if len(gpus) > 1:
            return False
        if cfg.get("cuda_device") is None and not gpus:
            cvd_set, cvd_tokens = _srv()._cuda_visible_devices(cfg, env=env)
            if cvd_set and len(cvd_tokens) != 1:
                return False
        if any(str(a).split("=", 1)[0] in _srv()._CUDA_MULTI_GPU_ARGS for a in (cfg.get("args") or ())):
            return False
    host_ram_gib = _srv()._qwen4_host_ram_gib()
    if host_ram_gib < _srv().WIN_SM120_8G_MIN_HOST_RAM_GIB:
        if not (
            host_ram_gib >= _srv().WIN_SM120_8G_LOW_RAM_MIN_HOST_RAM_GIB
            and _srv()._parse_tri_bool_env("STRATA_CUDA_WIN8G_LOW_RAM", eff_env) is True
        ):
            return False
    info = _srv()._cuda_gpu_info(cfg or {}, env=env)
    if _info_out is not None:
        _info_out.append(info)
    if not info:
        return False
    return (
        info.get("compute_cap") == (12, 0)
        and info.get("driver_model") == "WDDM"
        and _srv().WIN_SM120_8G_VRAM_MIN_MIB <= int(info.get("total_mib") or 0) <= _srv().WIN_SM120_8G_VRAM_MAX_MIB
    )


def _cuda_elastic_budget_enabled(cfg: dict | None = None, env: dict | None = None, *, _info_out: list | None = None) -> bool:
    """Tighter CUDA elastic vision sizing and on-demand coexistence: explicit env var wins
    (even over STRATA_CUDA_AUTOTUNE=0), else default ON strictly on Windows 8 GiB sm_120 WDDM."""
    ov = _srv()._parse_tri_bool_env("STRATA_VISION_CUDA_ELASTIC_BUDGET", _srv()._effective_env(cfg, env))
    if ov is not None:
        return ov
    fn = _srv()._is_win_sm120_8g_wddm_gpu
    if _info_out is not None and fn is _is_win_sm120_8g_wddm_gpu:
        return fn(cfg, env, _info_out=_info_out)
    return fn(cfg, env)


def _cuda_fast_handoff_enabled(cfg: dict | None = None, env: dict | None = None) -> bool:
    """Skip the 0.2 s post-shrink sleep when engine reports enough free VRAM: explicit env var wins
    (even over STRATA_CUDA_AUTOTUNE=0), else default ON strictly on Windows 8 GiB sm_120 WDDM."""
    ov = _srv()._parse_tri_bool_env("STRATA_VISION_CUDA_FAST_HANDOFF", _srv()._effective_env(cfg, env))
    if ov is not None:
        return ov
    return _srv()._is_win_sm120_8g_wddm_gpu(cfg, env)


def _cuda_vit_fast_enabled(cfg: dict | None = None, env: dict | None = None) -> bool:
    """CUDA vision fast path (no dead 1 GiB score buffer): explicit env var wins
    (even over STRATA_CUDA_AUTOTUNE=0), else default ON strictly on Windows 8 GiB sm_120 WDDM."""
    ov = _srv()._parse_tri_bool_env("STRATA_VIT_CUDA_FAST", _srv()._effective_env(cfg, env))
    if ov is not None:
        return ov
    return _srv()._is_win_sm120_8g_wddm_gpu(cfg, env)


def _metal_autotune_off(env: dict | None = None) -> bool:
    """True when STRATA_METAL_AUTOTUNE explicitly disables Metal hardware-tier auto-promotion."""
    raw = _srv()._env_lookup("STRATA_METAL_AUTOTUNE", env)
    if raw is None:
        return False
    return raw.strip().lower() in ("0", "false", "no", "off")


def _is_muse_vision_cfg(cfg: dict | None) -> bool:
    """True when `cfg` (server config or vision sub-dict) identifies Muse-Glimmer-1.5-30B."""
    if not isinstance(cfg, dict):
        return False
    if _srv().is_muse_glimmer_arch(cfg.get("arch")):
        return True
    if str(cfg.get("family") or "").strip().lower() == "muse":
        return True
    name = str(cfg.get("name") or "").strip().lower()
    if "muse-glimmer" in name or "muse_glimmer" in name:
        return True
    vis = cfg.get("vision") if isinstance(cfg.get("vision"), dict) else cfg
    mmproj = str(vis.get("mmproj") or "")
    mm_base = re.split(r"[\\/]", mmproj)[-1].lower()
    return "muse-glimmer" in mm_base or "muse_glimmer" in mm_base


def _service_is_dense_elastic_engine(svc) -> bool:
    """True when the loaded engine uses dense-model elastic VRAM shedding (synchronous restore required)."""
    info = getattr(svc.engine, "info", None) or {}
    return bool(info.get("dense_vram_elastic") or ("experts" in info and info.get("experts") == 0))


def _service_dense_vram_rollback(svc, orig_err: BaseException, *, raise_on_fail: bool) -> None:
    """Synchronously restore dense VRAM after a failed shed or vision restart."""
    if not (hasattr(svc.engine, "vram") and svc.loaded()):
        return
    try:
        svc._restore_vision_vram(defer_grow=False)
        svc.vision_held = False
        svc._dense_vram_shed = False
    except Exception as re_err:  # noqa: BLE001
        if raise_on_fail:
            raise _srv().EngineDied(
                f"dense VRAM shed failed and could not be restored: {re_err}"
            ) from orig_err
        print(f"[strata] images: failed to restore dense VRAM after vision start error ({re_err})", flush=True)


def _service_dense_force_kill_proc(old_proc, poll_fn, wait_fn) -> None:
    """Force-kill a hung sidecar vision process on dense elastic engines so synchronous restore is never blocked."""
    kill_fn = getattr(old_proc, "kill", None)
    if not callable(kill_fn):
        return
    try:
        kill_fn()
    except OSError:
        return
    if callable(wait_fn):
        try:
            wait_fn(timeout=2.0)
        except (_srv().subprocess.TimeoutExpired, OSError):
            pass


def _service_should_release_vision_after_encode(svc, v) -> tuple[bool, bool]:
    """Return `(should_release, is_dense_elastic)` for Service._vision_release_after_encode."""
    dense_elastic = _service_is_dense_elastic_engine(svc)
    should = bool(
        getattr(v, "elastic", False)
        and (
            getattr(v, "elastic_release_after_encode", False)
            or (dense_elastic and getattr(svc, "_dense_vram_shed", False))
        )
    )
    return should, dense_elastic


def _service_vision_defer_grow_allowed(svc) -> bool:
    """True when post-encode vision VRAM restore may defer synchronous SSD cache grow to end_read()."""
    info = getattr(svc.engine, "info", None) or {}
    if info.get("dense_vram_elastic") or ("experts" in info and info.get("experts") == 0):
        return False
    if not (info.get("vram_vision_return") and info.get("vram_vision_defer_grow")):
        return False
    v = getattr(svc, "vision", None)
    eff_env = _srv()._effective_env(getattr(v, "_vision_cfg", None), getattr(v, "_vision_env", None))
    if eff_env is None:
        spawn = getattr(svc.engine, "spawn", None)
        if isinstance(spawn, tuple) and len(spawn) > 4 and isinstance(spawn[4], dict):
            eff_env = spawn[4]
    return not _srv()._metal_autotune_off(eff_env)


def _service_vision_fast_handoff(v) -> bool:
    """Resolve fast VRAM handoff for Service._vision_up: macOS Metal (synchronous MTLBuffer release, rolled
    back by STRATA_METAL_AUTOTUNE=0), or CUDA via explicit env > STRATA_CUDA_AUTOTUNE=0 > Muse dense elastic >
    cached tier default."""
    v_cfg = getattr(v, "_vision_cfg", None)
    v_env = getattr(v, "_vision_env", None)
    eff_env = _srv()._effective_env(v_cfg, v_env)
    if _srv().sys.platform == "darwin":
        return bool(
            getattr(v, "elastic", False)
            and not getattr(v, "on_cpu", False)
            and not _srv()._metal_autotune_off(eff_env)
        )
    ov = _srv()._parse_tri_bool_env("STRATA_VISION_CUDA_FAST_HANDOFF", eff_env)
    if ov is not None:
        return ov
    if _srv()._cuda_autotune_off(eff_env):
        return False
    if getattr(v, "elastic", False) and not getattr(v, "on_cpu", False) and _is_muse_vision_cfg(v_cfg):
        return True
    cached = getattr(v, "_cuda_fast_handoff_default", None)
    if isinstance(cached, bool):
        return cached
    return bool(
        getattr(v, "elastic", False)
        and not getattr(v, "on_cpu", False)
        and _srv()._cuda_fast_handoff_enabled(v_cfg, v_env)
    )


def _apply_vision_reserve_arg(cfg: dict) -> None:
    """Ensure `--vram-reserve-mib` is at least VISION_RESERVE_MIB when absent or still at setup's 700 MiB default."""
    args = list(cfg.get("args") or [])
    if "--vram-reserve-mib" not in args[:-1]:
        args += ["--vram-reserve-mib", str(_srv().VISION_RESERVE_MIB)]
    elif args[args.index("--vram-reserve-mib") + 1] == "700":
        args[args.index("--vram-reserve-mib") + 1] = str(_srv().VISION_RESERVE_MIB)
    cfg["args"] = args


def _vision_on_demand_decision(cfg: dict) -> tuple[bool, bool, bool]:
    """Return `(on_demand, is_win8g_poly, preencode_cuda_resident)` with at most one nvidia-smi probe."""
    vis = cfg.get("vision")
    if not _srv().VISION_ON_DEMAND_BY_DEFAULT or not isinstance(vis, dict) or vis.get("gpu") is not True or "elastic" in vis:
        return False, False, False
    if vis.get("cuda_device") is not None:
        return False, False, False
    backend = cfg.get("backend")
    name = re.split(r"[\\/:]", str(vis.get("exe") or ""))[-1].lower()      # a path or a "component:..." reference
    is_muse = _is_muse_vision_cfg(cfg) and _srv().poly_engine(cfg)
    if _srv().sys.platform == "darwin":
        if backend not in (None, "metal"):
            return False, False, False
        if name != _srv().vision_reader.CPU_READER:
            return False, False, False
        if is_muse:
            return True, False, False
        ram = _srv()._darwin_total_ram_bytes()
        return (ram is not None and ram <= _srv().DARWIN_SMALL_RAM_VISION_MAX_BYTES), False, False
    if backend not in (None, "cuda", "hip"):
        return False, False, False
    args = [str(a) for a in (cfg.get("args") or [])]
    gpus = _srv().gpu_list(cfg)
    if (
        is_muse
        and backend in (None, "cuda")
        and name in (_srv().vision_reader.CPU_READER, _srv().vision_reader.CPU_READER + ".exe")
    ):
        if (
            not cfg.get("replicas")
            and not cfg.get("split_serve")
            and len(gpus) <= 1
            and not _srv().vision_reader.shared_memory_nvidia_host()
        ):
            cvd_multi = False
            if not gpus:
                cvd_set, cvd_tokens = _srv()._cuda_visible_devices(cfg)
                cvd_multi = bool(cvd_set and len(cvd_tokens) > 1)
            if not cvd_multi and not any(a.split("=", 1)[0] in _srv()._CUDA_MULTI_GPU_ARGS for a in args):
                return True, False, False
        return False, False, False
    probed_vram = False
    probed_total_mib: int | None = None
    if (
        backend in (None, "cuda")
        and len(gpus) <= 1
        and not _srv().vision_reader.shared_memory_nvidia_host()
        and name in (_srv().vision_reader.CPU_READER, _srv().vision_reader.CPU_READER + ".exe")
    ):
        ov = _srv()._parse_tri_bool_env("STRATA_VISION_CUDA_ELASTIC_BUDGET", _srv()._effective_env(cfg, None))
        if ov is True:
            if cfg.get("replicas") or cfg.get("split_serve"):
                return False, False, False
            if not gpus:
                cvd_set, cvd_tokens = _srv()._cuda_visible_devices(cfg)
                if cvd_set and len(cvd_tokens) > 1:
                    return False, False, False
            if any(a.split("=", 1)[0] in _srv()._CUDA_MULTI_GPU_ARGS for a in args):
                return False, False, False
            if _srv().poly_engine(cfg):
                probed_total_mib = _srv()._cuda_gpu_total_mib(cfg)
                probed_vram = True
                if probed_total_mib is not None and probed_total_mib <= 25 * 1024:
                    return True, False, False
        elif ov is None and _srv().sys.platform == "win32" and _srv().poly_engine(cfg):
            info_out: list = []
            fn = _srv()._cuda_elastic_budget_enabled
            win8g = fn(cfg, _info_out=info_out) if fn is _cuda_elastic_budget_enabled else fn(cfg)
            if win8g:
                return True, True, False
            if info_out:
                probed_vram = True
                info = info_out[0]
                probed_total_mib = info["total_mib"] if isinstance(info, dict) else None
    if len(gpus) > 1 or _srv().parallel_slots(cfg) or any(a in args for a in _srv()._ON_DEMAND_NOT_WITH):
        return False, False, False
    if backend == "hip":       # AMD: the HIP reader, with the CPU reader setup wrote beside it to read when the card has no room
        return (
            _srv().VISION_ON_DEMAND_AMD_BY_DEFAULT
            and name in (_srv().vision_reader.GPU_READER, _srv().vision_reader.GPU_READER + ".exe")
            and bool(vis.get("cpu_exe"))
        ), False, False
    if _srv().vision_reader.shared_memory_nvidia_host():      # a DGX Spark: the reader stays loaded (owner 2026-11-11; vision_reader.shared_memory_nvidia_host)
        return False, False, False
    if (
        backend in (None, "cuda")
        and name in (_srv().vision_reader.CPU_READER, _srv().vision_reader.CPU_READER + ".exe")
        and _srv().vision_preencode.enabled()
    ):
        total_mib = probed_total_mib if probed_vram else _srv()._cuda_gpu_total_mib(cfg)
        if total_mib is not None and total_mib >= _srv().CUDA_PREENCODE_RESIDENT_MIN_VRAM_MIB:
            return False, False, True
    return name in (_srv().vision_reader.CPU_READER, _srv().vision_reader.CPU_READER + ".exe"), False, False


def vision_on_demand_by_default(cfg: dict) -> bool:
    """True when this config's GPU reader should start on demand without the config saying so: a GPU reader (vision.gpu) of the NVIDIA
    kind (or AMD's, with its CPU reader) on one GPU, no batch slots, no --kv-grow, no helper caches, and nothing in the vision section that says otherwise;
    or on <= 24 GiB macOS Metal (strata-vision, where the encoder unloads immediately after encoding before prompt prefill).  Not Intel, not > 24 GiB Macs,
    not a reader pinned to another card (vision.cuda_device), and not single-GPU CUDA with `STRATA_VISION_PREENCODE=1` on cards with >= 30 GiB VRAM (which
    stay resident for preencoding)."""
    return _srv()._vision_on_demand_decision(cfg)[0]


def apply_vision_defaults(cfg: dict) -> dict:
    """cfg with the on-demand reader switched on (vision.elastic) where vision_on_demand_by_default says so; the same dict.
    macOS <= 24 GiB: turns on vision.elastic, vision.elastic_release_after_encode and vision.fast_warmup (unless already
    set) without injecting --vram-reserve-mib or vram_elastic (strata-poly on Metal already supports VRAM natively).
    macOS >= 64 GiB (non-elastic Metal strata-vision): turns on vision.fast_warmup (unless already set) without
    changing vision.elastic or vision.elastic_release_after_encode.
    NVIDIA (owner 11-11, "picture reader loaded on demand with no memory reserve": Ok): no room is held back for the reader before the first
    picture.  The expert cache is started in segments ("vram_elastic": the engine's --vram-elastic) and makes the reader's room when a picture
    arrives, then takes it back after vision.elastic_idle_s; the reserve setup wrote (700 MiB, or none) stays as it is.  Measured on an RTX A6000
    (UD-Q4_K_XL partly streamed): 13,526 expert slots before any picture, as with the processor reader, against 13,077 with the room held back.
    A config that says "vram_elastic" itself, and AMD (no shrinking expert cache on HIP), keep the room in the reserve as before: the reserve
    setup writes for a GPU reader that stays on the card (700 MiB, or none) becomes VISION_RESERVE_MIB; a reserve the person or the app chose
    (any other number) is kept."""
    on_demand, is_win8g_poly, preencode_cuda_resident = _srv()._vision_on_demand_decision(cfg)
    if not on_demand:
        if preencode_cuda_resident:
            _apply_vision_reserve_arg(cfg)
            return cfg
        vis = cfg.get("vision")
        if (
            _srv().sys.platform == "darwin"
            and isinstance(vis, dict)
            and vis.get("gpu") is True
            and vis.get("cuda_device") is None
            and vis.get("elastic") is not True
            and "fast_warmup" not in vis
            and cfg.get("backend") in (None, "metal")
            and re.split(r"[\\/:]", str(vis.get("exe") or ""))[-1].lower() == _srv().vision_reader.CPU_READER
        ):
            ram = _srv()._darwin_total_ram_bytes()
            if ram is not None and ram >= 64 * (1 << 30):
                cfg["vision"] = {**vis, "fast_warmup": True}
        return cfg
    if _srv().sys.platform == "darwin":
        vis = {**cfg["vision"], "elastic": True}
        if "elastic_release_after_encode" not in vis:
            vis["elastic_release_after_encode"] = True
        vis.setdefault("fast_warmup", True)
        cfg["vision"] = vis
        return cfg
    cfg["vision"] = {**cfg["vision"], "elastic": True}
    eff_env = _srv()._effective_env(cfg, None)
    is_muse_cuda = _is_muse_vision_cfg(cfg) and _srv().poly_engine(cfg) and cfg.get("backend") in (None, "cuda")
    if is_muse_cuda or (
        _srv().sys.platform == "win32"
        and _srv().poly_engine(cfg)
        and (
            is_win8g_poly
            or (
                _srv()._parse_tri_bool_env("STRATA_VISION_CUDA_ELASTIC_BUDGET", eff_env) is True
                and _srv()._is_win_sm120_8g_wddm_gpu(cfg)
            )
        )
    ):
        if "elastic_release_after_encode" not in cfg["vision"]:
            cfg["vision"]["elastic_release_after_encode"] = True
        if not _srv()._cuda_autotune_off(eff_env):
            cfg["vision"].setdefault("fast_warmup", True)
    if _srv().VISION_NO_RESERVE_BY_DEFAULT and cfg.get("backend") != "hip" and "vram_elastic" not in cfg:
        cfg["vram_elastic"] = True                     # the cache gives the reader its room when a picture comes; nothing is held back before
        return cfg
    _apply_vision_reserve_arg(cfg)
    return cfg


def main(argv=None, *, lifecycle_event=None, interrupt_exit_code: int = 0) -> int:
    """Serve until stopped. For as long as it runs this server holds the shared activity lease of the runtime folder (the same one `strata serve` and
    a runtime host take), so `strata update` and a calibration run see an engine that was started by running this file directly - the desktop app's
    source install does - and wait for it or refuse, instead of test-starting a second copy of the model beside it (#4463). A lease that cannot be
    taken (an exclusive holder, a runtime folder that is not usable) never stops the server.

    Its console output goes through a bounded queue (serve/nonblocking_out.py, #4479 / #2481): a console that stops taking output must not hold a
    request's turn, a cancel or an admission.  STRATA_BLOCKING_CONSOLE=1 turns it off (testers)."""
    _srv().quiet_crash_env()                                  # every child inherits it: no gdb on a user's machine (strata_control/childenv.py)
    _srv().limit_own_arenas()                                 # a server started by hand: glibc arenas capped as the managed one is (childenv.arena_env)
    _srv().arm_faulthandler()                                 # #5787: a native death names its Python line in this server's own output
    win_timer_1ms = False
    if _srv().sys.platform == "win32":
        try:
            import ctypes
            win_timer_1ms = (ctypes.windll.winmm.timeBeginPeriod(1) == 0)
        except Exception:                              # noqa: BLE001
            win_timer_1ms = False
    lease = None
    try:
        from strata_control import runtime as _runtime
        lease = _runtime.acquire_activity_lease(shared=True)
    except Exception:                                  # noqa: BLE001 - serving never depends on the lease
        lease = None
    last_run = _srv().lastrun.begin(_srv().os.environ.get("STRATA_RUNTIME_PROFILE")) if _srv().lastrun.wants(argv) else None   # P4b: says what happened to the last run, if it did not end normally
    try:
        if _srv().os.environ.get("STRATA_BLOCKING_CONSOLE") == "1":
            return _srv()._main(argv, lifecycle_event=lifecycle_event, interrupt_exit_code=interrupt_exit_code)
        from serve.nonblocking_out import decoupled_console
        with decoupled_console():
            return _srv()._main(argv, lifecycle_event=lifecycle_event, interrupt_exit_code=interrupt_exit_code)
    finally:
        _srv().lastrun.end(last_run)
        if lease is not None:
            try:
                _srv().os.close(lease)
            except OSError:
                pass
        if win_timer_1ms:
            try:
                import ctypes
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:                          # noqa: BLE001
                pass


_CONFIG_SOURCE_PATHS: dict[tuple[str, str, str, str], str] = {}


def _cfg_source_key(cfg: dict) -> tuple[str, str, str, str]:
    c_args = [str(x) for x in (cfg.get("args") or ())]
    model_arg = ""
    for i, tok in enumerate(c_args):
        if tok == "--model" and i + 1 < len(c_args):
            model_arg = c_args[i + 1]
            break
        if tok.startswith("--model="):
            model_arg = tok.split("=", 1)[1]
            break
    return (
        str(cfg.get("model_name") or ""),
        str(cfg.get("exe") or ""),
        str(cfg.get("cwd") or ""),
        model_arg,
    )


def run_config(path, overrides: dict | None = None) -> dict:
    """A run config as the server uses it, at the start and at every switch to it (#37): read_config(), an option
    written as one entry of "args" split (#2267), "--reasoning-effort" lifted out of them (#1641), and the command
    line's --gpu / --replicas / --parallel (`overrides`) written in.  SystemExit for JSON that cannot be read."""
    cfg = _srv().read_config(path)
    _srv().split_joined_args(cfg)
    _srv().lift_reasoning_effort_arg(cfg)
    cfg.update(overrides or {})
    try:
        resolved_p = str(Path(path).resolve())
        if len(_CONFIG_SOURCE_PATHS) > 128:
            _CONFIG_SOURCE_PATHS.clear()
        k = _cfg_source_key(cfg)
        _CONFIG_SOURCE_PATHS[k] = resolved_p
        # Also index under an exe-agnostic fallback key so Service._switch_to()'s
        # with_component_engine(cfg) mutation of cfg["exe"] (component:* -> abs exe path)
        # still resolves the original config directory in start_model().
        _CONFIG_SOURCE_PATHS[(k[0], "", k[2], k[3])] = resolved_p
    except Exception:
        pass
    return cfg


def model_settings(cfg: dict, overrides: dict | None = None) -> dict:
    """#37: what a model's own run config sets on the Service ({attribute: value}), read at the start and again at every
    switch to that model (Service.apply_settings).  `overrides` are the command line's --(no-)fit-max-tokens, --idle-unload,
    --min-free-vram-mib and --before-load, which win for every model.  ValueError names a bad value; nothing is set
    then, so a switch to a model with a bad config leaves the loaded one alone.  The keys of the server itself (host,
    api_key, allowed_hosts, cors_origins, ...) are main()'s: they come from the config the server started with."""
    over = {k: v for k, v in (overrides or {}).items() if v is not None}

    def flag(key, default=False):                      # a boolean config option (true or false)
        v = cfg.get(key, default)
        if not isinstance(v, bool):
            raise ValueError(f"\"{key}\" must be true or false, not {v!r}")
        return v

    def number(key, kind, words):
        try:
            return kind(cfg.get(key) or 0)
        except (TypeError, ValueError):
            raise ValueError(f"\"{key}\" must be {words}, not {cfg.get(key)!r}") from None

    effort = None
    if cfg.get("reasoning_effort") is not None:        # #1641: the thinking level of requests that name none
        is_ink = ("inkling" in str(cfg.get("model_name") or "").lower()
                  or any("inkling" in str(x).lower() for x in (cfg.get("args") or ())))
        is_q4 = ("qwen4" in str(cfg.get("model_name") or "").lower()
                 or (_srv().poly_engine(cfg) and cfg.get("arch") == "qwen4exp")
                 or any("qwen4" in str(x).lower() for x in (cfg.get("args") or ())))
        effort = _srv().clean_shared_defaults({"reasoning_effort": cfg["reasoning_effort"]},
                                       hy4=_srv().hy4_kind.is_hy4(cfg), inkling=is_ink, qwen4=is_q4).get("reasoning_effort")
    mode = str(cfg.get("anthropic_thinking") or "model")   # #278: "on_request" = only when the request asks
    if mode not in ("model", "on_request"):
        raise ValueError(f"anthropic_thinking must be \"model\" or \"on_request\", not {mode!r}")
    warm = cfg.get("warm_start", False)                # true, or the chat request whose first turn is the start
    if not isinstance(warm, (bool, str)) or warm == "":
        raise ValueError(f"\"warm_start\" must be true, false or the path of a chat request (a JSON file), not {warm!r}")
    rs = cfg.get("repeat_stop_tokens", _srv().REPEAT_STOP_TOKENS)   # #606: opt-out with 0
    if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0:
        raise ValueError(f"\"repeat_stop_tokens\" must be a whole number >= 0 (0 = off), not {rs!r}")
    budget = over["reasoning_budget_tokens"] if "reasoning_budget_tokens" in over else cfg.get("reasoning_budget_tokens")
    if budget is not None:
        _srv().budget_tokens(budget)
    sf_mode = _srv().validate_script_filter(over["script_filter"] if "script_filter" in over else cfg.get("script_filter"))
    if sf_mode is None:
        sf_mode = "off"
    max_cb = _srv().validate_thinking_max_codeblocks(
        over["thinking_max_codeblocks"] if "thinking_max_codeblocks" in over else cfg.get("thinking_max_codeblocks")
    )
    if max_cb is None:
        max_cb = 0
    loops = cfg.get("reasoning_loop_recovery", False)  # #728: opt-in
    if loops is True:
        loops = "recover"
    if loops is not False and loops not in ("stop", "recover", "wrap"):
        raise ValueError(f"\"reasoning_loop_recovery\" must be false, \"stop\", \"recover\" or \"wrap\", not {loops!r}")
    try:
        timeout = float(cfg.get("before_load_timeout_s") or _srv().BEFORE_LOAD_TIMEOUT_S)
    except (TypeError, ValueError):
        timeout = _srv().BEFORE_LOAD_TIMEOUT_S
        print(f"[strata] \"before_load_timeout_s\" in the config is not a number; using {timeout:g} s", flush=True)
    sp_cfg = {**cfg}
    if "shared_prefix_mib" in over:
        sp_cfg["shared_prefix_mib"] = over["shared_prefix_mib"]
    if "shared_prefix_dir" in over:
        sp_cfg["shared_prefix_dir"] = over["shared_prefix_dir"]
    if "shared_prefix_slots" in over:
        sp_cfg["shared_prefix_slots"] = over["shared_prefix_slots"]
    if "radix_prefix" in over:
        sp_cfg["radix_prefix"] = over["radix_prefix"]
    sp_mib = _srv().effective_shared_prefix_mib(sp_cfg)
    sp_dir = _srv().configured_shared_prefix_dir(sp_cfg)
    sp_slots = _srv().effective_shared_prefix_slots(sp_cfg)
    radix_on = _srv().effective_radix_prefix(sp_cfg)
    if sp_dir and sp_mib <= 0:
        raise ValueError('"shared_prefix_dir" requires "shared_prefix_mib" > 0')
    if over.get("min_answer_tokens") is not None:
        min_answer = over["min_answer_tokens"]
    else:
        raw_mat = cfg.get("min_answer_tokens")
        if isinstance(raw_mat, bool):
            raise ValueError(f'"min_answer_tokens" must be a whole number of tokens, not {raw_mat!r}')
        min_answer = number("min_answer_tokens", int, "a whole number of tokens")
    if isinstance(min_answer, bool) or min_answer < 0:
        raise ValueError(f'"min_answer_tokens" must be 0 or more, not {min_answer!r}')
    proactive_precommit = _srv().parse_proactive_turn_precommit(cfg, over)
    return {
        # on unless the command line or the config turns it off (0.2.17: a max_tokens that does not fit is shortened, not a 400)
        "fit_max_tokens": over["fit_max_tokens"] if "fit_max_tokens" in over else cfg.get("fit_max_tokens") is not False,
        "min_answer_tokens": min_answer,
        "proactive_turn_precommit": proactive_precommit,
        "reasoning_close_retry": cfg.get("reasoning_close_retry") is True,   # #1053: opt-in, off by default
        "drop_oldest": cfg.get("drop_oldest") is True,                       # #17: opt-in, off by default
        "truncate_middle": cfg.get("truncate_middle") is True,               # opt-in, off by default
        "preserve_thinking": cfg.get("preserve_thinking") is True,           # #25: opt-in, off by default
        "preserve_thinking_configured": isinstance(cfg.get("preserve_thinking"), bool),
        "config_effort": effort,
        "codex_thread_titles": cfg.get("codex_thread_titles") is True,       # #923: opt-in, off by default
        "codex_compaction_cache": cfg.get("codex_compaction_cache") is True,  # #924: opt-in, off by default
        "aliases": _srv().alias_list(cfg.get("aliases")),                           # #297: other names the model answers to
        "anthropic_think_unasked": mode == "model",
        "tool_call_recovery": flag("tool_call_recovery", True),              # default on (0.2.8): see OutputParser's recover
        "warm_start": warm,                                                  # opt-in: see Service.start_warm
        "pin_dir": over["pin_dir"] if "pin_dir" in over else _srv()._explicit_pin_dir(cfg),
        "cache_dir": over["cache_dir"] if "cache_dir" in over else cfg.get("cache_dir") or None,
        "pin_cache_mib": over["pin_cache_mib"] if "pin_cache_mib" in over else number("pin_cache_mib", int, "a whole number of MiB"),
        "shared_prefix_mib": sp_mib,
        "shared_prefix_dir": sp_dir,
        "shared_prefix_slots": sp_slots,
        "radix_prefix": radix_on,
        "repeat_stop_tokens": rs,
        "reasoning_budget_configured": budget is not None,
        "reasoning_budget_tokens": budget if budget is not None else 0,
        "thinking_max_codeblocks": max_cb,
        "script_filter": sf_mode,
        "reasoning_loop_recovery": loops,
        "idle_unload_s": over["idle_unload_s"] if "idle_unload_s" in over else
        number("idle_unload_s", float, "a number of seconds"),
        "min_free_vram_mib": over["min_free_vram_mib"] if "min_free_vram_mib" in over else
        number("min_free_vram_mib", int, "a whole number of MiB"),
        "before_load": over.get("before_load") or cfg.get("before_load") or None,
        "before_load_timeout_s": timeout,
        "before_load_ignore_failure": cfg.get("before_load_ignore_failure") is True,
        "before_load_strict": cfg.get("before_load_strict") is True,
        "memory_debug": bool(_srv().os.environ.get("STRATA_MEMORY_DEBUG")) or cfg.get("memory_debug") is True,
        # 0.1.45: the model card's sampling (MODEL_CARD_SAMPLING) for the Strata project's families and Qwen4 on
        # strata-poly (which declares "arch": "qwen4exp"); other models on strata-poly have no "arch" and keep
        # their own defaults
        "model_arch": "qwen4exp" if cfg.get("arch") == "qwen4exp" else (
            None if _srv().poly_engine(cfg) else cfg.get("arch") or "qwen4exp"),
        "answer_room": cfg.get("answer_room") is not False,                 # 0.1.45: see ANSWER_ROOM_MIN_CAP
    }


def load_tokenizer(tpath: Path):
    """The tokenizer of a model's tokenizer directory (tools/strata_tokenizer.py wrote it), or None when the
    directory has none."""
    if not (tpath / "vocab.json").exists():
        return None
    import strata_tokenizer as ST
    return ST.Tokenizer.from_dir(tpath)


def engine_exe(cfg: dict) -> str:
    """The config's engine as an absolute path.  A relative "exe" is the config's cwd's: Windows' CreateProcess resolves
    "engine/strata.exe" against nothing it is told about (WinError 2)."""
    return cfg["exe"] if _srv().os.path.isabs(cfg["exe"]) else _srv().os.path.abspath(_srv().os.path.join(cfg.get("cwd") or ".", cfg["exe"]))


_start_options = {"offline": False, "batch_telemetry": None, "_prof": None}   # the command line's: the same for every model this process starts


def _resolve_cfg_exe_safe(cfg: dict) -> str:
    """Resolve cfg['exe'] with the same component/relative-path logic as start_model() without failing."""
    raw = cfg.get("exe")
    if not raw:
        return ""
    if _srv().engine_component.is_reference(raw):
        try:
            return _srv()._component_exe(raw, cfg)
        except BaseException:
            return str(raw)
    return raw if _srv().os.path.isabs(raw) else _srv().os.path.abspath(_srv().os.path.join(cfg.get("cwd") or ".", raw))


def _startup_needs_tok_before_spawn(cfg: dict) -> bool:
    """True when start_model() needs the real tokenizer before spawning the engine
    (legacy non-poly strata binaries with effort_position == 'end')."""
    if cfg.get("effort_position") != "end":
        return False
    exe = _srv()._resolve_cfg_exe_safe(cfg)
    if not _srv()._is_poly_binary(cfg, exe):
        return True
    fb = cfg.get("split_fallback")
    if isinstance(fb, dict) and fb.get("exe"):
        cfg2 = {k: v for k, v in cfg.items() if k not in _srv().SPLIT_KEYS + ("exe", "args", "env", "layer_split", "replicas", "user_args", "drafting")}
        cfg2.update(fb)
        exe2 = _srv()._resolve_cfg_exe_safe(cfg2)
        if not _srv()._is_poly_binary(cfg2, exe2):
            return True
    return False


def start_model(cfg: dict, tok, lazy: bool = False):
    """A run config's engine, started (with `lazy`: left for the first request to start), and its vision encoder:
    (engine, vision, sampling defaults, the engine's arguments for an effort at the end or None, and the replica
    card groups).  SystemExit for
    a config that cannot be used, RuntimeError for an engine that does not start."""
    offline, batch_telemetry = _srv()._start_options["offline"], _srv()._start_options["batch_telemetry"]
    prof_box = _srv()._start_options.get("_prof")
    # Also apply verified autotune profile on --switch-on-request model switches (skipped if already applied in _main).
    if _srv()._start_options.get("_autotune_applied_cfg_id") != id(cfg) and _srv()._start_options.get("profile_mode") not in (None, "off"):
        sk = _cfg_source_key(cfg)
        switch_cfg_path = _CONFIG_SOURCE_PATHS.get(sk) or _CONFIG_SOURCE_PATHS.get((sk[0], "", sk[2], sk[3]))
        cfg = _apply_autotune_profile(
            cfg,
            _srv()._start_options.get("profile_mode"),
            _srv()._start_options.get("profile_path"),
            config_path=switch_cfg_path,
        )
    vision = None
    vision_init_ms = 0.0
    vision_mode = "none"
    vision_async = False
    # The engine's own environment. It carries the offline policy too: an engine that fetched a
    # missing shard or a plugin would break the promise the flag makes.
    env = _srv().child_env(cfg, offline=offline)
    _srv().configure_batch_telemetry_env(env, cfg, batch_telemetry)
    sampling_defaults = _srv().sampling_defaults_from_config(cfg)
    if sampling_defaults:
        pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
        print(f"[strata] sampling defaults from the config: {pretty}", flush=True)
    for line in _srv().card_roles_lines(cfg):             # the card roles: said first; every card Off stops here, before anything touches a card
        print(line, flush=True)
    if cfg.get("vision"):
        # relative paths are the config's cwd's, as for the engine below
        vcfg = {k: (_srv().os.path.abspath(_srv().os.path.join(cfg.get("cwd") or ".", v))
                    if k in ("exe", "mmproj", "model") and isinstance(v, str) and not _srv().os.path.isabs(v) else v)
                for k, v in cfg["vision"].items() if not (k == "exe" and _srv().engine_component.is_reference(v))}
        if _srv().engine_component.is_reference(cfg["vision"].get("exe")):     # the engine from the component folder
            vcfg["exe"] = _srv()._component_exe(cfg["vision"]["exe"], cfg)
        pw_cap = _srv()._configured_pool_workers(cfg)
        if pw_cap is not None and not vcfg.get("threads"):              # #6497: inherit explicit CPU thread cap
            vcfg["threads"] = pw_cap
        elastic = (
            _srv().Vision.elastic_of(vcfg)
            if hasattr(_srv().Vision, "elastic_of")
            else (vcfg.get("elastic") is True or ("elastic" not in vcfg and not vcfg.get("gpu")))
        )
        vision_async = (not lazy) and (not elastic) and _srv().server_parallel_startup_enabled()
        vision_mode = "elastic" if elastic else ("lazy" if lazy else ("async" if vision_async else "sync"))
        if not vision_async:
            print("the vision encoder starts with the first picture (elastic) ..." if elastic else
                  "loading the vision encoder ..." if not lazy else
                  "vision encoder unloaded; it starts with the model ...", flush=True)
        # strata-poly: an elastic GPU encoder works as with the Strata project's engine.  Its image turns ask the
        # VRAM command for the startup reserve plus elastic_mib and give it back with a bare VRAM (Service._vision_up,
        # _engine_reserve, _poly_startup_reserve), so the reserve of 0 that once kept it off is not asked any more.
        if vcfg.get("elastic") is True and _srv().layer_split_of(cfg):
            # the engine turns --vram-elastic off on a layer split (a cache per GPU): the encoder still starts
            # with the first picture and stops when idle, but its VRAM has to be free already
            print('[strata] images: on a layer split the expert cache cannot make room for the image encoder (the '
                  'engine turns --vram-elastic off); keep its VRAM free with "--vram-reserve-mib" on the '
                  "encoder's GPU, or the first picture may not get it", flush=True)
        if _srv().shm_enabled() and _srv().shm_available():
            _srv().sweep_orphan_linux_shm()
        t_vi0 = _srv().time.perf_counter() if isinstance(prof_box, dict) else 0.0
        vision = _srv().Vision(vcfg, log=_srv().appendlog.open_append(cfg["log"]) if cfg.get("log") else None,
                        env=_srv().vision_env(cfg, env), lazy=lazy or vision_async,
                        allow_win8g_default=_srv()._win8g_vision_default_allowed(cfg, vcfg))
        budget_notice = getattr(vision, "startup_budget_notice", None)
        if callable(budget_notice):
            print(budget_notice(), flush=True)
        if isinstance(prof_box, dict):
            vision_init_ms = (_srv().time.perf_counter() - t_vi0) * 1000.0
    print("model unloaded; the first request loads it ..." if lazy else
          "loading the model (the first start takes a minute or two) ...", flush=True)
    _srv().warn_budget_over_ram(_srv().engine_args(cfg, announce=False) if "args" in cfg else [])      # #1080
    note = _srv().card_note(cfg, env)
    if note:
        print(note, flush=True)
    arch_line = _srv().engine_arch_note(cfg)
    if arch_line:
        print(arch_line, flush=True)
    igpu_line = _srv().igpu_split_warning(cfg)
    if igpu_line:
        print(igpu_line, flush=True)
    if _srv().layer_split_of(cfg):
        try:
            split = _srv().layer_split_value(cfg)          # #644: before the (minutes-long) start
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        print(f"[strata] layer split across GPUs {_srv().gpu_list(cfg)} ({split})", flush=True)
    elif len(_srv().gpu_list(cfg)) > 1:
        print(f"[strata] GPUs {_srv().gpu_list(cfg)}: the later card(s) serve as the peer expert tier (--peer-device)",
              flush=True)
    # a relative "exe" is the config's cwd's: Windows' CreateProcess resolves "engine/strata.exe" against nothing
    # it is told about (WinError 2), so it is made absolute here
    if _srv().engine_component.is_reference(cfg["exe"]):      # "component:strata-engine": the engine package for this PC
        exe = _srv()._component_exe(cfg["exe"], cfg)
    else:
        exe = cfg["exe"] if _srv().os.path.isabs(cfg["exe"]) else _srv().os.path.abspath(_srv().os.path.join(cfg.get("cwd") or ".", cfg["exe"]))
    try:
        silence = _srv().engine_silence_s(cfg)             # #481: checked before the (minutes-long) start
        _srv().apply_ready_timeout(cfg)
        max_active_decode, decode_quantum = _srv().configured_decode_cap(cfg)
        _srv().configured_exact_top_k(cfg)
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    try:
        effort_end_on, effort_cli = _srv().resolve_effort_end(cfg, exe, tok)  # #458
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    from serve import replicas as rp
    try:
        groups = rp.gpu_groups(cfg)
    except rp.ReplicaConfigError as e:
        raise SystemExit(f"[strata] config {e}")
    from serve import split as split_mod
    try:
        split = split_mod.split_spec(cfg)
        if split:
            split_mod.check_cfg(cfg, split)
    except split_mod.SplitConfigError as e:
        raise SystemExit(f"[strata] config {e}")
    t_eng0 = _srv().time.perf_counter() if isinstance(prof_box, dict) else 0.0
    if groups:
        engine = _srv().start_replicas(cfg, groups, exe, effort_cli or [], lazy, offline=offline)
    elif split:
        engine = _srv().start_split(cfg, split, exe, effort_cli or [], lazy, offline=offline)
    else:
        engine = _srv().start_engine_or_fallback(cfg, exe, effort_cli, env, lazy, tok, offline=offline, batch_telemetry=batch_telemetry)
    engine_start_ms = (_srv().time.perf_counter() - t_eng0) * 1000.0 if isinstance(prof_box, dict) else 0.0
    # Start non-elastic Vision AFTER engine READY so strata-poly's fill_expert_cache() never races Vision VRAM.
    if vision_async and vision is not None and not getattr(vision, "elastic", False) and hasattr(vision, "start_async"):
        print("starting the vision encoder in the background ...", flush=True)
        vision.start_async()
    if isinstance(prof_box, dict):
        prof_box["vision_init_ms"] = vision_init_ms
        prof_box["vision_mode"] = vision_mode
        prof_box["engine_start_ms"] = engine_start_ms
    effort_end = effort_cli if effort_cli is not None else (True if effort_end_on else None)
    engine.silence_s = silence                      # an attribute of its own: restart() keeps it
    for target in (getattr(engine, "engines", None) or ([engine.decode] if hasattr(engine, "decode") else [engine])):
        target.max_active_decode = max_active_decode
        target.decode_quantum = decode_quantum
        if cfg.get("arch") is not None:
            target.arch = cfg.get("arch")
        if max_active_decode is not None and getattr(target, "batch", 0) > 1:
            if getattr(target, "slot_gs", 0) > 1:
                print(f"[strata] max_active_decode={max_active_decode}: disabled on pipelined --batch-groups "
                      f"(slot_gs={target.slot_gs})", flush=True)
            else:
                eff = target._effective_max_active_decode()
                dq = target._effective_decode_quantum()
                print(f"[strata] active decode cap: max_active_decode={max_active_decode} "
                      f"(effective {eff}/{target.batch} resident slots, quantum={dq or 'turn-boundary'})", flush=True)
    _srv().warn_tight_ram(engine.info.get("arena_mib"))
    note = _srv().desktop_vram_note(cfg.get("backend"), engine.info.get("vram_free_mib"), engine.spawn[1],
                             _srv().linux_desktop()) if not groups and not split else None
    if note:                                        # #560 #516: before --open starts a browser on that card
        print(note, flush=True)
    return engine, vision, sampling_defaults, effort_end, groups


def shutdown(svc: Service, httpd, hub=None) -> None:
    """Ctrl+C / SIGTERM: stop serving, then end the engine and the vision encoder that run now - after a switch not the
    ones the server started with (#37) - and the MCP servers PolyStrata started."""
    svc.idle_stop.set()                                 # no idle unload of an engine that is being closed
    precommit_shutdown = svc._turn_precommit.shutdown if hasattr(svc, "_turn_precommit") else None
    for stop in filter(None, (httpd.shutdown, precommit_shutdown)):
        try:
            stop()
        except KeyboardInterrupt:
            pass
    engine, vision = svc.engine, svc.vision
    vision_close = (getattr(vision, "shutdown", None) or getattr(vision, "close", None)) if vision is not None else None
    closers = [getattr(engine, "close", None), vision_close, hub.close if hub is not None else None]
    for close in filter(None, closers):
        try:
            close()
        except KeyboardInterrupt:                       # a second Ctrl+C: don't wait for the engine to free its memory
            for eng in (getattr(engine, "engines", None)
                        or ([engine.prefill, engine.decode]
                            if hasattr(engine, "prefill") and hasattr(engine, "decode")
                            else [engine])):
                proc = getattr(eng, "proc", None)
                if proc is not None:
                    try:
                        proc.kill()
                    except OSError:
                        pass
    try:
        from serve import cache_drop
        cache_drop.drop_after_exit(engine)               # opt-in (STRATA_DROP_CACHE_ON_EXIT=1), default unchanged
    except Exception as e:  # noqa: BLE001 - never block the exit
        print(f"[strata] could not release the model files' cache: {e}", flush=True)


def _autocorrect_shape_config(cfg: dict) -> None:
    """Auto-correct misconfigured Hy4-Flash run configs whose `--native` / `--model` points to a shape-engine
    `.strata`/`.gguf` file while `arch` / `exe` were left as the generic `strata-engine`."""
    if not isinstance(cfg, dict):
        return
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    model_val = None
    for i, tok in enumerate(args):
        if tok in ("--native", "--model") and i + 1 < len(args):
            model_val = str(args[i + 1])
            break
    if not model_val:
        return
    exe = str(cfg.get("exe") or "")
    exe_base = exe.replace("\\", "/").rsplit("/", 1)[-1].lower()
    generic_exe = (not exe) or exe == "component:strata-engine" or exe_base in ("strata", "strata.exe")
    if _srv().hy4_kind.is_hy4_model_path(model_val) or "--engram" in args:
        if cfg.get("arch") != _srv().hy4_kind.ARCH:
            cfg["arch"] = _srv().hy4_kind.ARCH
        if generic_exe:
            cfg["exe"] = _srv().hy4_kind.REFERENCE


def _ensure_shape_tokenizer(cfg: dict, tpath: Path) -> bool:
    """Auto-generate missing `vocab.json` on the fly locally for Hy4-Flash (`.strata`/`.gguf`) models before failing
    with 'the model's tokenizer is missing'. Local-only (zero network calls on the start path)."""
    if (tpath / "vocab.json").exists():
        return True
    if not isinstance(cfg, dict):
        return False
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    model_raw = next((str(args[i + 1]) for i, tok in enumerate(args) if tok in ("--native", "--model") and i + 1 < len(args)), None)
    if not _srv().hy4_kind.is_hy4(cfg) and not (model_raw and _srv().hy4_kind.is_hy4_model_path(model_raw)):
        return False
    cwd = Path(str(cfg.get("cwd") or "."))
    model_path = None
    if model_raw:
        p = Path(model_raw)
        model_path = p if p.is_absolute() else (cwd / p)
    tools_dir = str(Path(_srv().__file__).resolve().parents[1] / "tools")
    if tools_dir not in _srv().sys.path:
        _srv().sys.path.insert(0, tools_dir)
    try:
        tok_mod = __import__("hy4_tokenizer")
    except Exception:                                   # noqa: BLE001
        return False
    # 1. Direct Python Section 0 read from `.strata`
    if model_path is not None and model_path.is_file() and model_path.suffix.lower() == ".strata":
        try:
            tok_mod.convert_manifest(tok_mod.read_manifest(model_path), tpath)
            if (tpath / "vocab.json").exists():
                print(f"[strata] generated missing tokenizer from {model_path.name} -> {tpath}", flush=True)
                return True
        except Exception:                               # noqa: BLE001
            pass
    # 2. Companion tokenizer.json / tokenizer.hf.json + chat_template.jinja
    search_dirs: list[Path] = []
    if model_path is not None:
        search_dirs.append(model_path.parent)
    for d in (tpath, tpath.parent):
        if d not in search_dirs:
            search_dirs.append(d)
    for base in search_dirs:
        if not base.is_dir():
            continue
        for tok_name in ("tokenizer.json", "tokenizer.hf.json"):
            tj = base / tok_name
            ct = base / "chat_template.jinja"
            if tj.is_file() and ct.is_file():
                try:
                    tok_mod.convert_files(tj, ct, tpath)
                    if (tpath / "vocab.json").exists():
                        print(f"[strata] generated missing tokenizer from {tj} -> {tpath}", flush=True)
                        return True
                except Exception:                       # noqa: BLE001
                    pass
    # 3. Export via the shape engine binary (`--export-tokenizer`)
    if model_path is not None and model_path.is_file() and model_path.suffix.lower() == ".strata":
        try:
            resolved = _srv().with_component_engine(dict(cfg))
            exe_raw = resolved.get("exe")
            exe = Path(exe_raw) if exe_raw else None
            if exe is not None and not exe.is_absolute():
                exe = cwd / exe
            if exe is not None and exe.is_file():
                raw = tpath.with_name(tpath.name + "-export")
                raw.mkdir(parents=True, exist_ok=True)
                env = _srv().quiet_crash_env(dict(_srv().os.environ))
                var = "PATH" if _srv().os.name == "nt" else ("DYLD_LIBRARY_PATH" if _srv().sys.platform == "darwin" else "LD_LIBRARY_PATH")
                dirs = [str(exe.resolve().parent)] + [str(d) for d in (resolved.get("lib_dirs") or []) if Path(d).is_dir()]
                env[var] = _srv().os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
                done = subprocess.run([str(exe), "--export-tokenizer", str(model_path), str(raw)],
                                      capture_output=True, text=True, errors="replace", timeout=60, env=env,
                                      **windows_no_window_kwargs())
                if done.returncode == 0 and (raw / "tokenizer.hf.json").is_file() and (raw / "chat_template.jinja").is_file():
                    tok_mod.convert_files(raw / "tokenizer.hf.json", raw / "chat_template.jinja", tpath)
                    if (tpath / "vocab.json").exists():
                        print(f"[strata] exported missing tokenizer via {exe.name} -> {tpath}", flush=True)
                        return True
        except Exception:                               # noqa: BLE001
            pass
    return (tpath / "vocab.json").exists()


def _resolve_profile_mode(cli_profile: str | None) -> str:
    """Resolve effective autotune profile mode with strict precedence: explicit CLI > STRATA_PROFILE > 'auto'."""
    valid = ("auto", "off", "lossless", "max-speed")
    if cli_profile is not None:
        mode = str(cli_profile).strip().lower()
        if mode in valid:
            return mode
    env_mode = os.environ.get("STRATA_PROFILE", "").strip().lower()
    if env_mode in valid:
        return env_mode
    return "auto"


def _extract_vram_reserve_mib(args: list | tuple) -> int | None:
    toks = [str(x) for x in (args or ())]
    val: int | None = None
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == "--vram-reserve-mib" and i + 1 < len(toks):
            try:
                val = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        if t.startswith("--vram-reserve-mib="):
            try:
                val = int(t.split("=", 1)[1])
            except ValueError:
                pass
        i += 1
    return val


def _enforce_vram_reserve_floor(args: list[str], floor_mib: int) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        t = args[i]
        if t == "--vram-reserve-mib" and i + 1 < len(args):
            try:
                cur = int(args[i + 1])
            except ValueError:
                cur = floor_mib
            out.extend([t, str(max(cur, floor_mib))])
            i += 2
            continue
        if t.startswith("--vram-reserve-mib="):
            try:
                cur = int(t.split("=", 1)[1])
            except ValueError:
                cur = floor_mib
            out.append(f"--vram-reserve-mib={max(cur, floor_mib)}")
            i += 1
            continue
        out.append(t)
        i += 1
    return out


def _apply_autotune_profile(
    cfg: dict,
    profile_mode: str | None,
    profile_path: str | None,
    config_path: str | None = None,
) -> dict:
    """Default-on verified profile loader for `~/.polystrata/autotune_profiles.json`.

    - Precedence: explicit `profile_mode` wins over `STRATA_PROFILE` env var, which wins over `"auto"`.
    - `profile_mode == "off"`: immediate 0-ms no-op (strictly unmodified defaults).
    - `profile_mode in ("auto", "lossless", "max-speed")`: fast-path checks whether the
      profile store file exists and is non-empty before probing hardware (0 subprocesses
      on fresh installs or unit tests). When a verified non-rollback entry matches the
      exact `(hardware, driver, engine, model, draft)` fingerprint, applies it cleanly
      without clobbering explicit `user_args`; otherwise falls back with 0 diff and prints
      a one-line `polystrata tune` hint.
    """
    eff_mode = _resolve_profile_mode(profile_mode)
    if eff_mode == "off" or not cfg or not cfg.get("exe"):
        return cfg
    try:
        from serve.autotune.store import (
            DEFAULT_PROFILE_PATH,
            ProfileStore,
            apply_profile_to_config,
            effective_profile_args,
            effective_profile_env,
            resolve_config_paths,
            select_profile_track,
        )

        store_file = Path(profile_path) if profile_path else DEFAULT_PROFILE_PATH
        if not store_file.is_file():
            return cfg
        p_store = ProfileStore(store_file)
        all_doc = p_store.load_all()
        if not all_doc.get("profiles"):
            return cfg

        from serve.autotune.probe import hardware_fingerprint, probe_hardware

        paths = resolve_config_paths(cfg, config_path)
        req_gpus = paths.get("gpus")
        cfg_max_vram = paths.get("config_max_vram_mib")
        is_multi_gpu = bool((req_gpus and len(req_gpus) >= 2) or paths.get("has_layer_split"))

        p_probe = probe_hardware(
            requested_gpus=req_gpus,
            idle_only=False,
            skip_disk_bench=True,
        )
        p_entry = None
        matched_fp = ""
        matched_rollback_entry = None
        for goal_try in ("agent", "balanced", "decode", "prefill"):
            cand_fp = hardware_fingerprint(
                p_probe,
                model_path=paths["model"],
                engine_path=paths["exe"],
                draft_model=paths["draft_model"],
                goal=goal_try,
                config_max_vram_mib=cfg_max_vram,
                multi_gpu=is_multi_gpu,
            )
            hit = p_store.get(cand_fp)
            if hit:
                chosen = select_profile_track(hit, preset=eff_mode)
                if chosen and chosen.get("verified") and not chosen.get("rollback_to_default"):
                    p_entry = hit
                    matched_fp = cand_fp
                    break
                matched_rollback_entry = hit
                matched_fp = cand_fp
        if p_entry:
            chosen = select_profile_track(p_entry, preset=eff_mode)
            eff_args = effective_profile_args(cfg, p_entry, preset=eff_mode)
            eff_env = effective_profile_env(cfg, p_entry, preset=eff_mode)
            applied = apply_profile_to_config(cfg, p_entry, preset=eff_mode)
            # Never lower a GPU vision VRAM reserve floor (e.g. VISION_RESERVE_MIB set by apply_vision_defaults)
            # when applying a tight --vram-reserve-mib autotune profile to a non-elastic vision config.
            vis = cfg.get("vision")
            if isinstance(vis, dict) and vis.get("gpu") is True and not cfg.get("vram_elastic"):
                prev_res = _extract_vram_reserve_mib(cfg.get("args") or ())
                new_res = _extract_vram_reserve_mib(applied.get("args") or ())
                if prev_res is not None and new_res is not None and new_res < prev_res:
                    applied = dict(applied)
                    applied["args"] = _enforce_vram_reserve_floor(list(applied["args"]), prev_res)
                    eff_args = _enforce_vram_reserve_floor(list(eff_args), prev_res)
            if applied != cfg:
                tier = chosen.get("quality_tier") or p_entry.get("quality_tier") or "lossless"
                parts: list[str] = []
                if eff_args:
                    parts.append(" ".join(eff_args))
                if eff_env:
                    env_summary = " ".join(f"{k}={v}" for k, v in sorted(eff_env.items()))
                    parts.append(f"env={env_summary}")
                detail = " | ".join(parts) if parts else "(env/config updated)"
                print(
                    f"[strata] autotune profile applied ({chosen.get('winner_id')}, tier={tier}, "
                    f"{chosen.get('gain_pct', 0.0):+.1f}%, fp={matched_fp[:12]}): "
                    f"{detail}",
                    flush=True,
                )
                return applied
        elif matched_rollback_entry is not None:
            ms_track = (matched_rollback_entry.get("tracks") or {}).get("best_max_speed") or {}
            ms_hint = (
                f" (max-speed +{ms_track.get('gain_pct', 0.0):.1f}% available via --profile max-speed)"
                if ms_track.get("verified") and not ms_track.get("rollback_to_default")
                else ""
            )
            print(
                f"[strata] autotune profile matched (fp={matched_fp[:12]}): keeping default settings{ms_hint}",
                flush=True,
            )
        else:
            print(
                "[strata] no matching autotune profile for this hardware/model; using defaults "
                "(run: python terminal/polystrata.py tune)",
                flush=True,
            )
    except Exception as exc:
        print(f"[strata] autotune profile skipped: {exc}", flush=True)
    return cfg


def _main(argv=None, *, lifecycle_event=None, interrupt_exit_code: int = 0) -> int:
    _s = _srv()
    Service = _s.Service
    monitored_gpu = _s.monitored_gpu
    gpu_list = _s.gpu_list
    resolve_image_results = _s.resolve_image_results
    child_env = _s.child_env
    startup_prof = _srv().startup_prof_enabled()
    t_main_start = _srv().time.perf_counter() if startup_prof else 0.0
    prof_tok_ms = 0.0
    prof_tok_wait_ms = 0.0
    prof_vision_init_ms = 0.0
    prof_vision_mode = "none"
    prof_engine_start_ms = 0.0
    try:                                               # files made by a run as administrator still belong to the user
        from strata_control import private_files as _pf
        _pf.adopt_user_defaults()
    except Exception:
        pass
    event_sink = lifecycle_event

    def notify_lifecycle(kind: str, payload: dict) -> None:
        nonlocal event_sink
        if event_sink is None:
            return
        try:
            event_sink(kind, payload)
        except (OSError, ValueError):
            # A closed event consumer must not strand the owned engine or API.
            event_sink = None

    ap = argparse.ArgumentParser(description=_srv().__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "strata"], default="mock")
    ap.add_argument("--config", help="strata engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network, :: = all IPv6 interfaces (set an API key); also \"host\" in the config")
    ap.add_argument("--script-cycle", action="store_true",
                    help="with --script given more than once: repeat the scripts by position instead of advancing "
                         "to the last one and staying there, so extra requests a harness makes (a session title, "
                         "a re-ask after a tool result) cannot shift the sequence")
    ap.add_argument("--script-delay", type=float, default=0.0,
                    help="seconds to wait between the mock engine's tokens, so a turn stays live long enough for a "
                         "client to cancel it; the mock honours cancellation between tokens")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--ready-file", help="write a JSON instance record once the API is bound and model state is known")
    ap.add_argument("--owner-fd", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--shutdown-timeout", type=float, default=None,
                    help="opt-in graceful drain deadline in seconds (0..300) before owned requests are cancelled")
    ap.add_argument("--parallel", type=int, default=None,
                    help="request this many simultaneous engine slots without changing the saved config")
    ap.add_argument("--batch-mtp", action="store_true", default=False,
                    help="enable multi-slot MTP speculative drafting alongside --parallel 2..N")
    ap.add_argument("--max-active-decode", default=None,
                    help="opt-in cap on simultaneously active decode slots decoupled from resident --batch slots "
                         "('auto', 0/off, or 1..1024; also \"max_active_decode\" in config or $STRATA_MAX_ACTIVE_DECODE)")
    ap.add_argument("--decode-quantum", default=None,
                    help="opt-in tokens per time-slice when --max-active-decode caps active slots "
                         "(0 = turn-boundary only, 8..4096, default 64; also \"decode_quantum\" or $STRATA_DECODE_QUANTUM)")
    ap.add_argument("--batch-groups", default=None,
                    help="pipeline groups: auto or a positive integer, without changing the saved config")
    ap.add_argument("--max-queue", type=int, default=None,
                    help="maximum inference calls waiting beyond effective engine slots; 0 refuses overload")
    ap.add_argument("--queue-timeout", type=float, default=None,
                    help="maximum seconds waiting for the first engine turn (0.1..600; off by default)")
    ap.add_argument("--batch-telemetry", action=argparse.BooleanOptionalAction, default=None,
                    help="opt in to low-rate engine decode-window samples for /v1/telemetry")
    ap.add_argument("--trace-events", action="store_true", default=False,
                    help="opt-in lightweight engine timing trace events (TTRACE) for /v1/trace and Monitor #ttrace "
                         "(also \"trace_events\": true in the config or $STRATA_TRACE_EVENTS=1; default off)")
    ap.add_argument("--offline", action="store_true",
                    help="do not fetch remote image URLs or start MCP/tool subprocesses")
    ap.add_argument("--allow-image-dir", action="append", default=None, metavar="DIR",
                    help="opt-in directory whose local image files the HTTP API may read (repeatable; also "
                         "\"allow_image_dirs\" in the config; default: local image paths disabled over HTTP)")
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(_srv().ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(the default; kept so older scripts keep working)")
    ap.add_argument("--no-fit-max-tokens", action="store_true",
                    help="answer 400 when prompt + max_tokens does not fit the context, like llama.cpp "
                         "(also \"fit_max_tokens\": false in the config). A prompt that alone does not fit is always 400")
    ap.add_argument("--min-answer-tokens", type=int, default=None, metavar="N",
                    help="minimum answer headroom in tokens when max_tokens is omitted or shortened by "
                         "fit_max_tokens; prompts leaving fewer tokens return 400 so IDE clients can compact "
                         "before hitting the hard context limit (also \"min_answer_tokens\" in the config; "
                         "default 0 = built-in floor of 1024, or 1/4 of a small context)")
    _srv().add_proactive_turn_precommit_arg(ap)
    ap.add_argument("--api-key", default=_srv().os.environ.get("STRATA_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $STRATA_API_KEY. "
                         "Several keys: separate them with commas (key1,key2), as llama.cpp does")
    ap.add_argument("--no-api-key", action="store_true",
                    help="serve on the network without an API key (anyone who can reach the port can use the model; "
                         "also \"api_key\": \"none\" in the config). Warns once, never refuses")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); a request with \"strata_mcp\": true can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--lazy", action="store_true", help="start the API unloaded (the engine and the vision encoder start with the first request)")
    ap.add_argument("--api-monitor", action="store_true",
                    help="the API request monitor at /api-monitor: keeps the last 100 requests' prompts and answers in "
                         "memory (also \"api_monitor\": true in the config; off by default)")
    ap.add_argument("--strict-model", action="store_true",
                    help="reject requests whose 'model' is not the loaded model or an alias "
                         "(also \"strict_model\": true in the config or $STRATA_STRICT_MODEL=1)")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help="unload the model after this many seconds without requests, so other programs (games, other "
                         "model servers) can use the VRAM; the next request loads it again (also \"idle_unload_s\" "
                         "in the config; default: never)")
    ap.add_argument("--min-free-vram-mib", type=int, default=None,
                    help="load an unloaded model only when this much VRAM is free, else answer 503 (also "
                         "\"min_free_vram_mib\" in the config; default: always load)")
    ap.add_argument("--before-load", help="a command run before the model is loaded again (e.g. to unload another "
                                          "server's model; also \"before_load\" in the config, a string or a list)")
    ap.add_argument("--slot-save-path", default=None, metavar="DIR",
                    help="enable POST /slots/0?action=save|restore {\"filename\": NAME} (llama-server's API): the "
                         "conversation the engine holds, to or from DIR/NAME (also \"slot_save_path\" in the config)")
    ap.add_argument("--pin-dir", default=None, metavar="DIR",
                    help="opt-in directory for persisted <name>.bin Host-RAM prefix pins (also \"pin_dir\" in the config)")
    ap.add_argument("--cache-dir", default=None, metavar="DIR",
                    help="opt-in cache directory (<dir>/pins holds persisted prefix pins; also \"cache_dir\" in the config)")
    ap.add_argument("--pin-cache-mib", type=int, default=None, metavar="MIB",
                    help="RAM budget in MiB for named pinned prefixes (default 0 = unlimited)")
    ap.add_argument("--conversation-cache-dir", default=None, metavar="DIR",
                    help="opt-in directory for cross-restart disk-persisted parked conversations (also "
                         "\"conversation_cache_dir\" in the config; empty = off)")
    ap.add_argument("--conversation-cache-disk-dir", default=None, metavar="DIR",
                    help="opt-in directory for non-blocking async conversation disk-tier parking (also "
                         "\"conversation_cache_disk_dir\" in the config; empty = off)")
    ap.add_argument("--conversation-cache-disk-mib", type=int, default=None, metavar="MIB",
                    help="on-disk budget in MiB for parked conversations (default 16384 when disk dir is set)")
    ap.add_argument("--conversation-cache-disk-queue-mib", type=int, default=None, metavar="MIB",
                    help="max RAM in MiB held by in-flight async conversation disk writes (default 4096)")
    ap.add_argument("--conversation-cache-disk-min-tokens", type=int, default=None, metavar="N",
                    help="minimum tokens before parking a conversation to disk (default 1024)")
    ap.add_argument("--conversation-cache-prefault-mib", type=int, default=None, metavar="MIB",
                    help="opt-in prefaulted host buffer pool in MiB for async conversation parking (default 0 = off)")
    ap.add_argument("--script-filter", choices=_srv().SCRIPT_FILTER_MODES, default=None,
                    help="opt-in Unicode script leakage guard: off (default), auto, or ban-cjk "
                         "(also \"script_filter\" in the config)")
    ap.add_argument("--thinking-max-codeblocks", type=int, default=None, metavar="N",
                    help="opt-in: end thinking and let the model answer once it completes N fenced code blocks "
                         "inside thinking (default 0 = off; also \"thinking_max_codeblocks\" in the config)")
    ap.add_argument("--shared-prefix-mib", type=int, default=None, metavar="MIB",
                    help="opt-in RAM/spill budget in MiB for automatically captured shared prefixes "
                         "(also \"shared_prefix_mib\" in the config; default 0 = off)")
    ap.add_argument("--shared-prefix-slots", type=int, default=None, metavar="N",
                    help="opt-in max automatically captured shared prefixes kept, in 1..256 "
                         "(also \"shared_prefix_slots\" in the config; default engine 4)")
    ap.add_argument("--shared-prefix-dir", default=None, metavar="DIR",
                    help="opt-in directory for persistent shared-prefix KV cache across restarts "
                         "(requires --shared-prefix-mib > 0; also \"shared_prefix_dir\" in the config)")
    ap.add_argument("--radix-prefix", action="store_true", default=False,
                    help="opt-in strata-poly dynamic Radix fork-point checkpointing, hot-node prefix promotion, "
                         "and multi-breakpoint extra_marks (also \"radix_prefix\": true in the config; default off)")
    ap.add_argument("--prefill-cache-bias", type=float, default=None, metavar="F",
                    help="opt-in strata-poly short-increment prefill cache bias in [0, 16] (also "
                         "\"prefill_cache_bias\" in the config; default 0 = off)")
    ap.add_argument("--prefill-cache-bias-max", type=int, default=None, metavar="N",
                    help="opt-in strata-poly max unread prompt tokens for --prefill-cache-bias, 0 (unlimited) or "
                         "32..1048576 (also \"prefill_cache_bias_max\" in the config; default 256)")
    ap.add_argument("--prefill-prefetch", action="store_true", default=False,
                    help="opt-in strata-poly async page prefetch advisory for cold prefill experts (also "
                         "\"prefill_prefetch\": true in the config; default off)")
    ap.add_argument("--reasoning-budget-tokens", type=int, default=None, metavar="N",
                    help="default thinking token budget for requests that omit their own budget (0 = unlimited; "
                         "also \"reasoning_budget_tokens\" in the config; explicit request budgets and "
                         "reasoning_effort='none' still win)")
    ap.add_argument("--replicas", type=int, default=None, metavar="N",
                    help="data-parallel replicas (opt-in): cut the \"gpu\" list into N equal groups and run one engine on "
                         "each, requests spread over them (also \"replicas\" in the config: a number, or "
                         "[{\"gpus\": [0, 1]}, {\"gpus\": [2, 3]}])")
    ap.add_argument("--switch-on-request", action="store_true",
                    help="list every installed model (each strata-<model>.json beside the config) in /v1/models, and "
                         "load the one a request names, the loaded one stopped first (also \"switch_on_request\": "
                         "true in the config; default: every request is answered by the loaded model)")
    ap.add_argument("--split-serve", default=None, metavar="PREFILL,DECODE",
                    help="split serving (opt-in): one engine on card PREFILL reads the prompt, a second on card DECODE makes "
                         "the answer, the session handed over in RAM (also \"split_serve\" in the config: "
                         "{\"prefill_gpu\": 0, \"decode_gpu\": 1}; docs/SPLIT_SERVE.md)")
    ap.add_argument("--profile", choices=["auto", "off", "lossless", "max-speed"], default=None,
                    help="autotune profile loading from ~/.polystrata/autotune_profiles.json: "
                         "auto (default: apply verified matching profile if present, else 0-diff defaults), "
                         "lossless (strict T=0 track), max-speed (verified KV-quant/FP8 track), or off (disabled; "
                         "CLI overrides $STRATA_PROFILE)")
    ap.add_argument("--profile-path", default=None, metavar="PATH",
                    help="optional custom path to autotune_profiles.json")
    launch_args = list(_srv().sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(launch_args)
    cfg_overrides = {}                                  # #37: written into every model's config, this one's and a switch's
    if a.engine == "strata" and (_rt := _srv().rttime_limit_note()):   # #3238: say it before the first unexplained -9
        print("[strata] WARNING: " + _rt, flush=True)
    _srv().OPENS_BROWSER = bool(a.open)
    # Every ordinary way of being asked to stop takes Ctrl+C's path (QUIT to the engine, then exit): SIGTERM (#96 docker
    # stop; systemd), SIGHUP (the terminal closed, ssh dropped), and on Windows Ctrl+Break and the console's close,
    # logoff and shutdown events. They are installed before anything slow starts, so one that arrives while the model
    # loads is not the default "die at once". SIGINT keeps Python's own handler (a second Ctrl+C stops waiting).
    termination = "sigint"
    finished = threading.Event()                        # set when the clean stop is over (a Windows console handler waits for it)

    def request_stop(reason: str):
        nonlocal termination
        termination = reason
        if threading.current_thread() is threading.main_thread():
            raise KeyboardInterrupt
        import _thread
        _thread.interrupt_main()
    _srv().lifeline.install_stop_handlers(request_stop, finished)
    if a.owner_fd is not None:
        try:
            _srv().owner_guard.start(a.owner_fd, grace=(a.shutdown_timeout or 0) + 40)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
    if a.shutdown_timeout is not None and not 0 <= a.shutdown_timeout <= 300:
        ap.error("--shutdown-timeout must be in 0..300 seconds")
    config_bytes = Path(a.config).read_bytes() if a.config else b""
    cfg = _srv().parse_config_text(config_bytes.decode("utf-8-sig"), a.config) if a.config else {}   # Notepad adds a BOM
    _srv().split_joined_args(cfg)
    from strata_control import retired
    _ds = retired.config_reason(cfg) if a.config else None
    if _ds:                                             # DeepSeek: this PolyStrata no longer runs it; stop before the engine starts (retired.py)
        print(retired.server_line(_ds), flush=True)
        return 2
    if a.config and a.engine == "strata" and not _srv().hy4_kind.is_hy4(cfg):     # (the Hy4-Flash engine has no tuning knobs)
        cfg = _srv().apply_saved_tuning(cfg)
    attestation_key = _srv().os.environ.pop("STRATA_OWNER_ATTEST_KEY", None)
    launch_attestation = None
    if a.owner_fd is not None:
        if attestation_key is None or not re.fullmatch(r"[0-9a-f]{64}", attestation_key):
            ap.error("owned server needs a private launch attestation key")
        launch_attestation = _srv().launch_identity.attestation(bytes.fromhex(attestation_key),
                                                          config_bytes, launch_args)
    if "batch_telemetry" in cfg and type(cfg["batch_telemetry"]) is not bool:
        ap.error("batch_telemetry must be true or false")
    if "trace_events" in cfg and cfg["trace_events"] is not None and type(cfg["trace_events"]) is not bool:
        ap.error("trace_events must be true or false")
    if "exact_top_k" in cfg and cfg["exact_top_k"] is not None and type(cfg["exact_top_k"]) is not bool:
        ap.error("exact_top_k must be true or false")
    try:
        ready_path = _srv().ready_file.preflight(a.ready_file) if a.ready_file else None
    except ValueError as e:
        ap.error(str(e))
    max_queue = a.max_queue if a.max_queue is not None else cfg.get("max_queue")
    if max_queue is not None and (isinstance(max_queue, bool) or not isinstance(max_queue, int)
                                  or not 0 <= max_queue <= 4096):
        ap.error("--max-queue / max_queue must be a whole number in 0..4096")
    queue_timeout = a.queue_timeout if a.queue_timeout is not None else cfg.get("queue_timeout")
    if queue_timeout is not None and (isinstance(queue_timeout, bool) or not isinstance(queue_timeout, (int, float))
                                      or not math.isfinite(queue_timeout) or not 0.1 <= queue_timeout <= 600):
        ap.error("--queue-timeout / queue_timeout must be finite seconds in 0.1..600")
    if queue_timeout is not None and max_queue is None:
        ap.error("--queue-timeout requires --max-queue / max_queue to bound pending calls")
    if a.parallel is not None:
        if a.parallel < 1 or a.parallel > 1024:
            ap.error("--parallel must be in 1..1024; the engine may reduce it to the supported count")
        if _srv().parallel_flag_conflicts(cfg):
            ap.error("--parallel conflicts with an explicit --batch/--slots in the saved engine args")
        cfg["parallel"] = cfg_overrides["parallel"] = a.parallel
    if a.batch_mtp:
        cfg["batch_mtp"] = cfg_overrides["batch_mtp"] = True
    if a.max_active_decode is not None:
        try:
            parsed_mad = _srv().parse_max_active_decode(a.max_active_decode)
        except ValueError as e:
            ap.error(f"--max-active-decode: {e}")
        cfg["max_active_decode"] = cfg_overrides["max_active_decode"] = parsed_mad
    if a.decode_quantum is not None:
        try:
            parsed_dq = _srv().parse_decode_quantum(a.decode_quantum)
        except ValueError as e:
            ap.error(f"--decode-quantum: {e}")
        cfg["decode_quantum"] = cfg_overrides["decode_quantum"] = parsed_dq
    if a.batch_groups is not None:
        if a.batch_groups != "auto" and (not a.batch_groups.isdecimal() or int(a.batch_groups) < 1):
            ap.error("--batch-groups must be auto or a positive integer")
        if not cfg or "args" not in cfg:
            ap.error("--batch-groups needs an engine config")
        if "--batch-groups" in cfg["args"]:
            ap.error("--batch-groups conflicts with the saved engine args")
        cfg["args"] = [*cfg["args"], "--batch-groups", a.batch_groups]
    _srv().lift_reasoning_effort_arg(cfg)
    if a.replicas is not None:
        cfg["replicas"] = cfg_overrides["replicas"] = a.replicas
    if a.split_serve is not None:
        pair = [x.strip() for x in a.split_serve.split(",")]
        if len(pair) != 2 or not all(x.isdecimal() for x in pair):
            ap.error("--split-serve takes two card numbers: PREFILL,DECODE (for example 0,1)")
        cfg["split_serve"] = {**(cfg.get("split_serve") if isinstance(cfg.get("split_serve"), dict) else {}),
                              "prefill_gpu": int(pair[0]), "decode_gpu": int(pair[1])}
    if a.gpu is not None:
        cfg_overrides["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    if a.pin_dir is not None:
        cfg_overrides["pin_dir"] = a.pin_dir
    if a.cache_dir is not None:
        cfg_overrides["cache_dir"] = a.cache_dir
    if a.pin_cache_mib is not None:
        if a.pin_cache_mib < 0:
            ap.error("--pin-cache-mib must be 0 or more")
        cfg_overrides["pin_cache_mib"] = a.pin_cache_mib
    if a.min_answer_tokens is not None and a.min_answer_tokens < 0:
        ap.error("--min-answer-tokens must be 0 or more")
    if a.conversation_cache_dir is not None:
        if not a.conversation_cache_dir.strip():
            ap.error("--conversation-cache-dir must be a non-empty directory path")
        cfg_overrides["conversation_cache_dir"] = a.conversation_cache_dir
    if a.conversation_cache_disk_dir is not None:
        cfg_overrides["conversation_cache_disk_dir"] = a.conversation_cache_disk_dir
    for flag_name, attr_name in (
        ("--conversation-cache-disk-mib", "conversation_cache_disk_mib"),
        ("--conversation-cache-disk-queue-mib", "conversation_cache_disk_queue_mib"),
        ("--conversation-cache-disk-min-tokens", "conversation_cache_disk_min_tokens"),
        ("--conversation-cache-prefault-mib", "conversation_cache_prefault_mib"),
    ):
        val = getattr(a, attr_name)
        if val is not None:
            if val < 0:
                ap.error(f"{flag_name} must be 0 or more")
            cfg_overrides[attr_name] = val
    if a.thinking_max_codeblocks is not None and a.thinking_max_codeblocks < 0:
        ap.error("--thinking-max-codeblocks must be 0 or more")
    if a.shared_prefix_mib is not None:
        if a.shared_prefix_mib < 0:
            ap.error("--shared-prefix-mib must be 0 or more")
        cfg_overrides["shared_prefix_mib"] = a.shared_prefix_mib
    if a.shared_prefix_slots is not None:
        if a.shared_prefix_slots < 1 or a.shared_prefix_slots > 256:
            ap.error("--shared-prefix-slots must be in 1..256")
        cfg_overrides["shared_prefix_slots"] = a.shared_prefix_slots
    if a.shared_prefix_dir is not None:
        if not a.shared_prefix_dir.strip():
            ap.error("--shared-prefix-dir must be a non-empty directory path")
        cfg_overrides["shared_prefix_dir"] = a.shared_prefix_dir
    if a.radix_prefix:
        cfg_overrides["radix_prefix"] = True
    if a.prefill_cache_bias is not None:
        if not math.isfinite(a.prefill_cache_bias) or not 0.0 <= a.prefill_cache_bias <= 16.0:
            ap.error("--prefill-cache-bias must be a finite number in [0, 16]")
        cfg_overrides["prefill_cache_bias"] = a.prefill_cache_bias
        cfg_overrides["_cli_prefill_cache_bias"] = True
    if a.prefill_cache_bias_max is not None:
        if a.prefill_cache_bias_max != 0 and not 32 <= a.prefill_cache_bias_max <= 1048576:
            ap.error("--prefill-cache-bias-max must be 0 (unlimited) or in 32..1048576")
        cfg_overrides["prefill_cache_bias_max"] = a.prefill_cache_bias_max
        cfg_overrides["_cli_prefill_cache_bias_max"] = True
    if a.prefill_prefetch:
        cfg_overrides["prefill_prefetch"] = True
    if a.trace_events:
        cfg_overrides["trace_events"] = True
    if a.reasoning_budget_tokens is not None:
        if a.reasoning_budget_tokens < 0:
            ap.error("--reasoning-budget-tokens must be 0 or more")
        cfg_overrides["reasoning_budget_tokens"] = a.reasoning_budget_tokens
    # (the file was read above, its saved tuning, --parallel, --batch-groups and --split-serve put on it: read again,
    # it lost them, and a server started with --parallel 16 answered one request at a time)
    cfg = {**cfg, **cfg_overrides} if a.config else dict(cfg_overrides)
    try:
        _sp_mib = _srv().effective_shared_prefix_mib(cfg)
        _sp_dir = _srv().configured_shared_prefix_dir(cfg)
        _ = _srv().effective_shared_prefix_slots(cfg)
        _ = _srv().effective_radix_prefix(cfg)
        if _sp_dir and _sp_mib <= 0:
            ap.error("--shared-prefix-dir requires --shared-prefix-mib > 0")
    except ValueError as e:
        ap.error(str(e))
    if a.config and not _srv().configured_pin_dir(cfg):
        default_pins = Path(a.config).with_name(Path(a.config).stem + ".pins")
        if default_pins.is_dir() and (
            any(default_pins.glob("*.bin"))
            or ((default_pins / "disk").is_dir() and any((default_pins / "disk").glob("*.bin")))
        ):
            cfg["_existing_pin_dir"] = str(default_pins)
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    supplied_args = argv if argv is not None else _srv().sys.argv[1:]
    if ("STRATA_API_KEY" in _srv().os.environ and not _srv().os.environ["STRATA_API_KEY"].strip()) or \
            any((x == "--api-key" and i + 1 < len(supplied_args) and not supplied_args[i + 1].strip()) or
                x.strip() == "--api-key=" for i, x in enumerate(supplied_args)):
        print("[strata] an API key was given but it is empty: set a key, or leave it out", file=_srv().sys.stderr)
        return 2
    raw_key = a.api_key or cfg.get("api_key", "")
    no_key_chosen = bool(getattr(a, "no_api_key", False)) or _srv().explicit_no_key(raw_key)
    if _srv().explicit_no_key(raw_key):
        raw_key = ""
    try:
        preflight_api_key = _srv().api_key_of(raw_key)
    except ValueError as e:
        print(f"[strata] {e}: set a key, or leave it out", file=_srv().sys.stderr)
        return 2
    # A key is recommended on a network, never required (owner decision 2026-10-20): the banner below warns once.
    try:                                                # before the minutes of loading: is the port free?
        _srv().Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError as e:
        ap.error(_srv().listen_problem(a.host, a.port, e))
    if cfg:
        _srv()._autocorrect_shape_config(cfg)
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = _srv().ByteTokenizer()
    tcfg = {}
    tpath = Path(a.tokenizer)
    if a.engine == "strata" and not (tpath / "vocab.json").exists():
        _srv()._ensure_shape_tokenizer(cfg, tpath)
    if a.engine == "strata" and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")

    def _load_tok_sync(path: Path):
        tcfg_local = {}
        try:                                            # the pack's pre-tokenizer name and special ids
            tcfg_local = json.loads((path / "tokenizer.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        tok_local = _srv().load_tokenizer(path)                # as a switch reads it: Tokenizer.from_dir, which takes merges.json too
        return tok_local, tcfg_local

    has_vocab = (tpath / "vocab.json").exists()
    defer_tok = (
        _srv().server_parallel_startup_enabled()
        and a.engine == "strata"
        and bool(cfg)
        and has_vocab
        and not (a.lazy or cfg.get("lazy_load") is True)
    )
    if has_vocab and not defer_tok:
        import strata_tokenizer as ST
        t_tok0 = _srv().time.perf_counter() if startup_prof else 0.0
        try:
            tok, tcfg = _load_tok_sync(tpath)
        except ST.UnknownPreTokenizer as e:             # a model with its own splitting rule: stop here, never split with another's
            ap.error(f"the model's tokenizer ({tpath}): {e}")
        if startup_prof:
            prof_tok_ms = (_srv().time.perf_counter() - t_tok0) * 1000.0
    hub = _srv().hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    if a.offline and (hub is not None or cfg.get("before_load") or a.before_load):
        ap.error("--offline requires MCP servers and before_load commands to be disabled in this profile")
    if a.offline:
        # The same decision, reported through the policy module so the two cannot drift: a profile
        # that permits a network source is refused here rather than on its first request.
        try:
            from strata_control import offline as offline_policy
            blocked = offline_policy.ensure_strictly_offline(cfg)
        except ImportError:
            blocked = []
        if blocked:
            ap.error("--offline cannot be strict for this profile: " + "; ".join(blocked))
    lazy = False
    overrides = {"fit_max_tokens": True if a.fit_max_tokens else False if a.no_fit_max_tokens else None, "idle_unload_s": a.idle_unload,
                 "min_free_vram_mib": a.min_free_vram_mib, "before_load": a.before_load}
    if a.pin_dir is not None:
        overrides["pin_dir"] = a.pin_dir
    if a.min_answer_tokens is not None:
        overrides["min_answer_tokens"] = a.min_answer_tokens
    if a.proactive_turn_precommit is not None:
        overrides["proactive_turn_precommit"] = a.proactive_turn_precommit
    if a.cache_dir is not None:
        overrides["cache_dir"] = a.cache_dir
    if a.pin_cache_mib is not None:
        overrides["pin_cache_mib"] = a.pin_cache_mib
    if a.script_filter is not None:
        overrides["script_filter"] = a.script_filter
    if a.thinking_max_codeblocks is not None:
        overrides["thinking_max_codeblocks"] = a.thinking_max_codeblocks
    if a.shared_prefix_mib is not None:
        overrides["shared_prefix_mib"] = a.shared_prefix_mib
    if a.shared_prefix_slots is not None:
        overrides["shared_prefix_slots"] = a.shared_prefix_slots
    if a.shared_prefix_dir is not None:
        overrides["shared_prefix_dir"] = a.shared_prefix_dir
    if a.radix_prefix:
        overrides["radix_prefix"] = True
    if a.reasoning_budget_tokens is not None:
        overrides["reasoning_budget_tokens"] = a.reasoning_budget_tokens
    try:
        settings = _srv().model_settings(cfg, overrides)       # #37: the model's own settings, read again at every switch
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    env_audit_ev = _srv().trace_env_audit.audit_startup_envs(
        _srv().os.environ,
        cfg=cfg,
        args=cfg.get("args") or (),
        register_path=_srv().ROOT / "data" / "settings-register.json",
        stderr=_srv().sys.stderr,
    )
    if a.engine == "strata":
        if not cfg:
            ap.error("--engine strata needs --config")
        cfg = _srv().apply_vision_defaults(_srv().with_component_engine(cfg))
        eff_profile_mode = _resolve_profile_mode(getattr(a, "profile", None))
        eff_profile_path = getattr(a, "profile_path", None)
        cfg = _apply_autotune_profile(cfg, eff_profile_mode, eff_profile_path, config_path=getattr(a, "config", None))
        _srv()._start_options.update(
            offline=a.offline,
            batch_telemetry=a.batch_telemetry,
            profile_mode=eff_profile_mode,
            profile_path=eff_profile_path,
            _autotune_applied_cfg_id=id(cfg),
        )
        lazy = a.lazy or cfg.get("lazy_load") is True
        env = child_env(cfg, offline=a.offline)        # for the monitor's lines below; start_model() makes the engine's own
        tok_thread = None
        tok_box: dict = {"tok": tok, "tcfg": tcfg, "err": None, "ms": 0.0}
        if defer_tok:
            if lazy or _srv()._startup_needs_tok_before_spawn(cfg):
                import strata_tokenizer as ST
                t_tok0 = _srv().time.perf_counter() if startup_prof else 0.0
                try:
                    tok, tcfg = _load_tok_sync(tpath)
                except ST.UnknownPreTokenizer as e:
                    ap.error(f"the model's tokenizer ({tpath}): {e}")
                if startup_prof:
                    prof_tok_ms = (_srv().time.perf_counter() - t_tok0) * 1000.0
            else:
                def _bg_load_tok():
                    t_bg0 = _srv().time.perf_counter() if startup_prof else 0.0
                    try:
                        tok_box["tok"], tok_box["tcfg"] = _load_tok_sync(tpath)
                    except BaseException as exc:  # noqa: BLE001
                        tok_box["err"] = exc
                    finally:
                        if startup_prof:
                            tok_box["ms"] = (_srv().time.perf_counter() - t_bg0) * 1000.0

                tok_thread = threading.Thread(target=_bg_load_tok, daemon=True, name="strata-tok-load")
                tok_thread.start()
        prof_box = {} if startup_prof else None
        _srv()._start_options["_prof"] = prof_box
        t_sm0 = _srv().time.perf_counter() if startup_prof else 0.0
        if tok_thread is not None:
            def _resolve_bg_tok():
                tok_thread.join()
                if tok_box["err"] is not None:
                    raise tok_box["err"]
                return tok_box["tok"]

            start_tok = _srv()._DeferredTokenizer(_resolve_bg_tok)
        else:
            start_tok = tok
        try:
            # one start for the first model and for a switch to another: start_model()
            engine, vision, sampling_defaults, effort_end, groups = _srv().start_model(cfg, start_tok, lazy)
        except BaseException as exc:
            if tok_thread is not None:
                tok_thread.join()
                if tok_box["err"] is not None and exc is tok_box["err"] and isinstance(exc, Exception):
                    ap.error(f"the model's tokenizer ({tpath}): {exc}")
            raise
        finally:
            _srv()._start_options["_prof"] = None
        if startup_prof and isinstance(prof_box, dict):
            prof_vision_init_ms = float(prof_box.get("vision_init_ms", 0.0))
            prof_vision_mode = str(prof_box.get("vision_mode", "none"))
            prof_engine_start_ms = float(prof_box.get("engine_start_ms", (_srv().time.perf_counter() - t_sm0) * 1000.0))
        if tok_thread is not None:
            def _close_started() -> None:
                for closer in (
                    getattr(engine, "close", None),
                    (vision.shutdown if hasattr(vision, "shutdown") else getattr(vision, "close", None))
                    if vision is not None else None,
                ):
                    if closer is not None:
                        try:
                            closer()
                        except Exception:  # noqa: BLE001
                            pass

            try:
                t_tw0 = _srv().time.perf_counter() if startup_prof else 0.0
                tok_thread.join()
                if startup_prof:
                    prof_tok_wait_ms = (_srv().time.perf_counter() - t_tw0) * 1000.0
                    prof_tok_ms = float(tok_box["ms"])
                if tok_box["err"] is not None:
                    err = tok_box["err"]
                    if isinstance(err, Exception):
                        ap.error(f"the model's tokenizer ({tpath}): {err}")
                    raise err
                tok, tcfg = tok_box["tok"], tok_box["tcfg"]
                if cfg.get("effort_position") == "end":
                    eff_exe = _srv()._resolve_cfg_exe_safe(cfg)
                    if _srv()._is_qwen4_effort_config(cfg, eff_exe, tok) != _srv()._is_qwen4_effort_config(cfg, eff_exe, None):
                        effort_end_on, effort_cli = _srv().resolve_effort_end(cfg, eff_exe, tok, announce=False)
                        effort_end = effort_cli if effort_cli is not None else (True if effort_end_on else None)
            except BaseException:
                _close_started()
                raise
        from serve import split as split_mod
        split = None if groups else split_mod.split_spec(cfg)     # (start_model() has checked it)
    else:
        effort_end = None
        engine, vision, sampling_defaults = _srv().MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."],
            cycle=getattr(a, "script_cycle", False),
            delay_s=getattr(a, "script_delay", 0.0) or 0.0), None, {}
    # the model's own chat template (exported with its tokenizer), else the original model's
    tpl = tpath / "chat_template.jinja"
    svc = Service(engine, tok, _srv().ChatTemplate(tpl if tpl.exists() else _srv().ROOT / "serve/chat_template.jinja"),
                  model_name=_srv().default_model_name(cfg), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or (not a.no_fit_max_tokens and cfg.get("fit_max_tokens") is not False))
    if env_audit_ev is not None:
        svc.record_env_audit(env_audit_ev)
    svc.launch_attestation = launch_attestation
    svc.offline = a.offline
    svc.max_queue = max_queue
    svc.queue_timeout_s = float(queue_timeout) if queue_timeout is not None else None
    if a.engine == "strata":                            # the model card's sampling when nothing else is said (see MODEL_CARD_SAMPLING)
        svc.model_arch = cfg.get("arch") or "qwen4exp"
        svc.set_family("hy4" if svc.hy4 else "muse_glimmer" if svc.call_format == "muse_glimmer"
                       else "inkling" if svc.call_format == "inkling"
                       else "qwen4" if svc.qwen4 else "mistral" if svc.call_format == "mistral" else None)
        if svc.hy4:
            svc._force_text = _srv().hy4_dialect.force_text
        requested = cfg.get("parallel")
        if requested is None:
            args = cfg.get("args", [])
            for flag in ("--batch", "--slots"):
                if flag in args and args.index(flag) + 1 < len(args):
                    try:
                        requested = int(args[args.index(flag) + 1])
                    except ValueError:
                        pass
        per_replica = requested if isinstance(requested, int) and not isinstance(requested, bool) and requested > 0 else 1
        svc.requested_slots = per_replica * len(groups) if groups else per_replica
    # #37: the command line's options a switch to another model applies again, and the model's own settings
    # (model_settings()): here, so that the lines below can say them, and once more after those lines, which set
    # some of the same attributes from the config as the Strata project's server does
    svc.overrides, svc.cfg_overrides = overrides, cfg_overrides
    svc.apply_settings(settings)                        # (the lines below say some of them; applied again before serve())
    if a.engine != "strata" or (_srv().poly_engine(cfg) and cfg.get("arch") != "qwen4exp"):
        svc.model_arch = None
    svc.answer_room = cfg.get("answer_room") is not False
    svc.reasoning_close_retry = cfg.get("reasoning_close_retry") is True    # #1053: opt-in, off by default
    if cfg.get("images"):                               # image generation (serve/images.py), set up by setup --images
        icfg = {k: (_srv().os.path.abspath(_srv().os.path.join(cfg.get("cwd") or ".", v))
                    if k in ("exe", "diffusion_model", "vae", "llm", "out_dir") and isinstance(v, str)
                    and not _srv().os.path.isabs(v) else v)
                for k, v in cfg["images"].items()}
        try:
            svc.images = _srv().images_api.ImageGen(icfg, log=_srv().appendlog.open_append(cfg["log"]) if cfg.get("log") else None)
        except ValueError as e:
            raise SystemExit(f"[strata] config: {e}")
        gone = svc.images.missing()
        if gone:
            print(f"[strata] image generation: missing {', '.join(gone)} - requests fail until setup --images has run "
                  "again", flush=True)
        noise_problem = svc.images.noise_problem()
        if noise_problem:
            print(f"[strata] image generation: {noise_problem}", flush=True)
        vae_problem = svc.images.vae_problem()
        if vae_problem:
            print(f"[strata] image generation: {vae_problem}", flush=True)
        print(f"[strata] image generation: {svc.images.model} {icfg.get('quant') or ''} on "
              f"{icfg.get('backend') or '?'} (POST /v1/images/generations; GPU policy {svc.images.policy})", flush=True)
    if cfg.get("prevent_sleep") is not None and not isinstance(cfg["prevent_sleep"], bool):
        raise SystemExit(f"[strata] config \"prevent_sleep\" must be true or false, not {cfg['prevent_sleep']!r}")
    from serve.keepawake import KeepAwake
    svc.keep_awake = KeepAwake.create(cfg.get("prevent_sleep") is True)      # #1727: opt-in, Windows only
    if svc.config_effort is not None:                   # #1641: the thinking level of requests that name none
        print(f"[strata] thinking level: {svc.config_effort} (reasoning_effort in the config; a request, or the "
              "settings shared with other apps, can set its own)", flush=True)
    if svc.aliases:
        print(f"[strata] model aliases: {', '.join(svc.aliases)}", flush=True)
    if a.strict_model or cfg.get("strict_model") is True:
        svc.strict_model = True
    svc.api_key = preflight_api_key
    try:
        svc.telemetry_key = _srv().api_key_of(_srv().os.environ.get("STRATA_TELEMETRY_KEY") or cfg.get("telemetry_read_key", ""))
    except ValueError as e:
        print(f"[strata] invalid telemetry_read_key: {e}", file=_srv().sys.stderr)
        return 2
    if set(_srv().key_list(svc.api_key)) & set(_srv().key_list(svc.telemetry_key)):
        print("[strata] telemetry_read_key must differ from every inference API key", file=_srv().sys.stderr)
        return 2
    if not svc.api_key and "api_key" in cfg and not no_key_chosen:             # #569: written, but empty: the server has none (a warning, not a stop)
        print("[strata] the api_key in the config is empty: this server has no API key (anyone who can reach it can "
              "use it); set one, or leave api_key out", file=_srv().sys.stderr, flush=True)
    svc.cors_origins = _srv().origins_of(cfg.get("cors_origins"), "cors_origins", wildcard=True)
    svc.trusted_origins = _srv().origins_of(cfg.get("trusted_origins"), "trusted_origins", wildcard=False)
    try:
        svc.allowed_hosts = _srv().allowed_hosts_of(cfg.get("allowed_hosts"), _srv().os.environ.get("STRATA_ALLOWED_HOSTS", ""))
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    try:
        svc.image_dirs = _srv().image_dirs_of(cfg.get("allow_image_dirs"), a.allow_image_dir)
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if svc.allowed_hosts:
        print("[strata] Host check off: any name reaches this server (allowed_hosts \"*\")" if "*" in svc.allowed_hosts
              else f"[strata] also answers to the host names {', '.join(svc.allowed_hosts)} (allowed_hosts)", flush=True)
    # A loaded control vector is on by default; the web page can turn it off globally until the next restart.
    _srv().CVEC_STATE["loaded"] = any(str(x) in ("--control-vector", "--control-vector-scaled")
                               for x in (cfg.get("args") or []))
    _srv().CVEC_STATE["enabled"] = _srv().CVEC_STATE["loaded"]
    if _srv().CVEC_STATE["loaded"]:
        print("[strata] control vector on; the Monitor's cvec button can turn it off for all requests", flush=True)
    svc.api_monitor = a.api_monitor or cfg.get("api_monitor") is True
    if svc.api_monitor:
        print("[strata] API request monitor on (/api-monitor): the last 100 requests' prompts and answers are kept in "
              "memory" + ("" if svc.api_key else "; anyone who can reach this server can read them (no API key)"),
              flush=True)
    if svc.cors_origins:
        print(f"[strata] CORS on /v1/* for {', '.join(svc.cors_origins)}"
              + ("" if svc.api_key or "*" not in svc.cors_origins else
                 " - WARNING: any web page may use the model (no API key)"), flush=True)
    # --slot-save-path is relative to the working directory the server was started in; the config's slot_save_path
    # to the config's "cwd" (the engine's folder) when it has one.  Either way the engine gets an absolute path.
    if a.slot_save_path or cfg.get("slot_save_path"):
        try:
            svc.slot_save_path = _srv().slot_save_dir(a.slot_save_path) if a.slot_save_path else \
                _srv().slot_save_dir(cfg["slot_save_path"], cfg.get("cwd"))
        except (ValueError, OSError) as e:
            raise SystemExit(f"[strata] {e}")
        print(f"[strata] slot save/restore on: {svc.slot_save_path} (session files are kept until deleted: "
              "about 1.2 GB per 63K-token conversation; restore only files this server wrote)", flush=True)
    mode = str(cfg.get("anthropic_thinking") or "model")   # #278: "on_request" = only when the request asks
    if mode not in ("model", "on_request"):
        raise SystemExit(f"[strata] config anthropic_thinking must be \"model\" or \"on_request\", not {mode!r}")
    svc.anthropic_think_unasked = mode == "model"
    svc.tool_call_recovery = _srv().tool_call_recovery_setting(cfg)
    svc.undeclared_tool_calls = _srv().undeclared_tool_calls_setting(cfg)
    retry = cfg.get("tool_markup_retry", True)         # (a): false (or STRATA_TOOL_MARKUP_RETRY=0) sends the markup as text
    if not isinstance(retry, bool):
        raise SystemExit(f"[strata] config \"tool_markup_retry\" must be true or false, not {retry!r}")
    svc.tool_markup_retry = svc.tool_markup_retry and retry
    dlg = cfg.get("degenerate_loop_guard", True)
    if not isinstance(dlg, bool):
        raise SystemExit(f"[strata] config \"degenerate_loop_guard\" must be true or false, not {dlg!r}")
    svc.degenerate_loop_guard = svc.degenerate_loop_guard and dlg
    etu = cfg.get("env_to_user", False)                # opt-in: see frontend._env_to_user
    if not isinstance(etu, bool):
        raise SystemExit(f"[strata] config \"env_to_user\" must be true or false, not {etu!r}")
    import serve.frontend as _frontend
    _frontend.ENV_TO_USER = etu
    svc.effort_end = bool(effort_end)                   # #458: "effort_position": "end" with an engine that has it
    if cfg.get("reasoning_budget_tokens") is not None:  # #123: a default thinking budget for every request
        svc.reasoning_budget_configured = True
        try:
            svc.reasoning_budget_tokens = cfg["reasoning_budget_tokens"]
            budget = svc.reasoning_budget({})
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        if budget:
            print(f"[strata] thinking budget: {budget} tokens (reasoning_budget_tokens; a request can set its own)",
                  flush=True)
    svc.gpu_index = monitored_gpu(gpu_list(cfg), env if a.engine == "strata" else None, cfg.get("backend"))   # the card the engine runs on (#51, #4640)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    svc.backend = cfg.get("backend")                    # "hip": the AMD cards' readings come from sysfs (#301)
    if a.engine == "strata" and groups:                 # replicas: every card of every group
        svc.gpu_indices = [c for g in groups for c in g]
        svc.gpu_index = svc.gpu_indices[0]
        svc.replica_gpu_groups = groups
        svc._sync_gpu_from_engine(engine, helper_cards=[], backend=svc.backend)
    if a.engine == "strata" and split:                  # split serving: the two cards (the prefill card first)
        svc.gpu_indices = [split["prefill_gpu"], split["decode_gpu"]]
        svc.gpu_index = split["decode_gpu"]
    if a.engine == "strata" and not groups and not split:    # helper / peer cards too, so the Monitor samples them
        helper_list = _srv().helper_gpus(cfg, env)
        svc._helper_gpus = [c for c, _ in helper_list]
        prev_index = svc.gpu_index
        prev_indices = list(svc.gpu_indices or [])
        synced = svc._sync_gpu_from_engine(engine, helper_cards=[], backend=svc.backend)
        roles = {}
        base = list(svc.gpu_indices or [svc.gpu_index])
        for card, role in helper_list:
            if card not in base:
                base.append(card)
                roles[card] = role
        if len(base) > len(prev_indices) or (synced and (svc.gpu_index != prev_index or base != prev_indices)):
            svc.gpu_indices = base
            print("[strata] Monitor: watching " + ", ".join(
                f"GPU {c} ({roles.get(c, 'main')})" for c in base) + " (as nvidia-smi numbers them)", flush=True)
    svc.terminal_visibility_order = _srv().visible_device_order(env, cfg.get("backend")) if a.engine == "strata" else []
    svc.terminal_topology_mode = ("replicas (configured)" if a.engine == "strata" and groups
                                  else "split serve (configured)" if a.engine == "strata" and split
                                  else "layer split (configured)" if a.engine == "strata" and _srv().layer_split_of(cfg)
                                  else "single GPU or CPU" if a.engine == "strata" else "mock")
    svc.terminal_configured_split = (_srv().layer_split_value(cfg) if a.engine == "strata" and _srv().layer_split_of(cfg)
                                     else None)
    if a.config:
        svc.config_path = a.config                      # #564: the web page's Settings view
        svc.models_root = Path(a.config).resolve().parent   # the other models' configs are beside this one
    if a.config:                                        # the settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        svc.shared = _srv().load_shared_settings(svc.shared_path)      # #4933: one unknown key no longer clears the rest
        if svc.shared:
            print("[strata] other apps use the settings: " +
                  ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
    switch = cfg.get("switch_on_request", False)        # #38: opt-in, read from the config the server starts with
    if not isinstance(switch, bool):
        raise SystemExit(f"[strata] config \"switch_on_request\" must be true or false, not {switch!r}")
    svc.switch_on_request = a.switch_on_request or switch
    if svc.switch_on_request:
        names = [e["id"] for e in svc.models() if e["status"] != "unavailable"]
        print(f"[strata] switch_on_request: a request naming another installed model loads it ({len(names)} in "
              f"/v1/models: {', '.join(names)})", flush=True)
    if hub is not None:
        import atexit
        svc.mcp = hub
        # #2343: tool images reach a model that reads pictures unless the config says "image_results": false
        hub.settings["image_results"] = resolve_image_results(hub.settings, svc.has_vision())
        if hub.settings["image_results"]:
            hub.media_dir = Path(a.config).with_suffix(".tool-media") if a.config else Path.cwd() / ".tool-media"
        print(f"[strata] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for requests with "
              f"\"strata_mcp\": true: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers PolyStrata started end with it
    svc.apply_settings(settings)                        # #37: the model's own settings last, as a switch to it applies them
    svc.start_warm()                                    # before serve(): a first request finds its stop event
    httpd = _srv().serve(svc, host=a.host, port=a.port)
    if startup_prof:
        total_ready_ms = (_srv().time.perf_counter() - t_main_start) * 1000.0
        print(
            f"[strata-startup-prof] server: tok_ms={prof_tok_ms:.1f} "
            f"vision_init_ms={prof_vision_init_ms:.1f} vision_mode={prof_vision_mode} "
            f"engine_start_ms={prof_engine_start_ms:.1f} tok_wait_ms={prof_tok_wait_ms:.1f} "
            f"total_ready_ms={total_ready_ms:.1f}",
            file=_srv().sys.stderr, flush=True,
        )
    bound_port = httpd.server_address[1]               # --port 0: report the port the OS actually assigned
    svc.start_idle_unload()
    svc.start_vision_idle()
    svc.log_vision_preencode_status()
    here = "[::1]" if a.host == "::" else "127.0.0.1" if a.host in ("0.0.0.0", "") else f"[{a.host}]" if ":" in a.host else a.host
    print(f"ready: http://{here}:{bound_port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if svc.has_vision() else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    print(f"       Monitor: http://{here}:{bound_port}/ in a browser; close this window to stop the model", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = [f"[{a.host}]"] if ":" in a.host and a.host != "::" else [] if a.host == "::" else _srv().lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{bound_port}/   (API: http://{ip}:{bound_port}/v1)", flush=True)
        if not ips:
            address = "[<this PC's IPv6 address>]" if a.host == "::" else "<this PC's IP address>"
            print(f"       from other devices: http://{address}:{bound_port}/", flush=True)
        if not svc.api_key:
            print("       WARNING: " + _srv().open_server_warning(bound_port, tools=svc.mcp is not None),
                  flush=True)
        if _srv().os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"PolyStrata " + str(bound_port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(bound_port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    if a.open and cfg.get("open_browser") is not False:   # #609: the config's "open_browser": false wins (an older
        import webbrowser                                  # run-<model>.bat still passes --open)
        # on its own thread: webbrowser.open waits for the browser launcher, which on Linux can run for as long as
        # the browser does, and the main thread must be free to take Ctrl+C and SIGTERM (#1872)
        threading.Thread(target=webbrowser.open, daemon=True, name="strata-open-browser",
                         args=(f"http://{here}:{bound_port}/",)).start()
    if ready_path is not None or event_sink is not None:
        ready_host = f"[{here}]" if ":" in here and not here.startswith("[") else here
        record = {"schema_version": 1, "instance_id": svc.instance_id, "pid": _srv().os.getpid(),
                  "api_url": f"http://{ready_host}:{bound_port}", "bound_host": a.host, "bound_port": bound_port,
                  "model_id": svc.model, "model_state": "unloaded" if lazy else "ready",
                  "api_state": "ready", "created_at": _srv().time.time()}
    interrupted = False
    drained = True
    try:
        # inside the try: a SIGTERM that arrives the moment the ready file is visible (a supervisor that reads it and
        # stops the server at once) takes the clean stop below, not an uncaught KeyboardInterrupt with the file left behind
        if ready_path is not None:
            try:
                _srv().ready_file.publish(ready_path, record)
            except OSError as e:
                print(f"[strata] could not write ready file ({type(e).__name__})", file=_srv().sys.stderr)
                return 6                                # the finally below closes everything once
        if event_sink is not None:
            notify_lifecycle("ready", record)
        while True:
            _srv().time.sleep(1)                               # Windows never delivers Ctrl+C to an untimed Event.wait()
    except KeyboardInterrupt:
        interrupted = True
        notify_lifecycle("stopping", {"reason": termination, "instance_id": svc.instance_id})
        print("\n[strata] stopping (Ctrl+C again to end the engine at once) ...", flush=True)
    finally:
        cancelled = 0
        if a.shutdown_timeout is not None:
            pending = svc.begin_drain()
            notify_lifecycle("draining", {"instance_id": svc.instance_id,
                                          "pending_requests": pending,
                                          "deadline_s": a.shutdown_timeout})
            if pending:
                print(f"[strata] draining {pending} inference call(s) for up to {a.shutdown_timeout:g} s ...",
                      flush=True)
            pending = svc.wait_for_drain(a.shutdown_timeout)
            if pending:
                cancelled = svc.cancel_owned_requests()
                print(f"[strata] drain deadline expired; cancelling {cancelled} owned request(s) ...", flush=True)
                svc.wait_for_drain(5)
                drained = False
        else:
            # #6055: without --shutdown-timeout there is no wait, but a request that arrives while the engine closes is
            # still refused (503 server_draining, retry elsewhere) instead of being accepted and cut off with 0 tokens
            svc.begin_drain()
        try:
            shutdown(svc, httpd, hub)
        finally:
            if ready_path is not None:
                _srv().ready_file.remove_if_owned(ready_path, svc.instance_id)
            finished.set()
        if interrupted:
            print("[strata] stopped", flush=True)
    exit_code = (8 if not drained else
                 interrupt_exit_code if interrupted and termination == "sigint" else 0)
    notify_lifecycle("stopped", {"instance_id": svc.instance_id, "reason": termination if interrupted else "normal",
                                 "drained": drained, "cancelled_requests": cancelled,
                                 "exit_code": exit_code})
    return exit_code

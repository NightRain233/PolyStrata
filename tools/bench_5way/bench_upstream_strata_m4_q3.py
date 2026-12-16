#!/usr/bin/env python3
"""Reproducible 16 GB Apple M4 HTTP benchmark for upstream Niko1221/Strata 0.1.81-metal (GSQ-RCO-Q3_K_XXS SSD streaming only)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

SCALES = ["1k", "4k", "12k", "24k"]
DEFAULT_MODEL_NAME = "qwen4-35b-a3b-gsq-rco-q3_k_xxs"


def get_metal_swap() -> tuple[float, float]:
    metal_gb, swap_gb = 0.0, 0.0
    try:
        io = subprocess.check_output(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], text=True)
        m = re.search(r'"In use system memory"=(\d+)', io)
        if m:
            metal_gb = int(m.group(1)) / (1024**3)
    except Exception:
        pass
    try:
        sw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        m = re.search(r"used\s*=\s*([0-9.]+)([MG])", sw)
        if m:
            v = float(m.group(1))
            swap_gb = v / 1024.0 if m.group(2) == "M" else v
    except Exception:
        pass
    return metal_gb, swap_gb


def get_descendant_pids(root_pid: int) -> list[int]:
    pids, queue, seen = [], [root_pid], set()
    while queue:
        p = queue.pop(0)
        if p in seen:
            continue
        seen.add(p)
        pids.append(p)
        try:
            out = subprocess.check_output(["pgrep", "-P", str(p)], text=True)
            for ln in out.splitlines():
                if ln.strip().isdigit():
                    queue.append(int(ln.strip()))
        except Exception:
            pass
    return pids


def get_tree_mem(root_pid: int, base_metal: float) -> dict:
    pids = get_descendant_pids(root_pid)
    rss_kb = 0
    for pid in pids:
        try:
            out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
            if out.isdigit():
                rss_kb += int(out)
        except Exception:
            pass
    fp_gb = 0.0
    unit_scale = {"B": 1 / (1024**3), "KB": 1 / (1024**2), "MB": 1 / 1024, "GB": 1.0, "TB": 1024.0}
    for pid in pids:
        try:
            out = subprocess.check_output(["footprint", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
            m = re.search(r"Footprint:\s*([0-9.]+)\s*([KMGT]?B)", out)
            if m:
                fp_gb += float(m.group(1)) * unit_scale.get(m.group(2), 0.0)
        except Exception:
            pass
    metal_gb, swap_gb = get_metal_swap()
    return {
        "pids": len(pids),
        "rss_gb": round(rss_kb / (1024 * 1024), 2),
        "phys_footprint_gb": round(fp_gb, 2),
        "metal_gb": round(metal_gb, 2),
        "metal_delta_gb": round(max(0.0, metal_gb - base_metal), 2),
        "swap_gb": round(swap_gb, 2),
    }


def fetch_last_timings(base_url: str) -> dict:
    try:
        with urllib.request.urlopen(base_url + "/v1/status", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
            return st.get("last_timings") or {}
    except Exception:
        return {}


def stream_chat(
    base_url: str,
    model_name: str,
    sys_msg: str,
    user_text: str,
    max_tokens: int = 128,
    timeout_s: int = 600,
    fetch_srv_timings: bool = False,
) -> dict:
    payload = {
        "model": model_name,
        "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_text}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks, usage, timings = [], {}, {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            s = raw.decode("utf-8", errors="ignore").strip()
            if not s.startswith("data: "):
                continue
            body = s[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            chs = obj.get("choices") or []
            if chs:
                d = chs[0].get("delta") or {}
                tx = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if tx:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(tx)
    wall = time.perf_counter() - t0
    if fetch_srv_timings and not timings:
        timings = fetch_last_timings(base_url)
    pt = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    ct = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    pp_cli = pt / max(ttft or wall, 1e-6)
    tg_cli = max(0, ct - 1) / max(wall - (ttft or wall), 1e-6) if ct > 1 else 0.0
    pp_srv = float(usage.get("prompt_tokens_per_second") or timings.get("prompt_per_second") or 0.0)
    tg_srv = float(usage.get("generation_tokens_per_second") or timings.get("predicted_per_second") or 0.0)
    txt = "".join(chunks)
    out = {
        "pt": pt,
        "ct": ct,
        "ttft_s": round(ttft or wall, 3),
        "wall_s": round(wall, 3),
        "pp_cli": round(pp_cli, 1),
        "tg_cli": round(tg_cli, 2),
        "pp_srv": round(pp_srv, 1),
        "tg_srv": round(tg_srv, 2),
        "sample": txt[:105].replace("\n", " "),
    }
    if timings.get("draft_n") is not None:
        out["draft_n"] = timings["draft_n"]
        out["draft_n_accepted"] = timings.get("draft_n_accepted", 0)
    if timings.get("cache_n") is not None:
        out["cache_n"] = timings["cache_n"]
    return out


def stop_proc(proc: subprocess.Popen, logf) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    try:
        logf.close()
    except Exception:
        pass
    time.sleep(3.0)


def wait_ready(proc: subprocess.Popen, url: str, timeout_s: int = 360) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/v1/status", timeout=3) as r:
                if r.status == 200:
                    st = json.loads(r.read().decode("utf-8"))
                    if st.get("loaded") or st.get("ready"):
                        return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def start_strata_streaming(
    strata_bin: Path,
    strata_terminal_dir: Path,
    prep_dir: Path,
    ple_gguf: Path,
    py_exe: Path,
    model_name: str,
    label: str,
    port: int,
    ctx_len: int,
    *,
    mtp_on: bool = True,
    spec_k: int = 3,
    suffix_off: bool = True,
    cached: bool = False,
    parallel: int = 1,
    keep_free_gb: int = 7,
):
    cdir = Path(tempfile.mkdtemp(prefix=f"bench_upstrata_m4_{label}_"))
    gguf = prep_dir / "trunk40.gguf"
    args = [
        "--pack", str(prep_dir / "pack"),
        "--native", str(gguf),
        "--native-dense-gguf", str(gguf),
        "--ple-gguf", str(ple_gguf),
        "--expert-profile", str(prep_dir / "profile.bin"),
        "--expert-cache", "64",
        "--mmap-experts",
        "--prefill", "4096",
        "--vram-reserve-mib", "512",
        "--spec", "2",
        "--max-context", str(ctx_len),
    ]
    run_env = {"STRATA_METAL_STREAM": "1", "STRATA_METAL_KEEP_FREE_GB": str(keep_free_gb)}
    if cached:
        args += ["--prompt-cache", "6"]
    else:
        args += ["--prompt-cache", "0", "--conversation-cache-mib", "0"]
    if suffix_off:
        args += ["--suffix-draft", "0"]
    if parallel > 1:
        args += ["--batch", str(parallel)]

    cfg = {
        "exe": str(strata_bin),
        "args": args,
        "cwd": str(strata_terminal_dir),
        "tokenizer": str(prep_dir / "pack" / "tokenizer"),
        "model_name": model_name,
        "arch": "qwen4exp_q4_lite",
        "backend": "metal",
        "drafting": "off",
        "effort": "high",
        "thinking": "on",
        "ui_thinking_written": "on",
        "log": str(cdir / "engine.log"),
        "port": port,
        "env": run_env,
    }
    if parallel > 1:
        cfg["parallel"] = parallel
    if mtp_on:
        cfg["qwen4_mtp"] = str(prep_dir / "mtp" / "rt")
        cfg["qwen4_mtp_mode"] = "on"
        cfg["qwen4_mtp_spec"] = spec_k

    cfg_path = cdir / "strata.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    logp = cdir / "srv.log"
    logf = open(logp, "w", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(strata_terminal_dir)
    cmd = [str(py_exe), "-m", "serve.server", "--engine", "strata", "--config", str(cfg_path), "--port", str(port)]
    proc = subprocess.Popen(
        cmd,
        cwd=str(strata_terminal_dir),
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    ready = wait_ready(proc, url, 360)
    return proc, url, logf, cdir, ready


def run_conc_batch(
    url: str,
    model_name: str,
    sys_conc: str,
    prompts: list[str],
    root_pid: int,
    base_metal: float,
) -> dict:
    t0 = time.perf_counter()
    peak_metal, peak_swap = [base_metal], [0.0]
    stop = [False]

    def mon():
        while not stop[0]:
            m, s = get_metal_swap()
            if m > peak_metal[0]:
                peak_metal[0] = m
            if s > peak_swap[0]:
                peak_swap[0] = s
            time.sleep(0.4)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts) + 1) as ex:
        mf = ex.submit(mon)
        futs = [ex.submit(stream_chat, url, model_name, sys_conc, p, 128, 600, False) for p in prompts]
        outs = [f.result() for f in futs]
        stop[0] = True
        mf.result()
    wall = time.perf_counter() - t0
    mem = get_tree_mem(root_pid, base_metal)
    mem["peak_metal_gb"] = round(peak_metal[0], 2)
    mem["peak_swap_gb"] = round(peak_swap[0], 2)
    tot_pt = sum(o["pt"] for o in outs)
    tot_ct = sum(o["ct"] for o in outs)
    ttfts = sorted(o["ttft_s"] for o in outs)
    return {
        "tot_pt": tot_pt,
        "tot_ct": tot_ct,
        "wall_s": round(wall, 2),
        "ttft_min": round(ttfts[0], 2),
        "ttft_max": round(ttfts[-1], 2),
        "agg_e2e": round(tot_ct / max(wall, 1e-6), 2),
        "agg_dec": round(tot_ct / max(wall - ttfts[0], 1e-6), 2),
        "per_gen": [o["tg_cli"] for o in outs],
        "samples": [o["sample"] for o in outs],
        **mem,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run upstream Niko1221/Strata 0.1.81-metal (GSQ-RCO-Q3_K_XXS SSD streaming) on 16 GB Apple M4."
    )
    ap.add_argument("--bin", type=Path, required=True, help="Path to upstream strata Metal binary")
    ap.add_argument("--strata-terminal", type=Path, required=True, help="Path to upstream Strata terminal/ directory")
    ap.add_argument("--prep-dir", type=Path, required=True, help="Prepared Q3_K_XXS streaming directory (pack/, trunk40.gguf, profile.bin, mtp/rt)")
    ap.add_argument("--model", type=Path, required=True, help="Path to PLE shard 2 GGUF (--ple-gguf)")
    ap.add_argument("--prompt-dir", type=Path, required=True, help="Directory containing prompts.json")
    ap.add_argument("--python", type=Path, default=Path(sys.executable), help="Python interpreter for serve.server")
    ap.add_argument("--out", type=Path, default=Path("m4_16gb_q3_upstream_strata.json"), help="Output JSON path")
    ap.add_argument("--port-base", type=int, default=18430, help="Starting localhost port for HTTP servers")
    ap.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Model name sent to OpenAI API")
    ap.add_argument("--keep-free-gb", type=int, default=7, help="STRATA_METAL_KEEP_FREE_GB setting")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    prompts = json.loads((args.prompt_dir / "prompts.json").read_text(encoding="utf-8"))
    sys_single = prompts["sys_single"]
    sys_conc = prompts["sys_conc"]
    single_users = prompts["single_users"]
    conc_indep_4k = prompts["conc_indep_4k"]
    shared_8k_prefix = prompts["shared_8k_prefix"]
    shared_8k_queries = prompts["shared_8k_queries"]

    base_metal, base_swap = get_metal_swap()
    print(f"=== M4 16GB Q3_K_XXS STREAMING | base_metal={base_metal:.2f}G base_swap={base_swap:.2f}G ===", flush=True)

    res = {
        "hardware": "Apple M4 (10-core GPU, 16 GB unified)",
        "repo": "https://github.com/Niko1221/Strata",
        "commit": "16d6fc8dbcb26c95d048ff3df13a059909858bdb",
        "version": "0.1.81-metal (q4_lite)",
        "single": {},
        "conc": {},
    }

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    single_specs = [
        ("Strata_Q3K_Stream_Plain", dict(mtp_on=False, suffix_off=True)),
        ("Strata_Q3K_Stream_MTP3_nosuffix", dict(mtp_on=True, spec_k=3, suffix_off=True)),
    ]

    port = args.port_base
    for label, opts in single_specs:
        port += 1
        print(f"\n=== SINGLE {label} ===", flush=True)
        proc, url, logf, cdir, ready = start_strata_streaming(
            args.bin, args.strata_terminal, args.prep_dir, args.model, args.python, args.model_name,
            label, port, 28672, cached=False, parallel=1, keep_free_gb=args.keep_free_gb, **opts,
        )
        if not ready:
            elog = (cdir / "engine.log").read_text(errors="ignore")[-1500:] if (cdir / "engine.log").is_file() else ""
            slog = (cdir / "srv.log").read_text(errors="ignore")[-1000:] if (cdir / "srv.log").is_file() else ""
            res["single"][label] = {"error": "start_failed", "srv_tail": slog[-500:], "eng_tail": elog[-800:]}
            save()
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)
            continue
        try:
            elog_head = (cdir / "engine.log").read_text(errors="ignore")
            key_lines = [
                ln for ln in elog_head.splitlines()
                if any(k in ln.lower() for k in ("stream", "arena", "wrapped", "expert", "mtp", "vram", "memory guard", "batch"))
            ]
            stream_chat(url, args.model_name, sys_single, single_users["1k"], max_tokens=16, timeout_s=300, fetch_srv_timings=False)
            res["single"][label] = {"_eng_init": key_lines[-8:]}
            for sc in SCALES:
                try:
                    r = stream_chat(url, args.model_name, sys_single, single_users[sc], max_tokens=128, timeout_s=600, fetch_srv_timings=True)
                    r.update(get_tree_mem(proc.pid, base_metal))
                    res["single"][label][sc] = r
                    save()
                    print(
                        f"  [{sc:4s}] pt={r['pt']:5d} ct={r['ct']:3d} | pp_cli={r['pp_cli']:6.1f} tg_cli={r['tg_cli']:5.2f} | "
                        f"metal={r['metal_gb']:5.2f}G swap={r['swap_gb']:4.2f}G fp={r['phys_footprint_gb']:5.2f}G",
                        flush=True,
                    )
                except Exception as e:
                    print(f"  [{sc:4s}] ERROR: {e}", flush=True)
                    res["single"][label][sc] = {"error": str(e)}
                    save()
                    if proc.poll() is not None:
                        break
        finally:
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)

    conc_label = "Strata_Q3K_Stream_2way_nosuffix"
    res["conc"][conc_label] = {}
    for cached, sc_name in [(False, "2x4k_indep"), (True, "2x8k_shared")]:
        port += 1
        tag = f"{conc_label}_{sc_name}"
        print(f"\n=== CONC {tag} ===", flush=True)
        ctx = 12288 if not cached else 16384
        proc, url, logf, cdir, ready = start_strata_streaming(
            args.bin, args.strata_terminal, args.prep_dir, args.model, args.python, args.model_name,
            tag, port, ctx, mtp_on=False, suffix_off=True, cached=cached, parallel=2, keep_free_gb=args.keep_free_gb,
        )
        if not ready:
            elog = (cdir / "engine.log").read_text(errors="ignore")[-1200:] if (cdir / "engine.log").is_file() else ""
            res["conc"][conc_label][sc_name] = {"error": "start_failed", "eng_tail": elog[-600:]}
            save()
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)
            continue
        try:
            stream_chat(url, args.model_name, sys_single, single_users["1k"], max_tokens=16, timeout_s=300, fetch_srv_timings=False)
            if not cached:
                r = run_conc_batch(url, args.model_name, sys_conc, conc_indep_4k, proc.pid, base_metal)
            else:
                p0 = stream_chat(
                    url, args.model_name, sys_conc, shared_8k_prefix + "\nAcknowledge receipt briefly.",
                    max_tokens=16, timeout_s=300, fetch_srv_timings=True,
                )
                print(f"  [prime_8k] pt={p0['pt']} ct={p0['ct']} ttft={p0['ttft_s']}s", flush=True)
                r = run_conc_batch(url, args.model_name, sys_conc, shared_8k_queries, proc.pid, base_metal)
                r["prime_ttft_s"] = p0["ttft_s"]
            res["conc"][conc_label][sc_name] = r
            save()
            print(
                f"  [{sc_name:11s}] wall={r['wall_s']:6.2f}s agg_e2e={r['agg_e2e']:5.2f} "
                f"metal_pk={r['peak_metal_gb']:5.2f}G swap_pk={r['peak_swap_gb']:4.2f}G",
                flush=True,
            )
        except Exception as e:
            print(f"  [{sc_name}] ERROR: {e}", flush=True)
            res["conc"][conc_label][sc_name] = {"error": str(e)}
            save()
        finally:
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)

    save()
    print("\nDONE ->", args.out, flush=True)


if __name__ == "__main__":
    main()

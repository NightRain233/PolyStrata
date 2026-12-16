#!/usr/bin/env python3
"""Reproducible HTTP benchmark for incoai/splash 1.8.2 (DFlash2) on Apple M5 Ultra (256 GB, Q4_K_XL GGUF)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

SCALES = ["4k", "16k", "64k", "256k"]
SYS_SINGLE = "You are a senior systems engineer. Write clear, well-structured technical prose based on the provided materials."
SYS_CONC = "You are a senior systems engineer. Write clear, well-structured technical prose."
DEFAULT_MODEL_NAME = "local/qwen4-35b-a3b-ud-q4_k_xl"


def get_metal_gb() -> float:
    try:
        io = subprocess.check_output(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], text=True)
        m = re.search(r'"In use system memory"=(\d+)', io)
        if m:
            return int(m.group(1)) / (1024**3)
    except Exception:
        pass
    return 0.0


def get_gpu_util() -> int:
    try:
        io = subprocess.check_output(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], text=True)
        m = re.search(r'"Device Utilization %"=(\d+)', io)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return -1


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


def get_tree_mem(root_pid: int, base_metal: float, include_footprint: bool = True) -> dict:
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
    if include_footprint:
        unit_scale = {"B": 1 / (1024**3), "KB": 1 / (1024**2), "MB": 1 / 1024, "GB": 1.0, "TB": 1024.0}
        for pid in pids:
            try:
                out = subprocess.check_output(["footprint", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
                m = re.search(r"Footprint:\s*([0-9.]+)\s*([KMGT]?B)", out)
                if m:
                    fp_gb += float(m.group(1)) * unit_scale.get(m.group(2), 0.0)
            except Exception:
                pass
    metal_gb = get_metal_gb()
    return {
        "pids": len(pids),
        "rss_gb": round(rss_kb / (1024 * 1024), 2),
        "phys_footprint_gb": round(fp_gb, 2),
        "metal_delta_gb": round(max(0.0, metal_gb - base_metal), 2),
        "metal_tot_gb": round(metal_gb, 2),
    }


def stream_chat(
    base_url: str,
    model_name: str,
    sys_msg: str,
    user_text: str,
    max_tokens: int = 256,
    timeout_s: int = 900,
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
    pt = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    ct = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    pp_cli = pt / max(ttft or wall, 1e-6)
    tg_cli = max(0, ct - 1) / max(wall - (ttft or wall), 1e-6) if ct > 1 else 0.0
    pp_srv = float(timings.get("prompt_per_second") or usage.get("prompt_tokens_per_second") or 0.0)
    tg_srv = float(timings.get("predicted_per_second") or usage.get("generation_tokens_per_second") or 0.0)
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
        "cache_n": int(timings.get("cache_n") or 0),
        "sample": txt[:95].replace("\n", " "),
    }
    if timings.get("draft_n") is not None:
        out["draft_n"] = timings["draft_n"]
        out["draft_n_accepted"] = timings.get("draft_n_accepted", 0)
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
        for path in ("/ready", "/status"):
            try:
                with urllib.request.urlopen(url + path, timeout=3) as r:
                    if r.status == 200:
                        if path == "/ready":
                            return True
                        st = json.loads(r.read().decode("utf-8"))
                        if st.get("ready"):
                            return True
            except Exception:
                pass
        time.sleep(1.0)
    return False


def start_splash(
    splash_dir: Path,
    splash_data_dir: Path,
    model_path: Path,
    draft_dir: Path,
    model_name: str,
    label: str,
    port: int,
    *,
    max_context: str = "265K",
    max_conc: int = 1,
    activations: str = "bf16",
    kv_format: str = "int8",
    verify_rows: str = "auto",
):
    splash_data_dir.mkdir(parents=True, exist_ok=True)
    cdir = Path(tempfile.mkdtemp(prefix=f"bench_splash_m5_{label}_"))
    logp = cdir / "srv.log"
    logf = open(logp, "w", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["SPLASH_DATA_DIR"] = str(splash_data_dir)
    cmd = [
        str(splash_dir / "python/bin/python3"),
        "-s",
        "-u",
        str(splash_dir / "install/launcher.py"),
        "serve",
        "--model",
        model_name,
        "--model-dir",
        str(model_path),
        "--draft-model",
        str(draft_dir),
        "--language-only",
        "--offline",
        "--no-webui",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--kv-format",
        kv_format,
        "--activations",
        activations,
        "--verify-rows",
        verify_rows,
        "--max-context",
        str(max_context),
        "--max-concurrent-requests",
        str(max_conc),
        "--max-cache-disk",
        "0",
        "--idle-release",
        "off",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    ready = wait_ready(proc, url, 360)
    return proc, url, logf, cdir, ready


def run_conc_batch(
    url: str,
    model_name: str,
    prompts: list[str],
    root_pid: int,
    base_metal: float,
    unique_sys: bool = False,
) -> dict:
    t0 = time.perf_counter()
    peak_metal = [base_metal]
    stop = [False]

    def mon():
        while not stop[0]:
            m = get_metal_gb()
            if m > peak_metal[0]:
                peak_metal[0] = m
            time.sleep(0.35)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts) + 1) as ex:
        mf = ex.submit(mon)
        futs = [
            ex.submit(
                stream_chat,
                url,
                model_name,
                (f"[Slot {i}] " + SYS_CONC) if unique_sys else SYS_CONC,
                p,
                256,
                900,
            )
            for i, p in enumerate(prompts)
        ]
        outs = [f.result() for f in futs]
        stop[0] = True
        mf.result()
    wall = time.perf_counter() - t0
    mem = get_tree_mem(root_pid, base_metal, include_footprint=True)
    mem["peak_metal_delta_gb"] = round(max(0.0, peak_metal[0] - base_metal), 2)
    tot_pt = sum(o["pt"] for o in outs)
    tot_ct = sum(o["ct"] for o in outs)
    ttfts = sorted(o["ttft_s"] for o in outs)
    return {
        "n": len(prompts),
        "tot_pt": tot_pt,
        "tot_ct": tot_ct,
        "wall_s": round(wall, 2),
        "ttft_min": round(ttfts[0], 3),
        "ttft_med": round(ttfts[len(ttfts) // 2], 3),
        "ttft_max": round(ttfts[-1], 3),
        "agg_e2e_tps": round(tot_ct / max(wall, 1e-6), 1),
        "agg_dec_tps": round(tot_ct / max(wall - ttfts[0], 1e-6), 1),
        "per_req_gen": [o["tg_srv"] or o["tg_cli"] for o in outs],
        "per_req_cache_n": [o["cache_n"] for o in outs],
        "samples": [o["sample"] for o in outs[:2]],
        **mem,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run incoai/splash 1.8.2 (DFlash2) HTTP benchmark on Apple M5 Ultra (256 GB, Q4)."
    )
    ap.add_argument("--splash-dir", type=Path, required=True, help="Path to extracted Splash 1.8.2 bundle directory")
    ap.add_argument("--data-dir", type=Path, default=None, help="Splash data dir (defaults to a temporary directory)")
    ap.add_argument("--model", type=Path, required=True, help="Path to Qwen4-35B-A3B-UD-Q4_K_XL shard 1 GGUF")
    ap.add_argument("--draft-model", type=Path, required=True, help="Path to incoai/Qwen4-35B-A3B-DFlash2 directory")
    ap.add_argument(
        "--prompt-dir",
        type=Path,
        required=True,
        help="Directory containing prompts/p_{4k,16k,64k,256k}.user.txt and conc_prompts/prompts.json",
    )
    ap.add_argument("--out", type=Path, default=Path("m5_ultra_q4_splash.json"), help="Output JSON path")
    ap.add_argument("--port-base", type=int, default=18410, help="Starting localhost port for HTTP servers")
    ap.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Splash model identifier")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    user_prompts = {t: (args.prompt_dir / f"prompts/p_{t}.user.txt").read_text(encoding="utf-8") for t in SCALES}
    conc_data = json.loads((args.prompt_dir / "conc_prompts/prompts.json").read_text(encoding="utf-8"))

    owned_data_dir = args.data_dir is None
    splash_data_dir = args.data_dir or Path(tempfile.mkdtemp(prefix="bench_splash_m5_data_"))

    util = get_gpu_util()
    base_metal = get_metal_gb()
    print(f"Baseline M5 Ultra GPU util={util}%, Metal InUse={base_metal:.2f} GiB", flush=True)
    res = {
        "hardware": "Apple M5 Ultra (64-core GPU, 256 GB)",
        "repo": "https://github.com/incoai/splash",
        "version": "1.8.2",
        "model": "Qwen4-35B-A3B-UD-Q4_K_XL (identical GGUF shards) + incoai/Qwen4-35B-A3B-DFlash2",
        "base_metal_gb": round(base_metal, 2),
        "single": {},
        "conc": {},
    }

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def warmup(url: str, tag: str) -> None:
        wtxt = user_prompts["4k"][:6000]
        stream_chat(url, args.model_name, f"[Warmup {tag}] " + SYS_SINGLE, wtxt, max_tokens=24, timeout_s=180)

    port = args.port_base
    single_specs = [
        ("Splash_HTTP_DFlash2_default", dict(activations="bf16", verify_rows="auto")),
        ("Splash_HTTP_DFlash2_actAuto", dict(activations="auto", verify_rows="auto")),
    ]

    try:
        for label, opts in single_specs:
            port += 1
            print(f"\n=== SINGLE {label} ===", flush=True)
            proc, url, logf, cdir, ready = start_splash(
                args.splash_dir, splash_data_dir, args.model, args.draft_model, args.model_name,
                label, port, max_context="265K", max_conc=1, **opts,
            )
            if not ready:
                print(f"FAILED START {label}", flush=True)
                print((cdir / "srv.log").read_text(errors="ignore")[-2000:], flush=True)
                stop_proc(proc, logf)
                shutil.rmtree(cdir, ignore_errors=True)
                continue
            try:
                warmup(url, label)
                res["single"][label] = {}
                for sc in SCALES:
                    # Unique system prefix guarantees cache_n == 0 across scales.
                    sys_m = f"[Eval {label}-{sc}] " + SYS_SINGLE
                    r = stream_chat(url, args.model_name, sys_m, user_prompts[sc], max_tokens=256, timeout_s=900)
                    r.update(get_tree_mem(proc.pid, base_metal, include_footprint=True))
                    res["single"][label][sc] = r
                    save()
                    print(
                        f"  [{sc:4s}] pt={r['pt']:6d} ct={r['ct']:3d} cache={r['cache_n']} | "
                        f"pp_srv={r['pp_srv']:6.1f} tg_srv={r['tg_srv']:6.2f} | "
                        f"metal={r['metal_delta_gb']:5.2f}G fp={r['phys_footprint_gb']:5.2f}G",
                        flush=True,
                    )
            finally:
                stop_proc(proc, logf)
                shutil.rmtree(cdir, ignore_errors=True)

        for clabel, acts in [
            ("Splash_182_DFlash2_default", "bf16"),
            ("Splash_182_DFlash2_actAuto", "auto"),
        ]:
            port += 1
            print(f"\n=== CONC {clabel} ===", flush=True)
            proc, url, logf, cdir, ready = start_splash(
                args.splash_dir, splash_data_dir, args.model, args.draft_model, args.model_name,
                clabel, port, max_context="70K", max_conc=4, activations=acts,
            )
            if not ready:
                print(f"FAILED START {clabel}", flush=True)
                print((cdir / "srv.log").read_text(errors="ignore")[-2000:], flush=True)
                stop_proc(proc, logf)
                shutil.rmtree(cdir, ignore_errors=True)
                continue
            try:
                warmup(url, clabel)
                res["conc"][clabel] = {}
                for sc_name, plist in [("4x16k_indep", conc_data["indep_16k"]), ("4x64k_indep", conc_data["indep_64k"])]:
                    r = run_conc_batch(url, args.model_name, plist, proc.pid, base_metal, unique_sys=True)
                    res["conc"][clabel][sc_name] = r
                    save()
                    print(
                        f"  [{sc_name:12s}] pt={r['tot_pt']:6d} ct={r['tot_ct']:4d} wall={r['wall_s']:6.2f}s "
                        f"agg_e2e={r['agg_e2e_tps']:5.1f} metal_pk={r['peak_metal_delta_gb']:5.2f}G",
                        flush=True,
                    )
                p0 = stream_chat(
                    url,
                    args.model_name,
                    SYS_CONC,
                    conc_data["shared_32k_prefix"] + "\nAcknowledge receipt in one short sentence.",
                    max_tokens=16,
                    timeout_s=300,
                )
                print(f"  [prime_32k   ] pt={p0['pt']} ct={p0['ct']} ttft={p0['ttft_s']}s", flush=True)
                plist = [conc_data["shared_32k_prefix"] + suf for suf in conc_data["shared_1k_suffixes"]]
                r = run_conc_batch(url, args.model_name, plist, proc.pid, base_metal, unique_sys=False)
                r["prime_ttft_s"] = p0["ttft_s"]
                res["conc"][clabel]["4x32k_shared"] = r
                save()
                print(
                    f"  [4x32k_shared] pt={r['tot_pt']:6d} ct={r['tot_ct']:4d} wall={r['wall_s']:6.2f}s "
                    f"agg_e2e={r['agg_e2e_tps']:5.1f} metal_pk={r['peak_metal_delta_gb']:5.2f}G",
                    flush=True,
                )
            finally:
                stop_proc(proc, logf)
                shutil.rmtree(cdir, ignore_errors=True)
    finally:
        if owned_data_dir:
            shutil.rmtree(splash_data_dir, ignore_errors=True)

    save()
    print("\nALL DONE ->", args.out, flush=True)


if __name__ == "__main__":
    main()

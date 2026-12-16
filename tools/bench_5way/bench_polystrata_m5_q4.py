#!/usr/bin/env python3
"""Reproducible HTTP benchmark for PolyStrata (Plain, MTP4, optional DFlash2) on Apple M5 Ultra (256 GB, Q4)."""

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

SCALES = ["4k", "16k", "64k", "256k"]
SYS_SINGLE = "You are a senior systems engineer. Write clear, well-structured technical prose based on the provided materials."
SYS_CONC = "You are a senior systems engineer. Write clear, well-structured technical prose."
DEFAULT_MODEL_NAME = "qwen4-35b-a3b"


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
    max_tokens: int = 256,
    timeout_s: int = 900,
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
        "sample": txt[:95].replace("\n", " "),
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


def wait_ready(proc: subprocess.Popen, url: str, timeout_s: int = 300) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def start_ps_http(
    repo: Path,
    ps_bin: Path,
    ps_py: Path,
    model_path: Path,
    tokenizer_dir: Path,
    label: str,
    port: int,
    ctx_len: int,
    parallel: int,
    cached: bool,
    extra_engine_args: list[str],
    extra_env: dict[str, str] | None = None,
):
    cdir = Path(tempfile.mkdtemp(prefix=f"bench_ps_m5_{label}_"))
    dry_cmd = [
        "bash",
        str(repo / "terminal/tools/run-qwen4.sh"),
        "--model",
        str(model_path),
        "--mode",
        "linger",
        "--port",
        str(port),
        "--context",
        str(ctx_len),
        "--cache-dir",
        str(cdir),
        "--no-profile",
        "--dry-run",
    ]
    if cached:
        dry_cmd += ["--conv-cache-mib", "8192", "--shared-prefix-mib", "8192", "--radix-prefix"]
    else:
        dry_cmd += ["--conv-cache-mib", "0", "--shared-prefix-mib", "0", "--no-radix-prefix"]

    env = os.environ.copy()
    env["POLYSTRATA_BIN"] = str(ps_bin)
    env["POLYSTRATA_TOKENIZER"] = str(tokenizer_dir)
    out = subprocess.check_output(dry_cmd, env=env, text=True, stderr=subprocess.STDOUT)
    env_m = re.search(r"^ENV:\s*(.+)$", out, re.M)
    if env_m:
        for tok in env_m.group(1).split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                env[k] = v
    if extra_env:
        env.update(extra_env)

    jstart = out.find("{")
    cfg = json.loads(out[jstart:])
    cfg["parallel"] = parallel
    cfg["max_active_decode"] = parallel
    cfg["tokenizer"] = str(tokenizer_dir)
    cfg["log"] = str(cdir / "engine.log")
    if not cached:
        cfg["shared_prefix_mib"] = 0
        cfg["radix_prefix"] = False
        new_args, i = [], 0
        a = cfg["args"]
        while i < len(a):
            if a[i] in ("--shared-prefix-mib", "--shared-prefix-dir"):
                i += 2
                continue
            if a[i] == "--radix-prefix":
                i += 1
                continue
            new_args.append(a[i])
            i += 1
        cfg["args"] = new_args
    cfg["args"] = list(cfg["args"]) + list(extra_engine_args)
    cfg_path = cdir / "runtime.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    logp = cdir / "srv.log"
    logf = open(logp, "w", encoding="utf-8")
    cmd = [
        str(ps_py),
        "-m",
        "serve.server",
        "--engine",
        "strata",
        "--config",
        str(cfg_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo / "terminal"),
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    ready = wait_ready(proc, url, 300)
    return proc, url, logf, cdir, ready


def run_conc_batch(url: str, model_name: str, prompts: list[str], root_pid: int, base_metal: float) -> dict:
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
        futs = [ex.submit(stream_chat, url, model_name, SYS_CONC, p, 256, 900, False) for p in prompts]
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
        "per_req_gen": [o["tg_cli"] for o in outs],
        "samples": [o["sample"] for o in outs[:2]],
        **mem,
    }


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(
        description="Run PolyStrata HTTP benchmark (Plain, MTP4, optional DFlash2) on Apple M5 Ultra (256 GB, Q4)."
    )
    ap.add_argument("--repo", type=Path, default=repo_root, help="Path to PolyStrata repo root")
    ap.add_argument("--bin", type=Path, required=True, help="Path to strata-poly Metal binary")
    ap.add_argument("--python", type=Path, default=Path(sys.executable), help="Python interpreter for serve.server")
    ap.add_argument("--model", type=Path, required=True, help="Path to Qwen4-35B-A3B-UD-Q4_K_XL shard 1 GGUF")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer directory")
    ap.add_argument("--draft-model", type=Path, default=None, help="Optional path to DFlash2 draft model directory")
    ap.add_argument(
        "--prompt-dir",
        type=Path,
        required=True,
        help="Directory containing prompts/p_{4k,16k,64k,256k}.user.txt and conc_prompts/prompts.json",
    )
    ap.add_argument("--out", type=Path, default=Path("m5_ultra_q4_polystrata_r2.json"), help="Output JSON path")
    ap.add_argument("--port-base", type=int, default=18610, help="Starting localhost port for HTTP servers")
    ap.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Model name sent to OpenAI API")
    ap.add_argument("--allow-busy-gpu", action="store_true", help="Do not abort if baseline GPU utilization > 0%%")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    user_prompts = {t: (args.prompt_dir / f"prompts/p_{t}.user.txt").read_text(encoding="utf-8") for t in SCALES}
    conc_data = json.loads((args.prompt_dir / "conc_prompts/prompts.json").read_text(encoding="utf-8"))

    util = get_gpu_util()
    if not args.allow_busy_gpu and util > 0:
        raise RuntimeError(f"GPU busy ({util}%); pass --allow-busy-gpu to override")
    base_metal = get_metal_gb()
    print(f"Baseline M5 Ultra GPU util={util}%, Metal InUse={base_metal:.2f} GiB", flush=True)

    res = {
        "hardware": "Apple M5 Ultra (64-core GPU, 256 GB)",
        "branch": "feat/metal-decode-opt-strata (Round 2)",
        "model": "Qwen4-35B-A3B-UD-Q4_K_XL (identical GGUF shards)",
        "base_metal_gb": round(base_metal, 2),
        "single": {},
        "conc": {},
    }

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    port = args.port_base
    single_specs: list[tuple[str, list[str], dict[str, str] | None]] = [
        ("PS_HTTP_MTP4_lkp0", ["--lookup", "0"], None),
        ("PS_HTTP_Plain_lkp0", ["--lookup", "0", "--no-draft"], None),
    ]
    if args.draft_model is not None:
        single_specs.append(("PS_HTTP_DFlash2_lkp0", ["--lookup", "0", "--dflash2", str(args.draft_model)], None))

    for label, extra_args, extra_env in single_specs:
        port += 1
        print(f"\n=== SINGLE {label} ===", flush=True)
        proc, url, logf, cdir, ready = start_ps_http(
            args.repo, args.bin, args.python, args.model, args.tokenizer,
            label, port, 265000, 1, False, extra_args, extra_env,
        )
        if not ready:
            print(f"FAILED START {label}", flush=True)
            print((cdir / "srv.log").read_text(errors="ignore")[-1500:], flush=True)
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)
            continue
        try:
            w = stream_chat(url, args.model_name, SYS_SINGLE, user_prompts["4k"], max_tokens=16, timeout_s=240)
            print(f"  [warm] pt={w['pt']} ct={w['ct']} ttft={w['ttft_s']}s", flush=True)
            res["single"][label] = {}
            for sc in SCALES:
                r = stream_chat(
                    url, args.model_name, SYS_SINGLE, user_prompts[sc],
                    max_tokens=256, timeout_s=900, fetch_srv_timings=True,
                )
                r.update(get_tree_mem(proc.pid, base_metal, include_footprint=True))
                res["single"][label][sc] = r
                save()
                print(
                    f"  [{sc:4s}] pt={r['pt']:6d} ct={r['ct']:3d} | "
                    f"pp_srv={r['pp_srv']:6.1f} tg_srv={r['tg_srv']:6.2f} (cli {r['pp_cli']:6.1f}/{r['tg_cli']:6.2f}) | "
                    f"metal={r['metal_delta_gb']:5.2f}G rss={r['rss_gb']:5.2f}G fp={r['phys_footprint_gb']:5.2f}G",
                    flush=True,
                )
        finally:
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)

    conc_specs: list[tuple[str, list[str]]] = [("PS_R2_MTP4_b4", ["--lookup", "0"])]
    if args.draft_model is not None:
        conc_specs.append(("PS_R2_DFlash2_b4", ["--lookup", "0", "--dflash2", str(args.draft_model)]))

    for clabel, extra_args in conc_specs:
        res["conc"][clabel] = {}

        # Uncached 4x16k_indep & 4x64k_indep
        port += 1
        print(f"\n=== CONC {clabel} (nocache) ===", flush=True)
        proc, url, logf, cdir, ready = start_ps_http(
            args.repo, args.bin, args.python, args.model, args.tokenizer,
            clabel + "_nc", port, 270000, 4, False, extra_args,
        )
        if not ready:
            print(f"FAILED START {clabel}_nc", flush=True)
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)
        else:
            try:
                _ = stream_chat(url, args.model_name, SYS_CONC, user_prompts["4k"], max_tokens=16, timeout_s=240)
                for sc_name, plist in [("4x16k_indep", conc_data["indep_16k"]), ("4x64k_indep", conc_data["indep_64k"])]:
                    r = run_conc_batch(url, args.model_name, plist, proc.pid, base_metal)
                    res["conc"][clabel][sc_name] = r
                    save()
                    print(
                        f"  [{sc_name:12s}] pt={r['tot_pt']:6d} ct={r['tot_ct']:4d} wall={r['wall_s']:6.2f}s "
                        f"agg_e2e={r['agg_e2e_tps']:5.1f} metal_pk={r['peak_metal_delta_gb']:5.2f}G",
                        flush=True,
                    )
            finally:
                stop_proc(proc, logf)
                shutil.rmtree(cdir, ignore_errors=True)

        # Cached 4x32k_shared
        port += 1
        print(f"\n=== CONC {clabel} (cached) ===", flush=True)
        proc, url, logf, cdir, ready = start_ps_http(
            args.repo, args.bin, args.python, args.model, args.tokenizer,
            clabel + "_c", port, 160000, 4, True, extra_args,
        )
        if not ready:
            print(f"FAILED START {clabel}_c", flush=True)
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)
        else:
            try:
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
                r = run_conc_batch(url, args.model_name, plist, proc.pid, base_metal)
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

    save()
    print("\nALL DONE ->", args.out, flush=True)


if __name__ == "__main__":
    main()

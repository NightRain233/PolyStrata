#!/usr/bin/env python3
"""Reproducible HTTP benchmark for upstream Niko1221/Strata (0.1.81-metal, q4_lite) on Apple M5 Ultra (256 GB, Q4)."""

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
DEFAULT_MODEL_NAME = "qwen4-35b-a3b-ud-q4_k_xl"


def get_metal_gb() -> float:
    try:
        io = subprocess.check_output(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], text=True)
        m = re.search(r'"In use system memory"=(\d+)', io)
        if m:
            return int(m.group(1)) / (1024**3)
    except Exception:
        pass
    return 0.0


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
            with urllib.request.urlopen(url + "/v1/status", timeout=2) as r:
                if r.status == 200:
                    st = json.loads(r.read().decode("utf-8"))
                    if st.get("loaded") or st.get("ready"):
                        return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def start_strata(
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
    suffix_off: bool = False,
    cached: bool = False,
    parallel: int = 1,
    expert_cache: str = "auto",
    prefill: str = "4096",
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
):
    cdir = Path(tempfile.mkdtemp(prefix=f"bench_upstrata_m5_{label}_"))
    args = [
        "--pack", str(prep_dir / "pack"),
        "--native", str(prep_dir / "trunk40.gguf"),
        "--native-dense-gguf", str(prep_dir / "trunk40.gguf"),
        "--ple-gguf", str(ple_gguf),
        "--expert-profile", str(prep_dir / "profile.bin"),
        "--expert-cache", str(expert_cache),
        "--prefill", str(prefill),
        "--vram-reserve-mib", "512",
        "--spec", "2",
        "--max-context", str(ctx_len),
    ]
    if cached:
        args += ["--prompt-cache", "6", "--conversation-cache-mib", "8192"]
    else:
        args += ["--prompt-cache", "0", "--conversation-cache-mib", "0"]
    if suffix_off:
        args += ["--suffix-draft", "0"]
    if parallel > 1:
        args += ["--batch", str(parallel)]
    if extra_args:
        args += list(extra_args)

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
    }
    if parallel > 1:
        cfg["parallel"] = parallel
    if mtp_on:
        cfg["qwen4_mtp"] = str(prep_dir / "mtp" / "rt")
        cfg["qwen4_mtp_mode"] = "on"
        cfg["qwen4_mtp_spec"] = spec_k
    if extra_env:
        cfg["env"] = dict(extra_env)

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
    ap = argparse.ArgumentParser(
        description="Run upstream Niko1221/Strata 0.1.81-metal HTTP benchmark on Apple M5 Ultra (256 GB, Q4)."
    )
    ap.add_argument("--bin", type=Path, required=True, help="Path to upstream strata Metal binary")
    ap.add_argument("--strata-terminal", type=Path, required=True, help="Path to upstream Strata terminal/ directory")
    ap.add_argument("--prep-dir", type=Path, required=True, help="Prepared Strata directory containing pack/, trunk40.gguf, profile.bin, mtp/rt")
    ap.add_argument("--model", type=Path, required=True, help="Path to Qwen4-35B-A3B-UD-Q4_K_XL shard 2 GGUF (--ple-gguf)")
    ap.add_argument(
        "--prompt-dir",
        type=Path,
        required=True,
        help="Directory containing prompts/p_{4k,16k,64k,256k}.user.txt and conc_prompts/prompts.json",
    )
    ap.add_argument("--python", type=Path, default=Path(sys.executable), help="Python interpreter for serve.server")
    ap.add_argument("--out", type=Path, default=Path("m5_ultra_q4_upstream_strata.json"), help="Output JSON path")
    ap.add_argument("--port-base", type=int, default=18310, help="Starting localhost port for HTTP servers")
    ap.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Model name sent to OpenAI API")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    user_prompts = {t: (args.prompt_dir / f"prompts/p_{t}.user.txt").read_text(encoding="utf-8") for t in SCALES}
    conc_data = json.loads((args.prompt_dir / "conc_prompts/prompts.json").read_text(encoding="utf-8"))

    base_metal = get_metal_gb()
    print(f"Baseline M5 Ultra Metal InUse: {base_metal:.2f} GiB", flush=True)
    res = {
        "hardware": "Apple M5 Ultra (64-core GPU, 256 GB)",
        "repo": "https://github.com/Niko1221/Strata",
        "commit": "16d6fc8dbcb26c95d048ff3df13a059909858bdb",
        "version": "0.1.81-metal (q4_lite)",
        "model": "Qwen4-35B-A3B-UD-Q4_K_XL (identical GGUF shards + official MTP.strata)",
        "base_metal_gb": round(base_metal, 2),
        "single": {},
        "conc": {},
    }

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def warmup(url: str) -> None:
        wtxt = user_prompts["4k"][:6000]
        stream_chat(url, args.model_name, SYS_SINGLE, wtxt, max_tokens=24, timeout_s=180, fetch_srv_timings=False)

    single_specs = [
        ("Strata_HTTP_MTP3_nosuffix", SCALES, dict(mtp_on=True, spec_k=3, suffix_off=True)),
        ("Strata_HTTP_MTP3_default", SCALES, dict(mtp_on=True, spec_k=3, suffix_off=False)),
        ("Strata_HTTP_Plain", SCALES, dict(mtp_on=False, suffix_off=True)),
        (
            "Strata_HTTP_MTP3_ec64_metalenv",
            ["4k", "64k", "256k"],
            dict(
                mtp_on=True,
                spec_k=3,
                suffix_off=True,
                expert_cache="64",
                prefill="auto",
                extra_env={"STRATA_METAL_STREAM": "0", "STRATA_HC_Q8": "0", "STRATA_PREFILL_CPU_SHARE": "0"},
            ),
        ),
    ]

    port = args.port_base
    for label, run_scales, opts in single_specs:
        port += 1
        print(f"\n=== SINGLE {label} ===", flush=True)
        proc, url, logf, cdir, ready = start_strata(
            args.bin, args.strata_terminal, args.prep_dir, args.model, args.python, args.model_name,
            label, port, 265000, cached=False, parallel=1, **opts,
        )
        if not ready:
            print(f"FAILED START {label}", flush=True)
            print((cdir / "srv.log").read_text(errors="ignore")[-1500:], flush=True)
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)
            continue
        try:
            warmup(url)
            res["single"][label] = {}
            for sc in run_scales:
                r = stream_chat(
                    url, args.model_name, SYS_SINGLE, user_prompts[sc],
                    max_tokens=256, timeout_s=900, fetch_srv_timings=True,
                )
                r.update(get_tree_mem(proc.pid, base_metal, include_footprint=True))
                res["single"][label][sc] = r
                save()
                print(
                    f"  [{sc:4s}] pt={r['pt']:6d} ct={r['ct']:3d} | "
                    f"pp_srv={r['pp_srv']:6.1f} tg_srv={r['tg_srv']:6.2f} | "
                    f"metal={r['metal_delta_gb']:5.2f}G rss={r['rss_gb']:5.2f}G fp={r['phys_footprint_gb']:5.2f}G",
                    flush=True,
                )
        finally:
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)

    for clabel, cached, scenarios in [
        ("Strata_0181_b4_nosuffix", False, [("4x16k_indep", conc_data["indep_16k"]), ("4x64k_indep", conc_data["indep_64k"])]),
        ("Strata_0181_b4_nosuffix", True, [("4x32k_shared", None)]),
    ]:
        port += 1
        run_tag = f"{clabel}_{'cached' if cached else 'nocache'}"
        print(f"\n=== CONC {run_tag} ===", flush=True)
        ctx = 68000 if not cached else 40000
        proc, url, logf, cdir, ready = start_strata(
            args.bin, args.strata_terminal, args.prep_dir, args.model, args.python, args.model_name,
            run_tag, port, ctx, mtp_on=True, spec_k=3, suffix_off=True, cached=cached, parallel=4,
        )
        if not ready:
            print(f"FAILED START {run_tag}", flush=True)
            print((cdir / "srv.log").read_text(errors="ignore")[-1500:], flush=True)
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)
            continue
        try:
            warmup(url)
            res["conc"].setdefault(clabel, {})
            if not cached:
                for sc_name, plist in scenarios:
                    r = run_conc_batch(url, args.model_name, plist, proc.pid, base_metal)
                    res["conc"][clabel][sc_name] = r
                    save()
                    print(
                        f"  [{sc_name:12s}] pt={r['tot_pt']:6d} ct={r['tot_ct']:4d} wall={r['wall_s']:6.2f}s "
                        f"agg_e2e={r['agg_e2e_tps']:5.1f} metal_pk={r['peak_metal_delta_gb']:5.2f}G",
                        flush=True,
                    )
            else:
                p0 = stream_chat(
                    url,
                    args.model_name,
                    SYS_CONC,
                    conc_data["shared_32k_prefix"] + "\nAcknowledge receipt in one short sentence.",
                    max_tokens=16,
                    timeout_s=300,
                    fetch_srv_timings=True,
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

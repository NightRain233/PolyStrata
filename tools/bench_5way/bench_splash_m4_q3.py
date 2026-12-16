#!/usr/bin/env python3
"""Reproducible 16 GB Apple M4 HTTP benchmark for incoai/splash 1.8.2 (modes: gsq | ud-iq3)."""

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

SCALES = ["1k", "4k", "12k", "24k"]
SYS_SINGLE = "You are a senior systems engineer. Write clear, well-structured technical prose based on the provided materials."
SYS_CONC = "You are a senior systems engineer. Write clear, concise technical prose."
TAIL = "\n\nNow write your structured engineering report covering (1) core architecture patterns observed, (2) key performance mechanisms, and (3) concrete trade-offs."


def load_prompts(prompt_dir: Path) -> tuple[dict[str, str], list[str], str, list[str]]:
    prompts_json = prompt_dir / "prompts.json"
    if prompts_json.is_file():
        data = json.loads(prompts_json.read_text(encoding="utf-8"))
        return (
            data["single_users"],
            data["conc_indep_4k"],
            data["shared_8k_prefix"],
            data["shared_8k_queries"],
        )

    p4_path = prompt_dir / "p_4k.user.txt"
    p64_path = prompt_dir / "p_64k.user.txt"
    if not p4_path.is_file():
        p4_path = prompt_dir / "prompts/p_4k.user.txt"
        p64_path = prompt_dir / "prompts/p_64k.user.txt"

    p4 = p4_path.read_text(encoding="utf-8")
    p64 = p64_path.read_text(encoding="utf-8")
    body_start = p64.find("Review the following")
    body_end = p64.find("Now write your structured")
    raw_body = p64[body_start:body_end] if (body_start >= 0 and body_end > body_start) else p64

    single_users = {
        "1k": raw_body[:3850] + TAIL,
        "4k": p4,
        "12k": raw_body[:42200] + TAIL,
        "24k": raw_body[:84500] + TAIL,
    }
    conc_indep_4k = [
        f"Agent 1: Review this documentation slice (~4K tokens) and summarize 3 key architectural patterns in concise prose:\n\n{raw_body[:14500]}\n\nWrite your concise summary.",
        f"Agent 2: Review this distinct documentation slice (~4K tokens) and summarize 3 key performance mechanisms in concise prose:\n\n{raw_body[15000:29500]}\n\nWrite your concise summary.",
    ]
    shared_8k_prefix = f"Shared Codebase Reference (~8K tokens):\n\n{raw_body[30000:59000]}\n\n--- End Shared Context ---\n"
    shared_8k_queries = [
        shared_8k_prefix + f"\nFollow-up A: Cross-reference with this excerpt and explain memory management trade-offs:\n\n{raw_body[59500:61500]}\n\nSummarize concisely.",
        shared_8k_prefix + f"\nFollow-up B: Cross-reference with this excerpt and explain scheduling & caching trade-offs:\n\n{raw_body[62000:64000]}\n\nSummarize concisely.",
    ]
    return single_users, conc_indep_4k, shared_8k_prefix, shared_8k_queries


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


def stream_chat(
    base_url: str,
    model_name: str,
    sys_msg: str,
    user_text: str,
    max_tokens: int = 128,
    timeout_s: int = 360,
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


def wait_ready(proc: subprocess.Popen, url: str, timeout_s: int = 300) -> bool:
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
    max_context: str = "28K",
    max_conc: int = 1,
    kv_format: str = "nvfp4",
    extra_args: list[str] | None = None,
):
    splash_data_dir.mkdir(parents=True, exist_ok=True)
    cdir = Path(tempfile.mkdtemp(prefix=f"bench_splash_m4_{label}_"))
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
        "--max-context",
        str(max_context),
        "--max-concurrent-requests",
        str(max_conc),
        "--max-cache-disk",
        "0",
        "--idle-release",
        "off",
    ]
    if extra_args:
        cmd += list(extra_args)
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    ready = wait_ready(proc, url, 300)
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
    peak_metal, peak_swap = [base_metal], [0.0]
    stop = [False]

    def mon():
        while not stop[0]:
            m, sw = get_metal_swap()
            if m > peak_metal[0]:
                peak_metal[0] = m
            if sw > peak_swap[0]:
                peak_swap[0] = sw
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
                128,
                360,
            )
            for i, p in enumerate(prompts)
        ]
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
        "n": len(prompts),
        "tot_pt": tot_pt,
        "tot_ct": tot_ct,
        "wall_s": round(wall, 2),
        "ttft_min": round(ttfts[0], 3),
        "ttft_max": round(ttfts[-1], 3),
        "agg_e2e": round(tot_ct / max(wall, 1e-6), 2),
        "agg_dec": round(tot_ct / max(wall - ttfts[0], 1e-6), 2),
        "per_gen": [o["tg_cli"] for o in outs],
        "per_cache_n": [o["cache_n"] for o in outs],
        "samples": [o["sample"] for o in outs[:2]],
        **mem,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run incoai/splash 1.8.2 HTTP benchmark on 16 GB Apple M4 (3-bit SSD streaming)."
    )
    ap.add_argument(
        "--mode",
        choices=["gsq", "ud-iq3"],
        default="ud-iq3",
        help="Model suite: 'gsq' (GSQ-RCO-IQ3_XXS) or 'ud-iq3' (Unsloth UD-IQ3_XXS stock + tuned)",
    )
    ap.add_argument("--splash-dir", type=Path, required=True, help="Path to extracted Splash 1.8.2 bundle directory")
    ap.add_argument("--data-dir", type=Path, default=None, help="Splash data dir (defaults to a temporary directory)")
    ap.add_argument("--model", type=Path, required=True, help="Path to 3-bit GGUF shard 1")
    ap.add_argument("--draft-model", type=Path, required=True, help="Path to incoai/Qwen4-35B-A3B-DFlash2 directory")
    ap.add_argument(
        "--prompt-dir",
        type=Path,
        required=True,
        help="Directory containing prompts.json or p_4k.user.txt & p_64k.user.txt",
    )
    ap.add_argument("--out", type=Path, default=Path("m4_16gb_q3_splash.json"), help="Output JSON path (merges if exists)")
    ap.add_argument("--port-base", type=int, default=18510, help="Starting localhost port for HTTP servers")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    single_users, conc_indep_4k, shared_8k_prefix, shared_8k_queries = load_prompts(args.prompt_dir)

    owned_data_dir = args.data_dir is None
    splash_data_dir = args.data_dir or Path(tempfile.mkdtemp(prefix="bench_splash_m4_data_"))

    base_metal, base_swap = get_metal_swap()
    print(f"Baseline M4 16GB ({args.mode}): Metal={base_metal:.2f}G Swap={base_swap:.2f}G", flush=True)

    if args.out.is_file():
        res = json.loads(args.out.read_text(encoding="utf-8"))
    else:
        res = {
            "hardware": "Apple M4 (10-core GPU, 16 GB unified)",
            "repo": "https://github.com/incoai/splash",
            "version": "1.8.2",
            "model": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (25.2 GiB GGUF) + incoai/Qwen4-35B-A3B-DFlash2",
            "base_metal_gb": round(base_metal, 2),
            "base_swap_gb": round(base_swap, 2),
            "single": {},
            "conc": {},
        }

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    model_name = "local/qwen4-35b-a3b-gsq-rco-iq3_xxs" if args.mode == "gsq" else "local/qwen4-35b-a3b-ud-iq3_xxs"
    model_meta = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS" if args.mode == "gsq" else "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS"

    def run_single(label: str, port: int, extra: list[str]) -> bool:
        print(f"\n=== SINGLE {label} ===", flush=True)
        proc, url, logf, cdir, ready = start_splash(
            args.splash_dir, splash_data_dir, args.model, args.draft_model, model_name,
            label, port, max_context="28K", max_conc=1, kv_format="nvfp4", extra_args=extra,
        )
        log_txt = (cdir / "srv.log").read_text(errors="ignore")
        if not ready:
            print(f"FAILED START {label} (rc={proc.poll()})", flush=True)
            res["single"][label] = {
                "status": "failed_start",
                "exit_code": proc.poll(),
                "extra_args": extra,
                "model": model_meta,
                "log_tail": log_txt[-1800:],
            }
            save()
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)
            return False
        ok_all = True
        try:
            res["single"][label] = {"_startup_log": log_txt[:2200], "extra_args": extra, "model": model_meta}
            save()
            stream_chat(url, model_name, "[Warmup] " + SYS_SINGLE, single_users["1k"][:800], max_tokens=16, timeout_s=180)
            for sc in SCALES:
                try:
                    r = stream_chat(url, model_name, f"[Eval {label}-{sc}] " + SYS_SINGLE, single_users[sc], max_tokens=128, timeout_s=360)
                    r.update(get_tree_mem(proc.pid, base_metal))
                    res["single"][label][sc] = r
                    save()
                    print(
                        f"  [{sc:3s}] pt={r['pt']:5d} ct={r['ct']:3d} cache={r['cache_n']} | "
                        f"pp_cli={r['pp_cli']:5.1f} tg_cli={r['tg_cli']:5.2f} | "
                        f"metal={r['metal_gb']:4.2f}G swap={r['swap_gb']:4.2f}G",
                        flush=True,
                    )
                except Exception as e:
                    ok_all = False
                    print(f"  [{sc:3s}] ERROR: {e}", flush=True)
                    res["single"][label][sc] = {"error": str(e), "exit_code": proc.poll()}
                    save()
                    if proc.poll() is not None:
                        break
        finally:
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)
        return ok_all

    def run_conc(clabel: str, port: int, extra: list[str]) -> bool:
        print(f"\n=== CONC {clabel} ===", flush=True)
        proc, url, logf, cdir, ready = start_splash(
            args.splash_dir, splash_data_dir, args.model, args.draft_model, model_name,
            clabel, port, max_context="16K", max_conc=2, kv_format="nvfp4", extra_args=extra,
        )
        log_txt = (cdir / "srv.log").read_text(errors="ignore")
        if not ready:
            print(f"FAILED START {clabel} (rc={proc.poll()})", flush=True)
            res["conc"][clabel] = {
                "status": "failed_start",
                "exit_code": proc.poll(),
                "extra_args": extra,
                "model": model_meta,
                "log_tail": log_txt[-1800:],
            }
            save()
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)
            return False
        try:
            res["conc"][clabel] = {"_startup_log": log_txt[:2000], "extra_args": extra, "model": model_meta}
            save()
            stream_chat(url, model_name, "[Warmup] " + SYS_CONC, single_users["1k"][:800], max_tokens=16, timeout_s=180)
            r1 = run_conc_batch(url, model_name, conc_indep_4k, proc.pid, base_metal, unique_sys=True)
            res["conc"][clabel]["2x4k_indep"] = r1
            save()
            print(f"  [2x4k_indep ] wall={r1['wall_s']}s agg_e2e={r1['agg_e2e']} metal_pk={r1['peak_metal_gb']}G swap_pk={r1['peak_swap_gb']}G", flush=True)
            p0 = stream_chat(url, model_name, SYS_CONC, shared_8k_prefix + "\nAcknowledge in 5 words.", max_tokens=16, timeout_s=300)
            print(f"  [prime_8k   ] pt={p0['pt']} ttft={p0['ttft_s']}s cache={p0['cache_n']}", flush=True)
            r2 = run_conc_batch(url, model_name, shared_8k_queries, proc.pid, base_metal, unique_sys=False)
            r2["prime_ttft_s"] = p0["ttft_s"]
            res["conc"][clabel]["2x8k_shared"] = r2
            save()
            print(f"  [2x8k_shared] wall={r2['wall_s']}s agg_e2e={r2['agg_e2e']} metal_pk={r2['peak_metal_gb']}G swap_pk={r2['peak_swap_gb']}G", flush=True)
            return True
        except Exception as e:
            print(f"  CONC ERROR: {e}", flush=True)
            res["conc"][clabel]["error"] = str(e)
            save()
            return False
        finally:
            stop_proc(proc, logf)
            shutil.rmtree(cdir, ignore_errors=True)

    port = args.port_base
    try:
        if args.mode == "gsq":
            run_single("Splash_182_IQ3_NVFP4KV", port, [])
            port += 1
            run_single(
                "Splash_182_IQ3_Opt_E4500M",
                port,
                ["--weights", "auto", "--ple-memory", "64M", "--state-format", "bf16", "--max-memory", "10400M", "--expert-memory", "4500M"],
            )
            port += 1
            run_conc(
                "Splash_182_IQ3_Floor3904M_c2",
                port,
                ["--expert-memory", "3904M", "--ple-memory", "64M", "--state-format", "bf16", "--max-memory", "9800M"],
            )
        else:
            run_single("Splash_182_UD_IQ3_XXS_StockDefault", port, [])
            tuned_candidates = [
                ("Splash_182_UD_IQ3_XXS_Tuned_M10400", ["--weights", "auto", "--ple-memory", "64M", "--state-format", "bf16", "--max-memory", "10400M", "--expert-memory", "auto"]),
                ("Splash_182_UD_IQ3_XXS_Tuned_Auto", ["--weights", "auto", "--ple-memory", "64M", "--state-format", "bf16", "--expert-memory", "auto"]),
                ("Splash_182_UD_IQ3_XXS_Tuned_M9600", ["--weights", "auto", "--ple-memory", "64M", "--state-format", "bf16", "--max-memory", "9600M", "--expert-memory", "auto"]),
                ("Splash_182_UD_IQ3_XXS_Tuned_M8800", ["--weights", "auto", "--ple-memory", "64M", "--state-format", "bf16", "--max-memory", "8800M", "--expert-memory", "auto"]),
            ]
            for label, extra in tuned_candidates:
                port += 1
                if run_single(label, port, extra):
                    break

            conc_candidates = [
                ("Splash_182_UD_IQ3_XXS_c2_M10400", ["--weights", "auto", "--ple-memory", "64M", "--state-format", "bf16", "--max-memory", "10400M", "--expert-memory", "auto"]),
                ("Splash_182_UD_IQ3_XXS_c2_Auto", ["--weights", "auto", "--ple-memory", "64M", "--state-format", "bf16", "--expert-memory", "auto"]),
                ("Splash_182_UD_IQ3_XXS_c2_M9400", ["--weights", "auto", "--ple-memory", "64M", "--state-format", "bf16", "--max-memory", "9400M", "--expert-memory", "auto"]),
                ("Splash_182_UD_IQ3_XXS_c2_M8600", ["--weights", "auto", "--ple-memory", "64M", "--state-format", "bf16", "--max-memory", "8600M", "--expert-memory", "auto"]),
            ]
            for clabel, extra in conc_candidates:
                port += 1
                if run_conc(clabel, port, extra):
                    break
    finally:
        if owned_data_dir:
            shutil.rmtree(splash_data_dir, ignore_errors=True)

    save()
    print("\nALL DONE ->", args.out, flush=True)


if __name__ == "__main__":
    main()

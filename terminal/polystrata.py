#!/usr/bin/env python3
"""PolyStrata from a terminal: launch Coding Agents, manage background servers, run doctor/update, chat, and benchmark.

    python polystrata.py setup [--family qwen4 --yes] [-d]
    python polystrata.py serve [MODEL_OR_GGUF] [--port 8080] [-d]
    python polystrata.py stop [--port 8080 | --all]
    python polystrata.py status [--port 8080] [--json]
    python polystrata.py claude [--port 8080] [-- <claude args...>]
    python polystrata.py codex [--port 8080] [-- <codex args...>]
    python polystrata.py opencode [--port 8080] [-- <opencode args...>]
    python polystrata.py doctor [--json]
    python polystrata.py tune [--fast] [--preset lossless|balanced|max-speed]
    python polystrata.py update [--check]
    python polystrata.py --version
    python polystrata.py --list-models
    python polystrata.py --model <name>                chat with it; /model in the chat changes it
    python polystrata.py benchmark --model <name>      speeds, memory and cache figures, as a table and as JSON

A model is one that setup installed (its run config, strata-<name>.json, is beside this file).  One model is in
memory at a time.  With a server already running on the port, --model switches that server to the model; without
one, a server is started here and stopped when the chat or the benchmark ends.
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import json
import os
import subprocess
import threading
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent               # terminal/: the run configs, serve/ and tools/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))          # chat.py
import chat as terminal  # noqa: E402
from serve import models as registry  # noqa: E402
from serve import winjob  # noqa: E402
from strata_control.childenv import windows_no_window_kwargs, windows_stdio_kwargs  # noqa: E402

SHORT = "Explain in three sentences why the sky is blue."
DOC = ("docs/GLM.md", "README.md")   # the long prompt is a question about this repository's own text
_VALID_SERVICES = frozenset({"strata", "polystrata"})

_BUILTIN_BENCHMARK_CORPUS = (
    "Modern sparse mixture-of-experts language models decouple parameter capacity from active compute per token. "
    "Instead of multiplying every hidden state against every feed-forward block, a learned gating network selects a "
    "small subset of experts for each token while shared attention layers, embeddings, and norms remain active on "
    "every step. On a workstation with a single graphics card and abundant system memory, placing dense layers and "
    "the KV cache in VRAM while streaming cold routed experts from host memory makes 30B to 100B+ class models "
    "practical without multi-GPU clusters.\n\n"
    "Memory bandwidth governs decode throughput once a model exceeds GPU memory capacity. Each generated token "
    "requires reading the active expert weights and the cached key-value tensors across every layer, so quantized "
    "weight formats, packed row layouts, and pinned host buffers directly reduce PCIe and unified-memory stalls. "
    "Grouping consecutive tokens during prompt prefill converts bandwidth-bound matrix-vector products into "
    "compute-efficient matrix-matrix tiles, which is why long prompts can run an order of magnitude faster per "
    "token than single-token generation.\n\n"
    "Speculative decoding and multi-token prediction overlap verification with memory reads by proposing several "
    "candidate continuation tokens in one forward pass. When the target model verifies a draft block in parallel, "
    "the fixed cost of streaming routed experts from system RAM is amortized over every accepted token. High "
    "acceptance rates on structured code, documentation, and tool calls yield substantial wall-clock speedups "
    "without altering the exact output distribution of greedy or sampled decoding.\n\n"
    "Long-context serving introduces a second memory constraint: the attention key-value cache grows linearly with "
    "sequence length, batch concurrency, and layer depth. Compressing cached keys and values with block-wise 8-bit "
    "or 4-bit quantization preserves retrieval fidelity while freeing gigabytes of GPU memory for additional hot "
    "experts or larger context windows. Prefix caching and conversation state parking further avoid re-evaluating "
    "shared system prompts and repository summaries across multi-turn coding sessions.\n\n"
    "Local inference servers expose OpenAI-compatible and Anthropic-compatible HTTP streaming endpoints so terminal "
    "coding agents, editors, and evaluation harnesses can connect with zero cloud dependency. Measuring time to "
    "first token, prefill tokens per second, steady-state decode rate, cache hit ratio, speculative acceptance, and "
    "peak VRAM and RAM utilization together provides an honest picture of interactive responsiveness across both "
    "short queries and multi-thousand-token contexts.\n\n"
    "Reproducible benchmarks require separating warm-cache prompt reuse from cold prefill, keeping sampling "
    "deterministic at temperature zero, and recording the exact hardware tier, driver stack, quantization format, "
    "and context window alongside every run. Comparing results across identical prompt lengths and output caps "
    "prevents accidental regressions when tuning thread counts, expert residency budgets, or GPU kernel schedules."
)

_CLI_HELP_TEXT = """\
PolyStrata - run large local models and Coding Agents from your terminal.

Usage:
  polystrata setup [--family qwen4 --yes] [-d]
  polystrata serve [MODEL_OR_GGUF] [--port 8080] [-d] [-- <engine args...>]
  polystrata stop [--port 8080 | --all] [--json]
  polystrata status [--port 8080] [--json]
  polystrata claude [--port 8080] [--no-auto-start] [-- <claude args...>]
  polystrata codex [--port 8080] [--no-auto-start] [-- <codex args...>]
  polystrata opencode [--port 8080] [--no-auto-start] [-- <opencode args...>]
  polystrata benchmark [--model NAME] [--port 8080] [--markdown] [--json FILE]
  polystrata tune [--fast] [--preset lossless|balanced|max-speed]
  polystrata chat [--model NAME] [--port 8080]
  polystrata doctor [--json]
  polystrata update [--check]
  polystrata --list-models
  polystrata --version

Run `polystrata <command> --help` for options on any subcommand.
"""


class Server:
    """The server a command talks to: the one running on the port, or one started here for the model."""

    def __init__(self, entry: dict, port: int, key: str, quiet: bool = False):
        self.base, self.key, self.child = f"http://127.0.0.1:{port}", key, None
        code, health = terminal.api(self.base, "/health", None, key, timeout=5)
        if code == 200 and health.get("service") == "strata":
            code, out = terminal.api(self.base, "/api/models/load", {"model": entry["id"]}, key)
            if code != 200:
                raise SystemExit(f"polystrata: {out.get('error', {}).get('message', 'the server did not load the model')}")
            return
        if code:
            raise SystemExit(f"polystrata: port {port} answers, but not as PolyStrata; use --port")
        print(f"starting {entry['id']} on port {port} (a first start takes a minute or two) ...", flush=True)
        stdio = {k: v for k, v in windows_stdio_kwargs().items() if k in ("stdout", "stderr")}
        if quiet:
            stdio["stdout"] = subprocess.DEVNULL
        self.child = winjob.start_contained(
            [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata",
             "--config", entry["config"], "--port", str(port)],
            require_job=True,
            stdin=subprocess.DEVNULL, cwd=str(ROOT),
            **stdio, **windows_no_window_kwargs(),
        )
        try:
            while True:
                if self.child.poll() is not None:
                    raise SystemExit(f"polystrata: the server ended before it was ready (exit code {self.child.returncode})")
                code, health = terminal.api(self.base, "/health", None, key, timeout=5)
                if code == 200 and health.get("loaded"):
                    return
                time.sleep(1)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()               # the server ends its engine on the way out
            try:
                self.child.wait(timeout=90)
            except subprocess.TimeoutExpired:
                self.child.kill()


def _installed_models() -> list[dict]:
    from polystrata_cli import user_dirs

    return registry.discover_dirs(user_dirs.config_search_dirs(ROOT))


def entry_of(name: str) -> dict:
    models = _installed_models()
    e = registry.find(models, name)
    if e is None:
        raise SystemExit(f"polystrata: no model named {name!r}.  Installed: " +
                         (", ".join(m["id"] for m in models) or "none (run `polystrata setup` or `polystrata serve /path/to/model.gguf`)"))
    if e["status"] == "unavailable":
        raise SystemExit(f"polystrata: {e['id']} cannot run: {e['problem']}")
    return e


def port_of(entry: dict, asked: int | None) -> int:
    if asked:
        return asked
    try:
        return int(json.loads(Path(entry["config"]).read_text(encoding="utf-8-sig")).get("port") or 8080)
    except (OSError, ValueError):
        return 8080


def list_models(port: int | None, key: str) -> int:
    models = _installed_models()
    code, out = terminal.api(f"http://127.0.0.1:{port or 8080}", "/api/models/current", None, key, timeout=3)
    if code == 200 and isinstance(out, dict) and out.get("loaded"):
        model_obj = out.get("model")
        current = (model_obj.get("id") if isinstance(model_obj, dict) else None) or out.get("name")
    else:
        current = None
    if not models and not current:
        print("no model is installed: run `polystrata setup` or `polystrata serve /path/to/model.gguf`")
        return 1
    for e in models:
        print(registry.line(e, current))
    if current and current not in {e.get("id") for e in models}:
        print(f"* {current:<28} running (direct GGUF)")
    if current:
        print(f"\n* in memory now (the server on port {port or 8080})")
    return 0


class Watch(threading.Thread):
    """The server's hardware readings while a request runs: the most VRAM and RAM in use, the mean loads."""

    def __init__(self, base, key):
        super().__init__(daemon=True)
        self.base, self.key, self.stop, self.rows = base, key, threading.Event(), []

    def run(self):
        while not self.stop.wait(0.5):
            code, out = terminal.api(self.base, "/metrics", None, self.key, timeout=5)
            if code == 200 and out.get("hardware"):
                self.rows.append(out["hardware"])

    def close(self):
        self.stop.set()
        self.join()

    def result(self) -> dict:
        def of(key, f):
            vals = [r[key] for r in self.rows if isinstance(r.get(key), (int, float))]
            return f(vals) if vals else None
        gib = lambda v: None if v is None else round(v / 2**30, 2)   # noqa: E731
        mean = lambda v: round(sum(v) / len(v), 1)                    # noqa: E731
        return {"vram_peak_gib": gib(of("gpu_mem_used", max)), "ram_peak_gib": gib(of("ram_used", max)),
                "gpu_util_mean": of("gpu_util", mean), "cpu_util_mean": of("cpu", mean)}


class _LiveServer:
    """Handle to an already-running PolyStrata server; close() never stops it."""

    def __init__(self, base: str, key: str):
        self.base = base
        self.key = key
        self.child = None

    def close(self) -> None:
        return


def _positive_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


def _attach_running_server(port: int, key: str, requested_model: str | None) -> tuple[dict, _LiveServer] | None:
    """Attach to a running local PolyStrata server without taking ownership of its lifecycle."""
    from polystrata_cli import daemon as _daemon

    base = f"http://127.0.0.1:{port}"
    h_code, health = _daemon.probe_health("127.0.0.1", port, timeout=3.0)
    if (
        h_code != 200
        or not isinstance(health, dict)
        or str(health.get("service") or "").strip().lower() not in _VALID_SERVICES
        or not health.get("loaded")
    ):
        return None

    c_code, cur = terminal.api(base, "/api/models/current", None, key, timeout=3)
    m_code, models_resp = terminal.api(base, "/v1/models", None, key, timeout=3)
    for auth_code in (c_code, m_code):
        if auth_code in (401, 403):
            raise SystemExit(f"polystrata: server on {base} requires --api-key (HTTP {auth_code})")

    cur_model_obj = cur.get("model") if (c_code == 200 and isinstance(cur, dict)) else None
    model_id = ""
    if isinstance(cur_model_obj, dict) and isinstance(cur_model_obj.get("id"), str) and cur_model_obj["id"].strip():
        model_id = cur_model_obj["id"].strip()
    elif c_code == 200 and isinstance(cur, dict) and isinstance(cur.get("name"), str) and cur["name"].strip():
        model_id = cur["name"].strip()
    elif isinstance(health.get("model"), str) and health["model"].strip():
        model_id = health["model"].strip()

    raw_list = models_resp.get("data") if (m_code == 200 and isinstance(models_resp, dict)) else []
    model_entries = [e for e in (raw_list if isinstance(raw_list, list) else []) if isinstance(e, dict)]
    if not model_id and model_entries:
        first_id = model_entries[0].get("id")
        if isinstance(first_id, str) and first_id.strip():
            model_id = first_id.strip()
    if not model_id:
        model_id = "strata"

    if requested_model is not None:
        want = requested_model.strip().lower()
        if not want or (want != model_id.lower() and want not in model_id.lower()):
            return None

    matched_api_entry = None
    for item in model_entries:
        item_id = str(item.get("id") or "").strip().lower()
        if item_id == model_id.lower():
            matched_api_entry = item
            break
    if matched_api_entry is None and model_entries:
        matched_api_entry = model_entries[0]

    ctx: int | None = None
    candidates: list = []
    if isinstance(matched_api_entry, dict):
        meta = matched_api_entry.get("meta")
        candidates.extend([
            matched_api_entry.get("max_model_len"),
            matched_api_entry.get("context_length"),
            matched_api_entry.get("max_context_length"),
            meta.get("n_ctx") if isinstance(meta, dict) else None,
        ])
    candidates.append(health.get("max_context"))
    for cand in candidates:
        val = _positive_int(cand)
        if val is not None:
            ctx = val
            break

    installed = _installed_models()
    inst_match = registry.find(installed, model_id) if installed else None
    if inst_match is not None and inst_match.get("id", "").lower() == model_id.lower():
        entry = dict(inst_match)
        if ctx is not None:
            entry["context"] = ctx
    else:
        entry = {
            "id": model_id,
            "backend": "direct",
            "quantization": "gguf",
            "context": ctx,
        }
    return entry, _LiveServer(base, key)


def _benchmark_hardware_summary() -> str:
    """Return a concise one-line hardware summary for benchmark output."""
    try:
        from polystrata_cli import doctor as _doctor

        env = _doctor.DoctorEnv()
        os_name = env.os_name() or ""
        os_lower = os_name.lower()
        arch = env.machine() or ""
        total_b, _ = _doctor._probe_memory(os_lower, env)
        ram_gib = _doctor._gib(total_b)

        if os_lower == "darwin":
            rc, brand_out, _ = env.run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], 3.0)
            chip = brand_out.strip() if rc == 0 and brand_out.strip() else "Apple Silicon"
            mem_txt = f" ({ram_gib} GiB unified)" if ram_gib is not None else ""
            return f"macOS {arch} | {chip}{mem_txt}".strip()

        nvidia = _doctor._probe_nvidia(os_lower, env, [])
        if nvidia is not None:
            first_name = nvidia["gpus"][0]["name"]
            count = nvidia["count"]
            vram = nvidia.get("total_vram_gib")
            vram_txt = f"{vram} GiB VRAM" if vram is not None else "unified VRAM"
            ram_txt = f" | {ram_gib} GiB RAM" if ram_gib is not None else ""
            return f"{os_name} {arch} | {count}x {first_name} ({vram_txt}){ram_txt}".strip()

        rocm = _doctor._probe_rocm(os_lower, env)
        if rocm is not None:
            names = rocm.get("names") or rocm.get("gfx_archs") or ["ROCm GPU"]
            gpu_name = str(names[0]).strip()
            gpu_label = gpu_name if gpu_name.lower().startswith("amd") else f"AMD {gpu_name}"
            ram_txt = f" | {ram_gib} GiB RAM" if ram_gib is not None else ""
            return f"{os_name} {arch} | {gpu_label}{ram_txt}".strip()

        ram_txt = f" | {ram_gib} GiB RAM" if ram_gib is not None else ""
        return f"{os_name} {arch}{ram_txt}".strip() or "unknown hardware"
    except Exception:
        try:
            import platform

            return f"{platform.system()} {platform.machine()}".strip() or "unknown hardware"
        except Exception:
            return "unknown hardware"


def long_prompt(tokens: int, part: float = 1.0) -> str:
    text = "\n\n".join((ROOT.parent / p).read_text(encoding="utf-8") for p in DOC if (ROOT.parent / p).exists())
    if not text.strip():
        text = _BUILTIN_BENCHMARK_CORPUS
    text = (text * (1 + tokens * 4 // max(len(text), 1)))[:int(tokens * 4 * part)]   # about four characters a token
    return "Here is part of a manual:\n\n" + text + "\n\nIn three sentences, what does this software do?"


def run_once(srv: Server, name: str, prompt: str, max_tokens: int, model: str = "strata") -> dict:
    """One request, timed here and by the engine."""
    import urllib.request
    watch = Watch(srv.base, srv.key)
    watch.start()
    try:
        body = {"model": model or "strata", "messages": [{"role": "user", "content": prompt}], "stream": True,
                "max_tokens": max_tokens, "temperature": 0}
        req = urllib.request.Request(srv.base + "/v1/chat/completions", json.dumps(body).encode(), terminal.headers(srv.key))
        t0, first = time.time(), None
        with urllib.request.urlopen(req, timeout=7200) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("data: ") and line != "data: [DONE]" and first is None:
                    d = json.loads(line[6:]).get("choices", [{}])[0].get("delta", {})
                    if d.get("content") or d.get("reasoning_content"):
                        first = time.time() - t0
    finally:
        watch.close()
    hw = watch.result()
    code, out = terminal.api(srv.base, "/metrics", None, srv.key)
    rec = (out.get("requests") or [{}])[0] if code == 200 else {}
    read = (rec.get("prompt_read") if rec.get("prompt_read") is not None else rec.get("prompt_tokens")) or 0
    return {"prompt": name, "prompt_tokens": rec.get("prompt_total"), "output_tokens": rec.get("output_tokens"),
            "ttft_s": round(first, 3) if first is not None else None,
            "prefill_tok_s": round(read / (rec["prompt_ms"] / 1000), 1) if rec.get("prompt_ms") and read else None,
            "decode_tok_s": rec.get("decode_tok_s"),
            "cache_hit_rate": rec.get("hit_rate"),
            "mtp_offered": rec.get("drafts_offered"), "mtp_accepted": rec.get("drafts_accepted"),
            "mtp_acceptance": round(rec["drafts_accepted"] / rec["drafts_offered"], 3)
            if rec.get("drafts_offered") else None,
            **hw}


def _resolve_benchmark_target(a) -> tuple[dict, Server | _LiveServer]:
    if not a.model:
        attached = _attach_running_server(a.port or 8080, a.api_key, None)
        if attached is not None:
            return attached
        models = _installed_models()
        for cand in models:
            if cand.get("status") != "unavailable":
                return cand, Server(cand, port_of(cand, a.port), a.api_key, quiet=True)
        raise SystemExit(
            "polystrata: no running server and no installed model. "
            "Run `polystrata setup --yes -d` or `polystrata serve /path/to/model.gguf -d`, "
            "then run `polystrata benchmark`."
        )

    models = _installed_models()
    found = registry.find(models, a.model)
    if found is not None:
        if found["status"] == "unavailable":
            raise SystemExit(f"polystrata: {found['id']} cannot run: {found['problem']}")
        return found, Server(found, port_of(found, a.port), a.api_key, quiet=True)

    attached = _attach_running_server(a.port or 8080, a.api_key, a.model)
    if attached is not None:
        return attached

    entry = entry_of(a.model)
    return entry, Server(entry, port_of(entry, a.port), a.api_key, quiet=True)


def _format_md_cell(val, *, pct: bool = False) -> str:
    if val is None:
        return "-"
    if pct and isinstance(val, (int, float)):
        return f"{val * 100:.1f}%"
    return str(val)


def _call_run_once(srv, name: str, prompt: str, max_tokens: int, model: str) -> dict:
    """Invoke `run_once`, preserving 4-arg compatibility with older callers and test stubs."""
    import inspect

    try:
        params = inspect.signature(run_once).parameters
    except (TypeError, ValueError):
        params = {}
    if "model" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return run_once(srv, name, prompt, max_tokens, model=model)
    return run_once(srv, name, prompt, max_tokens)


def benchmark(a) -> int:
    entry, srv = _resolve_benchmark_target(a)
    model_req = entry.get("id") or "strata"
    try:
        runs = [_call_run_once(srv, "short", SHORT, a.max_tokens, model_req)]
        for n in a.prompt_tokens:
            if entry.get("context") and n + a.max_tokens + 512 > entry["context"]:
                print(f"(skipped the {n}-token prompt: the context is {entry['context']})")
                continue
            # Four characters a token is a guess, and a text with tables comes to more: 24000 is 31,600 tokens
            # for one model and more than the 32,768 of the context for another.  A prompt that is refused is cut.
            for part in (1.0, 0.95, 0.9, 0.85):
                try:
                    runs.append(_call_run_once(srv, f"long-{n}", long_prompt(n, part), a.max_tokens, model_req))
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 400 or part == 0.85:
                        raise
                    print(f"(the {n}-token prompt does not fit the context: trying {part - 0.05:.0%} of it)")
    finally:
        srv.close()
    hw_summary = _benchmark_hardware_summary()
    report = {"model": entry["id"], "backend": entry["backend"], "quantization": entry["quantization"],
              "context": entry["context"], "hardware": hw_summary, "max_tokens": a.max_tokens, "runs": runs}
    if getattr(a, "markdown", False):
        ctx_str = str(entry["context"]) if entry.get("context") else "unknown"
        print(f"\n### PolyStrata Benchmark - `{entry['id']}` (context `{ctx_str}`)")
        print(f"Hardware: {hw_summary}\n")
        print(
            "| Prompt | Tokens in | Out | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | "
            "MTP accept | Peak VRAM (GiB) | Peak RAM (GiB) |"
        )
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in runs:
            print(
                f"| {_format_md_cell(r.get('prompt'))} "
                f"| {_format_md_cell(r.get('prompt_tokens'))} "
                f"| {_format_md_cell(r.get('output_tokens'))} "
                f"| {_format_md_cell(r.get('ttft_s'))} "
                f"| {_format_md_cell(r.get('prefill_tok_s'))} "
                f"| {_format_md_cell(r.get('decode_tok_s'))} "
                f"| {_format_md_cell(r.get('mtp_acceptance'), pct=True)} "
                f"| {_format_md_cell(r.get('vram_peak_gib'))} "
                f"| {_format_md_cell(r.get('ram_peak_gib'))} |"
            )
    else:
        cols = [("prompt", "prompt"), ("prompt_tokens", "tokens in"), ("output_tokens", "out"), ("ttft_s", "TTFT s"),
                ("prefill_tok_s", "prefill tok/s"), ("decode_tok_s", "decode tok/s"), ("cache_hit_rate", "cache hits"),
                ("mtp_acceptance", "MTP right"), ("vram_peak_gib", "VRAM GiB"), ("ram_peak_gib", "RAM GiB"),
                ("gpu_util_mean", "GPU %"), ("cpu_util_mean", "CPU %")]
        print(f"\n{entry['id']} ({entry['backend']}, {entry['quantization']}, context {entry['context']})")
        print(f"Hardware: {hw_summary}")
        print("  ".join(f"{title:>13s}" for _, title in cols))
        for r in runs:
            print("  ".join(f"{'-' if r.get(k) is None else r[k]!s:>13s}" for k, _ in cols))
        print("\nVRAM and RAM are the machine's use at its highest while the request ran, not the engine's alone.")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"written: {a.json}")
    return 0


def _has_flag_before_sep(args: list[str], flag: str) -> bool:
    for tok in args:
        if tok == "--":
            return False
        if tok == flag:
            return True
    return False


def _has_any_flag_before_sep(args: list[str], flags: tuple[str, ...]) -> bool:
    for tok in args:
        if tok == "--":
            return False
        if tok in flags:
            return True
    return False


def _notify_update_safe(command: str, *, as_json: bool = False) -> None:
    try:
        from polystrata_cli import maybe_notify_update

        maybe_notify_update(command=command, as_json=as_json)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    from polystrata_cli import (
        agent_command_names,
        product_version,
        run_agent_cli,
        run_doctor_cli,
        run_serve_cli,
        run_setup_cli,
        run_status_cli,
        run_stop_cli,
        run_update_cli,
    )

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(_CLI_HELP_TEXT, end="")
        return 0
    if args:
        first = args[0]
        if first in ("--version", "-V"):
            print(f"PolyStrata {product_version()}")
            return 0
        if first == "setup":
            sub_args = args[1:]
            if not _has_any_flag_before_sep(sub_args, ("-h", "--help")):
                _notify_update_safe("setup")
            return run_setup_cli(sub_args)
        if first == "serve":
            sub_args = args[1:]
            if not _has_any_flag_before_sep(sub_args, ("-h", "--help")):
                dry_json = _has_flag_before_sep(sub_args, "--dry-run") and _has_flag_before_sep(sub_args, "--json")
                _notify_update_safe("serve", as_json=dry_json)
            return run_serve_cli(sub_args)
        if first == "stop":
            sub_args = args[1:]
            if not _has_any_flag_before_sep(sub_args, ("-h", "--help")):
                _notify_update_safe("stop", as_json=_has_flag_before_sep(sub_args, "--json"))
            return run_stop_cli(sub_args)
        if first == "status":
            sub_args = args[1:]
            if not _has_any_flag_before_sep(sub_args, ("-h", "--help")):
                _notify_update_safe("status", as_json=_has_flag_before_sep(sub_args, "--json"))
            return run_status_cli(sub_args)
        if first.lower() in set(agent_command_names()):
            sub_args = args[1:]
            if not _has_any_flag_before_sep(sub_args, ("-h", "--help")):
                dry_json = _has_flag_before_sep(sub_args, "--dry-run") and _has_flag_before_sep(sub_args, "--json")
                _notify_update_safe(first.lower(), as_json=dry_json)
            return run_agent_cli(first, sub_args)
        if first == "doctor":
            sub_args = args[1:]
            if not _has_any_flag_before_sep(sub_args, ("-h", "--help")):
                _notify_update_safe("doctor", as_json=_has_flag_before_sep(sub_args, "--json"))
            return run_doctor_cli(sub_args)
        if first == "update":
            return run_update_cli(args[1:], entry_path=Path(__file__))
        if first == "tune":
            from serve.autotune.cli import run_tune_cli

            return run_tune_cli(args[1:])

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["chat", "benchmark"], default="chat")
    ap.add_argument("--version", "-V", action="store_true", help="print the PolyStrata version and exit")
    ap.add_argument("--list-models", action="store_true", help="the installed models, and which is in memory")
    ap.add_argument("--model", help="a model's name, as --list-models shows it (a part of it is enough when only "
                                    "one name has it)")
    ap.add_argument("--port", type=int, help="the server's port (default: the model's own, from its config)")
    ap.add_argument("--api-key", default=os.environ.get("POLYSTRATA_API_KEY") or os.environ.get("STRATA_API_KEY", ""))
    ap.add_argument("--think", default="medium", choices=["none", "low", "medium", "high"])
    ap.add_argument("--max-tokens", type=int, help="a reply's length (chat: 4096, benchmark: 256)")
    ap.add_argument("--prompt-tokens", type=lambda s: [int(x) for x in s.split(",")], default=[2000, 8000],
                    help="benchmark: the long prompts' sizes in tokens, roughly (default 2000,8000)")
    ap.add_argument("--markdown", action="store_true",
                    help="benchmark: print results as a copy-paste-ready Markdown table")
    ap.add_argument("--json", help="benchmark: also write the figures to this file")
    a = ap.parse_args(args)
    if a.version:
        print(f"PolyStrata {product_version()}")
        return 0
    if a.list_models:
        _notify_update_safe("list-models")
        return list_models(a.port, a.api_key)
    if a.command == "benchmark":
        a.max_tokens = a.max_tokens or 256
        _notify_update_safe("benchmark", as_json=bool(a.json))
        return benchmark(a)
    if not a.model:
        attached = _attach_running_server(a.port or 8080, a.api_key, None)
        if attached is not None:
            _notify_update_safe("chat")
            _entry, srv = attached
            return terminal.chat(srv.base, a.think, a.max_tokens or 4096, a.api_key)
        ap.error("give --model <name> (see --list-models)")
    _notify_update_safe("chat")
    entry = entry_of(a.model)
    srv = Server(entry, port_of(entry, a.port), a.api_key)
    try:
        return terminal.chat(srv.base, a.think, a.max_tokens or 4096, a.api_key)
    finally:
        srv.close()


if __name__ == "__main__":
    sys.exit(main())

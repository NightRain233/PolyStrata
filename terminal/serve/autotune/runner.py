"""Cross-platform zero-zombie engine runner, 4-in-1 Linger workload, and `--workload` plugin hook."""
from __future__ import annotations

import concurrent.futures
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from serve.autotune.planner import Candidate
from serve.autotune.probe import AmbientMonitor, AmbientSummary, HardwareProbe
from serve.autotune.store import _MUTEX_CONFLICTS, _flag_step, _strip_flags, merge_cli_args, resolve_config_paths
from strata_control.childenv import (
    CREATE_NEW_PROCESS_GROUP,
    merge_windows_no_window_kwargs,
    quiet_crash_env,
    windows_no_window_kwargs,
)

_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# Regex matching strata-poly CLI stderr summary line:
# prompt 1024 tokens 1840.9 tok/s, generated 128 tokens 86.40 tok/s (length); experts from VRAM 97.5% ...
_RE_SUMMARY = re.compile(
    r"prompt\s+(\d+)\s+tokens\s+([\d.]+)\s+tok/s,\s+generated\s+(\d+)\s+tokens\s+([\d.]+)\s+tok/s\s+\(([^)]+)\)"
)
_RE_VRAM_PCT = re.compile(r"experts from VRAM\s+([\d.]+)%")
_RE_OOM = re.compile(r"(out of memory|cudaMalloc|hipMalloc|vkAllocateMemory|OOM|alloc failed|std::bad_alloc)", re.I)


@dataclass
class RunMetrics:
    candidate_id: str
    rung: int
    ok: bool = False
    error: str = ""
    failure_kind: str = ""  # oom | timeout | crash | nonfinite | t0_mismatch | json_invalid | quality_failed | busy_gpu
    prefill_tok_s: float = 0.0
    long_prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    long_decode_tok_s: float = 0.0
    ttft_ms: float = 0.0
    p95_token_ms: float = 0.0
    concurrency: int = 1
    concurrent_tok_s: float = 0.0
    vram_hit_pct: Optional[float] = None
    peak_vram_mib: Optional[int] = None
    min_free_ram_mib: Optional[int] = None
    t0_hash: str = ""
    t0_sample: str = ""
    t0_full: str = ""
    long_t0_hash: str = ""
    long_t0_sample: str = ""
    long_t0_full: str = ""
    is_token_ids: bool = False
    json_valid: Optional[bool] = None
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    wall_s: float = 0.0
    ambient: AmbientSummary = field(default_factory=AmbientSummary)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("t0_full", None)
        d.pop("long_t0_full", None)
        d["ambient"] = self.ambient.to_dict()
        return d


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Hard-kill a child process and its entire tree with zero zombie leakage."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            proc.terminate()
            try:
                proc.wait(timeout=4.0)
                return
            except subprocess.TimeoutExpired:
                pass
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=8.0,
                **windows_no_window_kwargs(),
            )
            try:
                proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        else:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=4.0)
                return
            except subprocess.TimeoutExpired:
                pass
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _spawn_contained(
    argv: Sequence[str],
    env: Mapping[str, str],
    cwd: Optional[str] = None,
    *,
    stdout: Any = subprocess.PIPE,
    stderr: Any = subprocess.PIPE,
) -> subprocess.Popen:
    """Spawn child inside a Windows Job Object (if available) or POSIX process group."""
    kw: dict[str, Any] = {
        "stdout": stdout,
        "stderr": stderr,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": dict(env),
        "cwd": cwd,
    }
    if os.name == "nt":
        try:
            from serve import winjob

            return winjob.start_contained(
                list(argv),
                require_job=False,
                **merge_windows_no_window_kwargs(kw, CREATE_NEW_PROCESS_GROUP),
            )
        except Exception:
            return subprocess.Popen(list(argv), **merge_windows_no_window_kwargs(kw, CREATE_NEW_PROCESS_GROUP))
    kw["start_new_session"] = True
    return subprocess.Popen(list(argv), **merge_windows_no_window_kwargs(kw))


def _run_subprocess(
    argv: Sequence[str],
    env: Mapping[str, str],
    timeout_s: float,
    cwd: Optional[str] = None,
) -> tuple[int, str, str, bool]:
    """Run subprocess with hard timeout and guaranteed tree cleanup. Returns (rc, stdout, stderr, timed_out)."""
    proc = _spawn_contained(argv, env=env, cwd=cwd)
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        return proc.returncode or 0, stdout or "", stderr or "", False
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=3.0)
        except Exception:
            stdout, stderr = "", ""
        return -9, stdout or "", stderr or "", True
    except BaseException:
        _kill_process_tree(proc)
        raise


def _make_deterministic_tokens(n: int, seed_offset: int = 100) -> str:
    """Fallback deterministic token-ID sequence when GGUF vocab cannot be read (e.g. unit tests)."""
    ids: list[str] = []
    x = (seed_offset * 1103515245 + 12345) & 0x7FFFFFFF
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        tok = 1000 + (x % 14000)
        ids.append(str(tok))
    return ",".join(ids)


_REAL_PROMPT_SECTIONS = [
    (
        "Explain in thorough technical detail how a paged KV cache works in a mixture-of-experts LLM inference engine. "
        "Cover block table indexing, prefix cache sharing across multi-turn coding agent sessions, memory fragmentation "
        "reduction, eviction policies, and dynamic VRAM budgeting between attention caches and routed experts. "
        "Include numbered sections and a concise Python reference implementation of a block allocator.\n\n"
    ),
    (
        "Section: Memory Hierarchy and Expert Placement. Modern MoE models activate only a small fraction of routed "
        "experts per token while storing dozens of gigabytes of weights across GPU VRAM and host RAM. Keeping hot "
        "experts resident in VRAM avoids PCIe stalls and CPU matvec bottlenecks during single-sequence decode.\n\n"
    ),
    (
        "Section: Speculative Verification and Batching. A lightweight draft head or DFlash2 drafter proposes candidate "
        "tokens that the target model verifies in parallel using tensor cores. Because verification evaluates multiple "
        "rows at once, GPU arithmetic intensity increases dramatically while preserving exact target distributions.\n\n"
    ),
    (
        "Section: Long-Context Attention Scaling. At 16K to 32K context lengths, unquantized FP16 key-value caches "
        "consume multiple gigabytes of VRAM on 8 GB and 12 GB graphics cards, displacing hot routed experts back to "
        "host memory unless compact KV formats such as Q8_0, K8V4, NVFP4, or sparse hot-slab offloading are used.\n\n"
    ),
]


def _load_gguf_word_vocab(model_path: Optional[str]) -> Optional[dict[str, int]]:
    """Read lightweight ASCII token->id map from a GGUF header in pure stdlib (~30-80 ms)."""
    if not model_path or not Path(model_path).is_file():
        return None
    try:
        tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from gguf_reader import GGUFFile  # type: ignore

        g = GGUFFile(model_path)
        raw_tokens = g.metadata.get("tokenizer.ggml.tokens")
        if not isinstance(raw_tokens, list) or len(raw_tokens) < 256:
            return None
        tok_to_id: dict[str, int] = {}
        for tid, raw in enumerate(raw_tokens):
            if not isinstance(raw, str) or not raw:
                continue
            # Normalize GPT-2 BPE 'Ġ' (\u0120), SentencePiece '▁' (\u2581), and newline 'Ċ' (\u010a)
            norm = raw.replace("\u0120", " ").replace("\u2581", " ").replace("\u010a", "\n")
            if len(norm) <= 20 and all(32 <= ord(c) < 127 or c == "\n" for c in norm):
                if norm not in tok_to_id:
                    tok_to_id[norm] = tid
        return tok_to_id if len(tok_to_id) >= 128 else None
    except Exception:
        return None


def _encode_greedy_ascii(text: str, vocab: Mapping[str, int], target_n: int) -> list[int]:
    """Fast greedy longest-match encoder over GGUF ASCII tokens producing real coherent prompt IDs."""
    ids: list[int] = []
    pos = 0
    n = len(text)
    max_len = 16
    fallback_sp = vocab.get(" ", next(iter(vocab.values())))
    while len(ids) < target_n:
        if pos >= n:
            pos = 0
        matched_id: Optional[int] = None
        matched_len = 0
        end = min(max_len, n - pos)
        for length in range(end, 0, -1):
            sub = text[pos : pos + length]
            tid = vocab.get(sub)
            if tid is not None:
                matched_id = tid
                matched_len = length
                break
        if matched_id is not None:
            ids.append(matched_id)
            pos += matched_len
        else:
            ids.append(fallback_sp)
            pos += 1
    return ids[:target_n]


def _descendant_pids(root_pid: int) -> set[int]:
    """Return `root_pid` plus all descendant PIDs across Linux (even after os.setpgid), Windows, and macOS.

    On Linux, `server.py` spawns `strata-poly` via `lifeline.popen` which calls `os.setpgid(0, 0)`
    (isolating the engine into its own process group while keeping it in the same session and PPID
    tree). Checking BOTH `os.getsid(pid) == root_pid` and the `/proc/<pid>/stat` parent-PID tree
    catches 100% of child/grandchild engines. On Windows, stdlib `ctypes` `CreateToolhelp32Snapshot`
    walks the full child-process tree with zero external subprocesses.
    """
    pids: set[int] = {root_pid}
    if root_pid <= 0:
        return pids
    if sys.platform.startswith("linux"):
        children_by_ppid: dict[int, list[int]] = {}
        try:
            for entry in os.listdir("/proc"):
                if not entry.isdigit():
                    continue
                cid = int(entry)
                if cid == root_pid:
                    continue
                try:
                    if os.getsid(cid) == root_pid:
                        pids.add(cid)
                except OSError:
                    pass
                try:
                    stat_txt = Path(f"/proc/{cid}/stat").read_text(encoding="utf-8", errors="replace")
                    rparen = stat_txt.rfind(")")
                    if rparen != -1:
                        rest = stat_txt[rparen + 2 :].split()
                        if len(rest) >= 2 and rest[1].isdigit():
                            children_by_ppid.setdefault(int(rest[1]), []).append(cid)
                except OSError:
                    pass
        except OSError:
            pass
        stack = list(pids)
        while stack:
            cur = stack.pop()
            for ch in children_by_ppid.get(cur, ()):
                if ch not in pids:
                    pids.add(ch)
                    stack.append(ch)
        return pids
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            TH32CS_SNAPPROCESS = 0x00000002
            INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

            class _PROCESSENTRY32W(ctypes.Structure):
                _fields_ = [
                    ("dwSize", wintypes.DWORD),
                    ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260),
                ]

            k32 = ctypes.windll.kernel32
            k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
            k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
            k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
            k32.CloseHandle.argtypes = [wintypes.HANDLE]

            snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
            if snap and snap != INVALID_HANDLE_VALUE:
                try:
                    children_by_ppid_nt: dict[int, list[int]] = {}
                    pe = _PROCESSENTRY32W()
                    pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
                    if k32.Process32FirstW(snap, ctypes.byref(pe)):
                        while True:
                            children_by_ppid_nt.setdefault(int(pe.th32ParentProcessID), []).append(int(pe.th32ProcessID))
                            if not k32.Process32NextW(snap, ctypes.byref(pe)):
                                break
                    stack = [root_pid]
                    while stack:
                        cur = stack.pop()
                        for ch in children_by_ppid_nt.get(cur, ()):
                            if ch not in pids:
                                pids.add(ch)
                                stack.append(ch)
                finally:
                    k32.CloseHandle(snap)
        except Exception:
            pass
    return pids


def _hash_text(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()[:16]


def _tokenize_for_quality(text: str, *, is_token_ids: bool) -> list[str]:
    s = (text or "").strip()
    if not s:
        return []
    if is_token_ids:
        return [tok for tok in re.split(r"[\s,]+", s) if tok]
    return re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\s\w]", s.lower())


def evaluate_output_quality(
    cand_text: str,
    base_text: str,
    *,
    is_token_ids: bool = False,
    json_valid: bool = True,
) -> dict[str, Any]:
    """Evaluate coherence, degenerate-loop immunity, and B0 overlap for quality-bounded max-speed arms."""
    c_raw = (cand_text or "").strip()
    b_raw = (base_text or "").strip()
    t0_exact = bool(c_raw and b_raw and c_raw == b_raw)

    c_toks = _tokenize_for_quality(c_raw, is_token_ids=is_token_ids)
    b_toks = _tokenize_for_quality(b_raw, is_token_ids=is_token_ids)
    n_c = len(c_toks)
    n_b = len(b_toks)

    # 1) Printable / non-garble check (text mode)
    printable_ok = True
    if not is_token_ids and c_raw:
        bad = sum(1 for ch in c_raw if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t"))
        printable_ok = (bad / max(len(c_raw), 1)) < 0.03

    # 2) Degenerate repetition loop check (1-gram and 3-gram repeat ratios)
    unique_ratio = (len(set(c_toks)) / n_c) if n_c > 0 else 0.0
    max_3gram_share = 0.0
    if n_c >= 12:
        counts: dict[tuple[str, str, str], int] = {}
        for i in range(n_c - 2):
            g = (c_toks[i], c_toks[i + 1], c_toks[i + 2])
            counts[g] = counts.get(g, 0) + 1
        max_3gram_share = (max(counts.values()) * 3.0) / n_c

    # Allow B0 itself to define baseline repetition (synthetic random-token prompts can be naturally repetitive).
    b_unique_ratio = (len(set(b_toks)) / n_b) if n_b > 0 else 1.0
    b_3gram_share = 0.0
    if n_b >= 12:
        bc: dict[tuple[str, str, str], int] = {}
        for i in range(n_b - 2):
            g = (b_toks[i], b_toks[i + 1], b_toks[i + 2])
            bc[g] = bc.get(g, 0) + 1
        b_3gram_share = (max(bc.values()) * 3.0) / n_b

    loop_collapse = (
        n_c >= 16
        and unique_ratio < min(0.08, b_unique_ratio * 0.5)
        and max_3gram_share > max(0.60, b_3gram_share + 0.25)
    )

    # 3) Prefix match and unigram overlap vs B0
    prefix_match = 0
    for a, b in zip(c_toks, b_toks):
        if a == b:
            prefix_match += 1
        else:
            break
    prefix_ratio = round(prefix_match / max(min(n_c, n_b), 1), 3) if (n_c and n_b) else 0.0
    if n_c and n_b:
        c_set, b_set = set(c_toks), set(b_toks)
        overlap = len(c_set & b_set) / max(len(b_set), 1)
    else:
        overlap = 1.0 if t0_exact else 0.0
    overlap = round(overlap, 3)

    min_overlap = 0.12 if is_token_ids else 0.18
    overlap_ok = True if (not b_raw or t0_exact) else (overlap >= min_overlap or prefix_ratio >= 0.05)
    json_ok = json_valid is not False
    coherence_ok = bool(n_c > 0 and printable_ok and not loop_collapse and json_ok and overlap_ok)

    reasons: list[str] = []
    if n_c == 0:
        reasons.append("empty_output")
    if not printable_ok:
        reasons.append("garbled_chars")
    if loop_collapse:
        reasons.append(f"degenerate_loop(uniq={unique_ratio:.2f},3g={max_3gram_share:.2f})")
    if not json_ok:
        reasons.append("json_invalid")
    if not overlap_ok:
        reasons.append(f"low_b0_overlap({overlap:.2f}<{min_overlap:.2f})")

    return {
        "t0_exact": t0_exact,
        "prefix_match_ratio": prefix_ratio,
        "overlap_score": overlap,
        "unique_ratio": round(unique_ratio, 3),
        "printable_ok": printable_ok,
        "json_valid": json_valid,
        "coherence_ok": coherence_ok,
        "reasons": reasons,
    }


def _extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """Extract and parse a JSON object from model output (tolerates markdown fences)."""
    s = (text or "").strip()
    if not s:
        return None
    # Strip optional thinking tags before checking JSON.
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_sse_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    temperature: float = 0.0,
    seed: int = 42,
    timeout_s: float = 120.0,
    api_key: str = "",
    extra_body: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Stream one OpenAI `/v1/chat/completions` request and return timing + separated content/reasoning."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    req_obj: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        req_obj.update(extra_body)
    body = json.dumps(req_obj).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")

    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    token_times: list[float] = []
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason = ""

    with _LOOPBACK_OPENER.open(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            if isinstance(ev.get("timings"), dict):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                c_piece = delta.get("content") or ""
                r_piece = delta.get("reasoning_content") or ""
                if c_piece or r_piece:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    token_times.append(now)
                    if c_piece:
                        content_chunks.append(c_piece)
                    if r_piece:
                        reasoning_chunks.append(r_piece)
                if choices[0].get("finish_reason"):
                    finish_reason = str(choices[0]["finish_reason"])

    t_end = time.perf_counter()
    content = "".join(content_chunks)
    reasoning = "".join(reasoning_chunks)
    text = f"<think>{reasoning}</think>\n{content}" if (reasoning and content) else (content or reasoning)
    n_tok = int(usage.get("completion_tokens") or len(token_times))
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t_end - t0) * 1000.0)
    decode_s = max(1e-4, (t_end - first_tok_t)) if first_tok_t is not None else max(1e-4, t_end - t0)
    decode_tps = float(timings.get("predicted_per_second") or ((max(n_tok - 1, 1)) / decode_s))
    prompt_tps = float(timings.get("prompt_per_second") or 0.0)
    if prompt_tps <= 0.0 and usage.get("prompt_tokens") and ttft_ms > 0:
        prompt_tps = float(usage["prompt_tokens"]) / (ttft_ms / 1000.0)

    inter_ms = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
    if inter_ms:
        inter_ms.sort()
        p95_idx = min(len(inter_ms) - 1, int(0.95 * len(inter_ms)))
        p95_ms = inter_ms[p95_idx]
    else:
        p95_ms = (1000.0 / decode_tps) if decode_tps > 0 else 0.0

    return {
        "text": text,
        "content": content,
        "reasoning_content": reasoning,
        "completion_tokens": n_tok,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "ttft_ms": round(ttft_ms, 2),
        "decode_tok_s": round(decode_tps, 2),
        "prefill_tok_s": round(prompt_tps, 2),
        "p95_token_ms": round(p95_ms, 2),
        "finish_reason": finish_reason,
    }


def _run_external_workload(
    workload_path: Path,
    *,
    base_url: str,
    api_key: str,
    model: str,
    context: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    """Invoke an external `--workload` plugin (Python module with `run_workload(...)` or JSON-emitting script)."""
    if workload_path.suffix.lower() == ".py":
        spec = importlib.util.spec_from_file_location("poly_ext_workload", str(workload_path))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, "run_workload", None)
            if callable(fn):
                ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                fut = ex.submit(fn, base_url=base_url, api_key=api_key, model=model, context=context)
                try:
                    res = fut.result(timeout=timeout_s)
                except concurrent.futures.TimeoutError:
                    ex.shutdown(wait=False)
                    raise TimeoutError(f"external workload timed out after {timeout_s}s")
                else:
                    ex.shutdown(wait=False)
                if not isinstance(res, dict):
                    raise RuntimeError("workload run_workload() must return a dict")
                return res
    # Subprocess fallback: expects JSON object on stdout.
    cmd = [sys.executable, str(workload_path), "--url", base_url, "--model", model]
    rc, stdout, stderr, timed_out = _run_subprocess(cmd, env=quiet_crash_env(dict(os.environ)), timeout_s=timeout_s)
    if timed_out:
        raise TimeoutError(f"external workload timed out after {timeout_s}s")
    if rc != 0:
        raise RuntimeError(f"external workload failed rc={rc}: {stderr[-300:]}")
    obj = _extract_json_object(stdout)
    if obj is None:
        raise RuntimeError("external workload did not print a valid JSON summary")
    return obj


class EngineRunner:
    """Runs one Candidate on either direct `strata-poly` CLI or real `server.py` HTTP stack."""

    def __init__(
        self,
        probe: HardwareProbe,
        *,
        engine_path: Optional[str] = None,
        model_path: Optional[str] = None,
        draft_model: Optional[str] = None,
        config_path: Optional[str] = None,
        server_script: Optional[str] = None,
        max_context: int = 8192,
        mode: str = "balanced",
        workload_path: Optional[Path] = None,
        extra_env: Optional[Mapping[str, str]] = None,
        base_args: Optional[Sequence[str]] = None,
        preserve_multi_gpu: bool = False,
        timeout_s: float = 180.0,
    ) -> None:
        self.probe = probe
        self.engine_path = engine_path
        self.model_path = model_path
        self.draft_model = draft_model
        self.config_path = config_path
        self.server_script = server_script or str(Path(__file__).resolve().parent.parent / "server.py")
        self.max_context = max_context
        self.mode = mode
        self.workload_path = workload_path
        self.extra_env = dict(extra_env or {})
        self.base_args = list(base_args or [])
        self.preserve_multi_gpu = preserve_multi_gpu
        self.timeout_s = timeout_s
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="poly_autotune_"))
        self._prompt_files: dict[int, Path] = {}
        self._gguf_vocab: Optional[dict[str, int]] = None
        self._gguf_vocab_loaded: bool = False

    def close(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _get_prompt_file(self, n_tokens: int) -> Path:
        if n_tokens not in self._prompt_files:
            if not self._gguf_vocab_loaded:
                self._gguf_vocab = _load_gguf_word_vocab(self.model_path)
                self._gguf_vocab_loaded = True
            p = self._tmp_dir / f"prompt_{n_tokens}.txt"
            if self._gguf_vocab:
                # Build a real coherent technical document ending with an explicit detailed-answer question
                # so the model generates real English/code instead of synthetic-token repetition loops!
                body_chunks: list[str] = []
                repeat_needed = max(1, (n_tokens // 140) + 2)
                for idx in range(repeat_needed):
                    sec = _REAL_PROMPT_SECTIONS[1 + (idx % (len(_REAL_PROMPT_SECTIONS) - 1))]
                    body_chunks.append(f"[Note {idx + 1}] {sec}")
                tail_q = _REAL_PROMPT_SECTIONS[0]
                tail_ids = _encode_greedy_ascii(tail_q, self._gguf_vocab, min(max(64, n_tokens // 3), len(tail_q)))
                if n_tokens <= len(tail_ids) + 16:
                    ids = _encode_greedy_ascii(tail_q + "".join(body_chunks), self._gguf_vocab, n_tokens)
                else:
                    body_ids = _encode_greedy_ascii("".join(body_chunks), self._gguf_vocab, n_tokens - len(tail_ids))
                    ids = body_ids + tail_ids
                p.write_text(",".join(str(t) for t in ids[:n_tokens]), encoding="utf-8")
            else:
                p.write_text(_make_deterministic_tokens(n_tokens, seed_offset=n_tokens), encoding="utf-8")
            self._prompt_files[n_tokens] = p
        return self._prompt_files[n_tokens]

    def _active_gpus(self, cand: Candidate) -> list[int]:
        if self.probe.backend != "cuda" or not self.probe.selected_gpus:
            return []
        if len(self.probe.selected_gpus) >= 2 and (
            self.preserve_multi_gpu
            or "--layer-split" in cand.args
            or "--layer-split" in self.base_args
        ):
            return list(self.probe.selected_gpus)
        return [self.probe.selected_gpus[0]]

    def _build_env(self, cand: Candidate) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self.extra_env)
        env.update(cand.env)
        active = self._active_gpus(cand)
        if active:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in active)
        if self.engine_path:
            eng_dir = str(Path(self.engine_path).resolve().parent)
            if sys.platform.startswith("linux"):
                prev = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{eng_dir}:{prev}" if prev else eng_dir
            elif os.name == "nt":
                prev = env.get("PATH", "")
                env["PATH"] = f"{eng_dir};{prev}" if prev else eng_dir
        return quiet_crash_env(env)

    def _workload_shape(self, rung: int) -> tuple[int, int, int, int]:
        """Return (short_prompt_toks, long_prompt_toks, decode_toks, concurrency).

        Scales prompt lengths when `max_context >= 12288` so long-context KV cache pressure
        (e.g. 16K/28K on 8 GB VRAM) is physically exercised during both prefill and decode.
        """
        tight = self.probe.effective_ram_mib > 0 and self.probe.effective_ram_mib <= 18432
        max_p = max(512, self.max_context - 512)
        long_ctx_mode = self.max_context >= 12288
        if rung == 1:
            if long_ctx_mode:
                p_len = min(2048 if self.mode == "fast" else 4096, max_p)
            else:
                p_len = min(1024 if self.mode == "fast" else 2048, max_p)
            dec = 96 if self.mode == "fast" else 128
            return p_len, p_len, dec, 1
        # Rung 2: 4-in-1 Linger stress shape scaled to mode, context, and hardware tier.
        short_p = min(512, max_p)
        if self.mode == "fast":
            long_p = min(8192 if long_ctx_mode else 2048, max_p)
            dec = 192
            conc = 2 if not tight else 1
        elif self.mode == "full":
            long_p = min(16384 if (long_ctx_mode and not tight) else (8192 if not tight else 4096), max_p)
            dec = 320
            conc = 4 if (not tight and self.probe.platform_tier != "win_wddm_small") else 2
        else:
            long_p = min(12288 if (long_ctx_mode and not tight) else (4096 if not tight else 2048), max_p)
            dec = 256
            conc = 2 if (tight or self.probe.platform_tier == "win_wddm_small") else 4
        return short_p, long_p, dec, conc

    def warmup(self, cand: Candidate) -> None:
        """Warm OS page cache, KV allocations, and Metal/CUDA kernels at Rung 1 prompt shape before timing B0."""
        if self.config_path and Path(self.config_path).is_file():
            # HTTP mode runs its own in-process warm-up request inside _run_http_server.
            return
        if not self.engine_path or not self.model_path:
            return
        env = self._build_env(cand)
        r1_prompt, _r1_long, _r1_dec, _r1_conc = self._workload_shape(1)
        common_base = ["--model", self.model_path, "--max-context", str(self.max_context)]
        if self.draft_model:
            common_base.extend(["--draft-model", self.draft_model])
        merged_args = merge_cli_args(common_base + self.base_args, cand.args)
        warm_file = self._get_prompt_file(r1_prompt)
        argv = [
            self.engine_path,
            *merged_args,
            "--lookup", "0",
            "--tokens", f"@{warm_file}",
            "--max-new", "16",
            "--temperature", "0",
            "--seed", "1",
        ]
        try:
            _run_subprocess(argv, env=env, timeout_s=min(self.timeout_s, 120.0))
        except Exception:
            pass

    def run_candidate(self, cand: Candidate, rung: int = 1) -> RunMetrics:
        if self.config_path and Path(self.config_path).is_file():
            return self._run_http_server(cand, rung=rung)
        return self._run_direct_cli(cand, rung=rung)

    def _run_direct_cli(self, cand: Candidate, *, rung: int) -> RunMetrics:
        t0 = time.perf_counter()
        res = RunMetrics(candidate_id=cand.id, rung=rung)
        if not self.engine_path or not self.model_path:
            res.error = "missing --engine or --model path"
            res.failure_kind = "crash"
            return res

        env = self._build_env(cand)
        short_p, long_p, dec_toks, _conc = self._workload_shape(rung)
        # Direct CLI mode (`--tokens`) executes single-sequence inference; real parallel concurrency
        # is benchmarked via multi-stream SSE in HTTP `--config` mode.
        res.concurrency = 1

        common_base = ["--model", self.model_path, "--max-context", str(self.max_context)]
        if self.draft_model:
            common_base.extend(["--draft-model", self.draft_model])
        merged_args = merge_cli_args(common_base + self.base_args, cand.args)

        active_gpus = self._active_gpus(cand)
        sel_gpu = next((g for g in self.probe.gpus if g.index in active_gpus), None)
        own_pids: set[int] = set()
        mon = AmbientMonitor(
            active_gpus,
            is_darwin=(self.probe.os_name == "darwin"),
            baseline_vram_mib=sel_gpu.vram_used_mib if sel_gpu else None,
            baseline_ram_avail_mib=self.probe.ram_available_mib,
            own_pids_fn=lambda: set(own_pids),
        ).start()

        def _run_tracked(argv: Sequence[str], timeout_s: float) -> tuple[int, str, str, bool]:
            proc = _spawn_contained(argv, env=env)
            own_pids.add(proc.pid)
            try:
                stdout, stderr = proc.communicate(timeout=timeout_s)
                return proc.returncode or 0, stdout or "", stderr or "", False
            except subprocess.TimeoutExpired:
                _kill_process_tree(proc)
                try:
                    stdout, stderr = proc.communicate(timeout=3.0)
                except Exception:
                    stdout, stderr = "", ""
                return -9, stdout or "", stderr or "", True
            except BaseException:
                _kill_process_tree(proc)
                raise
            finally:
                own_pids.discard(proc.pid)

        try:
            # 1) Short prompt + steady-state decode (T=0, seed=42) -> gives decode tok/s + exact T=0 hash!
            short_file = self._get_prompt_file(short_p)
            argv_dec = [
                self.engine_path,
                *merged_args,
                "--lookup", "0",
                "--tokens", f"@{short_file}",
                "--max-new", str(dec_toks),
                "--temperature", "0",
                "--seed", "42",
            ]
            rc, out, err, timed_out = _run_tracked(argv_dec, timeout_s=self.timeout_s)
            if timed_out:
                res.failure_kind = "timeout"
                res.error = f"decode timed out after {self.timeout_s}s"
                return res
            if rc != 0 or _RE_OOM.search(err):
                res.failure_kind = "oom" if _RE_OOM.search(err) else "crash"
                res.error = (err.strip().splitlines()[-1] if err.strip() else f"exit code {rc}")[:240]
                return res

            m = _RE_SUMMARY.search(err)
            if not m:
                res.failure_kind = "crash"
                res.error = "missing engine timing summary line"
                return res
            p_n, p_tps, g_n, g_tps, finish = int(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4)), m.group(5)
            if finish.lower() == "nonfinite" or g_n <= 0 or g_tps <= 0.0 or not out.strip():
                res.failure_kind = "nonfinite" if finish.lower() == "nonfinite" else "crash"
                res.error = f"invalid generation: generated={g_n}, finish={finish}, stdout_len={len(out.strip())}"
                return res
            res.prefill_tok_s = round(p_tps, 2)
            res.decode_tok_s = round(g_tps, 2)
            res.ttft_ms = round((p_n / max(p_tps, 1e-3)) * 1000.0 + (1000.0 / max(g_tps, 1e-3)), 2)
            res.p95_token_ms = round(1000.0 / max(g_tps, 1e-3), 2)
            res.t0_hash = _hash_text(out)
            res.t0_sample = out.strip()[:120]
            res.t0_full = out.strip()
            res.is_token_ids = True
            mv = _RE_VRAM_PCT.search(err)
            if mv:
                res.vram_hit_pct = float(mv.group(1))

            # 2) Long-context prefill + decode (Rung 2 or when long_p > short_p).
            if long_p > short_p:
                long_file = self._get_prompt_file(long_p)
                long_dec_n = 96 if self.max_context >= 12288 else 32
                argv_lp = [
                    self.engine_path,
                    *merged_args,
                    "--lookup", "0",
                    "--tokens", f"@{long_file}",
                    "--max-new", str(long_dec_n),
                    "--temperature", "0",
                    "--seed", "42",
                ]
                rc2, out2, err2, to2 = _run_tracked(argv_lp, timeout_s=self.timeout_s)
                if to2:
                    res.failure_kind = "timeout"
                    res.error = f"long prefill ({long_p} tok) timed out"
                    return res
                if rc2 != 0 or _RE_OOM.search(err2):
                    res.failure_kind = "oom" if _RE_OOM.search(err2) else "crash"
                    res.error = f"long prefill failed: {(err2.strip().splitlines()[-1] if err2.strip() else rc2)}"[:240]
                    return res
                m2 = _RE_SUMMARY.search(err2)
                if not m2:
                    res.failure_kind = "crash"
                    res.error = "missing engine timing summary line on long-context run"
                    return res
                p2_n, p2_tps, g2_n, g2_tps, finish2 = (
                    int(m2.group(1)),
                    float(m2.group(2)),
                    int(m2.group(3)),
                    float(m2.group(4)),
                    m2.group(5),
                )
                if finish2.lower() == "nonfinite" or g2_n <= 0 or g2_tps <= 0.0 or not out2.strip():
                    res.failure_kind = "nonfinite" if finish2.lower() == "nonfinite" else "crash"
                    res.error = f"invalid long-context generation: generated={g2_n}, finish={finish2}, stdout_len={len(out2.strip())}"
                    return res
                res.long_t0_hash = _hash_text(out2)
                res.long_t0_sample = out2.strip()[:120]
                res.long_t0_full = out2.strip()
                res.long_prefill_tok_s = round(p2_tps, 2)
                res.long_decode_tok_s = round(g2_tps, 2)
                res.prefill_tok_s = res.long_prefill_tok_s
                res.ttft_ms = round((p2_n / max(res.long_prefill_tok_s, 1e-3)) * 1000.0, 2)
                if self.max_context >= 12288 and res.long_decode_tok_s > 0.0:
                    # Under long-context tuning, weight short and long-context decode equally
                    # so KV-cache expert crowding is captured directly in the decode metric.
                    res.decode_tok_s = round(0.5 * res.decode_tok_s + 0.5 * res.long_decode_tok_s, 2)
            else:
                res.long_prefill_tok_s = res.prefill_tok_s
                res.long_decode_tok_s = res.decode_tok_s

            res.json_valid = None  # Direct CLI --tokens mode does not run an HTTP JSON check.
            res.concurrent_tok_s = 0.0
            res.ok = True
            return res
        finally:
            amb = mon.stop()
            res.ambient = amb
            res.peak_vram_mib = amb.peak_vram_mib
            res.min_free_ram_mib = amb.min_free_ram_mib
            res.wall_s = round(time.perf_counter() - t0, 2)

    def _run_http_server(self, cand: Candidate, *, rung: int) -> RunMetrics:
        """Boot real `server.py` with candidate config, run 4-in-1 Linger HTTP suite, cleanly stop."""
        t0 = time.perf_counter()
        res = RunMetrics(candidate_id=cand.id, rung=rung)
        raw_cfg = json.loads(Path(self.config_path).read_text(encoding="utf-8-sig"))  # type: ignore[arg-type]
        paths = resolve_config_paths(raw_cfg, self.config_path)
        cfg = dict(raw_cfg)
        cfg["cwd"] = paths["cwd"]
        if paths["tokenizer"]:
            cfg["tokenizer"] = paths["tokenizer"]
        if paths["exe"] and isinstance(raw_cfg.get("exe"), str) and not raw_cfg["exe"].strip().startswith("component:"):
            cfg["exe"] = paths["exe"]
        # Loopback-only ephemeral tuning server: strip auth keys, redirect engine log into tempdir
        # (never polluting user's persistent strata-*.log), and force eager load for /health readiness.
        cfg.pop("api_key", None)
        cfg.pop("telemetry_read_key", None)
        eng_log = self._tmp_dir / f"eng_{cand.id}_r{rung}.log"
        if "log" in cfg:
            cfg["log"] = str(eng_log)
        cfg["lazy_load"] = False

        short_p, long_p, dec_toks, conc = self._workload_shape(rung)
        res.concurrency = conc

        ov_args = list(self.base_args) + list(cand.args)
        if self.max_context and paths.get("max_context") != self.max_context:
            ov_args = merge_cli_args(["--max-context", str(self.max_context)], ov_args)
        merged_cfg_args = merge_cli_args(cfg.get("args") or [], ov_args)
        if conc > 1:
            # Strip existing --batch/--slots so `--parallel <conc>` never triggers launcher conflict.
            merged_cfg_args = _strip_flags(merged_cfg_args, {"--batch", "--slots"})
            cfg.pop("parallel", None)
        cfg["args"] = merged_cfg_args

        # Strip overridden/conflicting flags from user_args and drop args_written so server.py honors candidate args.
        if isinstance(cfg.get("user_args"), list):
            drop_keys: set[str] = set()
            i = 0
            while i < len(ov_args):
                key, step = _flag_step(ov_args, i)
                if key:
                    drop_keys.add(key)
                    drop_keys.update(_MUTEX_CONFLICTS.get(key, ()))
                i += step
            if conc > 1:
                drop_keys.update({"--batch", "--slots"})
            cfg["user_args"] = _strip_flags(cfg["user_args"], drop_keys)
        cfg.pop("args_written", None)

        cfg_env = dict(cfg.get("env") or {})
        cfg_env.update(self.extra_env)
        cfg_env.update(cand.env)
        cfg_env["STRATA_NO_PRESET"] = "1"
        cfg_env["STRATA_PROFILE"] = "off"
        cfg["env"] = cfg_env

        active_gpus = self._active_gpus(cand)
        if active_gpus:
            cfg["gpu"] = list(active_gpus) if len(active_gpus) >= 2 else active_gpus[0]

        tmp_cfg = self._tmp_dir / f"cfg_{cand.id}_r{rung}.json"
        tmp_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        port = _pick_free_port()
        base_url = f"http://127.0.0.1:{port}"
        model_name = str(cfg.get("model_name") or "default")

        srv_argv = [
            sys.executable,
            self.server_script,
            "--engine", "strata",
            "--config", str(tmp_cfg),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--no-api-key",
            "--profile", "off",
        ]
        if conc > 1:
            srv_argv.extend(["--parallel", str(conc)])

        sel_gpu = next((g for g in self.probe.gpus if g.index in active_gpus), None)
        srv_env = self._build_env(cand)
        srv_env["STRATA_NO_PRESET"] = "1"
        srv_env["STRATA_PROFILE"] = "off"
        srv_env.pop("STRATA_API_KEY", None)
        srv_env.pop("STRATA_TELEMETRY_KEY", None)
        srv_log = self._tmp_dir / f"srv_{cand.id}_r{rung}.log"
        log_fh = open(srv_log, "w", encoding="utf-8", errors="replace")
        proc = _spawn_contained(
            srv_argv,
            env=srv_env,
            cwd=paths["cwd"],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )

        def _http_own_pids() -> set[int]:
            return _descendant_pids(proc.pid)

        mon = AmbientMonitor(
            active_gpus,
            is_darwin=(self.probe.os_name == "darwin"),
            baseline_vram_mib=sel_gpu.vram_used_mib if sel_gpu else None,
            baseline_ram_avail_mib=self.probe.ram_available_mib,
            own_pids_fn=_http_own_pids,
        ).start()
        try:
            # Wait for /health == 200 AND model loaded (handles lazy/loading states cleanly).
            boot_deadline = time.perf_counter() + min(self.timeout_s, 180.0)
            ready = False
            while time.perf_counter() < boot_deadline:
                if proc.poll() is not None:
                    log_fh.flush()
                    err = srv_log.read_text(encoding="utf-8", errors="replace") if srv_log.is_file() else ""
                    if eng_log.is_file():
                        err = (err + "\n" + eng_log.read_text(encoding="utf-8", errors="replace")).strip()
                    res.failure_kind = "oom" if _RE_OOM.search(err) else "crash"
                    res.error = f"server exited rc={proc.returncode}: {err.strip()[-200:]}"
                    return res
                try:
                    with _LOOPBACK_OPENER.open(f"{base_url}/health", timeout=2.0) as r:
                        if getattr(r, "status", 0) == 200:
                            body = r.read().decode("utf-8", errors="replace")
                            try:
                                hdata = json.loads(body) if body.strip() else {}
                            except Exception:
                                hdata = {}
                            if not isinstance(hdata, dict) or hdata.get("loaded", True) is True:
                                ready = True
                                break
                except Exception:
                    pass
                time.sleep(0.4)
            if not ready:
                res.failure_kind = "timeout"
                res.error = "server /health readiness timed out"
                return res

            # External plugin workload override (e.g., 5-10 min LingerBench script).
            if self.workload_path and rung >= 2:
                ext = _run_external_workload(
                    self.workload_path,
                    base_url=base_url,
                    api_key="",
                    model=model_name,
                    context={"rung": rung, "concurrency": conc, "tier": self.probe.platform_tier},
                    timeout_s=max(self.timeout_s * 3.0, 600.0),
                )
                res.prefill_tok_s = float(ext.get("prefill_tok_s") or 0.0)
                res.long_prefill_tok_s = float(ext.get("long_prefill_tok_s") or res.prefill_tok_s)
                res.decode_tok_s = float(ext.get("decode_tok_s") or 0.0)
                res.ttft_ms = float(ext.get("ttft_ms") or 0.0)
                res.p95_token_ms = float(ext.get("p95_token_ms") or 0.0)
                res.concurrent_tok_s = float(ext.get("concurrent_tok_s") or res.decode_tok_s)
                res.t0_hash = str(ext.get("t0_hash") or "")
                res.json_valid = bool(ext.get("json_valid", True))
                res.extra = ext
                res.ok = res.decode_tok_s > 0.0
                if not res.ok:
                    res.failure_kind = "crash"
                    res.error = "external workload reported decode_tok_s <= 0"
                return res

            # Built-in 4-in-1 Linger HTTP Workload:
            # 0) Warm-up (excluded from metrics)
            _http_sse_completion(base_url, model_name, "Say OK.", 16, temperature=0.0, seed=1, timeout_s=60.0)

            # 1) Deterministic steady-state decode + T=0 hash
            det_prompt = (
                "Write a concise technical explanation of how a paged KV cache reduces memory fragmentation "
                "during multi-turn agent inference. Cover block allocation, prefix reuse, and eviction."
            )
            r_dec = _http_sse_completion(
                base_url, model_name, det_prompt, dec_toks, temperature=0.0, seed=42, timeout_s=self.timeout_s
            )
            if r_dec["completion_tokens"] <= 0 or not r_dec["text"].strip():
                res.failure_kind = "crash"
                res.error = "deterministic decode produced 0 tokens"
                return res
            res.decode_tok_s = r_dec["decode_tok_s"]
            res.p95_token_ms = r_dec["p95_token_ms"]
            res.ttft_ms = r_dec["ttft_ms"]
            res.prefill_tok_s = r_dec["prefill_tok_s"]
            res.t0_hash = _hash_text(r_dec["text"])
            res.t0_sample = r_dec["text"].strip()[:120]
            res.t0_full = r_dec["text"].strip()
            res.is_token_ids = False

            # 2) Structured JSON validity check (tool-call / agent safety gate).
            # Disable thinking so reasoning models (Qwen4/Qwen3.6/NemoChonk) emit JSON directly in `content`,
            # and validate strictly against `content` (never matching braces inside `reasoning_content`).
            json_prompt = (
                'Return ONLY a single valid JSON object with keys "status" ("ok"), "tool" ("read_file"), '
                'and "lines" ([1, 2, 3]). No prose.'
            )
            r_json = _http_sse_completion(
                base_url,
                model_name,
                json_prompt,
                128,
                temperature=0.0,
                seed=42,
                timeout_s=60.0,
                extra_body={"reasoning_effort": "none"},
            )
            parsed = _extract_json_object(r_json["content"])
            res.json_valid = parsed is not None
            if not res.json_valid:
                res.failure_kind = "json_invalid"
                res.error = f"JSON validation failed on content: {r_json['content'][:100]!r}"
                return res

            # 3) Long-context prefill + output validation (4-in-1 scenario 1)
            filler = " ".join(f"section_{i}_metric_delta_{i*7 % 97}" for i in range(max(120, long_p // 4)))
            lp_prompt = f"Summarize the final identifier in one sentence.\n\n{filler}\n\nFinal ID: POLY-19-OK."
            r_lp = _http_sse_completion(
                base_url,
                model_name,
                lp_prompt,
                32,
                temperature=0.0,
                seed=42,
                timeout_s=self.timeout_s,
                extra_body={"reasoning_effort": "none"},
            )
            if r_lp["completion_tokens"] <= 0 or not r_lp["text"].strip():
                res.failure_kind = "crash"
                res.error = "long-context HTTP decode produced 0 tokens"
                return res
            res.long_t0_hash = _hash_text(r_lp["text"])
            res.long_t0_sample = r_lp["text"].strip()[:120]
            res.long_t0_full = r_lp["text"].strip()
            res.long_prefill_tok_s = r_lp["prefill_tok_s"]
            if res.long_prefill_tok_s > 0:
                res.prefill_tok_s = res.long_prefill_tok_s
                res.ttft_ms = r_lp["ttft_ms"]

            # 4) Adaptive concurrency stress (4-in-1 scenario 3)
            if rung >= 2 and conc > 1:
                def _one(idx: int) -> dict[str, Any]:
                    p = f"Agent slot {idx}: list three bullet points on cache locality in matrix multiplication."
                    return _http_sse_completion(
                        base_url, model_name, p, 64, temperature=0.0, seed=42 + idx, timeout_s=self.timeout_s
                    )

                tc0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                    futs = [ex.submit(_one, i) for i in range(conc)]
                    outs = [f.result() for f in futs]
                wall_c = max(1e-3, time.perf_counter() - tc0)
                tot_toks = sum(o["completion_tokens"] for o in outs)
                if any(o["completion_tokens"] <= 0 for o in outs):
                    res.failure_kind = "crash"
                    res.error = "one or more concurrent requests produced 0 tokens"
                    return res
                res.concurrent_tok_s = round(tot_toks / wall_c, 2)
                p95s = [o["p95_token_ms"] for o in outs if o["p95_token_ms"] > 0]
                if p95s:
                    res.p95_token_ms = round(max(res.p95_token_ms, statistics.median(p95s)), 2)
            else:
                res.concurrent_tok_s = res.decode_tok_s

            res.ok = res.decode_tok_s > 0.0
            return res
        except Exception as exc:
            msg = str(exc)
            res.failure_kind = "timeout" if "timed out" in msg.lower() else ("oom" if _RE_OOM.search(msg) else "crash")
            res.error = msg[:240]
            return res
        finally:
            _kill_process_tree(proc)
            try:
                log_fh.close()
            except OSError:
                pass
            amb = mon.stop()
            res.ambient = amb
            res.peak_vram_mib = amb.peak_vram_mib
            res.min_free_ram_mib = amb.min_free_ram_mib
            res.wall_s = round(time.perf_counter() - t0, 2)

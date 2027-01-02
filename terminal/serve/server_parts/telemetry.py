"""Moved unchanged out of serve/server.py (file split): telemetry, progress tracking, cache log parsing,
and bottleneck diagnostics. `serve.server` imports these names back, so every caller and test still reaches
them as `serve.server.<name>`."""
from __future__ import annotations

import math
import os
import re
import threading
import time
from typing import Any

from serve.server_parts.openai_api import PP_DONE_TAIL


class _StrataProgressTracker:
    """Per-request opt-in SSE progress state (X-Strata-Progress: 1).

    Tracks queue wait and prompt prefill progress independently per HTTP request so concurrent
    requests under --batch or Replicas never cross-talk, and closes permanently once the first
    generated output token arrives.
    """

    def __init__(self, min_interval_s: float = 0.4, min_percent_delta: int = 5):
        self.min_interval_s = float(min_interval_s)
        self.min_percent_delta = int(min_percent_delta)
        self.closed = False
        self.last_stage: str | None = None
        self.last_percent: int | None = None
        self.last_done: int | None = None
        self.last_emitted_at: float = 0.0
        self.prompt_total: int = 0
        self.cached_tokens: int = 0
        self.initial_cached: int | None = None
        self.prefill_total: int = 0
        self.high_water_percent: int = 0
        self.high_water_done: int = 0
        self.has_prefill: bool = False
        self.pending_event: dict | None = None

    def reset_for_retry(self) -> None:
        """Reset cached-prefix assumptions before a cold retry (e.g. non-finite logits)
        while preserving the monotonic high-water percentage so the UI never regresses."""
        self.initial_cached = None
        self.cached_tokens = 0
        self.prompt_total = 0
        self.prefill_total = 0
        self.high_water_done = 0

    def mark_queued(self) -> bool:
        if self.closed or self.last_stage == "queued":
            return False
        self.pending_event = {
            "stage": "queued",
            "prefill_done": 0,
            "prefill_total": 0,
            "cached_tokens": 0,
            "percent": 0,
        }
        self.last_stage = "queued"
        self.last_percent = None
        self.last_done = None
        self.last_emitted_at = time.monotonic()
        return True

    def mark_prefilling_unknown(self) -> bool:
        """Transition into prefilling without locking initial_cached or fabricating a percent
        (e.g. coalesced co-read or slot_read before a RESUME/PP count is available)."""
        if self.closed or self.last_stage == "prefilling":
            return False
        self.pending_event = {
            "stage": "prefilling",
            "prefill_done": 0,
            "prefill_total": 0,
            "cached_tokens": 0,
            "percent": 0,
        }
        self.last_stage = "prefilling"
        self.last_emitted_at = time.monotonic()
        return True

    def mark_resume(self, reused: int, total: int) -> bool:
        if self.closed:
            return False
        total = max(0, int(total))
        reused = max(0, min(int(reused), total))
        self.prompt_total = total
        if self.initial_cached is None:
            self.initial_cached = reused
            self.cached_tokens = reused
        else:
            self.cached_tokens = min(self.initial_cached, total)
        cached = self.cached_tokens
        prefill_total = max(0, total - cached)
        if prefill_total <= PP_DONE_TAIL:
            return False
        prefill_done = max(0, min(reused - cached, prefill_total))
        percent = min(99, max(0, int((prefill_done * 100) // prefill_total)))
        if self.has_prefill and percent < self.high_water_percent:
            percent = self.high_water_percent
        if self.has_prefill:
            if prefill_total == self.prefill_total:
                prefill_done = max(prefill_done, self.high_water_done)
            else:
                prefill_done = max(prefill_done, (percent * prefill_total) // 100)
            prefill_done = min(prefill_done, prefill_total)
        stage_changed = self.last_stage != "prefilling"
        if (
            not stage_changed
            and self.last_percent is not None
            and percent == self.last_percent
            and prefill_done <= (self.last_done or 0)
        ):
            self.prefill_total = prefill_total
            self.high_water_percent = max(self.high_water_percent, percent)
            self.high_water_done = max(self.high_water_done, prefill_done)
            self.has_prefill = True
            return False
        self.pending_event = {
            "stage": "prefilling",
            "prefill_done": prefill_done,
            "prefill_total": prefill_total,
            "cached_tokens": cached,
            "percent": percent,
        }
        self.last_stage = "prefilling"
        self.last_percent = percent
        self.last_done = prefill_done
        self.prefill_total = prefill_total
        self.high_water_percent = max(self.high_water_percent, percent)
        self.high_water_done = prefill_done
        self.has_prefill = True
        self.last_emitted_at = time.monotonic()
        return True

    def mark_prefill(self, read: int, total: int) -> bool:
        if self.closed:
            return False
        total = max(0, int(total))
        read = max(0, min(int(read), total))
        if total <= 0:
            return False
        cached = min(self.cached_tokens, total)
        prefill_total = max(0, total - cached)
        if prefill_total <= 0 or total - read <= PP_DONE_TAIL:
            return False
        prefill_done = max(0, min(read - cached, prefill_total))
        percent = min(99, max(0, int((prefill_done * 100) // prefill_total)))
        if self.has_prefill and percent < self.high_water_percent:
            percent = self.high_water_percent
        if self.has_prefill:
            if prefill_total == self.prefill_total:
                prefill_done = max(prefill_done, self.high_water_done)
            else:
                prefill_done = max(prefill_done, (percent * prefill_total) // 100)
            prefill_done = min(prefill_done, prefill_total)
        now = time.monotonic()
        stage_changed = self.last_stage != "prefilling"
        pct_delta = abs(percent - self.last_percent) if self.last_percent is not None else 100
        elapsed = now - self.last_emitted_at
        if not (
            stage_changed
            or pct_delta >= self.min_percent_delta
            or (elapsed >= self.min_interval_s and (percent != self.last_percent or prefill_done != self.last_done))
        ):
            self.prefill_total = prefill_total
            self.high_water_percent = max(self.high_water_percent, percent)
            self.high_water_done = max(self.high_water_done, prefill_done)
            self.has_prefill = True
            return False
        self.pending_event = {
            "stage": "prefilling",
            "prefill_done": prefill_done,
            "prefill_total": prefill_total,
            "cached_tokens": cached,
            "percent": percent,
        }
        self.last_stage = "prefilling"
        self.last_percent = percent
        self.last_done = prefill_done
        self.prefill_total = prefill_total
        self.high_water_percent = max(self.high_water_percent, percent)
        self.high_water_done = prefill_done
        self.has_prefill = True
        self.last_emitted_at = now
        return True

    def close(self) -> None:
        self.closed = True
        self.pending_event = None

    def take_pending(self) -> dict | None:
        ev = self.pending_event
        self.pending_event = None
        return ev


class ConvCacheLog:
    """#596: the engine's conversation cache as its log tells it (the engine writes "strata serve: conversation
    cache: parked N tokens ...; parked=P bytes=B evictions=E" and "restored N tokens ...; parked=P bytes=B" to stderr,
    which is the log): read on from where it was last read, from the start of the engine's current run."""
    # #879: these two completed recovery messages follow ConversationCache::clear(), which removes every parked
    # entry and its retained K/V.  Keep history counters: the clear is not a cache park or restore event.
    CLEARED = re.compile(
        r"strata serve: after non-finite logits \(#879\): (?:the restored session replaces the live one; dropped \d+ parked "
        r"conversations?|dropped the live session, \d+ checkpoints?, \d+ parked conversations? and \d+ idle slots? "
        r"\(\d+ running slots? not kept after their reply\); reading this prompt from token 0)$")
    EVENT = re.compile(r"conversation cache: (parked|skipped|restored) (\d+) tokens.*?parked=(\d+) bytes=(\d+)"
                       r"(?: evictions=(\d+))?(?: disk_files=(\d+) disk_bytes=(\d+))?")
    DROPPED = re.compile(r"conversation cache: dropped \d+ superseded .*?parked=(\d+)")
    # #6081: a park the cache refused, by reason (the engine's "skip parking (...)" / "allocation failed" lines; a
    # "skipped N tokens" line is put()'s refusal).  The first match names the reason; any other text is the size
    # estimate's own error ("estimate").
    SKIP = re.compile(r"conversation cache: (?:skip parking \((.*)\)|allocation failed; skip parking)")
    REASONS = (("gave no memory back", "ram_no_progress"), ("physical RAM admission", "ram_floor"),
               ("RAM floor after capture", "ram_after_capture"), ("exceeds available budget", "budget"),
               ("below the", "short"), ("stage CUDA", "estimate"))
    SP_CAPTURED = re.compile(  # a BasinKV paged-pool capture says "(CoW, N MiB)"
        r"shared prefix cache: captured (\d+) tokens \((?:CoW,\s*)?(\d+) MiB\); slots=(\d+) bytes=(\d+) MiB")
    SP_INDEXED = re.compile(r"shared prefix cache: indexed (\d+) persisted prefix")
    SP_SAVED = re.compile(r"shared prefix cache: saved (\d+) tokens to disk")
    SP_LOADED = re.compile(r"shared prefix cache: loaded (\d+) tokens from disk")
    SP_CLEARED = re.compile(
        r"shared prefix cache: cleared (\d+) entries(?:, dehydrated (\d+) disk-backed entries)? \((\d+) MiB\)")
    SP_SKIPPED = re.compile(r"shared prefix cache: skipped disk (?:save|reload)")
    READ_MAX = 1 << 20                                  # at most the last MiB of new lines per read

    def __init__(self):
        self.key, self.pos = None, 0
        self.lock = threading.Lock()                    # polls come from several request / monitor threads at once
        self.reset()

    def reset(self):
        self.state = {
            "parked": 0, "bytes": 0, "evictions": 0, "parks": 0, "restores": 0, "last_event": None,
            "last_tokens": None, "last_at": None, "refused": {}, "refused_total": 0, "last_refused": None,
            "disk_files": 0, "disk_bytes": 0, "disk_parks": 0, "disk_restores": 0,
            "shared_prefix": {
                "captured": 0, "indexed": 0, "disk_saves": 0, "disk_loads": 0, "disk_skips": 0,
                "cleared": 0, "dehydrated": 0, "slots": 0, "bytes_mib": 0, "last_event": None, "last_tokens": None,
            },
        }

    def poll(self, path, start) -> dict:
        """The state after the log's new lines; `start` is where the engine's current run began in it.  One poll at a
        time: a second one moved `pos` between the size check and the seek and raised ValueError (negative seek)."""
        with self.lock:
            st = self._poll(path, start)
            st["refused"] = dict(st["refused"])         # a copy: the caller's view does not move with later polls
            st["shared_prefix"] = dict(st["shared_prefix"])
            return st

    def _refused(self, reason: str) -> None:
        st = self.state
        st["refused"][reason] = st["refused"].get(reason, 0) + 1
        st["refused_total"] += 1
        st["last_refused"] = reason

    def _poll(self, path, start) -> dict:
        if not path or start is None:
            return dict(self.state)
        if self.key != (path, start):                   # another start of the engine: its cache starts empty
            self.key, self.pos = (path, start), start
            self.reset()
        try:
            size = os.path.getsize(path)
            if size < self.pos:                         # the log was emptied or replaced
                self.pos = 0
            if size - self.pos > self.READ_MAX:
                self.pos = size - self.READ_MAX
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return dict(self.state)
        end = data.rfind(b"\n") + 1                     # whole lines only: the rest is read next time
        self.pos += end
        now = time.time()
        for line in data[:end].decode("utf-8", "replace").splitlines():
            if "shared prefix cache:" in line:
                sp = self.state["shared_prefix"]
                m = self.SP_CAPTURED.search(line)
                if m:
                    sp["captured"] += 1
                    sp["slots"], sp["bytes_mib"] = int(m.group(3)), int(m.group(4))
                    sp["last_event"], sp["last_tokens"] = "captured", int(m.group(1))
                    continue
                m = self.SP_INDEXED.search(line)
                if m:
                    cnt = int(m.group(1))
                    sp["indexed"] += cnt
                    sp["slots"] = max(sp["slots"], cnt)
                    sp["last_event"] = "indexed"
                    continue
                m = self.SP_SAVED.search(line)
                if m:
                    sp["disk_saves"] += 1
                    sp["last_event"], sp["last_tokens"] = "saved", int(m.group(1))
                    continue
                m = self.SP_LOADED.search(line)
                if m:
                    sp["disk_loads"] += 1
                    sp["last_event"], sp["last_tokens"] = "loaded", int(m.group(1))
                    continue
                m = self.SP_CLEARED.search(line)
                if m:
                    cleared = int(m.group(1))
                    dehydrated = int(m.group(2) or 0)
                    sp["cleared"] += cleared
                    sp["dehydrated"] += dehydrated
                    sp["bytes_mib"] = 0
                    sp["slots"] = max(0, sp["slots"] - cleared)
                    sp["last_event"] = "dehydrated" if dehydrated else "cleared"
                    continue
                if self.SP_SKIPPED.search(line):
                    sp["disk_skips"] += 1
                    sp["last_event"] = "skipped"
                continue
            if "conversation cache:" not in line:
                if self.CLEARED.fullmatch(line):
                    self.state["parked"] = self.state["bytes"] = 0
                continue
            m = self.EVENT.search(line)
            if m:
                st = self.state
                st["parked"], st["bytes"] = int(m.group(3)), int(m.group(4))
                if m.group(5) is not None:
                    st["evictions"] = int(m.group(5))
                if m.group(6) is not None:
                    st["disk_files"], st["disk_bytes"] = int(m.group(6)), int(m.group(7))
                is_disk = "(disk" in line
                if m.group(1) != "skipped":
                    st["parks" if m.group(1) == "parked" else "restores"] += 1
                    if is_disk:
                        st["disk_parks" if m.group(1) == "parked" else "disk_restores"] += 1
                    st["last_event"], st["last_tokens"], st["last_at"] = m.group(1), int(m.group(2)), now
                else:
                    self._refused("put")
                continue
            m = self.DROPPED.search(line)
            if m:
                self.state["parked"] = int(m.group(1))
                continue
            m = self.SKIP.search(line)
            if m:
                text = m.group(1)
                if text is None:
                    self._refused("alloc")
                else:
                    self._refused(next((r for k, r in self.REASONS if k in text), "estimate" if text else "other"))
        return dict(self.state)


def diagnose_bottleneck(live: dict, hardware: dict, engine: dict) -> dict:
    """Deterministic single-line bottleneck diagnosis for GET /metrics and GET /status.

    Precedence: unloaded -> swap_pressure -> queue_wait -> idle -> ssd_cold_experts -> cold_prefill -> healthy."""
    live = live if isinstance(live, dict) else {}
    hardware = hardware if isinstance(hardware, dict) else {}
    engine = engine if isinstance(engine, dict) else {}

    def num(v) -> float | None:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        f = float(v)
        return f if math.isfinite(f) else None

    def nonneg_int(v) -> int:
        n = num(v)
        return max(0, int(n)) if n is not None else 0

    state = str(live.get("state") or "")
    active = state in ("reading", "generating")

    swap_used = num(hardware.get("swap_used"))
    swap_gib = swap_used / (1024 ** 3) if swap_used is not None and swap_used >= 0 else None

    ram_used = num(hardware.get("ram_used"))
    ram_total = num(hardware.get("ram_total"))
    ram_pct = (100.0 * ram_used / ram_total) if (ram_used is not None and ram_total is not None
                                                 and ram_used > 0 and ram_total > 0) else None

    pressure_raw = hardware.get("memory_pressure")
    pressure = pressure_raw if pressure_raw in ("normal", "warn", "critical") else None

    disk_read = num(hardware.get("disk_read_mb"))
    if disk_read is not None and disk_read < 0:
        disk_read = None

    gpu_util = num(hardware.get("gpu_util"))
    if gpu_util is not None and gpu_util < 0:
        gpu_util = None

    queued_only = nonneg_int(live.get("queued"))
    waiting_only = nonneg_int(live.get("waiting"))
    queued = queued_only + waiting_only

    tok_s = num(live.get("tok_s"))
    if tok_s is not None and tok_s < 0:
        tok_s = None

    prefill_tok_s = num(live.get("prefill_tok_s_mean"))
    if prefill_tok_s is not None and prefill_tok_s < 0:
        prefill_tok_s = None

    pt = nonneg_int(live.get("prompt_total"))
    prompt_total = pt if pt > 0 else nonneg_int(live.get("prompt_tokens"))
    prompt_read = nonneg_int(live.get("prompt_read"))
    reused = nonneg_int(live.get("reused"))

    details = {
        "swap_gib": round(swap_gib, 2) if swap_gib is not None else None,
        "ram_pct": round(ram_pct, 1) if ram_pct is not None else None,
        "memory_pressure": pressure,
        "disk_read_mb": round(disk_read, 1) if disk_read is not None else None,
        "gpu_util": round(gpu_util, 1) if gpu_util is not None else None,
        "tok_s": round(tok_s, 1) if tok_s is not None else None,
        "prefill_tok_s": round(prefill_tok_s, 1) if prefill_tok_s is not None else None,
        "prompt_read": prompt_read,
        "prompt_total": prompt_total,
        "reused": reused,
        "queued": queued,
    }

    if state == "unloaded":
        return {"code": "unloaded", "severity": "ok",
                "summary": "Engine is unloaded; the next request will load the model.",
                "details": details}

    critical_pressure = (pressure == "critical") or (
        swap_gib is not None and swap_gib >= 4.0 and ram_pct is not None and ram_pct >= 85.0
    )
    warn_pressure = (pressure == "warn") or (
        swap_gib is not None and swap_gib >= 2.0 and (ram_pct is None or ram_pct >= 80.0)
    )
    if critical_pressure:
        severity = "critical" if active else "warn"
        parts = []
        if swap_gib is not None:
            parts.append(f"{swap_gib:.1f} GB swap")
        if ram_pct is not None:
            parts.append(f"{ram_pct:.0f}% RAM")
        if pressure == "critical":
            parts.append("critical OS pressure")
        cause = ", ".join(parts) or "critical memory pressure"
        return {"code": "swap_pressure", "severity": severity,
                "summary": f"Severe memory pressure ({cause}); close memory-heavy apps or lower concurrency.",
                "details": details}
    if warn_pressure and (active or pressure == "warn"):
        severity = "warn"
        if active and ((disk_read is not None and disk_read >= 100.0)
                       or (state == "generating" and tok_s is not None and tok_s < 6.0)):
            severity = "critical"
        parts = []
        if swap_gib is not None:
            parts.append(f"{swap_gib:.1f} GB swap")
        if ram_pct is not None:
            parts.append(f"{ram_pct:.0f}% RAM")
        if pressure == "warn":
            parts.append("warn OS pressure")
        cause = ", ".join(parts) or "elevated memory pressure"
        if severity == "critical":
            summary = f"Memory pressure slowing inference ({cause}); close memory-heavy apps or lower concurrency."
        else:
            summary = f"Elevated memory pressure ({cause}); close memory-heavy apps or lower concurrency if speed drops."
        return {"code": "swap_pressure", "severity": severity, "summary": summary, "details": details}

    parallel = max(1, nonneg_int(live.get("parallel")) or 1)
    if queued > 0 and (state == "idle" or waiting_only > 0 or queued >= parallel):
        if waiting_only > 0 and queued_only > 0:
            summary = f"{queued} requests queued ({waiting_only} waiting for a slot)."
        elif waiting_only > 0:
            summary = f"{waiting_only} {'request' if waiting_only == 1 else 'requests'} waiting for a free slot."
        else:
            summary = f"{queued} {'request' if queued == 1 else 'requests'} queued behind active work."
        return {"code": "queue_wait", "severity": "warn", "summary": summary, "details": details}

    if not active:
        return {"code": "idle", "severity": "ok", "summary": "Engine idle and ready.", "details": details}

    if (disk_read is not None and disk_read >= 150.0
            and (gpu_util is None or gpu_util < 65.0)
            and ((state == "generating" and tok_s is not None and tok_s < 10.0)
                 or (state == "reading" and prefill_tok_s is not None and prefill_tok_s < 40.0))):
        gpu_part = f", GPU {gpu_util:.0f}%" if gpu_util is not None else ""
        return {"code": "ssd_cold_experts", "severity": "warn",
                "summary": f"Cold experts streaming from SSD (disk read {disk_read:.0f} MB/s{gpu_part}); warming cache will speed up replies.",
                "details": details}

    if (state == "reading" and prompt_total >= 4096
            and (prompt_total - reused) >= 4096
            and reused < prompt_total * 0.5):
        cached_pct = int(round(100.0 * reused / prompt_total)) if prompt_total > 0 else 0
        return {"code": "cold_prefill", "severity": "warn",
                "summary": f"Cold prefill ({prompt_read:,} / {prompt_total:,} tokens, {cached_pct}% cached); prefix cache will be reused on follow-up turns.",
                "details": details}

    if state == "generating" and tok_s is not None:
        speed_part = f"Generating at {tok_s:.1f} tok/s"
    elif state == "reading" and prefill_tok_s is not None:
        speed_part = f"Reading prompt at {prefill_tok_s:.0f} tok/s"
    elif state == "reading":
        speed_part = "Reading prompt"
    else:
        speed_part = "Generating"
    gpu_part = f" · GPU {gpu_util:.0f}%" if gpu_util is not None else ""
    return {"code": "healthy", "severity": "ok", "summary": f"{speed_part}{gpu_part}.", "details": details}


def prompt_progress(svc: Any):
    """The last PP line as llama.cpp's `prompt_progress`, so a client written for llama.cpp reads both servers: the
    same four fields, `time_ms` elapsed since prompt reading started, and `processed` counting from token 0 so that a
    client takes the reused prefix out with `cache` (llama.cpp's rule: the timed progress is
    `(processed-cache)/(total-cache)`).  None when there is nothing to say: no PP yet, or the line that says the prompt
    is read.  An engine too old to print RESUME gives `cache` 0, which only makes a reused prefix count as work."""
    engine = svc.engine
    if getattr(engine, "batch", 0):      # --batch: the engine's progress is one global line, not this request's
        return None
    progress = getattr(engine, "progress", None)
    if not progress:
        return None
    read, total = progress
    if total <= 0 or total - read <= PP_DONE_TAIL:
        return None
    return {"total": int(total), "cache": int(getattr(engine, "reused", 0) or 0), "processed": int(read),
            "time_ms": int(getattr(engine, "progress_ms", 0) or 0)}

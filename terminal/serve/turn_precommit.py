"""Opt-in reading-interval proactive turn precommit (#706).

After an assistant reply finishes cleanly, waits a short debounce interval and,
while the engine is idle, submits a non-blocking `prefill_only` (+ `commit_end=1`)
pass over the canonical post-turn conversation prefix so the generated reply's
KV/recurrent state is checkpointed before the next turn arrives or another room
parks this conversation.

Strictly opt-in (`default_state: False`): when disabled, no worker thread is
spawned and no request metadata is captured.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import inspect
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Mapping, Sequence

try:
    from .server_parts.base import EXTRA_MARKS_KEY, PREFIX_AT_KEY
except ImportError:
    from server_parts.base import EXTRA_MARKS_KEY, PREFIX_AT_KEY


_ENV_TRUE = frozenset(("1", "true", "yes", "on"))


@dataclass(frozen=True)
class TurnPrecommitConfig:
    enabled: bool = False
    debounce_s: float = 0.15
    min_ctx_slack: int = 64


@dataclass(frozen=True)
class PrecommitContext:
    prompt_ids_digest: bytes
    prompt_len: int
    messages: tuple[dict, ...]
    tools: list[dict] | None
    kwargs: dict
    cvec: int | None = None
    has_images: bool = False
    extra_marks: tuple[int, ...] = ()


def parse_proactive_turn_precommit(
    cfg: Mapping[str, object],
    over: Mapping[str, object],
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Resolve `proactive_turn_precommit` with strict boolean validation.

    Precedence: CLI override (`over`) > config JSON (`cfg`) >
    `STRATA_PROACTIVE_TURN_PRECOMMIT` env var > default `False`.
    """
    if "proactive_turn_precommit" in over and over["proactive_turn_precommit"] is not None:
        raw_over = over["proactive_turn_precommit"]
        if not isinstance(raw_over, bool):
            raise ValueError(f'"proactive_turn_precommit" must be true or false, not {raw_over!r}')
        return raw_over
    if "proactive_turn_precommit" in cfg:
        raw_cfg = cfg["proactive_turn_precommit"]
        if not isinstance(raw_cfg, bool):
            raise ValueError(f'"proactive_turn_precommit" must be true or false, not {raw_cfg!r}')
        return raw_cfg
    env_map = os.environ if environ is None else environ
    raw_env = env_map.get("STRATA_PROACTIVE_TURN_PRECOMMIT")
    if raw_env is not None:
        return str(raw_env).strip().lower() in _ENV_TRUE
    return False


def add_proactive_turn_precommit_arg(ap: argparse.ArgumentParser) -> None:
    """Add opt-in `--(no-)proactive-turn-precommit` CLI flags (#706, default off)."""
    ap.add_argument(
        "--proactive-turn-precommit",
        dest="proactive_turn_precommit",
        action="store_true",
        default=None,
        help="opt-in (#706, off by default): during the idle reading interval after a reply ends, "
             "proactively prefill and checkpoint the completed assistant turn so the next turn "
             "avoids re-reading the reply (also \"proactive_turn_precommit\": true in the config "
             "or $STRATA_PROACTIVE_TURN_PRECOMMIT=1)",
    )
    ap.add_argument(
        "--no-proactive-turn-precommit",
        dest="proactive_turn_precommit",
        action="store_false",
        help="disable proactive turn precommit even when enabled in the config or environment",
    )


def _lcp_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def build_precommit_token_ids(
    svc,
    ctx: PrecommitContext,
    prompt_ids: Sequence[int],
    assistant_text: str,
    assistant_reasoning: str,
    tool_calls: Sequence[object],
    *,
    min_ctx_slack: int = 64,
) -> tuple[list[int] | None, str]:
    """Render and slice canonical post-turn token IDs ending right before the next turn opener.

    Returns `(warm_ids, "")` on success or `(None, reason)` where `reason` is one of
    `"empty"`, `"unsupported"`, `"ambiguous"`, `"context_full"`, `"diverged"`.
    """
    if ctx.has_images:
        return None, "ambiguous"
    if not assistant_text and not assistant_reasoning and not tool_calls:
        return None, "empty"
    if getattr(svc, "hy4", False) or getattr(getattr(svc, "engine", None), "split_engine", False):
        return None, "unsupported"
    turn_ids = getattr(svc, "turn_ids", None)
    if not turn_ids:
        return None, "unsupported"

    assistant_msg: dict = {"role": "assistant", "content": assistant_text or ""}
    if assistant_reasoning:
        assistant_msg["reasoning_content"] = assistant_reasoning

    formatted_calls: list[dict] = []
    if tool_calls:
        for idx, call in enumerate(tool_calls):
            if isinstance(call, dict):
                fn = call.get("function") if isinstance(call.get("function"), dict) else call
                name = fn.get("name")
                args = fn.get("arguments")
                cid = call.get("id")
            else:
                name = getattr(call, "name", None)
                args = getattr(call, "arguments", None)
                cid = getattr(call, "id", None)
            if not isinstance(name, str) or not name or not isinstance(args, dict):
                return None, "ambiguous"
            cid_str = str(cid) if cid else f"call_precommit_{idx}"
            formatted_calls.append({
                "id": cid_str,
                "type": "function",
                "function": {"name": name, "arguments": dict(args)},
            })
        assistant_msg["tool_calls"] = formatted_calls

    prompt_turn_pos = next((i for i in range(len(prompt_ids) - 1, 0, -1) if prompt_ids[i] in turn_ids), 0)
    effort_tail = tuple(
        getattr(svc, "_effort_tail_ids", ())
        or getattr(getattr(svc, "engine", None), "effort_tail_ids", ())
        or ()
    )
    if prompt_turn_pos > 0 and effort_tail:
        prev_pos = next((i for i in range(prompt_turn_pos - 1, 0, -1) if prompt_ids[i] in turn_ids), None)
        n_tail = len(effort_tail)
        if (
            prev_pos is not None
            and prev_pos + 1 + n_tail <= len(prompt_ids)
            and tuple(prompt_ids[prev_pos + 1:prev_pos + 1 + n_tail]) == effort_tail
        ):
            prompt_turn_pos = prev_pos

    eff_preserve_fn = getattr(svc, "_effective_preserve_thinking", None)
    eff_preserve = bool(eff_preserve_fn(ctx.kwargs)) if callable(eff_preserve_fn) else bool(
        ctx.kwargs.get("preserve_thinking", getattr(svc, "preserve_thinking", False))
    )
    keeps_thinking = bool(formatted_calls) or eff_preserve
    no_agp_kw = {**ctx.kwargs, "add_generation_prompt": False}

    # Distinct leading characters guarantee Branch B's two sentinel renders diverge immediately
    # at the sentinel body even on byte-level tokenizers.
    sentinel_a = f"A{uuid.uuid4().hex}_strata_precommit"
    if formatted_calls:
        sentinel_msg_a = {
            "role": "tool",
            "tool_call_id": formatted_calls[0]["id"],
            "content": sentinel_a,
        }
    else:
        sentinel_msg_a = {"role": "user", "content": sentinel_a}
    before_window = max(32, len(sentinel_a) + 16)

    if keeps_thinking:
        try:
            without_sentinel = svc.encode_prompt(
                list(ctx.messages) + [assistant_msg],
                ctx.tools,
                no_agp_kw,
                store=False,
            )
            full_a = svc.encode_prompt(
                list(ctx.messages) + [assistant_msg, sentinel_msg_a],
                ctx.tools,
                no_agp_kw,
                store=False,
            )
        except Exception:  # noqa: BLE001 - template/tokenizer failure skips precommit safely
            return None, "ambiguous"

        lcp_ws = _lcp_len(without_sentinel, full_a)
        if lcp_ws <= prompt_turn_pos or lcp_ws < len(without_sentinel) - 4:
            return None, "ambiguous"
        try:
            if sentinel_a in svc.tok.decode(full_a[max(0, lcp_ws - before_window):lcp_ws]):
                return None, "ambiguous"
        except Exception:  # noqa: BLE001 - decode failure skips precommit safely
            return None, "ambiguous"
        warm_ids = list(full_a[:lcp_ws])
    else:
        sentinel_b = f"B{uuid.uuid4().hex}_strata_precommit"
        sentinel_msg_b = {"role": "user", "content": sentinel_b}
        try:
            base_no_agp = svc.encode_prompt(
                list(ctx.messages),
                ctx.tools,
                no_agp_kw,
                store=False,
            )
            full_a = svc.encode_prompt(
                list(ctx.messages) + [assistant_msg, sentinel_msg_a],
                ctx.tools,
                no_agp_kw,
                store=False,
            )
            full_b = svc.encode_prompt(
                list(ctx.messages) + [assistant_msg, sentinel_msg_b],
                ctx.tools,
                no_agp_kw,
                store=False,
            )
        except Exception:  # noqa: BLE001 - template/tokenizer failure skips precommit safely
            return None, "ambiguous"

        lcp_ab = _lcp_len(full_a, full_b)
        cut_idx = -1
        try:
            start_idx = min(lcp_ab, len(full_a) - 1)
            for idx in range(start_idx, 0, -1):
                if full_a[idx] in turn_ids:
                    if sentinel_a in svc.tok.decode(full_a[idx:]):
                        if sentinel_a in svc.tok.decode(full_a[max(0, idx - before_window):idx]):
                            return None, "ambiguous"
                        cut_idx = idx
                        break
        except Exception:  # noqa: BLE001 - decode failure skips precommit safely
            return None, "ambiguous"

        if cut_idx < 1 or (lcp_ab - cut_idx) > 16 or cut_idx <= _lcp_len(base_no_agp, full_a):
            return None, "ambiguous"
        warm_ids = list(full_a[:cut_idx])

    if not warm_ids or warm_ids[-1] in turn_ids:
        return None, "ambiguous"

    max_ctx = int(getattr(getattr(svc, "engine", None), "max_context", 0) or 0)
    if max_ctx > 0 and len(warm_ids) >= max_ctx - min_ctx_slack:
        return None, "context_full"

    lcp = _lcp_len(warm_ids, prompt_ids)
    if keeps_thinking and (lcp < max(1, prompt_turn_pos) or len(warm_ids) <= prompt_turn_pos):
        return None, "diverged"
    if not keeps_thinking and lcp < 1:
        return None, "diverged"
    return warm_ids, ""


class _PreemptCancel:
    """Fast-poll cancel token (`_fast_poll = True`) combining job cancel, `pin_preempt`, waiting switch, and draining."""

    _fast_poll = True

    def __init__(
        self,
        job_cancel: threading.Event,
        pin_preempt: threading.Event | None,
        gate=None,
        svc=None,
    ) -> None:
        self._job_cancel = job_cancel
        self._pin_preempt = pin_preempt
        self._gate = gate
        self._svc = svc
        self.preempt_seen = False

    def is_set(self) -> bool:
        if (
            self._job_cancel.is_set()
            or (self._pin_preempt is not None and self._pin_preempt.is_set())
            or (self._gate is not None and getattr(self._gate, "has_waiting_switch", False))
            or (self._svc is not None and bool(getattr(self._svc, "draining", False)))
        ):
            self.preempt_seen = True
            return True
        return False


class ServiceTurnPrecommitBackend:
    """Non-blocking adapter executing proactive turn precommit on a `Service` without mutating user metrics."""

    def __init__(self, svc) -> None:
        self._svc = svc

    @staticmethod
    def _generate_accepts(svc, *names: str) -> bool:
        accepts = getattr(svc, "_engine_generate_accepts", None)
        if callable(accepts):
            return bool(accepts(*names))
        gen = getattr(getattr(svc, "engine", None), "generate", None)
        if gen is None:
            return False
        try:
            params = inspect.signature(gen).parameters
        except (TypeError, ValueError):
            return False
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return True
        return all(
            n in params and params[n].kind is not inspect.Parameter.POSITIONAL_ONLY
            for n in names
        )

    @staticmethod
    def _batch_slots_busy(eng) -> bool:
        slot_cv = getattr(eng, "slot_cv", None)
        if slot_cv is not None:
            with slot_cv:
                busy = getattr(eng, "slot_busy", ())
                return any(busy.values()) if isinstance(busy, dict) else any(busy)
        busy = getattr(eng, "slot_busy", ())
        return any(busy.values()) if isinstance(busy, dict) else any(busy)

    def is_idle(self) -> bool:
        svc = self._svc
        if getattr(svc, "draining", False):
            return False
        gate = getattr(svc, "gate", None)
        if gate is not None and getattr(gate, "has_waiting_switch", False):
            return False
        lock = getattr(svc, "status_lock", None)
        if lock is not None:
            with lock:
                if getattr(svc, "_vision_quiescing", False):
                    return False
                if getattr(svc, "real_requests_pending", 0) > 0:
                    return False
                status = getattr(svc, "status", None)
                if isinstance(status, dict) and (status.get("busy") or status.get("queued")):
                    return False
                if getattr(svc, "live_reqs", None):
                    return False
        pin_preempt = getattr(svc, "pin_preempt", None)
        if pin_preempt is not None and pin_preempt.is_set():
            return False
        eng = getattr(svc, "engine", None)
        if eng is None or getattr(eng, "starting", False):
            return False
        loaded_fn = getattr(svc, "loaded", None)
        if callable(loaded_fn) and not loaded_fn():
            return False
        return True

    def build_tokens(
        self,
        ctx: PrecommitContext,
        prompt_ids: Sequence[int],
        assistant_text: str,
        assistant_reasoning: str,
        tool_calls: Sequence[object],
        min_ctx_slack: int,
    ) -> tuple[list[int] | None, str]:
        return build_precommit_token_ids(
            self._svc,
            ctx,
            prompt_ids,
            assistant_text,
            assistant_reasoning,
            tool_calls,
            min_ctx_slack=min_ctx_slack,
        )

    def execute_precommit(
        self,
        warm_ids: list[int],
        ctx: PrecommitContext,
        job_cancel: threading.Event,
    ) -> str:
        svc = self._svc
        if job_cancel.is_set():
            return "preempted"
        if not self._generate_accepts(svc, "prefill_only"):
            return "skipped_unsupported"
        if not self.is_idle():
            return "skipped_busy"

        can_commit_end = self._generate_accepts(svc, "commit_end")
        with contextlib.ExitStack() as stack:
            pin_lock = getattr(svc, "_pin_lock", None)
            if pin_lock is not None:
                if not pin_lock.acquire(blocking=False):
                    return "skipped_busy"
                stack.callback(pin_lock.release)

            if job_cancel.is_set():
                return "preempted"
            if not self.is_idle():
                return "skipped_busy"

            fifo = getattr(svc, "fifo", None)
            if fifo is not None:
                if not fifo.acquire(blocking=False):
                    return "skipped_busy"
                stack.callback(fifo.release)

            if job_cancel.is_set():
                return "preempted"
            if not self.is_idle():
                return "skipped_busy"

            eng = svc.engine
            is_batch = bool(getattr(eng, "batch", 0))
            ctl = getattr(eng, "ctl", None) if is_batch else None
            if ctl is not None:
                if not ctl.acquire(blocking=False):
                    return "skipped_busy"
                stack.callback(ctl.release)
                eng._ctl_held = True

                def _clear_ctl_held(e=eng) -> None:
                    e._ctl_held = False

                stack.callback(_clear_ctl_held)
                if job_cancel.is_set():
                    return "preempted"
                if not self.is_idle():
                    return "skipped_busy"

            if is_batch and self._batch_slots_busy(eng):
                return "skipped_busy"

            sampling: dict = {}
            if ctx.cvec is not None:
                sampling["cvec"] = bool(ctx.cvec)
            eng_info = getattr(eng, "info", None)
            if (isinstance(eng_info, dict)
                    and eng_info.get("prefix_at") == 1
                    and int(eng_info.get("shared_prefix_mib") or 0) > 0
                    and getattr(eng, "hy4_engine", False) is not True):
                sys_end_fn = getattr(svc, "_system_turn_end", None)
                end = sys_end_fn(warm_ids) if callable(sys_end_fn) else None
                if end is not None and 256 <= end < len(warm_ids) - 1:
                    sampling[PREFIX_AT_KEY] = int(end)
            if (isinstance(eng_info, dict)
                    and eng_info.get("radix_prefix") == 1
                    and not getattr(eng, "split_engine", False)
                    and not getattr(eng, "hy4_engine", False)
                    and ctx.extra_marks):
                prefix_val = sampling.get(PREFIX_AT_KEY)
                valid_marks = [
                    p for p in ctx.extra_marks
                    if isinstance(p, int) and not isinstance(p, bool)
                    and 1 <= p < len(warm_ids) - 1
                    and p != prefix_val
                ]
                if valid_marks:
                    sampling[EXTRA_MARKS_KEY] = tuple(sorted(set(valid_marks))[-4:])
            gen_kw: dict = {"prefill_only": True}
            if can_commit_end:
                gen_kw["commit_end"] = True

            cancel = _PreemptCancel(
                job_cancel,
                getattr(svc, "pin_preempt", None),
                gate=getattr(svc, "gate", None),
                svc=svc,
            )
            gen = eng.generate(warm_ids, 0, sampling, cancel, **gen_kw)
            was_preempted = False
            try:
                for _ in gen:
                    if cancel.is_set():
                        was_preempted = True
                        break
            finally:
                gen.close()

            last = dict(getattr(eng, "last", None) or {})
            finish = str(last.get("finish") or "")
            reused = int(last.get("reused") or 0)
            prompt_read = last.get("prompt_read")
            incomplete = prompt_read is not None and (reused + int(prompt_read) != len(warm_ids))
            if was_preempted or cancel.preempt_seen or job_cancel.is_set() or finish == "cancel" or incomplete:
                return "preempted"
            return "committed"


@dataclass
class _PrecommitJob:
    gen: int
    due_at: float
    ctx: PrecommitContext
    prompt_ids: list[int]
    assistant_text: str
    assistant_reasoning: str
    tool_calls: tuple[object, ...]


_SKIP_REASON_KEY = {
    "empty": "skipped_empty",
    "unsupported": "skipped_unsupported",
    "ambiguous": "skipped_ambiguous",
    "context_full": "skipped_context_full",
    "diverged": "skipped_diverged",
}


class TurnPrecommitScheduler:
    """Single-flight debounced background scheduler for proactive turn precommit.

    `_cond` is a strict leaf lock: it is never held while calling the backend,
    building tokens, or acquiring any service/engine lock.
    """

    def __init__(self, backend, cfg: TurnPrecommitConfig | None = None) -> None:
        self._backend = backend
        self._cfg = cfg or TurnPrecommitConfig()
        self._cond = threading.Condition()
        self._gen: int = 0
        self._pending: _PrecommitJob | None = None
        self._active_cancel: threading.Event | None = None
        self._worker_active: bool = False
        self._worker: threading.Thread | None = None
        self._shutdown: bool = False
        self._stats: dict[str, int] = {
            "scheduled": 0,
            "coalesced": 0,
            "committed": 0,
            "preempted": 0,
            "skipped_disabled": 0,
            "skipped_busy": 0,
            "skipped_empty": 0,
            "skipped_unsupported": 0,
            "skipped_ambiguous": 0,
            "skipped_context_full": 0,
            "skipped_diverged": 0,
            "errors": 0,
        }

    @property
    def enabled(self) -> bool:
        with self._cond:
            return bool(self._cfg.enabled and not self._shutdown)

    def set_enabled(self, value: bool) -> None:
        on = bool(value)
        with self._cond:
            if self._shutdown:
                self._cfg = dataclasses.replace(self._cfg, enabled=False)
                return
            self._cfg = dataclasses.replace(self._cfg, enabled=on)
            if not on:
                self._gen += 1
                if self._pending is not None:
                    self._pending = None
                    self._stats["preempted"] += 1
                if self._active_cancel is not None:
                    self._active_cancel.set()
                self._cond.notify_all()

    @property
    def config(self) -> TurnPrecommitConfig:
        with self._cond:
            return self._cfg

    def set_config(self, cfg: TurnPrecommitConfig) -> None:
        with self._cond:
            if self._shutdown:
                self._cfg = dataclasses.replace(cfg, enabled=False)
                return
            prev_on = self._cfg.enabled
            self._cfg = cfg
            if prev_on and not cfg.enabled:
                self._gen += 1
                if self._pending is not None:
                    self._pending = None
                    self._stats["preempted"] += 1
                if self._active_cancel is not None:
                    self._active_cancel.set()
                self._cond.notify_all()

    def on_request_start(self) -> int:
        with self._cond:
            self._gen += 1
            if self._pending is not None:
                self._pending = None
                self._stats["preempted"] += 1
            if self._active_cancel is not None:
                self._active_cancel.set()
            self._cond.notify_all()
            return self._gen

    def schedule(
        self,
        ctx: PrecommitContext,
        prompt_ids: Sequence[int],
        assistant_text: str,
        assistant_reasoning: str,
        tool_calls: Sequence[object] = (),
        *,
        expected_gen: int | None = None,
    ) -> bool:
        with self._cond:
            if not self._cfg.enabled or self._shutdown:
                self._stats["skipped_disabled"] += 1
                return False
            if expected_gen is not None and expected_gen != self._gen:
                self._stats["skipped_busy"] += 1
                return False
            if self._pending is not None:
                self._stats["coalesced"] += 1
            self._pending = _PrecommitJob(
                gen=self._gen,
                due_at=time.monotonic() + max(0.0, float(self._cfg.debounce_s)),
                ctx=ctx,
                prompt_ids=list(prompt_ids),
                assistant_text=assistant_text,
                assistant_reasoning=assistant_reasoning,
                tool_calls=tuple(tool_calls),
            )
            self._stats["scheduled"] += 1
            if not self._worker_active:
                t = threading.Thread(target=self._worker_loop, name="turn-precommit", daemon=True)
                self._worker_active = True
                self._worker = t
                t.start()
            self._cond.notify_all()
            return True

    def cancel_and_wait(self, timeout: float = 10.0) -> None:
        with self._cond:
            self._gen += 1
            if self._pending is not None:
                self._pending = None
                self._stats["preempted"] += 1
            if self._active_cancel is not None:
                self._active_cancel.set()
            worker = self._worker
            self._cond.notify_all()
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=timeout)

    def shutdown(self, timeout: float = 10.0) -> None:
        with self._cond:
            self._shutdown = True
            self._gen += 1
            if self._pending is not None:
                self._pending = None
                self._stats["preempted"] += 1
            if self._active_cancel is not None:
                self._active_cancel.set()
            worker = self._worker
            self._cond.notify_all()
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=timeout)

    def stats(self) -> dict:
        with self._cond:
            return {"enabled": bool(self._cfg.enabled and not self._shutdown), **self._stats}

    def _worker_loop(self) -> None:
        me = threading.current_thread()
        try:
            while True:
                with self._cond:
                    if self._shutdown or self._pending is None:
                        if self._worker is me:
                            self._worker_active = False
                        return
                    job = self._pending
                    wait_s = job.due_at - time.monotonic()
                    if wait_s > 0.0:
                        self._cond.wait(timeout=wait_s)
                        continue
                    self._pending = None
                    if job.gen != self._gen or not self._cfg.enabled or self._shutdown:
                        self._stats["preempted"] += 1
                        continue
                    job_cancel = threading.Event()
                    self._active_cancel = job_cancel
                    min_ctx_slack = int(self._cfg.min_ctx_slack)
                try:
                    self._run_job(job, job_cancel, min_ctx_slack)
                except Exception as exc:  # noqa: BLE001 - background precommit must never crash server
                    with self._cond:
                        self._stats["errors"] += 1
                    print(f"[strata] proactive turn precommit error ({type(exc).__name__}: {exc})", flush=True)
                finally:
                    with self._cond:
                        if self._active_cancel is job_cancel:
                            self._active_cancel = None
        finally:
            with self._cond:
                if self._worker is me:
                    self._worker_active = False

    def _run_job(self, job: _PrecommitJob, job_cancel: threading.Event, min_ctx_slack: int) -> None:
        if job_cancel.is_set():
            with self._cond:
                self._stats["preempted"] += 1
            return
        if not self._backend.is_idle():
            with self._cond:
                self._stats["skipped_busy"] += 1
            return

        warm_ids, reason = self._backend.build_tokens(
            job.ctx,
            job.prompt_ids,
            job.assistant_text,
            job.assistant_reasoning,
            job.tool_calls,
            min_ctx_slack,
        )
        if job_cancel.is_set():
            with self._cond:
                self._stats["preempted"] += 1
            return
        if warm_ids is None:
            key = _SKIP_REASON_KEY.get(reason, "skipped_ambiguous")
            with self._cond:
                self._stats[key] += 1
            return

        with self._cond:
            if job.gen != self._gen or not self._cfg.enabled or self._shutdown or job_cancel.is_set():
                self._stats["preempted"] += 1
                return

        outcome = self._backend.execute_precommit(warm_ids, job.ctx, job_cancel)
        with self._cond:
            if outcome in self._stats:
                self._stats[outcome] += 1
            else:
                self._stats["errors"] += 1

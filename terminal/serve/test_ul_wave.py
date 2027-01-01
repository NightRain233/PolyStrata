"""Unit and protocol tests for K=4 ultra-long prefill micro-wave batching (ul_wave=1).

Run with stdlib unittest (no pytest required):
    PYTHONPATH=terminal python3 -m unittest -v serve.test_ul_wave
"""
from __future__ import annotations

import os
import queue
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERM_DIR = Path(__file__).resolve().parents[1]
if str(TERM_DIR) not in sys.path:
    sys.path.insert(0, str(TERM_DIR))

from serve import server
from serve.server import (
    PRIORITY_BACKGROUND,
    PRIORITY_FOREGROUND,
    StrataEngine,
)
from serve.server_parts.ul_wave import (
    ul_wave_clear_slot_sig_locked,
    ul_wave_decide_stage_locked,
    ul_wave_set_slot_sig_locked,
    ul_wave_should_skip_co_wait_locked,
    ul_wave_staged_sig_locked,
    ul_wave_staged_sigs_locked,
)

# Self-contained fake binary-token batch engine speaking the exact ul_wave=1 / zero-admission-token BADM protocol.
FAKE_UL_WAVE_ENGINE = r'''import os, queue, struct, sys, threading, time

args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 4
ul_wave_info = "--ul-wave" in args
ul_drain = "--ul-drain" in args
co_auto_60 = "--co-auto-60" in args
stage_k = int(args[args.index("--stage-wave") + 1]) if "--stage-wave" in args else 1
hold_until_bstop = "--hold-until-bstop" in args
admit_delay_s = float(args[args.index("--admit-delay") + 1]) if "--admit-delay" in args else 0.0
step_delay_s = float(args[args.index("--step-delay") + 1]) if "--step-delay" in args else 0.01
log_path = args[args.index("--log") + 1] if "--log" in args else None
log = open(log_path, "a", encoding="utf-8") if log_path else None

def log_line(msg: str) -> None:
    if log is not None:
        log.write(msg + "\n")
        log.flush()

lines = queue.Queue()

def reader():
    fd = sys.stdin.fileno()
    buf = bytearray()
    def fill(need: int) -> bool:
        while len(buf) < need:
            chunk = os.read(fd, 65536)
            if not chunk:
                return False
            buf.extend(chunk)
        return True
    while True:
        nl = buf.find(b"\n")
        while nl < 0:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf.extend(chunk)
            nl = buf.find(b"\n")
        if nl >= 0:
            raw = bytes(buf[:nl + 1])
            del buf[:nl + 1]
        elif buf:
            raw = bytes(buf)
            buf.clear()
        else:
            break
        line = raw.rstrip(b"\r\n").decode("latin1")
        if line == "STOP":
            continue
        tok_count = 0
        repo_tok = -1
        if line.startswith(("GEN ", "BGEN ", "GENI ", "BGENI ", "BCO ")):
            sp = line.rfind(" ")
            if sp != -1 and line[sp + 1:].startswith("bin=") and line[sp + 5:].isdigit():
                tok_count = int(line[sp + 5:])
                need = tok_count * 4
                if not fill(need):
                    break
                if tok_count > 16384:
                    repo_tok = struct.unpack_from("<i", buf, 16384 * 4)[0]
                del buf[:need]
                line = line[:sp]
        lines.put((line, tok_count, repo_tok))
    lines.put((None, 0, -1))

threading.Thread(target=reader, daemon=True).start()

info_tail = " ul_wave=1" if ul_wave_info else ""
if co_auto_60:
    info_tail += (
        " co_read=1 co_wave=1 radix_prefix=1 shared_prefix_mib=64 prefix_at=1"
        " coalesce_shared_prefix_auto=1 coalesce_wait_wake_auto=1 coalesce_wait_ms_auto=60"
    )
print(
    f"INFO engine=0.1.66 batch_slots={slots} slot_cache=1 bin_tok=1 expert_slots=100 experts=100 all_cached=1{info_tail}",
    flush=True,
)
print("READY 262144 stop", flush=True)

staged = {}   # slot -> dict(max_new, t0, t1, bdone_ms)
active = {}   # slot -> dict(max_new, produced, toks, bdone_ms, stop)

def release_staged():
    for b in sorted(staged):
        st = staged.pop(b)
        print(f"BT {b} {st['t0']}", flush=True)
        active[b] = {
            "max_new": st["max_new"],
            "produced": 1,
            "toks": list(st["rest"]),
            "bdone_ms": st["bdone_ms"],
            "stop": False,
        }

def run_step():
    if not active:
        return
    if step_delay_s > 0:
        time.sleep(step_delay_s)
    for b in sorted(list(active)):
        sl = active[b]
        if sl["stop"]:
            print(f"BDONE {b} {sl['produced']} cancel {sl['bdone_ms']:.1f}", flush=True)
            del active[b]
            continue
        tok = sl["toks"].pop(0) if sl["toks"] else (40 + sl["produced"])
        sl["produced"] += 1
        print(f"BT {b} {tok}", flush=True)
        if sl["produced"] >= sl["max_new"]:
            print(f"BDONE {b} {sl['produced']} length {sl['bdone_ms']:.1f}", flush=True)
            del active[b]

yield_once = "--yield-once" in args
yielded_already = False
while True:
    timeout = 0.35 if (staged and not hold_until_bstop) else (0.005 if active else 0.2)
    try:
        line, tok_count, repo_tok = lines.get(timeout=timeout)
    except queue.Empty:
        if staged and not hold_until_bstop:
            log_line(f"STAGE_TIMEOUT_RELEASE slots={','.join(str(b) for b in sorted(staged))}")
            release_staged()
        elif active:
            run_step()
        continue
    if line is None or line == "QUIT":
        for b in sorted(staged):
            print(f"BDONE {b} 0 cancel 0.0", flush=True)
        break
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        log_line(f"BSTOP {b}")
        if b in staged:
            del staged[b]
            print(f"BDONE {b} 0 cancel 0.0", flush=True)
        elif b in active:
            active[b]["stop"] = True
            run_step()
        continue
    if line.startswith("BYIELD"):
        continue
    if line.startswith("GEN "):
        parts = line.split()
        max_new = int(parts[1])
        opts = parts[2:]
        log_line(f"GEN max_new={max_new} n={tok_count} opts={' '.join(opts)}")
        print("RESUME 0", flush=True)
        for i in range(max_new):
            print(f"T {200 + i}", flush=True)
        print(f"DONE {max_new} {tok_count} 5.0 1.0 length 0 0 0 0 0 0 0 0.0 {tok_count} 0", flush=True)
        continue
    if line.startswith("BGEN "):
        parts = line.split()
        slot = int(parts[1])
        max_new = int(parts[2])
        opts = parts[3:]
        has_ul_wave = "ul_wave=1" in opts
        if yield_once and not yielded_already:
            log_line(f"BGEN slot={slot} max_new={max_new} n={tok_count} repo={repo_tok} ul_wave={int(has_ul_wave)} staged=0 opts={' '.join(opts)}")
            yielded_already = True
            print("RESUME 0", flush=True)
            print(f"YIELDED {slot} 1024", flush=True)
            print(f"DONE 0 {tok_count} 5.0 0.0 cancel 0 0 0 0 0 0 0 0.0 1024 0", flush=True)
            print(f"BADM {slot} 0", flush=True)
            continue
        if ul_drain and active and tok_count >= 65536:
            while active:
                run_step()
        if admit_delay_s > 0:
            time.sleep(admit_delay_s)
        t0 = 100 + slot * 10
        rest = [t0 + 1 + i for i in range(max(0, max_new - 1))]
        bdone_ms = 24.5 + slot
        if max_new <= 1:
            log_line(f"BGEN slot={slot} max_new={max_new} n={tok_count} repo={repo_tok} ul_wave={int(has_ul_wave)} staged=0 opts={' '.join(opts)}")
            if staged:
                release_staged()
            print(f"RESUME 0", flush=True)
            print(f"T {t0}", flush=True)
            print(f"DONE 1 {tok_count} 5.0 1.0 length 0 0 0 0 0 0 0 0.0 {tok_count} 0", flush=True)
            print(f"BADM {slot} 0", flush=True)
            continue
        can_stage = (
            ul_wave_info
            and has_ul_wave
            and not active
            and (hold_until_bstop or (stage_k >= 2 and len(staged) + 1 < stage_k))
        )
        log_line(f"BGEN slot={slot} max_new={max_new} n={tok_count} repo={repo_tok} ul_wave={int(has_ul_wave)} staged={int(can_stage)} opts={' '.join(opts)}")
        print("RESUME 0", flush=True)
        if can_stage:
            print(f"DONE 0 {tok_count} 5.0 0.0 length 0 0 0 0 0 0 0 0.0 {tok_count} 0", flush=True)
            print(f"BADM {slot} 1", flush=True)
            staged[slot] = {"max_new": max_new, "t0": t0, "rest": rest, "bdone_ms": bdone_ms}
        else:
            print(f"T {t0}", flush=True)
            print(f"DONE 1 {tok_count} 5.0 1.0 length 0 0 0 0 0 0 0 0.0 {tok_count} 0", flush=True)
            print(f"BADM {slot} 1", flush=True)
            active[slot] = {
                "max_new": max_new,
                "produced": 1,
                "toks": rest,
                "bdone_ms": bdone_ms,
                "stop": False,
            }
            if staged:
                release_staged()
        continue
'''


def _make_ul_prompt(seed: int, length: int = 65536) -> list[int]:
    # Distinct prefix per request so prompts never collide in slot_held / prefix caches.
    return [10 + seed, 20 + seed, 30 + seed] + [42] * (length - 3)


def _parse_bgen_logs(log_path: Path) -> list[dict]:
    out = []
    if not log_path.exists():
        return out
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        if not raw.startswith("BGEN "):
            continue
        entry: dict = {"raw": raw}
        for tok in raw.split()[1:]:
            k, eq, v = tok.partition("=")
            if not eq:
                continue
            if k in ("slot", "max_new", "n", "repo", "ul_wave", "staged"):
                entry[k] = int(v)
        out.append(entry)
    return out


class UlWaveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.script = Path(self.tmp.name) / "fake_ul_wave.py"
        self.script.write_text(FAKE_UL_WAVE_ENGINE, encoding="utf-8")
        self.log = Path(self.tmp.name) / "engine.log"
        self.engine: StrataEngine | None = None

    def tearDown(self):
        if self.engine is not None:
            self.engine.unload()
            self.engine = None
        self.tmp.cleanup()

    def _start_engine(
        self,
        *,
        slots: int = 4,
        ul_wave: bool = True,
        ul_drain: bool = False,
        co_auto_60: bool = False,
        stage_wave: int = 1,
        hold_until_bstop: bool = False,
        yield_once: bool = False,
        admit_delay: float = 0.0,
        step_delay: float = 0.01,
        max_active_decode=None,
        decode_quantum=None,
    ) -> StrataEngine:
        extra = [
            "--batch", str(slots),
            "--log", str(self.log),
            "--stage-wave", str(stage_wave),
            "--admit-delay", str(admit_delay),
            "--step-delay", str(step_delay),
        ]
        if ul_wave:
            extra.append("--ul-wave")
        if ul_drain:
            extra.append("--ul-drain")
        if co_auto_60:
            extra.append("--co-auto-60")
        if hold_until_bstop:
            extra.append("--hold-until-bstop")
        if yield_once:
            extra.append("--yield-once")
        real_popen = server.subprocess.Popen
        with mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: real_popen([sys.executable, str(self.script), *cmd[1:]], **kw),
        ):
            self.engine = StrataEngine(
                "strata-poly",
                extra,
                max_active_decode=max_active_decode,
                decode_quantum=decode_quantum,
            )
        return self.engine

    def _run_gen(
        self,
        prompt: list[int],
        *,
        max_new: int = 2,
        cancel: threading.Event | None = None,
        priority: str = PRIORITY_FOREGROUND,
    ) -> tuple[list[int], dict | None]:
        assert self.engine is not None
        ev = cancel if cancel is not None else threading.Event()
        ev._strata_priority = priority
        toks = [x for x in self.engine.generate(prompt, max_new, {}, ev) if x is not None]
        return toks, dict(self.engine.last) if isinstance(self.engine.last, dict) else None

    def _queue_fake_waiter(
        self,
        *,
        plen: int,
        unread: int | None = None,
        priority: str = PRIORITY_FOREGROUND,
        preslot: int | None = None,
    ) -> tuple[list, threading.Event]:
        assert self.engine is not None
        ev = threading.Event()
        ev._strata_priority = priority
        if preslot is not None:
            ev._strata_preslot = preslot
        w_unread = plen if unread is None else unread
        w_prompt = [7] * plen
        entry = [w_unread, time.monotonic(), True, w_prompt, ev, priority]
        with self.engine.slot_cv:
            self.engine.wait_lens.append(entry)
        return entry, ev

    def _remove_fake_waiter(self, entry: list) -> None:
        assert self.engine is not None
        with self.engine.slot_cv:
            if entry in self.engine.wait_lens:
                self.engine.wait_lens.remove(entry)

    def test_1_info_without_ul_wave_never_sends_hint(self):
        """When engine INFO omits ul_wave=1, server.py NEVER emits ul_wave=1 even with UL waiters."""
        eng = self._start_engine(slots=4, ul_wave=False, stage_wave=4)
        self.assertFalse(bool((eng.info or {}).get("ul_wave")))
        entry, _ = self._queue_fake_waiter(plen=65536, unread=65536)
        try:
            toks, _ = self._run_gen(_make_ul_prompt(1), max_new=2)
            self.assertEqual(len(toks), 2)
        finally:
            self._remove_fake_waiter(entry)
        logs = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["ul_wave"], 0)

    def test_2_concurrent_ul_wave_sends_hint_for_first_slots_and_omits_for_last(self):
        """INFO ul_wave=1 with 4 concurrent UL requests sends ul_wave=1 for slots 0..2 and omits it for last waiter."""
        eng = self._start_engine(slots=4, ul_wave=True, stage_wave=4, admit_delay=0.05)
        self.assertEqual(eng.info.get("ul_wave"), 1)

        # Hold ctl briefly so all 4 foreground UL threads are queued in wait_lens before slot 0 admits.
        eng.ctl.acquire()
        results: list[tuple[list[int], dict | None]] = [([], None)] * 4
        errors: list[BaseException] = []

        def worker(idx: int):
            try:
                results[idx] = self._run_gen(_make_ul_prompt(idx + 1), max_new=2)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with eng.slot_cv:
                if len(eng.wait_lens) == 4:
                    break
            time.sleep(0.005)
        with eng.slot_cv:
            self.assertEqual(len(eng.wait_lens), 4, "all 4 UL waiters must be queued before release")
        eng.ctl.release()

        for t in threads:
            t.join(timeout=15.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])

        logs = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs), 4)
        # First 3 requests see >=1 UL fg waiter + free slot + active_decode < cap -> ul_wave=1.
        # Final 4th request has 0 remaining waiters (and 0 free slots / cap reached) -> ul_wave=0!
        self.assertEqual([r["ul_wave"] for r in logs], [1, 1, 1, 0])
        for i, (toks, last) in enumerate(results):
            self.assertEqual(len(toks), 2, f"req {i} token count")
            self.assertIsNotNone(last)
            self.assertEqual(last["generated"], 2)

    def test_3_short_foreground_waiter_suppresses_ul_wave(self):
        """Presence of any short foreground waiter (<8192) suppresses ul_wave=1."""
        self._start_engine(slots=4, ul_wave=True, stage_wave=4)
        ul_entry, _ = self._queue_fake_waiter(plen=65536, unread=65536)
        short_entry, _ = self._queue_fake_waiter(plen=2048, unread=2048)
        try:
            toks, _ = self._run_gen(_make_ul_prompt(1), max_new=2)
            self.assertEqual(len(toks), 2)
        finally:
            self._remove_fake_waiter(short_entry)
            self._remove_fake_waiter(ul_entry)
        logs = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["ul_wave"], 0)

        # Warm short-unread (<8192) waiter on a long prompt also suppresses ul_wave=1.
        warm_short, _ = self._queue_fake_waiter(plen=65536, unread=512)
        ul_entry2, _ = self._queue_fake_waiter(plen=65536, unread=65536)
        try:
            toks, _ = self._run_gen(_make_ul_prompt(2), max_new=2)
            self.assertEqual(len(toks), 2)
        finally:
            self._remove_fake_waiter(warm_short)
            self._remove_fake_waiter(ul_entry2)
        logs = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs), 2)
        self.assertEqual(logs[1]["ul_wave"], 0)

    def test_4_permit_cap_and_zero_free_slots_suppress_ul_wave(self):
        """Full max_active_decode permit (len(active_decode)==cap) or 0 free slots suppresses ul_wave=1."""
        # Case A: max_active_decode=1 on 4-slot engine -> len(active_decode)==1==cap -> suppresses ul_wave=1.
        eng = self._start_engine(slots=4, ul_wave=True, stage_wave=4, max_active_decode=1)
        ul_entry, _ = self._queue_fake_waiter(plen=65536, unread=65536)
        try:
            toks, _ = self._run_gen(_make_ul_prompt(1), max_new=2)
            self.assertEqual(len(toks), 2)
        finally:
            self._remove_fake_waiter(ul_entry)
        logs = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["ul_wave"], 0, "cap=1 must suppress ul_wave=1 to prevent permit deadlock")

        # Case B: 0 free batch slots (slots 1..3 already busy/claimed) -> suppresses ul_wave=1.
        eng.unload()
        self.engine = None
        self.log.unlink(missing_ok=True)
        eng2 = self._start_engine(slots=4, ul_wave=True, stage_wave=4)
        ul_entry2, _ = self._queue_fake_waiter(plen=65536, unread=65536)
        with eng2.slot_cv:
            for b in (1, 2, 3):
                eng2.slot_busy[b] = True
                eng2.slot_claims.add(b)
        try:
            toks, _ = self._run_gen(_make_ul_prompt(2), max_new=2)
            self.assertEqual(len(toks), 2)
        finally:
            with eng2.slot_cv:
                for b in (1, 2, 3):
                    eng2.slot_busy[b] = False
                    eng2.slot_claims.discard(b)
            self._remove_fake_waiter(ul_entry2)
        logs2 = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs2), 1)
        self.assertEqual(logs2[0]["ul_wave"], 0, "0 free slots must suppress ul_wave=1")

    def test_5_background_max_tokens_1_and_warm_continuation_suppress_ul_wave(self):
        """PRIORITY_BACKGROUND, max_tokens=1, and warm continuation (out non-empty) all suppress ul_wave=1."""
        # Subcase 5a: PRIORITY_BACKGROUND suppresses ul_wave=1 even when a foreground UL waiter arrives
        # after the background request acquires ctl (right before wave_opts evaluation).
        # Mark slot 1 busy so server.py enters BGEN (not solo GEN) while slots 2 & 3 remain free.
        eng = self._start_engine(slots=4, ul_wave=True, stage_wave=4)
        bg_wait_entries: list[list] = []
        orig_bg_gen_opt = eng._bg_gen_opt

        def inject_fg_waiter_then_bg_opt(prio):
            if prio == PRIORITY_BACKGROUND and not bg_wait_entries:
                e, _ = self._queue_fake_waiter(plen=65536, unread=65536, priority=PRIORITY_FOREGROUND)
                bg_wait_entries.append(e)
            return orig_bg_gen_opt(prio)

        with eng.slot_cv:
            eng.slot_busy[1] = True
            eng.slot_claims.add(1)
        try:
            with mock.patch.object(eng, "_bg_gen_opt", side_effect=inject_fg_waiter_then_bg_opt):
                toks_bg, _ = self._run_gen(_make_ul_prompt(1), max_new=2, priority=PRIORITY_BACKGROUND)
            self.assertEqual(len(toks_bg), 2)
        finally:
            with eng.slot_cv:
                eng.slot_busy[1] = False
                eng.slot_claims.discard(1)
            for e in bg_wait_entries:
                self._remove_fake_waiter(e)

        # Subcase 5b: max_tokens=1 (left == 1) suppresses ul_wave=1 even with a foreground UL waiter.
        ul_entry, _ = self._queue_fake_waiter(plen=65536, unread=65536)
        try:
            toks_1, _ = self._run_gen(_make_ul_prompt(2), max_new=1, priority=PRIORITY_FOREGROUND)
            self.assertEqual(len(toks_1), 1)
        finally:
            self._remove_fake_waiter(ul_entry)
        logs = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs), 2)
        self.assertEqual(logs[0]["ul_wave"], 0, "PRIORITY_BACKGROUND must suppress ul_wave=1")
        self.assertEqual(logs[1]["ul_wave"], 0, "max_tokens=1 must suppress ul_wave=1")

        # Subcase 5c: Warm continuation (out non-empty after decode-quantum yield) suppresses ul_wave=1.
        eng.unload()
        self.engine = None
        self.log.unlink(missing_ok=True)
        eng2 = self._start_engine(
            slots=4,
            ul_wave=True,
            stage_wave=1,
            max_active_decode=2,
            decode_quantum=8,
            step_delay=0.005,
        )
        # Seed a decode waiter AFTER Req A receives its first token (already holding its decode permit),
        # so Req A yields its quantum at 8 tokens (with max_new=24, rem=16 > SLICE_MIN_TAIL=8) and
        # then resumes with a second BGEN where `out` is non-empty!
        # Keep a UL waiter in wait_lens across both legs so only `not out` suppresses ul_wave=1 on leg 2.
        ul_wait, _ = self._queue_fake_waiter(plen=65536, unread=65536)

        def release_dummy_waiter():
            # Wait until first leg yields its quantum and pauses slot 0, then remove only dummy waiter 999
            # (leaving Req A's own waiter_id intact in decode_waiters).
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with eng2.slot_cv:
                    if eng2.slot_paused:
                        try:
                            eng2.decode_waiters.remove(999)
                        except ValueError:
                            pass
                        eng2.__dict__.setdefault("decode_waiter_prios", {}).pop(999, None)
                        eng2.slot_cv.notify_all()
                        return
                time.sleep(0.005)

        t_rel = threading.Thread(target=release_dummy_waiter, daemon=True)
        try:
            ev = threading.Event()
            ev._strata_priority = PRIORITY_FOREGROUND
            toks_res: list[int] = []
            seeded = False
            for x in eng2.generate(_make_ul_prompt(3), 24, {}, ev):
                if x is None:
                    continue
                toks_res.append(x)
                if not seeded:
                    seeded = True
                    with eng2.slot_cv:
                        eng2.decode_waiters.append(999)
                        eng2.__dict__.setdefault("decode_waiter_prios", {})[999] = PRIORITY_FOREGROUND
                    t_rel.start()
            self.assertEqual(len(toks_res), 24)
        finally:
            if t_rel.is_alive():
                t_rel.join(timeout=5.0)
            with eng2.slot_cv:
                eng2.decode_waiters.clear()
                eng2.__dict__.setdefault("decode_waiter_prios", {}).clear()
                eng2.slot_cv.notify_all()
            self._remove_fake_waiter(ul_wait)

        logs2 = _parse_bgen_logs(self.log)
        self.assertGreaterEqual(len(logs2), 2, "expected initial BGEN + resumed continuation BGEN")
        self.assertEqual(logs2[0]["ul_wave"], 1, "initial cold UL leg with UL waiter emits ul_wave=1")
        self.assertEqual(logs2[1]["ul_wave"], 0, "warm continuation leg (out non-empty) must suppress ul_wave=1")

    def test_6_zero_admission_token_bt_delivery_and_mid_staging_cancel(self):
        """Zero-admission-token DONE 0 + BADM 1 -> BT t0/t1 + BDONE metrics, and mid-staging cancel -> BSTOP + BDONE 0 cancel."""
        # Part A: Full zero-admission-token wave: slot 0 stages (DONE 0 + BADM 0 1), slot 1 triggers release,
        # slot 0 receives [100, 101] via BT with exact last['generated']==2, last['decode_ms']==24.5, live['first_token'] set.
        eng = self._start_engine(slots=4, ul_wave=True, stage_wave=2, admit_delay=0.1)
        observed_live_on_stage: list[dict] = []
        worker_res: list[dict] = [{}, {}]
        errors: list[BaseException] = []

        eng.ctl.acquire()

        def run_worker(idx: int, seed: int):
            try:
                ev = threading.Event()
                ev._strata_priority = PRIORITY_FOREGROUND
                toks: list[int] = []
                live_after_bt: dict | None = None
                for x in eng.generate(_make_ul_prompt(seed), 2, {}, ev):
                    if x is None:
                        continue
                    toks.append(x)
                    if len(toks) == 1:
                        with eng.slot_cv:
                            for b, lv in enumerate(eng.slot_live):
                                if isinstance(lv, dict) and lv.get("generated") == 1 and b == (0 if x < 110 else 1):
                                    live_after_bt = dict(lv)
                                    break
                worker_res[idx] = {
                    "toks": toks,
                    "last": dict(eng.last) if isinstance(eng.last, dict) else None,
                    "live_after_bt": live_after_bt,
                }
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t0 = threading.Thread(target=run_worker, args=(0, 1))
        t1 = threading.Thread(target=run_worker, args=(1, 2))
        t0.start()
        t1.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with eng.slot_cv:
                if len(eng.wait_lens) == 2:
                    break
            time.sleep(0.005)
        eng.ctl.release()

        # Poll while slot 0 is staged (during slot 1's 100 ms admit_delay) to verify reading / first_token=None.
        poll_end = time.monotonic() + 2.0
        while time.monotonic() < poll_end and not observed_live_on_stage:
            with eng.slot_cv:
                lv = eng.slot_live[0]
                if isinstance(lv, dict) and lv.get("state") == "reading" and lv.get("first_token") is None:
                    observed_live_on_stage.append(dict(lv))
                    break
            time.sleep(0.002)

        t0.join(timeout=15.0)
        t1.join(timeout=15.0)
        self.assertFalse(t0.is_alive())
        self.assertFalse(t1.is_alive())
        self.assertEqual(errors, [])

        # Identify which worker received slot 0 (staged, zero-admission-token, tokens [100, 101])
        # and which received slot 1 (wave releaser, tokens [110, 111]) regardless of OS thread wakeup order.
        by_first = {r["toks"][0]: r for r in worker_res}
        self.assertEqual(set(by_first.keys()), {100, 110})
        staged = by_first[100]
        releaser = by_first[110]

        self.assertEqual(staged["toks"], [100, 101])
        self.assertEqual(releaser["toks"], [110, 111])
        self.assertTrue(observed_live_on_stage, "staged slot 0 must enter reading state with first_token=None")
        self.assertIsNotNone(staged["last"])
        self.assertEqual(staged["last"]["generated"], 2)
        self.assertAlmostEqual(staged["last"]["decode_ms"], 24.5, places=3)
        self.assertEqual(staged["last"]["finish"], "length")
        self.assertIsNotNone(staged["live_after_bt"], "live dict must transition on first BT")
        self.assertEqual(staged["live_after_bt"]["state"], "decoding")
        self.assertIsNotNone(staged["live_after_bt"]["first_token"])

        # Part B: Mid-staging client cancel sends BSTOP <slot> and handles BDONE <slot> 0 cancel cleanly.
        eng.unload()
        self.engine = None
        self.log.unlink(missing_ok=True)
        eng_c = self._start_engine(slots=4, ul_wave=True, stage_wave=4, hold_until_bstop=True)
        ul_wait, _ = self._queue_fake_waiter(plen=65536, unread=65536)
        cancel_ev = threading.Event()
        cancel_ev._strata_priority = PRIORITY_FOREGROUND
        cancel_ev._fast_poll = True
        got_tokens: list[int] = []
        cancel_done = threading.Event()
        cancel_err: list[BaseException] = []
        cancel_last: list[dict | None] = []

        def run_cancelled():
            try:
                for x in eng_c.generate(_make_ul_prompt(7), 8, {}, cancel_ev):
                    if x is not None:
                        got_tokens.append(x)
                cancel_last.append(dict(eng_c.last) if isinstance(eng_c.last, dict) else None)
            except BaseException as exc:  # pragma: no cover
                cancel_err.append(exc)
            finally:
                cancel_done.set()

        tc = threading.Thread(target=run_cancelled)
        tc.start()
        # Wait until slot 0 is staged (reading with zero tokens emitted and BADM 0 1 completed).
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with eng_c.slot_cv:
                lv = eng_c.slot_live[0]
                if isinstance(lv, dict) and lv.get("state") == "reading" and lv.get("first_token") is None:
                    break
            time.sleep(0.005)
        cancel_ev.set()
        self.assertTrue(cancel_done.wait(timeout=5.0), "mid-staging cancel must complete via BSTOP + BDONE 0 cancel")
        tc.join(timeout=5.0)
        self._remove_fake_waiter(ul_wait)

        self.assertEqual(cancel_err, [])
        self.assertEqual(got_tokens, [])
        self.assertEqual(len(cancel_last), 1)
        self.assertIsNotNone(cancel_last[0])
        self.assertEqual(cancel_last[0]["generated"], 0)
        self.assertEqual(cancel_last[0]["finish"], "cancel")
        raw_log = self.log.read_text(encoding="utf-8")
        self.assertIn("BSTOP 0", raw_log)
        with eng_c.slot_cv:
            self.assertFalse(eng_c.slot_busy[0], "cancelled staged slot must be released cleanly")
            self.assertNotIn(0, eng_c.slot_claims)
            self.assertNotIn(0, eng_c.active_decode_slots)

    def test_7_coalesce_auto_60ms_does_not_break_ul_wave(self):
        """apple10-ultra-96g+ coalesce_wait_ms_auto=60 does not prematurely release staged slots, skips 60 ms sleep, and never mixes no_preempt=1 with ul_wave=1."""
        for batch_slots in (4, 8):
            if self.engine is not None:
                self.engine.unload()
                self.engine = None
            self.log.unlink(missing_ok=True)

            eng = self._start_engine(
                slots=batch_slots,
                ul_wave=True,
                co_auto_60=True,
                stage_wave=4,
                admit_delay=0.04,
            )
            self.assertEqual(eng.info.get("ul_wave"), 1)
            self.assertEqual(eng.info.get("coalesce_wait_ms_auto"), 60)

            coalesce_skip_waits: list[bool] = []
            orig_coalesce = eng._coalesce

            def spy_coalesce(cancel, prompt, *, skip_wait=False, **kw):
                coalesce_skip_waits.append(bool(skip_wait))
                return orig_coalesce(cancel, prompt, skip_wait=skip_wait, **kw)

            eng.ctl.acquire()
            results: list[tuple[list[int], dict | None]] = [([], None)] * 4
            errors: list[BaseException] = []

            def worker(idx: int):
                try:
                    results[idx] = self._run_gen(_make_ul_prompt(idx + 11), max_new=2)
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            with mock.patch.object(eng, "_coalesce", side_effect=spy_coalesce):
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
                for t in threads:
                    t.start()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    with eng.slot_cv:
                        if len(eng.wait_lens) == 4:
                            break
                    time.sleep(0.005)
                with eng.slot_cv:
                    self.assertEqual(len(eng.wait_lens), 4)
                eng.ctl.release()

                for t in threads:
                    t.join(timeout=15.0)
                    self.assertFalse(t.is_alive())

            self.assertEqual(errors, [])
            logs = _parse_bgen_logs(self.log)
            self.assertEqual(len(logs), 4, f"batch={batch_slots}")
            self.assertEqual([r["ul_wave"] for r in logs], [1, 1, 1, 0], f"batch={batch_slots}")
            raw_log = self.log.read_text(encoding="utf-8")
            self.assertNotIn("STAGE_TIMEOUT_RELEASE", raw_log, f"batch={batch_slots} must not hit staged timeout")
            # Slots 1, 2, 3 enter _coalesce while Slot 0 is already staged (state='reading', first_token=None),
            # so ul_wave_skip_co_wait must pass skip_wait=True to avoid 60 ms coalesce sleeps.
            self.assertEqual(len(coalesce_skip_waits), 4, f"batch={batch_slots}")
            self.assertTrue(all(coalesce_skip_waits[1:]), f"batch={batch_slots} expected skip_wait=True after slot 0 staged: {coalesce_skip_waits}")
            for i, (toks, last) in enumerate(results):
                self.assertEqual(len(toks), 2, f"batch={batch_slots} req {i}")
                self.assertIsNotNone(last)
                self.assertEqual(last["generated"], 2)

        # Mutual exclusion: when a 64K prompt shares >= 62K prefix with a busy slot (est_uncached <= 4096)
        # so wave_opts carries no_preempt=1, server.py MUST NOT also emit ul_wave=1 on the wire.
        if self.engine is not None:
            self.engine.unload()
            self.engine = None
        self.log.unlink(missing_ok=True)
        eng_np = self._start_engine(slots=4, ul_wave=True, co_auto_60=True, stage_wave=4)
        shared_prefix = [55] * 63000
        held_prompt = shared_prefix + [66] * 2536
        incoming_prompt = shared_prefix + [77] * 2536  # len=65536, est_uncached=2536 <= 4096 -> no_preempt=1
        ul_wait, _ = self._queue_fake_waiter(plen=65536, unread=65536)
        with eng_np.slot_cv:
            eng_np.slot_busy[1] = True
            eng_np.slot_claims.add(1)
            eng_np.slot_held[1] = list(held_prompt)
            eng_np._stamp_slot_held_locked(1)
        try:
            with mock.patch.object(server, "COALESCE_WAVE_SIZE", 2):
                toks_np, _ = self._run_gen(incoming_prompt, max_new=2)
            self.assertEqual(len(toks_np), 2)
        finally:
            with eng_np.slot_cv:
                eng_np.slot_busy[1] = False
                eng_np.slot_claims.discard(1)
                eng_np.slot_held[1] = []
            self._remove_fake_waiter(ul_wait)
        logs_np = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs_np), 1)
        self.assertIn("no_preempt=1", logs_np[0]["raw"])
        self.assertEqual(logs_np[0]["ul_wave"], 0, "no_preempt=1 and ul_wave=1 must never co-occur")

    @staticmethod
    def _make_repo_prompt(repo_id: int, req_id: int, *, sys_len: int = 8192, repo_len: int = 160000, tail_len: int = 1024) -> list[int]:
        """Build a ~169K prompt: shared 8K system prompt + distinct 160K repo prefix + unique user tail."""
        # Shared system prefix covers offsets 0 and 4096 (match depth 2 < _UL_WAVE_SIG_MIN_MATCH=3 across repos).
        # Repo prefix covers offsets 16384..131072 (match depth 8 >= 3 within the same repo).
        return [1] * sys_len + [1000 + repo_id] * repo_len + [50000 + req_id] * tail_len

    @staticmethod
    def _make_affinity_fake_eng(*, ul_wave: int = 1, slots: int = 4):
        from types import SimpleNamespace
        e = SimpleNamespace(
            batch=slots,
            waiting=0,
            wait_lens=[],
            arrivals=[],
            ctl_epoch=0,
            starting=False,
            live=True,
            gen=1,
            info={"ul_wave": ul_wave, "batch_slots": slots},
            slot_busy=[False] * slots,
            slot_claims=set(),
            slot_releasing=set(),
            slot_co_ok=set(),
            slot_co_ok_ts={},
            slot_live=[None] * slots,
            _ul_wave_slot_sigs={},
            active_decode_slots=set(),
            slot_paused=set(),
            slot_cv=threading.Condition(),
            ctl=threading.Lock(),
            _tokenizing={},
        )
        e.alive = lambda: e.live
        e._admit_next = lambda: StrataEngine._admit_next(e)
        e._end_tokenizing_locked = lambda cancel: None
        e._release_preslot_locked = lambda cancel: None
        return e

    def test_8_ul_wave_prefix_affinity_groups_same_repo(self):
        """Staged r0 wave prefers same-repo waiters over earlier r1/r2/r3 (both fresh and equally aged), FIFO when unstaged."""
        e = self._make_affinity_fake_eng(ul_wave=1, slots=4)
        p_r0_a = self._make_repo_prompt(0, 1)
        p_r0_b = self._make_repo_prompt(0, 2)
        p_r0_c = self._make_repo_prompt(0, 3)
        p_r1 = self._make_repo_prompt(1, 4)
        p_r2 = self._make_repo_prompt(2, 5)
        p_r3 = self._make_repo_prompt(3, 6)
        # Shorter prefix overlap with r0 (matches 0, 4096, 16384, 32768 -> depth 4, then diverges before 49152).
        p_r0_partial = p_r0_a[:40000] + [9999] * (len(p_r0_a) - 40000)

        sig_r0 = StrataEngine._ul_wave_prefix_sig(p_r0_a)
        self.assertIsNotNone(sig_r0)
        self.assertEqual(StrataEngine._ul_wave_sig_match_depth(sig_r0, StrataEngine._ul_wave_prefix_sig(p_r1)), 2)
        self.assertEqual(StrataEngine._ul_wave_sig_match_depth(sig_r0, StrataEngine._ul_wave_prefix_sig(p_r0_b)), 8)
        self.assertEqual(StrataEngine._ul_wave_sig_match_depth(sig_r0, StrataEngine._ul_wave_prefix_sig(p_r0_partial)), 4)

        now = time.monotonic()
        e_r1 = [len(p_r1), now - 5.0, True, p_r1, threading.Event(), PRIORITY_FOREGROUND]
        e_r2 = [len(p_r2), now - 4.0, True, p_r2, threading.Event(), PRIORITY_FOREGROUND]
        e_r3 = [len(p_r3), now - 3.0, True, p_r3, threading.Event(), PRIORITY_FOREGROUND]
        e_r0_part = [len(p_r0_partial), now - 2.5, True, p_r0_partial, threading.Event(), PRIORITY_FOREGROUND]
        e_r0_b = [len(p_r0_b), now - 2.0, True, p_r0_b, threading.Event(), PRIORITY_FOREGROUND]
        e_r0_c = [len(p_r0_c), now - 1.0, True, p_r0_c, threading.Event(), PRIORITY_FOREGROUND]
        e.wait_lens = [e_r1, e_r2, e_r3, e_r0_part, e_r0_b, e_r0_c]

        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 0), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0):
            # 1. No staged slot -> FIFO (earliest arrival r1).
            with e.slot_cv:
                self.assertIsNone(StrataEngine._ul_wave_staged_sig_locked(e))
                self.assertIs(e._admit_next(), e_r1)

            # 2. Stage r0 on slot 0 -> deepest match r0_b (depth 8, earlier than r0_c) beats r0_part (depth 4) and r1/r2/r3.
            e.slot_busy[0] = True
            e.slot_live[0] = {"slot": 0, "state": "reading", "first_token": None}
            ul_wave_set_slot_sig_locked(e, 0, sig_r0)
            with e.slot_cv:
                self.assertEqual(StrataEngine._ul_wave_staged_sig_locked(e), sig_r0)
                self.assertIs(e._admit_next(), e_r0_b)
                e.wait_lens.remove(e_r0_b)
                self.assertIs(e._admit_next(), e_r0_c)
                e.wait_lens.remove(e_r0_c)
                self.assertIs(e._admit_next(), e_r0_part)
                e.wait_lens.remove(e_r0_part)
                # Once no matching waiter remains, falls back to earliest arrival r1.
                self.assertIs(e._admit_next(), e_r1)

            # 3. All burst waiters aged >= ADMIT_MAX_WAIT_S together -> tie on aged=0, -aff STILL groups r0 first!
            e_r1_old = [len(p_r1), now - 45.0, True, p_r1, threading.Event(), PRIORITY_FOREGROUND]
            e_r2_old = [len(p_r2), now - 44.0, True, p_r2, threading.Event(), PRIORITY_FOREGROUND]
            e_r0_old = [len(p_r0_b), now - 40.0, True, p_r0_b, threading.Event(), PRIORITY_FOREGROUND]
            e.wait_lens = [e_r1_old, e_r2_old, e_r0_old]
            with e.slot_cv:
                self.assertIs(e._admit_next(), e_r0_old)

            # 4. Real _take_control ordering under ADMIT_SHORT_FIRST==0 with staged r0: r0_b acquires ctl before earlier r1.
            e.wait_lens = []
            e.waiting = 0
            order: list[str] = []
            e.ctl.acquire()

            def drive(name: str, prompt: list[int]):
                ev = threading.Event()
                gen = StrataEngine._take_control(e, ev, len(prompt), new=True, prompt=prompt)
                try:
                    while True:
                        next(gen)
                except StopIteration as st:
                    if st.value:
                        order.append(name)
                        if name == "r0_b":
                            # Clear staged sig as if wave released, letting r1/r2 proceed FIFO.
                            with e.slot_cv:
                                e.slot_live[0]["state"] = "decoding"
                                e.slot_live[0]["first_token"] = time.time()
                                ul_wave_clear_slot_sig_locked(e, 0)
                                e.slot_cv.notify_all()
                        e.ctl.release()

            t_r1 = threading.Thread(target=drive, args=("r1", p_r1))
            t_r2 = threading.Thread(target=drive, args=("r2", p_r2))
            t_r0 = threading.Thread(target=drive, args=("r0_b", p_r0_b))
            t_r1.start()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with e.slot_cv:
                    if len(e.wait_lens) == 1:
                        break
                time.sleep(0.002)
            t_r2.start()
            while time.monotonic() < deadline:
                with e.slot_cv:
                    if len(e.wait_lens) == 2:
                        break
                time.sleep(0.002)
            t_r0.start()
            while time.monotonic() < deadline:
                with e.slot_cv:
                    if len(e.wait_lens) == 3:
                        break
                time.sleep(0.002)
            e.ctl.release()
            for t in (t_r1, t_r2, t_r0):
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive())
            self.assertEqual(order[0], "r0_b", f"same-repo waiter must preempt earlier non-matching waiters: {order}")

    def test_9_ul_wave_prefix_affinity_short_fg_and_aged_starvation_guard(self):
        """Short FG waiter (2500 tok) and aged other-repo waiter (>= ADMIT_MAX_WAIT_S) beat unaged same-repo UL waiter even at ADMIT_SHORT_FIRST==0."""
        e = self._make_affinity_fake_eng(ul_wave=1, slots=4)
        p_r0_a = self._make_repo_prompt(0, 1)
        p_r0_b = self._make_repo_prompt(0, 2)
        p_r1 = self._make_repo_prompt(1, 3)
        p_short = [9] * 2500
        sig_r0 = StrataEngine._ul_wave_prefix_sig(p_r0_a)
        e.slot_busy[0] = True
        e.slot_live[0] = {"slot": 0, "state": "reading", "first_token": None}
        ul_wave_set_slot_sig_locked(e, 0, sig_r0)

        now = time.monotonic()
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 0), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0):
            # 1. Short foreground waiter (2500 <= 8192) beats unaged same-repo UL waiter even with ADMIT_SHORT_FIRST == 0.
            e_r0 = [len(p_r0_b), now - 5.0, True, p_r0_b, threading.Event(), PRIORITY_FOREGROUND]
            e_short = [len(p_short), now - 1.0, True, p_short, threading.Event(), PRIORITY_FOREGROUND]
            e_bg_short = [len(p_short), now - 60.0, True, p_short, threading.Event(), PRIORITY_BACKGROUND]
            e.wait_lens = [e_r0, e_short, e_bg_short]
            with e.slot_cv:
                self.assertIs(e._admit_next(), e_short)
                e.wait_lens.remove(e_short)
                # Foreground same-repo UL still beats aged short background waiter.
                self.assertIs(e._admit_next(), e_r0)

            # 2. Aged different-repo foreground waiter (>= ADMIT_MAX_WAIT_S) beats unaged same-repo waiter (no starvation).
            e_r1_aged = [len(p_r1), now - 35.0, True, p_r1, threading.Event(), PRIORITY_FOREGROUND]
            e_r0_fresh = [len(p_r0_b), now - 2.0, True, p_r0_b, threading.Event(), PRIORITY_FOREGROUND]
            e.wait_lens = [e_r0_fresh, e_r1_aged]
            with e.slot_cv:
                self.assertIs(e._admit_next(), e_r1_aged)

    def test_10_ul_wave_pure_same_prefix_flush_rule(self):
        """Pure same-prefix flush: staged_same_sig>=1 with 0 matching waiters suppresses ul_wave=1; staged_same_sig==0 still stages."""
        eng = self._start_engine(slots=4, ul_wave=True, stage_wave=4)
        p_r0_a = self._make_repo_prompt(0, 1)
        p_r0_b = self._make_repo_prompt(0, 2)
        p_r0_c = self._make_repo_prompt(0, 3)
        p_r1 = self._make_repo_prompt(1, 4)
        p_r2 = self._make_repo_prompt(2, 5)
        sig_r0 = StrataEngine._ul_wave_prefix_sig(p_r0_a)

        # Case A: Slot 1 is staged with r0's sig; only r1 (different repo) waits -> r0_b sees staged_same_sig==1,
        # ul_fg_waiters_same_sig==0 -> MUST NOT emit ul_wave=1 (flushes pure same-repo group immediately!).
        w_r1 = [len(p_r1), time.monotonic() + 10.0, True, p_r1, threading.Event(), PRIORITY_FOREGROUND]
        with eng.slot_cv:
            eng.slot_busy[1] = True
            eng.slot_claims.add(1)
            eng.slot_live[1] = {"slot": 1, "state": "reading", "first_token": None}
            ul_wave_set_slot_sig_locked(eng, 1, sig_r0)
            eng.wait_lens.append(w_r1)
        try:
            toks_a, _ = self._run_gen(p_r0_b, max_new=2)
            self.assertEqual(len(toks_a), 2)
        finally:
            with eng.slot_cv:
                if w_r1 in eng.wait_lens:
                    eng.wait_lens.remove(w_r1)
                eng.slot_busy[1] = False
                eng.slot_claims.discard(1)
                eng.slot_live[1] = None
                ul_wave_clear_slot_sig_locked(eng, 1)

        # Case B: Slot 1 is staged with r0's sig AND another r0 waiter (r0_c) waits -> r0_b sees staged_same_sig==1,
        # ul_fg_waiters_same_sig==1 -> DOES emit ul_wave=1!
        w_r0_c = [len(p_r0_c), time.monotonic() + 10.0, True, p_r0_c, threading.Event(), PRIORITY_FOREGROUND]
        with eng.slot_cv:
            eng.slot_busy[1] = True
            eng.slot_claims.add(1)
            eng.slot_live[1] = {"slot": 1, "state": "reading", "first_token": None}
            ul_wave_set_slot_sig_locked(eng, 1, sig_r0)
            eng.wait_lens.append(w_r0_c)
        try:
            toks_b, _ = self._run_gen(p_r0_b, max_new=2)
            self.assertEqual(len(toks_b), 2)
        finally:
            with eng.slot_cv:
                if w_r0_c in eng.wait_lens:
                    eng.wait_lens.remove(w_r0_c)
                eng.slot_busy[1] = False
                eng.slot_claims.discard(1)
                eng.slot_live[1] = None
                ul_wave_clear_slot_sig_locked(eng, 1)

        # Case C: Slot 1 is staged with r0's sig, incoming is r2 (different repo -> staged_same_sig==0) and r1 waits ->
        # unique unrelated UL prompts still batch normally (emits ul_wave=1)!
        w_r1_c = [len(p_r1), time.monotonic() + 10.0, True, p_r1, threading.Event(), PRIORITY_FOREGROUND]
        with eng.slot_cv:
            eng.slot_busy[1] = True
            eng.slot_claims.add(1)
            eng.slot_live[1] = {"slot": 1, "state": "reading", "first_token": None}
            ul_wave_set_slot_sig_locked(eng, 1, sig_r0)
            eng.wait_lens.append(w_r1_c)
        try:
            toks_c, _ = self._run_gen(p_r2, max_new=2)
            self.assertEqual(len(toks_c), 2)
        finally:
            with eng.slot_cv:
                if w_r1_c in eng.wait_lens:
                    eng.wait_lens.remove(w_r1_c)
                eng.slot_busy[1] = False
                eng.slot_claims.discard(1)
                eng.slot_live[1] = None
                ul_wave_clear_slot_sig_locked(eng, 1)

        logs = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs), 3)
        self.assertEqual(logs[0]["ul_wave"], 0, "Case A: pure same-prefix flush must suppress ul_wave=1")
        self.assertEqual(logs[1]["ul_wave"], 1, "Case B: matching same-repo waiter still emits ul_wave=1")
        self.assertEqual(logs[2]["ul_wave"], 1, "Case C: staged_same_sig==0 with unrelated UL waiter still emits ul_wave=1")

    def test_11_ul_wave_prefix_sig_hostile_inputs_and_cleanup(self):
        """Hostile inputs, cancelled waiters, info['ul_wave']=False, first_token sig clear + notify, and cancel sig cache cleanup."""
        # 1. Hostile / unusual inputs to _ul_wave_prefix_sig and _ul_wave_sig_match_depth.
        self.assertIsNone(StrataEngine._ul_wave_prefix_sig(None))
        self.assertIsNone(StrataEngine._ul_wave_prefix_sig([1] * 65535))
        self.assertIsNone(StrataEngine._ul_wave_prefix_sig("a" * 70000))
        self.assertIsNone(StrataEngine._ul_wave_prefix_sig(b"b" * 70000))
        self.assertIsNone(StrataEngine._ul_wave_prefix_sig(bytearray(70000)))
        self.assertIsNone(StrataEngine._ul_wave_prefix_sig(12345))
        self.assertEqual(StrataEngine._ul_wave_sig_match_depth(None, None), 0)
        self.assertEqual(StrataEngine._ul_wave_sig_match_depth((), ()), 0)

        p_r0 = self._make_repo_prompt(0, 1)
        p_r1 = self._make_repo_prompt(1, 2)
        sig_r0 = StrataEngine._ul_wave_prefix_sig(p_r0)
        self.assertIsNotNone(sig_r0)

        # 2. Cancelled waiter in wait_lens is skipped by _admit_next(); info['ul_wave']=False disables affinity completely.
        e = self._make_affinity_fake_eng(ul_wave=1, slots=4)
        e.slot_busy[0] = True
        e.slot_live[0] = {"slot": 0, "state": "reading", "first_token": None}
        ul_wave_set_slot_sig_locked(e, 0, sig_r0)
        now = time.monotonic()
        ev_cancelled = threading.Event()
        ev_cancelled.set()
        e_cancelled = [len(p_r0), now - 10.0, True, p_r0, ev_cancelled, PRIORITY_FOREGROUND]
        e_r1 = [len(p_r1), now - 5.0, True, p_r1, threading.Event(), PRIORITY_FOREGROUND]
        e_r0_live = [len(p_r0), now - 1.0, True, p_r0, threading.Event(), PRIORITY_FOREGROUND]
        e.wait_lens = [e_cancelled, e_r1, e_r0_live]
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 0):
            with e.slot_cv:
                self.assertIs(e._admit_next(), e_r0_live, "cancelled matching waiter must be skipped")
            # info['ul_wave']=False -> _ul_wave_staged_sig_locked returns None -> FIFO picks r1 (still skipping cancelled).
            e.info["ul_wave"] = 0
            with e.slot_cv:
                self.assertIsNone(StrataEngine._ul_wave_staged_sig_locked(e))
                self.assertIs(e._admit_next(), e_r1, "info['ul_wave']=False must leave _admit_next unaffected")

        # 3. _take_control clears cached _strata_ul_wave_sig on exit.
        ev_cache = threading.Event()
        ev_cache._strata_ul_wave_sig = sig_r0
        gen = StrataEngine._take_control(e, ev_cache, len(p_r0), new=True, prompt=p_r0)
        try:
            while True:
                next(gen)
        except StopIteration as st:
            self.assertTrue(st.value)
            e.ctl.release()
        self.assertFalse(hasattr(ev_cache, "_strata_ul_wave_sig"), "_take_control must clear _strata_ul_wave_sig on exit")

        # 4. Real engine: staging sets live['ul_wave_sig'], first BT clears it and wakes slot_cv waiter immediately!
        eng = self._start_engine(slots=4, ul_wave=True, stage_wave=2, admit_delay=0.08)
        saw_staged_sig = threading.Event()
        sig_cleared_wake = threading.Event()

        def watch_slot_cv():
            deadline = time.monotonic() + 5.0
            with eng.slot_cv:
                while time.monotonic() < deadline:
                    if StrataEngine._ul_wave_staged_sig_locked(eng) is not None:
                        saw_staged_sig.set()
                        break
                    eng.slot_cv.wait(timeout=0.05)
                if not saw_staged_sig.is_set():
                    return
                while time.monotonic() < deadline:
                    if StrataEngine._ul_wave_staged_sig_locked(eng) is None:
                        sig_cleared_wake.set()
                        return
                    eng.slot_cv.wait(timeout=0.2)

        watcher = threading.Thread(target=watch_slot_cv, daemon=True)
        watcher.start()
        eng.ctl.acquire()
        errs: list[BaseException] = []

        def run_u(seed: int):
            try:
                toks, _ = self._run_gen(self._make_repo_prompt(0, seed), max_new=2)
                self.assertEqual(len(toks), 2)
            except BaseException as exc:  # pragma: no cover
                errs.append(exc)

        t0 = threading.Thread(target=run_u, args=(10,))
        t1 = threading.Thread(target=run_u, args=(11,))
        t0.start()
        t1.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with eng.slot_cv:
                if len(eng.wait_lens) == 2:
                    break
            time.sleep(0.005)
        eng.ctl.release()
        t0.join(timeout=15.0)
        t1.join(timeout=15.0)
        watcher.join(timeout=5.0)
        self.assertEqual(errs, [])
        self.assertTrue(saw_staged_sig.is_set(), "staged slot must publish ul_wave_sig in _ul_wave_slot_sigs")
        self.assertTrue(sig_cleared_wake.is_set(), "first BT / wave release must clear ul_wave_sig and notify slot_cv")

    def test_12_multi_wave_slot_wait_reentry_preserves_affinity_and_age(self):
        """Multi-wave batch=4 with 12 interleaved requests across 3 repos exercises pick_slot()->None re-entry, preserving new=True, prompt, arrived_at, and Wave 2+ affinity."""
        eng = self._start_engine(slots=4, ul_wave=True, ul_drain=True, stage_wave=4, admit_delay=0.03, step_delay=0.06)
        take_calls: list[tuple[int, bool, bool, float | None]] = []
        orig_take = eng._take_control

        def spy_take(cancel, plen, after_epoch=None, new=False, prompt=None):
            # Intentionally omit arrived_at to confirm generate_batched stays compatible with legacy 5-arg wrappers.
            take_calls.append((id(cancel), bool(new), prompt is not None, getattr(cancel, "_strata_admit_arrived_at", None)))
            return orig_take(cancel, plen, after_epoch=after_epoch, new=new, prompt=prompt)

        # Interleaved 3 repos x 4 requests = 12 requests on 4 batch slots -> forces Wave 2 & Wave 3
        # waiters through pick_slot()->None -> slot_cv.wait() -> _take_control() re-entry!
        prompts = [self._make_repo_prompt(i % 3, i + 1) for i in range(12)]
        cancels = [threading.Event() for _ in range(12)]
        results: list[tuple[list[int], dict | None]] = [([], None)] * 12
        errors: list[BaseException] = []

        eng.ctl.acquire()

        def worker(idx: int):
            try:
                results[idx] = self._run_gen(prompts[idx], max_new=2, cancel=cancels[idx])
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        with mock.patch.object(eng, "_take_control", side_effect=spy_take), \
             mock.patch.object(server, "ADMIT_SHORT_FIRST", 0):
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with eng.slot_cv:
                    if len(eng.wait_lens) == 12:
                        break
                time.sleep(0.005)
            with eng.slot_cv:
                self.assertEqual(len(eng.wait_lens), 12)
            eng.ctl.release()

            for t in threads:
                t.join(timeout=30.0)
                self.assertFalse(t.is_alive())

        self.assertEqual(errors, [])
        for i, (toks, last) in enumerate(results):
            self.assertEqual(len(toks), 2, f"req {i}")
            self.assertIsNotNone(last)
            self.assertEqual(last["generated"], 2)
            self.assertFalse(hasattr(cancels[i], "_strata_admit_arrived_at"), "generate_batched must clear _strata_admit_arrived_at on exit")

        # 0. Explicit arrived_at kwarg on _take_control sets wait_lens entry[1] directly.
        eng.ctl.acquire()
        ev_arr = threading.Event()
        seen_ts: list[float] = []
        gen_arr = eng._take_control(ev_arr, 100, new=True, arrived_at=123.5)
        t_arr = threading.Thread(target=lambda: list(gen_arr))
        t_arr.start()
        dl_arr = time.monotonic() + 2.0
        while time.monotonic() < dl_arr:
            with eng.slot_cv:
                for entry in eng.wait_lens:
                    if len(entry) > 4 and entry[4] is ev_arr:
                        seen_ts.append(entry[1])
                        break
                if seen_ts:
                    break
            time.sleep(0.005)
        ev_arr.set()
        eng.ctl.release()
        t_arr.join(timeout=5.0)
        self.assertEqual(seen_ts, [123.5])

        # 1. Confirm slot-wait re-entries happened and EVERY re-entry preserved new=True, prompt!=None, and exact arrived_at.
        by_cancel: dict[int, list[tuple[bool, bool, float | None]]] = {}
        for cid, is_new, has_prompt, arr in take_calls:
            by_cancel.setdefault(cid, []).append((is_new, has_prompt, arr))
        reentries = [calls for calls in by_cancel.values() if len(calls) > 1]
        self.assertTrue(reentries, f"expected >=1 pick_slot()->None re-entry across 12 reqs on 4 slots; calls={len(take_calls)}")
        for calls in reentries:
            arr0 = calls[0][2]
            self.assertIsNotNone(arr0)
            for is_new, has_prompt, arr in calls:
                self.assertTrue(is_new, "slot-wait re-entry with empty out must keep new=True")
                self.assertTrue(has_prompt, "slot-wait re-entry must pass prompt for UL wave prefix affinity")
                self.assertEqual(arr, arr0, "slot-wait re-entry must preserve initial arrived_at wait age")

        # 2. Wave 1 (first 4 BGENs) is pure single-repo K=4 ([1, 1, 1, 0]).
        logs = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs), 12)
        self.assertEqual([r["ul_wave"] for r in logs[:4]], [1, 1, 1, 0], f"Wave 1 pattern: {logs[:4]}")
        self.assertEqual(len({r["repo"] for r in logs[:4]}), 1, f"Wave 1 must be pure single-repo: {[r['repo'] for r in logs[:4]]}")

        # 3. Wave 2+ (after pick_slot()->None re-entry): whenever any request stages with staged==1 while
        #    another request of the same repo remains un-admitted, the very next BGEN MUST belong to that same repo
        #    (proving Wave 2/3 prefix affinity across competing repos r1 & r2), and Wave 2+ stages >=2 consecutive
        #    staged slots (never falsely flushing at K=2 due to missing prompt on re-entry!).
        rem_by_repo = {1000: 4, 1001: 4, 1002: 4}
        for idx, rec in enumerate(logs):
            repo = rec["repo"]
            rem_by_repo[repo] -= 1
            if idx >= 4 and rec["staged"] == 1 and rem_by_repo[repo] > 0:
                self.assertEqual(
                    logs[idx + 1]["repo"],
                    repo,
                    f"Wave 2+ staged repo {repo} at idx {idx} must admit same repo next: {[(r['repo'], r['ul_wave'], r['staged']) for r in logs]}",
                )
        wave2_plus_staged = [r["staged"] for r in logs[4:]]
        has_consecutive_stage = any(
            wave2_plus_staged[i] == 1 and wave2_plus_staged[i + 1] == 1
            for i in range(len(wave2_plus_staged) - 1)
        )
        self.assertTrue(
            has_consecutive_stage,
            f"Wave 2+ must not falsely flush at K=2 (expected >=2 consecutive staged slots): {wave2_plus_staged}",
        )

    def test_13_slot_releasing_and_quarantine_excluded_and_no_status_leak(self):
        """slot_releasing is ignored by UL wave helpers, _slot_status_entries leaks zero internal keys, and _quarantine_control / BYIELD clear slot sig + notify."""
        # 1. slot_releasing exclusion across ul_wave_staged_sigs_locked, ul_wave_should_skip_co_wait_locked, ul_wave_decide_stage_locked.
        eng = self._start_engine(slots=4, ul_wave=True, stage_wave=4)
        p_r0 = self._make_repo_prompt(0, 1)
        p_r1 = self._make_repo_prompt(1, 2)
        sig_r0 = StrataEngine._ul_wave_prefix_sig(p_r0)
        w_r1 = [len(p_r1), time.monotonic() + 10.0, True, p_r1, threading.Event(), PRIORITY_FOREGROUND]
        with eng.slot_cv:
            eng.slot_busy[0] = True
            eng.slot_claims.add(0)
            eng.slot_live[0] = {"slot": 0, "state": "reading", "first_token": None}
            ul_wave_set_slot_sig_locked(eng, 0, sig_r0)
            eng.wait_lens.append(w_r1)
            self.assertEqual(ul_wave_staged_sigs_locked(eng), (sig_r0,))
            self.assertTrue(ul_wave_should_skip_co_wait_locked(eng, slot=1))
            # While slot 0 is NOT releasing: staged_same_sig==1 for r0 with 0 r0 waiters -> pure flush (False).
            self.assertFalse(ul_wave_decide_stage_locked(eng, 1, threading.Event(), sig_r0, StrataEngine._entry_priority))
            # /slots & /v1/status view MUST NOT leak any internal ul_wave_sig key!
            for entry in eng._slot_status_entries():
                self.assertNotIn("ul_wave_sig", entry)
            # Add slot 0 to slot_releasing -> ALL three helpers must ignore slot 0!
            eng.slot_releasing.add(0)
            self.assertEqual(ul_wave_staged_sigs_locked(eng), ())
            self.assertIsNone(ul_wave_staged_sig_locked(eng))
            self.assertFalse(ul_wave_should_skip_co_wait_locked(eng, slot=1))
            self.assertTrue(ul_wave_decide_stage_locked(eng, 1, threading.Event(), sig_r0, StrataEngine._entry_priority))
            eng.slot_releasing.discard(0)
            eng.wait_lens.remove(w_r1)

        # 2. _quarantine_control clears slot sig and notifies slot_cv immediately.
        woke_quarantine = threading.Event()
        waiter_ready = threading.Event()

        def watch_q():
            with eng.slot_cv:
                waiter_ready.set()
                eng.slot_cv.wait(timeout=2.0)
                if not eng._ul_wave_slot_sigs.get(0):
                    woke_quarantine.set()

        tw = threading.Thread(target=watch_q, daemon=True)
        tw.start()
        self.assertTrue(waiter_ready.wait(timeout=2.0))
        q_lines: queue.Queue = queue.Queue()
        q_lines.put("BADM 0 0")
        eng._quarantine_control("BADM", eng.gen, q_lines, 0, holding=False)
        self.assertTrue(woke_quarantine.wait(timeout=2.0), "_quarantine_control must clear slot sig and notify slot_cv")
        tw.join(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with eng.slot_cv:
                if not eng.slot_busy[0] and 0 not in eng.slot_releasing:
                    break
            time.sleep(0.005)
        with eng.slot_cv:
            eng.slot_live[0] = None

        # 3. BYIELD clears slot sig and notifies slot_cv before re-entering admission loop.
        eng.unload()
        self.engine = None
        self.log.unlink(missing_ok=True)
        eng_y = self._start_engine(slots=4, ul_wave=True, stage_wave=4, yield_once=True)
        w_entry = [len(p_r0), time.monotonic() + 10.0, True, p_r0, threading.Event(), PRIORITY_FOREGROUND]
        with eng_y.slot_cv:
            eng_y.wait_lens.append(w_entry)
        cleared_slots: list[int] = []
        orig_clear = server.ul_wave_clear_slot_sig_locked

        def spy_clear(eng_arg, slot_arg):
            res = orig_clear(eng_arg, slot_arg)
            if res:
                cleared_slots.append(slot_arg)
            return res

        try:
            with mock.patch.object(server, "ul_wave_clear_slot_sig_locked", side_effect=spy_clear):
                toks_y, _ = self._run_gen(p_r0, max_new=2)
            self.assertEqual(len(toks_y), 2)
            with eng_y.slot_cv:
                self.assertEqual(eng_y._ul_wave_slot_sigs, {}, "slot sig must be cleared after BYIELD and completion")
        finally:
            with eng_y.slot_cv:
                if w_entry in eng_y.wait_lens:
                    eng_y.wait_lens.remove(w_entry)
        logs_y = _parse_bgen_logs(self.log)
        self.assertEqual(len(logs_y), 2, "expected initial yielded BGEN + retried BGEN")
        self.assertEqual(logs_y[0]["ul_wave"], 1, "leg 1 must have set ul_wave_sig before yielding")
        self.assertGreaterEqual(len(cleared_slots), 2, f"expected clear on BYIELD + on leg 2 completion, got {cleared_slots}")

    def test_14_mixed_staged_slots_matches_non_first_slot_and_hostile_cancel(self):
        """Mixed staged [Slot 0=r0, Slot 1=r1] matches r1_b ahead of earlier r2_a, and hostile non-Event e[4] does not raise."""
        e = self._make_affinity_fake_eng(ul_wave=1, slots=4)
        e._effective_max_active_decode = lambda: 4
        e._free_batch_slots_locked = lambda: 2
        p_r0 = self._make_repo_prompt(0, 1)
        p_r1_a = self._make_repo_prompt(1, 2)
        p_r1_b = self._make_repo_prompt(1, 3)
        p_r2 = self._make_repo_prompt(2, 4)
        sig_r0 = StrataEngine._ul_wave_prefix_sig(p_r0)
        sig_r1 = StrataEngine._ul_wave_prefix_sig(p_r1_a)

        e.slot_busy[0] = True
        e.slot_busy[1] = True
        e.slot_live[0] = {"slot": 0, "state": "reading", "first_token": None}
        e.slot_live[1] = {"slot": 1, "state": "reading", "first_token": None}
        ul_wave_set_slot_sig_locked(e, 0, sig_r0)
        ul_wave_set_slot_sig_locked(e, 1, sig_r1)

        now = time.monotonic()
        hostile_cancel = object()  # no .is_set() method!
        e_r2 = [len(p_r2), now - 5.0, True, p_r2, hostile_cancel, PRIORITY_FOREGROUND]
        e_r1_b = [len(p_r1_b), now - 1.0, True, p_r1_b, threading.Event(), PRIORITY_FOREGROUND]
        e.wait_lens = [e_r2, e_r1_b]

        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 0):
            with e.slot_cv:
                self.assertEqual(ul_wave_staged_sigs_locked(e), (sig_r0, sig_r1))
                # Matches non-first Slot 1 (sig_r1) ahead of earlier r2 (with hostile cancel object)!
                self.assertIs(e._admit_next(), e_r1_b)
                # ul_wave_decide_stage_locked also tolerates hostile non-Event e[4] cleanly.
                self.assertTrue(ul_wave_decide_stage_locked(e, 2, threading.Event(), sig_r1, StrataEngine._entry_priority))


if __name__ == "__main__":
    unittest.main()

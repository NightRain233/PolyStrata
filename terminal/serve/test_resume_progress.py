"""upstream #10158: per-slot prompt_read preservation across BYIELD/BGEN re-entry and immediate RESUME progress.

    python -m unittest serve.test_resume_progress
"""
from __future__ import annotations

import collections
import queue
import threading
import time
import unittest

from serve.server import StrataEngine


def _make_batched_engine(slots: int = 2) -> StrataEngine:
    """Minimal StrataEngine instance wired for generate_batched() without spawning a subprocess."""
    e = StrataEngine.__new__(StrataEngine)
    e.batch = slots
    e.slot_groups = 1
    e.slot_order = list(range(slots))
    e.slot_group = [0] * slots
    e.slot_busy = [False] * slots
    e.slot_claims = set()
    e.slot_releasing = set()
    e._orphan_seen = {}
    e.slot_gs = 0
    e.slot_held = [[] for _ in range(slots)]
    e.slot_prompt = [[] for _ in range(slots)]
    e.slot_used = [0.0] * slots
    e.slot_live = [None] * slots
    e.slot_q = [queue.Queue() for _ in range(slots)]
    e.slot_cv = threading.Condition()
    e.ctl = threading.Lock()
    e.ctl_epoch = 0
    e.waiting = 0
    e.admitting = 0
    e.ctl_waiters = 0
    e.par_counters = {"queued": 0, "queue_wait_s": 0.0}
    e.wait_lens = []
    e.arrivals = collections.deque(maxlen=64)
    e.lines = queue.Queue()
    e.gen = 1
    e.last = {}
    e._last_done = None
    e._ctl_mode = None
    e._ctl_result = None
    e._ctl_erred = False
    e._yielded = None
    e.progress = None
    e.progress_ms = 0
    e.prefill_tok_s_mean = None
    e.reused = 0
    e.info = {}
    e.can_stop = False
    e.closing = False
    e.eos_ids = set()
    e.max_active_decode = 0
    e._active_decode_slots = set()
    e._paused_decode_slots = set()
    e._decode_waiters = collections.deque()
    e._solo_live = None
    e._cvec_next_id = 0
    e.sent: list[str] = []
    e.sent_ev = threading.Event()
    e.alive = lambda: True
    e.drafter_in_slot_zero = lambda: False
    e.inkling_keep_chats = lambda: False
    e.pen_from_key = lambda orig, cur: ""
    e._turn_in_slot = lambda prompt: False
    e._can_bin_tok = lambda: False
    e._co_n = lambda: 0
    e._cvec_wait = lambda *a, **k: (yield from ()) or True
    e._cvec_try = lambda *a, **k: True
    e._cvec_unwait = lambda *a, **k: None
    e._cvec_done = lambda *a, **k: None
    e._release_preslot = lambda *a, **k: None

    def _send(line: str):
        e.sent.append(line)
        e.sent_ev.set()

    e._send = _send
    e._send_for = lambda born, line: _send(line) if born == e.gen else None
    return e


def _wait_until(pred, timeout: float = 5.0) -> bool:
    ev = threading.Event()
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        ev.wait(0.005)
    return pred()


class ResumeProgressDisplay(unittest.TestCase):
    def test_control_resume_updates_progress_and_live_before_first_pp(self):
        e = _make_batched_engine(2)
        e._ctl_mode = "batch"
        live = {"state": "reading", "prompt_read": 0}
        done_ev = threading.Event()

        def run():
            for _ in e._control(threading.Event(), lambda t: None, prompt_len=30000, live=live):
                pass
            done_ev.set()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        e.lines.put("RESUME 24576")
        self.assertTrue(_wait_until(lambda: live["prompt_read"] == 24576))
        self.assertEqual(e.progress, (24576, 30000))
        self.assertEqual(e.reused, 24576)

        e.lines.put("PP 28672 30000 1200 3413.0")
        e.lines.put("YIELDED 0 29000")
        e.lines.put("DONE 0 30000 1200.0 0.0 stop 0 0 24576")
        e.lines.put("BADM 0 0")
        self.assertTrue(done_ev.wait(2.0))
        t.join(2.0)
        self.assertEqual(live["prompt_read"], 29000)
        self.assertEqual(e.progress, (28672, 30000))

    def test_yielded_slot_preserves_prompt_read_across_bgen_reentry(self):
        e = _make_batched_engine(2)
        e.slot_busy[1] = True  # force A into BGEN on slot 0 first
        prompt_a = list(range(1, 30001))
        prompt_b = list(range(1, 201))
        done_a, done_b = threading.Event(), threading.Event()

        ta = threading.Thread(
            target=lambda: (list(e.generate_batched(prompt_a, 4, {}, threading.Event())), done_a.set()),
            daemon=True,
        )
        ta.start()
        self.assertTrue(_wait_until(lambda: any(s.startswith("BGEN 0 ") for s in e.sent)))

        e.lines.put("RESUME 12000")
        e.lines.put("PP 24576 30000 900 4500.0")
        self.assertTrue(_wait_until(lambda: e.slot_live[0] is not None and e.slot_live[0]["prompt_read"] == 24576))

        # Free slot 1 and submit short Request B so Request A triggers BYIELD 0 on next PP.
        e.slot_busy[1] = False
        tb = threading.Thread(
            target=lambda: (list(e.generate_batched(prompt_b, 4, {}, threading.Event())), done_b.set()),
            daemon=True,
        )
        tb.start()
        self.assertTrue(_wait_until(lambda: e.waiting >= 1))
        e.lines.put("PP 25524 30000 1000 4500.0")
        self.assertTrue(_wait_until(lambda: "BYIELD 0" in e.sent))

        # Engine honors BYIELD 0 at 25524 tokens; A releases ctl and B acquires ctl for slot 1.
        e.lines.put("YIELDED 0 25524")
        e.lines.put("DONE 0 30000 1000.0 0.0 cancel 0 0 12000")
        e.lines.put("BADM 0 0")
        self.assertTrue(_wait_until(lambda: any(s.startswith("BGEN 1 ") for s in e.sent)))

        # Yielded slot 0 keeps 25524 while B reads in slot 1.
        e.lines.put("PP 100 200 10 1000.0")
        self.assertTrue(_wait_until(lambda: e.slot_live[1] is not None and e.slot_live[1]["prompt_read"] == 100))
        self.assertEqual(e.slot_live[0]["prompt_read"], 25524)

        # Finish B -> A re-acquires ctl and sends its second BGEN 0 with prompt_read preserved at 25524.
        e.lines.put("T 9")
        e.lines.put("DONE 1 200 20.0 5.0 stop 0 0 0")
        e.lines.put("BADM 1 0")
        self.assertTrue(done_b.wait(2.0))
        self.assertTrue(_wait_until(lambda: sum(s.startswith("BGEN 0 ") for s in e.sent) == 2))
        self.assertEqual(e.slot_live[0]["prompt_read"], 25524)
        self.assertIsNone(e.progress)

        e.lines.put("T 10")
        e.lines.put("DONE 1 30000 1200.0 10.0 stop 0 0 25524")
        e.lines.put("BADM 0 0")
        self.assertTrue(done_a.wait(2.0))
        ta.join(2.0)
        tb.join(2.0)

    def test_solo_yield_populates_slot_live_and_preserves_prompt_read_on_bgen_reentry(self):
        e = _make_batched_engine(2)
        prompt_a = list(range(1, 30001))
        prompt_b = list(range(1, 201))
        done_a, done_b = threading.Event(), threading.Event()

        ta = threading.Thread(
            target=lambda: (list(e.generate_batched(prompt_a, 4, {}, threading.Event())), done_a.set()),
            daemon=True,
        )
        ta.start()
        self.assertTrue(_wait_until(lambda: any(s.startswith("GEN ") for s in e.sent)))

        e.lines.put("RESUME 18000")
        self.assertTrue(_wait_until(lambda: e.progress == (18000, 30000)))

        # Short Request B arrives; solo Request A yields into a reserved slot at 22000 tokens.
        tb = threading.Thread(
            target=lambda: (list(e.generate_batched(prompt_b, 4, {}, threading.Event())), done_b.set()),
            daemon=True,
        )
        tb.start()
        self.assertTrue(_wait_until(lambda: e.waiting >= 1))
        e.lines.put("PP 22000 30000 800 5000.0")
        self.assertTrue(_wait_until(lambda: any(s.startswith("BYIELD ") for s in e.sent)))
        yielded_slot = int([s for s in e.sent if s.startswith("BYIELD ")][0].split()[1])
        other_slot = 1 - yielded_slot

        e.lines.put(f"YIELDED {yielded_slot} 22000")
        e.lines.put("DONE 0 30000 800.0 0.0 cancel 0 0 18000")
        self.assertTrue(_wait_until(lambda: any(s.startswith(f"BGEN {other_slot} ") for s in e.sent)))

        # Even though solo never had slot_live before BYIELD, slot_live[yielded_slot] now holds 22000.
        self.assertIsNotNone(e.slot_live[yielded_slot])
        self.assertEqual(e.slot_live[yielded_slot]["prompt_read"], 22000)

        # Finish B -> A re-enters BGEN on yielded_slot with prompt_read starting at 22000 (never 0).
        e.lines.put("T 11")
        e.lines.put("DONE 1 200 10.0 5.0 stop 0 0 0")
        e.lines.put(f"BADM {other_slot} 0")
        self.assertTrue(done_b.wait(2.0))
        self.assertTrue(_wait_until(lambda: any(s.startswith(f"BGEN {yielded_slot} ") for s in e.sent)))
        self.assertEqual(e.slot_live[yielded_slot]["prompt_read"], 22000)

        e.lines.put("T 12")
        e.lines.put("DONE 1 30000 1000.0 10.0 stop 0 0 22000")
        e.lines.put(f"BADM {yielded_slot} 0")
        self.assertTrue(done_a.wait(2.0))
        ta.join(2.0)
        tb.join(2.0)


if __name__ == "__main__":
    unittest.main()

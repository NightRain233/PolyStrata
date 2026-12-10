"""Unit tests for opt-in TTRACE control lines, /v1/trace snapshot, and NVML extended counters."""

from __future__ import annotations

import collections
import ctypes
import json
import queue
import sys
import threading
import types
from pathlib import Path

TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import server, telemetry  # noqa: E402


def test_trace_events_args_opt_in(monkeypatch, tmp_path: Path) -> None:
    exe = tmp_path / "strata-poly"
    exe.write_bytes(b"binary with --trace-events flag")
    old_exe = tmp_path / "strata-poly-old"
    old_exe.write_bytes(b"binary without flag")

    monkeypatch.delenv("STRATA_TRACE_EVENTS", raising=False)
    assert server.trace_events_args(["--max-context", "8192"], str(exe)) == ["--max-context", "8192"]

    monkeypatch.setenv("STRATA_TRACE_EVENTS", "1")
    assert server.trace_events_args(["--max-context", "8192"], str(exe)) == [
        "--max-context",
        "8192",
        "--trace-events",
    ]
    assert server.trace_events_args(["--max-context", "8192"], str(old_exe)) == [
        "--max-context",
        "8192",
    ]


def test_trace_events_args_cfg_env_precedence(monkeypatch, tmp_path: Path) -> None:
    exe = tmp_path / "strata-poly"
    exe.write_bytes(b"binary with --trace-events flag")

    # cfg["env"]["STRATA_TRACE_EVENTS"] = "1" enables --trace-events even when os.environ is unset.
    monkeypatch.delenv("STRATA_TRACE_EVENTS", raising=False)
    assert server.trace_events_args(
        ["--max-context", "8192"], str(exe), {"env": {"STRATA_TRACE_EVENTS": "1"}}
    ) == ["--max-context", "8192", "--trace-events"]

    # cfg["env"]["STRATA_TRACE_EVENTS"] = "0" overrides os.environ = "1".
    monkeypatch.setenv("STRATA_TRACE_EVENTS", "1")
    assert server.trace_events_args(
        ["--max-context", "8192"], str(exe), {"env": {"STRATA_TRACE_EVENTS": "0"}}
    ) == ["--max-context", "8192"]

    # Unrelated cfg["env"] falls back to os.environ.
    assert server.trace_events_args(
        ["--max-context", "8192"], str(exe), {"env": {"OTHER_FLAG": "1"}}
    ) == ["--max-context", "8192", "--trace-events"]


def test_trace_snapshot_huge_bounds_and_malformed_events() -> None:
    svc = object.__new__(server.Service)
    svc.model = "inkling-2-mini"
    svc.backend = "metal"
    svc.api_key = svc.telemetry_key = None
    svc.status_lock = threading.Lock()
    svc.history = collections.deque()
    svc.reported_ctx = lambda: 32768
    good_ev = {"kind": "decode_window", "ts_ms": 2000, "dur_ms": 250.0, "tokens": 8}
    bad_dur_ev = {"kind": "decode_window", "ts_ms": 2100, "dur_ms": "not-a-number", "tokens": 4}
    bool_dur_ev = {"kind": "decode_window", "ts_ms": 2200, "dur_ms": True, "tokens": 4}
    svc.engine = types.SimpleNamespace(
        binary_trace_events=True,
        _trace_lock=threading.Lock(),
        trace_events=collections.deque(
            [
                {"kind": "decode_window", "ts_ms": True, "dur_ms": 100.0},
                {"kind": "decode_window", "ts_ms": float("nan"), "dur_ms": 100.0},
                {"kind": "decode_window", "ts_ms": float("inf"), "dur_ms": 100.0},
                good_ev,
                bad_dur_ev,
                bool_dur_ev,
            ]
        ),
    )

    # Normal window skips bool/non-finite ts_ms and tolerates malformed/bool dur_ms.
    snap = svc.trace_snapshot(since_ms=1900, until_ms=2300)
    assert snap["events"] == [good_ev, bad_dur_ev, bool_dur_ev]

    # Arbitrarily large integer bounds must never raise OverflowError (HTTP 200 with empty list).
    assert svc.trace_snapshot(since_ms=10**310)["events"] == []
    assert svc.trace_snapshot(until_ms=-(10**310))["events"] == []
    assert svc.trace_snapshot(since_ms=-(10**310), until_ms=10**310)["events"] == [good_ev, bad_dur_ev, bool_dur_ev]

    handler_type = server.make_handler(svc)
    handler = handler_type.__new__(handler_type)
    handler.path = f"/v1/trace?since_ms={10**310}&until_ms={-(10**310)}"
    handler._foreign_page = lambda **_: False
    sent = []
    handler._json = lambda code, body: sent.append((code, body))
    handler.do_GET()
    [(code, body)] = sent
    assert code == 200
    assert body["events"] == []


def test_pump_sets_binary_trace_events_on_live_ttrace() -> None:
    # Malformed line or stale proc must not flip binary_trace_events.
    eng_bad = server.StrataEngine("strata-poly", ["--max-context", "4096"], lazy=True)
    assert eng_bad.binary_trace_events is False
    eng_bad.lines = queue.Queue()
    eng_bad.slot_q = []
    eng_bad.slot_busy = []
    eng_bad.proc = types.SimpleNamespace(stdout=["TTRACE {not valid json\n"])
    eng_bad._pump()
    assert eng_bad.binary_trace_events is False
    assert len(eng_bad.trace_events) == 0

    # Valid live TTRACE sets binary_trace_events = True even when --trace-events was not in args.
    eng = server.StrataEngine("strata-poly", ["--max-context", "4096"], lazy=True)
    assert eng.binary_trace_events is False
    eng.lines = queue.Queue()
    eng.slot_q = []
    eng.slot_busy = []
    ev = {"kind": "decode_window", "ts_ms": 5000, "dur_ms": 250.0, "tokens": 6}
    eng.proc = types.SimpleNamespace(stdout=[f"TTRACE {json.dumps(ev)}\n"])
    eng._pump()
    assert eng.binary_trace_events is True
    assert list(eng.trace_events) == [ev]


def test_trace_snapshot_filters_live_events_and_fallback() -> None:
    svc = object.__new__(server.Service)
    svc.model = "inkling-2-mini"
    svc.backend = "cuda"
    svc.status_lock = threading.Lock()
    svc.history = collections.deque()
    svc.reported_ctx = lambda: 65536
    eng = types.SimpleNamespace(
        binary_trace_events=True,
        _trace_lock=threading.Lock(),
        trace_events=collections.deque(
            [
                {"kind": "pin_restore", "ts_ms": 1000, "dur_ms": 30.0, "reused": 6900},
                {"kind": "prefill_chunk", "ts_ms": 2000, "dur_ms": 500.0, "htod_bytes": 67108864},
                {"kind": "decode_window", "ts_ms": 3000, "dur_ms": 250.0, "tokens": 6},
            ]
        ),
    )
    svc.engine = eng

    snap = svc.trace_snapshot(since_ms=1500, until_ms=2600)
    assert snap["schema"] == "polystrata.trace/v1"
    assert snap["engine"]["binary_trace"] is True
    assert [e["kind"] for e in snap["events"]] == ["prefill_chunk"]

    # Fallback to history when binary emitted no TTRACE events.
    eng.trace_events.clear()
    eng.binary_trace_events = False
    svc.history.append(
        {
            "time": 10.0,
            "duration_s": 2.0,
            "prompt_tokens": 1200,
            "reused": 800,
            "prompt_read": 400,
            "prompt_ms": 500.0,
            "decode_ms": 1500.0,
            "engine_generated": 40,
            "finish": "stop",
            "hit_rate": 0.72,
            "pcie_share": 0.15,
        }
    )
    fallback = svc.trace_snapshot(since_ms=9000, until_ms=13000)
    assert len(fallback["events"]) == 1
    assert fallback["events"][0]["source"] == "history_fallback"
    assert fallback["events"][0]["reused"] == 800


def test_batch_decode_windows_reach_trace_endpoint_without_entering_slot_queues() -> None:
    event = {
        "kind": "decode_window",
        "ts_ms": 2000,
        "dur_ms": 250.0,
        "tokens": 3,
        "batch": True,
        "active_slots": 2,
        "steps": 1,
        "drafts_offered": 2,
        "drafts_accepted": 1,
        "htod_bytes": 16_777_216,
    }
    tail = {
        **event,
        "ts_ms": 2040,
        "dur_ms": 40.0,
        "tokens": 2,
        "drafts_accepted": 0,
    }
    eng = server.StrataEngine("strata-poly", ["--batch", "2", "--trace-events"], lazy=True)
    eng.lines = queue.Queue()
    eng.slot_q = [queue.Queue(), queue.Queue()]
    eng.slot_busy = [True, True]
    eng.proc = types.SimpleNamespace(stdout=[
        "BT 0 11\n",
        "BT 0 12\n",
        "BT 1 21\n",
        f"TTRACE {json.dumps(event)}\n",
        "BT 0 13\n",
        "BDONE 0 4 length 290.0\n",
        "BT 1 22\n",
        "BDONE 1 3 length 290.0\n",
        f"TTRACE {json.dumps(tail)}\n",
    ])
    eng._pump()

    assert list(eng.lines.queue) == [None]
    assert list(eng.slot_q[0].queue) == ["BT 0 11\n", "BT 0 12\n", "BT 0 13\n", "BDONE 0 4 length 290.0\n", None]
    assert list(eng.slot_q[1].queue) == ["BT 1 21\n", "BT 1 22\n", "BDONE 1 3 length 290.0\n", None]

    svc = object.__new__(server.Service)
    svc.engine = eng
    svc.model = "inkling-2-mini"
    svc.backend = "cuda"
    svc.api_key = svc.telemetry_key = None
    svc.reported_ctx = lambda: 4096
    handler_type = server.make_handler(svc)
    handler = handler_type.__new__(handler_type)
    handler.path = "/v1/trace?since_ms=1900&until_ms=2040"
    handler._foreign_page = lambda **_: False
    sent = []
    handler._json = lambda code, body: sent.append((code, body))
    handler.do_GET()

    [(code, body)] = sent
    assert code == 200
    assert body["schema"] == "polystrata.trace/v1"
    assert body["engine"]["binary_trace"] is True
    assert body["events"] == [event, tail]
    assert body["events"][0]["batch"] is True


def test_nvml_read_includes_mem_util_clocks_and_throttle() -> None:
    nvml = object.__new__(telemetry._Nvml)
    nvml.dev = ctypes.c_void_p(1)

    class _FakeLib:
        def nvmlDeviceGetUtilizationRates(self, dev, ptr):
            obj = ctypes.cast(ptr, ctypes.POINTER(telemetry._Nvml.Util)).contents
            obj.gpu = 64
            obj.memory = 41
            return 0

        def nvmlDeviceGetMemoryInfo(self, dev, ptr):
            obj = ctypes.cast(ptr, ctypes.POINTER(telemetry._Nvml.Mem)).contents
            obj.used = 6000 << 20
            obj.total = 8192 << 20
            obj.free = 2192 << 20
            return 0

        def nvmlDeviceGetTemperature(self, dev, sensor, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 67
            return 0

        def nvmlDeviceGetPowerUsage(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 78500
            return 0

        def nvmlDeviceGetEnforcedPowerLimit(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 105000
            return 0

        def nvmlDeviceGetCurrPcieLinkGeneration(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 4
            return 0

        def nvmlDeviceGetMaxPcieLinkGeneration(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 4
            return 0

        def nvmlDeviceGetCurrPcieLinkWidth(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 8
            return 0

        def nvmlDeviceGetMaxPcieLinkWidth(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = 8
            return 0

        def nvmlDeviceGetPcieThroughput(self, dev, counter, ptr):
            val = 6 * 1024 * 1024 if counter.value == 0 else 512 * 1024
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = val
            return 0

        def nvmlDeviceGetClockInfo(self, dev, kind, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint)).contents.value = (
                2400 if kind.value == 1 else 12000
            )
            return 0

        def nvmlDeviceGetCurrentClocksThrottleReasons(self, dev, ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_ulonglong)).contents.value = 0x4
            return 0

    nvml.lib = _FakeLib()
    reading = nvml.read()
    assert reading["util"] == 64
    assert reading["mem_util"] == 41
    assert reading["sm_clock_mhz"] == 2400
    assert reading["mem_clock_mhz"] == 12000
    assert reading["throttle_reasons"] == 0x4
    assert reading["pcie_tx_mb"] == 6144.0
    assert reading["pcie_rx_mb"] == 512.0


def test_trace_endpoint_auth_and_foreign_origin_safety() -> None:
    svc = object.__new__(server.Service)
    svc.model = "qwen4-35b-a3b"
    svc.backend = "metal"
    svc.api_key = "s3cret"
    svc.telemetry_key = "ro-secret"
    svc.cors_origins = set()
    svc.trusted_origins = set()
    svc.host_names = {"127.0.0.1", "localhost", "::1"}
    svc.status_lock = threading.Lock()
    svc.history = collections.deque()
    svc.reported_ctx = lambda: 24576
    svc.engine = types.SimpleNamespace(
        binary_trace_events=True,
        _trace_lock=threading.Lock(),
        trace_events=collections.deque([{"kind": "decode_window", "ts_ms": 1000, "dur_ms": 200.0, "tokens": 4}]),
    )
    handler_type = server.make_handler(svc)

    def _call(headers: dict[str, str], *, path: str = "/v1/trace"):
        h = handler_type.__new__(handler_type)
        h.path = path
        h.headers = headers
        h.client_address = ("127.0.0.1", 54321)
        h.close_connection = False
        sent: list[tuple[int, dict]] = []
        h._json = lambda code, body, **_: sent.append((code, body))
        h.do_GET()
        assert len(sent) == 1
        return sent[0]

    # Keyed server NEVER exposes /v1/trace unauthenticated (even on loopback)
    assert _call({})[0] == 401
    assert _call({"Authorization": "Bearer wrong"})[0] == 401
    assert _call({"Authorization": "Bearer s3cret"})[0] == 200
    assert _call({"x-api-key": "s3cret"})[0] == 200
    assert _call({"Authorization": "Bearer ro-secret"})[0] == 200

    # Unkeyed server allows loopback Monitor (same-origin / no Origin) and still blocks foreign Origin
    svc.api_key = ""
    svc.telemetry_key = ""
    code_ok, body_ok = _call({"Host": "127.0.0.1:8080"})
    assert code_ok == 200
    assert body_ok["schema"] == "polystrata.trace/v1"
    code_foreign, _ = _call({"Host": "127.0.0.1:8080", "Origin": "https://evil.example"})
    assert code_foreign == 403


def test_monitor_ttrace_viewer_structure_and_node_aggregation() -> None:
    import shutil
    import subprocess

    web = TERMINAL_DIR / "serve" / "web"
    html = (web / "index.html").read_text(encoding="utf-8")
    css = (web / "app.css").read_text(encoding="utf-8")
    js = (web / "app.js").read_text(encoding="utf-8")

    # 1) HTML & CSS structure contract (pure vanilla, zero vendor/chat deps)
    for needle in (
        'id="tab-btn-ttrace"',
        'data-tab="ttrace"',
        'id="ttrace"',
        'id="ttrace-toggle"',
        'id="ttrace-body"',
        'id="ttrace-kpis"',
        'id="ttrace-bars"',
        'id="ttrace-tabs"',
        'id="ttrace-refresh"',
        'id="ttrace-auto"',
        'id="ttrace-notice"',
        'id="ttrace-mode"',
    ):
        assert needle in html, f"missing {needle} in index.html"
    assert "web/vendor" not in html
    for css_needle in (
        ".ttrace-card",
        ".ttrace-stack",
        ".ttrace-seg--route",
        ".ttrace-seg--stage",
        ".ttrace-seg--cpu",
        ".ttrace-seg--other",
        '.ttrace-kpi[data-tone="danger"]',
        '.ttrace-kpi[data-tone="ok"]',
    ):
        assert css_needle in css, f"missing {css_needle} in app.css"

    # 2) App.js uses headers() for /v1/trace and stops timer when collapsed/off-tab
    assert 'fetch("v1/trace", {headers: headers()})' in js
    assert "stopTtraceTimer();" in js
    assert "const wantTtrace = name === \"ttrace\";" in js

    node = shutil.which("node")
    if not node:
        return

    # 3) JS syntax check
    subprocess.run([node, "--check", str(web / "app.js")], check=True, capture_output=True, text=True)

    # 4) Execute summarizeTtrace() directly in Node across binary TTRACE, fallback, empty, and malformed payloads
    start = js.index("function summarizeTtrace(")
    end = js.index("\n}\n", start) + 3
    fn_src = "const TTRACE_STALL_MS = 1500;\n" + js[start:end]

    payload_live = {
        "schema": "polystrata.trace/v1",
        "server_time_ms": 1700000005000,
        "engine": {"model": "qwen4-35b-a3b", "backend": "metal", "binary_trace": True, "max_context": 24576},
        "events": [
            {
                "kind": "prefill_chunk",
                "ts_ms": 1000,
                "dur_ms": 2000.0,
                "chunk_tokens": 200,
                "reused": 4000,
                "route_wait_ms": 200.0,
                "stage_wait_ms": 800.0,
                "cpu_ms": 300.0,
                "htod_bytes": 104857600,
                "batch_cached": 900,
                "batch_staged": 100,
            },
            {
                "kind": "prefill_chunk",
                "ts_ms": 1500,
                "dur_ms": 500.0,
                "chunk_tokens": 100,
                "reused": 4200,
                "route_wait_ms": 50.0,
                "stage_wait_ms": 100.0,
                "cpu_ms": 50.0,
                "htod_bytes": 10485760,
                "batch_cached": 400,
                "batch_staged": 100,
            },
            {
                "kind": "decode_window",
                "ts_ms": 2000,
                "dur_ms": 1800.0,
                "tokens": 6,
                "route_wait_ms": 200.0,
                "cpu_ms": 700.0,
                "gpu_experts": 180,
                "cpu_experts": 20,
                "swapped_experts": 12,
                "htod_bytes": 20971520,
            },
            {
                "kind": "decode_window",
                "ts_ms": 2500,
                "dur_ms": 400.0,
                "tokens": 10,
                "route_wait_ms": 40.0,
                "cpu_ms": 60.0,
                "gpu_experts": 290,
                "cpu_experts": 10,
                "swapped_experts": 0,
                "htod_bytes": 0,
            },
            {
                "kind": "request_done",
                "ts_ms": 3000,
                "dur_ms": 4700.0,
                "prompt_tokens": 4300,
                "reused": 4000,
                "prompt_read": 300,
                "prompt_ms": 2500.0,
                "generated": 40,
                "decode_ms": 2000.0,
                "finish": "stop",
            },
        ],
    }
    payload_fallback = {
        "schema": "polystrata.trace/v1",
        "server_time_ms": 1700000010000,
        "engine": {"model": "qwen4-35b-a3b", "backend": "metal", "binary_trace": False, "max_context": 24576},
        "events": [
            {
                "kind": "request_done",
                "source": "history_fallback",
                "ts_ms": 5000,
                "prompt_tokens": 1000,
                "reused": 900,
                "prompt_read": 100,
                "prompt_ms": 500.0,
                "generated": 25,
                "decode_ms": 1000.0,
                "finish": "stop",
            }
        ],
    }
    payload_empty = {"schema": "polystrata.trace/v1", "engine": {"binary_trace": False}, "events": []}

    script = (
        fn_src
        + "const out = {\n"
        + f"  live: summarizeTtrace({json.dumps(payload_live)}),\n"
        + f"  fb: summarizeTtrace({json.dumps(payload_fallback)}),\n"
        + f"  empty: summarizeTtrace({json.dumps(payload_empty)}),\n"
        + "  bad: summarizeTtrace({engine: {binary_trace: true}, events: [null, 'bad', {kind: 'decode_window', dur_ms: -5, tokens: NaN, cpu_ms: Infinity}]}),\n"
        + "};\nconsole.log(JSON.stringify(out));"
    )
    res = subprocess.run([node, "-e", script], check=True, capture_output=True, text=True)
    got = json.loads(res.stdout)

    live = got["live"]
    assert live["binary_trace"] is True
    assert live["has_live_ttrace"] is True
    assert live["total_requests"] == 1
    assert live["stall_count"] == 1
    assert live["max_decode_win_ms"] == 1800.0
    assert abs(live["decode_gpu_hit_pct"] - 94.0) < 1e-6  # (180+290)/(200+300) = 470/500 = 94%
    assert abs(live["avg_warm_prefill_tps"] - 120.0) < 1e-6  # 300 tok / 2.5s = 120 tok/s
    assert abs(live["avg_decode_tps"] - 20.0) < 1e-6  # 40 tok / 2.0s = 20 tok/s
    assert live["prefill"] == {
        "total_ms": 2500.0,
        "route_wait_ms": 250.0,
        "stage_wait_ms": 900.0,
        "cpu_ms": 350.0,
        "other_ms": 1000.0,
        "count": 2,
    }
    assert live["decode"] == {
        "total_ms": 2200.0,
        "route_wait_ms": 240.0,
        "cpu_ms": 760.0,
        "other_ms": 1200.0,
        "count": 2,
    }
    assert live["slowest_prefill"][0]["dur_ms"] == 2000.0
    assert abs(live["slowest_prefill"][0]["htod_mb"] - 100.0) < 1e-6
    assert abs(live["slowest_prefill"][0]["batch_cached_pct"] - 90.0) < 1e-6
    assert live["slowest_decode"][0]["dur_ms"] == 1800.0
    assert live["slowest_decode"][0]["is_stall"] is True
    assert live["slowest_decode"][1]["is_stall"] is False
    assert abs(live["recent_requests"][0]["reused_pct"] - (400000.0 / 4300.0)) < 1e-4

    fb = got["fb"]
    assert fb["binary_trace"] is False
    assert fb["has_live_ttrace"] is False
    assert fb["fallback_only"] is True
    assert fb["total_requests"] == 1
    assert abs(fb["avg_warm_prefill_tps"] - 200.0) < 1e-6
    assert abs(fb["avg_decode_tps"] - 25.0) < 1e-6

    empty = got["empty"]
    assert empty["has_live_ttrace"] is False
    assert empty["total_events"] == 0
    assert empty["stall_count"] == 0

    bad = got["bad"]
    assert bad["stall_count"] == 0
    assert bad["decode"]["cpu_ms"] == 0


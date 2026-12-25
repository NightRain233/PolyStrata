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

    # Explicit cfg["trace_events"] beats cfg["env"] and os.environ (both True and False).
    monkeypatch.setenv("STRATA_TRACE_EVENTS", "0")
    assert server.trace_events_args(
        ["--max-context", "8192"], str(exe), {"trace_events": True, "env": {"STRATA_TRACE_EVENTS": "0"}}
    ) == ["--max-context", "8192", "--trace-events"]

    monkeypatch.setenv("STRATA_TRACE_EVENTS", "1")
    assert server.trace_events_args(
        ["--max-context", "8192"], str(exe), {"trace_events": False, "env": {"STRATA_TRACE_EVENTS": "1"}}
    ) == ["--max-context", "8192"]
    assert "STRATA_TRACE_EVENTS" not in server.child_env(
        {"exe": str(exe), "trace_events": False, "env": {"STRATA_TRACE_EVENTS": "1"}}
    )

    # Explicit --trace-events in args always wins even when cfg["trace_events"] is False.
    assert server.trace_events_args(
        ["--max-context", "8192", "--trace-events"], str(exe), {"trace_events": False}
    ) == ["--max-context", "8192", "--trace-events"]


def test_trace_events_cli_and_runconfig(monkeypatch, tmp_path: Path) -> None:
    import contextlib
    import io
    import subprocess
    from serve import runconfig

    # runconfig exposes trace_events as an opt-in bool (default None -> False)
    view = runconfig.view({}, "strata-qwen4.json")
    entry = next(k for k in view["keys"] if k["key"] == "trace_events")
    assert entry["kind"] == "bool"
    assert entry["value"] is None
    new_on, changed = runconfig.apply({"exe": "strata-poly", "args": []}, {"trace_events": True})
    assert new_on["trace_events"] is True
    assert changed == ["trace_events"]
    new_off, _ = runconfig.apply(new_on, {"trace_events": False})
    assert new_off["trace_events"] is False
    new_default, _ = runconfig.apply(new_off, {"trace_events": None})
    assert "trace_events" not in new_default
    try:
        runconfig.apply({}, {"trace_events": "yes"})
        raise AssertionError("non-bool trace_events must be rejected")
    except ValueError:
        pass

    # server.py CLI advertises --trace-events
    help_out = subprocess.run(
        [sys.executable, str(TERMINAL_DIR / "serve" / "server.py"), "--help"],
        capture_output=True, text=True, check=True, timeout=15,
    ).stdout
    assert "--trace-events" in help_out

    # Invalid non-bool trace_events in config JSON exits with code 2
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text(json.dumps({"trace_events": "yes"}), encoding="utf-8")
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            server.main(["--engine", "mock", "--config", str(bad_cfg)])
            raise AssertionError("expected SystemExit(2)")
        except SystemExit as exc:
            assert exc.code == 2
    assert "trace_events" in err.getvalue()

    # --trace-events CLI flag sets cfg_overrides["trace_events"] = True even when config had trace_events=False
    good_cfg = tmp_path / "good.json"
    exe = tmp_path / "strata-poly"
    exe.write_bytes(b"binary with --trace-events")
    good_cfg.write_text(
        json.dumps({"exe": str(exe), "args": ["--max-context", "4096"], "trace_events": False}),
        encoding="utf-8",
    )
    seen_cfg: dict = {}

    class _StopEarly(Exception):
        pass

    def fake_serve(svc, *args, **kwargs):
        seen_cfg.update(svc.cfg_overrides)
        raise _StopEarly()

    monkeypatch.setattr(server, "serve", fake_serve)
    try:
        server.main(["--engine", "mock", "--config", str(good_cfg), "--port", "0", "--trace-events"])
    except _StopEarly:
        pass
    assert seen_cfg.get("trace_events") is True
    assert server.trace_events_args(["--max-context", "4096"], str(exe), {"trace_events": False, **seen_cfg}) == [
        "--max-context",
        "4096",
        "--trace-events",
    ]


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
                "stage_wait_ms": 150.0,
                "cpu_ms": 700.0,
                "gpu_experts": 180,
                "cpu_experts": 20,
                "swapped_experts": 12,
                "htod_bytes": 20971520,
                "active_slots": 2,
                "batch": True,
                "drafts_offered": 10,
                "drafts_accepted": 7,
            },
            {
                "kind": "decode_window",
                "ts_ms": 2500,
                "dur_ms": 400.0,
                "tokens": 10,
                "route_wait_ms": 40.0,
                "stage_wait_ms": 20.0,
                "cpu_ms": 60.0,
                "gpu_experts": 290,
                "cpu_experts": 10,
                "swapped_experts": 0,
                "htod_bytes": 0,
                "wide_cap": 4,
                "wide_backoffs": 1,
                "drafts_offered": 10,
                "drafts_accepted": 8,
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
                "drafts_offered": 20,
                "drafts_accepted": 15,
                "finish": "stop",
            },
            {
                "kind": "request_done",
                "ts_ms": 3100,
                "dur_ms": 1200.0,
                "generated": 20,
                "decode_ms": 1000.0,
                "batch": True,
                "slot": 1,
                "finish": "length",
            },
        ],
    }
    payload_req_drafts = {
        "schema": "polystrata.trace/v1",
        "server_time_ms": 1700000008000,
        "engine": {"model": "qwen4-35b-a3b", "backend": "metal", "binary_trace": True, "max_context": 24576},
        "events": [
            {"kind": "decode_window", "ts_ms": 1000, "dur_ms": 300.0, "tokens": 6, "route_wait_ms": 30.0, "cpu_ms": 70.0},
            {"kind": "request_done", "ts_ms": 2000, "generated": 12, "decode_ms": 600.0,
             "drafts_offered": 16, "drafts_accepted": 12, "finish": "stop"},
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

    def _fn_src(name: str) -> str:
        s = js.index(f"function {name}(")
        e = js.index("\n}\n", s) + 3
        return js[s:e]

    render_stubs = (
        "const TTRACE_STALL_MS = 1500;\n"
        "const els = {};\n"
        "const $ = (id) => (els[id] ||= {id, textContent: '', innerHTML: '', hidden: false, dataset: {}, className: '', querySelectorAll: () => []});\n"
        "const esc = (s) => String(s);\n"
        "const fmt = (n, d = 0) => (n == null ? '–' : Number(n).toFixed(d));\n"
        "const kfmt = (n) => String(n);\n"
        "const timeStr = (ms) => `T${ms}`;\n"
        "let ttraceSubTab = 'decode', lastTtrace = null, ttraceErr = null;\n"
        + _fn_src("summarizeTtrace")
        + _fn_src("renderTtraceBar")
        + _fn_src("renderTtraceTable")
        + _fn_src("renderTtrace")
    )

    script = (
        render_stubs
        + f"const liveSnap = {json.dumps(payload_live)};\n"
        + "lastTtrace = liveSnap;\n"
        + "ttraceSubTab = 'decode';\n"
        + "renderTtrace();\n"
        + "const decodeHtml = $('ttrace-table-wrap').innerHTML;\n"
        + "const barsHtml = $('ttrace-bars').innerHTML;\n"
        + "const kpisHtml = $('ttrace-kpis').innerHTML;\n"
        + "ttraceSubTab = 'requests';\n"
        + "renderTtraceTable(summarizeTtrace(liveSnap));\n"
        + "const reqHtml = $('ttrace-table-wrap').innerHTML;\n"
        + "const out = {\n"
        + "  live: summarizeTtrace(liveSnap),\n"
        + f"  reqDrafts: summarizeTtrace({json.dumps(payload_req_drafts)}),\n"
        + f"  fb: summarizeTtrace({json.dumps(payload_fallback)}),\n"
        + f"  empty: summarizeTtrace({json.dumps(payload_empty)}),\n"
        + "  bad: summarizeTtrace({engine: {binary_trace: true}, events: [null, 'bad', {kind: 'decode_window', dur_ms: -5, tokens: NaN, cpu_ms: Infinity}, {kind: 'request_done', batch: true}]}),\n"
        + "  decodeHtml, barsHtml, kpisHtml, reqHtml,\n"
        + "};\nconsole.log(JSON.stringify(out));"
    )
    res = subprocess.run([node, "-e", script], check=True, capture_output=True, text=True)
    got = json.loads(res.stdout)

    live = got["live"]
    assert live["binary_trace"] is True
    assert live["has_live_ttrace"] is True
    assert live["total_requests"] == 2
    assert live["stall_count"] == 1
    assert live["max_decode_win_ms"] == 1800.0
    assert abs(live["decode_gpu_hit_pct"] - 94.0) < 1e-6  # (180+290)/(200+300) = 470/500 = 94%
    assert abs(live["avg_warm_prefill_tps"] - 120.0) < 1e-6  # 300 tok / 2.5s = 120 tok/s
    assert abs(live["avg_decode_tps"] - 20.0) < 1e-6  # (40+20) tok / (2.0+1.0)s = 20 tok/s
    # Drafts aggregated from decode_window without double-counting request_done (15/20 = 75%)
    assert live["drafts_offered"] == 20
    assert live["drafts_accepted"] == 15
    assert abs(live["draft_accept_pct"] - 75.0) < 1e-6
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
        "stage_wait_ms": 170.0,
        "cpu_ms": 760.0,
        "other_ms": 1030.0,
        "count": 2,
    }
    assert live["slowest_prefill"][0]["dur_ms"] == 2000.0
    assert abs(live["slowest_prefill"][0]["htod_mb"] - 100.0) < 1e-6
    assert abs(live["slowest_prefill"][0]["batch_cached_pct"] - 90.0) < 1e-6
    assert live["slowest_decode"][0]["dur_ms"] == 1800.0
    assert live["slowest_decode"][0]["stage_wait_ms"] == 150.0
    assert live["slowest_decode"][0]["active_slots"] == 2
    assert live["slowest_decode"][0]["batch"] is True
    assert live["slowest_decode"][0]["drafts_accepted"] == 7
    assert live["slowest_decode"][0]["drafts_offered"] == 10
    assert live["slowest_decode"][0]["is_stall"] is True
    assert live["slowest_decode"][1]["is_stall"] is False
    assert live["slowest_decode"][1]["wide_cap"] == 4
    assert live["slowest_decode"][1]["wide_backoffs"] == 1
    # Recent requests sorted newest first: batch request_done (ts=3100) then solo (ts=3000)
    assert live["recent_requests"][0]["batch"] is True
    assert live["recent_requests"][0]["slot"] == 1
    assert live["recent_requests"][0]["prompt_tokens"] == 0
    assert live["recent_requests"][0]["reused_pct"] == 0
    assert abs(live["recent_requests"][1]["reused_pct"] - (400000.0 / 4300.0)) < 1e-4

    # Fallback to request_done drafts when decode_window has no draft counts
    req_d = got["reqDrafts"]
    assert req_d["drafts_offered"] == 16
    assert req_d["drafts_accepted"] == 12
    assert abs(req_d["draft_accept_pct"] - 75.0) < 1e-6

    # Rendered HTML verifies stage_wait, tokens, slots+batch, drafts, wide_cap/bk, Draft accept KPI & Decode stage_wait bar
    for needle in ("tokens", "slots", "stage_wait", "drafts", "wide_cap / bk", "150.0 ms", "7/10", "8/10", "4 / 1", "2 <span", "batch"):
        assert needle in got["decodeHtml"], f"missing {needle!r} in Slowest Decode HTML"
    assert "NaN" not in got["decodeHtml"] and "undefined" not in got["decodeHtml"]
    assert "Draft accept" in got["kpisHtml"] and "75.0%" in got["kpisHtml"]
    # Both Prefill and Decode bars carry stage_wait
    assert got["barsHtml"].count("ttrace-seg--stage") == 2
    assert "batch #1" in got["reqHtml"] and "15/20" in got["reqHtml"]
    assert "NaN" not in got["reqHtml"] and "undefined" not in got["reqHtml"]

    fb = got["fb"]
    assert fb["binary_trace"] is False
    assert fb["has_live_ttrace"] is False
    assert fb["fallback_only"] is True
    assert fb["total_requests"] == 1
    assert fb["draft_accept_pct"] is None
    assert abs(fb["avg_warm_prefill_tps"] - 200.0) < 1e-6
    assert abs(fb["avg_decode_tps"] - 25.0) < 1e-6

    empty = got["empty"]
    assert empty["has_live_ttrace"] is False
    assert empty["total_events"] == 0
    assert empty["stall_count"] == 0
    assert empty["draft_accept_pct"] is None

    bad = got["bad"]
    assert bad["stall_count"] == 0
    assert bad["decode"]["cpu_ms"] == 0
    assert bad["decode"]["stage_wait_ms"] == 0
    assert bad["recent_requests"][0]["batch"] is True
    assert bad["recent_requests"][0]["decode_tps"] is None


def test_dispatch_summary_survives_ring_eviction_and_window_filters() -> None:
    eng = server.StrataEngine("strata-poly", ["--max-context", "4096"], lazy=True)
    eng.lines = queue.Queue()
    eng.slot_q = []
    eng.slot_busy = []
    ds_ev = {
        "kind": "dispatch_summary",
        "ts_ms": 1000,
        "backend": "metal",
        "device": "Apple M4",
        "all_cached": False,
        "cached_experts": 64,
        "total_experts": 128,
        "batch_slots": 4,
        "autotune": {"enabled": True, "tier": "apple9-m4-16g", "gpu_cores": 10, "gpu_gen": 16},
        "paths": {"graphs": {"active": True, "reason": "ok"}},
        "downgrades": [],
    }
    lines = [f"TTRACE {json.dumps(ds_ev)}\n"]
    for i in range(4100):
        ev = {"kind": "decode_window", "ts_ms": 2000 + i, "dur_ms": 250.0, "tokens": 4, "req_id": f"req-{i}"}
        lines.append(f"TTRACE {json.dumps(ev)}\n")
    eng.proc = types.SimpleNamespace(stdout=lines)
    eng._pump()

    assert eng.binary_trace_events is True
    assert eng.dispatch_summary == ds_ev
    assert len(eng.trace_events) == 4096
    assert all(e.get("kind") != "dispatch_summary" for e in eng.trace_events)

    svc = object.__new__(server.Service)
    svc.model = "qwen4-35b-a3b"
    svc.backend = "metal"
    svc.status_lock = threading.Lock()
    svc.history = collections.deque()
    svc.reported_ctx = lambda: 32768
    svc.engine = eng

    # Narrow time window and empty time window still return top-level dispatch_summary.
    snap = svc.trace_snapshot(since_ms=6090, until_ms=6099)
    assert snap["schema"] == "polystrata.trace/v1"
    assert snap["dispatch_summary"] == ds_ev
    assert len(snap["events"]) == 10

    empty_snap = svc.trace_snapshot(since_ms=999999, until_ms=1000000)
    assert empty_snap["schema"] == "polystrata.trace/v1"
    assert empty_snap["dispatch_summary"] == ds_ev
    assert empty_snap["events"] == []

    # History fallback propagates req_id when present on history record.
    eng.trace_events.clear()
    eng.binary_trace_events = False
    svc.history.append({
        "id": "chatcmpl-hist-1",
        "time": 100.0,
        "prompt_tokens": 128,
        "reused": 64,
        "prompt_read": 64,
        "prompt_ms": 50.0,
        "output_tokens": 16,
        "decode_ms": 200.0,
        "finish": "stop",
    })
    fb_snap = svc.trace_snapshot()
    assert len(fb_snap["events"]) == 1
    assert fb_snap["events"][0]["source"] == "history_fallback"
    assert fb_snap["events"][0]["req_id"] == "chatcmpl-hist-1"


def test_pump_slow_step_and_req_id_key() -> None:
    eng = server.StrataEngine("strata-poly", ["--max-context", "4096"], lazy=True)
    eng.lines = queue.Queue()
    eng.slot_q = []
    eng.slot_busy = []
    slow_ev = {
        "kind": "slow_step",
        "ts_ms": 9000,
        "dur_ms": 84.5,
        "mode": "solo",
        "exec_ms": 72.1,
        "draft_ms": 4.2,
        "verify_ms": 60.0,
        "commit_ms": 7.9,
        "host_gap_ms": 12.4,
        "active_slots": 1,
        "rows": 8,
        "tokens": 5,
        "graph_hits": 1,
        "graph_rebuilds": 0,
        "deferred_experts": 2,
        "multi_bell_serves": 1,
        "multi_bell_deferred": 1,
        "req_id": "req-42",
    }
    eng.proc = types.SimpleNamespace(stdout=[f"TTRACE {json.dumps(slow_ev)}\n"])
    eng._pump()
    assert eng.binary_trace_events is True
    assert list(eng.trace_events) == [slow_ev]

    cancel = types.SimpleNamespace(_strata_request_id="req_ok.1:2-3")
    eng.info = {"req_id": 1}
    eng.split_engine = False
    eng.hy4_engine = False
    assert eng.req_id_key(cancel) == " req_id=req_ok.1:2-3"
    eng.split_engine = True
    assert eng.req_id_key(cancel) == ""
    eng.split_engine = False
    eng.hy4_engine = True
    assert eng.req_id_key(cancel) == ""
    eng.hy4_engine = False
    eng.info = {}
    assert eng.req_id_key(cancel) == ""
    eng.info = {"req_id": 1}
    assert eng.req_id_key(types.SimpleNamespace(_strata_request_id="bad\"id")) == ""
    assert eng.req_id_key(types.SimpleNamespace(_strata_request_id="a" * 65)) == ""


def test_monitor_js_backward_compatible_with_ttrace_v2() -> None:
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        return

    web = TERMINAL_DIR / "serve" / "web"
    js = (web / "app.js").read_text(encoding="utf-8")

    def _fn_src(name: str) -> str:
        s = js.index(f"function {name}(")
        e = js.index("\n}\n", s) + 3
        return js[s:e]

    payload_v2 = {
        "schema": "polystrata.trace/v1",
        "server_time_ms": 1700000015000,
        "engine": {"model": "qwen4-35b-a3b", "backend": "metal", "binary_trace": True, "max_context": 24576},
        "dispatch_summary": {
            "kind": "dispatch_summary",
            "ts_ms": 1000,
            "backend": "metal",
            "device": "Apple M4",
            "all_cached": False,
            "cached_experts": 64,
            "total_experts": 128,
            "batch_slots": 4,
            "autotune": {"enabled": True, "tier": "apple9-m4-16g", "gpu_cores": 10, "gpu_gen": 16},
            "paths": {
                "graphs": {"active": True, "reason": "ok"},
                "doorbell": {"active": True, "reason": "ok", "detail": "solo+batch"},
            },
            "downgrades": [],
        },
        "events": [
            {
                "kind": "dispatch_summary",
                "ts_ms": 1000,
                "backend": "metal",
                "device": "Apple M4",
                "all_cached": False,
                "cached_experts": 64,
                "total_experts": 128,
                "batch_slots": 4,
                "autotune": {"enabled": True, "tier": "apple9-m4-16g", "gpu_cores": 10, "gpu_gen": 16},
                "paths": {"graphs": {"active": True, "reason": "ok"}},
                "downgrades": [],
            },
            {
                "kind": "pin_restore",
                "ts_ms": 1100,
                "dur_ms": 14.3,
                "total_dur_ms": 18.5,
                "reused": 4096,
                "prompt_tokens": 4200,
                "branch_ms": 2.1,
                "cut_ms": 0.4,
                "kv_cow_hit": 1,
                "queue_wait_ms": 1.2,
                "gdn_restore_ms": 3.4,
                "copy_seq_ms": 3.6,
                "kv_trim_ms": 0.6,
                "req_id": "req-1",
            },
            {
                "kind": "slow_step",
                "ts_ms": 1500,
                "dur_ms": 95.0,
                "mode": "solo",
                "exec_ms": 80.0,
                "draft_ms": 5.0,
                "verify_ms": 70.0,
                "commit_ms": 5.0,
                "host_gap_ms": 15.0,
                "active_slots": 1,
                "rows": 8,
                "tokens": 4,
                "deferred_experts": 1,
                "multi_bell_serves": 2,
                "multi_bell_deferred": 1,
                "graph_hits": 1,
                "graph_rebuilds": 0,
                "req_id": "req-1",
            },
            {
                "kind": "decode_window",
                "ts_ms": 2000,
                "dur_ms": 300.0,
                "tokens": 12,
                "steps": 4,
                "step_ms_max": 95.0,
                "step_ms_p95": 95.0,
                "draft_ms": 20.0,
                "verify_ms": 240.0,
                "commit_ms": 16.0,
                "host_gap_ms": 24.0,
                "rss_mib": 11200.5,
                "swap_used_mib": 128.0,
                "gpu_experts": 190,
                "cpu_experts": 10,
                "deferred_experts": 2,
                "multi_bell_serves": 4,
                "multi_bell_deferred": 1,
                "graph_hits": 4,
                "graph_rebuilds": 0,
                "route_wait_ms": 15.0,
                "stage_wait_ms": 10.0,
                "cpu_ms": 40.0,
                "drafts_offered": 16,
                "drafts_accepted": 12,
                "req_id": "req-1",
                "req_ids": ["req-1"],
            },
            {
                "kind": "request_done",
                "ts_ms": 2100,
                "dur_ms": 400.0,
                "prompt_tokens": 4200,
                "reused": 4096,
                "prompt_read": 104,
                "prompt_ms": 100.0,
                "copy_seq_ms": 1.5,
                "generated": 12,
                "decode_ms": 300.0,
                "drafts_offered": 16,
                "drafts_accepted": 12,
                "finish": "stop",
                "req_id": "req-1",
            },
        ],
    }

    script = (
        "const TTRACE_STALL_MS = 1500;\n"
        "const els = {};\n"
        "const $ = (id) => (els[id] ||= {id, textContent: '', innerHTML: '', hidden: false, dataset: {}, className: '', querySelectorAll: () => []});\n"
        "const esc = (s) => String(s);\n"
        "const fmt = (n, d = 0) => (n == null ? '–' : Number(n).toFixed(d));\n"
        "const kfmt = (n) => String(n);\n"
        "const timeStr = (ms) => `T${ms}`;\n"
        "let ttraceSubTab = 'decode', lastTtrace = null, ttraceErr = null;\n"
        + _fn_src("summarizeTtrace")
        + _fn_src("renderTtraceBar")
        + _fn_src("renderTtraceTable")
        + _fn_src("renderTtrace")
        + f"const snap = {json.dumps(payload_v2)};\n"
        + "lastTtrace = snap;\n"
        + "renderTtrace();\n"
        + "const decodeHtml = $('ttrace-table-wrap').innerHTML;\n"
        + "ttraceSubTab = 'requests';\n"
        + "renderTtraceTable(summarizeTtrace(snap));\n"
        + "const reqHtml = $('ttrace-table-wrap').innerHTML;\n"
        + "console.log(JSON.stringify({sum: summarizeTtrace(snap), decodeHtml, reqHtml}));\n"
    )
    res = subprocess.run([node, "-e", script], check=True, capture_output=True, text=True)
    got = json.loads(res.stdout)
    s = got["sum"]
    assert s["binary_trace"] is True
    assert s["has_live_ttrace"] is True
    assert s["total_requests"] == 1
    assert s["decode"]["count"] == 1
    assert abs(s["decode_gpu_hit_pct"] - 95.0) < 1e-6
    assert s["drafts_offered"] == 16
    assert s["drafts_accepted"] == 12
    assert "NaN" not in got["decodeHtml"] and "undefined" not in got["decodeHtml"]
    assert "NaN" not in got["reqHtml"] and "undefined" not in got["reqHtml"]


def test_find_unknown_strata_envs_against_real_register(tmp_path: Path) -> None:
    import re
    from serve import trace_env_audit

    reg_path = TERMINAL_DIR / "data" / "settings-register.json"
    assert reg_path.is_file()

    # Known active registered engine STRATA_* vars + valid server/CLI/launcher vars produce [].
    clean_env = {
        "PATH": "/usr/bin",
        "STRATA_TRACE_EVENTS": "1",
        "STRATA_TRACE_SLOW_STEP_MS": "50",
        "STRATA_POLY_GR_NORM_Q8_FUSED": "1",
        "STRATA_POLY_GR_MMA": "0",
        "STRATA_POLY_BCO_WARM_RESUME": "1",
        "STRATA_POLY_BCO_CHUNK": "1",
        "STRATA_METAL_QSA_A10_COW": "1",
        "STRATA_METAL_QSA_A9_COW_FAST": "1",
        "STRATA_API_KEY": "secret-key",
        "STRATA_OFFLINE": "1",
        "STRATA_SLO_LOG": "/tmp/slo.jsonl",
        "STRATA_COALESCE_PREFILL": "1",
        "STRATA_DECODE_QUANTUM": "8",
        "STRATA_LIFELINE": "1",
        "STRATA_BACKTRACE": "1",
        "STRATA_POLY_CONV_CACHE_MIB": "2048",
        "STRATA_SYCL_BIN": "/opt/sycl/strata",
        "STRATA_SYCL_ROOT": "/opt/intel/oneapi",
        "STRATA_SYCL_A770_FAST": "1",
    }
    assert trace_env_audit.find_unknown_strata_envs(clean_env, reg_path) == []
    assert server.find_unknown_strata_envs(clean_env, reg_path) == []

    # Codebase-wide zero-false-positive regression check: every real STRATA_* read in non-test
    # terminal/serve, terminal/strata_cli, terminal/strata_control, terminal/tools, and terminal/setup.py
    # must produce 0 unknown warnings.
    name_re = re.compile(r"\bSTRATA_[A-Z0-9_]+[A-Z0-9]\b")
    repo_vars: set[str] = set()
    scan_roots = [
        TERMINAL_DIR / "serve",
        TERMINAL_DIR / "strata_cli",
        TERMINAL_DIR / "strata_control",
        TERMINAL_DIR / "tools",
        TERMINAL_DIR / "setup.py",
    ]
    for root in scan_roots:
        files = [root] if root.is_file() else [p for p in root.rglob("*.py") if p.is_file()]
        for py in files:
            if py.name.startswith("test_") or "/tests/" in py.as_posix():
                continue
            repo_vars.update(name_re.findall(py.read_text(encoding="utf-8", errors="ignore")))
    assert len(repo_vars) >= 60
    false_positives = trace_env_audit.find_unknown_strata_envs({k: "1" for k in repo_vars}, reg_path)
    assert false_positives == [], f"false-positive unknown STRATA_* vars: {false_positives}"

    # Engine-prefix typos, empty/zero-valued unknown engine vars, and retired vars (engine & non-engine)
    # are detected deterministically with helpful suggestions.
    bad_env = {
        **clean_env,
        "STRATA_POLY_BCO_WARM_RESUM": "1",
        "STRATA_METAL_QSA_A9_COW_FST": "1",
        "STRATA_POLY_Q4_GR_MMA": "0",
        "STRATA_CUDA_TOTALLY_BOGUS_XYZ": "",
        "STRATA_DF2_GATE": "1",
        "STRATA_METAL_PARTIAL": "1",
    }
    found = trace_env_audit.find_unknown_strata_envs(bad_env, reg_path)
    assert found is not None
    by_name = {item["name"]: item for item in found}
    assert [item["name"] for item in found] == sorted(by_name)
    assert by_name["STRATA_POLY_BCO_WARM_RESUM"]["suggestion"] == "STRATA_POLY_BCO_WARM_RESUME"
    assert by_name["STRATA_METAL_QSA_A9_COW_FST"]["suggestion"] == "STRATA_METAL_QSA_A9_COW_FAST"
    assert by_name["STRATA_POLY_Q4_GR_MMA"]["suggestion"] == "STRATA_POLY_GR_MMA"
    assert by_name["STRATA_CUDA_TOTALLY_BOGUS_XYZ"]["suggestion"] is None
    assert by_name["STRATA_DF2_GATE"]["suggestion"] is None
    assert by_name["STRATA_DF2_GATE"].get("retired_in")
    assert by_name["STRATA_METAL_PARTIAL"]["suggestion"] is None
    assert by_name["STRATA_METAL_PARTIAL"].get("retired_in")

    # Missing or malformed settings-register.json degrades gracefully without raising.
    assert trace_env_audit.find_unknown_strata_envs(bad_env, tmp_path / "missing.json") is None
    broken = tmp_path / "broken.json"
    broken.write_text("{not-json", encoding="utf-8")
    assert trace_env_audit.find_unknown_strata_envs(bad_env, broken) is None
    wrong_shape = tmp_path / "wrong.json"
    wrong_shape.write_text(json.dumps({"settings": "not-a-list"}), encoding="utf-8")
    assert trace_env_audit.find_unknown_strata_envs(bad_env, wrong_shape) is None


def test_trace_events_enabled_validates_args_and_env() -> None:
    from serve import trace_env_audit

    # Non-sequence or string/bytes args must not raise TypeError or substring-match "--trace-events".
    assert trace_env_audit.trace_events_enabled(cfg={}, environ={}, args=None) is False
    assert trace_env_audit.trace_events_enabled(cfg={}, environ={}, args=123) is False  # type: ignore[arg-type]
    assert trace_env_audit.trace_events_enabled(cfg={}, environ={}, args="--no-trace-events") is False
    assert trace_env_audit.trace_events_enabled(cfg={}, environ={}, args="--trace-events") is False
    assert trace_env_audit.trace_events_enabled(cfg={}, environ={}, args=b"--trace-events") is False  # type: ignore[arg-type]
    assert trace_env_audit.trace_events_enabled(cfg={}, environ={}, args=["--no-trace-events"]) is False
    assert trace_env_audit.trace_events_enabled(cfg={}, environ={}, args=["--trace-events"]) is True
    assert trace_env_audit.trace_events_enabled(cfg={}, environ={"STRATA_TRACE_EVENTS": None}) is False  # type: ignore[dict-item]
    assert trace_env_audit.trace_events_enabled(cfg={}, environ={"STRATA_TRACE_EVENTS": " ON "}) is True


def test_env_audit_startup_opt_in_zero_emission_and_trace_stream(monkeypatch, tmp_path: Path) -> None:
    import contextlib
    import io
    import time
    from serve import trace_env_audit

    reg_path = TERMINAL_DIR / "data" / "settings-register.json"
    ring: collections.deque = collections.deque(maxlen=4096)
    lock = threading.Lock()
    err = io.StringIO()

    # When STRATA_TRACE_EVENTS is OFF, do NOTHING (no register read, no event, no stderr).
    called = []
    orig_find = trace_env_audit.find_unknown_strata_envs

    def spy_find(*args, **kwargs):
        called.append((args, kwargs))
        return orig_find(*args, **kwargs)

    monkeypatch.setattr(trace_env_audit, "find_unknown_strata_envs", spy_find)
    ev_off = trace_env_audit.audit_startup_envs(
        {"STRATA_POLY_BCO_WARM_RESUM": "1"},
        cfg={},
        args=(),
        register_path=reg_path,
        trace_events=ring,
        trace_lock=lock,
        stderr=err,
    )
    assert ev_off is None
    assert called == []
    assert len(ring) == 0
    assert err.getvalue() == ""

    # When STRATA_TRACE_EVENTS=1 is ON, emit env_audit event + concise 1-line stderr warning (never leaking values).
    ev_on = trace_env_audit.audit_startup_envs(
        {"STRATA_TRACE_EVENTS": "1", "STRATA_POLY_BCO_WARM_RESUM": "SUPER_SECRET_VALUE", "STRATA_API_KEY": "TOP_SECRET"},
        cfg={"env": {"STRATA_POLY_Q4_GR_MMA": "1"}},
        args=(),
        register_path=reg_path,
        trace_events=ring,
        trace_lock=lock,
        stderr=err,
        ts_ms=1700000005555,
    )
    assert len(called) == 1
    assert ev_on == {
        "kind": "env_audit",
        "ts_ms": 1700000005555,
        "unknown_strata_envs": [
            {"name": "STRATA_POLY_BCO_WARM_RESUM", "suggestion": "STRATA_POLY_BCO_WARM_RESUME"},
            {"name": "STRATA_POLY_Q4_GR_MMA", "suggestion": "STRATA_POLY_GR_MMA"},
        ],
    }
    assert list(ring) == [ev_on]
    warn_lines = [ln for ln in err.getvalue().splitlines() if ln.strip()]
    assert len(warn_lines) == 1
    assert "STRATA_POLY_BCO_WARM_RESUM" in warn_lines[0]
    assert "STRATA_POLY_BCO_WARM_RESUME" in warn_lines[0]
    assert "STRATA_POLY_Q4_GR_MMA" in warn_lines[0]
    assert "STRATA_API_KEY" not in warn_lines[0]
    assert "SUPER_SECRET_VALUE" not in warn_lines[0]
    assert "TOP_SECRET" not in warn_lines[0]

    # Service.record_env_audit attaches to ring without timestamp inversion relative to dispatch_summary,
    # preserves history_fallback when no non-audit engine events exist, and survives ring eviction.
    eng = server.StrataEngine("strata-poly", ["--max-context", "4096", "--trace-events"], lazy=True)
    svc = object.__new__(server.Service)
    svc.model = "qwen4-35b-a3b"
    svc.backend = "metal"
    svc.status_lock = threading.Lock()
    svc.history = collections.deque(
        [
            {
                "id": "chatcmpl-fb-1",
                "time": 1700000006.0,
                "prompt_tokens": 256,
                "reused": 128,
                "prompt_read": 128,
                "prompt_ms": 40.0,
                "output_tokens": 16,
                "decode_ms": 160.0,
                "finish": "stop",
            }
        ]
    )
    svc.reported_ctx = lambda: 32768
    svc.env_audit = None
    svc.engine = eng
    svc.record_env_audit(ev_on)

    # With only env_audit in eng.trace_events (e.g. engine without native TTRACE), history_fallback still runs.
    snap_fb = svc.trace_snapshot()
    assert snap_fb["env_audit"] == ev_on
    assert [e["kind"] for e in snap_fb["events"]] == ["env_audit", "request_done"]
    assert snap_fb["events"][1]["source"] == "history_fallback"
    assert snap_fb["events"][1]["req_id"] == "chatcmpl-fb-1"
    assert snap_fb["events"][0]["ts_ms"] <= snap_fb["events"][1]["ts_ms"]

    # When dispatch_summary arrived with a newer ts_ms before record_env_audit, timestamps stay non-decreasing.
    eng2 = server.StrataEngine("strata-poly", ["--max-context", "4096", "--trace-events"], lazy=True)
    ds_later = {"kind": "dispatch_summary", "ts_ms": 1700000007000, "backend": "metal", "paths": {}, "downgrades": []}
    eng2.trace_events.append(ds_later)
    eng2.dispatch_summary = ds_later
    svc.engine = eng2
    svc.record_env_audit(ev_on)
    snap_ordered = svc.trace_snapshot()
    assert [e["kind"] for e in snap_ordered["events"]] == ["env_audit", "dispatch_summary"]
    assert snap_ordered["events"][0]["ts_ms"] <= snap_ordered["events"][1]["ts_ms"]

    # Evict env_audit from the 4096-entry ring buffer; top-level snap["env_audit"] still survives.
    for i in range(4100):
        eng2.trace_events.append({"kind": "decode_window", "ts_ms": 1700000010000 + i, "dur_ms": 100.0, "tokens": 4})
    assert all(e.get("kind") != "env_audit" for e in eng2.trace_events)
    snap_evicted = svc.trace_snapshot(since_ms=1700000014090, until_ms=1700000014099)
    assert snap_evicted["env_audit"] == ev_on

    # End-to-end server.main: OFF emits nothing; --trace-events emits env_audit once and preserves history_fallback.
    class _StopEarly(Exception):
        pass

    captured: list[object] = []

    def fake_serve(service, *args, **kwargs):
        captured.append(service)
        raise _StopEarly()

    monkeypatch.setattr(server, "serve", fake_serve)
    monkeypatch.delenv("STRATA_TRACE_EVENTS", raising=False)
    monkeypatch.setenv("STRATA_POLY_BCO_WARM_RESUM", "1")
    monkeypatch.setenv("STRATA_API_KEY", "do-not-warn-or-leak")

    err_off = io.StringIO()
    with contextlib.redirect_stderr(err_off):
        try:
            server.main(["--engine", "mock", "--port", "0"])
        except _StopEarly:
            pass
    assert len(captured) == 1
    assert getattr(captured[0], "env_audit", None) is None
    assert "STRATA_POLY_BCO_WARM_RESUM" not in err_off.getvalue()

    captured.clear()
    err_on = io.StringIO()
    with contextlib.redirect_stderr(err_on):
        try:
            server.main(["--engine", "mock", "--port", "0", "--trace-events"])
        except _StopEarly:
            pass
    assert len(captured) == 1
    svc_on = captured[0]
    assert isinstance(svc_on.env_audit, dict)
    assert svc_on.env_audit["kind"] == "env_audit"
    assert [x["name"] for x in svc_on.env_audit["unknown_strata_envs"]] == ["STRATA_POLY_BCO_WARM_RESUM"]
    assert "STRATA_POLY_BCO_WARM_RESUM" in err_on.getvalue()
    assert "STRATA_API_KEY" not in err_on.getvalue()
    assert "do-not-warn-or-leak" not in err_on.getvalue()
    svc_on.history.append(
        {
            "id": "chatcmpl-mock-1",
            "time": time.time(),
            "prompt_tokens": 32,
            "reused": 0,
            "prompt_read": 32,
            "prompt_ms": 5.0,
            "output_tokens": 8,
            "decode_ms": 20.0,
            "finish": "stop",
        }
    )
    snap_mock = svc_on.trace_snapshot()
    assert snap_mock["env_audit"] == svc_on.env_audit
    assert [e["kind"] for e in snap_mock["events"]] == ["env_audit", "request_done"]
    assert snap_mock["events"][1]["source"] == "history_fallback"


def test_pin_restore_passthrough_dur_ms_and_total_dur_ms() -> None:
    eng = server.StrataEngine("strata-poly", ["--max-context", "4096", "--trace-events"], lazy=True)
    eng.lines = queue.Queue()
    eng.slot_q = []
    eng.slot_busy = []
    pin_ev = {
        "kind": "pin_restore",
        "ts_ms": 4200,
        "dur_ms": 11.25,
        "total_dur_ms": 15.80,
        "reused": 2048,
        "prompt_tokens": 2100,
        "branch_ms": 1.50,
        "cut_ms": 0.30,
        "kv_cow_hit": 1,
        "queue_wait_ms": 0.90,
        "gdn_restore_ms": 2.10,
        "copy_seq_ms": 3.25,
        "kv_trim_ms": 1.30,
        "req_id": "req-pin-1",
    }
    eng.proc = types.SimpleNamespace(stdout=[f"TTRACE {json.dumps(pin_ev)}\n"])
    eng._pump()

    assert eng.binary_trace_events is True
    assert list(eng.trace_events) == [pin_ev]

    svc = object.__new__(server.Service)
    svc.engine = eng
    svc.model = "qwen4-35b-a3b"
    svc.backend = "metal"
    svc.status_lock = threading.Lock()
    svc.history = collections.deque()
    svc.reported_ctx = lambda: 32768
    snap = svc.trace_snapshot(since_ms=4000, until_ms=4500)
    assert len(snap["events"]) == 1
    got = snap["events"][0]
    assert got["kind"] == "pin_restore"
    assert got["dur_ms"] == 11.25
    assert got["total_dur_ms"] == 15.80
    assert got["kv_trim_ms"] == 1.30
    assert got["copy_seq_ms"] == 3.25
    assert got["req_id"] == "req-pin-1"





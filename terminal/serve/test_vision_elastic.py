"""The elastic image encoder (the vision section's "elastic": true with "vram_elastic"): the first picture makes the
expert cache keep the encoder's VRAM free and then starts it, later pictures use it as it is, an idle encoder stops and
the cache takes its VRAM back, a POST /v1/vram reserve stacks on the encoder's share, and the engine's load never starts
it on its own."""
import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, ClientGone, EngineDied, ModelBusy, QueueWaitExpired, Service, Vision
from serve.test_vram import VramEngine

ROOT = Path(__file__).resolve().parents[1]
IMAGE = {"type": "image", "source": "x.png"}


class ElasticVision:
    """An encoder process stand-in: starts, stops, and turns every picture into three image tokens."""
    def __init__(self, d, elastic=True):
        self.elastic, self.elastic_mib, self.elastic_idle_s = elastic, 2048, 60.0
        self.up, self.starts, self.unloads = False, 0, 0
        self.dir = Path(d)
        self.rows = self.dir / "img.sve"
        self.rows.write_bytes(b"rows")

    def alive(self):
        return self.up

    def restart(self):
        self.up, self.starts = True, self.starts + 1

    def unload(self):
        self.up, self.unloads = False, self.unloads + 1

    def encode(self, source):
        assert self.up, "a picture reached an encoder that was not started"
        return self.rows, 3


class Elastic(unittest.TestCase):
    def setUp(self):
        d = tempfile.mkdtemp()
        self.tok = ByteTokenizer()
        self.engine = VramEngine(self.tok)
        self.engine.loaded = True
        self.vision = ElasticVision(d)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=self.vision)
        self.svc.free_vram_mib = lambda: None               # (not this PC's card)
        self.addCleanup(self.drop_embeddings)

    def drop_embeddings(self):
        path = getattr(getattr(self.svc, "embeddings", None), "path", None)
        if path is not None:
            path.unlink(missing_ok=True)

    def picture(self):
        self.svc.prepare([{"role": "user", "content": [{"type": "text", "text": "what is it"}, IMAGE]}], None, {})

    def test_the_first_picture_makes_room_then_starts_the_encoder(self):
        self.picture()
        self.assertEqual(self.engine.calls, [2048])         # the cache keeps the encoder's share free first
        self.assertEqual(self.vision.starts, 1)
        self.assertTrue(self.svc.vision_held)
        self.picture()                                      # the next one uses the running encoder
        self.assertEqual(self.engine.calls, [2048])
        self.assertEqual(self.vision.starts, 1)

    def test_an_idle_encoder_stops_and_the_cache_grows_back_whole(self):
        self.picture()
        self.assertEqual(self.svc._vision_idle_down(), "busy")             # a picture came just now
        self.svc.last_image_at = time.time() - 61
        with self.svc.fifo:                                                # a request holds the turn
            self.assertEqual(self.svc._vision_idle_down(), "busy")
        self.assertEqual(self.svc._vision_idle_down(), "down")
        self.assertFalse(self.vision.up)
        self.assertFalse(self.svc.vision_held)
        self.assertEqual(self.engine.calls, [2048, 0])      # 0, not None: the full size, not the start's reserve
        self.assertEqual(self.svc._vision_idle_down(), "nothing")
        self.picture()                                      # and the next picture starts it again
        self.assertEqual(self.vision.starts, 2)
        self.assertEqual(self.engine.calls, [2048, 0, 2048])

    def test_a_vram_reserve_stacks_on_the_encoders_share(self):
        self.svc.vram(4000)
        self.picture()
        self.assertEqual(self.engine.calls, [4000, 6048])
        self.svc.vram(1000)                                 # asked while the encoder runs
        self.assertEqual(self.engine.calls[-1], 3048)
        self.svc.last_image_at = 0
        self.svc._vision_idle_down()
        self.assertEqual(self.engine.calls[-1], 1000)       # back to the asked reserve, not to 0

    def test_an_engine_that_cannot_shrink_still_gets_its_encoder(self):
        self.engine.elastic = False
        self.picture()
        self.assertEqual(self.vision.starts, 1)
        self.assertFalse(self.svc.vision_held)
        self.svc.last_image_at = 0
        self.assertEqual(self.svc._vision_idle_down(), "down")
        self.assertEqual(self.engine.calls, [2048])         # the refused shrink only: nothing to give back

    def test_an_encoder_that_fails_to_start_is_a_503_not_a_dropped_connection(self):
        def fail():
            raise RuntimeError("the vision encoder did not start: cudaMalloc failed: out of memory")
        self.vision.restart = fail
        with self.assertRaises(EngineDied) as e:            # the handlers answer EngineDied with a 503
            self.picture()
        self.assertIn("the image encoder failed to start", str(e.exception))
        self.svc.last_image_at = 0
        self.assertEqual(self.svc._vision_idle_down(), "down")
        self.assertEqual(self.engine.calls, [2048, 0])      # the share made for it goes back

    def test_the_stop_is_logged_when_the_cache_never_made_room(self):
        self.engine.elastic = False                         # a layer split: the engine refuses --vram-elastic
        self.picture()
        self.svc.last_image_at = 0
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.svc._vision_idle_down(), "down")
        self.assertIn("the image encoder stopped after 60 s without a picture", out.getvalue())
        self.assertNotIn("expert cache", out.getvalue())

    def test_the_qwen36_engine_is_not_sent_a_command_it_does_not_have(self):
        # the Qwen3.6 engine path reports no vram_elastic and has no VRAM command: it answered "VRAM 2048" with its usage text, and the log said
        # "the expert cache did not make room for the image encoder (expected: GEN <max_new> ...)" at every picture (0.2.15 release test, boston)
        del self.engine.info["vram_elastic"]
        usage = "expected: GEN <max_new> [key=value ...] <id,id,...>"
        self.engine.vram = lambda reserve, timeout=120.0: (self.engine.calls.append(reserve), (_ for _ in ()).throw(ValueError(usage)))[1]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.picture()
            self.svc.last_image_at = 0
            self.assertEqual(self.svc._vision_idle_down(), "down")
            self.picture()
        self.assertEqual(self.engine.calls, [])             # never asked
        self.assertEqual(self.vision.starts, 2)             # the encoder starts all the same
        self.assertNotIn("expected: GEN", out.getvalue())
        self.assertNotIn("did not make room", out.getvalue())
        with self.assertRaises(ValueError) as e:            # POST /v1/vram: the server's own sentence, not the engine's usage text
            self.svc.vram(4000)
        self.assertEqual(str(e.exception), "this engine cannot resize its VRAM use")
        self.assertEqual(self.engine.calls, [])

    def test_the_load_never_starts_an_elastic_encoder(self):
        self.assertFalse(self.svc._vision_down())
        self.svc.vision = ElasticVision(tempfile.mkdtemp(), elastic=False)
        self.assertTrue(self.svc._vision_down())            # a non-elastic encoder that is down is started again

    def test_an_unload_lets_go_of_the_share(self):
        self.picture()
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertFalse(self.svc.vision_held)
        self.assertFalse(self.vision.up)

    def test_an_encoder_on_the_cpu_starts_and_stops_without_vram(self):
        self.vision.on_cpu = True
        self.picture()
        self.assertEqual(self.vision.starts, 1)
        self.assertEqual(self.engine.calls, [])             # it takes no VRAM, so the cache is left as it is
        self.assertFalse(self.svc.vision_held)
        self.svc.last_image_at = 0
        self.assertEqual(self.svc._vision_idle_down(), "down")
        self.assertFalse(self.vision.up)
        self.assertEqual(self.engine.calls, [])

    def test_the_config_keys(self):
        v = Vision({"exe": "e", "mmproj": "m", "model": "t", "gpu": True, "elastic": True, "elastic_mib": 3000,
                    "elastic_idle_s": 30}, lazy=False)          # elastic: nothing starts with the server
        self.assertTrue(v.elastic and v.elastic_mib == 3000 and v.elastic_idle_s == 30 and not v.alive())
        v = Vision({"exe": "e", "mmproj": "m", "model": "t", "gpu": True}, lazy=True)
        self.assertFalse(v.elastic)
        self.assertEqual((v.elastic_mib, v.elastic_idle_s), (1024 if sys.platform == "darwin" else 2048, 120.0))
        v = Vision({"exe": "e", "mmproj": "m", "model": "t", "gpu": False}, lazy=False)
        self.assertTrue(v.elastic and v.on_cpu and not v.alive())   # on the CPU by default
        v = Vision({"exe": "e", "mmproj": "m", "model": "t", "elastic": False}, lazy=True)
        self.assertFalse(v.elastic)                         # and kept running when the config says so

    def test_the_ask_follows_the_image_limit(self):
        """Without the person's own elastic_mib the cache keeps the reader's need at its image limit free, never less than 2,048 MiB off macOS."""
        base = {"exe": "e", "mmproj": "m", "model": "t", "gpu": True, "elastic": True}
        with mock.patch.object(sys, "platform", "linux"):
            for limit, ask in ((None, 2048), (1024, 2048), (4096, 2048), (16384, 3674), (0, 3674)):
                cfg = dict(base) if limit is None else {**base, "max_tokens": limit}
                self.assertEqual(Vision(cfg, lazy=True).elastic_mib, ask, limit)
            self.assertEqual(Vision({**base, "max_tokens": 16384, "elastic_mib": 2500}, lazy=True).elastic_mib, 2500)
            self.assertEqual(Vision({**base, "max_tokens": 1024, "elastic_mib": 5000}, lazy=True).elastic_mib, 5000)


class OnDemandReader(unittest.TestCase):
    """The reader that starts with the first picture: no room on the card -> the CPU reader reads it, the cache grows back at once,
    and the next start tries the card again; pictures already encoded start nothing."""

    def vision(self, d, cfg=None):
        v = Vision(cfg or {"exe": "gpu-reader", "mmproj": "m", "model": "t", "gpu": True, "cpu_exe": "cpu-reader", "elastic": True}, lazy=True)
        v.started = []

        def start_reader():
            exe = v.spawn[0][0]
            v.started.append(exe)
            if exe.endswith("gpu-reader") and v.gpu_fails:
                raise RuntimeError("cudaMalloc failed: out of memory")
            v.proc = mock.Mock()
            v.proc.poll.return_value = None
            v.stopped = False
        v.gpu_fails = False
        v._start_reader = start_reader
        v.close = lambda: None
        return v

    def service(self, v, elastic_engine=True):
        tok = ByteTokenizer()
        engine = VramEngine(tok, elastic=elastic_engine)
        engine.loaded = True
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
        return svc, engine

    def test_a_gpu_reader_that_does_not_start_is_the_cpu_reader_for_this_start_only(self):
        v = self.vision(tempfile.mkdtemp())
        v.gpu_fails = True
        svc, engine = self.service(v)
        svc._vision_up()
        self.assertEqual([x.split("-")[0] for x in v.started], ["gpu", "cpu"])
        self.assertTrue(v.on_cpu)
        self.assertEqual(engine.calls, [v.elastic_mib, 0])  # the cache made room, then took it back: the CPU reader needs none
        self.assertFalse(svc.vision_held)
        svc.last_image_at = 0
        self.assertEqual(svc._vision_idle_down(), "down")   # the idle stop ends the CPU reader too ...
        self.assertEqual(engine.calls, [v.elastic_mib, 0])  # ... and has no VRAM to give back
        self.assertFalse(v.on_cpu)                          # the next start tries the card again
        v.gpu_fails = False
        svc._vision_up()                                    # the card is tried again, and works now
        self.assertEqual(v.started[-1].split("-")[0], "gpu")
        self.assertFalse(v.on_cpu)
        self.assertTrue(svc.vision_held)

    def test_no_room_and_a_cache_that_cannot_shrink_goes_straight_to_the_cpu_reader(self):
        v = self.vision(tempfile.mkdtemp())
        svc, engine = self.service(v, elastic_engine=False)
        svc.free_vram_mib = lambda: 900
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            svc._vision_up()
        self.assertEqual([x.split("-")[0] for x in v.started], ["cpu"])   # the card was not tried
        self.assertIn("this picture is read on the CPU", out.getvalue())
        self.assertFalse(svc.vision_held)

    def test_room_enough_and_a_cache_that_cannot_shrink_still_tries_the_card(self):
        v = self.vision(tempfile.mkdtemp())
        svc, engine = self.service(v, elastic_engine=False)
        svc.free_vram_mib = lambda: 5000
        svc._vision_up()
        self.assertEqual([x.split("-")[0] for x in v.started], ["gpu"])
        svc2, _ = self.service(self.vision(tempfile.mkdtemp()), elastic_engine=False)
        svc2.free_vram_mib = lambda: None                   # unknown: the card is tried (and the CPU reader is there if it fails)
        svc2._vision_up()
        self.assertEqual([x.split("-")[0] for x in svc2.vision.started], ["gpu"])

    def test_a_cpu_reader_starts_without_asking_the_cache_for_vram(self):
        """An on-demand CPU reader by choice (no "gpu" in the vision section) uses no VRAM: its start asks the expert cache for nothing,
        whether the engine can shrink its cache or not, and logs no missing room.  A GPU reader still asks."""
        cpu = {"exe": "cpu-reader", "mmproj": "m", "model": "t", "elastic": True}
        for elastic_engine in (True, False):
            with self.subTest(elastic_engine=elastic_engine):
                v = self.vision(tempfile.mkdtemp(), cpu)
                svc, engine = self.service(v, elastic_engine=elastic_engine)
                svc.free_vram_mib = lambda: None            # (not this PC's card)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    svc._vision_up()
                self.assertEqual([x.split("-")[0] for x in v.started], ["cpu"])
                self.assertEqual(engine.calls, [])             # the cache was not asked
                self.assertFalse(svc.vision_held)
                self.assertIn("the image encoder started in", out.getvalue())
                self.assertIn("on the CPU", out.getvalue())
                self.assertNotIn("did not make room", out.getvalue())
                svc.last_image_at = 0
                self.assertEqual(svc._vision_idle_down(), "down")
                self.assertEqual(engine.calls, [])             # nothing to give back at the stop either
        v = self.vision(tempfile.mkdtemp())
        svc, engine = self.service(v)
        svc.free_vram_mib = lambda: None
        svc._vision_up()
        self.assertEqual([x.split("-")[0] for x in v.started], ["gpu"])
        self.assertEqual(engine.calls, [v.elastic_mib])         # the GPU reader: the cache keeps its share free first
        self.assertTrue(svc.vision_held)

    def test_a_non_elastic_gpu_reader_keeps_the_cpu_reader_for_good(self):
        v = Vision({"exe": "gpu-reader", "mmproj": "m", "model": "t", "gpu": True, "cpu_exe": "cpu-reader"}, lazy=True)
        started = []

        def start_reader():
            started.append(v.spawn[0][0])
            if started[-1].endswith("gpu-reader"):
                raise RuntimeError("no kernel image")
        v._start_reader = start_reader
        v._start()
        v.unload()
        self.assertEqual([x.split("-")[0] for x in started], ["gpu", "cpu"])
        self.assertTrue(v.on_cpu)                           # as before: the card is not tried again

    def test_pictures_already_encoded_start_no_reader(self):
        d = Path(tempfile.mkdtemp())
        v = self.vision(d)
        png = bytes([0x89]) + b"PNG" + bytes([13, 10, 26, 10]) + b"rest"
        v.dir = d
        v.cache["k"] = (d / "x.sve", 3)
        import hashlib
        v.cache[hashlib.sha256(png).hexdigest()[:32]] = (d / "x.sve", 3)
        self.assertTrue(v.all_cached([png]))
        self.assertFalse(v.all_cached([png + b"x"]))
        self.assertFalse(v.all_cached(["/no/such/file.png"]))   # an error is encode()'s to report


class OnDemandByDefault(unittest.TestCase):
    """An NVIDIA GPU reader on one GPU starts on demand without the config saying so; everything else keeps its reader as it was."""
    BASE = {"args": ["--max-context", "8192", "--vision"], "gpu": 0,
            "vision": {"exe": "/e/strata-vision", "mmproj": "m", "model": "t", "gpu": True, "max_tokens": 1024}}

    def setUp(self):
        # these tests describe a PC (x86 Linux/Windows); Spark and macOS have their own tests below
        p_mach = mock.patch("platform.machine", return_value="x86_64")
        p_plat = mock.patch.object(sys, "platform", "linux")
        p_mach.start()
        p_plat.start()
        self.addCleanup(p_plat.stop)
        self.addCleanup(p_mach.stop)

    def cfg(self, **over):
        import copy
        c = copy.deepcopy(self.BASE)
        for k, v in over.items():
            if k == "vision":
                c["vision"].update(v)
            else:
                c[k] = v
        return c

    def test_the_spark_class_keeps_the_reader_loaded_by_default(self):
        """Linux on Arm with an NVIDIA GPU reader on one GPU (a DGX Spark): resident, as the AMD reader and the Mac's are (owner 2026-11-11)."""
        import sys
        from serve.server import apply_vision_defaults, vision_on_demand_by_default as f
        for machine in ("aarch64", "arm64", "AARCH64"):
            with self.subTest(machine=machine), mock.patch("platform.machine", return_value=machine), mock.patch.object(sys, "platform", "linux"):
                self.assertFalse(f(self.cfg()))
                c = apply_vision_defaults(self.cfg(args=["--vision", "--vram-reserve-mib", "700"]))
                self.assertNotIn("elastic", c["vision"])                                    # no key written: the reader starts with the server
                self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "700")   # the resident path's reserve, not 2,048
                self.assertFalse(f(self.cfg(vision={"exe": "component:engine/strata-vision"})))
                self.assertFalse(f(self.cfg(backend="cuda")))

    def test_the_spark_class_still_takes_an_explicit_elastic_key_either_way(self):
        import sys
        from serve.server import apply_vision_defaults
        with mock.patch("platform.machine", return_value="aarch64"), mock.patch.object(sys, "platform", "linux"):
            c = apply_vision_defaults(self.cfg(vision={"elastic": True}))
            self.assertIs(c["vision"]["elastic"], True)                                     # the old behaviour is still reachable
            self.assertEqual(c["args"], self.BASE["args"])
            c = apply_vision_defaults(self.cfg(vision={"elastic": False}))
            self.assertIs(c["vision"]["elastic"], False)

    def test_other_hosts_keep_the_on_demand_default(self):
        import sys
        import serve.server as S
        f = S.vision_on_demand_by_default
        for system, machine in (("linux", "x86_64"), ("linux", "AMD64"), ("win32", "AMD64"), ("win32", "ARM64")):    # a PC, and Windows on Arm (not this rule)
            with self.subTest(system=system, machine=machine), mock.patch("platform.machine", return_value=machine), mock.patch.object(sys, "platform", system):
                self.assertTrue(f(self.cfg()))
        with mock.patch("platform.machine", return_value="arm64"), mock.patch.object(sys, "platform", "darwin"):
            with mock.patch.object(S, "_darwin_total_ram_bytes", return_value=32 * (1 << 30)):
                self.assertFalse(f(self.cfg()))                                            # > 24 GiB Mac stays resident
            with mock.patch.object(S, "_darwin_total_ram_bytes", return_value=None):
                self.assertFalse(f(self.cfg()))                                            # unknown RAM stays resident
            with mock.patch.object(S, "_darwin_total_ram_bytes", return_value=16 * (1 << 30)):
                self.assertTrue(f(self.cfg()))                                             # <= 24 GiB Mac defaults on demand

    def test_the_spark_class_does_not_change_the_amd_rule(self):
        import sys
        import serve.server as S
        with mock.patch("platform.machine", return_value="aarch64"), mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(S, "VISION_ON_DEMAND_AMD_BY_DEFAULT", True):
            self.assertTrue(S.vision_on_demand_by_default(self.cfg(vision={"exe": "/e/strata-vision-hip", "cpu_exe": "/e/strata-vision"}, backend="hip")))

    def test_the_plain_nvidia_config_is_on_demand(self):
        from serve.server import apply_vision_defaults, vision_on_demand_by_default
        c = apply_vision_defaults(self.cfg())
        self.assertTrue(c["vision"]["elastic"])
        self.assertIs(c["vram_elastic"], True)                                      # owner 11-11: the cache makes the room when a picture comes
        self.assertEqual(c["args"], self.BASE["args"])                               # ... and nothing is held back before it
        c = apply_vision_defaults(self.cfg(args=["--vision", "--vram-reserve-mib", "700"]))
        self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "700")    # setup's reserve stays as written
        c = apply_vision_defaults(self.cfg(args=["--vision", "--vram-reserve-mib", "1536"]))
        self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "1536")   # a chosen reserve is kept
        # a config that names the shrinking cache itself keeps the old rule: the reader's room in the reserve
        c = apply_vision_defaults(self.cfg(vram_elastic=False, args=["--vision", "--vram-reserve-mib", "700"]))
        self.assertIs(c["vram_elastic"], False)
        self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "2048")
        c = apply_vision_defaults(self.cfg(vram_elastic=False))
        self.assertEqual(c["args"][-2:], ["--vram-reserve-mib", "2048"])
        import serve.server as S
        with mock.patch.object(S, "VISION_NO_RESERVE_BY_DEFAULT", False):              # the switch back: the old rule everywhere
            c = apply_vision_defaults(self.cfg(args=["--vision", "--vram-reserve-mib", "700"]))
            self.assertNotIn("vram_elastic", c)
            self.assertEqual(c["args"][c["args"].index("--vram-reserve-mib") + 1], "2048")
        self.assertTrue(vision_on_demand_by_default(self.cfg(vision={"exe": "component:engine/strata-vision.exe"})))
        self.assertTrue(vision_on_demand_by_default(self.cfg(vision={"exe": "C:/e/strata-vision.exe"})))
        bs = chr(92)
        self.assertTrue(vision_on_demand_by_default(self.cfg(vision={"exe": "C:" + bs + "e" + bs + "strata-vision.exe"})))

    def test_the_amd_reader_with_its_cpu_reader_is_on_demand_when_asked(self):
        import serve.server as S
        f = S.vision_on_demand_by_default
        amd = self.cfg(vision={"exe": "/e/strata-vision-hip", "cpu_exe": "/e/strata-vision"}, backend="hip")
        self.assertFalse(f(amd))                                  # off by default on AMD (no slots gained: see the constant's note)
        with mock.patch.object(S, "VISION_ON_DEMAND_AMD_BY_DEFAULT", True):
            self.assertTrue(f(amd))
            got = S.apply_vision_defaults(amd)
            self.assertTrue(got["vision"]["elastic"])
            self.assertNotIn("vram_elastic", got)                 # AMD: no shrinking cache, the room stays in the reserve
            self.assertEqual(got["args"][-2:], ["--vram-reserve-mib", "2048"])
        with mock.patch.object(__import__("serve.server").server, "VISION_ON_DEMAND_AMD_BY_DEFAULT", True):
            self.assertFalse(f(self.cfg(vision={"exe": "/e/strata-vision-hip", "cpu_exe": "/e/strata-vision"}, backend="hip", gpu=[0, 1])))
        self.assertFalse(f(self.cfg(vision={"exe": "/e/strata-vision-sycl", "cpu_exe": "/e/strata-vision"}, backend="sycl")))

    def test_what_stays_as_it_was(self):
        from serve.server import vision_on_demand_by_default as f
        self.assertFalse(f(self.cfg(vision={"gpu": False})))                         # the CPU reader
        self.assertFalse(f(self.cfg(vision={"elastic": False})))                     # the person said no
        self.assertFalse(f(self.cfg(vision={"cuda_device": 1})))                     # a reader on its own card
        self.assertFalse(f(self.cfg(vision={"exe": "/e/strata-vision-hip"}, backend="hip")))              # AMD without its CPU reader
        self.assertFalse(f(self.cfg(vision={"exe": "/e/strata-vision"}, backend="hip")))
        self.assertFalse(f(self.cfg(backend="sycl", vision={"exe": "/e/strata-vision-sycl"})))
        self.assertFalse(f(self.cfg(gpu=[0, 1])))                                     # a layer split
        self.assertFalse(f(self.cfg(args=["--vision", "--kv-grow"])))
        self.assertTrue(f(self.cfg(args=["--vision", "--resident-budget-gib", "30"])))   # no cache to shrink is needed
        self.assertFalse(f(self.cfg(parallel=4)))
        c = self.cfg()
        c.pop("vision")
        self.assertFalse(f(c))
        c = self.cfg(vision={"elastic": True})                                        # already asked for: untouched
        from serve.server import apply_vision_defaults
        self.assertEqual(apply_vision_defaults(c)["args"], self.BASE["args"])   # already asked for: untouched

    def test_cuda_preencode_keeps_large_vram_single_gpu_resident(self):
        import os
        import sys
        import serve.server as S

        # Default (unset / "0"): stays elastic and does NOT invoke _cuda_gpu_total_mib.
        for env_val in (None, "0"):
            with self.subTest(preencode_env=env_val), mock.patch.dict(os.environ, {}, clear=False):
                if env_val is None:
                    os.environ.pop("STRATA_VISION_PREENCODE", None)
                else:
                    os.environ["STRATA_VISION_PREENCODE"] = env_val
                with mock.patch.object(S, "_cuda_gpu_total_mib", side_effect=AssertionError("must not probe VRAM")):
                    self.assertTrue(S.vision_on_demand_by_default(self.cfg()))

        # STRATA_VISION_PREENCODE=1 + >= 30 GiB single-GPU CUDA: stays resident (non-elastic, no vram_elastic),
        # and bumps absent / setup-default 700 MiB --vram-reserve-mib to VISION_RESERVE_MIB while preserving custom reserves.
        for total_mib in (30 * 1024, 32607, 49140, 97887):
            with self.subTest(resident_vram_mib=total_mib), \
                    mock.patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}), \
                    mock.patch.object(S, "_cuda_gpu_total_mib", return_value=total_mib):
                self.assertFalse(S.vision_on_demand_by_default(self.cfg()))
                self.assertFalse(S.vision_on_demand_by_default(self.cfg(backend="cuda")))

                # Absent reserve -> injected as VISION_RESERVE_MIB.
                applied_no_res = S.apply_vision_defaults(self.cfg(args=["--vision"]))
                self.assertNotIn("elastic", applied_no_res["vision"])
                self.assertNotIn("vram_elastic", applied_no_res)
                self.assertEqual(applied_no_res["args"], ["--vision", "--vram-reserve-mib", str(S.VISION_RESERVE_MIB)])

                # Setup's 700 MiB default -> bumped to VISION_RESERVE_MIB.
                applied_700 = S.apply_vision_defaults(self.cfg(args=["--vision", "--vram-reserve-mib", "700"]))
                self.assertNotIn("elastic", applied_700["vision"])
                self.assertNotIn("vram_elastic", applied_700)
                self.assertEqual(applied_700["args"], ["--vision", "--vram-reserve-mib", str(S.VISION_RESERVE_MIB)])

                # Explicit custom reserves (e.g. 1536, 3072) -> preserved untouched.
                for custom in ("1536", "3072"):
                    applied_custom = S.apply_vision_defaults(self.cfg(args=["--vision", "--vram-reserve-mib", custom]))
                    self.assertNotIn("elastic", applied_custom["vision"])
                    self.assertNotIn("vram_elastic", applied_custom)
                    self.assertEqual(applied_custom["args"], ["--vision", "--vram-reserve-mib", custom])

        # Single source of truth (P2-4): cfg["env"] alone without process os.environ does NOT flip residency.
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(S, "_cuda_gpu_total_mib", side_effect=AssertionError("must not probe when process env is unset")):
            os.environ.pop("STRATA_VISION_PREENCODE", None)
            self.assertTrue(S.vision_on_demand_by_default(self.cfg(env={"STRATA_VISION_PREENCODE": "1"})))

        # Single nvidia-smi probe (P2-5): STRATA_VISION_CUDA_ELASTIC_BUDGET=1 + STRATA_VISION_PREENCODE=1 probes once.
        poly_cfg = self.cfg(exe="/e/strata-poly", backend="cuda")
        with mock.patch.dict(os.environ, {"STRATA_VISION_CUDA_ELASTIC_BUDGET": "1", "STRATA_VISION_PREENCODE": "1"}), \
                mock.patch.object(S, "_cuda_gpu_total_mib", return_value=32607) as m_total:
            self.assertFalse(S.vision_on_demand_by_default(poly_cfg))
            self.assertEqual(m_total.call_count, 1)

        # Single nvidia-smi probe (P2-5): Windows strata-poly + STRATA_VISION_PREENCODE=1 on 32 GiB WDDM card probes once.
        win_info = {"total_mib": 32607, "compute_cap": (12, 0), "driver_model": "WDDM"}
        with mock.patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}, clear=False), \
                mock.patch.object(sys, "platform", "win32"), \
                mock.patch.object(S, "_qwen4_host_ram_gib", return_value=64.0), \
                mock.patch.object(S, "_cuda_gpu_info", return_value=win_info) as m_info:
            os.environ.pop("STRATA_VISION_CUDA_ELASTIC_BUDGET", None)
            self.assertFalse(S.vision_on_demand_by_default(poly_cfg))
            self.assertEqual(m_info.call_count, 1)

        # STRATA_VISION_PREENCODE=1 + <= 24 GiB / < 30 GiB / unknown VRAM: fails closed and stays elastic.
        for small_mib in (24564, 8192, 30 * 1024 - 1, None):
            with self.subTest(elastic_vram_mib=small_mib), \
                    mock.patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}), \
                    mock.patch.object(S, "_cuda_gpu_total_mib", return_value=small_mib):
                self.assertTrue(S.vision_on_demand_by_default(self.cfg()))
                applied = S.apply_vision_defaults(self.cfg())
                self.assertIs(applied["vision"]["elastic"], True)
                self.assertIs(applied["vram_elastic"], True)

        # Explicit "elastic": true on a 96 GiB card is preserved untouched.
        with mock.patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}), \
                mock.patch.object(S, "_cuda_gpu_total_mib", return_value=97887):
            applied = S.apply_vision_defaults(self.cfg(vision={"elastic": True}))
            self.assertIs(applied["vision"]["elastic"], True)

        # HIP and <= 24 GiB macOS are untouched by the CUDA preencode rule.
        with mock.patch.dict(os.environ, {"STRATA_VISION_PREENCODE": "1"}), \
                mock.patch.object(S, "VISION_ON_DEMAND_AMD_BY_DEFAULT", True), \
                mock.patch.object(S, "_cuda_gpu_total_mib", side_effect=AssertionError("must not probe CUDA for HIP/darwin")):
            hip_cfg = self.cfg(vision={"exe": "/e/strata-vision-hip", "cpu_exe": "/e/strata-vision"}, backend="hip")
            self.assertTrue(S.vision_on_demand_by_default(hip_cfg))
            with mock.patch.object(sys, "platform", "darwin"), \
                    mock.patch.object(S, "_darwin_total_ram_bytes", return_value=16 * (1 << 30)):
                mac_cfg = self.cfg(backend="metal")
                self.assertTrue(S.vision_on_demand_by_default(mac_cfg))


class PolyElasticVision(unittest.TestCase):
    """strata-poly elastic vision uses startup reserve (not transient vram_free_mib), restores with None,
    does not misclassify strata --batch as strata-poly, and drains active batch requests."""

    def _make(self, info, exe="strata", args=(), batch=0):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = VramEngine(tok)
        eng.loaded = True
        eng.exe = exe
        eng.args = list(args)
        eng.batch = batch
        eng.info = dict(info)
        vis = ElasticVision(d)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        return svc, eng, vis

    def test_strata_batch_is_not_misclassified_as_poly(self):
        svc, eng, _ = self._make({"vram_elastic": 1, "batch_slots": 4, "vram_free_mib": 4096}, exe="/e/strata", batch=4)
        self.assertFalse(svc._is_poly_engine())
        self.assertEqual(svc._engine_reserve(), 0)
        svc._vision_up()
        svc.last_image_at = 0
        self.assertEqual(svc._vision_idle_down(), "down")
        self.assertEqual(eng.calls, [2048, 0])

    def test_poly_uses_info_reserve_mib_not_vram_free_mib_and_restores_none(self):
        svc, eng, _ = self._make(
            {"vram_elastic": 1, "batch_slots": 4, "co_read": 0, "sessions": 1, "reserve_mib": 512, "vram_free_mib": 6144},
            exe="/e/strata-poly", batch=4,
        )
        self.assertTrue(svc._is_poly_engine())
        self.assertIsNone(svc._engine_reserve())
        svc._vision_up()
        svc.last_image_at = 0
        self.assertEqual(svc._vision_idle_down(), "down")
        self.assertEqual(eng.calls, [2560, None])

    def test_poly_falls_back_to_cli_reserve_arg_when_info_lacks_reserve_mib(self):
        svc, eng, _ = self._make(
            {"vram_elastic": 1, "co_read": 0, "sessions": 1, "vram_free_mib": 5000},
            exe="/e/strata-poly", args=["--model", "m.gguf", "--vram-reserve-mib", "768"],
        )
        svc._vision_up()
        self.assertEqual(eng.calls, [2816])

    def test_batch_idle_down_waits_and_vision_up_respects_cancel(self):
        import threading
        from serve.server import ClientGone
        svc, eng, _ = self._make(
            {"vram_elastic": 1, "batch_slots": 4, "co_read": 0, "sessions": 1, "reserve_mib": 512},
            exe="/e/strata-poly", batch=4,
        )
        svc._vision_up()
        svc.last_image_at = 0
        svc.live_reqs = 1
        self.assertEqual(svc._vision_idle_down(), "busy")
        svc.live_reqs = 0
        self.assertEqual(svc._vision_idle_down(), "down")
        svc.live_reqs = 1
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(ClientGone):
            svc._vision_up(cancel)


class BatchQuiesceEngine(VramEngine):
    """Instrumented --batch strata-poly stand-in that rejects VRAM while batch slots are active
    (mirroring engine/src/poly/main.cpp) and records any GPU overlap between BGEN and vision work."""

    def __init__(self, tok, batch=2, reserve_mib=256, step_delay_s=0.004):
        super().__init__(tok, elastic=True)
        self.loaded = True
        self.exe = "/e/strata-poly"
        self.args = ["--max-context", "4096", "--batch", str(batch)]
        self.batch = batch
        self.info = {
            "vram_elastic": 1,
            "batch_slots": batch,
            "co_read": 0,
            "sessions": 1,
            "reserve_mib": reserve_mib,
        }
        self.step_delay_s = step_delay_s
        self._mu = threading.Lock()
        self.active_bgen = 0
        self.max_concurrent_bgen = 0
        self.vision_phase: str | None = None
        self.overlaps: list[str] = []
        self.vram_errors: list[str] = []
        self.fail_vram_once: str | None = None
        self.bgen_entered = threading.Event()
        self.bgen_gate: threading.Event | None = None

    def vram(self, reserve_mib, timeout=120.0, device=None):
        with self._mu:
            if self.active_bgen > 0:
                msg = "VRAM: not while batch slots are writing"
                self.overlaps.append(f"vram({reserve_mib}) with active_bgen={self.active_bgen}")
                self.vram_errors.append(msg)
                raise ValueError(msg)
            self.vision_phase = f"vram({reserve_mib})"
            err = self.fail_vram_once
            if err is not None:
                self.fail_vram_once = None
        try:
            if self.step_delay_s:
                time.sleep(self.step_delay_s)
            if err is not None:
                raise ValueError(err)
            return super().vram(reserve_mib, timeout=timeout, device=device)
        finally:
            with self._mu:
                if self.active_bgen > 0:
                    self.overlaps.append(f"bgen entered during vram({reserve_mib})")
                self.vision_phase = None

    def generate(self, prompt_ids, max_new=16, sampling=None, cancel=None, **kwargs):
        with self._mu:
            if self.vision_phase is not None:
                self.overlaps.append(f"bgen started during {self.vision_phase}")
            self.active_bgen += 1
            if self.active_bgen > self.max_concurrent_bgen:
                self.max_concurrent_bgen = self.active_bgen
        self.bgen_entered.set()
        try:
            gate = self.bgen_gate
            if gate is not None:
                gate.wait(timeout=5.0)
            for tok in self.reply.generate(prompt_ids, max_new=max_new, sampling=sampling, cancel=cancel):
                if self.step_delay_s:
                    time.sleep(self.step_delay_s)
                with self._mu:
                    if self.vision_phase is not None:
                        self.overlaps.append(f"bgen active during {self.vision_phase}")
                yield tok
        finally:
            with self._mu:
                self.active_bgen -= 1


class TrackedElasticVision(ElasticVision):
    """Elastic encoder stand-in that asserts zero active BGEN slots during start, encode_all, and unload."""

    def __init__(self, d, engine: BatchQuiesceEngine, elastic_mib=1024, delay_s=0.01):
        super().__init__(d, elastic=True)
        self.engine = engine
        self.elastic_mib = elastic_mib
        self.delay_s = delay_s
        self.encodes = 0
        self.encode_started = threading.Event()
        self.encode_gate: threading.Event | None = None

    def _enter_gpu(self, phase: str):
        with self.engine._mu:
            if self.engine.active_bgen > 0:
                self.engine.overlaps.append(f"{phase} with active_bgen={self.engine.active_bgen}")
            self.engine.vision_phase = phase

    def _exit_gpu(self, phase: str):
        with self.engine._mu:
            if self.engine.active_bgen > 0:
                self.engine.overlaps.append(f"bgen overlapped {phase}")
            self.engine.vision_phase = None

    def restart(self):
        self._enter_gpu("vision.restart")
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            super().restart()
        finally:
            self._exit_gpu("vision.restart")

    def unload(self):
        self._enter_gpu("vision.unload")
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            super().unload()
        finally:
            self._exit_gpu("vision.unload")

    def encode_all(self, sources, cancel=None):
        self._enter_gpu("vision.encode_all")
        self.encode_started.set()
        try:
            if self.encode_gate is not None:
                self.encode_gate.wait(timeout=5.0)
            if self.delay_s:
                time.sleep(self.delay_s)
            self.encodes += len(sources)
            return [super(TrackedElasticVision, self).encode(src) for src in sources]
        finally:
            self._exit_gpu("vision.encode_all")


class BatchVisionQuiesceAndDarwinSizing(unittest.TestCase):
    """macOS Metal elastic_mib sizing, --batch 2 vision quiesce gate, non-blocking idle teardown, and idle_unload_s."""

    def _make_batch(self, batch=2, reserve_mib=256, elastic_mib=1024, step_delay_s=0.004, vision_delay_s=0.01):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = BatchQuiesceEngine(tok, batch=batch, reserve_mib=reserve_mib, step_delay_s=step_delay_s)
        vis = TrackedElasticVision(d, eng, elastic_mib=elastic_mib, delay_s=vision_delay_s)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        return svc, eng, vis

    def _run_text(self, svc, prompt="hello", cancel=None):
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": prompt}], None, {}, max_new=8)
        return list(svc.run(ids, thinking, None, max_new, {}, cancel or threading.Event()))

    def test_darwin_elastic_ask_mib_and_small_ram_auto_on_defaults(self):
        import serve.server as S

        base = {"exe": "e", "mmproj": "m", "model": "t", "gpu": True, "elastic": True}
        mac_cfg = {
            "exe": "/e/strata-poly",
            "backend": "metal",
            "args": ["--max-context", "262144", "--vision", "--batch", "2"],
            "vision": {"exe": "/e/strata-vision", "mmproj": "m", "model": "t", "gpu": True, "max_tokens": 1024},
        }
        with mock.patch.object(sys, "platform", "darwin"):
            self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
            self.assertEqual(Vision(base, lazy=True).elastic_mib, 1024)
            self.assertFalse(Vision(base, lazy=True).elastic_release_after_encode)
            self.assertTrue(Vision({**base, "elastic_release_after_encode": True}, lazy=True).elastic_release_after_encode)
            for non_true in ("false", "true", 1, 0, None):
                self.assertFalse(Vision({**base, "elastic_release_after_encode": non_true}, lazy=True).elastic_release_after_encode)
            self.assertEqual(Vision({**base, "elastic_mib": 2500}, lazy=True).elastic_mib, 2500)
            self.assertEqual(Vision({**base, "elastic_mib": 768}, lazy=True).elastic_mib, 768)

            # 25..32 GiB Macs and unknown RAM keep elastic, release, and fast_warmup OFF.
            for ram_bytes in (25 * (1 << 30), 32 * (1 << 30), None):
                with self.subTest(ram_bytes=ram_bytes), mock.patch.object(S, "_darwin_total_ram_bytes", return_value=ram_bytes):
                    self.assertFalse(S.vision_on_demand_by_default(mac_cfg))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "args": ["--max-context", "8192", "--vision"]}))
                    untouched = S.apply_vision_defaults({**mac_cfg, "vision": dict(mac_cfg["vision"])})
                    self.assertNotIn("elastic", untouched["vision"])
                    self.assertNotIn("elastic_release_after_encode", untouched["vision"])
                    self.assertNotIn("fast_warmup", untouched["vision"])

            # >= 64 GiB Macs stay non-elastic (elastic & elastic_release_after_encode absent)
            # while auto-enabling fast_warmup=True for Metal GPU strata-vision, honoring explicit overrides.
            for ram_bytes in (64 * (1 << 30), 128 * (1 << 30), 256 * (1 << 30)):
                with self.subTest(ram_bytes=ram_bytes), mock.patch.object(S, "_darwin_total_ram_bytes", return_value=ram_bytes):
                    self.assertFalse(S.vision_on_demand_by_default(mac_cfg))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "args": ["--max-context", "8192", "--vision"]}))

                    orig_vis = dict(mac_cfg["vision"])
                    applied_hi = S.apply_vision_defaults({**mac_cfg, "vision": orig_vis})
                    self.assertNotIn("fast_warmup", orig_vis)  # original dict is copied, not mutated in place
                    self.assertNotIn("elastic", applied_hi["vision"])
                    self.assertNotIn("elastic_release_after_encode", applied_hi["vision"])
                    self.assertIs(applied_hi["vision"]["fast_warmup"], True)

                    applied_none_be = S.apply_vision_defaults({**mac_cfg, "backend": None, "vision": dict(mac_cfg["vision"])})
                    self.assertNotIn("elastic", applied_none_be["vision"])
                    self.assertNotIn("elastic_release_after_encode", applied_none_be["vision"])
                    self.assertIs(applied_none_be["vision"]["fast_warmup"], True)

                    applied_comp = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "exe": "component:engine/strata-vision"},
                    })
                    self.assertIs(applied_comp["vision"]["fast_warmup"], True)

                    opt_out_fw = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "fast_warmup": False},
                    })
                    self.assertNotIn("elastic", opt_out_fw["vision"])
                    self.assertIs(opt_out_fw["vision"]["fast_warmup"], False)

                    opt_none_fw = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "fast_warmup": None},
                    })
                    self.assertNotIn("elastic", opt_none_fw["vision"])
                    self.assertIsNone(opt_none_fw["vision"]["fast_warmup"])

                    cpu_reader = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "gpu": False},
                    })
                    self.assertNotIn("fast_warmup", cpu_reader["vision"])

                    cuda_be = S.apply_vision_defaults({
                        **mac_cfg, "backend": "cuda", "vision": dict(mac_cfg["vision"]),
                    })
                    self.assertNotIn("fast_warmup", cuda_be["vision"])

                    hip_be = S.apply_vision_defaults({
                        **mac_cfg, "backend": "hip", "vision": dict(mac_cfg["vision"]),
                    })
                    self.assertNotIn("fast_warmup", hip_be["vision"])

                    pinned_dev = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "cuda_device": 0},
                    })
                    self.assertNotIn("fast_warmup", pinned_dev["vision"])

                    non_sv_exe = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "exe": "/e/strata-vision-hip"},
                    })
                    self.assertNotIn("fast_warmup", non_sv_exe["vision"])

            # <= 24 GiB Macs (16 GiB, 24 GiB) auto-enable elastic + immediate post-encode release,
            # including with --batch 2 and --kv-grow, without injecting vram_elastic or --vram-reserve-mib.
            for ram_bytes in (16 * (1 << 30), 24 * (1 << 30)):
                with self.subTest(ram_bytes=ram_bytes), mock.patch.object(S, "_darwin_total_ram_bytes", return_value=ram_bytes):
                    self.assertTrue(S.vision_on_demand_by_default(mac_cfg))
                    self.assertTrue(S.vision_on_demand_by_default({**mac_cfg, "backend": None}))
                    self.assertTrue(S.vision_on_demand_by_default({**mac_cfg, "args": ["--max-context", "262144", "--kv-grow"]}))
                    self.assertTrue(S.vision_on_demand_by_default({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "exe": "component:engine/strata-vision"},
                    }))

                    applied = S.apply_vision_defaults({**mac_cfg, "args": list(mac_cfg["args"]), "vision": dict(mac_cfg["vision"])})
                    self.assertIs(applied["vision"]["elastic"], True)
                    self.assertIs(applied["vision"]["elastic_release_after_encode"], True)
                    self.assertIs(applied["vision"]["fast_warmup"], True)
                    self.assertNotIn("vram_elastic", applied)
                    self.assertEqual(applied["args"], mac_cfg["args"])

                    # Explicit overrides are honored 100%.
                    opt_out_elastic = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "elastic": False},
                    })
                    self.assertIs(opt_out_elastic["vision"]["elastic"], False)
                    self.assertNotIn("elastic_release_after_encode", opt_out_elastic["vision"])
                    self.assertNotIn("fast_warmup", opt_out_elastic["vision"])

                    explicit_elastic = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "elastic": True},
                    })
                    self.assertIs(explicit_elastic["vision"]["elastic"], True)
                    self.assertNotIn("elastic_release_after_encode", explicit_elastic["vision"])
                    self.assertNotIn("fast_warmup", explicit_elastic["vision"])

                    opt_out_release = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "elastic_release_after_encode": False},
                    })
                    self.assertIs(opt_out_release["vision"]["elastic"], True)
                    self.assertIs(opt_out_release["vision"]["elastic_release_after_encode"], False)
                    self.assertIs(opt_out_release["vision"]["fast_warmup"], True)

                    opt_out_fw = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "fast_warmup": False},
                    })
                    self.assertIs(opt_out_fw["vision"]["elastic"], True)
                    self.assertIs(opt_out_fw["vision"]["fast_warmup"], False)

                    opt_none_fw = S.apply_vision_defaults({
                        **mac_cfg, "vision": {**mac_cfg["vision"], "fast_warmup": None},
                    })
                    self.assertIs(opt_none_fw["vision"]["elastic"], True)
                    self.assertIsNone(opt_none_fw["vision"]["fast_warmup"])

                    # Non-metal backends, cuda_device, CPU reader, and non-strata-vision exe stay False.
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "backend": "cuda"}))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "backend": "hip"}))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "vision": {**mac_cfg["vision"], "cuda_device": 0}}))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "vision": {**mac_cfg["vision"], "gpu": False}}))
                    self.assertFalse(S.vision_on_demand_by_default({**mac_cfg, "vision": {**mac_cfg["vision"], "exe": "/e/strata-vision-hip"}}))

        for plat in ("linux", "win32"):
            with self.subTest(platform=plat), mock.patch.object(sys, "platform", plat):
                self.assertEqual(Vision.elastic_ask_mib(base, 1024), 2048)
                self.assertEqual(Vision.elastic_ask_mib(base, 16384), 3674)
                self.assertEqual(Vision({**base, "elastic_mib": 1536}, lazy=True).elastic_mib, 1536)

    def test_batch_quiesce_blocks_new_bgen_during_vision_up_and_encode_all(self):
        svc, eng, vis = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        slot0_gate = threading.Event()
        encode_gate = threading.Event()
        eng.bgen_gate = slot0_gate
        vis.encode_gate = encode_gate

        errors: list[Exception] = []

        def run_slot0():
            try:
                self._run_text(svc, "slot0")
            except Exception as e:
                errors.append(e)

        t0 = threading.Thread(target=run_slot0)
        t0.start()
        self.assertTrue(eng.bgen_entered.wait(timeout=2.0))

        # Image request enters prepare() while slot 0 is active -> sets _vision_quiescing and waits for slot 0.
        def run_img_prepare():
            try:
                svc.prepare([{"role": "user", "content": [{"type": "text", "text": "look"}, IMAGE]}], None, {})
            except Exception as e:
                errors.append(e)

        t_img = threading.Thread(target=run_img_prepare)
        t_img.start()
        deadline = time.monotonic() + 2.0
        while not svc._vision_quiescing and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(svc._vision_quiescing)
        self.assertEqual(eng.calls, [])

        # Slot 1 text request arrives while quiescing -> must stay queued and NOT enter BGEN.
        eng.bgen_entered.clear()
        slot1_done = threading.Event()

        def run_slot1():
            try:
                self._run_text(svc, "slot1")
            except Exception as e:
                errors.append(e)
            finally:
                slot1_done.set()

        t1 = threading.Thread(target=run_slot1)
        t1.start()
        time.sleep(0.05)
        self.assertFalse(eng.bgen_entered.is_set(), "slot1 must not start BGEN while _vision_quiescing is held")

        # Release slot 0 -> image drains, runs _vision_up() + enters encode_all(), while slot 1 stays paused.
        slot0_gate.set()
        t0.join(timeout=2.0)
        self.assertTrue(vis.encode_started.wait(timeout=2.0))
        self.assertEqual(eng.calls, [256 + 1024])
        self.assertFalse(eng.bgen_entered.is_set(), "slot1 must not start BGEN during encode_all()")

        # Finish encode_all() -> quiesce clears and slot 1 runs cleanly.
        encode_gate.set()
        t_img.join(timeout=2.0)
        self.assertTrue(slot1_done.wait(timeout=2.0))
        t1.join(timeout=2.0)
        self.assertEqual(errors, [])
        self.assertEqual(eng.overlaps, [])
        self.assertEqual(eng.vram_errors, [])
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.encodes, 1)

    def test_batch_quiesce_honors_waiting_text_cancel_and_deadline(self):
        svc, eng, _ = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, max_new=8)

        with svc._quiesce_batch():
            # Cancelled waiting text request exits cleanly without entering live_reqs or leaking queued count.
            cancel = threading.Event()
            cancel.set()
            events = list(svc.run(ids, thinking, None, max_new, {}, cancel))
            self.assertEqual(events[-1][0], "done")
            self.assertEqual(events[-1][1]["finish"], "cancel")
            self.assertEqual(svc.live_reqs, {})
            self.assertEqual(svc.status["queued"], 0)

            # Queue deadline expiry raises QueueWaitExpired cleanly without leaking queued count.
            svc.queue_timeout_s = 0.05
            with self.assertRaises(QueueWaitExpired):
                list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            self.assertEqual(svc.live_reqs, {})
            self.assertEqual(svc.status["queued"], 0)
            self.assertEqual(svc.queue_timeouts, 1)

        self.assertEqual(eng.overlaps, [])
        self.assertFalse(svc._vision_quiescing)

    def test_non_blocking_idle_down_returns_busy_and_retries_after_transient_vram_failure(self):
        svc, eng, vis = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        svc.prepare([{"role": "user", "content": [{"type": "text", "text": "pic"}, IMAGE]}], None, {})
        self.assertTrue(svc.vision_held)
        self.assertTrue(vis.alive())
        svc.last_image_at = 0.0

        # Active batch slot -> _vision_idle_down() returns "busy" immediately without setting _vision_quiescing.
        gate = threading.Event()
        eng.bgen_gate = gate
        t = threading.Thread(target=lambda: self._run_text(svc, "busy"))
        t.start()
        self.assertTrue(eng.bgen_entered.wait(timeout=2.0))
        self.assertEqual(svc._vision_idle_down(), "busy")
        self.assertFalse(svc._vision_quiescing)
        self.assertTrue(vis.alive())
        gate.set()
        t.join(timeout=2.0)

        # Transient vram() failure after v.unload(): keeps vision_held=True, clears quiescing, retries cleanly on next tick.
        eng.fail_vram_once = "transient vram error"
        with self.assertRaisesRegex(ValueError, "transient vram error"):
            svc._vision_idle_down()
        self.assertFalse(vis.alive())
        self.assertEqual(vis.unloads, 1)
        self.assertTrue(svc.vision_held)
        self.assertFalse(svc._vision_quiescing)

        # Next tick retries vram(None) without calling v.unload() a second time.
        self.assertEqual(svc._vision_idle_down(), "down")
        self.assertEqual(vis.unloads, 1)
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, [1280, None])
        self.assertEqual(svc._vision_idle_down(), "nothing")

        # If engine is unloaded while vision_held=True, _vision_idle_down() clears vision_held without calling vram().
        svc.vision_held = True
        eng.loaded = False
        calls_before = list(eng.calls)
        self.assertEqual(svc._vision_idle_down(force=True), "down")
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, calls_before)
        self.assertEqual(eng.overlaps, [])

    def test_vision_up_guards_idle_unload_during_quiesce_wait(self):
        svc, eng, vis = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        svc.live_reqs[1] = ({"busy": True}, [])

        def unload_and_drain():
            deadline = time.monotonic() + 2.0
            while not svc._vision_quiescing and time.monotonic() < deadline:
                time.sleep(0.005)
            with svc.status_lock:
                eng.loaded = False
                svc.live_reqs.clear()
                svc._vision_cond.notify_all()

        t = threading.Thread(target=unload_and_drain)
        t.start()
        svc._vision_up()
        t.join(timeout=2.0)
        # Engine was unloaded before quiesce completed -> vram() must not be called.
        self.assertEqual(eng.calls, [])
        self.assertFalse(svc.vision_held)
        self.assertTrue(vis.alive())
        self.assertFalse(svc._vision_quiescing)

    def test_idle_unload_wakeup_with_text_only_does_not_launch_vision(self):
        svc, eng, vis = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        self.assertEqual(svc.unload(), "unloaded")
        self.assertFalse(svc.loaded())
        self.assertFalse(vis.alive())
        self.assertEqual(vis.starts, 0)

        # Waking up with a text-only request restarts the engine and must NOT start strata-vision.
        events = self._run_text(svc, "wake up with text only")
        self.assertTrue(any(k == "done" and v.get("finish") == "stop" for k, v in events))
        self.assertTrue(svc.loaded())
        self.assertEqual(eng.starts, 1)
        self.assertEqual(vis.starts, 0)
        self.assertFalse(vis.alive())
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, [])

    def test_concurrent_batch_2_text_vision_and_idle_down_stress(self):
        """Hammer --batch 2 text slots concurrently with elastic vision prepare() and _vision_idle_down():
        zero BGEN/vision overlaps and zero 'VRAM: not while batch slots are writing' errors."""
        svc, eng, vis = self._make_batch(batch=2, reserve_mib=256, elastic_mib=1024, step_delay_s=0.002, vision_delay_s=0.006)
        stop = threading.Event()
        errors: list[Exception] = []
        text_done = [0, 0]
        img_done = 0
        idle_downs = 0

        def text_worker(idx: int):
            try:
                for i in range(25):
                    self._run_text(svc, f"w{idx}-{i}")
                    text_done[idx] += 1
            except Exception as e:
                errors.append(e)

        def image_worker():
            nonlocal img_done
            try:
                for i in range(8):
                    ids, thinking, max_new = svc.prepare(
                        [{"role": "user", "content": [{"type": "text", "text": f"img-{i}"}, IMAGE]}], None, {}, max_new=8
                    )
                    list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
                    img_done += 1
                    time.sleep(0.005)
            except Exception as e:
                errors.append(e)

        def idle_worker():
            nonlocal idle_downs
            try:
                while not stop.is_set():
                    res = svc._vision_idle_down(force=True)
                    if res == "down":
                        idle_downs += 1
                    time.sleep(0.003)
            except Exception as e:
                errors.append(e)

        real_sleep = time.sleep
        with mock.patch("serve.server.time.sleep", side_effect=lambda s: real_sleep(min(s, 0.005))):
            threads = [
                threading.Thread(target=text_worker, args=(0,)),
                threading.Thread(target=text_worker, args=(1,)),
                threading.Thread(target=image_worker),
            ]
            t_idle = threading.Thread(target=idle_worker)
            for t in threads:
                t.start()
            t_idle.start()
            for t in threads:
                t.join(timeout=30.0)
                self.assertFalse(t.is_alive(), "worker thread deadlocked")
            stop.set()
            t_idle.join(timeout=5.0)
            self.assertFalse(t_idle.is_alive(), "idle worker deadlocked")

        self.assertEqual(errors, [])
        self.assertEqual(eng.overlaps, [])
        self.assertEqual(eng.vram_errors, [])
        self.assertEqual(text_done, [25, 25])
        self.assertEqual(img_done, 8)
        self.assertGreaterEqual(vis.starts, 1)
        self.assertGreaterEqual(vis.encodes, 8)
        self.assertIn(1280, eng.calls)
        self.assertEqual(svc._vision_idle_down(force=True) in ("down", "nothing"), True)
        self.assertIn(None, eng.calls)
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(svc.live_reqs, {})

    def test_cached_image_fast_path_skips_quiesce_under_two_active_batch_streams(self):
        """A cached image (e.g. repeated turn or repeated OCR image) must NOT enter _quiesce_batch() or stall
        behind active --batch 2 text streams, and Vision.all_cached/encode_cached_all must honor max_size."""
        import base64
        import hashlib
        from PIL import Image as PILImage

        d = Path(tempfile.mkdtemp())
        tok = ByteTokenizer()
        eng = BatchQuiesceEngine(tok, batch=2, reserve_mib=512, step_delay_s=0.0)
        v = Vision({"exe": "gpu-reader", "mmproj": "m", "model": "t", "gpu": True, "elastic": True}, lazy=True)
        v.dir = d
        v.stopped = True
        v.restart = mock.Mock(side_effect=AssertionError("cached image must not restart vision encoder"))
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
        svc.free_vram_mib = lambda: None

        # Pre-populate cache entry for a real data-URL PNG (same key Vision.encode() writes).
        png_buf = io.BytesIO()
        PILImage.new("RGB", (8, 8), (120, 40, 200)).save(png_buf, format="PNG")
        raw = png_buf.getvalue()
        data_url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        cached_img = {"type": "image", "source": data_url}
        norm = Vision.normalize(raw)
        key = hashlib.sha256(norm).hexdigest()[:32]
        sve = d / f"{key}.sve"
        sve.write_bytes(b"cached-rows")
        v.cache[key] = (sve, 4)
        self.assertTrue(v.all_cached([data_url]))

        # Hold TWO concurrent --batch 2 text streams mid-prompt-eval so live_reqs stays non-empty.
        gate = threading.Event()
        eng.bgen_gate = gate
        t_errors: list[Exception] = []

        def run_text(name: str):
            try:
                self._run_text(svc, name)
            except Exception as e:
                t_errors.append(e)

        t1 = threading.Thread(target=run_text, args=("stream-1",))
        t2 = threading.Thread(target=run_text, args=("stream-2",))
        t1.start()
        t2.start()
        deadline = time.monotonic() + 2.0
        while eng.active_bgen < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(eng.active_bgen, 2)
        self.assertEqual(len(svc.live_reqs), 2)

        # Cached user image AND cached tool image must both prepare immediately (<0.5s) while 2 batch slots are blocked!
        t0 = time.monotonic()
        ids, _, _ = svc.prepare(
            [{"role": "user", "content": [{"type": "text", "text": "read again"}, cached_img]}], None, {}, max_new=8
        )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.5)
        self.assertGreater(len(ids), 0)
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(eng.calls, [])
        v.restart.assert_not_called()

        t0_tool = time.monotonic()
        svc.prepare(
            [
                {"role": "user", "content": "check tool output"},
                {"role": "tool", "tool_call_id": "c1", "content": [cached_img]},
            ],
            None,
            {},
            max_new=8,
        )
        self.assertLess(time.monotonic() - t0_tool, 0.5)
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(eng.calls, [])

        gate.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        self.assertEqual(t_errors, [])
        self.assertEqual(eng.overlaps, [])

        # Verify max_size consistency between Vision.all_cached() and Vision.encode_cached_all().
        buf = io.BytesIO()
        PILImage.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="PNG")
        big_png = buf.getvalue()
        v_box = Vision(
            {"exe": "gpu-reader", "mmproj": "m", "model": "t", "gpu": True, "elastic": True, "max_size": [16, 16]},
            lazy=True,
        )
        v_box.dir = d
        scaled = Vision.normalize(big_png, (16, 16))
        self.assertNotEqual(scaled, Vision.normalize(big_png))
        skey = hashlib.sha256(scaled).hexdigest()[:32]
        v_box.cache[skey] = (d / f"{skey}.sve", 2)
        self.assertTrue(v_box.all_cached([big_png]))
        got = v_box.encode_cached_all([big_png])
        self.assertEqual(got, [(d / f"{skey}.sve", 2)])

    def test_two_active_batch_text_streams_and_uncached_vision_make_forward_progress(self):
        """Two concurrent --batch 2 text streams plus an incoming uncached vision request must never deadlock
        or hit a premature 30s timeout: active text streams make uninterrupted progress and vision runs cleanly."""
        svc, eng, vis = self._make_batch(batch=2, reserve_mib=512, elastic_mib=1024, step_delay_s=0.015, vision_delay_s=0.01)
        self.assertEqual(svc._quiesce_wait_s(), svc.vram_wait_s)
        svc.queue_timeout_s = 120.0
        self.assertEqual(svc._quiesce_wait_s(), 120.0)
        svc.queue_timeout_s = None

        errors: list[Exception] = []
        results: dict[str, list] = {}

        def run_text(name: str):
            try:
                results[name] = self._run_text(svc, f"prompt-{name}")
            except Exception as e:
                errors.append(e)

        def run_vision():
            try:
                time.sleep(0.02)
                ids, thinking, max_new = svc.prepare(
                    [{"role": "user", "content": [{"type": "text", "text": "describe"}, IMAGE]}], None, {}, max_new=8
                )
                results["vision"] = list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            except Exception as e:
                errors.append(e)

        t0 = time.monotonic()
        real_sleep = time.sleep
        with mock.patch("serve.server.time.sleep", side_effect=lambda s: real_sleep(min(s, 0.015))):
            threads = [
                threading.Thread(target=run_text, args=("t1",)),
                threading.Thread(target=run_text, args=("t2",)),
                threading.Thread(target=run_vision),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive(), "concurrent --batch 2 text + vision deadlocked")

        self.assertLess(time.monotonic() - t0, 3.0)
        self.assertEqual(errors, [])
        self.assertEqual(eng.overlaps, [])
        self.assertEqual(eng.vram_errors, [])
        self.assertEqual(eng.max_concurrent_bgen, 2)
        for key in ("t1", "t2", "vision"):
            self.assertTrue(any(k == "done" and v.get("finish") == "stop" for k, v in results.get(key, [])))
        self.assertEqual(eng.calls, [512 + 1024])
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.encodes, 1)
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(svc.live_reqs, {})

    def test_queued_batch_text_yields_keepalive_pings_during_vision_quiesce(self):
        """A --batch text stream waiting behind _vision_quiescing must yield SSE keep-alive pings."""
        import serve.server as S

        svc, eng, _ = self._make_batch(step_delay_s=0.0, vision_delay_s=0.0)
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "queued"}], None, {}, max_new=8)
        events: list = []
        errors: list[Exception] = []

        def run_waiting():
            try:
                events.extend(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            except Exception as e:
                errors.append(e)

        with mock.patch.object(S, "QUEUE_BEAT_S", 0.03):
            with svc._quiesce_batch():
                t = threading.Thread(target=run_waiting)
                t.start()
                time.sleep(0.12)
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())

        self.assertEqual(errors, [])
        self.assertGreaterEqual(sum(1 for k, _ in events if k == "ping"), 1)
        self.assertTrue(any(k == "done" and v.get("finish") == "stop" for k, v in events))
        self.assertEqual(svc.status["queued"], 0)
        self.assertEqual(svc.live_reqs, {})
        self.assertFalse(svc._vision_quiescing)


class ElasticReleaseAfterEncode(unittest.TestCase):
    """Immediate post-encode release (elastic_release_after_encode=True): unloads the encoder and restores VRAM
    before prepare() returns (before 256K prompt prefill), keeps cache hits fast, cleans up on encode/start
    errors, and respects --batch quiesce."""

    def _make_recording(self, *, release_after_encode=True):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = VramEngine(tok)
        eng.loaded = True
        trace: list = []

        orig_vram = eng.vram

        def traced_vram(reserve_mib, timeout=120.0, device=None):
            trace.append(("vram", reserve_mib))
            return orig_vram(reserve_mib, timeout=timeout, device=device)

        eng.vram = traced_vram

        class CachingTraceVision(ElasticVision):
            def __init__(self, work_dir):
                super().__init__(work_dir, elastic=True)
                self.elastic_release_after_encode = release_after_encode
                self.cache: dict[str, tuple[Path, int]] = {}
                self.fail_encode: Exception | None = None

            def all_cached(self, sources):
                return all(s in self.cache for s in sources)

            def encode_cached_all(self, sources, cancel=None):
                if all(s in self.cache for s in sources):
                    return [self.cache[s] for s in sources]
                return None

            def restart(self):
                trace.append(("restart",))
                super().restart()

            def unload(self):
                trace.append(("unload",))
                super().unload()

            def encode(self, source):
                trace.append(("encode", source))
                if self.fail_encode is not None:
                    raise self.fail_encode
                res = super().encode(source)
                self.cache[source] = res
                return res

        vis = CachingTraceVision(d)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        self.addCleanup(svc.drop_embeddings)
        return svc, eng, vis, trace

    def test_prepare_unloads_and_restores_vram_before_returning_and_skips_on_cache_hit(self):
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)

        # First prepare(): vram(2048) -> restart -> encode -> unload -> vram(0), all before prepare() returns.
        ids, _, _ = svc.prepare([{"role": "user", "content": [{"type": "text", "text": "describe"}, IMAGE]}], None, {})
        self.assertGreater(len(ids), 0)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(trace, [("vram", 2048), ("restart",), ("encode", "x.png"), ("unload",), ("vram", 0)])

        # Second prepare() with the same cached image: never starts encoder or touches VRAM.
        ids2, _, _ = svc.prepare([{"role": "user", "content": [{"type": "text", "text": "follow up"}, IMAGE]}], None, {})
        self.assertGreater(len(ids2), 0)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(len(trace), 5)

    def test_encode_error_and_start_error_still_release_encoder_and_vram(self):
        # Case 1: encode() raises -> unload() + vram(0) still run, original ValueError propagates.
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)
        vis.fail_encode = ValueError("corrupt image")
        with self.assertRaisesRegex(ValueError, "corrupt image"):
            svc.prepare([{"role": "user", "content": [{"type": "text", "text": "bad"}, IMAGE]}], None, {})
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(trace, [("vram", 2048), ("restart",), ("encode", "x.png"), ("unload",), ("vram", 0)])

        # Case 2: restart() fails after vram(2048) -> EngineDied propagates AND vram(0) still restores.
        svc2, eng2, vis2, _ = self._make_recording(release_after_encode=True)
        vis2.restart = mock.Mock(side_effect=RuntimeError("out of memory"))
        with self.assertRaises(EngineDied):
            svc2.prepare([{"role": "user", "content": [{"type": "text", "text": "oom"}, IMAGE]}], None, {})
        self.assertFalse(vis2.up)
        self.assertFalse(svc2.vision_held)
        self.assertEqual(eng2.calls, [2048, 0])

        # Case 3: tool image path releases encoder and VRAM after encoding too.
        svc3, eng3, vis3, _ = self._make_recording(release_after_encode=True)
        msgs = [{"role": "user", "content": "check"}, {"role": "tool", "tool_call_id": "t1", "content": [IMAGE]}]
        svc3._note_unreadable_tool_images(msgs)
        self.assertFalse(vis3.up)
        self.assertFalse(svc3.vision_held)
        self.assertEqual(vis3.starts, 1)
        self.assertEqual(vis3.unloads, 1)
        self.assertEqual(eng3.calls, [2048, 0])

        # Case 4: transient VRAM restore failure during release leaves vision_held=True for immediate
        # non-forced _vision_idle_down() retry (even with fresh last_image_at and subsequent cached turns),
        # while still returning "busy" if self.fifo is held by an active turn.
        svc4, eng4, vis4, _ = self._make_recording(release_after_encode=True)
        orig_vram4 = eng4.vram
        vram_attempt = {"n": 0}

        def flaky_vram(reserve_mib, timeout=120.0, device=None):
            vram_attempt["n"] += 1
            if vram_attempt["n"] == 2:
                raise ValueError("transient restore failure")
            return orig_vram4(reserve_mib, timeout=timeout, device=device)

        eng4.vram = flaky_vram
        ids4, _, _ = svc4.prepare([{"role": "user", "content": [{"type": "text", "text": "flaky"}, IMAGE]}], None, {})
        self.assertGreater(len(ids4), 0)
        self.assertFalse(vis4.up)
        self.assertTrue(svc4.vision_held)
        # Subsequent cached image refreshes last_image_at; non-forced retry must NOT be starved.
        svc4.prepare([{"role": "user", "content": [{"type": "text", "text": "cached"}, IMAGE]}], None, {})
        with svc4.fifo:
            self.assertEqual(svc4._vision_idle_down(), "busy")
        self.assertEqual(svc4._vision_idle_down(), "down")
        self.assertFalse(svc4.vision_held)
        self.assertEqual(eng4.calls, [2048, 0])

    def test_unload_failure_does_not_restore_vram_or_log_released_or_mask_error(self):
        svc, eng, vis, _ = self._make_recording(release_after_encode=True)
        vis.fail_encode = ValueError("corrupt image")
        vis.unload = mock.Mock(side_effect=RuntimeError("kill failed"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaisesRegex(ValueError, "corrupt image"):
            svc.prepare([{"role": "user", "content": [{"type": "text", "text": "bad"}, IMAGE]}], None, {})
        self.assertTrue(vis.up)
        self.assertTrue(svc.vision_held)
        self.assertEqual(eng.calls, [2048])
        self.assertIn("failed to unload", out.getvalue())
        self.assertNotIn("released the image encoder after encoding", out.getvalue())

    def test_cancel_mid_encode_all_still_releases_encoder_and_vram(self):
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)

        def canceled_encode_all(sources, cancel=None):
            trace.append(("encode_all", list(sources)))
            raise ClientGone()

        vis.encode_all = canceled_encode_all
        with self.assertRaises(ClientGone):
            svc.prepare([{"role": "user", "content": [{"type": "text", "text": "cancel"}, IMAGE]}], None, {})
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(trace, [("vram", 2048), ("restart",), ("encode_all", ["x.png"]), ("unload",), ("vram", 0)])

    def test_encode_timeout_with_dead_alive_still_calls_unload_to_reap_and_reset(self):
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)
        vis.proc = None
        vis._in_shm = None
        vis.on_cpu = False

        orig_unload = vis.unload

        def reap_unload():
            vis.proc = None
            vis._in_shm = None
            vis.on_cpu = False
            orig_unload()

        vis.unload = reap_unload

        def timeout_encode(source):
            trace.append(("encode", source))
            # Mimic Vision.encode() timeout: stopped=True (alive() == False), but proc/_in_shm/on_cpu still need cleanup.
            vis.up = False
            vis.proc = mock.Mock()
            vis._in_shm = mock.Mock()
            vis.on_cpu = True
            raise ValueError("the image could not be read: timed out")

        vis.encode = timeout_encode
        with self.assertRaisesRegex(ValueError, "timed out"):
            svc.prepare([{"role": "user", "content": [{"type": "text", "text": "slow"}, IMAGE]}], None, {})
        self.assertFalse(vis.up)
        self.assertIsNone(vis.proc)
        self.assertIsNone(vis._in_shm)
        self.assertFalse(vis.on_cpu)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(trace, [("vram", 2048), ("restart",), ("encode", "x.png"), ("unload",), ("vram", 0)])

    def test_cpu_only_release_after_encode_unloads_without_touching_vram(self):
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)
        vis.cpu_only = True
        vis.on_cpu = True

        ids, _, _ = svc.prepare([{"role": "user", "content": [{"type": "text", "text": "cpu pic"}, IMAGE]}], None, {})
        self.assertGreater(len(ids), 0)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [])
        self.assertEqual(trace, [("restart",), ("encode", "x.png"), ("unload",)])

        # Second cached prepare(): neither starts nor unloads.
        svc.prepare([{"role": "user", "content": [{"type": "text", "text": "cpu pic 2"}, IMAGE]}], None, {})
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [])

    def test_concurrent_batch_quiesce_around_post_encode_release(self):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = BatchQuiesceEngine(tok, batch=2, reserve_mib=512, step_delay_s=0.01)
        vis = TrackedElasticVision(d, eng, elastic_mib=1024, delay_s=0.01)
        vis.elastic_release_after_encode = True
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        self.addCleanup(lambda: getattr(svc.embeddings, "path", None) and svc.embeddings.path.unlink(missing_ok=True))

        errors: list[Exception] = []
        after_prepare_state: dict = {}

        def run_text(name: str):
            try:
                ids, thinking, max_new = svc.prepare([{"role": "user", "content": name}], None, {}, max_new=8)
                list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            except Exception as e:
                errors.append(e)

        def run_image():
            try:
                time.sleep(0.015)
                ids, thinking, max_new = svc.prepare(
                    [{"role": "user", "content": [{"type": "text", "text": "pic"}, IMAGE]}], None, {}, max_new=8
                )
                after_prepare_state["alive"] = vis.alive()
                after_prepare_state["vision_held"] = svc.vision_held
                after_prepare_state["vram_calls"] = list(eng.calls)
                list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            except Exception as e:
                errors.append(e)

        real_sleep = time.sleep
        with mock.patch("serve.server.time.sleep", side_effect=lambda s: real_sleep(min(s, 0.01))):
            threads = [
                threading.Thread(target=run_text, args=("t1",)),
                threading.Thread(target=run_text, args=("t2",)),
                threading.Thread(target=run_image),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
                self.assertFalse(t.is_alive(), "concurrent batch + post-encode release deadlocked")

        self.assertEqual(errors, [])
        self.assertEqual(eng.overlaps, [])
        self.assertEqual(eng.vram_errors, [])
        self.assertIs(after_prepare_state.get("alive"), False)
        self.assertIs(after_prepare_state.get("vision_held"), False)
        self.assertEqual(after_prepare_state.get("vram_calls"), [512 + 1024, None])
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertFalse(svc._vision_quiescing)
        self.assertEqual(svc.live_reqs, {})

    def test_idle_down_cleans_up_dangling_proc_or_in_shm_when_not_alive_and_no_vram_held(self):
        for field in ("proc", "_in_shm"):
            for release_flag in (False, True):
                with self.subTest(field=field, release_after_encode=release_flag):
                    svc, eng, vis, _ = self._make_recording(release_after_encode=release_flag)
                    vis.up = False
                    vis.proc = None
                    vis._in_shm = None
                    # Keep on_cpu=True across unload() to verify mock ElasticVision still returns "nothing" on 2nd tick.
                    vis.on_cpu = True
                    svc.vision_held = False
                    svc.last_image_at = time.time() if release_flag else 0.0
                    setattr(vis, field, mock.Mock())

                    orig_unload = vis.unload

                    def cleanup_unload():
                        vis.proc = None
                        vis._in_shm = None
                        orig_unload()

                    vis.unload = cleanup_unload

                    self.assertEqual(svc._vision_idle_down(), "down")
                    self.assertEqual(vis.unloads, 1)
                    self.assertIsNone(vis.proc)
                    self.assertIsNone(vis._in_shm)
                    self.assertEqual(eng.calls, [])
                    self.assertEqual(svc._vision_idle_down(), "nothing")
                    self.assertEqual(vis.unloads, 1)

    def test_release_after_encode_clears_vision_held_when_engine_dies_during_vram_restore(self):
        svc, eng, vis, _ = self._make_recording(release_after_encode=True)
        orig_vram = eng.vram
        calls = {"n": 0}

        def dying_vram(reserve_mib, timeout=120.0, device=None):
            calls["n"] += 1
            if calls["n"] == 2:
                eng.loaded = False
                raise EngineDied("engine exited during VRAM restore")
            return orig_vram(reserve_mib, timeout=timeout, device=device)

        eng.vram = dying_vram
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ids, _, _ = svc.prepare([{"role": "user", "content": [{"type": "text", "text": "die"}, IMAGE]}], None, {})
        self.assertGreater(len(ids), 0)
        self.assertFalse(vis.up)
        self.assertEqual(vis.unloads, 1)
        self.assertFalse(svc.vision_held)
        self.assertIn("failed to restore engine VRAM after encoding", out.getvalue())

    def test_multiple_uncached_tool_images_share_single_start_and_release_cycle(self):
        # 3 valid uncached tool images -> 1 start, 3 encodes, 1 unload, 2 VRAM calls ([2048, 0]).
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)
        msgs = [
            {"role": "user", "content": "inspect all three"},
            {"role": "tool", "tool_call_id": "t1", "content": [
                {"type": "image", "source": "a.png"},
                {"type": "image", "source": "b.png"},
            ]},
            {"role": "tool", "tool_call_id": "t2", "content": [
                {"type": "image", "source": "c.png"},
            ]},
        ]
        svc._note_unreadable_tool_images(msgs)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(
            trace,
            [("vram", 2048), ("restart",), ("encode", "a.png"), ("encode", "b.png"), ("encode", "c.png"), ("unload",), ("vram", 0)],
        )
        self.assertEqual(msgs[1]["content"][0]["type"], "image")
        self.assertEqual(msgs[1]["content"][1]["type"], "image")
        self.assertEqual(msgs[2]["content"][0]["type"], "image")

        # Mixed batch with one unreadable image in the middle still uses a single start/release cycle.
        svc2, eng2, vis2, trace2 = self._make_recording(release_after_encode=True)
        orig_encode2 = vis2.encode

        def fail_second(source):
            if source == "bad.png":
                trace2.append(("encode", source))
                raise ValueError("corrupt tool image")
            return orig_encode2(source)

        vis2.encode = fail_second
        msgs2 = [
            {"role": "user", "content": "check mixed"},
            {"role": "tool", "tool_call_id": "t1", "content": [
                {"type": "image", "source": "ok1.png"},
                {"type": "image", "source": "bad.png"},
                {"type": "image", "source": "ok2.png"},
            ]},
        ]
        svc2._note_unreadable_tool_images(msgs2)
        self.assertFalse(vis2.up)
        self.assertFalse(svc2.vision_held)
        self.assertEqual(vis2.starts, 1)
        self.assertEqual(vis2.unloads, 1)
        self.assertEqual(eng2.calls, [2048, 0])
        self.assertEqual(
            trace2,
            [("vram", 2048), ("restart",), ("encode", "ok1.png"), ("encode", "bad.png"), ("encode", "ok2.png"), ("unload",), ("vram", 0)],
        )
        self.assertEqual(msgs2[1]["content"][0]["type"], "image")
        self.assertEqual(msgs2[1]["content"][1], {"type": "text", "text": "[image omitted: corrupt tool image]"})
        self.assertEqual(msgs2[1]["content"][2]["type"], "image")

    def test_release_after_encode_waits_for_old_proc_exit(self):
        import subprocess

        # Case A: old_proc.poll() is None after unload(), wait(timeout=2.0) reaps it -> vram(0) called.
        class _ReapingProc:
            def __init__(self):
                self.rc = None
                self.waits = []

            def poll(self):
                return self.rc

            def wait(self, timeout=None):
                self.waits.append(timeout)
                self.rc = 0
                return 0

        for was_alive in (True, False):
            with self.subTest(case="reaped", was_alive=was_alive):
                svc, eng, vis, _ = self._make_recording(release_after_encode=True)
                proc = _ReapingProc()
                vis.up = was_alive
                vis.proc = proc
                svc.vision_held = True
                orig_unload = vis.unload

                def clear_proc_unload():
                    vis.proc = None
                    orig_unload()

                vis.unload = clear_proc_unload
                svc._vision_release_after_encode()
                self.assertEqual(proc.waits, [2.0])
                self.assertEqual(eng.calls, [0])
                self.assertFalse(svc.vision_held)
                self.assertIsNone(svc._vision_stuck_proc)

        # Case B: wait(timeout=2.0) raises TimeoutExpired (or poll() stays None) -> vram NOT called,
        # vision_held stays True, _vision_idle_down() returns "busy" until stuck proc exits.
        class _StuckProc:
            def __init__(self, raise_timeout):
                self.raise_timeout = raise_timeout
                self.rc = None
                self.waits = []

            def poll(self):
                return self.rc

            def wait(self, timeout=None):
                self.waits.append(timeout)
                if self.raise_timeout:
                    raise subprocess.TimeoutExpired(cmd="strata-vision", timeout=timeout)
                return None

        for raise_timeout in (True, False):
            with self.subTest(case="stuck", raise_timeout=raise_timeout):
                svc, eng, vis, _ = self._make_recording(release_after_encode=True)
                proc = _StuckProc(raise_timeout)
                vis.up = True
                vis.proc = proc
                svc.vision_held = True
                orig_unload = vis.unload

                def clear_proc_unload():
                    vis.proc = None
                    orig_unload()

                vis.unload = clear_proc_unload
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    svc._vision_release_after_encode()
                self.assertEqual(proc.waits, [2.0])
                self.assertEqual(eng.calls, [])
                self.assertTrue(svc.vision_held)
                self.assertIs(svc._vision_stuck_proc, proc)
                self.assertIn("deferring VRAM restore", out.getvalue())
                self.assertNotIn("released the image encoder after encoding", out.getvalue())

                # Subsequent _vision_idle_down() must NOT bypass deferral while stuck proc is still alive.
                self.assertEqual(svc._vision_idle_down(), "busy")
                self.assertEqual(eng.calls, [])
                self.assertTrue(svc.vision_held)
                self.assertIs(svc._vision_stuck_proc, proc)

                # Once the stuck proc exits, _vision_idle_down() clears it and restores VRAM.
                proc.rc = 0
                self.assertEqual(svc._vision_idle_down(), "down")
                self.assertEqual(eng.calls, [0])
                self.assertFalse(svc.vision_held)
                self.assertIsNone(svc._vision_stuck_proc)

        # Case C: old_proc is None or fake without poll() -> existing immediate restore preserved.
        class _NoPollProc:
            pass

        for proc_val in (None, _NoPollProc()):
            with self.subTest(case="compat", proc=type(proc_val).__name__):
                svc, eng, vis, _ = self._make_recording(release_after_encode=True)
                vis.up = True
                vis.proc = proc_val
                svc.vision_held = True
                svc._vision_release_after_encode()
                self.assertEqual(eng.calls, [0])
                self.assertFalse(svc.vision_held)

    def test_restore_vision_vram_gates_protocol_token_on_info_capability(self):
        # Without INFO vram_vision_return, calls engine.vram(reserve) with no vision_return kwarg.
        svc, eng, _, _ = self._make_recording(release_after_encode=True)
        seen = []

        def legacy_vram(reserve_mib, timeout=120.0, device=None):
            seen.append((reserve_mib, None))
            return {"expert_cache_mib": 6000, "expert_cache_full_mib": 6000}

        eng.vram = legacy_vram
        eng.info = {"vram_elastic": 1}
        svc._restore_vision_vram()
        self.assertEqual(seen, [(0, None)])

        # With INFO vram_vision_return=1, passes vision_return=True.
        seen.clear()

        def modern_vram(reserve_mib, timeout=120.0, device=None, vision_return=False):
            seen.append((reserve_mib, vision_return))
            return {"expert_cache_mib": 6000, "expert_cache_full_mib": 6000}

        eng.vram = modern_vram
        eng.info = {"vram_elastic": 1, "vram_vision_return": 1}
        svc._restore_vision_vram()
        self.assertEqual(seen, [(0, True)])

        # With INFO vram_vision_return=0, omits vision_return kwarg.
        seen.clear()
        eng.vram = legacy_vram
        eng.info = {"vram_elastic": 1, "vram_vision_return": 0}
        svc._restore_vision_vram()
        self.assertEqual(seen, [(0, None)])

    def test_cpu_fallback_during_vision_up_omits_vision_return_unlike_clean_release(self):
        # Elastic GPU encoder falls back to CPU during _vision_up(): CPU encoder is still live in unified memory,
        # so restoring the reserve must NOT pass vision_return=True even when INFO advertises vram_vision_return=1.
        v = Vision({"exe": "gpu-reader", "mmproj": "m", "model": "t", "gpu": True,
                    "cpu_exe": "cpu-reader", "elastic": True}, lazy=True)
        v.elastic_release_after_encode = True
        started = []

        def start_reader():
            exe = v.spawn[0][0]
            started.append(exe)
            if exe.endswith("gpu-reader"):
                raise RuntimeError("cudaMalloc failed: out of memory")
            v.proc = mock.Mock()
            v.proc.poll.return_value = None
            v.stopped = False

        v._start_reader = start_reader
        v.close = lambda: None

        tok = ByteTokenizer()
        eng = VramEngine(tok, elastic=True)
        eng.loaded = True
        eng.info = {"vram_elastic": 1, "vram_vision_return": 1}
        seen = []

        def recording_vram(reserve_mib, timeout=120.0, device=None, **kwargs):
            seen.append((reserve_mib, kwargs.get("vision_return", False), "vision_return" in kwargs))
            return {"expert_cache_mib": 6000, "expert_cache_full_mib": 6000, "vram_free_mib": 4096}

        eng.vram = recording_vram
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
        svc.free_vram_mib = lambda: None

        svc._vision_up()
        self.assertEqual([x.split("-")[0] for x in started], ["gpu", "cpu"])
        self.assertTrue(v.on_cpu)
        self.assertFalse(svc.vision_held)
        self.assertEqual(seen, [(v.elastic_mib, False, False), (0, False, False)])

        # Contrast: a clean post-encode release after the encoder exits DOES pass vision_return=True.
        seen.clear()
        svc2, eng2, vis2, _ = self._make_recording(release_after_encode=True)
        eng2.info = {"vram_elastic": 1, "vram_vision_return": 1}
        eng2.vram = recording_vram
        vis2.up = True
        svc2.vision_held = True
        svc2._vision_release_after_encode()
        self.assertFalse(vis2.up)
        self.assertFalse(svc2.vision_held)
        self.assertEqual(seen, [(0, True, True)])

    def test_start_gpu_reader_retries_once_without_fast_warmup_on_unknown_arg(self):
        v = Vision({"exe": "/e/strata-vision", "mmproj": "m", "model": "t", "gpu": True,
                    "elastic": True, "fast_warmup": True}, lazy=True)
        v.spawn = (["/e/strata-vision", "--fast-warmup", "--mmproj", "m"], None, None)
        v.gpu_spawn = v.spawn
        attempts = []

        def fake_start_reader():
            attempts.append(list(v.spawn[0]))
            if "--fast-warmup" in v.spawn[0]:
                raise RuntimeError("unknown argument --fast-warmup")
            return "ready"

        v._start_reader = fake_start_reader
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res = v._start_gpu_reader()
        self.assertEqual(res, "ready")
        self.assertEqual(attempts, [
            ["/e/strata-vision", "--fast-warmup", "--mmproj", "m"],
            ["/e/strata-vision", "--mmproj", "m"],
        ])
        self.assertNotIn("--fast-warmup", v.spawn[0])
        self.assertNotIn("--fast-warmup", v.gpu_spawn[0])
        self.assertFalse(v.on_cpu)
        self.assertIn("retrying GPU start without it", out.getvalue())

        # Second unknown error (without --fast-warmup) is not retried endlessly.
        v2 = Vision({"exe": "/e/strata-vision", "mmproj": "m", "model": "t", "gpu": True,
                     "elastic": True, "fast_warmup": True}, lazy=True)
        v2.spawn = (["/e/strata-vision", "--fast-warmup", "--mmproj", "m"], None, None)
        v2.gpu_spawn = v2.spawn
        v2_attempts = []

        def always_fail():
            v2_attempts.append(list(v2.spawn[0]))
            raise RuntimeError("unknown argument --fast-warmup")

        v2._start_reader = always_fail
        with self.assertRaisesRegex(RuntimeError, "unknown argument --fast-warmup"):
            v2._start_gpu_reader()
        self.assertEqual(len(v2_attempts), 2)

    def test_idle_down_logs_deferred_post_encode_release_on_retry(self):
        svc, eng, vis, _ = self._make_recording(release_after_encode=True)
        vis.up = True
        svc.vision_held = True
        svc.last_image_at = time.time()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(svc._vision_idle_down(), "down")
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, [0])
        self.assertIn("the image encoder stopped after deferred post-encode release", out.getvalue())
        self.assertNotIn("without a picture", out.getvalue())

    def test_darwin_elastic_ask_mib_size_aware_and_reader_args_fast_warmup(self):
        base = {"exe": "e", "mmproj": "m", "model": "t", "gpu": True, "elastic": True}
        with mock.patch.object(sys, "platform", "darwin"):
            # Missing/dummy path keeps 1024 MiB default
            self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
            # Small Q8_0 projectors (<= 700 MiB) stay at 1024 MiB floor at 1024 tokens
            with mock.patch("serve.server.os.path.getsize", return_value=500 * (1 << 20)):
                self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
            with mock.patch("serve.server.os.path.getsize", return_value=700 * (1 << 20)):
                self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
            # 902.8 MB BF16 Qwen4 mmproj -> 1216 MiB at 1024 tokens, 1344 MiB at 2048 tokens, 3136 at 0 (16384)
            with mock.patch("serve.server.os.path.getsize", return_value=902822048):
                self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1216)
                self.assertEqual(Vision.elastic_ask_mib(base, 2048), 1344)
                self.assertEqual(Vision.elastic_ask_mib(base, 0), 3136)
                # Explicit elastic_mib override is always preserved
                self.assertEqual(Vision.elastic_ask_mib({**base, "elastic_mib": 2500}, 2048), 2500)
                self.assertEqual(Vision.elastic_ask_mib({**base, "elastic_mib": 768}, 1024), 768)

        # Opt-in fast_warmup in Vision.reader_args(cfg): emitted ONLY when gpu is truthy and fast_warmup is True
        self.assertNotIn("--fast-warmup", Vision.reader_args(base))
        for non_true in (False, None, "true", 1, 0):
            self.assertNotIn("--fast-warmup", Vision.reader_args({**base, "fast_warmup": non_true}))
        self.assertIn("--fast-warmup", Vision.reader_args({**base, "fast_warmup": True}))
        # CPU mode (gpu=False) and GPU->CPU fallback never emit --fast-warmup
        self.assertNotIn("--fast-warmup", Vision.reader_args({**base, "gpu": False, "fast_warmup": True}))
        with mock.patch.object(Vision, "work_dir", return_value=Path(tempfile.gettempdir())):
            v_fw = Vision({**base, "exe": "/engine/strata-vision", "fast_warmup": True}, lazy=True)
        self.assertIn("--fast-warmup", v_fw.spawn[0])
        self.assertIsNotNone(v_fw.fallback)
        self.assertNotIn("--fast-warmup", v_fw.fallback[0])

    def test_mixed_tool_and_user_images_share_single_start_and_release_cycle(self):
        # 1) Mixed uncached tool image + uncached user image -> encoder starts ONCE, encodes both, unloads & restores ONCE
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "compare"}, {"type": "image", "source": "user.png"}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "tool.png"}]},
        ]
        ids, _, _ = svc.prepare(msgs, None, {})
        self.assertGreater(len(ids), 0)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(trace[0:2], [("vram", 2048), ("restart",)])
        self.assertEqual(trace[-2:], [("unload",), ("vram", 0)])
        self.assertEqual(trace.count(("restart",)), 1)
        self.assertEqual(trace.count(("unload",)), 1)

        # 2) Mixed uncached tool image + already-cached user image -> does NOT defer release;
        #    releases immediately inside _note_unreadable_tool_images and keeps _vision_deferred_depth == 0.
        svc2, eng2, vis2, trace2 = self._make_recording(release_after_encode=True)
        vis2.cache["user_cached.png"] = (vis2.rows, 3)
        mid2: dict = {}
        orig_ep2 = svc2.encode_prompt

        def spy_ep2(*a, **kw):
            mid2["depth"] = svc2._vision_deferred_depth
            mid2["alive"] = vis2.alive()
            mid2["unloads"] = vis2.unloads
            return orig_ep2(*a, **kw)

        svc2.encode_prompt = spy_ep2
        msgs2 = [
            {"role": "user", "content": [{"type": "text", "text": "compare"}, {"type": "image", "source": "user_cached.png"}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "tool_new.png"}]},
        ]
        ids2, _, _ = svc2.prepare(msgs2, None, {})
        self.assertGreater(len(ids2), 0)
        self.assertEqual(mid2, {"depth": 0, "alive": False, "unloads": 1})
        self.assertEqual(vis2.starts, 1)
        self.assertEqual(vis2.unloads, 1)
        self.assertFalse(vis2.up)
        self.assertFalse(svc2.vision_held)
        self.assertEqual(eng2.calls, [2048, 0])
        self.assertEqual(trace2, [("vram", 2048), ("restart",), ("encode", "tool_new.png"), ("unload",), ("vram", 0)])

        # 2a) Mixed uncached tool image + has_meta()-cached historical user image (probe_prefix=True) ->
        #     does NOT defer release across prepare(); releases immediately and keeps _vision_deferred_depth == 0.
        svc2a, eng2a, vis2a, trace2a = self._make_recording(release_after_encode=True)
        eng2a.info["probe_prefix"] = True
        eng2a.probe_prefix = lambda ids, pad, meta, cancel=None: len(ids)
        vis2a.prepare_keys = lambda imgs, cancel=None: [(src, f"k32:{src}", f"k16:{src}") for src in imgs]
        vis2a.lookup_meta_entry = lambda k32, k16: (3, 1, 3)
        vis2a.lookup_emb_cached = lambda k32, held_shm=None, held_temps=None: (
            vis2a.cache[k32[4:]] if k32[4:] in vis2a.cache else None
        )
        vis2a.has_meta = lambda src: src == "user_hist.png"
        mid2a: dict = {}
        orig_ep2a = svc2a.encode_prompt

        def spy_ep2a(*a, **kw):
            mid2a["depth"] = svc2a._vision_deferred_depth
            mid2a["alive"] = vis2a.alive()
            mid2a["unloads"] = vis2a.unloads
            return orig_ep2a(*a, **kw)

        svc2a.encode_prompt = spy_ep2a
        msgs2a = [
            {"role": "user", "content": [{"type": "text", "text": "hist"}, {"type": "image", "source": "user_hist.png"}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "tool_new_a.png"}]},
        ]
        ids2a, _, _ = svc2a.prepare(msgs2a, None, {})
        self.assertGreater(len(ids2a), 0)
        self.assertEqual(mid2a, {"depth": 0, "alive": False, "unloads": 1})
        self.assertEqual(vis2a.starts, 1)
        self.assertEqual(vis2a.unloads, 1)
        self.assertFalse(vis2a.up)
        self.assertFalse(svc2a.vision_held)
        self.assertEqual(eng2a.calls, [2048, 0])
        self.assertEqual(trace2a, [("vram", 2048), ("restart",), ("encode", "tool_new_a.png"), ("unload",), ("vram", 0)])

        # 2b) Mixed uncached tool image + KV-skipped user image (probe_prefix meta flow, no has_meta pre-check) ->
        #     defers release during tool image, then releases cleanly in prepare()'s finally!
        svc2b, eng2b, vis2b, trace2b = self._make_recording(release_after_encode=True)
        eng2b.info["probe_prefix"] = True
        eng2b.probe_prefix = lambda ids, pad, meta, cancel=None: len(ids)

        def _prep_keys(imgs, cancel=None):
            return [(src, f"k32:{src}", f"k16:{src}") for src in imgs]

        vis2b.prepare_keys = _prep_keys
        vis2b.lookup_meta_entry = lambda k32, k16: (3, 1, 3)
        vis2b.lookup_emb_cached = lambda k32, held_shm=None, held_temps=None: (
            vis2b.cache[k32[4:]] if k32[4:] in vis2b.cache else None
        )
        msgs2b = [
            {"role": "user", "content": [{"type": "text", "text": "old"}, {"type": "image", "source": "user_kv.png"}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "tool_fresh.png"}]},
        ]
        ids2b, _, _ = svc2b.prepare(msgs2b, None, {})
        self.assertGreater(len(ids2b), 0)
        self.assertEqual(vis2b.starts, 1)
        self.assertEqual(vis2b.unloads, 1)
        self.assertFalse(vis2b.up)
        self.assertFalse(svc2b.vision_held)
        self.assertEqual(eng2b.calls, [2048, 0])
        self.assertEqual(trace2b, [("vram", 2048), ("restart",), ("encode", "tool_fresh.png"), ("unload",), ("vram", 0)])

        # 3a) Mixed uncached tool image + failing user image during encode (ValueError) -> STILL releases
        svc3, eng3, vis3, trace3 = self._make_recording(release_after_encode=True)
        orig_enc3 = vis3.encode

        def fail_user(source):
            if source == "user_bad.png":
                trace3.append(("encode", source))
                raise ValueError("corrupt user image")
            return orig_enc3(source)

        vis3.encode = fail_user
        msgs3 = [
            {"role": "user", "content": [{"type": "text", "text": "bad"}, {"type": "image", "source": "user_bad.png"}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "tool_ok.png"}]},
        ]
        with self.assertRaisesRegex(ValueError, "corrupt user image"):
            svc3.prepare(msgs3, None, {})
        self.assertEqual(vis3.starts, 1)
        self.assertEqual(vis3.unloads, 1)
        self.assertFalse(vis3.up)
        self.assertFalse(svc3.vision_held)
        self.assertEqual(eng3.calls, [2048, 0])

        # 3b) Mixed uncached tool image + failing user image BEFORE encode (ClientGone on cancel) -> STILL releases
        svc3b, eng3b, vis3b, _ = self._make_recording(release_after_encode=True)
        cancel = threading.Event()
        orig_enc3b = vis3b.encode

        def encode_then_cancel(source):
            res = orig_enc3b(source)
            cancel.set()
            return res

        vis3b.encode = encode_then_cancel
        msgs3b = [
            {"role": "user", "content": [{"type": "text", "text": "cancel"}, {"type": "image", "source": "user_after.png"}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "tool_before.png"}]},
        ]
        with self.assertRaises(ClientGone):
            svc3b.prepare(msgs3b, None, {}, cancel=cancel)
        self.assertEqual(vis3b.starts, 1)
        self.assertEqual(vis3b.unloads, 1)
        self.assertFalse(vis3b.up)
        self.assertFalse(svc3b.vision_held)
        self.assertEqual(eng3b.calls, [2048, 0])

        # 4) Direct call svc._note_unreadable_tool_images(messages) (default release_after=True) releases immediately
        svc4, eng4, vis4, trace4 = self._make_recording(release_after_encode=True)
        msgs4 = [
            {"role": "user", "content": [{"type": "text", "text": "u"}, {"type": "image", "source": "user.png"}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "tool_direct.png"}]},
        ]
        svc4._note_unreadable_tool_images(msgs4)
        self.assertEqual(vis4.starts, 1)
        self.assertEqual(vis4.unloads, 1)
        self.assertFalse(vis4.up)
        self.assertFalse(svc4.vision_held)
        self.assertEqual(eng4.calls, [2048, 0])
        self.assertEqual(trace4, [("vram", 2048), ("restart",), ("encode", "tool_direct.png"), ("unload",), ("vram", 0)])

    def test_deferred_release_blocks_idle_down_and_concurrent_release_until_prepare_finishes(self):
        svc, eng, vis, trace = self._make_recording(release_after_encode=True)
        orig_encode_prompt = svc.encode_prompt
        observed: dict = {}

        def spy_encode_prompt(*args, **kwargs):
            # Inside prepare() after _note_unreadable_tool_images(release_after=False):
            # self.fifo is NOT held here, so _vision_idle_down(force=False) would race without _vision_deferred_depth.
            observed["depth_mid"] = svc._vision_deferred_depth
            observed["alive_mid"] = vis.alive()
            observed["idle_mid"] = svc._vision_idle_down(force=False)
            observed["alive_after_idle"] = vis.alive()
            observed["unloads_after_idle"] = vis.unloads

            # A concurrent non-deferring thread calling _vision_release_after_encode() must also leave encoder up.
            other_done = threading.Event()

            def other_release():
                svc.embeddings.telemetry = {}
                svc._vision_release_after_encode()
                other_done.set()

            t = threading.Thread(target=other_release)
            t.start()
            t.join(timeout=5.0)
            self.assertTrue(other_done.is_set())
            observed["alive_after_other_release"] = vis.alive()
            observed["depth_after_other_release"] = svc._vision_deferred_depth
            return orig_encode_prompt(*args, **kwargs)

        svc.encode_prompt = spy_encode_prompt
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "compare"}, {"type": "image", "source": "user_u.png"}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "tool_u.png"}]},
        ]
        ids, _, _ = svc.prepare(msgs, None, {})
        self.assertGreater(len(ids), 0)
        self.assertEqual(observed["depth_mid"], 1)
        self.assertTrue(observed["alive_mid"])
        self.assertEqual(observed["idle_mid"], "busy")
        self.assertTrue(observed["alive_after_idle"])
        self.assertEqual(observed["unloads_after_idle"], 0)
        self.assertTrue(observed["alive_after_other_release"])
        self.assertEqual(observed["depth_after_other_release"], 1)

        # Once prepare() completes, refcount is back to 0 and encoder/VRAM are released cleanly.
        self.assertEqual(svc._vision_deferred_depth, 0)
        self.assertEqual(vis.starts, 1)
        self.assertEqual(vis.unloads, 1)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, [2048, 0])
        self.assertEqual(trace[0:2], [("vram", 2048), ("restart",)])
        self.assertEqual(trace[-2:], [("unload",), ("vram", 0)])

        # If deferred cleanup in prepare()'s finally fails before _vision_release_after_encode() runs,
        # _vision_deferred_depth still drops to 0 so _vision_idle_down(force=False) can retry and recover.
        svc2, eng2, vis2, _ = self._make_recording(release_after_encode=True)
        svc2.offline = True
        orig_quiesce = svc2._quiesce_batch

        @contextlib.contextmanager
        def fail_deferred_quiesce(cancel=None, timeout=None):
            if svc2._vision_deferred_depth > 0:
                raise ModelBusy("busy during deferred cleanup")
            with orig_quiesce(cancel=cancel, timeout=timeout):
                yield

        svc2._quiesce_batch = fail_deferred_quiesce
        msgs2 = [
            {"role": "user", "content": [{"type": "text", "text": "url"}, {"type": "image", "source": "https://example.invalid/u.png"}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "tool_fresh2.png"}]},
        ]
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaisesRegex(ValueError, "offline mode"):
            svc2.prepare(msgs2, None, {})
        self.assertIn("deferred post-encode release skipped", out.getvalue())
        self.assertEqual(svc2._vision_deferred_depth, 0)
        self.assertTrue(vis2.up)
        self.assertEqual(svc2._vision_idle_down(force=False), "down")
        self.assertFalse(vis2.up)
        self.assertFalse(svc2.vision_held)
        self.assertEqual(eng2.calls, [2048, 0])

    def test_deferred_release_idempotent_on_double_trigger_and_concurrent_shared_stub(self):
        from types import SimpleNamespace

        # 1) Triggering deferred release twice inside the same prepare() must NOT double-increment
        #    _vision_deferred_depth; depth stays 1 and drops cleanly to 0 on release.
        svc, eng, vis, _ = self._make_recording(release_after_encode=True)
        observed: dict = {}
        orig_encode_prompt = svc.encode_prompt

        def spy_double_defer(*args, **kwargs):
            observed["depth_after_first"] = svc._vision_deferred_depth
            extra_tool_msgs = [
                {"role": "tool", "tool_call_id": "t2", "content": [{"type": "image", "source": "tool_extra.png"}]},
            ]
            svc._note_unreadable_tool_images(extra_tool_msgs, release_after=False)
            observed["depth_after_second"] = svc._vision_deferred_depth
            return orig_encode_prompt(*args, **kwargs)

        svc.encode_prompt = spy_double_defer
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "compare"}, {"type": "image", "source": "user_dup.png"}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "tool_dup.png"}]},
        ]
        ids, _, _ = svc.prepare(msgs, None, {})
        self.assertGreater(len(ids), 0)
        self.assertEqual(observed["depth_after_first"], 1)
        self.assertEqual(observed["depth_after_second"], 1)
        self.assertEqual(svc._vision_deferred_depth, 0)
        self.assertFalse(vis.up)
        self.assertFalse(svc.vision_held)
        self.assertEqual(eng.calls, [2048, 0])

        # 2a) Concurrent interleaved prepare() calls using a shared non-thread-local SimpleNamespace stub
        #     for svc.embeddings must never leave _vision_deferred_depth stuck at 1 or double-decremented.
        svc2, eng2, vis2, _ = self._make_recording(release_after_encode=True)
        svc2.embeddings = SimpleNamespace()
        barrier = threading.Barrier(2)
        orig_ep2 = svc2.encode_prompt

        def barrier_encode_prompt(*args, **kwargs):
            barrier.wait(timeout=5.0)
            return orig_ep2(*args, **kwargs)

        svc2.encode_prompt = barrier_encode_prompt
        errors: list[Exception] = []

        def run_prepare(tag: str):
            try:
                m = [
                    {"role": "user", "content": [{"type": "text", "text": tag}, {"type": "image", "source": f"u_{tag}.png"}]},
                    {"role": "tool", "tool_call_id": tag, "content": [{"type": "image", "source": f"t_{tag}.png"}]},
                ]
                svc2.prepare(m, None, {})
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=run_prepare, args=("a",))
        t2 = threading.Thread(target=run_prepare, args=("b",))
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        self.assertEqual(errors, [])
        self.assertEqual(svc2._vision_deferred_depth, 0)
        self.assertFalse(vis2.up)
        self.assertFalse(svc2.vision_held)

        # 2b) Two threads sharing the exact same telemetry dict via SimpleNamespace interleaving
        #     deferred-release set and release must never double-increment or double-decrement.
        svc3, _, vis3, _ = self._make_recording(release_after_encode=True)
        shared_tel: dict = {}
        svc3.embeddings = SimpleNamespace(telemetry=shared_tel)
        depths: list[int] = []
        b_set = threading.Barrier(2)
        b_rel = threading.Barrier(2)

        def worker(tag: str):
            try:
                b_set.wait(timeout=5.0)
                svc3._note_unreadable_tool_images(
                    [{"role": "tool", "tool_call_id": tag, "content": [{"type": "image", "source": f"sh_{tag}.png"}]}],
                    release_after=False,
                )
                depths.append(svc3._vision_deferred_depth)
                b_rel.wait(timeout=5.0)
                with svc3._turn():
                    svc3._vision_release_after_encode()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t3 = threading.Thread(target=worker, args=("x",))
        t4 = threading.Thread(target=worker, args=("y",))
        t3.start()
        t4.start()
        t3.join(timeout=10.0)
        t4.join(timeout=10.0)
        self.assertEqual(errors, [])
        self.assertTrue(all(d == 1 for d in depths), f"expected deferred depth 1, got {depths}")
        self.assertEqual(svc3._vision_deferred_depth, 0)
        self.assertFalse(shared_tel.get("deferred_release"))
        self.assertFalse(vis3.up)
        self.assertFalse(svc3.vision_held)


class CudaVisionElasticOptions(unittest.TestCase):
    """Opt-in CUDA elastic vision budget (STRATA_VISION_CUDA_ELASTIC_BUDGET=1) and fast VRAM handoff
    (STRATA_VISION_CUDA_FAST_HANDOFF=1); default-OFF keeps all existing behavior byte-identical."""

    BASE_CFG = {
        "exe": "/e/strata-poly",
        "backend": "cuda",
        "gpu": 0,
        "args": ["--max-context", "32768", "--vision", "--batch", "2"],
        "vision": {
            "exe": "/e/strata-vision",
            "mmproj": "/m/mmproj-BF16.gguf",
            "model": "t",
            "gpu": True,
            "max_tokens": 1024,
        },
    }

    def setUp(self):
        p_mach = mock.patch("platform.machine", return_value="x86_64")
        p_plat = mock.patch.object(sys, "platform", "linux")
        p_mach.start()
        p_plat.start()
        self.addCleanup(p_plat.stop)
        self.addCleanup(p_mach.stop)

    def _cfg(self, **over):
        import copy
        c = copy.deepcopy(self.BASE_CFG)
        for k, v in over.items():
            if k == "vision":
                c["vision"].update(v)
            else:
                c[k] = v
        return c

    def _make_handoff_service(self, vram_return):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = VramEngine(tok)
        eng.loaded = True
        orig_vram = eng.vram

        def fake_vram(reserve_mib, timeout=120.0, device=None):
            res = orig_vram(reserve_mib, timeout=timeout, device=device)
            res.pop("vram_free_mib", None)
            res.update(vram_return)
            return res

        eng.vram = fake_vram
        vis = ElasticVision(d)
        vis.elastic_mib = 1792
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        return svc, eng, vis

    def test_default_off_leaves_sizing_on_demand_and_handoff_unchanged(self):
        import os
        import serve.server as S

        vis = dict(self.BASE_CFG["vision"])
        clean_env = {k: v for k, v in os.environ.items()
                     if k not in ("STRATA_VISION_CUDA_ELASTIC_BUDGET", "STRATA_VISION_CUDA_FAST_HANDOFF", "STRATA_VIT_CUDA_FAST")}
        with mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch("os.path.getsize", return_value=586 * (1 << 20)), \
                mock.patch.object(S, "_cuda_gpu_total_mib", return_value=24564):
            self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 2048)
            self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)
            self.assertFalse(S.vision_on_demand_by_default(self._cfg()))

            svc, _, _ = self._make_handoff_service({"vram_free_mib": 4096})
            with mock.patch("serve.server.time.sleep") as m_sleep:
                svc._vision_up()
            m_sleep.assert_called_once_with(0.2)

    def test_cuda_elastic_budget_sizing_and_fallbacks(self):
        import os

        vis = dict(self.BASE_CFG["vision"])
        base_env = {k: v for k, v in os.environ.items() if k != "STRATA_VIT_CUDA_FAST"}
        base_env["STRATA_VISION_CUDA_ELASTIC_BUDGET"] = "1"

        with mock.patch.dict(os.environ, base_env, clear=True):
            # 586 MiB Q8_0 -> 1,536 MiB @ 1024 tok
            with mock.patch("os.path.getsize", return_value=586 * (1 << 20)):
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 1536)
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)

            # 861 MiB BF16 -> 1,792 MiB @ 1024 tok; legacy 3,674 MiB @ 16384 without STRATA_VIT_CUDA_FAST=1
            with mock.patch("os.path.getsize", return_value=861 * (1 << 20)):
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 1792)
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)
                self.assertEqual(Vision.elastic_ask_mib(vis, 0), 3674)
                # Explicit elastic_mib override is always honored
                self.assertEqual(Vision.elastic_ask_mib({**vis, "elastic_mib": 2500}, 1024), 2500)
                # HIP / SYCL reader executables stay untouched
                self.assertEqual(Vision.elastic_ask_mib({**vis, "exe": "/e/strata-vision-hip"}, 1024), 2048)
                self.assertEqual(Vision.elastic_ask_mib({**vis, "exe": "/e/strata-vision-sycl"}, 1024), 2048)
                self.assertEqual(Vision.elastic_ask_mib({**vis, "exe": "/e/strata-vision-hip"}, 16384), 3674)

            # Unreadable mmproj falls back to legacy 2048 / 3674
            with mock.patch("os.path.getsize", side_effect=OSError("missing")):
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 2048)
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)

            # Sub-8-bit quantized mmproj (< 512 MiB, expanded to F16 on GPU) falls back to legacy 2048 / 3674
            with mock.patch("os.path.getsize", return_value=300 * (1 << 20)):
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 2048)
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)

        # STRATA_VIT_Q8_EXPAND=1 expands Q8_0 weights to F16 -> falls back to legacy 2048 / 3674
        q8_expand_env = {**base_env, "STRATA_VIT_Q8_EXPAND": "1", "STRATA_VIT_CUDA_FAST": "1"}
        with mock.patch.dict(os.environ, q8_expand_env, clear=True):
            with mock.patch("os.path.getsize", return_value=586 * (1 << 20)):
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 2048)
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)

        # With STRATA_VIT_CUDA_FAST=1 (dead 1 GiB score buffer omitted), 16,384-token budget drops below legacy 3,674
        fast_env = {**base_env, "STRATA_VIT_CUDA_FAST": "1"}
        with mock.patch.dict(os.environ, fast_env, clear=True):
            with mock.patch("os.path.getsize", return_value=861 * (1 << 20)):
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 1792)
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 2944)
                self.assertEqual(Vision.elastic_ask_mib(vis, 0), 2944)
            with mock.patch("os.path.getsize", return_value=586 * (1 << 20)):
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 2688)

    def test_cuda_elastic_budget_on_demand_24g_vs_96g_and_guards(self):
        import os
        import serve.server as S

        env = {**os.environ, "STRATA_VISION_CUDA_ELASTIC_BUDGET": "1"}
        with mock.patch.dict(os.environ, env, clear=True):
            # 24 GiB CUDA + strata-poly + --batch 2 -> True; apply_vision_defaults sets elastic=True and NOT elastic_release_after_encode
            with mock.patch.object(S, "_cuda_gpu_total_mib", return_value=24564):
                self.assertTrue(S.vision_on_demand_by_default(self._cfg()))
                self.assertTrue(S.vision_on_demand_by_default(self._cfg(args=["--vision", "--slots", "2"])))
                self.assertTrue(S.vision_on_demand_by_default(self._cfg(args=["--vision", "--kv-grow"])))
                self.assertTrue(S.vision_on_demand_by_default(self._cfg(args=["--vision"], parallel=2)))
                applied = S.apply_vision_defaults(self._cfg())
                self.assertIs(applied["vision"]["elastic"], True)
                self.assertNotIn("elastic_release_after_encode", applied["vision"])

                # Multi-GPU (--layer-split, --layer-split=..., gpu=[0, 1], --peer-device, --peer-device=...) stays False
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(args=["--vision", "--layer-split", "0.5"])))
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(args=["--vision", "--layer-split=0.5"])))
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(args=["--vision", "--batch", "2", "--layer-split", "0.5"])))
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(gpu=[0, 1])))
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(args=["--vision", "--peer-device", "1"])))
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(args=["--vision", "--peer-device=1"])))

                # replicas / split_serve / multi-GPU CUDA_VISIBLE_DEVICES (when top-level gpu omitted) stay False
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(replicas=2)))
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(split_serve={"prefill_gpu": 0, "decode_gpu": 1})))
                no_gpu_multi_cvd = self._cfg(env={"CUDA_VISIBLE_DEVICES": "0,1"})
                no_gpu_multi_cvd.pop("gpu", None)
                self.assertFalse(S.vision_on_demand_by_default(no_gpu_multi_cvd))

                # Non-poly strata engine + --batch 2 stays False
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(exe="/e/strata")))

            # 96 GiB CUDA + --batch 4 stays False (resident encoder)
            with mock.patch.object(S, "_cuda_gpu_total_mib", return_value=97887):
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(args=["--vision", "--batch", "4"])))
                self.assertFalse(S.vision_on_demand_by_default(self._cfg(args=["--vision"], parallel=4)))

    def test_cuda_fast_handoff_skips_sleep_only_when_vram_free_sufficient(self):
        import os

        env = {**os.environ, "STRATA_VISION_CUDA_FAST_HANDOFF": "1"}
        with mock.patch.dict(os.environ, env, clear=True):
            # vram_free_mib >= elastic_mib -> skip 0.2 s sleep
            svc, _, vis = self._make_handoff_service({"vram_free_mib": 1792})
            with mock.patch("serve.server.time.sleep") as m_sleep:
                svc._vision_up()
            m_sleep.assert_not_called()
            self.assertEqual(vis.starts, 1)

            # vram_free_mib < elastic_mib -> still sleep 0.2 s
            svc2, _, _ = self._make_handoff_service({"vram_free_mib": 1024})
            with mock.patch("serve.server.time.sleep") as m_sleep:
                svc2._vision_up()
            m_sleep.assert_called_once_with(0.2)

            # vram_free_mib missing -> still sleep 0.2 s
            svc3, _, _ = self._make_handoff_service({})
            with mock.patch("serve.server.time.sleep") as m_sleep:
                svc3._vision_up()
            m_sleep.assert_called_once_with(0.2)

    def test_cuda_gpu_total_mib_uses_cvd_first_token_or_explicit_gpu(self):
        import os
        import serve.server as S

        ok = mock.Mock(returncode=0, stdout="24564\n")
        no_gpu_cfg = self._cfg()
        no_gpu_cfg.pop("gpu", None)

        # Unset CUDA_VISIBLE_DEVICES defaults to GPU 0
        env_no_cvd = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        with mock.patch("serve.server.subprocess.run", return_value=ok) as m_run:
            with mock.patch.dict(os.environ, env_no_cvd, clear=True):
                self.assertEqual(S._cuda_gpu_total_mib(no_gpu_cfg), 24564)
            self.assertEqual(m_run.call_args[0][0][:3], ["nvidia-smi", "-i", "0"])

        # os.environ CUDA_VISIBLE_DEVICES uses first token
        with mock.patch("serve.server.subprocess.run", return_value=ok) as m_run:
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,1"}, clear=False):
                self.assertEqual(S._cuda_gpu_total_mib(no_gpu_cfg), 24564)
            cmd = m_run.call_args[0][0]
            self.assertEqual(cmd[:3], ["nvidia-smi", "-i", "3"])

        # cfg["env"]["CUDA_VISIBLE_DEVICES"] takes precedence over os.environ
        cfg_env_cvd = {**no_gpu_cfg, "env": {"CUDA_VISIBLE_DEVICES": "5,2"}}
        with mock.patch("serve.server.subprocess.run", return_value=ok) as m_run:
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,1"}, clear=False):
                self.assertEqual(S._cuda_gpu_total_mib(cfg_env_cvd), 24564)
            self.assertEqual(m_run.call_args[0][0][:3], ["nvidia-smi", "-i", "5"])

        # Empty / "-1" / "none" CUDA_VISIBLE_DEVICES means no visible GPU -> return None (do not query GPU 0)
        with mock.patch("serve.server.subprocess.run", return_value=ok) as m_run:
            for disabled in ("", "-1", "none", "None"):
                m_run.reset_mock()
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": disabled}, clear=False):
                    self.assertIsNone(S._cuda_gpu_total_mib(no_gpu_cfg))
                m_run.assert_not_called()
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=False):
                    self.assertIsNone(S._cuda_gpu_total_mib({**no_gpu_cfg, "env": {"CUDA_VISIBLE_DEVICES": disabled}}))
                m_run.assert_not_called()

        # Explicit cfg["gpu"] takes precedence over both cfg["env"] and os.environ
        with mock.patch("serve.server.subprocess.run", return_value=ok) as m_run:
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,1"}, clear=False):
                self.assertEqual(S._cuda_gpu_total_mib(self._cfg(gpu=2, env={"CUDA_VISIBLE_DEVICES": "5"})), 24564)
            cmd = m_run.call_args[0][0]
            self.assertEqual(cmd[:3], ["nvidia-smi", "-i", "2"])


class TestWin8gSm120ElasticVisionDefault(unittest.TestCase):
    """Strictly hardware-tier-whitelisted Windows 8 GiB sm_120 WDDM elastic GPU vision defaults:
    positive tier match, non-matching GPU/OS/backend/multi-GPU byte-identical baseline, and
    explicit override / STRATA_CUDA_AUTOTUNE rollback precedence."""

    BASE_CFG = {
        "exe": "C:/e/strata-poly.exe",
        "backend": "cuda",
        "gpu": 0,
        "args": ["--max-context", "32768", "--vision", "--batch", "2"],
        "vision": {
            "exe": "C:/e/strata-vision.exe",
            "mmproj": "C:/m/mmproj-Q8_0.gguf",
            "model": "C:/m/model.gguf",
            "gpu": True,
            "max_tokens": 1024,
        },
    }
    _STRIP_ENV_KEYS = (
        "STRATA_VISION_CUDA_ELASTIC_BUDGET",
        "STRATA_VISION_CUDA_FAST_HANDOFF",
        "STRATA_VIT_CUDA_FAST",
        "STRATA_VIT_Q8_EXPAND",
        "STRATA_CUDA_AUTOTUNE",
        "STRATA_CUDA_WIN8G_LOW_RAM",
        "CUDA_VISIBLE_DEVICES",
    )

    def _cfg(self, **over):
        import copy
        c = copy.deepcopy(self.BASE_CFG)
        for k, v in over.items():
            if k == "vision":
                c["vision"].update(v)
            else:
                c[k] = v
        return c

    def _clean_env(self, extra: dict | None = None) -> dict:
        import os
        env = {k: v for k, v in os.environ.items() if k not in self._STRIP_ENV_KEYS}
        if extra:
            env.update(extra)
        return env

    @contextlib.contextmanager
    def _mock_topology(
        self,
        *,
        platform_name: str = "win32",
        machine: str = "AMD64",
        smi_stdout: str = "8151, 12.0, WDDM\n",
        smi_rc: int = 0,
        host_ram_gib: float = 31.3,
        mmproj_bytes: int = 586 * (1 << 20),
        env_extra: dict | None = None,
        shared_nv: bool = False,
    ):
        import os
        import serve.server as S

        smi_res = mock.Mock(returncode=smi_rc, stdout=smi_stdout)
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, self._clean_env(env_extra), clear=True))
            stack.enter_context(mock.patch.object(sys, "platform", platform_name))
            stack.enter_context(mock.patch("platform.machine", return_value=machine))
            stack.enter_context(mock.patch.object(S, "_qwen4_host_ram_gib", return_value=host_ram_gib))
            stack.enter_context(mock.patch("serve.server.vision_reader.shared_memory_nvidia_host", return_value=shared_nv))
            m_run = stack.enter_context(mock.patch("serve.server.subprocess.run", return_value=smi_res))
            stack.enter_context(mock.patch("serve.server.os.path.getsize", return_value=mmproj_bytes))
            yield m_run

    def _make_handoff_service(self, vram_return: dict, *, vision_obj=None, elastic_mib: int = 1536):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = VramEngine(tok)
        eng.loaded = True
        orig_vram = eng.vram

        def fake_vram(reserve_mib, timeout=120.0, device=None):
            res = orig_vram(reserve_mib, timeout=timeout, device=device)
            res.pop("vram_free_mib", None)
            res.update(vram_return)
            return res

        eng.vram = fake_vram
        if vision_obj is None:
            vis = ElasticVision(d)
            vis.elastic_mib = elastic_mib
        else:
            vis = vision_obj
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        return svc, eng, vis

    def _make_real_vision(self, vcfg: dict, *, env: dict | None = None, allow_win8g_default: bool = True) -> Vision:
        v = Vision(vcfg, env=env, lazy=True, allow_win8g_default=allow_win8g_default)
        v.started = []

        def fake_start():
            v.started.append(v.spawn[0][0])
            v.proc = mock.Mock()
            v.proc.poll.return_value = None
            v.stopped = False

        v._start_reader = fake_start
        v.close = lambda: None
        return v

    def test_win8g_sm120_positive_tier_match_zero_env(self):
        import serve.server as S

        vis = dict(self.BASE_CFG["vision"])

        # Q8_0 (586 MiB): 1,536 MiB @ 1024 tok, 2,688 MiB @ 16384 tok (fast_vit auto-ON)
        with self._mock_topology(mmproj_bytes=586 * (1 << 20)):
            self.assertTrue(S._is_win_sm120_8g_wddm_gpu(self._cfg()))
            self.assertTrue(S._cuda_elastic_budget_enabled(self._cfg()))
            self.assertTrue(S._cuda_fast_handoff_enabled(self._cfg()))
            self.assertTrue(S._cuda_vit_fast_enabled(self._cfg()))
            self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 1536)
            self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 2688)
            self.assertEqual(Vision.elastic_ask_mib(vis, 0), 2688)

            # on-demand default ON for --batch 2 and --kv-grow
            self.assertTrue(S.vision_on_demand_by_default(self._cfg()))
            self.assertTrue(S.vision_on_demand_by_default(self._cfg(args=["--max-context", "32768", "--vision", "--kv-grow"])))

            # apply_vision_defaults turns on elastic, elastic_release_after_encode, fast_warmup, and vram_elastic
            applied = S.apply_vision_defaults(self._cfg())
            self.assertIs(applied["vision"]["elastic"], True)
            self.assertIs(applied["vision"]["elastic_release_after_encode"], True)
            self.assertIs(applied["vision"]["fast_warmup"], True)
            self.assertIs(applied["vram_elastic"], True)

            # Service._vision_up skips 0.2 s sleep iff vram_free_mib >= 1536 (both Vision and ElasticVision)
            for make_vis in (
                lambda: None,
                lambda: self._make_real_vision({**vis, "elastic": True}),
            ):
                svc, _, _ = self._make_handoff_service({"vram_free_mib": 1536}, vision_obj=make_vis())
                with mock.patch("serve.server.time.sleep") as m_sleep:
                    svc._vision_up()
                m_sleep.assert_not_called()

                svc_low, _, _ = self._make_handoff_service({"vram_free_mib": 1024}, vision_obj=make_vis())
                with mock.patch("serve.server.time.sleep") as m_sleep:
                    svc_low._vision_up()
                m_sleep.assert_called_once_with(0.2)

                svc_miss, _, _ = self._make_handoff_service({}, vision_obj=make_vis())
                with mock.patch("serve.server.time.sleep") as m_sleep:
                    svc_miss._vision_up()
                m_sleep.assert_called_once_with(0.2)

        # BF16 (861 MiB): 1,792 MiB @ 1024 tok, 2,944 MiB @ 16384 tok
        with self._mock_topology(mmproj_bytes=861 * (1 << 20)):
            self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 1792)
            self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 2944)
            self.assertEqual(Vision.elastic_ask_mib(vis, 0), 2944)

        # Inclusive VRAM boundary checks (7 GiB = 7168 MiB and 10 GiB = 10240 MiB, 28.0 GiB host RAM)
        for vram_mib in (7 * 1024, 10 * 1024):
            with self.subTest(vram_mib=vram_mib), self._mock_topology(
                smi_stdout=f"{vram_mib}, 12.0, WDDM\n", host_ram_gib=28.0
            ):
                self.assertTrue(S._is_win_sm120_8g_wddm_gpu(self._cfg()))

    def test_cuda_gpu_info_windows_csv_and_selector_precedence(self):
        import serve.server as S

        with self._mock_topology(smi_stdout="8151, 12.0, WDDM\n") as m_run:
            info = S._cuda_gpu_info(self._cfg(gpu=0))
            self.assertEqual(info, {"total_mib": 8151, "compute_cap": (12, 0), "driver_model": "WDDM"})
            cmd = m_run.call_args[0][0]
            self.assertEqual(cmd[:3], ["nvidia-smi", "-i", "0"])
            self.assertIn("--query-gpu=memory.total,compute_cap,driver_model.current", cmd)

        # Selector precedence: cuda_device > gpu > cfg.env.CUDA_VISIBLE_DEVICES > env > os.environ > "0"
        with self._mock_topology(env_extra={"CUDA_VISIBLE_DEVICES": "9"}) as m_run:
            # 1. cuda_device (including 0) wins over gpu, cfg.env, env, os.environ
            S._cuda_gpu_info({"cuda_device": 0, "gpu": 2, "env": {"CUDA_VISIBLE_DEVICES": "5"}}, env={"CUDA_VISIBLE_DEVICES": "4"})
            self.assertEqual(m_run.call_args[0][0][:3], ["nvidia-smi", "-i", "0"])

            # 2. gpu wins over cfg.env, env, os.environ
            S._cuda_gpu_info({"gpu": 2, "env": {"CUDA_VISIBLE_DEVICES": "5"}}, env={"CUDA_VISIBLE_DEVICES": "4"})
            self.assertEqual(m_run.call_args[0][0][:3], ["nvidia-smi", "-i", "2"])

            # 3. cfg.env.CUDA_VISIBLE_DEVICES wins over env and os.environ
            S._cuda_gpu_info({"gpu": True, "env": {"CUDA_VISIBLE_DEVICES": "5,1"}}, env={"CUDA_VISIBLE_DEVICES": "4"})
            self.assertEqual(m_run.call_args[0][0][:3], ["nvidia-smi", "-i", "5"])

            # 4. explicit env["CUDA_VISIBLE_DEVICES"] wins over os.environ
            S._cuda_gpu_info({"gpu": True}, env={"CUDA_VISIBLE_DEVICES": "4,2"})
            self.assertEqual(m_run.call_args[0][0][:3], ["nvidia-smi", "-i", "4"])

            # 5. os.environ["CUDA_VISIBLE_DEVICES"] when unset in cfg.env and env
            S._cuda_gpu_info({"gpu": True}, env={})
            self.assertEqual(m_run.call_args[0][0][:3], ["nvidia-smi", "-i", "9"])

            # Disabled CUDA_VISIBLE_DEVICES returns None without spawning nvidia-smi
            for disabled in ("", "-1", "none", "None"):
                m_run.reset_mock()
                self.assertIsNone(S._cuda_gpu_info({"gpu": True}, env={"CUDA_VISIBLE_DEVICES": disabled}))
                m_run.assert_not_called()

        # Non-Windows uses baseline single-column query
        with self._mock_topology(platform_name="linux", machine="x86_64", smi_stdout="24564\n") as m_run:
            info = S._cuda_gpu_info(self._cfg(gpu=0))
            self.assertEqual(info, {"total_mib": 24564, "compute_cap": None, "driver_model": None})
            self.assertIn("--query-gpu=memory.total", m_run.call_args[0][0])

    def test_non_matching_tiers_backends_and_multi_gpu_stay_byte_identical(self):
        import serve.server as S

        vis = dict(self.BASE_CFG["vision"])

        # Hardware / OS mismatches (all stay 2048/3674, on_demand=False with --batch 2, sleep(0.2) called)
        hw_cases = [
            ("linux_sm120_8g", dict(platform_name="linux", machine="x86_64", smi_stdout="8151, 12.0, WDDM\n")),
            ("linux_sm120_96g", dict(platform_name="linux", machine="x86_64", smi_stdout="97887, 12.0, N/A\n")),
            ("linux_sm89_24g", dict(platform_name="linux", machine="x86_64", smi_stdout="24564, 8.9, N/A\n")),
            ("win_sm89_8g", dict(platform_name="win32", smi_stdout="8151, 8.9, WDDM\n")),
            ("win_sm86_8g", dict(platform_name="win32", smi_stdout="8151, 8.6, WDDM\n")),
            ("win_sm121_8g", dict(platform_name="win32", smi_stdout="8151, 12.1, WDDM\n")),
            ("win_sm120_6g", dict(platform_name="win32", smi_stdout="6144, 12.0, WDDM\n")),
            ("win_sm120_12g", dict(platform_name="win32", smi_stdout="12288, 12.0, WDDM\n")),
            ("win_sm120_16g", dict(platform_name="win32", smi_stdout="16384, 12.0, WDDM\n")),
            ("win_sm120_8g_tcc", dict(platform_name="win32", smi_stdout="8151, 12.0, TCC\n")),
            ("win_sm120_8g_low_ram", dict(platform_name="win32", smi_stdout="8151, 12.0, WDDM\n", host_ram_gib=16.0)),
            ("win_smi_fail", dict(platform_name="win32", smi_stdout="", smi_rc=1)),
            ("win_smi_1col", dict(platform_name="win32", smi_stdout="8151\n")),
        ]
        for label, kw in hw_cases:
            with self.subTest(case=label), self._mock_topology(**kw) as m_run:
                self.assertFalse(S._is_win_sm120_8g_wddm_gpu(self._cfg()))
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 2048)
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)
                self.assertFalse(S.vision_on_demand_by_default(self._cfg()))
                # Non-batch plain NVIDIA config must NOT receive elastic_release_after_encode or fast_warmup
                plain = S.apply_vision_defaults(self._cfg(args=["--max-context", "32768", "--vision"]))
                self.assertNotIn("elastic_release_after_encode", plain["vision"])
                self.assertNotIn("fast_warmup", plain["vision"])
                svc, _, _ = self._make_handoff_service({"vram_free_mib": 4096}, elastic_mib=2048)
                with mock.patch("serve.server.time.sleep") as m_sleep:
                    svc._vision_up()
                m_sleep.assert_called_once_with(0.2)
                if kw.get("platform_name") == "linux":
                    m_run.assert_not_called()

        # HIP / SYCL on Windows 8G sm_120 host stay untouched
        with self._mock_topology():
            for backend, exe in (("hip", "C:/e/strata-vision-hip.exe"), ("sycl", "C:/e/strata-vision-sycl.exe")):
                with self.subTest(backend=backend):
                    cfg_b = self._cfg(backend=backend, vision={"exe": exe})
                    self.assertFalse(S._is_win_sm120_8g_wddm_gpu(cfg_b))
                    self.assertEqual(Vision.elastic_ask_mib(cfg_b["vision"], 1024), 2048)
                    self.assertEqual(Vision.elastic_ask_mib(cfg_b["vision"], 16384), 3674)
                    self.assertFalse(S.vision_on_demand_by_default(cfg_b))
                    v_b = self._make_real_vision({**cfg_b["vision"], "elastic": True})
                    self.assertFalse(v_b._cuda_fast_handoff_default)
                    svc_b, _, _ = self._make_handoff_service({"vram_free_mib": 4096}, vision_obj=v_b)
                    with mock.patch("serve.server.time.sleep") as m_sleep:
                        svc_b._vision_up()
                    m_sleep.assert_called_once_with(0.2)

        # macOS (darwin) never runs nvidia-smi and keeps macOS sizing
        with self._mock_topology(platform_name="darwin", machine="arm64") as m_run:
            self.assertFalse(S._is_win_sm120_8g_wddm_gpu(self._cfg(backend="metal")))
            self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 1024)
            m_run.assert_not_called()

        # Multi-GPU and non-poly configs on Windows 8G sm_120 stay OFF
        with self._mock_topology():
            no_gpu_multi_cvd = self._cfg(env={"CUDA_VISIBLE_DEVICES": "0,1"})
            no_gpu_multi_cvd.pop("gpu", None)
            multi_and_nonpoly = [
                ("gpu_list_2", self._cfg(gpu=[0, 1])),
                ("layer_split", self._cfg(args=["--vision", "--batch", "2", "--layer-split", "0.5"])),
                ("layer_split_eq", self._cfg(args=["--vision", "--batch", "2", "--layer-split=0.5"])),
                ("peer_device", self._cfg(args=["--vision", "--batch", "2", "--peer-device", "1"])),
                ("peer_device_eq", self._cfg(args=["--vision", "--batch", "2", "--peer-device=1"])),
                ("replicas_2", self._cfg(replicas=2)),
                ("split_serve", self._cfg(split_serve={"prefill_gpu": 0, "decode_gpu": 1})),
                ("cvd_multi", no_gpu_multi_cvd),
                ("non_poly_strata", self._cfg(exe="C:/e/strata.exe")),
            ]
            for label, cfg_m in multi_and_nonpoly:
                with self.subTest(case=label):
                    self.assertFalse(S.vision_on_demand_by_default(cfg_m))
                    if label != "non_poly_strata":
                        self.assertFalse(S._is_win_sm120_8g_wddm_gpu(cfg_m))
            # Non-poly plain NVIDIA config does NOT get elastic_release_after_encode or fast_warmup
            non_poly_plain = S.apply_vision_defaults(self._cfg(exe="C:/e/strata.exe", args=["--vision"]))
            self.assertIs(non_poly_plain["vision"]["elastic"], True)
            self.assertNotIn("elastic_release_after_encode", non_poly_plain["vision"])
            self.assertNotIn("fast_warmup", non_poly_plain["vision"])

    def test_explicit_overrides_rollback_and_allow_win8g_default(self):
        import serve.server as S

        vis = dict(self.BASE_CFG["vision"])

        with self._mock_topology():
            # 1. Explicit vision.elastic_mib always wins
            for explicit_mib in (2048, 2500, 1024):
                self.assertEqual(Vision.elastic_ask_mib({**vis, "elastic_mib": explicit_mib}, 1024), explicit_mib)
                self.assertEqual(Vision.elastic_ask_mib({**vis, "elastic_mib": explicit_mib}, 16384), explicit_mib)

            # 2. Explicit vision.elastic=False, elastic_release_after_encode=False, and fast_warmup=False/None win
            opt_out_el = S.apply_vision_defaults(self._cfg(vision={"elastic": False}))
            self.assertIs(opt_out_el["vision"]["elastic"], False)
            self.assertNotIn("elastic_release_after_encode", opt_out_el["vision"])
            self.assertNotIn("fast_warmup", opt_out_el["vision"])

            opt_out_rel = S.apply_vision_defaults(self._cfg(vision={"elastic_release_after_encode": False}))
            self.assertIs(opt_out_rel["vision"]["elastic"], True)
            self.assertIs(opt_out_rel["vision"]["elastic_release_after_encode"], False)
            self.assertIs(opt_out_rel["vision"]["fast_warmup"], True)

            opt_out_fw = S.apply_vision_defaults(self._cfg(vision={"fast_warmup": False}))
            self.assertIs(opt_out_fw["vision"]["elastic"], True)
            self.assertIs(opt_out_fw["vision"]["elastic_release_after_encode"], True)
            self.assertIs(opt_out_fw["vision"]["fast_warmup"], False)

            opt_none_fw = S.apply_vision_defaults(self._cfg(vision={"fast_warmup": None}))
            self.assertIsNone(opt_none_fw["vision"]["fast_warmup"])

            # 3. Vision(..., allow_win8g_default=False) keeps 2048 and sleep(0.2) unless explicit env =1
            v_dis = self._make_real_vision({**vis, "elastic": True}, allow_win8g_default=False)
            self.assertEqual(v_dis.elastic_mib, 2048)
            self.assertFalse(v_dis._cuda_fast_handoff_default)
            svc_dis, _, _ = self._make_handoff_service({"vram_free_mib": 4096}, vision_obj=v_dis)
            with mock.patch("serve.server.time.sleep") as m_sleep:
                svc_dis._vision_up()
            m_sleep.assert_called_once_with(0.2)

        # Explicit env =1 still activates budget and fast handoff even when allow_win8g_default=False
        with self._mock_topology(env_extra={
            "STRATA_VISION_CUDA_ELASTIC_BUDGET": "1",
            "STRATA_VISION_CUDA_FAST_HANDOFF": "1",
            "STRATA_VIT_CUDA_FAST": "1",
        }):
            v_ov = self._make_real_vision({**vis, "elastic": True}, allow_win8g_default=False)
            self.assertEqual(v_ov.elastic_mib, 1536)
            self.assertEqual(Vision.elastic_ask_mib(vis, 16384, allow_win8g_default=False), 2688)
            svc_ov, _, _ = self._make_handoff_service({"vram_free_mib": 2048}, vision_obj=v_ov)
            with mock.patch("serve.server.time.sleep") as m_sleep:
                svc_ov._vision_up()
            m_sleep.assert_not_called()

        # 4. Individual rollback env vars on Win8G sm_120
        for off_val in ("0", "off", "false", "no"):
            with self.subTest(budget_off=off_val), self._mock_topology(
                env_extra={"STRATA_VISION_CUDA_ELASTIC_BUDGET": off_val}
            ):
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 2048)
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)
                self.assertFalse(S.vision_on_demand_by_default(self._cfg()))
                plain = S.apply_vision_defaults(self._cfg(args=["--vision"]))
                self.assertNotIn("elastic_release_after_encode", plain["vision"])

        with self._mock_topology(env_extra={"STRATA_VISION_CUDA_FAST_HANDOFF": "0"}):
            v_fh0 = self._make_real_vision({**vis, "elastic": True})
            svc_fh0, _, _ = self._make_handoff_service({"vram_free_mib": 4096}, vision_obj=v_fh0)
            with mock.patch("serve.server.time.sleep") as m_sleep:
                svc_fh0._vision_up()
            m_sleep.assert_called_once_with(0.2)

        with self._mock_topology(env_extra={"STRATA_VIT_CUDA_FAST": "0"}):
            self.assertFalse(S._cuda_vit_fast_enabled(self._cfg()))
            self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 1536)
            self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)

        # 5. Global STRATA_CUDA_AUTOTUNE rollback turns all three features + release_after_encode OFF
        for off_val in ("0", "off", "false", "no"):
            with self.subTest(autotune_off=off_val), self._mock_topology(
                env_extra={"STRATA_CUDA_AUTOTUNE": off_val}
            ):
                self.assertFalse(S._is_win_sm120_8g_wddm_gpu(self._cfg()))
                self.assertFalse(S._cuda_elastic_budget_enabled(self._cfg()))
                self.assertFalse(S._cuda_fast_handoff_enabled(self._cfg()))
                self.assertFalse(S._cuda_vit_fast_enabled(self._cfg()))
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 2048)
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)
                self.assertFalse(S.vision_on_demand_by_default(self._cfg()))
                plain = S.apply_vision_defaults(self._cfg(args=["--vision"]))
                self.assertNotIn("elastic_release_after_encode", plain["vision"])
                v_at0 = self._make_real_vision({**vis, "elastic": True})
                svc_at0, _, _ = self._make_handoff_service({"vram_free_mib": 4096}, vision_obj=v_at0)
                with mock.patch("serve.server.time.sleep") as m_sleep:
                    svc_at0._vision_up()
                m_sleep.assert_called_once_with(0.2)

        # 6. Explicit feature env =1 STILL overrides STRATA_CUDA_AUTOTUNE=0
        with self._mock_topology(env_extra={
            "STRATA_CUDA_AUTOTUNE": "0",
            "STRATA_VISION_CUDA_ELASTIC_BUDGET": "1",
            "STRATA_VISION_CUDA_FAST_HANDOFF": "1",
            "STRATA_VIT_CUDA_FAST": "1",
        }):
            self.assertTrue(S._cuda_elastic_budget_enabled(self._cfg()))
            self.assertTrue(S._cuda_fast_handoff_enabled(self._cfg()))
            self.assertTrue(S._cuda_vit_fast_enabled(self._cfg()))
            self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 1536)
            self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 2688)
            self.assertTrue(S.vision_on_demand_by_default(self._cfg()))
            v_over = self._make_real_vision({**vis, "elastic": True})
            svc_over, _, _ = self._make_handoff_service({"vram_free_mib": 1536}, vision_obj=v_over)
            with mock.patch("serve.server.time.sleep") as m_sleep:
                svc_over._vision_up()
            m_sleep.assert_not_called()

    def test_win8g_vision_default_allowed_and_expert_gpu_guards(self):
        import serve.server as S

        vis = dict(self.BASE_CFG["vision"])
        # Positive single-GPU strata-poly CUDA match (explicit backend or None)
        self.assertTrue(S._win8g_vision_default_allowed(self._cfg(), vis))
        self.assertTrue(S._win8g_vision_default_allowed(self._cfg(backend=None), vis))
        self.assertTrue(S._win8g_vision_default_allowed(self._cfg()))

        # All disallowed configs: --expert-gpu, pinned cuda_device, multi-GPU, split, replicas, non-poly, non-CUDA
        disallowed = [
            ("expert_gpu_space", self._cfg(args=["--vision", "--batch", "2", "--expert-gpu", "1"]), vis),
            ("expert_gpu_eq", self._cfg(args=["--vision", "--batch", "2", "--expert-gpu=1"]), vis),
            ("vcfg_cuda_device_0", self._cfg(), {**vis, "cuda_device": 0}),
            ("cfg_vision_cuda_device", self._cfg(vision={"cuda_device": 1}), None),
            ("gpu_list_2", self._cfg(gpu=[0, 1]), vis),
            ("layer_split", self._cfg(args=["--vision", "--layer-split", "0.5"]), vis),
            ("layer_split_eq", self._cfg(args=["--vision", "--layer-split=0.5"]), vis),
            ("peer_device", self._cfg(args=["--vision", "--peer-device", "1"]), vis),
            ("replicas_2", self._cfg(replicas=2), vis),
            ("split_serve", self._cfg(split_serve={"prefill_gpu": 0, "decode_gpu": 1}), vis),
            ("non_poly_strata", self._cfg(exe="C:/e/strata.exe"), vis),
            ("hip_backend", self._cfg(backend="hip"), vis),
            ("sycl_backend", self._cfg(backend="sycl"), vis),
        ]
        for label, cfg_case, vcfg_case in disallowed:
            with self.subTest(case=label):
                self.assertFalse(S._win8g_vision_default_allowed(cfg_case, vcfg_case))

        # --expert-gpu and vision.cuda_device also fail closed in _is_win_sm120_8g_wddm_gpu / vision_on_demand_by_default
        with self._mock_topology() as m_run:
            for args in (
                ["--vision", "--batch", "2", "--expert-gpu", "1"],
                ["--vision", "--batch", "2", "--expert-gpu=1"],
            ):
                cfg_eg = self._cfg(args=args)
                self.assertFalse(S._is_win_sm120_8g_wddm_gpu(cfg_eg))
                self.assertFalse(S.vision_on_demand_by_default(cfg_eg))
            cfg_pinned = self._cfg(vision={"cuda_device": 0})
            self.assertFalse(S._is_win_sm120_8g_wddm_gpu(cfg_pinned))
            self.assertFalse(S.vision_on_demand_by_default(cfg_pinned))
            m_run.assert_not_called()

    def test_cfg_env_overrides_and_single_nvidia_smi_spawn_bounds(self):
        import serve.server as S

        vis = dict(self.BASE_CFG["vision"])

        # 1. cfg["env"] carrying STRATA_CUDA_AUTOTUNE="0" rolls back even when os.environ has STRATA_CUDA_AUTOTUNE="1"
        with self._mock_topology(env_extra={"STRATA_CUDA_AUTOTUNE": "1"}) as m_run:
            cfg_at0 = self._cfg(env={"STRATA_CUDA_AUTOTUNE": "0"})
            self.assertFalse(S._is_win_sm120_8g_wddm_gpu(cfg_at0))
            self.assertFalse(S.vision_on_demand_by_default(cfg_at0))
            plain_at0 = S.apply_vision_defaults(self._cfg(args=["--vision"], env={"STRATA_CUDA_AUTOTUNE": "0"}))
            self.assertNotIn("elastic_release_after_encode", plain_at0["vision"])
            self.assertNotIn("fast_warmup", plain_at0["vision"])
            m_run.assert_not_called()

        # 2. cfg["env"] carrying STRATA_VISION_CUDA_ELASTIC_BUDGET="0" overrides os.environ="1"
        with self._mock_topology(env_extra={"STRATA_VISION_CUDA_ELASTIC_BUDGET": "1"}) as m_run:
            cfg_b0 = self._cfg(env={"STRATA_VISION_CUDA_ELASTIC_BUDGET": "0"})
            self.assertFalse(S._cuda_elastic_budget_enabled(cfg_b0))
            self.assertFalse(S.vision_on_demand_by_default(cfg_b0))
            plain_b0 = S.apply_vision_defaults(
                self._cfg(args=["--vision"], env={"STRATA_VISION_CUDA_ELASTIC_BUDGET": "0"})
            )
            self.assertNotIn("elastic_release_after_encode", plain_b0["vision"])
            self.assertEqual(Vision.elastic_ask_mib({**vis, "env": {"STRATA_VISION_CUDA_ELASTIC_BUDGET": "0"}}, 1024), 2048)
            m_run.assert_not_called()

        # 3. cfg["env"] carrying STRATA_VISION_CUDA_ELASTIC_BUDGET="1" overrides os.environ="0"
        with self._mock_topology(env_extra={"STRATA_VISION_CUDA_ELASTIC_BUDGET": "0"}):
            cfg_b1 = self._cfg(env={"STRATA_VISION_CUDA_ELASTIC_BUDGET": "1"})
            self.assertTrue(S._cuda_elastic_budget_enabled(cfg_b1))
            self.assertTrue(S.vision_on_demand_by_default(cfg_b1))
            applied_b1 = S.apply_vision_defaults(cfg_b1)
            self.assertIs(applied_b1["vision"]["elastic"], True)
            self.assertIs(applied_b1["vision"]["elastic_release_after_encode"], True)
            self.assertEqual(Vision.elastic_ask_mib({**vis, "env": {"STRATA_VISION_CUDA_ELASTIC_BUDGET": "1"}}, 1024), 1536)

        # 4. Single nvidia-smi spawn bound: apply_vision_defaults(cfg) <= 1 spawn on Win8G 0-env
        with self._mock_topology() as m_run:
            applied = S.apply_vision_defaults(self._cfg())
            self.assertIs(applied["vision"]["elastic"], True)
            self.assertIs(applied["vision"]["elastic_release_after_encode"], True)
            self.assertIs(applied["vram_elastic"], True)
            self.assertLessEqual(m_run.call_count, 1)

        # 5. Single nvidia-smi spawn bound: Vision(vis, lazy=True) <= 1 spawn on Win8G 0-env
        with self._mock_topology() as m_run:
            v = self._make_real_vision({**vis, "elastic": True})
            self.assertEqual(v.elastic_mib, 1536)
            self.assertTrue(v._cuda_fast_handoff_default)
            self.assertLessEqual(m_run.call_count, 1)

        # 6. Explicit STRATA_VISION_CUDA_FAST_HANDOFF skips extra probe in Vision.__init__
        with self._mock_topology(env_extra={"STRATA_VISION_CUDA_FAST_HANDOFF": "0"}) as m_run:
            v_explicit_mib = self._make_real_vision({**vis, "elastic": True, "elastic_mib": 2048})
            self.assertEqual(v_explicit_mib.elastic_mib, 2048)
            self.assertFalse(v_explicit_mib._cuda_fast_handoff_default)
            self.assertEqual(m_run.call_count, 0)

    def test_win8g_sm120_low_ram_16g_opt_in_and_guards(self):
        import serve.server as S

        vis = dict(self.BASE_CFG["vision"])

        # 1. 16 GiB RAM with default unset STRATA_CUDA_WIN8G_LOW_RAM stays OFF (byte-identical baseline).
        with self._mock_topology(host_ram_gib=16.0):
            self.assertFalse(S._is_win_sm120_8g_wddm_gpu(self._cfg()))
            self.assertFalse(S._cuda_elastic_budget_enabled(self._cfg()))
            self.assertFalse(S._cuda_fast_handoff_enabled(self._cfg()))
            self.assertFalse(S._cuda_vit_fast_enabled(self._cfg()))
            self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 2048)
            self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 3674)
            self.assertFalse(S.vision_on_demand_by_default(self._cfg()))

        # 2. 16 GiB RAM + STRATA_CUDA_WIN8G_LOW_RAM truthy activates all Win8G vision features.
        for truthy in ("1", "true", "on", "yes", "TRUE"):
            with self.subTest(low_ram=truthy), self._mock_topology(
                host_ram_gib=16.0, env_extra={"STRATA_CUDA_WIN8G_LOW_RAM": truthy}
            ):
                self.assertTrue(S._is_win_sm120_8g_wddm_gpu(self._cfg()))
                self.assertTrue(S._cuda_elastic_budget_enabled(self._cfg()))
                self.assertTrue(S._cuda_fast_handoff_enabled(self._cfg()))
                self.assertTrue(S._cuda_vit_fast_enabled(self._cfg()))
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 1536)
                self.assertEqual(Vision.elastic_ask_mib(vis, 16384), 2688)
                self.assertTrue(S.vision_on_demand_by_default(self._cfg()))
                applied = S.apply_vision_defaults(self._cfg())
                self.assertIs(applied["vision"]["elastic"], True)
                self.assertIs(applied["vision"]["elastic_release_after_encode"], True)
                self.assertIs(applied["vram_elastic"], True)
                v_16g = self._make_real_vision({**vis, "elastic": True})
                self.assertEqual(v_16g.elastic_mib, 1536)
                self.assertTrue(v_16g._cuda_fast_handoff_default)
                svc_16g, _, _ = self._make_handoff_service({"vram_free_mib": 1536}, vision_obj=v_16g)
                with mock.patch("serve.server.time.sleep") as m_sleep:
                    svc_16g._vision_up()
                m_sleep.assert_not_called()

        # 3. 12.0 GiB inclusive floor accepted; < 12.0 GiB (11.9 GiB, 8.0 GiB) rejected even with opt-in.
        with self._mock_topology(host_ram_gib=12.0, env_extra={"STRATA_CUDA_WIN8G_LOW_RAM": "1"}):
            self.assertTrue(S._is_win_sm120_8g_wddm_gpu(self._cfg()))
        for too_low in (11.9, 8.0, 0.0):
            with self.subTest(ram_gib=too_low), self._mock_topology(
                host_ram_gib=too_low, env_extra={"STRATA_CUDA_WIN8G_LOW_RAM": "1"}
            ) as m_run:
                self.assertFalse(S._is_win_sm120_8g_wddm_gpu(self._cfg()))
                self.assertFalse(S.vision_on_demand_by_default(self._cfg()))
                self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 2048)
                m_run.assert_not_called()

        # 4. STRATA_CUDA_AUTOTUNE=0 overrides STRATA_CUDA_WIN8G_LOW_RAM=1.
        with self._mock_topology(
            host_ram_gib=16.0, env_extra={"STRATA_CUDA_WIN8G_LOW_RAM": "1", "STRATA_CUDA_AUTOTUNE": "0"}
        ) as m_run:
            self.assertFalse(S._is_win_sm120_8g_wddm_gpu(self._cfg()))
            self.assertFalse(S._cuda_elastic_budget_enabled(self._cfg()))
            self.assertFalse(S._cuda_fast_handoff_enabled(self._cfg()))
            self.assertFalse(S._cuda_vit_fast_enabled(self._cfg()))
            self.assertEqual(Vision.elastic_ask_mib(vis, 1024), 2048)
            self.assertFalse(S.vision_on_demand_by_default(self._cfg()))
            m_run.assert_not_called()

        # 5. cfg["env"] precedence over os.environ and propagation through child_env/vision_env.
        with self._mock_topology(host_ram_gib=16.0, env_extra={"STRATA_CUDA_WIN8G_LOW_RAM": "0"}):
            cfg_on = self._cfg(env={"STRATA_CUDA_WIN8G_LOW_RAM": "1"})
            self.assertTrue(S._is_win_sm120_8g_wddm_gpu(cfg_on))
            self.assertTrue(S.vision_on_demand_by_default(cfg_on))
            applied_on = S.apply_vision_defaults(cfg_on)
            self.assertIs(applied_on["vision"]["elastic"], True)
            self.assertIs(applied_on["vision"]["elastic_release_after_encode"], True)
            self.assertEqual(
                Vision.elastic_ask_mib({**vis, "env": {"STRATA_CUDA_WIN8G_LOW_RAM": "1"}}, 1024), 1536
            )
            c_env = S.child_env(cfg_on)
            v_env = S.vision_env(cfg_on, c_env)
            self.assertEqual(c_env.get("STRATA_CUDA_WIN8G_LOW_RAM"), "1")
            self.assertEqual(v_env.get("STRATA_CUDA_WIN8G_LOW_RAM"), "1")
            v_child = self._make_real_vision({**vis, "elastic": True}, env=v_env)
            self.assertEqual(v_child.elastic_mib, 1536)
            self.assertTrue(v_child._cuda_fast_handoff_default)

        with self._mock_topology(host_ram_gib=16.0, env_extra={"STRATA_CUDA_WIN8G_LOW_RAM": "1"}):
            cfg_off = self._cfg(env={"STRATA_CUDA_WIN8G_LOW_RAM": "0"})
            self.assertFalse(S._is_win_sm120_8g_wddm_gpu(cfg_off))
            self.assertFalse(S.vision_on_demand_by_default(cfg_off))
            self.assertEqual(
                Vision.elastic_ask_mib({**vis, "env": {"STRATA_CUDA_WIN8G_LOW_RAM": "0"}}, 1024), 2048
            )
            cfg_at0 = self._cfg(env={"STRATA_CUDA_AUTOTUNE": "0"})
            self.assertFalse(S._is_win_sm120_8g_wddm_gpu(cfg_at0))
            self.assertFalse(S.vision_on_demand_by_default(cfg_at0))


class MetalFastElasticVisionTests(unittest.TestCase):
    """P1-1 post-encode defer-grow protocol + cancel/error/idle recovery and P1-2 macOS fast VRAM handoff."""

    def _make_service(self, *, info_extra=None, release_after_encode=True, max_context=4096):
        d = tempfile.mkdtemp()
        tok = ByteTokenizer()
        eng = VramEngine(tok)
        eng.loaded = True
        eng.max_context = max_context
        eng.info = {"vram_elastic": 1, "vram_vision_return": 1, "vram_vision_defer_grow": 1, **(info_extra or {})}
        vram_calls: list[tuple[int | None, bool, bool]] = []

        def recording_vram(reserve_mib, timeout=120.0, device=None, **kwargs):
            vr = bool(kwargs.get("vision_return", False))
            dg = bool(kwargs.get("defer_grow", False))
            vram_calls.append((reserve_mib, vr, dg))
            r = 700 if reserve_mib is None else reserve_mib
            return {
                "reserve_mib": r,
                "expert_slots": max(100, 4000 - r),
                "expert_cache_mib": max(500, 6000 - r),
                "expert_cache_full_mib": 6000,
                "vram_free_mib": r,
                "prompt_chunk": 4096,
            }

        eng.vram = recording_vram
        vis = ElasticVision(d, elastic=True)
        vis.elastic_release_after_encode = release_after_encode
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vis)
        svc.free_vram_mib = lambda: None
        self.addCleanup(svc.drop_embeddings)
        return svc, eng, vis, vram_calls

    def test_engine_vram_wire_command_formats_defer_grow_only_with_vision_return(self):
        import queue
        from serve.server import StrataEngine

        def make_eng():
            e = StrataEngine("missing-executable", [], lazy=True)
            e.proc = mock.Mock()
            e.proc.poll.return_value = None
            e.proc.stdin = io.StringIO()
            e.ended = False
            e.lines = queue.Queue()
            e.lines.put("VRAM reserve_mib=256 expert_slots=3700\n")
            return e

        e1 = make_eng()
        e1.vram(None, vision_return=True, defer_grow=True)
        self.assertEqual(e1.proc.stdin.getvalue(), "VRAM vision-return defer-grow\n")

        e2 = make_eng()
        e2.vram(512, vision_return=True, defer_grow=True)
        self.assertEqual(e2.proc.stdin.getvalue(), "VRAM 512 vision-return defer-grow\n")

        e3 = make_eng()
        e3.vram(512, vision_return=True, defer_grow=False)
        self.assertEqual(e3.proc.stdin.getvalue(), "VRAM 512 vision-return\n")

        # defer_grow without vision_return must never emit bare defer-grow
        e4 = make_eng()
        e4.vram(512, vision_return=False, defer_grow=True)
        self.assertEqual(e4.proc.stdin.getvalue(), "VRAM 512\n")

    def test_defer_grow_sent_on_clean_post_encode_release_and_cleared_on_run(self):
        import os

        clean_env = {k: v for k, v in os.environ.items() if k != "STRATA_METAL_AUTOTUNE"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            # 1. Non-meta prepare() -> sends vision_return=True, defer_grow=True; run() clears flag.
            svc, eng, vis, calls = self._make_service()
            ids, thinking, max_new = svc.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "describe"}, IMAGE]}], None, {}, max_new=8
            )
            self.assertGreater(len(ids), 0)
            self.assertFalse(vis.up)
            self.assertFalse(svc.vision_held)
            self.assertTrue(svc._vision_grow_deferred)
            self.assertEqual(calls, [(2048, False, False), (0, True, True)])

            events = list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
            self.assertTrue(any(k == "done" for k, _ in events))
            self.assertFalse(svc._vision_grow_deferred)
            # No extra VRAM restore call was needed because GENI ran.
            self.assertEqual(calls, [(2048, False, False), (0, True, True)])

            # 2. Meta flow (_encode_vision_items) -> sends vision_return=True, defer_grow=True.
            svc_m, eng_m, vis_m, calls_m = self._make_service(info_extra={"probe_prefix": 1})
            eng_m.probe_prefix = lambda ids, pad, meta, cancel=None: 0
            meta_store: dict[str, tuple[int, int, int]] = {}
            vis_m.prepare_keys = lambda imgs, cancel=None: [(src, f"k32:{src}", f"k16:{src}") for src in imgs]
            vis_m.lookup_meta_entry = lambda k32, k16: meta_store.get(k32)
            vis_m.lookup_emb_cached = lambda k32, held_shm=None, held_temps=None: None
            orig_enc_m = vis_m.encode

            def enc_with_meta(src):
                res = orig_enc_m(src)
                meta_store[f"k32:{src}"] = (res[1], 1, res[1])
                return res

            vis_m.encode = enc_with_meta
            ids_m, _, _ = svc_m.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "meta"}, IMAGE]}], None, {}, max_new=8
            )
            self.assertGreater(len(ids_m), 0)
            self.assertTrue(svc_m._vision_grow_deferred)
            self.assertEqual(calls_m, [(2048, False, False), (0, True, True)])

    def test_defer_grow_backward_compat_without_info_capability(self):
        import os

        clean_env = {k: v for k, v in os.environ.items() if k != "STRATA_METAL_AUTOTUNE"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            # Missing vram_vision_defer_grow -> falls back to synchronous vision_return=True (no defer_grow kwarg).
            svc, eng, _, _ = self._make_service(info_extra={"vram_vision_defer_grow": 0})
            seen = []

            def compat_vram(reserve_mib, timeout=120.0, device=None, vision_return=False):
                seen.append((reserve_mib, vision_return))
                return {"expert_cache_mib": 6000, "expert_cache_full_mib": 6000, "vram_free_mib": 2048}

            eng.vram = compat_vram
            svc.prepare([{"role": "user", "content": [{"type": "text", "text": "old"}, IMAGE]}], None, {}, max_new=8)
            self.assertFalse(svc._vision_grow_deferred)
            self.assertEqual(seen, [(2048, False), (0, True)])

            # Key absent entirely -> same backward-compatible fallback.
            svc2, eng2, _, _ = self._make_service()
            del eng2.info["vram_vision_defer_grow"]
            seen2 = []

            def compat_vram2(reserve_mib, timeout=120.0, device=None, vision_return=False):
                seen2.append((reserve_mib, vision_return))
                return {"expert_cache_mib": 6000, "expert_cache_full_mib": 6000, "vram_free_mib": 2048}

            eng2.vram = compat_vram2
            svc2.prepare([{"role": "user", "content": [{"type": "text", "text": "older"}, IMAGE]}], None, {}, max_new=8)
            self.assertFalse(svc2._vision_grow_deferred)
            self.assertEqual(seen2, [(2048, False), (0, True)])

    def test_defer_grow_atomic_rollback_on_metal_autotune_zero(self):
        import os

        for off_val in ("0", "false", "off", "no"):
            with self.subTest(env_val=off_val), mock.patch.dict(os.environ, {"STRATA_METAL_AUTOTUNE": off_val}, clear=False):
                svc, _, _, calls = self._make_service()
                svc.prepare([{"role": "user", "content": [{"type": "text", "text": "rollback"}, IMAGE]}], None, {}, max_new=8)
                self.assertFalse(svc._vision_grow_deferred)
                self.assertEqual(calls, [(2048, False, False), (0, True, False)])

        # Also honored via vision child env even if os.environ does not disable it.
        clean_env = {k: v for k, v in os.environ.items() if k != "STRATA_METAL_AUTOTUNE"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            svc_e, _, vis_e, calls_e = self._make_service()
            vis_e._vision_env = {"STRATA_METAL_AUTOTUNE": "0"}
            svc_e.prepare([{"role": "user", "content": [{"type": "text", "text": "child-env"}, IMAGE]}], None, {}, max_new=8)
            self.assertFalse(svc_e._vision_grow_deferred)
            self.assertEqual(calls_e, [(2048, False, False), (0, True, False)])

    def test_defer_grow_error_cancel_and_idle_safety_never_leaves_engine_shrunk(self):
        import os
        from serve.server import ContextOverflow

        clean_env = {k: v for k, v in os.environ.items() if k != "STRATA_METAL_AUTOTUNE"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            # 1. Encode failure -> direct synchronous restore (defer_grow=False), never sets _vision_grow_deferred.
            svc1, _, vis1, calls1 = self._make_service()
            vis1.encode = mock.Mock(side_effect=ValueError("corrupt image"))
            with self.assertRaisesRegex(ValueError, "corrupt image"):
                svc1.prepare([{"role": "user", "content": [{"type": "text", "text": "bad"}, IMAGE]}], None, {}, max_new=8)
            self.assertFalse(svc1.vision_held)
            self.assertFalse(svc1._vision_grow_deferred)
            self.assertEqual(calls1, [(2048, False, False), (0, True, False)])

            # 2. Error AFTER deferred post-encode release inside prepare() (e.g. ContextOverflow) ->
            #    prepare()'s finally restores synchronously with defer_grow=False!
            svc2, _, vis2, calls2 = self._make_service(max_context=32)
            long_text = "x" * 200
            with self.assertRaises(ContextOverflow):
                svc2.prepare(
                    [{"role": "user", "content": [{"type": "text", "text": long_text}, IMAGE]}], None, {}, max_new=8
                )
            self.assertFalse(vis2.up)
            self.assertFalse(svc2.vision_held)
            self.assertFalse(svc2._vision_grow_deferred)
            self.assertEqual(calls2, [(2048, False, False), (0, True, True), (0, True, False)])

            # 3. Cancel in Service.run() BEFORE engine.generate() executes -> restores synchronously!
            svc3, _, _, calls3 = self._make_service()
            ids3, thinking3, max_new3 = svc3.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "cancel-run"}, IMAGE]}], None, {}, max_new=8
            )
            self.assertTrue(svc3._vision_grow_deferred)
            self.assertEqual(calls3, [(2048, False, False), (0, True, True)])
            cancel3 = threading.Event()
            cancel3.set()
            events3 = list(svc3.run(ids3, thinking3, None, max_new3, {}, cancel3))
            self.assertEqual(events3[-1][0], "done")
            self.assertEqual(events3[-1][1]["finish"], "cancel")
            self.assertFalse(svc3._vision_grow_deferred)
            self.assertEqual(calls3, [(2048, False, False), (0, True, True), (0, True, False)])

            # 4. If prepare() completed with _vision_grow_deferred=True and caller never invoked run(),
            #    _vision_idle_down() restores synchronously and clears _vision_grow_deferred.
            svc4, _, _, calls4 = self._make_service()
            svc4.prepare([{"role": "user", "content": [{"type": "text", "text": "orphan"}, IMAGE]}], None, {}, max_new=8)
            self.assertFalse(svc4.vision_held)
            self.assertTrue(svc4._vision_grow_deferred)
            self.assertEqual(svc4._vision_idle_down(), "down")
            self.assertFalse(svc4._vision_grow_deferred)
            self.assertEqual(calls4, [(2048, False, False), (0, True, True), (0, True, False)])
            self.assertEqual(svc4._vision_idle_down(), "nothing")

    def test_darwin_fast_handoff_skips_sleep_and_respects_metal_autotune_rollback(self):
        import os

        clean_env = {k: v for k, v in os.environ.items() if k != "STRATA_METAL_AUTOTUNE"}
        with mock.patch.object(sys, "platform", "darwin"):
            # Default on darwin -> skips 0.2 s sleep (even if reported vram_free_mib < elastic_mib,
            # because metal_shrink_cache() frees MTLBuffer synchronously before VRAM replies).
            with mock.patch.dict(os.environ, clean_env, clear=True):
                svc, eng, vis, _ = self._make_service()
                orig_vram = eng.vram

                def low_free_vram(reserve_mib, timeout=120.0, device=None, **kwargs):
                    out = orig_vram(reserve_mib, timeout=timeout, device=device, **kwargs)
                    out["vram_free_mib"] = 512
                    return out

                eng.vram = low_free_vram
                with mock.patch("serve.server.time.sleep") as m_sleep:
                    svc._vision_up()
                m_sleep.assert_not_called()
                self.assertEqual(vis.starts, 1)

            # STRATA_METAL_AUTOTUNE=0 (os.environ) -> restores 0.2 s sleep.
            for off_val in ("0", "false", "off", "no"):
                with self.subTest(env_val=off_val), mock.patch.dict(
                    os.environ, {**clean_env, "STRATA_METAL_AUTOTUNE": off_val}, clear=True
                ):
                    svc_off, _, _, _ = self._make_service()
                    with mock.patch("serve.server.time.sleep") as m_sleep:
                        svc_off._vision_up()
                    m_sleep.assert_called_once_with(0.2)

            # STRATA_METAL_AUTOTUNE=0 in vision child env -> restores 0.2 s sleep.
            with mock.patch.dict(os.environ, clean_env, clear=True):
                svc_child, _, vis_child, _ = self._make_service()
                vis_child._vision_env = {"STRATA_METAL_AUTOTUNE": "0"}
                with mock.patch("serve.server.time.sleep") as m_sleep:
                    svc_child._vision_up()
                m_sleep.assert_called_once_with(0.2)

    def test_defer_grow_mid_prefill_cancel_gpubusy_nonfinite_and_batch_isolation(self):
        import os
        from serve.server import EngineNonFinite, GpuBusy

        clean_env = {k: v for k, v in os.environ.items() if k != "STRATA_METAL_AUTOTUNE"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            # 1. Mid-prefill cancel (after heartbeat None, before any token emitted) MUST restore synchronously.
            svc1, eng1, _, calls1 = self._make_service()
            ids1, th1, mn1 = svc1.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "mid-cancel"}, IMAGE]}], None, {}, max_new=8
            )
            self.assertTrue(svc1._vision_grow_deferred)
            cancel1 = threading.Event()
            saw_deferred_at_heartbeat = []

            def gen_cancel_mid_prefill(prompt, max_new, sampling, cancel, **kwargs):
                yield None
                saw_deferred_at_heartbeat.append(svc1._vision_grow_deferred)
                cancel.set()
                eng1.last = {"finish": "cancel", "generated": 0}
                return

            eng1.generate = gen_cancel_mid_prefill
            evs1 = list(svc1.run(ids1, th1, None, mn1, {}, cancel1))
            self.assertEqual(saw_deferred_at_heartbeat, [True])
            self.assertEqual(evs1[-1][0], "done")
            self.assertEqual(evs1[-1][1]["finish"], "cancel")
            self.assertFalse(svc1._vision_grow_deferred)
            self.assertEqual(calls1, [(2048, False, False), (0, True, True), (0, True, False)])

            # 2. GpuBusy on engine.generate() (before prefill) MUST restore synchronously.
            svc2, eng2, _, calls2 = self._make_service()
            ids2, th2, mn2 = svc2.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "gpubusy"}, IMAGE]}], None, {}, max_new=8
            )

            def gen_gpu_busy(prompt, max_new, sampling, cancel, **kwargs):
                raise GpuBusy("batch slots busy")
                yield  # pragma: no cover

            eng2.generate = gen_gpu_busy
            with self.assertRaises(GpuBusy):
                list(svc2.run(ids2, th2, None, mn2, {}, threading.Event()))
            self.assertFalse(svc2._vision_grow_deferred)
            self.assertEqual(calls2, [(2048, False, False), (0, True, True), (0, True, False)])

            # 3a. EngineNonFinite twice on prefill (n == 0) keeps deferred through retry 1, restores after retry 2 fails.
            svc3, eng3, _, calls3 = self._make_service()
            ids3, th3, mn3 = svc3.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "nf-fail"}, IMAGE]}], None, {}, max_new=8
            )
            nf_attempts = []

            def gen_nonfinite_twice(prompt, max_new, sampling, cancel, **kwargs):
                nf_attempts.append(svc3._vision_grow_deferred)
                raise EngineNonFinite("nan logits")
                yield  # pragma: no cover

            eng3.generate = gen_nonfinite_twice
            with self.assertRaises(EngineNonFinite):
                list(svc3.run(ids3, th3, None, mn3, {}, threading.Event()))
            self.assertEqual(nf_attempts, [True, True])
            self.assertFalse(svc3._vision_grow_deferred)
            self.assertEqual(calls3, [(2048, False, False), (0, True, True), (0, True, False)])

            # 3b. EngineNonFinite once then succeeds on retry -> clears cleanly with NO extra VRAM restore RPC.
            svc3b, eng3b, _, calls3b = self._make_service()
            ids3b, th3b, mn3b = svc3b.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "nf-ok"}, IMAGE]}], None, {}, max_new=8
            )
            orig_gen3b = eng3b.generate
            nf_once = {"n": 0}

            def gen_nonfinite_once(prompt, max_new, sampling, cancel, **kwargs):
                nf_once["n"] += 1
                if nf_once["n"] == 1:
                    raise EngineNonFinite("nan once")
                yield from orig_gen3b(prompt, max_new, sampling, cancel, **kwargs)

            eng3b.generate = gen_nonfinite_once
            evs3b = list(svc3b.run(ids3b, th3b, None, mn3b, {}, threading.Event()))
            self.assertTrue(any(k == "done" for k, _ in evs3b))
            self.assertFalse(svc3b._vision_grow_deferred)
            self.assertEqual(calls3b, [(2048, False, False), (0, True, True)])

            # 4. --batch concurrent plain-text turn MUST NOT clear or restore vision request's deferred grow.
            svc4, eng4, _, calls4 = self._make_service()
            eng4.batch = 2
            ids4_vis, th4_vis, mn4_vis = svc4.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "vis-turn"}, IMAGE]}], None, {}, max_new=8
            )
            self.assertTrue(svc4._vision_grow_deferred)
            self.assertEqual(calls4, [(2048, False, False), (0, True, True)])

            plain_err: list[BaseException] = []

            def run_plain_text_thread():
                try:
                    ids_p, th_p, mn_p = svc4.prepare(
                        [{"role": "user", "content": "plain text"}], None, {}, max_new=8
                    )
                    # Plain-text normal completion must not clear vision turn's deferred flag.
                    list(svc4.run(ids_p, th_p, None, mn_p, {}, threading.Event()))
                    # Plain-text cancelled run must not trigger restore of vision turn's deferred flag either.
                    c_p = threading.Event()
                    c_p.set()
                    list(svc4.run(ids_p, th_p, None, mn_p, {}, c_p))
                except BaseException as exc:  # noqa: BLE001
                    plain_err.append(exc)

            t_plain = threading.Thread(target=run_plain_text_thread)
            t_plain.start()
            t_plain.join(timeout=5.0)
            self.assertFalse(plain_err, plain_err)
            # Vision turn's deferred grow is STILL armed and untouched!
            self.assertTrue(svc4._vision_grow_deferred)
            self.assertEqual(calls4, [(2048, False, False), (0, True, True)])

            # Now vision turn completes its own prefill and clears _vision_grow_deferred cleanly.
            evs4 = list(svc4.run(ids4_vis, th4_vis, None, mn4_vis, {}, threading.Event()))
            self.assertTrue(any(k == "done" for k, _ in evs4))
            self.assertFalse(svc4._vision_grow_deferred)
            self.assertEqual(calls4, [(2048, False, False), (0, True, True)])

            # 5. Lazy fallback ERR IMAGE_CACHE_MISS re-encode followed by retry GpuBusy MUST restore synchronously.
            svc5, eng5, vis5, calls5 = self._make_service(info_extra={"probe_prefix": 1})
            eng5.probe_prefix = lambda ids, pad, meta, cancel=None: len(ids)
            meta5: dict[str, tuple[int, int, int]] = {}
            vis5.prepare_keys = lambda imgs, cancel=None: [(src, f"k32:{src}", f"k16:{src}") for src in imgs]
            vis5.lookup_meta_entry = lambda k32, k16: meta5.get(k32)
            vis5.lookup_emb_cached = lambda k32, held_shm=None, held_temps=None: None
            # Pre-seed metadata so initial prepare() skips vision encode (lazy metadata-only path).
            meta5[f"k32:{IMAGE['source']}"] = (1, 1, 1)
            ids5, th5, mn5 = svc5.prepare(
                [{"role": "user", "content": [{"type": "text", "text": "lazy-miss"}, IMAGE]}], None, {}, max_new=8
            )
            self.assertFalse(svc5._vision_grow_deferred)
            self.assertEqual(calls5, [])
            gen5_calls = {"n": 0}

            def gen_miss_then_busy(prompt, max_new, sampling, cancel, **kwargs):
                gen5_calls["n"] += 1
                if gen5_calls["n"] == 1:
                    raise ValueError("IMAGE_CACHE_MISS evicted")
                raise GpuBusy("busy on retry")
                yield  # pragma: no cover

            eng5.generate = gen_miss_then_busy
            with self.assertRaises(GpuBusy):
                list(svc5.run(ids5, th5, None, mn5, {}, threading.Event()))
            self.assertEqual(gen5_calls["n"], 2)
            self.assertFalse(svc5._vision_grow_deferred)
            self.assertEqual(calls5, [(2048, False, False), (0, True, True), (0, True, False)])


class TestMuseDenseUniversalElasticVision(unittest.TestCase):
    """PR 2: Universal ALL-GPU dynamic elastic vision for dense Muse-Glimmer-1.5-30B."""

    @classmethod
    def setUpClass(cls):
        import os as _os
        import subprocess as _subprocess
        import types as _types
        from serve import server as _server
        cls._os = _os
        cls._subprocess = _subprocess
        cls._types = _types
        cls._server = _server

    @staticmethod
    def _muse_cfg(backend="cuda", args=None, vision_extra=None, env=None):
        exe = "strata-vision.exe" if backend == "cuda-win" else "strata-vision"
        real_backend = "cuda" if backend == "cuda-win" else backend
        cfg = {
            "name": "muse-glimmer-1.5-30b",
            "arch": "muse-glimmer",
            "family": "muse",
            "backend": real_backend,
            "exe": "strata-poly.exe" if backend == "cuda-win" else "strata-poly",
            "args": list(args or ["--kv-grow", "--batch", "4", "--vram-reserve-mib", "700"]),
            "vision": {
                "exe": exe,
                "mmproj": "/models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
                "gpu": True,
                "max_tokens": 1024,
                **(vision_extra or {}),
            },
        }
        if env is not None:
            cfg["env"] = dict(env)
        return cfg

    def test_is_muse_vision_cfg_and_apply_vision_defaults_all_tiers(self):
        server, os, types = self._server, self._os, self._types
        # Identity helper matches Muse configs & vision sub-dicts, never non-Muse Qwen/MoE configs.
        self.assertTrue(server._is_muse_vision_cfg({"arch": "muse-glimmer"}))
        self.assertTrue(server._is_muse_vision_cfg({"arch": "muse_glimmer"}))
        self.assertTrue(server._is_muse_vision_cfg({"family": "muse"}))
        self.assertTrue(server._is_muse_vision_cfg({"name": "Muse-Glimmer-1.5-30B"}))
        self.assertTrue(server._is_muse_vision_cfg({"mmproj": "/tmp/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"}))
        self.assertFalse(server._is_muse_vision_cfg({"arch": "qwen4", "family": "qwen4", "name": "qwen4-35b",
                                                    "vision": {"mmproj": "/tmp/mmproj-Qwen4-BF16.gguf"}}))
        self.assertFalse(server._is_muse_vision_cfg(None))

        # 1. Linux CUDA Muse WITH --batch and --kv-grow -> elastic + release_after_encode + fast_warmup + vram_elastic.
        with mock.patch.object(server.sys, "platform", "linux"), \
             mock.patch.object(server.vision_reader, "shared_memory_nvidia_host", return_value=False), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_CUDA_AUTOTUNE", None)
            cfg = self._muse_cfg("cuda")
            out = server.apply_vision_defaults(cfg)
            self.assertTrue(out["vision"]["elastic"])
            self.assertTrue(out["vision"]["elastic_release_after_encode"])
            self.assertTrue(out["vision"]["fast_warmup"])
            self.assertTrue(out["vram_elastic"])

            # Explicit user opt-out ("elastic": False) is honored.
            cfg_off = self._muse_cfg("cuda", vision_extra={"elastic": False})
            out_off = server.apply_vision_defaults(cfg_off)
            self.assertFalse(out_off["vision"]["elastic"])
            self.assertNotIn("elastic_release_after_encode", out_off["vision"])

            # Non-Muse Qwen config with --batch and --kv-grow remains non-elastic (byte-identical).
            qwen_cfg = {
                "name": "qwen4-35b",
                "arch": "qwen4",
                "family": "qwen4",
                "backend": "cuda",
                "exe": "strata-poly",
                "args": ["--kv-grow", "--batch", "4"],
                "vision": {"exe": "strata-vision", "mmproj": "/m/mmproj-Qwen4-BF16.gguf", "gpu": True},
            }
            qwen_out = server.apply_vision_defaults(qwen_cfg)
            self.assertNotIn("elastic", qwen_out["vision"])

        # 2. Windows CUDA Muse WITH --batch and --kv-grow.
        with mock.patch.object(server.sys, "platform", "win32"), \
             mock.patch.object(server.vision_reader, "shared_memory_nvidia_host", return_value=False):
            cfg_w = self._muse_cfg("cuda-win")
            out_w = server.apply_vision_defaults(cfg_w)
            self.assertTrue(out_w["vision"]["elastic"])
            self.assertTrue(out_w["vision"]["elastic_release_after_encode"])
            self.assertTrue(out_w["vision"]["fast_warmup"])
            self.assertTrue(out_w["vram_elastic"])

        # 3. macOS Metal Muse across BOTH 24 GiB AND 64 GiB / 256 GiB RAM tiers.
        for ram_gb in (24, 64, 256):
            with mock.patch.object(server.sys, "platform", "darwin"), \
                 mock.patch.object(server, "_darwin_total_ram_bytes", return_value=ram_gb * (1 << 30)):
                cfg_m = self._muse_cfg("metal", args=["--kv-grow", "--batch", "2"])
                out_m = server.apply_vision_defaults(cfg_m)
                self.assertTrue(out_m["vision"]["elastic"], f"darwin {ram_gb}G elastic")
                self.assertTrue(out_m["vision"]["elastic_release_after_encode"], f"darwin {ram_gb}G release")
                self.assertTrue(out_m["vision"]["fast_warmup"], f"darwin {ram_gb}G fast_warmup")

                # Non-Muse Qwen on 64 GiB Mac stays non-elastic (only fast_warmup=True).
                qwen_m = {
                    "name": "qwen4-35b",
                    "arch": "qwen4",
                    "backend": "metal",
                    "exe": "strata-poly",
                    "args": [],
                    "vision": {"exe": "strata-vision", "mmproj": "/m/mmproj-Qwen4-BF16.gguf", "gpu": True},
                }
                qwen_m_out = server.apply_vision_defaults(qwen_m)
                if ram_gb >= 64:
                    self.assertNotIn("elastic", qwen_m_out["vision"])
                    self.assertTrue(qwen_m_out["vision"].get("fast_warmup"))

        # 4. CUDA fast handoff enabled for elastic Muse on Linux/Win, respecting explicit rollbacks.
        v_muse = types.SimpleNamespace(
            elastic=True, on_cpu=False,
            _vision_cfg={"mmproj": "/models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", "gpu": True},
            _vision_env={},
            _cuda_fast_handoff_default=False,
        )
        with mock.patch.object(server.sys, "platform", "linux"):
            self.assertTrue(server._service_vision_fast_handoff(v_muse))
            v_muse._vision_env = {"STRATA_CUDA_AUTOTUNE": "0"}
            self.assertFalse(server._service_vision_fast_handoff(v_muse))
            v_muse._vision_env = {"STRATA_VISION_CUDA_FAST_HANDOFF": "0"}
            self.assertFalse(server._service_vision_fast_handoff(v_muse))

    def test_elastic_ask_mib_large_mmproj_and_qwen_invariance(self):
        server = self._server
        with mock.patch.object(server.sys, "platform", "linux"):
            # Muse Q8_0 (1,961 MiB): 1961 + 768 + 128 = 2857 -> ceil64 = 2880 @ 1024 tok;
            # @ 4096 tok: + 3*96 = 3145 -> ceil64 = 3200;
            # with STRATA_VIT_Q8_EXPAND=1: 3922 + 768 + 128 = 4818 -> ceil64 = 4864 @ 1024 tok.
            vcfg_q8 = {"exe": "strata-vision", "gpu": True, "mmproj": "/m/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"}
            with mock.patch.object(server.os.path, "getsize", return_value=1961 * (1 << 20)):
                self.assertEqual(server.Vision.elastic_ask_mib(vcfg_q8, 1024, env={}), 2880)
                self.assertEqual(server.Vision.elastic_ask_mib(vcfg_q8, 4096, env={}), 3200)
                self.assertEqual(
                    server.Vision.elastic_ask_mib(vcfg_q8, 1024, env={"STRATA_VIT_Q8_EXPAND": "1"}),
                    4864,
                )

            # Muse F16 (3,700 MiB -> 3700 + 896 = 4596 -> ceil64 = 4608; 3,720 MiB -> 4616 -> 4672).
            vcfg_f16 = {"exe": "strata-vision", "gpu": True, "mmproj": "/m/mmproj-Muse-Glimmer-1.5-30B-F16.gguf"}
            with mock.patch.object(server.os.path, "getsize", return_value=3700 * (1 << 20)):
                self.assertEqual(server.Vision.elastic_ask_mib(vcfg_f16, 1024, env={}), 4608)
            with mock.patch.object(server.os.path, "getsize", return_value=3720 * (1 << 20)):
                self.assertEqual(server.Vision.elastic_ask_mib(vcfg_f16, 1024, env={}), 4672)

            # Qwen BF16 (861 MiB <= 1024) remains byte-identical to baseline (2048 default, 1792 with budget).
            vcfg_qwen = {"exe": "strata-vision", "gpu": True, "mmproj": "/m/mmproj-Qwen4-BF16.gguf"}
            with mock.patch.object(server.os.path, "getsize", return_value=861 * (1 << 20)):
                self.assertEqual(
                    server.Vision.elastic_ask_mib(vcfg_qwen, 1024, env={}, allow_win8g_default=False),
                    2048,
                )
                self.assertEqual(
                    server.Vision.elastic_ask_mib(
                        vcfg_qwen, 1024,
                        env={"STRATA_VISION_CUDA_ELASTIC_BUDGET": "1", "STRATA_VIT_CUDA_FAST": "1"},
                        allow_win8g_default=False,
                    ),
                    1792,
                )

    def test_dense_defer_grow_disallowed(self):
        server, types = self._server, self._types

        def _svc(info):
            return types.SimpleNamespace(
                engine=types.SimpleNamespace(info=info, spawn=None),
                vision=types.SimpleNamespace(_vision_cfg={}, _vision_env={}),
            )

        base = {"vram_elastic": 1, "vram_vision_return": 1, "vram_vision_defer_grow": 1}
        self.assertTrue(server._service_vision_defer_grow_allowed(_svc(dict(base))))
        self.assertTrue(server._service_vision_defer_grow_allowed(_svc({**base, "experts": 256})))
        self.assertFalse(server._service_vision_defer_grow_allowed(_svc({**base, "dense_vram_elastic": 1})))
        self.assertFalse(server._service_vision_defer_grow_allowed(_svc({**base, "experts": 0})))

    def test_dense_vision_up_rollback_on_restart_failure(self):
        server, types = self._server, self._types
        calls = []

        class _Eng:
            info = {"vram_elastic": 1, "vram_vision_return": 1, "dense_vram_elastic": 1, "experts": 0}
            spawn = None

            def vram(self, reserve_mib, timeout=120.0, device=None, vision_return=False, defer_grow=False):
                calls.append((reserve_mib, vision_return, defer_grow))
                return {"reserve_mib": reserve_mib, "vram_free_mib": 4096, "dense_shed_mib": 0}

        class _Vis:
            elastic = True
            cpu_only = False
            on_cpu = False
            elastic_mib = 2880
            _vision_cfg = {"mmproj": "/m/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", "gpu": True}
            _vision_env = {}

            def alive(self):
                return False

            def restart(self):
                raise RuntimeError("boom: strata-vision crashed")

        svc = object.__new__(server.Service)
        svc.engine = _Eng()
        svc.vision = _Vis()
        svc.vision_held = False
        svc.vision_no_shrink = False
        svc.vision_no_shrink_said = False
        svc._vision_grow_deferred = False
        svc._vision_grow_deferred_seq = 0
        svc.status_lock = threading.Lock()
        svc.embeddings = types.SimpleNamespace(vision_grow_deferred_seq=None, telemetry=None)
        svc.loaded = lambda: True
        svc._engine_has_vram_command = lambda: True
        svc._engine_reserve = lambda: 700
        svc._poly_startup_reserve = lambda: 700
        svc.free_vram_mib = lambda: 4096
        svc._quiesce_batch = lambda cancel=None: contextlib.nullcontext()

        with mock.patch.object(server.sys, "platform", "linux"):
            with self.assertRaises(server.EngineDied):
                svc._vision_up()

        # First call asked base+2880=3580; restart failure immediately rolled back to base=700 synchronously!
        self.assertEqual(calls, [(3580, False, False), (700, True, False)])
        self.assertFalse(svc.vision_held)

    def test_dense_release_after_encode_forces_sync_and_kills_hung_proc(self):
        server, subprocess, types = self._server, self._subprocess, self._types
        calls = []
        killed = {"n": 0}

        class _HungProc:
            def __init__(self):
                self._exited = False

            def poll(self):
                return 0 if self._exited else None

            def wait(self, timeout=None):
                if not self._exited:
                    raise subprocess.TimeoutExpired("strata-vision", timeout)
                return 0

            def kill(self):
                killed["n"] += 1
                self._exited = True

        class _Eng:
            info = {"vram_elastic": 1, "vram_vision_return": 1, "vram_vision_defer_grow": 1,
                    "dense_vram_elastic": 1, "experts": 0}
            spawn = None

            def vram(self, reserve_mib, timeout=120.0, device=None, vision_return=False, defer_grow=False):
                calls.append((reserve_mib, vision_return, defer_grow))
                return {"reserve_mib": reserve_mib, "dense_shed_mib": 0}

        hung = _HungProc()

        class _Vis:
            elastic = True
            elastic_release_after_encode = True
            cpu_only = False
            on_cpu = False
            proc = hung
            _in_shm = None
            _vision_cfg = {"mmproj": "/m/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", "gpu": True}
            _vision_env = {}

            def alive(self):
                return False

            def unload(self):
                self.proc = None

        svc = object.__new__(server.Service)
        svc.engine = _Eng()
        svc.vision = _Vis()
        svc.vision_held = True
        svc._vision_stuck_proc = None
        svc._vision_deferred_depth = 0
        svc._vision_grow_deferred = False
        svc._vision_grow_deferred_seq = 0
        svc.status_lock = threading.Lock()
        svc.embeddings = types.SimpleNamespace(vision_grow_deferred_seq=None, telemetry=None)
        svc.loaded = lambda: True
        svc._engine_reserve = lambda: 700

        svc._vision_release_after_encode(defer_grow=True)

        self.assertEqual(killed["n"], 1)
        self.assertEqual(calls, [(700, True, False)])
        self.assertFalse(svc.vision_held)
        self.assertIsNone(svc._vision_stuck_proc)

    def test_dense_vision_up_rollback_on_vram_error_and_double_failure_raises_engine_died(self):
        server, types = self._server, self._types

        def _make_svc(restore_raises=False):
            calls = []

            class _Eng:
                info = {"vram_elastic": 1, "vram_vision_return": 1, "dense_vram_elastic": 1, "experts": 0}
                spawn = None

                def vram(self, reserve_mib, timeout=120.0, device=None, vision_return=False, defer_grow=False):
                    calls.append((reserve_mib, vision_return, defer_grow))
                    if not vision_return:
                        raise ValueError("dense_vmm_elastic: D2H backup failed after partial Tier-1b")
                    if restore_raises:
                        raise RuntimeError("cudaErrorMemoryAllocation during restore")
                    return {"reserve_mib": reserve_mib, "dense_shed_mib": 0}

            class _Vis:
                elastic = True
                cpu_only = False
                on_cpu = False
                elastic_mib = 2880
                started = 0
                _vision_cfg = {"mmproj": "/m/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", "gpu": True}
                _vision_env = {}

                def alive(self):
                    return False

                def restart(self):
                    self.started += 1

            svc = object.__new__(server.Service)
            svc.engine = _Eng()
            svc.vision = _Vis()
            svc.vision_held = False
            svc._dense_vram_shed = False
            svc.vision_no_shrink = False
            svc.vision_no_shrink_said = False
            svc._vision_grow_deferred = False
            svc._vision_grow_deferred_seq = 0
            svc.status_lock = threading.Lock()
            svc.embeddings = types.SimpleNamespace(vision_grow_deferred_seq=None, telemetry=None)
            svc.loaded = lambda: True
            svc._engine_has_vram_command = lambda: True
            svc._engine_reserve = lambda: 700
            svc._poly_startup_reserve = lambda: 700
            svc.free_vram_mib = lambda: 4096
            svc._quiesce_batch = lambda cancel=None: contextlib.nullcontext()
            return svc, calls

        # Case 1: vram(shed) raises ValueError -> best-effort synchronous rollback runs before starting vision.
        svc_ok, calls_ok = _make_svc(restore_raises=False)
        with mock.patch.object(server.sys, "platform", "linux"):
            svc_ok._vision_up()
        self.assertEqual(calls_ok, [(3580, False, False), (700, True, False)])
        self.assertFalse(svc_ok.vision_held)
        self.assertFalse(svc_ok._dense_vram_shed)
        self.assertEqual(svc_ok.vision.started, 1)

        # Case 2: vram(shed) raises ValueError AND rollback also fails -> raises EngineDied (never launches vision).
        svc_bad, calls_bad = _make_svc(restore_raises=True)
        with mock.patch.object(server.sys, "platform", "linux"):
            with self.assertRaises(server.EngineDied):
                svc_bad._vision_up()
        self.assertEqual(calls_bad, [(3580, False, False), (700, True, False)])
        self.assertEqual(svc_bad.vision.started, 0)

    def test_dense_tool_and_user_image_forces_release_and_explicit_opt_out_shed_safety(self):
        server, types = self._server, self._types

        # Part A: _note_unreadable_tool_images(release_after=False) on dense elastic MUST force release_after=True
        # so the engine never leaves _turn()/_quiesce_batch() while dense weights are shed.
        release_calls = []

        class _EngDense:
            info = {"vram_elastic": 1, "vram_vision_return": 1, "vram_vision_defer_grow": 1,
                    "dense_vram_elastic": 1, "experts": 0}
            spawn = None

        class _VisTool:
            elastic = True
            elastic_release_after_encode = True
            cpu_only = False
            on_cpu = False

            def all_cached(self, imgs):
                return False

            def encode_cached_all(self, imgs, cancel=None):
                return None

            def encode(self, src):
                return Path("/tmp/x.sve"), 4

        svc = object.__new__(server.Service)
        svc.engine = _EngDense()
        svc.vision = _VisTool()
        svc.offline = False
        svc.vision_held = False
        svc._dense_vram_shed = False
        svc._vision_deferred_depth = 0
        svc.status_lock = threading.Lock()
        svc.embeddings = types.SimpleNamespace(telemetry={}, tool_encoded_keys=None)
        svc.has_vision = lambda: True
        svc.loaded = lambda: True
        svc._probe_prefix_supported = lambda: False
        svc._concurrent_vision_encode_enabled = lambda: False
        svc._wait_vision_ready = lambda cancel=None: None
        svc._turn = lambda cancel=None: contextlib.nullcontext()
        svc._quiesce_batch = lambda cancel=None: contextlib.nullcontext()
        svc._vision_up = lambda cancel=None: None
        svc._vision_release_after_encode = lambda telemetry=None, defer_grow=False: release_calls.append(
            (telemetry, defer_grow)
        )

        msgs = [
            {"role": "tool", "content": [{"type": "image", "source": "tool.png"}]},
            {"role": "user", "content": [{"type": "image", "source": "user.png"}]},
        ]
        tel = {}
        svc._note_unreadable_tool_images(msgs, release_after=False, telemetry=tel, defer_grow=True)
        self.assertEqual(len(release_calls), 1)
        self.assertFalse(release_calls[0][1])  # defer_grow forced False
        self.assertFalse(tel.get("deferred_release", False))
        self.assertEqual(svc._vision_deferred_depth, 0)

        # Part B: Explicit elastic_release_after_encode=False:
        #   - When dense_shed_mib > 0 (tight 16G/24G card shed weights) -> MUST unload & restore before prefill!
        #   - When dense_shed_mib == 0 (96G Tier-0 no-op) -> explicit opt-out is honored (stays resident).
        for shed_mib, want_release in ((1472, True), (0, False)):
            vram_calls = []

            class _EngB:
                info = {"vram_elastic": 1, "vram_vision_return": 1, "dense_vram_elastic": 1, "experts": 0}
                spawn = None

                def vram(self, reserve_mib, timeout=120.0, device=None, vision_return=False, defer_grow=False):
                    vram_calls.append((reserve_mib, vision_return, defer_grow))
                    if not vision_return:
                        return {"reserve_mib": reserve_mib, "vram_free_mib": 4096, "dense_shed_mib": shed_mib}
                    return {"reserve_mib": reserve_mib, "vram_free_mib": 4096, "dense_shed_mib": 0}

            class _VisB:
                elastic = True
                elastic_release_after_encode = False
                cpu_only = False
                on_cpu = False
                elastic_mib = 2880
                proc = None
                _in_shm = None
                _vision_cfg = {"mmproj": "/m/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", "gpu": True}
                _vision_env = {}

                def __init__(self):
                    self.up = False
                    self.unloads = 0

                def alive(self):
                    return self.up

                def restart(self):
                    self.up = True

                def unload(self):
                    self.up = False
                    self.unloads += 1

            sb = object.__new__(server.Service)
            sb.engine = _EngB()
            sb.vision = _VisB()
            sb.vision_held = False
            sb._dense_vram_shed = False
            sb.vision_no_shrink = False
            sb.vision_no_shrink_said = False
            sb._vision_stuck_proc = None
            sb._vision_deferred_depth = 0
            sb._vision_grow_deferred = False
            sb._vision_grow_deferred_seq = 0
            sb.status_lock = threading.Lock()
            sb.embeddings = types.SimpleNamespace(vision_grow_deferred_seq=None, telemetry=None)
            sb.loaded = lambda: True
            sb._engine_has_vram_command = lambda: True
            sb._engine_reserve = lambda: 700
            sb._poly_startup_reserve = lambda: 700
            sb.free_vram_mib = lambda: 4096
            sb._quiesce_batch = lambda cancel=None: contextlib.nullcontext()

            with mock.patch.object(server.sys, "platform", "linux"):
                sb._vision_up()
            self.assertEqual(sb._dense_vram_shed, want_release)
            sb._vision_release_after_encode()
            if want_release:
                self.assertEqual(sb.vision.unloads, 1)
                self.assertEqual(vram_calls, [(3580, False, False), (700, True, False)])
                self.assertFalse(sb.vision_held)
                self.assertFalse(sb._dense_vram_shed)
            else:
                self.assertEqual(sb.vision.unloads, 0)
                self.assertEqual(vram_calls, [(3580, False, False)])
                self.assertTrue(sb.vision_held)
                self.assertTrue(sb.vision.alive())

    def test_setup_muse_elastic_vision_defaults(self):
        import importlib.util
        setup_path = Path(__file__).resolve().parents[1] / "setup.py"
        spec = importlib.util.spec_from_file_location("polystrata_setup_pr2_check", setup_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fam = mod.FAMILIES["muse"]
        self.assertEqual(fam["vision_gpu_min_gb"], 15.0)
        self.assertIs(fam.get("vision_elastic"), True)


class DarwinApple10CompactQ8Elastic512(unittest.TestCase):
    """Apple10 compact Q8_0 elastic vision reserve lowers 1024 -> 512 MiB strictly fail-closed."""

    @staticmethod
    def _pack_str(s: str) -> bytes:
        import struct
        raw = s.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    @classmethod
    def _build_gguf(cls, tensors, kvs=(), version=3, magic=b"GGUF") -> bytes:
        import struct
        buf = bytearray(magic + struct.pack("<IQQ", version, len(tensors), len(kvs)))
        for k, vtype, payload in kvs:
            buf += cls._pack_str(k) + struct.pack("<I", vtype) + payload
        for name, dims, gtype, off in tensors:
            buf += cls._pack_str(name) + struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", gtype, off)
        return bytes(buf)

    def _write_tmp(self, data: bytes) -> str:
        f = tempfile.NamedTemporaryFile(suffix=".gguf", delete=False)
        try:
            f.write(data)
        finally:
            f.close()
        self.addCleanup(lambda p=f.name: Path(p).unlink(missing_ok=True))
        return f.name

    def _sysctl_proc(self, stdout: str, returncode: int = 0):
        return mock.Mock(returncode=returncode, stdout=stdout, stderr="")

    def _compact_q8_tensors(self):
        return [
            ("v.blk.0.ln1.weight", [1152], 0, 0),            # 1D F32 norm
            ("v.blk.0.attn_qkv.weight", [1152, 3456], 8, 0), # 2D Q8_0 matrix
        ]

    @classmethod
    def _qwen_kvs(
        cls,
        proj: str | None = "qwen3vl_merger",
        *,
        arch: str | None = "clip",
        has_vision: bool | None = True,
        use_gelu: bool | None = True,
        vision_proj: str | None = None,
    ):
        import struct
        kvs = []
        if arch is not None:
            kvs.append(("general.architecture", 8, cls._pack_str(arch)))
        if has_vision is not None:
            kvs.append(("clip.has_vision_encoder", 7, struct.pack("<B", 1 if has_vision else 0)))
        if use_gelu is not None:
            kvs.append(("clip.use_gelu", 7, struct.pack("<B", 1 if use_gelu else 0)))
        if proj is not None:
            kvs.append(("clip.projector_type", 8, cls._pack_str(proj)))
        if vision_proj is not None:
            kvs.append(("clip.vision.projector_type", 8, cls._pack_str(vision_proj)))
        return kvs

    def test_apple10_compact_q8_returns_512_and_env_variants(self):
        import os
        q8_path = self._write_tmp(self._build_gguf(self._compact_q8_tensors(), kvs=self._qwen_kvs()))
        q8_vision_proj = self._write_tmp(
            self._build_gguf(
                self._compact_q8_tensors(),
                kvs=self._qwen_kvs(proj=None, vision_proj="qwen3vl_merger"),
            )
        )
        q8_empty_primary = self._write_tmp(
            self._build_gguf(
                self._compact_q8_tensors(),
                kvs=self._qwen_kvs(proj="", vision_proj="qwen3vl_merger"),
            )
        )
        base = {"exe": "/e/strata-vision", "mmproj": q8_path, "model": "t", "gpu": True, "elastic": True}
        with mock.patch.object(sys, "platform", "darwin"), \
                mock.patch("platform.mac_ver", return_value=("26.6", ("", "", ""), "arm64")), \
                mock.patch("serve.server.subprocess.run", return_value=self._sysctl_proc("Apple M5\n")), \
                mock.patch.dict(os.environ, {}, clear=False):
            for k in ("STRATA_VIT_Q8_EXPAND", "STRATA_METAL_AUTOTUNE", "STRATA_VIT_NO_MPP", "STRATA_METAL_FORCE_M3"):
                os.environ.pop(k, None)
            self.assertEqual(Vision.elastic_ask_mib(base, 1024), 512)
            self.assertEqual(Vision.elastic_ask_mib(base, 512), 512)
            self.assertEqual(Vision.elastic_ask_mib({**base, "mmproj": q8_vision_proj}, 1024), 512)
            self.assertEqual(Vision.elastic_ask_mib({**base, "mmproj": q8_empty_primary}, 1024), 512)
            self.assertEqual(
                Vision.elastic_ask_mib(
                    base, 1024, env={"STRATA_VIT_Q8_EXPAND": "0", "STRATA_METAL_AUTOTUNE": "1", "STRATA_METAL_FORCE_M3": "0"}
                ),
                512,
            )
            self.assertEqual(Vision.elastic_ask_mib(base, 1024, env={"STRATA_VIT_Q8_EXPAND": ""}), 512)
            # Explicit elastic_mib wins
            self.assertEqual(Vision.elastic_ask_mib({**base, "elastic_mib": 768}, 1024), 768)
            # Opt-out / rollback via env arg, process env, and cfg["env"]
            self.assertEqual(Vision.elastic_ask_mib(base, 1024, env={"STRATA_VIT_Q8_EXPAND": "1"}), 1024)
            self.assertEqual(Vision.elastic_ask_mib(base, 1024, env={"STRATA_METAL_AUTOTUNE": "0"}), 1024)
            self.assertEqual(Vision.elastic_ask_mib(base, 1024, env={"STRATA_METAL_AUTOTUNE": "off"}), 1024)
            # STRATA_VIT_NO_MPP uses presence semantics (_env_lookup preserves "", matching C++ std::getenv != nullptr)
            self.assertEqual(Vision.elastic_ask_mib(base, 1024, env={"STRATA_VIT_NO_MPP": "1"}), 1024)
            self.assertEqual(Vision.elastic_ask_mib(base, 1024, env={"STRATA_VIT_NO_MPP": ""}), 1024)
            self.assertEqual(Vision.elastic_ask_mib(base, 1024, env={"STRATA_METAL_FORCE_M3": "1"}), 1024)
            self.assertEqual(Vision.elastic_ask_mib(base, 1024, env={"STRATA_METAL_FORCE_M3": "true"}), 1024)
            self.assertEqual(Vision.elastic_ask_mib({**base, "env": {"STRATA_VIT_Q8_EXPAND": "1"}}, 1024), 1024)
            self.assertEqual(Vision.elastic_ask_mib({**base, "env": {"STRATA_METAL_AUTOTUNE": "0"}}, 1024), 1024)
            self.assertEqual(Vision.elastic_ask_mib({**base, "env": {"STRATA_VIT_NO_MPP": "1"}}, 1024), 1024)
            self.assertEqual(Vision.elastic_ask_mib({**base, "env": {"STRATA_METAL_FORCE_M3": "1"}}, 1024), 1024)
            with mock.patch.dict(os.environ, {"STRATA_VIT_Q8_EXPAND": "1"}):
                self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
            with mock.patch.dict(os.environ, {"STRATA_METAL_AUTOTUNE": "0"}):
                self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
            with mock.patch.dict(os.environ, {"STRATA_VIT_NO_MPP": ""}):
                self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
            with mock.patch.dict(os.environ, {"STRATA_METAL_FORCE_M3": "1"}):
                self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
            # Non-matching tokens / gpu=False / custom exe / size > 700 MiB fall back to legacy formula
            self.assertGreaterEqual(Vision.elastic_ask_mib(base, 2048), 1024)
            self.assertGreaterEqual(Vision.elastic_ask_mib(base, 0), 1024)
            self.assertEqual(Vision.elastic_ask_mib({**base, "gpu": False}, 1024), 1024)
            with mock.patch("serve.server_parts.vision_engine._mmproj_is_compact_q8_gguf",
                            side_effect=AssertionError("must not open mmproj for non-own reader")):
                self.assertEqual(Vision.elastic_ask_mib({**base, "exe": "/e/custom-reader"}, 1024), 1024)
            with mock.patch("serve.server.os.path.getsize", return_value=701 * (1 << 20)), \
                    mock.patch("serve.server_parts.vision_engine._mmproj_is_compact_q8_gguf",
                               side_effect=AssertionError("must not open >700 MiB mmproj")):
                self.assertGreaterEqual(Vision.elastic_ask_mib(base, 1024), 1024)

    def test_apple9_non_apple_and_sysctl_errors_fail_closed_without_opening_mmproj(self):
        import os
        q8_path = self._write_tmp(self._build_gguf(self._compact_q8_tensors(), kvs=self._qwen_kvs()))
        base = {"exe": "/e/strata-vision", "mmproj": q8_path, "model": "t", "gpu": True, "elastic": True}
        with mock.patch.object(sys, "platform", "darwin"), \
                mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch("serve.server_parts.vision_engine._mmproj_is_compact_q8_gguf",
                           side_effect=AssertionError("must not open mmproj when chip or macOS is unsupported")):
            for k in ("STRATA_VIT_Q8_EXPAND", "STRATA_METAL_AUTOTUNE", "STRATA_VIT_NO_MPP", "STRATA_METAL_FORCE_M3"):
                os.environ.pop(k, None)
            # macOS < 26 or unparseable version short-circuits before sysctl
            for ver in ("15.7", ""):
                with self.subTest(mac_ver=ver), \
                        mock.patch("platform.mac_ver", return_value=(ver, ("", "", ""), "arm64")), \
                        mock.patch("serve.server.subprocess.run", side_effect=AssertionError("must not fork sysctl")):
                    self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
            with mock.patch("platform.mac_ver", return_value=("26.6", ("", "", ""), "arm64")):
                for brand in ("Apple M3\n", "Apple M4\n", "Apple M6\n", "Intel(R) Core(TM) i9-9900K\n", ""):
                    with self.subTest(brand=brand), \
                            mock.patch("serve.server.subprocess.run", return_value=self._sysctl_proc(brand)):
                        self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
                with mock.patch("serve.server.subprocess.run", return_value=self._sysctl_proc("Apple M5\n", returncode=1)):
                    self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)
                with mock.patch("serve.server.subprocess.run", side_effect=OSError("no sysctl")):
                    self.assertEqual(Vision.elastic_ask_mib(base, 1024), 1024)

    def test_gguf_validation_rejects_bf16_f16_only_bad_dims_and_malformed_headers(self):
        import os
        import struct
        base_cfg = lambda p: {"exe": "/e/strata-vision", "model": "t", "gpu": True, "elastic": True, "mmproj": p}  # noqa: E731
        qkvs = self._qwen_kvs()
        bad_cases = {
            "missing_projector_type": self._build_gguf(self._compact_q8_tensors(), kvs=self._qwen_kvs(proj=None)),
            "projector_gemma4v": self._build_gguf(self._compact_q8_tensors(), kvs=self._qwen_kvs("gemma4v")),
            "projector_minicpmv": self._build_gguf(self._compact_q8_tensors(), kvs=self._qwen_kvs("minicpmv")),
            "projector_primary_overrides_vision": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=self._qwen_kvs(proj="gemma4v", vision_proj="qwen3vl_merger"),
            ),
            "projector_non_string_type": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=self._qwen_kvs(proj=None) + [("clip.projector_type", 4, struct.pack("<I", 1))],
            ),
            "projector_too_long": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=self._qwen_kvs("x" * 200),
            ),
            "wrong_arch": self._build_gguf(self._compact_q8_tensors(), kvs=self._qwen_kvs(arch="llama")),
            "missing_has_vision_encoder": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=self._qwen_kvs(has_vision=None),
            ),
            "false_has_vision_encoder": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=self._qwen_kvs(has_vision=False),
            ),
            "has_vision_encoder_non_bool": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=self._qwen_kvs(has_vision=None) + [("clip.has_vision_encoder", 4, struct.pack("<I", 1))],
            ),
            "missing_use_gelu": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=self._qwen_kvs(use_gelu=None),
            ),
            "false_use_gelu": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=self._qwen_kvs(use_gelu=False),
            ),
            "bf16_2d": self._build_gguf([("v.blk.0.attn_qkv.weight", [1152, 3456], 30, 0)], kvs=qkvs),
            "mixed_q8_and_bf16": self._build_gguf(self._compact_q8_tensors() + [("mm.2.weight", [256, 128], 30, 0)], kvs=qkvs),
            "f16_only": self._build_gguf([("v.blk.0.attn_qkv.weight", [1152, 3456], 1, 0)], kvs=qkvs),
            "f32_2d_over_64mib": self._build_gguf(
                self._compact_q8_tensors() + [("v.blk.0.big_f32.weight", [4096, 4097], 0, 0)],
                kvs=qkvs,
            ),
            "q8_unaligned_row": self._build_gguf([("v.blk.0.attn_qkv.weight", [1150, 3456], 8, 0)], kvs=qkvs),
            "unknown_2d_type": self._build_gguf([("v.blk.0.attn_qkv.weight", [1152, 3456], 2, 0)], kvs=qkvs),
            "bad_magic": self._build_gguf(self._compact_q8_tensors(), kvs=qkvs, magic=b"NOPE"),
            "bad_version": self._build_gguf(self._compact_q8_tensors(), kvs=qkvs, version=1),
            "truncated": self._build_gguf(self._compact_q8_tensors(), kvs=qkvs)[:20],
            "huge_kv_string": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=qkvs + [("k", 8, struct.pack("<Q", 2 << 20))],
            ),
            "nested_array": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=qkvs + [(
                    "clip.vision.grid",
                    9,
                    struct.pack("<IQ", 9, 1) + struct.pack("<IQ", 4, 2) + struct.pack("<2I", 4, 8),
                )],
            ),
            "kv_array_budget_exceeded": self._build_gguf(
                self._compact_q8_tensors(),
                kvs=qkvs + [
                    ("a1", 9, struct.pack("<IQ", 0, 40000) + b"\x00" * 40000),
                    ("a2", 9, struct.pack("<IQ", 0, 25537) + b"\x00" * 25537),
                ],
            ),
        }
        with mock.patch.object(sys, "platform", "darwin"), \
                mock.patch("platform.mac_ver", return_value=("26.6", ("", "", ""), "arm64")), \
                mock.patch("serve.server.subprocess.run", return_value=self._sysctl_proc("Apple M5\n")), \
                mock.patch.dict(os.environ, {}, clear=False):
            for k in ("STRATA_VIT_Q8_EXPAND", "STRATA_METAL_AUTOTUNE", "STRATA_VIT_NO_MPP", "STRATA_METAL_FORCE_M3"):
                os.environ.pop(k, None)
            for label, payload in bad_cases.items():
                with self.subTest(case=label):
                    p = self._write_tmp(payload)
                    self.assertEqual(Vision.elastic_ask_mib(base_cfg(p), 1024), 1024)

    def test_valid_gguf_with_kv_arrays_of_strings_and_uint32_returns_512(self):
        import os
        import struct
        kvs = self._qwen_kvs() + [
            ("clip.vision.block_count", 4, struct.pack("<I", 27)),
            ("clip.vision.tags", 9, struct.pack("<IQ", 8, 2) + self._pack_str("a") + self._pack_str("b")),
            ("clip.vision.dims", 9, struct.pack("<IQ", 4, 3) + struct.pack("<3I", 16, 16, 3)),
        ]
        p = self._write_tmp(self._build_gguf(self._compact_q8_tensors(), kvs=kvs))
        cfg = {"exe": "/e/strata-vision", "mmproj": p, "model": "t", "gpu": True, "elastic": True}
        with mock.patch.object(sys, "platform", "darwin"), \
                mock.patch("platform.mac_ver", return_value=("26.6", ("", "", ""), "arm64")), \
                mock.patch("serve.server.subprocess.run", return_value=self._sysctl_proc("Apple M5 Max\n")), \
                mock.patch.dict(os.environ, {}, clear=False):
            for k in ("STRATA_VIT_Q8_EXPAND", "STRATA_METAL_AUTOTUNE", "STRATA_VIT_NO_MPP", "STRATA_METAL_FORCE_M3"):
                os.environ.pop(k, None)
            self.assertEqual(Vision.elastic_ask_mib(cfg, 1024), 512)


if __name__ == "__main__":
    unittest.main()

"""End-to-end wire protocol & HTTP tests for `strata-poly --serve` exact FP64 `LP` logprobs:
python -m unittest -v serve.test_logprobs_poly_wire.

Runs a fake subprocess engine speaking `strata-poly`'s wire protocol (`INFO`, `READY`, `GEN`, `BGEN`,
`T`, `LP`, `DONE`, `BADM`) behind the real `StrataEngine`, `Service`, and HTTP server.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, StrataEngine, serve

VOCAB_SIZE = 270
REPLY_BYTES = list("Café €42!".encode("utf-8"))
EOS_ID = 257
NON_BYTE_SPECIAL_ID = 256 + len(ByteTokenizer.SPECIALS)  # 262
PADDED_VOCAB_ID = 265


def deterministic_logits(step: int, chosen: int, perturbed: bool = False, hostile: bool = False) -> list[float]:
    """Deterministic FP32-representable logit vector shared between test assertions and fake engine."""
    logits = [-12.0 + ((i * 37 + step * 13) % 97) * 0.05 for i in range(VOCAB_SIZE)]
    # Clear, well-separated distribution over printable ASCII bytes so top-20 is non-degenerate and exact.
    ranked = [chosen, 65, 66, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87]
    if hostile:
        # Inject lone invalid UTF-8 byte (0x80=128), non-byte-alphabet special (262), and padded row (265).
        ranked = [
            chosen, 0x80, NON_BYTE_SPECIAL_ID, PADDED_VOCAB_ID, 0xC3, 0xE2,
            65, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85,
        ]
    seen = set()
    uniq = []
    for tok_id in ranked:
        if tok_id not in seen:
            seen.add(tok_id)
            uniq.append(tok_id)
    for r, tok_id in enumerate(uniq):
        val = 8.0 - 0.35 * r
        if perturbed:
            if r == 0:
                val -= 1.2
            elif r in (1, 2, 3):
                val += 0.55
        logits[tok_id] = float(val)
    return logits


def exact_log_softmax(logits: list[float]) -> list[float]:
    mx = max(logits)
    se = sum(math.exp(v - mx) for v in logits)
    lse = mx + math.log(se)
    out = []
    for v in logits:
        lp = v - lse
        if lp > 0.0 or lp == 0.0:
            lp = 0.0
        out.append(lp)
    return out


FAKE_POLY_ENGINE = r'''import math, sys

VOCAB_SIZE = 270
REPLY_BYTES = list("Café €42!".encode("utf-8"))
EOS_ID = 257

args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
rawlog = open(args[args.index("--rawlog") + 1], "a", encoding="utf-8") if "--rawlog" in args else None
outlog = open(args[args.index("--outlog") + 1], "a", encoding="utf-8") if "--outlog" in args else None


def deterministic_logits(step, chosen, perturbed=False, hostile=False):
    logits = [-12.0 + ((i * 37 + step * 13) % 97) * 0.05 for i in range(VOCAB_SIZE)]
    ranked = [chosen, 65, 66, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87]
    if hostile:
        ranked = [chosen, 0x80, 262, 265, 0xC3, 0xE2, 65, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85]
    seen = set()
    uniq = []
    for tok_id in ranked:
        if tok_id not in seen:
            seen.add(tok_id)
            uniq.append(tok_id)
    for r, tok_id in enumerate(uniq):
        val = 8.0 - 0.35 * r
        if perturbed:
            if r == 0:
                val -= 1.2
            elif r in (1, 2, 3):
                val += 0.55
        logits[tok_id] = float(val)
    return logits


def format_lp_line(logits, token, top_k, allowed):
    mx = max(logits)
    se = sum(math.exp(v - mx) for v in logits)
    lse = mx + math.log(se)

    def norm(v):
        lp = v - lse
        if lp > 0.0 or lp == 0.0:
            lp = 0.0
        return lp

    parts = [f"LP {norm(logits[token]):.6f}"]
    if allowed:
        emitted = set()
        for tok_id in allowed:
            if tok_id == token or tok_id < 0 or tok_id >= len(logits) or tok_id in emitted:
                continue
            emitted.add(tok_id)
            parts.append(f"{tok_id}:{norm(logits[tok_id]):.6f}")
    elif top_k > 0:
        kk = min(max(0, min(top_k, 20)), len(logits))
        order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:kk]
        for tok_id in order:
            parts.append(f"{tok_id}:{norm(logits[tok_id]):.6f}")
    return " ".join(parts)


info = "INFO engine=0.1.66"
if slots >= 2:
    info += f" batch_slots={slots}"
print(info, flush=True)
print("READY 4096 stop", flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line == "STOP":
        continue
    if not line.startswith(("GEN ", "BGEN ")):
        print("ERR unknown", flush=True)
        continue
    if rawlog:
        rawlog.write(line + "\n")
        rawlog.flush()
    fields = line.split()
    is_bgen = fields[0] == "BGEN"
    slot = int(fields[1]) if is_bgen else None
    max_new = int(fields[2] if is_bgen else fields[1])
    kv_fields = fields[3:-1] if is_bgen else fields[2:-1]
    ids = [int(x) for x in fields[-1].split(",") if x]
    prompt_bytes = bytes(x & 255 for x in ids)
    perturbed = b"PERTURB" in prompt_bytes
    hostile = b"HOSTILE" in prompt_bytes

    top_k = -1
    allowed = []
    for kv in kv_fields:
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        if k == "logprobs":
            top_k = min(int(v), 20)
        elif k == "allowed":
            seen = set()
            for seg in v.split(","):
                tid = int(seg)
                if tid not in seen:
                    seen.add(tid)
                    allowed.append(tid)

    seq = REPLY_BYTES + [EOS_ID]
    n_emit = 1 if is_bgen else min(max_new, len(seq))
    print("RESUME 0", flush=True)
    emitted = 0
    for step in range(n_emit):
        tok = seq[step]
        out_chunk = f"T {tok}\n"
        if top_k >= 0:
            lg = deterministic_logits(step, tok, perturbed=perturbed, hostile=hostile)
            lp_line = format_lp_line(lg, tok, top_k, allowed)
            out_chunk += lp_line + "\n"
            if outlog:
                outlog.write(lp_line + "\n")
                outlog.flush()
        sys.stdout.write(out_chunk)
        sys.stdout.flush()
        emitted += 1
    fin = "stop" if emitted and seq[emitted - 1] == EOS_ID else "length"
    print(f"DONE {emitted} {len(ids)} 1.0 1.0 {fin} 0 0 0", flush=True)
    if is_bgen:
        print(f"BADM {slot} 0", flush=True)
'''


class HostileTokenizer(ByteTokenizer):
    """ByteTokenizer with a real `.tokens` list, a non-byte-alphabet special (id 262) that raises KeyError,
    and padded vocab rows (>= 263) that raise IndexError — matching StrataTokenizer failure modes."""

    SPECIALS = ByteTokenizer.SPECIALS + ["<｜special_non_byte｜>"]

    def __init__(self):
        super().__init__()
        self.tokens = [chr(i) for i in range(256)] + list(self.SPECIALS)

    def token_bytes(self, token: int) -> bytes:
        if token < 0 or token >= len(self.tokens):
            raise IndexError(f"token id {token} is outside the vocabulary ({len(self.tokens)})")
        if token == NON_BYTE_SPECIAL_ID:
            raise KeyError(f"token {token} contains a character outside the byte alphabet")
        if token >= 256:
            return self.SPECIALS[token - 256].encode("utf-8")
        return bytes([token])


class PolyWireLogprobsTest(unittest.TestCase):
    def start_server(self, slots: int = 0, tok=None):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_poly.py"
        script.write_text(FAKE_POLY_ENGINE, encoding="utf-8")
        self.rawlog = Path(self.tmp.name) / "wire_in.log"
        self.outlog = Path(self.tmp.name) / "wire_lp.log"
        extra = ["--rawlog", str(self.rawlog), "--outlog", str(self.outlog)]
        if slots >= 2:
            extra = ["--batch", str(slots), *extra]
        real_popen = server.subprocess.Popen
        with mock.patch.object(
            server.subprocess,
            "Popen",
            lambda cmd, **kw: real_popen([sys.executable, str(script), *cmd[1:]], **kw),
        ):
            self.engine = StrataEngine("strata-poly", extra)
        self.tok = tok if tok is not None else HostileTokenizer()
        tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
        self.svc = Service(self.engine, self.tok, tpl)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        if getattr(self, "engine", None):
            self.engine.unload()
            self.engine = None
        if getattr(self, "tmp", None):
            self.tmp.cleanup()
            self.tmp = None

    def post_chat(self, body: dict, stream: bool = False):
        req_body = {
            "model": "poly-test",
            "messages": [{"role": "user", "content": "probe-1"}],
            "chat_template_kwargs": {"enable_thinking": False},
            **body,
        }
        if stream:
            req_body["stream"] = True
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertEqual(resp.status, 200)
            raw = resp.read().decode("utf-8")
        if not stream:
            return json.loads(raw)
        return [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]

    @staticmethod
    def _collect_stream(chunks: list[dict]) -> tuple[str, list[dict]]:
        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
        entries = [
            e
            for c in chunks
            if c.get("choices")
            for e in (c["choices"][0].get("logprobs") or {}).get("content", [])
        ]
        return text, entries

    def test_1_chat_probes_exact_fp64_top5_and_top20_stream_and_nonstream(self):
        self.start_server()
        chosen = REPLY_BYTES[0]
        logits = deterministic_logits(0, chosen)
        ref_lps = exact_log_softmax(logits)
        ref_order = sorted(range(VOCAB_SIZE), key=lambda i: (-logits[i], i))

        for k in (5, 20):
            payload = {
                "max_tokens": 1,
                "temperature": 0.0,
                "top_p": 1.0,
                "logprobs": True,
                "top_logprobs": k,
            }
            resp = self.post_chat(payload, stream=False)
            content_lps = resp["choices"][0]["logprobs"]["content"]
            self.assertEqual(len(content_lps), 1)
            entry = content_lps[0]
            self.assertEqual(entry["bytes"], [chosen])
            self.assertAlmostEqual(entry["logprob"], ref_lps[chosen], delta=1e-6)
            tops = entry["top_logprobs"]
            self.assertEqual(len(tops), k)
            self.assertGreaterEqual(len(tops), 2)
            self.assertEqual(tops[0]["bytes"], entry["bytes"])
            self.assertEqual(tops[0]["token"], entry["token"])
            for j, item in enumerate(tops):
                exp_id = ref_order[j]
                self.assertEqual(item["bytes"], [exp_id])
                self.assertAlmostEqual(item["logprob"], ref_lps[exp_id], delta=1e-6)
                if j > 0:
                    self.assertGreaterEqual(tops[j - 1]["logprob"], item["logprob"])

            chunks = self.post_chat(payload, stream=True)
            s_text, s_entries = self._collect_stream(chunks)
            self.assertEqual(s_text, resp["choices"][0]["message"]["content"])
            self.assertEqual(s_entries, content_lps)

    def test_2_multi_token_stream_and_nonstream_parity(self):
        self.start_server()
        payload = {"max_tokens": 32, "temperature": 0.0, "top_p": 1.0, "logprobs": True, "top_logprobs": 5}
        resp = self.post_chat(payload, stream=False)
        content = resp["choices"][0]["message"]["content"]
        self.assertEqual(content, "Café €42!")
        entries = resp["choices"][0]["logprobs"]["content"]
        self.assertEqual(len(entries), len(REPLY_BYTES))
        self.assertEqual("".join(e["token"] for e in entries), content)

        for step, (tok_id, entry) in enumerate(zip(REPLY_BYTES, entries)):
            logits = deterministic_logits(step, tok_id)
            ref_lps = exact_log_softmax(logits)
            ref_order = sorted(range(VOCAB_SIZE), key=lambda i: (-logits[i], i))[:5]
            self.assertEqual(entry["bytes"], [tok_id])
            self.assertAlmostEqual(entry["logprob"], ref_lps[tok_id], delta=1e-6)
            self.assertEqual(len(entry["top_logprobs"]), 5)
            for j, item in enumerate(entry["top_logprobs"]):
                exp_id = ref_order[j]
                self.assertEqual(item["bytes"], [exp_id])
                self.assertAlmostEqual(item["logprob"], ref_lps[exp_id], delta=1e-6)

        chunks = self.post_chat(payload, stream=True)
        s_text, s_entries = self._collect_stream(chunks)
        self.assertEqual(s_text, content)
        self.assertEqual(s_entries, entries)

    def test_3_zero_overhead_when_logprobs_omitted_or_false(self):
        self.start_server()
        for body in ({"max_tokens": 32}, {"max_tokens": 32, "logprobs": False}):
            resp = self.post_chat(body, stream=False)
            self.assertEqual(resp["choices"][0]["message"]["content"], "Café €42!")
            self.assertNotIn("logprobs", resp["choices"][0])
        wire_lines = self.rawlog.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(wire_lines), 2)
        for line in wire_lines:
            self.assertNotIn("logprobs=", line)
            self.assertNotIn("allowed=", line)
        lp_out = self.outlog.read_text(encoding="utf-8") if self.outlog.exists() else ""
        self.assertEqual(lp_out, "")

    def test_4_batch_parallel_max_tokens_1_admission_and_4_refused(self):
        self.start_server(slots=2)
        chosen = REPLY_BYTES[0]
        logits = deterministic_logits(0, chosen)
        ref_lps = exact_log_softmax(logits)
        ref_order = sorted(range(VOCAB_SIZE), key=lambda i: (-logits[i], i))[:5]

        resp = self.post_chat(
            {"max_tokens": 1, "temperature": 0.0, "top_p": 1.0, "logprobs": True, "top_logprobs": 5}
        )
        entries = resp["choices"][0]["logprobs"]["content"]
        self.assertEqual(len(entries), 1)
        self.assertAlmostEqual(entries[0]["logprob"], ref_lps[chosen], delta=1e-6)
        self.assertEqual(len(entries[0]["top_logprobs"]), 5)
        for j, item in enumerate(entries[0]["top_logprobs"]):
            exp_id = ref_order[j]
            self.assertEqual(item["bytes"], [exp_id])
            self.assertAlmostEqual(item["logprob"], ref_lps[exp_id], delta=1e-6)

        wire_lines = self.rawlog.read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(ln.startswith("BGEN ") and " logprobs=5 " in ln for ln in wire_lines), wire_lines)

        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.post_chat({"max_tokens": 4, "logprobs": True, "top_logprobs": 5})
        self.assertEqual(cm.exception.code, 400)
        self.assertIn("max_tokens 1", cm.exception.read().decode("utf-8"))

    def test_5_clamping_and_allowed_token_ids_renormalization(self):
        self.start_server()
        chosen = REPLY_BYTES[0]  # ord('C') == 67
        logits = deterministic_logits(0, chosen)
        ref_lps = exact_log_softmax(logits)

        for req_k, exp_k in ((0, 0), (50, 20), (-2, 0)):
            resp = self.post_chat({"max_tokens": 1, "logprobs": True, "top_logprobs": req_k})
            entry = resp["choices"][0]["logprobs"]["content"][0]
            self.assertAlmostEqual(entry["logprob"], ref_lps[chosen], delta=1e-6)
            self.assertEqual(len(entry["top_logprobs"]), exp_k, f"top_logprobs={req_k}")

        # Duplicate IDs + chosen token included in allowed_token_ids -> deduplicated & renormalized to sum 1.
        resp = self.post_chat(
            {"max_tokens": 1, "logprobs": True, "top_logprobs": 5, "allowed_token_ids": [65, 72, 65, chosen, 72]}
        )
        entry = resp["choices"][0]["logprobs"]["content"][0]
        tops = entry["top_logprobs"]
        self.assertEqual(len(tops), 3)
        self.assertEqual({x["token"] for x in tops}, {"A", "H", "C"})
        self.assertEqual([x["logprob"] for x in tops], sorted((x["logprob"] for x in tops), reverse=True))
        self.assertAlmostEqual(sum(math.exp(x["logprob"]) for x in tops), 1.0, delta=1e-6)
        chosen_in_tops = next(x for x in tops if x["token"] == "C")
        self.assertAlmostEqual(entry["logprob"], chosen_in_tops["logprob"], delta=1e-6)

    def test_6_hostile_and_unusual_tokens_never_crash(self):
        self.start_server()
        resp = self.post_chat(
            {
                "messages": [{"role": "user", "content": "HOSTILE probe"}],
                "max_tokens": 16,
                "logprobs": True,
                "top_logprobs": 6,
            }
        )
        content = resp["choices"][0]["message"]["content"]
        self.assertEqual(content, "Café €42!")
        entries = resp["choices"][0]["logprobs"]["content"]
        self.assertEqual("".join(e["token"] for e in entries), content)

        tops0 = entries[0]["top_logprobs"]
        self.assertEqual(len(tops0), 6)
        by_bytes = {tuple(x["bytes"]): x["token"] for x in tops0}
        # Lone invalid UTF-8 byte 0x80 decodes with replacement character.
        self.assertEqual(by_bytes[(0x80,)], "\ufffd")
        # Non-byte-alphabet special (id 262) whose token_bytes raised KeyError falls back to tok.tokens[262].
        self.assertEqual(by_bytes[tuple("<｜special_non_byte｜>".encode("utf-8"))], "<｜special_non_byte｜>")
        # Padded vocab row (id 265 >= len(tok.tokens)) falls back to "<tok_265>".
        self.assertEqual(by_bytes[tuple(b"<tok_265>")], "<tok_265>")

        # Also verify LogprobEntries.raw fallback on a decode-only tokenizer (no token_bytes) raising IndexError/ValueError.
        from types import SimpleNamespace
        from serve.server_parts.openai_api import LogprobEntries

        class DecodeOnlyTok:
            tokens = ["a", "b"]

            def decode(self, ids):
                if ids[0] < 0:
                    raise ValueError("negative id")
                if ids[0] >= len(self.tokens):
                    raise IndexError("out of range")
                return self.tokens[ids[0]]

        lp_ent = LogprobEntries(SimpleNamespace(tok=DecodeOnlyTok(), stop_ids=set()))
        self.assertEqual(lp_ent.raw(1), b"b")
        self.assertEqual(lp_ent.raw(99), b"<tok_99>")
        self.assertEqual(lp_ent.raw(-1), b"<tok_-1>")

        # Fallback handles bytes/bytearray entries in tok.tokens and ignores non-list/tuple tok.tokens cleanly.
        class BytesTokensTok:
            tokens = (b"\x80raw", bytearray(b"ba"), "str_tok")

            def token_bytes(self, i):
                raise KeyError("force fallback")

        lp_bytes = LogprobEntries(SimpleNamespace(tok=BytesTokensTok(), stop_ids=set()))
        self.assertEqual(lp_bytes.raw(0), b"\x80raw")
        self.assertEqual(lp_bytes.raw(1), b"ba")
        self.assertIsInstance(lp_bytes.raw(1), bytes)
        self.assertEqual(lp_bytes.raw(2), b"str_tok")
        self.assertEqual(lp_bytes.raw(3), b"<tok_3>")

        class DictTokensTok:
            tokens = {0: "dict_entry"}

            def token_bytes(self, i):
                raise KeyError("force fallback")

        lp_dict = LogprobEntries(SimpleNamespace(tok=DictTokensTok(), stop_ids=set()))
        self.assertEqual(lp_dict.raw(0), b"<tok_0>")

    def test_7_completions_404_and_chat_probes_kl_ppl_sanity(self):
        self.start_server()
        # /v1/completions is intentionally absent -> HTTP 404.
        req = urllib.request.Request(
            self.base + "/v1/completions",
            data=json.dumps({"model": "poly-test", "prompt": "hi", "max_tokens": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=15)
        self.assertEqual(cm.exception.code, 404)

        def probe_dist(prompt_text: str) -> dict[tuple[int, ...], float]:
            resp = self.post_chat(
                {
                    "messages": [{"role": "user", "content": prompt_text}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "logprobs": True,
                    "top_logprobs": 20,
                }
            )
            tops = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            self.assertEqual(len(tops), 20)
            return {tuple(x["bytes"]): float(x["logprob"]) for x in tops}

        def kl_and_ppl_delta(base_lps: dict, cand_lps: dict) -> tuple[float, float]:
            keys = sorted(set(base_lps) & set(cand_lps))
            self.assertGreaterEqual(len(keys), 2)
            # Renormalize on shared top-K support (matching chat_probes tf-kl-ppl).
            def renorm(d):
                mx = max(d[k] for k in keys)
                se = sum(math.exp(d[k] - mx) for k in keys)
                lse = mx + math.log(se)
                return {k: d[k] - lse for k in keys}

            pb = renorm(base_lps)
            pc = renorm(cand_lps)
            kl = sum(math.exp(pb[k]) * (pb[k] - pc[k]) for k in keys)
            # Cross-entropy PPL of candidate under baseline's top-1 vs baseline's own PPL.
            top1 = max(keys, key=lambda k: pb[k])
            ppl_base = math.exp(-base_lps[top1])
            ppl_cand = math.exp(-cand_lps[top1])
            ppl_delta_pct = (ppl_cand - ppl_base) / ppl_base * 100.0
            return kl, ppl_delta_pct

        base_a = probe_dist("probe-baseline")
        base_b = probe_dist("probe-baseline")
        kl_same, ppl_same = kl_and_ppl_delta(base_a, base_b)
        self.assertEqual(kl_same, 0.0)
        self.assertEqual(ppl_same, 0.0)

        perturbed = probe_dist("probe-baseline PERTURB")
        kl_diff, ppl_diff = kl_and_ppl_delta(base_a, perturbed)
        self.assertGreater(kl_diff, 0.0)
        self.assertNotEqual(ppl_diff, 0.0)


if __name__ == "__main__":
    unittest.main()

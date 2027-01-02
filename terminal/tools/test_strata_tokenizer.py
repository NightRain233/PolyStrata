"""Tests for tools/strata_tokenizer.py: llama.cpp's reference vectors, the piece cache (0.1.41: the ids are the ones the
merge loop gives, cache cold, warm or switched off), and the incremental prompt encoder, which must give exactly the
ids of a plain encode.

    python -m unittest tools.test_strata_tokenizer -v

The real vocabulary comes from $STRATA_TOKENIZER (a pack's tokenizer/ directory) when set, else from llama.cpp's
`models/ggml-vocab-qwen35.gguf` next to the gguf-py the tools use ($STRATA_GGUF_PY, third_party/llama.cpp); the
tests that need it are skipped without one.  The chat template's USER_DEFINED tokens (`<think>`, `<tool_call>`,
...) are added to the llama.cpp vocabulary, which does not have them, as the pack's has.
"""
from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import strata_tokenizer as ST  # noqa: E402

ADDED = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
         "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]


def vocab_gguf() -> Path | None:
    cands = [os.environ.get("STRATA_GGUF_PY"), ROOT.parent / "engine" / "third_party" / "llama.cpp" / "gguf-py" / "opt" / "llama.cpp" / "gguf-py"]
    for c in cands:
        if c and (Path(c).parent / "models" / "ggml-vocab-qwen35.gguf").is_file():
            return Path(c).parent / "models" / "ggml-vocab-qwen35.gguf"
    return None


def load_tokenizer():
    pack = os.environ.get("STRATA_TOKENIZER")
    if pack and (Path(pack) / "vocab.json").is_file():
        t = Path(pack)
        vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for s, i in vocab.items():
            tokens[i] = s
        return ST.Tokenizer(tokens, (t / "merges.txt").read_text(encoding="utf-8").split("\n"),
                            json.loads((t / "token_type.json").read_text()))
    path = vocab_gguf()
    return None if path is None else gguf_tokenizer(path)


def gguf_tokenizer(path):
    """llama.cpp's qwen35 vocabulary with the template's added tokens: the one its test vectors were made with."""
    from gguf_reader import GGUFFile
    md = GGUFFile(path).metadata
    tokens, types = list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.token_type"])
    for s in ADDED:
        if s not in tokens:
            tokens.append(s)
            types.append(4)
    return ST.Tokenizer(tokens, list(md["tokenizer.ggml.merges"]), types)


def byte_tokenizer(specials: list[str]) -> ST.Tokenizer:
    """A vocabulary of the 256 byte tokens and `specials` (CONTROL), no merges: small enough to build per test."""
    tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)] + specials
    return ST.Tokenizer(tokens, [], [1] * 256 + [3] * len(specials))


WORDS = ["the", "tokenizer", " ", "  ", "\n", "\n\n", "\t", "def", "f(x):", "return", "x", "==", "->", "café",
         "你好", "\U0001f600", "é", "1234", "don't", "I'm", "<|im_", "<think", "</", "tool", "_call>",
         " ", "\r\n", "Hello,", "world!", "<", ">", "|", "      ", "x" * 70]


def random_text(rnd: random.Random, n: int, specials=()) -> str:
    parts = []
    for _ in range(n):
        parts.append(rnd.choice(WORDS) if not specials or rnd.random() > 0.05 else rnd.choice(specials))
        if rnd.random() < 0.5:
            parts.append(" ")
    return "".join(parts)


def conversation_prompts(template, rnd: random.Random) -> list[tuple[str, str]]:
    """Rendered prompts, in the order a server would see them, from clients that grow a conversation turn after turn,
    use tools, send images, change the start of the prompt, edit an earlier turn, send a shorter conversation, and
    interleave with each other: (what happens, prompt)."""
    out: list[tuple[str, str]] = []
    specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_response>"]
    weather = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather",
                                                  "parameters": {"type": "object", "properties": {
                                                      "city": {"type": "string"}}, "required": ["city"]}}}]

    def add(what, msgs, tools=None, **kw):
        out.append((what, template.render(msgs, tools=tools, **kw)))

    # several turns, with unicode, a literal special token inside the text, and reasoning kept or not
    msgs = [{"role": "system", "content": "Be brief. Réponds en français si on te parle en français."}]
    for turn in range(6):
        msgs.append({"role": "user", "content": random_text(rnd, 60, specials) + " é你\U0001f600 " * turn})
        add(f"turn {turn}", msgs)
        answer = {"role": "assistant", "content": random_text(rnd, 30)}
        if turn % 2:
            answer["reasoning_content"] = random_text(rnd, 30)
        msgs.append(answer)
    grown = list(msgs)

    # tools: definitions, a call, its response, then a following turn
    tmsgs = [{"role": "user", "content": "Weather in Oslo?"}]
    add("tools 1", tmsgs, weather)
    tmsgs += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
        "name": "get_weather", "arguments": {"city": "Oslo"}}}]},
        {"role": "tool", "content": "{\"temp\": 3}", "name": "get_weather"}]
    add("tools 2", tmsgs, weather)
    tmsgs += [{"role": "assistant", "content": "3 degrees."}, {"role": "user", "content": "And in Bergen? " * 20}]
    add("tools 3", tmsgs, weather)

    # images: one per user turn, the placeholder tokens are specials
    imsgs = []
    for turn in range(3):
        imsgs.append({"role": "user", "content": [{"type": "image", "source": f"img{turn}"},
                                                   {"type": "text", "text": f"What is on picture {turn}?"}]})
        add(f"images {turn}", imsgs)
        imsgs.append({"role": "assistant", "content": "A cat."})

    # the start of the prompt changes (a thinking level, a system message), then the old conversation grows again
    add("effort changed", grown, reasoning_effort="low")
    add("system changed", [dict(grown[0], content=grown[0]["content"] + " Be kind.")] + grown[1:])
    grown.append({"role": "user", "content": "one more question"})
    add("grown again", grown)

    # an earlier turn edited, then a conversation that got shorter, then the full one again
    edited = list(grown)
    edited[3] = dict(edited[3], content=edited[3]["content"] + " (edited)")
    add("edited", edited)
    add("shorter", grown[:5])
    add("empty user", [{"role": "user", "content": ""}])
    add("full again", grown)
    return out


class Oracle(unittest.TestCase):
    """llama.cpp's own tokenizer test vectors for qwen35."""

    def test_llama_cpp_vectors(self):
        path = vocab_gguf()
        if path is None or not path.with_suffix(".gguf.inp").is_file():
            self.skipTest("llama.cpp's ggml-vocab-qwen35.gguf test vectors are not here")
        tk = gguf_tokenizer(path)                  # not $STRATA_TOKENIZER: the vectors belong to this vocabulary
        inp = path.with_suffix(".gguf.inp").read_text(encoding="utf-8").split("\n__ggml_vocab_test__\n")
        out = path.with_suffix(".gguf.out").read_text(encoding="utf-8").split("\n")
        n = 0
        for text, want in zip(inp, out):
            if text.endswith("\n__ggml_vocab_test__"):
                text = text[:-len("\n__ggml_vocab_test__")]
            self.assertEqual(tk.encode(text), [int(x) for x in want.split()], repr(text[:40]))
            n += 1
        self.assertGreater(n, 40)


class Marks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = load_tokenizer()
        if cls.tk is None:
            raise unittest.SkipTest("no tokenizer (set STRATA_TOKENIZER or STRATA_GGUF_PY)")

    def test_marks(self):
        text = "a<|im_start|>user\nhi<|im_end|>\n<think>\n"
        ids, marks = self.tk.encode_marked(text, parse_special=True)
        self.assertEqual(ids, self.tk.encode(text, parse_special=True))
        self.assertEqual([m[0] for m in marks], [text.index("user"), text.index("<|im_end|>") + len("<|im_end|>"),
                                                  len(text) - 1])
        for end, n in marks:                            # each mark: the ids of the text up to it
            self.assertEqual(ids[:n], self.tk.encode(text[:end], parse_special=True))


class Prompts(unittest.TestCase):
    """PromptEncoder: the ids of a plain encode, whatever the earlier prompts were."""

    @classmethod
    def setUpClass(cls):
        cls.tk = load_tokenizer()
        if cls.tk is None:
            raise unittest.SkipTest("no tokenizer (set STRATA_TOKENIZER or STRATA_GGUF_PY)")
        from serve.frontend import ChatTemplate
        cls.template = ChatTemplate(ROOT / "serve" / "chat_template.jinja")

    def check(self, enc, text):
        self.assertEqual(enc.encode(text), self.tk.encode(text, parse_special=True))

    def test_chat_golden(self):
        cases = json.loads((ROOT / "serve" / "chat_golden.json").read_text(encoding="utf-8"))
        enc = ST.PromptEncoder(self.tk)
        for c in cases + cases:                         # the second round finds its own earlier prompts
            if c.get("rendered"):
                with self.subTest(case=c["name"]):
                    self.check(enc, c["rendered"])

    def test_conversations(self):
        for seed in range(3):
            prompts = conversation_prompts(self.template, random.Random(seed))
            wants = [self.tk.encode(prompt, parse_special=True) for _, prompt in prompts]
            for keep in (1, 2, 4):
                enc = ST.PromptEncoder(self.tk, keep=keep)
                for (what, prompt), want in zip(prompts, wants):
                    with self.subTest(seed=seed, keep=keep, what=what):
                        self.assertEqual(enc.encode(prompt), want)

    def test_growing_turn_reuses_the_previous_prompt(self):
        enc = ST.PromptEncoder(self.tk)
        msgs = [{"role": "user", "content": "first question " * 50}]
        prev = ""
        for turn in range(4):
            prompt = self.template.render(msgs)
            self.check(enc, prompt)
            if turn:
                self.assertGreater(enc.last_reused, len(prev) - 100)
            prev = prompt
            msgs += [{"role": "assistant", "content": f"answer {turn}"}, {"role": "user", "content": f"question {turn}"}]

    def test_prefix_of_an_earlier_prompt_and_unrelated_prompts(self):
        enc = ST.PromptEncoder(self.tk, keep=2)
        a = self.template.render([{"role": "user", "content": "first question " * 50}])
        b = self.template.render([{"role": "user", "content": "another conversation"}])
        c = self.template.render([{"role": "user", "content": "a third one"}])
        for text in (a, a[:len(a) // 2], b, c, a, a + "tail", "", "<|im_end|>", "<|im_end|><|im_end|>x"):
            with self.subTest(text=text[:30]):
                self.check(enc, text)

    def test_a_read_only_encode_gives_the_ids_and_stores_nothing(self):
        enc = ST.PromptEncoder(self.tk)
        a = self.template.render([{"role": "user", "content": "first question " * 50}])
        enc.encode(a)
        kept = list(enc.entries)
        for text in (a + "<|im_start|>user\nand a follow-up<|im_end|>\n", a[:len(a) // 2], "<|im_end|>x",
                     self.template.render([{"role": "user", "content": "another conversation"}])):
            with self.subTest(text=text[:30]):
                self.assertEqual(enc.encode(text, store=False), self.tk.encode(text, parse_special=True))
                self.assertTrue(enc.entries == kept, "a read-only encode wrote an entry")
        self.assertEqual(enc.encode(a + "tail", store=False), self.tk.encode(a + "tail", parse_special=True))
        self.assertGreater(enc.last_reused, len(a) // 2)

    def test_the_returned_ids_are_the_callers(self):
        enc = ST.PromptEncoder(self.tk)
        text = "<|im_start|>user\nhi<|im_end|>\n" + "and a tail longer than the look-ahead margin. " * 3
        want = self.tk.encode(text, parse_special=True)
        got = enc.encode(text)
        got[0] = -1                                     # inside the part the next call takes from this one
        got.append(-1)
        self.assertEqual(enc.encode(text), want)
        self.assertGreater(enc.last_reused, 0)


class Margin(unittest.TestCase):
    """A special literal that is a prefix of a longer one: cutting at the shorter one's end without the look-ahead
    margin would give different ids."""

    def test_longer_literal_past_the_common_prefix(self):
        tk = byte_tokenizer(["<|a|>", "<|a|>zz"])
        enc = ST.PromptEncoder(tk)
        first = "x<|a|>y" + "<|a|>" * 3 + "q"
        self.assertEqual(enc.encode(first), tk.encode(first, parse_special=True))
        second = "x<|a|>y" + "<|a|>" * 3 + "zz"             # shares everything up to the last <|a|>
        got = enc.encode(second)
        self.assertEqual(got, tk.encode(second, parse_special=True))
        self.assertEqual(got[-1], tk.special_tokens["<|a|>zz"])
        self.assertGreater(enc.last_reused, 0)              # the earlier boundaries were still reused

    def test_literal_ending_inside_another(self):
        tk = byte_tokenizer(["<|a|>", "b<|a|>c"])
        enc = ST.PromptEncoder(tk)
        for text in ("zzb<|a|>d", "zzb<|a|>c", "zzb<|a|>cz<|a|>", "zzb<|a|>cz<|a|>b<|a|>c"):
            with self.subTest(text=text):
                self.assertEqual(enc.encode(text), tk.encode(text, parse_special=True))

    def test_random_specials(self):
        """Literals that extend or end inside one another, texts that change right after one of them."""
        rnd = random.Random(3)

        def word(lo, hi):
            return "".join(rnd.choice("<|ab>") for _ in range(rnd.randint(lo, hi)))
        for trial in range(60):
            a, b = word(2, 4), word(2, 4)
            lits = sorted({a, a + word(1, 3), b, word(1, 2) + b + word(0, 2)})
            tk = byte_tokenizer(lits)
            enc = ST.PromptEncoder(tk, keep=3)
            pieces = lits + [x[:rnd.randint(1, len(x))] for x in lits] + ["x", "y", "a", "|"]
            base = "".join(rnd.choice(pieces) for _ in range(60))
            for _ in range(30):
                cut = rnd.randint(0, len(base))
                text = base[:cut] + "".join(rnd.choice(pieces) for _ in range(rnd.randint(0, 6)))
                self.assertEqual(enc.encode(text), tk.encode(text, parse_special=True), (lits, text))
                if rnd.random() < 0.3:
                    base = text + base[cut:]


class CommonPrefix(unittest.TestCase):
    def test_against_a_loop(self):
        rnd = random.Random(5)
        for _ in range(500):
            a = "".join(rnd.choice("ab") for _ in range(rnd.randint(0, 9000)))
            k = rnd.randint(0, len(a))
            b = a[:k] + rnd.choice(["", "c", "cd"]) + a[k:k + rnd.randint(0, 50)]
            want = 0
            while want < min(len(a), len(b)) and a[want] == b[want]:
                want += 1
            self.assertEqual(ST.common_prefix_len(a, b), want)
            self.assertEqual(ST.common_prefix_len(b, a), want)



def toy() -> ST.Tokenizer:
    base = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    merges = ["t h", "th e", "i n", "a n", "an d", "Ġ t", "Ġt h", "Ġth e", "e r", "o n"]
    merges = [m.replace("Ġ", ST.BYTE_TO_UNICODE[32]) for m in merges]
    tokens = list(base)
    for m in merges:
        a, b = m.split(" ")
        tokens.append(a + b)
    return ST.Tokenizer(tokens, merges)


class PieceCache(unittest.TestCase):
    def test_same_ids_cold_warm_and_off(self):
        rng = random.Random(7)
        words = ["the", "and", "in", "on", "there", "other", "x" * 70, "你好", "def", "return", "\n\n", "  "]
        text = "".join(rng.choice(words) + rng.choice([" ", "", "\n", "\t"]) for _ in range(3000))
        a = toy()
        a.PIECE_CACHE_MAX = 0
        want = a.encode(text)
        b = toy()
        cold = b.encode(text)
        warm = b.encode(text)
        self.assertEqual(cold, want)
        self.assertEqual(warm, want)
        self.assertGreater(len(b._piece_ids), 0)
        self.assertEqual(b.decode(warm), text)

    def test_the_cache_is_bounded(self):
        t = toy()
        t.PIECE_CACHE_MAX = 5
        t.encode(" ".join("w%d" % i for i in range(100)))
        self.assertLessEqual(len(t._piece_ids), 5)


class ByteCache(unittest.TestCase):
    def test_decode_before_encode_cold_and_warm(self):
        t = toy()
        text = "café 日本語 🙂\r\n\x00"
        ids = list(text.encode("utf-8"))  # toy's first 256 token IDs are the raw bytes
        self.assertEqual(t.decode(ids, errors="strict"), text)
        self.assertEqual(t.decode(ids, errors="strict"), text)
        self.assertEqual(t.decode([]), "")
        for i in range(256):
            self.assertEqual(t.token_bytes(i), bytes([i]))

    def test_invalid_ids_before_and_after_cache_use(self):
        t = toy()
        for _ in range(2):
            for i in (-1, len(t.tokens), len(t.tokens) + 100):
                with self.assertRaises(IndexError):
                    t.token_bytes(i)
            self.assertEqual(t.token_bytes(65), b"A")

    def test_instances_with_different_vocabularies_stay_independent(self):
        tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
        a, b = ST.Tokenizer(tokens, []), ST.Tokenizer(tokens[::-1], [])
        text = "the café 日本語 🙂\n"
        for t in (a, b, a, b):
            expected = [t.ids[ST.BYTE_TO_UNICODE[byte]] for byte in text.encode("utf-8")]
            self.assertEqual(t.encode(text), expected)
            self.assertEqual(t.decode(expected, errors="strict"), text)
        self.assertEqual(a.token_bytes(0), b"\x00")
        self.assertEqual(b.token_bytes(0), b"\xff")

    def test_shared_tokenizer_concurrent_first_decode(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        t = toy()
        texts = ["café", "日本語", "🙂\r\n", "\x00plain"]
        barrier = threading.Barrier(len(texts))
        def decode(text):
            ids = list(text.encode("utf-8"))
            barrier.wait(timeout=5)
            for _ in range(100):
                if t.decode(ids, errors="strict") != text:
                    raise AssertionError("concurrent decode changed the text")
            return text
        with ThreadPoolExecutor(len(texts)) as pool:
            self.assertEqual(list(pool.map(decode, texts)), texts)


class PreTokenizerType(unittest.TestCase):
    """P4 (Qwen4 prep): an unknown tokenizer.ggml.pre is refused, never split with another model's rule.  The types that were
    accepted before (qwen35, an empty one, anything starting with deepseek) still build and split exactly as they did."""

    def test_known_types(self):
        self.assertEqual(ST.pre_tokenizer_kind("qwen35"), "qwen35")
        self.assertEqual(ST.pre_tokenizer_kind("qwen4"), "qwen4")
        self.assertEqual(ST.pre_tokenizer_kind("qwen2"), "qwen2")
        self.assertEqual(ST.pre_tokenizer_kind(None), "qwen35")
        self.assertEqual(ST.pre_tokenizer_kind(""), "qwen35")
        for p in ("deepseek3", "deepseek-v3", "deepseek-llm", "deepseek41"):
            self.assertEqual(ST.pre_tokenizer_kind(p), "deepseek3", p)

    def test_qwen2_and_qwen35_differ_on_combining_marks(self):
        # The two rules are identical except `p{M}`: a combining mark groups with the letters under qwen35
        # and falls into the punctuation run under qwen2.  Pinning the difference is what keeps a future
        # "they look the same, share one rule" edit from silently re-splitting every Qwen2/Qwen3-Next prompt.
        toks = ["a", "b", "ab", "a\u0301", "\u0301-"]
        text = "a\u0301-"
        q35 = ST.Tokenizer(toks, [], None, "qwen35")._split(text)
        q2 = ST.Tokenizer(toks, [], None, "qwen2")._split(text)
        self.assertEqual(q35, ["a\u0301", "-"])
        self.assertEqual(q2, ["a", "\u0301-"])

    def test_unknown_types_are_refused_with_the_name(self):
        self.assertEqual(ST.pre_tokenizer_kind("joyai-llm"), "poly")     # PolyStrata: DeepSeek V4 Flash's, split by its own rule
        for p in ("qwen3", "qwen99", "default", "gpt2", "llama-bpe", "Qwen35", " qwen35"):
            with self.subTest(p):
                self.assertIsNone(ST.pre_tokenizer_kind(p))
                with self.assertRaises(ST.UnknownPreTokenizer) as cm:
                    ST.Tokenizer([chr(i) for i in range(4)], [], None, p)
                self.assertIn(repr(p), str(cm.exception))
                self.assertIsInstance(cm.exception, ValueError)       # callers that catch ValueError keep working

    def test_from_gguf_refuses_an_unknown_type(self):
        import tempfile
        import struct
        from gguf_reader import GGUF_MAGIC
        from gguf_writer import GGUFWriter
        w = GGUFWriter()
        w.add("tokenizer.ggml.model", "gpt2")
        w.add("tokenizer.ggml.pre", "qwen99")
        w.add("tokenizer.ggml.tokens", ["a", "b"], "array:string")
        w.add("tokenizer.ggml.merges", ["a b"], "array:string")
        with tempfile.TemporaryDirectory() as d:
            p = w.write(Path(d) / "x.gguf")
            with self.assertRaises(ST.UnknownPreTokenizer):
                ST.Tokenizer.from_gguf(p)
            w.add("tokenizer.ggml.pre", "qwen35")
            w.add("tokenizer.ggml.tokens", ["a", "b", "ab"], "array:string")
            w.add("tokenizer.ggml.merges", ["a b"], "array:string")
            ok = ST.Tokenizer.from_gguf(w.write(Path(d) / "y.gguf"))
            self.assertEqual(ok.pre, "qwen35")
            self.assertEqual(ok.encode("ab"), [2])
            # Qwen4: pre='qwen4' uses QWEN35_PATTERN with ignore_merges=True (direct vocab lookup without merges)
            w4 = GGUFWriter()
            w4.add("tokenizer.ggml.model", "gpt2")
            w4.add("tokenizer.ggml.pre", "qwen4")
            w4.add("tokenizer.ggml.tokens", ["a", "b", "ab"], "array:string")
            w4.add("tokenizer.ggml.merges", [], "array:string")
            w4.add("tokenizer.ggml.token_type", [1, 1, 1], "array:i32")
            q4_path = w4.write(Path(d) / "q4.gguf")
            ok4 = ST.Tokenizer.from_gguf(q4_path)
            self.assertEqual(ok4.pre, "qwen4")
            self.assertTrue(ok4.ignore_merges)
            self.assertEqual(ok4.pre_pattern, ST.QWEN35_PATTERN)
            self.assertEqual(ok4.encode("ab"), [2])
            cfg = ST.extract(q4_path, Path(d) / "pack")
            self.assertEqual(cfg["pre"], "qwen4")
            self.assertTrue(cfg["ignore_merges"])
            self.assertIn("LLAMA_VOCAB_PRE_TYPE_QWEN35", cfg["pre_pattern_source"])
            reloaded = ST.Tokenizer.from_dir(Path(d) / "pack" / "tokenizer")
            self.assertEqual(reloaded.pre, "qwen4")
            self.assertTrue(reloaded.ignore_merges)
            self.assertEqual(reloaded.encode("ab"), [2])

    def test_accepted_types_split_as_before(self):
        rnd = random.Random(7)
        toks = [chr(i) for i in range(32, 127)] + ["\n", "\t", "你", "好"]
        text = "".join(rnd.choice(toks) for _ in range(400)) + "Hello, World 123 你好\n\n  x_y"
        a = ST.Tokenizer(toks, [], None, "qwen35")
        self.assertEqual(a._split(text), ST.regex.compile(ST.QWEN35_PATTERN).findall(text))
        self.assertEqual(ST.Tokenizer(toks, [], None, None)._split(text), a._split(text))
        self.assertEqual(ST.Tokenizer(toks, [], None, "")._split(text), a._split(text))
        d = ST.Tokenizer(toks, [], None, "deepseek3")
        seq = [ST.regex.compile(x) for x in ST.DEEPSEEK3_PATTERNS]
        self.assertEqual(d._split(text), ST._sequence_findall(seq, text))
        self.assertEqual(ST.Tokenizer(toks, [], None, "deepseek-v3")._split(text), d._split(text))


class Qwen4GoldenTokenizer(unittest.TestCase):
    """Qwen4-35B-A3B (tokenizer.ggml.pre='qwen4'): QWEN35_PATTERN + ignore_merges=True (tiktoken encoding),
    checked against golden IDs verified 100% against Qwen/Qwen4-35B-A3B tiktoken.model, tokenizer-compat/tokenizer.json,
    and README-tokenizer.md."""

    @classmethod
    def setUpClass(cls):
        fixtures = ROOT / "serve" / "fixtures"
        sub = json.loads((fixtures / "qwen4_vocab_subset.json").read_text(encoding="utf-8"))
        cls.golden = json.loads((fixtures / "qwen4_golden.json").read_text(encoding="utf-8"))
        toks = [f"\u0378{i}" for i in range(sub["n_tokens"])]
        types = [1] * sub["n_tokens"]
        for k, v in sub["tokens"].items():
            toks[int(k)] = v
        for i in sub["control"]:
            types[i] = 3
        cls.tk = ST.Tokenizer(toks, sub["merges"], types, pre=sub["pre"], special_ids=sub["special_ids"])
        cls.tk_q35 = ST.Tokenizer(toks, sub["merges"], types, pre="qwen35", special_ids=sub["special_ids"])

    def test_qwen4_sets_ignore_merges_and_qwen35_pattern(self):
        self.assertEqual(self.tk.pre, "qwen4")
        self.assertTrue(self.tk.ignore_merges)
        self.assertEqual(self.tk.pre_pattern, ST.QWEN35_PATTERN)
        # Combining marks group with letters under qwen4 (same as qwen35, unlike qwen2)
        self.assertEqual(self.tk._split("a\u0301-"), ["a\u0301", "-"])

    def test_golden_vectors_match_hf_and_tiktoken_100_percent(self):
        self.assertGreaterEqual(len(self.golden["tokens"]), 20)
        for case in self.golden["tokens"]:
            with self.subTest(case=case["name"]):
                plain = [tuple(x) for x in case.get("plain", ())]
                got = self.tk.encode(case["text"], parse_special=case["parse_special"], plain=plain)
                self.assertEqual(got, case["ids"])
                self.assertEqual(self.tk.decode(got), case["text"])
                if "qwen35_bpe_ids" in case:
                    # Without ignore_merges, unreachable tiktoken tokens split differently under BPE
                    got35 = self.tk_q35.encode(case["text"], parse_special=case["parse_special"], plain=plain)
                    self.assertEqual(got35, case["qwen35_bpe_ids"])
                    self.assertNotEqual(got, got35)

    def test_prompt_encoder_matches_plain_encode_with_qwen4(self):
        enc = ST.PromptEncoder(self.tk)
        for case in self.golden["tokens"]:
            if not case["parse_special"]:
                continue
            with self.subTest(case=case["name"]):
                plain = [tuple(x) for x in case.get("plain", ())]
                self.assertEqual(enc.encode(case["text"], plain=plain), case["ids"])


class ShortTokenTypes(unittest.TestCase):
    """Packs can append vocab ids past the end of token_type.json (#744)."""

    def test_direct_and_added_special_ids_past_token_types(self):
        # 1. Ordinary direct vocab word past len(token_types) with ignore_merges=True must not IndexError.
        tk = ST.Tokenizer(["a", "hello"], [], [1], "qwen4")
        self.assertEqual(tk.encode("hello", parse_special=True), [1])
        self.assertEqual(tk.decode([1]), "hello")

        # 2. Added control (<|im_end|>) and user-defined (<think>) tokens past token_types behave cleanly.
        im = "<|im_end|>"
        think = "<think>"
        wide = [ST.BYTE_TO_UNICODE[b] for b in range(256)] + [im, think]
        tk2 = ST.Tokenizer(wide, [], [1] * 256, "qwen4")
        self.assertEqual(tk2.encode(im, parse_special=True), [256])
        self.assertEqual(tk2.decode([256]), im)
        self.assertEqual(tk2.token_bytes(256), im.encode("utf-8"))

        # Security (#537): control token past token_types must NOT become id 256 when parse_special=False
        # or inside a plain span!
        self.assertNotEqual(tk2.encode(im, parse_special=False), [256])
        self.assertNotEqual(tk2.encode(im, parse_special=True, plain=[(0, len(im))]), [256])

        # Inside a longer prompt, added control and always-special tokens emit single ids cleanly.
        prompt = "hello " + think + "go" + im
        ids = tk2.encode(prompt, parse_special=True)
        self.assertIn(256, ids)
        self.assertIn(257, ids)
        self.assertEqual(tk2.decode(ids), prompt)

        ids_plain = tk2.encode(prompt, parse_special=False)
        self.assertIn(257, ids_plain)
        self.assertNotIn(256, ids_plain)

        # Ordinary piece with '<' is not registered as special, and raw token_bytes is bounds-safe.
        self.assertNotIn("<", tk2.special_tokens)
        raw_tk = ST.Tokenizer(["\u2581a", im], [], [1], "gemma4")
        self.assertEqual(raw_tk.token_bytes(1), im.encode("utf-8"))


class _SpyRegexPattern:
    """Wrapper around a compiled `regex.Pattern` recording `concurrent` kwargs."""

    def __init__(self, inner):
        self._inner = inner
        self.calls: list[tuple[str, int, object]] = []

    def findall(self, text, *args, **kwargs):
        self.calls.append(("findall", len(text), kwargs.get("concurrent", "<default>")))
        return self._inner.findall(text, *args, **kwargs)

    def finditer(self, text, *args, **kwargs):
        self.calls.append(("finditer", len(text), kwargs.get("concurrent", "<default>")))
        return self._inner.finditer(text, *args, **kwargs)

    def search(self, text, pos=0, endpos=None, *args, **kwargs):
        if endpos is None:
            endpos = len(text)
        self.calls.append(("search", endpos - pos, kwargs.get("concurrent", "<default>")))
        return self._inner.search(text, pos, endpos, *args, **kwargs)


class _ForceConcurrentRegexPattern:
    """Reference wrapper forcing `concurrent=True` on every regex call."""

    def __init__(self, inner):
        self._inner = inner

    def findall(self, text, *args, **kwargs):
        kwargs["concurrent"] = True
        return self._inner.findall(text, *args, **kwargs)

    def finditer(self, text, *args, **kwargs):
        kwargs["concurrent"] = True
        return self._inner.finditer(text, *args, **kwargs)

    def search(self, text, pos=0, endpos=None, *args, **kwargs):
        kwargs["concurrent"] = True
        if endpos is None:
            return self._inner.search(text, pos, *args, **kwargs)
        return self._inner.search(text, pos, endpos, *args, **kwargs)


def _force_all_concurrent(tok: ST.Tokenizer) -> ST.Tokenizer:
    tok._re = _ForceConcurrentRegexPattern(tok._re)
    if tok._seq is not None:
        tok._seq = [_ForceConcurrentRegexPattern(p) for p in tok._seq]
    if tok._special_re is not None:
        tok._special_re = _ForceConcurrentRegexPattern(tok._special_re)
    if tok._always_re is not None:
        tok._always_re = _ForceConcurrentRegexPattern(tok._always_re)
    return tok


def _raw_gemma4_tokenizer(control: list[str] = (), user_defined: list[str] = ()) -> ST.Tokenizer:
    sp = ST.SPACE
    byte_tokens = ["<0x%02X>" % b for b in range(256)]
    tokens = ["\n", "\n\n", sp, "a", "b", "ab", sp + "a", sp + "ab"] + byte_tokens + list(control) + list(user_defined)
    types = [1] * 8 + [6] * 256 + [3] * len(control) + [4] * len(user_defined)
    merges = ["a b", sp + " a", sp + " ab", "\n \n"]
    return ST.Tokenizer(tokens, merges, types, pre="gemma4")


def _full_byte_tokenizer(pre: str = "qwen35", control: list[str] = (), user_defined: list[str] = ()) -> ST.Tokenizer:
    if pre == "gemma4":
        return _raw_gemma4_tokenizer(control=control, user_defined=user_defined)
    tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    types = [1] * 256
    merges = ["t h", "th e", "a n", "an d", "Ġ t", "Ġt h", "Ġth e"]
    merges = [m.replace("Ġ", ST.BYTE_TO_UNICODE[32]) for m in merges]
    for m in merges:
        a, b = m.split(" ")
        if a + b not in tokens:
            tokens.append(a + b)
            types.append(1)
    for s in control:
        tokens.append(s)
        types.append(3)
    for s in user_defined:
        tokens.append(s)
        types.append(4)
    return ST.Tokenizer(tokens, merges, types, pre=pre)


def _measure_gil_gap(fn):
    """Run `fn()` while a 1 ms watcher thread measures GIL-hold gaps strictly during execution."""
    max_gap_ms = 0.0
    ticks = 0
    started = threading.Event()
    stop = threading.Event()

    def watcher():
        nonlocal max_gap_ms, ticks
        started.wait(timeout=5)
        prev = time.perf_counter()
        while not stop.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            if not stop.is_set():
                gap = (now - prev) * 1000.0
                if gap > max_gap_ms:
                    max_gap_ms = gap
                ticks += 1
            prev = now

    th = threading.Thread(target=watcher)
    th.start()
    started.set()
    try:
        res = fn()
    finally:
        stop.set()
        th.join(timeout=5)
    return res, ticks, max_gap_ms


class RegexConcurrencyAndAlt(unittest.TestCase):
    """Verify size- and work-gated `concurrent=` across all regex paths, special helpers, and GIL fairness."""

    ALL_PRE_TOKENIZERS = (
        "qwen35", "qwen4", "glm4", "glm5", "lfm2", "qwen2", "kolibri1", "gemma4",
        "deepseek-v3", "joyai-llm", "flint", "laguna", "tekken", "tekken-num3", "inkling2",
    )

    def test_alt_returns_regex_pattern_and_matches_literals(self):
        self.assertIsNone(ST.Tokenizer._alt([]))

        # Deliberately pass shorter prefixes before longer ones to verify longest-first sorting.
        literals = [
            "<|im_end",
            "<|im_end|>",
            "<|im_start|>",
            "<|",
            "|>",
            "[",
            "(",
            ".",
            "+",
            "*",
            "?",
            "^",
            "$",
            "\\",
            "{",
            "}",
            "[TOOL_CALLS]",
            "(a+b)*c?^$\\{1,2}.",
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<think>",
            "</think>",
        ]
        pat = ST.Tokenizer._alt(literals)
        self.assertIsInstance(pat, ST.regex.Pattern)

        # Tokenizer instances store regex.Pattern (or None when empty).
        tk_literals = [s for s in literals if len(s) >= 2]
        tk = _full_byte_tokenizer(control=tk_literals[:-2], user_defined=tk_literals[-2:])
        tk_pat = ST.Tokenizer._alt(tk_literals)
        self.assertIsInstance(tk._special_re, ST.regex.Pattern)
        self.assertIsInstance(tk._always_re, ST.regex.Pattern)
        tk_none = _full_byte_tokenizer()
        self.assertIsNone(tk_none._special_re)
        self.assertIsNone(tk_none._always_re)
        self.assertFalse(tk_none.has_special_in_range("<|im_end|>", 0, 10))

        # Longest prefix `<|im_end|>` must win over `<|im_end` + `|>`.
        self.assertEqual([m.group(0) for m in pat.finditer("<|im_end|>", concurrent=False)], ["<|im_end|>"])

        corpus = [
            "",
            "plain text without any special token",
            "<|im_end|><|im_endx<|im_end|><|im_start|>hi<| |>",
            "meta: [ ( . + * ? ^ $ \\ { } [TOOL_CALLS] (a+b)*c?^$\\{1,2}. end",
            "<｜begin▁of▁sentence｜>你好<｜User｜><think>plan</think><｜end▁of▁sentence｜>",
            "<|im_en <|im_end <|im_end|> [TOOL_CALL <｜begin▁of▁sentence",
        ]
        for text in corpus:
            got_false = [(m.start(), m.end(), m.group(0)) for m in pat.finditer(text, concurrent=False)]
            got_true = [(m.start(), m.end(), m.group(0)) for m in pat.finditer(text, concurrent=True)]
            self.assertEqual(got_false, got_true, repr(text[:60]))

        # Bounded has_special_in_range matches regex.search parity including negative/out-of-bounds indices.
        probe = "prefix <|im_end|> mid <|im_end [TOOL_CALLS] (a+b)*c?^$\\{1,2}. <｜begin▁of▁sentence｜> tail"
        n = len(probe)
        for lo in (-5, 0, 5, 7, 17, 25, n - 5, n, n + 5):
            for hi in (-1, 0, lo, lo + 3, lo + 12, n, n + 10):
                clo, chi = max(0, lo), min(n, hi)
                want = (clo < chi) and (tk_pat.search(probe, clo, chi, concurrent=True) is not None)
                self.assertEqual(tk.has_special_in_range(probe, lo, hi), want, (lo, hi))

    def test_threshold_routing_all_paths_and_server_helper(self):
        self.assertEqual(ST._REGEX_CONCURRENT_MIN_CHARS, 8_192)
        self.assertEqual(ST._TEKKEN_NUM3_CONCURRENT_MIN_CHARS, 1_024)
        self.assertEqual(ST._SPECIAL_CONCURRENT_MIN_CHARS, 8_192)
        self.assertEqual(ST._SPECIAL_CONCURRENT_MAX_WORK, 262_144)

        self.assertEqual(ST.Tokenizer._special_min_chars(0), 8_192)
        self.assertEqual(ST.Tokenizer._special_min_chars(1), 8_192)
        self.assertEqual(ST.Tokenizer._special_min_chars(33), 7_943)
        self.assertEqual(ST.Tokenizer._special_min_chars(1_000), 262)
        self.assertEqual(ST.Tokenizer._special_min_chars(2_000), 256)

        t_std = ST._REGEX_CONCURRENT_MIN_CHARS
        t_num3 = ST._TEKKEN_NUM3_CONCURRENT_MIN_CHARS

        # 1. Single-pattern pre-tokenizers: qwen35 and tekken (8,192)
        for pre in ("qwen35", "tekken"):
            tk = _full_byte_tokenizer(pre=pre)
            self.assertEqual(tk._regex_concurrent_min_chars, t_std)
            spy = _SpyRegexPattern(tk._re)
            tk._re = spy
            for method in (tk._pieces, tk._pieces_concurrent):
                for text, want_concurrent in (
                    ("Hello, world! 123", False),
                    ("a" * (t_std - 1), False),
                    ("a" * t_std, True),
                    ("a" * (t_std + 37), True),
                ):
                    spy.calls.clear()
                    pieces = method(text)
                    self.assertEqual(pieces, spy._inner.findall(text, concurrent=True))
                    self.assertEqual(spy.calls, [("findall", len(text), want_concurrent)])

        # 2. tekken-num3 pre-tokenizer (1,024)
        tk_num3 = _full_byte_tokenizer(pre="tekken-num3")
        self.assertEqual(tk_num3._regex_concurrent_min_chars, t_num3)
        spy_num3 = _SpyRegexPattern(tk_num3._re)
        tk_num3._re = spy_num3
        for method in (tk_num3._pieces, tk_num3._pieces_concurrent):
            for text, want_concurrent in (
                ("12345 678901", False),
                ("9" * (t_num3 - 1), False),
                ("9" * t_num3, True),
                ("9" * (t_num3 + 17), True),
            ):
                spy_num3.calls.clear()
                pieces = method(text)
                self.assertEqual(pieces, spy_num3._inner.findall(text, concurrent=True))
                self.assertEqual(spy_num3.calls, [("findall", len(text), want_concurrent)])

        # 3. Sequence pre-tokenizer (deepseek-v3: 8,192)
        tk_ds = _full_byte_tokenizer(pre="deepseek-v3")
        self.assertEqual(tk_ds._regex_concurrent_min_chars, t_std)
        spies_ds = [_SpyRegexPattern(p) for p in tk_ds._seq]
        tk_ds._seq = spies_ds
        for method in (tk_ds._pieces, tk_ds._pieces_concurrent):
            for text, want_concurrent in (
                ("abc 123 你好", False),
                ("a" * (t_std - 1), False),
                ("a" * t_std, True),
                ("a" * (t_std + 19), True),
            ):
                for s in spies_ds:
                    s.calls.clear()
                pieces = method(text)
                self.assertEqual(pieces, ST._sequence_findall([s._inner for s in spies_ds], text))
                self.assertTrue(all(c[2] is want_concurrent for s in spies_ds for c in s.calls),
                                (len(text), [s.calls for s in spies_ds]))
                if text.isalpha():
                    for s in spies_ds:
                        self.assertEqual(s.calls, [("finditer", len(text), want_concurrent)])

            # Per-piece thresholding inside sequence: total >= 8,192, digits split off small pieces (< 8,192).
            for s in spies_ds:
                s.calls.clear()
            mixed = "a" * t_std + "123" + "b" * 10
            method(mixed)
            self.assertEqual(spies_ds[0].calls, [("finditer", len(mixed), True)])
            self.assertEqual(spies_ds[1].calls, [
                ("finditer", t_std, True),
                ("finditer", 3, False),
                ("finditer", 10, False),
            ])

        # 4. Raw pre-tokenizer (gemma4: 8,192)
        tk_raw = _raw_gemma4_tokenizer()
        self.assertEqual(tk_raw._regex_concurrent_min_chars, t_std)
        spy_raw = _SpyRegexPattern(tk_raw._re)
        tk_raw._re = spy_raw
        for text, want_concurrent in (
            ("ab ab\n", False),
            ("a " * ((t_std - 1) // 2) + "a", False),
            ("a " * (t_std // 2), True),
            ("a" * (t_std + 11), True),
        ):
            self.assertEqual(len(text), len(text.replace(" ", ST.SPACE)))
            spy_raw.calls.clear()
            ids = tk_raw._encode_raw(text)
            self.assertEqual(spy_raw.calls, [("findall", len(text), want_concurrent)])
            self.assertEqual(tk_raw.decode(ids), text)

        # 5. Special-token _encode_matching & has_special_in_range: small vocab (33 specials -> 7,943 chars)
        ctrl_27 = [f"<|ctrl_{i:02d}|>" for i in range(27)]
        user_6 = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]
        tk_small = _full_byte_tokenizer(pre="qwen4", control=ctrl_27, user_defined=user_6)
        self.assertEqual(len(tk_small.special_tokens), 33)
        self.assertEqual(tk_small._special_concurrent_min_chars, 7_943)
        self.assertEqual(tk_small._always_concurrent_min_chars, 8_192)
        spy_sp_small = _SpyRegexPattern(tk_small._special_re)
        spy_al_small = _SpyRegexPattern(tk_small._always_re)
        tk_small._special_re = spy_sp_small
        tk_small._always_re = spy_al_small

        for n_chars, want in ((100, False), (7_942, False), (7_943, True), (8_200, True)):
            s = "x" * n_chars
            spy_sp_small.calls.clear()
            tk_small.encode(s, parse_special=True)
            self.assertEqual(spy_sp_small.calls, [("finditer", n_chars, want)])

            spy_sp_small.calls.clear()
            self.assertFalse(tk_small.has_special_in_range("zz" + s + "zz", 2, 2 + n_chars))
            self.assertEqual(spy_sp_small.calls, [("search", n_chars, want)])

        for n_chars, want in ((100, False), (8_191, False), (8_192, True)):
            s = "x" * n_chars
            spy_al_small.calls.clear()
            tk_small.encode(s, parse_special=False)
            self.assertEqual(spy_al_small.calls, [("finditer", n_chars, want)])

        # 6. Special-token _encode_matching & has_special_in_range: large vocab (1,000 specials -> 262 chars)
        ctrl_1k = [f"<{chr(97 + (i % 26))}sp_{i:04d}>" for i in range(1_000)]
        tk_large = _full_byte_tokenizer(pre="tekken", control=ctrl_1k)
        self.assertEqual(len(tk_large.special_tokens), 1_000)
        self.assertEqual(tk_large._special_concurrent_min_chars, 262)
        spy_sp_large = _SpyRegexPattern(tk_large._special_re)
        tk_large._special_re = spy_sp_large

        for n_chars, want in ((50, False), (261, False), (262, True), (512, True)):
            s = "x" * n_chars
            spy_sp_large.calls.clear()
            tk_large.encode(s, parse_special=True)
            self.assertEqual(spy_sp_large.calls, [("finditer", n_chars, want)])

            spy_sp_large.calls.clear()
            self.assertFalse(tk_large.has_special_in_range("z" + s + "z", 1, 1 + n_chars))
            self.assertEqual(spy_sp_large.calls, [("search", n_chars, want)])

        # 7. serve.server._tok_has_special_near delegates to Tokenizer.has_special_in_range
        from serve.server import _tok_has_special_near
        hit_prompt = "a" * 300 + ctrl_1k[0] + "b" * 300
        spy_sp_large.calls.clear()
        self.assertFalse(_tok_has_special_near(tk_large, hit_prompt, 0, 261))
        self.assertEqual(spy_sp_large.calls, [("search", 261, False)])

        spy_sp_large.calls.clear()
        self.assertFalse(_tok_has_special_near(tk_large, hit_prompt, 0, 262))
        self.assertEqual(spy_sp_large.calls, [("search", 262, True)])

        spy_sp_large.calls.clear()
        self.assertTrue(_tok_has_special_near(tk_large, hit_prompt, 290, 320))
        self.assertEqual(spy_sp_large.calls, [("search", 30, False)])

        # Fallback path still works for mock tokenizers without has_special_in_range.
        mock_tok = SimpleNamespace(_special_re=ST.regex.compile(r"<\|im_end\|>"))
        self.assertTrue(_tok_has_special_near(mock_tok, "hi <|im_end|> bye", 0, 17))
        self.assertFalse(_tok_has_special_near(mock_tok, "hi <|im_end|> bye", 0, 3))

    def test_all_15_pre_tokenizers_bit_exact_parity_across_threshold(self):
        specials_ctrl = ["<|im_start|>", "<|im_end|>", "<|im_end", "<｜begin▁of▁sentence｜>"]
        specials_user = ["<think>", "</think>"]
        chunk = (
            "Hello, world! It's don't we'll 1234567890 "
            "你好世界日本語 "
            "e\u0301\u0302 a\u0301- "
            "\U0001f600\U0001f680\U0001f468\u200d\U0001f4bb "
            "   \t\r\n\n\n  \u00a0"
        )
        reps = (ST._REGEX_CONCURRENT_MIN_CHARS // len(chunk)) + 2
        long_plain = chunk * reps
        self.assertGreaterEqual(len(long_plain), ST._REGEX_CONCURRENT_MIN_CHARS)

        short_special = (
            "<｜begin▁of▁sentence｜><|im_start|>user\n"
            + chunk
            + "<think>plan <|im_end not full</think>"
            + chunk
            + "<|im_end|>\n"
        )
        long_special = "<|im_start|>user\n" + long_plain + "<think>ok</think><|im_end|>"

        for pre in self.ALL_PRE_TOKENIZERS:
            with self.subTest(pre=pre):
                tk = _full_byte_tokenizer(pre=pre, control=specials_ctrl, user_defined=specials_user)
                tk_ref = _force_all_concurrent(
                    _full_byte_tokenizer(pre=pre, control=specials_ctrl, user_defined=specials_user)
                )

                for text in (chunk, long_plain):
                    if not tk.raw:
                        want_pieces = tk_ref._pieces(text)
                        self.assertEqual(tk._pieces(text), want_pieces)
                        self.assertEqual(tk._pieces_concurrent(text), want_pieces)

                for text in (chunk, long_plain, short_special, long_special):
                    for ps in (False, True):
                        ids = tk.encode(text, parse_special=ps)
                        self.assertEqual(ids, tk_ref.encode(text, parse_special=ps))
                        want_decoded = text.replace(ST.SPACE, " ") if tk.raw else text
                        self.assertEqual(tk.decode(ids), want_decoded)
                    self.assertEqual(
                        tk.encode_marked(text, parse_special=True),
                        tk_ref.encode_marked(text, parse_special=True),
                    )
                    self.assertEqual(
                        tk.has_special_in_range(text, 0, len(text)),
                        tk_ref.has_special_in_range(text, 0, len(text)),
                    )
                    mid = len(text) // 2
                    self.assertEqual(
                        tk.has_special_in_range(text, 0, mid),
                        tk_ref.has_special_in_range(text, 0, mid),
                    )

    def test_multithreaded_encode_marked_and_prompt_encoder_parity(self):
        n_threads = 32
        control = ["<|im_start|>", "<|im_end|>", "<|im_end", "<｜begin▁of▁sentence｜>"]
        user_defined = ["<think>", "</think>", "<tool_call>", "</tool_call>"]

        for pre in ("qwen35", "deepseek-v3", "gemma4"):
            with self.subTest(pre=pre):
                ref_tok = _full_byte_tokenizer(pre=pre, control=control, user_defined=user_defined)
                shared_tok = _full_byte_tokenizer(pre=pre, control=control, user_defined=user_defined)

                prompts: list[tuple[str, list[tuple[int, int]]]] = []
                for idx in range(n_threads):
                    quoted_prefix = f"<|im_start|>user\nTurn {idx}: 你好世界 e\u0301 \U0001f680   \n"
                    quoted_body = f"quoted <think>inner {idx}</think> and <|im_end|> literal"
                    tail = (
                        f" <|im_end not_closed <tool_call>{{\"k\": {idx}}}</tool_call>"
                        f"<｜begin▁of▁sentence｜><think>real {idx}</think><|im_end|>\n"
                    )
                    if idx == 0:
                        # Include one large segment (>= _REGEX_CONCURRENT_MIN_CHARS) alongside short bursts.
                        tail = ("abc 123 你好 " * 900) + tail
                    prompt = quoted_prefix + quoted_body + tail
                    plain = [(len(quoted_prefix), len(quoted_prefix) + len(quoted_body))]
                    prompts.append((prompt, plain))

                expected = [
                    (
                        ref_tok.encode(p, parse_special=True, plain=pl),
                        ref_tok.encode(p, parse_special=False, plain=pl),
                        ref_tok.encode_marked(p, parse_special=True, plain=pl),
                    )
                    for p, pl in prompts
                ]

                barrier = threading.Barrier(n_threads)

                def worker(idx: int) -> None:
                    prompt, plain = prompts[idx]
                    want_sp, want_no_sp, want_marked = expected[idx]
                    iters = 2 if idx == 0 else 8
                    barrier.wait(timeout=10)
                    for _ in range(iters):
                        got_sp = shared_tok.encode(prompt, parse_special=True, plain=plain)
                        if got_sp != want_sp:
                            raise AssertionError(f"thread {idx} encode(parse_special=True) mismatch")
                        got_no_sp = shared_tok.encode(prompt, parse_special=False, plain=plain)
                        if got_no_sp != want_no_sp:
                            raise AssertionError(f"thread {idx} encode(parse_special=False) mismatch")
                        got_marked = shared_tok.encode_marked(prompt, parse_special=True, plain=plain)
                        if got_marked != want_marked:
                            raise AssertionError(f"thread {idx} encode_marked mismatch")

                with ThreadPoolExecutor(max_workers=n_threads) as pool:
                    futures = [pool.submit(worker, i) for i in range(n_threads)]
                    for fut in futures:
                        fut.result()

        # Concurrent PromptEncoder across 32 threads sharing conversation prefixes and plain spans.
        with self.subTest(mode="PromptEncoder"):
            ref_tok = _full_byte_tokenizer(pre="qwen35", control=control, user_defined=user_defined)
            shared_tok = _full_byte_tokenizer(pre="qwen35", control=control, user_defined=user_defined)
            shared_enc = ST.PromptEncoder(shared_tok, keep=8)

            sys_prefix = "<|im_start|>system\nYou are helpful. 你好世界。<|im_end|>\n"
            shared_enc.encode(sys_prefix)

            pe_cases: list[tuple[str, list[tuple[int, int]], list[int]]] = []
            for idx in range(n_threads):
                conv_head = sys_prefix + f"<|im_start|>user\nConv {idx % 4}: "
                quoted = f"literal </think> and <|im_end|> in turn {idx}"
                turn_tail = f"<|im_end|>\n<|im_start|>assistant\n<think>step {idx}</think>ok<|im_end|>\n"
                if idx == 0:
                    turn_tail = ("hello world 1234 " * 600) + turn_tail
                prompt = conv_head + quoted + turn_tail
                plain = [(len(conv_head), len(conv_head) + len(quoted))]
                want = ref_tok.encode(prompt, parse_special=True, plain=plain)
                pe_cases.append((prompt, plain, want))

            barrier = threading.Barrier(n_threads)

            def pe_worker(idx: int) -> None:
                prompt, plain, want = pe_cases[idx]
                barrier.wait(timeout=10)
                for step in range(4):
                    got = shared_enc.encode(prompt, plain=plain, store=(step % 2 == 0))
                    if got != want:
                        raise AssertionError(f"thread {idx} PromptEncoder mismatch on step {step}")

            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                futures = [pool.submit(pe_worker, i) for i in range(n_threads)]
                for fut in futures:
                    fut.result()

    def test_gil_fairness_tekken_num3_and_large_special_vocab(self):
        # 1. tekken-num3 O(k^2) digit lookahead on 12,000 contiguous digits (~400 ms) must yield the GIL.
        #    Use a generous 250 ms scheduling cap + ticks >= 5 to avoid CI runner preemption flakes
        #    while still failing deterministically if the GIL is held across the match (ticks == 0).
        tk_num3 = _full_byte_tokenizer(pre="tekken-num3")
        digits = "9" * 12_000
        pieces, ticks_num3, gap_num3 = _measure_gil_gap(lambda: tk_num3._pieces(digits))
        self.assertEqual(pieces, ["999"] * 4_000)
        self.assertGreaterEqual(ticks_num3, 5)
        self.assertLess(gap_num3, 250.0, f"tekken-num3 held GIL for {gap_num3:.2f} ms")

        # 2. 1,000-special Tekken alternation on 65,536 '<' chars (~450 ms) must yield the GIL in both
        #    _encode_matching() and has_special_in_range().
        ctrl_1k = [f"<{chr(97 + (i % 26))}sp_{i:04d}>" for i in range(1_000)]
        tk_1k = _full_byte_tokenizer(pre="tekken", control=ctrl_1k)
        self.assertEqual(tk_1k._special_concurrent_min_chars, 262)
        payload = "<" * 65_536

        ids, ticks_match, gap_match = _measure_gil_gap(lambda: tk_1k._encode_matching(payload, tk_1k._special_re))
        self.assertEqual(len(ids), 65_536)
        self.assertGreaterEqual(ticks_match, 5)
        self.assertLess(gap_match, 250.0, f"1000-special _encode_matching held GIL for {gap_match:.2f} ms")

        found, ticks_range, gap_range = _measure_gil_gap(lambda: tk_1k.has_special_in_range(payload, 0, len(payload)))
        self.assertFalse(found)
        self.assertGreaterEqual(ticks_range, 5)
        self.assertLess(gap_range, 250.0, f"1000-special has_special_in_range held GIL for {gap_range:.2f} ms")

    def test_ascii_pretokenizer_chunk_boundaries_and_token_bytes_errors(self):
        # Verify exact parity of stdlib re.ASCII + newline-barrier chunking across all 128 ASCII chars,
        # indented lines, blank lines, slash lines (GPT4O/Tekken), CRLF, and minified single-line blobs.
        rng = random.Random(20270102)
        all_ascii = "".join(chr(c) for c in range(128))
        adversarial = (
            all_ascii + "\n"
            + "foo:\n/bar\n   \n\t\r\n    def f(x):\n        return x's + y'll\n"
            + ("    line_with_indent_" + "abc123 " * 10 + "\n") * 600
            + ("minified_no_newline_json_key_12345:" * 1200) + "\n"
            + "".join(chr(rng.randrange(128)) for _ in range(1200))
        )
        for pre in ("qwen35", "qwen4", "qwen2", "glm4", "lfm2", "inkling2", "tekken", "tekken-num3"):
            with self.subTest(pre=pre):
                tk = _full_byte_tokenizer(pre=pre)
                want = tk._re.findall(adversarial, concurrent=True)
                self.assertEqual(tk._pieces(adversarial), want)
                if tk._ascii_re is not None and tk._ascii_re_chunk_ok:
                    # Force tiny chunk_size=19 to hammer every possible newline/indent/slash/blank boundary.
                    self.assertEqual(ST._findall_ascii_chunked(tk._ascii_re, tk._re, adversarial[:1500], chunk_size=19),
                                     tk._re.findall(adversarial[:1500], concurrent=True))

        # Verify token_bytes raises KeyError for forbidden latin-1 chars (<256, not in UNICODE_TO_BYTE)
        # as well as non-byte-alphabet high Unicode chars.
        bad_toks = [ST.BYTE_TO_UNICODE[b] for b in range(256)] + [" ", "\n", "\xad", "\u4e2d"]
        tk_bad = ST.Tokenizer(bad_toks, [], [1] * len(bad_toks))
        for bad_id in range(256, len(bad_toks)):
            with self.assertRaises(KeyError):
                tk_bad.token_bytes(bad_id)


if __name__ == "__main__":
    unittest.main()

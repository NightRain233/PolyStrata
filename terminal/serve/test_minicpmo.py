"""Unit tests for MiniCPM-o 5.5 modular server support, Canvas M-RoPE, SP3D wire, and Vision grid= parsing."""
from __future__ import annotations

import base64
import collections
from fractions import Fraction
import io
from pathlib import Path
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages  # noqa: E402
from serve.server import Service, StrataEngine, make_handler  # noqa: E402
from serve.server_parts.minicpmo import (  # noqa: E402
    MINICPMO_ALT_IMAGE_SENTINEL,
    MINICPMO_IMAGE_SENTINEL,
    MINICPMO_IMAGE_SENTINELS,
    MINICPMO_SAMPLING,
    Pos3dSpan,
    decode_sp3d,
    encode_sp3d,
    expand_minicpmo_prompt,
    is_minicpmo_model,
    minicpmo_literal_tags,
    pack_pos3d_spec,
    read_sve1_records,
    refresh_minicpmo_state,
    resolve_engine_arch,
    resolve_minicpmo_pad_id,
)
from serve.server_parts.vision_engine import Vision  # noqa: E402
from serve.server_parts.vision_shm import VisionShmEntry  # noqa: E402


class FakeMiniCpmoTokenizer:
    """Deterministic lightweight tokenizer supporting MiniCPM-o special tokens and literal plain spans."""

    SPECIALS = {
        "<|im_start|>": 1000,
        "<|im_end|>": 1001,
        "<|endoftext|>": 1002,
        "<image>": 1010,
        "</image>": 1011,
        "<slice>": 1012,
        "</slice>": 1013,
        "<image_id>": 1014,
        "</image_id>": 1015,
        "<|image_pad|>": 1016,
        "<unk>": 1017,
    }

    def __init__(self, *, has_image_pad: bool = True, has_image_id: bool = True):
        self.specials = dict(self.SPECIALS)
        if not has_image_pad:
            self.specials.pop("<|image_pad|>", None)
        if not has_image_id:
            self.specials.pop("<image_id>", None)
            self.specials.pop("</image_id>", None)
        self.control_tokens = tuple(self.specials.keys())
        self.special_ids = {"tokenizer.ggml.eos_token_id": 1001, "tokenizer.ggml.unknown_token_id": 1017}
        self._sorted_specials = sorted(self.specials.keys(), key=len, reverse=True)
        self.pre = "qwen2"

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        for ch in text:
            if ch == "\n":
                out.append(198)
            else:
                out.append(ord(ch))
        return out

    def encode(self, text: str, parse_special: bool = True, plain=()) -> list[int]:
        if not text:
            return []
        if not parse_special:
            return self._encode_plain(text)
        if plain:
            out: list[int] = []
            cur = 0
            for s, e in sorted(plain):
                if s > cur:
                    out.extend(self.encode(text[cur:s], parse_special=True))
                if e > s:
                    out.extend(self._encode_plain(text[s:e]))
                cur = e
            if cur < len(text):
                out.extend(self.encode(text[cur:], parse_special=True))
            return out
        out = []
        i = 0
        while i < len(text):
            matched = None
            for sp in self._sorted_specials:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                out.append(self.specials[matched])
                i += len(matched)
            else:
                ch = text[i]
                out.append(198 if ch == "\n" else ord(ch))
                i += 1
        return out

    def decode(self, ids) -> str:
        rev = {v: k for k, v in self.specials.items()}
        parts = []
        for tid in ids:
            if tid in rev:
                parts.append(rev[tid])
            elif tid == 198:
                parts.append("\n")
            else:
                parts.append(chr(tid))
        return "".join(parts)


def _write_sve1_file(path: Path, records: list[tuple[int, int, int]], n_embd: int = 8) -> Path:
    with open(path, "wb") as f:
        for n, nx, ny in records:
            assert nx * ny == n
            f.write(struct.pack("<5i", 0x31455653, n, nx, ny, n_embd))
            f.write(b"\x00" * (n * n_embd * 4))
    return path


def _pos3d_turn_of(spans: list[Pos3dSpan], row: int) -> tuple[int, int, int]:
    """Reference mirror of C++ Pos3dMap::turn_of for full-sequence verification."""
    prev = None
    for sp in spans:
        if row < sp.at:
            break
        prev = sp
    if prev is None:
        return (row, row, row)
    if row < prev.at + prev.n:
        off = (row - prev.at) * 3
        return (prev.thw[off], prev.thw[off + 1], prev.thw[off + 2])
    p = prev.after_pos + (row - (prev.at + prev.n))
    return (p, p, p)


class TestMiniCpmoDetection(unittest.TestCase):
    def test_detects_minicpmo_and_rejects_other_families(self):
        omni_tpl = "{% for c in m.content %}{% if c.type == 'image' %}(<image>./</image>){% endif %}{% endfor %}<|tts_bos|>"
        audio_tpl = "(<image>./</image>)<audio>./</audio>"
        minicpmv_tpl = "(<image>./</image>)"
        qwen36_tpl = "<|vision_start|><|image_pad|><|vision_end|>"

        self.assertTrue(is_minicpmo_model("qwen35moe", "MiniCPM-o-5_5", qwen36_tpl))
        self.assertTrue(is_minicpmo_model("qwen35moe", "minicpm-o 5.5 Q4_K_M", ""))
        self.assertTrue(is_minicpmo_model("qwen35moe", "LCO-MiniCPM-o-5_5-mix_q3gud_im", qwen36_tpl))
        self.assertTrue(is_minicpmo_model("qwen35moe", "custom-model", omni_tpl))
        self.assertTrue(is_minicpmo_model("qwen35moe", "custom-model", audio_tpl))
        self.assertTrue(is_minicpmo_model("qwen35moe", "custom-name", f"{MINICPMO_ALT_IMAGE_SENTINEL}<|tts_bos|>"))
        self.assertTrue(is_minicpmo_model("qwen35moe", "custom-name", f"{MINICPMO_ALT_IMAGE_SENTINEL}<audio>./</audio>"))

        # Must NOT match Qwen3.5-VL / Qwen3.6, MiniCPM-V 4.7, Qwen4, Muse-Glimmer
        self.assertFalse(is_minicpmo_model("qwen35moe", "Qwen3.6-35B-A3B", qwen36_tpl))
        self.assertFalse(is_minicpmo_model("qwen35moe", "Qwen3.5-VL-35B", qwen36_tpl))
        self.assertFalse(is_minicpmo_model("qwen35moe", "MiniCPM-V-4_7", minicpmv_tpl))
        self.assertFalse(is_minicpmo_model("qwen4exp", "MiniCPM-o-5_5", omni_tpl))
        self.assertFalse(is_minicpmo_model("qwen4exp", "LCO-MiniCPM-o-5_5-mix_q3gud_im", f"{MINICPMO_ALT_IMAGE_SENTINEL}<|tts_bos|>"))
        self.assertFalse(is_minicpmo_model("muse-glimmer", "MiniCPM-o-5_5", omni_tpl))

        # Unset arch (--lazy startup): requires BOTH MiniCPM-o name AND omni template markers
        self.assertTrue(is_minicpmo_model(None, "MiniCPM-o-5_5", omni_tpl))
        self.assertTrue(is_minicpmo_model("", "minicpm-o 5.5", audio_tpl))
        self.assertTrue(is_minicpmo_model(None, "LCO-MiniCPM-o-5_5-mix_q3gud_im", f"{MINICPMO_ALT_IMAGE_SENTINEL}<|tts_bos|>"))
        self.assertFalse(is_minicpmo_model(None, "LCO-MiniCPM-o-5_5-mix_q3gud_im", qwen36_tpl))
        self.assertFalse(is_minicpmo_model(None, "MiniCPM-o-5_5", ""))
        self.assertFalse(is_minicpmo_model(None, "MiniCPM-o-5_5", minicpmv_tpl))
        self.assertFalse(is_minicpmo_model(None, "custom-model", omni_tpl))
        self.assertFalse(is_minicpmo_model(None, "MiniCPM-V-4_7", minicpmv_tpl))

    def test_resolve_arch_and_refresh_state_lazy_replica_and_split(self):
        omni_tpl = "(<image>./</image>)<|tts_bos|>"
        tok = FakeMiniCpmoTokenizer(has_image_pad=False)
        tok.control_tokens = ("<|im_start|>", "<|im_end|>")

        # 1. --lazy start with empty engine info and MiniCPM-o name + omni template
        lazy_eng = SimpleNamespace(arch=None, info={})
        svc_lazy = SimpleNamespace(
            model_arch=None, engine=lazy_eng, model="MiniCPM-o-5_5",
            template=SimpleNamespace(source=omni_tpl), tok=tok, literals={}, minicpmo=False,
        )
        self.assertIsNone(resolve_engine_arch(svc_lazy))
        self.assertTrue(refresh_minicpmo_state(svc_lazy))
        self.assertTrue(svc_lazy.minicpmo)
        self.assertIn("<unk>", svc_lazy.literals)
        self.assertIn("<image>", svc_lazy.literals)

        # 2. Delayed engine.info["arch"] arrival flips custom-named omni model False -> True
        delayed_eng = SimpleNamespace(arch=None, info={})
        svc_delayed = SimpleNamespace(
            model_arch=None, engine=delayed_eng, model="custom-omni",
            template=SimpleNamespace(source=omni_tpl), tok=tok, literals={}, minicpmo=False,
        )
        self.assertFalse(refresh_minicpmo_state(svc_delayed))
        delayed_eng.info["arch"] = "qwen35moe"
        self.assertEqual(resolve_engine_arch(svc_delayed), "qwen35moe")
        self.assertTrue(refresh_minicpmo_state(svc_delayed))
        self.assertTrue(svc_delayed.minicpmo)
        self.assertIn("<unk>", svc_delayed.literals)

        # 3. ReplicaPool-style wrapper (engine.engines[0].info["arch"])
        replica_eng = SimpleNamespace(
            arch=None, info={},
            engines=[SimpleNamespace(arch=None, info={"arch": "qwen35moe"})],
        )
        svc_rep = SimpleNamespace(
            model_arch=None, engine=replica_eng, model="custom-omni",
            template=SimpleNamespace(source=omni_tpl), tok=tok, literals={}, minicpmo=False,
        )
        self.assertEqual(resolve_engine_arch(svc_rep), "qwen35moe")
        self.assertTrue(refresh_minicpmo_state(svc_rep))

        # 4. SplitEngine-style wrapper (engine.decode.arch)
        split_eng = SimpleNamespace(
            arch=None, info={},
            decode=SimpleNamespace(arch="qwen35moe", info={}),
        )
        svc_split = SimpleNamespace(
            model_arch=None, engine=split_eng, model="custom-omni",
            template=SimpleNamespace(source=omni_tpl), tok=tok, literals={}, minicpmo=False,
        )
        self.assertEqual(resolve_engine_arch(svc_split), "qwen35moe")
        self.assertTrue(refresh_minicpmo_state(svc_split))

        # 5. Explicit non-qwen35moe arch is always rejected even with MiniCPM-o name + omni template
        wrong_eng = SimpleNamespace(arch=None, info={"arch": "qwen4exp"})
        svc_wrong = SimpleNamespace(
            model_arch=None, engine=wrong_eng, model="MiniCPM-o-5_5",
            template=SimpleNamespace(source=omni_tpl), tok=tok, literals={}, minicpmo=False,
        )
        self.assertEqual(resolve_engine_arch(svc_wrong), "qwen4exp")
        self.assertFalse(refresh_minicpmo_state(svc_wrong))
        self.assertFalse(svc_wrong.minicpmo)

    def test_pad_id_prefers_image_pad_then_unk(self):
        tok_both = FakeMiniCpmoTokenizer(has_image_pad=True)
        self.assertEqual(resolve_minicpmo_pad_id(tok_both), 1016)
        tok_unk_only = FakeMiniCpmoTokenizer(has_image_pad=False)
        self.assertEqual(resolve_minicpmo_pad_id(tok_unk_only), 1017)


class TestMiniCpmoExpansionAndCanvasMrope(unittest.TestCase):
    def test_unsliced_single_image_canvas_mrope_golden(self):
        tok = FakeMiniCpmoTokenizer()
        pad_id = resolve_minicpmo_pad_id(tok)
        with tempfile.TemporaryDirectory() as td:
            sve = _write_sve1_file(Path(td) / "img0.sve", [(6, 3, 2)])  # w=3, h=2
            self.assertEqual(read_sve1_records(sve), [(6, 3, 2)])

            prompt = f"Hi ({'<image>./</image>'}) bye"
            res = expand_minicpmo_prompt(prompt, tok, [sve], [(0, 0)], pad_id, use_image_id=True)

            # Prefix: "Hi " (3 toks) + <image_id> + "0" + </image_id> (3 toks) => group_start = 6
            self.assertEqual(res.ids[:6], [ord("H"), ord("i"), ord(" "), 1014, ord("0"), 1015])
            # Span: <image> + 6 pads + </image> = 8 tokens at [6, 14)
            self.assertEqual(res.ids[6:14], [1010] + [pad_id] * 6 + [1011])
            # Tail: " bye" (4 toks) at [14, 18)
            self.assertEqual(res.ids[14:], [ord(" "), ord("b"), ord("y"), ord("e")])
            self.assertEqual(res.image_spans, [(7, 6)])

            self.assertEqual(len(res.pos3d_spans), 1)
            sp = res.pos3d_spans[0]
            base = 6
            self.assertEqual(sp.at, base)
            self.assertEqual(sp.n, 8)
            # canvas_h=2, canvas_w=3 => after_pos = 6 + max(2, 3) + 1 = 10
            self.assertEqual(sp.after_pos, 10)
            expected_thw = (
                base, base - 1, base - 1,      # <image> halo
                base, base + 0, base + 0,      # (0, 0)
                base, base + 0, base + 1,      # (0, 1)
                base, base + 0, base + 2,      # (0, 2)
                base, base + 1, base + 0,      # (1, 0)
                base, base + 1, base + 1,      # (1, 1)
                base, base + 1, base + 2,      # (1, 2)
                base, base + 2, base + 3,      # </image> halo
            )
            self.assertEqual(sp.thw, expected_thw)

            # Post-image text continuity: row 14 -> 10, row 15 -> 11, row 17 -> 13
            self.assertEqual(_pos3d_turn_of(res.pos3d_spans, 5), (5, 5, 5))
            self.assertEqual(_pos3d_turn_of(res.pos3d_spans, 6), (6, 5, 5))
            self.assertEqual(_pos3d_turn_of(res.pos3d_spans, 14), (10, 10, 10))
            self.assertEqual(_pos3d_turn_of(res.pos3d_spans, 17), (13, 13, 13))

    def test_sliced_2x3_canvas_mrope_golden(self):
        tok = FakeMiniCpmoTokenizer()
        pad_id = resolve_minicpmo_pad_id(tok)
        # grid_x = 3 cols, grid_y = 2 rows; each slice is sw=2, sh=2 (4 tokens) => canvas_h=4, canvas_w=6
        # thumbnail is tw=3, th=2 (6 tokens) -> h_coords=[0, 3], w_coords=[round(0), round(5/2)=2, round(5)=5] = [0, 2, 5]
        recs = [(6, 3, 2)] + [(4, 2, 2)] * 6
        with tempfile.TemporaryDirectory() as td:
            sve = _write_sve1_file(Path(td) / "sliced2x3.sve", recs)
            self.assertEqual(read_sve1_records(sve), recs)
            res = expand_minicpmo_prompt(
                f"AB{MINICPMO_IMAGE_SENTINEL}CD", tok, [sve], [(3, 2)], pad_id, use_image_id=False,
            )
            # "AB" -> base=2
            # Layout: <image>(1) + thumb(6) + </image>(1)
            #         + row0: 3 * (<slice>+4+</slice> = 6) = 18
            #         + \n(1)
            #         + row1: 3 * 6 = 18
            # Total span = 45 tokens at [2, 47)
            self.assertEqual(len(res.pos3d_spans), 1)
            sp = res.pos3d_spans[0]
            base = 2
            self.assertEqual((sp.at, sp.n, sp.after_pos), (2, 45, base + max(4, 6) + 1))

            # Verify half-to-even linspace on thumbnail: h=[0,3], w=[0,2,5]
            h_lin = [int(round(Fraction(3 * i, 1))) for i in range(2)]
            w_lin = [int(round(Fraction(5 * i, 2))) for i in range(3)]
            self.assertEqual((h_lin, w_lin), ([0, 3], [0, 2, 5]))

            expected: list[tuple[int, int, int]] = [(base, base - 1, base - 1)]  # <image>
            for r in range(2):
                for c in range(3):
                    expected.append((base, base + h_lin[r], base + w_lin[c]))
            expected.append((base, base + 4, base + 6))  # </image>
            for gr in range(2):
                for gc in range(3):
                    hoff, woff = gr * 2, gc * 2
                    expected.append((base, base + hoff, base + woff))  # <slice>
                    for sr in range(2):
                        for sc in range(2):
                            expected.append((base, base + hoff + sr, base + woff + sc))
                    expected.append((base, base + hoff + 1, base + woff + 1))  # </slice>
                if gr == 0:
                    expected.append((base, base + (gr + 1) * 2 - 1, base + 3 * 2))  # inter-row \n

            flat_expected = tuple(v for trip in expected for v in trip)
            self.assertEqual(sp.thw, flat_expected)
            # Check inter-row \n token is literally token 198 at index 2 + 8 + 18 = 28
            self.assertEqual(res.ids[28], 198)
            self.assertEqual(_pos3d_turn_of(res.pos3d_spans, 28), (base, base + 1, base + 6))
            # Check post-image text "CD" at rows 47, 48 -> 1D pos 9, 10
            self.assertEqual(res.ids[47:], [ord("C"), ord("D")])
            self.assertEqual(_pos3d_turn_of(res.pos3d_spans, 47), (9, 9, 9))
            self.assertEqual(_pos3d_turn_of(res.pos3d_spans, 48), (10, 10, 10))
            # image_spans: 1 tuple per image covering from thumb_at (3) through end of last slice pads (46)
            self.assertEqual(len(res.image_spans), 1)
            self.assertEqual(res.image_spans, [(3, 43)])
            self.assertEqual(res.ids[45], pad_id)
            self.assertEqual(res.ids[46], 1013)

    def test_sliced_2x2_and_3x2_token_shapes(self):
        tok = FakeMiniCpmoTokenizer()
        pad_id = resolve_minicpmo_pad_id(tok)
        for gx, gy in ((2, 2), (3, 2), (2, 3)):
            recs = [(4, 2, 2)] + [(4, 2, 2)] * (gx * gy)
            res = expand_minicpmo_prompt(
                f"X{MINICPMO_IMAGE_SENTINEL}Y", tok, [recs], [(gx, gy)], pad_id, use_image_id=False,
            )
            # Expected span: 1 + 4 + 1 + gy * gx * 6 + (gy - 1)
            want_n = 6 + gy * gx * 6 + (gy - 1)
            self.assertEqual(res.pos3d_spans[0].n, want_n)
            self.assertEqual(res.ids.count(1012), gx * gy)  # <slice>
            self.assertEqual(res.ids.count(1013), gx * gy)  # </slice>
            self.assertEqual(res.ids.count(198), gy - 1)    # inter-row \n

    def test_tightly_adjacent_two_frame_video_halo_buffer(self):
        tok = FakeMiniCpmoTokenizer()
        pad_id = resolve_minicpmo_pad_id(tok)
        recs0 = [(4, 2, 2)]  # canvas 2x2
        recs1 = [(4, 2, 2)]  # canvas 2x2

        # Case 1: tightly adjacent with \n gap (structural-only gap) -> +1 buffer before frame 1 base!
        res_nl = expand_minicpmo_prompt(
            f"A{MINICPMO_IMAGE_SENTINEL}\n{MINICPMO_IMAGE_SENTINEL}Z",
            tok, [recs0, recs1], [(0, 0), (0, 0)], pad_id, use_image_id=False,
        )
        sp0, sp1 = res_nl.pos3d_spans
        # Frame 0: at=1, n=6 ([1,7)), base0=1, canvas=2x2 => after_pos0 = 1 + 2 + 1 = 4
        self.assertEqual((sp0.at, sp0.n, sp0.after_pos), (1, 6, 4))
        # Row 7 is '\n' gap token -> 1D pos = 4
        self.assertEqual(res_nl.ids[7], 198)
        self.assertEqual(_pos3d_turn_of(res_nl.pos3d_spans, 7), (4, 4, 4))
        # Frame 1 starts at row 8; gap len=1 + 1 buffer => base1 = 4 + 1 + 1 = 6, halo_lo1 = 5 (> 4!)
        self.assertEqual((sp1.at, sp1.n, sp1.after_pos), (8, 6, 6 + 2 + 1))
        self.assertEqual(_pos3d_turn_of(res_nl.pos3d_spans, 8), (6, 5, 5))
        # Trailing 'Z' at row 14 -> after_pos1 = 9
        self.assertEqual(_pos3d_turn_of(res_nl.pos3d_spans, 14), (9, 9, 9))

        # Case 2: empty gap between adjacent frames -> no extra +1 buffer (matches official mrope_canvas.py)
        res_empty = expand_minicpmo_prompt(
            f"A{MINICPMO_IMAGE_SENTINEL}{MINICPMO_IMAGE_SENTINEL}Z",
            tok, [recs0, recs1], [(0, 0), (0, 0)], pad_id, use_image_id=False,
        )
        ep0, ep1 = res_empty.pos3d_spans
        self.assertEqual(ep0.after_pos, 4)
        self.assertEqual(ep1.at, 7)
        # base1 = ep0.after_pos = 4, halo_lo1 = 3, after_pos1 = 4 + 2 + 1 = 7
        self.assertEqual(_pos3d_turn_of(res_empty.pos3d_spans, 7), (4, 3, 3))
        self.assertEqual(ep1.after_pos, 7)

        # Case 3: non-adjacent gap (text or <image_id>1</image_id> between frames) -> NO extra +1 buffer
        res_text = expand_minicpmo_prompt(
            f"A{MINICPMO_IMAGE_SENTINEL}B{MINICPMO_IMAGE_SENTINEL}Z",
            tok, [recs0, recs1], [(0, 0), (0, 0)], pad_id, use_image_id=False,
        )
        tp0, tp1 = res_text.pos3d_spans
        # Gap 'B' at row 7 gets 1D pos 4; non-structural gap => base1 = 4 + 1 = 5, halo_lo1 = 4
        self.assertEqual(_pos3d_turn_of(res_text.pos3d_spans, 7), (4, 4, 4))
        self.assertEqual(_pos3d_turn_of(res_text.pos3d_spans, 8), (5, 4, 4))
        self.assertEqual(tp1.after_pos, 8)

    def test_preserves_literal_sentinel_in_user_text(self):
        tok = FakeMiniCpmoTokenizer()
        pad_id = resolve_minicpmo_pad_id(tok)
        recs = [(4, 2, 2)]

        # Literal sentinel AFTER real image
        prompt_after = f"Look: {MINICPMO_IMAGE_SENTINEL} literal {MINICPMO_IMAGE_SENTINEL}"
        res = expand_minicpmo_prompt(prompt_after, tok, [recs], [(0, 0)], pad_id, use_image_id=False)
        self.assertEqual(len(res.pos3d_spans), 1)
        # Only one real <image> special token (1010); the trailing literal sentinel was encoded as plain ASCII!
        self.assertEqual(res.ids.count(1010), 1)
        self.assertEqual(res.ids.count(pad_id), 4)
        self.assertEqual(tok.decode(res.ids[-len(MINICPMO_IMAGE_SENTINEL):]), MINICPMO_IMAGE_SENTINEL)

        # Literal sentinel BEFORE real image protected via `plain` span
        lit_prefix = f"Quote {MINICPMO_IMAGE_SENTINEL} then "
        s0 = lit_prefix.index(MINICPMO_IMAGE_SENTINEL)
        e0 = s0 + len(MINICPMO_IMAGE_SENTINEL)
        prompt_before = lit_prefix + MINICPMO_IMAGE_SENTINEL + "!"
        res2 = expand_minicpmo_prompt(
            prompt_before, tok, [recs], [(0, 0)], pad_id, use_image_id=False, plain=[(s0, e0)],
        )
        self.assertEqual(res2.ids.count(1010), 1)
        self.assertEqual(res2.pos3d_spans[0].at, len(lit_prefix))

    def test_alt_vision_sentinel_expansion_parity_and_literal_protection(self):
        tok = FakeMiniCpmoTokenizer()
        tok.specials["<|vision_start|>"] = 1020
        tok.specials["<|vision_end|>"] = 1021
        tok._sorted_specials = sorted(tok.specials.keys(), key=len, reverse=True)
        pad_id = resolve_minicpmo_pad_id(tok)

        tags = minicpmo_literal_tags(tok)
        self.assertIn(MINICPMO_IMAGE_SENTINEL, tags)
        self.assertIn(MINICPMO_ALT_IMAGE_SENTINEL, tags)
        self.assertIn("<|vision_start|>", tags)
        self.assertIn("<|vision_end|>", tags)
        self.assertEqual(MINICPMO_IMAGE_SENTINELS, (MINICPMO_IMAGE_SENTINEL, MINICPMO_ALT_IMAGE_SENTINEL))

        # Alt sentinel expands to byte-identical IDs and Canvas M-RoPE Pos3dSpans as primary sentinel (sliced & unsliced).
        recs_sliced = [(4, 2, 2), (4, 2, 2), (4, 2, 2)]
        res_primary = expand_minicpmo_prompt(
            f"Hi {MINICPMO_IMAGE_SENTINEL}!", tok, [recs_sliced], [(2, 1)], pad_id, use_image_id=True,
        )
        res_alt = expand_minicpmo_prompt(
            f"Hi {MINICPMO_ALT_IMAGE_SENTINEL}!", tok, [recs_sliced], [(2, 1)], pad_id, use_image_id=True,
        )
        self.assertEqual(res_alt.ids, res_primary.ids)
        self.assertEqual(res_alt.pos3d_spans, res_primary.pos3d_spans)
        self.assertEqual(res_alt.image_spans, res_primary.image_spans)
        self.assertNotIn(1020, res_alt.ids)
        self.assertNotIn(1021, res_alt.ids)

        # Mixed prompt containing both primary and alt sentinels expands in order.
        recs_unsliced = [(4, 2, 2)]
        res_mixed = expand_minicpmo_prompt(
            f"A{MINICPMO_ALT_IMAGE_SENTINEL}B{MINICPMO_IMAGE_SENTINEL}Z",
            tok, [recs_unsliced, recs_unsliced], [(0, 0), (0, 0)], pad_id, use_image_id=False,
        )
        res_ref = expand_minicpmo_prompt(
            f"A{MINICPMO_IMAGE_SENTINEL}B{MINICPMO_IMAGE_SENTINEL}Z",
            tok, [recs_unsliced, recs_unsliced], [(0, 0), (0, 0)], pad_id, use_image_id=False,
        )
        self.assertEqual(res_mixed.ids, res_ref.ids)
        self.assertEqual(res_mixed.pos3d_spans, res_ref.pos3d_spans)

        # Literal alt sentinel in user text (both trailing and protected plain prefix) is NEVER tokenized as special IDs!
        prompt_after = f"Look: {MINICPMO_ALT_IMAGE_SENTINEL} literal {MINICPMO_ALT_IMAGE_SENTINEL}"
        res_after = expand_minicpmo_prompt(prompt_after, tok, [recs_unsliced], [(0, 0)], pad_id, use_image_id=False)
        self.assertEqual(res_after.ids.count(1010), 1)
        self.assertEqual(res_after.ids.count(pad_id), 4)
        self.assertNotIn(1020, res_after.ids)
        self.assertNotIn(1021, res_after.ids)
        self.assertEqual(tok.decode(res_after.ids[-len(MINICPMO_ALT_IMAGE_SENTINEL):]), MINICPMO_ALT_IMAGE_SENTINEL)

        lit_prefix = f"Quote {MINICPMO_ALT_IMAGE_SENTINEL} then "
        s0 = lit_prefix.index(MINICPMO_ALT_IMAGE_SENTINEL)
        e0 = s0 + len(MINICPMO_ALT_IMAGE_SENTINEL)
        res_before = expand_minicpmo_prompt(
            lit_prefix + MINICPMO_ALT_IMAGE_SENTINEL + "!",
            tok, [recs_unsliced], [(0, 0)], pad_id, use_image_id=False, plain=[(s0, e0)],
        )
        self.assertEqual(res_before.ids.count(1010), 1)
        self.assertEqual(res_before.ids.count(pad_id), 4)
        self.assertNotIn(1020, res_before.ids)
        self.assertNotIn(1021, res_before.ids)
        self.assertEqual(res_before.pos3d_spans[0].at, len(lit_prefix))

    def test_sp3d_binary_base64_and_file_spill_roundtrip(self):
        sp = Pos3dSpan(at=3, n=4, after_pos=7, thw=(3, 2, 2, 3, 3, 3, 3, 3, 4, 3, 4, 5))
        raw = encode_sp3d([sp])
        self.assertEqual(raw[:4], b"SP3D")
        self.assertEqual(decode_sp3d(raw), [sp])

        spec, fpath = pack_pos3d_spec([sp])
        self.assertIsNone(fpath)
        self.assertTrue(spec.startswith("inline:"))
        self.assertEqual(decode_sp3d(base64.b64decode(spec[7:])), [sp])

        # Force > 48 KiB spill to temp .sp3d file
        big_n = 5000  # 5000 * 12 = 60,000 bytes > 49,152
        big_sp = Pos3dSpan(at=0, n=big_n, after_pos=big_n, thw=tuple(i % 100 for i in range(big_n * 3)))
        with tempfile.TemporaryDirectory() as td:
            fspec, sp_file = pack_pos3d_spec([big_sp], sp3d_dir=Path(td))
            self.assertIsNotNone(sp_file)
            self.assertTrue(fspec.startswith("file:"))
            self.assertTrue(sp_file.is_file())
            self.assertEqual(decode_sp3d(sp_file.read_bytes()), [big_sp])

        with self.assertRaises(ValueError):
            decode_sp3d(b"BAD!" + raw[4:])
        with self.assertRaises(ValueError):
            decode_sp3d(raw + b"\x00")


class TestVisionGridAndServerHooks(unittest.TestCase):
    def test_vision_ok_grid_parsing_and_backward_compat(self):
        self.assertEqual(Vision._parse_ok_grid("OK 64 8 8 12".split()), (0, 0))
        self.assertEqual(Vision._parse_ok_grid("OK 64 8 8 12 524308".split()), (0, 0))
        self.assertEqual(Vision._parse_ok_grid("OK 448 8 8 25 grid=3x2".split()), (3, 2))
        self.assertEqual(Vision._parse_ok_grid("OK 448 8 8 25 123456 grid=2x3".split()), (2, 3))
        self.assertEqual(Vision._parse_ok_grid("OK 64 8 8 12 grid=0x0".split()), (0, 0))
        # Malformed asymmetric grid falls back safely to (0, 0)
        self.assertEqual(Vision._parse_ok_grid("OK 64 8 8 12 grid=3x0".split()), (0, 0))

    def test_gen_keys_pos3d_wire_and_baseline_omission(self):
        base = StrataEngine.sampling_keys({"temperature": 0.6})
        self.assertNotIn("pos3d=", base)

        with_p3d = StrataEngine.sampling_keys({"temperature": 0.6, "strata_pos3d": "inline:U1AzRAEAAAA="})
        self.assertIn(" pos3d=inline:U1AzRAEAAAA=", with_p3d)

        # Split engine never receives pos3d=
        split_k = StrataEngine.sampling_keys({"temperature": 0.6, "strata_pos3d": "inline:U1AzRAEAAAA="}, split=True)
        self.assertNotIn("pos3d=", split_k)

        # Whitespace injection is rejected
        bad_ws = StrataEngine.sampling_keys({"strata_pos3d": "inline:AAA BBB"})
        self.assertNotIn("pos3d=", bad_ws)

    def test_service_minicpmo_defaults_and_prepare(self):
        class StubEngine:
            arch = "qwen35moe"
            info = {"arch": "qwen35moe", "probe_prefix": 0, "vision_shm": 0}
            max_context = 4096
            known_ctx = 4096
            batch = 0
            eos_ids = frozenset()
            turn_ids = frozenset()

        class StubVision:
            cpu_only = True

            def __init__(self, tmpdir: Path):
                self.dir = tmpdir
                self._grid_by_key: dict[str, tuple[int, int]] = {}

            def alive(self):
                return True

            def prepare_keys(self, sources, cancel=None):
                out = []
                for idx, src in enumerate(sources):
                    k32 = f"{idx:032x}"
                    out.append((b"png", k32, k32[:16]))
                return out

            def lookup_grid(self, key32: str):
                return self._grid_by_key.get(key32, (0, 0))

            def encode_all(self, sources, cancel=None):
                out = []
                for idx, _ in enumerate(sources):
                    p = self.dir / f"img_{idx}.sve"
                    # 2x2 sliced image: 1 thumb (4,2,2) + 4 slices (4,2,2)
                    recs = [(4, 2, 2)] * 5
                    _write_sve1_file(p, recs)
                    self._grid_by_key[f"{idx:032x}"] = (2, 2)
                    out.append((p, 20))
                return out

        tpl_src = (
            "{% for m in messages %}"
            "<|im_start|>{{ m.role }}\n"
            "{% if m.content is string %}{{ m.content }}"
            "{% else %}{% for c in m.content %}"
            "{% if c.type == 'image' %}(<image>./</image>){% else %}{{ c.text }}{% endif %}"
            "{% endfor %}{% endif %}<|im_end|>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n"
            "{% if enable_thinking is defined and enable_thinking %}<think>\n{% endif %}{% endif %}"
        )
        tok = FakeMiniCpmoTokenizer(has_image_pad=False)  # exercises <unk> fallback too!
        with tempfile.TemporaryDirectory() as td:
            tpl_path = Path(td) / "tpl.jinja"
            tpl_path.write_text(tpl_src, encoding="utf-8")
            vis = StubVision(Path(td))
            svc = Service(StubEngine(), tok, ChatTemplate(tpl_path), model_name="MiniCPM-o-5_5", vision=vis)
            self.assertTrue(svc.minicpmo)

            # Default enable_thinking is False unless explicitly asked
            msgs_text = [{"role": "user", "content": "Hello"}]
            _ids0, think0, _ = svc.prepare(msgs_text, None, {}, max_new=32)
            self.assertFalse(think0)
            _ids1, think1, _ = svc.prepare(msgs_text, None, {"enable_thinking": True}, max_new=32)
            self.assertTrue(think1)
            _ids2, think2, _ = svc.prepare(msgs_text, None, {"reasoning_effort": "high"}, max_new=32)
            self.assertTrue(think2)

            # Image + literal sentinel collision in user text
            msgs_img = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Quote {MINICPMO_IMAGE_SENTINEL} then "},
                    {"type": "image", "source": "fake://img0"},
                    {"type": "text", "text": " describe"},
                ],
            }]
            ids_img, think_img, _ = svc.prepare(msgs_img, None, {}, max_new=32)
            self.assertFalse(think_img)
            self.assertEqual(svc.embeddings.pad, 1017)  # <unk> fallback
            self.assertIsNotNone(svc.embeddings.pos3d)
            self.assertTrue(svc.embeddings.pos3d.startswith("inline:"))
            spans = decode_sp3d(base64.b64decode(svc.embeddings.pos3d[7:]))
            self.assertEqual(len(spans), 1)
            self.assertEqual(ids_img.count(1010), 1)    # exactly 1 real <image>
            self.assertEqual(ids_img.count(1012), 4)    # 2x2 slices
            self.assertEqual(ids_img.count(1017), 20)   # 4 thumb + 16 slice pads
            svc.drop_embeddings()
            self.assertIsNone(svc.embeddings.pos3d)

            # Verify MINICPMO_SAMPLING constants
            self.assertEqual(MINICPMO_SAMPLING["thinking"], {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
            self.assertEqual(MINICPMO_SAMPLING["instruct"], {"temperature": 0.6, "top_p": 0.95, "top_k": 20})

    def test_vision_grid_cache_decoupled_from_64_entry_cache_and_shm_eviction(self):
        vis = Vision.__new__(Vision)
        vis.lock = threading.Lock()
        vis.cache = {}
        vis.grid_cache = collections.OrderedDict()
        vis.meta_cache = collections.OrderedDict()
        vis._in_shm = None
        with tempfile.TemporaryDirectory() as td:
            vis.dir = Path(td)
            k0 = "0" * 32
            k1 = "1" * 32
            k2 = "2" * 32
            with vis.lock:
                vis._record_grid_locked(k0, (3, 2))
                vis._record_grid_locked(k1, (2, 2))
            # Evicting an entry from self.cache or invalidating dead SHM must NOT erase grid_cache
            dead_shm = VisionShmEntry.__new__(VisionShmEntry)
            dead_shm.name = "/strata_test_dead_shm"
            dead_shm.is_alive = lambda: False  # type: ignore[method-assign]
            dead_shm.mark_evicted = lambda: None  # type: ignore[method-assign]
            vis.cache[k0] = (dead_shm, 16)
            with vis.lock:
                vis._evict_dead_shm_locked((k0,))
            self.assertNotIn(k0, vis.cache)
            self.assertEqual(vis.lookup_grid(k0), (3, 2))

            vis.cache[k1] = (dead_shm, 16)
            vis.invalidate_shm(entries=(dead_shm,), err_text="shm_open failed")
            self.assertNotIn(k1, vis.cache)
            self.assertEqual(vis.lookup_grid(k1), (2, 2))

            # Independent LRU bounded by META_CACHE_MAX; lookup_grid refreshes recency
            old_max = Vision.META_CACHE_MAX
            try:
                vis.META_CACHE_MAX = 2
                self.assertEqual(vis.lookup_grid(k0), (3, 2))  # k0 becomes MRU, k1 becomes LRU
                with vis.lock:
                    vis._record_grid_locked(k2, (2, 3))
                self.assertEqual(vis.lookup_grid(k0), (3, 2))
                self.assertEqual(vis.lookup_grid(k2), (2, 3))
                self.assertEqual(vis.lookup_grid(k1), (0, 0))  # evicted only after META_CACHE_MAX exceeded
            finally:
                if "META_CACHE_MAX" in vis.__dict__:
                    del vis.__dict__["META_CACHE_MAX"]
                self.assertEqual(Vision.META_CACHE_MAX, old_max)

    def test_probe_prefix_returns_none_when_engine_lacks_pos3d_cap(self):
        eng = StrataEngine.__new__(StrataEngine)
        eng.info = {"probe_prefix": 1}  # older engine without "pos3d": 1
        eng.alive = lambda: True  # type: ignore[method-assign]
        writes: list[str] = []

        class _NoWriteStdin:
            def write(self, s: str):
                writes.append(s)

            def flush(self):
                pass

        eng.proc = SimpleNamespace(stdin=_NoWriteStdin())
        got = eng.probe_prefix([1, 2, 3], 1017, [(4, 2, "deadbeef01234567")], pos3d="inline:U1AzRAEAAAA=")
        self.assertIsNone(got)
        self.assertEqual(writes, [])

    def test_props_exposes_minicpmo_sampling_defaults_and_respects_greedy(self):
        class _StubEng:
            arch = None
            info = {"arch": "qwen35moe", "version": "0.1.66"}
            max_context = 4096
            known_ctx = 4096
            batch = 2
            eos_ids = frozenset()
            turn_ids = frozenset()
            unloaded = False

            def alive(self):
                return True

        tpl_src = "(<image>./</image>)<|tts_bos|>"
        tok = FakeMiniCpmoTokenizer(has_image_pad=True)
        with tempfile.TemporaryDirectory() as td:
            tpl_path = Path(td) / "tpl.jinja"
            tpl_path.write_text(tpl_src, encoding="utf-8")
            svc = Service(_StubEng(), tok, ChatTemplate(tpl_path), model_name="MiniCPM-o-5_5")
            handler_cls = make_handler(svc)

            def _call_props():
                captured = {}
                h = handler_cls.__new__(handler_cls)
                h.path = "/props"
                h._json = lambda code, body: captured.update(code=code, body=body)
                h._props()
                return captured["code"], captured["body"]

            code, body = _call_props()
            self.assertEqual(code, 200)
            params = body["default_generation_settings"]["params"]
            self.assertEqual(params["temperature"], 0.6)
            self.assertEqual(params["top_p"], 0.95)
            self.assertEqual(params["top_k"], 20)
            self.assertNotIn("presence_penalty", params)

            # Explicit greedy setting must not leak MiniCPM-o or Qwen3.6 card defaults
            svc.shared = {"temperature": 0}
            code2, body2 = _call_props()
            self.assertEqual(code2, 200)
            params2 = body2["default_generation_settings"]["params"]
            self.assertEqual(params2["temperature"], 0)
            self.assertNotIn("top_p", params2)
            self.assertNotIn("presence_penalty", params2)

    def test_literal_unk_and_vision_tags_protected_in_user_text(self):
        class _StubEng:
            arch = "qwen35moe"
            info = {"arch": "qwen35moe", "probe_prefix": 0, "vision_shm": 0}
            max_context = 4096
            known_ctx = 4096
            batch = 0
            eos_ids = frozenset()
            turn_ids = frozenset()

        class _StubVis:
            cpu_only = True

            def __init__(self, tmpdir: Path):
                self.dir = tmpdir

            def alive(self):
                return True

            def prepare_keys(self, sources, cancel=None):
                return [(b"png", f"{i:032x}", f"{i:016x}") for i, _ in enumerate(sources)]

            def lookup_grid(self, key32: str):
                return (0, 0)

            def encode_all(self, sources, cancel=None):
                out = []
                for idx, _ in enumerate(sources):
                    p = self.dir / f"img_{idx}.sve"
                    _write_sve1_file(p, [(4, 2, 2)])
                    out.append((p, 4))
                return out

        tpl_src = (
            "{% for m in messages %}"
            "<|im_start|>{{ m.role }}\n"
            "{% if m.content is string %}{{ m.content }}"
            "{% else %}{% for c in m.content %}"
            "{% if c.type == 'image' %}(<image>./</image>){% else %}{{ c.text }}{% endif %}"
            "{% endfor %}{% endif %}<|im_end|>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        # Simulate real GGUF where <unk> (UNKNOWN) and <image>/</image>/<slice> (USER_DEFINED) are NOT in control_tokens
        tok = FakeMiniCpmoTokenizer(has_image_pad=False)
        tok.control_tokens = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
        tags = minicpmo_literal_tags(tok)
        self.assertIn("<unk>", tags)
        self.assertIn("<image>", tags)
        self.assertIn("</image>", tags)
        self.assertIn("<slice>", tags)
        self.assertIn("</slice>", tags)

        with tempfile.TemporaryDirectory() as td:
            tpl_path = Path(td) / "tpl.jinja"
            tpl_path.write_text(tpl_src, encoding="utf-8")
            svc = Service(_StubEng(), tok, ChatTemplate(tpl_path), model_name="MiniCPM-o-5_5", vision=_StubVis(Path(td)))
            self.assertTrue(svc.minicpmo)
            self.assertIn("<unk>", svc.literals)
            self.assertIn("<image>", svc.literals)

            msgs = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Literal <unk> and <image>x</image> before "},
                    {"type": "image", "source": "fake://img0"},
                    {"type": "text", "text": " after <unk> <slice>"},
                ],
            }]
            ids, _think, _ = svc.prepare(msgs, None, {}, max_new=32)
            # pad_id is 1017 (<unk>); ONLY the 4 real image pad tokens may have ID 1017, NEVER user text "<unk>"!
            self.assertEqual(svc.embeddings.pad, 1017)
            self.assertEqual(ids.count(1017), 4)
            # ONLY the 1 real <image> (1010) and </image> (1011) token, NEVER literal user text!
            self.assertEqual(ids.count(1010), 1)
            self.assertEqual(ids.count(1011), 1)
            self.assertEqual(ids.count(1012), 0)
            decoded = tok.decode(ids)
            self.assertIn("Literal <unk> and <image>x</image> before ", decoded)
            self.assertIn(" after <unk> <slice>", decoded)
            svc.drop_embeddings()

    def test_openai_and_anthropic_explicit_enable_thinking_preserved_for_minicpmo(self):
        class _StubEng:
            arch = "qwen35moe"
            info = {"arch": "qwen35moe"}
            max_context = 4096
            known_ctx = 4096
            batch = 0
            eos_ids = frozenset()
            turn_ids = frozenset()

        tpl_src = (
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n"
            "{% if enable_thinking is defined and enable_thinking %}<think>\n{% endif %}{% endif %}"
        )
        tok = FakeMiniCpmoTokenizer(has_image_pad=True)
        with tempfile.TemporaryDirectory() as td:
            tpl_path = Path(td) / "tpl.jinja"
            tpl_path.write_text(tpl_src, encoding="utf-8")
            svc = Service(_StubEng(), tok, ChatTemplate(tpl_path), model_name="MiniCPM-o-5_5")
            self.assertTrue(svc.minicpmo)

            # OpenAI chat_template_kwargs
            _, _, kw_default = openai_to_messages({"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(kw_default, {})
            self.assertTrue(svc._thinking_off(kw_default))

            _, _, kw_true = openai_to_messages({
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True},
            })
            self.assertEqual(kw_true, {"enable_thinking": True})
            self.assertFalse(svc._thinking_off(kw_true))

            _, _, kw_false = openai_to_messages({
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": False},
            })
            self.assertEqual(kw_false, {"enable_thinking": False})
            self.assertTrue(svc._thinking_off(kw_false))

            # Explicit False still overrides sibling reasoning_effort in chat_template_kwargs
            _, _, kw_false_eff = openai_to_messages({
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "high"},
            })
            self.assertEqual(kw_false_eff, {"enable_thinking": False})
            self.assertTrue(svc._thinking_off(kw_false_eff))

            # Explicit True coexists with sibling reasoning_effort
            _, _, kw_true_eff = openai_to_messages({
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
            })
            self.assertEqual(kw_true_eff, {"enable_thinking": True, "reasoning_effort": "low"})
            self.assertFalse(svc._thinking_off(kw_true_eff))

            # Anthropic thinking
            _, _, akw_default = anthropic_to_messages({"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(akw_default, {})
            self.assertTrue(svc._thinking_off(akw_default))

            _, _, akw_enabled = anthropic_to_messages({
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled"},
            })
            self.assertEqual(akw_enabled, {"enable_thinking": True})
            self.assertFalse(svc._thinking_off(akw_enabled))

            _, _, akw_adaptive = anthropic_to_messages({
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "adaptive"},
            })
            self.assertEqual(akw_adaptive, {"enable_thinking": True})
            self.assertFalse(svc._thinking_off(akw_adaptive))

            _, _, akw_disabled = anthropic_to_messages({
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
            })
            self.assertEqual(akw_disabled, {"enable_thinking": False})
            self.assertTrue(svc._thinking_off(akw_disabled))

            _, _, akw_budget = anthropic_to_messages({
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled", "budget_tokens": 2048},
            })
            self.assertIn("reasoning_effort", akw_budget)
            self.assertFalse(svc._thinking_off(akw_budget))


if __name__ == "__main__":
    unittest.main()

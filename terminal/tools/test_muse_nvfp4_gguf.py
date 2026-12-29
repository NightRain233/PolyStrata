"""GPU-free unit tests for terminal/tools/muse_nvfp4_gguf.py.

Pure Python stdlib + numpy + unittest (zero torch, transformers, safetensors, or GPU
dependency). Exercises multi-shard ModelOpt NVFP4 -> GGUF conversion, NeoX -> interleaved
Q/K row permutation, norm offset conventions, streaming chunk boundaries, full-model
verification (`--verify-all` / `--verify-only`), and fail-closed error paths.

    python3 -m unittest -v terminal/tools/test_muse_nvfp4_gguf.py
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gguf_reader as GR  # noqa: E402
import gguf_writer as GW  # noqa: E402
import muse_nvfp4_gguf as M  # noqa: E402


def _quiet(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = fn(*args, **kwargs)
    return res, buf.getvalue()


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Truncate little-endian float32 array to BF16 bytes (exact round-trip with read_bf16_as_f32)."""
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    return (u32 >> np.uint32(16)).astype("<u2").tobytes()


def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    """Write a valid safetensors shard using only Python stdlib."""
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in chunks:
            f.write(chunk)


def _write_template_gguf(
    path: pathlib.Path,
    *,
    architecture: str = "muse-glimmer",
    name: str = "template",
    block_count: int = 4,
) -> None:
    """Write a minimal valid GGUF v3 template with tokenizer arrays."""
    w = GW.GGUFWriter(alignment=32)
    w.add("general.architecture", architecture, "string")
    w.add("general.name", name, "string")
    w.add("muse-glimmer.block_count", block_count, "u32")
    w.add("tokenizer.ggml.model", "gpt2", "string")
    w.add("tokenizer.ggml.tokens", ["<bos>", "<eos>", "hello", "world"], "array:string")
    w.add("tokenizer.ggml.scores", [0.0, 0.0, -1.5, -2.0], "array:f32")
    w.write(path)


def _build_synthetic_checkpoint(
    model_dir: pathlib.Path,
    *,
    seed: int = 2026,
    n_layers: int = 4,
    hidden_size: int = 256,
    head_dim: int = 128,
    num_attention_heads: int = 2,
    num_key_value_heads: int = 1,
    intermediate_size: int = 128,
    vocab_size: int = 128,
    qk_scale_factor: float = 3.87,
    omit_keys: set[str] | None = None,
    corrupt_scale_byte: tuple[str, int, int] | None = None,
) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """Build a deterministic 2-shard synthetic ModelOpt NVFP4 Muse-Glimmer checkpoint."""
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    omit = omit_keys or set()

    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": n_layers,
            "hidden_size": hidden_size,
            "head_dim": head_dim,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_key_value_heads,
            "intermediate_size": intermediate_size,
            "vocab_size": vocab_size,
            "qk_scale_factor": qk_scale_factor,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    shard1: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    shard2: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    all_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def put(shard: dict, key: str, dtype: str, shape: tuple[int, ...], raw: bytes) -> None:
        if key in omit:
            return
        entry = (dtype, shape, raw)
        shard[key] = entry
        all_tensors[key] = entry

    def add_norm(shard: dict, key: str, size: int) -> None:
        vals = rng.uniform(-0.5, 0.5, size=(size,)).astype("<f4")
        put(shard, key, "BF16", (size,), _f32_to_bf16_bytes(vals))

    def add_nvfp4(
        shard: dict,
        prefix: str,
        n_out: int,
        n_in: int,
        *,
        has_in_scale: bool,
        bf16_scale2: bool = False,
    ) -> None:
        w = rng.integers(0, 256, size=(n_out, n_in // 2), dtype=np.uint8)
        # Valid non-zero UE4M3 scales (1..0x7E) so every nibble change alters dequantized values.
        s = rng.integers(1, 0x7F, size=(n_out, n_in // 16), dtype=np.uint8)
        if corrupt_scale_byte is not None and corrupt_scale_byte[0] == prefix + ".weight_scale":
            _, flat_idx, bad_byte = corrupt_scale_byte
            s.reshape(-1)[flat_idx] = np.uint8(bad_byte)
        put(shard, prefix + ".weight", "U8", w.shape, w.tobytes())
        put(shard, prefix + ".weight_scale", "F8_E4M3", s.shape, s.tobytes())

        s2 = np.float32(rng.uniform(0.01, 2.0))
        if bf16_scale2:
            put(shard, prefix + ".weight_scale_2", "BF16", (), _f32_to_bf16_bytes(np.array([s2], dtype="<f4")))
        else:
            put(shard, prefix + ".weight_scale_2", "F32", (), struct.pack("<f", float(s2)))

        if has_in_scale:
            ins = np.float32(rng.uniform(0.05, 1.5))
            put(shard, prefix + ".input_scale", "F32", (), struct.pack("<f", float(ins)))

    # Top-level tensors split across shards
    add_nvfp4(shard1, "model.language_model.embed_tokens", vocab_size, hidden_size, has_in_scale=False)
    add_norm(shard1, "model.language_model.norm.weight", hidden_size)
    add_nvfp4(shard2, "lm_head", vocab_size, hidden_size, has_in_scale=True)

    q_out = num_attention_heads * head_dim
    kv_out = num_key_value_heads * head_dim
    split_layer = max(1, n_layers // 2)

    for il in range(n_layers):
        shard = shard1 if il < split_layer else shard2
        lp = f"model.language_model.layers.{il}"
        add_norm(shard, f"{lp}.input_layernorm.weight", hidden_size)
        add_norm(shard, f"{lp}.post_attention_layernorm.weight", hidden_size)
        add_norm(shard, f"{lp}.pre_feedforward_layernorm.weight", hidden_size)
        add_norm(shard, f"{lp}.post_feedforward_layernorm.weight", hidden_size)

        # Mix layers/projections with and without input_scale, plus a BF16 weight_scale_2 case
        add_nvfp4(shard, f"{lp}.self_attn.q_proj", q_out, hidden_size, has_in_scale=True, bf16_scale2=(il == 1))
        add_nvfp4(shard, f"{lp}.self_attn.k_proj", kv_out, hidden_size, has_in_scale=True)
        add_nvfp4(shard, f"{lp}.self_attn.v_proj", kv_out, hidden_size, has_in_scale=True)
        add_nvfp4(shard, f"{lp}.self_attn.gate_proj", q_out, hidden_size, has_in_scale=True)
        add_nvfp4(shard, f"{lp}.self_attn.o_proj", hidden_size, q_out, has_in_scale=True)
        add_nvfp4(shard, f"{lp}.mlp.gate_proj", intermediate_size, hidden_size, has_in_scale=True)
        add_nvfp4(shard, f"{lp}.mlp.up_proj", intermediate_size, hidden_size, has_in_scale=True)
        add_nvfp4(
            shard,
            f"{lp}.mlp.down_proj",
            hidden_size,
            intermediate_size,
            has_in_scale=(il != n_layers - 1),
        )

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    _write_safetensors(model_dir / s1_name, shard1)
    _write_safetensors(model_dir / s2_name, shard2)
    weight_map = {k: s1_name for k in shard1}
    weight_map.update({k: s2_name for k in shard2})
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return all_tensors


def _read_gguf_tensor_raw(gguf_path: pathlib.Path, tname: str) -> tuple[tuple[int, ...], int, bytes]:
    _, tensors, data_start = M._parse_gguf_index(gguf_path)
    dims, ttype, off = tensors[tname]
    if ttype == M.GGML_TYPE_F32:
        nbytes = int(np.prod(dims)) * 4
    elif ttype == M.GGML_TYPE_NVFP4:
        n_in, n_out = dims
        nbytes = n_out * (n_in // M.QK_NVFP4) * M.BLOCK_NVFP4_BYTES
    else:
        raise ValueError(f"Unsupported type {ttype}")
    with gguf_path.open("rb") as f:
        f.seek(data_start + off)
        return dims, ttype, f.read(nbytes)


class TestMuseNvfp4Gguf(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="muse_nvfp4_test_")
        self.root = pathlib.Path(self._tmp.name)
        self.model_dir = self.root / "hf_model"
        self.template_gguf = self.root / "template.gguf"
        self.out_gguf = self.root / "muse-nvfp4.gguf"
        self.expected_name = "Muse-Glimmer-Synthetic-NVFP4"
        _build_synthetic_checkpoint(self.model_dir, seed=2026, n_layers=4)
        _write_template_gguf(self.template_gguf, architecture="muse-glimmer", name="template", block_count=4)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _copy_corrupted_byte(self, src: pathlib.Path, dst: pathlib.Path, byte_offset: int, xor_mask: int) -> None:
        data = bytearray(src.read_bytes())
        data[byte_offset] ^= xor_mask
        dst.write_bytes(bytes(data))

    def _copy_corrupted_slice(self, src: pathlib.Path, dst: pathlib.Path, byte_offset: int, payload: bytes) -> None:
        data = bytearray(src.read_bytes())
        data[byte_offset : byte_offset + len(payload)] = payload
        dst.write_bytes(bytes(data))

    # ------------------------------------------------------------------ (a) end-to-end
    def test_end_to_end_multishard_convert_and_verify(self) -> None:
        _quiet(M.convert_model, self.model_dir, self.template_gguf, self.out_gguf, self.expected_name)

        _, out_default = _quiet(M.verify_gguf, self.model_dir, self.out_gguf, self.expected_name, verify_all=False)
        self.assertIn("VERIFY PASS: 12 matrices + norms bit-exact (max_abs=0.0)", out_default)

        _, out_all = _quiet(M.verify_gguf, self.model_dir, self.out_gguf, self.expected_name, verify_all=True)
        self.assertIn("34 matrices + 4 layers norms", out_all)
        self.assertIn("bit-exact (max_abs=0.0)", out_all)
        for il in range(4):
            self.assertIn(f"blk.{il}.ffn_down.weight", out_all)

        # Independent structural & metadata inspection via gguf_reader
        gf = GR.GGUFFile(self.out_gguf)
        self.assertEqual(gf.metadata["general.name"], self.expected_name)
        self.assertEqual(gf.metadata["general.architecture"], "muse-glimmer")
        self.assertEqual(gf.metadata["muse-glimmer.block_count"], 4)
        self.assertEqual(gf.metadata["tokenizer.ggml.model"], "gpt2")
        self.assertEqual(gf.metadata["tokenizer.ggml.tokens"], ["<bos>", "<eos>", "hello", "world"])
        self.assertEqual(gf.metadata["tokenizer.ggml.scores"], [0.0, 0.0, -1.5, -2.0])

        # Exact tensor count and 32-byte alignment of data_start and every tensor offset
        st = M.SafetensorsDir(self.model_dir)
        try:
            tc = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))["text_config"]
            specs = M.build_tensor_plan(st, tc)
        finally:
            st.close()

        meta, tensors, data_start = M._parse_gguf_index(self.out_gguf)
        self.assertEqual(meta["general.name"], self.expected_name)
        self.assertEqual(len(tensors), len(specs))
        self.assertEqual(len(gf.tensors), len(specs))
        self.assertEqual(data_start % 32, 0)
        spec_by_name = {sp.name: sp for sp in specs}
        for t in gf.tensors:
            self.assertEqual(t.offset % 32, 0, f"{t.name} offset {t.offset} not 32-byte aligned")
            self.assertEqual((data_start + t.offset) % 32, 0)
            self.assertEqual(t.expected_bytes(), spec_by_name[t.name].nbytes)

        # Verify optional input_scale presence/absence matches checkpoint
        self.assertNotIn("token_embd.in_scale", tensors)
        self.assertIn("output.in_scale", tensors)
        self.assertIn("blk.0.attn_q.in_scale", tensors)
        self.assertIn("blk.2.ffn_down.in_scale", tensors)
        self.assertNotIn("blk.3.ffn_down.in_scale", tensors)

    # ------------------------------------------------------------------ (b) chunk boundaries
    def test_streaming_chunk_boundary_byte_identical(self) -> None:
        out_big = self.root / "out_4096.gguf"
        out_odd = self.root / "out_37.gguf"
        _quiet(M.convert_model, self.model_dir, self.template_gguf, out_big, self.expected_name, chunk_rows=4096)
        _quiet(M.convert_model, self.model_dir, self.template_gguf, out_odd, self.expected_name, chunk_rows=37)
        self.assertEqual(out_odd.read_bytes(), out_big.read_bytes())

        # Also exercise non-dividing chunk_rows in verify_gguf
        _quiet(M.verify_gguf, self.model_dir, out_odd, self.expected_name, chunk_rows=37, verify_all=True)

    # ------------------------------------------------------------------ (c) NeoX -> interleaved
    def test_neox_to_interleaved_permutation_q_and_k(self) -> None:
        _quiet(M.convert_model, self.model_dir, self.template_gguf, self.out_gguf, self.expected_name)
        st = M.SafetensorsDir(self.model_dir)
        try:
            head_dim = 128
            half = head_dim // 2
            cases = [
                ("blk.0.attn_q", "model.language_model.layers.0.self_attn.q_proj", 2),
                ("blk.0.attn_k", "model.language_model.layers.0.self_attn.k_proj", 1),
                ("blk.2.attn_q", "model.language_model.layers.2.self_attn.q_proj", 2),
                ("blk.3.attn_k", "model.language_model.layers.3.self_attn.k_proj", 1),
            ]
            for gguf_base, src_prefix, n_heads in cases:
                dims, ttype, raw_w = _read_gguf_tensor_raw(self.out_gguf, gguf_base + ".weight")
                self.assertEqual(ttype, M.GGML_TYPE_NVFP4)
                n_in, n_out = dims
                self.assertEqual(n_out, n_heads * head_dim)

                _, _, raw_s2 = _read_gguf_tensor_raw(self.out_gguf, gguf_base + ".scale")
                scale2 = struct.unpack("<f", raw_s2)[0]
                raw_gg = np.frombuffer(raw_w, dtype=np.uint8)
                gg_deq = M.dequant_ggml_nvfp4_chunk(raw_gg, n_in, scale2)
                gg_scales = raw_gg.reshape(n_out, n_in // M.QK_NVFP4, M.BLOCK_NVFP4_BYTES)[:, :, 0:4].reshape(
                    n_out, n_in // 16
                )

                src_w = np.frombuffer(st.read_raw(src_prefix + ".weight"), dtype=np.uint8).reshape(n_out, n_in // 2)
                src_s = np.frombuffer(st.read_raw(src_prefix + ".weight_scale"), dtype=np.uint8).reshape(
                    n_out, n_in // 16
                )
                src_s2 = st.read_f32_scalar(src_prefix + ".weight_scale_2")
                src_deq = M.dequant_modelopt_chunk(src_w, src_s, src_s2)
                src_blocks = M.repack_modelopt_nvfp4_chunk(src_w, src_s, gguf_base)
                gg_blocks = raw_gg.reshape(n_out, n_in // M.QK_NVFP4, M.BLOCK_NVFP4_BYTES)

                # Confirm permutation actually changed row order
                self.assertFalse(np.array_equal(gg_deq, src_deq), f"{gguf_base} was not permuted")

                for h in range(n_heads):
                    base = h * head_dim
                    for i in range(half):
                        np.testing.assert_array_equal(gg_blocks[base + 2 * i], src_blocks[base + i])
                        np.testing.assert_array_equal(gg_blocks[base + 2 * i + 1], src_blocks[base + half + i])
                        np.testing.assert_array_equal(gg_deq[base + 2 * i], src_deq[base + i])
                        np.testing.assert_array_equal(gg_deq[base + 2 * i + 1], src_deq[base + half + i])
                        np.testing.assert_array_equal(gg_scales[base + 2 * i], src_s[base + i])
                        np.testing.assert_array_equal(gg_scales[base + 2 * i + 1], src_s[base + half + i])
        finally:
            st.close()

    # ------------------------------------------------------------------ (d) norm conventions
    def test_exact_norm_conventions(self) -> None:
        _quiet(M.convert_model, self.model_dir, self.template_gguf, self.out_gguf, self.expected_name)
        st = M.SafetensorsDir(self.model_dir)
        try:
            # output_norm.weight: BF16 -> F32 WITHOUT +1.0f
            dims, ttype, raw = _read_gguf_tensor_raw(self.out_gguf, "output_norm.weight")
            self.assertEqual((dims, ttype), ((256,), M.GGML_TYPE_F32))
            got_out = np.frombuffer(raw, dtype="<f4")
            ref_out = st.read_bf16_as_f32("model.language_model.norm.weight")
            np.testing.assert_array_equal(got_out, ref_out)
            self.assertFalse(np.array_equal(got_out, ref_out + np.float32(1.0)))

            # Per-layer norms (+1.0f) and synthetic Q/K norms across all 4 layers
            expected_q = np.full((128,), 3.87, dtype="<f4")
            expected_k = np.full((128,), 1.0, dtype="<f4")
            for il in range(4):
                lp = f"model.language_model.layers.{il}"
                bp = f"blk.{il}"
                for gname, skey in [
                    (f"{bp}.attn_norm.weight", f"{lp}.input_layernorm.weight"),
                    (f"{bp}.post_attention_norm.weight", f"{lp}.post_attention_layernorm.weight"),
                    (f"{bp}.ffn_norm.weight", f"{lp}.pre_feedforward_layernorm.weight"),
                    (f"{bp}.post_ffw_norm.weight", f"{lp}.post_feedforward_layernorm.weight"),
                ]:
                    dims, ttype, raw = _read_gguf_tensor_raw(self.out_gguf, gname)
                    self.assertEqual((dims, ttype), ((256,), M.GGML_TYPE_F32))
                    got = np.frombuffer(raw, dtype="<f4")
                    raw_ref = st.read_bf16_as_f32(skey)
                    np.testing.assert_array_equal(got, raw_ref + np.float32(1.0))
                    self.assertFalse(np.array_equal(got, raw_ref))

                q_dims, q_type, q_raw = _read_gguf_tensor_raw(self.out_gguf, f"{bp}.attn_q_norm.weight")
                k_dims, k_type, k_raw = _read_gguf_tensor_raw(self.out_gguf, f"{bp}.attn_k_norm.weight")
                self.assertEqual((q_dims, q_type), ((128,), M.GGML_TYPE_F32))
                self.assertEqual((k_dims, k_type), ((128,), M.GGML_TYPE_F32))
                np.testing.assert_array_equal(np.frombuffer(q_raw, dtype="<f4"), expected_q)
                np.testing.assert_array_equal(np.frombuffer(k_raw, dtype="<f4"), expected_k)
        finally:
            st.close()

    # ------------------------------------------------------------------ (e) CLI main()
    def test_cli_verify_flags(self) -> None:
        out1 = self.root / "cli_verify.gguf"
        rc1, txt1 = _quiet(
            M.main,
            [
                "--model", str(self.model_dir),
                "--template-gguf", str(self.template_gguf),
                "--outfile", str(out1),
                "--name", self.expected_name,
                "--verify",
            ],
        )
        self.assertEqual(rc1, 0)
        self.assertTrue(out1.is_file())
        self.assertIn("VERIFY PASS: 12 matrices + norms bit-exact", txt1)

        out2 = self.root / "cli_verify_all.gguf"
        rc2, txt2 = _quiet(
            M.main,
            [
                "--model", str(self.model_dir),
                "--template-gguf", str(self.template_gguf),
                "--outfile", str(out2),
                "--name", self.expected_name,
                "--verify-all",
            ],
        )
        self.assertEqual(rc2, 0)
        self.assertTrue(out2.is_file())
        self.assertIn("34 matrices + 4 layers norms", txt2)
        self.assertIn("blk.2.ffn_down.weight", txt2)

        # --verify-only --verify-all must not rewrite the GGUF (works with or without --template-gguf)
        before_stat = out2.stat()
        before_bytes = out2.read_bytes()
        rc3, txt3 = _quiet(
            M.main,
            [
                "--model", str(self.model_dir),
                "--template-gguf", str(self.template_gguf),
                "--outfile", str(out2),
                "--name", self.expected_name,
                "--verify-only",
                "--verify-all",
            ],
        )
        self.assertEqual(rc3, 0)
        self.assertNotIn("DONE:", txt3)
        self.assertIn("34 matrices + 4 layers norms", txt3)
        self.assertEqual(out2.stat().st_mtime_ns, before_stat.st_mtime_ns)
        self.assertEqual(out2.read_bytes(), before_bytes)

        rc4, txt4 = _quiet(
            M.main,
            [
                "--model", str(self.model_dir),
                "--outfile", str(out2),
                "--name", self.expected_name,
                "--verify-only",
                "--verify-all",
            ],
        )
        self.assertEqual(rc4, 0)
        self.assertNotIn("DONE:", txt4)
        self.assertIn("34 matrices + 4 layers norms", txt4)

    # ------------------------------------------------------------------ (f) fail-closed negative tests
    def test_weight_scale_sign_bit_rejected(self) -> None:
        w = np.zeros((4, 32), dtype=np.uint8)
        s = np.full((4, 4), 0x38, dtype=np.uint8)
        s[2, 1] = 0x80
        with self.assertRaisesRegex(ValueError, "sign bit"):
            M.repack_modelopt_nvfp4_chunk(w, s, "unit_sign")

        bad_dir = self.root / "bad_sign_model"
        bad_out = self.root / "bad_sign.gguf"
        _build_synthetic_checkpoint(
            bad_dir,
            corrupt_scale_byte=("model.language_model.layers.1.mlp.down_proj.weight_scale", 7, 0x80),
        )
        with self.assertRaisesRegex(ValueError, "sign bit"):
            _quiet(M.convert_model, bad_dir, self.template_gguf, bad_out, self.expected_name)
        self.assertFalse(bad_out.exists())
        self.assertFalse(bad_out.with_suffix(".gguf.tmp").exists())

    def test_weight_scale_nan_byte_rejected(self) -> None:
        w = np.zeros((4, 32), dtype=np.uint8)
        s = np.full((4, 4), 0x38, dtype=np.uint8)
        s[1, 3] = 0x7F
        with self.assertRaisesRegex(ValueError, "NaN"):
            M.repack_modelopt_nvfp4_chunk(w, s, "unit_nan")

        bad_dir = self.root / "bad_nan_model"
        bad_out = self.root / "bad_nan.gguf"
        _build_synthetic_checkpoint(
            bad_dir,
            corrupt_scale_byte=("model.language_model.layers.2.self_attn.q_proj.weight_scale", 3, 0x7F),
        )
        with self.assertRaisesRegex(ValueError, "NaN"):
            _quiet(M.convert_model, bad_dir, self.template_gguf, bad_out, self.expected_name)
        self.assertFalse(bad_out.exists())
        self.assertFalse(bad_out.with_suffix(".gguf.tmp").exists())

    def test_missing_required_tensor_raises(self) -> None:
        missing_key = "model.language_model.layers.1.mlp.up_proj.weight_scale_2"
        bad_dir = self.root / "missing_tensor_model"
        _build_synthetic_checkpoint(bad_dir, omit_keys={missing_key})
        with self.assertRaisesRegex(KeyError, "weight_scale_2"):
            _quiet(M.convert_model, bad_dir, self.template_gguf, self.root / "missing.gguf", self.expected_name)

    def test_corrupted_gguf_payloads_caught(self) -> None:
        _quiet(M.convert_model, self.model_dir, self.template_gguf, self.out_gguf, self.expected_name)
        _, tensors, data_start = M._parse_gguf_index(self.out_gguf)

        # 1. Single nibble flip in blk.2.ffn_down.weight (byte +4 is packed qs[0], outside scale bytes)
        _, _, off_b2 = tensors["blk.2.ffn_down.weight"]
        bad_b2 = self.root / "corrupt_blk2_ffn_down.gguf"
        self._copy_corrupted_byte(self.out_gguf, bad_b2, data_start + off_b2 + 4, 0x01)
        # Default verify skips layer 2, while verify_all catches it
        _quiet(M.verify_gguf, self.model_dir, bad_b2, self.expected_name, verify_all=False)
        with self.assertRaisesRegex(AssertionError, r"blk\.2\.ffn_down\.weight"):
            _quiet(M.verify_gguf, self.model_dir, bad_b2, self.expected_name, verify_all=True)

        # 2. Layer-2 norm and synthetic norm corruptions caught by verify_all
        _, _, off_b2_norm = tensors["blk.2.attn_norm.weight"]
        bad_b2_norm = self.root / "corrupt_blk2_norm.gguf"
        self._copy_corrupted_byte(self.out_gguf, bad_b2_norm, data_start + off_b2_norm + 2, 0x01)
        with self.assertRaisesRegex(AssertionError, r"blk\.2\.attn_norm\.weight"):
            _quiet(M.verify_gguf, self.model_dir, bad_b2_norm, self.expected_name, verify_all=True)

        _, _, off_b2_qn = tensors["blk.2.attn_q_norm.weight"]
        bad_b2_qn = self.root / "corrupt_blk2_qnorm.gguf"
        self._copy_corrupted_byte(self.out_gguf, bad_b2_qn, data_start + off_b2_qn + 2, 0x01)
        with self.assertRaisesRegex(AssertionError, r"blk\.2\.attn_\{q,k\}_norm"):
            _quiet(M.verify_gguf, self.model_dir, bad_b2_qn, self.expected_name, verify_all=True)

        # 3. Default verify_gguf catches corruptions on blk.0.attn_q.weight, output_norm, blk.0.attn_norm,
        #    .scale (bit flip + NaN), and .in_scale (bit flip + NaN)
        default_flip_cases = [
            ("blk.0.attn_q.weight", 4, 0x01, r"blk\.0\.attn_q\.weight"),
            ("output_norm.weight", 2, 0x01, r"output_norm\.weight"),
            ("blk.0.attn_norm.weight", 2, 0x01, r"blk\.0\.attn_norm\.weight"),
            ("blk.0.attn_q.scale", 2, 0x01, r"blk\.0\.attn_q\.scale"),
            ("blk.0.attn_q.in_scale", 2, 0x01, r"blk\.0\.attn_q\.in_scale"),
        ]
        for tname, rel_off, mask, pattern in default_flip_cases:
            with self.subTest(tensor=tname):
                _, _, off = tensors[tname]
                bad = self.root / f"corrupt_{tname.replace('.', '_')}.gguf"
                self._copy_corrupted_byte(self.out_gguf, bad, data_start + off + rel_off, mask)
                with self.assertRaisesRegex(AssertionError, pattern):
                    _quiet(M.verify_gguf, self.model_dir, bad, self.expected_name, verify_all=False)

        # NaN payload injection into .scale and .in_scale must also fail closed
        nan_f32 = struct.pack("<I", 0x7FC00000)
        for tname in ("blk.0.attn_q.scale", "blk.0.attn_q.in_scale"):
            with self.subTest(nan_tensor=tname):
                _, _, off = tensors[tname]
                bad = self.root / f"nan_{tname.replace('.', '_')}.gguf"
                self._copy_corrupted_slice(self.out_gguf, bad, data_start + off, nan_f32)
                with self.assertRaises(AssertionError):
                    _quiet(M.verify_gguf, self.model_dir, bad, self.expected_name, verify_all=False)

        # Invalid UE4M3 scale byte (0x80 sign bit / 0x7F NaN) in GGUF payload must fail closed
        _, _, off_q = tensors["blk.0.attn_q.weight"]
        for bad_byte, tag in [(0x80, "sign"), (0x7F, "nan")]:
            with self.subTest(gguf_bad_scale=tag):
                bad = self.root / f"bad_scale_{tag}.gguf"
                self._copy_corrupted_slice(self.out_gguf, bad, data_start + off_q, bytes([bad_byte]))
                with self.assertRaisesRegex(AssertionError, "invalid UE4M3 scale byte"):
                    _quiet(M.verify_gguf, self.model_dir, bad, self.expected_name, verify_all=False)

        # Corrupted .weight dims in GGUF tensor directory must fail closed
        raw_gguf = self.out_gguf.read_bytes()
        needle = struct.pack("<Q", len(b"blk.0.attn_q.weight")) + b"blk.0.attn_q.weight"
        pos = raw_gguf.index(needle) + len(needle) + 4  # right after n_dims uint32
        bad_dims = self.root / "bad_dims.gguf"
        self._copy_corrupted_slice(self.out_gguf, bad_dims, pos, struct.pack("<Q", 192))
        with self.assertRaisesRegex(AssertionError, r"blk\.0\.attn_q\.weight: dims"):
            _quiet(M.verify_gguf, self.model_dir, bad_dims, self.expected_name, verify_all=False)

    def test_wrong_metadata_name_and_architecture_rejected(self) -> None:
        _quiet(M.convert_model, self.model_dir, self.template_gguf, self.out_gguf, self.expected_name)
        with self.assertRaisesRegex(AssertionError, r"general\.name mismatch"):
            _quiet(M.verify_gguf, self.model_dir, self.out_gguf, "Wrong-Model-Name")

        bad_tpl = self.root / "bad_arch_template.gguf"
        bad_arch_out = self.root / "bad_arch.gguf"
        _write_template_gguf(bad_tpl, architecture="llama", name="template", block_count=4)
        _quiet(M.convert_model, self.model_dir, bad_tpl, bad_arch_out, self.expected_name)
        with self.assertRaisesRegex(AssertionError, r"general\.architecture mismatch"):
            _quiet(M.verify_gguf, self.model_dir, bad_arch_out, self.expected_name)

    def test_verify_all_catches_tensor_inventory_mismatch(self) -> None:
        _quiet(M.convert_model, self.model_dir, self.template_gguf, self.out_gguf, self.expected_name)
        # Checkpoint with an extra input_scale on token_embd -> GGUF is missing token_embd.in_scale
        mod_dir = self.root / "extra_in_scale_model"
        shutil.copytree(self.model_dir, mod_dir)
        s1_path = mod_dir / "model-00001-of-00002.safetensors"
        st = M.SafetensorsDir(mod_dir)
        try:
            s1_tensors = {
                k: (e.dtype, e.shape, st.read_raw(k))
                for k, e in st.entries.items()
                if e.shard == s1_path
            }
        finally:
            st.close()
        extra_key = "model.language_model.embed_tokens.input_scale"
        s1_tensors[extra_key] = ("F32", (), struct.pack("<f", 0.5))
        _write_safetensors(s1_path, s1_tensors)
        idx_path = mod_dir / "model.safetensors.index.json"
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        idx["weight_map"][extra_key] = s1_path.name
        idx_path.write_text(json.dumps(idx, indent=2, sort_keys=True), encoding="utf-8")

        with self.assertRaisesRegex(AssertionError, "tensor inventory mismatch"):
            _quiet(M.verify_gguf, mod_dir, self.out_gguf, self.expected_name, verify_all=True)
        # Default verify also checks token_embd.in_scale when present in checkpoint
        with self.assertRaisesRegex(AssertionError, r"missing tensor in GGUF: token_embd\.in_scale"):
            _quiet(M.verify_gguf, mod_dir, self.out_gguf, self.expected_name, verify_all=False)

    def test_small_layer_counts_default_verify_no_keyerror(self) -> None:
        for n_layers, expected_matrices in [(1, 10), (2, 12)]:
            with self.subTest(n_layers=n_layers):
                mdir = self.root / f"model_{n_layers}l"
                tpl = self.root / f"tpl_{n_layers}l.gguf"
                out = self.root / f"out_{n_layers}l.gguf"
                _build_synthetic_checkpoint(mdir, seed=100 + n_layers, n_layers=n_layers)
                _write_template_gguf(tpl, architecture="muse-glimmer", name="template", block_count=n_layers)
                _quiet(M.convert_model, mdir, tpl, out, self.expected_name)
                _, txt_def = _quiet(M.verify_gguf, mdir, out, self.expected_name, verify_all=False)
                self.assertIn(f"VERIFY PASS: {expected_matrices} matrices + norms bit-exact", txt_def)
                _, txt_all = _quiet(M.verify_gguf, mdir, out, self.expected_name, verify_all=True)
                self.assertIn(f"{2 + 8 * n_layers} matrices + {n_layers} layers norms", txt_all)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Lossless ModelOpt QAT NVFP4 -> PolyStrata GGUF (kTypeNVFP4=40) converter for Muse-Glimmer.

Reads a Hugging Face ModelOpt NVFP4 checkpoint directly from safetensors shards
(pure stdlib + numpy, no torch/safetensors dependency) and streams standard ggml
`block_nvfp4` (type 40, 36 B / 64 elems) payloads sequentially to disk (< 2 GiB RSS).

Verified weight/scale conventions against Muse-Glimmer-1.5-30B-Q8_0.gguf:
  - All 52 layers' `attn_q` and `attn_k` (`weight` and `weight_scale`) apply
    128-row NeoX -> interleaved head permutation (`new[2i]=old[i], new[2i+1]=old[64+i]`).
  - Per-layer norms (`attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`):
    BF16 -> F32 + 1.0f.
  - `output_norm.weight` (`model.language_model.norm.weight`): BF16 -> F32 without +1.0f.
  - Synthetic `blk.L.attn_q_norm.weight` = `[head_dim]` filled with `qk_scale_factor` (3.87f),
    `blk.L.attn_k_norm.weight` = `[head_dim]` filled with `1.0f`.
  - Every NVFP4 matrix writes `<base>.scale` (`F32[1]` = `weight_scale_2`), and every
    projection with `<src>.input_scale` writes `<base>.in_scale` (`F32[1]` = `input_scale`).
  - Fails closed if any FP8 E4M3FN `weight_scale` byte has sign bit (`0x80`) or NaN (`0x7F`).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import struct
import sys
import time
from typing import BinaryIO

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGML_TYPE_F32 = 0
GGML_TYPE_NVFP4 = 40
QK_NVFP4 = 64
BLOCK_NVFP4_BYTES = 36
DEFAULT_ALIGNMENT = 32

_KV_FIXED_SIZES = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}

# E2M1 FP4 nibble decode table (exact 16 values, matching ggml kvalues_mxfp4 / 2)
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_ue4m3_lut() -> np.ndarray:
    """Exact unsigned FP8 E4M3FN decode table (0x00 -> 0.0, 0x7F -> 0.0)."""
    lut = np.zeros(256, dtype=np.float32)
    for x in range(1, 0x7F):
        e = (x >> 3) & 0x0F
        m = x & 0x07
        if e == 0:
            lut[x] = np.float32(m / 512.0)
        else:
            bits = np.uint32(((e + 120) << 23) | (m << 20))
            lut[x] = bits.view(np.float32)
    return lut


_UE4M3_LUT = _build_ue4m3_lut()


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) // align * align


# ------------------------------------------------------------------ GGUF metadata reader
def _read_gguf_str(f: BinaryIO) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_gguf_val(f: BinaryIO, vtype: int) -> None:
    sz = _KV_FIXED_SIZES.get(vtype)
    if sz is not None:
        f.seek(sz, os.SEEK_CUR)
    elif vtype == 8:  # string
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # array
        et, cnt = struct.unpack("<IQ", f.read(12))
        esz = _KV_FIXED_SIZES.get(et)
        if esz is not None:
            f.seek(esz * cnt, os.SEEK_CUR)
        else:
            for _ in range(cnt):
                _skip_gguf_val(f, et)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def read_template_metadata(template_path: pathlib.Path, new_name: str) -> tuple[list[bytes], int]:
    """Read all metadata KV entries verbatim from template GGUF, overriding `general.name`."""
    kvs: list[bytes] = []
    alignment = DEFAULT_ALIGNMENT
    found_name = False
    with template_path.open("rb") as f:
        magic, ver, _n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != GGUF_MAGIC:
            raise ValueError(f"{template_path}: bad GGUF magic {magic!r}")
        if ver < 2:
            raise ValueError(f"{template_path}: unsupported GGUF version {ver}")
        for _ in range(n_kv):
            start = f.tell()
            key = _read_gguf_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_gguf_val(f, vtype)
            end = f.tell()
            if key == "general.name":
                found_name = True
                kb = key.encode("utf-8")
                nb = new_name.encode("utf-8")
                kvs.append(
                    struct.pack("<Q", len(kb)) + kb
                    + struct.pack("<IQ", 8, len(nb)) + nb
                )
            else:
                f.seek(start)
                kvs.append(f.read(end - start))
    if not found_name:
        kb = b"general.name"
        nb = new_name.encode("utf-8")
        kvs.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(nb)) + nb)
    return kvs, alignment


# ------------------------------------------------------------------ Safetensors reader
@dataclasses.dataclass(frozen=True)
class STEntry:
    shard: pathlib.Path
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    nbytes: int


class SafetensorsDir:
    """Zero-dependency random-access safetensors shard reader."""

    def __init__(self, model_dir: pathlib.Path):
        self.model_dir = model_dir
        self.entries: dict[str, STEntry] = {}
        self._handles: dict[pathlib.Path, BinaryIO] = {}

        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            with idx_path.open("r", encoding="utf-8") as f:
                wmap = json.load(f)["weight_map"]
            shard_names = sorted(set(wmap.values()))
        else:
            single = model_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No model.safetensors[.index.json] in {model_dir}")
            shard_names = ["model.safetensors"]

        for sname in shard_names:
            spath = model_dir / sname
            with spath.open("rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            base = 8 + hdr_len
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                off0, off1 = meta["data_offsets"]
                self.entries[k] = STEntry(
                    shard=spath,
                    dtype=meta["dtype"],
                    shape=tuple(int(x) for x in meta["shape"]),
                    data_start=base + int(off0),
                    nbytes=int(off1) - int(off0),
                )

    def close(self) -> None:
        for h in self._handles.values():
            h.close()
        self._handles.clear()

    def _fh(self, shard: pathlib.Path) -> BinaryIO:
        fh = self._handles.get(shard)
        if fh is None:
            fh = shard.open("rb")
            self._handles[shard] = fh
        return fh

    def has(self, key: str) -> bool:
        return key in self.entries

    def entry(self, key: str) -> STEntry:
        if key not in self.entries:
            raise KeyError(f"Missing safetensors key: {key}")
        return self.entries[key]

    def read_raw(self, key: str, row_start: int = 0, row_count: int | None = None) -> bytes:
        e = self.entry(key)
        fh = self._fh(e.shard)
        if row_count is None and row_start == 0:
            fh.seek(e.data_start)
            return fh.read(e.nbytes)
        if not e.shape:
            raise ValueError(f"{key}: cannot slice scalar tensor")
        nrows = e.shape[0]
        if e.nbytes % nrows != 0:
            raise ValueError(f"{key}: nbytes {e.nbytes} not divisible by rows {nrows}")
        row_bytes = e.nbytes // nrows
        n = (nrows - row_start) if row_count is None else row_count
        if row_start < 0 or n < 0 or row_start + n > nrows:
            raise ValueError(f"{key}: slice [{row_start}:{row_start+n}] out of [0:{nrows}]")
        fh.seek(e.data_start + row_start * row_bytes)
        return fh.read(n * row_bytes)

    def read_f32_scalar(self, key: str) -> float:
        e = self.entry(key)
        raw = self.read_raw(key)
        if e.dtype == "F32":
            if len(raw) != 4:
                raise ValueError(f"{key}: expected 4 bytes F32 scalar, got {len(raw)}")
            val = float(struct.unpack("<f", raw)[0])
        elif e.dtype == "BF16":
            if len(raw) != 2:
                raise ValueError(f"{key}: expected 2 bytes BF16 scalar, got {len(raw)}")
            u32 = np.uint32(struct.unpack("<H", raw)[0]) << np.uint32(16)
            val = float(u32.view(np.float32))
        else:
            raise ValueError(f"{key}: unsupported scalar dtype {e.dtype}")
        if not math.isfinite(val) or not (val > 0.0):
            raise ValueError(f"{key}: invalid NVFP4 scalar {val!r} (expected finite positive)")
        return val

    def read_bf16_as_f32(self, key: str) -> np.ndarray:
        e = self.entry(key)
        raw = self.read_raw(key)
        if e.dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(e.shape)
        if e.dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").copy().reshape(e.shape)
        if e.dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(e.shape)
        raise ValueError(f"{key}: unsupported norm dtype {e.dtype}")


# ------------------------------------------------------------------ NVFP4 repack & verify
def _neox_to_interleaved_rows(arr: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    """Permute rows within each `head_dim`-row head: new[2*i]=old[i], new[2*i+1]=old[head_dim/2+i]."""
    half = head_dim // 2
    cols = arr.shape[1]
    if arr.shape[0] != n_heads * head_dim:
        raise ValueError(f"Expected {n_heads * head_dim} rows, got {arr.shape[0]}")
    return (
        arr.reshape(n_heads, 2, half, cols)
        .transpose(0, 2, 1, 3)
        .reshape(n_heads * head_dim, cols)
    )


def repack_modelopt_nvfp4_chunk(
    w_u8: np.ndarray,
    s_u8: np.ndarray,
    name: str,
) -> np.ndarray:
    """Repack ModelOpt adjacent-nibble NVFP4 `(R, K/2)` + FP8 E4M3FN scales `(R, K/16)` -> ggml `block_nvfp4`.

    Fails closed if any scale byte has sign bit (`0x80`) or NaN (`0x7F`).
    Returns contiguous uint8 array of shape `(R, K/64, 36)`.
    """
    rows, half_k = w_u8.shape
    k = half_k * 2
    if k % QK_NVFP4 != 0:
        raise ValueError(f"{name}: K={k} must be divisible by {QK_NVFP4}")
    if s_u8.shape != (rows, k // 16):
        raise ValueError(f"{name}: scale shape {s_u8.shape} != expected {(rows, k // 16)}")

    bad_sign = int(np.count_nonzero(s_u8 & 0x80))
    if bad_sign:
        raise ValueError(f"{name}: {bad_sign} weight_scale bytes have sign bit (0x80) set")
    bad_nan = int(np.count_nonzero(s_u8 == 0x7F))
    if bad_nan:
        raise ValueError(f"{name}: {bad_nan} weight_scale bytes are NaN (0x7F)")

    nb = k // QK_NVFP4
    out = np.empty((rows, nb, BLOCK_NVFP4_BYTES), dtype=np.uint8)
    out[:, :, 0:4] = s_u8.reshape(rows, nb, 4)

    w_blk = w_u8.reshape(rows, nb, 4, 8)
    lo = w_blk[:, :, :, 0:4]
    hi = w_blk[:, :, :, 4:8]
    qs = out[:, :, 4:36].reshape(rows, nb, 4, 8)
    qs[:, :, :, 0::2] = (lo & np.uint8(0x0F)) | ((hi & np.uint8(0x0F)) << np.uint8(4))
    qs[:, :, :, 1::2] = (lo >> np.uint8(4)) | (hi & np.uint8(0xF0))
    return out


def dequant_modelopt_chunk(w_u8: np.ndarray, s_u8: np.ndarray, scale2: float) -> np.ndarray:
    """Reference dequantizer directly from ModelOpt NVFP4 bytes (normalizing -0.0 -> +0.0)."""
    rows, half_k = w_u8.shape
    k = half_k * 2
    lo = _E2M1_LUT[w_u8 & np.uint8(0x0F)]
    hi = _E2M1_LUT[w_u8 >> np.uint8(4)]
    vals = np.empty((rows, k), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    scales = _UE4M3_LUT[s_u8] * np.float32(scale2)
    out = vals.reshape(rows, k // 16, 16) * scales[:, :, None]
    out = out.reshape(rows, k)
    out[out == 0.0] = 0.0  # normalize -0.0 -> +0.0
    return out


def dequant_ggml_nvfp4_chunk(raw_u8: np.ndarray, k: int, scale2: float) -> np.ndarray:
    """Reference dequantizer from ggml `block_nvfp4` bytes (normalizing -0.0 -> +0.0)."""
    nb = k // QK_NVFP4
    blk = raw_u8.reshape(-1, nb, BLOCK_NVFP4_BYTES)
    rows = blk.shape[0]
    scales = _UE4M3_LUT[blk[:, :, 0:4]] * np.float32(scale2)  # (rows, nb, 4)
    qs = blk[:, :, 4:36].reshape(rows, nb, 4, 8)
    lo = _E2M1_LUT[qs & np.uint8(0x0F)]  # (rows, nb, 4, 8) -> elems 0..7
    hi = _E2M1_LUT[qs >> np.uint8(4)]    # (rows, nb, 4, 8) -> elems 8..15
    sub = np.concatenate([lo, hi], axis=-1)  # (rows, nb, 4, 16)
    out = (sub * scales[:, :, :, None]).reshape(rows, k)
    out[out == 0.0] = 0.0  # normalize -0.0 -> +0.0
    return out


# ------------------------------------------------------------------ Tensor plan
@dataclasses.dataclass
class TensorSpec:
    name: str
    gguf_dims: tuple[int, ...]  # dim 0 varies fastest: (n_in, n_out) for 2D
    ggml_type: int
    nbytes: int
    kind: str  # "nvfp4", "scalar_f32", "norm_f32", "const_f32"
    src_prefix: str = ""
    norm_add_one: bool = False
    const_val: float = 0.0
    perm_heads: int = 0
    perm_head_dim: int = 0


def build_tensor_plan(st: SafetensorsDir, tc: dict) -> list[TensorSpec]:
    n_layers = int(tc["num_hidden_layers"])
    hidden_size = int(tc["hidden_size"])
    n_heads = int(tc["num_attention_heads"])
    n_kv_heads = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    qk_scale = float(tc.get("qk_scale_factor", 3.87))

    specs: list[TensorSpec] = []

    def add_nvfp4(gguf_base: str, src_prefix: str, perm_heads: int = 0) -> None:
        w_ent = st.entry(src_prefix + ".weight")
        s_ent = st.entry(src_prefix + ".weight_scale")
        st.entry(src_prefix + ".weight_scale_2")
        if w_ent.dtype != "U8" or len(w_ent.shape) != 2:
            raise ValueError(f"{src_prefix}.weight: expected 2D U8, got {w_ent.dtype} {w_ent.shape}")
        if s_ent.dtype != "F8_E4M3":
            raise ValueError(f"{src_prefix}.weight_scale: expected F8_E4M3, got {s_ent.dtype}")
        n_out, half_in = w_ent.shape
        n_in = half_in * 2
        if n_in % QK_NVFP4 != 0:
            raise ValueError(f"{src_prefix}: n_in={n_in} not divisible by {QK_NVFP4}")
        if s_ent.shape != (n_out, n_in // 16):
            raise ValueError(f"{src_prefix}.weight_scale: shape {s_ent.shape} != {(n_out, n_in // 16)}")
        nbytes = n_out * (n_in // QK_NVFP4) * BLOCK_NVFP4_BYTES
        specs.append(TensorSpec(
            name=gguf_base + ".weight",
            gguf_dims=(n_in, n_out),
            ggml_type=GGML_TYPE_NVFP4,
            nbytes=nbytes,
            kind="nvfp4",
            src_prefix=src_prefix,
            perm_heads=perm_heads,
            perm_head_dim=head_dim if perm_heads else 0,
        ))
        specs.append(TensorSpec(
            name=gguf_base + ".scale",
            gguf_dims=(1,),
            ggml_type=GGML_TYPE_F32,
            nbytes=4,
            kind="scalar_f32",
            src_prefix=src_prefix + ".weight_scale_2",
        ))
        in_scale_key = src_prefix + ".input_scale"
        if st.has(in_scale_key):
            specs.append(TensorSpec(
                name=gguf_base + ".in_scale",
                gguf_dims=(1,),
                ggml_type=GGML_TYPE_F32,
                nbytes=4,
                kind="scalar_f32",
                src_prefix=in_scale_key,
            ))

    def add_norm(gguf_name: str, src_key: str, add_one: bool) -> None:
        e = st.entry(src_key)
        if len(e.shape) != 1:
            raise ValueError(f"{src_key}: expected 1D norm, got {e.shape}")
        n = e.shape[0]
        specs.append(TensorSpec(
            name=gguf_name,
            gguf_dims=(n,),
            ggml_type=GGML_TYPE_F32,
            nbytes=n * 4,
            kind="norm_f32",
            src_prefix=src_key,
            norm_add_one=add_one,
        ))

    def add_const_f32(gguf_name: str, n: int, val: float) -> None:
        specs.append(TensorSpec(
            name=gguf_name,
            gguf_dims=(n,),
            ggml_type=GGML_TYPE_F32,
            nbytes=n * 4,
            kind="const_f32",
            const_val=val,
        ))

    # Top-level tensors
    add_nvfp4("token_embd", "model.language_model.embed_tokens")
    add_norm("output_norm.weight", "model.language_model.norm.weight", add_one=False)
    add_nvfp4("output", "lm_head")

    # Sanity check hidden_size against output_norm
    if st.entry("model.language_model.norm.weight").shape != (hidden_size,):
        raise ValueError("hidden_size mismatch with model.language_model.norm.weight")

    # Per-layer tensors
    for il in range(n_layers):
        lp = f"model.language_model.layers.{il}"
        bp = f"blk.{il}"
        add_norm(f"{bp}.attn_norm.weight", f"{lp}.input_layernorm.weight", add_one=True)
        add_norm(f"{bp}.post_attention_norm.weight", f"{lp}.post_attention_layernorm.weight", add_one=True)
        add_norm(f"{bp}.ffn_norm.weight", f"{lp}.pre_feedforward_layernorm.weight", add_one=True)
        add_norm(f"{bp}.post_ffw_norm.weight", f"{lp}.post_feedforward_layernorm.weight", add_one=True)
        add_const_f32(f"{bp}.attn_q_norm.weight", head_dim, qk_scale)
        add_const_f32(f"{bp}.attn_k_norm.weight", head_dim, 1.0)

        add_nvfp4(f"{bp}.attn_q", f"{lp}.self_attn.q_proj", perm_heads=n_heads)
        add_nvfp4(f"{bp}.attn_k", f"{lp}.self_attn.k_proj", perm_heads=n_kv_heads)
        add_nvfp4(f"{bp}.attn_v", f"{lp}.self_attn.v_proj")
        add_nvfp4(f"{bp}.attn_gate", f"{lp}.self_attn.gate_proj")
        add_nvfp4(f"{bp}.attn_output", f"{lp}.self_attn.o_proj")
        add_nvfp4(f"{bp}.ffn_gate", f"{lp}.mlp.gate_proj")
        add_nvfp4(f"{bp}.ffn_up", f"{lp}.mlp.up_proj")
        add_nvfp4(f"{bp}.ffn_down", f"{lp}.mlp.down_proj")

    return specs


# ------------------------------------------------------------------ Streaming writer
def convert_model(
    model_dir: pathlib.Path,
    template_gguf: pathlib.Path,
    outfile: pathlib.Path,
    name: str,
    chunk_rows: int = 4096,
) -> None:
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")
    t0 = time.monotonic()
    cfg_path = model_dir / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)

    kvs, alignment = read_template_metadata(template_gguf, name)
    st = SafetensorsDir(model_dir)
    try:
        specs = build_tensor_plan(st, tc)

        # Build GGUF header + metadata + tensor directory
        hdr = bytearray()
        hdr += GGUF_MAGIC
        hdr += struct.pack("<I", GGUF_VERSION)
        hdr += struct.pack("<Q", len(specs))
        hdr += struct.pack("<Q", len(kvs))
        for kv in kvs:
            hdr += kv

        offset = 0
        for sp in specs:
            nb = sp.name.encode("utf-8")
            hdr += struct.pack("<Q", len(nb)) + nb
            hdr += struct.pack("<I", len(sp.gguf_dims))
            hdr += struct.pack(f"<{len(sp.gguf_dims)}Q", *sp.gguf_dims)
            hdr += struct.pack("<I", sp.ggml_type)
            hdr += struct.pack("<Q", offset)
            offset = _align_up(offset + sp.nbytes, alignment)

        pad = (-len(hdr)) % alignment
        hdr += b"\0" * pad

        outfile.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = outfile.with_suffix(outfile.suffix + ".tmp")
        total_payload = sum(sp.nbytes for sp in specs)
        written_payload = 0
        print(
            f"[muse_nvfp4_gguf] writing {len(specs)} tensors "
            f"({total_payload / (1024**3):.2f} GiB payload, alignment={alignment}) -> {outfile}",
            flush=True,
        )

        try:
            with tmp_path.open("wb", buffering=8 * 1024 * 1024) as out_f:
                out_f.write(hdr)
                for idx, sp in enumerate(specs):
                    if sp.kind == "scalar_f32":
                        val = st.read_f32_scalar(sp.src_prefix)
                        data = struct.pack("<f", val)
                        out_f.write(data)
                    elif sp.kind == "norm_f32":
                        arr = st.read_bf16_as_f32(sp.src_prefix)
                        if sp.norm_add_one:
                            arr = arr + np.float32(1.0)
                        out_f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
                    elif sp.kind == "const_f32":
                        arr = np.full(sp.gguf_dims, sp.const_val, dtype="<f4")
                        out_f.write(arr.tobytes())
                    elif sp.kind == "nvfp4":
                        n_in, n_out = sp.gguf_dims
                        w_key = sp.src_prefix + ".weight"
                        s_key = sp.src_prefix + ".weight_scale"
                        if sp.perm_heads:
                            # Permute full matrix (Q: 4096 rows ~13.6 MiB, K: 256 rows ~0.85 MiB)
                            w_u8 = np.frombuffer(st.read_raw(w_key), dtype=np.uint8).reshape(n_out, n_in // 2)
                            s_u8 = np.frombuffer(st.read_raw(s_key), dtype=np.uint8).reshape(n_out, n_in // 16)
                            w_u8 = _neox_to_interleaved_rows(w_u8, sp.perm_heads, sp.perm_head_dim)
                            s_u8 = _neox_to_interleaved_rows(s_u8, sp.perm_heads, sp.perm_head_dim)
                            blk = repack_modelopt_nvfp4_chunk(w_u8, s_u8, sp.name)
                            out_f.write(blk.tobytes())
                        else:
                            r0 = 0
                            while r0 < n_out:
                                rc = min(chunk_rows, n_out - r0)
                                w_u8 = np.frombuffer(
                                    st.read_raw(w_key, r0, rc), dtype=np.uint8
                                ).reshape(rc, n_in // 2)
                                s_u8 = np.frombuffer(
                                    st.read_raw(s_key, r0, rc), dtype=np.uint8
                                ).reshape(rc, n_in // 16)
                                blk = repack_modelopt_nvfp4_chunk(w_u8, s_u8, sp.name)
                                out_f.write(blk.tobytes())
                                r0 += rc
                    else:
                        raise ValueError(f"Unknown spec kind {sp.kind}")

                    tpad = (-sp.nbytes) % alignment
                    if tpad:
                        out_f.write(b"\0" * tpad)
                    written_payload += sp.nbytes
                    if (idx + 1) % 200 == 0 or (idx + 1) == len(specs):
                        dt = time.monotonic() - t0
                        print(
                            f"  [{idx + 1}/{len(specs)}] {written_payload / (1024**3):.2f} GiB "
                            f"in {dt:.1f}s ({written_payload / (1024**2) / max(dt, 1e-6):.0f} MiB/s)",
                            flush=True,
                        )

            tmp_path.replace(outfile)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        dt = time.monotonic() - t0
        size_gib = outfile.stat().st_size / (1024**3)
        print(f"[muse_nvfp4_gguf] DONE: {outfile} ({size_gib:.3f} GiB) in {dt:.1f}s", flush=True)
    finally:
        st.close()


# ------------------------------------------------------------------ Verifier
def _parse_gguf_index(path: pathlib.Path) -> tuple[dict[str, object], dict[str, tuple[tuple[int, ...], int, int]], int]:
    meta: dict[str, object] = {}
    tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
    alignment = DEFAULT_ALIGNMENT
    with path.open("rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != GGUF_MAGIC or ver != GGUF_VERSION:
            raise ValueError(f"{path}: unexpected GGUF header {magic!r} v{ver}")
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.name" and vtype == 8:
                meta[key] = _read_gguf_str(f)
            elif key == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
                meta[key] = alignment
            elif key == "general.architecture" and vtype == 8:
                meta[key] = _read_gguf_str(f)
            else:
                _skip_gguf_val(f, vtype)
        for _ in range(n_tensors):
            tname = _read_gguf_str(f)
            if tname in tensors:
                raise ValueError(f"{path}: duplicate tensor name {tname!r}")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors[tname] = (dims, ttype, off)
        data_start = _align_up(f.tell(), alignment)
    return meta, tensors, data_start


def verify_gguf(
    model_dir: pathlib.Path,
    outfile: pathlib.Path,
    expected_name: str,
    chunk_rows: int = 4096,
    verify_all: bool = False,
) -> None:
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")
    t0 = time.monotonic()
    with (model_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])
    n_heads = int(tc["num_attention_heads"])
    n_kv_heads = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    qk_scale = float(tc.get("qk_scale_factor", 3.87))

    meta, tensors, data_start = _parse_gguf_index(outfile)
    if meta.get("general.name") != expected_name:
        raise AssertionError(f"general.name mismatch: {meta.get('general.name')!r} != {expected_name!r}")
    if meta.get("general.architecture") != "muse-glimmer":
        raise AssertionError(f"general.architecture mismatch: {meta.get('general.architecture')!r}")

    if verify_all:
        norm_layers = list(range(n_layers))
        targets: list[tuple[str, str, int]] = [
            ("token_embd", "model.language_model.embed_tokens", 0),
            ("output", "lm_head", 0),
        ]
        for il in range(n_layers):
            lp = f"model.language_model.layers.{il}"
            bp = f"blk.{il}"
            targets.extend([
                (f"{bp}.attn_q", f"{lp}.self_attn.q_proj", n_heads),
                (f"{bp}.attn_k", f"{lp}.self_attn.k_proj", n_kv_heads),
                (f"{bp}.attn_v", f"{lp}.self_attn.v_proj", 0),
                (f"{bp}.attn_gate", f"{lp}.self_attn.gate_proj", 0),
                (f"{bp}.attn_output", f"{lp}.self_attn.o_proj", 0),
                (f"{bp}.ffn_gate", f"{lp}.mlp.gate_proj", 0),
                (f"{bp}.ffn_up", f"{lp}.mlp.up_proj", 0),
                (f"{bp}.ffn_down", f"{lp}.mlp.down_proj", 0),
            ])
    else:
        norm_layers = [0] if n_layers > 0 else []
        targets = [
            ("token_embd", "model.language_model.embed_tokens", 0),
            ("output", "lm_head", 0),
        ]
        if n_layers > 0:
            targets.extend([
                ("blk.0.attn_q", "model.language_model.layers.0.self_attn.q_proj", n_heads),
                ("blk.0.attn_k", "model.language_model.layers.0.self_attn.k_proj", n_kv_heads),
                ("blk.0.attn_v", "model.language_model.layers.0.self_attn.v_proj", 0),
                ("blk.0.attn_gate", "model.language_model.layers.0.self_attn.gate_proj", 0),
                ("blk.0.attn_output", "model.language_model.layers.0.self_attn.o_proj", 0),
                ("blk.0.ffn_gate", "model.language_model.layers.0.mlp.gate_proj", 0),
                ("blk.0.ffn_up", "model.language_model.layers.0.mlp.up_proj", 0),
                ("blk.0.ffn_down", "model.language_model.layers.0.mlp.down_proj", 0),
            ])
        if n_layers > 3:
            targets.extend([
                ("blk.3.attn_q", "model.language_model.layers.3.self_attn.q_proj", n_heads),
                ("blk.3.attn_k", "model.language_model.layers.3.self_attn.k_proj", n_kv_heads),
            ])
        elif n_layers > 1:
            extra = n_layers - 1
            targets.extend([
                (f"blk.{extra}.attn_q", f"model.language_model.layers.{extra}.self_attn.q_proj", n_heads),
                (f"blk.{extra}.attn_k", f"model.language_model.layers.{extra}.self_attn.k_proj", n_kv_heads),
            ])

    st = SafetensorsDir(model_dir)
    worst_abs = 0.0
    try:
        if verify_all:
            expected_specs = build_tensor_plan(st, tc)
            expected_names = {sp.name for sp in expected_specs}
            got_names = set(tensors.keys())
            if len(tensors) != len(expected_specs) or got_names != expected_names:
                missing = sorted(expected_names - got_names)
                extra_t = sorted(got_names - expected_names)
                raise AssertionError(
                    f"tensor inventory mismatch: got {len(tensors)}, expected {len(expected_specs)} "
                    f"(missing={missing[:5]}, extra={extra_t[:5]})"
                )

        with outfile.open("rb") as gf:
            # Verify norms & synthetic Q/K norms
            def read_f32_tensor(tname: str, expected_dims: tuple[int, ...] | None = None) -> np.ndarray:
                if tname not in tensors:
                    raise AssertionError(f"missing tensor in GGUF: {tname}")
                dims, ttype, off = tensors[tname]
                if ttype != GGML_TYPE_F32:
                    raise AssertionError(f"{tname}: expected F32, got {ttype}")
                if expected_dims is not None and dims != expected_dims:
                    raise AssertionError(f"{tname}: dims {dims} != expected {expected_dims}")
                n = int(np.prod(dims))
                expected_bytes = n * 4
                gf.seek(data_start + off)
                raw = gf.read(expected_bytes)
                if len(raw) != expected_bytes:
                    raise AssertionError(f"{tname}: truncated F32 payload ({len(raw)} != {expected_bytes})")
                return np.frombuffer(raw, dtype="<f4").copy().reshape(dims)

            def check_f32_scalar(tname: str, ref_val: float) -> float:
                arr = read_f32_tensor(tname, expected_dims=(1,))
                val = float(arr[0])
                ref_arr = np.array([ref_val], dtype="<f4")
                if not math.isfinite(val) or not np.array_equal(arr, ref_arr) or arr.tobytes() != ref_arr.tobytes():
                    raise AssertionError(f"{tname}: {val!r} != {ref_val!r}")
                return val

            out_norm_ref = st.read_bf16_as_f32("model.language_model.norm.weight")
            out_norm_gg = read_f32_tensor("output_norm.weight", expected_dims=out_norm_ref.shape)
            err_on = float(np.max(np.abs(out_norm_gg - out_norm_ref)))
            if not (err_on == 0.0):
                raise AssertionError(f"output_norm.weight mismatch: max_abs={err_on}")

            ref_q_norm = np.full((head_dim,), qk_scale, dtype="<f4")
            ref_k_norm = np.full((head_dim,), 1.0, dtype="<f4")
            for il in norm_layers:
                lp = f"model.language_model.layers.{il}"
                bp = f"blk.{il}"
                for gname, skey in [
                    (f"{bp}.attn_norm.weight", f"{lp}.input_layernorm.weight"),
                    (f"{bp}.post_attention_norm.weight", f"{lp}.post_attention_layernorm.weight"),
                    (f"{bp}.ffn_norm.weight", f"{lp}.pre_feedforward_layernorm.weight"),
                    (f"{bp}.post_ffw_norm.weight", f"{lp}.post_feedforward_layernorm.weight"),
                ]:
                    ref = st.read_bf16_as_f32(skey) + np.float32(1.0)
                    got = read_f32_tensor(gname, expected_dims=ref.shape)
                    err = float(np.max(np.abs(got - ref)))
                    if not (err == 0.0):
                        raise AssertionError(f"{gname} mismatch: max_abs={err}")

                qn = read_f32_tensor(f"{bp}.attn_q_norm.weight", expected_dims=(head_dim,))
                kn = read_f32_tensor(f"{bp}.attn_k_norm.weight", expected_dims=(head_dim,))
                if not np.array_equal(qn, ref_q_norm) or not np.array_equal(kn, ref_k_norm):
                    raise AssertionError(f"{bp}.attn_{{q,k}}_norm synthetic value mismatch")

            # Verify bit-exact NVFP4 dequantization across all rows of every target tensor
            for gguf_base, src_prefix, perm_heads in targets:
                wname = gguf_base + ".weight"
                sname = gguf_base + ".scale"
                if wname not in tensors:
                    raise AssertionError(f"missing tensor in GGUF: {wname}")
                dims, ttype, off = tensors[wname]
                if ttype != GGML_TYPE_NVFP4:
                    raise AssertionError(f"{wname}: expected type 40, got {ttype}")
                w_ent = st.entry(src_prefix + ".weight")
                if len(w_ent.shape) != 2:
                    raise AssertionError(f"{src_prefix}.weight: expected 2D shape, got {w_ent.shape}")
                expected_n_out, half_in = w_ent.shape
                expected_dims = (half_in * 2, expected_n_out)
                if dims != expected_dims:
                    raise AssertionError(f"{wname}: dims {dims} != expected {expected_dims}")
                n_in, n_out = dims
                if n_in % QK_NVFP4 != 0:
                    raise AssertionError(f"{wname}: n_in={n_in} not divisible by {QK_NVFP4}")

                scale2_ref = st.read_f32_scalar(src_prefix + ".weight_scale_2")
                scale2_gg = check_f32_scalar(sname, scale2_ref)

                in_scale_src = src_prefix + ".input_scale"
                in_scale_gg = gguf_base + ".in_scale"
                if st.has(in_scale_src):
                    in_ref = st.read_f32_scalar(in_scale_src)
                    check_f32_scalar(in_scale_gg, in_ref)
                elif in_scale_gg in tensors:
                    raise AssertionError(f"{in_scale_gg}: unexpected in_scale tensor")

                row_bytes_gg = (n_in // QK_NVFP4) * BLOCK_NVFP4_BYTES
                tensor_max = 0.0
                if perm_heads:
                    expected_bytes = n_out * row_bytes_gg
                    gf.seek(data_start + off)
                    raw_bytes = gf.read(expected_bytes)
                    if len(raw_bytes) != expected_bytes:
                        raise AssertionError(
                            f"{wname}: truncated payload ({len(raw_bytes)} != {expected_bytes})"
                        )
                    raw_gg = np.frombuffer(raw_bytes, dtype=np.uint8)
                    blk_scales = raw_gg.reshape(n_out, n_in // QK_NVFP4, BLOCK_NVFP4_BYTES)[:, :, 0:4]
                    if np.any(blk_scales & np.uint8(0x80)) or np.any(blk_scales == np.uint8(0x7F)):
                        raise AssertionError(
                            f"{wname}: invalid UE4M3 scale byte in GGUF payload (sign bit or NaN)"
                        )
                    deq_gg = dequant_ggml_nvfp4_chunk(raw_gg, n_in, scale2_gg)

                    w_u8 = np.frombuffer(st.read_raw(src_prefix + ".weight"), dtype=np.uint8).reshape(n_out, n_in // 2)
                    s_u8 = np.frombuffer(st.read_raw(src_prefix + ".weight_scale"), dtype=np.uint8).reshape(n_out, n_in // 16)
                    w_u8 = _neox_to_interleaved_rows(w_u8, perm_heads, head_dim)
                    s_u8 = _neox_to_interleaved_rows(s_u8, perm_heads, head_dim)
                    deq_ref = dequant_modelopt_chunk(w_u8, s_u8, scale2_ref)
                    tensor_max = float(np.max(np.abs(deq_gg - deq_ref)))
                else:
                    r0 = 0
                    while r0 < n_out:
                        rc = min(chunk_rows, n_out - r0)
                        expected_bytes = rc * row_bytes_gg
                        gf.seek(data_start + off + r0 * row_bytes_gg)
                        raw_bytes = gf.read(expected_bytes)
                        if len(raw_bytes) != expected_bytes:
                            raise AssertionError(
                                f"{wname}: truncated payload at row {r0} ({len(raw_bytes)} != {expected_bytes})"
                            )
                        raw_gg = np.frombuffer(raw_bytes, dtype=np.uint8)
                        blk_scales = raw_gg.reshape(rc, n_in // QK_NVFP4, BLOCK_NVFP4_BYTES)[:, :, 0:4]
                        if np.any(blk_scales & np.uint8(0x80)) or np.any(blk_scales == np.uint8(0x7F)):
                            raise AssertionError(
                                f"{wname}: invalid UE4M3 scale byte in GGUF payload (sign bit or NaN)"
                            )
                        deq_gg = dequant_ggml_nvfp4_chunk(raw_gg, n_in, scale2_gg)

                        w_u8 = np.frombuffer(
                            st.read_raw(src_prefix + ".weight", r0, rc), dtype=np.uint8
                        ).reshape(rc, n_in // 2)
                        s_u8 = np.frombuffer(
                            st.read_raw(src_prefix + ".weight_scale", r0, rc), dtype=np.uint8
                        ).reshape(rc, n_in // 16)
                        deq_ref = dequant_modelopt_chunk(w_u8, s_u8, scale2_ref)
                        c_err = float(np.max(np.abs(deq_gg - deq_ref)))
                        if not math.isfinite(c_err) or c_err > tensor_max:
                            tensor_max = c_err
                        r0 += rc

                if not math.isfinite(tensor_max) or tensor_max > worst_abs:
                    worst_abs = tensor_max
                print(
                    f"  [verify] {wname:24s} shape=[{n_in:5d}, {n_out:6d}] "
                    f"scale2={scale2_gg:.6e} max_abs={tensor_max:.1f}",
                    flush=True,
                )
                if not (tensor_max == 0.0):
                    raise AssertionError(f"{wname}: dequant mismatch max_abs={tensor_max}")

        dt = time.monotonic() - t0
        scope = (
            f"all {len(tensors)} tensors ({len(targets)} matrices + {len(norm_layers)} layers norms)"
            if verify_all
            else f"{len(targets)} matrices + norms"
        )
        print(
            f"[muse_nvfp4_gguf] VERIFY PASS: {scope} bit-exact "
            f"(max_abs={worst_abs:.1f}) in {dt:.1f}s",
            flush=True,
        )
    finally:
        st.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lossless ModelOpt NVFP4 -> Muse-Glimmer GGUF converter")
    ap.add_argument("--model", required=True, type=pathlib.Path, help="ModelOpt NVFP4 checkpoint directory")
    ap.add_argument(
        "--template-gguf",
        type=pathlib.Path,
        help="Template GGUF for metadata/tokenizer (required unless --verify-only)",
    )
    ap.add_argument("--outfile", required=True, type=pathlib.Path, help="Output NVFP4 GGUF path")
    ap.add_argument("--name", default="Muse-Glimmer-1.5-30B-NVFP4", help="general.name value in output GGUF")
    ap.add_argument("--chunk-rows", type=int, default=4096, help="Row chunk size for streaming conversion")
    ap.add_argument("--verify", action="store_true", help="Verify bit-exact dequantization parity after writing")
    ap.add_argument(
        "--verify-all",
        action="store_true",
        help="Verify every layer and tensor bit-exact after writing (implies --verify)",
    )
    ap.add_argument("--verify-only", action="store_true", help="Skip conversion and only verify existing --outfile")
    args = ap.parse_args(argv)

    if not args.verify_only:
        if args.template_gguf is None:
            ap.error("--template-gguf is required unless --verify-only is set")
        convert_model(args.model, args.template_gguf, args.outfile, args.name, chunk_rows=args.chunk_rows)
    if args.verify or args.verify_all or args.verify_only:
        verify_gguf(
            args.model,
            args.outfile,
            args.name,
            chunk_rows=args.chunk_rows,
            verify_all=args.verify_all,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

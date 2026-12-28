#!/usr/bin/env python3
"""terminal/tools/nvfp4_poly_pack.py - Lossless ModelOpt NVFP4 HF Safetensors -> strata-poly GGUF converter & verifier.

    python terminal/tools/nvfp4_poly_pack.py inspect --model <HF ModelOpt NVFP4 dir> [--json]
    python terminal/tools/nvfp4_poly_pack.py convert --model <HF ModelOpt NVFP4 dir> --outfile <model.gguf> [options]
    python terminal/tools/nvfp4_poly_pack.py verify  --model <HF ModelOpt NVFP4 dir> --gguf <model.gguf> [options]

Pure Python stdlib + numpy (zero torch, transformers, or safetensors dependency).

Key invariants:
  * Strictly Experts-Only NVFP4: ONLY trunk routed experts (`blk.0..(n_layers-1).ffn_{gate,up,down}_exps.weight`)
    are packed as GGML_TYPE_NVFP4 (40) with per-expert F32 `.scale` tensors (`weight_scale_2`). Dense, attention,
    GDN, hyper-connection, router, shared expert, embedding, output, PLE, and MTP tensors are NEVER NVFP4.
  * Fail-closed lossless NVFP4 repack: ModelOpt adjacent nibbles + FP8 E4M3FN block-16 scales (plain or NVIDIA CSF)
    are bit-exact repacked into ggml block_nvfp4 (36 B / 64 elems). Any scale byte with sign bit set (0x80) or NaN
    (0x7F) raises ValueError immediately.
  * Streaming I/O: multi-GB tensors (embed_tokens, lm_head, routed experts, MTP experts, PLE n-gram shards) are
    streamed directly from safetensors slices into `.part` files and atomically renamed on completion.
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    # Avoid CPython WMI access violation in worker threads when WMI refuses access.
    sys.modules["_wmi"] = None

import argparse
import base64
import ctypes
import errno
import json
import math
import os
import pathlib
import shutil
import struct
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nvfp4_local_pack import (  # noqa: E402
    CSF_EXC,
    CSF_FIXED,
    Checkpoint,
    E2M1,
    csf_decode,
    e4m3_table,
    nvfp4_dequant,
)
from strata_gguf import (  # noqa: E402
    GGMLQuantizationType,
    GGML_QUANT_SIZES,
    GGUFReader,
    GGUFValueType,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
)
from strata_quants import dequantize, quantize  # noqa: E402
from strata_tokenizer import BYTE_TO_UNICODE  # noqa: E402

Q = GGMLQuantizationType
VT = GGUFValueType

_DISK_MARGIN_BYTES = 128 * 1024 * 1024  # 128 MiB pre-flight headroom
_E4M3_LUT = e4m3_table()

_ST_DTYPE_INFO: dict[str, tuple[str, int]] = {
    "F64": ("<f8", 8),
    "F32": ("<f4", 4),
    "F16": ("<f2", 2),
    "BF16": ("<u2", 2),
    "I64": ("<i8", 8),
    "U64": ("<u8", 8),
    "I32": ("<i4", 4),
    "U32": ("<u4", 4),
    "I16": ("<i2", 2),
    "U16": ("<u2", 2),
    "I8": ("<i1", 1),
    "U8": ("<u1", 1),
    "F8_E4M3": ("<u1", 1),
    "BOOL": ("<u1", 1),
}

_DTYPE_FROM_NAME: dict[str, GGMLQuantizationType] = {
    "q8_0": Q.Q8_0,
    "bf16": Q.BF16,
    "q5_0": Q.Q5_0,
    "q4_0": Q.Q4_0,
    "f32": Q.F32,
    "f16": Q.F16,
}

# PLE table types supported by strata-poly (engine/src/poly/qwen4.cpp). Q.NVFP4 (Experts-Only redline) and Q.I8 are forbidden.
_SUPPORTED_PLE_GGUF_TYPES: frozenset[GGMLQuantizationType] = frozenset({
    Q.F32,
    Q.F16,
    Q.BF16,
    Q.Q8_0,
    Q.Q4_0,
    Q.Q4_1,
    Q.Q5_0,
    Q.Q5_1,
    Q.Q2_K,
    Q.Q3_K,
    Q.Q4_K,
    Q.Q5_K,
    Q.Q6_K,
    Q.IQ4_NL,
    Q.IQ4_XS,
    Q.IQ3_XXS,
    Q.IQ3_S,
    Q.IQ2_XXS,
    Q.IQ2_XS,
    Q.IQ2_S,
    Q.IQ1_S,
    Q.IQ1_M,
})

_SUPPORTED_PLE_SRC_DTYPES: frozenset[str] = frozenset({"F8_E4M3", "BF16", "F16", "F32"})

_GGUF_SCALAR_FMT: dict[GGUFValueType, str] = {
    VT.UINT8: "B",
    VT.INT8: "b",
    VT.UINT16: "H",
    VT.INT16: "h",
    VT.UINT32: "I",
    VT.INT32: "i",
    VT.FLOAT32: "f",
    VT.BOOL: "?",
    VT.UINT64: "Q",
    VT.INT64: "q",
    VT.FLOAT64: "d",
}


# -------------------------------------------------------------------------------------- streaming safetensors access
class StreamingCheckpoint(Checkpoint):
    """Low-RAM streaming reader over safetensors shards, extending nvfp4_local_pack.Checkpoint."""

    def __enter__(self) -> "StreamingCheckpoint":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        for fh in list(self._fh.values()):
            try:
                fh.close()
            except OSError:
                pass
        self._fh.clear()

    @property
    def prefix(self) -> str:
        if "model.language_model.embed_tokens.weight" in self:
            return "model.language_model."
        return "model."

    def _open_shard(self, fn: str):
        fh = self._fh.get(fn)
        if fh is None:
            fh = self._fh[fn] = open(self.dir / fn, "rb")
        return fh

    def read_slice(self, name: str, row_start: int, row_count: int) -> np.ndarray:
        """Read rows [row_start : row_start + row_count] along axis 0 directly via seek + readinto."""
        fn, dt, shape, a, b = self.meta[name]
        if dt not in _ST_DTYPE_INFO:
            raise ValueError(f"{name}: unsupported safetensors dtype {dt!r}")
        if not shape:
            raise ValueError(f"{name}: cannot slice 0-D scalar tensor")
        np_dt, itemsize = _ST_DTYPE_INFO[dt]
        total_rows = int(shape[0])
        if row_start < 0 or row_count < 0 or row_start + row_count > total_rows:
            raise IndexError(
                f"{name}: slice [{row_start}:{row_start + row_count}] out of bounds for axis-0 size {total_rows}"
            )
        row_elems = 1
        for d in shape[1:]:
            row_elems *= int(d)
        row_bytes = row_elems * itemsize
        expected_total = total_rows * row_bytes
        if b - a != expected_total:
            raise ValueError(f"{name}: byte range {b - a} != shape {shape} * {itemsize} ({expected_total})")
        nbytes = row_count * row_bytes
        buf = np.empty(nbytes, dtype=np.uint8)
        if nbytes > 0:
            fh = self._open_shard(fn)
            off = a + row_start * row_bytes
            fh.seek(off)
            got = fh.readinto(buf)
            if got != nbytes:
                raise EOFError(f"{name}: shard {fn} ended early at offset {off} (got {got}/{nbytes} bytes)")
        return buf.view(np.dtype(np_dt)).reshape((row_count, *shape[1:]))

    def read_bf16_as_f32(
        self, name: str, row_start: int = 0, row_count: int | None = None
    ) -> np.ndarray:
        """Read a BF16, F32, or F16 tensor (or axis-0 row slice) as float32."""
        _, dt, shape, _, _ = self.meta[name]
        if not shape:
            if row_start != 0 or row_count not in (None, 1):
                raise ValueError(f"{name}: invalid slice on scalar tensor")
            raw = self.raw(name)
            if dt == "BF16":
                u16 = raw.view("<u2").reshape(())
                return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            if dt == "F32":
                return raw.view("<f4").reshape(()).astype(np.float32, copy=False)
            if dt == "F16":
                return raw.view("<f2").reshape(()).astype(np.float32)
            raise ValueError(f"{name}: expected BF16/F32/F16, got {dt}")
        if row_count is None:
            row_count = int(shape[0]) - row_start
        arr = self.read_slice(name, row_start, row_count)
        if dt == "BF16":
            return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
        if dt == "F32":
            return arr.astype(np.float32, copy=False)
        if dt == "F16":
            return arr.astype(np.float32)
        raise ValueError(f"{name}: expected BF16/F32/F16, got {dt}")

    def read_f32_scalar(self, name: str) -> float:
        """Read an F32 or BF16 scalar ([] or [1]) and validate finiteness and positivity."""
        _, dt, shape, _, _ = self.meta[name]
        if shape not in ([], [1]):
            raise ValueError(f"{name}: expected scalar shape [] or [1], got {shape}")
        raw = self.raw(name)
        if dt == "F32":
            val = float(raw.view("<f4").reshape(-1)[0])
        elif dt == "BF16":
            u16 = raw.view("<u2").reshape(-1)[0]
            val = float((np.uint32(u16) << np.uint32(16)).view(np.float32))
        else:
            raise ValueError(f"{name}: expected F32 or BF16 scalar, got {dt}")
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(f"{name}: invalid positive finite scale {val!r}")
        return val

    def read_i64(self, name: str) -> np.ndarray:
        """Read an exact integer array as int64 (never cast through float32)."""
        _, dt, shape, _, _ = self.meta[name]
        raw = self.raw(name)
        if dt == "I64":
            return raw.view("<i8").reshape(shape).copy()
        if dt == "U64":
            arr_u64 = raw.view("<u8").reshape(shape)
            if arr_u64.size and int(arr_u64.max()) >= (1 << 63):
                raise ValueError(f"{name}: U64 value exceeds signed int64 range")
            return arr_u64.astype(np.int64)
        if dt == "I32":
            return raw.view("<i4").reshape(shape).astype(np.int64)
        if dt == "U32":
            return raw.view("<u4").reshape(shape).astype(np.int64)
        raise ValueError(f"{name}: expected integer dtype (I64/U64/I32/U32), got {dt}")


# -------------------------------------------------------------------------------------- lossless NVFP4 repack
def _validate_nvfp4_pair(
    weight_u8: np.ndarray,
    scale_u8: np.ndarray,
    name: str,
    *,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
) -> tuple[int, int]:
    """Fail-closed validation of ModelOpt NVFP4 (weight_u8, scale_u8) tensors. Returns (M, K)."""
    if weight_u8.dtype != np.uint8 or weight_u8.ndim != 2:
        raise ValueError(f"{name}: expected 2D uint8 weight, got {weight_u8.dtype} {weight_u8.shape}")
    if scale_u8.dtype != np.uint8 or scale_u8.ndim != 2:
        raise ValueError(f"{name}: expected 2D uint8 scale, got {scale_u8.dtype} {scale_u8.shape}")
    m, half_k = weight_u8.shape
    k = half_k * 2
    if k <= 0 or (k % 64) != 0:
        raise ValueError(f"{name}: inner dim K={k} must be a positive multiple of 64")
    if expected_rows is not None and m != expected_rows:
        raise ValueError(f"{name}: row dim M={m} != expected {expected_rows}")
    if expected_cols is not None and (expected_cols % 2 != 0 or half_k != expected_cols // 2):
        raise ValueError(f"{name}: weight shape {weight_u8.shape} != expected ({expected_rows or m}, {expected_cols // 2})")
    if scale_u8.shape != (m, k // 16):
        raise ValueError(f"{name}: scale shape {scale_u8.shape} != expected ({m}, {k // 16})")

    n_sign = int(np.count_nonzero(scale_u8 & np.uint8(0x80)))
    n_nan = int(np.count_nonzero((scale_u8 & np.uint8(0x7F)) == np.uint8(0x7F)))
    if n_sign or n_nan:
        raise ValueError(
            f"{name}: invalid NVFP4 scale bytes (fail-closed): sign_bit_set={n_sign}, nan={n_nan}"
        )
    return m, k


def repack_modelopt_nvfp4(
    weight_u8: np.ndarray,
    scale_u8: np.ndarray,
    name: str,
    *,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
) -> np.ndarray:
    """Bit-exact fail-closed repack from ModelOpt NVFP4 -> ggml block_nvfp4 (36 B / 64 elems).

    weight_u8: uint8 [M, K // 2]  (elem 2j in low nibble, 2j+1 in high nibble)
    scale_u8:  uint8 [M, K // 16] (FP8 E4M3FN block-16 scales; MUST have sign=0 and not NaN 0x7F)
    Returns uint8 [M, (K // 64) * 36].
    """
    m, k = _validate_nvfp4_pair(
        weight_u8, scale_u8, name, expected_rows=expected_rows, expected_cols=expected_cols
    )

    w_blk = np.ascontiguousarray(weight_u8).reshape(m, k // 16, 8)
    lo = w_blk[:, :, 0:4]
    hi = w_blk[:, :, 4:8]
    qs = np.empty_like(w_blk)
    qs[:, :, 0::2] = (lo & np.uint8(0x0F)) | ((hi & np.uint8(0x0F)) << np.uint8(4))
    qs[:, :, 1::2] = (lo >> np.uint8(4)) | (hi & np.uint8(0xF0))

    nb = k // 64
    out = np.empty((m, nb, 36), dtype=np.uint8)
    out[:, :, :4] = np.ascontiguousarray(scale_u8).reshape(m, nb, 4)
    out[:, :, 4:] = qs.reshape(m, nb, 32)
    return out.reshape(m, nb * 36)


def _read_nvfp4_scale_u8(ck: StreamingCheckpoint, base: str) -> np.ndarray:
    """Read block-16 FP8 E4M3 scale bytes, supporting both plain weight_scale and NVIDIA CSF streams."""
    plain = base + "weight_scale"
    if plain in ck:
        dt = ck.dtype(plain)
        if dt not in ("F8_E4M3", "U8"):
            raise ValueError(f"{plain}: expected F8_E4M3 or U8 scale, got {dt}")
        return ck.array(plain, np.uint8)
    fix = plain + CSF_FIXED
    exc = plain + CSF_EXC
    if fix in ck and exc in ck:
        if ck.dtype(fix) != "U8":
            raise ValueError(f"{fix}: expected U8 CSF fixed stream, got {ck.dtype(fix)}")
        if ck.dtype(exc) != "U32":
            raise ValueError(f"{exc}: expected U32 CSF exceptions stream, got {ck.dtype(exc)}")
        return csf_decode(ck.array(fix, np.uint8), ck.array(exc, np.uint32))
    raise KeyError(f"missing NVFP4 weight_scale (plain or CSF) for {base}")


def _is_nvfp4_tensor(ck: StreamingCheckpoint, base: str) -> bool:
    w = base + "weight"
    if w not in ck or ck.dtype(w) != "U8":
        return False
    plain = base + "weight_scale"
    return (plain in ck) or ((plain + CSF_FIXED) in ck and (plain + CSF_EXC) in ck)


# -------------------------------------------------------------------------------------- GDN V-head reorder
def _reorder_v_heads(arr: np.ndarray, axis: int, nk: int, nv_per_k: int, hd: int) -> np.ndarray:
    """Reorder V heads from HF grouped order [nk, nv_per_k, hd] to ggml tiled order [nv_per_k, nk, hd]."""
    if nk <= 0 or nv_per_k <= 1:
        return arr
    shape = list(arr.shape)
    if axis < 0:
        axis += len(shape)
    if shape[axis] != nk * nv_per_k * hd:
        raise ValueError(f"_reorder_v_heads: axis {axis} size {shape[axis]} != {nk}*{nv_per_k}*{hd}")
    new_shape = shape[:axis] + [nk, nv_per_k, hd] + shape[axis + 1 :]
    perm = list(range(len(new_shape)))
    perm[axis], perm[axis + 1] = perm[axis + 1], perm[axis]
    return np.ascontiguousarray(arr.reshape(new_shape).transpose(perm).reshape(shape))


# -------------------------------------------------------------------------------------- streaming GGUF v3 writer
@dataclass
class _TensorPlan:
    name: str
    gguf_dims: tuple[int, ...]
    qtype: GGMLQuantizationType
    nbytes: int
    offset: int


def _gguf_pad(n: int, align: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    return ((n + align - 1) // align) * align


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_val(val: Any, vtype: GGUFValueType, add_vtype: bool, sub_type: GGUFValueType | None = None) -> bytes:
    out = bytearray()
    if add_vtype:
        out += struct.pack("<I", int(vtype))
    if vtype == VT.STRING:
        enc = val.encode("utf-8") if isinstance(val, str) else bytes(val)
        out += struct.pack("<Q", len(enc)) + enc
    elif vtype in _GGUF_SCALAR_FMT:
        fmt = ("" if vtype == VT.BOOL else "<") + _GGUF_SCALAR_FMT[vtype]
        out += struct.pack(fmt, val)
    elif vtype == VT.ARRAY:
        if sub_type is None:
            raise ValueError("ARRAY KV requires explicit sub_type")
        out += struct.pack("<I", int(sub_type)) + struct.pack("<Q", len(val))
        if len(val) > 0:
            if sub_type == VT.STRING:
                for item in val:
                    enc = item.encode("utf-8") if isinstance(item, str) else bytes(item)
                    out += struct.pack("<Q", len(enc)) + enc
            elif sub_type == VT.BOOL:
                out += bytes(1 if x else 0 for x in val)
            elif sub_type in _GGUF_SCALAR_FMT:
                out += struct.pack(f"<{len(val)}{_GGUF_SCALAR_FMT[sub_type]}", *val)
            else:
                raise ValueError(f"unsupported GGUF array sub_type {sub_type}")
    else:
        raise ValueError(f"unsupported GGUF value type {vtype}")
    return bytes(out)


def _tensor_nbytes(gguf_dims: Sequence[int], qtype: GGMLQuantizationType) -> int:
    if not gguf_dims:
        raise ValueError("tensor must have at least 1 dimension")
    block_elems, block_bytes = GGML_QUANT_SIZES[qtype]
    ne0 = int(gguf_dims[0])
    if ne0 % block_elems != 0:
        raise ValueError(f"ne0={ne0} not divisible by {qtype.name} block size {block_elems}")
    total_elems = 1
    for d in gguf_dims:
        total_elems *= int(d)
    return (total_elems // block_elems) * block_bytes


def _atomic_replace(src_part: pathlib.Path, dst: pathlib.Path) -> None:
    """Atomically replace dst with src_part, handling cross-filesystem EXDEV safely."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src_part, dst)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    staged = dst.with_name(dst.name + ".part")
    try:
        with open(src_part, "rb") as rf, open(staged, "wb") as wf:
            shutil.copyfileobj(rf, wf, length=16 * 1024 * 1024)
            wf.flush()
            os.fsync(wf.fileno())
        os.replace(staged, dst)
    except Exception:
        try:
            if staged.exists():
                staged.unlink()
        except OSError:
            pass
        raise
    finally:
        try:
            if src_part.exists():
                src_part.unlink()
        except OSError:
            pass


class StreamingGGUFWriter:
    """Two-phase streaming GGUF v3 writer: declare metadata & tensor specs upfront, then stream payloads."""

    def __init__(
        self,
        outfile: pathlib.Path,
        tmp_dir: pathlib.Path | None = None,
        alignment: int = GGUF_DEFAULT_ALIGNMENT,
    ):
        self.outfile = pathlib.Path(outfile)
        self.tmp_dir = pathlib.Path(tmp_dir) if tmp_dir is not None else None
        self.alignment = alignment
        self.kvs: list[tuple[str, Any, GGUFValueType, GGUFValueType | None]] = []
        self._kv_index: dict[str, int] = {}
        self.tensors: list[_TensorPlan] = []
        self._tensor_names: set[str] = set()
        self._next_offset = 0
        self._fh = None
        self._part_path: pathlib.Path | None = None
        self._cur_idx = 0
        self._cur_written = 0
        self._in_tensor = False
        self._data_offset = 0

    def add_kv(
        self,
        key: str,
        value: Any,
        vtype: GGUFValueType,
        sub_type: GGUFValueType | None = None,
    ) -> None:
        entry = (key, value, GGUFValueType(vtype), None if sub_type is None else GGUFValueType(sub_type))
        if key in self._kv_index:
            self.kvs[self._kv_index[key]] = entry
        else:
            self._kv_index[key] = len(self.kvs)
            self.kvs.append(entry)

    def add_string(self, key: str, val: str) -> None:
        self.add_kv(key, val, VT.STRING)

    def add_uint16(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), VT.UINT16)

    def add_uint32(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), VT.UINT32)

    def add_int32(self, key: str, val: int) -> None:
        self.add_kv(key, int(val), VT.INT32)

    def add_float32(self, key: str, val: float) -> None:
        self.add_kv(key, float(val), VT.FLOAT32)

    def add_bool(self, key: str, val: bool) -> None:
        self.add_kv(key, bool(val), VT.BOOL)

    def add_array(self, key: str, val: Sequence[Any], sub_type: GGUFValueType) -> None:
        self.add_kv(key, list(val), VT.ARRAY, sub_type=sub_type)

    def add_tensor_spec(self, name: str, gguf_dims: Sequence[int], qtype: GGMLQuantizationType) -> _TensorPlan:
        if name in self._tensor_names:
            raise ValueError(f"duplicate tensor {name!r}")
        dims_t = tuple(int(d) for d in gguf_dims)
        nbytes = _tensor_nbytes(dims_t, qtype)
        plan = _TensorPlan(name=name, gguf_dims=dims_t, qtype=qtype, nbytes=nbytes, offset=self._next_offset)
        self.tensors.append(plan)
        self._tensor_names.add(name)
        self._next_offset += _gguf_pad(nbytes, self.alignment)
        return plan

    def _build_header_bytes(self) -> bytes:
        buf = bytearray()
        buf += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.kvs))
        for key, val, vtype, sub_type in self.kvs:
            buf += _pack_gguf_str(key)
            buf += _pack_gguf_val(val, vtype, add_vtype=True, sub_type=sub_type)
        for spec in self.tensors:
            buf += _pack_gguf_str(spec.name)
            buf += struct.pack("<I", len(spec.gguf_dims))
            for d in spec.gguf_dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", int(spec.qtype), spec.offset)
        pad = _gguf_pad(len(buf), self.alignment) - len(buf)
        if pad:
            buf += bytes(pad)
        return bytes(buf)

    def planned_file_size(self) -> int:
        header_len = len(self._build_header_bytes())
        return header_len + self._next_offset

    def open(self) -> None:
        header = self._build_header_bytes()
        self._data_offset = len(header)
        if self.tmp_dir is not None:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            self._part_path = self.tmp_dir / f"{self.outfile.name}.{os.getpid()}.part"
        else:
            self.outfile.parent.mkdir(parents=True, exist_ok=True)
            self._part_path = self.outfile.with_name(self.outfile.name + ".part")
        self._fh = open(self._part_path, "wb")
        self._fh.write(header)
        self._cur_idx = 0
        self._cur_written = 0
        self._in_tensor = False

    def begin_tensor(self, name: str) -> _TensorPlan:
        if self._fh is None or self._in_tensor:
            raise RuntimeError(f"writer not ready to begin tensor {name!r}")
        if self._cur_idx >= len(self.tensors):
            raise RuntimeError(f"unexpected extra tensor {name!r}")
        spec = self.tensors[self._cur_idx]
        if spec.name != name:
            raise RuntimeError(f"tensor write order mismatch: expected {spec.name!r}, got {name!r}")
        expected_pos = self._data_offset + spec.offset
        actual_pos = self._fh.tell()
        if actual_pos != expected_pos:
            raise RuntimeError(f"{name}: file cursor {actual_pos} != planned offset {expected_pos}")
        self._cur_written = 0
        self._in_tensor = True
        return spec

    def write_chunk(self, chunk: bytes | bytearray | memoryview | np.ndarray) -> None:
        if not self._in_tensor or self._fh is None:
            raise RuntimeError("write_chunk called outside begin_tensor/end_tensor")
        if isinstance(chunk, np.ndarray):
            mv = memoryview(np.ascontiguousarray(chunk)).cast("B")
        else:
            mv = memoryview(chunk).cast("B")
        n = len(mv)
        if n == 0:
            return
        self._fh.write(mv)
        self._cur_written += n

    def end_tensor(self) -> None:
        if not self._in_tensor or self._fh is None:
            raise RuntimeError("end_tensor called without begin_tensor")
        spec = self.tensors[self._cur_idx]
        if self._cur_written != spec.nbytes:
            raise ValueError(
                f"{spec.name}: wrote {self._cur_written} bytes, planned {spec.nbytes} bytes"
            )
        pad = _gguf_pad(spec.nbytes, self.alignment) - spec.nbytes
        if pad:
            self._fh.write(bytes(pad))
        self._in_tensor = False
        self._cur_idx += 1

    def write_tensor(self, name: str, data: bytes | bytearray | memoryview | np.ndarray) -> None:
        self.begin_tensor(name)
        self.write_chunk(data)
        self.end_tensor()

    def finish(self) -> int:
        if self._fh is None or self._part_path is None:
            raise RuntimeError("finish called on unopened writer")
        if self._in_tensor:
            raise RuntimeError("finish called with an unclosed tensor")
        if self._cur_idx != len(self.tensors):
            raise RuntimeError(f"wrote {self._cur_idx} tensors, planned {len(self.tensors)}")
        self._fh.flush()
        total_size = self._fh.tell()
        expected_size = self._data_offset + self._next_offset
        if total_size != expected_size:
            raise RuntimeError(f"{self.outfile.name}: final size {total_size} != planned {expected_size}")
        self._fh.close()
        self._fh = None
        part = self._part_path
        self._part_path = None
        _atomic_replace(part, self.outfile)
        return total_size

    def abort(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
        if self._part_path is not None:
            try:
                if self._part_path.exists():
                    self._part_path.unlink()
            except OSError:
                pass
            self._part_path = None


# -------------------------------------------------------------------------------------- pure-Python tokenizer synthesis
def _bytes_to_bpe_str(raw: bytes) -> str:
    return "".join(BYTE_TO_UNICODE[b] for b in raw)


def _bpe_split_for_merge(mergeable_ranks: dict[bytes, int], token: bytes) -> list[bytes]:
    """Reconstruct the final 2-part BPE split for `token` by greedily merging the lowest-rank pair.

    Stops at `len(parts) == 2` so `token` itself is never merged, while still finding merges whose
    component sub-tokens have higher ranks than `token` in tiktoken vocabularies.
    """
    parts = [bytes([b]) for b in token]
    while len(parts) > 2:
        best_idx = -1
        best_rank: int | None = None
        for i in range(len(parts) - 1):
            r = mergeable_ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_idx = i
        if best_idx < 0:
            break
        parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
    return parts


def _resolve_special_token_id(
    tok_cfg: dict[str, Any],
    key: str,
    content_to_id: dict[str, int],
    fallback: int | None,
) -> int | None:
    val = tok_cfg.get(key)
    if isinstance(val, dict):
        val = val.get("content")
    if isinstance(val, str) and val in content_to_id:
        return content_to_id[val]
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    return fallback


def _resolve_chat_template(
    model_dir: pathlib.Path,
    tok_cfg: dict[str, Any],
    explicit_path: str | None,
) -> str | None:
    if explicit_path:
        return pathlib.Path(explicit_path).read_text(encoding="utf-8")
    ct = tok_cfg.get("chat_template")
    if isinstance(ct, str) and ct.strip():
        return ct
    local_jinja = model_dir / "chat_template.jinja"
    if local_jinja.is_file():
        return local_jinja.read_text(encoding="utf-8")
    fixture_jinja = HERE.parent / "serve" / "fixtures" / "qwen4_template.jinja"
    if fixture_jinja.is_file():
        return fixture_jinja.read_text(encoding="utf-8")
    return None


def build_tokenizer_kvs(
    model_dir: pathlib.Path,
    tc: dict[str, Any],
    root_cfg: dict[str, Any],
    *,
    template_gguf: pathlib.Path | None = None,
    chat_template_path: str | None = None,
) -> list[tuple[str, Any, GGUFValueType, GGUFValueType | None]]:
    """Synthesize GGUF tokenizer.* KVs without transformers, or copy verbatim from --template-gguf."""
    if template_gguf is not None:
        rd = GGUFReader(str(template_gguf))
        out: list[tuple[str, Any, GGUFValueType, GGUFValueType | None]] = []
        for key, field in rd.fields.items():
            if not key.startswith("tokenizer."):
                continue
            vt = GGUFValueType(field.types[0])
            st = GGUFValueType(field.types[-1]) if vt == VT.ARRAY else None
            out.append((key, field.contents(), vt, st))
        if not out:
            raise ValueError(f"--template-gguf {template_gguf} contains no tokenizer.* metadata keys")
        if chat_template_path:
            ct = pathlib.Path(chat_template_path).read_text(encoding="utf-8")
            out = [kv for kv in out if kv[0] != "tokenizer.chat_template"]
            out.append(("tokenizer.chat_template", ct, VT.STRING, None))
        return out

    tok_cfg_path = model_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path.is_file() else {}
    added_cfg = tok_cfg.get("added_tokens_decoder") or {}
    vocab_size = int(tc["vocab_size"])

    tiktoken_path = model_dir / "tiktoken.model"
    tok_json_path = model_dir / "tokenizer.json"
    if not tok_json_path.is_file():
        compat_tj = model_dir / "tokenizer-compat" / "tokenizer.json"
        if compat_tj.is_file():
            tok_json_path = compat_tj
    vocab_json_path = model_dir / "vocab.json"
    merges_txt_path = model_dir / "merges.txt"

    content_to_id: dict[str, int] = {}
    merges: list[str] = []

    if tiktoken_path.is_file():
        mergeable_ranks: dict[bytes, int] = {}
        rank_to_bytes: dict[int, bytes] = {}
        max_id = -1
        for line in tiktoken_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            b64_tok, rank_s = line.split()
            raw = base64.b64decode(b64_tok)
            rank = int(rank_s)
            mergeable_ranks[raw] = rank
            rank_to_bytes[rank] = raw
            if rank > max_id:
                max_id = rank

        for k in added_cfg:
            tid = int(k)
            if tid > max_id:
                max_id = tid

        n_vocab = max(vocab_size, max_id + 1)
        tokens = [f"[PAD{i}]" for i in range(n_vocab)]
        token_types = [5] * n_vocab  # TokenType.UNUSED = 5

        bpe_str_cache: dict[bytes, str] = {}
        for rank, raw in rank_to_bytes.items():
            s = _bytes_to_bpe_str(raw)
            bpe_str_cache[raw] = s
            tokens[rank] = s
            token_types[rank] = 1  # TokenType.NORMAL = 1

        for k, info in added_cfg.items():
            tid = int(k)
            content = info["content"] if isinstance(info, dict) else str(info)
            tokens[tid] = content
            token_types[tid] = 3  # TokenType.CONTROL = 3
            content_to_id[content] = tid

        for rank in sorted(rank_to_bytes):
            raw = rank_to_bytes[rank]
            if len(raw) <= 1:
                continue
            parts = _bpe_split_for_merge(mergeable_ranks, raw)
            if len(parts) != 2:
                continue
            left = bpe_str_cache.get(parts[0])
            if left is None:
                left = _bytes_to_bpe_str(parts[0])
                bpe_str_cache[parts[0]] = left
            right = bpe_str_cache.get(parts[1])
            if right is None:
                right = _bytes_to_bpe_str(parts[1])
                bpe_str_cache[parts[1]] = right
            merges.append(f"{left} {right}")

    elif tok_json_path.is_file():
        tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
        model_obj = tj.get("model") or {}
        vocab_map = model_obj.get("vocab") or {}
        raw_merges = model_obj.get("merges") or []
        added_list = tj.get("added_tokens") or []

        max_id = -1
        for tid in vocab_map.values():
            if int(tid) > max_id:
                max_id = int(tid)
        for item in added_list:
            tid = int(item["id"])
            if tid > max_id:
                max_id = tid
        for k in added_cfg:
            tid = int(k)
            if tid > max_id:
                max_id = tid

        n_vocab = max(vocab_size, max_id + 1)
        tokens = [f"[PAD{i}]" for i in range(n_vocab)]
        token_types = [5] * n_vocab

        for tok_s, tid in vocab_map.items():
            i = int(tid)
            tokens[i] = str(tok_s)
            token_types[i] = 1
            content_to_id[str(tok_s)] = i

        for item in added_list:
            i = int(item["id"])
            content = str(item["content"])
            tokens[i] = content
            token_types[i] = 3  # TokenType.CONTROL = 3 (matches tiktoken & Qwen4 golden GGUF)
            content_to_id[content] = i

        for k, info in added_cfg.items():
            i = int(k)
            content = info["content"] if isinstance(info, dict) else str(info)
            if token_types[i] == 5:
                tokens[i] = content
            token_types[i] = 3
            content_to_id.setdefault(content, i)

        for entry in raw_merges:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                merges.append(f"{entry[0]} {entry[1]}")
            elif isinstance(entry, str) and " " in entry:
                merges.append(entry)

    elif vocab_json_path.is_file() and merges_txt_path.is_file():
        vocab_map = json.loads(vocab_json_path.read_text(encoding="utf-8"))
        max_id = max((int(tid) for tid in vocab_map.values()), default=-1)
        for k in added_cfg:
            tid = int(k)
            if tid > max_id:
                max_id = tid

        n_vocab = max(vocab_size, max_id + 1)
        tokens = [f"[PAD{i}]" for i in range(n_vocab)]
        token_types = [5] * n_vocab

        for tok_s, tid in vocab_map.items():
            i = int(tid)
            tokens[i] = str(tok_s)
            token_types[i] = 1
            content_to_id[str(tok_s)] = i

        for k, info in added_cfg.items():
            i = int(k)
            content = info["content"] if isinstance(info, dict) else str(info)
            tokens[i] = content
            token_types[i] = 3
            content_to_id[content] = i

        for line in merges_txt_path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#version:"):
                continue
            if " " in line:
                merges.append(line)

    else:
        raise FileNotFoundError(
            f"missing tokenizer files in {model_dir} "
            "(expected tiktoken.model, tokenizer.json, or vocab.json + merges.txt; or pass --template-gguf)"
        )

    cfg_eos = tc.get("eos_token_id", root_cfg.get("eos_token_id"))
    if isinstance(cfg_eos, list):
        cfg_eos = int(cfg_eos[-1]) if cfg_eos else None
    elif cfg_eos is not None:
        cfg_eos = int(cfg_eos)

    eos_id = _resolve_special_token_id(tok_cfg, "eos_token", content_to_id, cfg_eos)
    pad_id = _resolve_special_token_id(
        tok_cfg,
        "pad_token",
        content_to_id,
        content_to_id.get("<|endoftext|>"),
    )

    kvs: list[tuple[str, Any, GGUFValueType, GGUFValueType | None]] = [
        ("tokenizer.ggml.model", "gpt2", VT.STRING, None),
        ("tokenizer.ggml.pre", "qwen4", VT.STRING, None),
        ("tokenizer.ggml.tokens", tokens, VT.ARRAY, VT.STRING),
        ("tokenizer.ggml.token_type", token_types, VT.ARRAY, VT.INT32),
        ("tokenizer.ggml.merges", merges, VT.ARRAY, VT.STRING),
    ]
    if eos_id is not None:
        kvs.append(("tokenizer.ggml.eos_token_id", int(eos_id), VT.UINT32, None))
    if pad_id is not None:
        kvs.append(("tokenizer.ggml.padding_token_id", int(pad_id), VT.UINT32, None))
    kvs.extend([
        ("tokenizer.ggml.add_bos_token", False, VT.BOOL, None),
        ("tokenizer.ggml.add_eos_token", False, VT.BOOL, None),
        ("tokenizer.ggml.clean_spaces", False, VT.BOOL, None),
    ])
    chat_tmpl = _resolve_chat_template(model_dir, tok_cfg, chat_template_path)
    if chat_tmpl:
        kvs.append(("tokenizer.chat_template", chat_tmpl, VT.STRING, None))
    return kvs


# -------------------------------------------------------------------------------------- Qwen4 geometry & discovery
@dataclass
class Qwen4Spec:
    model_dir: pathlib.Path
    root_cfg: dict[str, Any]
    tc: dict[str, Any]
    prefix: str
    n_layers: int
    n_embd: int
    vocab_size: int
    n_experts: int
    n_exp_used: int
    moe_ff: int
    shexp_ff: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rms_eps: float
    context_length: int
    hc: int
    hc_lr: int
    idx_heads: int
    idx_dim: int
    idx_budget: int
    idx_ratio: int
    nk: int
    nv: int
    hk: int
    hv: int
    conv_k: int
    layer_types: list[str]
    full_attn_interval: int
    rope_theta: float
    rope_dim: int
    mrope_section: list[int] | None
    tie_word_embeddings: bool
    # PLE
    ple_layers: list[int]
    ple_ngram_size: int
    ple_heads_per_ngram: int
    ple_conv_k: int
    ple_eos_token_id: int | None
    ple_image_token_id: int | None
    ple_shards: dict[int, str]
    ple_row_dim: int | None
    ple_total_rows: int
    ple_layer_multipliers: list[int] | None
    ple_head_offsets: list[int] | None
    ple_head_vocab_sizes: list[int] | None
    # MTP
    mtp_prefix: str | None
    mtp_has_indexer: bool
    mtp_experts_fused: bool


def _find_key_ending(ck: StreamingCheckpoint, suffix: str) -> str | None:
    for k in ck.meta:
        if k.endswith(suffix):
            return k
    return None


def _ple_shard_scale(ck: StreamingCheckpoint, shard_weight_name: str) -> float:
    """Resolve FP8 scale for a PLE n-gram shard (per-shard weight_scale or shared ngram_embedding.weight_scale)."""
    per_shard = shard_weight_name[: -len(".weight")] + ".weight_scale"
    if per_shard in ck:
        return ck.read_f32_scalar(per_shard)
    base_dir = shard_weight_name.rsplit(".shard_", 1)[0]
    shared = base_dir + ".weight_scale"
    if shared in ck:
        return ck.read_f32_scalar(shared)
    if ck.dtype(shard_weight_name) == "F8_E4M3":
        raise KeyError(f"missing FP8 weight_scale for {shard_weight_name}")
    return 1.0


def _resolve_ple_eos_token_id(
    model_dir: pathlib.Path, tc: dict[str, Any], root_cfg: dict[str, Any]
) -> int | None:
    """Resolve PLE n-gram reset EOS ID: prefer <|endoftext|> / pad_token_id if in eos list, else eos[-1]."""
    eos_raw = tc.get("eos_token_id", root_cfg.get("eos_token_id"))
    if eos_raw is None:
        return None
    if not isinstance(eos_raw, list):
        return int(eos_raw)
    if not eos_raw:
        return None
    eos_ids = [int(x) for x in eos_raw]

    endoftext_ids: list[int] = []
    tok_cfg_path = model_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            for k, info in (tok_cfg.get("added_tokens_decoder") or {}).items():
                content = info.get("content") if isinstance(info, dict) else str(info)
                if content == "<|endoftext|>":
                    endoftext_ids.append(int(k))
        except Exception:
            pass
    for tj_rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
        tj_path = model_dir / tj_rel
        if tj_path.is_file():
            try:
                tj = json.loads(tj_path.read_text(encoding="utf-8"))
                for item in tj.get("added_tokens") or []:
                    if item.get("content") == "<|endoftext|>":
                        endoftext_ids.append(int(item["id"]))
            except Exception:
                pass
            break
    pad_raw = tc.get("pad_token_id", root_cfg.get("pad_token_id"))
    if isinstance(pad_raw, int) and not isinstance(pad_raw, bool):
        endoftext_ids.append(int(pad_raw))

    for cand in endoftext_ids:
        if cand in eos_ids:
            return cand
    return eos_ids[-1]


def load_qwen4_spec(model_dir: pathlib.Path, ck: StreamingCheckpoint) -> Qwen4Spec:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing {cfg_path}")
    root_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = root_cfg["text_config"] if isinstance(root_cfg.get("text_config"), dict) else root_cfg

    n_layers = int(tc["num_hidden_layers"])
    n_embd = int(tc["hidden_size"])
    vocab_size = int(tc["vocab_size"])
    n_experts = int(tc["num_experts"])
    n_exp_used = int(tc["num_experts_per_tok"])
    moe_ff = int(tc["moe_intermediate_size"])
    shexp_ff = int(tc.get("shared_expert_intermediate_size", moe_ff))
    n_heads = int(tc["num_attention_heads"])
    n_kv_heads = int(tc["num_key_value_heads"])
    head_dim = int(tc.get("head_dim", n_embd // n_heads))
    rms_eps = float(tc.get("rms_norm_eps", 1e-6))
    context_length = int(tc.get("max_position_embeddings", 262144))
    hc = int(tc["hc_count"])
    hc_lr = int(tc["hc_lowrank"])
    idx_heads = int(tc.get("indexer_n_heads", 0))
    idx_dim = int(tc.get("indexer_head_dim", 0))
    idx_budget = int(tc.get("indexer_budget", 0))
    idx_ratio = int(tc.get("indexer_compress_ratio", 0))
    nk = int(tc["linear_num_key_heads"])
    nv = int(tc["linear_num_value_heads"])
    hk = int(tc["linear_key_head_dim"])
    hv = int(tc["linear_value_head_dim"])
    conv_k = int(tc.get("linear_conv_kernel_dim", 4))
    layer_types = list(tc["layer_types"])
    if len(layer_types) != n_layers:
        raise ValueError(f"layer_types length {len(layer_types)} != num_hidden_layers {n_layers}")
    full_attn_interval = int(tc.get("full_attention_interval", 4))

    rope_params = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
    rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 10000000.0)))
    partial_rot = float(rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    rope_dim = int(round(head_dim * partial_rot))
    raw_mrope = rope_params.get("mrope_section")
    if raw_mrope is not None:
        mrope_section = [int(x) for x in raw_mrope]
        if len(mrope_section) == 3:
            mrope_section.append(0)
    elif rope_dim == 64:
        mrope_section = [11, 11, 10, 0]
    else:
        mrope_section = None

    tie_word_embeddings = bool(tc.get("tie_word_embeddings", root_cfg.get("tie_word_embeddings", False)))

    # PLE discovery (ple_layer_ids is 1-based in HF config)
    ple_layers = [int(i) - 1 for i in (tc.get("ple_layer_ids") or [])]
    ple_ngram_size = int(tc.get("ngram_size", 0))
    ple_heads_per_ngram = int(tc.get("heads_per_ngram", 0))
    ple_conv_k = int(tc.get("ple_conv_kernel_size", 0))
    ple_eos = _resolve_ple_eos_token_id(model_dir, tc, root_cfg)
    img_raw = tc.get("image_token_id", root_cfg.get("image_token_id"))
    ple_img = int(img_raw) if img_raw is not None else None

    ple_shards: dict[int, str] = {}
    for name in ck.meta:
        if ".ngram_embedding.shard_" in name and name.endswith(".weight"):
            idx = int(name.rsplit(".shard_", 1)[1].split(".", 1)[0])
            ple_shards[idx] = name
    if ple_shards and sorted(ple_shards) != list(range(len(ple_shards))):
        raise ValueError(f"PLE shards are not contiguous 0..N-1: {sorted(ple_shards)}")
    split_parts = int(tc.get("split_ngram_parts", 0))
    if ple_shards and split_parts > 0 and len(ple_shards) != split_parts:
        raise ValueError(f"found {len(ple_shards)} PLE shards, config split_ngram_parts={split_parts}")

    ple_row_dim: int | None = None
    ple_total_rows = 0
    for idx in sorted(ple_shards):
        sname = ple_shards[idx]
        sh = ck.shape(sname)
        if len(sh) != 2:
            raise ValueError(f"PLE shard {sname} has shape {sh}, expected 2D")
        logical_dim = int(sh[1]) * 2 if ck.dtype(sname) == "U8" else int(sh[1])
        if ple_row_dim is None:
            ple_row_dim = logical_dim
        elif logical_dim != ple_row_dim:
            raise ValueError(f"PLE shard {sname} logical row dim {logical_dim} != {ple_row_dim}")
        ple_total_rows += int(sh[0])
    if ple_row_dim is None and ple_layers and ple_ngram_size >= 2 and ple_heads_per_ngram >= 1:
        ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram
        if n_embd % ple_n_heads == 0:
            ple_row_dim = n_embd // ple_n_heads
    if ple_layers and ple_row_dim is not None and ple_ngram_size >= 2 and ple_heads_per_ngram >= 1:
        expected_embd = (ple_ngram_size - 1) * ple_heads_per_ngram * ple_row_dim
        if expected_embd != n_embd:
            raise ValueError(
                f"PLE width mismatch: (ngram_size-1)*heads_per_ngram*ple_row_dim = "
                f"({ple_ngram_size}-1)*{ple_heads_per_ngram}*{ple_row_dim} = {expected_embd} != hidden_size {n_embd}"
            )

    ple_mult = ple_offs = ple_vocs = None
    if ple_layers:
        k_mult = _find_key_ending(ck, "ple_embedding.layer_multipliers")
        k_offs = _find_key_ending(ck, "ple_embedding.ngram_heads_offsets")
        k_vocs = _find_key_ending(ck, "ple_embedding.ngram_heads_vocab_sizes")
        if not (k_mult and k_offs and k_vocs):
            raise ValueError("PLE is configured in config.json but ple_embedding hash constant tensors are missing")
        ple_mult = [int(x) for x in ck.read_i64(k_mult).reshape(-1).tolist()]
        ple_offs = [int(x) for x in ck.read_i64(k_offs).reshape(-1).tolist()]
        ple_vocs = [int(x) for x in ck.read_i64(k_vocs).reshape(-1).tolist()]
        if any(x < 0 for x in (*ple_mult, *ple_offs, *ple_vocs)):
            raise ValueError("PLE hash constants must be non-negative")

    # MTP discovery
    mtp_prefix: str | None = None
    if "mtp.fc_embedding.weight" in ck:
        mtp_prefix = "mtp."
    elif "model.mtp.fc_embedding.weight" in ck:
        mtp_prefix = "model.mtp."
    mtp_has_indexer = False
    mtp_experts_fused = False
    if mtp_prefix is not None:
        ml = mtp_prefix + "layers.0."
        mtp_has_indexer = (ml + "self_attn.indexer.index_qk_proj.weight") in ck
        mtp_experts_fused = (ml + "mlp.experts.gate_up_proj") in ck

    return Qwen4Spec(
        model_dir=model_dir,
        root_cfg=root_cfg,
        tc=tc,
        prefix=ck.prefix,
        n_layers=n_layers,
        n_embd=n_embd,
        vocab_size=vocab_size,
        n_experts=n_experts,
        n_exp_used=n_exp_used,
        moe_ff=moe_ff,
        shexp_ff=shexp_ff,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rms_eps=rms_eps,
        context_length=context_length,
        hc=hc,
        hc_lr=hc_lr,
        idx_heads=idx_heads,
        idx_dim=idx_dim,
        idx_budget=idx_budget,
        idx_ratio=idx_ratio,
        nk=nk,
        nv=nv,
        hk=hk,
        hv=hv,
        conv_k=conv_k,
        layer_types=layer_types,
        full_attn_interval=full_attn_interval,
        rope_theta=rope_theta,
        rope_dim=rope_dim,
        mrope_section=mrope_section,
        tie_word_embeddings=tie_word_embeddings,
        ple_layers=ple_layers,
        ple_ngram_size=ple_ngram_size,
        ple_heads_per_ngram=ple_heads_per_ngram,
        ple_conv_k=ple_conv_k,
        ple_eos_token_id=ple_eos,
        ple_image_token_id=ple_img,
        ple_shards=ple_shards,
        ple_row_dim=ple_row_dim,
        ple_total_rows=ple_total_rows,
        ple_layer_multipliers=ple_mult,
        ple_head_offsets=ple_offs,
        ple_head_vocab_sizes=ple_vocs,
        mtp_prefix=mtp_prefix,
        mtp_has_indexer=mtp_has_indexer,
        mtp_experts_fused=mtp_experts_fused,
    )


# -------------------------------------------------------------------------------------- tensor encoding helpers
def _effective_mat_qtype(ne0: int, target: GGMLQuantizationType) -> GGMLQuantizationType:
    """Use `target` if `ne0` divides its block size, otherwise fall back cleanly to BF16."""
    block_elems, _ = GGML_QUANT_SIZES[target]
    if ne0 % block_elems == 0:
        return target
    return Q.BF16


def _encode_matrix(arr_f32: np.ndarray, qtype: GGMLQuantizationType) -> np.ndarray:
    """Encode float32 array to exact GGUF tensor bytes for qtype (BF16/Q8_0/Q5_0/Q4_0/F32/F16)."""
    if qtype == Q.F32:
        return np.ascontiguousarray(arr_f32, dtype="<f4")
    if qtype == Q.F16:
        return np.ascontiguousarray(arr_f32, dtype="<f2")
    return quantize(np.ascontiguousarray(arr_f32, dtype=np.float32), qtype)


def _read_norm_f32(ck: StreamingCheckpoint, name: str, *, add_one: bool) -> np.ndarray:
    arr = ck.read_bf16_as_f32(name).reshape(-1).astype(np.float32, copy=False)
    if add_one:
        return (arr + np.float32(1.0)).astype(np.float32, copy=False)
    return np.ascontiguousarray(arr, dtype="<f4")


def _read_conv1d_2d(ck: StreamingCheckpoint, name: str) -> np.ndarray:
    arr = ck.read_bf16_as_f32(name).astype(np.float32, copy=False)
    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
    if arr.ndim != 2:
        raise ValueError(f"{name}: expected 2D or [C,1,K] conv1d tensor, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype="<f4")


def _read_lm_head_key(ck: StreamingCheckpoint, spec: Qwen4Spec) -> str:
    if "lm_head.weight" in ck:
        return "lm_head.weight"
    cand = spec.prefix + "lm_head.weight"
    if cand in ck:
        return cand
    if spec.tie_word_embeddings:
        return spec.prefix + "embed_tokens.weight"
    raise KeyError("lm_head.weight missing from checkpoint and tie_word_embeddings is False")


def _normalize_gguf_2d_shape(shape: Sequence[int]) -> list[int]:
    dims = [int(d) for d in shape]
    while len(dims) > 2 and dims[-1] == 1:
        dims.pop()
    return dims


def _validate_ple_tensor_type(qtype: GGMLQuantizationType, row_dim: int, context: str) -> None:
    if qtype == Q.NVFP4:
        raise ValueError(f"{context}: per_layer_token_embd.weight must not be NVFP4 (Experts-Only redline)")
    if qtype == Q.I8:
        raise ValueError(f"{context}: per_layer_token_embd.weight type I8 is unsupported by strata-poly")
    if qtype not in _SUPPORTED_PLE_GGUF_TYPES:
        raise ValueError(f"{context}: per_layer_token_embd.weight type {qtype.name} is unsupported by strata-poly")
    block_elems, _ = GGML_QUANT_SIZES[qtype]
    if row_dim % block_elems != 0:
        raise ValueError(
            f"{context}: per_layer_token_embd.weight row dim {row_dim} is not divisible by "
            f"{qtype.name} block size {block_elems}"
        )


def _validate_external_ple_gguf(ple_path: pathlib.Path, spec: Qwen4Spec) -> tuple[int, int, str]:
    """Validate --ple-gguf upfront before starting conversion."""
    if not spec.ple_layers:
        raise ValueError(f"--ple-gguf {ple_path} was provided, but {spec.model_dir} has no PLE layers configured")
    if not ple_path.is_file():
        raise FileNotFoundError(f"--ple-gguf not found: {ple_path}")
    rd = GGUFReader(str(ple_path))
    t = next((x for x in rd.tensors if x.name == "per_layer_token_embd.weight"), None)
    if t is None:
        raise ValueError(f"--ple-gguf {ple_path} has no per_layer_token_embd.weight tensor")
    dims = _normalize_gguf_2d_shape(t.shape)
    if len(dims) != 2:
        raise ValueError(f"--ple-gguf per_layer_token_embd.weight has shape {list(t.shape)}, expected 2D")
    row_dim, total_rows = dims[0], dims[1]
    _validate_ple_tensor_type(t.tensor_type, row_dim, f"--ple-gguf {ple_path}")
    if spec.ple_row_dim is not None and row_dim != spec.ple_row_dim:
        raise ValueError(
            f"--ple-gguf per_layer_token_embd.weight row dim {row_dim} != expected {spec.ple_row_dim}"
        )
    if spec.ple_total_rows > 0:
        if total_rows != spec.ple_total_rows:
            raise ValueError(
                f"--ple-gguf per_layer_token_embd.weight rows {total_rows} != expected {spec.ple_total_rows}"
            )
    elif spec.ple_head_offsets and spec.ple_head_vocab_sizes:
        min_rows = max(o + v for o, v in zip(spec.ple_head_offsets, spec.ple_head_vocab_sizes))
        if total_rows < min_rows:
            raise ValueError(
                f"--ple-gguf per_layer_token_embd.weight rows {total_rows} < required {min_rows}"
            )
    return row_dim, total_rows, t.tensor_type.name


def _resolve_output_paths(
    outfile: pathlib.Path,
    *,
    write_ple: bool,
    single_file: bool,
) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Return (shard1_path, shard2_path_or_None)."""
    if not write_ple or single_file:
        return outfile, None
    tail1 = "-00001-of-00002.gguf"
    tail2 = "-00002-of-00002.gguf"
    if outfile.name.endswith(tail1):
        return outfile, outfile.with_name(outfile.name[: -len(tail1)] + tail2)
    stem = outfile.stem if outfile.suffix.lower() == ".gguf" else outfile.name
    return outfile.parent / f"{stem}{tail1}", outfile.parent / f"{stem}{tail2}"


def _nearest_existing_dir(p: pathlib.Path) -> pathlib.Path:
    cur = p.resolve()
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def _check_free_disk(
    out_dir: pathlib.Path,
    total_bytes: int,
    *,
    tmp_dir: pathlib.Path | None,
    tmp_required_bytes: int,
) -> None:
    out_existing = _nearest_existing_dir(out_dir)
    out_free = shutil.disk_usage(out_existing).free
    need_out = total_bytes + _DISK_MARGIN_BYTES
    if out_free < need_out:
        raise OSError(
            errno.ENOSPC,
            f"not enough free disk space in {out_existing}: need {need_out / (1 << 30):.2f} GiB "
            f"(including 128 MiB margin), only {out_free / (1 << 30):.2f} GiB free",
        )
    if tmp_dir is not None:
        tmp_existing = _nearest_existing_dir(tmp_dir)
        same_fs = False
        try:
            same_fs = os.stat(tmp_existing).st_dev == os.stat(out_existing).st_dev
        except OSError:
            pass
        if not same_fs:
            tmp_free = shutil.disk_usage(tmp_existing).free
            need_tmp = tmp_required_bytes + _DISK_MARGIN_BYTES
            if tmp_free < need_tmp:
                raise OSError(
                    errno.ENOSPC,
                    f"not enough free disk space in --tmp-dir {tmp_existing}: need "
                    f"{need_tmp / (1 << 30):.2f} GiB, only {tmp_free / (1 << 30):.2f} GiB free",
                )


def _peak_rss_bytes() -> int:
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru) if sys.platform == "darwin" else int(ru) * 1024
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            get_current_process = ctypes.windll.kernel32.GetCurrentProcess  # type: ignore[attr-defined]
            get_current_process.argtypes = []
            get_current_process.restype = wintypes.HANDLE

            get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
            get_process_memory_info.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            get_process_memory_info.restype = wintypes.BOOL

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            handle = get_current_process()
            if get_process_memory_info(handle, ctypes.byref(pmc), pmc.cb):
                return int(pmc.PeakWorkingSetSize)
        except Exception:
            return 0
    return 0


# -------------------------------------------------------------------------------------- conversion planner & runner
def _add_model_kvs(
    writer: StreamingGGUFWriter,
    spec: Qwen4Spec,
    *,
    include_mtp: bool,
    model_name: str,
    tok_kvs: Sequence[tuple[str, Any, GGUFValueType, GGUFValueType | None]],
) -> None:
    p = "qwen4exp."
    writer.add_string("general.architecture", "qwen4exp")
    writer.add_string("general.type", "model")
    writer.add_string("general.name", model_name)
    writer.add_uint32("general.quantization_version", 2)
    writer.add_uint32("general.alignment", GGUF_DEFAULT_ALIGNMENT)

    n_blocks = spec.n_layers + (1 if include_mtp else 0)
    writer.add_uint32(p + "context_length", spec.context_length)
    writer.add_uint32(p + "embedding_length", spec.n_embd)
    writer.add_uint32(p + "block_count", n_blocks)
    writer.add_uint32(p + "vocab_size", spec.vocab_size)
    writer.add_uint32(p + "feed_forward_length", spec.moe_ff)
    writer.add_uint32(p + "expert_count", spec.n_experts)
    writer.add_uint32(p + "expert_used_count", spec.n_exp_used)
    writer.add_uint32(p + "expert_feed_forward_length", spec.moe_ff)
    writer.add_uint32(p + "expert_shared_feed_forward_length", spec.shexp_ff)
    writer.add_uint32(p + "hyper_connection.count", spec.hc)
    writer.add_uint32(p + "hyper_connection.low_rank", spec.hc_lr)

    writer.add_uint32(p + "attention.head_count", spec.n_heads)
    writer.add_uint32(p + "attention.head_count_kv", spec.n_kv_heads)
    writer.add_uint32(p + "attention.key_length", spec.head_dim)
    writer.add_uint32(p + "attention.value_length", spec.head_dim)
    writer.add_float32(p + "attention.layer_norm_rms_epsilon", spec.rms_eps)
    writer.add_uint32(p + "full_attention_interval", spec.full_attn_interval)

    rec = [lt == "linear_attention" for lt in spec.layer_types]
    comp = [spec.idx_ratio if lt == "full_attention" else 0 for lt in spec.layer_types]
    if include_mtp:
        rec.append(False)
        comp.append(spec.idx_ratio if (spec.idx_ratio > 0 and spec.mtp_has_indexer) else 0)
    writer.add_array(p + "attention.recurrent_layers", rec, VT.BOOL)
    writer.add_array(p + "attention.compress_ratios", comp, VT.INT32)

    if spec.idx_ratio > 0 or spec.idx_heads > 0:
        writer.add_uint32(p + "attention.indexer.head_count", spec.idx_heads)
        writer.add_uint32(p + "attention.indexer.key_length", spec.idx_dim)
        writer.add_uint32(p + "attention.indexer.top_k", spec.idx_budget)

    writer.add_uint32(p + "rope.dimension_count", spec.rope_dim)
    writer.add_float32(p + "rope.freq_base", spec.rope_theta)
    if spec.mrope_section is not None:
        writer.add_array(p + "rope.dimension_sections", spec.mrope_section, VT.INT32)

    writer.add_uint32(p + "ssm.conv_kernel", spec.conv_k)
    writer.add_uint32(p + "ssm.state_size", spec.hk)
    writer.add_uint32(p + "ssm.group_count", spec.nk)
    writer.add_uint32(p + "ssm.time_step_rank", spec.nv)
    writer.add_uint32(p + "ssm.inner_size", spec.nv * spec.hv)

    if include_mtp:
        writer.add_uint32(p + "nextn_predict_layers", 1)

    if spec.ple_layers:
        writer.add_array(p + "ple.layers", spec.ple_layers, VT.INT32)
        writer.add_uint32(p + "ple.ngram_size", spec.ple_ngram_size)
        writer.add_uint32(p + "ple.heads_per_ngram", spec.ple_heads_per_ngram)
        writer.add_uint32(p + "ple.conv_kernel", spec.ple_conv_k)
        if spec.ple_eos_token_id is None:
            raise ValueError("PLE requires eos_token_id in config.json")
        writer.add_uint32(p + "ple.eos_token_id", spec.ple_eos_token_id)
        if spec.ple_image_token_id is not None:
            writer.add_uint32(p + "ple.image_token_id", spec.ple_image_token_id)
        if spec.ple_row_dim is not None:
            writer.add_uint32(p + "embedding_length_per_layer_input", spec.ple_row_dim)
        assert spec.ple_layer_multipliers is not None
        assert spec.ple_head_offsets is not None
        assert spec.ple_head_vocab_sizes is not None
        writer.add_array(p + "ple.layer_multipliers", spec.ple_layer_multipliers, VT.UINT64)
        writer.add_array(p + "ple.head_offsets", spec.ple_head_offsets, VT.UINT64)
        writer.add_array(p + "ple.head_vocab_sizes", spec.ple_head_vocab_sizes, VT.UINT64)

    for key, val, vt, st in tok_kvs:
        writer.add_kv(key, val, vt, sub_type=st)


def _plan_and_emit(
    ck: StreamingCheckpoint,
    spec: Qwen4Spec,
    *,
    dense_qtype: GGMLQuantizationType,
    mtp_qtype: GGMLQuantizationType,
    include_mtp: bool,
    ple_qtype: GGMLQuantizationType | None,
    chunk_rows: int,
    shard1: StreamingGGUFWriter,
    shard2: StreamingGGUFWriter | None,
    emit: bool,
) -> dict[str, int]:
    """Declare every tensor spec (emit=False) or stream every tensor payload (emit=True) in identical order."""
    pfx = spec.prefix
    hc_dim = spec.hc * spec.n_embd
    d_inner = spec.nv * spec.hv
    conv_dim = 2 * spec.nk * spec.hk + d_inner
    nv_per_k = spec.nv // spec.nk if spec.nk > 0 else 1
    ple_set = set(spec.ple_layers)
    stats = {"nvfp4_experts": 0, "dense_tensors": 0, "mtp_tensors": 0, "ple_rows": 0}

    def reg_or_write(
        w: StreamingGGUFWriter,
        name: str,
        gguf_dims: Sequence[int],
        qtype: GGMLQuantizationType,
        producer: Callable[[], np.ndarray],
        bucket: str = "dense_tensors",
    ) -> None:
        if not emit:
            w.add_tensor_spec(name, gguf_dims, qtype)
            return
        data = producer()
        w.write_tensor(name, data)
        stats[bucket] += 1

    def reg_or_stream_2d(
        w: StreamingGGUFWriter,
        name: str,
        src_key: str,
        rows: int,
        cols: int,
        qtype: GGMLQuantizationType,
        bucket: str = "dense_tensors",
    ) -> None:
        if not emit:
            w.add_tensor_spec(name, (cols, rows), qtype)
            return
        w.begin_tensor(name)
        src_dt = ck.dtype(src_key)
        for r0 in range(0, rows, chunk_rows):
            rc = min(chunk_rows, rows - r0)
            if qtype == Q.BF16 and src_dt == "BF16":
                chunk_bytes = ck.read_slice(src_key, r0, rc)
            else:
                chunk_f32 = ck.read_bf16_as_f32(src_key, r0, rc)
                chunk_bytes = _encode_matrix(chunk_f32, qtype)
            w.write_chunk(chunk_bytes)
        w.end_tensor()
        stats[bucket] += 1

    def reg_or_write_hc(
        w: StreamingGGUFWriter,
        dst_prefix: str,
        src_prefix: str,
        *,
        with_inject: bool,
        mat_qtype: GGMLQuantizationType,
        bucket: str,
    ) -> None:
        reg_or_write(
            w,
            dst_prefix + "_norm.weight",
            (hc_dim,),
            Q.F32,
            lambda sp=src_prefix: _read_norm_f32(ck, sp + "hc_norm.weight", add_one=True),
            bucket=bucket,
        )
        qt_down = _effective_mat_qtype(hc_dim, mat_qtype)
        if with_inject:
            reg_or_write(
                w,
                dst_prefix + "_down_inject.weight",
                (hc_dim, spec.hc_lr + spec.hc),
                qt_down,
                lambda sp=src_prefix, qt=qt_down: _encode_matrix(
                    np.concatenate(
                        [
                            ck.read_bf16_as_f32(sp + "input_mix_weight_down.weight"),
                            ck.read_bf16_as_f32(sp + "block_inject_weight.weight"),
                        ],
                        axis=0,
                    ),
                    qt,
                ),
                bucket=bucket,
            )
        else:
            reg_or_write(
                w,
                dst_prefix + "_down.weight",
                (hc_dim, spec.hc_lr),
                qt_down,
                lambda sp=src_prefix, qt=qt_down: _encode_matrix(
                    ck.read_bf16_as_f32(sp + "input_mix_weight_down.weight"), qt
                ),
                bucket=bucket,
            )
        qt_up = _effective_mat_qtype(spec.hc_lr, mat_qtype)
        reg_or_write(
            w,
            dst_prefix + "_up.weight",
            (spec.hc_lr, hc_dim),
            qt_up,
            lambda sp=src_prefix, qt=qt_up: _encode_matrix(
                ck.read_bf16_as_f32(sp + "input_mix_weight_up.weight"), qt
            ),
            bucket=bucket,
        )

    # ---- Top-level tensors ----
    embd_key = pfx + "embed_tokens.weight"
    lm_head_key = _read_lm_head_key(ck, spec)
    qt_embd = _effective_mat_qtype(spec.n_embd, dense_qtype)
    reg_or_stream_2d(shard1, "token_embd.weight", embd_key, spec.vocab_size, spec.n_embd, qt_embd)
    reg_or_stream_2d(shard1, "output.weight", lm_head_key, spec.vocab_size, spec.n_embd, qt_embd)
    reg_or_write_hc(
        shard1,
        "output_hc",
        pfx + "hyper_connection_mixer.",
        with_inject=False,
        mat_qtype=dense_qtype,
        bucket="dense_tensors",
    )

    # ---- Trunk layers 0 .. n_layers - 1 ----
    for il in range(spec.n_layers):
        lp = f"{pfx}layers.{il}."
        bp = f"blk.{il}."

        reg_or_write_hc(
            shard1, bp + "hc_attn", lp + "attn_hyper_connection.", with_inject=True,
            mat_qtype=dense_qtype, bucket="dense_tensors",
        )
        reg_or_write_hc(
            shard1, bp + "hc_ffn", lp + "mlp_hyper_connection.", with_inject=True,
            mat_qtype=dense_qtype, bucket="dense_tensors",
        )

        # PLE layer projections (always BF16 for ple_key / ple_value, F32 for norms/conv1d)
        if il in ple_set:
            for dst_n, src_n in (
                ("ple_norm_key.weight", "ple.norm_key.weight"),
                ("ple_norm_query.weight", "ple.norm_query.weight"),
                ("ple_norm_conv.weight", "ple.norm_conv.weight"),
            ):
                reg_or_write(
                    shard1,
                    bp + dst_n,
                    (hc_dim,),
                    Q.F32,
                    lambda k=lp + src_n: _read_norm_f32(ck, k, add_one=True),
                )
            reg_or_write(
                shard1,
                bp + "ple_conv1d.weight",
                (spec.ple_conv_k, hc_dim),
                Q.F32,
                lambda k=lp + "ple.conv1d.weight": _read_conv1d_2d(ck, k),
            )
            reg_or_write(
                shard1,
                bp + "ple_key.weight",
                (spec.n_embd, hc_dim),
                Q.BF16,
                lambda k=lp + "ple.key_proj.weight": _encode_matrix(ck.read_bf16_as_f32(k), Q.BF16),
            )
            reg_or_write(
                shard1,
                bp + "ple_value.weight",
                (spec.n_embd, spec.n_embd),
                Q.BF16,
                lambda k=lp + "ple.value_proj.weight": _encode_matrix(ck.read_bf16_as_f32(k), Q.BF16),
            )

        # Attention / GDN block
        if spec.layer_types[il] == "linear_attention":
            la = lp + "linear_attn."
            reg_or_write(
                shard1,
                bp + "ssm_a",
                (spec.nv,),
                Q.F32,
                lambda k=la + "A_log": (
                    -np.exp(
                        _reorder_v_heads(
                            ck.read_bf16_as_f32(k).reshape(spec.nv), 0, spec.nk, nv_per_k, 1
                        )
                    )
                ).astype("<f4"),
            )
            reg_or_write(
                shard1,
                bp + "ssm_dt.bias",
                (spec.nv,),
                Q.F32,
                lambda k=la + "dt_bias": _reorder_v_heads(
                    ck.read_bf16_as_f32(k).reshape(spec.nv), 0, spec.nk, nv_per_k, 1
                ).astype("<f4"),
            )
            # ssm_norm.weight: RAW F32 (NO +1.0f!)
            reg_or_write(
                shard1,
                bp + "ssm_norm.weight",
                (spec.hv,),
                Q.F32,
                lambda k=la + "norm.weight": _read_norm_f32(ck, k, add_one=False),
            )

            def _make_ssm_conv(k: str = la + "conv1d.weight") -> np.ndarray:
                c = _read_conv1d_2d(ck, k)
                qk_ch = 2 * spec.nk * spec.hk
                if spec.nk > 0 and nv_per_k > 1:
                    c = np.concatenate(
                        [c[:qk_ch], _reorder_v_heads(c[qk_ch:], 0, spec.nk, nv_per_k, spec.hv)],
                        axis=0,
                    )
                return np.ascontiguousarray(c, dtype="<f4")

            reg_or_write(shard1, bp + "ssm_conv1d.weight", (spec.conv_k, conv_dim), Q.F32, _make_ssm_conv)

            qt_qkv = _effective_mat_qtype(spec.n_embd, dense_qtype)

            def _make_qkv_gate(la_p: str = la, qt: GGMLQuantizationType = qt_qkv) -> np.ndarray:
                qkv = ck.read_bf16_as_f32(la_p + "in_proj_qkv.weight")
                z = ck.read_bf16_as_f32(la_p + "in_proj_z.weight")
                qk_ch = 2 * spec.nk * spec.hk
                if spec.nk > 0 and nv_per_k > 1:
                    v_re = _reorder_v_heads(qkv[qk_ch:], 0, spec.nk, nv_per_k, spec.hv)
                    qkv = np.concatenate([qkv[:qk_ch], v_re], axis=0)
                    z = _reorder_v_heads(z, 0, spec.nk, nv_per_k, spec.hv)
                return _encode_matrix(np.concatenate([qkv, z], axis=0), qt)

            reg_or_write(
                shard1, bp + "attn_qkv_gate.weight", (spec.n_embd, conv_dim + d_inner), qt_qkv, _make_qkv_gate
            )

            def _make_beta_alpha(la_p: str = la, qt: GGMLQuantizationType = qt_qkv) -> np.ndarray:
                # NOTE: [b, a] order!
                b_w = ck.read_bf16_as_f32(la_p + "in_proj_b.weight")
                a_w = ck.read_bf16_as_f32(la_p + "in_proj_a.weight")
                if spec.nk > 0 and nv_per_k > 1:
                    b_w = _reorder_v_heads(b_w, 0, spec.nk, nv_per_k, 1)
                    a_w = _reorder_v_heads(a_w, 0, spec.nk, nv_per_k, 1)
                return _encode_matrix(np.concatenate([b_w, a_w], axis=0), qt)

            reg_or_write(
                shard1, bp + "ssm_beta_alpha.weight", (spec.n_embd, 2 * spec.nv), qt_qkv, _make_beta_alpha
            )

            qt_out = _effective_mat_qtype(d_inner, dense_qtype)

            def _make_ssm_out(k: str = la + "out_proj.weight", qt: GGMLQuantizationType = qt_out) -> np.ndarray:
                w = ck.read_bf16_as_f32(k)
                if spec.nk > 0 and nv_per_k > 1:
                    w = _reorder_v_heads(w, 1, spec.nk, nv_per_k, spec.hv)
                return _encode_matrix(w, qt)

            reg_or_write(shard1, bp + "ssm_out.weight", (d_inner, spec.n_embd), qt_out, _make_ssm_out)
        else:
            sa = lp + "self_attn."
            qt_in = _effective_mat_qtype(spec.n_embd, dense_qtype)
            qt_o = _effective_mat_qtype(spec.n_heads * spec.head_dim, dense_qtype)
            reg_or_write(
                shard1,
                bp + "attn_q.weight",
                (spec.n_embd, 2 * spec.n_heads * spec.head_dim),
                qt_in,
                lambda k=sa + "q_proj.weight", qt=qt_in: _encode_matrix(ck.read_bf16_as_f32(k), qt),
            )
            reg_or_write(
                shard1,
                bp + "attn_k.weight",
                (spec.n_embd, spec.n_kv_heads * spec.head_dim),
                qt_in,
                lambda k=sa + "k_proj.weight", qt=qt_in: _encode_matrix(ck.read_bf16_as_f32(k), qt),
            )
            reg_or_write(
                shard1,
                bp + "attn_v.weight",
                (spec.n_embd, spec.n_kv_heads * spec.head_dim),
                qt_in,
                lambda k=sa + "v_proj.weight", qt=qt_in: _encode_matrix(ck.read_bf16_as_f32(k), qt),
            )
            reg_or_write(
                shard1,
                bp + "attn_output.weight",
                (spec.n_heads * spec.head_dim, spec.n_embd),
                qt_o,
                lambda k=sa + "o_proj.weight", qt=qt_o: _encode_matrix(ck.read_bf16_as_f32(k), qt),
            )
            reg_or_write(
                shard1,
                bp + "attn_q_norm.weight",
                (spec.head_dim,),
                Q.F32,
                lambda k=sa + "q_norm.weight": _read_norm_f32(ck, k, add_one=True),
            )
            reg_or_write(
                shard1,
                bp + "attn_k_norm.weight",
                (spec.head_dim,),
                Q.F32,
                lambda k=sa + "k_norm.weight": _read_norm_f32(ck, k, add_one=True),
            )
            idx_qk_key = sa + "indexer.index_qk_proj.weight"
            if spec.idx_ratio > 0 and idx_qk_key in ck:
                n_q = spec.idx_heads * spec.idx_dim
                reg_or_write(
                    shard1,
                    bp + "indexer.q_proj.weight",
                    (spec.n_embd, n_q),
                    Q.BF16,
                    lambda k=idx_qk_key, nq=n_q: _encode_matrix(ck.read_bf16_as_f32(k, 0, nq), Q.BF16),
                )
                reg_or_write(
                    shard1,
                    bp + "indexer.k_proj.weight",
                    (spec.n_embd, spec.idx_dim),
                    Q.BF16,
                    lambda k=idx_qk_key, nq=n_q: _encode_matrix(ck.read_bf16_as_f32(k, nq, spec.idx_dim), Q.BF16),
                )
                reg_or_write(
                    shard1,
                    bp + "indexer.q_norm.weight",
                    (spec.idx_dim,),
                    Q.F32,
                    lambda k=sa + "indexer.q_layernorm.weight": _read_norm_f32(ck, k, add_one=True),
                )
                reg_or_write(
                    shard1,
                    bp + "indexer.k_norm.weight",
                    (spec.idx_dim,),
                    Q.F32,
                    lambda k=sa + "indexer.k_layernorm.weight": _read_norm_f32(ck, k, add_one=True),
                )

        # Router + Shared Expert
        reg_or_write(
            shard1,
            bp + "ffn_gate_inp.weight",
            (spec.n_embd, spec.n_experts),
            Q.F32,
            lambda k=lp + "mlp.gate.weight": np.ascontiguousarray(ck.read_bf16_as_f32(k), dtype="<f4"),
        )
        reg_or_write(
            shard1,
            bp + "ffn_gate_inp_shexp.weight",
            (spec.n_embd,),
            Q.F32,
            lambda k=lp + "mlp.shared_expert_gate.weight": np.ascontiguousarray(
                ck.read_bf16_as_f32(k).reshape(spec.n_embd), dtype="<f4"
            ),
        )
        qt_sh_in = _effective_mat_qtype(spec.n_embd, dense_qtype)
        qt_sh_dn = _effective_mat_qtype(spec.shexp_ff, dense_qtype)
        reg_or_write(
            shard1,
            bp + "ffn_gate_shexp.weight",
            (spec.n_embd, spec.shexp_ff),
            qt_sh_in,
            lambda k=lp + "mlp.shared_expert.gate_proj.weight", qt=qt_sh_in: _encode_matrix(
                ck.read_bf16_as_f32(k), qt
            ),
        )
        reg_or_write(
            shard1,
            bp + "ffn_up_shexp.weight",
            (spec.n_embd, spec.shexp_ff),
            qt_sh_in,
            lambda k=lp + "mlp.shared_expert.up_proj.weight", qt=qt_sh_in: _encode_matrix(
                ck.read_bf16_as_f32(k), qt
            ),
        )
        reg_or_write(
            shard1,
            bp + "ffn_down_shexp.weight",
            (spec.shexp_ff, spec.n_embd),
            qt_sh_dn,
            lambda k=lp + "mlp.shared_expert.down_proj.weight", qt=qt_sh_dn: _encode_matrix(
                ck.read_bf16_as_f32(k), qt
            ),
        )

        # Trunk Routed Experts: strictly NVFP4 (40) + F32 .scale, streamed expert-by-expert!
        for role, proj, ne0, ne1 in (
            ("gate", "gate_proj", spec.n_embd, spec.moe_ff),
            ("up", "up_proj", spec.n_embd, spec.moe_ff),
            ("down", "down_proj", spec.moe_ff, spec.n_embd),
        ):
            w_name = bp + f"ffn_{role}_exps.weight"
            s_name = bp + f"ffn_{role}_exps.scale"
            if not emit:
                shard1.add_tensor_spec(w_name, (ne0, ne1, spec.n_experts), Q.NVFP4)
                shard1.add_tensor_spec(s_name, (spec.n_experts,), Q.F32)
            else:
                scales = np.empty(spec.n_experts, dtype="<f4")
                shard1.begin_tensor(w_name)
                for e in range(spec.n_experts):
                    ebase = f"{lp}mlp.experts.{e}.{proj}."
                    w_key = ebase + "weight"
                    if ck.dtype(w_key) != "U8":
                        raise ValueError(f"{w_key}: expected U8 NVFP4 weight, got {ck.dtype(w_key)}")
                    w_u8 = ck.array(w_key, np.uint8)
                    sc_u8 = _read_nvfp4_scale_u8(ck, ebase)
                    packed = repack_modelopt_nvfp4(
                        w_u8, sc_u8, w_key, expected_rows=ne1, expected_cols=ne0
                    )
                    shard1.write_chunk(packed)
                    scales[e] = np.float32(ck.read_f32_scalar(ebase + "weight_scale_2"))
                    stats["nvfp4_experts"] += 1
                shard1.end_tensor()
                shard1.write_tensor(s_name, scales)

    # ---- Native MTP head (blk.{n_layers}) ----
    if include_mtp:
        assert spec.mtp_prefix is not None
        mp = spec.mtp_prefix
        ml = mp + "layers.0."
        bp = f"blk.{spec.n_layers}."

        qt_eh = _effective_mat_qtype(2 * spec.n_embd, mtp_qtype)
        reg_or_write(
            shard1,
            bp + "nextn.eh_proj.weight",
            (2 * spec.n_embd, spec.n_embd),
            qt_eh,
            lambda qt=qt_eh: _encode_matrix(
                np.concatenate(
                    [
                        ck.read_bf16_as_f32(mp + "fc_embedding.weight"),
                        ck.read_bf16_as_f32(mp + "fc_hidden.weight"),
                    ],
                    axis=1,
                ),
                qt,
            ),
            bucket="mtp_tensors",
        )
        reg_or_write(
            shard1,
            bp + "nextn.enorm.weight",
            (spec.n_embd,),
            Q.F32,
            lambda: _read_norm_f32(ck, mp + "pre_fc_norm_embedding.weight", add_one=True),
            bucket="mtp_tensors",
        )
        reg_or_write(
            shard1,
            bp + "nextn.hnorm.weight",
            (hc_dim,),
            Q.F32,
            lambda: _read_norm_f32(ck, mp + "pre_fc_norm_hidden.weight", add_one=True),
            bucket="mtp_tensors",
        )
        reg_or_write_hc(
            shard1, bp + "nextn.hc_head", mp + "hyper_connection_mixer.", with_inject=False,
            mat_qtype=mtp_qtype, bucket="mtp_tensors",
        )
        reg_or_write_hc(
            shard1, bp + "hc_attn", ml + "attn_hyper_connection.", with_inject=True,
            mat_qtype=mtp_qtype, bucket="mtp_tensors",
        )
        reg_or_write_hc(
            shard1, bp + "hc_ffn", ml + "mlp_hyper_connection.", with_inject=True,
            mat_qtype=mtp_qtype, bucket="mtp_tensors",
        )

        sa = ml + "self_attn."
        qt_in = _effective_mat_qtype(spec.n_embd, mtp_qtype)
        qt_o = _effective_mat_qtype(spec.n_heads * spec.head_dim, mtp_qtype)
        reg_or_write(
            shard1,
            bp + "attn_q.weight",
            (spec.n_embd, 2 * spec.n_heads * spec.head_dim),
            qt_in,
            lambda k=sa + "q_proj.weight", qt=qt_in: _encode_matrix(ck.read_bf16_as_f32(k), qt),
            bucket="mtp_tensors",
        )
        reg_or_write(
            shard1,
            bp + "attn_k.weight",
            (spec.n_embd, spec.n_kv_heads * spec.head_dim),
            qt_in,
            lambda k=sa + "k_proj.weight", qt=qt_in: _encode_matrix(ck.read_bf16_as_f32(k), qt),
            bucket="mtp_tensors",
        )
        reg_or_write(
            shard1,
            bp + "attn_v.weight",
            (spec.n_embd, spec.n_kv_heads * spec.head_dim),
            qt_in,
            lambda k=sa + "v_proj.weight", qt=qt_in: _encode_matrix(ck.read_bf16_as_f32(k), qt),
            bucket="mtp_tensors",
        )
        reg_or_write(
            shard1,
            bp + "attn_output.weight",
            (spec.n_heads * spec.head_dim, spec.n_embd),
            qt_o,
            lambda k=sa + "o_proj.weight", qt=qt_o: _encode_matrix(ck.read_bf16_as_f32(k), qt),
            bucket="mtp_tensors",
        )
        reg_or_write(
            shard1,
            bp + "attn_q_norm.weight",
            (spec.head_dim,),
            Q.F32,
            lambda k=sa + "q_norm.weight": _read_norm_f32(ck, k, add_one=True),
            bucket="mtp_tensors",
        )
        reg_or_write(
            shard1,
            bp + "attn_k_norm.weight",
            (spec.head_dim,),
            Q.F32,
            lambda k=sa + "k_norm.weight": _read_norm_f32(ck, k, add_one=True),
            bucket="mtp_tensors",
        )
        if spec.mtp_has_indexer:
            idx_qk_key = sa + "indexer.index_qk_proj.weight"
            n_q = spec.idx_heads * spec.idx_dim
            reg_or_write(
                shard1,
                bp + "indexer.q_proj.weight",
                (spec.n_embd, n_q),
                Q.BF16,
                lambda k=idx_qk_key, nq=n_q: _encode_matrix(ck.read_bf16_as_f32(k, 0, nq), Q.BF16),
                bucket="mtp_tensors",
            )
            reg_or_write(
                shard1,
                bp + "indexer.k_proj.weight",
                (spec.n_embd, spec.idx_dim),
                Q.BF16,
                lambda k=idx_qk_key, nq=n_q: _encode_matrix(ck.read_bf16_as_f32(k, nq, spec.idx_dim), Q.BF16),
                bucket="mtp_tensors",
            )
            reg_or_write(
                shard1,
                bp + "indexer.q_norm.weight",
                (spec.idx_dim,),
                Q.F32,
                lambda k=sa + "indexer.q_layernorm.weight": _read_norm_f32(ck, k, add_one=True),
                bucket="mtp_tensors",
            )
            reg_or_write(
                shard1,
                bp + "indexer.k_norm.weight",
                (spec.idx_dim,),
                Q.F32,
                lambda k=sa + "indexer.k_layernorm.weight": _read_norm_f32(ck, k, add_one=True),
                bucket="mtp_tensors",
            )

        reg_or_write(
            shard1,
            bp + "ffn_gate_inp.weight",
            (spec.n_embd, spec.n_experts),
            Q.F32,
            lambda k=ml + "mlp.gate.weight": np.ascontiguousarray(ck.read_bf16_as_f32(k), dtype="<f4"),
            bucket="mtp_tensors",
        )
        reg_or_write(
            shard1,
            bp + "ffn_gate_inp_shexp.weight",
            (spec.n_embd,),
            Q.F32,
            lambda k=ml + "mlp.shared_expert_gate.weight": np.ascontiguousarray(
                ck.read_bf16_as_f32(k).reshape(spec.n_embd), dtype="<f4"
            ),
            bucket="mtp_tensors",
        )
        qt_sh_in = _effective_mat_qtype(spec.n_embd, mtp_qtype)
        qt_sh_dn = _effective_mat_qtype(spec.shexp_ff, mtp_qtype)
        reg_or_write(
            shard1,
            bp + "ffn_gate_shexp.weight",
            (spec.n_embd, spec.shexp_ff),
            qt_sh_in,
            lambda k=ml + "mlp.shared_expert.gate_proj.weight", qt=qt_sh_in: _encode_matrix(
                ck.read_bf16_as_f32(k), qt
            ),
            bucket="mtp_tensors",
        )
        reg_or_write(
            shard1,
            bp + "ffn_up_shexp.weight",
            (spec.n_embd, spec.shexp_ff),
            qt_sh_in,
            lambda k=ml + "mlp.shared_expert.up_proj.weight", qt=qt_sh_in: _encode_matrix(
                ck.read_bf16_as_f32(k), qt
            ),
            bucket="mtp_tensors",
        )
        reg_or_write(
            shard1,
            bp + "ffn_down_shexp.weight",
            (spec.shexp_ff, spec.n_embd),
            qt_sh_dn,
            lambda k=ml + "mlp.shared_expert.down_proj.weight", qt=qt_sh_dn: _encode_matrix(
                ck.read_bf16_as_f32(k), qt
            ),
            bucket="mtp_tensors",
        )

        # MTP routed experts (NEVER NVFP4 — always converted to mtp_qtype, streamed expert-by-expert)
        qt_me_gu = _effective_mat_qtype(spec.n_embd, mtp_qtype)
        qt_me_dn = _effective_mat_qtype(spec.moe_ff, mtp_qtype)

        def _read_unfused_mtp_expert(e: int, proj: str, exp_rows: int, exp_cols: int) -> np.ndarray:
            ebase = f"{ml}mlp.experts.{e}.{proj}."
            w_key = ebase + "weight"
            if _is_nvfp4_tensor(ck, ebase):
                if ck.dtype(w_key) != "U8":
                    raise ValueError(f"{w_key}: expected U8 NVFP4 weight, got {ck.dtype(w_key)}")
                w_u8 = ck.array(w_key, np.uint8)
                sc_u8 = _read_nvfp4_scale_u8(ck, ebase)
                _validate_nvfp4_pair(
                    w_u8, sc_u8, w_key, expected_rows=exp_rows, expected_cols=exp_cols
                )
                s2 = ck.read_f32_scalar(ebase + "weight_scale_2")
                return nvfp4_dequant(w_u8, sc_u8, s2)
            return ck.read_bf16_as_f32(w_key)

        if not emit:
            shard1.add_tensor_spec(bp + "ffn_gate_exps.weight", (spec.n_embd, spec.moe_ff, spec.n_experts), qt_me_gu)
            shard1.add_tensor_spec(bp + "ffn_up_exps.weight", (spec.n_embd, spec.moe_ff, spec.n_experts), qt_me_gu)
            shard1.add_tensor_spec(bp + "ffn_down_exps.weight", (spec.moe_ff, spec.n_embd, spec.n_experts), qt_me_dn)
        else:
            gu_key = ml + "mlp.experts.gate_up_proj"
            dn_key = ml + "mlp.experts.down_proj"
            # Stream gate
            shard1.begin_tensor(bp + "ffn_gate_exps.weight")
            for e in range(spec.n_experts):
                if spec.mtp_experts_fused:
                    gu = ck.read_bf16_as_f32(gu_key, e, 1)[0]
                    mat = gu[: spec.moe_ff]
                else:
                    mat = _read_unfused_mtp_expert(e, "gate_proj", spec.moe_ff, spec.n_embd)
                shard1.write_chunk(_encode_matrix(mat, qt_me_gu))
            shard1.end_tensor()
            stats["mtp_tensors"] += 1

            # Stream up
            shard1.begin_tensor(bp + "ffn_up_exps.weight")
            for e in range(spec.n_experts):
                if spec.mtp_experts_fused:
                    gu = ck.read_bf16_as_f32(gu_key, e, 1)[0]
                    mat = gu[spec.moe_ff :]
                else:
                    mat = _read_unfused_mtp_expert(e, "up_proj", spec.moe_ff, spec.n_embd)
                shard1.write_chunk(_encode_matrix(mat, qt_me_gu))
            shard1.end_tensor()
            stats["mtp_tensors"] += 1

            # Stream down
            shard1.begin_tensor(bp + "ffn_down_exps.weight")
            for e in range(spec.n_experts):
                if spec.mtp_experts_fused:
                    mat = ck.read_bf16_as_f32(dn_key, e, 1)[0]
                else:
                    mat = _read_unfused_mtp_expert(e, "down_proj", spec.n_embd, spec.moe_ff)
                shard1.write_chunk(_encode_matrix(mat, qt_me_dn))
            shard1.end_tensor()
            stats["mtp_tensors"] += 1

    # ---- PLE n-gram table (per_layer_token_embd.weight) ----
    if ple_qtype is not None:
        assert spec.ple_row_dim is not None and spec.ple_total_rows > 0
        ple_writer = shard2 if shard2 is not None else shard1
        block_elems, _ = GGML_QUANT_SIZES[ple_qtype]
        if spec.ple_row_dim % block_elems != 0:
            raise ValueError(
                f"PLE row dim {spec.ple_row_dim} is not divisible by {ple_qtype.name} block size {block_elems}"
            )
        if not emit:
            for s_idx in sorted(spec.ple_shards):
                sname = spec.ple_shards[s_idx]
                s_dt = ck.dtype(sname)
                if s_dt not in _SUPPORTED_PLE_SRC_DTYPES:
                    raise ValueError(
                        f"PLE shard {sname} has unsupported source dtype {s_dt!r} "
                        f"(supported: {', '.join(sorted(_SUPPORTED_PLE_SRC_DTYPES))}; "
                        "pass --ple-gguf <existing-ple-shard.gguf> to reuse an existing PLE GGUF)"
                    )
            ple_writer.add_tensor_spec("per_layer_token_embd.weight", (spec.ple_row_dim, spec.ple_total_rows), ple_qtype)
        else:
            ple_chunk = max(chunk_rows, 65536)
            ple_writer.begin_tensor("per_layer_token_embd.weight")
            for s_idx in sorted(spec.ple_shards):
                sname = spec.ple_shards[s_idx]
                s_rows = int(ck.shape(sname)[0])
                s_dt = ck.dtype(sname)
                scale = np.float32(_ple_shard_scale(ck, sname)) if s_dt == "F8_E4M3" else np.float32(1.0)
                for r0 in range(0, s_rows, ple_chunk):
                    rc = min(ple_chunk, s_rows - r0)
                    if s_dt == "F8_E4M3":
                        raw_u8 = ck.read_slice(sname, r0, rc)
                        n_nan = int(np.count_nonzero((raw_u8 & np.uint8(0x7F)) == np.uint8(0x7F)))
                        if n_nan:
                            raise ValueError(
                                f"{sname}: invalid FP8 E4M3FN NaN values in rows [{r0}:{r0 + rc}] "
                                f"(fail-closed): nan={n_nan}"
                            )
                        vals_f32 = _E4M3_LUT[raw_u8] * scale
                    else:
                        vals_f32 = ck.read_bf16_as_f32(sname, r0, rc)
                    ple_writer.write_chunk(_encode_matrix(vals_f32, ple_qtype))
                    stats["ple_rows"] += rc
            ple_writer.end_tensor()

    return stats


# -------------------------------------------------------------------------------------- CLI subcommand: inspect
def inspect_checkpoint(model_dir: pathlib.Path) -> dict[str, Any]:
    with StreamingCheckpoint(model_dir) as ck:
        spec = load_qwen4_spec(model_dir, ck)
        nvfp4_trunk_projs = 0
        for il in range(spec.n_layers):
            lp = f"{spec.prefix}layers.{il}."
            for e in range(spec.n_experts):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    if _is_nvfp4_tensor(ck, f"{lp}mlp.experts.{e}.{proj}."):
                        nvfp4_trunk_projs += 1

        # Exact planned size estimates for default Q8_0 dense / Q8_0 MTP / Q8_0 PLE
        dummy_tok: list[tuple[str, Any, GGUFValueType, GGUFValueType | None]] = []
        ple_convertible = bool(spec.ple_shards) and all(
            ck.dtype(s) in _SUPPORTED_PLE_SRC_DTYPES for s in spec.ple_shards.values()
        )
        w1 = StreamingGGUFWriter(model_dir / "_est_s1.gguf")
        w2 = StreamingGGUFWriter(model_dir / "_est_s2.gguf") if ple_convertible else None
        include_mtp = spec.mtp_prefix is not None
        ple_qt = (
            Q.Q8_0
            if (ple_convertible and spec.ple_row_dim and spec.ple_row_dim % 32 == 0)
            else (Q.BF16 if ple_convertible else None)
        )
        _add_model_kvs(w1, spec, include_mtp=include_mtp, model_name=model_dir.name, tok_kvs=dummy_tok)
        _plan_and_emit(
            ck, spec, dense_qtype=Q.Q8_0, mtp_qtype=Q.Q8_0, include_mtp=include_mtp,
            ple_qtype=ple_qt, chunk_rows=4096, shard1=w1, shard2=w2, emit=False,
        )
        s1_est = w1.planned_file_size()
        s2_est = w2.planned_file_size() if w2 is not None else 0

    return {
        "model_dir": str(model_dir),
        "architecture": "qwen4exp",
        "prefix": spec.prefix,
        "num_hidden_layers": spec.n_layers,
        "linear_attention_layers": sum(1 for x in spec.layer_types if x == "linear_attention"),
        "full_attention_layers": sum(1 for x in spec.layer_types if x == "full_attention"),
        "hidden_size": spec.n_embd,
        "vocab_size": spec.vocab_size,
        "num_experts": spec.n_experts,
        "num_experts_per_tok": spec.n_exp_used,
        "moe_intermediate_size": spec.moe_ff,
        "nvfp4_trunk_expert_projections": nvfp4_trunk_projs,
        "nvfp4_trunk_expert_projections_expected": spec.n_layers * spec.n_experts * 3,
        "has_mtp": spec.mtp_prefix is not None,
        "mtp_experts_fused": spec.mtp_experts_fused,
        "has_ple_config": bool(spec.ple_layers),
        "ple_layers": spec.ple_layers,
        "ple_shard_count": len(spec.ple_shards),
        "ple_total_rows": spec.ple_total_rows,
        "ple_row_dim": spec.ple_row_dim,
        "estimated_shard1_bytes_q8_0": s1_est,
        "estimated_shard2_bytes_ple": s2_est,
        "estimated_total_bytes": s1_est + s2_est,
    }


def cmd_inspect(a: argparse.Namespace) -> int:
    info = inspect_checkpoint(pathlib.Path(a.model))
    if getattr(a, "json", False):
        print(json.dumps(info, indent=2))
        return 0
    print(f"model:       {info['model_dir']}")
    print(f"arch:        {info['architecture']} (prefix: {info['prefix']})")
    print(
        f"layers:      {info['num_hidden_layers']} "
        f"({info['linear_attention_layers']} GDN + {info['full_attention_layers']} full_attention)"
    )
    print(
        f"experts:     {info['num_experts']} (top-{info['num_experts_per_tok']}, moe_ff={info['moe_intermediate_size']})"
    )
    print(
        f"NVFP4 projs: {info['nvfp4_trunk_expert_projections']} / "
        f"{info['nvfp4_trunk_expert_projections_expected']} trunk expert projections"
    )
    print(f"MTP head:    {'yes' if info['has_mtp'] else 'no'} (fused={info['mtp_experts_fused']})")
    print(
        f"PLE table:   {'yes' if info['has_ple_config'] else 'no'} "
        f"(layers={info['ple_layers']}, shards={info['ple_shard_count']}, "
        f"rows={info['ple_total_rows']} x {info['ple_row_dim']})"
    )
    print(
        f"est. size:   shard1={info['estimated_shard1_bytes_q8_0'] / (1 << 30):.2f} GiB, "
        f"shard2(PLE)={info['estimated_shard2_bytes_ple'] / (1 << 30):.2f} GiB, "
        f"total={info['estimated_total_bytes'] / (1 << 30):.2f} GiB"
    )
    return 0


# -------------------------------------------------------------------------------------- CLI subcommand: convert
def cmd_convert(a: argparse.Namespace) -> int:
    if a.chunk_rows < 1:
        raise ValueError(f"--chunk-rows must be >= 1, got {a.chunk_rows}")
    t0 = time.monotonic()
    model_dir = pathlib.Path(a.model)
    outfile = pathlib.Path(a.outfile)
    dense_qtype = _DTYPE_FROM_NAME[a.dense_dtype]
    mtp_qtype = _DTYPE_FROM_NAME[a.mtp_dtype]
    ple_gguf_path = pathlib.Path(a.ple_gguf) if a.ple_gguf else None
    template_gguf_path = pathlib.Path(a.template_gguf) if a.template_gguf else None
    tmp_dir = pathlib.Path(a.tmp_dir) if a.tmp_dir else None

    with StreamingCheckpoint(model_dir) as ck:
        spec = load_qwen4_spec(model_dir, ck)

        include_mtp = (spec.mtp_prefix is not None) and (not a.no_mtp)

        # Resolve PLE mode
        if ple_gguf_path is not None:
            _validate_external_ple_gguf(ple_gguf_path, spec)
            effective_ple_mode = "none"
        elif a.ple_mode is not None:
            effective_ple_mode = a.ple_mode
        else:
            effective_ple_mode = "q8_0" if spec.ple_shards else "none"

        if effective_ple_mode != "none" and not spec.ple_shards:
            if a.ple_mode is not None:
                raise ValueError(
                    f"--ple-mode {a.ple_mode} requested, but no ngram_embedding PLE shards exist in {model_dir}"
                )
            effective_ple_mode = "none"
        ple_qtype = None if effective_ple_mode == "none" else _DTYPE_FROM_NAME[effective_ple_mode]
        write_ple = ple_qtype is not None

        shard1_path, shard2_path = _resolve_output_paths(
            outfile, write_ple=write_ple, single_file=a.single_file
        )
        tok_kvs = build_tokenizer_kvs(
            model_dir,
            spec.tc,
            spec.root_cfg,
            template_gguf=template_gguf_path,
            chat_template_path=a.chat_template,
        )
        model_name = a.name or model_dir.name

        w1 = StreamingGGUFWriter(shard1_path, tmp_dir=tmp_dir)
        w2 = StreamingGGUFWriter(shard2_path, tmp_dir=tmp_dir) if shard2_path is not None else None
        _add_model_kvs(w1, spec, include_mtp=include_mtp, model_name=model_name, tok_kvs=tok_kvs)
        if w2 is not None:
            w2.add_string("general.architecture", "qwen4exp")
            w2.add_uint32("general.alignment", GGUF_DEFAULT_ALIGNMENT)

        # Pass 1: plan all tensors so headers, split counts, and disk requirements are exact
        _plan_and_emit(
            ck,
            spec,
            dense_qtype=dense_qtype,
            mtp_qtype=mtp_qtype,
            include_mtp=include_mtp,
            ple_qtype=ple_qtype,
            chunk_rows=a.chunk_rows,
            shard1=w1,
            shard2=w2,
            emit=False,
        )
        if w2 is not None:
            total_tensors = len(w1.tensors) + len(w2.tensors)
            w1.add_uint16("split.no", 0)
            w1.add_uint16("split.count", 2)
            w1.add_int32("split.tensors.count", total_tensors)
            w2.add_uint16("split.no", 1)
            w2.add_uint16("split.count", 2)
            w2.add_int32("split.tensors.count", total_tensors)

        s1_planned = w1.planned_file_size()
        s2_planned = w2.planned_file_size() if w2 is not None else 0
        total_planned = s1_planned + s2_planned

        if a.dry_run:
            print(
                f"nvfp4_poly_pack [dry-run]: shard1={shard1_path} ({len(w1.tensors)} tensors, "
                f"{s1_planned:,} B)"
                + (
                    f"; shard2={shard2_path} ({len(w2.tensors)} tensor, {s2_planned:,} B)"
                    if w2 is not None
                    else ""
                )
            )
            return 0

        if not a.skip_disk_check:
            _check_free_disk(
                shard1_path.parent,
                total_planned,
                tmp_dir=tmp_dir,
                tmp_required_bytes=total_planned,
            )

        # Pass 2: stream payloads to .part files and atomically commit shard 2 before shard 1
        s2_committed = False
        try:
            w1.open()
            if w2 is not None:
                w2.open()
            stats = _plan_and_emit(
                ck,
                spec,
                dense_qtype=dense_qtype,
                mtp_qtype=mtp_qtype,
                include_mtp=include_mtp,
                ple_qtype=ple_qtype,
                chunk_rows=a.chunk_rows,
                shard1=w1,
                shard2=w2,
                emit=True,
            )
            s2_bytes = 0
            if w2 is not None:
                s2_bytes = w2.finish()
                s2_committed = True
            s1_bytes = w1.finish()
        except Exception:
            w1.abort()
            if w2 is not None:
                w2.abort()
            if s2_committed and shard2_path is not None:
                try:
                    if shard2_path.exists():
                        shard2_path.unlink()
                except OSError:
                    pass
            raise

    elapsed = time.monotonic() - t0
    peak_rss = _peak_rss_bytes()
    out_files = [str(shard1_path)] + ([str(shard2_path)] if shard2_path is not None else [])
    manifest = {
        "source": str(model_dir),
        "architecture": "qwen4exp",
        "policy": "experts-only-nvfp4",
        "outputs": out_files,
        "shard1_bytes": s1_bytes,
        "shard2_bytes": s2_bytes,
        "total_bytes": s1_bytes + s2_bytes,
        "dense_dtype": a.dense_dtype,
        "mtp_included": include_mtp,
        "mtp_dtype": a.mtp_dtype if include_mtp else None,
        "ple_mode": effective_ple_mode,
        "ple_gguf": str(ple_gguf_path) if ple_gguf_path is not None else None,
        "nvfp4_expert_projections": stats["nvfp4_experts"],
        "ple_rows_written": stats["ple_rows"],
        "seconds": round(elapsed, 2),
        "peak_rss_bytes": peak_rss,
    }
    manifest_path = pathlib.Path(str(shard1_path) + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"nvfp4_poly_pack: wrote {', '.join(out_files)} "
        f"({(s1_bytes + s2_bytes) / (1 << 20):.2f} MiB) in {elapsed:.2f} s; "
        f"peak RSS {peak_rss / (1 << 20):.1f} MiB; manifest {manifest_path.name}",
        flush=True,
    )

    if a.verify:
        v_ns = argparse.Namespace(
            model=str(model_dir),
            gguf=str(shard1_path),
            ple_gguf=str(ple_gguf_path) if ple_gguf_path is not None else None,
            experts_per_layer=2,
            all_experts=bool(a.all_experts),
            seed=20261228,
            ple_samples=32,
        )
        return cmd_verify(v_ns)
    return 0


# -------------------------------------------------------------------------------------- CLI subcommand: verify
def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64, copy=False).reshape(-1)
    bf = b.astype(np.float64, copy=False).reshape(-1)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _dequant_gguf_tensor(t) -> np.ndarray:
    if t.tensor_type == Q.F32:
        return np.asarray(t.data, dtype=np.float32)
    if t.tensor_type == Q.F16:
        return np.asarray(t.data, dtype=np.float16).astype(np.float32)
    return dequantize(np.ascontiguousarray(t.data), t.tensor_type).astype(np.float32)


def _check_matrix_parity(
    name: str,
    t,
    ref_f32: np.ndarray,
    failures: list[str],
    *,
    q8_min_cos: float = 0.999,
    q4_min_cos: float = 0.99,
) -> None:
    got = _dequant_gguf_tensor(t).reshape(ref_f32.shape)
    if t.tensor_type == Q.F32:
        err = float(np.abs(got - ref_f32).max()) if ref_f32.size else 0.0
        if err > 1e-6:
            failures.append(f"{name} (F32): max_abs_err={err:.3e} > 1e-6")
    elif t.tensor_type == Q.BF16:
        ref_bf = dequantize(
            quantize(np.ascontiguousarray(ref_f32, dtype=np.float32), Q.BF16), Q.BF16
        ).reshape(ref_f32.shape)
        err = float(np.abs(got - ref_bf).max()) if ref_bf.size else 0.0
        if err > 0.0:
            failures.append(f"{name} (BF16): max_abs_err={err:.3e} != 0")
    else:
        cos = _cosine(ref_f32, got)
        bar = q8_min_cos if t.tensor_type == Q.Q8_0 else q4_min_cos
        if cos < bar:
            failures.append(f"{name} ({t.tensor_type.name}): cosine={cos:.6f} < {bar}")


def cmd_verify(a: argparse.Namespace) -> int:
    if a.experts_per_layer < 1:
        raise ValueError(f"--experts-per-layer must be >= 1, got {a.experts_per_layer}")
    model_dir = pathlib.Path(a.model)
    gguf_path = pathlib.Path(a.gguf)
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    rd = GGUFReader(str(gguf_path))
    T = {t.name: t for t in rd.tensors}

    # Auto-detect shard 2 sibling if not explicitly passed via --ple-gguf
    ple_reader: GGUFReader | None = None
    ple_source_path: pathlib.Path | None = None
    if a.ple_gguf:
        ple_source_path = pathlib.Path(a.ple_gguf)
        ple_reader = GGUFReader(str(ple_source_path))
    elif "per_layer_token_embd.weight" not in T and gguf_path.name.endswith("-00001-of-00002.gguf"):
        sib = gguf_path.with_name(gguf_path.name[: -len("-00001-of-00002.gguf")] + "-00002-of-00002.gguf")
        if sib.is_file():
            ple_source_path = sib
            ple_reader = GGUFReader(str(sib))

    def field_val(key: str, default: Any = None) -> Any:
        f = rd.fields.get(key)
        return default if f is None else f.contents()

    with StreamingCheckpoint(model_dir) as ck:
        spec = load_qwen4_spec(model_dir, ck)
        pfx = spec.prefix
        nv_per_k = spec.nv // spec.nk if spec.nk > 0 else 1

        # 1. Metadata & PLE hash constants
        check(field_val("general.architecture") == "qwen4exp", f"bad general.architecture={field_val('general.architecture')!r}")
        has_mtp_in_gguf = f"blk.{spec.n_layers}.nextn.eh_proj.weight" in T
        expected_blocks = spec.n_layers + (1 if has_mtp_in_gguf else 0)
        for k, want in (
            ("qwen4exp.block_count", expected_blocks),
            ("qwen4exp.embedding_length", spec.n_embd),
            ("qwen4exp.expert_count", spec.n_experts),
            ("qwen4exp.expert_used_count", spec.n_exp_used),
            ("qwen4exp.expert_feed_forward_length", spec.moe_ff),
            ("qwen4exp.expert_shared_feed_forward_length", spec.shexp_ff),
            ("qwen4exp.hyper_connection.count", spec.hc),
            ("qwen4exp.hyper_connection.low_rank", spec.hc_lr),
            ("qwen4exp.attention.head_count", spec.n_heads),
            ("qwen4exp.attention.head_count_kv", spec.n_kv_heads),
            ("qwen4exp.attention.key_length", spec.head_dim),
            ("qwen4exp.attention.value_length", spec.head_dim),
            ("qwen4exp.ssm.state_size", spec.hk),
            ("qwen4exp.ssm.group_count", spec.nk),
            ("qwen4exp.ssm.time_step_rank", spec.nv),
            ("qwen4exp.ssm.inner_size", spec.nv * spec.hv),
            ("qwen4exp.ssm.conv_kernel", spec.conv_k),
            ("qwen4exp.rope.dimension_count", spec.rope_dim),
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "qwen4"),
        ):
            got = field_val(k)
            check(got == want, f"metadata {k}: got {got!r}, expected {want!r}")
        for tk in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
            check(tk in rd.fields, f"missing metadata {tk}")
        if has_mtp_in_gguf:
            check(field_val("qwen4exp.nextn_predict_layers") == 1, "missing/bad qwen4exp.nextn_predict_layers")
        if spec.ple_layers:
            check(field_val("qwen4exp.ple.layers") == spec.ple_layers, "qwen4exp.ple.layers mismatch")
            if spec.ple_eos_token_id is not None:
                check(
                    field_val("qwen4exp.ple.eos_token_id") == spec.ple_eos_token_id,
                    f"qwen4exp.ple.eos_token_id: got {field_val('qwen4exp.ple.eos_token_id')!r}, expected {spec.ple_eos_token_id!r}",
                )
            check(
                field_val("qwen4exp.ple.layer_multipliers") == spec.ple_layer_multipliers,
                "qwen4exp.ple.layer_multipliers exact int64 mismatch",
            )
            check(
                field_val("qwen4exp.ple.head_offsets") == spec.ple_head_offsets,
                "qwen4exp.ple.head_offsets exact int64 mismatch",
            )
            check(
                field_val("qwen4exp.ple.head_vocab_sizes") == spec.ple_head_vocab_sizes,
                "qwen4exp.ple.head_vocab_sizes exact int64 mismatch",
            )

        # 2. Hard Quality Redline: strictly Experts-Only NVFP4 on trunk layers 0..n_layers-1
        expected_nvfp4: set[str] = set()
        for il in range(spec.n_layers):
            for role in ("gate", "up", "down"):
                wn = f"blk.{il}.ffn_{role}_exps.weight"
                sn = f"blk.{il}.ffn_{role}_exps.scale"
                expected_nvfp4.add(wn)
                wt = T.get(wn)
                st = T.get(sn)
                check(wt is not None and wt.tensor_type == Q.NVFP4, f"policy: {wn} must exist with type NVFP4 (40)")
                check(
                    st is not None and st.tensor_type == Q.F32 and list(st.shape) == [spec.n_experts],
                    f"policy: {sn} must exist as F32 [{spec.n_experts}]",
                )
        for name, t in T.items():
            if name not in expected_nvfp4 and t.tensor_type == Q.NVFP4:
                failures.append(f"policy redline violated: non-trunk-expert tensor {name} has type NVFP4 (40)")

        # 3. ALL .scale values across EVERY layer & EVERY expert bitwise exact
        scales_checked = 0
        for il in range(spec.n_layers):
            lp = f"{pfx}layers.{il}."
            for role, proj in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
                sn = f"blk.{il}.ffn_{role}_exps.scale"
                st = T.get(sn)
                if st is None or st.tensor_type != Q.F32:
                    continue
                got_sc = np.asarray(st.data, dtype=np.float32).reshape(-1)
                ref_sc = np.array(
                    [ck.read_f32_scalar(f"{lp}mlp.experts.{e}.{proj}.weight_scale_2") for e in range(spec.n_experts)],
                    dtype=np.float32,
                )
                if not np.array_equal(got_sc.view(np.uint32), ref_sc.view(np.uint32)):
                    max_err = float(np.abs(got_sc - ref_sc).max())
                    failures.append(f"{sn}: scale bitwise mismatch (max_abs_err={max_err:.3e})")
                scales_checked += spec.n_experts

        # 4. Bit-exact NVFP4 dequantization across sampled or all experts
        rng = np.random.default_rng(a.seed)
        nvfp4_checked = 0
        max_nvfp4_err = 0.0
        for il in range(spec.n_layers):
            lp = f"{pfx}layers.{il}."
            if a.all_experts or a.experts_per_layer >= spec.n_experts:
                e_ids = list(range(spec.n_experts))
            else:
                e_ids = sorted(int(x) for x in rng.choice(spec.n_experts, size=a.experts_per_layer, replace=False))
            for role, proj in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
                wn = f"blk.{il}.ffn_{role}_exps.weight"
                sn = f"blk.{il}.ffn_{role}_exps.scale"
                wt, st = T.get(wn), T.get(sn)
                if wt is None or st is None or wt.tensor_type != Q.NVFP4:
                    continue
                w_data = np.asarray(wt.data)
                s_data = np.asarray(st.data, dtype=np.float32).reshape(-1)
                rows, cols = int(wt.shape[1]), int(wt.shape[0])
                for e in e_ids:
                    ebase = f"{lp}mlp.experts.{e}.{proj}."
                    w_key = ebase + "weight"
                    try:
                        if ck.dtype(w_key) != "U8":
                            raise ValueError(f"{w_key}: expected U8 NVFP4 weight, got {ck.dtype(w_key)}")
                        w_u8 = ck.array(w_key, np.uint8)
                        sc_u8 = _read_nvfp4_scale_u8(ck, ebase)
                        _validate_nvfp4_pair(w_u8, sc_u8, w_key, expected_rows=rows, expected_cols=cols)
                        s2 = ck.read_f32_scalar(ebase + "weight_scale_2")
                    except (ValueError, KeyError) as exc:
                        failures.append(f"blk.{il}.ffn_{role}_exps expert {e}: source NVFP4 invalid ({exc})")
                        continue
                    ref = nvfp4_dequant(w_u8, sc_u8, s2)
                    got = dequantize(np.ascontiguousarray(w_data[e]), Q.NVFP4).reshape(rows, cols).astype(np.float32)
                    got = got * np.float32(s_data[e])
                    err = float(np.abs(ref - got).max())
                    if err > max_nvfp4_err:
                        max_nvfp4_err = err
                    same = np.array_equal(
                        (ref + np.float32(0.0)).view(np.uint32),
                        (got + np.float32(0.0)).view(np.uint32),
                    )
                    if not same:
                        failures.append(
                            f"blk.{il}.ffn_{role}_exps expert {e}: NVFP4 bitwise mismatch (max_abs_err={err:.3e})"
                        )
                    nvfp4_checked += 1

        # 5. Norms, GDN/QSA/HC/PLE/Router/Dense/MTP checks
        def _check_t(name: str, ref_f32: np.ndarray, *, require_bf16: bool = False) -> None:
            t = T.get(name)
            if t is None:
                failures.append(f"missing required tensor {name}")
                return
            if require_bf16 and t.tensor_type != Q.BF16:
                failures.append(f"{name} must be BF16, got {t.tensor_type.name}")
            _check_matrix_parity(name, t, ref_f32, failures)

        _check_t(
            "output_hc_norm.weight",
            _read_norm_f32(ck, pfx + "hyper_connection_mixer.hc_norm.weight", add_one=True),
        )
        _check_t(
            "output_hc_down.weight",
            ck.read_bf16_as_f32(pfx + "hyper_connection_mixer.input_mix_weight_down.weight"),
        )
        _check_t(
            "output_hc_up.weight",
            ck.read_bf16_as_f32(pfx + "hyper_connection_mixer.input_mix_weight_up.weight"),
        )

        # Sample head, tail, and interior random rows from token_embd & output (catches chunking bugs past row 4096)
        head_n = min(8, spec.vocab_size)
        row_ids_set: set[int] = set(range(head_n))
        row_ids_set.update(range(max(0, spec.vocab_size - head_n), spec.vocab_size))
        if spec.vocab_size > 16:
            interior = rng.choice(np.arange(head_n, spec.vocab_size - head_n), size=min(8, spec.vocab_size - 2 * head_n), replace=False)
            row_ids_set.update(int(r) for r in interior)
        sample_row_ids = sorted(row_ids_set)
        for g_name, src_key in (
            ("token_embd.weight", pfx + "embed_tokens.weight"),
            ("output.weight", _read_lm_head_key(ck, spec)),
        ):
            gt = T.get(g_name)
            if gt is None:
                failures.append(f"missing required tensor {g_name}")
                continue
            dims = _normalize_gguf_2d_shape(gt.shape)
            if dims != [spec.n_embd, spec.vocab_size]:
                failures.append(f"{g_name}: shape {list(gt.shape)} != expected [{spec.n_embd}, {spec.vocab_size}]")
                continue
            ref_rows = np.concatenate([ck.read_bf16_as_f32(src_key, r, 1) for r in sample_row_ids], axis=0)
            got_rows = np.concatenate(
                [dequantize(np.ascontiguousarray(gt.data[r : r + 1]), gt.tensor_type).astype(np.float32) for r in sample_row_ids],
                axis=0,
            )
            cos = _cosine(ref_rows, got_rows)
            bar = 1.0 - 1e-6 if gt.tensor_type == Q.BF16 else 0.999
            check(cos >= bar, f"{g_name} ({gt.tensor_type.name}): cosine={cos:.6f} < {bar}")

        ple_set = set(spec.ple_layers)
        for il in range(spec.n_layers):
            lp = f"{pfx}layers.{il}."
            bp = f"blk.{il}."
            for sub, hp in (("hc_attn", "attn_hyper_connection."), ("hc_ffn", "mlp_hyper_connection.")):
                _check_t(
                    bp + f"{sub}_norm.weight",
                    _read_norm_f32(ck, lp + hp + "hc_norm.weight", add_one=True),
                )
                ref_di = np.concatenate(
                    [
                        ck.read_bf16_as_f32(lp + hp + "input_mix_weight_down.weight"),
                        ck.read_bf16_as_f32(lp + hp + "block_inject_weight.weight"),
                    ],
                    axis=0,
                )
                _check_t(bp + f"{sub}_down_inject.weight", ref_di)
                _check_t(
                    bp + f"{sub}_up.weight",
                    ck.read_bf16_as_f32(lp + hp + "input_mix_weight_up.weight"),
                )

            if il in ple_set:
                for dn, sn in (
                    ("ple_norm_key.weight", "ple.norm_key.weight"),
                    ("ple_norm_query.weight", "ple.norm_query.weight"),
                    ("ple_norm_conv.weight", "ple.norm_conv.weight"),
                ):
                    _check_t(bp + dn, _read_norm_f32(ck, lp + sn, add_one=True))
                _check_t(bp + "ple_conv1d.weight", _read_conv1d_2d(ck, lp + "ple.conv1d.weight"))
                for dn, sn in (("ple_key.weight", "ple.key_proj.weight"), ("ple_value.weight", "ple.value_proj.weight")):
                    _check_t(bp + dn, ck.read_bf16_as_f32(lp + sn), require_bf16=True)

            if spec.layer_types[il] == "linear_attention":
                la = lp + "linear_attn."
                ref_a = -np.exp(_reorder_v_heads(ck.read_bf16_as_f32(la + "A_log").reshape(spec.nv), 0, spec.nk, nv_per_k, 1)).astype(np.float32)
                ref_dt = _reorder_v_heads(ck.read_bf16_as_f32(la + "dt_bias").reshape(spec.nv), 0, spec.nk, nv_per_k, 1).astype(np.float32)
                _check_t(bp + "ssm_a", ref_a)
                _check_t(bp + "ssm_dt.bias", ref_dt)
                _check_t(bp + "ssm_norm.weight", _read_norm_f32(ck, la + "norm.weight", add_one=False))
                c = _read_conv1d_2d(ck, la + "conv1d.weight")
                qk_ch = 2 * spec.nk * spec.hk
                if spec.nk > 0 and nv_per_k > 1:
                    c = np.concatenate([c[:qk_ch], _reorder_v_heads(c[qk_ch:], 0, spec.nk, nv_per_k, spec.hv)], axis=0)
                _check_t(bp + "ssm_conv1d.weight", c)

                qkv = ck.read_bf16_as_f32(la + "in_proj_qkv.weight")
                z = ck.read_bf16_as_f32(la + "in_proj_z.weight")
                if spec.nk > 0 and nv_per_k > 1:
                    qkv = np.concatenate([qkv[:qk_ch], _reorder_v_heads(qkv[qk_ch:], 0, spec.nk, nv_per_k, spec.hv)], axis=0)
                    z = _reorder_v_heads(z, 0, spec.nk, nv_per_k, spec.hv)
                _check_t(bp + "attn_qkv_gate.weight", np.concatenate([qkv, z], axis=0))

                b_w = ck.read_bf16_as_f32(la + "in_proj_b.weight")
                a_w = ck.read_bf16_as_f32(la + "in_proj_a.weight")
                if spec.nk > 0 and nv_per_k > 1:
                    b_w = _reorder_v_heads(b_w, 0, spec.nk, nv_per_k, 1)
                    a_w = _reorder_v_heads(a_w, 0, spec.nk, nv_per_k, 1)
                _check_t(bp + "ssm_beta_alpha.weight", np.concatenate([b_w, a_w], axis=0))

                out_w = ck.read_bf16_as_f32(la + "out_proj.weight")
                if spec.nk > 0 and nv_per_k > 1:
                    out_w = _reorder_v_heads(out_w, 1, spec.nk, nv_per_k, spec.hv)
                _check_t(bp + "ssm_out.weight", out_w)
            else:
                sa = lp + "self_attn."
                for dn, sn in (
                    ("attn_q.weight", "q_proj.weight"),
                    ("attn_k.weight", "k_proj.weight"),
                    ("attn_v.weight", "v_proj.weight"),
                    ("attn_output.weight", "o_proj.weight"),
                ):
                    _check_t(bp + dn, ck.read_bf16_as_f32(sa + sn))
                _check_t(bp + "attn_q_norm.weight", _read_norm_f32(ck, sa + "q_norm.weight", add_one=True))
                _check_t(bp + "attn_k_norm.weight", _read_norm_f32(ck, sa + "k_norm.weight", add_one=True))
                idx_qk_key = sa + "indexer.index_qk_proj.weight"
                if spec.idx_ratio > 0 and idx_qk_key in ck:
                    n_q = spec.idx_heads * spec.idx_dim
                    _check_t(bp + "indexer.q_proj.weight", ck.read_bf16_as_f32(idx_qk_key, 0, n_q), require_bf16=True)
                    _check_t(bp + "indexer.k_proj.weight", ck.read_bf16_as_f32(idx_qk_key, n_q, spec.idx_dim), require_bf16=True)
                    _check_t(bp + "indexer.q_norm.weight", _read_norm_f32(ck, sa + "indexer.q_layernorm.weight", add_one=True))
                    _check_t(bp + "indexer.k_norm.weight", _read_norm_f32(ck, sa + "indexer.k_layernorm.weight", add_one=True))

            _check_t(bp + "ffn_gate_inp.weight", ck.read_bf16_as_f32(lp + "mlp.gate.weight"))
            _check_t(
                bp + "ffn_gate_inp_shexp.weight",
                ck.read_bf16_as_f32(lp + "mlp.shared_expert_gate.weight").reshape(spec.n_embd),
            )
            for dn, sn in (
                ("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                ("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
            ):
                _check_t(bp + dn, ck.read_bf16_as_f32(lp + sn))

        # Native MTP blk.{n_layers} verification
        if has_mtp_in_gguf and spec.mtp_prefix is not None:
            mp = spec.mtp_prefix
            ml = mp + "layers.0."
            bp = f"blk.{spec.n_layers}."
            ref_eh = np.concatenate(
                [ck.read_bf16_as_f32(mp + "fc_embedding.weight"), ck.read_bf16_as_f32(mp + "fc_hidden.weight")],
                axis=1,
            )
            _check_t(bp + "nextn.eh_proj.weight", ref_eh)
            _check_t(bp + "nextn.enorm.weight", _read_norm_f32(ck, mp + "pre_fc_norm_embedding.weight", add_one=True))
            _check_t(bp + "nextn.hnorm.weight", _read_norm_f32(ck, mp + "pre_fc_norm_hidden.weight", add_one=True))
            _check_t(bp + "nextn.hc_head_norm.weight", _read_norm_f32(ck, mp + "hyper_connection_mixer.hc_norm.weight", add_one=True))
            _check_t(bp + "nextn.hc_head_down.weight", ck.read_bf16_as_f32(mp + "hyper_connection_mixer.input_mix_weight_down.weight"))
            _check_t(bp + "nextn.hc_head_up.weight", ck.read_bf16_as_f32(mp + "hyper_connection_mixer.input_mix_weight_up.weight"))
            for sub, hp in (("hc_attn", "attn_hyper_connection."), ("hc_ffn", "mlp_hyper_connection.")):
                _check_t(bp + f"{sub}_norm.weight", _read_norm_f32(ck, ml + hp + "hc_norm.weight", add_one=True))
                ref_di = np.concatenate([ck.read_bf16_as_f32(ml + hp + "input_mix_weight_down.weight"), ck.read_bf16_as_f32(ml + hp + "block_inject_weight.weight")], axis=0)
                _check_t(bp + f"{sub}_down_inject.weight", ref_di)
                _check_t(bp + f"{sub}_up.weight", ck.read_bf16_as_f32(ml + hp + "input_mix_weight_up.weight"))
            sa = ml + "self_attn."
            for dn, sn in (
                ("attn_q.weight", "q_proj.weight"),
                ("attn_k.weight", "k_proj.weight"),
                ("attn_v.weight", "v_proj.weight"),
                ("attn_output.weight", "o_proj.weight"),
            ):
                _check_t(bp + dn, ck.read_bf16_as_f32(sa + sn))
            _check_t(bp + "attn_q_norm.weight", _read_norm_f32(ck, sa + "q_norm.weight", add_one=True))
            _check_t(bp + "attn_k_norm.weight", _read_norm_f32(ck, sa + "k_norm.weight", add_one=True))
            if spec.mtp_has_indexer:
                idx_qk_key = sa + "indexer.index_qk_proj.weight"
                n_q = spec.idx_heads * spec.idx_dim
                _check_t(bp + "indexer.q_proj.weight", ck.read_bf16_as_f32(idx_qk_key, 0, n_q), require_bf16=True)
                _check_t(bp + "indexer.k_proj.weight", ck.read_bf16_as_f32(idx_qk_key, n_q, spec.idx_dim), require_bf16=True)
                _check_t(bp + "indexer.q_norm.weight", _read_norm_f32(ck, sa + "indexer.q_layernorm.weight", add_one=True))
                _check_t(bp + "indexer.k_norm.weight", _read_norm_f32(ck, sa + "indexer.k_layernorm.weight", add_one=True))
            _check_t(bp + "ffn_gate_inp.weight", ck.read_bf16_as_f32(ml + "mlp.gate.weight"))
            _check_t(bp + "ffn_gate_inp_shexp.weight", ck.read_bf16_as_f32(ml + "mlp.shared_expert_gate.weight").reshape(spec.n_embd))
            for dn, sn in (
                ("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                ("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
            ):
                _check_t(bp + dn, ck.read_bf16_as_f32(ml + sn))

            # Sampled MTP experts
            mtp_e_ids = list(range(min(spec.n_experts, max(1, a.experts_per_layer))))
            gu_key = ml + "mlp.experts.gate_up_proj"
            dn_key = ml + "mlp.experts.down_proj"
            for role, proj in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
                mt = T.get(bp + f"ffn_{role}_exps.weight")
                if mt is None:
                    failures.append(f"missing MTP tensor {bp}ffn_{role}_exps.weight")
                    continue
                check(mt.tensor_type != Q.NVFP4, f"policy: MTP {bp}ffn_{role}_exps.weight must not be NVFP4")
                m_data = np.asarray(mt.data)
                for e in mtp_e_ids:
                    if spec.mtp_experts_fused:
                        if role == "gate":
                            ref_e = ck.read_bf16_as_f32(gu_key, e, 1)[0][: spec.moe_ff]
                        elif role == "up":
                            ref_e = ck.read_bf16_as_f32(gu_key, e, 1)[0][spec.moe_ff :]
                        else:
                            ref_e = ck.read_bf16_as_f32(dn_key, e, 1)[0]
                    else:
                        ebase = f"{ml}mlp.experts.{e}.{proj}."
                        w_key = ebase + "weight"
                        exp_rows = spec.n_embd if role == "down" else spec.moe_ff
                        exp_cols = spec.moe_ff if role == "down" else spec.n_embd
                        if _is_nvfp4_tensor(ck, ebase):
                            try:
                                if ck.dtype(w_key) != "U8":
                                    raise ValueError(f"{w_key}: expected U8 NVFP4 weight, got {ck.dtype(w_key)}")
                                w_u8 = ck.array(w_key, np.uint8)
                                sc_u8 = _read_nvfp4_scale_u8(ck, ebase)
                                _validate_nvfp4_pair(
                                    w_u8, sc_u8, w_key, expected_rows=exp_rows, expected_cols=exp_cols
                                )
                                s2 = ck.read_f32_scalar(ebase + "weight_scale_2")
                            except (ValueError, KeyError) as exc:
                                failures.append(f"MTP {bp}ffn_{role}_exps expert {e}: source NVFP4 invalid ({exc})")
                                continue
                            ref_e = nvfp4_dequant(w_u8, sc_u8, s2)
                        else:
                            ref_e = ck.read_bf16_as_f32(w_key)
                    got_e = dequantize(np.ascontiguousarray(m_data[e]), mt.tensor_type).reshape(ref_e.shape).astype(np.float32)
                    cos = _cosine(ref_e, got_e)
                    bar = (1.0 - 1e-6) if mt.tensor_type == Q.BF16 else (0.999 if mt.tensor_type == Q.Q8_0 else 0.99)
                    check(cos >= bar, f"MTP {bp}ffn_{role}_exps expert {e} ({mt.tensor_type.name}): cosine={cos:.6f} < {bar}")

        # PLE table type, shape, and cosine verification
        if ple_reader is not None:
            ple_tensor = next((x for x in ple_reader.tensors if x.name == "per_layer_token_embd.weight"), None)
        else:
            ple_tensor = T.get("per_layer_token_embd.weight")
        ple_min_cos: float | None = None
        if ple_tensor is not None:
            ple_dims = _normalize_gguf_2d_shape(ple_tensor.shape)
            if len(ple_dims) != 2:
                failures.append(f"PLE per_layer_token_embd.weight has shape {list(ple_tensor.shape)}, expected 2D")
            else:
                width, total_rows = ple_dims[0], ple_dims[1]
                ple_type_ok = True
                try:
                    _validate_ple_tensor_type(ple_tensor.tensor_type, width, "PLE")
                except ValueError as exc:
                    failures.append(str(exc))
                    ple_type_ok = False
                if ple_type_ok and spec.ple_shards:
                    dims_ok = (width == spec.ple_row_dim) and (total_rows == spec.ple_total_rows)
                    check(width == spec.ple_row_dim, f"PLE width {width} != {spec.ple_row_dim}")
                    check(total_rows == spec.ple_total_rows, f"PLE rows {total_rows} != {spec.ple_total_rows}")
                    if dims_ok and all(ck.dtype(s) in _SUPPORTED_PLE_SRC_DTYPES for s in spec.ple_shards.values()):
                        shard_spans: list[tuple[int, int, str, float]] = []
                        acc = 0
                        for s_idx in sorted(spec.ple_shards):
                            sname = spec.ple_shards[s_idx]
                            sr = int(ck.shape(sname)[0])
                            sc = _ple_shard_scale(ck, sname) if ck.dtype(sname) == "F8_E4M3" else 1.0
                            shard_spans.append((acc, acc + sr, sname, sc))
                            acc += sr
                        n_samp = min(total_rows, max(1, a.ple_samples))
                        row_picks = sorted(int(x) for x in rng.choice(total_rows, size=n_samp, replace=False))
                        tbl = np.asarray(ple_tensor.data).reshape(total_rows, -1)
                        ple_min_cos = 1.0
                        for r in row_picks:
                            src_row = None
                            for a0, a1, sname, sc in shard_spans:
                                if a0 <= r < a1:
                                    if ck.dtype(sname) == "F8_E4M3":
                                        raw_u8 = ck.read_slice(sname, r - a0, 1)[0]
                                        if int(np.count_nonzero((raw_u8 & np.uint8(0x7F)) == np.uint8(0x7F))):
                                            failures.append(f"{sname}: FP8 E4M3FN NaN in PLE row {r - a0}")
                                            src_row = None
                                            break
                                        src_row = _E4M3_LUT[raw_u8] * np.float32(sc)
                                    else:
                                        src_row = ck.read_bf16_as_f32(sname, r - a0, 1)[0]
                                    break
                            if src_row is None:
                                break
                            got_row = dequantize(np.ascontiguousarray(tbl[r]), ple_tensor.tensor_type).reshape(-1).astype(np.float32)
                            cos = _cosine(src_row, got_row)
                            if cos < ple_min_cos:
                                ple_min_cos = cos
                        if ple_min_cos < 0.99:
                            failures.append(
                                f"PLE table ({ple_tensor.tensor_type.name}): worst cosine={ple_min_cos:.6f} < 0.99 over {n_samp} rows"
                            )
        elif a.ple_gguf:
            failures.append(f"--ple-gguf {a.ple_gguf} has no per_layer_token_embd.weight tensor")

    print(
        f"nvfp4_poly_pack verify: scales_checked={scales_checked}, nvfp4_projections_checked={nvfp4_checked}, "
        f"nvfp4_max_abs_err={max_nvfp4_err:.3e}"
        + (f", ple_worst_cos={ple_min_cos:.6f}" if ple_min_cos is not None else "")
        + (f", ple_file={ple_source_path.name}" if ple_source_path is not None else ""),
        flush=True,
    )
    if failures:
        for msg in failures[:30]:
            print(f"  FAIL: {msg}", file=sys.stderr)
        if len(failures) > 30:
            print(f"  ... and {len(failures) - 30} more failures", file=sys.stderr)
        print(f"RESULT: FAILED ({len(failures)} errors)")
        return 1
    print("RESULT: PASS (bit-exact NVFP4, Experts-Only redline verified)")
    return 0


# -------------------------------------------------------------------------------------- CLI entry point
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Lossless ModelOpt NVFP4 HF Safetensors -> strata-poly GGUF converter & verifier (pure numpy)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="Convert ModelOpt NVFP4 HF Safetensors checkpoint to strata-poly GGUF")
    c.add_argument("--model", required=True, help="Local HF ModelOpt NVFP4 checkpoint directory")
    c.add_argument("--outfile", required=True, help="Output GGUF path")
    c.add_argument("--dense-dtype", choices=["q8_0", "bf16"], default="q8_0")
    c.add_argument("--mtp-dtype", choices=["q8_0", "bf16", "q5_0", "q4_0"], default="q8_0")
    c.add_argument("--no-mtp", action="store_true", help="Omit native MTP head (blk.N)")
    c.add_argument(
        "--ple-mode",
        choices=["q8_0", "q4_0", "bf16", "none"],
        default=None,
        help="PLE n-gram table output mode (default: q8_0 when PLE shards exist, else none)",
    )
    c.add_argument("--ple-gguf", default=None, help="Existing PLE shard-2 GGUF to validate & reuse (implies --ple-mode none)")
    c.add_argument("--single-file", action="store_true", help="Write a single GGUF file instead of 2-shard split")
    c.add_argument("--template-gguf", default=None, help="Copy all tokenizer.* KVs verbatim from this GGUF")
    c.add_argument("--chat-template", default=None, help="Override tokenizer.chat_template from this Jinja file")
    c.add_argument("--name", default=None, help="Override general.name")
    c.add_argument("--tmp-dir", default=None, help="Directory for .part staging files")
    c.add_argument("--chunk-rows", type=int, default=4096, help="Streaming row chunk size for large dense tables")
    c.add_argument("--verify", action="store_true", help="Run bit-exact verification immediately after writing")
    c.add_argument("--all-experts", action="store_true", help="With --verify, verify every expert in every layer")
    c.add_argument("--dry-run", action="store_true", help="Plan tensors and print sizes without writing files")
    c.add_argument("--skip-disk-check", action="store_true", help="Skip pre-flight free disk space check")

    v = sub.add_parser("verify", help="Verify bit-exact NVFP4 repack and Experts-Only policy on a converted GGUF")
    v.add_argument("--model", required=True, help="Local HF ModelOpt NVFP4 checkpoint directory")
    v.add_argument("--gguf", required=True, help="Converted GGUF path (shard 1 or single file)")
    v.add_argument("--ple-gguf", default=None, help="Optional external PLE GGUF path")
    v.add_argument("--experts-per-layer", type=int, default=2, help="Number of sampled experts per layer")
    v.add_argument("--all-experts", action="store_true", help="Verify ALL experts in every layer")
    v.add_argument("--seed", type=int, default=20261228)
    v.add_argument("--ple-samples", type=int, default=32)

    i = sub.add_parser("inspect", help="Inspect a ModelOpt NVFP4 HF checkpoint and estimate output GGUF sizes")
    i.add_argument("--model", required=True, help="Local HF ModelOpt NVFP4 checkpoint directory")
    i.add_argument("--json", action="store_true", help="Print machine-readable JSON summary")

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        if a.chunk_rows < 1:
            ap.error(f"--chunk-rows must be >= 1, got {a.chunk_rows}")
        return cmd_convert(a)
    if a.cmd == "verify":
        if a.experts_per_layer < 1:
            ap.error(f"--experts-per-layer must be >= 1, got {a.experts_per_layer}")
        return cmd_verify(a)
    if a.cmd == "inspect":
        return cmd_inspect(a)
    raise AssertionError(f"unexpected cmd {a.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared precision compound-invariant guard and hardware-tier decision kernel.

Single source of truth consumed by ``serve.linger_profile``, ``setup``,
``tools.strata_mcp``, and ``tools.metal_poly_setup``.

Pure Python standard library only (zero disk I/O, zero network, zero env reads,
zero imports from ``setup`` or ``tools``) so serving modules, standalone
installers, and packaged bundles can import it unconditionally.

Invariants enforced:
- B1 (Compound Precision KV Guard): Auto-planning NEVER emits ``--kv nvfp4``
  when weight precision is ``< 3.75`` effective bpw (``sub3`` or ``bit3``) or
  unknown; upgrades ``nvfp4`` -> ``q8_0`` (or ``fp16`` if ``q8_0`` unsupported)
  and NEVER auto-selects ``--basinkv``. Explicit ``--kv nvfp4`` is honored with
  a standardized ``[precision-guard] WARNING``.
- B2 (GDN Recurrent-State Snap Dtype Guard): Auto-planning NEVER emits
  ``--snap-dtype fp16``. Uses ``bf16`` on constrained Metal / CUDA SM>=8.0 and
  engine-default ``f32`` (``None``) on >=48 GiB RAM, HIP, SYCL, CPU, or
  pre-Ampere CUDA (SM < 8.0). Explicit ``--snap-dtype fp16`` is honored with a
  standardized ``[precision-guard] WARNING``.
- B3 (Recommendation Ordering & 2-Bit Transparency): Monotonic quality order
  for Qwen4 GSQ-RCO (``IQ3_S`` -> ``IQ3_XXS`` -> ``Q2_K_XL`` -> ``IQ2_S``) and
  explicit ``quality_tier = "memory-saving-2bit"`` tagging on every ``sub3``
  catalog entry.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SUB3_BPW_THRESHOLD = 3.1
BIT3_BPW_THRESHOLD = 3.75

QUALITY_TIER_MEMORY_SAVING_2BIT = "memory-saving-2bit"

QWEN4_GSQ_REC_ORDER: tuple[str, ...] = ("IQ3_S", "IQ3_XXS", "Q2_K_XL", "IQ2_S")
QWEN4_REC_ORDER: tuple[str, ...] = ("UD-Q4_K_XL", "UD-Q3_K_XL", "UD-Q2_K_XL", "UD-IQ2_XS")
QWEN4_GSQ_FAMILIES: frozenset[str] = frozenset({"qwen4-gsq", "qwen4-gsq-swift"})

# Exact GGML type ID -> canonical name table (1:1 parity with terminal/tools/gguf_reader.py:GGML_TYPES).
GGML_TYPE_ID_TO_NAME: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    4: "Q4_2",
    5: "Q4_3",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    31: "Q4_0_4_4",
    32: "Q4_0_4_8",
    33: "Q4_0_8_8",
    34: "TQ1_0",
    35: "TQ2_0",
    36: "IQ4_NL_4_4",
    37: "IQ4_NL_4_8",
    38: "IQ4_NL_8_8",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q4_0_8_8",
    42: "Q2_0",
    143: "PTQ1_0",
    144: "TQ2_T",
    145: "TQK6",
    146: "TQK7",
    147: "TQP5",
    148: "TQP6",
    149: "TQP7",
}

# Exact bits-per-weight from GGML block geometry (bytes_per_block * 8 / elems_per_block).
GGML_TYPE_BPW: dict[str, float] = {
    "F32": 32.0,
    "F16": 16.0,
    "BF16": 16.0,
    "F64": 64.0,
    "I8": 8.0,
    "I16": 16.0,
    "I32": 32.0,
    "I64": 64.0,
    "Q4_0": 4.5,
    "Q4_1": 5.0,
    "Q4_2": 4.5,
    "Q4_3": 5.0,
    "Q4_0_4_4": 4.5,
    "Q4_0_4_8": 4.5,
    "Q4_0_8_8": 4.5,
    "Q5_0": 5.5,
    "Q5_1": 6.0,
    "Q8_0": 8.5,
    "Q8_1": 9.0,
    "Q2_K": 2.625,
    "Q3_K": 3.4375,
    "Q4_K": 4.5,
    "Q5_K": 5.5,
    "Q6_K": 6.5625,
    "Q8_K": 9.125,
    "IQ2_XXS": 2.0625,
    "IQ2_XS": 2.3125,
    "IQ3_XXS": 3.0625,
    "IQ1_S": 1.5625,
    "IQ4_NL": 4.5,
    "IQ4_NL_4_4": 4.5,
    "IQ4_NL_4_8": 4.5,
    "IQ4_NL_8_8": 4.5,
    "IQ3_S": 3.4375,
    "IQ2_S": 2.5625,
    "IQ4_XS": 4.25,
    "IQ1_M": 1.75,
    "TQ1_0": 1.6875,
    "TQ2_0": 2.0625,
    "MXFP4": 4.25,
    "TQ2_T": 2.125,
    "TQK6": 1.625,
    "TQK7": 1.875,
    "Q2_0": 2.25,
    "TQP5": 2.625,
    "TQP6": 3.125,
    "TQP7": 3.625,
    "PTQ1_0": 1.75,
    "NVFP4": 4.5,
}

# GGML tensor types that are strictly sub-3-bit (1-bit / 2-bit).
# Note: IQ3_XXS (98 B / 256 elems = 3.0625 raw block bpw) is a 3-bit quant, not 2-bit.
SUB3_GGML_TYPES: frozenset[str] = frozenset({
    "IQ1_S", "IQ1_M",
    "IQ2_XXS", "IQ2_XS", "IQ2_S",
    "Q2_0", "Q2_K",
    "TQ1_0", "TQ2_0", "TQ2_T",
    "TQK6", "TQK7", "PTQ1_0", "TQP5",
})

# Canonical effective bits-per-weight for catalog quantization names and filename tags.
# Keys are uppercase; lookup normalizes case.
QUANT_NAME_BPW: dict[str, float] = {
    # sub3 (< 3.1 bpw): 1-bit / 2-bit / memory-saving-2bit
    "IQ1_S": 1.56,
    "UD-IQ1_S": 1.60,
    "IQ1_M": 1.75,
    "UD-IQ1_M": 1.80,
    "TQ1_0": 1.69,
    "TQ2_0": 2.06,
    "TQ2_T": 2.13,
    "TQK6": 1.63,
    "TQK7": 1.88,
    "PTQ1_0": 1.75,
    "TQP5": 2.63,
    "GYRO-S": 2.00,
    "IQ2_XXS": 2.06,
    "UD-IQ2_XXS": 2.15,
    "Q2_0": 2.25,
    "UD-Q2_0": 2.30,
    "IQ2_XS": 2.31,
    "UD-IQ2_XS": 2.40,
    "IQ2_S": 2.75,
    "UD-IQ2_S": 2.65,
    "IQ2_M": 2.70,
    "UD-IQ2_M": 2.75,
    "Q2_K": 2.63,
    "Q2_K_S": 2.63,
    "Q2_K_M": 2.80,
    "Q2_K_L": 2.90,
    "Q2_K_XL": 3.00,
    "UD-Q2_K_XL": 3.00,
    "APEX-I-NANOPLUS": 2.70,
    "APEX-I-MINI": 2.90,
    # bit3 (3.1 <= bpw < 3.75): 3-bit packs
    "TQP6": 3.13,
    "3.0BIT": 3.15,
    "GYRO-M": 3.20,
    "SQ-64": 3.23,
    "IQ3_XXS": 3.25,
    "UD-IQ3_XXS": 3.25,
    "IQ3_XS": 3.30,
    "UD-IQ3_XS": 3.35,
    "Q3_0": 3.35,
    "Q3_K": 3.44,
    "Q3_K_S": 3.44,
    "Q3_K_M": 3.44,
    "REAP50-Q3_K_M": 3.44,
    "MIX_Q3GUD_IM": 3.45,
    "IQ3_S": 3.50,
    "UD-IQ3_S": 3.50,
    "APEX-I-COMPACT": 3.50,
    "TQP7": 3.63,
    "IQ3_M": 3.65,
    "UD-IQ3_M": 3.65,
    "Q3_K_L": 3.65,
    "Q3_K_XL": 3.65,
    "UD-Q3_K_XL": 3.65,
    # bit4plus (>= 3.75 bpw): 4-bit and higher
    "IQ4_XS": 4.25,
    "UD-IQ4_XS": 4.25,
    "UD-IQ4_XS-V31": 4.25,
    "MXFP4": 4.25,
    "MXFP4_MOE": 4.25,
    "IQ4_NL": 4.50,
    "UD-IQ4_NL": 4.50,
    "Q4_0": 4.50,
    "QAD-Q4_0": 4.50,
    "Q4_1": 5.00,
    "Q4_K": 4.50,
    "Q4_K_S": 4.50,
    "Q4_K_M": 4.50,
    "Q4_K_L": 4.75,
    "Q4_K_XL": 4.50,
    "UD-Q4_K_XL": 4.50,
    "QAT-UD-Q4_K_XL": 4.50,
    "NVFP4": 4.50,
    "NVFP4-NVIDIA": 4.50,
    "NVFP4-QAD": 4.50,
    "APEX-I-QUALITY": 4.50,
    "SQ-96": 4.68,
    "Q5_0": 5.50,
    "Q5_1": 6.00,
    "Q5_K": 5.50,
    "Q5_K_S": 5.50,
    "Q5_K_M": 5.50,
    "Q5_K_L": 5.75,
    "Q5_K_XL": 5.50,
    "UD-Q5_K_XL": 5.50,
    "SQ-128": 5.91,
    "Q6_K": 6.56,
    "Q6_K_XL": 6.56,
    "UD-Q6_K_XL": 6.56,
    "Q8_0": 8.50,
    "Q8_1": 9.00,
    "Q8_K": 9.13,
    "Q8_K_XL": 8.50,
    "UD-Q8_K_XL": 8.50,
    "BF16": 16.0,
    "F16": 16.0,
    "FP16": 16.0,
    "F32": 32.0,
    "FP32": 32.0,
}

# Build a longest-first token regex over QUANT_NAME_BPW so specific tags
# (e.g. UD-Q2_K_XL, IQ3_XXS, UD-IQ4_XS-v31) match before shorter substrings.
_SORTED_QUANT_TOKENS = sorted(QUANT_NAME_BPW.keys(), key=len, reverse=True)
_QUANT_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])(" + "|".join(re.escape(tok) for tok in _SORTED_QUANT_TOKENS) + r")(?![a-z0-9])",
    re.IGNORECASE,
)

# Aux shard names whose own precision tag (e.g. ngram-Q8_0, mmproj-BF16, mtp-Q8_0)
# must NOT be mistaken for the model's weight quantization.
_AUX_SHARD_RE = re.compile(r"(?:^(?:mtp|mmproj)[-_]|(?:^|[-_.])ngram(?:[-_.]|$))", re.IGNORECASE)


def _finite_pos_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f > 0.0) else None


def _normalize_ggml_type(raw: Any) -> str | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return GGML_TYPE_ID_TO_NAME.get(raw)
    if isinstance(raw, str):
        s = raw.strip().upper()
        if s.isdigit():
            return GGML_TYPE_ID_TO_NAME.get(int(s))
        if s in GGML_TYPE_BPW:
            return s
    return None


def _bpw_from_tensor_types(tensor_types: Mapping[Any, int | float] | None) -> tuple[float | None, bool, bool]:
    """Compute byte-weighted harmonic-mean effective bpw from a tensor type histogram.

    Returns ``(bpw, has_sub3_type, has_iq3_xxs_only_floor)`` where:
    - ``bpw`` is ``sum(bytes_i) / sum(bytes_i / bpw_i)`` (exact total_bits / total_elements
      when values are byte counts; still monotonic if values are tensor counts).
    - ``has_sub3_type`` is True if any strictly sub-3-bit GGML type is present.
    - ``has_iq3_xxs_only_floor`` is True when ``IQ3_XXS`` is present and zero sub-3-bit
      types are present (so pure ``IQ3_XXS`` at raw 3.0625 bpw classifies as ``bit3``).
    """
    if not isinstance(tensor_types, Mapping) or not tensor_types:
        return None, False, False
    total_bytes = 0.0
    total_elem_units = 0.0
    has_sub3 = False
    has_iq3_xxs = False
    for raw_t, raw_w in tensor_types.items():
        w = _finite_pos_float(raw_w)
        if w is None:
            continue
        tname = _normalize_ggml_type(raw_t)
        if tname is None:
            continue
        bpw = GGML_TYPE_BPW.get(tname)
        if bpw is None or bpw <= 0.0:
            continue
        total_bytes += w
        total_elem_units += w / bpw
        if tname in SUB3_GGML_TYPES:
            has_sub3 = True
        if tname == "IQ3_XXS":
            has_iq3_xxs = True
    if total_bytes <= 0.0 or total_elem_units <= 0.0:
        return None, False, False
    eff = total_bytes / total_elem_units
    return round(eff, 4), has_sub3, (has_iq3_xxs and not has_sub3)


def _match_quant_token(text: str | None) -> tuple[str | None, float | None]:
    if not isinstance(text, str) or not text.strip():
        return None, None
    s = text.strip()
    exact = QUANT_NAME_BPW.get(s.upper())
    if exact is not None:
        return s.upper(), exact
    # Normalize basename across both POSIX '/' and Windows '\' separators so
    # parent directory names never override the actual GGUF filename on any OS.
    cand = s.replace("\\", "/").rsplit("/", 1)[-1] if ("/" in s or "\\" in s) else s
    if _AUX_SHARD_RE.search(cand):
        return None, None
    best_tok: str | None = None
    best_bpw: float | None = None
    for m in _QUANT_TOKEN_RE.finditer(cand):
        tok = m.group(1).upper()
        bpw = QUANT_NAME_BPW.get(tok)
        if bpw is not None and (best_bpw is None or bpw < best_bpw):
            best_tok = tok
            best_bpw = bpw
    return best_tok, best_bpw


def _extract_name_bpw(
    model_meta: Mapping[str, Any] | None = None,
    *,
    quant_name: str | None = None,
    path: str | Path | None = None,
    family: str | None = None,
    shards: Sequence[str | Path] = (),
) -> tuple[str | None, float | None]:
    """Extract canonical quant token and nominal bpw from quant_name / metadata / path / shards."""
    candidates: list[str] = []
    if isinstance(quant_name, str) and quant_name.strip():
        candidates.append(quant_name)
    if isinstance(model_meta, Mapping):
        for key in ("quant_name", "quantization", "model"):
            v = model_meta.get(key)
            if isinstance(v, str) and v.strip():
                candidates.append(v)
        # Prefer path/shards over generic display_name, then check display_name.
        for key in ("path", "display_name"):
            v = model_meta.get(key)
            if isinstance(v, (str, os.PathLike)) and str(v).strip():
                candidates.append(str(v))
        meta_shards = model_meta.get("shards") or model_meta.get("shards_found") or ()
        if isinstance(meta_shards, (str, os.PathLike)):
            meta_shards = (meta_shards,)
        for sh in meta_shards:
            if isinstance(sh, (str, os.PathLike)) and str(sh).strip():
                candidates.append(str(sh))
    if isinstance(path, (str, os.PathLike)) and str(path).strip():
        candidates.append(str(path))
    if shards:
        shard_iter: Iterable[Any] = (shards,) if isinstance(shards, (str, os.PathLike)) else shards
        for sh in shard_iter:
            if isinstance(sh, (str, os.PathLike)) and str(sh).strip():
                candidates.append(str(sh))

    for cand in candidates:
        tok, bpw = _match_quant_token(cand)
        if bpw is not None:
            return tok, bpw

    fam_raw = family if isinstance(family, str) else (
        model_meta.get("family") if isinstance(model_meta, Mapping) else None
    )
    fam_low = fam_raw.strip().lower() if isinstance(fam_raw, str) else ""
    qn_low = quant_name.strip().lower() if isinstance(quant_name, str) else ""
    if fam_low in QWEN4_GSQ_FAMILIES or qn_low in QWEN4_GSQ_FAMILIES:
        # All GSQ-RCO builds are <= 3.50 bpw (2-3 bit); never promote to bit4plus.
        return "IQ3_XXS", 3.25
    return None, None


def _resolve_bpw_and_class(
    model_meta: Mapping[str, Any] | None = None,
    *,
    effective_bpw: float | None = None,
    tensor_types: Mapping[Any, int | float] | None = None,
    quant_name: str | None = None,
    path: str | Path | None = None,
    family: str | None = None,
    shards: Sequence[str | Path] = (),
) -> tuple[float | None, str]:
    explicit_bpw = _finite_pos_float(effective_bpw)
    if explicit_bpw is not None:
        return explicit_bpw, _classify_bpw(explicit_bpw)

    tt = tensor_types
    if tt is None and isinstance(model_meta, Mapping):
        tt = model_meta.get("tensor_types")

    hist_bpw, has_sub3_ggml, iq3_xxs_floor = _bpw_from_tensor_types(tt)
    tok, name_bpw = _extract_name_bpw(
        model_meta, quant_name=quant_name, path=path, family=family, shards=shards
    )

    if hist_bpw is not None and name_bpw is not None:
        # Take conservative minimum so mixed UD-Q3_K_XL or spoofed filenames cannot
        # falsely promote a <4-bit model to bit4plus.
        bpw = min(hist_bpw, name_bpw)
        # Preserve bit3 classification for pure IQ3_XXS (3.0625 raw block bpw)
        # when neither the histogram nor the name indicates a sub-3-bit quant.
        name_is_sub3 = name_bpw < SUB3_BPW_THRESHOLD
        qclass = _classify_bpw(bpw, iq3_xxs_floor=(iq3_xxs_floor and not has_sub3_ggml and not name_is_sub3))
        return bpw, qclass

    if hist_bpw is not None:
        return hist_bpw, _classify_bpw(hist_bpw, iq3_xxs_floor=iq3_xxs_floor)

    if name_bpw is not None:
        return name_bpw, _classify_bpw(name_bpw)

    if isinstance(model_meta, Mapping):
        meta_bpw = _finite_pos_float(model_meta.get("effective_bpw"))
        if meta_bpw is not None:
            return meta_bpw, _classify_bpw(meta_bpw)

    return None, "unknown"


def _classify_bpw(bpw: float, *, iq3_xxs_floor: bool = False) -> str:
    if bpw < SUB3_BPW_THRESHOLD:
        if iq3_xxs_floor and bpw >= 3.0:
            return "bit3"
        return "sub3"
    if bpw < BIT3_BPW_THRESHOLD:
        return "bit3"
    return "bit4plus"


def estimate_effective_bpw(
    model_meta: Mapping[str, Any] | None = None,
    *,
    tensor_types: Mapping[Any, int | float] | None = None,
    quant_name: str | None = None,
    path: str | Path | None = None,
    family: str | None = None,
    shards: Sequence[str | Path] = (),
) -> float | None:
    """Estimate effective weight bits-per-weight from GGUF tensor types or quant metadata."""
    if isinstance(model_meta, str):
        quant_name = quant_name or model_meta
        model_meta = None
    bpw, _ = _resolve_bpw_and_class(
        model_meta,
        tensor_types=tensor_types,
        quant_name=quant_name,
        path=path,
        family=family,
        shards=shards,
    )
    return bpw


def quant_class(
    model_meta: Mapping[str, Any] | str | None = None,
    *,
    effective_bpw: float | None = None,
    tensor_types: Mapping[Any, int | float] | None = None,
    quant_name: str | None = None,
    path: str | Path | None = None,
    family: str | None = None,
    shards: Sequence[str | Path] = (),
) -> str:
    """Return canonical weight class: ``'sub3'``, ``'bit3'``, ``'bit4plus'``, or ``'unknown'``."""
    if isinstance(model_meta, str):
        quant_name = quant_name or model_meta
        model_meta = None
    _, qclass = _resolve_bpw_and_class(
        model_meta,
        effective_bpw=effective_bpw,
        tensor_types=tensor_types,
        quant_name=quant_name,
        path=path,
        family=family,
        shards=shards,
    )
    return qclass


def is_sub4_quant(
    model_meta: Mapping[str, Any] | str | None = None,
    *,
    effective_bpw: float | None = None,
    tensor_types: Mapping[Any, int | float] | None = None,
    quant_name: str | None = None,
    path: str | Path | None = None,
    family: str | None = None,
    shards: Sequence[str | Path] = (),
) -> bool:
    """Conservative check: True whenever weights are NOT proven ``bit4plus`` (>= 3.75 bpw)."""
    return quant_class(
        model_meta,
        effective_bpw=effective_bpw,
        tensor_types=tensor_types,
        quant_name=quant_name,
        path=path,
        family=family,
        shards=shards,
    ) != "bit4plus"


def quality_tier_for_quant(
    quant_or_meta: Mapping[str, Any] | str | None = None,
    *,
    effective_bpw: float | None = None,
    tensor_types: Mapping[Any, int | float] | None = None,
    quant_name: str | None = None,
    path: str | Path | None = None,
    family: str | None = None,
    shards: Sequence[str | Path] = (),
) -> str | None:
    """Return ``'memory-saving-2bit'`` for all ``sub3`` (< 3.1 bpw) quants, else ``None``."""
    qclass = quant_class(
        quant_or_meta,
        effective_bpw=effective_bpw,
        tensor_types=tensor_types,
        quant_name=quant_name,
        path=path,
        family=family,
        shards=shards,
    )
    return QUALITY_TIER_MEMORY_SAVING_2BIT if qclass == "sub3" else None


def annotate_catalog_entry(quant_name: str, entry: dict[str, Any], *, family: str | None = None) -> dict[str, Any]:
    """Stamp ``quality_tier = 'memory-saving-2bit'`` onto sub-3-bit catalog entries in place."""
    if not isinstance(entry, dict):
        return entry
    tier = quality_tier_for_quant(quant_name, family=family)
    if tier == QUALITY_TIER_MEMORY_SAVING_2BIT:
        entry["quality_tier"] = tier
    elif entry.get("quality_tier") == QUALITY_TIER_MEMORY_SAVING_2BIT:
        entry.pop("quality_tier", None)
    return entry


def annotate_catalog_tables(
    models_dict: Mapping[str, dict[str, Any]] | None = None,
    families_dicts: Sequence[Mapping[str, dict[str, Any]]] = (),
) -> None:
    """Annotate all ``sub3`` quant entries across catalog ``MODELS`` and family tables."""
    if isinstance(models_dict, Mapping):
        for qname, entry in models_dict.items():
            if isinstance(entry, dict):
                fams = entry.get("families")
                fam = fams[0] if isinstance(fams, (tuple, list)) and len(fams) == 1 else None
                annotate_catalog_entry(qname, entry, family=fam)
    for fam_table in families_dicts:
        if not isinstance(fam_table, Mapping):
            continue
        for fam_key, fam_def in fam_table.items():
            if not isinstance(fam_def, Mapping):
                continue
            fam_models = fam_def.get("models")
            if isinstance(fam_models, Mapping):
                for qname, entry in fam_models.items():
                    if isinstance(entry, dict):
                        annotate_catalog_entry(qname, entry, family=fam_key)


def recommend_qwen4_size(
    family: str,
    models_map: Mapping[str, Mapping[str, Any]],
    ram_gb: float,
    *,
    is_mac: bool = False,
    rec_order: Sequence[str] | None = None,
) -> str:
    """Unified Qwen4 / Qwen4-GSQ size recommender shared by setup.py and strata_mcp.py.

    - On PC (non-Mac): selects the highest-quality size in monotonic ``rec_order``
      (``QWEN4_GSQ_REC_ORDER`` for GSQ families: ``IQ3_S`` -> ``IQ3_XXS`` -> ``Q2_K_XL`` -> ``IQ2_S``;
      ``QWEN4_REC_ORDER`` for ``qwen4``) whose ``ram_gb`` fits.
    - On Mac (``is_mac=True``): preserves hardware-validated unified-memory defaults
      (zero extrapolation: 24 GB+ GSQ keeps ``IQ3_XXS`` until ``IQ3_S`` clears hardware parity validation;
      16 GB GSQ keeps ``IQ2_S``; ``qwen4`` uses 48 GB -> ``UD-Q4_K_XL``, 32 GB -> ``UD-Q3_K_XL``,
      else ``UD-IQ2_XS``).
    """
    fam_low = str(family or "").strip().lower()
    ram_val = float(ram_gb or 0.0)
    if is_mac:
        if fam_low == "qwen4":
            if ram_val >= 48.0 and "UD-Q4_K_XL" in models_map:
                return "UD-Q4_K_XL"
            if ram_val >= 32.0 and "UD-Q3_K_XL" in models_map:
                return "UD-Q3_K_XL"
            if "UD-IQ2_XS" in models_map:
                return "UD-IQ2_XS"
        elif fam_low in QWEN4_GSQ_FAMILIES:
            if ram_val >= 24.0 and "IQ3_XXS" in models_map:
                return "IQ3_XXS"
            if "IQ2_S" in models_map:
                return "IQ2_S"
        return next(iter(models_map))

    if rec_order is not None:
        order: Sequence[str] = rec_order
    elif fam_low in QWEN4_GSQ_FAMILIES:
        order = QWEN4_GSQ_REC_ORDER
    else:
        order = QWEN4_REC_ORDER

    for name in order:
        spec = models_map.get(name)
        if spec is not None and ram_val >= float(spec.get("ram_gb") or 0.0):
            return name
    last = order[-1] if order else None
    if last and last in models_map:
        return last
    return next(iter(models_map))


def match_apple_silicon_whitelist_tier(
    gen: int,
    tier: str,
    ram_gib: float,
    gpu_cores: int = 0,
) -> str | None:
    """Return the verified Apple Silicon whitelist tier ID, or ``None`` for unmeasured Macs.

    Shared single source of truth for ``linger_profile`` and ``metal_poly_setup``:
    - ``apple9-m4-16g`` (base M4, 12 < RAM <= 18.5 GiB, 8..10 or unknown GPU cores)
    - ``apple10-m5-16g`` (base M5, 12 < RAM <= 18.5 GiB, 8..10 or unknown GPU cores)
    - ``apple9-m3-24g`` (base M3, 18.5 < RAM <= 25.0 GiB, 8..10 or unknown GPU cores)
    - ``apple10-pro-64g`` (M5 Pro, 60 <= RAM < 96 GiB)
    - ``apple10-ultra-96g+`` (M5 Ultra, RAM >= 96 GiB)
    """
    g = int(gen or 0)
    t = str(tier or "").strip().lower()
    r = float(ram_gib or 0.0)
    c = int(gpu_cores or 0)
    if g == 4 and t == "base" and 12.0 < r <= 18.5 and (c == 0 or 8 <= c <= 10):
        return "apple9-m4-16g"
    if g == 5 and t == "base" and 12.0 < r <= 18.5 and (c == 0 or 8 <= c <= 10):
        return "apple10-m5-16g"
    if g == 3 and t == "base" and 18.5 < r <= 25.0 and (c == 0 or 8 <= c <= 10):
        return "apple9-m3-24g"
    if g == 5 and (t == "pro" or (t == "" and 16 <= c <= 24)) and 60.0 <= r < 96.0:
        return "apple10-pro-64g"
    if g == 5 and (t == "ultra" or (t == "" and c >= 60)) and r >= 96.0:
        return "apple10-ultra-96g+"
    return None


def is_apple_silicon_whitelist_tier(
    gen: int,
    tier: str,
    ram_gib: float,
    gpu_cores: int = 0,
) -> bool:
    """Return True iff the Apple Silicon hardware matches one of the 5 measured whitelist tiers."""
    return match_apple_silicon_whitelist_tier(gen, tier, ram_gib, gpu_cores) is not None


def _format_explicit_kv_warning(kv_norm: str, bpw: float | None, qclass: str) -> str | None:
    if kv_norm != "nvfp4" or qclass == "bit4plus":
        return None
    bpw_str = f"~{bpw:.2f} bpw" if bpw is not None else "unknown bpw"
    return (
        f"[precision-guard] WARNING: explicit --kv nvfp4 with <4-bit weights "
        f"({qclass}, {bpw_str}) causes compound precision degradation; recommend --kv q8_0"
    )


def audit_explicit_kv(
    explicit_kv: str | None,
    model_meta: Mapping[str, Any] | None = None,
    *,
    quant_name: str | None = None,
    tensor_types: Mapping[Any, int | float] | None = None,
    effective_bpw: float | None = None,
    path: str | Path | None = None,
    family: str | None = None,
    shards: Sequence[str | Path] = (),
) -> str | None:
    """Return a standardized ``[precision-guard] WARNING`` when explicit ``--kv nvfp4``
    is paired with ``< 4-bit`` (or unknown) weights; otherwise ``None``.
    """
    if explicit_kv is None:
        return None
    kv_norm = str(explicit_kv).strip().lower()
    if kv_norm == "fp4":
        kv_norm = "nvfp4"
    if kv_norm != "nvfp4":
        return None
    bpw, qclass = _resolve_bpw_and_class(
        model_meta,
        effective_bpw=effective_bpw,
        tensor_types=tensor_types,
        quant_name=quant_name,
        path=path,
        family=family,
        shards=shards,
    )
    return _format_explicit_kv_warning(kv_norm, bpw, qclass)


def resolve_auto_kv(
    model_meta: Mapping[str, Any] | None = None,
    *,
    backend: str = "cpu",
    sm: tuple[int, int] = (0, 0),
    prefer_kv: str = "q8_0",
    explicit_kv: str | None = None,
    matched_whitelist: bool = True,
    nvfp4_kv_supported: bool | None = None,
    q8_kv_supported: bool | None = None,
    quant_name: str | None = None,
    tensor_types: Mapping[Any, int | float] | None = None,
    effective_bpw: float | None = None,
    path: str | Path | None = None,
    family: str | None = None,
    shards: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Unified KV precision decision kernel enforcing Hard Invariant B1.

    - Auto path (``explicit_kv is None``): NEVER emits ``nvfp4`` when
      ``quant_class != 'bit4plus'`` OR when ``matched_whitelist`` is False
      (unmeasured fallback tiers always default to ``q8_0`` / ``fp16`` even for
      4-bit weights), and NEVER auto-emits ``basinkv``.
    - Explicit path (``explicit_kv`` provided): honors user override and attaches
      ``[precision-guard] WARNING`` when ``nvfp4`` is paired with ``<4-bit`` weights.
    """
    bpw, qclass = _resolve_bpw_and_class(
        model_meta,
        effective_bpw=effective_bpw,
        tensor_types=tensor_types,
        quant_name=quant_name,
        path=path,
        family=family,
        shards=shards,
    )
    meta_map = model_meta if isinstance(model_meta, Mapping) else {}
    nvfp4_sup = bool(meta_map.get("nvfp4_kv_supported", False)) if nvfp4_kv_supported is None else bool(nvfp4_kv_supported)
    q8_sup = bool(meta_map.get("q8_kv_supported", False)) if q8_kv_supported is None else bool(q8_kv_supported)

    b_norm = str(backend or "cpu").strip().lower()
    sm_t = (int(sm[0]), int(sm[1])) if isinstance(sm, (tuple, list)) and len(sm) >= 2 else (0, 0)

    warnings: list[str] = []
    if explicit_kv is not None:
        exp_norm = str(explicit_kv).strip().lower()
        if exp_norm == "fp4":
            exp_norm = "nvfp4"
        warn_msg = _format_explicit_kv_warning(exp_norm, bpw, qclass)
        if warn_msg:
            warnings.append(warn_msg)
        return {
            "kv": exp_norm,
            "upgraded_from": None,
            "quant_class": qclass,
            "effective_bpw": bpw,
            "reason": f"explicit --kv {exp_norm} override",
            "warnings": warnings,
        }

    pref = str(prefer_kv or "q8_0").strip().lower()
    if pref == "fp4":
        pref = "nvfp4"

    # Never auto-select BasinKV; downgrade accidental basinkv preference to q8_0/fp16.
    if pref == "basinkv":
        chosen = "q8_0" if q8_sup else "fp16"
        return {
            "kv": chosen,
            "upgraded_from": "basinkv",
            "quant_class": qclass,
            "effective_bpw": bpw,
            "reason": f"compound_precision_guard: --basinkv is opt-in only; using {chosen}",
            "warnings": warnings,
        }

    # On CUDA, auto-selecting nvfp4 strictly requires known SM >= 8.0 (never sm == (0, 0)).
    hw_nvfp4_ok = nvfp4_sup and (b_norm == "metal" or (b_norm == "cuda" and sm_t >= (8, 0)))

    if pref == "nvfp4":
        if qclass != "bit4plus":
            chosen = "q8_0" if q8_sup else "fp16"
            bpw_str = f"~{bpw:.2f} bpw" if bpw is not None else "unknown bpw"
            return {
                "kv": chosen,
                "upgraded_from": "nvfp4",
                "quant_class": qclass,
                "effective_bpw": bpw,
                "reason": (
                    f"compound_precision_guard: <4-bit weights ({qclass}, {bpw_str}) "
                    f"prohibit auto --kv nvfp4; upgraded to {chosen}"
                ),
                "warnings": warnings,
            }
        if not matched_whitelist:
            chosen = "q8_0" if q8_sup else "fp16"
            return {
                "kv": chosen,
                "upgraded_from": "nvfp4",
                "quant_class": qclass,
                "effective_bpw": bpw,
                "reason": (
                    f"compound_precision_guard: unmeasured fallback tier prohibits "
                    f"auto --kv nvfp4; upgraded to {chosen}"
                ),
                "warnings": warnings,
            }
        if hw_nvfp4_ok:
            return {
                "kv": "nvfp4",
                "upgraded_from": None,
                "quant_class": qclass,
                "effective_bpw": bpw,
                "reason": None,
                "warnings": warnings,
            }
        chosen = "q8_0" if q8_sup else "fp16"
        return {
            "kv": chosen,
            "upgraded_from": None,
            "quant_class": qclass,
            "effective_bpw": bpw,
            "reason": None,
            "warnings": warnings,
        }

    if pref == "q8_0":
        chosen = "q8_0" if q8_sup else "fp16"
        return {
            "kv": chosen,
            "upgraded_from": None,
            "quant_class": qclass,
            "effective_bpw": bpw,
            "reason": None,
            "warnings": warnings,
        }

    return {
        "kv": "fp16",
        "upgraded_from": None,
        "quant_class": qclass,
        "effective_bpw": bpw,
        "reason": None,
        "warnings": warnings,
    }


def audit_explicit_snap_dtype(explicit_snap_dtype: str | None) -> str | None:
    """Return a standardized ``[precision-guard] WARNING`` when explicit ``--snap-dtype fp16`` is requested."""
    if explicit_snap_dtype is None:
        return None
    if str(explicit_snap_dtype).strip().lower() == "fp16":
        return (
            "[precision-guard] WARNING: explicit --snap-dtype fp16 risks GDN recurrent-state "
            "saturation above 65504; recommend --snap-dtype bf16 or f32"
        )
    return None


def resolve_auto_snap_dtype(
    *,
    arch: str,
    backend: str,
    sm: tuple[int, int] = (0, 0),
    ram_gib: float = 0.0,
    vram_gib: float = 0.0,
    all_weights_resident: bool = False,
    want_compact: bool = True,
    explicit_snap_dtype: str | None = None,
) -> dict[str, Any]:
    """Unified GDN recurrent-state snapshot dtype kernel enforcing Hard Invariant B2.

    Auto path NEVER returns ``'fp16'``:
    - Non-``qwen4exp`` architectures -> ``snap_dtype=None, effective_dtype=None``.
    - ``ram_gib >= 48.0``, ``all_weights_resident``, ``not want_compact``,
      ``backend in ('hip', 'sycl', 'cpu')``, or CUDA without verified Ampere+
      SM (``sm < (8, 0)``, including unknown ``(0, 0)``) -> ``snap_dtype=None``
      (engine default ``f32``).
    - Constrained Apple Silicon Metal (``ram_gib < 48.0``) or verified CUDA
      Ampere+ (``sm >= (8, 0)``, ``ram_gib < 48.0``) -> ``snap_dtype='bf16'``
      (2 B/elem without FP16 65504 saturation).
    - Explicit ``explicit_snap_dtype='fp16'`` -> honored with ``[precision-guard] WARNING``.
    """
    is_gdn_snap = str(arch or "").strip().lower() == "qwen4exp"
    if not is_gdn_snap:
        return {
            "snap_dtype": None,
            "effective_dtype": None,
            "reason": None,
            "warnings": [],
        }

    if explicit_snap_dtype is not None:
        val = str(explicit_snap_dtype).strip().lower()
        warn_msg = audit_explicit_snap_dtype(val)
        return {
            "snap_dtype": val,
            "effective_dtype": val,
            "reason": f"explicit --snap-dtype {val} override",
            "warnings": [warn_msg] if warn_msg else [],
        }

    b_norm = str(backend or "cpu").strip().lower()
    if not want_compact or (all_weights_resident and b_norm != "metal"):
        return {
            "snap_dtype": None,
            "effective_dtype": "f32",
            "reason": None,
            "warnings": [],
        }

    sm_t = (int(sm[0]), int(sm[1])) if isinstance(sm, (tuple, list)) and len(sm) >= 2 else (0, 0)
    ram_val = float(ram_gib or 0.0)

    if ram_val >= 48.0 or b_norm in ("hip", "sycl", "cpu") or (b_norm == "cuda" and sm_t < (8, 0)):
        return {
            "snap_dtype": None,
            "effective_dtype": "f32",
            "reason": "snap_dtype: f32 (high RAM or backend/SM without verified native BF16)",
            "warnings": [],
        }

    if b_norm == "metal" or (b_norm == "cuda" and sm_t >= (8, 0)):
        return {
            "snap_dtype": "bf16",
            "effective_dtype": "bf16",
            "reason": "snap_dtype: bf16 (compact 2 B/elem recurrent state without FP16 saturation)",
            "warnings": [],
        }

    return {
        "snap_dtype": None,
        "effective_dtype": "f32",
        "reason": "snap_dtype: conservative f32 default",
        "warnings": [],
    }


def mac_uma_dense_warning(family: str | None, model: str | None, ram_gb: float | None) -> str | None:
    """Warn when Muse-Glimmer ``UD-Q4_K_XL`` (~20.6-21.3 GiB measured peak footprint)
    is selected on a <= 24 GB Apple Silicon UMA Mac (swap-cliff risk).
    """
    fam_low = str(family or "").strip().lower()
    mod_up = str(model or "").strip().upper()
    ram_val = _finite_pos_float(ram_gb)
    if fam_low == "muse" and mod_up == "UD-Q4_K_XL" and ram_val is not None and ram_val <= 24.5:
        return (
            f"[precision-guard] WARNING: Muse-Glimmer UD-Q4_K_XL peaks at ~20.6-21.3 GiB unified memory "
            f"and risks swap pressure on a {ram_val:g} GB Mac; recommend UD-Q3_K_XL on 24 GB Macs or a 32 GB+ Mac"
        )
    return None


def format_missing_draft_vocab_warning(path_str: str | Path) -> str:
    """Standardized warning when auto/explicit draft vocabulary file is missing on disk."""
    return (
        f"[precision-guard] WARNING: draft vocabulary file not found ({path_str}); "
        "omitting --draft-vocab-file"
    )


def resolve_auto_draft_vocab(
    *,
    arch: str,
    topology: str,
    vram_gib: float = 0.0,
    ram_gib: float = 0.0,
    all_weights_resident: bool = False,
    draft_enabled: bool = True,
    has_draft_vocab_cap: bool = False,
    batch_mtp_incompatible: bool = False,
    explicit_draft_vocab: bool | None = None,
) -> dict[str, Any]:
    """VRAM/UMA-aware ``--draft-vocab-file`` decision kernel for Qwen4 (``qwen4exp``).

    Enables curated draft vocabulary automatically when:
    1. ``arch == 'qwen4exp'``,
    2. Drafting is active and no incompatible flag (explicit integer ``--draft-vocab``
       cap or incompatible ``--batch-mtp`` mode) is set, AND
    3. GPU memory is tight: discrete GPU with ``0 < vram_gib <= 16.5`` and partial
       residency (``not all_weights_resident``), OR Apple Silicon UMA with
       ``ram_gib <= 24.5``.

    Note: ``engine/src/poly/qwen4.cpp`` natively supports ``--draft-vocab-file``
    together with ``--batch-mtp`` (verified in ``poly_regression_test.cpp``);
    ``batch_mtp_incompatible`` is provided for callers guarding incompatible modes.
    Explicit ``explicit_draft_vocab`` (True/False) overrides the auto heuristic
    while still respecting architecture/incompatibility guards.
    """
    is_qwen4 = str(arch or "").strip().lower() == "qwen4exp"
    if not is_qwen4:
        return {"enabled": False, "reason": "draft_vocab: supported only for qwen4exp", "warnings": []}
    if not draft_enabled:
        return {"enabled": False, "reason": "draft_vocab: drafting disabled", "warnings": []}
    if has_draft_vocab_cap:
        return {
            "enabled": False,
            "reason": "draft_vocab: incompatible with explicit --draft-vocab cap",
            "warnings": [],
        }
    if batch_mtp_incompatible:
        return {
            "enabled": False,
            "reason": "draft_vocab: disabled due to incompatible --batch-mtp mode",
            "warnings": [],
        }
    if explicit_draft_vocab is not None:
        on = bool(explicit_draft_vocab)
        return {
            "enabled": on,
            "reason": "draft_vocab: explicit override on" if on else "draft_vocab: explicit override off",
            "warnings": [],
        }

    topo = str(topology or "").strip().lower()
    vram_val = float(vram_gib or 0.0)
    ram_val = float(ram_gib or 0.0)

    if topo == "discrete_gpu" and 0.0 < vram_val <= 16.5 and not all_weights_resident:
        return {
            "enabled": True,
            "reason": f"draft_vocab: tight discrete VRAM ({vram_val:.1f} GiB <= 16.5 GiB, partial residency)",
            "warnings": [],
        }
    if topo == "apple_uma" and ram_val <= 24.5:
        return {
            "enabled": True,
            "reason": f"draft_vocab: tight Apple UMA ({ram_val:.1f} GiB <= 24.5 GiB)",
            "warnings": [],
        }
    return {"enabled": False, "reason": None, "warnings": []}


def resolve_default_cpu_threads(
    *,
    physical_cores: int | None = None,
    logical_cores: int | None = None,
    perf_cores: int | None = None,
    eff_cores: int | None = None,
    is_hybrid: bool | None = None,
) -> int | None:
    """Python-layer default ``--threads`` selection for ``strata-poly``.

    - Hybrid CPUs (``perf_cores > 0 and eff_cores > 0``): preserves the measured
      ``hybrid_pool_workers`` rule (``max(1, p - 1 + e // 2)`` when ``e > p``,
      else ``None`` so the engine default stands).
    - Non-hybrid uniform SMT CPUs (``logical_cores > physical_cores > 0``): caps
      default threads at ``<= physical_cores`` (specifically ``physical_cores``,
      preventing the engine's ``70% * logical_cores`` default from oversubscribing
      physical cores on 6C/12T or 8C/16T SMT CPUs).
    - Non-SMT or unknown topologies: returns ``None`` (engine default stands).
    """
    def _pos_int(v: Any) -> int:
        if isinstance(v, bool) or v is None:
            return 0
        try:
            n = int(v)
        except (TypeError, ValueError):
            return 0
        return n if n > 0 else 0

    p = _pos_int(perf_cores)
    e = _pos_int(eff_cores)
    phys = _pos_int(physical_cores)
    log = _pos_int(logical_cores)

    hybrid = (is_hybrid is True) or (p > 0 and e > 0)
    if hybrid:
        if p > 0 and e > 0:
            if e <= p:
                return None
            return max(1, p - 1 + e // 2)
        return None

    if phys > 0 and log > phys:
        return phys
    return None

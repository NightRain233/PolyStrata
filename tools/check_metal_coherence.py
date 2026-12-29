#!/usr/bin/env python3
"""Static cross-threadgroup device memory coherence gate for Metal AIR / LLVM IR.

On Apple Silicon GPUs -- and especially multi-die designs with split L2 / SLC
slices -- ordinary `device` pointer loads and stores are cached per core
cluster.  A kernel that coordinates work across threadgroups using device
atomics (`air.atomic.global.*`, `atomicrmw`, `cmpxchg`) or device-scoped
barriers (`air.wg.barrier` with `mem_device`) must pair:

  1. `coherent(device)` accesses (`@air.load.device_coherent.*` /
     `@air.store.device_coherent.*` or atomic device loads/stores), AND
  2. a device-scope memory fence (`@air.atomic.fence` with `mem_device` +
     `thread_scope_device`, or LLVM `fence` at device/system scope), AND
  3. no pointer cast or alias that strips `coherent(device)` and re-accesses
     the same buffer with non-coherent `load` / `store` instructions.

This script inspects compiled Metal `.air` bitcode, `.metallib` / `.mtlarc`
binary archives (extracting embedded `MTLB` AIR bitcode blobs in pure Python),
or textual `.ll` LLVM IR (for deterministic unit tests and non-macOS hosts).

Known single-threadgroup alias barriers, host-read diagnostic overflow bits,
and two-dispatch histogram kernels are tracked in the shrink-only `OWN`
exemption table.  Any exempted kernel observed in the scanned inputs that no
longer triggers a hazard FAILS the check so exemptions strictly shrink over
time and never silently rot.

Usage:
  check_metal_coherence.py --air path/to/kernels.air [--strict] [--json]
  check_metal_coherence.py --air path/to/archive_dir [--exemptions file.json]
  check_metal_coherence.py --list-exemptions [--json]

Exit codes:
  0 = pass (clean, only active OWN exemptions, or binary skipped without --strict)
  1 = coherence hazard found, stale OWN exemption, or --strict missing tool
  2 = invalid CLI usage, missing input path, or unreadable exemptions file
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import glob
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from typing import Any

# Shrink-only OWN exemption table: kernel_name -> audited reason.
# Every entry listed here MUST actively trigger a coherence rule when that
# kernel is scanned; if an observed exempted kernel becomes clean, the check
# FAILS until the obsolete exemption is removed.
OWN: dict[str, str] = {
    # Single-threadgroup in-place aliasing barriers (no cross-TG handoff)
    "poly_rope": "single-TG in-place x/y alias barrier (mem_device without cross-TG atomics)",
    "poly_flash_merge": "single-TG in-place merge alias barrier (mem_device without cross-TG atomics)",
    "poly_repack_q4_k_n16_inplace": "single-TG in-place superblock repack barrier (no cross-TG handoff)",
    "poly_repack_q5_k_n16_inplace": "single-TG in-place superblock repack barrier (no cross-TG handoff)",
    "poly_repack_q6_k_n8_inplace": "single-TG in-place superblock repack barrier (no cross-TG handoff)",
    "poly_repack_q6_k_n16_inplace": "single-TG in-place superblock repack barrier (no cross-TG handoff)",
    # Fire-and-forget host-read diagnostic/telemetry counters (read only after dispatch completion)
    "poly_route": "host-read skip_cnt telemetry atomic_fetch_add only (no cross-TG payload handoff)",
    "poly_conv": "host-read snapshot overflow bit atomic_fetch_or only (no cross-TG payload handoff)",
    "poly_gdn_state": "host-read snapshot overflow bit atomic_fetch_or only (no cross-TG payload handoff)",
    "poly_gdn_scan_64": "host-read snapshot overflow bit atomic_fetch_or only (no cross-TG payload handoff)",
    "poly_gdn_scan_128": "host-read snapshot overflow bit atomic_fetch_or only (no cross-TG payload handoff)",
    "poly_gdn_scan_128_bf16": "host-read snapshot overflow bit atomic_fetch_or only (no cross-TG payload handoff)",
    "q4_gdn_state_reg_128_kernel": "host-read snapshot overflow bit atomic_fetch_or only (no cross-TG payload handoff)",
    "q4_gdn_state_reg_128_seqs_kernel": "host-read snapshot overflow bit atomic_fetch_or only (no cross-TG payload handoff)",
    "q4_gdn_conv_l2_gates_kernel": "host-read snapshot overflow bit atomic_fetch_or only (no cross-TG payload handoff)",
    "q4_gdn_conv_l2_gates_seqs_kernel": "host-read snapshot overflow bit atomic_fetch_or only (no cross-TG payload handoff)",
    "q4_ple_conv_res_kernel": "host-read snapshot overflow bit atomic_fetch_or only (no cross-TG payload handoff)",
    # Separate-dispatch histogram pipeline (encoder memory barrier between hist and select dispatches)
    "q4_qsa_topk_dp_hist_kernel": "dispatch-1 histogram atomic_fetch_add only (consumed in subsequent dispatch)",
    "q4_qsa_topk_dp_select_kernel": "dispatch-2 histogram atomic_exchange consume/zero only (produced by prior dispatch)",
}

AIR_TEXT_EXTS: frozenset[str] = frozenset({".ll"})
AIR_BINARY_EXTS: frozenset[str] = frozenset({".air", ".bc"})
MTLB_CONTAINER_EXTS: frozenset[str] = frozenset({".metallib", ".mtlarc"})
ALL_SUPPORTED_EXTS: frozenset[str] = AIR_TEXT_EXTS | AIR_BINARY_EXTS | MTLB_CONTAINER_EXTS

# Regexes for LLVM / Apple AIR textual IR parsing.
_DEFINE_HEAD_RE = re.compile(
    r"^\s*define\s+(?P<linkage>(?:(?:internal|private|weak|weak_odr|linkonce|linkonce_odr|"
    r"external|dso_local|hidden|protected|fastcc|ccc|spir_kernel|kernel)\s+)*)"
    r"[^\n@]*?@(?P<name>\"[^\"]+\"|[-A-Za-z0-9_.$]+)\s*\("
)
_AIR_KERNEL_LIST_RE = re.compile(r"^\s*!air\.kernel\s*=\s*!\{([^}]*)\}", re.MULTILINE)
_MD_DEF_RE = re.compile(r"^\s*(!\d+)\s*=\s*!\{([^\n]*)\}", re.MULTILINE)
_FUNC_REF_RE = re.compile(r"@(?:\"([^\"]+)\"|([-A-Za-z0-9_.$]+))")
_CALL_HEAD_RE = re.compile(
    r"\b(?:tail\s+|musttail\s+|notail\s+)?call\b[^\n@]*?@(?:\"([^\"]+)\"|([-A-Za-z0-9_.$]+))\s*\("
)

# Device atomic / fence / barrier / coherent patterns.
_AIR_GLOBAL_ATOMIC_RE = re.compile(r"@(air\.atomic\.global\.[A-Za-z0-9_.]+)\s*\(")
_LLVM_ATOMIC_DEV_RE = re.compile(
    r"\b(atomicrmw|cmpxchg)\b[^\n]*(?:ptr\s+addrspace\(1\)|addrspace\(1\)\s*\*)"
)
_AIR_WG_BARRIER_RE = re.compile(r"@air\.wg\.barrier\s*\(\s*i32\s+(\d+)\s*,\s*i32\s+(\d+)\s*\)")
# Metal AIR thread_scope: 1=threadgroup, 2=device, 4=simdgroup.
# Strict device-scope fence requires mem_device (bit 0 == 1) and scope == 2.
_AIR_MEM_BARRIER_RE = re.compile(r"@air\.mem\.barrier\s*\(\s*i32\s+(\d+)\s*,\s*i32\s+(\d+)\s*\)")
# Metal AIR memory_order: 0=relaxed, 1=consume, 2=acquire, 3=release, 4=acq_rel, 5=seq_cst.
_AIR_ATOMIC_FENCE_RE = re.compile(
    r"@air\.atomic\.fence\s*\(\s*i32\s+(\d+)\s*,\s*i32\s+(\d+)\s*,\s*i32\s+(\d+)\s*\)"
)
_LLVM_FENCE_RE = re.compile(
    r"^\s*fence\s+(?:syncscope\(\"([^\"]+)\"\)\s+)?(acquire|release|acq_rel|seq_cst)\b"
)
_AIR_COHERENT_HEAD_RE = re.compile(
    r"@(air\.(load|store)\.device_coherent\.[A-Za-z0-9_.]+)\s*\("
)
_LLVM_ATOMIC_LS_DEV_RE = re.compile(
    r"^\s*(?:%[^\s=]+\s*=\s*)?(load|store)\s+atomic\b[^\n]*(?:ptr\s+addrspace\(1\)|addrspace\(1\)\s*\*)"
)

# Bracket-balanced IR instruction entry patterns (comma-safe for vectors/structs).
_LOAD_INST_RE = re.compile(r"^\s*(%[-A-Za-z0-9_.$]+)\s*=\s*load\s+(?!atomic\b)(.+)$")
_STORE_INST_RE = re.compile(r"^\s*store\s+(?!atomic\b)(.+)$")
_GEP_INST_RE = re.compile(r"^\s*(%[-A-Za-z0-9_.$]+)\s*=\s*getelementptr\s+(.+)$")
_CAST_ASSIGN_RE = re.compile(
    r"^\s*(%[-A-Za-z0-9_.$]+)\s*=\s*(bitcast|addrspacecast|inttoptr|ptrtoint)\s+(.+?)\s+to\s+(.+)$"
)
_SELECT_INST_RE = re.compile(r"^\s*(%[-A-Za-z0-9_.$]+)\s*=\s*select\s+(.+)$")
_PHI_INST_RE = re.compile(r"^\s*(%[-A-Za-z0-9_.$]+)\s*=\s*phi\s+(.+)$")
_PHI_INCOMING_RE = re.compile(r"\[\s*(%[-A-Za-z0-9_.$]+)\s*,")
_SSA_VAR_RE = re.compile(r"%[-A-Za-z0-9_.$]+")
_CONST_INT_IDX_RE = re.compile(r"^(?:i8|i16|i32|i64)\s+(-?\d+)$")
_ADDRSPACE_RE = re.compile(r"\baddrspace\((\d+)\)")
_GEP_QUAL_RE = re.compile(r"^(?:(?:inbounds|nuw|nusw)\s+)+")


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int] | None:
    """Return (inside_parens, close_idx) matching the '(' at open_idx, or None."""
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != "(":
        return None
    depth = 0
    in_str = False
    escaped = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i
    return None


def _split_top_level_commas(text: str) -> list[str]:
    """Split LLVM IR operand list on commas outside (), <>, {}, [], and strings."""
    parts: list[str] = []
    p_depth = a_depth = b_depth = s_depth = 0
    in_str = False
    escaped = False
    start = 0
    for i, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "(":
            p_depth += 1
        elif ch == ")" and p_depth > 0:
            p_depth -= 1
        elif ch == "<":
            a_depth += 1
        elif ch == ">" and a_depth > 0:
            a_depth -= 1
        elif ch == "{":
            b_depth += 1
        elif ch == "}" and b_depth > 0:
            b_depth -= 1
        elif ch == "[":
            s_depth += 1
        elif ch == "]" and s_depth > 0:
            s_depth -= 1
        elif ch == "," and p_depth == 0 and a_depth == 0 and b_depth == 0 and s_depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _trailing_ssa_var(operand: str) -> str | None:
    """Return the trailing SSA variable token from an LLVM IR operand, ignoring %struct type names."""
    clean = operand.split("!", 1)[0].strip()
    if not clean:
        return None
    tok = clean.split()[-1]
    return tok if _SSA_VAR_RE.fullmatch(tok) else None


def _extract_addrspace_ptr_var(operand: str, expected_aspace: str) -> str | None:
    """Return the SSA pointer variable from an operand in expected_aspace, or None."""
    if f"addrspace({expected_aspace})" not in operand:
        return None
    return _trailing_ssa_var(operand)


def _extract_addrspace1_ptrs(args_str: str) -> list[str]:
    """Split a call argument list on top-level commas and extract addrspace(1) SSA pointers."""
    ptrs: list[str] = []
    for part in _split_top_level_commas(args_str):
        v = _extract_addrspace_ptr_var(part, "1")
        if v:
            ptrs.append(v)
    return ptrs


def _parse_param_list(params_str: str) -> list[tuple[int, str, str]]:
    """Parse LLVM function parameter list into [(index, raw_type_attrs, ssa_name), ...]."""
    out: list[tuple[int, str, str]] = []
    if not params_str.strip():
        return out
    for idx, raw_param in enumerate(_split_top_level_commas(params_str)):
        if raw_param == "...":
            continue
        pname = _trailing_ssa_var(raw_param) or f"%{idx}"
        out.append((idx, raw_param, pname))
    return out


@dataclass
class FunctionIR:
    name: str
    linkage: str
    params: str
    param_list: list[tuple[int, str, str]] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    callees: set[str] = field(default_factory=set)
    call_sites: list[tuple[str, list[str]]] = field(default_factory=list)


@dataclass
class KernelReport:
    kernel: str
    source: str
    device_atomics: list[str] = field(default_factory=list)
    device_barriers: list[str] = field(default_factory=list)
    device_fences: list[str] = field(default_factory=list)
    coherent_ops: list[str] = field(default_factory=list)
    non_coherent_device_loads: int = 0
    non_coherent_device_stores: int = 0
    coherent_strip_hazards: list[str] = field(default_factory=list)
    hazards: list[dict[str, str]] = field(default_factory=list)
    warnings: list[dict[str, str]] = field(default_factory=list)
    exempted: bool = False
    exemption_reason: str | None = None
    stale_exemption: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel,
            "source": self.source,
            "device_atomics": self.device_atomics,
            "device_barriers": self.device_barriers,
            "device_fences": self.device_fences,
            "coherent_ops": self.coherent_ops,
            "non_coherent_device_loads": self.non_coherent_device_loads,
            "non_coherent_device_stores": self.non_coherent_device_stores,
            "coherent_strip_hazards": self.coherent_strip_hazards,
            "hazards": self.hazards,
            "warnings": self.warnings,
            "exempted": self.exempted,
            "exemption_reason": self.exemption_reason,
            "stale_exemption": self.stale_exemption,
        }


def _strip_ir_comment(line: str) -> str:
    """Remove trailing LLVM IR `;` comment outside double-quoted strings."""
    in_str = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
        elif ch == ";" and not in_str:
            return line[:idx]
    return line


def _unquote(name: str) -> str:
    return name[1:-1] if len(name) >= 2 and name[0] == '"' and name[-1] == '"' else name


def parse_module_functions(ir_text: str) -> tuple[dict[str, FunctionIR], list[str]]:
    """Parse defined functions and identify Metal kernel entry points from LLVM/AIR IR."""
    funcs: dict[str, FunctionIR] = {}
    order: list[str] = []
    cur: FunctionIR | None = None
    pending_header: str | None = None
    brace_depth = 0

    for raw_line in ir_text.splitlines():
        line = _strip_ir_comment(raw_line)
        if cur is None:
            if pending_header is not None:
                pending_header = pending_header + " " + line.strip()
                header_text = pending_header
            else:
                if not _DEFINE_HEAD_RE.match(line):
                    continue
                header_text = line

            m = _DEFINE_HEAD_RE.match(header_text)
            if not m:
                pending_header = None
                continue
            open_idx = m.end() - 1
            bal = _extract_balanced_parens(header_text, open_idx)
            if bal is None:
                # Multi-line define parameter list: keep accumulating lines until matching ')'.
                pending_header = header_text
                continue
            params_str, close_idx = bal
            after_params = header_text[close_idx + 1 :]
            if "{" not in after_params:
                pending_header = header_text
                continue

            pending_header = None
            name = _unquote(m.group("name"))
            cur = FunctionIR(
                name=name,
                linkage=m.group("linkage").strip(),
                params=params_str.strip(),
                param_list=_parse_param_list(params_str),
            )
            brace_pos = after_params.find("{")
            body_tail = after_params[brace_pos:]
            brace_depth = body_tail.count("{") - body_tail.count("}")
            if brace_depth <= 0:
                inner = body_tail[1 : body_tail.rfind("}")].strip()
                if inner:
                    cur.lines.append(inner)
                funcs[name] = cur
                order.append(name)
                cur = None
            continue

        brace_depth += line.count("{") - line.count("}")
        cur.lines.append(line)
        for cm in _CALL_HEAD_RE.finditer(line):
            callee = cm.group(1) or cm.group(2)
            if not callee:
                continue
            cur.callees.add(callee)
            bal = _extract_balanced_parens(line, cm.end() - 1)
            if bal is not None:
                cur.call_sites.append((callee, _split_top_level_commas(bal[0])))
        if brace_depth <= 0:
            funcs[cur.name] = cur
            order.append(cur.name)
            cur = None

    # Resolve kernel entry points from !air.kernel metadata when present.
    md_defs = {m.group(1): m.group(2) for m in _MD_DEF_RE.finditer(ir_text)}
    air_kernels: list[str] = []
    for km in _AIR_KERNEL_LIST_RE.finditer(ir_text):
        for ref in re.findall(r"!\d+", km.group(1)):
            body = md_defs.get(ref, "")
            fm = _FUNC_REF_RE.search(body)
            if fm:
                kname = fm.group(1) or fm.group(2)
                if kname in funcs and kname not in air_kernels:
                    air_kernels.append(kname)

    if air_kernels:
        return funcs, air_kernels

    # Fallback for minimal synthetic .ll modules without !air.kernel metadata:
    # treat non-internal / non-private defined functions as kernels.
    entries = [
        name
        for name in order
        if not re.search(r"\b(?:internal|private)\b", funcs[name].linkage)
    ]
    if not entries:
        entries = list(order)
    return funcs, entries


def _resolve_roots(
    var: str,
    parents: dict[str, set[str]],
    *,
    scope_prefix: str,
) -> set[str]:
    """Follow multi-parent SSA lineage graph to leaf roots, scoping local SSA names."""
    roots: set[str] = set()
    visited: set[str] = set()
    stack = [var]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        ps = parents.get(cur)
        if not ps:
            if cur.startswith("%"):
                roots.add(f"local:{scope_prefix}:{cur}")
            else:
                roots.add(cur)
        else:
            for p in ps:
                if p not in visited:
                    stack.append(p)
    return roots


def _parse_const_gep_index(idx_op: str, fn_name: str) -> int | str:
    """Parse a single addrspace(2) GEP index into a constant int or function-scoped dynamic token."""
    cleaned = re.sub(r"^inrange\s+", "", idx_op.strip())
    mi = _CONST_INT_IDX_RE.match(cleaned)
    if mi:
        return int(mi.group(1))
    ssa = _trailing_ssa_var(cleaned)
    if ssa:
        return f"dyn:{fn_name}:{ssa}"
    tok = re.sub(r"\s+", "_", cleaned) or "unknown"
    return f"dyn:{fn_name}:{tok}"


def _make_const_field_keys(
    base_roots: set[str],
    elem_type: str,
    idxs: list[int | str],
) -> set[str]:
    """Format canonical constant-buffer field keys from base roots, GEP element type, and indices."""
    out: set[str] = set()
    is_byte_gep = elem_type.strip() == "i8"
    all_zero = bool(idxs) and all(isinstance(v, int) and v == 0 for v in idxs)
    for r in base_roots:
        if all_zero:
            out.add(f"arg_field:{r}:0")
        elif is_byte_gep and len(idxs) == 1:
            out.add(f"arg_field:{r}:byte_{idxs[0]}")
        elif len(idxs) >= 2 and isinstance(idxs[0], int) and idxs[0] == 0:
            suffix = ".".join(str(v) for v in idxs[1:])
            out.add(f"arg_field:{r}:{suffix}")
        else:
            suffix = ".".join(str(v) for v in idxs)
            out.add(f"arg_field:{r}:{suffix}")
    return out


def _extend_const_field_keys(
    prior_keys: set[str],
    elem_type: str,
    idxs: list[int | str],
) -> set[str]:
    """Extend already-derived constant-buffer field keys through a chained GEP."""
    out: set[str] = set()
    is_byte_gep = elem_type.strip() == "i8"
    all_zero = bool(idxs) and all(isinstance(v, int) and v == 0 for v in idxs)
    for key in prior_keys:
        if all_zero:
            out.add(key)
        elif is_byte_gep and len(idxs) == 1:
            if isinstance(idxs[0], int):
                m = re.match(r"^(arg_field:.+:)(?:byte_(-?\d+)|0)$", key)
                if m:
                    prev_off = int(m.group(2)) if m.group(2) is not None else 0
                    new_off = prev_off + idxs[0]
                    out.add(f"{m.group(1)}0" if new_off == 0 else f"{m.group(1)}byte_{new_off}")
                else:
                    out.add(f"{key}+byte_{idxs[0]}")
            else:
                out.add(f"{key}+byte_{idxs[0]}")
        elif len(idxs) >= 2 and isinstance(idxs[0], int) and idxs[0] == 0:
            suffix = ".".join(str(v) for v in idxs[1:])
            out.add(f"{key}.{suffix}")
        else:
            suffix = ".".join(str(v) for v in idxs)
            out.add(f"{key}.{suffix}")
    return out


def _analyze_function_pointer_coherence(
    fn: FunctionIR,
    *,
    dev_param_seeds: dict[str, set[str]] | None = None,
    const_param_seeds: dict[str, set[str]] | None = None,
    const_field_seeds: dict[str, set[str]] | None = None,
    cast_param_seeds: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Analyze a single LLVM/AIR function body for coherence signals and pointer roots."""
    dev_atomics: set[str] = set()
    dev_barriers: set[str] = set()
    dev_fences: set[str] = set()
    coh_ops: set[str] = set()
    raw_dev_loads = 0
    raw_dev_stores = 0

    dev_parents: dict[str, set[str]] = {}
    const_parents: dict[str, set[str]] = {}
    gep_const_field: dict[str, set[str]] = {}
    cast_stripped_vars: dict[str, set[str]] = {}
    coh_roots: set[str] = set()
    non_coh_roots: set[str] = set()
    cast_uses: set[tuple[str, str]] = set()

    # Seed parameter lineage from inter-procedural caller bindings or local parameter fallback.
    for idx, raw_param, pname in fn.param_list:
        if dev_param_seeds and pname in dev_param_seeds:
            dev_parents.setdefault(pname, set()).update(dev_param_seeds[pname])
        elif "addrspace(1)" in raw_param:
            dev_parents.setdefault(pname, set()).add(f"param:{fn.name}:{idx}")

        if const_param_seeds and pname in const_param_seeds:
            const_parents.setdefault(pname, set()).update(const_param_seeds[pname])
        elif "addrspace(2)" in raw_param:
            const_parents.setdefault(pname, set()).add(f"param:{fn.name}:{idx}")

        if const_field_seeds and pname in const_field_seeds:
            gep_const_field.setdefault(pname, set()).update(const_field_seeds[pname])
        if cast_param_seeds and pname in cast_param_seeds:
            cast_stripped_vars.setdefault(pname, set()).update(cast_param_seeds[pname])

    for line in fn.lines:
        # 1a. GEP tracking (handles addrspace(1), addrspace(2), i32/i64 indices, and trailing !metadata)
        m_gep = _GEP_INST_RE.match(line)
        if m_gep:
            dst = m_gep.group(1)
            ops = [
                op for op in _split_top_level_commas(m_gep.group(2)) if op and not op.startswith("!")
            ]
            if len(ops) >= 2:
                elem_type = _GEP_QUAL_RE.sub("", ops[0]).strip()
                base_op = ops[1]
                m_as = _ADDRSPACE_RE.search(base_op)
                aspace = m_as.group(1) if m_as else None
                src = _trailing_ssa_var(base_op)
                if src and aspace == "2":
                    const_parents.setdefault(dst, set()).add(src)
                    idx_ops = ops[2:]
                    if idx_ops:
                        parsed_idxs = [_parse_const_gep_index(idx_op, fn.name) for idx_op in idx_ops]
                        if src in gep_const_field:
                            gep_const_field.setdefault(dst, set()).update(
                                _extend_const_field_keys(gep_const_field[src], elem_type, parsed_idxs)
                            )
                        else:
                            c_roots = _resolve_roots(src, const_parents, scope_prefix=fn.name)
                            gep_const_field.setdefault(dst, set()).update(
                                _make_const_field_keys(c_roots, elem_type, parsed_idxs)
                            )
                    elif src in gep_const_field:
                        gep_const_field.setdefault(dst, set()).update(gep_const_field[src])
                elif src and aspace == "1":
                    dev_parents.setdefault(dst, set()).add(src)
                    if src in cast_stripped_vars:
                        cast_stripped_vars.setdefault(dst, set()).update(cast_stripped_vars[src])

        # 1b. Cast tracking (bitcast / addrspacecast / inttoptr / ptrtoint)
        m_cast = _CAST_ASSIGN_RE.match(line)
        if m_cast:
            dst, op, src_expr, dst_type = (
                m_cast.group(1),
                m_cast.group(2),
                m_cast.group(3),
                m_cast.group(4),
            )
            src = _trailing_ssa_var(src_expr)
            if src:
                is_const_cast = "addrspace(2)" in src_expr or "addrspace(2)" in dst_type
                is_dev_cast = (
                    "addrspace(1)" in src_expr
                    or "addrspace(1)" in dst_type
                    or op in ("addrspacecast", "inttoptr", "ptrtoint")
                )
                if is_const_cast:
                    const_parents.setdefault(dst, set()).add(src)
                    if src in gep_const_field:
                        gep_const_field.setdefault(dst, set()).update(gep_const_field[src])
                if is_dev_cast or not is_const_cast:
                    dev_parents.setdefault(dst, set()).add(src)
                    cast_stripped_vars.setdefault(dst, set()).add(f"{op}({src}->{dst})")
                    if src in cast_stripped_vars:
                        cast_stripped_vars[dst].update(cast_stripped_vars[src])

        # 1c. select pointer tracking
        m_sel = _SELECT_INST_RE.match(line)
        if m_sel:
            dst = m_sel.group(1)
            ops = [
                op for op in _split_top_level_commas(m_sel.group(2)) if op and not op.startswith("!")
            ]
            if len(ops) >= 3:
                for branch_op in ops[1:3]:
                    v1 = _extract_addrspace_ptr_var(branch_op, "1")
                    if v1:
                        dev_parents.setdefault(dst, set()).add(v1)
                        if v1 in cast_stripped_vars:
                            cast_stripped_vars.setdefault(dst, set()).update(cast_stripped_vars[v1])
                    v2 = _extract_addrspace_ptr_var(branch_op, "2")
                    if v2:
                        const_parents.setdefault(dst, set()).add(v2)
                        if v2 in gep_const_field:
                            gep_const_field.setdefault(dst, set()).update(gep_const_field[v2])

        # 1d. phi pointer tracking
        m_phi = _PHI_INST_RE.match(line)
        if m_phi:
            dst, phi_rhs = m_phi.group(1), m_phi.group(2)
            incoming = _PHI_INCOMING_RE.findall(phi_rhs)
            if "addrspace(1)" in phi_rhs:
                for v in incoming:
                    dev_parents.setdefault(dst, set()).add(v)
                    if v in cast_stripped_vars:
                        cast_stripped_vars.setdefault(dst, set()).update(cast_stripped_vars[v])
            if "addrspace(2)" in phi_rhs:
                for v in incoming:
                    const_parents.setdefault(dst, set()).add(v)
                    if v in gep_const_field:
                        gep_const_field.setdefault(dst, set()).update(gep_const_field[v])

        # 2. Device atomics
        for am in _AIR_GLOBAL_ATOMIC_RE.finditer(line):
            dev_atomics.add("@" + am.group(1))
        for lam in _LLVM_ATOMIC_DEV_RE.finditer(line):
            dev_atomics.add(lam.group(1))

        # 3. Workgroup barriers with mem_device bit (bit 0 == 1)
        for bm in _AIR_WG_BARRIER_RE.finditer(line):
            mem_flags = int(bm.group(1))
            scope = int(bm.group(2))
            if (mem_flags & 1) != 0:
                dev_barriers.add(f"@air.wg.barrier(mem={mem_flags},scope={scope})")

        # 4. Strict device-scope memory fences:
        #    @air.atomic.fence requires mem_device (bit 0), order >= acquire (2), AND scope == device (2)
        #    (explicitly rejecting threadgroup scope=1, simdgroup scope=4, and relaxed order=0).
        for fm in _AIR_ATOMIC_FENCE_RE.finditer(line):
            mem_flags, order, scope = int(fm.group(1)), int(fm.group(2)), int(fm.group(3))
            if (mem_flags & 1) != 0 and order >= 2 and scope == 2:
                dev_fences.add(f"@air.atomic.fence(mem={mem_flags},order={order},scope={scope})")
        for mbm in _AIR_MEM_BARRIER_RE.finditer(line):
            mem_flags, scope = int(mbm.group(1)), int(mbm.group(2))
            if (mem_flags & 1) != 0 and scope == 2:
                dev_fences.add(f"@air.mem.barrier(mem={mem_flags},scope={scope})")
        m_lf = _LLVM_FENCE_RE.match(line)
        if m_lf:
            ss = (m_lf.group(1) or "system").lower()
            order = m_lf.group(2)
            if ss not in ("singlethread", "workgroup", "threadgroup", "subgroup", "simdgroup"):
                dev_fences.add(f"fence({ss},{order})")

        # 5. Coherent device memory operations
        for cm in _AIR_COHERENT_HEAD_RE.finditer(line):
            coh_ops.add("@" + cm.group(1))
            bal = _extract_balanced_parens(line, cm.end() - 1)
            if bal is not None:
                for ptr_var in _extract_addrspace1_ptrs(bal[0]):
                    coh_roots.update(_resolve_roots(ptr_var, dev_parents, scope_prefix=fn.name))
        m_als = _LLVM_ATOMIC_LS_DEV_RE.match(line)
        if m_als:
            coh_ops.add(f"{m_als.group(1)}_atomic")

        # 6. Plain non-coherent device loads / constant-struct device pointer loads / device stores
        #    Uses bracket-balanced operand splitting so vector literals (<4 x float> <...>) and
        #    struct types ({ float, float }) containing commas are always parsed accurately.
        m_ld = _LOAD_INST_RE.match(line)
        if m_ld:
            dst = m_ld.group(1)
            ops = _split_top_level_commas(m_ld.group(2))
            if len(ops) >= 2:
                loaded_ty, ptr_op = ops[0], ops[1]
                # Case A: Loading a device pointer from constant argument struct (addrspace(2))
                const_src = _extract_addrspace_ptr_var(ptr_op, "2")
                if const_src and "addrspace(1)" in loaded_ty:
                    if const_src in gep_const_field:
                        dev_parents.setdefault(dst, set()).update(gep_const_field[const_src])
                    else:
                        c_roots = _resolve_roots(const_src, const_parents, scope_prefix=fn.name)
                        for r in c_roots:
                            dev_parents.setdefault(dst, set()).add(f"arg_field:{r}:0")
                # Case B: Plain non-coherent load from device memory (addrspace(1))
                dev_src = _extract_addrspace_ptr_var(ptr_op, "1")
                if dev_src:
                    raw_dev_loads += 1
                    roots = _resolve_roots(dev_src, dev_parents, scope_prefix=fn.name)
                    non_coh_roots.update(roots)
                    if dev_src in cast_stripped_vars:
                        labels = ", ".join(sorted(cast_stripped_vars[dev_src]))
                        for r in roots:
                            cast_uses.add((r, f"non-coherent load via {labels}"))

        m_st = _STORE_INST_RE.match(line)
        if m_st:
            ops = _split_top_level_commas(m_st.group(1))
            if len(ops) >= 2:
                ptr_op = ops[1]
                dev_dst = _extract_addrspace_ptr_var(ptr_op, "1")
                if dev_dst:
                    raw_dev_stores += 1
                    roots = _resolve_roots(dev_dst, dev_parents, scope_prefix=fn.name)
                    non_coh_roots.update(roots)
                    if dev_dst in cast_stripped_vars:
                        labels = ", ".join(sorted(cast_stripped_vars[dev_dst]))
                        for r in roots:
                            cast_uses.add((r, f"non-coherent store via {labels}"))

    return {
        "dev_atomics": dev_atomics,
        "dev_barriers": dev_barriers,
        "dev_fences": dev_fences,
        "coh_ops": coh_ops,
        "raw_dev_loads": raw_dev_loads,
        "raw_dev_stores": raw_dev_stores,
        "coh_roots": coh_roots,
        "non_coh_roots": non_coh_roots,
        "cast_uses": cast_uses,
        "dev_parents": dev_parents,
        "const_parents": const_parents,
        "gep_const_field": gep_const_field,
        "cast_stripped_vars": cast_stripped_vars,
    }


def analyze_llvm_ir(
    ir_text: str,
    *,
    source: str = "<memory>",
    exemptions: dict[str, str] | None = None,
    strict: bool = False,
) -> list[KernelReport]:
    """Analyze all Metal kernels in a textual LLVM/AIR IR module."""
    own_map = OWN if exemptions is None else exemptions
    funcs, kernels = parse_module_functions(ir_text)
    reports: list[KernelReport] = []

    for kname in kernels:
        if kname not in funcs:
            continue
        # Inter-procedural fixpoint propagation of parameter pointer lineage & cast taint
        # from kernel entry point through intra-module call sites.
        dev_seeds: dict[str, dict[str, set[str]]] = {kname: {}}
        const_seeds: dict[str, dict[str, set[str]]] = {kname: {}}
        field_seeds: dict[str, dict[str, set[str]]] = {kname: {}}
        cast_seeds: dict[str, dict[str, set[str]]] = {kname: {}}

        for idx, raw_param, pname in funcs[kname].param_list:
            if "addrspace(1)" in raw_param:
                dev_seeds[kname][pname] = {f"param:{kname}:{idx}"}
            if "addrspace(2)" in raw_param:
                const_seeds[kname][pname] = {f"param:{kname}:{idx}"}

        fn_results: dict[str, dict[str, Any]] = {}
        worklist: list[str] = [kname]
        in_queue: set[str] = {kname}
        max_iters = max(16, len(funcs) * 8)
        iters = 0

        while worklist and iters < max_iters:
            iters += 1
            cur_name = worklist.pop(0)
            in_queue.discard(cur_name)
            fn = funcs[cur_name]
            info = _analyze_function_pointer_coherence(
                fn,
                dev_param_seeds=dev_seeds.get(cur_name),
                const_param_seeds=const_seeds.get(cur_name),
                const_field_seeds=field_seeds.get(cur_name),
                cast_param_seeds=cast_seeds.get(cur_name),
            )
            fn_results[cur_name] = info

            for callee_name, arg_ops in fn.call_sites:
                if callee_name not in funcs:
                    continue
                callee = funcs[callee_name]
                changed = callee_name not in fn_results
                c_dev = dev_seeds.setdefault(callee_name, {})
                c_const = const_seeds.setdefault(callee_name, {})
                c_field = field_seeds.setdefault(callee_name, {})
                c_cast = cast_seeds.setdefault(callee_name, {})

                for idx, raw_param, pname in callee.param_list:
                    if idx >= len(arg_ops):
                        break
                    arg_op = arg_ops[idx]
                    avar = _trailing_ssa_var(arg_op)
                    if not avar:
                        continue
                    if "addrspace(1)" in raw_param or "addrspace(1)" in arg_op:
                        roots = _resolve_roots(avar, info["dev_parents"], scope_prefix=fn.name)
                        dst_set = c_dev.setdefault(pname, set())
                        if not roots.issubset(dst_set):
                            dst_set.update(roots)
                            changed = True
                        if avar in info["cast_stripped_vars"]:
                            cast_set = c_cast.setdefault(pname, set())
                            if not info["cast_stripped_vars"][avar].issubset(cast_set):
                                cast_set.update(info["cast_stripped_vars"][avar])
                                changed = True
                    if "addrspace(2)" in raw_param or "addrspace(2)" in arg_op:
                        c_roots = _resolve_roots(avar, info["const_parents"], scope_prefix=fn.name)
                        dst_cset = c_const.setdefault(pname, set())
                        if not c_roots.issubset(dst_cset):
                            dst_cset.update(c_roots)
                            changed = True
                        if avar in info["gep_const_field"]:
                            fset = c_field.setdefault(pname, set())
                            if not info["gep_const_field"][avar].issubset(fset):
                                fset.update(info["gep_const_field"][avar])
                                changed = True

                if changed and callee_name not in in_queue:
                    worklist.append(callee_name)
                    in_queue.add(callee_name)

        dev_atomics: set[str] = set()
        dev_barriers: set[str] = set()
        dev_fences: set[str] = set()
        coh_ops: set[str] = set()
        raw_loads = 0
        raw_stores = 0
        coh_roots: set[str] = set()
        non_coh_roots: set[str] = set()
        cast_uses: set[tuple[str, str]] = set()

        for info in fn_results.values():
            dev_atomics.update(info["dev_atomics"])
            dev_barriers.update(info["dev_barriers"])
            dev_fences.update(info["dev_fences"])
            coh_ops.update(info["coh_ops"])
            raw_loads += info["raw_dev_loads"]
            raw_stores += info["raw_dev_stores"]
            coh_roots.update(info["coh_roots"])
            non_coh_roots.update(info["non_coh_roots"])
            cast_uses.update(info["cast_uses"])

        # Normalize local-function roots vs struct-field roots: a shared arg_field
        # root accessed both coherently and non-coherently indicates coherence
        # stripping or aliased non-coherent access across the kernel/helpers.
        stripped_roots = sorted(coh_roots & non_coh_roots)
        strip_msgs: list[str] = []
        for root in stripped_roots:
            details = sorted(msg for r, msg in cast_uses if r == root)
            if details:
                strip_msgs.append(f"root {root} stripped via {', '.join(details)}")
            else:
                strip_msgs.append(
                    f"root {root} accessed both via coherent(device) and non-coherent addrspace(1) load/store"
                )

        hazards: list[dict[str, str]] = []
        warnings: list[dict[str, str]] = []
        has_cross_tg = bool(dev_atomics or dev_barriers or dev_fences)

        # Hazard 1: Cross-TG sync with non-coherent device memory access and zero coherent ops.
        if has_cross_tg and (raw_loads > 0 or raw_stores > 0) and not coh_ops:
            triggers = ", ".join(sorted(dev_atomics | dev_barriers | dev_fences))
            hazards.append(
                {
                    "code": "MISSING_COHERENT_DEVICE",
                    "message": (
                        f"cross-TG device sync ({triggers}) with {raw_loads} non-coherent device "
                        f"load(s) and {raw_stores} non-coherent device store(s), but 0 coherent(device) ops"
                    ),
                }
            )

        # Hazard 2: Device atomics or coherent(device) ops without a device-scope memory fence.
        if (dev_atomics or coh_ops) and not dev_fences:
            triggers = ", ".join(sorted(dev_atomics | coh_ops))
            hazards.append(
                {
                    "code": "MISSING_DEVICE_FENCE",
                    "message": (
                        f"device atomic / coherent(device) ops ({triggers}) without a device-scope "
                        f"fence (@air.atomic.fence with mem_device + thread_scope_device or LLVM device fence)"
                    ),
                }
            )

        # Hazard 3: Coherent pointer cast / aliased to non-coherent device load/store.
        for smsg in strip_msgs:
            hazards.append(
                {
                    "code": "COHERENT_STRIP_CAST",
                    "message": f"coherent(device) pointer coherence stripped: {smsg}",
                }
            )

        # Strict-mode extra check: coherent ops present with ONLY loads or ONLY stores
        # (possible asymmetric coherence bug where one side forgot coherent(device)).
        has_coh_load = any("load" in op for op in coh_ops)
        has_coh_store = any("store" in op for op in coh_ops)
        if coh_ops and (has_coh_load != has_coh_store) and dev_atomics:
            entry = {
                "code": "ASYMMETRIC_COHERENT_RW",
                "message": (
                    f"coherent(device) used for {'loads' if has_coh_load else 'stores'} only "
                    f"alongside device atomics; verify both producer and consumer paths use coherent(device)"
                ),
            }
            if strict:
                hazards.append(entry)
            else:
                warnings.append(entry)

        rep = KernelReport(
            kernel=kname,
            source=source,
            device_atomics=sorted(dev_atomics),
            device_barriers=sorted(dev_barriers),
            device_fences=sorted(dev_fences),
            coherent_ops=sorted(coh_ops),
            non_coherent_device_loads=raw_loads,
            non_coherent_device_stores=raw_stores,
            coherent_strip_hazards=strip_msgs,
            hazards=hazards,
            warnings=warnings,
        )

        if kname in own_map:
            rep.exemption_reason = own_map[kname]
            if hazards:
                rep.exempted = True
            else:
                # Shrink-only enforcement: an observed exempted kernel that no longer
                # triggers MUST fail so stale exemptions are deleted promptly.
                rep.stale_exemption = True

        reports.append(rep)

    return reports


def extract_mtlb_bitcode_blobs(data: bytes) -> list[tuple[str, bytes]]:
    """Extract (kernel_name, air_bitcode_bytes) entries from a Metal MTLB / .mtlarc container."""
    mtlb = data.find(b"MTLB")
    if mtlb < 0 or mtlb + 88 > len(data):
        return []
    func_off, func_sz = struct.unpack_from("<QQ", data, mtlb + 24)
    bc_off, bc_sz = struct.unpack_from("<QQ", data, mtlb + 72)
    pos = mtlb + func_off
    bc_base = mtlb + bc_off
    bc_limit = min(len(data), bc_base + bc_sz)
    if pos + 4 > len(data):
        return []

    n_funcs = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    # In Apple's MTLB format, func_sz is the byte length of the function records
    # following the 4-byte n_funcs count.
    end = min(len(data), pos + func_sz)
    out: list[tuple[str, bytes]] = []
    for _ in range(n_funcs):
        if pos + 4 > end:
            break
        esize = struct.unpack_from("<I", data, pos)[0]
        if esize < 4 or pos + esize > end:
            break
        epos = pos + 4
        eend = pos + esize
        name: str | None = None
        bc_rel: int | None = None
        mdsz: int | None = None
        while epos + 4 <= eend:
            tag = data[epos : epos + 4]
            epos += 4
            if tag == b"ENDT":
                break
            if epos + 2 > eend:
                break
            tlen = struct.unpack_from("<H", data, epos)[0]
            epos += 2
            if epos + tlen > eend:
                break
            val = data[epos : epos + tlen]
            epos += tlen
            if tag == b"NAME":
                name = val.rstrip(b"\x00").decode("utf-8", "replace")
            elif tag == b"OFFT" and len(val) >= 24:
                bc_rel = struct.unpack_from("<QQQ", val, 0)[2]
            elif tag == b"MDSZ" and len(val) >= 8:
                mdsz = struct.unpack_from("<Q", val, 0)[0]
        if name and bc_rel is not None and mdsz is not None and mdsz > 0:
            start = bc_base + bc_rel
            stop = start + mdsz
            if bc_base <= start < stop <= bc_limit:
                out.append((name, data[start:stop]))
        pos = eend
    return out


def find_disassembler(hint: str | None = None) -> tuple[str, list[str]] | None:
    """Locate a Metal AIR / LLVM bitcode disassembler.

    Returns (kind, command_prefix) where kind is 'llvm-dis', 'metal-dis', or
    'metal-objdump', or None if no suitable tool is installed on this host.
    """
    if hint is not None:
        if hint and os.path.isfile(hint) and os.access(hint, os.X_OK):
            base = os.path.basename(hint).lower()
            if "metal-objdump" in base:
                return ("metal-objdump", [hint])
            if "metal-dis" in base:
                return ("metal-dis", [hint])
            return ("llvm-dis", [hint])
        return None

    # Prefer llvm-dis (fast stdin->stdout support for raw .air and extracted MTLB blobs).
    llvm_dis = shutil.which("llvm-dis")
    if llvm_dis:
        return ("llvm-dis", [llvm_dis])

    if sys.platform == "darwin":
        for tool in ("metal-dis", "metal-objdump", "llvm-dis"):
            try:
                cp = subprocess.run(
                    ["xcrun", "-sdk", "macosx", "-f", tool],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            cand = cp.stdout.strip()
            if cp.returncode == 0 and cand and os.access(cand, os.X_OK):
                # Probe that the component is actually installed (Xcode stub fails without MetalToolchain).
                try:
                    ver = subprocess.run(
                        [cand, "--version"],
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                        check=False,
                    )
                except (OSError, subprocess.SubprocessError):
                    continue
                if ver.returncode == 0:
                    return (tool, [cand])

        # Common Homebrew LLVM installation paths on Apple Silicon / Intel Macs.
        brew_cands = [
            "/opt/homebrew/opt/llvm/bin/llvm-dis",
            "/usr/local/opt/llvm/bin/llvm-dis",
            *sorted(glob.glob("/opt/homebrew/Cellar/llvm/*/bin/llvm-dis"), reverse=True),
            *sorted(glob.glob("/usr/local/Cellar/llvm/*/bin/llvm-dis"), reverse=True),
        ]
        for cand in brew_cands:
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return ("llvm-dis", [cand])

    for tool in ("metal-dis", "metal-objdump"):
        p = shutil.which(tool)
        if p:
            return (tool, [p])

    return None


def disassemble_air_bytes(
    blob: bytes,
    tool: tuple[str, list[str]],
    *,
    tmp_hint: Path | None = None,
) -> tuple[str | None, str | None]:
    """Disassemble raw AIR / LLVM bitcode bytes to textual LLVM IR."""
    kind, cmd_prefix = tool
    try:
        if kind in ("llvm-dis", "metal-dis"):
            cp = subprocess.run(
                [*cmd_prefix, "-", "-o", "-"],
                input=blob,
                capture_output=True,
                timeout=30.0,
                check=False,
            )
            if cp.returncode == 0 and cp.stdout:
                return cp.stdout.decode("utf-8", "replace"), None
            err = cp.stderr.decode("utf-8", "replace").strip()
            return None, err or f"{kind} exited with code {cp.returncode}"

        # metal-objdump requires a filesystem path.
        if tmp_hint is not None and tmp_hint.is_file():
            target = str(tmp_hint)
            cleanup = None
        else:
            import tempfile

            fd, target = tempfile.mkstemp(prefix="poly_air_", suffix=".air")
            os.close(fd)
            Path(target).write_bytes(blob)
            cleanup = target
        try:
            cp = subprocess.run(
                [*cmd_prefix, "--disassemble", target],
                capture_output=True,
                timeout=30.0,
                check=False,
            )
            if cp.returncode == 0 and cp.stdout:
                return cp.stdout.decode("utf-8", "replace"), None
            err = cp.stderr.decode("utf-8", "replace").strip()
            return None, err or f"metal-objdump exited with code {cp.returncode}"
        finally:
            if cleanup:
                try:
                    os.unlink(cleanup)
                except OSError:
                    pass
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)


def collect_input_files(paths: list[Path]) -> tuple[list[Path], list[str]]:
    """Resolve CLI --air files/directories into a sorted list of supported artifacts."""
    found: list[Path] = []
    errors: list[str] = []
    for p in paths:
        if not p.exists():
            errors.append(f"input path does not exist: {p}")
            continue
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in ALL_SUPPORTED_EXTS:
                    found.append(child)
        else:
            errors.append(f"unsupported input path: {p}")
    return found, errors


def load_exemptions_file(path: Path) -> dict[str, str]:
    """Load and validate an OWN exemptions JSON file."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"cannot read exemptions file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"exemptions file {path} must be a JSON object")
    table = raw.get("exemptions", raw) if isinstance(raw.get("exemptions"), dict) else raw
    if not isinstance(table, dict):
        raise ValueError(f"exemptions table in {path} must map kernel_name -> reason")
    out: dict[str, str] = {}
    for k, v in table.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"invalid kernel name in {path}: {k!r}")
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"missing non-empty reason for {k!r} in {path}")
        out[k.strip()] = v.strip()
    return out


def run_check(
    inputs: list[Path],
    *,
    exemptions: dict[str, str] | None = None,
    strict: bool = False,
    disassembler_hint: str | None = None,
) -> dict[str, Any]:
    """Run coherence checks across all input files and return a structured result dict."""
    own_map = dict(OWN if exemptions is None else exemptions)
    files, path_errors = collect_input_files(inputs)
    if path_errors:
        return {
            "ok": False,
            "exit_code": 2,
            "errors": path_errors,
            "kernels_checked": 0,
            "violations": [],
            "stale_exemptions": [],
            "exempted": [],
            "skipped_binary": [],
            "disassembly_errors": [],
            "reports": [],
        }

    if not files:
        return {
            "ok": not strict,
            "exit_code": 1 if strict else 0,
            "errors": ["no supported .ll/.air/.metallib/.mtlarc files found"] if strict else [],
            "kernels_checked": 0,
            "violations": [],
            "stale_exemptions": [],
            "exempted": [],
            "skipped_binary": [],
            "disassembly_errors": [],
            "reports": [],
        }

    if disassembler_hint is not None:
        explicit_tool = find_disassembler(disassembler_hint)
        if explicit_tool is None:
            return {
                "ok": False,
                "exit_code": 2,
                "errors": [
                    f"invalid --disassembler path (must be an existing executable file): {disassembler_hint}"
                ],
                "kernels_checked": 0,
                "violations": [],
                "stale_exemptions": [],
                "exempted": [],
                "skipped_binary": [],
                "disassembly_errors": [],
                "reports": [],
            }
    else:
        explicit_tool = None

    needs_disasm = any(f.suffix.lower() not in AIR_TEXT_EXTS for f in files)
    tool = explicit_tool if explicit_tool is not None else (find_disassembler(None) if needs_disasm else None)

    reports: list[KernelReport] = []
    skipped_binary: list[str] = []
    disasm_errors: list[str] = []

    for fp in files:
        ext = fp.suffix.lower()
        if ext in AIR_TEXT_EXTS:
            ir_text = fp.read_text(encoding="utf-8", errors="replace")
            reports.extend(
                analyze_llvm_ir(ir_text, source=str(fp), exemptions=own_map, strict=strict)
            )
            continue

        if tool is None:
            skipped_binary.append(str(fp))
            continue

        raw = fp.read_bytes()
        if ext in MTLB_CONTAINER_EXTS or (raw.find(b"MTLB") >= 0 and not raw.startswith((b"BC\xc0\xde", b"\xde\xc0\x17\x0b"))):
            blobs = extract_mtlb_bitcode_blobs(raw)
            if not blobs:
                disasm_errors.append(f"{fp}: no MTLB AIR bitcode entries found")
                continue
            for kname, blob in blobs:
                ir_text, err = disassemble_air_bytes(blob, tool)
                if ir_text is None:
                    disasm_errors.append(f"{fp}:{kname}: {err}")
                    continue
                reports.extend(
                    analyze_llvm_ir(
                        ir_text,
                        source=f"{fp}:{kname}",
                        exemptions=own_map,
                        strict=strict,
                    )
                )
        else:
            # Raw .air / .bc file (may also be plain text IR despite extension)
            if raw.lstrip().startswith((b";", b"target ", b"source_filename", b"define ")):
                ir_text = raw.decode("utf-8", "replace")
            else:
                ir_text, err = disassemble_air_bytes(raw, tool, tmp_hint=fp)
                if ir_text is None:
                    disasm_errors.append(f"{fp}: {err}")
                    continue
            reports.extend(
                analyze_llvm_ir(ir_text, source=str(fp), exemptions=own_map, strict=strict)
            )

    violations = [r for r in reports if r.hazards and not r.exempted]
    stale = [r for r in reports if r.stale_exemption]
    exempted = [r for r in reports if r.exempted]

    errors: list[str] = []
    if skipped_binary and strict:
        errors.append(
            f"--strict: no Metal AIR disassembler (llvm-dis / metal-dis / metal-objdump) found "
            f"for {len(skipped_binary)} binary file(s) on platform={sys.platform}"
        )
    if disasm_errors:
        errors.extend(disasm_errors)

    failed = bool(violations or stale or errors)
    return {
        "ok": not failed,
        "exit_code": 1 if failed else 0,
        "platform": sys.platform,
        "disassembler": tool[1][0] if tool else None,
        "strict": strict,
        "files_scanned": len(files),
        "kernels_checked": len(reports),
        "violations": [r.to_dict() for r in violations],
        "stale_exemptions": [r.to_dict() for r in stale],
        "exempted": [r.to_dict() for r in exempted],
        "skipped_binary": skipped_binary,
        "disassembly_errors": disasm_errors,
        "errors": errors,
        "reports": [r.to_dict() for r in reports],
    }


def format_human_report(res: dict[str, Any], *, verbose: bool = False) -> str:
    lines: list[str] = []
    status = "PASS" if res["ok"] else "FAIL"
    if res["ok"] and res.get("skipped_binary") and res["kernels_checked"] == 0:
        status = "SKIP"
    lines.append(
        f"check_metal_coherence: {status} | kernels={res['kernels_checked']} "
        f"violations={len(res['violations'])} stale_exemptions={len(res['stale_exemptions'])} "
        f"exempted={len(res['exempted'])}"
    )
    if res.get("skipped_binary"):
        lines.append(
            f"  [SKIP] {len(res['skipped_binary'])} binary artifact(s) skipped: "
            f"no llvm-dis / metal-dis / metal-objdump found (platform={res.get('platform')})"
        )
    for err in res.get("errors") or []:
        lines.append(f"  [ERROR] {err}")
    for r in res.get("violations") or []:
        for h in r["hazards"]:
            lines.append(f"  [FAIL] {r['kernel']} ({r['source']}): [{h['code']}] {h['message']}")
    for r in res.get("stale_exemptions") or []:
        lines.append(
            f"  [STALE_EXEMPTION] {r['kernel']} ({r['source']}): listed in OWN exemptions "
            f"({r['exemption_reason']!r}) but no longer triggers any hazard — remove it"
        )
    if verbose:
        for r in res.get("exempted") or []:
            codes = ",".join(h["code"] for h in r["hazards"])
            lines.append(
                f"  [EXEMPT] {r['kernel']} ({codes}): {r['exemption_reason']}"
            )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Check Metal AIR / LLVM IR kernels for cross-threadgroup device coherence hazards."
    )
    ap.add_argument(
        "--air",
        action="append",
        default=[],
        metavar="PATH",
        help="Path to an .air, .ll, .metallib, .mtlarc file or directory (repeatable).",
    )
    ap.add_argument(
        "--exemptions",
        type=Path,
        default=None,
        help="Optional JSON file overriding the built-in shrink-only OWN exemption table.",
    )
    ap.add_argument(
        "--disassembler",
        default=None,
        help="Explicit path to llvm-dis, metal-dis, or metal-objdump.",
    )
    ap.add_argument(
        "--list-exemptions",
        action="store_true",
        help="Print the shrink-only OWN exemption table and exit 0.",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Fail on missing disassembler for binary inputs and treat asymmetric coherent R/W as errors.",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    ap.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Also list active exempted kernels.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        own_map = load_exemptions_file(args.exemptions) if args.exemptions else dict(OWN)
    except ValueError as exc:
        if args.json:
            print(json.dumps({"ok": False, "exit_code": 2, "error": str(exc)}, indent=2))
        else:
            print(f"check_metal_coherence: usage error: {exc}", file=sys.stderr)
        return 2

    if args.list_exemptions:
        if args.json:
            print(json.dumps({"count": len(own_map), "exemptions": own_map}, indent=2, sort_keys=True))
        else:
            print(f"check_metal_coherence: OWN exemptions ({len(own_map)}):")
            for k, reason in sorted(own_map.items()):
                print(f"  {k}: {reason}")
        return 0

    if not args.air:
        msg = "missing required --air <file_or_dir> (or use --list-exemptions)"
        if args.json:
            print(json.dumps({"ok": False, "exit_code": 2, "error": msg}, indent=2))
        else:
            print(f"check_metal_coherence: usage error: {msg}", file=sys.stderr)
        return 2

    res = run_check(
        [Path(p) for p in args.air],
        exemptions=own_map,
        strict=bool(args.strict),
        disassembler_hint=args.disassembler,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_human_report(res, verbose=bool(args.verbose)))
    return int(res["exit_code"])


if __name__ == "__main__":
    sys.exit(main())

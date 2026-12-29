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
_DEFINE_RE = re.compile(
    r"^\s*define\s+(?P<linkage>(?:(?:internal|private|weak|weak_odr|linkonce|linkonce_odr|"
    r"external|dso_local|hidden|protected|fastcc|ccc|spir_kernel|kernel)\s+)*)"
    r"[^\n@]*?@(?P<name>\"[^\"]+\"|[-A-Za-z0-9_.$]+)\s*\((?P<params>[^)]*)\)"
)
_AIR_KERNEL_LIST_RE = re.compile(r"^\s*!air\.kernel\s*=\s*!\{([^}]*)\}", re.MULTILINE)
_MD_DEF_RE = re.compile(r"^\s*(!\d+)\s*=\s*!\{([^\n]*)\}", re.MULTILINE)
_FUNC_REF_RE = re.compile(r"@(?:\"([^\"]+)\"|([-A-Za-z0-9_.$]+))")
_CALL_TARGET_RE = re.compile(
    r"\b(?:tail\s+|musttail\s+|notail\s+)?call\b[^\n@]*?@(?:\"([^\"]+)\"|([-A-Za-z0-9_.$]+))\s*\((.*)\)"
)

# Device atomic / fence / barrier / coherent patterns.
_AIR_GLOBAL_ATOMIC_RE = re.compile(r"@(air\.atomic\.global\.[A-Za-z0-9_.]+)\s*\(")
_LLVM_ATOMIC_DEV_RE = re.compile(
    r"\b(atomicrmw|cmpxchg)\b[^\n]*(?:ptr\s+addrspace\(1\)|addrspace\(1\)\s*\*)"
)
_AIR_WG_BARRIER_RE = re.compile(r"@air\.wg\.barrier\s*\(\s*i32\s+(\d+)\s*,\s*i32\s+(\d+)\s*\)")
_AIR_MEM_BARRIER_RE = re.compile(r"@air\.mem\.barrier\s*\(\s*i32\s+(\d+)")
_AIR_ATOMIC_FENCE_RE = re.compile(
    r"@air\.atomic\.fence\s*\(\s*i32\s+(\d+)\s*,\s*i32\s+(\d+)\s*,\s*i32\s+(\d+)\s*\)"
)
_LLVM_FENCE_RE = re.compile(
    r"^\s*fence\s+(?:syncscope\(\"([^\"]+)\"\)\s+)?(acquire|release|acq_rel|seq_cst)\b"
)
_AIR_COHERENT_CALL_RE = re.compile(
    r"@(air\.(load|store)\.device_coherent\.[A-Za-z0-9_.]+)\s*\((.*)\)"
)
_LLVM_ATOMIC_LS_DEV_RE = re.compile(
    r"^\s*(?:%[^\s=]+\s*=\s*)?(load|store)\s+atomic\b[^\n]*(?:ptr\s+addrspace\(1\)|addrspace\(1\)\s*\*)"
)
_PLAIN_DEV_LOAD_RE = re.compile(
    r"^\s*(%[-A-Za-z0-9_.$]+)\s*=\s*load\s+(?!atomic\b)(?:volatile\s+)?[^,\n]+,\s*(?:ptr\s+addrspace\(1\)|[^,\n]*addrspace\(1\)\s*\*)\s*(%[-A-Za-z0-9_.$]+)"
)
_PLAIN_DEV_STORE_RE = re.compile(
    r"^\s*store\s+(?!atomic\b)(?:volatile\s+)?[^,\n]+,\s*(?:ptr\s+addrspace\(1\)|[^,\n]*addrspace\(1\)\s*\*)\s*(%[-A-Za-z0-9_.$]+)"
)

# SSA pointer lineage tracking for coherent-stripping cast / alias detection.
_GEP_ASSIGN_RE = re.compile(
    r"^\s*(%[-A-Za-z0-9_.$]+)\s*=\s*getelementptr\b[^,\n]*,\s*(?:ptr\s+addrspace\((\d+)\)|[^,\n]*addrspace\((\d+)\)\s*\*)\s*(%[-A-Za-z0-9_.$]+)(.*)"
)
_CAST_ASSIGN_RE = re.compile(
    r"^\s*(%[-A-Za-z0-9_.$]+)\s*=\s*(bitcast|addrspacecast|inttoptr|ptrtoint)\b[^\n]*?\s(%[-A-Za-z0-9_.$]+)\s+to\b"
)
_LOAD_DEV_PTR_FROM_CONST_RE = re.compile(
    r"^\s*(%[-A-Za-z0-9_.$]+)\s*=\s*load\s+(?:ptr\s+addrspace\(1\)|[^,\n]*addrspace\(1\)\s*\*),\s*(?:ptr\s+addrspace\(2\)|[^,\n]*addrspace\(2\)\s*\*)\s*(%[-A-Za-z0-9_.$]+)"
)
_SSA_VAR_RE = re.compile(r"%[-A-Za-z0-9_.$]+")
_STRUCT_GEP_FIELD_RE = re.compile(r",\s*i32\s+(\d+)\s*$")


def _extract_addrspace1_ptrs(args_str: str) -> list[str]:
    """Split a call argument list on top-level commas and extract addrspace(1) SSA pointers."""
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(args_str):
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                parts.append(args_str[start:i])
                start = len(args_str)
                break
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(args_str[start:i])
            start = i + 1
    if start < len(args_str):
        parts.append(args_str[start:])

    ptrs: list[str] = []
    for part in parts:
        if "addrspace(1)" not in part:
            continue
        matches = _SSA_VAR_RE.findall(part)
        if matches:
            ptrs.append(matches[-1])
    return ptrs


@dataclass
class FunctionIR:
    name: str
    linkage: str
    params: str
    lines: list[str] = field(default_factory=list)
    callees: set[str] = field(default_factory=set)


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
    brace_depth = 0

    for raw_line in ir_text.splitlines():
        line = _strip_ir_comment(raw_line)
        if cur is None:
            m = _DEFINE_RE.match(line)
            if m:
                name = _unquote(m.group("name"))
                cur = FunctionIR(
                    name=name,
                    linkage=m.group("linkage").strip(),
                    params=m.group("params").strip(),
                )
                brace_depth = line.count("{") - line.count("}")
                if brace_depth <= 0 and "{" in line:
                    funcs[name] = cur
                    order.append(name)
                    cur = None
            continue

        brace_depth += line.count("{") - line.count("}")
        cur.lines.append(line)
        for cm in _CALL_TARGET_RE.finditer(line):
            callee = cm.group(1) or cm.group(2)
            if callee:
                cur.callees.add(callee)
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


def _reachable_functions(funcs: dict[str, FunctionIR], entry: str) -> list[FunctionIR]:
    seen: set[str] = set()
    stack = [entry]
    out: list[FunctionIR] = []
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in funcs:
            continue
        seen.add(cur)
        fn = funcs[cur]
        out.append(fn)
        for callee in sorted(fn.callees):
            if callee in funcs and callee not in seen:
                stack.append(callee)
    return out


def _resolve_root(var: str, parents: dict[str, str]) -> str:
    cur = var
    visited: set[str] = set()
    while cur in parents and cur not in visited:
        visited.add(cur)
        cur = parents[cur]
    return cur


def _analyze_function_pointer_coherence(
    fn: FunctionIR,
) -> tuple[
    set[str],
    set[str],
    set[str],
    set[str],
    int,
    int,
    set[str],
    set[str],
    set[tuple[str, str]],
]:
    """Analyze a single LLVM/AIR function body for coherence signals and pointer roots."""
    dev_atomics: set[str] = set()
    dev_barriers: set[str] = set()
    dev_fences: set[str] = set()
    coh_ops: set[str] = set()
    raw_dev_loads = 0
    raw_dev_stores = 0

    parents: dict[str, str] = {}
    gep_const_field: dict[str, str] = {}
    cast_stripped_vars: dict[str, str] = {}
    coh_roots: set[str] = set()
    non_coh_roots: set[str] = set()
    cast_uses: set[tuple[str, str]] = set()

    # Track kernel parameter pointers directly (e.g., ptr addrspace(1) %buf)
    for pm in re.finditer(
        r"(?:ptr\s+addrspace\(1\)|[^,)]*addrspace\(1\)\s*\*)[^,)]*?(%[-A-Za-z0-9_.$]+)",
        fn.params,
    ):
        pname = pm.group(1)
        parents.setdefault(pname, f"param:{pname}")

    for line in fn.lines:
        # 1. Pointer derivation tracking (GEP, bitcast/addrspacecast, constant-struct field loads)
        m_gep = _GEP_ASSIGN_RE.match(line)
        if m_gep:
            dst = m_gep.group(1)
            aspace = m_gep.group(2) or m_gep.group(3)
            src = m_gep.group(4)
            tail = m_gep.group(5)
            if aspace == "2":
                mf = _STRUCT_GEP_FIELD_RE.search(tail.strip())
                if mf:
                    gep_const_field[dst] = f"arg_field:{src}:{mf.group(1)}"
            elif aspace == "1":
                parents[dst] = src
                if src in cast_stripped_vars:
                    cast_stripped_vars[dst] = cast_stripped_vars[src]

        m_ld_ptr = _LOAD_DEV_PTR_FROM_CONST_RE.match(line)
        if m_ld_ptr:
            dst, src_field_ptr = m_ld_ptr.group(1), m_ld_ptr.group(2)
            if src_field_ptr in gep_const_field:
                parents[dst] = gep_const_field[src_field_ptr]

        m_cast = _CAST_ASSIGN_RE.match(line)
        if m_cast:
            dst, op, src = m_cast.group(1), m_cast.group(2), m_cast.group(3)
            parents[dst] = src
            cast_stripped_vars[dst] = f"{op}({src}->{dst})"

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

        # 4. Device-scope memory fences
        for fm in _AIR_ATOMIC_FENCE_RE.finditer(line):
            mem_flags, order, scope = int(fm.group(1)), int(fm.group(2)), int(fm.group(3))
            if (mem_flags & 1) != 0 and scope >= 2:
                dev_fences.add(f"@air.atomic.fence(mem={mem_flags},order={order},scope={scope})")
        for mbm in _AIR_MEM_BARRIER_RE.finditer(line):
            mem_flags = int(mbm.group(1))
            if (mem_flags & 1) != 0:
                dev_fences.add(f"@air.mem.barrier(mem={mem_flags})")
        m_lf = _LLVM_FENCE_RE.match(line)
        if m_lf:
            ss = (m_lf.group(1) or "system").lower()
            order = m_lf.group(2)
            if ss not in ("singlethread", "workgroup", "threadgroup", "subgroup"):
                dev_fences.add(f"fence({ss},{order})")

        # 5. Coherent device memory operations
        for cm in _AIR_COHERENT_CALL_RE.finditer(line):
            coh_ops.add("@" + cm.group(1))
            for ptr_var in _extract_addrspace1_ptrs(cm.group(3)):
                coh_roots.add(_resolve_root(ptr_var, parents))
        m_als = _LLVM_ATOMIC_LS_DEV_RE.match(line)
        if m_als:
            coh_ops.add(f"{m_als.group(1)}_atomic")

        # 6. Plain non-coherent device loads and stores (addrspace(1))
        m_pl = _PLAIN_DEV_LOAD_RE.match(line)
        if m_pl:
            raw_dev_loads += 1
            ptr_var = m_pl.group(2)
            root = _resolve_root(ptr_var, parents)
            non_coh_roots.add(root)
            if ptr_var in cast_stripped_vars:
                cast_uses.add((root, f"non-coherent load via {cast_stripped_vars[ptr_var]}"))

        m_ps = _PLAIN_DEV_STORE_RE.match(line)
        if m_ps:
            raw_dev_stores += 1
            ptr_var = m_ps.group(1)
            root = _resolve_root(ptr_var, parents)
            non_coh_roots.add(root)
            if ptr_var in cast_stripped_vars:
                cast_uses.add((root, f"non-coherent store via {cast_stripped_vars[ptr_var]}"))

    return (
        dev_atomics,
        dev_barriers,
        dev_fences,
        coh_ops,
        raw_dev_loads,
        raw_dev_stores,
        coh_roots,
        non_coh_roots,
        cast_uses,
    )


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
        reachable = _reachable_functions(funcs, kname)
        dev_atomics: set[str] = set()
        dev_barriers: set[str] = set()
        dev_fences: set[str] = set()
        coh_ops: set[str] = set()
        raw_loads = 0
        raw_stores = 0
        coh_roots: set[str] = set()
        non_coh_roots: set[str] = set()
        cast_uses: set[tuple[str, str]] = set()

        for fn in reachable:
            da, db, df, co, rl, rs, cr, ncr, cu = _analyze_function_pointer_coherence(fn)
            dev_atomics.update(da)
            dev_barriers.update(db)
            dev_fences.update(df)
            coh_ops.update(co)
            raw_loads += rl
            raw_stores += rs
            coh_roots.update(cr)
            non_coh_roots.update(ncr)
            cast_uses.update(cu)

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
    if hint:
        if os.access(hint, os.X_OK):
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

    needs_disasm = any(f.suffix.lower() not in AIR_TEXT_EXTS for f in files)
    tool = find_disassembler(disassembler_hint) if needs_disasm else None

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

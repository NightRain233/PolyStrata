#!/usr/bin/env python3
"""Fast static pre-PR architecture & code-health redline gate for PolyStrata.

Pure Python 3 standard library only; runs in under ~1 second on a normal laptop
with zero GPU or build requirements.  Enforces the balanced PolyStrata
architecture governance checklist:

  1. 0-Byte Diff on the Strata project's core (--base <ref>):
     Blocks edits under engine/src/ (outside engine/src/poly/), engine/include/,
     upstream engine/cmake/ (outside strata_poly*.cmake and poly_*.cmake), and
     upstream core paths in engine/metal/ and engine/sycl/.
  2. Dual-Track File Size Ratchet:
     - Monolith non-increase caps on the Top-6 poly/serve files (with explicit
       shrink-only baseline allowlist for pre-existing over-cap files).
     - Hard 2,500 LOC cap on newly added source files under engine/*/poly/ or
       terminal/serve/ (--base <ref>), with zero blanket cut on existing files.
  3. Monotonic Raw getenv() Ratchet:
     - Production raw getenv() / std::getenv() total <= 210.
     - Diff (--base <ref>) may not introduce new raw getenv() calls outside
       central topology files (hw_topo.cpp, cuda_hw_topo.{hpp,cpp}).
  4. Heavy Header Guard in Shared engine/src/poly/*.{hpp,cuh}:
     Blocks new #include <chrono>, <regex>, <filesystem>, <iostream>, or
     nvtx3/* in shared headers (with exact shrink-only baseline allowlist).
  5. Scattered Chip Magic & Regression Hygiene:
     - Blocks new hardcoded chip/GPU-name/VRAM-tier branches outside central
       topology files (--base <ref>).
     - Blocks global MTLResidencySet queue add-all regressions and ad-hoc
       residency sets inside engine/metal/src/poly/.
     - Verifies by-path tools/*.py scripts invoked by terminal/setup.py,
       strata_cli, or strata_control are covered by tools/packaging/package_terminal.py.
     - Enforces monotonic cap on settings-register.json poly_only switches (<= 785).
     - Blocks re-enabling banned non-deterministic / non-F0-measurable tier-default-ON
       toggles without an explicit signed-off exemption tag.
  6. Optional .cu.o ELF .text Size Check (--cu-obj-dir <dir>):
     Scans compiled .cu.o objects via pure-Python ELF section headers (with
     size/readelf fallback) and warns (> 8 MiB) / fails (> 16 MiB) on template
     code-size explosion.

Usage:
  python3 tools/check_poly_arch.py --base origin/main
  python3 tools/check_poly_arch.py --base origin/main --cu-obj-dir build/engine --json

Exit codes:
  0 = all enabled checks passed
  1 = one or more redline checks failed
  2 = invalid CLI usage or unreadable input path
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from typing import Any

# ---- Check 2: Dual-Track File Size Ratchet ----
TOP6_FILE_CAPS: dict[str, int] = {
    "engine/src/poly/engine.cpp": 34500,
    "engine/src/poly/qwen4.cpp": 26500,
    "terminal/serve/server.py": 20200,
    "engine/src/poly/qwen4.cu": 16500,
    "engine/src/poly/main.cpp": 12000,
    "engine/metal/src/poly/qwen4.metal": 13154,
}
# Shrink-only baseline allowlist for pre-existing over-cap monoliths.
# Current baseline passes, any increase above baseline or --base LOC fails,
# and once LOC drops <= target cap the entry should be deleted.
TOP6_BASELINE_ALLOWLIST: dict[str, int] = {
    "engine/metal/src/poly/qwen4.metal": 13356,
}
NEW_FILE_MAX_LOC = 2500

POLY_PREFIXES: tuple[str, ...] = (
    "engine/src/poly/",
    "engine/metal/src/poly/",
    "engine/metal/include/strata/poly/",
    "engine/sycl/src/poly/",
)
NEW_FILE_SCAN_PREFIXES: tuple[str, ...] = (*POLY_PREFIXES, "terminal/serve/")
CODE_EXTS: frozenset[str] = frozenset(
    {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".metal", ".mm", ".m"}
)
NEW_FILE_EXTS: frozenset[str] = frozenset(
    {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".metal", ".mm", ".py"}
)

# ---- Check 3: Monotonic Raw getenv() Ratchet ----
RAW_GETENV_CAP = 210
CENTRAL_GETENV_FILES: frozenset[str] = frozenset(
    {
        "engine/metal/src/poly/hw_topo.cpp",
        "engine/src/poly/cuda_hw_topo.hpp",
        "engine/src/poly/cuda_hw_topo.cpp",
    }
)

# ---- Check 4: Heavy Header Guard in Shared engine/src/poly/*.{hpp,cuh} ----
HEAVY_HEADER_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("engine/src/poly/cold_lut_cache.hpp", "filesystem"),
        ("engine/src/poly/conv_disk_writer.hpp", "chrono"),
        ("engine/src/poly/conv_disk_writer.hpp", "filesystem"),
        ("engine/src/poly/conversation_disk_store.hpp", "chrono"),
        ("engine/src/poly/conversations.hpp", "chrono"),
        ("engine/src/poly/conversations.hpp", "filesystem"),
        ("engine/src/poly/inkling2_bell_test.hpp", "chrono"),
        ("engine/src/poly/phase_prof.hpp", "chrono"),
        ("engine/src/poly/phase_prof.hpp", "filesystem"),
        ("engine/src/poly/qwen4_loop.hpp", "filesystem"),
        ("engine/src/poly/regression_fixture.hpp", "filesystem"),
        ("engine/src/poly/runtime.hpp", "chrono"),
        ("engine/src/poly/shared_prefix_writer.hpp", "chrono"),
        ("engine/src/poly/shared_prefix_writer.hpp", "filesystem"),
        ("engine/src/poly/split_dflash2.hpp", "filesystem"),
        ("engine/src/poly/wddm_runtime_floor.hpp", "chrono"),
    }
)

# ---- Check 5: Scattered Chip Magic, Residency, Bundled Scripts & Switch Cap ----
CENTRAL_TOPO_FILES: frozenset[str] = frozenset(
    {
        "engine/metal/src/poly/hw_topo.cpp",
        "engine/metal/src/poly/hw_topo.hpp",
        "engine/src/poly/cuda_hw_topo.hpp",
        "engine/src/poly/cuda_hw_topo.cpp",
        "engine/src/poly/vram_physical.hpp",
        "engine/src/poly/vram_physical.cpp",
    }
)
# Includes pre-#1483 opt-in switches (+2 from #1495/#1498 and +6 Metal switches from
# #1482/#1490/#1497: HEAD_Q6K_N16, DENSE_A10_PRO_TAIL, GDN_A10_NAX_F32, GR_A10_SK2_4SG,
# DF2_PLANAR_Q8_K8, MOE_N16_ADAPTIVE), plus Muse-Glimmer-1.5-30B model family onboarding
# (+10 core opt-in/rollback switches; 39 sub-knobs folded into central topo + C++ test hooks;
# 9 dead/ablation switches pruned), plus +1 Turing sm_75 opt-in switch from #1494 (STRATA_POLY_FDEC_SM75),
# plus +1 opt-in native Metal 4 command backend switch (STRATA_METAL_MTL4).
POLY_ONLY_SWITCHES_CAP = 785
POLY_RESIDENCY_ALLOWLIST: frozenset[str] = frozenset(
    {
        "engine/metal/src/poly/mtl4_backend.mm",
    }
)
# Known non-deterministic / non-F0-measurable tier-default toggles that must remain OFF by default
# unless explicitly signed off via same-line `// arch-guard-exempt(default-toggle): <evidence>`.
BANNED_TIER_DEFAULT_ON_TOGGLES: tuple[tuple[str, str, str], ...] = (
    (
        "engine/metal/src/poly/hw_topo.cpp",
        "moe_gu_f16_k256",
        "causes T=0 non-determinism and sampled accuracy degradation on M5 Ultra",
    ),
    (
        "engine/metal/src/poly/hw_topo.hpp",
        "moe_gu_f16_k256",
        "causes T=0 non-determinism and sampled accuracy degradation on M5 Ultra",
    ),
    (
        "engine/src/poly/cuda_hw_topo.hpp",
        "solo_leviathan_dcut",
        "causes non-F0-measurable TVD distortion on SM120 96G",
    ),
)
# Per-model / base virtual default methods that must strictly return false/0 unless explicitly exempted.
BANNED_DEFAULT_FALSE_METHODS: tuple[tuple[str, str, str], ...] = (
    (
        "engine/src/poly/muse_glimmer.cpp",
        "default_solo_leviathan_dcut",
        "causes non-F0-measurable TVD distortion on SM120 96G and Apple10",
    ),
    (
        "engine/src/poly/engine.hpp",
        "default_solo_leviathan_dcut",
        "causes non-F0-measurable TVD distortion on SM120 96G and Apple10",
    ),
)
_DEFAULT_TOGGLE_EXEMPT_RE = re.compile(r"//\s*arch-guard-exempt\(default-toggle\):\s*\S+")
_ENV_OVERRIDE_LINE_RE = re.compile(
    r"\b(?:std::)?getenv\s*\(|\bparse_optional_bool_env\s*\(|\benv_flag\w*\s*\("
)
_STRICT_FALSE_LITERALS: frozenset[str] = frozenset({"false", "0"})

# ---- Check 6: .cu.o ELF .text Size Thresholds ----
DEFAULT_CU_TEXT_WARN_MIB = 8.0
DEFAULT_CU_TEXT_FAIL_MIB = 16.0

# Compiled regexes
# Match double-quoted and single-quoted string literals first so tokens like "models/*.gguf"
# or "http://..." are preserved intact instead of triggering comment stripping.
_COMMENT_OR_STRING_RE = re.compile(
    r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/',
    re.DOTALL,
)
_RAW_GETENV_RE = re.compile(r"\b(?:std::)?getenv\s*\(")
_RAW_GETENV_LITERAL_RE = re.compile(r'\b(?:std::)?getenv\s*\(\s*"([^"]+)"')
_HEAVY_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"](chrono|regex|filesystem|iostream|nvtx3/[^>"]+)[>"]',
    re.MULTILINE,
)

# Scattered chip / GPU-name / VRAM-tier heuristic patterns (applied to comment-stripped diffs)
_CHIP_MAGIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hardcoded_gpu_marketing_name",
        re.compile(
            r'"[^"\n]*(?:Apple\s+M[1-9]|M[1-9]\s+(?:Pro|Max|Ultra)|RTX\s*(?:PRO\s*)?\d{4}|'
            r'DGX\s*Spark|GB10|H100|H200|B200|A100|RX\s*\d{4})[^"\n]*"'
        ),
    ),
    (
        "scattered_agx_iokit_probe",
        re.compile(r'\bIOServiceMatching\s*\(\s*"AGXAccelerator"'),
    ),
    (
        "scattered_gpu_name_branch",
        re.compile(
            r"\b(?:strstr|strcasestr|strcmp|strncmp)\s*\([^;\n]*\b(?:device_name|dev_name|prop\.name)\b"
            r"|\b(?:device_name|dev_name)\s*\.\s*find\s*\("
        ),
    ),
    (
        "scattered_vram_or_core_tier_branch",
        # Exclude routine validity/non-zero guards (> 0, <= 0, == 0, != 0, >= 1, <= 1);
        # flag actual capacity / core-count hardware-tier magic thresholds (>= 2, hex, GiB shifts).
        re.compile(
            r"\b(?:total_vram_bytes|totalGlobalMem|recommendedMaxWorkingSetSize|"
            r"host_ram_bytes|gpu_cores|sm_count)\b\s*(?:<=|>=|<|>|==)\s*\(?\s*"
            r"(?:0[xX][0-9a-fA-F]+|[2-9]\d*|1\d+|1[uUlL]*\s*(?:<<|\*))"
        ),
    ),
)

_GLOBAL_QUEUE_RESIDENCY_RE = re.compile(
    r"(?:->|\.)\s*addResidencySets?\s*\(|\baddResidencySets?\s*:"
)
_POLY_RESIDENCY_RE = re.compile(
    r"\b(?:newResidencySet|MTLResidencySetDescriptor|addResidencySet|addAllocations?)\b"
)


def _strip_cpp_comments(text: str) -> str:
    return _COMMENT_OR_STRING_RE.sub(
        lambda m: m.group(0) if m.group(0)[0] in ('"', "'") else " ",
        text,
    )


def _strip_cpp_comments_keep_lines(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok[0] in ('"', "'"):
            return tok
        nl = tok.count("\n")
        return "\n" * nl if nl else " "

    return _COMMENT_OR_STRING_RE.sub(_repl, text)


def _find_matching_brace(code_text: str, open_idx: int) -> int:
    """Return index of '}' matching code_text[open_idx] == '{', skipping string/char literals."""
    depth = 0
    i = open_idx
    n = len(code_text)
    while i < n:
        ch = code_text[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if code_text[i] == "\\":
                    i += 2
                    continue
                if code_text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _check_banned_tier_default_toggles(repo_root: Path) -> list[str]:
    violations: list[str] = []
    for rel, field, reason in BANNED_TIER_DEFAULT_ON_TOGGLES:
        fp = repo_root / rel
        if not fp.is_file():
            continue
        raw_text = fp.read_text(encoding="utf-8", errors="replace")
        if field not in raw_text:
            continue
        raw_lines = raw_text.splitlines()
        code_text = _strip_cpp_comments_keep_lines(raw_text)
        code_lines = code_text.splitlines()
        pat = re.compile(
            rf"\b(?:[A-Za-z_]\w*(?:\.|->))?{re.escape(field)}\s*"
            rf"(?:(?P<op>(?:\||\^|&)?(?<![=!<>])=(?!=))\s*(?P<rhs>[^;{{}}]+)|"
            rf"\{{(?P<brace_rhs>[^;{{}}]+)\}})"
        )
        for m in pat.finditer(code_text):
            raw_rhs = m.group("rhs") if m.group("rhs") is not None else m.group("brace_rhs")
            rhs_norm = (raw_rhs or "").strip()
            if rhs_norm in _STRICT_FALSE_LITERALS:
                continue
            start_line = code_text.count("\n", 0, m.start()) + 1
            end_line = code_text.count("\n", 0, m.end()) + 1
            span_raw = raw_lines[start_line - 1 : end_line]
            if any(_DEFAULT_TOGGLE_EXEMPT_RE.search(ln) for ln in span_raw):
                continue
            span_code = "\n".join(code_lines[start_line - 1 : end_line])
            if _ENV_OVERRIDE_LINE_RE.search(span_code):
                continue
            op = m.group("op") or "{}"
            violations.append(
                f"banned non-false default toggle `{field} {op} {rhs_norm}` at {rel}:{start_line} ({reason}); "
                f"keep default strictly false/0 (opt-in env override remains supported) or add "
                f"`// arch-guard-exempt(default-toggle): <evidence>` with verified determinism and quality parity evidence"
            )

    for rel, method, reason in BANNED_DEFAULT_FALSE_METHODS:
        fp = repo_root / rel
        if not fp.is_file():
            continue
        raw_text = fp.read_text(encoding="utf-8", errors="replace")
        if method not in raw_text:
            continue
        raw_lines = raw_text.splitlines()
        code_text = _strip_cpp_comments_keep_lines(raw_text)
        sig_pat = re.compile(
            rf"\b(?:[A-Za-z_]\w*::)?{re.escape(method)}\s*\([^;{{}}]*\)[^{{;]*\{{"
        )
        for sm in sig_pat.finditer(code_text):
            open_idx = sm.end() - 1
            close_idx = _find_matching_brace(code_text, open_idx)
            if close_idx < 0:
                continue
            body_start = open_idx + 1
            body = code_text[body_start:close_idx]
            ret_matches = list(re.finditer(r"\breturn\b(?P<expr>[^;{}]*);", body))
            if not ret_matches:
                sig_line = code_text.count("\n", 0, sm.start()) + 1
                if not _DEFAULT_TOGGLE_EXEMPT_RE.search(raw_lines[sig_line - 1]):
                    violations.append(
                        f"banned default-toggle method `{method}()` has no literal `return false;` at "
                        f"{rel}:{sig_line} ({reason}); return strictly false/0 or add "
                        f"`// arch-guard-exempt(default-toggle): <evidence>` with verified determinism and quality parity evidence"
                    )
                continue
            for rm in ret_matches:
                expr_norm = rm.group("expr").strip()
                if expr_norm in _STRICT_FALSE_LITERALS:
                    continue
                abs_start = body_start + rm.start()
                abs_end = body_start + rm.end()
                start_line = code_text.count("\n", 0, abs_start) + 1
                end_line = code_text.count("\n", 0, abs_end) + 1
                span_raw = raw_lines[start_line - 1 : end_line]
                if any(_DEFAULT_TOGGLE_EXEMPT_RE.search(ln) for ln in span_raw):
                    continue
                violations.append(
                    f"banned non-false default return `return {expr_norm};` in `{method}()` at "
                    f"{rel}:{start_line} ({reason}); keep return strictly false/0 or add "
                    f"`// arch-guard-exempt(default-toggle): <evidence>` with verified determinism and quality parity evidence"
                )
    return violations


def _count_loc(text: str) -> int:
    return len(text.splitlines())


def _is_excluded_test_or_vendor(rel: str) -> bool:
    low = rel.replace("\\", "/").lower()
    bn = Path(low).name
    if any(tok in low for tok in ("/poly_tests/", "/tests/", "/third_party/", "/vendor/")):
        return True
    if bn.startswith("test_"):
        return True
    return bn.endswith(
        (
            "_test.cpp",
            "_test.hpp",
            "_test.cu",
            "_test.cuh",
            "_test.c",
            "_bench.cpp",
            "_bench.cu",
            "_parity.cpp",
            "_parity.cu",
        )
    )


def _is_vendor_path(rel: str) -> bool:
    low = rel.replace("\\", "/").lower()
    return "/third_party/" in low or "/vendor/" in low


def _git_run(repo_root: Path, args: list[str], *, timeout: float = 30.0) -> tuple[int, str, str]:
    try:
        cp = subprocess.run(
            ["git", "-c", "core.quotepath=false", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return cp.returncode, cp.stdout, cp.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", str(exc)


def resolve_diff_base(repo_root: Path, base_ref: str) -> tuple[str | None, bool, str | None]:
    """Resolve effective diff base using git merge-base(base_ref, HEAD) with fallback to base_ref.

    Returns (resolved_ref, used_fallback, error_message).
    """
    rc_mb, out_mb, _ = _git_run(repo_root, ["merge-base", base_ref, "HEAD"])
    if rc_mb == 0 and out_mb.strip():
        return out_mb.strip(), False, None
    rc_v, _, err_v = _git_run(repo_root, ["rev-parse", "--verify", "--quiet", base_ref])
    if rc_v != 0:
        return (
            None,
            False,
            f"git ref {base_ref!r} could not be resolved: {err_v.strip() or 'unknown ref'}",
        )
    return base_ref, True, None


def get_changed_files(repo_root: Path, diff_base: str) -> tuple[list[str], list[str]]:
    """Return (all_changed_files, newly_added_files) relative to diff_base including worktree."""
    rc_ns, out_ns, err_ns = _git_run(
        repo_root,
        ["diff", "--name-status", "--no-renames", diff_base, "--", "engine", "terminal", "tools"],
    )
    if rc_ns != 0:
        raise RuntimeError(f"git diff --name-status {diff_base} failed: {err_ns.strip()}")
    rc_unt, out_unt, _ = _git_run(
        repo_root,
        ["ls-files", "--others", "--exclude-standard", "--", "engine", "terminal", "tools"],
    )
    untracked = [l.strip() for l in out_unt.splitlines() if l.strip()] if rc_unt == 0 else []

    changed_set: set[str] = set(untracked)
    added_set: set[str] = set(untracked)
    for line in out_ns.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        status, path = parts[0].strip(), parts[1].strip()
        if not path:
            continue
        changed_set.add(path)
        if status.startswith("A"):
            added_set.add(path)
    return sorted(changed_set), sorted(added_set)


def _git_show_text(repo_root: Path, ref: str, rel_path: str) -> str | None:
    rc, out, _ = _git_run(repo_root, ["show", f"{ref}:{rel_path}"])
    return out if rc == 0 else None


# ---- Check 1: 0-Byte Diff on the Strata project's core ----
def is_upstream_strata_core_path(rel: str) -> bool:
    """Return True if `rel` belongs to the Strata project's core (must remain 0-byte diff)."""
    norm = rel.replace("\\", "/").lstrip("./")
    if norm.startswith("engine/src/") and not norm.startswith("engine/src/poly/"):
        return True
    if norm.startswith("engine/include/"):
        return True
    if norm.startswith("engine/cmake/"):
        name = Path(norm).name
        is_poly_cmake = (
            norm.count("/") == 2
            and name.endswith(".cmake")
            and (name.startswith("strata_poly") or name.startswith("poly_"))
        )
        if not is_poly_cmake:
            return True
    if norm.startswith("engine/metal/"):
        # Upstream read-only Metal trees & runtime files (mac-kern / mac-design engine core):
        if norm.startswith(
            (
                "engine/metal/kernels/",
                "engine/metal/tests/",
                "engine/metal/include/metal_compat/",
                "engine/metal/src/engine/",
                "engine/metal/src/q36/",
            )
        ):
            return True
        # Direct files under engine/metal/src/ (mtl_rt.*, gguf_lite.*, ref_quant.*, moe_tiles.h, resource_path.h)
        if norm.startswith("engine/metal/src/") and norm.count("/") == 3:
            return True
    if norm.startswith("engine/sycl/"):
        # Only PolyStrata's own SYCL paths are editable under engine/sycl/.
        is_poly_sycl = (
            norm.startswith(
                (
                    "engine/sycl/src/poly/",
                    "engine/sycl/poly_tests/",
                    "engine/sycl/include/poly_compat/",
                )
            )
            or norm == "engine/sycl/tools/gen_poly_unported.py"
            or (
                norm.startswith("engine/sycl/cmake/")
                and norm.count("/") == 3
                and Path(norm).name.startswith("strata_poly")
                and norm.endswith(".cmake")
            )
        )
        if not is_poly_sycl:
            return True
    return False


def check_upstream_core_diff(changed_files: list[str] | None) -> dict[str, Any]:
    if changed_files is None:
        return {
            "name": "upstream_strata_core_diff",
            "status": "SKIPPED",
            "checked_files": 0,
            "violations": [],
            "errors": [],
        }
    bad = [p for p in changed_files if is_upstream_strata_core_path(p)]
    errors = [
        f"file in the Strata project's core modified (0-byte diff invariant violated): {p}"
        for p in bad
    ]
    return {
        "name": "upstream_strata_core_diff",
        "status": "FAIL" if errors else "PASS",
        "checked_files": len(changed_files),
        "violations": bad,
        "errors": errors,
    }


# ---- Check 2: Dual-Track File Size Ratchet ----
def check_file_size_ratchet(
    repo_root: Path,
    *,
    diff_base: str | None = None,
    added_files: list[str] | None = None,
    strict_caps: bool = False,
    strict_allowlist: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    top6_loc: dict[str, int] = {}
    new_files_checked: dict[str, int] = {}

    for rel, target_cap in TOP6_FILE_CAPS.items():
        fp = repo_root / rel
        if not fp.is_file():
            continue
        loc = _count_loc(fp.read_text(encoding="utf-8", errors="replace"))
        top6_loc[rel] = loc
        allow_cap = TOP6_BASELINE_ALLOWLIST.get(rel)
        effective_cap = target_cap if (strict_caps or allow_cap is None) else allow_cap

        if loc > effective_cap:
            errors.append(
                f"Top-6 cap exceeded: {rel} has {loc} LOC (> cap {effective_cap}, +{loc - effective_cap})"
            )
        elif allow_cap is not None:
            if loc <= target_cap:
                msg = (
                    f"shrink-only allowlist entry {rel} is now {loc} <= target {target_cap}; "
                    f"remove it from TOP6_BASELINE_ALLOWLIST"
                )
                if strict_allowlist:
                    errors.append(msg)
                else:
                    warnings.append(msg)
            else:
                if diff_base is not None:
                    base_txt = _git_show_text(repo_root, diff_base, rel)
                    if base_txt is not None:
                        base_loc = _count_loc(base_txt)
                        if loc > base_loc:
                            errors.append(
                                f"over-cap Top-6 file grew: {rel} {base_loc} -> {loc} LOC "
                                f"(+{loc - base_loc}; target cap is {target_cap})"
                            )
                warnings.append(
                    f"Top-6 over-cap baseline allowlist active: {rel} is {loc} LOC "
                    f"(target cap {target_cap}, +{loc - target_cap}; growth forbidden)"
                )

    if added_files:
        for rel in added_files:
            norm = rel.replace("\\", "/")
            if not norm.startswith(NEW_FILE_SCAN_PREFIXES) or _is_vendor_path(norm):
                continue
            if Path(norm).suffix.lower() not in NEW_FILE_EXTS:
                continue
            fp = repo_root / norm
            if not fp.is_file():
                continue
            loc = _count_loc(fp.read_text(encoding="utf-8", errors="replace"))
            new_files_checked[norm] = loc
            if loc > NEW_FILE_MAX_LOC:
                errors.append(
                    f"new source file exceeds {NEW_FILE_MAX_LOC} LOC cap: {norm} has {loc} LOC"
                )

    return {
        "name": "dual_track_file_size_ratchet",
        "status": "FAIL" if errors else "PASS",
        "top6_loc": top6_loc,
        "new_files_checked": new_files_checked,
        "warnings": warnings,
        "errors": errors,
    }


# ---- Check 3: Monotonic Raw getenv() Ratchet ----
def _scan_prod_raw_getenv(repo_root: Path) -> tuple[int, dict[str, int]]:
    total = 0
    per_file: dict[str, int] = {}
    for pref in POLY_PREFIXES:
        base_dir = repo_root / pref
        if not base_dir.is_dir():
            continue
        for fp in sorted(base_dir.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in CODE_EXTS:
                continue
            rel = fp.relative_to(repo_root).as_posix()
            if _is_excluded_test_or_vendor(rel):
                continue
            text = fp.read_text(encoding="utf-8", errors="replace")
            if "getenv" not in text:
                continue
            stripped = _strip_cpp_comments(text)
            cnt = len(_RAW_GETENV_RE.findall(stripped))
            if cnt:
                per_file[rel] = cnt
                total += cnt
    return total, per_file


def check_raw_getenv_ratchet(
    repo_root: Path,
    *,
    diff_base: str | None = None,
    changed_files: list[str] | None = None,
    cap: int = RAW_GETENV_CAP,
) -> dict[str, Any]:
    total, per_file = _scan_prod_raw_getenv(repo_root)
    errors: list[str] = []
    if total > cap:
        errors.append(
            f"production raw getenv() count={total} exceeds monotonic cap {cap} (+{total - cap})"
        )

    diff_violations: list[str] = []
    if diff_base is not None and changed_files:
        for rel in changed_files:
            norm = rel.replace("\\", "/")
            if not norm.startswith(POLY_PREFIXES) or norm in CENTRAL_GETENV_FILES:
                continue
            if Path(norm).suffix.lower() not in CODE_EXTS or _is_excluded_test_or_vendor(norm):
                continue
            fp = repo_root / norm
            if not fp.is_file():
                continue
            cur_stripped = _strip_cpp_comments(fp.read_text(encoding="utf-8", errors="replace"))
            base_raw = _git_show_text(repo_root, diff_base, norm)
            base_stripped = _strip_cpp_comments(base_raw) if base_raw is not None else ""

            cur_cnt = len(_RAW_GETENV_RE.findall(cur_stripped))
            base_cnt = len(_RAW_GETENV_RE.findall(base_stripped))
            cur_lits = Counter(_RAW_GETENV_LITERAL_RE.findall(cur_stripped))
            base_lits = Counter(_RAW_GETENV_LITERAL_RE.findall(base_stripped))
            new_lits = sorted(k for k, v in cur_lits.items() if v > base_lits.get(k, 0))

            if cur_cnt > base_cnt:
                msg = (
                    f"new raw getenv() outside central topo in {norm}: "
                    f"{base_cnt} -> {cur_cnt} (+{cur_cnt - base_cnt}; use engine/src/poly/poly_env.hpp)"
                )
                if new_lits:
                    msg += f" [vars: {', '.join(new_lits)}]"
                diff_violations.append(msg)
                errors.append(msg)
            elif new_lits:
                msg = (
                    f"new raw getenv() variable(s) introduced outside central topo in {norm}: "
                    f"{', '.join(new_lits)} (use engine/src/poly/poly_env.hpp)"
                )
                diff_violations.append(msg)
                errors.append(msg)

    return {
        "name": "raw_getenv_ratchet",
        "status": "FAIL" if errors else "PASS",
        "total_prod": total,
        "cap": cap,
        "files_with_getenv": len(per_file),
        "diff_violations": diff_violations,
        "errors": errors,
    }


# ---- Check 4: Heavy Header Guard in Shared .hpp/.cuh ----
def _canonical_heavy_header(raw_inc: str) -> str:
    return "nvtx3/" if raw_inc.startswith("nvtx3/") else raw_inc


def check_heavy_headers(
    repo_root: Path,
    *,
    strict_allowlist: bool = False,
) -> dict[str, Any]:
    poly_dir = repo_root / "engine" / "src" / "poly"
    errors: list[str] = []
    warnings: list[str] = []
    found_pairs: set[tuple[str, str]] = set()
    scanned = 0

    if poly_dir.is_dir():
        for ext in ("*.hpp", "*.cuh"):
            for fp in sorted(poly_dir.rglob(ext)):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(repo_root).as_posix()
                if _is_vendor_path(rel):
                    continue
                scanned += 1
                text = fp.read_text(encoding="utf-8", errors="replace")
                if not any(tok in text for tok in ("chrono", "regex", "filesystem", "iostream", "nvtx3")):
                    continue
                stripped = _strip_cpp_comments(text)
                for m in _HEAVY_INCLUDE_RE.finditer(stripped):
                    hdr = _canonical_heavy_header(m.group(1))
                    pair = (rel, hdr)
                    found_pairs.add(pair)
                    if pair not in HEAVY_HEADER_ALLOWLIST:
                        errors.append(
                            f"forbidden heavy header <{m.group(1)}> in shared header {rel} "
                            f"(move to a .cpp translation unit to protect nvcc compile speed)"
                        )

    stale = sorted(HEAVY_HEADER_ALLOWLIST - found_pairs)
    # Only report stale allowlist entries when scanning a real PolyStrata tree
    # that actually contains engine/src/poly headers.
    if scanned > 0 and stale:
        for rel, hdr in stale:
            msg = (
                f"shrink-only HEAVY_HEADER_ALLOWLIST entry no longer present: "
                f"({rel}, {hdr}) — remove it"
            )
            if strict_allowlist:
                errors.append(msg)
            else:
                warnings.append(msg)

    return {
        "name": "heavy_header_guard",
        "status": "FAIL" if errors else "PASS",
        "headers_scanned": scanned,
        "allowlisted_hits": len(found_pairs & HEAVY_HEADER_ALLOWLIST),
        "stale_allowlist": [f"{r}:{h}" for r, h in stale] if scanned > 0 else [],
        "warnings": warnings,
        "errors": errors,
    }


# ---- Check 5: Scattered Chip Magic & Regression Hygiene ----
def _flatten_ast_div(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _flatten_ast_div(node.left) + _flatten_ast_div(node.right)
    if isinstance(node, ast.Call):
        fn = node.func
        is_path = (isinstance(fn, ast.Name) and fn.id == "Path") or (
            isinstance(fn, ast.Attribute) and fn.attr == "Path"
        )
        if is_path and node.args:
            return list(node.args)
    return [node]


def _ast_imported_top_modules(tree: ast.AST) -> list[str]:
    """Extract top-level imported module names via AST (matching package_terminal.py)."""
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                tok = alias.name.split(".")[0]
                if tok:
                    mods.append(tok)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            tok = node.module.split(".")[0]
            if tok:
                mods.append(tok)
    return mods


def _extract_package_terminal_lists(pkg_path: Path) -> dict[str, tuple[str, ...]]:
    tree = ast.parse(pkg_path.read_text(encoding="utf-8-sig"))
    want = {"TOOLS_SUBSET", "INSTALLER_FILES", "INSTALLER_TOOLS", "INSTALLER_SCRIPTS"}
    out: dict[str, tuple[str, ...]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in want:
                    val = ast.literal_eval(node.value)
                    out[target.id] = tuple(val)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in want and node.value is not None:
                val = ast.literal_eval(node.value)
                out[node.target.id] = tuple(val)
    return out


def _check_bundled_installer_scripts(repo_root: Path) -> tuple[list[str], dict[str, Any]]:
    term = repo_root / "terminal"
    pkg_py = repo_root / "tools" / "packaging" / "package_terminal.py"
    if not (term / "setup.py").is_file() or not pkg_py.is_file():
        return [], {"checked": False, "refs": 0, "missing": []}

    lists = _extract_package_terminal_lists(pkg_py)
    tools_subset = lists.get("TOOLS_SUBSET", ())
    installer_files = lists.get("INSTALLER_FILES", ("setup.py",))
    installer_tools = lists.get("INSTALLER_TOOLS", ())
    installer_scripts = lists.get("INSTALLER_SCRIPTS", ())

    ast_cache: dict[Path, ast.AST] = {}

    def _parse(fp: Path) -> ast.AST:
        tree = ast_cache.get(fp)
        if tree is None:
            tree = ast.parse(fp.read_text(encoding="utf-8-sig"))
            ast_cache[fp] = tree
        return tree

    # 1. Discover direct tools/* imports from INSTALLER_FILES (matching setup_tool_imports).
    setup_imports: set[str] = set()
    for fname in installer_files:
        fp = term / fname
        if not fp.is_file():
            continue
        for m in _ast_imported_top_modules(_parse(fp)):
            if (term / "tools" / f"{m}.py").is_file():
                setup_imports.add(m)

    direct_roots = sorted(set(installer_tools) | set(installer_scripts) | setup_imports)
    missing_declared = [
        f"tools/{mod}.py" for mod in direct_roots if not (term / "tools" / f"{mod}.py").is_file()
    ]
    bundled: set[str] = {f"tools/{x}" for x in tools_subset}
    bundled.update(f"tools/{m}.py" for m in direct_roots)

    # 2. AST scan setup.py, strata_cli/**, strata_control/** for by-path tools/*.py invocations.
    scan_files = [term / "setup.py"]
    for sub in ("strata_cli", "strata_control"):
        sd = term / sub
        if sd.is_dir():
            scan_files.extend(sorted(sd.rglob("*.py")))

    refs: dict[str, set[str]] = {}
    for fp in scan_files:
        if fp not in ast_cache:
            src_text = fp.read_text(encoding="utf-8-sig")
            if "tools" not in src_text or ".py" not in src_text:
                continue
            ast_cache[fp] = ast.parse(src_text)
        tree = ast_cache[fp]
        rel_caller = fp.relative_to(term).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                vals = [
                    p.value if isinstance(p, ast.Constant) and isinstance(p.value, str) else None
                    for p in _flatten_ast_div(node)
                ]
                if "tools" in vals:
                    rest: list[str] = []
                    for v in vals[vals.index("tools") + 1 :]:
                        if v is None:
                            break
                        rest.append(v)
                    if rest and rest[-1].endswith(".py"):
                        refs.setdefault("tools/" + "/".join(rest), set()).add(rel_caller)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                m = re.fullmatch(r"tools[/\\]((?:\w+[/\\])*\w+\.py)", node.value)
                if m:
                    refs.setdefault("tools/" + m.group(1).replace("\\", "/"), set()).add(rel_caller)

    # 3. Resolve transitive local_imports lazily only when a referenced tool is not directly listed.
    if any(p not in bundled for p in refs):
        seen_tools: set[str] = set()
        todo = list(direct_roots)
        while todo:
            mod = todo.pop()
            if mod in seen_tools:
                continue
            seen_tools.add(mod)
            src = term / "tools" / f"{mod}.py"
            if not src.is_file():
                continue
            sub = mod.rsplit("/", 1)[0] + "/" if "/" in mod else ""
            for m in _ast_imported_top_modules(_parse(src)):
                for rel in ((sub + m,) if sub else ()) + (m,):
                    if (term / "tools" / f"{rel}.py").is_file():
                        if rel not in seen_tools:
                            todo.append(rel)
                        break
        bundled.update(f"tools/{m}.py" for m in seen_tools)

    errors: list[str] = []
    missing_refs = sorted(p for p in refs if p not in bundled)
    for p in missing_refs:
        callers = ", ".join(sorted(refs[p]))
        errors.append(
            f"by-path script {p} (referenced by {callers}) is missing from "
            f"tools/packaging/package_terminal.py INSTALLER_SCRIPTS / bundle"
        )
    for p in sorted(missing_declared):
        errors.append(
            f"package_terminal.py declares missing installer tool: terminal/{p}"
        )

    return errors, {"checked": True, "refs": len(refs), "bundled": len(bundled), "missing": missing_refs}


def _count_poly_only_switches(repo_root: Path) -> int | None:
    reg_path = repo_root / "terminal" / "data" / "settings-register.json"
    if not reg_path.is_file():
        return None
    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    settings = raw.get("settings") if isinstance(raw, dict) else None
    if not isinstance(settings, list):
        return None
    poly_only = 0
    for item in settings:
        if not isinstance(item, dict):
            continue
        reads = [
            str(r.get("file", "")).replace("\\", "/")
            for r in (item.get("reads") or [])
            if isinstance(r, dict) and r.get("file")
        ]
        if not reads:
            continue
        has_poly = any(f.startswith(POLY_PREFIXES) for f in reads)
        has_non_poly = any(not f.startswith(POLY_PREFIXES) for f in reads)
        if has_poly and not has_non_poly:
            poly_only += 1
    return poly_only


def check_hygiene_regressions(
    repo_root: Path,
    *,
    diff_base: str | None = None,
    changed_files: list[str] | None = None,
    switch_cap: int = POLY_ONLY_SWITCHES_CAP,
) -> dict[str, Any]:
    errors: list[str] = []
    chip_hits: list[str] = []
    residency_hits: list[str] = []

    # 5a. Scattered chip / GPU-name / VRAM-tier magic (diff-scoped)
    if diff_base is not None and changed_files:
        for rel in changed_files:
            norm = rel.replace("\\", "/")
            if not norm.startswith(POLY_PREFIXES) or norm in CENTRAL_TOPO_FILES:
                continue
            if Path(norm).suffix.lower() not in CODE_EXTS or _is_excluded_test_or_vendor(norm):
                continue
            fp = repo_root / norm
            if not fp.is_file():
                continue
            cur_stripped = _strip_cpp_comments(fp.read_text(encoding="utf-8", errors="replace"))
            base_raw = _git_show_text(repo_root, diff_base, norm)
            base_stripped = _strip_cpp_comments(base_raw) if base_raw is not None else ""

            for rule_name, rx in _CHIP_MAGIC_PATTERNS:
                cur_matches = [m.group(0) for m in rx.finditer(cur_stripped)]
                base_matches = Counter(m.group(0) for m in rx.finditer(base_stripped))
                cur_counter = Counter(cur_matches)
                added_tokens = sorted(
                    tok for tok, cnt in cur_counter.items() if cnt > base_matches.get(tok, 0)
                )
                if added_tokens:
                    preview = ", ".join(added_tokens[:3])
                    msg = (
                        f"scattered chip/VRAM magic ({rule_name}) added in {norm}: {preview} "
                        f"(centralize hardware-tier predicates in hw_topo.cpp / cuda_hw_topo.hpp)"
                    )
                    chip_hits.append(msg)
                    errors.append(msg)

    # 5b. Global MTLResidencySet regression guard
    # Always guard engine/metal/src/poly/ (no ad-hoc residency sets allowed there).
    metal_poly = repo_root / "engine" / "metal" / "src" / "poly"
    if metal_poly.is_dir():
        for fp in sorted(metal_poly.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in {".mm", ".m", ".cpp", ".hpp", ".h"}:
                continue
            rel = fp.relative_to(repo_root).as_posix()
            if _is_excluded_test_or_vendor(rel):
                continue
            text = fp.read_text(encoding="utf-8", errors="replace")
            if "ResidencySet" not in text and "addAllocation" not in text:
                continue
            stripped = _strip_cpp_comments(text)
            if rel in POLY_RESIDENCY_ALLOWLIST:
                mq = _GLOBAL_QUEUE_RESIDENCY_RE.search(stripped)
                if mq:
                    msg = (
                        f"global queue addResidencySet regression in {rel} ({mq.group(0)}): "
                        f"keep residency attached per command buffer (useResidencySet)"
                    )
                    residency_hits.append(msg)
                    errors.append(msg)
                continue
            m = _POLY_RESIDENCY_RE.search(stripped)
            if m:
                msg = (
                    f"MTLResidencySet manipulation ({m.group(0)}) inside {rel}: "
                    f"residency must stay scoped in engine/metal/src/gpu/runtime.cpp"
                )
                residency_hits.append(msg)
                errors.append(msg)

    # Guard engine/metal/src/gpu/ against re-introducing queue-level global addResidencySet.
    if diff_base is not None and changed_files:
        for rel in changed_files:
            norm = rel.replace("\\", "/")
            if not norm.startswith("engine/metal/src/gpu/"):
                continue
            if Path(norm).suffix.lower() not in {".mm", ".m", ".cpp", ".hpp", ".h"}:
                continue
            fp = repo_root / norm
            if not fp.is_file():
                continue
            cur_stripped = _strip_cpp_comments(fp.read_text(encoding="utf-8", errors="replace"))
            base_raw = _git_show_text(repo_root, diff_base, norm)
            base_stripped = _strip_cpp_comments(base_raw) if base_raw is not None else ""
            cur_n = len(_GLOBAL_QUEUE_RESIDENCY_RE.findall(cur_stripped))
            base_n = len(_GLOBAL_QUEUE_RESIDENCY_RE.findall(base_stripped))
            if cur_n > base_n:
                msg = (
                    f"global queue addResidencySet regression in {norm} ({base_n} -> {cur_n}): "
                    f"keep residency attached per command buffer (useResidencySet)"
                )
                residency_hits.append(msg)
                errors.append(msg)

    # 5c. Bundled installer scripts check
    bundle_errors, bundle_info = _check_bundled_installer_scripts(repo_root)
    errors.extend(bundle_errors)

    # 5d. Monotonic settings-register.json poly_only switch count cap
    poly_only_switches = _count_poly_only_switches(repo_root)
    if poly_only_switches is not None and poly_only_switches > switch_cap:
        errors.append(
            f"settings-register.json poly_only switches={poly_only_switches} "
            f"exceeds monotonic cap {switch_cap} (+{poly_only_switches - switch_cap})"
        )

    # 5e. Guard known non-deterministic / non-F0-measurable default-ON toggles in central topo
    banned_default_toggle_hits = _check_banned_tier_default_toggles(repo_root)
    errors.extend(banned_default_toggle_hits)

    return {
        "name": "hygiene_and_regressions",
        "status": "FAIL" if errors else "PASS",
        "chip_magic_violations": chip_hits,
        "residency_violations": residency_hits,
        "banned_default_toggle_violations": banned_default_toggle_hits,
        "installer_scripts": bundle_info,
        "poly_only_switches": poly_only_switches,
        "poly_only_switches_cap": switch_cap,
        "errors": errors,
    }


# ---- Check 6: Lightweight .cu.o ELF .text Size Check ----
def parse_elf_text_size(data: bytes) -> int | None:
    """Pure-Python ELF32/ELF64 parser summing .text and .text.* section sizes."""
    if len(data) < 52 or data[:4] != b"\x7fELF":
        return None
    ei_class = data[4]
    ei_data = data[5]
    if ei_data == 1:
        endian = "<"
    elif ei_data == 2:
        endian = ">"
    else:
        return None

    if ei_class == 2:  # ELF64
        if len(data) < 64:
            return None
        e_shoff = struct.unpack_from(endian + "Q", data, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(endian + "HHH", data, 58)
        if e_shoff == 0 or e_shentsize < 64:
            return None
        # Handle ELF extended section numbering (SHN_XINDEX: sh_size @ +32, sh_link @ +40).
        if e_shnum == 0 and e_shoff + 64 <= len(data):
            e_shnum = struct.unpack_from(endian + "Q", data, e_shoff + 32)[0]
        if e_shstrndx == 0xFFFF and e_shoff + 64 <= len(data):
            e_shstrndx = struct.unpack_from(endian + "I", data, e_shoff + 40)[0]
        sec_fmt = endian + "IIQQQQIIQQ"
        sh_name_idx, sh_type_idx, sh_flags_idx, sh_off_idx, sh_size_idx = 0, 1, 2, 4, 5
    elif ei_class == 1:  # ELF32
        e_shoff = struct.unpack_from(endian + "I", data, 32)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(endian + "HHH", data, 46)
        if e_shoff == 0 or e_shentsize < 40:
            return None
        # Handle ELF32 extended section numbering (SHN_XINDEX: sh_size @ +20, sh_link @ +24).
        if e_shnum == 0 and e_shoff + 40 <= len(data):
            e_shnum = struct.unpack_from(endian + "I", data, e_shoff + 20)[0]
        if e_shstrndx == 0xFFFF and e_shoff + 40 <= len(data):
            e_shstrndx = struct.unpack_from(endian + "I", data, e_shoff + 24)[0]
        sec_fmt = endian + "IIIIIIIIII"
        sh_name_idx, sh_type_idx, sh_flags_idx, sh_off_idx, sh_size_idx = 0, 1, 2, 4, 5
    else:
        return None

    if e_shnum == 0 or e_shoff + e_shnum * e_shentsize > len(data):
        return None
    if e_shstrndx == 0 or e_shstrndx >= e_shnum:
        return None

    shstr_hdr = struct.unpack_from(sec_fmt, data, e_shoff + e_shstrndx * e_shentsize)
    # Section header string table MUST be SHT_STRTAB (3); otherwise fall back to size/readelf.
    if shstr_hdr[sh_type_idx] != 3:
        return None
    shstr_off, shstr_sz = shstr_hdr[sh_off_idx], shstr_hdr[sh_size_idx]
    if shstr_off + shstr_sz > len(data):
        return None
    shstrtab = data[shstr_off : shstr_off + shstr_sz]

    text_bytes = 0
    for idx in range(e_shnum):
        hdr = struct.unpack_from(sec_fmt, data, e_shoff + idx * e_shentsize)
        name_off = hdr[sh_name_idx]
        sh_type = hdr[sh_type_idx]
        sh_flags = hdr[sh_flags_idx]
        sh_size = hdr[sh_size_idx]
        if sh_type == 0 or name_off >= len(shstrtab):
            continue
        nul = shstrtab.find(b"\x00", name_off)
        sec_name = shstrtab[name_off : nul if nul >= 0 else len(shstrtab)].decode(
            "ascii", "replace"
        )
        # SHT_PROGBITS (1) and SHF_EXECINSTR (0x4) or explicit .text / .text.* section
        if sec_name == ".text" or sec_name.startswith(".text."):
            text_bytes += int(sh_size)
        elif sh_type == 1 and (sh_flags & 0x4) and not sec_name.startswith(".nv"):
            text_bytes += int(sh_size)
    return text_bytes


def measure_object_text_bytes(obj_path: Path) -> tuple[int | None, str | None]:
    """Measure .text size in bytes via pure-Python ELF parser, falling back to size/readelf."""
    try:
        raw = obj_path.read_bytes()
    except OSError as exc:
        return None, str(exc)

    elf_sz = parse_elf_text_size(raw)
    if elf_sz is not None:
        return elf_sz, None

    size_bin = shutil.which("size")
    if size_bin:
        cp = subprocess.run([size_bin, str(obj_path)], capture_output=True, text=True, check=False)
        if cp.returncode == 0:
            lines = [l.strip() for l in cp.stdout.splitlines() if l.strip()]
            if len(lines) >= 2:
                parts = lines[1].split()
                if parts and parts[0].isdigit():
                    return int(parts[0]), None

    readelf_bin = shutil.which("readelf")
    if readelf_bin:
        cp = subprocess.run(
            [readelf_bin, "-W", "-S", str(obj_path)], capture_output=True, text=True, check=False
        )
        if cp.returncode == 0:
            total = 0
            found = False
            for line in cp.stdout.splitlines():
                m = re.search(
                    r"\s(\.text(?:\.\S*)?)\s+PROGBITS\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)",
                    line,
                )
                if m:
                    total += int(m.group(2), 16)
                    found = True
            if found:
                return total, None

    return None, "not a recognized ELF object and size/readelf could not parse .text"


def check_cu_obj_text_sizes(
    cu_obj_paths: list[Path],
    *,
    warn_mib: float = DEFAULT_CU_TEXT_WARN_MIB,
    fail_mib: float = DEFAULT_CU_TEXT_FAIL_MIB,
    fail_on_warn: bool = False,
) -> dict[str, Any]:
    if not cu_obj_paths:
        return {
            "name": "cu_obj_text_size",
            "status": "SKIPPED",
            "objects_checked": 0,
            "warn_mib": warn_mib,
            "fail_mib": fail_mib,
            "largest": [],
            "warnings": [],
            "errors": [],
        }

    objects: list[Path] = []
    errors: list[str] = []
    for p in cu_obj_paths:
        if not p.exists():
            errors.append(f"--cu-obj-dir path does not exist: {p}")
        elif p.is_file():
            objects.append(p)
        elif p.is_dir():
            objects.extend(sorted(p.rglob("*.cu.o")))

    if errors:
        return {
            "name": "cu_obj_text_size",
            "status": "FAIL",
            "objects_checked": 0,
            "warn_mib": warn_mib,
            "fail_mib": fail_mib,
            "largest": [],
            "warnings": [],
            "errors": errors,
        }

    warn_bytes = int(warn_mib * 1024 * 1024)
    fail_bytes = int(fail_mib * 1024 * 1024)
    measured: list[tuple[int, str]] = []
    warnings: list[str] = []

    for obj in objects:
        sz, err = measure_object_text_bytes(obj)
        if sz is None:
            warnings.append(f"{obj}: skipped ({err})")
            continue
        mib = sz / (1024.0 * 1024.0)
        measured.append((sz, str(obj)))
        if sz > fail_bytes:
            errors.append(
                f".cu.o .text cap exceeded: {obj.name} is {mib:.2f} MiB (> {fail_mib:.2f} MiB fail cap)"
            )
        elif sz > warn_bytes:
            msg = (
                f".cu.o .text warning: {obj.name} is {mib:.2f} MiB (> {warn_mib:.2f} MiB warn cap)"
            )
            if fail_on_warn:
                errors.append(msg)
            else:
                warnings.append(msg)

    measured.sort(reverse=True)
    largest = [
        {"file": path, "text_bytes": sz, "text_mib": round(sz / (1024.0 * 1024.0), 3)}
        for sz, path in measured[:10]
    ]
    return {
        "name": "cu_obj_text_size",
        "status": "FAIL" if errors else "PASS",
        "objects_checked": len(measured),
        "warn_mib": warn_mib,
        "fail_mib": fail_mib,
        "largest": largest,
        "warnings": warnings,
        "errors": errors,
    }


def run_all_checks(
    repo_root: Path,
    *,
    base_ref: str | None = None,
    cu_obj_dirs: list[Path] | None = None,
    cu_warn_mib: float = DEFAULT_CU_TEXT_WARN_MIB,
    cu_fail_mib: float = DEFAULT_CU_TEXT_FAIL_MIB,
    strict_caps: bool = False,
    strict_allowlist: bool = False,
    fail_on_warn: bool = False,
) -> dict[str, Any]:
    repo_root = Path(repo_root).resolve()
    diff_base: str | None = None
    merge_base_fallback = False
    top_warnings: list[str] = []
    changed_files: list[str] | None = None
    added_files: list[str] | None = None

    if base_ref:
        diff_base, merge_base_fallback, base_err = resolve_diff_base(repo_root, base_ref)
        if base_err or diff_base is None:
            return {
                "ok": False,
                "exit_code": 2,
                "repo_root": str(repo_root),
                "base_ref": base_ref,
                "merge_base_fallback": False,
                "warnings": [],
                "error": base_err or "failed to resolve --base",
                "checks": {},
            }
        if merge_base_fallback:
            top_warnings.append(
                f"git merge-base {base_ref} HEAD failed (shallow clone or unrelated history); "
                f"fell back to direct diff against {diff_base}"
            )
        try:
            changed_files, added_files = get_changed_files(repo_root, diff_base)
        except RuntimeError as exc:
            return {
                "ok": False,
                "exit_code": 2,
                "repo_root": str(repo_root),
                "base_ref": base_ref,
                "merge_base_fallback": merge_base_fallback,
                "warnings": top_warnings,
                "error": str(exc),
                "checks": {},
            }

    checks: dict[str, dict[str, Any]] = {
        "upstream_strata_core_diff": check_upstream_core_diff(changed_files),
        "dual_track_file_size_ratchet": check_file_size_ratchet(
            repo_root,
            diff_base=diff_base,
            added_files=added_files,
            strict_caps=strict_caps,
            strict_allowlist=strict_allowlist,
        ),
        "raw_getenv_ratchet": check_raw_getenv_ratchet(
            repo_root,
            diff_base=diff_base,
            changed_files=changed_files,
        ),
        "heavy_header_guard": check_heavy_headers(
            repo_root,
            strict_allowlist=strict_allowlist,
        ),
        "hygiene_and_regressions": check_hygiene_regressions(
            repo_root,
            diff_base=diff_base,
            changed_files=changed_files,
        ),
        "cu_obj_text_size": check_cu_obj_text_sizes(
            list(cu_obj_dirs or ()),
            warn_mib=cu_warn_mib,
            fail_mib=cu_fail_mib,
            fail_on_warn=fail_on_warn,
        ),
    }

    failures = [name for name, res in checks.items() if res.get("status") == "FAIL"]
    return {
        "ok": len(failures) == 0,
        "exit_code": 0 if not failures else 1,
        "repo_root": str(repo_root),
        "base_ref": base_ref,
        "diff_base": diff_base,
        "merge_base_fallback": merge_base_fallback,
        "warnings": top_warnings,
        "changed_files_count": len(changed_files) if changed_files is not None else 0,
        "failures": failures,
        "checks": checks,
    }


def format_human_report(res: dict[str, Any], *, verbose: bool = False) -> str:
    if res.get("error"):
        return f"check_poly_arch: ERROR: {res['error']}"

    overall = "PASS" if res["ok"] else "FAIL"
    base_lbl = f"base={res['base_ref']}" if res.get("base_ref") else "base=none"
    lines = [f"[check_poly_arch] {base_lbl} | OVERALL: {overall}"]
    for w in res.get("warnings") or []:
        lines.append(f"  [WARN] {w}")
    checks = res["checks"]

    c1 = checks["upstream_strata_core_diff"]
    if c1["status"] == "SKIPPED":
        lines.append("  [SKIP] Check 1 (0-byte diff on the Strata project's core): pass --base <ref> to enable")
    else:
        lines.append(
            f"  [{c1['status']}] Check 1 (0-byte diff on the Strata project's core): "
            f"checked={c1['checked_files']} changed file(s)"
        )
        for e in c1["errors"]:
            lines.append(f"         - {e}")

    c2 = checks["dual_track_file_size_ratchet"]
    lines.append(
        f"  [{c2['status']}] Check 2 (dual-track file size ratchet): "
        f"top6={len(c2['top6_loc'])} new_files={len(c2['new_files_checked'])} (new cap <= {NEW_FILE_MAX_LOC})"
    )
    for w in c2["warnings"]:
        lines.append(f"         NOTE: {w}")
    for e in c2["errors"]:
        lines.append(f"         - {e}")

    c3 = checks["raw_getenv_ratchet"]
    lines.append(
        f"  [{c3['status']}] Check 3 (monotonic raw getenv() ratchet): "
        f"prod={c3['total_prod']}/{c3['cap']} across {c3['files_with_getenv']} files"
    )
    for e in c3["errors"]:
        lines.append(f"         - {e}")

    c4 = checks["heavy_header_guard"]
    lines.append(
        f"  [{c4['status']}] Check 4 (heavy header guard in shared .hpp/.cuh): "
        f"scanned={c4['headers_scanned']} allowlisted={c4['allowlisted_hits']}"
    )
    if verbose or c4["status"] == "FAIL":
        for w in c4["warnings"]:
            lines.append(f"         NOTE: {w}")
    for e in c4["errors"]:
        lines.append(f"         - {e}")

    c5 = checks["hygiene_and_regressions"]
    sw_s = (
        f"{c5['poly_only_switches']}/{c5['poly_only_switches_cap']}"
        if c5["poly_only_switches"] is not None
        else "n/a"
    )
    inst = c5["installer_scripts"]
    inst_s = f"{inst.get('refs', 0)} refs" if inst.get("checked") else "skipped"
    lines.append(
        f"  [{c5['status']}] Check 5 (chip magic, residency, installer scripts & switches): "
        f"poly_only_switches={sw_s}, installer_scripts={inst_s}"
    )
    for e in c5["errors"]:
        lines.append(f"         - {e}")

    c6 = checks["cu_obj_text_size"]
    if c6["status"] == "SKIPPED":
        lines.append("  [SKIP] Check 6 (.cu.o ELF .text size): pass --cu-obj-dir <dir> to enable")
    else:
        top_s = ""
        if c6["largest"]:
            top0 = c6["largest"][0]
            top_s = f", largest={Path(top0['file']).name} ({top0['text_mib']:.2f} MiB)"
        lines.append(
            f"  [{c6['status']}] Check 6 (.cu.o ELF .text size): "
            f"checked={c6['objects_checked']} (warn>{c6['warn_mib']:.1f} / fail>{c6['fail_mib']:.1f} MiB{top_s})"
        )
        for w in c6["warnings"]:
            lines.append(f"         WARN: {w}")
        for e in c6["errors"]:
            lines.append(f"         - {e}")

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(
        description="Static pre-PR architecture & code-health redline gate for PolyStrata."
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=default_root,
        help=f"Repository root path (default: {default_root}).",
    )
    ap.add_argument(
        "--base",
        default=None,
        help="Git base ref for diff-scoped checks (e.g. origin/main).",
    )
    ap.add_argument(
        "--cu-obj-dir",
        action="append",
        type=Path,
        default=[],
        metavar="PATH",
        help="Optional directory (or .cu.o file) to scan for ELF .text size caps (repeatable).",
    )
    ap.add_argument(
        "--cu-text-warn-mib",
        type=float,
        default=DEFAULT_CU_TEXT_WARN_MIB,
        help=f"Warning threshold in MiB for .cu.o .text section (default: {DEFAULT_CU_TEXT_WARN_MIB}).",
    )
    ap.add_argument(
        "--cu-text-fail-mib",
        type=float,
        default=DEFAULT_CU_TEXT_FAIL_MIB,
        help=f"Failure threshold in MiB for .cu.o .text section (default: {DEFAULT_CU_TEXT_FAIL_MIB}).",
    )
    ap.add_argument(
        "--strict-caps",
        action="store_true",
        help="Enforce target Top-6 caps even on files with baseline allowlist entries.",
    )
    ap.add_argument(
        "--strict-allowlist",
        action="store_true",
        help="Fail if any shrink-only allowlist entry is stale and can be removed.",
    )
    ap.add_argument(
        "--fail-on-warn",
        action="store_true",
        help="Treat Check 6 .cu.o .text warnings as blocking failures.",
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
        help="Show additional diagnostic notes.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cu_text_warn_mib <= 0 or args.cu_text_fail_mib <= 0:
        print("check_poly_arch: usage error: --cu-text-*-mib must be positive", file=sys.stderr)
        return 2
    if args.cu_text_warn_mib > args.cu_text_fail_mib:
        print(
            "check_poly_arch: usage error: --cu-text-warn-mib cannot exceed --cu-text-fail-mib",
            file=sys.stderr,
        )
        return 2

    res = run_all_checks(
        args.repo_root,
        base_ref=args.base,
        cu_obj_dirs=args.cu_obj_dir,
        cu_warn_mib=args.cu_text_warn_mib,
        cu_fail_mib=args.cu_text_fail_mib,
        strict_caps=bool(args.strict_caps),
        strict_allowlist=bool(args.strict_allowlist),
        fail_on_warn=bool(args.fail_on_warn),
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_human_report(res, verbose=bool(args.verbose)))
    return int(res["exit_code"])


if __name__ == "__main__":
    sys.exit(main())

"""`polystrata serve` subcommand: serve an installed model or a local GGUF file directly."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from serve import models as registry
from serve import winjob
from serve.server_parts.http_api import explicit_no_key, key_list
from strata_control import engine_component
from strata_control.childenv import windows_no_window_kwargs, windows_stdio_kwargs

from . import doctor as _doctor
from . import user_dirs
from .probe import is_loopback_host

ROOT = Path(__file__).resolve().parents[1]

_SHARD_RE = re.compile(r"-([0-9]{5})-of-([0-9]{5})\.gguf$", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
_NON_MODEL_PREFIXES = ("mmproj", "dspark-", "mtp-")
_DRAFT_PREFIXES = ("mtp-", "dspark-", "draft-")
_32K_MID_TIER_BACKENDS = frozenset({"qwen4exp", "qwen35moe", "lfm2moe", "flint", "gemma4"})
_Q8_AUTO_BACKENDS = frozenset({"qwen4exp", "qwen35moe"})
# Matches tools/strata_tokenizer.py:MODELS keys without importing regex on CLI startup.
_SUPPORTED_TOKENIZER_MODELS = frozenset({"gpt2", "gemma4"})
_GPU_CFG_BACKENDS = frozenset({"cuda", "hip", "metal"})
_COMMON_STEM_NOISE = frozenset({
    "gguf", "mmproj", "bf16", "f16", "fp16", "f32", "fp32", "q2", "q3", "q4", "q5", "q6", "q8",
    "k", "m", "s", "l", "xl", "xs", "xxs", "ud", "iq1", "iq2", "iq3", "iq4", "model",
})


class ServeError(Exception):
    """Structured error raised during `polystrata serve` setup or validation."""

    def __init__(self, message: str, *, exit_code: int = 2) -> None:
        super().__init__(message)
        self.message = message
        self.exit_code = exit_code


def _ensure_tools_on_path(terminal_root: Path) -> None:
    tools_dir = str(terminal_root / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)


def _basename_any_os(raw: str) -> str:
    parts = re.split(r"[\\/]", raw)
    return parts[-1] if parts else raw


def parse_shard_filename(name: str) -> tuple[str, int, int] | None:
    """Parse ``<stem>-NNNNN-of-MMMMM.gguf`` into ``(stem, shard_num, shard_count)``.

    Works on bare filenames as well as POSIX or Windows paths.
    """
    base = _basename_any_os(name)
    m = _SHARD_RE.search(base)
    if not m:
        return None
    stem = base[: m.start()]
    return stem, int(m.group(1)), int(m.group(2))


def _sanitize_model_name(name: str) -> str:
    base = _basename_any_os(name)
    base = _SHARD_RE.sub("", base)
    if base.lower().endswith(".gguf"):
        base = base[:-5]
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", base.lower()).strip(".-_")
    return cleaned or "model"


def _stem_tokens(name: str) -> set[str]:
    cleaned = _sanitize_model_name(name)
    return {
        tok
        for tok in re.split(r"[-_.]+", cleaned)
        if tok and len(tok) >= 2 and tok not in _COMMON_STEM_NOISE
    }


def _is_regular_file(path: Path) -> bool:
    try:
        st = os.stat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode)


def _is_non_main_gguf(name: str) -> bool:
    low = name.lower()
    return low.startswith(_NON_MODEL_PREFIXES) or "mmproj" in low or "dflash" in low


def _is_draft_candidate(name: str) -> bool:
    low = name.lower()
    if "mmproj" in low:
        return False
    return low.startswith(_DRAFT_PREFIXES) or "dflash" in low


def _validate_and_expand_shard_file(path: Path) -> tuple[Path, list[Path]]:
    if not os.path.lexists(path):
        raise ServeError(f"model file not found: {path}", exit_code=2)
    real = Path(os.path.realpath(path))
    if not os.path.exists(real):
        raise ServeError(f"broken symlink for model file: {path}", exit_code=2)
    try:
        st = os.stat(real)
    except OSError as exc:
        raise ServeError(f"cannot access model file {path}: {exc}", exit_code=2) from exc
    if not stat.S_ISREG(st.st_mode):
        raise ServeError(f"model path is not a regular file: {path}", exit_code=2)
    if path.suffix.lower() != ".gguf":
        raise ServeError(f"expected a .gguf file, got: {path.name}", exit_code=2)

    parsed = parse_shard_filename(path.name)
    if parsed is None:
        return path, [path]

    stem, num, count = parsed
    if count < 1 or not (1 <= num <= count):
        raise ServeError(
            f"invalid shard numbering in {path.name} (shard {num} of {count})",
            exit_code=2,
        )
    if count == 1:
        return path, [path]

    shards = [path.with_name(f"{stem}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
    missing = [s.name for s in shards if not _is_regular_file(s)]
    if missing:
        raise ServeError(
            f"missing shard(s) for split GGUF {stem} in {path.parent}: {', '.join(missing)}",
            exit_code=2,
        )
    return shards[0], shards


def normalize_shard_path(raw: str | Path) -> tuple[Path, list[Path]]:
    """Resolve a GGUF file (any shard) or folder to ``(first_shard, all_shards)``."""
    p = Path(raw).expanduser()
    if not os.path.lexists(p):
        raise ServeError(f"model path not found: {raw}", exit_code=2)
    if os.path.islink(p) and not os.path.exists(p):
        raise ServeError(f"broken symlink for model path: {raw}", exit_code=2)
    if p.is_dir():
        try:
            entries = sorted(p.iterdir(), key=lambda x: x.name.lower())
        except OSError as exc:
            raise ServeError(f"cannot read directory {p}: {exc}", exit_code=2) from exc
        stems: dict[str, list[Path]] = {}
        for item in entries:
            if item.suffix.lower() != ".gguf":
                continue
            if _is_non_main_gguf(item.name):
                continue
            if not _is_regular_file(item):
                continue
            parsed = parse_shard_filename(item.name)
            key = parsed[0].lower() if parsed is not None else item.stem.lower()
            stems.setdefault(key, []).append(item)
        if not stems:
            raise ServeError(f"no runnable .gguf model files found in {p}", exit_code=2)
        if len(stems) > 1:
            names = ", ".join(sorted(stems))
            raise ServeError(
                f"{p} contains multiple models ({names}); pass a specific .gguf file instead",
                exit_code=2,
            )
        only_files = next(iter(stems.values()))
        only_files.sort(
            key=lambda x: (
                (parse_shard_filename(x.name)[1] if parse_shard_filename(x.name) is not None else 0),
                x.name.lower(),
            )
        )
        return _validate_and_expand_shard_file(only_files[0])
    return _validate_and_expand_shard_file(p)


def inspect_gguf_for_serve(
    first_shard: Path,
    shards: Sequence[Path] | None = None,
    *,
    terminal_root: Path | None = None,
) -> dict[str, Any]:
    """Read GGUF header metadata and verify architecture and tokenizer presence."""
    root = ROOT if terminal_root is None else Path(terminal_root)
    _ensure_tools_on_path(root)
    try:
        from gguf_reader import GGUFFile
    except ImportError as exc:
        raise ServeError(f"cannot import gguf_reader: {exc}", exit_code=5) from exc

    try:
        g = GGUFFile(first_shard)
        meta = dict(g.metadata)
    except (OSError, ValueError, KeyError, struct.error, EOFError) as exc:
        raise ServeError(f"cannot read GGUF header from {first_shard}: {exc}", exit_code=2) from exc

    arch = str(meta.get("general.architecture") or "").strip()
    arch_low = arch.lower()
    if arch_low in ("clip", "mmproj"):
        raise ServeError(
            f"{first_shard.name} is a vision projector (mmproj), not a language model; "
            "pass the main language model .gguf and use --mmproj for images",
            exit_code=2,
        )
    if not arch or arch not in registry.BACKENDS:
        supported = ", ".join(sorted(set(registry.BACKENDS)))
        shown = arch or "<missing>"
        raise ServeError(
            f"unsupported GGUF architecture {shown!r} in {first_shard.name}. "
            f"Supported architectures for direct serve: {supported}. "
            "For Qwen3.8-Flash-Next or Hy4-Flash, run `polystrata setup`.",
            exit_code=2,
        )

    missing_tok = [k for k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges") if k not in meta]
    if missing_tok:
        raise ServeError(
            f"{first_shard.name} is missing tokenizer metadata ({', '.join(missing_tok)}) "
            "and cannot be served directly",
            exit_code=2,
        )
    tok_model = str(meta.get("tokenizer.ggml.model") or "").strip()
    if tok_model not in _SUPPORTED_TOKENIZER_MODELS:
        supported_tok = ", ".join(sorted(_SUPPORTED_TOKENIZER_MODELS))
        raise ServeError(
            f"{first_shard.name} uses unsupported tokenizer model {tok_model or '<missing>'!r} "
            f"(supported: {supported_tok})",
            exit_code=2,
        )
    try:
        import strata_tokenizer

        pre = meta.get("tokenizer.ggml.pre")
        if strata_tokenizer.pre_tokenizer_kind(pre) is None:
            raise ServeError(
                f"{first_shard.name} uses unsupported tokenizer pre-tokenizer {pre!r}",
                exit_code=2,
            )
    except ImportError:
        pass

    trained_raw = meta.get(f"{arch}.context_length")
    trained_ctx = int(trained_raw) if isinstance(trained_raw, (int, float)) and int(trained_raw) > 0 else None
    nextn_raw = meta.get(f"{arch}.nextn_predict_layers")
    has_embedded_mtp = bool(nextn_raw)
    split_raw = meta.get("split.count")
    split_count = int(split_raw) if isinstance(split_raw, (int, float)) and int(split_raw) > 0 else 1

    all_shards = list(shards) if shards else [first_shard]
    total_bytes = 0
    for sh in all_shards:
        try:
            total_bytes += int(sh.stat().st_size)
        except OSError:
            pass

    display = str(meta.get("general.name") or meta.get("general.basename") or "").strip() or None
    return {
        "name": display or _sanitize_model_name(first_shard.name),
        "display_name": display,
        "arch": arch,
        "backend": registry.BACKENDS[arch],
        "trained_context": trained_ctx,
        "has_embedded_mtp": has_embedded_mtp,
        "split_count": split_count,
        "file_size_bytes": total_bytes,
    }


def detect_companions(
    first_shard: Path,
    shards: Sequence[Path],
    *,
    has_embedded_mtp: bool,
    mmproj_override: str | None = None,
    draft_override: str | None = None,
    no_draft: bool = False,
) -> dict[str, Any]:
    """Resolve optional ``mmproj`` and ``draft`` GGUF companions next to the model."""
    if draft_override and no_draft:
        raise ServeError("--draft cannot be combined with --no-draft", exit_code=2)

    warnings: list[str] = []
    shard_keys = {user_dirs.path_dedup_key(s) for s in shards}

    mmproj_path: Path | None = None
    if mmproj_override is not None:
        cand = Path(mmproj_override).expanduser()
        if not _is_regular_file(cand):
            raise ServeError(f"--mmproj file not found: {mmproj_override}", exit_code=2)
        mmproj_path = cand
    else:
        try:
            siblings = sorted(first_shard.parent.iterdir(), key=lambda x: x.name.lower())
        except OSError:
            siblings = []
        mm_cands = [
            p
            for p in siblings
            if p.suffix.lower() == ".gguf"
            and user_dirs.path_dedup_key(p) not in shard_keys
            and "mmproj" in p.name.lower()
            and _is_regular_file(p)
        ]
        if len(mm_cands) == 1:
            mmproj_path = mm_cands[0]
        elif len(mm_cands) > 1:
            model_tokens = _stem_tokens(first_shard.name)
            scored = [(len(model_tokens & _stem_tokens(p.name)), p) for p in mm_cands]
            max_score = max(s for s, _ in scored)
            best = [p for s, p in scored if s == max_score]
            if max_score > 0 and len(best) == 1:
                mmproj_path = best[0]
            else:
                warnings.append("multiple mmproj files found; pass --mmproj <path>")

    draft_path: Path | None = None
    if draft_override is not None:
        cand = Path(draft_override).expanduser()
        if not _is_regular_file(cand):
            raise ServeError(f"--draft file not found: {draft_override}", exit_code=2)
        draft_path = cand
    elif not no_draft and not has_embedded_mtp:
        try:
            siblings = sorted(first_shard.parent.iterdir(), key=lambda x: x.name.lower())
        except OSError:
            siblings = []
        draft_cands = [
            p
            for p in siblings
            if p.suffix.lower() == ".gguf"
            and user_dirs.path_dedup_key(p) not in shard_keys
            and _is_draft_candidate(p.name)
            and _is_regular_file(p)
        ]
        if len(draft_cands) == 1:
            draft_path = draft_cands[0]
        elif len(draft_cands) > 1:
            warnings.append("multiple draft files found; pass --draft <path>")

    return {"mmproj": mmproj_path, "draft": draft_path, "warnings": warnings}


def _has_effective_api_key(value: Any) -> bool:
    """Return True if *value* provides at least one non-empty key other than 'none'."""
    if value is None or explicit_no_key(value):
        return False
    if isinstance(value, (list, tuple)):
        return any(isinstance(k, str) and k.strip() and not explicit_no_key(k) for k in value)
    if isinstance(value, str):
        return any(k and not explicit_no_key(k) for k in key_list(value))
    return False


def find_poly_engine(
    env: Mapping[str, str] | None = None,
    *,
    terminal_root: Path | None = None,
) -> tuple[Path, Path | None]:
    """Locate ``strata-poly`` (and optional sibling ``strata-vision``)."""
    env_map = os.environ if env is None else env
    root = ROOT if terminal_root is None else Path(terminal_root)
    is_win = os.name == "nt"
    ext = ".exe" if is_win else ""
    poly_name = f"strata-poly{ext}"
    vision_name = f"strata-vision{ext}"

    def _is_runnable(p: Path) -> bool:
        if not p.is_file():
            return False
        return True if is_win else os.access(p, os.X_OK)

    def _from_dir(d: Path) -> tuple[Path, Path | None] | None:
        exe = d / poly_name
        if _is_runnable(exe):
            vis = d / vision_name
            return exe, (vis if _is_runnable(vis) else None)
        return None

    direct_dirs: list[Path] = []
    eng_raw = (env_map.get("POLYSTRATA_ENGINE_DIR") or "").strip()
    if eng_raw:
        direct_dirs.append(Path(eng_raw).expanduser())
    bundle_raw = (env_map.get("POLYSTRATA_BUNDLE_ROOT") or "").strip()
    if bundle_raw:
        direct_dirs.append(Path(bundle_raw).expanduser() / "engine")
    direct_dirs.extend([
        root / "engine-poly",
        root.parent / "engine" / "build-metal",
        root.parent / "engine" / "build",
    ])

    for d in direct_dirs:
        hit = _from_dir(d)
        if hit is not None:
            return hit

    which_hit = shutil.which(poly_name, path=env_map.get("PATH"))
    if which_hit:
        exe = Path(which_hit)
        if _is_runnable(exe):
            vis = exe.parent / vision_name
            return exe, (vis if _is_runnable(vis) else None)

    os_lower = "windows" if is_win else ("darwin" if sys.platform == "darwin" else "linux")
    doc_env = _doctor.DoctorEnv(environ=env_map)
    for d in _doctor._default_search_roots(os_lower, doc_env):
        hit = _from_dir(d)
        if hit is not None:
            return hit

    raise ServeError(
        f"cannot find {poly_name}. Install a PolyStrata release bundle, build the engine, "
        "or set POLYSTRATA_ENGINE_DIR to the folder containing it.",
        exit_code=5,
    )


def probe_hardware(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Probe RAM, GPU backend, and VRAM safely without failing when tools are absent."""
    env_map = os.environ if env is None else env
    doc_env = _doctor.DoctorEnv(environ=env_map)
    os_lower = (doc_env.os_name() or platform.system() or "").lower()
    arch_lower = (doc_env.machine() or platform.machine() or "").lower()

    ram_gib: float | None = None
    ram_avail_gib: float | None = None
    try:
        total_b, avail_b = _doctor._probe_memory(os_lower, doc_env)
        ram_gib = _doctor._gib(total_b)
        ram_avail_gib = _doctor._gib(avail_b)
    except Exception:
        pass

    if os_lower == "darwin" and arch_lower in ("arm64", "aarch64"):
        return {
            "backend": "metal",
            "ram_gib": ram_gib,
            "ram_avail_gib": ram_avail_gib,
            "vram_gib": ram_gib,
            "gpu_count": 1,
        }

    try:
        nvidia = _doctor._probe_nvidia(os_lower, doc_env, [])
    except Exception:
        nvidia = None
    if nvidia is not None:
        return {
            "backend": "cuda",
            "ram_gib": ram_gib,
            "ram_avail_gib": ram_avail_gib,
            "vram_gib": nvidia.get("total_vram_gib"),
            "gpu_count": nvidia.get("count"),
        }

    try:
        rocm = _doctor._probe_rocm(os_lower, doc_env)
    except Exception:
        rocm = None
    if rocm is not None:
        rocm_count = len(rocm.get("gfx_archs") or []) or len(rocm.get("names") or []) or None
        return {
            "backend": "hip",
            "ram_gib": ram_gib,
            "ram_avail_gib": ram_avail_gib,
            "vram_gib": None,
            "gpu_count": rocm_count,
        }

    return {
        "backend": "cpu",
        "ram_gib": ram_gib,
        "ram_avail_gib": ram_avail_gib,
        "vram_gib": None,
        "gpu_count": 0,
    }


def choose_defaults(
    info: Mapping[str, Any],
    hw: Mapping[str, Any],
    *,
    context_override: int | None = None,
    kv_override: str | None = None,
) -> dict[str, Any]:
    """Select context length, KV cache format, and vision device from model + hardware info."""
    backend_arch = str(info.get("backend") or "")
    trained_ctx = info.get("trained_context")
    trained_int = int(trained_ctx) if isinstance(trained_ctx, (int, float)) and int(trained_ctx) > 0 else None
    hw_backend = str(hw.get("backend") or "cpu").lower()
    vram_gib = hw.get("vram_gib")
    ram_gib = hw.get("ram_gib")
    warnings: list[str] = []

    if context_override is not None:
        if context_override <= 0:
            raise ServeError("--context must be a positive integer", exit_code=2)
        ctx = context_override
    else:
        mem_gib = vram_gib if (hw_backend in ("metal", "cuda", "hip") and isinstance(vram_gib, (int, float))) else ram_gib
        if not isinstance(mem_gib, (int, float)) or mem_gib < 20.0:
            ctx = 8192
        elif mem_gib < 40.0:
            ctx = 32768 if (mem_gib >= 24.0 and backend_arch in _32K_MID_TIER_BACKENDS) else 16384
        elif mem_gib < 60.0:
            ctx = 32768
        else:
            ctx = 65536

    if trained_int is not None and ctx > trained_int:
        if context_override is not None:
            warnings.append(
                f"requested --context {ctx} exceeds model trained context {trained_int}; clamped to {trained_int}"
            )
        ctx = trained_int

    if kv_override is not None:
        kv = kv_override.strip().lower() or None
    elif backend_arch in _Q8_AUTO_BACKENDS and hw_backend in ("metal", "cuda", "hip"):
        kv = "q8_0"
    else:
        kv = None

    vision_gpu = hw_backend == "metal" or (isinstance(vram_gib, (int, float)) and vram_gib >= 16.0)
    return {"max_context": ctx, "kv": kv, "vision_gpu": vision_gpu, "warnings": warnings}


def ensure_tokenizer(
    first_shard: Path,
    cache_root: Path,
    *,
    extract_fn: Callable[[str, str], Any] | None = None,
    terminal_root: Path | None = None,
) -> Path:
    """Extract and atomically cache a GGUF's tokenizer, reusing it idempotently."""
    st = first_shard.stat()
    norm_path = user_dirs.path_dedup_key(os.path.realpath(first_shard))
    cache_key = hashlib.sha256(f"{norm_path}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:16]
    target_parent = cache_root / cache_key
    tok_dir = target_parent / "tokenizer"
    if (tok_dir / "vocab.json").is_file():
        return tok_dir

    if extract_fn is None:
        root = ROOT if terminal_root is None else Path(terminal_root)
        _ensure_tools_on_path(root)
        import strata_tokenizer

        extract_fn = strata_tokenizer.extract

    cache_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = cache_root / f".{cache_key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        try:
            extract_fn(str(first_shard), str(tmp_dir))
        except ServeError:
            raise
        except (OSError, ValueError, KeyError, struct.error, EOFError) as exc:
            raise ServeError(
                f"failed to extract tokenizer from {first_shard.name}: {exc}",
                exit_code=2,
            ) from exc
        extracted_tok = tmp_dir / "tokenizer"
        if not (extracted_tok / "vocab.json").is_file():
            raise ServeError(f"tokenizer extraction did not produce vocab.json for {first_shard.name}", exit_code=2)
        try:
            os.replace(tmp_dir, target_parent)
        except OSError:
            if (tok_dir / "vocab.json").is_file():
                return tok_dir
            target_parent.mkdir(parents=True, exist_ok=True)
            if tok_dir.exists() and not (tok_dir / "vocab.json").is_file():
                stale = target_parent / f".stale.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                try:
                    os.replace(tok_dir, stale)
                    shutil.rmtree(stale, ignore_errors=True)
                except OSError:
                    if (tok_dir / "vocab.json").is_file():
                        return tok_dir
                    raise
            try:
                os.replace(extracted_tok, tok_dir)
            except OSError:
                if (tok_dir / "vocab.json").is_file():
                    return tok_dir
                raise
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return tok_dir


def _parse_cuda_major_hint(engine_dir: Path) -> int | None:
    """Read an optional CUDA major version hint from engine_dir/BUILD.json."""
    try:
        meta = json.loads((engine_dir / "BUILD.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    for key in ("cuda_major", "cuda_toolkit", "toolkit", "cuda"):
        val = meta.get(key)
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, int) and val > 0:
            return val
        m = re.match(r"^\s*(\d+)", str(val))
        if m:
            num = int(m.group(1))
            if num > 0:
                return num
    return None


def _parse_cuda_version_tuple(name: str) -> tuple[int, ...]:
    raw = name[1:] if name[:1].lower() == "v" else name
    parts = raw.split(".")
    if not parts or not all(p.isdigit() for p in parts):
        return ()
    return tuple(int(p) for p in parts)


def _discover_runtime_lib_dirs(
    poly_exe: Path,
    backend: str | None,
    env_map: Mapping[str, str],
    *,
    windows: bool | None = None,
    search_paths: Sequence[str] | None = None,
) -> list[str]:
    """Discover runtime library directories for strata-poly (read-only)."""
    is_win = os.name == "nt" if windows is None else bool(windows)
    raw_dirs: list[str] = list(engine_component.package_lib_dirs(poly_exe.parent))
    norm_backend = str(backend or "").strip().lower()

    if norm_backend == "cuda":
        preferred = _parse_cuda_major_hint(poly_exe.parent)
        majors: list[int] = []
        for cand_major in ([preferred, 13, 12] if preferred is not None else [13, 12]):
            if cand_major not in majors:
                majors.append(cand_major)

        paths = sys.path if search_paths is None else search_paths
        sp_dirs: list[Path] = []
        seen_sp: set[str] = set()
        for entry in paths:
            if not entry:
                continue
            low = entry.rstrip("\\/").lower()
            if not (low.endswith("site-packages") or low.endswith("dist-packages")):
                continue
            sp = Path(entry)
            key = user_dirs.path_dedup_key(sp)
            if key not in seen_sp:
                seen_sp.add(key)
                sp_dirs.append(sp)

        for major in majors:
            if is_win:
                patterns = (f"cublas64_{major}.dll", f"cudart64_{major}.dll")
            else:
                patterns = (f"libcublas.so.{major}*", f"libcudart.so.{major}*")
            for sp in sp_dirs:
                nv_dir = sp / "nvidia"
                if not nv_dir.is_dir():
                    continue
                for pat in patterns:
                    for hit in sorted(nv_dir.rglob(pat)):
                        if hit.is_file():
                            raw_dirs.append(str(hit.parent))

        cuda_roots: list[str] = []
        cuda_path = (env_map.get("CUDA_PATH") or "").strip()
        if cuda_path:
            cuda_roots.append(cuda_path)
        if not is_win:
            cuda_home = (env_map.get("CUDA_HOME") or "").strip()
            if cuda_home:
                cuda_roots.append(cuda_home)
        for root_str in cuda_roots:
            root_path = Path(root_str)
            subdirs = ("bin", "bin/x64") if is_win else ("lib64", "lib")
            for sub in subdirs:
                cand = root_path / sub
                if cand.is_dir():
                    raw_dirs.append(str(cand))

        if is_win and search_paths is None:
            has_cublas = False
            for d_str in raw_dirs:
                d_path = Path(d_str)
                if d_path.is_dir() and any(d_path.glob("cublas64_*.dll")):
                    has_cublas = True
                    break
            if not has_cublas:
                for p_str in (env_map.get("PATH") or "").split(";"):
                    p_clean = p_str.strip()
                    if not p_clean:
                        continue
                    p_path = Path(p_clean)
                    if p_path.is_dir() and any(p_path.glob("cublas64_*.dll")):
                        has_cublas = True
                        break
            if not has_cublas:
                tk_base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
                if tk_base.is_dir():
                    tk_dirs = [d for d in tk_base.glob("v*") if d.is_dir() and _parse_cuda_version_tuple(d.name)]
                    tk_dirs.sort(key=lambda d: _parse_cuda_version_tuple(d.name), reverse=True)
                    for tk_dir in tk_dirs:
                        for sub in ("bin", "bin/x64"):
                            bin_dir = tk_dir / sub
                            if bin_dir.is_dir() and (
                                (bin_dir / "cublas64_13.dll").is_file()
                                or (bin_dir / "cublas64_12.dll").is_file()
                            ):
                                raw_dirs.append(str(bin_dir))

    out: list[str] = []
    seen: set[str] = set()
    for d in raw_dirs:
        key = user_dirs.path_dedup_key(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def build_ephemeral_config(
    *,
    first_shard: Path,
    poly_exe: Path,
    vision_exe: Path | None,
    tok_dir: Path,
    cache_dir: Path,
    info: Mapping[str, Any],
    defaults: Mapping[str, Any],
    companions: Mapping[str, Any],
    port: int,
    no_draft: bool = False,
    gpu_selection: int | list[int] | None = None,
    backend: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build an ephemeral server config dict without embedding any API key."""
    warnings: list[str] = []
    args = ["--model", str(first_shard), "--max-context", str(defaults["max_context"])]
    if defaults.get("kv"):
        args.extend(["--kv", str(defaults["kv"])])
    if no_draft:
        args.append("--no-draft")
    elif companions.get("draft") is not None:
        args.extend(["--draft-model", str(companions["draft"])])

    norm_backend = str(backend or "").strip().lower()
    env_map = os.environ if env is None else env
    cfg: dict[str, Any] = {
        "exe": str(poly_exe),
        "args": args,
        "cwd": str(cache_dir),
        "tokenizer": str(tok_dir),
        "model_name": _sanitize_model_name(first_shard.name),
        "display_name": info.get("display_name") or _sanitize_model_name(first_shard.name),
        "arch": str(info["arch"]),
        "lib_dirs": _discover_runtime_lib_dirs(poly_exe, norm_backend, env_map),
        "port": port,
    }
    if norm_backend in _GPU_CFG_BACKENDS:
        cfg["backend"] = norm_backend
    if isinstance(gpu_selection, int) and not isinstance(gpu_selection, bool):
        cfg["gpu"] = gpu_selection
    elif isinstance(gpu_selection, list) and gpu_selection:
        if len(gpu_selection) == 1:
            cfg["gpu"] = gpu_selection[0]
        else:
            cfg["gpu"] = list(gpu_selection)
            cfg["layer_split"] = "auto"

    mmproj = companions.get("mmproj")
    if mmproj is not None:
        if vision_exe is not None and vision_exe.is_file():
            cfg["vision"] = {
                "exe": str(vision_exe),
                "mmproj": str(mmproj),
                "model": str(first_shard),
                "gpu": bool(defaults.get("vision_gpu")),
                "max_tokens": 1024,
            }
        else:
            warnings.append(
                f"found vision projector {mmproj.name}, but strata-vision was not found beside {poly_exe.name}; "
                "serving text-only"
            )
    return cfg, warnings


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="polystrata serve",
        description="Serve an installed PolyStrata model or a local GGUF file directly.",
    )
    ap.add_argument("target", nargs="?", metavar="MODEL_OR_GGUF", help="Installed model name, .gguf file, or folder of shards")
    ap.add_argument("--model", dest="model_flag", metavar="NAME", help="Installed model name")
    ap.add_argument("--port", type=int, default=None, help="Server listen port (1-65535; default 8080 or config port)")
    ap.add_argument("--host", default=None, help="Server bind address (default 127.0.0.1; non-loopback requires API key)")
    ap.add_argument("--api-key", default=None, help="API key (default: POLYSTRATA_API_KEY or STRATA_API_KEY)")
    ap.add_argument("--context", type=int, default=None, help="Context length in tokens")
    ap.add_argument("--gpu", type=int, default=None, help="Single GPU index")
    ap.add_argument("--gpus", default=None, help="Comma-separated GPU indices or 'all'")
    ap.add_argument("--kv", default=None, help="KV cache format (for example: fp16, q8_0, q4_0)")
    ap.add_argument("--mmproj", default=None, help="Path to vision projector GGUF")
    ap.add_argument("--draft", default=None, help="Path to draft model GGUF")
    ap.add_argument("--no-draft", action="store_true", help="Disable draft model / speculative drafting")
    ap.add_argument("--dry-run", action="store_true", help="Print the resolved launch plan without starting the server")
    ap.add_argument("--json", action="store_true", help="With --dry-run, emit JSON output")
    return ap


def _validate_port(port: int) -> int:
    if not 1 <= port <= 65535:
        raise ServeError(f"--port must be between 1 and 65535 (got {port})", exit_code=2)
    return port


def _validate_gpus(gpu: int | None, gpus: str | None) -> None:
    if gpu is not None and gpus is not None:
        raise ServeError("pass either --gpu or --gpus, not both", exit_code=2)
    if gpu is not None and gpu < 0:
        raise ServeError(f"--gpu must be >= 0 (got {gpu})", exit_code=2)
    if gpus is not None:
        val = gpus.strip()
        if val.lower() == "all":
            return
        raw_parts = val.split(",")
        if not val or any(not p.strip() or not p.strip().isdigit() for p in raw_parts):
            raise ServeError(f"invalid --gpus value {gpus!r}: expected comma-separated indices or 'all'", exit_code=2)
        indices = [int(p.strip()) for p in raw_parts]
        if len(set(indices)) != len(indices):
            raise ServeError(f"duplicate GPU index in --gpus {gpus!r}", exit_code=2)


def _resolve_gpu_selection(gpu: int | None, gpus: str | None, hw: Mapping[str, Any]) -> int | list[int] | None:
    if gpu is not None:
        return gpu
    if gpus is None:
        return None
    val = gpus.strip()
    if val.lower() == "all":
        count = hw.get("gpu_count")
        if (
            str(hw.get("backend") or "cpu").lower() == "cpu"
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 1
        ):
            raise ServeError(
                "cannot resolve --gpus all: GPU count could not be detected or no GPU is available; "
                "pass explicit --gpu N or --gpus LIST",
                exit_code=2,
            )
        return 0 if count == 1 else list(range(count))
    indices = [int(p.strip()) for p in val.split(",")]
    return indices[0] if len(indices) == 1 else indices


def _is_direct_gguf_target(target: str) -> bool:
    low = target.lower()
    return low.endswith(".gguf") or bool(_WIN_PATH_RE.match(target)) or "/" in target or "\\" in target


def _redact_plan(
    *,
    mode: str,
    model_name: str,
    host: str,
    port: int,
    api_key_configured: bool,
    config: Mapping[str, Any],
    warnings: Sequence[str],
    shards: Sequence[Path] | None = None,
    tokenizer_planned: str | None = None,
    hardware: Mapping[str, Any] | None = None,
    server_cmd: Sequence[str] | None = None,
) -> dict[str, Any]:
    redacted_cfg = {k: v for k, v in config.items() if k != "api_key"}
    if "api_key" in config and _has_effective_api_key(config.get("api_key")):
        redacted_cfg["api_key"] = "***"
    plan: dict[str, Any] = {
        "mode": mode,
        "model": model_name,
        "host": host,
        "port": port,
        "api_key_configured": bool(api_key_configured),
        "config": redacted_cfg,
        "warnings": list(warnings),
    }
    if shards is not None:
        plan["shards"] = [str(s) for s in shards]
    if tokenizer_planned is not None:
        plan["tokenizer"] = tokenizer_planned
    if hardware is not None:
        plan["hardware"] = dict(hardware)
    if server_cmd is not None:
        plan["command"] = list(server_cmd)
    return plan


def _format_plan_text(plan: Mapping[str, Any]) -> str:
    lines = [
        f"PolyStrata serve dry-run ({plan['mode']})",
        f"  model:   {plan['model']}",
        f"  listen:  {plan['host']}:{plan['port']} (api_key={'set' if plan['api_key_configured'] else 'none'})",
    ]
    cfg = plan.get("config") or {}
    if cfg.get("exe"):
        lines.append(f"  engine:  {cfg['exe']}")
    if cfg.get("args"):
        lines.append(f"  args:    {' '.join(str(x) for x in cfg['args'])}")
    if plan.get("tokenizer"):
        lines.append(f"  tok:     {plan['tokenizer']}")
    for warn in plan.get("warnings") or ():
        lines.append(f"  warning: {warn}")
    return "\n".join(lines) + "\n"


def _run_foreground(
    cmd: list[str],
    *,
    child_env: dict[str, str],
    cwd: Path,
    runner: Callable[..., Any] | None,
) -> int:
    stdio = {k: v for k, v in windows_stdio_kwargs().items() if k in ("stdout", "stderr")}
    kw: dict[str, Any] = {
        "cwd": str(cwd),
        "env": child_env,
        "stdin": subprocess.DEVNULL,
        **stdio,
        **windows_no_window_kwargs(),
    }
    if runner is not None:
        res = runner(cmd, **kw)
        if isinstance(res, int):
            return res
        wait_fn = getattr(res, "wait", None)
        if callable(wait_fn):
            try:
                rc = wait_fn()
            except KeyboardInterrupt:
                _stop_child(res)
                return 130
            return int(rc) if rc is not None else 0
        rc = getattr(res, "returncode", 0)
        return int(rc) if rc is not None else 0

    try:
        proc = winjob.start_contained(cmd, require_job=True, **kw)
    except OSError as exc:
        raise ServeError(f"failed to start server: {exc}", exit_code=5) from exc
    interrupted = {"flag": False}
    old_sigterm = None

    def _on_sigterm(_signum, _frame):
        interrupted["flag"] = True
        if proc.poll() is None:
            proc.terminate()

    try:
        if hasattr(signal, "SIGTERM"):
            old_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:
        old_sigterm = None

    try:
        rc = proc.wait()
        return 130 if interrupted["flag"] else int(rc)
    except KeyboardInterrupt:
        _stop_child(proc)
        return 130
    finally:
        if old_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, old_sigterm)
            except ValueError:
                pass


def _stop_child(proc: Any) -> None:
    poll_fn = getattr(proc, "poll", None)
    if callable(poll_fn) and poll_fn() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=30)
    except Exception:
        try:
            proc.kill()
        except OSError:
            pass


def _prepare_child_env(env_map: Mapping[str, str], api_key: str) -> dict[str, str]:
    child_env = dict(env_map)
    if _has_effective_api_key(api_key):
        child_env["STRATA_API_KEY"] = api_key.strip()
    else:
        child_env.pop("STRATA_API_KEY", None)
        child_env.pop("POLYSTRATA_API_KEY", None)
    return child_env


def run_serve_cli(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    runner: Callable[..., Any] | None = None,
    probe_hw: Callable[[], Mapping[str, Any]] | None = None,
    extract_tok: Callable[[str, str], Any] | None = None,
    stdout: Any = None,
    stderr: Any = None,
    terminal_root: Path | None = None,
) -> int:
    """CLI entrypoint for `polystrata serve`."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    env_map = dict(os.environ if env is None else env)
    root = ROOT if terminal_root is None else Path(terminal_root)

    ap = _build_parser()
    try:
        args = ap.parse_args(list(argv))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        if args.target and args.model_flag:
            raise ServeError("pass either MODEL_OR_GGUF or --model, not both", exit_code=2)
        if args.api_key is not None and not args.api_key.strip():
            raise ServeError("--api-key cannot be empty", exit_code=2)
        if args.port is not None:
            _validate_port(args.port)
        _validate_gpus(args.gpu, args.gpus)
        if args.context is not None and args.context <= 0:
            raise ServeError("--context must be a positive integer", exit_code=2)

        api_key = (
            args.api_key.strip()
            if args.api_key is not None
            else (env_map.get("POLYSTRATA_API_KEY") or env_map.get("STRATA_API_KEY") or "").strip()
        )
        has_api_key = _has_effective_api_key(api_key)
        if args.host is not None and not is_loopback_host(args.host) and not has_api_key:
            raise ServeError(
                f"refusing to bind non-loopback host {args.host!r} without an API key; "
                "pass --api-key KEY or set POLYSTRATA_API_KEY / STRATA_API_KEY",
                exit_code=2,
            )

        target = args.target if args.target is not None else args.model_flag
        is_direct = bool(target) and args.model_flag is None and _is_direct_gguf_target(target)
        models: list[dict[str, Any]] | None = None
        entry: dict[str, Any] | None = None

        if not is_direct and target and args.model_flag is None:
            models = registry.discover_dirs(user_dirs.config_search_dirs(root, env=env_map))
            entry = registry.find(models, target)
            if entry is None and os.path.lexists(Path(target).expanduser()):
                is_direct = True

        if is_direct:
            assert target is not None
            first_shard, shards = normalize_shard_path(target)
            info = inspect_gguf_for_serve(first_shard, shards, terminal_root=root)
            companions = detect_companions(
                first_shard,
                shards,
                has_embedded_mtp=bool(info["has_embedded_mtp"]),
                mmproj_override=args.mmproj,
                draft_override=args.draft,
                no_draft=args.no_draft,
            )
            poly_exe, vision_exe = find_poly_engine(env_map, terminal_root=root)
            hw = dict(probe_hw() if probe_hw is not None else probe_hardware(env_map))
            gpu_selection = _resolve_gpu_selection(args.gpu, args.gpus, hw)
            defaults = choose_defaults(info, hw, context_override=args.context, kv_override=args.kv)
            host = args.host if args.host is not None else "127.0.0.1"
            port = _validate_port(args.port if args.port is not None else 8080)
            if not is_loopback_host(host) and not has_api_key:
                raise ServeError(
                    f"refusing to bind non-loopback host {host!r} without an API key; "
                    "pass --api-key KEY or set POLYSTRATA_API_KEY / STRATA_API_KEY",
                    exit_code=2,
                )

            cache_root = user_dirs.serve_cache_dir(env=env_map)
            planned_tok = str(cache_root / "<sha256>" / "tokenizer")
            cfg, cfg_warnings = build_ephemeral_config(
                first_shard=first_shard,
                poly_exe=poly_exe,
                vision_exe=vision_exe,
                tok_dir=Path(planned_tok),
                cache_dir=cache_root,
                info=info,
                defaults=defaults,
                companions=companions,
                port=port,
                no_draft=args.no_draft,
                gpu_selection=gpu_selection,
                backend=hw.get("backend"),
                env=env_map,
            )
            all_warnings = [*companions["warnings"], *defaults["warnings"], *cfg_warnings]
            server_script = root / "serve" / "server.py"
            server_cmd = [
                sys.executable,
                str(server_script),
                "--engine",
                "strata",
                "--config",
                "<ephemeral-config.json>",
                "--host",
                host,
                "--port",
                str(port),
            ]
            if args.dry_run:
                plan = _redact_plan(
                    mode="direct-gguf",
                    model_name=cfg["model_name"],
                    host=host,
                    port=port,
                    api_key_configured=has_api_key,
                    config=cfg,
                    warnings=all_warnings,
                    shards=shards,
                    tokenizer_planned=planned_tok,
                    hardware=hw,
                    server_cmd=server_cmd,
                )
                if args.json:
                    out_stream.write(json.dumps(plan, indent=2) + "\n")
                else:
                    out_stream.write(_format_plan_text(plan))
                return 0

            for w in all_warnings:
                err_stream.write(f"polystrata serve: warning: {w}\n")

            tok_dir = ensure_tokenizer(
                first_shard,
                cache_root,
                extract_fn=extract_tok,
                terminal_root=root,
            )
            cache_dir = tok_dir.parent
            cfg, _ = build_ephemeral_config(
                first_shard=first_shard,
                poly_exe=poly_exe,
                vision_exe=vision_exe,
                tok_dir=tok_dir,
                cache_dir=cache_dir,
                info=info,
                defaults=defaults,
                companions=companions,
                port=port,
                no_draft=args.no_draft,
                gpu_selection=gpu_selection,
                backend=hw.get("backend"),
                env=env_map,
            )
            child_env = _prepare_child_env(env_map, api_key)
            with tempfile.TemporaryDirectory(prefix="polystrata-serve-") as td:
                cfg_path = Path(td) / "model.json"
                cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
                cmd = [
                    sys.executable,
                    str(server_script),
                    "--engine",
                    "strata",
                    "--config",
                    str(cfg_path),
                    "--host",
                    host,
                    "--port",
                    str(port),
                ]
                return _run_foreground(cmd, child_env=child_env, cwd=root, runner=runner)

        # Installed model mode
        if models is None:
            models = registry.discover_dirs(user_dirs.config_search_dirs(root, env=env_map))
        if not target:
            if not models:
                raise ServeError(
                    "no installed model found. Run `polystrata setup` or `polystrata serve /path/to/model.gguf`.",
                    exit_code=2,
                )
            entry = models[0]
        elif entry is None:
            entry = registry.find(models, target)
            if entry is None:
                installed = ", ".join(m["id"] for m in models) or "none"
                raise ServeError(
                    f"no model named {target!r}. Installed: {installed}. "
                    "Run `polystrata setup` or `polystrata serve /path/to/model.gguf`.",
                    exit_code=2,
                )
        direct_only = [
            flag
            for flag, given in (
                ("--context", args.context is not None),
                ("--kv", args.kv is not None),
                ("--mmproj", args.mmproj is not None),
                ("--draft", args.draft is not None),
                ("--no-draft", bool(args.no_draft)),
                ("--gpu", args.gpu is not None),
                ("--gpus", args.gpus is not None),
            )
            if given
        ]
        if direct_only:
            raise ServeError(
                f"{', '.join(direct_only)} cannot be used when serving an installed model; "
                f"edit {entry['config']} or pass a .gguf path directly",
                exit_code=2,
            )
        if entry["status"] == "unavailable":
            raise ServeError(f"{entry['id']} cannot run: {entry['problem']}", exit_code=2)

        cfg_path = Path(entry["config"])
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise ServeError(f"cannot read config {cfg_path}: {exc}", exit_code=2) from exc
        if not isinstance(cfg_data, dict):
            raise ServeError(f"invalid config {cfg_path}: expected JSON object", exit_code=2)

        host = args.host if args.host is not None else str(cfg_data.get("host") or "127.0.0.1")
        cfg_port = cfg_data.get("port")
        default_port = int(cfg_port) if isinstance(cfg_port, int) and 1 <= cfg_port <= 65535 else 8080
        port = _validate_port(args.port if args.port is not None else default_port)
        if args.api_key is not None and explicit_no_key(args.api_key):
            effective_key_set = False
        else:
            effective_key_set = has_api_key or _has_effective_api_key(cfg_data.get("api_key"))
        if not is_loopback_host(host) and not effective_key_set:
            raise ServeError(
                f"refusing to bind non-loopback host {host!r} without an API key; "
                "pass --api-key KEY or set POLYSTRATA_API_KEY / STRATA_API_KEY",
                exit_code=2,
            )

        server_script = root / "serve" / "server.py"
        cmd = [
            sys.executable,
            str(server_script),
            "--engine",
            "strata",
            "--config",
            str(cfg_path),
            "--host",
            host,
            "--port",
            str(port),
        ]
        if args.dry_run:
            plan = _redact_plan(
                mode="installed-model",
                model_name=entry["id"],
                host=host,
                port=port,
                api_key_configured=effective_key_set,
                config=cfg_data,
                warnings=[],
                server_cmd=cmd,
            )
            if args.json:
                out_stream.write(json.dumps(plan, indent=2) + "\n")
            else:
                out_stream.write(_format_plan_text(plan))
            return 0

        child_env = _prepare_child_env(env_map, api_key)
        return _run_foreground(cmd, child_env=child_env, cwd=root, runner=runner)
    except ServeError as exc:
        err_stream.write(f"polystrata serve: {exc.message}\n")
        return exc.exit_code

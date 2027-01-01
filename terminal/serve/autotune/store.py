"""Stage 2: Atomic profile store (`~/.polystrata/autotune_profiles.json`) and opt-in config consumer.

Machine-readable `schema_version: 1` JSON directly consumable by `localmodels`, `Linger`,
`polystrata.py`, and `server.py --profile auto`.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

SCHEMA_VERSION = 1
DEFAULT_PROFILE_PATH = Path.home() / ".polystrata" / "autotune_profiles.json"

# Flags that take no following value token when deduplicating CLI args.
_BOOL_FLAGS = frozenset(
    {
        "--any-node",
        "--basinkv",
        "--basinkv-paged",
        "--basinkv-qsa",
        "--batch-mtp",
        "--check-stagger",
        "--cold-lut",
        "--cold-q2-lut",
        "--disable-wddm-cliff-cap",
        "--dmtp-full-window",
        "--draft-head-q4",
        "--draft-screen",
        "--dump-layers",
        "--hc-fp8",
        "--json-object",
        "--kv-block-cache",
        "--kv-sparse",
        "--kv-whole",
        "--leviathan",
        "--lock-experts",
        "--loop-bf16",
        "--metal-optimize",
        "--moe-agg",
        "--no-draft",
        "--no-gpu-experts",
        "--no-grammar",
        "--no-graphs",
        "--no-hc-fp8",
        "--no-loop-bf16",
        "--no-metal-optimize",
        "--no-moe-agg",
        "--no-pool-uncached",
        "--no-prompt-int8",
        "--no-radix-prefix",
        "--no-stage-fit",
        "--no-stochastic-mtp",
        "--no-tail-renorm",
        "--ple-direct",
        "--ple-mmap",
        "--pool-uncached",
        "--prefill-prefetch",
        "--prompt-int8",
        "--radix-prefix",
        "--serve",
        "--stage-fit",
        "--stochastic-mtp",
        "--swap-adaptive",
        "--tail-renorm",
        "--trace-events",
        "--vram-physical",
        "--vram-pool",
        "--vram-pool-physical",
    }
)

# Flags that consume two following value tokens.
_TWO_ARG_FLAGS = frozenset({"--control-vector-layer-range"})

_BASINKV_FLAGS = frozenset(
    {
        "--basinkv",
        "--basinkv-hot-quant",
        "--basinkv-kv-quant",
        "--basinkv-qsa",
        "--basinkv-paged",
        "--basinkv-pool-mib",
        "--basinkv-resident",
        "--basinkv-cap",
        "--basinkv-index",
        "--basinkv-alpha",
        "--basinkv-beta",
    }
)
_KV_BLOCK_FLAGS = frozenset({"--kv-block-cache", "--kv-block-stage-above"})

# Mutually exclusive CLI flag pairs/groups: when an override sets a key, conflicting keys in base are stripped.
_MUTEX_CONFLICTS: dict[str, frozenset[str]] = {
    "--kv": _BASINKV_FLAGS | frozenset({"--kv-sparse"}),
    "--basinkv": frozenset({"--kv", "--kv-resident", "--kv-whole", "--kv-sparse"}) | _KV_BLOCK_FLAGS,
    "--kv-sparse": frozenset({"--kv", "--kv-resident", "--kv-whole"}) | _BASINKV_FLAGS | _KV_BLOCK_FLAGS,
    "--kv-block-cache": frozenset({"--kv-resident", "--kv-whole", "--kv-sparse"}) | _BASINKV_FLAGS,
    "--kv-block-stage-above": frozenset({"--kv-resident", "--kv-whole", "--kv-sparse"}) | _BASINKV_FLAGS,
    "--kv-resident": frozenset({"--kv-whole", "--kv-sparse"}) | _BASINKV_FLAGS | _KV_BLOCK_FLAGS,
    "--kv-whole": frozenset({"--kv-resident", "--kv-sparse"}) | _BASINKV_FLAGS | _KV_BLOCK_FLAGS,
    "--ple-direct": frozenset({"--ple-mmap"}),
    "--ple-mmap": frozenset({"--ple-direct"}),
    "--pool-uncached": frozenset({"--no-pool-uncached"}),
    "--no-pool-uncached": frozenset({"--pool-uncached"}),
    "--metal-optimize": frozenset({"--no-metal-optimize"}),
    "--no-metal-optimize": frozenset({"--metal-optimize"}),
    "--hc-fp8": frozenset({"--no-hc-fp8"}),
    "--no-hc-fp8": frozenset({"--hc-fp8"}),
    "--no-draft": frozenset(
        {
            "--draft-model",
            "--dflash2",
            "--dmtp",
            "--dmtp-weights",
            "--dmtp-full-window",
            "--window",
            "--partial-window",
            "--mtp-window",
            "--leviathan",
            "--draft-screen",
            "--draft-head-q4",
            "--stochastic-mtp",
        }
    ),
    "--draft-model": frozenset({"--no-draft", "--dflash2", "--dmtp"}),
    "--dflash2": frozenset({"--no-draft", "--draft-model", "--dmtp"}),
    "--dmtp": frozenset({"--no-draft", "--draft-model", "--dflash2"}),
    "--window": frozenset({"--no-draft"}),
    "--partial-window": frozenset({"--no-draft"}),
    "--mtp-window": frozenset({"--no-draft"}),
}

# Give every --basinkv-* sub-flag the full BasinKV conflict set and auto-symmetrize all mutex relations
# so pinning ANY side of a pair in user_args blocks its conflicting counterpart cleanly.
for _bk_flag in _BASINKV_FLAGS:
    _MUTEX_CONFLICTS[_bk_flag] = _MUTEX_CONFLICTS.get(_bk_flag, frozenset()) | _MUTEX_CONFLICTS["--basinkv"]
_sym_build: dict[str, set[str]] = {k: set(v) for k, v in _MUTEX_CONFLICTS.items()}
for _k, _vs in list(_sym_build.items()):
    for _v in _vs:
        _sym_build.setdefault(_v, set()).add(_k)
_MUTEX_CONFLICTS = {k: frozenset(v - {k}) for k, v in _sym_build.items()}


@contextlib.contextmanager
def _store_lock(path: Path) -> Iterator[None]:
    """Cross-process advisory lock around profile store read-modify-write (POSIX flock + Windows msvcrt)."""
    lock_path = path.parent / f".{path.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import msvcrt

        with open(lock_path, "a+b") as f:
            locked = False
            deadline = time.monotonic() + 10.0
            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.05)
            try:
                yield
            finally:
                if locked:
                    try:
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
        return
    import fcntl

    with open(lock_path, "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def _parse_gpu_spec(raw_gpu: Any) -> Optional[list[int]]:
    """Normalize config `gpu` field (int, list[int], or comma-separated str) into GPU index list."""
    if isinstance(raw_gpu, int) and not isinstance(raw_gpu, bool):
        return [raw_gpu]
    if isinstance(raw_gpu, list) and raw_gpu and all(isinstance(x, int) and not isinstance(x, bool) for x in raw_gpu):
        return list(raw_gpu)
    if isinstance(raw_gpu, str) and raw_gpu.strip():
        parts = [p.strip() for p in raw_gpu.split(",") if p.strip()]
        if parts and all(p.isdigit() for p in parts):
            return [int(p) for p in parts]
    return None


def _resolve_component_exe(ref: str, cfg: Mapping[str, Any]) -> str:
    """Resolve `component:...` engine references via `strata_control.engine_component` when available, else return ref."""
    try:
        from strata_control import engine_component as ec

        if ec.is_reference(ref):
            expanded = ec.expand(ref, dict(cfg), full=False)
            if isinstance(expanded, str) and expanded and not ec.is_reference(expanded):
                p = Path(expanded)
                return str(p.resolve()) if p.exists() else expanded
    except Exception:
        pass
    return ref


def resolve_config_paths(cfg: Mapping[str, Any], config_path: Optional[str] = None) -> dict[str, Any]:
    """Resolve cwd, exe, model, draft_model, tokenizer, GPU list, max_context, and max_vram_mib identically for CLI & server."""
    cfg_dir = Path(config_path).resolve().parent if config_path else Path.cwd().resolve()
    raw_cwd = cfg.get("cwd")
    if isinstance(raw_cwd, str) and raw_cwd.strip():
        p_cwd = Path(raw_cwd)
        eff_cwd = p_cwd.resolve() if p_cwd.is_absolute() else (cfg_dir / p_cwd).resolve()
    else:
        eff_cwd = cfg_dir

    def _res(val: Any) -> str:
        if not isinstance(val, str) or not val.strip():
            return ""
        s = val.strip()
        if s.startswith("component:"):
            return _resolve_component_exe(s, cfg)
        p = Path(s)
        full = p if p.is_absolute() else (eff_cwd / p)
        try:
            return str(full.resolve()) if full.exists() else str(full.absolute())
        except OSError:
            return str(full)

    raw_exe = cfg.get("exe")
    exe_is_component = isinstance(raw_exe, str) and raw_exe.strip().startswith("component:")
    exe_str = _res(raw_exe) if isinstance(raw_exe, str) else ""
    tok_str = _res(cfg.get("tokenizer"))
    model_str = ""
    draft_str = ""
    has_ple = False
    max_context: Optional[int] = None
    config_max_vram_mib: Optional[int] = None
    has_layer_split = False
    c_args = [str(x) for x in (cfg.get("args") or [])]
    for i, tok in enumerate(c_args):
        key, eq_val = (tok.split("=", 1) if "=" in tok else (tok, None))
        val = eq_val if eq_val is not None else (c_args[i + 1] if i + 1 < len(c_args) else "")
        if key == "--model" and val and not model_str:
            model_str = _res(val)
        elif key in ("--draft-model", "--dflash2", "--dmtp") and val and not draft_str:
            draft_str = _res(val)
        elif key == "--ple-gguf":
            has_ple = True
        elif key in ("--max-context", "-c") and val.isdigit():
            max_context = int(val)
        elif key == "--max-vram-mib" and val.isdigit():
            config_max_vram_mib = int(val)
        elif key == "--layer-split":
            has_layer_split = True

    return {
        "cwd": str(eff_cwd),
        "exe": exe_str,
        "exe_ref": raw_exe.strip() if exe_is_component else "",
        "model": model_str,
        "draft_model": draft_str,
        "tokenizer": tok_str,
        "has_ple": has_ple,
        "gpus": _parse_gpu_spec(cfg.get("gpu")),
        "max_context": max_context,
        "config_max_vram_mib": config_max_vram_mib,
        "has_layer_split": has_layer_split,
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(5):
            try:
                os.replace(str(tmp_path), str(path))
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class ProfileStore:
    """Crash-safe JSON store for hardware-fingerprinted autotune profiles."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_PROFILE_PATH

    def load_all(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema_version": SCHEMA_VERSION, "profiles": {}}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not isinstance(raw.get("profiles"), dict):
                return {"schema_version": SCHEMA_VERSION, "profiles": {}}
            return raw
        except Exception:
            return {"schema_version": SCHEMA_VERSION, "profiles": {}}

    def get(self, fingerprint: str) -> Optional[dict[str, Any]]:
        doc = self.load_all()
        entry = doc.get("profiles", {}).get(fingerprint)
        if not isinstance(entry, dict):
            return None
        if entry.get("schema_version") != SCHEMA_VERSION:
            return None
        if not entry.get("verified", False):
            return None
        return entry

    def save(self, fingerprint: str, entry: Mapping[str, Any]) -> Path:
        with _store_lock(self.path):
            doc = self.load_all()
            doc["schema_version"] = SCHEMA_VERSION
            doc["updated_at_utc"] = _utc_now_iso()
            profiles = doc.setdefault("profiles", {})
            rec = dict(entry)
            rec["schema_version"] = SCHEMA_VERSION
            rec["fingerprint"] = fingerprint
            rec.setdefault("created_at_utc", _utc_now_iso())
            profiles[fingerprint] = rec
            _atomic_write_json(self.path, doc)
        return self.path

    def remove(self, fingerprint: str) -> bool:
        with _store_lock(self.path):
            doc = self.load_all()
            profiles = doc.get("profiles", {})
            if fingerprint not in profiles:
                return False
            del profiles[fingerprint]
            doc["updated_at_utc"] = _utc_now_iso()
            _atomic_write_json(self.path, doc)
        return True


def _flag_step(tokens: Sequence[str], idx: int) -> tuple[str, int]:
    """Return (canonical_flag_name, tokens_consumed) starting at `tokens[idx]`."""
    tok = tokens[idx]
    if not tok.startswith("--"):
        return "", 1
    if "=" in tok:
        return tok.split("=", 1)[0], 1
    key = tok
    if key in _TWO_ARG_FLAGS:
        step = 1
        if idx + 1 < len(tokens) and not tokens[idx + 1].startswith("--"):
            step += 1
        if idx + 2 < len(tokens) and not tokens[idx + 2].startswith("--"):
            step += 1
        return key, step
    if key in _BOOL_FLAGS:
        # Handle optional single value on --kv-block-cache [N] and --batch-mtp [on|off|auto]
        if key == "--kv-block-cache" and idx + 1 < len(tokens) and tokens[idx + 1].isdigit():
            return key, 2
        if key == "--batch-mtp" and idx + 1 < len(tokens) and tokens[idx + 1].lower() in ("on", "off", "auto"):
            return key, 2
        return key, 1
    return key, (2 if (idx + 1 < len(tokens) and not tokens[idx + 1].startswith("--")) else 1)


def _strip_flags(args: Sequence[str], drop_keys: set[str]) -> list[str]:
    out: list[str] = []
    tokens = [str(x) for x in args]
    j = 0
    while j < len(tokens):
        key, step = _flag_step(tokens, j)
        if key and key in drop_keys:
            j += step
        else:
            out.extend(tokens[j : j + step])
            j += step
    return out


def merge_cli_args(base_args: Sequence[str], override_args: Sequence[str]) -> list[str]:
    """Overlay `override_args` onto `base_args`, stripping matching and mutually exclusive flags."""
    ov = [str(x) for x in override_args]
    drop_keys: set[str] = set()
    i = 0
    while i < len(ov):
        key, step = _flag_step(ov, i)
        if key:
            drop_keys.add(key)
            drop_keys.update(_MUTEX_CONFLICTS.get(key, ()))
        i += step
    out = _strip_flags(base_args, drop_keys)
    out.extend(ov)
    return out


def _safe_is_dir(p: Path) -> bool:
    try:
        return p.is_dir()
    except OSError:
        return False


def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


def _safe_path_key(p: Path) -> str:
    try:
        from polystrata_cli import user_dirs as _user_dirs

        return _user_dirs.path_dedup_key(p)
    except Exception:
        pass
    try:
        return str(p.resolve())
    except OSError:
        return str(p)


def discover_companion_assets(model_path: str, *, extra_dirs: Sequence[Path] = ()) -> dict[str, Any]:
    """Auto-discover companion DFlash2/MTP drafters and PLE shards near `model_path` (fast, shallow scan)."""
    out: dict[str, Any] = {"draft_models": [], "draft_kind": {}, "has_ple": False, "ple_gguf": "", "ple_shard": ""}
    if not model_path:
        return out
    mp = Path(model_path)
    name_low = mp.name.lower()
    is_qwen4 = any(k in name_low for k in ("qwen4", "qwen3.6", "qwen36"))
    is_nemo = "nemochonk" in name_low
    is_inkling = "inkling" in name_low

    # Check split PLE shard beside model (e.g. -00002-of-00002.gguf for Qwen4, case-insensitive).
    if is_qwen4 and _safe_is_dir(mp.parent):
        if re.search(r"-00001-of-00002", mp.name, re.I):
            cand_name = re.sub(r"00001(-of-00002)", r"00002\1", mp.name, count=1, flags=re.I)
            s2 = mp.with_name(cand_name)
            if _safe_is_file(s2):
                out["has_ple"] = True
                out["ple_shard"] = str(s2)

    search_dirs: list[Path] = []
    if _safe_is_dir(mp.parent):
        search_dirs.append(mp.parent)
        if mp.parent.parent != mp.parent and _safe_is_dir(mp.parent.parent):
            search_dirs.append(mp.parent.parent)
    for d in extra_dirs:
        if d and _safe_is_dir(d):
            search_dirs.append(d)
    # Check #1680 persistent user data/models dirs BEFORE legacy PolyStrata-data folders (shallow only).
    std_subs: list[Path] = []
    try:
        from polystrata_cli import user_dirs as _user_dirs

        p_data = _user_dirs.persistent_data_dir()
        std_subs.extend([p_data, p_data / "dflash2", _user_dirs.persistent_models_dir()])
    except Exception:
        pass
    try:
        home_data = Path.home() / "PolyStrata-data"
        std_subs.extend([home_data / "dflash2", home_data / "models"])
    except Exception:
        pass
    try:
        std_subs.append(Path(__file__).resolve().parents[3] / "PolyStrata-data" / "dflash2")
    except OSError:
        pass
    for sub in std_subs:
        if _safe_is_dir(sub):
            search_dirs.append(sub)

    seen_dirs: set[str] = set()
    found_drafts: list[tuple[int, int, str, str]] = []  # (priority, dir_idx, path_str, kind)
    seen_paths: set[str] = set()
    model_key = _safe_path_key(mp) if _safe_is_file(mp) else ""

    def _add(prio: int, dir_idx: int, p: Path, kind: str) -> None:
        key = _safe_path_key(p)
        if key not in seen_paths and key != model_key:
            seen_paths.add(key)
            found_drafts.append((prio, dir_idx, str(p), kind))

    def _is_dflash_dir(d: Path) -> bool:
        if not _safe_is_file(d / "config.json"):
            return False
        if _safe_is_file(d / "model.safetensors"):
            return True
        try:
            return any(d.glob("*.safetensors"))
        except OSError:
            return False

    for dir_idx, base in enumerate(search_dirs):
        rkey = _safe_path_key(base)
        if rkey in seen_dirs:
            continue
        seen_dirs.add(rkey)
        try:
            entries = list(base.iterdir())
        except OSError:
            continue
        for item in entries:
            ilow = item.name.lower()
            if _safe_is_file(item) and ilow.endswith(".gguf"):
                if is_nemo and "mtp" in ilow and "nemochonk" in ilow:
                    _add(1, dir_idx, item, "mtp_gguf")
                elif is_inkling and ("dspark" in ilow or "draft" in ilow or "mtp" in ilow):
                    _add(1, dir_idx, item, "mtp_gguf")
                elif ("mtp" in ilow or "draft" in ilow) and not is_qwen4:
                    # Match family prefix when generic
                    stem_head = name_low.split("-")[0]
                    if stem_head and len(stem_head) >= 4 and stem_head in ilow:
                        _add(2, dir_idx, item, "mtp_gguf")
                if is_qwen4 and "ple" in ilow and not out["ple_gguf"]:
                    out["has_ple"] = True
                    out["ple_gguf"] = str(item)
            elif _safe_is_dir(item) and is_qwen4:
                if any(k in ilow for k in ("dflash", "dblaze", "dmtp")):
                    if _is_dflash_dir(item):
                        prio = 1 if ("dblaze" in ilow or "dflash2" in ilow) else 2
                        kind = "dmtp" if "dmtp" in ilow else "dflash2"
                        _add(prio, dir_idx, item, kind)
                    else:
                        # One shallow child level (e.g. dflash2/RadixArk--Qwen4-DFlash2/)
                        try:
                            for sub in item.iterdir():
                                if _safe_is_dir(sub) and _is_dflash_dir(sub):
                                    slow = sub.name.lower()
                                    prio = 1 if ("dblaze" in slow or "dflash2" in slow) else 2
                                    kind = "dmtp" if "dmtp" in slow else "dflash2"
                                    _add(prio, dir_idx, sub, kind)
                        except OSError:
                            pass

    found_drafts.sort(key=lambda t: (t[0], t[1], t[2]))
    out["draft_models"] = [p for _, _, p, _ in found_drafts]
    out["draft_kind"] = {p: k for _, _, p, k in found_drafts}
    return out


def discover_installed_config(terminal_root: Path, model_query: Optional[str] = None) -> Optional[Path]:
    """Find an installed `strata-*.json` run config for zero-arg `polystrata tune`."""
    candidates: list[tuple[int, int, str, str, Path]] = []
    try:
        from polystrata_cli import user_dirs as _user_dirs

        raw_roots = list(_user_dirs.config_search_dirs(terminal_root))
    except Exception:
        raw_roots = [terminal_root]
    try:
        raw_roots.append(Path.cwd())
    except OSError:
        pass
    search_roots: list[Path] = []
    seen_roots: set[str] = set()
    for r in raw_roots:
        rk = _safe_path_key(r)
        if rk not in seen_roots:
            seen_roots.add(rk)
            search_roots.append(r)

    seen_files: set[str] = set()
    for root_idx, root in enumerate(search_roots):
        try:
            matches = sorted(root.glob("strata-*.json"))
        except OSError:
            continue
        for p in matches:
            if p.name.endswith(".shared-settings.json"):
                continue
            fk = _safe_path_key(p)
            if fk in seen_files:
                continue
            seen_files.add(fk)
            try:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            if not isinstance(data, dict) or not data.get("exe"):
                continue
            paths = resolve_config_paths(data, str(p))
            exe_name = Path(paths["exe"]).name.lower() if paths["exe"] else ""
            is_poly = "strata-poly" in exe_name or data.get("engine") == "poly"
            if model_query:
                q = model_query.lower()
                hay = f"{p.stem} {data.get('model_name', '')} {paths['model']}".lower()
                if q not in hay:
                    continue
            # Prefer runnable configs (exe & model exist), strata-poly over legacy strata,
            # and strictly preserve config_search_dirs() precedence (POLYSTRATA_CONFIG_DIR > persistent > terminal_root > cwd).
            runnable = bool(
                paths["exe"]
                and _safe_is_file(Path(paths["exe"]))
                and paths["model"]
                and _safe_is_file(Path(paths["model"]))
            )
            exists_bonus = 0 if runnable else 2
            poly_bonus = 0 if is_poly else 1
            candidates.append((exists_bonus + poly_bonus, root_idx, p.name, str(p), p))
    if not candidates:
        return None
    candidates.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    return candidates[0][4]


def select_profile_track(profile: Mapping[str, Any], preset: str = "auto") -> Mapping[str, Any]:
    """Select the effective track (`best_lossless` / `best_max_speed` / active) from a v2 or v1 profile entry."""
    if not isinstance(profile, Mapping):
        return {}
    tracks = profile.get("tracks")
    if isinstance(tracks, Mapping):
        if preset == "lossless" and isinstance(tracks.get("best_lossless"), Mapping):
            t = tracks["best_lossless"]
            if t.get("verified") and not t.get("rollback_to_default"):
                return t
            return {}
        if preset in ("max-speed", "max_speed") and isinstance(tracks.get("best_max_speed"), Mapping):
            t = tracks["best_max_speed"]
            if t.get("verified") and not t.get("rollback_to_default"):
                return t
            # Fall back to best_lossless if max_speed didn't beat lossless or wasn't verified.
            t_ll = tracks.get("best_lossless")
            if isinstance(t_ll, Mapping) and t_ll.get("verified") and not t_ll.get("rollback_to_default"):
                return t_ll
            return {}
    return profile


def _validate_referenced_paths(args: Sequence[str]) -> bool:
    """Verify any file/dir path referenced by profile args (--draft-model, --dflash2, --ple-gguf) still exists."""
    tokens = [str(x) for x in args]
    path_flags = {"--draft-model", "--dflash2", "--dmtp", "--ple-gguf"}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        key, eq_val = (tok.split("=", 1) if "=" in tok else (tok, None))
        if key in path_flags:
            val = eq_val if eq_val is not None else (tokens[i + 1] if i + 1 < len(tokens) else "")
            if val and not Path(val).exists():
                return False
        _, step = _flag_step(tokens, i)
        i += step
    return True


def _capture_pinned_user_args(cfg: Mapping[str, Any]) -> list[str]:
    """Return all user-pinned CLI flags from `user_args` plus hand-edited diffs (`args` vs `args_written`)."""
    try:
        from strata_control import user_args as _ua

        captured = _ua.capture(dict(cfg))
        if isinstance(captured, list):
            return [str(x) for x in captured]
    except Exception:
        pass
    raw = cfg.get("user_args")
    return [str(x) for x in raw] if isinstance(raw, list) else []


def effective_profile_args(
    cfg: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    preset: str = "auto",
) -> list[str]:
    """Compute the exact profile CLI args that will be applied to `cfg` after filtering user-pinned conflicts."""
    selected = select_profile_track(profile, preset=preset)
    if not selected or not selected.get("verified") or selected.get("rollback_to_default"):
        return []
    rec_args = selected.get("recommended_args") or []
    if not isinstance(rec_args, list) or not rec_args:
        return []
    rec_str = [str(x) for x in rec_args]
    if not _validate_referenced_paths(rec_str):
        return []
    pinned_toks = _capture_pinned_user_args(cfg)
    if not pinned_toks:
        return rec_str
    pinned_keys: set[str] = set()
    ui = 0
    while ui < len(pinned_toks):
        ukey, ustep = _flag_step(pinned_toks, ui)
        if ukey:
            pinned_keys.add(ukey)
            pinned_keys.update(_MUTEX_CONFLICTS.get(ukey, ()))
        ui += ustep
    return _strip_flags(rec_str, pinned_keys) if pinned_keys else rec_str


def effective_profile_env(
    cfg: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    preset: str = "auto",
    environ: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Compute the exact profile env overrides that will be applied to `cfg`.

    Preserves both explicit pins in `cfg["env"]` and explicit shell overrides in `os.environ`
    (or `environ` when supplied) so default-on `--profile auto` never clobbers manual env vars.
    """
    selected = select_profile_track(profile, preset=preset)
    if not selected or not selected.get("verified") or selected.get("rollback_to_default"):
        return {}
    rec_args = selected.get("recommended_args") or []
    if isinstance(rec_args, list) and rec_args:
        rec_str = [str(x) for x in rec_args]
        if not _validate_referenced_paths(rec_str):
            return {}
    rec_env = selected.get("recommended_env") or {}
    if not isinstance(rec_env, Mapping) or not rec_env:
        return {}
    user_shell_env = os.environ if environ is None else environ
    raw_cfg_env = cfg.get("env")
    existing_cfg_env = {str(k) for k in raw_cfg_env.keys()} if isinstance(raw_cfg_env, Mapping) else set()
    eff: dict[str, str] = {}
    for k, v in rec_env.items():
        if v is None:
            continue
        ks = str(k)
        if ks in existing_cfg_env or ks in user_shell_env:
            continue
        eff[ks] = str(v)
    return eff


def apply_profile_to_config(
    cfg: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    preset: str = "auto",
    environ: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Non-destructively return a copy of `cfg` with verified profile args/env applied.

    Explicit flags pinned by the user in `cfg["user_args"]` OR hand-edited in `cfg["args"]`
    relative to `cfg["args_written"]` are ALWAYS preserved: any profile flag that matches or
    conflicts with a pinned flag is filtered out before merging so default-on `--profile auto`
    never silently clobbers manual overrides. Explicit env vars pinned in `cfg["env"]` or set in
    the user's shell environment (`environ` / `os.environ`) are likewise preserved.
    Safely refuses to apply if any referenced sidecar path (--draft-model/--dflash2/--dmtp/--ple-gguf)
    has been removed since tuning.
    """
    out = dict(cfg)
    selected = select_profile_track(profile, preset=preset)
    if not selected or not selected.get("verified") or selected.get("rollback_to_default"):
        return out
    rec_args = selected.get("recommended_args") or []
    if isinstance(rec_args, list) and rec_args:
        rec_str = [str(x) for x in rec_args]
        if not _validate_referenced_paths(rec_str):
            return out
        eff_rec = effective_profile_args(out, profile, preset=preset)
        if eff_rec:
            out["args"] = merge_cli_args(out.get("args") or [], eff_rec)
    eff_env = effective_profile_env(cfg, profile, preset=preset, environ=environ)
    if eff_env:
        env = dict(out.get("env") or {})
        env.update(eff_env)
        out["env"] = env
    return out

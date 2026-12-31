"""serve/models.py - the models this installation has, and what each one is.

A model is a run config: a strata-<name>.json that setup wrote, with the engine, its arguments and the tokenizer.
The registry lists them.  What a model is comes from its own file where it has one (a GGUF says its architecture,
its size, its context and whether it carries a draft block), and models.json in the same folder may add to that
or correct it: an object of model names, each with any of the keys of an entry.

    {"qwen3.6-35b-a3b": {"display_name": "Qwen3.6 35B-A3B", "notes": "the daily one"}}

Nothing here starts or stops an engine: that is the server's (Service.switch_model).
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from strata_control import user_args  # noqa: E402

# what an architecture is run by, and what the registry calls it
BACKENDS = {
    "qwen4exp": "qwen4exp",
    "glm5-next": "glm5-next", "glm5next": "glm5-next",
    "qwen35moe": "qwen35moe",
    "clover_moe": "clover_moe",
    "qwen3next": "qwen3next",   # Qwen3-Next 80B-A3B: Qwen35's layers from a file with one fused beta/alpha (qwen3next.cpp)
    "gemma4": "gemma4",
    "deepseek4": "deepseek4",
    "lfm2moe": "lfm2moe",
    "flint": "flint",
    "kolibri1": "kolibri1",
    "laguna": "laguna",
    "inkling2_loop": "inkling2_loop",
    "inkling2": "inkling2_loop",   # Unsloth's top-level files: the same engine (inkling2.cpp)
    "nemochonk": "nemochonk",      # Mistral 5 Nano (NemoChonk): strata-poly's Nemochonk engine
    "muse-glimmer": "muse-glimmer",
    "muse_glimmer": "muse-glimmer",
}
# a routed expert's tensors: they stay in the file and are held in VRAM as far as it has room
EXPERT = re.compile(r"\.ffn_(gate|up|down|gate_up)_exps\.weight$")
_seen: dict = {}   # (path, size, mtime) -> what the file says


def _arg(args: list, flag: str):
    """The value after `flag` in an engine's argument list, or None."""
    return args[args.index(flag) + 1] if flag in args[:-1] else None


def _gguf(path: Path) -> dict:
    """What a GGUF says of itself: read once per file as it is now."""
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key in _seen:
        return _seen[key]
    from gguf_reader import GGUFFile
    g = GGUFFile(path)
    m = g.metadata
    arch = str(m.get("general.architecture") or "")
    dense = experts = 0
    for t in g.tensors:
        n = t.expected_bytes() or 0
        if EXPERT.search(t.name):
            experts += n
        else:
            dense += n
    # a split file's other parts hold most of the experts: the first part's sizes are then a lower bound
    parts = int(m.get("split.count") or 1)
    out = {
        "backend": BACKENDS.get(arch, arch or "unknown"),
        "runnable": arch in BACKENDS,
        "display_name": m.get("general.name") or m.get("general.basename"),
        "size_label": m.get("general.size_label"),
        "context_trained": m.get(arch + ".context_length"),
        "layers": m.get(arch + ".block_count"),
        "experts": m.get(arch + ".expert_count"),
        "experts_used": m.get(arch + ".expert_used_count"),
        "mtp": bool(m.get(arch + ".nextn_predict_layers")),
        "dense_bytes": dense, "expert_bytes": experts, "parts": parts,
        "split_no": m.get("split.no", 0),
        "types": g.by_type(),
    }
    _seen[key] = out
    return out


def _companions(path: Path, g: dict, args: list, cwd: Path):
    """Files the engine needs beside the model. Their presence can change while the first header stays cached."""
    ple = _arg(args, "--ple-gguf") if g["backend"] == "qwen4exp" else None
    if ple:
        yield cwd / ple  # a standalone table, even if its name looks like part of another split
    extras = [cwd / value for flag, value in zip(args, args[1:]) if flag == "--shard"]
    if extras:
        yield from extras
        return

    m = re.search(r"-([0-9]{5})-of-([0-9]{5})\.gguf$", path.name)
    if not m:
        return
    number, count = map(int, m.groups())
    if not 1 <= number <= count:
        return
    # --native expands any numbered filename. strata-poly's Shards uses the first file's metadata too.
    last = count
    if "--model" in args:
        if number != 1 or g["split_no"] != 0 or g["parts"] != count:
            return
        if ple:
            last -= 1  # only the tail can be absent with --ple-gguf
    for i in range(1, last + 1):
        if i != number:
            yield path.with_name(f"{path.name[:m.start()]}-{i:05d}-of-{count:05d}.gguf")


def _params(label) -> tuple[str | None, str | None]:
    """("35B", "3B") from a size label like "35B-A3B": all the parameters, and the ones a token uses."""
    m = re.match(r"^(\d+(?:\.\d+)?[BMK])(?:-A(\d+(?:\.\d+)?[BMK]))?", str(label or ""), re.I)
    return (m.group(1), m.group(2)) if m else (None, None)


def _quant(name: str, types: dict) -> str | None:
    """The quantization a file's name states (UD-Q3_K_M, 3.0bit, ...), or else its most common tensor type."""
    m = re.search(r"((?:UD-)?I?Q\d[A-Z0-9_]*|\d(?:\.\d)?bit[\w-]*|APEX[\w-]*|BF16|F16)", name, re.I)
    if m:
        return m.group(1)
    quantized = [t for t in types if t not in ("F32", "F16", "BF16")]
    return quantized[0] if quantized else None


def _aliases(value) -> list[str]:
    """The config's other names for the model (#297: a list, or one comma-separated string); [] for anything else."""
    if isinstance(value, str):
        value = value.split(",")
    return [x.strip() for x in value if isinstance(x, str) and x.strip()] if isinstance(value, list) else []


def describe(config: Path) -> dict | None:
    """The registry's entry for a run config, or None when the file is not one."""
    try:
        cfg = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict) or not cfg.get("exe") or not isinstance(cfg.get("args"), list):
        return None
    args = [str(a) for a in cfg["args"]]
    cwd = Path(cfg.get("cwd") or ROOT)
    # Use the same overrides for the model files and context as at startup (server.engine_args).
    file_args = user_args.merge(args, user_args.capture(cfg)) if cfg.get("user_args") else args
    model = _arg(file_args, "--model") or _arg(file_args, "--native")
    path = (cwd / model) if model and not Path(model).is_absolute() else Path(model) if model else None
    exe = Path(cfg["exe"]) if Path(cfg["exe"]).is_absolute() else cwd / cfg["exe"]
    ctx = _arg(file_args, "--max-context") or _arg(file_args, "--ctx")
    try:
        context = int(ctx) if ctx and ctx.isdigit() else None
    except ValueError:  # Some digit strings (e.g. superscripts) cannot be read by int().
        context = None
    e = {
        "id": str(cfg.get("model_name") or Path(config).stem.replace("strata-", "", 1)),
        "config": str(config),
        "display_name": None, "backend": "qwen4exp", "path": str(path) if path else None,
        "quantization": None, "params_total": None, "params_active": None,
        "context": context,
        "multimodal": bool(cfg.get("vision")),
        "aliases": _aliases(cfg.get("aliases")),
        "mtp": bool(_arg(args, "--draft-model")) and "--no-draft" not in args,
        "ram_gb": None, "vram_gb": None,
        "status": "available", "problem": None,
    }
    tok = Path(cfg.get("tokenizer") or "")
    if not exe.exists():
        e["status"], e["problem"] = "unavailable", f"the engine is missing ({exe})"
    elif not (tok / "vocab.json").exists():
        e["status"], e["problem"] = "unavailable", f"the tokenizer is missing ({tok})"
    if path is not None and path.suffix == ".gguf":
        if not path.exists():
            e["status"], e["problem"] = "unavailable", f"the model file is missing ({path})"
        else:
            try:
                g = _gguf(path)
                missing = next((p for p in _companions(path, g, file_args, cwd) if not p.is_file()), None)
            except (OSError, ValueError, KeyError) as err:
                e["status"], e["problem"] = "unavailable", f"the model file cannot be read ({err})"
            else:
                e["backend"] = g["backend"]
                e["display_name"] = g["display_name"]
                e["params_total"], e["params_active"] = _params(g["size_label"])
                e["quantization"] = _quant(path.name, g["types"])
                e["mtp"] = (e["mtp"] or g["mtp"]) and "--no-draft" not in args
                if g["parts"] == 1:
                    # the file is read in place: all of it is file cache at most, and VRAM holds the dense
                    # weights whole and the experts as far as the card has room
                    e["ram_gb"] = round((g["dense_bytes"] + g["expert_bytes"]) / 1e9, 1)
                    e["vram_gb"] = {"least": round(g["dense_bytes"] / 1e9 + 1.0, 1),
                                    "all": round((g["dense_bytes"] + g["expert_bytes"]) / 1e9 + 1.0, 1)}
                if not g["runnable"]:
                    e["status"], e["problem"] = "unavailable", f"no engine here runs a '{g['backend']}' model"
                elif missing is not None and e["status"] == "available":
                    e["status"], e["problem"] = "unavailable", f"the model shard is missing ({missing})"
    # the name setup gave it, else the file's own (a file's can be a converter's leftover), else the id
    e["display_name"] = cfg.get("display_name") or e["display_name"] or e["id"]
    return e


_PROTECTED_OVERRIDE_KEYS = frozenset({"id", "config", "status", "problem"})


def _dir_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def discover_dirs(roots: Sequence[Path]) -> list[dict]:
    """Read-only model discovery across directories in priority order (first dir wins).

    Within each directory, newer ``strata-*.json`` files win over older ones with the same id
    (tie-broken deterministically by filename). ``models.json`` overrides are merged across
    directories with higher-priority directories winning on conflicting keys.
    """
    deduped: list[Path] = []
    seen_dirs: set[str] = set()
    for raw_root in roots:
        root = Path(raw_root)
        key = _dir_key(root)
        if key not in seen_dirs:
            seen_dirs.add(key)
            deduped.append(root)

    merged_overrides: dict[str, dict] = {}
    for root in reversed(deduped):
        try:
            extra = json.loads((root / "models.json").read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(extra, dict):
            continue
        for model_id, fields in extra.items():
            if not isinstance(fields, dict):
                continue
            target = merged_overrides.setdefault(model_id, {})
            for k, v in fields.items():
                if k not in _PROTECTED_OVERRIDE_KEYS:
                    target[k] = v

    out: dict[str, dict] = {}
    for root in deduped:
        if not root.is_dir():
            continue
        candidates: list[tuple[float, Path]] = []
        for p in root.glob("strata-*.json"):
            if p.name.endswith(".shared-settings.json"):
                continue
            try:
                mtime = p.stat().st_mtime
            except OSError:
                continue
            candidates.append((mtime, p))
        candidates.sort(key=lambda item: (-item[0], item[1].name))
        for _mtime, p in candidates:
            e = describe(p)
            if e is None or e["id"] in out:
                continue
            more = merged_overrides.get(e["id"])
            if more:
                e.update(more)
            out[e["id"]] = e
    return sorted(out.values(), key=lambda e: e["id"])


def discover(root: Path = ROOT) -> list[dict]:
    """Every model of the installation, by name.  Two configs of one name: the newer file is the model."""
    return discover_dirs([Path(root)])


def find(models: list[dict], name: str) -> dict | None:
    """A model by its name, by a config file's name, or by the one name that contains what was typed."""
    name = name.strip()
    low = name.lower()
    for e in models:
        if low in (e["id"].lower(), Path(e["config"]).name.lower(), Path(e["config"]).stem.lower()):
            return e
    close = [e for e in models if low and low in e["id"].lower()]
    return close[0] if len(close) == 1 else None


def resolve(models: list[dict], name) -> dict | None:
    """#38: the model a request's `model` names: its name, one of its aliases or its config file's name, exactly (case
    aside).  Never a part of a name, as find() takes: a client must not start a switch by a name that only looks
    like one of them."""
    if not isinstance(name, str) or not name.strip():
        return None
    low = name.strip().lower()
    for e in models:
        config = Path(e["config"])
        if low in (e["id"].lower(), config.name.lower(), config.stem.lower(), *(a.lower() for a in e.get("aliases", ()))):
            return e
    return None


def line(e: dict, current: str | None = None) -> str:
    """One line of a listing."""
    size = "-".join(x for x in (e["params_total"], "A" + e["params_active"] if e["params_active"] else None) if x)
    vram = e["vram_gb"]
    need = f"VRAM {vram['least']:g}-{vram['all']:g} GB, file {e['ram_gb']:g} GB" if vram else ""
    mark = "*" if e["id"] == current else " "
    what = ", ".join(x for x in (size, e["quantization"], e["backend"], f"context {e['context']}" if e["context"] else "",
                                 "images" if e["multimodal"] else "", "MTP" if e["mtp"] else "", need) if x)
    tail = "" if e["status"] != "unavailable" else f"  [{e['problem']}]"
    return f"{mark} {e['id']:28s} {what}{tail}"


def main() -> int:
    for e in discover():
        print(line(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())

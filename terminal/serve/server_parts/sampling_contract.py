"""Single source of truth for PolyStrata sampling defaults, engine capabilities, and GEN wire serialization.

Layer A of the PolyStrata quality governance contract:
- Unified architecture alias normalization (`canonical_arch`) and full-family `ARCH_SAMPLING_REGISTRY`
  covering every architecture supported by `engine/src/poly/model_probe.hpp` and `terminal/setup.py`,
  with a safe non-greedy fallback (`GENERIC_SAFE_SAMPLING`) for unknown third-party GGUFs.
- Explicit `EngineCapabilities` matrix separating `strata-poly`, upstream `strata` (0-byte diff;
  treats `penalty_last_n <= 0` as disabled in `coupled_draft.hpp`), `split`, and `hy4`.
- Single request/default resolution entrypoint (`resolve_default_sampling` / `resolve_request_sampling`)
  used across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/props` (no `mtp_greedy`).
- Capability-aware wire serialization (`serialize_sampling_keys`, `serialize_pen_from_key`) ensuring
  omitted `top_k` on `strata-poly` emits `top_k=0` when `T > 0` (preventing `sampler.hpp`'s default
  `top_k=20` truncation), active penalties default to `penalty_last_n=-1` on `strata-poly` (coupled
  atomically with `pen_from` in `sampler.hpp`/`main.cpp`), and upstream `strata`/`split`/`hy4` never
  receive `penalty_last_n=-1`.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from serve import hy4_kind, logit_bias as bias_api
from serve.server_parts.base import (
    GRAMMAR_BAN_KEY,
    GRAMMAR_KEY,
    GRAMMAR_REPLAY_KEY,
    GRAMMAR_TOOL_KEY,
    GRAMMAR_TRIG_KEY,
    HOLD_KEY,
)
from serve.server_parts.core import allowed_ids, top_logprobs

TOP_K_INT32_MAX = 2_147_483_647
THINK_BUDGET_KEY = "_strata_think_budget"
PEN_FROM_KEY = "_strata_pen_from"

NON_POLY_PENALTY_WINDOW_MIN = 256
NON_POLY_PENALTY_WINDOW_MAX = 4096

_GTRIG_RE = re.compile(r"\d+(?::\d+)?")
_GBAN_RE = re.compile(r"\d+(?:,\d+)*")
_GTOOL_RE = re.compile(r"\d+:\d+")

# Map known GGUF / config architecture spellings onto canonical keys in ARCH_SAMPLING_REGISTRY.
ARCH_ALIASES: dict[str, str] = {
    "qwen4": "qwen4exp",
    "glm5next": "glm5-next",
    "glm5_next": "glm5-next",
    "muse_glimmer": "muse-glimmer",
    "museglimmer": "muse-glimmer",
    "inkling2_loop": "inkling2",
    "inkling2-loop": "inkling2",
    "clover-moe": "clover_moe",
    "hy4-flash": "hy4flash",
    "hy4_flash": "hy4flash",
}

# Safe non-greedy fallback for unknown third-party GGUF architectures (never silent T=0).
GENERIC_SAFE_SAMPLING: dict[str, float] = {"temperature": 0.7, "top_p": 0.9}

# The card's penalties: an explicit greedy request (temperature <= 0) must not inherit them.
CARD_PENALTIES = ("presence_penalty", "frequency_penalty", "repetition_penalty")
SAMPLING_PARAM_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
)

# Model-card sampling defaults keyed by canonical architecture.
# Preserves all validated existing model-card recipes (`qwen4exp`, `qwen35moe`, `hy4flash`, `nemochonk`)
# and covers every architecture supported by `engine/src/poly/model_probe.hpp` and `terminal/setup.py`.
ARCH_SAMPLING_REGISTRY: dict[str, dict[str, dict[str, float | int]]] = {
    # Qwen3.8-Flash-Next / Qwen4-35B-A3B (and Gyro, same base family)
    "qwen4exp": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
    },
    # Qwen3.6-35B-A3B / Ornith / Groot / Tiel / MiniCPM-V (MiniCPM-o overrides via MINICPMO_SAMPLING)
    "qwen35moe": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
    },
    # Clover-35B-A3B-Preview
    "clover_moe": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    },
    # Qwen3-Next 80B-A3B
    "qwen3next": {
        "thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    },
    # Tencent Hy4-Flash (HY-4-Flash-200B)
    "hy4flash": {
        "thinking": {"temperature": 0.9, "top_p": 1.0},
        "instruct": {"temperature": 0.9, "top_p": 1.0},
    },
    # Mistral 5 Nano (NemoChonk): Mistral's documented recipe (top_p 0.95 loops)
    "nemochonk": {
        "thinking": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
        "instruct": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
    },
    # GLM 5.3 Flash
    "glm5-next": {
        "thinking": {"temperature": 1.0, "top_p": 0.95},
        "instruct": {"temperature": 0.7, "top_p": 0.95},
    },
    # DeepSeek V4 Flash
    "deepseek4": {
        "thinking": {"temperature": 0.6, "top_p": 0.95},
        "instruct": {"temperature": 0.7, "top_p": 0.95},
    },
    # Gemma 4 26B-A4B
    "gemma4": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
        "instruct": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    },
    # LFM2.5-24B-A2B
    "lfm2moe": {
        "thinking": {"temperature": 0.7, "top_p": 0.9},
        "instruct": {"temperature": 0.7, "top_p": 0.9},
    },
    # Flint 40B-A2.5B (docs/FLINT.md: model card suggests temperature 1.0, top_p 0.95, top_k 20)
    "flint": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    },
    # Kolibri 1
    "kolibri1": {
        "thinking": {"temperature": 0.7, "top_p": 0.9},
        "instruct": {"temperature": 0.7, "top_p": 0.9},
    },
    # Inkling 2 Mini (documented recommended sampling sets top_k=0)
    "inkling2": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
        "instruct": {"temperature": 0.7, "top_p": 0.9, "top_k": 0},
    },
    # Meta Muse-Glimmer-1.5-30B
    "muse-glimmer": {
        "thinking": {"temperature": 1.0, "top_p": 0.95},
        "instruct": {"temperature": 0.7, "top_p": 0.9},
    },
    # Laguna
    "laguna": {
        "thinking": {"temperature": 0.7, "top_p": 0.9},
        "instruct": {"temperature": 0.7, "top_p": 0.9},
    },
}

# Backward-compatible alias exported by http_api.py and server.py.
MODEL_CARD_SAMPLING = ARCH_SAMPLING_REGISTRY


def canonical_arch(raw: str | None) -> str | None:
    """Normalize a GGUF/config architecture name (strip, lowercase, collapse known aliases)."""
    if not isinstance(raw, str):
        return None
    norm = raw.strip().lower()
    if not norm:
        return None
    return ARCH_ALIASES.get(norm, norm)


def resolve_config_model_arch(cfg: dict, *, poly: bool) -> str | None:
    """Resolve `model_arch` from a run config dict without suppressing `strata-poly` architectures.

    - Any explicit `cfg["arch"]` is normalized via `canonical_arch()` and preserved for all engines.
    - Only upstream `strata` (`poly=False`) defaults an omitted `arch` to `"qwen4exp"`.
    - A third-party `strata-poly` config omitting `arch` stays `None` here and resolves at runtime
      from `engine.info["arch"]` or falls back to `GENERIC_SAFE_SAMPLING` (never silent `T=0`).
    """
    raw = canonical_arch(cfg.get("arch") if isinstance(cfg, dict) else None)
    if raw is not None:
        return raw
    return None if poly else "qwen4exp"


def resolve_service_arch(service) -> str | None:
    """Resolve canonical architecture from `service.model_arch`, then live `engine.arch` / `engine.info["arch"]`."""
    candidates: list = [getattr(service, "model_arch", None)]
    eng = getattr(service, "engine", None)
    if eng is not None:
        candidates.append(getattr(eng, "arch", None))
        info = getattr(eng, "info", None)
        if isinstance(info, dict):
            candidates.append(info.get("arch"))
        raw_engines = getattr(eng, "engines", None)
        if isinstance(raw_engines, (list, tuple)):
            for sub in raw_engines:
                if sub is None:
                    continue
                candidates.append(getattr(sub, "arch", None))
                s_info = getattr(sub, "info", None)
                if isinstance(s_info, dict):
                    candidates.append(s_info.get("arch"))
        dec = getattr(eng, "decode", None)
        if dec is not None and not callable(dec):
            candidates.append(getattr(dec, "arch", None))
            d_info = getattr(dec, "info", None)
            if isinstance(d_info, dict):
                candidates.append(d_info.get("arch"))
    for cand in candidates:
        canon = canonical_arch(cand)
        if canon is not None:
            return canon
    return None


@dataclass(frozen=True)
class EngineCapabilities:
    """Explicit wire-protocol capability matrix for sampling and repetition penalties."""

    poly: bool
    split: bool = False
    hy4: bool = False
    supports_pen_from: bool = True
    supports_penalty_last_n_all: bool = False
    supports_exact_top_k: bool = False


def engine_capabilities(
    *,
    poly: bool,
    split: bool = False,
    hy4: bool = False,
    exact_top_k: bool | None = None,
) -> EngineCapabilities:
    """Construct the canonical `EngineCapabilities` for an engine kind.

    - `split` / `hy4`: no `pen_from`, no `penalty_last_n=-1`, no exact `top_k`.
    - `strata-poly` (`poly=True`): `supports_pen_from=True`, `supports_penalty_last_n_all=True`,
      and `supports_exact_top_k=True` by default (unless explicitly overridden to `False`).
    - Upstream `strata` (`poly=False`): `supports_pen_from=True`, `supports_penalty_last_n_all=False`
      (`coupled_draft.hpp` treats `<= 0` as disabled), `supports_exact_top_k=False`.
    """
    if split or hy4:
        return EngineCapabilities(
            poly=False,
            split=bool(split),
            hy4=bool(hy4),
            supports_pen_from=False,
            supports_penalty_last_n_all=False,
            supports_exact_top_k=False,
        )
    if poly:
        return EngineCapabilities(
            poly=True,
            split=False,
            hy4=False,
            supports_pen_from=True,
            supports_penalty_last_n_all=True,
            supports_exact_top_k=True if exact_top_k is None else bool(exact_top_k),
        )
    return EngineCapabilities(
        poly=False,
        split=False,
        hy4=False,
        supports_pen_from=True,
        supports_penalty_last_n_all=False,
        supports_exact_top_k=False,
    )


def request_asks_sampling(*layers) -> bool:
    """True when any layer explicitly specifies any sampling or penalty parameter."""
    for layer in layers:
        if isinstance(layer, dict):
            for k in SAMPLING_PARAM_KEYS:
                if layer.get(k) is not None:
                    return True
    return False


def asks_greedy(*layers) -> bool:
    """True when greedy is asked for: the first of `layers` (highest precedence first — request,
    shared settings, config `sampling` block) that sets a temperature sets `<= 0`."""
    for layer in layers:
        t = (layer or {}).get("temperature")
        if t is not None:
            return isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0
    return False


def model_card_sampling(
    arch,
    thinking: bool,
    greedy: bool = False,
    *,
    fallback_generic: bool = False,
) -> dict:
    """Return the model-card sampling for `arch` and `thinking`.

    - Known architectures (including aliases via `canonical_arch`) return their registered recipe.
    - Unknown non-empty architectures (third-party GGUFs) or `fallback_generic=True` return
      `GENERIC_SAFE_SAMPLING` (`{"temperature": 0.7, "top_p": 0.9}`), never silent `T=0`.
    - `arch=None` with `fallback_generic=False` returns `{}`.
    - When `greedy=True`, `CARD_PENALTIES` are stripped so explicit `temperature=0` stays greedy.
    """
    canon = canonical_arch(arch)
    sets = ARCH_SAMPLING_REGISTRY.get(canon) if canon else None
    if sets is not None:
        card = dict(sets["thinking" if thinking else "instruct"])
    elif canon is not None or fallback_generic:
        card = dict(GENERIC_SAFE_SAMPLING)
    else:
        card = {}
    if greedy:
        for k in CARD_PENALTIES:
            card.pop(k, None)
    return card


def resolve_default_sampling(
    *,
    arch: str | None,
    thinking: bool,
    sampling_defaults: dict | None = None,
    shared: dict | None = None,
    request_sampling: dict | None = None,
    minicpmo: bool = False,
    minicpmo_card: dict | None = None,
    fallback_generic: bool = False,
) -> dict:
    """Resolve effective default sampling (card + config `sampling` + shared `/settings`).

    Shared by `/props` and `resolve_request_sampling(...)`. Never collapses defaults to greedy
    based on `has_mtp` (`mtp_greedy` is abolished).
    """
    greedy = asks_greedy(request_sampling, shared, sampling_defaults)
    if minicpmo:
        card = {} if greedy else dict(minicpmo_card or {})
    else:
        card = model_card_sampling(arch, thinking, greedy=greedy, fallback_generic=fallback_generic)
    return {**card, **(sampling_defaults or {}), **(shared or {})}


def resolve_request_sampling(
    *,
    arch: str | None,
    thinking: bool,
    sampling: dict | None,
    sampling_defaults: dict | None = None,
    shared: dict | None = None,
    minicpmo: bool = False,
    minicpmo_card: dict | None = None,
    fallback_generic: bool = False,
    reasoning_budget_keys: tuple[str, ...] = (),
) -> dict:
    """Single resolution entrypoint for `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`.

    Precedence (highest to lowest):
      1. Explicit non-None request fields (`sampling`)
      2. Shared settings (`POST /settings`)
      3. Config `sampling` block (`sampling_defaults`)
      4. Model card (or MiniCPM-o sampling, or `GENERIC_SAFE_SAMPLING` fallback)
    """
    defaults = resolve_default_sampling(
        arch=arch,
        thinking=thinking,
        sampling_defaults=sampling_defaults,
        shared=shared,
        request_sampling=sampling,
        minicpmo=minicpmo,
        minicpmo_card=minicpmo_card,
        fallback_generic=fallback_generic,
    )
    if not defaults:
        return sampling if isinstance(sampling, dict) else {}
    req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
    if reasoning_budget_keys and any(k in req_values for k in reasoning_budget_keys):
        for key in reasoning_budget_keys:
            defaults.pop(key, None)
    return {**defaults, **req_values}


def non_poly_penalty_window(max_tokens: int | None = None) -> int:
    """Positive `penalty_last_n` fallback for upstream `strata`, `split`, and `hy4` engines.

    Upstream `strata`'s `coupled_draft.hpp` disables penalties whenever `penalty_last_n <= 0`, so
    omitted or `-1` windows map to `min(max_tokens, 4096)` floored at `>= 256` (4096 if unknown).
    """
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0:
        cap = max_tokens
    else:
        cap = NON_POLY_PENALTY_WINDOW_MAX
    return max(NON_POLY_PENALTY_WINDOW_MIN, min(cap, NON_POLY_PENALTY_WINDOW_MAX))


def serialize_pen_from_key(orig_len: int, prompt_len: int, *, caps: EngineCapabilities) -> str:
    """Serialize ` pen_from=N` for a continuation leg (`prompt_len > orig_len`).

    - `strata-poly`: `pen_from=orig_len` (index where generated tokens start in `kept.seq()`/`sl.held`).
    - Upstream `strata`: `pen_from=orig_len - 1` (upstream's `consumed` omits the last prompt token).
    - `split` / `hy4`: `""` (parsers reject `pen_from`).
    """
    if not caps.supports_pen_from or orig_len <= 0 or prompt_len <= orig_len:
        return ""
    if caps.poly:
        return f" pen_from={orig_len}"
    return f" pen_from={orig_len - 1}"


def serialize_sampling_keys(
    sampling: dict,
    *,
    caps: EngineCapabilities,
    max_tokens: int | None = None,
    think_budget_wire_keys=None,
    projection_key=None,
) -> str:
    """Serialize resolved sampling and request wire options into GEN/BGEN ` key=value` tokens."""
    keys = ""
    t = sampling.get("temperature")
    t_on = isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0
    if t_on:
        keys += f" temperature={float(t)!r}"
    tp = sampling.get("top_p")
    if isinstance(tp, (int, float)) and not isinstance(tp, bool) and float(tp) < 1.0:
        keys += f" top_p={float(tp)!r}"
    tk = sampling.get("top_k")
    if tk is None:
        if caps.supports_exact_top_k and t_on:
            # Explicitly emit top_k=0 on strata-poly so sampler.hpp's default top_k=20
            # never silently truncates requests whose card/body omits top_k.
            keys += " top_k=0"
    elif isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
        if caps.supports_exact_top_k:
            keys += f" top_k={min(tk, TOP_K_INT32_MAX)}"
        else:
            # Legacy non-exact path keeps at most 64 candidates: 0 ("off") and >64 clamp to 64.
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
    mp = sampling.get("min_p")
    if isinstance(mp, (int, float)) and not isinstance(mp, bool) and 0.0 < float(mp) <= 1.0:
        keys += f" min_p={float(mp)!r}"
    rp = sampling.get("repetition_penalty")
    rp_on = isinstance(rp, (int, float)) and not isinstance(rp, bool) and float(rp) != 1.0
    pf = sampling.get("frequency_penalty")
    pf_on = isinstance(pf, (int, float)) and not isinstance(pf, bool) and float(pf) != 0.0
    pp = sampling.get("presence_penalty")
    pp_on = isinstance(pp, (int, float)) and not isinstance(pp, bool) and float(pp) != 0.0
    if rp_on:
        keys += f" penalty_repeat={float(rp)!r}"
    if pf_on:
        keys += f" penalty_freq={float(pf)!r}"
    if pp_on:
        keys += f" penalty_present={float(pp)!r}"
    if rp_on or pf_on or pp_on:
        pln = sampling.get("penalty_last_n")
        pln_is_int = isinstance(pln, int) and not isinstance(pln, bool)
        if pln_is_int and pln > 0:
            keys += f" penalty_last_n={pln}"
        elif pln_is_int and pln == 0:
            keys += " penalty_last_n=0"
        elif caps.supports_penalty_last_n_all:
            keys += " penalty_last_n=-1"
        else:
            keys += f" penalty_last_n={non_poly_penalty_window(max_tokens)}"
    seed = sampling.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        keys += f" seed={seed}"
    if caps.hy4:
        # Hy4-Flash (serve/hy4_kind.py): its GEN parser strictly rejects Flash-Next-only keys
        # (cvec, ckpt, pin, hold, pipe, aux_cpus, img_keys, logprobs, allowed, bias).
        for p in sampling.get("strata_hy4_images") or []:
            keys += " image=" + hy4_kind.encode_path(p)
        return keys
    pad = sampling.get("image_pad")  # an image request's (Service.run()); strata skips the key
    if isinstance(pad, int) and not isinstance(pad, bool):
        keys += f" image_pad={pad}"
    # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
    tune = sampling.get("strata_tune")
    if isinstance(tune, dict):
        for k in ("pcie_frac", "spec_min_p"):
            v = tune.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                keys += f" {k}={float(v)!r}"
        # a layer split's prompt chunks (--prefill-pipe): 0 off, 1 evened out, > 1 the rig's b/a in tokens
        v = tune.get("prefill_pipe")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 262144.0:
            keys += f" pipe={float(v)!r}"
        # --aux-cpus for this request: 1 puts spare-CPU threads on spare CPUs, 0 leaves them where created
        ac = tune.get("aux_cpus")
        if isinstance(ac, bool) or (isinstance(ac, (int, float)) and ac in (0, 1)):
            keys += f" aux_cpus={int(ac)}"
    # the thinking budget's hold (HOLD_KEY): set by the server for an engine that says "hold", never by a client
    hold = sampling.get(HOLD_KEY)
    if (isinstance(hold, tuple) and len(hold) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in hold)
            and hold[0] > 0 and hold[1] >= 0):
        keys += f" hold={hold[0]}:{hold[1]}"
    if sampling.get("strata_checkpoint") is False:
        keys += " ckpt=0"
    for p in sampling.get("strata_hy4_images") or []:
        keys += " image=" + hy4_kind.encode_path(p)
    ik = sampling.get("strata_img_keys")
    if isinstance(ik, list) and ik and all(isinstance(k, str) and k and all(c in "0123456789abcdef" for c in k)
                                           for k in ik):
        keys += " img_keys=" + ",".join(ik)
    if not caps.split:
        sp3d = sampling.get("strata_pos3d")
        if isinstance(sp3d, str) and sp3d and not any(c.isspace() for c in sp3d):
            keys += f" pos3d={sp3d}"
    prefix = sampling.get("strata_prefix")
    if isinstance(prefix, dict):
        pn = prefix.get("tokens")
        if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
            keys += f" pin={pn}"
    k = top_logprobs(sampling)
    if k is not None:
        keys += f" logprobs={k}"
        ids = allowed_ids(sampling)
        if ids:
            keys += " allowed=" + ",".join(str(i) for i in ids)
    if not caps.split:
        gid = sampling.get(GRAMMAR_KEY)
        if isinstance(gid, str) and gid and all(c in "0123456789abcdef" for c in gid):
            keys += f" grammar={gid}"
            gtrig = sampling.get(GRAMMAR_TRIG_KEY)
            if isinstance(gtrig, str) and gtrig and _GTRIG_RE.fullmatch(gtrig):
                keys += f" gtrig={gtrig}"
            gban = sampling.get(GRAMMAR_BAN_KEY)
            if isinstance(gban, str) and gban and _GBAN_RE.fullmatch(gban):
                keys += f" gban={gban}"
            gtool = sampling.get(GRAMMAR_TOOL_KEY)
            if isinstance(gtool, str) and gtool and _GTOOL_RE.fullmatch(gtool):
                keys += f" gtool={gtool}"
            gr = sampling.get(GRAMMAR_REPLAY_KEY)
            if isinstance(gr, int) and not isinstance(gr, bool) and gr > 0:
                keys += f" greplay={gr}"
        tb = sampling.get(THINK_BUDGET_KEY)
        if isinstance(tb, dict) and not caps.hy4 and think_budget_wire_keys is not None:
            keys += think_budget_wire_keys(tb)
    proj = projection_key(sampling) if projection_key is not None else ""
    return keys + proj + bias_api.engine_key(sampling.get("logit_bias"))

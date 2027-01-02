"""Moved unchanged out of serve/server.py (file split): thinking budget helpers and continuation state
projection. `serve.server` imports these names back, so every caller and test still reaches them as
`serve.server.<name>`."""
from __future__ import annotations

from serve.frontend import THINK_END

_THINK_BUDGET_INT32_MAX = 2_147_483_647


def closed_with(text: str, think_end: str, compact: bool = False) -> str:
    """REASONING_CLOSE or REASONING_WRAP_UP for a model whose thinking ends with think_end (OutputParser).  Gemma 4
    ends it with <channel|>, its answer right after: a </think> there is text inside the thought, and the model
    thought on until max_tokens (Discussion 60).  Qwen4 uses compact `</think>` with no newline padding."""
    if think_end != THINK_END:
        return text.replace(THINK_END + "\n\n", think_end)
    if compact:
        return text.replace("\n" + THINK_END + "\n\n", THINK_END).replace(THINK_END + "\n\n", THINK_END)
    return text


def _kmp_lps(pat: tuple[int, ...]) -> list[int]:
    lps = [0] * len(pat)
    length = 0
    for i in range(1, len(pat)):
        while length > 0 and pat[i] != pat[length]:
            length = lps[length - 1]
        if pat[i] == pat[length]:
            length += 1
        lps[i] = length
    return lps


def _kmp_step(pat: tuple[int, ...], lps: list[int], matched: int, tok: int) -> int:
    if not pat:
        return 0
    if matched >= len(pat):
        matched = len(pat) - 1
    while matched > 0 and tok != pat[matched]:
        matched = lps[matched - 1]
    if tok == pat[matched]:
        matched += 1
    return matched


def _advance_think_budget_cfg(cfg: dict | None, emitted: list[int]) -> dict | None:
    """Project a pass's native think_budget config onto a continuation leg after `emitted` tokens.
    Mirrors engine `ThinkBudgetState` 1-to-1: preserves original `budget` + `elapsed` (zero soft_start drift),
    exact KMP `end_match`, exact reply-start prefix `open_match`, and remaining `inject_ids` suffix."""
    if not isinstance(cfg, dict):
        return None
    if not emitted:
        return cfg
    budget = cfg.get("budget")
    end_ids = tuple(cfg.get("end_ids") or ())
    inject_ids = tuple(cfg.get("inject_ids") or ())
    open_ids = tuple(cfg.get("open_ids") or ())
    initially_open = bool(cfg.get("initially_open", True))
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0 or not end_ids:
        return None
    budget = min(int(budget), _THINK_BUDGET_INT32_MAX)
    active_inj = inject_ids if inject_ids else end_ids
    end_lps = _kmp_lps(end_ids)

    init_elapsed = min(max(0, int(cfg.get("elapsed") or 0)), _THINK_BUDGET_INT32_MAX)
    init_end_m = min(max(0, int(cfg.get("end_match") or 0)), len(end_ids) - 1) if len(end_ids) > 1 else 0
    init_open_m = max(0, int(cfg.get("open_match") or 0))

    in_think = False
    injecting = False
    inject_idx = 0
    think_tokens = 0
    open_match = 0
    end_match = 0
    done_think = False

    def enter_injecting() -> None:
        nonlocal injecting, inject_idx, in_think, done_think, end_match
        injecting = True
        if not inject_ids:
            inject_idx = end_match
        elif end_match > 0 and end_match <= len(inject_ids) and end_ids[:end_match] == inject_ids[:end_match]:
            inject_idx = end_match
        else:
            inject_idx = 0
        if inject_idx >= len(active_inj):
            injecting = False
            in_think = False
            done_think = True
            end_match = 0

    if initially_open:
        in_think = True
        think_tokens = init_elapsed
        end_match = init_end_m
        if think_tokens >= budget:
            enter_injecting()
    elif not open_ids:
        done_think = True
    elif init_open_m >= len(open_ids):
        in_think = True
        think_tokens = init_elapsed
        end_match = init_end_m
        if think_tokens >= budget:
            enter_injecting()
    else:
        open_match = init_open_m

    for tok in emitted:
        if done_think:
            return None
        if injecting:
            inject_idx += 1
            if inject_idx >= len(active_inj):
                return None
            continue
        if not in_think:
            if open_match < len(open_ids) and tok == open_ids[open_match]:
                open_match += 1
                if open_match == len(open_ids):
                    in_think = True
                    think_tokens = 0
                    open_match = 0
                    end_match = 0
                    if budget == 0:
                        enter_injecting()
            else:
                return None
            continue
        end_match = _kmp_step(end_ids, end_lps, end_match, tok)
        if end_match == len(end_ids):
            return None
        if think_tokens < _THINK_BUDGET_INT32_MAX:
            think_tokens += 1
        if think_tokens >= budget:
            enter_injecting()
    if done_think:
        return None
    if injecting:
        rem_inj = active_inj[inject_idx:]
        if not rem_inj:
            return None
        return {
            **cfg,
            "budget": 0,
            "end_ids": end_ids,
            "inject_ids": rem_inj if rem_inj != end_ids else (),
            "open_ids": (),
            "initially_open": True,
            "elapsed": 0,
            "end_match": 0,
            "open_match": 0,
        }
    if in_think:
        return {
            **cfg,
            "budget": budget,
            "open_ids": (),
            "initially_open": True,
            "elapsed": think_tokens,
            "end_match": end_match,
            "open_match": 0,
        }
    return {
        **cfg,
        "initially_open": False,
        "elapsed": 0,
        "end_match": 0,
        "open_match": open_match,
    }


def budget_tokens(value, *, allow_zero: bool = False) -> int | None:
    """#123: a reasoning_budget_tokens value as the most tokens to think, or None for no budget (0 or less).
    When allow_zero=True (opt-in native thinking budget), an explicit 0 is preserved as 0 (zero-thinking budget)
    while negative values still return None. ValueError (a 400) for anything that is not a whole number."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"reasoning_budget_tokens={value!r}: expected a whole number of tokens (0: no budget)")
    if value > 0:
        return value
    return 0 if (allow_zero and value == 0) else None

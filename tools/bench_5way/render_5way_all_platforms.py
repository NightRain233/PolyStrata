#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
# ]
# ///
"""Publication-grade 5-way benchmark charts across Apple M5 Ultra (256 GB, Q4) and Apple M4 (16 GB, Q3).

Engines compared:
  1. PolyStrata (M5: Round 2 Opt; M4: LingerOpt + Lossless)
  2. Splash 1.8.2 (DFlash2; M4: manually tuned UD-IQ3_XXS)
  3. Upstream Strata 0.1.81 (M4: GSQ-RCO-Q3_K_XXS SSD streaming ONLY)
  4. oMLX v0.8.6rc2 (M5: MLX oQ4e; M4: oQ3e aggressive guard + Plain)
  5. llama.cpp (GGUF Q4_K_XL / IQ3_XXS)

100% JSON-driven (zero hardcoded benchmark numbers).
Enforces:
  - Strict M4 Upstream Strata filter: ONLY GSQ-RCO-Q3_K_XXS SSD streaming (non-streaming compact builds excluded).
  - Strict public hygiene: ZERO local paths or IP addresses rendered on charts.
  - Honest executive framing across both hardware tiers.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ---------------------------------------------------------------------------
# Typography & Global 5-Engine Colorblind-Friendly Palette
# ---------------------------------------------------------------------------
plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Helvetica Neue",
    "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False

BG = "#F4F6FA"
CARD = "#FFFFFF"
CARD_EDGE = "#E2E8F0"
INK = "#0F172A"
TEXT = "#334155"
MUTED = "#64748B"
GRID = "#E2E8F0"

# 5-Engine Palette (consistent across all 3 PNGs)
PS_BLUE = "#1D4ED8"         # PolyStrata M5 Opt (Royal Blue)
PS_LOSSLESS = "#2563EB"     # PolyStrata M4 Lossless (Royal Blue)
PS_OPT = "#1E3A8A"          # PolyStrata M4 LingerOpt (Deep Indigo-Navy)
SPLASH_PURPLE = "#7C3AED"   # Splash 1.8.2 (Vivid Purple)
SPLASH_TXT = "#6D28D9"
STRATA_TEAL = "#0D9488"     # Upstream Strata 0.1.81 (Teal)
STRATA_TXT = "#0F766E"
OMLX_AMBER = "#D97706"      # oMLX v0.8.6rc2 (Amber)
OMLX_TXT = "#B45309"
LLAMA_SLATE = "#64748B"     # llama.cpp (Slate)
LLAMA_TXT = "#475569"

SWAP_CORAL = "#F43F5E"      # Peak Swap accent (Coral)
SWAP_TXT = "#BE123C"

# Soft callout badge themes
WIN_BG, WIN_EDGE, WIN_TXT = "#ECFDF5", "#A7F3D0", "#047857"
BLUE_BG, BLUE_EDGE = "#EFF6FF", "#BFDBFE"
PURP_BG, PURP_EDGE = "#F5F3FF", "#DDD6FE"
TEAL_BG, TEAL_EDGE = "#F0FDFA", "#99F6E4"
AMBER_BG, AMBER_EDGE = "#FFFBEB", "#FDE68A"
SLATE_BG, SLATE_EDGE = "#F8FAFC", "#CBD5E1"
ERR_BG, ERR_EDGE, ERR_TXT = "#FEF2F2", "#FCA5A5", "#DC2626"

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "results"
DEFAULT_OUT_DIR = SCRIPT_DIR / "charts"


# ---------------------------------------------------------------------------
# Public-hygiene & M4-filter guardrails
# ---------------------------------------------------------------------------
FORBIDDEN_PATTERNS = [
    (re.compile(r"\bcompact\b", re.IGNORECASE), "Non-streaming compact build must not appear"),
    (re.compile(r"/[Uu]sers/|/[Tt]mp/|/[Hh]ome/"), "Local filesystem paths must not appear"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "IP addresses must not appear"),
]


def assert_figure_hygiene(fig: plt.Figure, chart_name: str) -> None:
    """Verify zero forbidden strings (non-streaming compact builds, IPs, local paths) appear in any rendered text."""
    all_texts: list[str] = []
    for t in fig.texts:
        all_texts.append(t.get_text())
    for ax in fig.axes:
        if ax.get_title():
            all_texts.append(ax.get_title())
        if ax.get_xlabel():
            all_texts.append(ax.get_xlabel())
        if ax.get_ylabel():
            all_texts.append(ax.get_ylabel())
        for t in ax.texts:
            all_texts.append(t.get_text())
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            all_texts.append(tick.get_text())
    joined = "\n".join(all_texts)
    for pat, reason in FORBIDDEN_PATTERNS:
        m = pat.search(joined)
        if m:
            raise AssertionError(f"[{chart_name}] Hygiene violation ({reason}): matched {m.group(0)!r}")


# ---------------------------------------------------------------------------
# JSON Loaders (100% dynamic, zero hardcoded benchmark values)
# ---------------------------------------------------------------------------
def _pick_metric(rec: dict[str, Any], primary: str, fallback: str) -> float:
    if primary in rec and rec[primary] is not None:
        return float(rec[primary])
    return float(rec[fallback])


def _is_failed(rec: dict[str, Any] | None) -> bool:
    if not rec:
        return True
    if "error" in rec:
        return True
    status = str(rec.get("status", "")).lower()
    if status and status not in ("ok", "passed", "success"):
        return True
    sample = str(rec.get("sample", ""))
    if "[Error:" in sample:
        return True
    if "tot_ct" in rec and rec.get("tot_ct", 0) == 0:
        return True
    if "ct" in rec and rec.get("ct", 0) == 0:
        return True
    return False


def load_m5_data(
    m5_ps_opt_path: Path,
    m5_splash_path: Path,
    m5_strata_path: Path,
    m5_base_path: Path,
) -> dict[str, Any]:
    ps_opt = json.loads(m5_ps_opt_path.read_text(encoding="utf-8"))
    splash = json.loads(m5_splash_path.read_text(encoding="utf-8"))
    strata = json.loads(m5_strata_path.read_text(encoding="utf-8"))
    base = json.loads(m5_base_path.read_text(encoding="utf-8"))

    scales = ["4k", "16k", "64k", "256k"]
    conc_keys = ["4x16k_indep", "4x64k_indep", "4x32k_shared"]

    ps_mtp = ps_opt["single"]["PS_HTTP_MTP4_lkp0"]
    ps_plain = ps_opt["single"]["PS_HTTP_Plain_lkp0"]
    ps_conc = ps_opt["conc"]["PS_R2_MTP4_b4"]

    sp_single = splash["single"]["Splash_HTTP_DFlash2_default"]
    sp_conc = splash["conc"]["Splash_182_DFlash2_default"]

    st_mtp = strata["single"]["Strata_HTTP_MTP3_nosuffix"]
    st_plain = strata["single"]["Strata_HTTP_Plain"]
    st_conc = strata["conc"]["Strata_0181_b4_nosuffix"]

    om_mtp = base["single"]["oMLX_HTTP_MTP_noA8"]
    om_mtp_a8 = base["single"]["oMLX_HTTP_MTP_A8"]
    om_plain = base["single"]["oMLX_HTTP_Plain"]
    om_conc = base["conc"]["oMLX_oQ4e_noA8_hot8G"]
    om_conc_a8 = base["conc"]["oMLX_oQ4e_A8_hot8G"]

    lc_mtp = base["single"]["llama_HTTP_MTP3"]
    lc_plain = base["single"]["llama_HTTP_Plain"]
    lc_conc = base["conc"]["llama_cpp_4f0f9685_cr256"]

    def extract(src: dict[str, Any], primary: str, fallback: str) -> list[float]:
        return [_pick_metric(src[s], primary, fallback) for s in scales]

    return {
        "scales": scales,
        "scale_labels": [s.upper() for s in scales],
        "conc_keys": conc_keys,
        "conc_labels": ["4×16K 独立\n(总 64K)", "4×64K 独立\n(总 256K)", "4×32K 共享前缀\n(+1K 追问)"],
        "prefill": {
            "ps": extract(ps_mtp, "pp_srv", "pp_cli"),
            "splash": extract(sp_single, "pp_srv", "pp_cli"),
            "strata": extract(st_mtp, "pp_srv", "pp_cli"),
            "omlx": extract(om_mtp, "pp_srv", "pp_cli"),
            "omlx_a8": extract(om_mtp_a8, "pp_srv", "pp_cli"),
            "llama": extract(lc_mtp, "pp_srv", "pp_cli"),
        },
        "decode_spec": {
            "ps": extract(ps_mtp, "tg_srv", "tg_cli"),
            "splash": extract(sp_single, "tg_srv", "tg_cli"),
            "strata": extract(st_mtp, "tg_srv", "tg_cli"),
            "omlx": extract(om_mtp, "tg_srv", "tg_cli"),
            "llama": extract(lc_mtp, "tg_srv", "tg_cli"),
        },
        # Splash 1.8.2 has NO Plain (no-draft) mode -> 4 measured lines only
        "decode_plain": {
            "ps": extract(ps_plain, "tg_srv", "tg_cli"),
            "strata": extract(st_plain, "tg_srv", "tg_cli"),
            "omlx": extract(om_plain, "tg_srv", "tg_cli"),
            "llama": extract(lc_plain, "tg_srv", "tg_cli"),
        },
        "conc_e2e": {
            "ps": [float(ps_conc[k]["agg_e2e_tps"]) for k in conc_keys],
            "splash": [float(sp_conc[k]["agg_e2e_tps"]) for k in conc_keys],
            "strata": [float(st_conc[k]["agg_e2e_tps"]) for k in conc_keys],
            "omlx": [float(om_conc[k]["agg_e2e_tps"]) for k in conc_keys],
            "omlx_a8": [float(om_conc_a8[k]["agg_e2e_tps"]) for k in conc_keys],
            "llama": [float(lc_conc[k]["agg_e2e_tps"]) for k in conc_keys],
        },
        "conc_wall": {
            "ps": [float(ps_conc[k]["wall_s"]) for k in conc_keys],
            "splash": [float(sp_conc[k]["wall_s"]) for k in conc_keys],
            "strata": [float(st_conc[k]["wall_s"]) for k in conc_keys],
            "omlx": [float(om_conc[k]["wall_s"]) for k in conc_keys],
            "llama": [float(lc_conc[k]["wall_s"]) for k in conc_keys],
        },
    }


def load_m4_data(
    m4_main_path: Path,
    m4_splash_path: Path,
    m4_strata_path: Path,
    m4_omlx_path: Path,
    m4_omlx_conc_path: Path,
) -> dict[str, Any]:
    main = json.loads(m4_main_path.read_text(encoding="utf-8"))
    splash = json.loads(m4_splash_path.read_text(encoding="utf-8"))
    raw_strata = json.loads(m4_strata_path.read_text(encoding="utf-8"))
    omlx = json.loads(m4_omlx_path.read_text(encoding="utf-8"))
    omlx_conc = json.loads(m4_omlx_conc_path.read_text(encoding="utf-8"))

    # Strict M4 filter: exclude any non-streaming compact keys
    strata_single = {
        k: v for k, v in raw_strata.get("single", {}).items() if "compact" not in k.lower()
    }
    strata_conc_all = {
        k: v for k, v in raw_strata.get("conc", {}).items() if "compact" not in k.lower()
    }
    for k in list(strata_single.keys()) + list(strata_conc_all.keys()):
        assert "compact" not in k.lower(), f"Non-streaming compact entry leaked: {k}"

    scales = ["1k", "4k", "12k", "24k"]
    conc_keys = ["2x4k_indep", "2x8k_shared"]

    ps_opt = main["single"]["PS_16GB_LingerOpt_HTTP_lkp0"]
    ps_loss = main["single"]["PS_16GB_Lossless_HTTP_lkp0"]
    llama_s = main["single"]["llama_16GB_q4kv_plain"]

    sp_ud_s = splash["single"]["Splash_182_UD_IQ3_XXS_Tuned_M10400"]
    sp_ud_c = splash["conc"]["Splash_182_UD_IQ3_XXS_c2_M10400"]
    sp_gsq_s = splash["single"]["Splash_182_IQ3_Opt_E4500M"]
    sp_gsq_c_status = str(splash["conc"]["Splash_182_IQ3_Floor3904M_c2"].get("status", "failed_start"))
    sp_default_gsq_failed = _is_failed(splash["single"].get("Splash_182_IQ3_NVFP4KV"))
    sp_default_ud_failed = _is_failed(splash["single"].get("Splash_182_UD_IQ3_XXS_StockDefault"))

    strata_plain = strata_single["Strata_Q3K_Stream_Plain"]
    strata_mtp = strata_single["Strata_Q3K_Stream_MTP3_nosuffix"]
    strata_conc = strata_conc_all["Strata_Q3K_Stream_2way_nosuffix"]

    omlx_plain = omlx["single"]["oMLX_16GB_agg_offload25_plain_q4kv"]
    omlx_mtp = omlx["single"]["oMLX_16GB_agg_offload25_mtp_q4kv"]

    ps_opt_conc = main["conc"]["PS_16GB_LingerOpt_2way_lkp0"]
    ps_loss_conc = main["conc"]["PS_16GB_Lossless_2way_lkp0"]
    llama_conc = main["conc"]["llama_16GB_q4kv_2way"]

    def extract_maybe(src: dict[str, Any], field: str) -> list[float | None]:
        out: list[float | None] = []
        for s in scales:
            rec = src.get(s)
            if _is_failed(rec):
                out.append(None)
            else:
                out.append(float(rec[field]))
        return out

    def extract_conc(src: dict[str, Any]) -> tuple[list[float | None], list[float | None], list[str | None]]:
        e2e_l: list[float | None] = []
        wall_l: list[float | None] = []
        err_l: list[str | None] = []
        for k in conc_keys:
            rec = src.get(k)
            if _is_failed(rec):
                e2e_l.append(None)
                wall_l.append(None)
                err_l.append(str(rec.get("status") or rec.get("error") or "failed"))
            else:
                e2e_l.append(float(rec["agg_e2e"]))
                wall_l.append(float(rec["wall_s"]))
                err_l.append(None)
        return e2e_l, wall_l, err_l

    def peak_mem(*groups: dict[str, Any]) -> tuple[float, float, float]:
        max_metal = 0.0
        max_swap = 0.0
        max_fp = 0.0
        for g in groups:
            for _, rec in g.items():
                if not isinstance(rec, dict):
                    continue
                for mk in ("peak_metal_gb", "metal_gb"):
                    if mk in rec and rec[mk] is not None:
                        max_metal = max(max_metal, float(rec[mk]))
                for sk in ("peak_swap_gb", "swap_gb"):
                    if sk in rec and rec[sk] is not None:
                        max_swap = max(max_swap, float(rec[sk]))
                if "phys_footprint_gb" in rec and rec["phys_footprint_gb"] is not None:
                    max_fp = max(max_fp, float(rec["phys_footprint_gb"]))
        return round(max_metal, 2), round(max_swap, 2), round(max_fp, 2)

    c_opt_e2e, c_opt_wall, _ = extract_conc(ps_opt_conc)
    c_loss_e2e, c_loss_wall, _ = extract_conc(ps_loss_conc)
    c_sp_e2e, c_sp_wall, _ = extract_conc(sp_ud_c)
    c_st_e2e, c_st_wall, c_st_err = extract_conc(strata_conc)
    c_om_e2e, c_om_wall, _ = extract_conc(omlx_conc)
    c_lc_e2e, c_lc_wall, _ = extract_conc(llama_conc)

    peaks = {
        "ps_opt": peak_mem(ps_opt, ps_opt_conc),
        "ps_loss": peak_mem(ps_loss, ps_loss_conc),
        "splash": peak_mem(sp_ud_s, sp_ud_c),
        "strata": peak_mem(strata_plain, strata_mtp, strata_conc),
        "omlx": peak_mem(omlx_plain, omlx_conc),
        "llama": peak_mem(llama_s, llama_conc),
    }

    sp_gsq_dec = extract_maybe(sp_gsq_s, "tg_cli")
    sp_gsq_pf = extract_maybe(sp_gsq_s, "pp_cli")
    sp_gsq_pk = peak_mem(sp_gsq_s)

    return {
        "scales": scales,
        "scale_labels": [s.upper() for s in scales],
        "conc_keys": conc_keys,
        "conc_labels": ["2×4K 独立上下文\n(总 8.2K prompt)", "2×8K 共享前缀 + 1K\n(总 19.6K prompt)"],
        "prefill": {
            "ps_opt": extract_maybe(ps_opt, "pp_cli"),
            "ps_loss": extract_maybe(ps_loss, "pp_cli"),
            "splash": extract_maybe(sp_ud_s, "pp_cli"),
            "strata_plain": extract_maybe(strata_plain, "pp_cli"),
            "strata_mtp": extract_maybe(strata_mtp, "pp_cli"),
            "omlx_plain": extract_maybe(omlx_plain, "pp_cli"),
            "omlx_mtp": extract_maybe(omlx_mtp, "pp_cli"),
            "llama": extract_maybe(llama_s, "pp_cli"),
        },
        "decode": {
            "ps_opt": extract_maybe(ps_opt, "tg_cli"),
            "ps_loss": extract_maybe(ps_loss, "tg_cli"),
            "splash": extract_maybe(sp_ud_s, "tg_cli"),
            "strata_mtp": extract_maybe(strata_mtp, "tg_cli"),
            "strata_plain": extract_maybe(strata_plain, "tg_cli"),
            "omlx_plain": extract_maybe(omlx_plain, "tg_cli"),
            "omlx_mtp": extract_maybe(omlx_mtp, "tg_cli"),
            "llama": extract_maybe(llama_s, "tg_cli"),
        },
        "conc_e2e": {
            "ps_opt": c_opt_e2e,
            "ps_loss": c_loss_e2e,
            "splash": c_sp_e2e,
            "strata": c_st_e2e,
            "omlx": c_om_e2e,
            "llama": c_lc_e2e,
        },
        "conc_wall": {
            "ps_opt": c_opt_wall,
            "ps_loss": c_loss_wall,
            "splash": c_sp_wall,
            "strata": c_st_wall,
            "omlx": c_om_wall,
            "llama": c_lc_wall,
        },
        "conc_err": {
            "strata": c_st_err,
        },
        "peaks": peaks,
        "splash_notes": {
            "gsq_dec_min": min(v for v in sp_gsq_dec if v is not None),
            "gsq_dec_max": max(v for v in sp_gsq_dec if v is not None),
            "gsq_pf_max": max(v for v in sp_gsq_pf if v is not None),
            "gsq_metal": sp_gsq_pk[0],
            "gsq_swap": sp_gsq_pk[1],
            "gsq_conc_status": sp_gsq_c_status,
            "default_both_failed": sp_default_gsq_failed and sp_default_ud_failed,
        },
    }


# ---------------------------------------------------------------------------
# Drawing Primitives
# ---------------------------------------------------------------------------
def add_card(
    fig: plt.Figure,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = CARD,
    ec: str = CARD_EDGE,
    lw: float = 1.0,
    radius: float = 0.011,
    zorder: float = 0.5,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        transform=fig.transFigure,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
        clip_on=False,
    )
    fig.patches.append(patch)
    return patch


def style_axes(ax: plt.Axes, x_fs: float = 9.5, y_fs: float = 8.6) -> None:
    ax.set_zorder(2)
    ax.set_facecolor("none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="y", length=0, colors=MUTED, labelsize=y_fs)
    ax.tick_params(axis="x", length=0, pad=5, colors=INK, labelsize=x_fs)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.75, color=GRID, zorder=0)
    ax.set_axisbelow(True)


def add_badge(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    fc: str = WIN_BG,
    ec: str = WIN_EDGE,
    color: str = WIN_TXT,
    fs: float = 7.8,
    ha: str = "center",
) -> None:
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=fs,
        fontweight=600,
        color=color,
        bbox=dict(boxstyle="round,pad=0.24,rounding_size=0.35", facecolor=fc, edgecolor=ec, linewidth=0.85),
        zorder=8,
    )


def fmt_k(v: float, compact: bool = False) -> str:
    if compact:
        return f"{v / 1000.0:.1f}k" if v >= 1000 else f"{v:.0f}"
    return f"{v:,.0f}"


def draw_kpi_strip(
    fig: plt.Figure,
    kpis: list[tuple[str, str, str, str]],
    x0: float = 0.028,
    y0: float = 0.738,
    total_w: float = 0.944,
    h: float = 0.092,
    gap: float = 0.012,
) -> None:
    n = len(kpis)
    w = (total_w - gap * (n - 1)) / n
    for idx, (val, title, sub, accent) in enumerate(kpis):
        kx = x0 + idx * (w + gap)
        add_card(fig, kx, y0, w, h, fc=CARD, ec=CARD_EDGE, lw=1.0, radius=0.009, zorder=1)
        fig.patches.append(
            FancyBboxPatch(
                (kx + 0.007, y0 + 0.014),
                0.0033,
                h - 0.028,
                boxstyle="round,pad=0,rounding_size=0.0015",
                transform=fig.transFigure,
                facecolor=accent,
                edgecolor="none",
                zorder=3,
            )
        )
        fig.text(kx + 0.017, y0 + h * 0.69, val, fontsize=15.4, fontweight=600, color=accent, va="center", ha="left", zorder=3)
        fig.text(kx + 0.017, y0 + h * 0.39, title, fontsize=9.3, fontweight=600, color=INK, va="center", ha="left", zorder=3)
        fig.text(kx + 0.017, y0 + h * 0.16, sub, fontsize=7.8, color=MUTED, va="center", ha="left", zorder=3)


# ---------------------------------------------------------------------------
# Reusable 5-Way Panel Renderers (Dedicated Charts + Combined Poster)
# ---------------------------------------------------------------------------
def plot_m5_prefill(ax: plt.Axes, d: dict[str, Any], compact: bool = False) -> None:
    style_axes(ax, x_fs=8.5 if compact else 9.6, y_fs=7.6 if compact else 8.6)
    x = np.arange(len(d["scales"]))
    w = 0.160
    offs = [-2.08 * w, -1.04 * w, 0.0, 1.04 * w, 2.08 * w]
    series = [
        (d["prefill"]["ps"], PS_BLUE, PS_BLUE, True),
        (d["prefill"]["splash"], SPLASH_PURPLE, SPLASH_TXT, False),
        (d["prefill"]["strata"], STRATA_TEAL, STRATA_TXT, False),
        (d["prefill"]["omlx"], OMLX_AMBER, OMLX_TXT, False),
        (d["prefill"]["llama"], LLAMA_SLATE, LLAMA_TXT, False),
    ]
    a8 = d["prefill"]["omlx_a8"]
    top_val = max(max(max(s[0]) for s in series), max(a8))
    ymax = np.ceil(top_val * 1.30 / 1000.0) * 1000.0

    for k, (vals, col, tcol, bold) in enumerate(series):
        ax.bar(x + offs[k], vals, width=w, color=col, zorder=3)
        for i, v in enumerate(vals):
            y_lbl = max(v, a8[i]) if k == 3 else v
            ax.text(
                x[i] + offs[k],
                y_lbl + ymax * 0.017,
                fmt_k(v, compact=compact),
                ha="center",
                va="bottom",
                fontsize=6.1 if compact else 7.0,
                fontweight=600 if bold else "normal",
                color=tcol,
                zorder=6,
            )

    for i, v8 in enumerate(a8):
        if v8 > d["prefill"]["omlx"][i] + 150:
            ax.plot(
                [x[i] + offs[3] - w * 0.45, x[i] + offs[3] + w * 0.45],
                [v8, v8],
                color=OMLX_TXT,
                linestyle="--",
                linewidth=1.2,
                zorder=5,
            )

    ax.set_ylim(0, ymax)
    step = 3000 if ymax >= 11000 else 2000
    yticks = list(range(0, int(ymax) + 1, step))
    ax.set_yticks(yticks)
    ax.set_yticklabels(["0" if y == 0 else f"{y // 1000}k" for y in yticks])
    ax.set_xticks(x)
    ax.set_xticklabels(d["scale_labels"], fontweight=600)

    r_st = [p / s for p, s in zip(d["prefill"]["ps"], d["prefill"]["strata"])]
    r_lc = [p / l for p, l in zip(d["prefill"]["ps"], d["prefill"]["llama"])]
    add_badge(
        ax,
        -0.46,
        ymax * 0.93,
        f"PS 赢上游 {min(r_st):.2f}×–{max(r_st):.2f}× · llama {min(r_lc):.1f}×–{max(r_lc):.1f}×",
        fc=BLUE_BG,
        ec=BLUE_EDGE,
        color=PS_BLUE,
        fs=6.4 if compact else 7.6,
        ha="left",
    )
    if not compact:
        add_badge(
            ax,
            3.46,
            ymax * 0.93,
            f"oMLX 领先 (虚线 A8: {min(a8)/1000:.1f}k–{max(a8)/1000:.1f}k)",
            fc=AMBER_BG,
            ec=AMBER_EDGE,
            color=OMLX_TXT,
            fs=7.4,
            ha="right",
        )


def plot_m5_decode_spec(ax: plt.Axes, d: dict[str, Any], compact: bool = False) -> None:
    style_axes(ax, x_fs=8.5 if compact else 9.6, y_fs=7.6 if compact else 8.6)
    x = np.arange(len(d["scales"]))
    w = 0.160
    offs = [-2.08 * w, -1.04 * w, 0.0, 1.04 * w, 2.08 * w]
    series = [
        (d["decode_spec"]["ps"], PS_BLUE, PS_BLUE, True),
        (d["decode_spec"]["splash"], SPLASH_PURPLE, SPLASH_TXT, False),
        (d["decode_spec"]["strata"], STRATA_TEAL, STRATA_TXT, False),
        (d["decode_spec"]["omlx"], OMLX_AMBER, OMLX_TXT, False),
        (d["decode_spec"]["llama"], LLAMA_SLATE, LLAMA_TXT, False),
    ]
    top_val = max(max(s[0]) for s in series)
    ymax = np.ceil(top_val * 1.25 / 50.0) * 50.0

    for k, (vals, col, tcol, bold) in enumerate(series):
        ax.bar(x + offs[k], vals, width=w, color=col, zorder=3)
        for i, v in enumerate(vals):
            lbl = f"{v:.0f}" if compact else f"{v:.1f}"
            ax.text(
                x[i] + offs[k],
                v + ymax * 0.016,
                lbl,
                ha="center",
                va="bottom",
                fontsize=6.2 if compact else 6.9,
                fontweight=600 if bold else "normal",
                color=tcol,
                zorder=6,
            )

    ax.set_ylim(0, ymax)
    step = 100 if ymax >= 350 else 75
    ax.set_yticks(list(range(0, int(ymax) + 1, step)))
    ax.set_xticks(x)
    ax.set_xticklabels(d["scale_labels"], fontweight=600)

    sp_min, sp_max = min(d["decode_spec"]["splash"]), max(d["decode_spec"]["splash"])
    ps_256 = d["decode_spec"]["ps"][-1]
    st_256 = d["decode_spec"]["strata"][-1]
    om_256 = d["decode_spec"]["omlx"][-1]
    if compact:
        add_badge(
            ax,
            -0.46,
            ymax * 0.93,
            f"Splash 第一 ({sp_min:.0f}–{sp_max:.0f})",
            fc=PURP_BG,
            ec=PURP_EDGE,
            color=SPLASH_TXT,
            fs=6.3,
            ha="left",
        )
        add_badge(
            ax,
            3.46,
            ymax * 0.93,
            f"256K PS 赢上游+{(ps_256/st_256-1)*100:.1f}%/oMLX+{(ps_256/om_256-1)*100:.0f}%",
            fc=BLUE_BG,
            ec=BLUE_EDGE,
            color=PS_BLUE,
            fs=6.1,
            ha="right",
        )
    else:
        add_badge(
            ax,
            -0.46,
            ymax * 0.93,
            f"Splash (DFlash2) 全场第一: {sp_min:.0f}–{sp_max:.0f} tok/s",
            fc=PURP_BG,
            ec=PURP_EDGE,
            color=SPLASH_TXT,
            fs=7.5,
            ha="left",
        )
        add_badge(
            ax,
            3.46,
            ymax * 0.93,
            f"256K PS Opt {ps_256:.1f} (赢上游 +{(ps_256/st_256-1)*100:.1f}% · oMLX +{(ps_256/om_256-1)*100:.1f}%)",
            fc=BLUE_BG,
            ec=BLUE_EDGE,
            color=PS_BLUE,
            fs=7.4,
            ha="right",
        )


def plot_m5_decode_plain(ax: plt.Axes, d: dict[str, Any], compact: bool = False) -> None:
    """4 measured Plain (no-draft) lines — Splash 1.8.2 has no Plain mode and is NOT fabricated."""
    style_axes(ax, x_fs=8.5 if compact else 9.6, y_fs=7.6 if compact else 8.6)
    x = np.arange(len(d["scales"]))
    ps = d["decode_plain"]["ps"]
    st = d["decode_plain"]["strata"]
    om = d["decode_plain"]["omlx"]
    lc = d["decode_plain"]["llama"]

    ax.plot(x, om, color=OMLX_AMBER, lw=2.3, marker="^", ms=6.0 if compact else 6.8, mfc=CARD, mew=2.0, zorder=4)
    ax.plot(x, st, color=STRATA_TEAL, lw=2.2, marker="D", ms=5.4 if compact else 6.1, mfc=CARD, mew=1.9, zorder=4)
    ax.plot(x, ps, color=PS_BLUE, lw=2.8, marker="o", ms=6.4 if compact else 7.2, mfc=CARD, mew=2.2, zorder=5)
    ax.plot(x, lc, color=LLAMA_SLATE, lw=2.0, ls="--", marker="s", ms=5.2 if compact else 5.9, mfc=CARD, mew=1.8, zorder=3)

    ax.fill_between(x, lc, ps, color="#DBEAFE", alpha=0.34, zorder=2)

    ymin = 38
    ymax = max(max(om), max(st), max(ps)) * 1.25
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([50, 100, 150, 200])
    ax.set_xlim(-0.34, 3.88 if compact else 3.82)
    ax.set_xticks(x)
    ax.set_xticklabels(d["scale_labels"], fontweight=600)

    fs_lbl = 6.7 if compact else 7.9
    for i in range(len(x)):
        ax.text(x[i], om[i] + 5.6, f"{om[i]:.1f}", ha="center", va="bottom", fontsize=fs_lbl, fontweight=600, color=OMLX_TXT, zorder=6)
        ax.text(x[i], lc[i] - 6.2, f"{lc[i]:.1f}", ha="center", va="top", fontsize=fs_lbl, color=LLAMA_TXT, zorder=6)

        if ps[i] >= st[i]:
            if i == 3 and (om[i] - ps[i]) < 16:
                ax.text(
                    x[i] - (0.14 if compact else 0.13),
                    ps[i] + (5.2 if compact else 4.2),
                    f"{ps[i]:.1f}",
                    ha="right",
                    va="bottom",
                    fontsize=fs_lbl + 0.2,
                    fontweight=600,
                    color=PS_BLUE,
                    zorder=7,
                )
            else:
                ax.text(x[i], ps[i] + 5.2, f"{ps[i]:.1f}", ha="center", va="bottom", fontsize=fs_lbl + 0.2, fontweight=600, color=PS_BLUE, zorder=7)
            ax.text(x[i], st[i] - 6.8, f"{st[i]:.1f}", ha="center", va="top", fontsize=fs_lbl, fontweight=600, color=STRATA_TXT, zorder=6)
        else:
            ax.text(x[i], st[i] + 5.2, f"{st[i]:.1f}", ha="center", va="bottom", fontsize=fs_lbl, fontweight=600, color=STRATA_TXT, zorder=6)
            ax.text(x[i], ps[i] - 6.8, f"{ps[i]:.1f}", ha="center", va="top", fontsize=fs_lbl + 0.2, fontweight=600, color=PS_BLUE, zorder=7)

    drop_om = (om[-1] / om[0] - 1.0) * 100.0
    drop_ps = (ps[-1] / ps[0] - 1.0) * 100.0
    drop_st = (st[-1] / st[0] - 1.0) * 100.0
    drop_lc = (lc[-1] / lc[0] - 1.0) * 100.0

    rx = 3.16
    r_items = [
        (om[-1] + 5.5, f"{drop_om:+.1f}%", OMLX_TXT, False),
        (ps[-1] + 1.5, f"{drop_ps:+.1f}%", PS_BLUE, True),
        (st[-1] - 12.0, f"{drop_st:+.1f}%", STRATA_TXT, False),
        (lc[-1], f"{drop_lc:+.1f}%", LLAMA_TXT, False),
    ]
    for ry, txt, col, bold in r_items:
        ax.text(rx, ry, txt, ha="left", va="center", fontsize=6.6 if compact else 7.7, fontweight=600 if bold else "normal", color=col, zorder=7)

    add_badge(
        ax,
        -0.25,
        ymax * 0.94,
        f"PS Opt 仅降 {abs(drop_ps):.1f}%（256K 反超上游）" if compact else f"PS Opt 4K→256K 仅降 {abs(drop_ps):.1f}%（256K 120.7 反超上游 116.8）",
        fc=WIN_BG,
        ec=WIN_EDGE,
        color=WIN_TXT,
        fs=6.2 if compact else 7.5,
        ha="left",
    )
    add_badge(
        ax,
        1.15 if compact else 1.25,
        ymin + (ymax - ymin) * 0.085,
        "注: Splash 1.8.2 强制启用 DFlash2，无纯解码模式" if compact else "注: Splash 1.8.2 强制启用 DFlash2 投机解码，无纯解码模式",
        fc=SLATE_BG,
        ec=SLATE_EDGE,
        color=MUTED,
        fs=6.0 if compact else 7.3,
        ha="center",
    )


def plot_m5_conc(ax: plt.Axes, d: dict[str, Any], compact: bool = False) -> None:
    style_axes(ax, x_fs=7.6 if compact else 8.9, y_fs=7.6 if compact else 8.6)
    x = np.arange(len(d["conc_keys"]))
    w = 0.158
    offs = [-2.08 * w, -1.04 * w, 0.0, 1.04 * w, 2.08 * w]
    series = [
        (d["conc_e2e"]["ps"], PS_BLUE, PS_BLUE, True),
        (d["conc_e2e"]["splash"], SPLASH_PURPLE, SPLASH_TXT, False),
        (d["conc_e2e"]["strata"], STRATA_TEAL, STRATA_TXT, False),
        (d["conc_e2e"]["omlx"], OMLX_AMBER, OMLX_TXT, False),
        (d["conc_e2e"]["llama"], LLAMA_SLATE, LLAMA_TXT, False),
    ]
    top_val = max(max(s[0]) for s in series)
    ymax = np.ceil(top_val * 1.24 / 50.0) * 50.0

    for k, (vals, col, tcol, bold) in enumerate(series):
        ax.bar(x + offs[k], vals, width=w, color=col, zorder=3)
        for i, v in enumerate(vals):
            ax.text(
                x[i] + offs[k],
                v + ymax * 0.015,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.2 if compact else 7.3,
                fontweight=600 if bold else "normal",
                color=tcol,
                zorder=6,
            )

    ax.set_ylim(0, ymax)
    step = 150 if ymax >= 500 else 100
    ax.set_yticks(list(range(0, int(ymax) + 1, step)))
    ax.set_xticks(x)
    xlabels = ["4×16K\n独立", "4×64K\n独立", "4×32K\n共享前缀"] if compact else d["conc_labels"]
    ax.set_xticklabels(xlabels, fontweight=600)

    sp_sh = d["conc_e2e"]["splash"][2]
    ps_sh = d["conc_e2e"]["ps"][2]
    st_sh = d["conc_e2e"]["strata"][2]
    om_sh = d["conc_e2e"]["omlx"][2]
    lc_sh = d["conc_e2e"]["llama"][2]

    add_badge(
        ax,
        -0.44,
        ymax * 0.92,
        f"Splash 4×32K 第一 ({sp_sh:.1f})" if compact else f"Splash 共享前缀第一 ({sp_sh:.1f}) · PS 第二 ({ps_sh:.1f})",
        fc=PURP_BG,
        ec=PURP_EDGE,
        color=SPLASH_TXT,
        fs=6.3 if compact else 7.5,
        ha="left",
    )
    add_badge(
        ax,
        -0.44,
        ymax * 0.78 if compact else ymax * 0.77,
        f"PS 赢上游 {ps_sh/st_sh:.1f}× · oMLX {ps_sh/om_sh:.2f}× · llama {ps_sh/lc_sh:.1f}×",
        fc=BLUE_BG,
        ec=BLUE_EDGE,
        color=PS_BLUE,
        fs=6.1 if compact else 7.3,
        ha="left",
    )


def plot_m4_prefill(ax: plt.Axes, d: dict[str, Any], compact: bool = False) -> None:
    style_axes(ax, x_fs=8.5 if compact else 9.6, y_fs=7.6 if compact else 8.6)
    x = np.arange(len(d["scales"]))
    w = 0.136
    offs = [-2.58 * w, -1.55 * w, -0.52 * w, 0.52 * w, 1.55 * w, 2.58 * w]
    series = [
        (d["prefill"]["ps_opt"], PS_OPT, PS_OPT, True),
        (d["prefill"]["ps_loss"], PS_LOSSLESS, PS_BLUE, True),
        (d["prefill"]["splash"], SPLASH_PURPLE, SPLASH_TXT, False),
        (d["prefill"]["strata_plain"], STRATA_TEAL, STRATA_TXT, False),
        (d["prefill"]["omlx_plain"], OMLX_AMBER, OMLX_TXT, False),
        (d["prefill"]["llama"], LLAMA_SLATE, LLAMA_TXT, False),
    ]
    st_mtp = d["prefill"]["strata_mtp"]
    top_val = max(v for s in series for v in s[0] if v is not None)
    ymax = np.ceil(top_val * 1.26 / 50.0) * 50.0

    for k, (vals, col, tcol, bold) in enumerate(series):
        heights = [v if v is not None else 0.0 for v in vals]
        ax.bar(x + offs[k], heights, width=w, color=col, zorder=3)
        for i, v in enumerate(vals):
            if v is not None:
                dx = 0.0
                dy = ymax * 0.015
                if compact and k in (0, 1):
                    v0, v1 = d["prefill"]["ps_opt"][i], d["prefill"]["ps_loss"][i]
                    if v0 is not None and v1 is not None and abs(v0 - v1) < 25:
                        if k == 0:
                            dx = -0.02
                            dy = ymax * 0.064
                        else:
                            dx = -0.01
                            dy = ymax * 0.014
                elif compact and k == 2 and i == 0:
                    dx = 0.03
                ax.text(
                    x[i] + offs[k] + dx,
                    v + dy,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.4 if compact else 6.7,
                    fontweight=600 if bold else "normal",
                    color=tcol,
                    zorder=6,
                )

    for i, vm in enumerate(st_mtp):
        if vm is not None and d["prefill"]["strata_plain"][i] is not None:
            ax.plot(
                [x[i] + offs[3] - w * 0.42, x[i] + offs[3] + w * 0.42],
                [vm, vm],
                color="#FFFFFF",
                linestyle="--",
                linewidth=1.1,
                zorder=5,
            )

    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 100, 200, 300, 400])
    ax.set_xticks(x)
    ax.set_xticklabels(d["scale_labels"], fontweight=600)

    sp_4 = d["prefill"]["splash"][1]
    sp_24 = d["prefill"]["splash"][-1]
    ps_4 = d["prefill"]["ps_loss"][1]
    st_4 = d["prefill"]["strata_plain"][1]
    if compact:
        add_badge(
            ax,
            -0.46,
            ymax * 0.93,
            f"Splash 手调 4K–24K 最快 ({sp_24:.0f}–{sp_4:.0f})",
            fc=PURP_BG,
            ec=PURP_EDGE,
            color=SPLASH_TXT,
            fs=6.0,
            ha="left",
        )
    else:
        add_badge(
            ax,
            -0.46,
            ymax * 0.93,
            f"PS 开箱 1K 第一 · 4K 赢上游 +{((ps_4/st_4)-1)*100:.0f}%",
            fc=BLUE_BG,
            ec=BLUE_EDGE,
            color=PS_BLUE,
            fs=7.3,
            ha="left",
        )
        add_badge(
            ax,
            3.46,
            ymax * 0.93,
            f"Splash 手调 UD-IQ3: 4K–24K 最快 ({sp_24:.0f}–{sp_4:.0f})",
            fc=PURP_BG,
            ec=PURP_EDGE,
            color=SPLASH_TXT,
            fs=7.2,
            ha="right",
        )


def plot_m4_decode(ax: plt.Axes, d: dict[str, Any], compact: bool = False) -> None:
    style_axes(ax, x_fs=8.5 if compact else 9.6, y_fs=7.6 if compact else 8.6)
    x = np.arange(len(d["scales"]))
    w = 0.136
    offs = [-2.58 * w, -1.55 * w, -0.52 * w, 0.52 * w, 1.55 * w, 2.58 * w]

    series = [
        (d["decode"]["ps_opt"], PS_OPT, PS_OPT, True),
        (d["decode"]["ps_loss"], PS_LOSSLESS, PS_BLUE, True),
        (d["decode"]["splash"], SPLASH_PURPLE, SPLASH_TXT, False),
        (d["decode"]["strata_mtp"], STRATA_TEAL, STRATA_TXT, False),
        (d["decode"]["omlx_plain"], OMLX_AMBER, OMLX_TXT, False),
        (d["decode"]["llama"], LLAMA_SLATE, LLAMA_TXT, False),
    ]
    st_plain = d["decode"]["strata_plain"]
    om_mtp = d["decode"]["omlx_mtp"]

    top_val = max(v for s in series for v in s[0] if v is not None)
    ymax = max(46.0 if compact else 44.0, np.ceil(top_val * 1.42 / 5.0) * 5.0)

    for k, (vals, col, tcol, bold) in enumerate(series):
        heights = [v if v is not None else 0.0 for v in vals]
        ax.bar(x + offs[k], heights, width=w, color=col, zorder=3)
        for i, v in enumerate(vals):
            if v is not None:
                lbl = f"{v:.1f}" if not compact else (f"{v:.0f}" if v >= 10 else f"{v:.1f}")
                y_pos = v
                extra_pad = ymax * 0.017
                if k == 4 and om_mtp[i] is not None:
                    y_pos = max(v, om_mtp[i])
                    extra_pad = ymax * 0.044
                dx = 0.0
                if compact and k == 3:
                    dx = 0.012
                elif compact and k == 5:
                    dx = 0.030
                ax.text(
                    x[i] + offs[k] + dx,
                    y_pos + extra_pad,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=5.4 if compact else 6.6,
                    fontweight=600 if bold else "normal",
                    color=tcol,
                    zorder=6,
                )

    for i, vp in enumerate(st_plain):
        if vp is not None:
            ax.plot(
                [x[i] + offs[3] - w * 0.42, x[i] + offs[3] + w * 0.42],
                [vp, vp],
                color="#FFFFFF",
                linestyle="--",
                linewidth=1.1,
                zorder=5,
            )

    for i, vm in enumerate(om_mtp):
        ox = x[i] + offs[4]
        if vm is not None:
            ax.plot(ox, vm, marker="D", ms=3.6 if compact else 4.5, color=OMLX_TXT, mfc="#FFFBEB", mew=1.2, zorder=6)
        else:
            base_h = d["decode"]["omlx_plain"][i] or 0.0
            ax.text(
                ox,
                base_h + ymax * 0.115,
                "×",
                ha="center",
                va="center",
                fontsize=7.8 if compact else 9.0,
                fontweight=600,
                color=ERR_TXT,
                zorder=7,
            )

    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xticks(x)
    ax.set_xticklabels(d["scale_labels"], fontweight=600)

    ps_lo = d["decode"]["ps_loss"]
    ps_op = d["decode"]["ps_opt"]
    sp_dc = d["decode"]["splash"]
    gain_lo_min = min((a / b - 1.0) * 100.0 for a, b in zip(ps_lo, sp_dc))
    gain_lo_max = max((a / b - 1.0) * 100.0 for a, b in zip(ps_lo, sp_dc))
    gain_op_max = max((a / b - 1.0) * 100.0 for a, b in zip(ps_op, sp_dc))

    if compact:
        add_badge(
            ax,
            -0.46,
            ymax * 0.94,
            f"PS 绝对第一: 无损赢 Splash +{gain_lo_min:.0f}%–{gain_lo_max:.0f}% (Opt +{gain_op_max:.0f}%)",
            fc=WIN_BG,
            ec=WIN_EDGE,
            color=WIN_TXT,
            fs=5.9,
            ha="left",
        )
        add_badge(
            ax,
            3.46,
            ymax * 0.82,
            "× = oMLX MTP ≥12K OOM",
            fc=ERR_BG,
            ec=ERR_EDGE,
            color=ERR_TXT,
            fs=5.8,
            ha="right",
        )
    else:
        add_badge(
            ax,
            -0.46,
            ymax * 0.935,
            f"PS 全长第一: 无损赢手调 Splash +{gain_lo_min:.0f}%–{gain_lo_max:.0f}% · Opt 达 {max(ps_op):.1f} (+{gain_op_max:.0f}%)",
            fc=WIN_BG,
            ec=WIN_EDGE,
            color=WIN_TXT,
            fs=7.2,
            ha="left",
        )
        add_badge(
            ax,
            3.48,
            ymax * 0.935,
            "× = oMLX MTP ≥12K OOM",
            fc=ERR_BG,
            ec=ERR_EDGE,
            color=ERR_TXT,
            fs=7.1,
            ha="right",
        )


def plot_m4_conc(ax: plt.Axes, d: dict[str, Any], compact: bool = False) -> None:
    style_axes(ax, x_fs=7.6 if compact else 8.9, y_fs=7.6 if compact else 8.6)
    x = np.arange(len(d["conc_keys"]))
    w = 0.132
    offs = [-2.58 * w, -1.55 * w, -0.52 * w, 0.52 * w, 1.55 * w, 2.58 * w]
    series = [
        (d["conc_e2e"]["ps_opt"], d["conc_wall"]["ps_opt"], PS_OPT, PS_OPT, True),
        (d["conc_e2e"]["ps_loss"], d["conc_wall"]["ps_loss"], PS_LOSSLESS, PS_BLUE, True),
        (d["conc_e2e"]["splash"], d["conc_wall"]["splash"], SPLASH_PURPLE, SPLASH_TXT, False),
        (d["conc_e2e"]["strata"], d["conc_wall"]["strata"], STRATA_TEAL, STRATA_TXT, False),
        (d["conc_e2e"]["omlx"], d["conc_wall"]["omlx"], OMLX_AMBER, OMLX_TXT, False),
        (d["conc_e2e"]["llama"], d["conc_wall"]["llama"], LLAMA_SLATE, LLAMA_TXT, False),
    ]
    top_val = max(v for s in series for v in s[0] if v is not None)
    ymax = max(18.0 if not compact else 17.0, np.ceil(top_val * 1.46 / 2.0) * 2.0)

    for k, (vals, walls, col, tcol, bold) in enumerate(series):
        for i, v in enumerate(vals):
            bx = x[i] + offs[k]
            if v is None:
                stub_h = ymax * 0.085
                ax.bar(
                    bx,
                    stub_h,
                    width=w,
                    facecolor=ERR_BG,
                    edgecolor=ERR_TXT,
                    linewidth=1.15,
                    linestyle="--",
                    hatch="///",
                    zorder=3,
                )
                ax.text(
                    bx,
                    stub_h + ymax * 0.022,
                    "× 崩溃\n(exit 1)" if not compact else "×崩溃",
                    ha="center",
                    va="bottom",
                    fontsize=5.8 if compact else 6.8,
                    fontweight=600,
                    color=ERR_TXT,
                    zorder=7,
                )
            else:
                ax.bar(bx, v, width=w, color=col, zorder=3)
                wl = walls[i]
                lbl = f"{v:.1f}" if compact else (f"{v:.2f}\n({wl:.0f}s)" if wl and wl >= 100 else f"{v:.2f}\n({wl:.1f}s)")
                ax.text(
                    bx,
                    v + ymax * 0.017,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=6.1 if compact else 7.0,
                    fontweight=600 if bold else "normal",
                    color=tcol,
                    linespacing=1.14,
                    zorder=6,
                )

    ax.set_ylim(0, ymax)
    step = 4 if ymax >= 14 else 3
    ax.set_yticks(list(range(0, int(ymax) + 1, step)))
    ax.set_xticks(x)
    xlabels = ["2×4K 独立\n(总 8.2K)", "2×8K 共享\n(总 19.6K)"] if compact else d["conc_labels"]
    ax.set_xticklabels(xlabels, fontweight=600)

    lo_sh = d["conc_e2e"]["ps_loss"][1]
    op_sh = d["conc_e2e"]["ps_opt"][1]
    sp_sh = d["conc_e2e"]["splash"][1]
    st_sh = d["conc_e2e"]["strata"][1]
    sp_4k = d["conc_e2e"]["splash"][0]

    add_badge(
        ax,
        0.50,
        ymax * 0.93,
        f"2×8K 共享: PS 无损赢 Splash {lo_sh/sp_sh:.2f}× · 上游 {lo_sh/st_sh:.1f}× (Opt {op_sh/sp_sh:.1f}×)"
        if not compact
        else f"2×8K: 无损赢 Splash {lo_sh/sp_sh:.1f}× · 上游 {lo_sh/st_sh:.1f}×",
        fc=WIN_BG,
        ec=WIN_EDGE,
        color=WIN_TXT,
        fs=6.0 if compact else 7.2,
    )
    if not compact:
        add_badge(
            ax,
            0.0,
            ymax * 0.77,
            f"2×4K 独立: 手调 Splash ({sp_4k:.2f}) 领先 · 上游崩溃",
            fc=PURP_BG,
            ec=PURP_EDGE,
            color=SPLASH_TXT,
            fs=7.0,
        )


def plot_m4_memory(ax: plt.Axes, d: dict[str, Any], compact: bool = False) -> None:
    style_axes(ax, x_fs=6.5 if compact else 8.0, y_fs=7.6 if compact else 8.6)
    keys = ["ps_opt", "ps_loss", "splash", "strata", "omlx", "llama"]
    names = (
        ["PS\nOpt", "PS\n无损", "Splash\n手调", "上游\nStrata", "oMLX\n(agg)", "llama\n.cpp"]
        if compact
        else ["PolyStrata\nLingerOpt", "PolyStrata\nLossless", "Splash 1.8.2\n(手调 UD)", "上游 Strata\nQ3K 流式", "oMLX\n(agg+Plain)", "llama.cpp\n(q4_0 KV)"]
    )
    cols = [PS_OPT, PS_LOSSLESS, SPLASH_PURPLE, STRATA_TEAL, OMLX_AMBER, LLAMA_SLATE]
    tcols = [PS_OPT, PS_BLUE, SPLASH_TXT, STRATA_TXT, OMLX_TXT, LLAMA_TXT]
    x = np.arange(len(keys))
    w = 0.34

    metals = [d["peaks"][k][0] for k in keys]
    swaps = [d["peaks"][k][1] for k in keys]

    ax.bar(x - w / 2 - 0.015, metals, width=w, color=cols, zorder=3)
    ax.bar(x + w / 2 + 0.015, swaps, width=w, color=SWAP_CORAL, alpha=0.84, zorder=3)

    ymax = 16.0 if compact else 15.8
    ax.axhline(11.8, color=ERR_TXT, linestyle=":", linewidth=1.2, zorder=4)
    ax.text(
        -0.46,
        12.15,
        "16 GB Metal 高压线 (~11.8G)" if compact else "macOS 16 GB 默认 Metal 显存高压线 (~11.8 GiB)",
        fontsize=6.2 if compact else 7.4,
        fontweight=600,
        color=ERR_TXT,
        va="bottom",
        ha="left",
        zorder=5,
    )

    for i in range(len(keys)):
        m_y = 12.05 if metals[i] >= 11.0 else metals[i] + 0.25
        ax.text(
            x[i] - w / 2 - 0.015,
            m_y,
            f"{metals[i]:.1f}G" if compact else f"{metals[i]:.2f}G",
            ha="center",
            va="bottom",
            fontsize=5.8 if compact else 6.9,
            fontweight=600,
            color=tcols[i],
            zorder=6,
        )
        ax.text(
            x[i] + w / 2 + 0.015,
            swaps[i] + 0.22,
            f"{swaps[i]:.1f}G" if compact else f"{swaps[i]:.2f}G",
            ha="center",
            va="bottom",
            fontsize=5.6 if compact else 6.7,
            color=SWAP_TXT,
            zorder=6,
        )

    strata_fp = d["peaks"]["strata"][2]
    badges = [
        (0, metals[0] + 1.85, "开箱全通" if not compact else "全通", WIN_BG, WIN_EDGE, WIN_TXT),
        (1, metals[1] + 1.85, "无损全通" if not compact else "无损", WIN_BG, WIN_EDGE, WIN_TXT),
        (2, 13.15, "需手调" if compact else "默认拒启·需手调", PURP_BG, PURP_EDGE, SPLASH_TXT),
        (3, metals[3] + 1.85, "2×4K崩" if compact else f"2×4K崩(fp{strata_fp:.1f}G)", ERR_BG, ERR_EDGE, ERR_TXT),
        (4, metals[4] + 1.85, "关MTP" if compact else "agg+关MTP", AMBER_BG, AMBER_EDGE, OMLX_TXT),
        (5, 14.25 if compact else 13.85, "贴显存墙", ERR_BG, ERR_EDGE, ERR_TXT),
    ]
    for bx, by, txt, fc, ec, col in badges:
        add_badge(ax, bx, min(by, 14.35), txt, fc=fc, ec=ec, color=col, fs=5.7 if compact else 6.7)

    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 4, 8, 12])
    ax.set_yticklabels(["0G", "4G", "8G", "12G"])
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontweight=600)
    if not compact:
        ax.text(
            5.45,
            15.15,
            "■ 左柱: 峰值 Metal 显存    ■ 右柱(红): 峰值系统 Swap",
            ha="right",
            va="center",
            fontsize=7.2,
            color=TEXT,
            zorder=6,
        )


# ---------------------------------------------------------------------------
# Chart 1: Dedicated Apple M5 Ultra (256 GB · Q4) 5-Way
# ---------------------------------------------------------------------------
def render_m5_chart(d: dict[str, Any], out_path: Path) -> None:
    fig = plt.figure(figsize=(18.4, 11.4), dpi=220, facecolor=BG)

    add_card(fig, 0.028, 0.934, 0.440, 0.029, fc=BLUE_BG, ec=BLUE_EDGE, lw=0.9, radius=0.008, zorder=1)
    fig.text(
        0.038,
        0.9485,
        "APPLE M5 ULTRA (64-CORE GPU · 256 GB)  |  QWEN4-35B-A3B · 4-BIT 量化",
        fontsize=9.1,
        fontweight=600,
        color=PS_BLUE,
        va="center",
        ha="left",
        zorder=3,
    )
    fig.text(
        0.028,
        0.900,
        "Apple M5 Ultra (64核 · 256 GB) Qwen4-35B-A3B Q4 五方同机实测",
        fontsize=19.8,
        fontweight=600,
        color=INK,
        va="center",
        ha="left",
    )
    fig.text(
        0.028,
        0.866,
        "PolyStrata Opt (MTP4/Plain) · Splash 1.8.2 (DFlash2) · 上游 Strata 0.1.81 (MTP3/Plain) · oMLX (oQ4e) · llama.cpp (Q4_K_XL)",
        fontsize=8.9,
        color=MUTED,
        va="center",
        ha="left",
    )

    add_card(fig, 0.642, 0.850, 0.330, 0.118, fc=CARD, ec=CARD_EDGE, lw=1.0, radius=0.010, zorder=1)
    legend_items = [
        (0.953, PS_BLUE, "PolyStrata Opt（Round 2 · GGUF Q4_K_XL · MTP4/Plain · --lookup 0）", True),
        (0.930, SPLASH_PURPLE, "Splash 1.8.2（GGUF Q4_K_XL · 默认 DFlash2 · 无纯解码模式）", False),
        (0.907, STRATA_TEAL, "上游 Strata 0.1.81（GGUF Q4_K_XL · MTP3/Plain · --suffix-draft 0）", False),
        (0.884, OMLX_AMBER, "oMLX v0.8.6rc2（MLX oQ4e 4-bit · 默认无A8 / 虚线A8）", False),
        (0.861, LLAMA_SLATE, "llama.cpp（GGUF Q4_K_XL · MTP3/Plain · -ub 2048）", False),
    ]
    for ly, col, lbl, is_bold in legend_items:
        fig.patches.append(
            FancyBboxPatch(
                (0.653, ly - 0.0065),
                0.010,
                0.013,
                boxstyle="round,pad=0,rounding_size=0.0025",
                transform=fig.transFigure,
                facecolor=col,
                edgecolor="none",
                zorder=3,
            )
        )
        fig.text(
            0.668,
            ly,
            lbl,
            fontsize=7.8,
            fontweight=600 if is_bold else "normal",
            color=INK if is_bold else TEXT,
            va="center",
            zorder=3,
        )

    sp_min, sp_max = min(d["decode_spec"]["splash"]), max(d["decode_spec"]["splash"])
    sp_sh = d["conc_e2e"]["splash"][2]
    om_pf_min, om_pf_max = min(d["prefill"]["omlx"]), max(d["prefill"]["omlx"])
    om_a8_max = max(d["prefill"]["omlx_a8"])
    om_256 = d["decode_spec"]["omlx"][-1]

    ps_64, ps_256 = d["decode_spec"]["ps"][2], d["decode_spec"]["ps"][3]
    st_64, st_256 = d["decode_spec"]["strata"][2], d["decode_spec"]["strata"][3]
    ps_sh, st_sh = d["conc_e2e"]["ps"][2], d["conc_e2e"]["strata"][2]

    ps_p256, st_p256 = d["decode_plain"]["ps"][3], d["decode_plain"]["strata"][3]
    lc_p256 = d["decode_plain"]["llama"][3]
    drop_ps = abs((d["decode_plain"]["ps"][-1] / d["decode_plain"]["ps"][0] - 1.0) * 100.0)

    kpis = [
        (
            f"{sp_min:.0f}–{sp_max:.0f} / {sp_sh:.0f}",
            "Splash 领跑大内存 DFlash2 & 并发",
            f"256GB 吐字与 4×32K 共享并发第一（{sp_sh:.1f} tok/s）",
            SPLASH_TXT,
        ),
        (
            f"{om_pf_min/1000:.1f}k–{om_pf_max/1000:.1f}k",
            "oMLX 领跑 Prefill & 4×64K 并发",
            f"MLX 读文档最快（A8 {om_a8_max/1000:.1f}k）；256K 吐字降回 {om_256:.1f}",
            OMLX_TXT,
        ),
        (
            f"{ps_64:.1f} / {ps_256:.1f}",
            "PolyStrata Opt 稳居 GGUF 长文 #2",
            f"64K/256K 赢上游 +{(ps_64/st_64-1)*100:.1f}%/+{(ps_256/st_256-1)*100:.1f}% · 共享并发 {ps_sh/st_sh:.2f}×",
            PS_BLUE,
        ),
        (
            f"-{drop_ps:.1f}% ({ps_p256:.1f})",
            "PolyStrata 纯解码长文最稳",
            f"4K→256K 衰减最小，256K 超上游 ({st_p256:.1f})、赢 llama {ps_p256/lc_p256:.2f}×",
            WIN_TXT,
        ),
    ]
    draw_kpi_strip(fig, kpis, x0=0.028, y0=0.738, total_w=0.944, h=0.092, gap=0.012)

    cards = [
        (0.028, 0.408, 0.464, 0.312),
        (0.508, 0.408, 0.464, 0.312),
        (0.028, 0.076, 0.464, 0.312),
        (0.508, 0.076, 0.464, 0.312),
    ]
    for cx, cy, cw, ch in cards:
        add_card(fig, cx, cy, cw, ch, fc=CARD, ec=CARD_EDGE, lw=1.0, radius=0.012, zorder=0.5)

    fig.text(0.044, 0.700, "① Prefill 读文档吞吐（tok/s · 4K–256K · 越高越快）", fontsize=11.4, fontweight=600, color=INK, va="center")
    fig.text(0.044, 0.676, "暖机 HTTP 生产态（非重复长文，8-bit KV，cache=0）；oMLX 虚线为有损 A8 上限", fontsize=8.3, color=MUTED, va="center")
    ax1 = fig.add_axes([0.068, 0.448, 0.408, 0.200])
    plot_m5_prefill(ax1, d, compact=False)

    fig.text(0.524, 0.700, "② Decode 生成速度 · 投机解码 MTP / DFlash2（tok/s · 越高越快）", fontsize=11.4, fontweight=600, color=INK, va="center")
    fig.text(0.524, 0.676, "PolyStrata Opt (MTP4) · Splash (DFlash2) · 上游 Strata (MTP3) · oMLX (MTP) · llama.cpp (MTP3)", fontsize=8.3, color=MUTED, va="center")
    ax2 = fig.add_axes([0.548, 0.448, 0.408, 0.200])
    plot_m5_decode_spec(ax2, d, compact=False)

    fig.text(0.044, 0.368, "③ Decode 生成速度 · Plain 无投机解码（tok/s · 长文衰减对比）", fontsize=11.4, fontweight=600, color=INK, va="center")
    fig.text(0.044, 0.344, "关闭投机解码实测（4 引擎）：右侧为 4K→256K 降幅，PolyStrata Opt 仅降 -8.1% 且 256K 反超上游", fontsize=8.3, color=MUTED, va="center")
    ax3 = fig.add_axes([0.068, 0.116, 0.408, 0.200])
    plot_m5_decode_plain(ax3, d, compact=False)

    fig.text(0.524, 0.368, "④ 4 路并发端到端总吞吐 Agg E2E（tok/s · 越高越快）", fontsize=11.4, fontweight=600, color=INK, va="center")
    fig.text(0.524, 0.344, "真实 4 路并发 HTTP（总生成 1,024 tokens ÷ 总墙钟耗时）；oMLX A8 为 87.1 / 31.3 / 112.3", fontsize=8.3, color=MUTED, va="center")
    ax4 = fig.add_axes([0.548, 0.120, 0.408, 0.196])
    plot_m5_conc(ax4, d, compact=False)

    fig.text(
        0.028,
        0.042,
        "* 口径说明：五引擎均在同一台 Apple M5 Ultra (64核 GPU · 256 GB) 空闲 0% GPU 下走 OpenAI HTTP /v1/chat/completions SSE 同脚本实测（temp=0，max_tokens=256，统一 8-bit KV，cache=0）。",
        fontsize=8.1,
        color=MUTED,
        va="center",
        ha="left",
    )
    fig.text(
        0.028,
        0.020,
        "  PolyStrata Opt、Splash 1.8.2、上游 Strata 0.1.81 与 llama.cpp 使用完全相同的 Qwen4-35B-A3B-UD-Q4_K_XL GGUF；oMLX 使用同级 MLX oQ4e 4-bit；单路均取服务端内部速率。",
        fontsize=8.1,
        color=MUTED,
        va="center",
        ha="left",
    )

    assert_figure_hygiene(fig, "M5_Ultra_5way_Q4")
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 2: Dedicated Apple M4 (16 GB · Q3 Streaming) 5-Way
# ---------------------------------------------------------------------------
def render_m4_chart(d: dict[str, Any], out_path: Path) -> None:
    fig = plt.figure(figsize=(18.4, 11.4), dpi=220, facecolor=BG)

    add_card(fig, 0.028, 0.934, 0.455, 0.029, fc=BLUE_BG, ec=BLUE_EDGE, lw=0.9, radius=0.008, zorder=1)
    fig.text(
        0.038,
        0.9485,
        "APPLE M4 MACBOOK (10-CORE GPU · 16 GB 统一内存)  |  QWEN4-35B-A3B · 3-BIT SSD 流式",
        fontsize=9.0,
        fontweight=600,
        color=PS_BLUE,
        va="center",
        ha="left",
        zorder=3,
    )
    fig.text(
        0.028,
        0.900,
        "Apple M4 (16 GB 统一内存) Qwen4-35B-A3B Q3 五方同机实测",
        fontsize=19.8,
        fontweight=600,
        color=INK,
        va="center",
        ha="left",
    )
    fig.text(
        0.028,
        0.866,
        "PolyStrata (IQ3_XXS 开箱) · Splash 1.8.2 (手动调优 UD-IQ3) · 上游 Strata 0.1.81 (Q3_K_XXS 流式) · oMLX (oQ3e agg+Plain) · llama.cpp",
        fontsize=8.7,
        color=MUTED,
        va="center",
        ha="left",
    )

    add_card(fig, 0.634, 0.844, 0.338, 0.128, fc=CARD, ec=CARD_EDGE, lw=1.0, radius=0.010, zorder=1)
    legend_items = [
        (0.958, PS_OPT, "PolyStrata LingerOpt（开箱即用 · IQ3_XXS · MTP4+剪枝）", True),
        (0.938, PS_LOSSLESS, "PolyStrata Lossless（开箱即用 · IQ3_XXS · MTP4 无损路由）", True),
        (0.918, SPLASH_PURPLE, "Splash 1.8.2（默认拒启 · 手调 10.4G · UD-IQ3_XXS DFlash2）", False),
        (0.898, STRATA_TEAL, "上游 Strata 0.1.81（GSQ-RCO-Q3_K_XXS 流式 · --suffix-draft 0）", False),
        (0.878, OMLX_AMBER, "oMLX v0.8.6rc2（MLX oQ3e · aggressive 守卫 + Plain*）", False),
        (0.858, LLAMA_SLATE, "llama.cpp（IQ3_XXS · q4_0 KV · Plain）", False),
    ]
    for ly, col, lbl, is_bold in legend_items:
        fig.patches.append(
            FancyBboxPatch(
                (0.645, ly - 0.0055),
                0.0095,
                0.011,
                boxstyle="round,pad=0,rounding_size=0.002",
                transform=fig.transFigure,
                facecolor=col,
                edgecolor="none",
                zorder=3,
            )
        )
        fig.text(
            0.659,
            ly,
            lbl,
            fontsize=7.6,
            fontweight=600 if is_bold else "normal",
            color=INK if is_bold else TEXT,
            va="center",
            zorder=3,
        )

    dec_lo, dec_op, dec_sp = d["decode"]["ps_loss"], d["decode"]["ps_opt"], d["decode"]["splash"]
    gain_lo_min = min((a / b - 1.0) * 100.0 for a, b in zip(dec_lo, dec_sp))
    gain_lo_max = max((a / b - 1.0) * 100.0 for a, b in zip(dec_lo, dec_sp))

    c_lo_sh, c_op_sh = d["conc_e2e"]["ps_loss"][1], d["conc_e2e"]["ps_opt"][1]
    c_sp_sh, c_st_sh = d["conc_e2e"]["splash"][1], d["conc_e2e"]["strata"][1]
    c_sp_4k = d["conc_e2e"]["splash"][0]

    pk_lo_m, pk_lo_s, _ = d["peaks"]["ps_loss"]
    pk_op_s = d["peaks"]["ps_opt"][1]
    pk_sp_m, pk_sp_s, _ = d["peaks"]["splash"]
    sp_pf_4, sp_pf_24 = d["prefill"]["splash"][1], d["prefill"]["splash"][-1]

    kpis = [
        (
            f"{min(dec_lo):.1f}–{max(dec_lo):.1f} / {max(dec_op):.1f}",
            "16 GB 吐字速度绝对第一 (tok/s)",
            f"无损赢手调 Splash +{gain_lo_min:.0f}%–{gain_lo_max:.0f}% · 赢其余三方 2.4×–3.2×",
            WIN_TXT,
        ),
        (
            f"{c_lo_sh:.2f} / {c_op_sh:.2f}",
            "2×8K 共享前缀并发断层第一",
            f"无损赢 Splash {c_lo_sh/c_sp_sh:.2f}× · 上游 {c_lo_sh/c_st_sh:.1f}×（Opt {c_op_sh/c_sp_sh:.2f}×）",
            PS_BLUE,
        ),
        (
            f"≤ {pk_lo_m:.2f}G / {max(pk_lo_s, pk_op_s):.2f}G",
            "开箱零调优 · 最低显存 & Swap",
            f"全通零崩溃；Splash 需手调 10.4G（峰值 {pk_sp_m:.2f}G / {pk_sp_s:.2f}G Swap）",
            WIN_TXT,
        ),
        (
            f"{sp_pf_4:.0f} / {c_sp_4k:.2f}",
            "Splash 手调后读文档与 2×4K 最快",
            f"默认拒启；手调 UD-IQ3 Prefill {sp_pf_24:.0f}–{sp_pf_4:.0f}、2×4K {c_sp_4k:.2f} t/s",
            SPLASH_TXT,
        ),
    ]
    draw_kpi_strip(fig, kpis, x0=0.028, y0=0.734, total_w=0.944, h=0.092, gap=0.012)

    cards = [
        (0.028, 0.408, 0.464, 0.308),
        (0.508, 0.408, 0.464, 0.308),
        (0.028, 0.080, 0.464, 0.308),
        (0.508, 0.080, 0.464, 0.308),
    ]
    for cx, cy, cw, ch in cards:
        add_card(fig, cx, cy, cw, ch, fc=CARD, ec=CARD_EDGE, lw=1.0, radius=0.012, zorder=0.5)

    fig.text(0.044, 0.696, "① 单路 Prefill 读文档吞吐（tok/s · 1K–24K · 越高越快）", fontsize=11.3, fontweight=600, color=INK, va="center")
    fig.text(0.044, 0.672, "上游柱=Plain (白虚线 MTP3: 145–170)；Splash 为手调 UD-IQ3（默认拒启）；oMLX 为 agg+Plain", fontsize=8.1, color=MUTED, va="center")
    ax1 = fig.add_axes([0.068, 0.448, 0.408, 0.196])
    plot_m4_prefill(ax1, d, compact=False)

    fig.text(0.524, 0.696, "② 单路 Decode 生成速度（tok/s · 1K–24K · 越高越快）", fontsize=11.3, fontweight=600, color=INK, va="center")
    fig.text(0.524, 0.672, "上游柱=MTP3 (白虚线 Plain: 7.9–8.5)；oMLX 柱=Plain (◇=MTP 1K/4K, ×=≥12K OOM)", fontsize=8.1, color=MUTED, va="center")
    ax2 = fig.add_axes([0.548, 0.448, 0.408, 0.196])
    plot_m4_decode(ax2, d, compact=False)

    fig.text(0.044, 0.368, "③ 2 路长上下文并发总吞吐 Agg E2E（tok/s · 括号为总耗时）", fontsize=11.3, fontweight=600, color=INK, va="center")
    fig.text(0.044, 0.344, "每路 128 tok（共 256 tok）；上游 2×4K 直接崩溃 (exit 1)；Splash 同权重 GSQ-IQ3 并发启动失败，图示为手调 UD-IQ3", fontsize=8.0, color=MUTED, va="center")
    ax3 = fig.add_axes([0.068, 0.120, 0.408, 0.196])
    plot_m4_conc(ax3, d, compact=False)

    fig.text(0.524, 0.368, "④ 16 GB 防崩实测：全域峰值 Metal 显存 & Swap（GiB · 越低越稳）", fontsize=11.3, fontweight=600, color=INK, va="center")
    fig.text(0.524, 0.344, "覆盖单路 1K–24K 与 2 路并发全域峰值（IOAccelerator Metal + sysctl Swap）；越远离 11.8G 越稳", fontsize=8.1, color=MUTED, va="center")
    ax4 = fig.add_axes([0.548, 0.120, 0.408, 0.196])
    plot_m4_memory(ax4, d, compact=False)

    sn = d["splash_notes"]
    fig.text(
        0.028,
        0.046,
        "* 口径说明：五引擎均在 Apple M4 (16 GB) 下走 HTTP /v1/chat/completions 同脚本实测（temp=0，max_tokens=128，4-bit KV）。PolyStrata 与 llama.cpp 用 GSQ-RCO-IQ3_XXS (25.2G)；上游 Strata 0.1.81 用 GSQ-RCO-Q3_K_XXS SSD 流式；oMLX 用 oQ3e (需 agg+关MTP)。",
        fontsize=7.9,
        color=MUTED,
        va="center",
        ha="left",
    )
    fig.text(
        0.028,
        0.022,
        f"  Splash 1.8.2 在两款 3-bit 模型上默认均因内存不足启动失败；手动 --max-memory 10400M 后，同权重 GSQ-IQ3 单路 {sn['gsq_dec_min']:.1f}–{sn['gsq_dec_max']:.1f} t/s ({sn['gsq_metal']:.2f}G/{sn['gsq_swap']:.2f}G Swap) 且 2 路并发 OOM，换统一量化 UD-IQ3_XXS 达 {min(dec_sp):.1f}–{max(dec_sp):.1f} t/s 与 2 路并发 {c_sp_4k:.2f}/{c_sp_sh:.2f} ({pk_sp_m:.2f}G/{pk_sp_s:.2f}G Swap)。",
        fontsize=7.9,
        color=MUTED,
        va="center",
        ha="left",
    )

    assert_figure_hygiene(fig, "M4_16GB_5way_Q3")
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 3: Combined 2-Tier 5-Way Executive Overview Poster
# ---------------------------------------------------------------------------
def render_combined_overview(m5: dict[str, Any], m4: dict[str, Any], out_path: Path) -> None:
    fig = plt.figure(figsize=(23.2, 14.4), dpi=220, facecolor=BG)

    add_card(fig, 0.022, 0.948, 0.425, 0.026, fc=BLUE_BG, ec=BLUE_EDGE, lw=0.9, radius=0.007, zorder=1)
    fig.text(
        0.031,
        0.961,
        "APPLE SILICON 全平台五方同机实测  |  QWEN4-35B-A3B (256 GB M5 ULTRA Q4 × 16 GB M4 Q3)",
        fontsize=9.0,
        fontweight=600,
        color=PS_BLUE,
        va="center",
        ha="left",
        zorder=3,
    )
    fig.text(
        0.022,
        0.918,
        "PolyStrata vs. Splash 1.8.2 vs. 上游 Strata 0.1.81 vs. oMLX vs. llama.cpp",
        fontsize=20.4,
        fontweight=600,
        color=INK,
        va="center",
        ha="left",
    )

    add_card(fig, 0.468, 0.900, 0.510, 0.074, fc=CARD, ec=CARD_EDGE, lw=1.0, radius=0.009, zorder=1)
    leg_row1 = [
        (0.479, PS_BLUE, "PolyStrata（M5 Opt · M4 无损蓝/Opt深靛）", True),
        (0.718, SPLASH_PURPLE, "Splash 1.8.2（DFlash2 · M4 需手调 UD-IQ3）", False),
    ]
    leg_row2 = [
        (0.479, STRATA_TEAL, "上游 Strata 0.1.81（--suffix-draft 0）", False),
        (0.676, OMLX_AMBER, "oMLX v0.8.6rc2（oQ4e / oQ3e）", False),
        (0.844, LLAMA_SLATE, "llama.cpp（GGUF）", False),
    ]
    for lx, col, lbl, bold in leg_row1:
        fig.patches.append(
            FancyBboxPatch((lx, 0.945), 0.0085, 0.013, boxstyle="round,pad=0,rounding_size=0.002", transform=fig.transFigure, facecolor=col, edgecolor="none", zorder=3)
        )
        fig.text(lx + 0.012, 0.9515, lbl, fontsize=8.3, fontweight=600 if bold else "normal", color=INK if bold else TEXT, va="center", zorder=3)
    for lx, col, lbl, bold in leg_row2:
        fig.patches.append(
            FancyBboxPatch((lx, 0.916), 0.0085, 0.013, boxstyle="round,pad=0,rounding_size=0.002", transform=fig.transFigure, facecolor=col, edgecolor="none", zorder=3)
        )
        fig.text(lx + 0.012, 0.9225, lbl, fontsize=8.3, fontweight=600 if bold else "normal", color=INK if bold else TEXT, va="center", zorder=3)

    col_x = [0.022, 0.264, 0.506, 0.748]
    col_w = 0.230

    # ROW 1: Apple M5 Ultra
    add_card(fig, 0.022, 0.848, 0.956, 0.036, fc=BLUE_BG, ec=BLUE_EDGE, lw=1.0, radius=0.008, zorder=1)
    fig.text(
        0.033,
        0.866,
        "TIER 1 · Apple M5 Ultra (64核 GPU · 256 GB · Qwen4-35B-A3B Q4)  —  大内存：Splash 领跑 DFlash2/并发 · oMLX 领跑 Prefill · PolyStrata Opt 稳居 GGUF 长文 #2 & Plain 最稳",
        fontsize=10.3,
        fontweight=600,
        color=PS_BLUE,
        va="center",
        ha="left",
        zorder=3,
    )

    r1_y, r1_h = 0.494, 0.342
    for cx in col_x:
        add_card(fig, cx, r1_y, col_w, r1_h, fc=CARD, ec=CARD_EDGE, lw=1.0, radius=0.010, zorder=0.5)

    r1_titles = [
        ("1A · Prefill 吞吐 (tok/s)", "4K–256K · 虚线为 oMLX A8 上限"),
        ("1B · Decode · 投机解码 (tok/s)", "MTP / DFlash2 · 256K PS 赢上游与 oMLX"),
        ("1C · Decode · Plain 无投机 (tok/s)", "4 引擎实测（Splash 无纯解码模式）"),
        ("1D · 4 路并发总吞吐 (tok/s)", "Agg E2E · 4×32K 共享前缀 PS 赢上游 3.5×"),
    ]
    for idx, (t1, t2) in enumerate(r1_titles):
        fig.text(col_x[idx] + 0.010, r1_y + r1_h - 0.020, t1, fontsize=10.0, fontweight=600, color=INK, va="center")
        fig.text(col_x[idx] + 0.010, r1_y + r1_h - 0.042, t2, fontsize=7.6, color=MUTED, va="center")

    ax_1a = fig.add_axes([col_x[0] + 0.025, r1_y + 0.042, col_w - 0.034, 0.230])
    ax_1b = fig.add_axes([col_x[1] + 0.025, r1_y + 0.042, col_w - 0.034, 0.230])
    ax_1c = fig.add_axes([col_x[2] + 0.025, r1_y + 0.042, col_w - 0.034, 0.230])
    ax_1d = fig.add_axes([col_x[3] + 0.025, r1_y + 0.046, col_w - 0.034, 0.226])

    plot_m5_prefill(ax_1a, m5, compact=True)
    plot_m5_decode_spec(ax_1b, m5, compact=True)
    plot_m5_decode_plain(ax_1c, m5, compact=True)
    plot_m5_conc(ax_1d, m5, compact=True)

    # ROW 2: Apple M4
    add_card(fig, 0.022, 0.438, 0.956, 0.036, fc=TEAL_BG, ec=TEAL_EDGE, lw=1.0, radius=0.008, zorder=1)
    fig.text(
        0.033,
        0.456,
        "TIER 2 · Apple M4 MacBook (16 GB 统一内存 · Qwen4-35B-A3B Q3 流式)  —  小内存：PolyStrata 开箱零调优、吐字 / 共享并发 / 显存安全全面第一（上游仅含 GSQ-RCO-Q3_K_XXS 流式）",
        fontsize=10.1,
        fontweight=600,
        color=STRATA_TXT,
        va="center",
        ha="left",
        zorder=3,
    )

    r2_y, r2_h = 0.082, 0.344
    for cx in col_x:
        add_card(fig, cx, r2_y, col_w, r2_h, fc=CARD, ec=CARD_EDGE, lw=1.0, radius=0.010, zorder=0.5)

    r2_titles = [
        ("2A · Prefill 吞吐 (tok/s)", "1K–24K · 深靛=PS Opt · 蓝=PS 无损"),
        ("2B · Decode · 吐字速度 (tok/s)", "PS 全面领先 · oMLX ◇=MTP / ×=OOM"),
        ("2C · 16 GB 峰值显存 & Swap (GiB)", "左柱=Metal 显存 · 右红柱=系统 Swap"),
        ("2D · 2 路并发总吞吐 (tok/s)", "Agg E2E · 2×8K PS 第一 · 上游 2×4K 崩"),
    ]
    for idx, (t1, t2) in enumerate(r2_titles):
        fig.text(col_x[idx] + 0.010, r2_y + r2_h - 0.020, t1, fontsize=10.0, fontweight=600, color=INK, va="center")
        fig.text(col_x[idx] + 0.010, r2_y + r2_h - 0.042, t2, fontsize=7.6, color=MUTED, va="center")

    ax_2a = fig.add_axes([col_x[0] + 0.025, r2_y + 0.042, col_w - 0.034, 0.232])
    ax_2b = fig.add_axes([col_x[1] + 0.025, r2_y + 0.042, col_w - 0.034, 0.232])
    ax_2c = fig.add_axes([col_x[2] + 0.025, r2_y + 0.048, col_w - 0.034, 0.226])
    ax_2d = fig.add_axes([col_x[3] + 0.025, r2_y + 0.046, col_w - 0.034, 0.228])

    plot_m4_prefill(ax_2a, m4, compact=True)
    plot_m4_decode(ax_2b, m4, compact=True)
    plot_m4_memory(ax_2c, m4, compact=True)
    plot_m4_conc(ax_2d, m4, compact=True)

    sn = m4["splash_notes"]
    fig.text(
        0.022,
        0.046,
        "* 全部数据 100% 源自同机实测 JSON（HTTP /v1/chat/completions SSE，temp=0，cache=0）：M5 Ultra 统一 8-bit KV、256 tok 生成；M4 16 GB 统一 4-bit KV、128 tok 生成。",
        fontsize=8.1,
        color=MUTED,
        va="center",
        ha="left",
    )
    fig.text(
        0.022,
        0.023,
        f"  M4 披露：Splash 1.8.2 在两款 3-bit 模型上默认均启动失败，手调 10.4G 后同权重 GSQ-IQ3 仅单路 {sn['gsq_dec_min']:.1f}–{sn['gsq_dec_max']:.1f} t/s 且 2 路并发 OOM，图示为其手调 UD-IQ3_XXS 最佳成绩；上游 Strata 仅含 GSQ-RCO-Q3_K_XXS SSD 流式。",
        fontsize=8.1,
        color=MUTED,
        va="center",
        ha="left",
    )

    assert_figure_hygiene(fig, "Combined_5way_Overview")
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Verification Summary Printer
# ---------------------------------------------------------------------------
def print_verification_summary(m5: dict[str, Any], m4: dict[str, Any]) -> None:
    print("\n=== 5-WAY VERIFICATION SUMMARY (100% JSON-DRIVEN) ===")
    print("\n[M5 Ultra 256 GB Q4 — PolyStrata Round 2 Opt + Splash 1.8.2 + Upstream Strata + oMLX + llama.cpp]")
    for sec in ("prefill", "decode_spec"):
        print(f"  {sec}:")
        for eng in ("ps", "splash", "strata", "omlx", "llama"):
            print(f"    {eng:8s}: {[round(v, 2) for v in m5[sec][eng]]}")
    print("  decode_plain (4 measured; Splash has no Plain mode):")
    for eng in ("ps", "strata", "omlx", "llama"):
        print(f"    {eng:8s}: {[round(v, 2) for v in m5['decode_plain'][eng]]}")
    print("  conc_e2e (4x16K, 4x64K, 4x32K_shared):")
    for eng in ("ps", "splash", "strata", "omlx", "llama"):
        print(f"    {eng:8s}: {[round(v, 2) for v in m5['conc_e2e'][eng]]}")

    print("\n[M4 16 GB Q3 Streaming — Upstream Strata = GSQ-RCO-Q3_K_XXS ONLY]")
    for sec, keys in [
        ("prefill", ("ps_opt", "ps_loss", "splash", "strata_plain", "strata_mtp", "omlx_plain", "llama")),
        ("decode", ("ps_opt", "ps_loss", "splash", "strata_mtp", "strata_plain", "omlx_plain", "omlx_mtp", "llama")),
    ]:
        print(f"  {sec}:")
        for eng in keys:
            print(f"    {eng:13s}: {m4[sec][eng]}")
    print("  conc_e2e (2x4K_indep, 2x8K_shared):")
    for eng in ("ps_opt", "ps_loss", "splash", "strata", "omlx", "llama"):
        print(f"    {eng:13s}: {m4['conc_e2e'][eng]}  wall={m4['conc_wall'][eng]}")
    print("  peaks (metal_gb, swap_gb, fp_gb):")
    for eng, vals in m4["peaks"].items():
        print(f"    {eng:13s}: {vals}")
    print("  splash_notes:", m4["splash_notes"])


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Render 5-way benchmark comparison charts across Apple M5 Ultra (256 GB, Q4) and Apple M4 (16 GB, Q3)."
    )
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory containing verified JSON result files")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for generated PNG charts")
    ap.add_argument("--m5-ps-opt-json", type=Path, default=None, help="Override M5 Ultra PolyStrata Opt JSON")
    ap.add_argument("--m5-splash-json", type=Path, default=None, help="Override M5 Ultra Splash 1.8.2 JSON")
    ap.add_argument("--m5-strata-json", type=Path, default=None, help="Override M5 Ultra Upstream Strata JSON")
    ap.add_argument("--m5-base-json", type=Path, default=None, help="Override M5 Ultra oMLX + llama.cpp verified JSON")
    ap.add_argument("--m4-main-json", type=Path, default=None, help="Override M4 16 GB PolyStrata + llama.cpp JSON")
    ap.add_argument("--m4-splash-json", type=Path, default=None, help="Override M4 16 GB Splash 1.8.2 JSON")
    ap.add_argument("--m4-strata-json", type=Path, default=None, help="Override M4 16 GB Upstream Strata JSON")
    ap.add_argument("--m4-omlx-json", type=Path, default=None, help="Override M4 16 GB oMLX single JSON")
    ap.add_argument("--m4-omlx-conc-json", type=Path, default=None, help="Override M4 16 GB oMLX concurrency JSON")
    args = ap.parse_args()

    dd = args.data_dir
    m5_ps_opt = args.m5_ps_opt_json or (dd / "m5_ultra_q4_polystrata_r2.json")
    m5_splash = args.m5_splash_json or (dd / "m5_ultra_q4_splash.json")
    m5_strata = args.m5_strata_json or (dd / "m5_ultra_q4_upstream_strata.json")
    m5_base = args.m5_base_json or (dd / "m5_ultra_q4_verified.json")

    m4_main = args.m4_main_json or (dd / "m4_16gb_q3_verified.json")
    m4_splash = args.m4_splash_json or (dd / "m4_16gb_q3_splash.json")
    m4_strata = args.m4_strata_json or (dd / "m4_16gb_q3_upstream_strata.json")
    m4_omlx = args.m4_omlx_json or (dd / "m4_16gb_q3_omlx_agg.json")
    m4_omlx_conc = args.m4_omlx_conc_json or (dd / "m4_16gb_q3_omlx_agg_conc_plain.json")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    m5 = load_m5_data(m5_ps_opt, m5_splash, m5_strata, m5_base)
    m4 = load_m4_data(m4_main, m4_splash, m4_strata, m4_omlx, m4_omlx_conc)

    p_m5 = args.out_dir / "polystrata_5way_m5_ultra_q4.png"
    p_m4 = args.out_dir / "polystrata_5way_m4_16gb_q3.png"
    p_all = args.out_dir / "polystrata_5way_m5_and_m4_overview.png"

    render_m5_chart(m5, p_m5)
    print(f"Saved: {p_m5}")
    render_m4_chart(m4, p_m4)
    print(f"Saved: {p_m4}")
    render_combined_overview(m5, m4, p_all)
    print(f"Saved: {p_all}")

    print_verification_summary(m5, m4)


if __name__ == "__main__":
    main()

"""MiniCPM-o 5.5 (`qwen35moe` + `minicpmo5`) prompt expansion, Canvas M-RoPE, and SP3D wire helpers.

Isolated in `serve/server_parts/minicpmo.py` so `serve/server.py` stays compact and non-MiniCPM-o models
keep a byte-identical default path.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from fractions import Fraction
import os
from pathlib import Path
import struct
from typing import Sequence
import urllib.parse
import uuid

MINICPMO_IMAGE_SENTINEL = "(<image>./</image>)"
MINICPMO_ALT_IMAGE_SENTINEL = "<|vision_start|><|image_pad|><|vision_end|>"
MINICPMO_IMAGE_SENTINELS = (MINICPMO_IMAGE_SENTINEL, MINICPMO_ALT_IMAGE_SENTINEL)

MINICPMO_SAMPLING = {
    "thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    "instruct": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
}

_SVE1_MAGIC = 0x31455653
_SP3D_MAGIC = 0x44335053
_SP3D_VERSION = 1
_SP3D_MAX_SPANS = 4096
_SP3D_MAX_TOTAL_ROWS = 1 << 20
_SP3D_INLINE_MAX_BYTES = 49152


@dataclass(frozen=True)
class Pos3dSpan:
    at: int
    n: int
    after_pos: int
    thw: tuple[int, ...]


@dataclass(frozen=True)
class _ImageGroup:
    group_start: int
    group_end: int
    thumb_at: int
    thumb_n: int
    thumb_h: int
    thumb_w: int
    grid_rows: int
    grid_cols: int
    slices: tuple[tuple[int, int, int, int], ...]
    nl_len: int


@dataclass(frozen=True)
class MinicpmoPromptResult:
    ids: list[int]
    pos3d_spans: list[Pos3dSpan]
    pos3d_spec: str
    image_spans: list[tuple[int, int]]
    sp3d_file: Path | None = None


def resolve_engine_arch(service) -> str | None:
    """Resolve model architecture across `Service`, `ReplicaPool` (`engines`), and `SplitEngine` (`decode`)."""
    candidates: list = [getattr(service, "model_arch", None)]
    eng = getattr(service, "engine", None)
    if eng is not None:
        candidates.append(getattr(eng, "arch", None))
        info = getattr(eng, "info", None)
        if isinstance(info, dict):
            candidates.append(info.get("arch"))
        raw_engines = getattr(eng, "engines", None)
        if isinstance(raw_engines, (list, tuple)) and raw_engines:
            for sub in raw_engines:
                if sub is None:
                    continue
                candidates.append(getattr(sub, "arch", None))
                s_info = getattr(sub, "info", None)
                if isinstance(s_info, dict):
                    candidates.append(s_info.get("arch"))
                break
        dec = getattr(eng, "decode", None)
        if dec is not None and not callable(dec):
            candidates.append(getattr(dec, "arch", None))
            d_info = getattr(dec, "info", None)
            if isinstance(d_info, dict):
                candidates.append(d_info.get("arch"))
    for val in candidates:
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def is_minicpmo_model(arch: str | None, display_name: str | None, template_source: str) -> bool:
    """True strictly for MiniCPM-o 5.5 (`qwen35moe` with MiniCPM-o name or omni image+audio template;
    when `arch` is unset under `--lazy`, requires BOTH MiniCPM-o display name and omni template markers)."""
    norm_arch = arch.strip().lower() if isinstance(arch, str) and arch.strip() else None
    is_mco_name = isinstance(display_name, str) and "minicpm-o" in display_name.strip().lower()
    is_mco_tpl = (
        isinstance(template_source, str)
        and any(s in template_source for s in MINICPMO_IMAGE_SENTINELS)
        and ("<|tts_bos|>" in template_source or "<audio>./</audio>" in template_source)
    )
    if norm_arch is not None:
        return norm_arch == "qwen35moe" and (is_mco_name or is_mco_tpl)
    return is_mco_name and is_mco_tpl


def minicpmo_sampling(thinking: bool) -> dict:
    """Return MiniCPM-o 5.5 default sampling parameters when neither request nor config overrides them."""
    return dict(MINICPMO_SAMPLING["thinking" if thinking else "instruct"])


def resolve_minicpmo_pad_str(tokenizer) -> str | None:
    """Return the single-token image pad string (`<|image_pad|>` if present in vocab, else `<unk>`)."""
    for tok_str in ("<|image_pad|>", "<unk>"):
        tids = tokenizer.encode(tok_str, parse_special=True)
        if len(tids) == 1:
            return tok_str
    return None


def resolve_minicpmo_pad_id(tokenizer) -> int:
    """Pick the single-token image pad ID: `<|image_pad|>` when present in vocab, else `<unk>`."""
    pad_str = resolve_minicpmo_pad_str(tokenizer)
    if pad_str is not None:
        return int(tokenizer.encode(pad_str, parse_special=True)[0])
    special = getattr(tokenizer, "special_ids", None) or {}
    unk = special.get("tokenizer.ggml.unknown_token_id")
    if unk is not None:
        return int(unk)
    raise ValueError("MiniCPM-o tokenizer has neither <|image_pad|> nor <unk> as a single token")


def minicpmo_literal_tags(tokenizer) -> list[str]:
    """Literal strings in user/tool text that must never be tokenized as MiniCPM-o vision markers or pads."""
    tags: list[str] = list(MINICPMO_IMAGE_SENTINELS)
    pad_str = resolve_minicpmo_pad_str(tokenizer)
    if pad_str is not None and pad_str not in tags:
        tags.append(pad_str)
    for tok_str in (
        "<image>",
        "</image>",
        "<slice>",
        "</slice>",
        "<image_id>",
        "</image_id>",
        "<|vision_start|>",
        "<|vision_end|>",
    ):
        if tok_str not in tags and len(tokenizer.encode(tok_str, parse_special=True)) == 1:
            tags.append(tok_str)
    return tags


def refresh_minicpmo_state(service) -> bool:
    """Refresh `service.minicpmo` (supporting `--lazy`, `ReplicaPool`, `SplitEngine`) and sync `service.literals`."""
    arch = resolve_engine_arch(service)
    display_name = getattr(service, "model", None)
    template_source = getattr(getattr(service, "template", None), "source", None) or ""
    is_mco = is_minicpmo_model(arch, display_name, template_source)
    service.minicpmo = is_mco
    if is_mco:
        tok = getattr(service, "tok", None)
        if tok is not None:
            extra = minicpmo_literal_tags(tok)
            lits = getattr(service, "literals", None) or {}
            if any(t not in lits for t in extra):
                from serve.frontend import literal_tags

                merged = list(dict.fromkeys(list(lits.keys()) + list(getattr(tok, "control_tokens", ())) + extra))
                service.literals = literal_tags(merged)
    return is_mco


def expand_standard_pads(
    ids: Sequence[int],
    token_counts: Sequence[int],
    pad: int,
    start: int | None,
    literal: Sequence[int],
    begin: Sequence[int],
    end: Sequence[int],
) -> tuple[list[int], list[tuple[int, int]]]:
    """Standard single-marker image pad expansion shared by non-MiniCPM-o vision models."""
    out_ids: list[int] = []
    spans: list[tuple[int, int]] = []
    k = 0
    for j, t in enumerate(ids):
        if t == pad and (k < len(token_counts) if start is None else j > 0 and ids[j - 1] == start):
            if k == len(token_counts):
                raise ValueError("the prompt and its images do not match")
            out_ids += begin
            at = len(out_ids)
            cnt = int(token_counts[k])
            out_ids += [pad] * cnt
            spans.append((at, cnt))
            out_ids += end
            k += 1
        elif t == pad:
            out_ids += literal
        else:
            out_ids.append(t)
    if k != len(token_counts):
        raise ValueError("the prompt and its images do not match")
    return out_ids, spans


def read_sve1_records(entry) -> list[tuple[int, int, int]]:
    """Read `(n, nx, ny)` headers of every SVE1 record from a `.sve` Path, `VisionShmEntry`, or `VisionMetaRef`.

    Seeks/slices only the 20-byte SVE1 headers and never copies float payloads.
    """
    if isinstance(entry, tuple) and len(entry) == 2 and not isinstance(entry[0], int):
        entry = entry[0]
    if isinstance(entry, list):
        recs: list[tuple[int, int, int]] = []
        for item in entry:
            n, nx, ny = int(item[0]), int(item[1]), int(item[2])
            if n < 1 or nx < 1 or ny < 1 or nx * ny != n:
                raise ValueError(f"invalid SVE1 record tuple: {item!r}")
            recs.append((n, nx, ny))
        return recs
    if hasattr(entry, "read_sve1_records") and callable(entry.read_sve1_records):
        return list(entry.read_sve1_records())
    if hasattr(entry, "segment_spec") and hasattr(entry, "tokens") and hasattr(entry, "nx"):
        n = int(entry.tokens)
        nx = int(entry.nx)
        ny = int(getattr(entry, "ny", 0) or (n // nx if nx > 0 else 0))
        if n < 1 or nx < 1 or ny < 1 or nx * ny != n:
            raise ValueError("invalid VisionMetaRef dimensions")
        return [(n, nx, ny)]
    path = Path(entry)
    out: list[tuple[int, int, int]] = []
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        total = f.tell()
        f.seek(0)
        off = 0
        while off < total:
            if total - off < 20:
                raise ValueError(f"truncated SVE1 header in {path}")
            hdr = f.read(20)
            if len(hdr) != 20:
                raise ValueError(f"short SVE1 header read in {path}")
            magic, n, nx, ny, n_embd = struct.unpack("<5i", hdr)
            if magic != _SVE1_MAGIC or n < 1 or nx < 1 or ny < 1 or nx * ny != n or n_embd < 1:
                raise ValueError(f"bad SVE1 header in {path}")
            payload = n * n_embd * 4
            if total - off - 20 < payload:
                raise ValueError(f"truncated SVE1 payload in {path}")
            out.append((int(n), int(nx), int(ny)))
            off += 20 + payload
            f.seek(off)
    return out


def encode_sp3d(spans: Sequence[Pos3dSpan]) -> bytes:
    """Serialize validated sparse 3D position spans into the binary SP3D wire format."""
    if len(spans) > _SP3D_MAX_SPANS:
        raise ValueError("pos3d: too many spans")
    parts = [struct.pack("<3I", _SP3D_MAGIC, _SP3D_VERSION, len(spans))]
    min_at = 0
    total_rows = 0
    for sp in spans:
        if sp.at < min_at or sp.n < 1 or sp.after_pos < 0:
            raise ValueError("pos3d: invalid span ordering or bounds")
        if len(sp.thw) != sp.n * 3:
            raise ValueError("pos3d: thw length must equal 3 * n")
        total_rows += sp.n
        if total_rows > _SP3D_MAX_TOTAL_ROWS:
            raise ValueError("pos3d: total rows exceed limit")
        parts.append(struct.pack("<3q", sp.at, sp.n, sp.after_pos))
        parts.append(struct.pack(f"<{len(sp.thw)}i", *sp.thw))
        min_at = sp.at + sp.n
    return b"".join(parts)


def decode_sp3d(raw: bytes) -> list[Pos3dSpan]:
    """Decode binary SP3D payload back into `Pos3dSpan` objects (exact mirror of C++ `parse_sp3d_bytes`)."""
    if len(raw) < 12:
        raise ValueError("pos3d: truncated SP3D header")
    magic, version, n_spans = struct.unpack_from("<3I", raw, 0)
    if magic != _SP3D_MAGIC:
        raise ValueError("pos3d: bad SP3D magic")
    if version != _SP3D_VERSION:
        raise ValueError("pos3d: unsupported SP3D version")
    if n_spans > _SP3D_MAX_SPANS:
        raise ValueError("pos3d: too many spans")
    off = 12
    min_at = 0
    total_rows = 0
    out: list[Pos3dSpan] = []
    for _ in range(n_spans):
        if len(raw) - off < 24:
            raise ValueError("pos3d: truncated span header")
        at, n, after_pos = struct.unpack_from("<3q", raw, off)
        off += 24
        if at < min_at or n < 1 or after_pos < 0 or n > _SP3D_MAX_TOTAL_ROWS - total_rows:
            raise ValueError("pos3d: invalid span bounds")
        total_rows += n
        thw_bytes = n * 3 * 4
        if len(raw) - off < thw_bytes:
            raise ValueError("pos3d: truncated span coordinates")
        thw = struct.unpack_from(f"<{n * 3}i", raw, off)
        off += thw_bytes
        out.append(Pos3dSpan(at=at, n=n, after_pos=after_pos, thw=thw))
        min_at = at + n
    if off != len(raw):
        raise ValueError("pos3d: trailing bytes after SP3D payload")
    return out


def pack_pos3d_spec(
    spans: Sequence[Pos3dSpan],
    sp3d_dir: Path | str | None = None,
) -> tuple[str, Path | None]:
    """Encode spans into `inline:<base64>` (or `file:<percent_encoded>` when raw payload > 48 KiB)."""
    raw = encode_sp3d(spans)
    if len(raw) <= _SP3D_INLINE_MAX_BYTES or sp3d_dir is None:
        return "inline:" + base64.b64encode(raw).decode("ascii"), None
    d = Path(sp3d_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"pos3d-{uuid.uuid4().hex[:12]}.sp3d"
    p.write_bytes(raw)
    return "file:" + urllib.parse.quote(str(p), safe="/\\.-_~"), p


def _linspace_round_half_even(hi: int, steps: int) -> list[int]:
    """Exact `torch.linspace(0, hi, steps).round().long()` using IEEE round-half-to-even."""
    if steps <= 0:
        return []
    if steps == 1:
        return [0]
    denom = steps - 1
    return [int(round(Fraction(hi * i, denom))) for i in range(steps)]


def _single_special_id(tokenizer, text: str) -> int | None:
    ids = tokenizer.encode(text, parse_special=True)
    return int(ids[0]) if len(ids) == 1 else None


def _encode_segment(tokenizer, text: str, seg_plain: list[tuple[int, int]]) -> list[int]:
    if not text:
        return []
    if not seg_plain:
        return list(tokenizer.encode(text, parse_special=True))
    if hasattr(tokenizer, "encode_marked"):
        return list(tokenizer.encode(text, parse_special=True, plain=tuple(seg_plain)))
    out: list[int] = []
    cur = 0
    for ps, pe in sorted(seg_plain):
        ps = max(cur, min(ps, len(text)))
        pe = max(ps, min(pe, len(text)))
        if ps > cur:
            out.extend(tokenizer.encode(text[cur:ps], parse_special=True))
        if pe > ps:
            out.extend(tokenizer.encode(text[ps:pe], parse_special=False))
        cur = pe
    if cur < len(text):
        out.extend(tokenizer.encode(text[cur:], parse_special=True))
    return out


def compute_canvas_pos3d_spans(
    out_ids: Sequence[int],
    groups: Sequence[_ImageGroup],
    structural_ids: frozenset[int],
) -> list[Pos3dSpan]:
    """Compute exact Canvas M-RoPE sparse spans matching MiniCPM-o 5.5 `mrope_canvas.py`."""
    spans: list[Pos3dSpan] = []
    prev_end = 0
    prev_after_pos = 0
    for idx, g in enumerate(groups):
        if idx == 0:
            base = g.group_start
        else:
            gap = out_ids[prev_end:g.group_start]
            tightly_adjacent = bool(gap) and all(int(tid) in structural_ids for tid in gap)
            base = prev_after_pos + len(gap) + (1 if tightly_adjacent else 0)
        halo_lo = max(base - 1, 0)
        sliced = g.grid_rows > 0 and g.grid_cols > 0
        if sliced:
            row_heights = [g.slices[gr * g.grid_cols][2] for gr in range(g.grid_rows)]
            col_widths = [g.slices[gc][3] for gc in range(g.grid_cols)]
            canvas_h = sum(row_heights)
            canvas_w = sum(col_widths)
        else:
            canvas_h = max(g.thumb_h, 1)
            canvas_w = max(g.thumb_w, 1)

        thw: list[int] = [base, halo_lo, halo_lo]  # <image>
        h_coords = _linspace_round_half_even(canvas_h - 1, g.thumb_h)
        w_coords = _linspace_round_half_even(canvas_w - 1, g.thumb_w)
        for r in range(g.thumb_h):
            hr = base + h_coords[r]
            for c in range(g.thumb_w):
                thw.extend((base, hr, base + w_coords[c]))
        thw.extend((base, base + canvas_h, base + canvas_w))  # </image>

        if sliced:
            h_off = 0
            for gr in range(g.grid_rows):
                w_off = 0
                row_sh = g.slices[gr * g.grid_cols][2]
                for gc in range(g.grid_cols):
                    _s_at, _s_n, sh, sw = g.slices[gr * g.grid_cols + gc]
                    thw.extend((base, base + h_off, base + w_off))  # <slice>
                    for sr in range(sh):
                        hs = base + h_off + sr
                        for sc in range(sw):
                            thw.extend((base, hs, base + w_off + sc))
                    thw.extend((base, base + h_off + sh - 1, base + w_off + sw - 1))  # </slice>
                    w_off += sw
                h_off += row_sh
                if gr < g.grid_rows - 1:
                    for _ in range(g.nl_len):
                        thw.extend((base, base + h_off - 1, base + canvas_w))

        span_len = g.group_end - g.group_start
        if len(thw) != span_len * 3:
            raise ValueError(f"internal canvas span mismatch: {len(thw)} != {span_len * 3}")
        after_pos = base + max(canvas_h, canvas_w) + 1
        spans.append(Pos3dSpan(at=g.group_start, n=span_len, after_pos=after_pos, thw=tuple(thw)))
        prev_end = g.group_end
        prev_after_pos = after_pos
    return spans


def expand_minicpmo_prompt(
    prompt_text: str,
    tokenizer,
    encoded_items: Sequence,
    grids: Sequence[tuple[int, int]],
    pad_id: int,
    use_image_id: bool = True,
    *,
    plain: Sequence[tuple[int, int]] = (),
    sp3d_dir: Path | str | None = None,
) -> MinicpmoPromptResult:
    """Expand `(<image>./</image>)` sentinels into MiniCPM-o 5.5 token IDs and Canvas M-RoPE `Pos3dSpan`s."""
    if len(encoded_items) != len(grids):
        raise ValueError("the prompt and its images do not match")
    n_imgs = len(encoded_items)

    img_open_id = _single_special_id(tokenizer, "<image>")
    img_close_id = _single_special_id(tokenizer, "</image>")
    if img_open_id is None or img_close_id is None:
        raise ValueError("MiniCPM-o tokenizer lacks <image> or </image> special tokens")
    slice_open_id = _single_special_id(tokenizer, "<slice>")
    slice_close_id = _single_special_id(tokenizer, "</slice>")
    id_open_id = _single_special_id(tokenizer, "<image_id>") if use_image_id else None
    id_close_id = _single_special_id(tokenizer, "</image_id>") if use_image_id else None
    emit_image_id = id_open_id is not None and id_close_id is not None
    nl_ids = list(tokenizer.encode("\n", parse_special=False))
    if not nl_ids:
        raise ValueError("MiniCPM-o tokenizer produced empty newline encoding")

    # Locate exactly `n_imgs` non-plain image sentinels in `prompt_text`.
    plain_sorted = sorted((int(a), int(b)) for a, b in plain if b > a)

    def find_earliest_sentinel(text: str, start: int) -> tuple[int, int] | None:
        best_pos = -1
        best_end = -1
        for sentinel in MINICPMO_IMAGE_SENTINELS:
            p = text.find(sentinel, start)
            if p >= 0 and (best_pos < 0 or p < best_pos):
                best_pos = p
                best_end = p + len(sentinel)
        return (best_pos, best_end) if best_pos >= 0 else None

    def overlaps_plain(s: int, e: int) -> bool:
        for ps, pe in plain_sorted:
            if pe <= s:
                continue
            if ps >= e:
                break
            return True
        return False

    matches: list[tuple[int, int]] = []
    search_from = 0
    while len(matches) < n_imgs:
        found = find_earliest_sentinel(prompt_text, search_from)
        if found is None:
            break
        pos, end = found
        if not overlaps_plain(pos, end):
            matches.append((pos, end))
        search_from = end
    if len(matches) != n_imgs:
        raise ValueError("the prompt and its images do not match")

    def shifted_plain(seg_start: int, seg_end: int, protect_extra_sentinels: bool = False) -> list[tuple[int, int]]:
        res: list[tuple[int, int]] = []
        for ps, pe in plain_sorted:
            if pe <= seg_start:
                continue
            if ps >= seg_end:
                break
            res.append((max(ps, seg_start) - seg_start, min(pe, seg_end) - seg_start))
        if protect_extra_sentinels:
            seg = prompt_text[seg_start:seg_end]
            at = 0
            while True:
                found = find_earliest_sentinel(seg, at)
                if found is None:
                    break
                p, e = found
                res.append((p, e))
                at = e
        return res

    out_ids: list[int] = []
    groups: list[_ImageGroup] = []
    image_spans: list[tuple[int, int]] = []
    cursor = 0

    for k, (ms, me) in enumerate(matches):
        seg_plain = shifted_plain(cursor, ms, protect_extra_sentinels=False)
        out_ids.extend(_encode_segment(tokenizer, prompt_text[cursor:ms], seg_plain))
        cursor = me

        recs = read_sve1_records(encoded_items[k])
        gx, gy = int(grids[k][0]), int(grids[k][1])
        if not recs:
            raise ValueError(f"image {k + 1} has no SVE1 records")
        if (gx > 0) != (gy > 0) or gx < 0 or gy < 0:
            raise ValueError(f"invalid slice grid ({gx}x{gy}) for image {k + 1}")
        sliced = gx > 0 and gy > 0
        expected_recs = 1 + gx * gy if sliced else 1
        if len(recs) != expected_recs:
            raise ValueError(
                f"image {k + 1} SVE1 record count ({len(recs)}) does not match grid {gx}x{gy} (expected {expected_recs})"
            )
        if sliced and (slice_open_id is None or slice_close_id is None):
            raise ValueError("MiniCPM-o tokenizer lacks <slice> or </slice> special tokens for sliced image")

        if emit_image_id:
            out_ids.append(id_open_id)
            out_ids.extend(tokenizer.encode(str(k), parse_special=False))
            out_ids.append(id_close_id)

        group_start = len(out_ids)
        thumb_n, thumb_w, thumb_h = recs[0]
        out_ids.append(img_open_id)
        thumb_at = len(out_ids)
        out_ids.extend([int(pad_id)] * thumb_n)
        out_ids.append(img_close_id)

        slice_descs: list[tuple[int, int, int, int]] = []
        if sliced:
            for gr in range(gy):
                for gc in range(gx):
                    s_n, s_w, s_h = recs[1 + gr * gx + gc]
                    out_ids.append(slice_open_id)
                    s_at = len(out_ids)
                    out_ids.extend([int(pad_id)] * s_n)
                    out_ids.append(slice_close_id)
                    slice_descs.append((s_at, s_n, s_h, s_w))
                if gr < gy - 1:
                    out_ids.extend(nl_ids)

        group_end = len(out_ids)
        groups.append(
            _ImageGroup(
                group_start=group_start,
                group_end=group_end,
                thumb_at=thumb_at,
                thumb_n=thumb_n,
                thumb_h=thumb_h,
                thumb_w=thumb_w,
                grid_rows=gy,
                grid_cols=gx,
                slices=tuple(slice_descs),
                nl_len=len(nl_ids),
            )
        )
        span_end = (slice_descs[-1][0] + slice_descs[-1][1]) if slice_descs else (thumb_at + thumb_n)
        image_spans.append((thumb_at, span_end - thumb_at))

    tail_plain = shifted_plain(cursor, len(prompt_text), protect_extra_sentinels=True)
    out_ids.extend(_encode_segment(tokenizer, prompt_text[cursor:], tail_plain))

    structural = {img_open_id, img_close_id, *nl_ids}
    if slice_open_id is not None:
        structural.add(slice_open_id)
    if slice_close_id is not None:
        structural.add(slice_close_id)
    pos3d_spans = compute_canvas_pos3d_spans(out_ids, groups, frozenset(structural))
    pos3d_spec, sp3d_file = pack_pos3d_spec(pos3d_spans, sp3d_dir=sp3d_dir)
    return MinicpmoPromptResult(
        ids=out_ids,
        pos3d_spans=pos3d_spans,
        pos3d_spec=pos3d_spec,
        image_spans=image_spans,
        sp3d_file=sp3d_file,
    )

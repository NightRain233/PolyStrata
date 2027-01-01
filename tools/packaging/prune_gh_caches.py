#!/usr/bin/env python3
"""Deterministic GitHub Actions cache governance & pruning CLI for PolyStrata.

Protects release caches (`rel-ccache-*`, `rel-py-cache-*`) from GitHub's 10 GiB LRU
eviction ceiling by pruning superseded CI `ccache-*` snapshots, stale PR caches, and
redundant branch copies while leaving static/unmanaged caches untouched.

Usage:
    python3 tools/packaging/prune_gh_caches.py --repo simplexai-labs/PolyStrata --dry-run
    python3 tools/packaging/prune_gh_caches.py --repo simplexai-labs/PolyStrata --apply
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

_REPO_RE = re.compile(r"\A[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")
_FRAC_SEC_RE = re.compile(r"\.(\d+)(?=(?:[+-]\d{2}:?\d{2}|Z)?\Z)")

# Ordered longest / most-specific first so specialized prefixes always win over
# shorter siblings (e.g. `ccache-metal-poly-macos15-` before `ccache-metal-`).
_PREFIX_RULES: tuple[tuple[str | re.Pattern[str], bool], ...] = (
    ("ccache-metal-poly-macos15-", False),
    ("ccache-metal-", False),
    (re.compile(r"^(ccache-cuda[0-9.]+-)"), False),
    (re.compile(r"^(ccache-hip[0-9.]+-)"), False),
    ("ccache-sycl-", False),
    ("ccache-cpu-linux-v1-", False),
    ("ccache-cpu-win-v1-", False),
    ("rel-ccache-linux-aarch64-cuda13-", True),
    ("rel-ccache-linux-cuda13-", True),
    ("rel-ccache-macos26-metal-", True),
    ("rel-ccache-win-cuda13-", True),
    (re.compile(r"^(rel-ccache-linux-hip-[a-z0-9]+-)"), True),
    (
        re.compile(
            r"^(rel-py-cache-(?:linux-x86_64|linux-aarch64|macos-arm64|windows-x86_64)-)"
        ),
        True,
    ),
)

_HTTP_404_RE = re.compile(r'\bHTTP\s+404\b|"status"\s*:\s*"?404"?', re.IGNORECASE)


def classify_cache_key(key: str) -> tuple[str, bool] | None:
    """Classify a GitHub Actions cache key into `(prefix, is_release_protected)`.

    Returns `None` for unmanaged/static caches (such as `py-pkgs-*`, `metal-cpp-*`,
    `rel-metal-cpp-*`, `win-ccache-bin-*`, `oneapi-apt-*`, `oneapi-debs-*`, or any
    unrecognized key) so they are never eligible for pruning.
    """
    if not isinstance(key, str) or not key:
        return None
    for matcher, is_release_protected in _PREFIX_RULES:
        if isinstance(matcher, str):
            if key.startswith(matcher):
                return matcher, is_release_protected
        else:
            match = matcher.match(key)
            if match is not None:
                return match.group(1), is_release_protected
    return None


def validate_repo(repo: str) -> str:
    """Validate a GitHub `owner/name` repository identifier (fail-closed)."""
    if not isinstance(repo, str) or not repo:
        raise ValueError("Repository must be a non-empty 'owner/name' string")
    if "\n" in repo or "\r" in repo or ".." in repo:
        raise ValueError(f"Invalid repository identifier: {repo!r}")
    if _REPO_RE.fullmatch(repo) is None:
        raise ValueError(f"Invalid repository identifier: {repo!r}")
    owner, name = repo.split("/", 1)
    if owner == "." or name == ".":
        raise ValueError(f"Invalid repository identifier: {repo!r}")
    return repo


def parse_iso_timestamp(raw: str) -> datetime.datetime:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Invalid ISO-8601 timestamp: {raw!r}")
    text = raw.strip()
    text = _FRAC_SEC_RE.sub(lambda m: "." + m.group(1)[:6].ljust(6, "0"), text)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def _normalize_now(now: datetime.datetime | str | None) -> datetime.datetime:
    if now is None:
        return datetime.datetime.now(datetime.timezone.utc)
    if isinstance(now, str):
        return parse_iso_timestamp(now)
    if isinstance(now, datetime.datetime):
        if now.tzinfo is None:
            return now.replace(tzinfo=datetime.timezone.utc)
        return now.astimezone(datetime.timezone.utc)
    raise TypeError(f"Unsupported 'now' value: {type(now).__name__}")


def _coerce_cache_id(raw_id: Any) -> int:
    if isinstance(raw_id, bool):
        raise ValueError(f"Invalid cache id: {raw_id!r}")
    try:
        cache_id = int(raw_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid cache id: {raw_id!r}") from exc
    if cache_id < 0:
        raise ValueError(f"Cache id must be non-negative: {cache_id}")
    return cache_id


def _dedupe_caches(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate cache entries by integer `id` (guards against page-shift duplicates)."""
    by_id: dict[int, tuple[datetime.datetime, dict[str, Any]]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Expected cache entry dict, got {type(entry).__name__}")
        cache_id = _coerce_cache_id(entry.get("id"))
        created_dt = parse_iso_timestamp(str(entry.get("created_at") or ""))
        prev = by_id.get(cache_id)
        if prev is None or created_dt > prev[0]:
            by_id[cache_id] = (created_dt, entry)
    return [pair[1] for pair in by_id.values()]


def parse_caches_json_stream(raw: str) -> list[dict[str, Any]]:
    """Parse single- or multi-page JSON output from `gh api --paginate`.

    Uses `json.JSONDecoder().raw_decode` in a loop so concatenated page objects
    (`{...}{...}` or newline-delimited pages) are handled cleanly without `--slurp`.
    Also accepts a plain JSON array of cache dicts for offline test fixtures.
    """
    if not isinstance(raw, str):
        raise ValueError("JSON stream input must be a string")
    decoder = json.JSONDecoder()
    idx = 0
    length = len(raw)
    caches: list[dict[str, Any]] = []
    pages = 0

    while idx < length:
        while idx < length and raw[idx].isspace():
            idx += 1
        if idx >= length:
            break
        obj, end_idx = decoder.raw_decode(raw, idx)
        pages += 1
        if isinstance(obj, dict):
            page_caches = obj.get("actions_caches")
            if not isinstance(page_caches, list):
                raise ValueError("JSON page object missing 'actions_caches' list")
            for item in page_caches:
                if not isinstance(item, dict):
                    raise ValueError(f"Expected cache dict in 'actions_caches', got {type(item).__name__}")
                caches.append(item)
        elif isinstance(obj, list):
            for item in obj:
                if not isinstance(item, dict):
                    raise ValueError(f"Expected cache dict in JSON list, got {type(item).__name__}")
                caches.append(item)
        else:
            raise ValueError(f"Unexpected top-level JSON value type: {type(obj).__name__}")
        idx = end_idx

    if pages == 0:
        raise ValueError("Empty JSON input from cache listing")
    return _dedupe_caches(caches)


def fetch_live_caches(
    repo: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Fetch all GitHub Actions caches for `repo` via `gh api --paginate`."""
    clean_repo = validate_repo(repo)
    cmd = ["gh", "api", "--paginate", f"repos/{clean_repo}/actions/caches?per_page=100"]
    res = runner(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"Failed to list Actions caches for {clean_repo} (rc={res.returncode}): {err}")
    return parse_caches_json_stream(res.stdout)


def plan_prune(
    caches: list[dict[str, Any]],
    *,
    keep_per_prefix: int = 1,
    pr_max_age_hours: float = 24.0,
    now: datetime.datetime | str | None = None,
) -> dict[str, Any]:
    """Compute a deterministic keep/delete plan for GitHub Actions caches."""
    if isinstance(keep_per_prefix, bool) or not isinstance(keep_per_prefix, int) or keep_per_prefix < 1:
        raise ValueError(f"keep_per_prefix must be an integer >= 1, got {keep_per_prefix!r}")
    if (
        isinstance(pr_max_age_hours, bool)
        or not isinstance(pr_max_age_hours, (int, float))
        or not math.isfinite(float(pr_max_age_hours))
        or float(pr_max_age_hours) < 0.0
    ):
        raise ValueError(f"pr_max_age_hours must be a finite number >= 0, got {pr_max_age_hours!r}")

    pr_max_age = float(pr_max_age_hours)
    now_dt = _normalize_now(now)

    deduped = _dedupe_caches(list(caches))
    records: list[dict[str, Any]] = []
    for raw in deduped:
        cache_id = _coerce_cache_id(raw.get("id"))
        key = str(raw.get("key") or "")
        ref = str(raw.get("ref") or "")
        size_raw = raw.get("size_in_bytes", 0)
        if isinstance(size_raw, bool):
            raise ValueError(f"Invalid size_in_bytes for cache {cache_id}: {size_raw!r}")
        size_in_bytes = int(size_raw or 0)
        created_at = str(raw.get("created_at") or "")
        created_dt = parse_iso_timestamp(created_at)
        last_accessed_at = raw.get("last_accessed_at")
        classified = classify_cache_key(key)
        prefix = classified[0] if classified is not None else None
        is_release_protected = classified[1] if classified is not None else False
        records.append(
            {
                "id": cache_id,
                "key": key,
                "ref": ref,
                "size_in_bytes": size_in_bytes,
                "created_at": created_at,
                "last_accessed_at": last_accessed_at,
                "prefix": prefix,
                "is_release_protected": is_release_protected,
                "_created_dt": created_dt,
            }
        )

    # Sort newest first by (created_at_dt, int(id)).
    records.sort(key=lambda r: (r["_created_dt"], r["id"]), reverse=True)

    keep_by_id: dict[int, dict[str, Any]] = {}
    delete_by_id: dict[int, dict[str, Any]] = {}

    pr_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    non_pr_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    main_newest_dt_by_prefix: dict[str, datetime.datetime] = {}
    protected_by_prefix: dict[str, list[dict[str, Any]]] = {}

    for rec in records:
        prefix = rec["prefix"]
        if prefix is None:
            rec["reason"] = "unmanaged"
            keep_by_id[rec["id"]] = rec
            continue

        if rec["is_release_protected"]:
            protected_by_prefix.setdefault(prefix, []).append(rec)

        ref = rec["ref"]
        if ref.startswith("refs/pull/"):
            pr_groups.setdefault((ref, prefix), []).append(rec)
        else:
            non_pr_groups.setdefault((ref, prefix), []).append(rec)
            if ref == "refs/heads/main":
                prev_dt = main_newest_dt_by_prefix.get(prefix)
                if prev_dt is None or rec["_created_dt"] > prev_dt:
                    main_newest_dt_by_prefix[prefix] = rec["_created_dt"]

    # PR refs: per (ref, prefix), keep at most 1 newest only if age <= pr_max_age_hours.
    for group in pr_groups.values():
        for idx, rec in enumerate(group):
            age_hours = (now_dt - rec["_created_dt"]).total_seconds() / 3600.0
            if idx == 0 and age_hours <= pr_max_age:
                rec["reason"] = "pr_recent"
                keep_by_id[rec["id"]] = rec
            elif age_hours > pr_max_age:
                rec["reason"] = "pr_expired"
                delete_by_id[rec["id"]] = rec
            else:
                rec["reason"] = "pr_superseded"
                delete_by_id[rec["id"]] = rec

    # Non-PR refs: per (ref, prefix), keep newest keep_per_prefix; also prune redundant
    # non-main branch copies when refs/heads/main already has created_at >= branch entry.
    for (ref, prefix), group in non_pr_groups.items():
        main_newest_dt = main_newest_dt_by_prefix.get(prefix)
        for idx, rec in enumerate(group):
            if idx >= keep_per_prefix:
                rec["reason"] = "superseded"
                delete_by_id[rec["id"]] = rec
            elif (
                ref != "refs/heads/main"
                and main_newest_dt is not None
                and main_newest_dt >= rec["_created_dt"]
            ):
                rec["reason"] = "redundant_branch_copy"
                delete_by_id[rec["id"]] = rec
            else:
                rec["reason"] = "keep_newest"
                keep_by_id[rec["id"]] = rec

    # Global release-cache safety floor: for every is_release_protected prefix present
    # anywhere in caches, guarantee the single globally newest entry across all refs is kept.
    rescued_count = 0
    for prefix, group in protected_by_prefix.items():
        newest = max(group, key=lambda r: (r["_created_dt"], r["id"]))
        if newest["id"] in delete_by_id:
            rescued = delete_by_id.pop(newest["id"])
            rescued["reason"] = "release_safety_floor"
            keep_by_id[rescued["id"]] = rescued
            rescued_count += 1

    def _public_list(items: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
        ordered = sorted(items.values(), key=lambda r: (r["_created_dt"], r["id"]), reverse=True)
        return [{k: v for k, v in rec.items() if k != "_created_dt"} for rec in ordered]

    keep_list = _public_list(keep_by_id)
    delete_list = _public_list(delete_by_id)

    keep_bytes = sum(item["size_in_bytes"] for item in keep_list)
    delete_bytes = sum(item["size_in_bytes"] for item in delete_list)
    unmanaged_keep = [item for item in keep_list if item["prefix"] is None]
    managed_keep = [item for item in keep_list if item["prefix"] is not None]

    return {
        "keep": keep_list,
        "delete": delete_list,
        "stats": {
            "total_count": len(keep_list) + len(delete_list),
            "total_bytes": keep_bytes + delete_bytes,
            "keep_count": len(keep_list),
            "keep_bytes": keep_bytes,
            "managed_keep_count": len(managed_keep),
            "managed_keep_bytes": sum(item["size_in_bytes"] for item in managed_keep),
            "unmanaged_keep_count": len(unmanaged_keep),
            "unmanaged_keep_bytes": sum(item["size_in_bytes"] for item in unmanaged_keep),
            "delete_count": len(delete_list),
            "delete_bytes": delete_bytes,
            "protected_prefixes": sorted(protected_by_prefix),
            "rescued_count": rescued_count,
            "keep_per_prefix": keep_per_prefix,
            "pr_max_age_hours": pr_max_age,
            "evaluated_at": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    }


def _is_http_404(message: str) -> bool:
    return bool(_HTTP_404_RE.search(message or ""))


def apply_prune(
    repo: str,
    delete_entries: list[dict[str, Any]],
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Delete planned cache entries via `gh api -X DELETE`.

    Deletes oldest entries first so partial failures still free the stalest entries first.
    Treats HTTP 404 / Not Found as an idempotent concurrent-delete race rather than an error.
    """
    clean_repo = validate_repo(repo)
    deleted_ids: list[int] = []
    deleted_bytes = 0
    not_found_ids: list[int] = []
    failed: list[dict[str, Any]] = []

    for entry in reversed(delete_entries):
        cache_id = _coerce_cache_id(entry["id"])
        cmd = ["gh", "api", "-X", "DELETE", f"repos/{clean_repo}/actions/caches/{cache_id}"]
        res = runner(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0:
            deleted_ids.append(cache_id)
            deleted_bytes += int(entry.get("size_in_bytes") or 0)
            continue
        err_text = "\n".join(part for part in (res.stderr, res.stdout) if part).strip()
        if _is_http_404(err_text):
            not_found_ids.append(cache_id)
        else:
            failed.append(
                {
                    "id": cache_id,
                    "key": entry.get("key", ""),
                    "ref": entry.get("ref", ""),
                    "returncode": res.returncode,
                    "error": err_text or f"gh exited with code {res.returncode}",
                }
            )

    return {
        "deleted_ids": deleted_ids,
        "deleted_bytes": deleted_bytes,
        "not_found_ids": not_found_ids,
        "failed": failed,
    }


def _fmt_mib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MiB"


def _fmt_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024 * 1024):.2f} GiB"


def _prefix_breakdown(plan: dict[str, Any]) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}

    def _slot(prefix_label: str, protected: bool) -> dict[str, Any]:
        slot = buckets.get(prefix_label)
        if slot is None:
            slot = {
                "prefix": prefix_label,
                "is_release_protected": protected,
                "keep_count": 0,
                "keep_bytes": 0,
                "delete_count": 0,
                "delete_bytes": 0,
            }
            buckets[prefix_label] = slot
        return slot

    for item in plan["keep"]:
        label = item["prefix"] if item["prefix"] is not None else "<unmanaged>"
        slot = _slot(label, bool(item["is_release_protected"]))
        slot["keep_count"] += 1
        slot["keep_bytes"] += int(item["size_in_bytes"])

    for item in plan["delete"]:
        label = item["prefix"] if item["prefix"] is not None else "<unmanaged>"
        slot = _slot(label, bool(item["is_release_protected"]))
        slot["delete_count"] += 1
        slot["delete_bytes"] += int(item["size_in_bytes"])

    return sorted(
        buckets.values(),
        key=lambda row: (row["prefix"] == "<unmanaged>", not row["is_release_protected"], row["prefix"]),
    )


def render_summary_markdown(
    plan: dict[str, Any],
    *,
    repo: str,
    mode: str,
    apply_results: dict[str, Any] | None = None,
) -> str:
    """Render a concise GitHub Step Summary Markdown report."""
    stats = plan["stats"]
    mode_label = "APPLY" if mode == "apply" else "DRY-RUN"
    action_col = "Pruned" if mode == "apply" else "Would Prune"
    lines = [
        f"### GitHub Actions Cache GC ({mode_label})",
        f"- Repository: `{repo or 'offline'}`",
        f"- Policy: `keep_per_prefix={stats['keep_per_prefix']}`, `pr_max_age_hours={stats['pr_max_age_hours']:g}`",
        f"- Evaluated at: `{stats['evaluated_at']}`",
        f"- Before: **{stats['total_count']}** caches (**{_fmt_gib(stats['total_bytes'])}** / {_fmt_mib(stats['total_bytes'])})",
        f"- Keep: **{stats['keep_count']}** caches (**{_fmt_gib(stats['keep_bytes'])}** / {_fmt_mib(stats['keep_bytes'])}; unmanaged/static: {stats['unmanaged_keep_count']})",
        f"- {action_col}: **{stats['delete_count']}** caches (**{_fmt_gib(stats['delete_bytes'])}** / {_fmt_mib(stats['delete_bytes'])})",
        f"- Release-protected prefixes present: **{len(stats['protected_prefixes'])}** (safety-floor rescues: **{stats['rescued_count']}**)",
    ]

    if apply_results is not None:
        lines.append(
            f"- Apply results: deleted **{len(apply_results['deleted_ids'])}** "
            f"({_fmt_mib(apply_results['deleted_bytes'])}), "
            f"404-skipped **{len(apply_results['not_found_ids'])}**, "
            f"failed **{len(apply_results['failed'])}**"
        )

    rows = _prefix_breakdown(plan)
    if rows:
        lines.extend(
            [
                "",
                f"| Prefix | Release Protected | Kept | Kept Size | {action_col} | {action_col} Size |",
                "| --- | :---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in rows:
            prot = "yes" if row["is_release_protected"] else "no"
            lines.append(
                f"| `{row['prefix']}` | {prot} | {row['keep_count']} | {_fmt_mib(row['keep_bytes'])} | "
                f"{row['delete_count']} | {_fmt_mib(row['delete_bytes'])} |"
            )

    if apply_results and apply_results["failed"]:
        lines.extend(["", "#### Deletion Errors", ""])
        for err in apply_results["failed"]:
            lines.append(f"- Cache `{err['id']}` (`{err['key']}`): {err['error']}")

    lines.append("")
    return "\n".join(lines)


def _render_text_report(
    plan: dict[str, Any],
    *,
    repo: str,
    mode: str,
    apply_results: dict[str, Any] | None = None,
) -> str:
    stats = plan["stats"]
    mode_label = "APPLY" if mode == "apply" else "DRY-RUN"
    verb = "Prune" if mode == "apply" else "Would prune"
    lines = [
        f"GitHub Actions Cache GC [{mode_label}] repo={repo or 'offline'}",
        f"  Policy: keep_per_prefix={stats['keep_per_prefix']}, pr_max_age_hours={stats['pr_max_age_hours']:g}",
        f"  Total:  {stats['total_count']} caches ({_fmt_gib(stats['total_bytes'])} / {_fmt_mib(stats['total_bytes'])})",
        f"  Keep:   {stats['keep_count']} caches ({_fmt_gib(stats['keep_bytes'])} / {_fmt_mib(stats['keep_bytes'])}; "
        f"unmanaged={stats['unmanaged_keep_count']}, rescued={stats['rescued_count']})",
        f"  {verb}: {stats['delete_count']} caches ({_fmt_gib(stats['delete_bytes'])} / {_fmt_mib(stats['delete_bytes'])})",
    ]
    for row in _prefix_breakdown(plan):
        tag = " [release-protected]" if row["is_release_protected"] else ""
        lines.append(
            f"  - {row['prefix']}{tag}: keep {row['keep_count']} ({_fmt_mib(row['keep_bytes'])}), "
            f"delete {row['delete_count']} ({_fmt_mib(row['delete_bytes'])})"
        )
    if apply_results is not None:
        lines.append(
            f"  Apply:  deleted={len(apply_results['deleted_ids'])} ({_fmt_mib(apply_results['deleted_bytes'])}), "
            f"404_skipped={len(apply_results['not_found_ids'])}, failed={len(apply_results['failed'])}"
        )
        for err in apply_results["failed"]:
            lines.append(f"    ERROR id={err['id']} key={err['key']}: {err['error']}")
    return "\n".join(lines)


def _write_text_atomic(path: Path, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, target)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Plan and prune superseded GitHub Actions caches while protecting release caches."
    )
    ap.add_argument(
        "--repo",
        default=None,
        help="GitHub repository in 'owner/name' form (required unless --input-json is used in --dry-run mode).",
    )
    ap.add_argument(
        "--keep-per-prefix",
        type=int,
        default=1,
        help="Number of newest caches to retain per managed (ref, prefix) pair (integer >= 1, default: 1).",
    )
    ap.add_argument(
        "--pr-max-age-hours",
        type=float,
        default=24.0,
        help="Maximum age in hours to retain the newest cache for a PR ref (float >= 0, default: 24).",
    )
    ap.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help="Optional local JSON file (single- or multi-page stream) for offline planning/testing.",
    )
    mode_group = ap.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned cache deletions without deleting anything (default).",
    )
    mode_group.add_argument(
        "--apply",
        action="store_true",
        help="Delete planned caches via 'gh api -X DELETE'.",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON to stdout.",
    )
    ap.add_argument(
        "--summary-markdown",
        type=Path,
        default=None,
        help="Optional file path to write a Markdown summary report.",
    )
    return ap


def main(
    argv: list[str] | None = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    now: datetime.datetime | str | None = None,
) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.keep_per_prefix < 1:
        print("FAIL: --keep-per-prefix must be >= 1", file=sys.stderr)
        return 2
    if not math.isfinite(args.pr_max_age_hours) or args.pr_max_age_hours < 0.0:
        print("FAIL: --pr-max-age-hours must be a finite number >= 0", file=sys.stderr)
        return 2

    mode = "apply" if args.apply else "dry-run"
    repo = args.repo
    if repo is not None:
        try:
            repo = validate_repo(repo)
        except ValueError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 2
    elif args.input_json is None or args.apply:
        print("FAIL: --repo is required for live queries and --apply", file=sys.stderr)
        return 2

    try:
        if args.input_json is not None:
            raw_json = Path(args.input_json).read_text(encoding="utf-8")
            caches = parse_caches_json_stream(raw_json)
        else:
            assert repo is not None
            caches = fetch_live_caches(repo, runner=runner)
        plan = plan_prune(
            caches,
            keep_per_prefix=args.keep_per_prefix,
            pr_max_age_hours=args.pr_max_age_hours,
            now=now,
        )
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    apply_results: dict[str, Any] | None = None
    if args.apply:
        assert repo is not None
        apply_results = apply_prune(repo, plan["delete"], runner=runner)

    if args.summary_markdown is not None:
        md = render_summary_markdown(plan, repo=repo or "", mode=mode, apply_results=apply_results)
        _write_text_atomic(args.summary_markdown, md)

    if args.emit_json:
        payload: dict[str, Any] = {
            "repo": repo,
            "mode": mode,
            "stats": plan["stats"],
            "keep": plan["keep"],
            "delete": plan["delete"],
        }
        if apply_results is not None:
            payload["apply_results"] = apply_results
        print(json.dumps(payload, indent=2))
    else:
        print(_render_text_report(plan, repo=repo or "", mode=mode, apply_results=apply_results))

    if apply_results is not None and apply_results["failed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

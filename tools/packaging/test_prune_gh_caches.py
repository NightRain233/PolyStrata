"""Unit tests for tools/packaging/prune_gh_caches.py."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

PACKAGING_DIR = Path(__file__).resolve().parent
if str(PACKAGING_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGING_DIR))

import prune_gh_caches as pgc  # noqa: E402


def _cache(
    cache_id: int,
    key: str,
    ref: str,
    created_at: str,
    *,
    size: int = 100 * 1024 * 1024,
    last_accessed_at: str | None = None,
) -> dict:
    return {
        "id": cache_id,
        "key": key,
        "ref": ref,
        "size_in_bytes": size,
        "created_at": created_at,
        "last_accessed_at": last_accessed_at or created_at,
    }


class ClassifyCacheKeyTests(unittest.TestCase):
    def test_longest_prefix_ordering_metal_poly_before_metal(self) -> None:
        self.assertEqual(
            pgc.classify_cache_key("ccache-metal-poly-macos15-abcdef0123"),
            ("ccache-metal-poly-macos15-", False),
        )
        self.assertEqual(
            pgc.classify_cache_key("ccache-metal-abcdef0123"),
            ("ccache-metal-", False),
        )

    def test_all_ci_and_release_managed_prefixes(self) -> None:
        cases = [
            ("ccache-metal-poly-macos15-h1", ("ccache-metal-poly-macos15-", False)),
            ("ccache-metal-h1", ("ccache-metal-", False)),
            ("ccache-cuda12.9-h1", ("ccache-cuda12.9-", False)),
            ("ccache-cuda13.0-h1", ("ccache-cuda13.0-", False)),
            ("ccache-hip72-h1", ("ccache-hip72-", False)),
            ("ccache-hip7.2-h1", ("ccache-hip7.2-", False)),
            ("ccache-sycl-h1", ("ccache-sycl-", False)),
            ("ccache-cpu-linux-v1-env123-hash456", ("ccache-cpu-linux-v1-", False)),
            ("ccache-cpu-win-v1-env123-hash456", ("ccache-cpu-win-v1-", False)),
            ("rel-ccache-linux-cuda13-h1", ("rel-ccache-linux-cuda13-", True)),
            ("rel-ccache-linux-aarch64-cuda13-h1", ("rel-ccache-linux-aarch64-cuda13-", True)),
            ("rel-ccache-macos26-metal-h1", ("rel-ccache-macos26-metal-", True)),
            ("rel-ccache-win-cuda13-h1", ("rel-ccache-win-cuda13-", True)),
            ("rel-ccache-linux-hip-rdna4-h1", ("rel-ccache-linux-hip-rdna4-", True)),
            ("rel-ccache-linux-hip-rdna3-h1", ("rel-ccache-linux-hip-rdna3-", True)),
            ("rel-ccache-linux-hip-igpu-h1", ("rel-ccache-linux-hip-igpu-", True)),
            ("rel-ccache-linux-hip-rdna2-h1", ("rel-ccache-linux-hip-rdna2-", True)),
            ("rel-ccache-linux-hip-rdna1-h1", ("rel-ccache-linux-hip-rdna1-", True)),
            ("rel-py-cache-linux-x86_64-h1", ("rel-py-cache-linux-x86_64-", True)),
            ("rel-py-cache-linux-aarch64-h1", ("rel-py-cache-linux-aarch64-", True)),
            ("rel-py-cache-macos-arm64-h1", ("rel-py-cache-macos-arm64-", True)),
            ("rel-py-cache-windows-x86_64-h1", ("rel-py-cache-windows-x86_64-", True)),
        ]
        for key, expected in cases:
            with self.subTest(key=key):
                self.assertEqual(pgc.classify_cache_key(key), expected)

    def test_static_and_unknown_keys_are_unmanaged(self) -> None:
        unmanaged = [
            "py-pkgs-Linux-py312-full-abc",
            "py-pkgs-Windows-py312-build-def",
            "metal-cpp-4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4",
            "rel-metal-cpp-4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4",
            "win-ccache-bin-v1-X64",
            "oneapi-apt-2026.1",
            "oneapi-debs-2026.1.1-325-2026.1.0-236",
            "rel-py-cache-freebsd-x86_64-abc",
            "custom-user-cache-123",
            "",
        ]
        for key in unmanaged:
            with self.subTest(key=key):
                self.assertIsNone(pgc.classify_cache_key(key))


class PlanPruneTests(unittest.TestCase):
    NOW = "2026-06-10T12:00:00Z"

    def test_keep_per_prefix_one_and_two_with_id_tiebreak_and_fractional_seconds(self) -> None:
        caches = [
            _cache(10, "ccache-cuda13.0-a", "refs/heads/main", "2026-06-10T08:00:00.123456789Z"),
            _cache(20, "ccache-cuda13.0-b", "refs/heads/main", "2026-06-10T10:00:00Z"),
            _cache(25, "ccache-cuda13.0-c", "refs/heads/main", "2026-06-10T10:00:00.000Z"),
            _cache(15, "ccache-cuda12.9-a", "refs/heads/main", "2026-06-10T09:00:00.5Z"),
        ]
        plan1 = pgc.plan_prune(caches, keep_per_prefix=1, now=self.NOW)
        self.assertEqual({c["id"] for c in plan1["keep"]}, {25, 15})
        self.assertEqual({c["id"] for c in plan1["delete"]}, {20, 10})

        plan2 = pgc.plan_prune(caches, keep_per_prefix=2, now=self.NOW)
        self.assertEqual({c["id"] for c in plan2["keep"]}, {25, 20, 15})
        self.assertEqual({c["id"] for c in plan2["delete"]}, {10})

    def test_global_release_safety_floor_rescues_newest_across_refs(self) -> None:
        # Release caches exist ONLY on a release branch or an expired PR ref.
        # Safety floor must guarantee >= 1 globally newest entry per protected prefix survives.
        caches = [
            # Release branch only (2 entries -> keep newest, delete older)
            _cache(101, "rel-ccache-linux-cuda13-old", "refs/heads/release/v0.2", "2026-06-01T00:00:00Z"),
            _cache(102, "rel-ccache-linux-cuda13-new", "refs/heads/release/v0.2", "2026-06-05T00:00:00Z"),
            # Expired PR ref only (>24h old) -> PR expiry marks both delete, safety floor rescues id=202!
            _cache(201, "rel-ccache-macos26-metal-old", "refs/pull/42/merge", "2026-06-01T00:00:00Z"),
            _cache(202, "rel-ccache-macos26-metal-new", "refs/pull/42/merge", "2026-06-02T00:00:00Z"),
            # Expired PR ref for rel-py-cache-* -> safety floor rescues id=301!
            _cache(301, "rel-py-cache-macos-arm64-a", "refs/pull/42/merge", "2026-06-01T00:00:00Z"),
            # Non-release prefix on expired PR ref -> NOT rescued!
            _cache(401, "ccache-metal-expired", "refs/pull/42/merge", "2026-06-01T00:00:00Z"),
        ]
        plan = pgc.plan_prune(caches, keep_per_prefix=1, pr_max_age_hours=24.0, now=self.NOW)
        kept_by_id = {c["id"]: c for c in plan["keep"]}
        deleted_ids = {c["id"] for c in plan["delete"]}

        self.assertEqual(set(kept_by_id), {102, 202, 301})
        self.assertEqual(deleted_ids, {101, 201, 401})
        self.assertEqual(kept_by_id[102]["reason"], "keep_newest")
        self.assertEqual(kept_by_id[202]["reason"], "release_safety_floor")
        self.assertEqual(kept_by_id[301]["reason"], "release_safety_floor")
        self.assertEqual(plan["stats"]["rescued_count"], 2)

    def test_release_branch_redundant_copy_pruned_when_main_is_newer_or_equal(self) -> None:
        caches = [
            # main is newer than release branch -> branch copy pruned
            _cache(1, "rel-ccache-linux-cuda13-main", "refs/heads/main", "2026-06-10T10:00:00Z"),
            _cache(2, "rel-ccache-linux-cuda13-rel", "refs/heads/release/0.2", "2026-06-10T09:00:00Z"),
            # release branch is strictly newer than main -> both kept (release branch is not redundant)
            _cache(3, "rel-ccache-win-cuda13-main", "refs/heads/main", "2026-06-10T08:00:00Z"),
            _cache(4, "rel-ccache-win-cuda13-rel", "refs/heads/release/0.2", "2026-06-10T11:00:00Z"),
            # exact same timestamp with higher id on main -> branch copy pruned
            _cache(10, "ccache-sycl-main", "refs/heads/main", "2026-06-10T10:00:00Z"),
            _cache(9, "ccache-sycl-feat", "refs/heads/feat/test", "2026-06-10T10:00:00Z"),
        ]
        plan = pgc.plan_prune(caches, keep_per_prefix=1, now=self.NOW)
        self.assertEqual({c["id"] for c in plan["keep"]}, {1, 3, 4, 10})
        deleted_by_id = {c["id"]: c for c in plan["delete"]}
        self.assertEqual(set(deleted_by_id), {2, 9})
        self.assertEqual(deleted_by_id[2]["reason"], "redundant_branch_copy")
        self.assertEqual(deleted_by_id[9]["reason"], "redundant_branch_copy")

    def test_pr_cache_aging_and_duplicate_pruning(self) -> None:
        caches = [
            # PR 10: two fresh entries (2h and 5h old) -> keep newest, delete older duplicate
            _cache(1, "ccache-metal-a", "refs/pull/10/merge", "2026-06-10T10:00:00Z"),
            _cache(2, "ccache-metal-b", "refs/pull/10/merge", "2026-06-10T07:00:00Z"),
            # PR 11: exact 24h boundary -> keep
            _cache(3, "ccache-metal-c", "refs/pull/11/merge", "2026-06-09T12:00:00Z"),
            # PR 12: 24h + 1s old -> expired, delete
            _cache(4, "ccache-metal-d", "refs/pull/12/merge", "2026-06-09T11:59:59Z"),
            # PR 10 separate prefix (metal-poly-macos15) -> evaluated independently
            _cache(5, "ccache-metal-poly-macos15-a", "refs/pull/10/merge", "2026-06-10T11:00:00Z"),
        ]
        plan = pgc.plan_prune(caches, keep_per_prefix=1, pr_max_age_hours=24.0, now=self.NOW)
        self.assertEqual({c["id"] for c in plan["keep"]}, {1, 3, 5})
        deleted_by_id = {c["id"]: c for c in plan["delete"]}
        self.assertEqual(set(deleted_by_id), {2, 4})
        self.assertEqual(deleted_by_id[2]["reason"], "pr_superseded")
        self.assertEqual(deleted_by_id[4]["reason"], "pr_expired")

    def test_static_unmanaged_caches_never_deleted(self) -> None:
        caches = [
            _cache(1, "py-pkgs-Linux-py312-full-old", "refs/pull/999/merge", "2025-01-01T00:00:00Z"),
            _cache(2, "py-pkgs-Linux-py312-full-new", "refs/heads/main", "2026-06-10T00:00:00Z"),
            _cache(3, "metal-cpp-4df3c0", "refs/pull/999/merge", "2025-01-01T00:00:00Z"),
            _cache(4, "win-ccache-bin-v1-X64", "refs/heads/feat/x", "2025-01-01T00:00:00Z"),
            _cache(5, "oneapi-apt-2026.1", "refs/heads/main", "2025-01-01T00:00:00Z"),
            _cache(6, "oneapi-debs-2026.1.1-325", "refs/heads/main", "2025-01-01T00:00:00Z"),
            _cache(7, "rel-metal-cpp-4df3c0", "refs/heads/main", "2025-01-01T00:00:00Z"),
        ]
        plan = pgc.plan_prune(caches, keep_per_prefix=1, pr_max_age_hours=0.0, now=self.NOW)
        self.assertEqual(plan["delete"], [])
        self.assertEqual({c["id"] for c in plan["keep"]}, {1, 2, 3, 4, 5, 6, 7})
        self.assertTrue(all(c["reason"] == "unmanaged" for c in plan["keep"]))
        self.assertEqual(plan["stats"]["unmanaged_keep_count"], 7)


class StreamAndValidationTests(unittest.TestCase):
    def test_multipage_json_stream_parsing_and_dedupe(self) -> None:
        page1 = json.dumps(
            {
                "total_count": 3,
                "actions_caches": [
                    _cache(1, "ccache-sycl-a", "refs/heads/main", "2026-06-10T01:00:00Z"),
                    _cache(2, "ccache-sycl-b", "refs/heads/main", "2026-06-10T02:00:00Z"),
                ],
            }
        )
        # Duplicate id=2 across page boundary plus a third page
        page2 = json.dumps(
            {
                "total_count": 3,
                "actions_caches": [
                    _cache(2, "ccache-sycl-b", "refs/heads/main", "2026-06-10T02:00:00Z"),
                ],
            }
        )
        page3 = json.dumps(
            {
                "total_count": 3,
                "actions_caches": [
                    _cache(3, "ccache-sycl-c", "refs/heads/main", "2026-06-10T03:00:00Z"),
                ],
            }
        )
        # Concatenated without newline and with whitespace
        stream = f"{page1}{page2}\n  {page3}\n"
        parsed = pgc.parse_caches_json_stream(stream)
        self.assertEqual({c["id"] for c in parsed}, {1, 2, 3})

        # Empty stream rejected
        with self.assertRaises(ValueError):
            pgc.parse_caches_json_stream("   \n  ")
        # Missing actions_caches rejected
        with self.assertRaises(ValueError):
            pgc.parse_caches_json_stream('{"total_count": 0}')

    def test_repo_validation_accepts_valid_and_rejects_malicious(self) -> None:
        for good in ("simplexai-labs/PolyStrata", "owner_1/repo.name-2", "a/b"):
            self.assertEqual(pgc.validate_repo(good), good)
        for bad in (
            "",
            "onlyowner",
            "owner/repo/extra",
            "../evil",
            "owner/repo..x",
            "owner/repo\nextra",
            "owner/repo\r",
            "owner/repo?foo=bar",
            "./repo",
            "owner/.",
            "owner/repo with space",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    pgc.validate_repo(bad)


class CliBehaviorTests(unittest.TestCase):
    NOW = "2026-06-10T12:00:00Z"

    def _fixture(self) -> str:
        return json.dumps(
            {
                "total_count": 4,
                "actions_caches": [
                    _cache(10, "ccache-sycl-old1", "refs/heads/main", "2026-06-08T00:00:00Z", size=50 * 1024 * 1024),
                    _cache(11, "ccache-sycl-old2", "refs/heads/main", "2026-06-09T00:00:00Z", size=60 * 1024 * 1024),
                    _cache(12, "ccache-sycl-new", "refs/heads/main", "2026-06-10T00:00:00Z", size=70 * 1024 * 1024),
                    _cache(20, "rel-ccache-linux-cuda13-new", "refs/heads/main", "2026-06-10T00:00:00Z", size=80 * 1024 * 1024),
                ],
            }
        )

    def test_dry_run_never_deletes_and_writes_summary_markdown(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with tempfile.TemporaryDirectory(prefix="ps-cache-gc-") as td:
            inp = Path(td) / "caches.json"
            summary = Path(td) / "out" / "summary.md"
            inp.write_text(self._fixture(), encoding="utf-8")

            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                rc = pgc.main(
                    [
                        "--repo",
                        "simplexai-labs/PolyStrata",
                        "--input-json",
                        str(inp),
                        "--dry-run",
                        "--json",
                        "--summary-markdown",
                        str(summary),
                    ],
                    runner=fake_runner,
                    now=self.NOW,
                )

            self.assertEqual(rc, 0, stderr.getvalue())
            self.assertEqual(calls, [], "--dry-run must never invoke gh")
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual({c["id"] for c in payload["delete"]}, {10, 11})
            self.assertEqual({c["id"] for c in payload["keep"]}, {12, 20})

            md = summary.read_text(encoding="utf-8")
            self.assertIn("### GitHub Actions Cache GC (DRY-RUN)", md)
            self.assertIn("`simplexai-labs/PolyStrata`", md)
            self.assertIn("`ccache-sycl-`", md)
            self.assertIn("`rel-ccache-linux-cuda13-`", md)
            self.assertIn("110.0 MiB", md)

    def test_apply_handles_404_as_idempotent_and_fails_on_500(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-cache-gc-") as td:
            inp = Path(td) / "caches.json"
            summary = Path(td) / "summary.md"
            inp.write_text(self._fixture(), encoding="utf-8")

            # Case 1: id=10 returns 204/0, id=11 returns HTTP 404 (both text and JSON status formats) -> overall rc 0
            for label, err_404 in (
                ("gh-http-404", "gh: Not Found (HTTP 404)"),
                ("json-status-404", '{"message":"Not Found","status":"404"}'),
            ):
                with self.subTest(ok_404=label):
                    calls_ok: list[list[str]] = []
                    seen_kwargs: list[dict] = []

                    def runner_404(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
                        calls_ok.append(cmd)
                        seen_kwargs.append(kwargs)
                        if cmd[-1].endswith("/11"):
                            return subprocess.CompletedProcess(cmd, 1, "", err_404)
                        return subprocess.CompletedProcess(cmd, 0, "", "")

                    stdout = io.StringIO()
                    with redirect_stdout(stdout):
                        rc_ok = pgc.main(
                            [
                                "--repo",
                                "simplexai-labs/PolyStrata",
                                "--input-json",
                                str(inp),
                                "--apply",
                                "--json",
                                "--summary-markdown",
                                str(summary),
                            ],
                            runner=runner_404,
                            now=self.NOW,
                        )
                    self.assertEqual(rc_ok, 0)
                    self.assertEqual(
                        calls_ok,
                        [
                            ["gh", "api", "-X", "DELETE", "repos/simplexai-labs/PolyStrata/actions/caches/10"],
                            ["gh", "api", "-X", "DELETE", "repos/simplexai-labs/PolyStrata/actions/caches/11"],
                        ],
                    )
                    for kw in seen_kwargs:
                        self.assertEqual(kw.get("encoding"), "utf-8")
                        self.assertEqual(kw.get("errors"), "replace")
                    res_ok = json.loads(stdout.getvalue())["apply_results"]
                    self.assertEqual(res_ok["deleted_ids"], [10])
                    self.assertEqual(res_ok["not_found_ids"], [11])
                    self.assertEqual(res_ok["failed"], [])
                    self.assertIn("APPLY", summary.read_text(encoding="utf-8"))
                    self.assertIn("404-skipped **1**", summary.read_text(encoding="utf-8"))

            # Case 2: non-404 errors (including misleading substrings like "not found" or "/caches/404") -> rc 1 & failed
            for label, err_msg in (
                ("http-500", "gh: Internal Server Error (HTTP 500)"),
                ("host-not-found", "host not found"),
                ("auth-token-not-found", "authentication token not found"),
                ("cache-id-404-http-500", "DELETE /actions/caches/404 failed (HTTP 500)"),
            ):
                with self.subTest(fail_err=label):
                    def runner_fail(cmd: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
                        if cmd[-1].endswith("/11"):
                            return subprocess.CompletedProcess(cmd, 1, "", err_msg)
                        return subprocess.CompletedProcess(cmd, 0, "", "")

                    stdout2 = io.StringIO()
                    with redirect_stdout(stdout2):
                        rc_err = pgc.main(
                            [
                                "--repo",
                                "simplexai-labs/PolyStrata",
                                "--input-json",
                                str(inp),
                                "--apply",
                                "--json",
                                "--summary-markdown",
                                str(summary),
                            ],
                            runner=runner_fail,
                            now=self.NOW,
                        )
                    self.assertEqual(rc_err, 1, f"{label} should have failed non-zero")
                    res_err = json.loads(stdout2.getvalue())["apply_results"]
                    self.assertEqual(res_err["deleted_ids"], [10])
                    self.assertEqual(res_err["not_found_ids"], [], f"{label} must not be classified as 404")
                    self.assertEqual(len(res_err["failed"]), 1)
                    self.assertEqual(res_err["failed"][0]["id"], 11)
                    self.assertIn(err_msg, res_err["failed"][0]["error"])
                    self.assertIn("#### Deletion Errors", summary.read_text(encoding="utf-8"))

    def test_fetch_live_caches_uses_utf8_replace(self) -> None:
        captured: dict = {}

        def fake_runner(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return subprocess.CompletedProcess(cmd, 0, '{"total_count": 0, "actions_caches": []}', "")

        caches = pgc.fetch_live_caches("simplexai-labs/PolyStrata", runner=fake_runner)
        self.assertEqual(caches, [])
        self.assertEqual(
            captured["cmd"],
            ["gh", "api", "--paginate", "repos/simplexai-labs/PolyStrata/actions/caches?per_page=100"],
        )
        self.assertEqual(captured["kwargs"].get("encoding"), "utf-8")
        self.assertEqual(captured["kwargs"].get("errors"), "replace")

    def test_cli_rejects_mutually_exclusive_and_bad_args(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as ctx:
                pgc.main(["--repo", "simplexai-labs/PolyStrata", "--dry-run", "--apply"])
        self.assertEqual(ctx.exception.code, 2)

        with redirect_stderr(io.StringIO()):
            self.assertEqual(pgc.main(["--repo", "../bad", "--dry-run"]), 2)
            self.assertEqual(pgc.main(["--repo", "simplexai-labs/PolyStrata", "--keep-per-prefix", "0"]), 2)
            self.assertEqual(pgc.main(["--repo", "simplexai-labs/PolyStrata", "--pr-max-age-hours", "-1"]), 2)


if __name__ == "__main__":
    unittest.main()

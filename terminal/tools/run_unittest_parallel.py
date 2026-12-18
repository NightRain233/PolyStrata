#!/usr/bin/env python3
"""Run unittest test modules in parallel subprocesses using only the stdlib.

Discovers test modules matching `unittest discover -s <start_dir> -t <top_level_dir> -p <pattern>`,
schedules them in longest-processing-time (LPT) file-size order across a worker pool, enforces
per-file isolation (dedicated worker temp directory, exact module.__file__ verification, structured
JSON worker results, and process-group timeout cleanup), and fails closed unless every file exits 0
with a valid passing result and at least one test ran across the suite.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
import fnmatch
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import unittest

WIN = os.name == "nt"
CREATE_NEW_PROCESS_GROUP = 0x00000200


@dataclass(frozen=True)
class DiscoveredModule:
    module: str
    path: Path
    size_bytes: int


@dataclass(frozen=True)
class FileResult:
    module: str
    path: Path
    size_bytes: int
    passed: bool
    returncode: int | None
    timed_out: bool
    tests_run: int
    skipped: int
    status: str | None
    reason: str
    duration_s: float
    output: str

    def to_dict(self) -> dict[str, object]:
        return {
            "module": self.module,
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "passed": self.passed,
            "returncode": self.returncode,
            "timed_out": self.timed_out,
            "tests_run": self.tests_run,
            "skipped": self.skipped,
            "status": self.status,
            "reason": self.reason,
            "duration_s": round(self.duration_s, 3),
        }


def default_jobs() -> int:
    return min(4, max(1, os.cpu_count() or 1))


def _module_is_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False
    except ValueError:
        return name in sys.modules


def check_isolation(require_venv: bool, forbid_modules: list[str]) -> str | None:
    """Verify interpreter isolation invariants before running any tests."""
    if require_venv and sys.prefix == sys.base_prefix:
        return "preflight failed: --require-venv set, but interpreter is not running inside a virtualenv"
    present: list[str] = []
    for mod in forbid_modules:
        if not mod or not mod.strip():
            return "preflight failed: --forbid-module must not be empty"
        if _module_is_available(mod):
            present.append(mod)
    if present:
        joined = ", ".join(present)
        return f"preflight failed: forbidden module(s) importable in this environment: {joined}"
    return None


def discover_test_modules(
    start_dir: Path,
    pattern: str = "test_*.py",
    top_level_dir: Path | None = None,
) -> list[DiscoveredModule]:
    """Discover test modules matching unittest discover semantics, sorted in LPT order."""
    start = Path(start_dir).resolve()
    if not start.exists() or not start.is_dir():
        raise ValueError(f"--start-dir is not an existing directory: {start_dir}")

    top = start if top_level_dir is None else Path(top_level_dir).resolve()
    if not top.exists() or not top.is_dir():
        raise ValueError(f"--top-level-dir is not an existing directory: {top_level_dir}")

    try:
        rel_start = start.relative_to(top)
    except ValueError as exc:
        raise ValueError(
            f"--start-dir ({start}) must be inside or equal to --top-level-dir ({top})"
        ) from exc

    if start != top:
        cur = top
        for part in rel_start.parts:
            cur = cur / part
            if not part.isidentifier() or not (cur / "__init__.py").is_file():
                raise ValueError(
                    f"start directory is not an importable package under --top-level-dir: {cur}"
                )

    found: list[DiscoveredModule] = []
    seen: dict[str, Path] = {}

    for dirpath, dirnames, filenames in os.walk(start):
        cur_dir = Path(dirpath)
        # Match unittest discover: only descend into non-hidden package directories.
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and d != "__pycache__"
            and (cur_dir / d / "__init__.py").is_file()
        )
        for filename in sorted(filenames):
            if filename == "__init__.py" or not fnmatch.fnmatch(filename, pattern):
                continue
            full_path = cur_dir / filename
            if not full_path.is_file() or not filename.endswith(".py"):
                continue
            rel = full_path.relative_to(top)
            parts = (*rel.parent.parts, rel.stem)
            if not parts or not all(part.isidentifier() for part in parts):
                raise ValueError(
                    f"discovered test file is not a valid dotted Python module path: {full_path}"
                )
            module_name = ".".join(parts)
            if module_name in seen:
                raise ValueError(
                    f"duplicate test module {module_name!r}: {seen[module_name]} and {full_path}"
                )
            seen[module_name] = full_path
            found.append(
                DiscoveredModule(
                    module=module_name,
                    path=full_path,
                    size_bytes=full_path.stat().st_size,
                )
            )

    # Longest-processing-time (LPT) heuristic: start the largest files first.
    found.sort(key=lambda item: (-item.size_bytes, item.module))
    return found


def _norm_resolved_path(path: Path | str) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def _write_worker_result(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream)
        stream.flush()
    os.replace(tmp_path, path)


def _run_worker(
    module_name: str,
    expected_file: Path,
    top_level_dir: Path,
    result_path: Path,
) -> int:
    """Execute one test module inside the worker subprocess and write structured JSON results."""
    top_resolved = Path(top_level_dir).resolve()
    expected_resolved = Path(expected_file).resolve()
    script_dir = Path(__file__).resolve().parent

    # Put top_level_dir at sys.path[0] (matching unittest discover) and drop the
    # runner script's own directory unless it is the requested top_level_dir.
    if sys.path and _norm_resolved_path(sys.path[0]) == _norm_resolved_path(script_dir):
        if _norm_resolved_path(script_dir) != _norm_resolved_path(top_resolved):
            sys.path[0] = str(top_resolved)
    else:
        sys.path.insert(0, str(top_resolved))

    try:
        mod = importlib.import_module(module_name)
    except unittest.SkipTest as exc:
        _write_worker_result(
            result_path,
            {
                "module": module_name,
                "module_file": str(expected_resolved),
                "tests_run": 0,
                "skipped": 1,
                "failures": 0,
                "errors": 0,
                "expected_failures": 0,
                "unexpected_successes": 0,
                "was_successful": True,
                "module_skipped": str(exc),
            },
        )
        return 0
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return 1

    raw_mod_file = getattr(mod, "__file__", None)
    if not raw_mod_file:
        print(
            f"ERROR: imported module {module_name!r} has no __file__; expected {expected_resolved}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    actual_path = Path(raw_mod_file).resolve()
    if actual_path.suffix == ".pyc":
        spec = getattr(mod, "__spec__", None)
        origin = getattr(spec, "origin", None) if spec is not None else None
        if origin and Path(origin).suffix == ".py":
            actual_path = Path(origin).resolve()

    if _norm_resolved_path(actual_path) != _norm_resolved_path(expected_resolved):
        print(
            f"ERROR: module {module_name!r} imported from {actual_path}, expected {expected_resolved}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(mod)
    runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=1)
    result = runner.run(suite)

    was_successful = bool(result.wasSuccessful())
    _write_worker_result(
        result_path,
        {
            "module": module_name,
            "module_file": str(actual_path),
            "tests_run": result.testsRun,
            "skipped": len(result.skipped),
            "failures": len(result.failures),
            "errors": len(result.errors),
            "expected_failures": len(result.expectedFailures),
            "unexpected_successes": len(result.unexpectedSuccesses),
            "was_successful": was_successful,
        },
    )
    return 0 if was_successful else 1


def _load_worker_result(
    result_path: Path,
    expected_module: str,
    expected_file: Path,
) -> tuple[dict[str, object] | None, str]:
    if not result_path.is_file():
        return None, "missing worker result file"
    try:
        raw = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"invalid worker result JSON: {exc}"
    if not isinstance(raw, dict):
        return None, "worker result JSON is not an object"
    if raw.get("module") != expected_module:
        return None, f"worker result module mismatch: {raw.get('module')!r} != {expected_module!r}"
    raw_file = raw.get("module_file")
    if not isinstance(raw_file, str) or not raw_file:
        return None, "worker result missing module_file"
    if _norm_resolved_path(raw_file) != _norm_resolved_path(expected_file):
        return None, f"worker imported {raw_file!r} instead of {str(expected_file)!r}"

    for key in (
        "tests_run",
        "skipped",
        "failures",
        "errors",
        "expected_failures",
        "unexpected_successes",
    ):
        val = raw.get(key)
        if type(val) is not int or val < 0:
            return None, f"worker result has invalid {key!r}: {val!r}"
    if type(raw.get("was_successful")) is not bool:
        return None, f"worker result has invalid 'was_successful': {raw.get('was_successful')!r}"
    return raw, ""


def _format_worker_status(data: dict[str, object]) -> str:
    failures = int(data["failures"])
    errors = int(data["errors"])
    skipped = int(data["skipped"])
    expected_failures = int(data["expected_failures"])
    unexpected_successes = int(data["unexpected_successes"])
    was_successful = bool(data["was_successful"])

    infos: list[str] = []
    if not was_successful or failures or errors or unexpected_successes:
        label = "FAILED"
        if failures:
            infos.append(f"failures={failures}")
        if errors:
            infos.append(f"errors={errors}")
    else:
        label = "OK"
    if skipped:
        infos.append(f"skipped={skipped}")
    if expected_failures:
        infos.append(f"expected failures={expected_failures}")
    if unexpected_successes:
        infos.append(f"unexpected successes={unexpected_successes}")
    return f"{label} ({', '.join(infos)})" if infos else label


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if WIN:
        try:
            subprocess.call(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
            except OSError:
                pass
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    # Sleep briefly BEFORE reaping proc so proc.pid / its PGID remains reserved
    # in the kernel process table and SIGKILL unconditionally terminates any
    # SIGTERM-ignoring grandchildren in the same process group.
    time.sleep(0.5)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _cleanup_tempdir(tmpdir_obj: tempfile.TemporaryDirectory[str], path: str) -> None:
    try:
        tmpdir_obj.cleanup()
    except OSError:
        shutil.rmtree(path, ignore_errors=True)


def run_test_module(
    item: DiscoveredModule,
    top_level_dir: Path,
    cwd: str,
    timeout: float,
) -> FileResult:
    """Execute one discovered test module in an isolated child subprocess."""
    started = time.monotonic()
    worker_tmpdir_obj = tempfile.TemporaryDirectory(
        prefix="unittest-worker-",
        ignore_cleanup_errors=True,
    )
    result_tmpdir_obj = tempfile.TemporaryDirectory(
        prefix="unittest-result-",
        ignore_cleanup_errors=True,
    )
    worker_tmpdir = worker_tmpdir_obj.name
    result_tmpdir = result_tmpdir_obj.name
    result_file = Path(result_tmpdir) / "result.json"
    try:
        env = dict(os.environ)
        top_str = str(top_level_dir)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{top_str}{os.pathsep}{existing_pp}" if existing_pp else top_str
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["TMP"] = worker_tmpdir
        env["TEMP"] = worker_tmpdir
        env["TMPDIR"] = worker_tmpdir

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker-module",
            item.module,
            "--_worker-file",
            str(item.path),
            "--_worker-top-dir",
            str(top_level_dir),
            "--_worker-result",
            str(result_file),
        ]
        popen_kwargs: dict[str, object] = {
            "cwd": cwd,
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if WIN:
            popen_kwargs["creationflags"] = CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            return FileResult(
                module=item.module,
                path=item.path,
                size_bytes=item.size_bytes,
                passed=False,
                returncode=-1,
                timed_out=False,
                tests_run=0,
                skipped=0,
                status="LAUNCH_ERROR",
                reason=f"failed to launch subprocess: {exc}",
                duration_s=time.monotonic() - started,
                output="",
            )

        timed_out = False
        try:
            raw_stdout, raw_stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            _kill_process_tree(proc)
            try:
                raw_stdout, raw_stderr = proc.communicate(timeout=3.0)
            except subprocess.TimeoutExpired:
                if not WIN:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
                raw_stdout = exc.output if isinstance(exc.output, bytes) else b""
                raw_stderr = exc.stderr if isinstance(exc.stderr, bytes) else b""

        elapsed = time.monotonic() - started
        stdout_text = (raw_stdout or b"").decode("utf-8", errors="replace")
        stderr_text = (raw_stderr or b"").decode("utf-8", errors="replace")
        if stdout_text and stderr_text:
            sep = "" if stdout_text.endswith("\n") else "\n"
            output = f"{stdout_text}{sep}{stderr_text}"
        else:
            output = stdout_text or stderr_text
        returncode = proc.returncode

        if timed_out:
            return FileResult(
                module=item.module,
                path=item.path,
                size_bytes=item.size_bytes,
                passed=False,
                returncode=returncode,
                timed_out=True,
                tests_run=0,
                skipped=0,
                status="TIMEOUT",
                reason=f"timed out after {timeout:g}s",
                duration_s=elapsed,
                output=output,
            )

        data, load_err = _load_worker_result(result_file, item.module, item.path)
        if data is None:
            reason = (
                f"{load_err} despite exit code 0"
                if returncode == 0
                else f"{load_err} (exit {returncode})"
            )
            return FileResult(
                module=item.module,
                path=item.path,
                size_bytes=item.size_bytes,
                passed=False,
                returncode=returncode,
                timed_out=False,
                tests_run=0,
                skipped=0,
                status=None,
                reason=reason,
                duration_s=elapsed,
                output=output,
            )

        tests_run = int(data["tests_run"])
        skipped = int(data["skipped"])
        failures = int(data["failures"])
        errors = int(data["errors"])
        unexpected_successes = int(data["unexpected_successes"])
        was_successful = bool(data["was_successful"])
        status = _format_worker_status(data)

        passed = (
            returncode == 0
            and was_successful
            and failures == 0
            and errors == 0
            and unexpected_successes == 0
        )
        if passed:
            reason = ""
        elif returncode != 0 and was_successful and failures == 0 and errors == 0 and unexpected_successes == 0:
            reason = f"nonzero exit code {returncode} despite {status}"
        else:
            reason = status

        return FileResult(
            module=item.module,
            path=item.path,
            size_bytes=item.size_bytes,
            passed=passed,
            returncode=returncode,
            timed_out=False,
            tests_run=tests_run,
            skipped=skipped,
            status=status,
            reason=reason,
            duration_s=elapsed,
            output=output,
        )
    finally:
        _cleanup_tempdir(worker_tmpdir_obj, worker_tmpdir)
        _cleanup_tempdir(result_tmpdir_obj, result_tmpdir)


def build_report(
    *,
    start_dir: Path,
    pattern: str,
    jobs: int,
    results: list[FileResult],
    duration_s: float,
) -> dict[str, object]:
    ordered = sorted(results, key=lambda r: r.module)
    files_total = len(ordered)
    files_passed = sum(1 for r in ordered if r.passed)
    files_failed = files_total - files_passed
    tests_run = sum(r.tests_run for r in ordered)
    skipped = sum(r.skipped for r in ordered)
    suite_passed = files_total > 0 and files_failed == 0 and tests_run > 0
    return {
        "schema_version": 1,
        "start_dir": str(start_dir),
        "pattern": pattern,
        "jobs": jobs,
        "python": platform.python_version(),
        "files_total": files_total,
        "files_passed": files_passed,
        "files_failed": files_failed,
        "tests_run": tests_run,
        "skipped": skipped,
        "duration_s": round(duration_s, 3),
        "passed": suite_passed,
        "results": [r.to_dict() for r in ordered],
    }


def _write_json_report(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run unittest modules in parallel isolated subprocesses (stdlib-only)."
    )
    parser.add_argument(
        "--start-dir",
        type=Path,
        default=None,
        help="directory to discover test files in (matches unittest discover -s)",
    )
    parser.add_argument(
        "--pattern",
        default="test_*.py",
        help="filename glob to match (default: test_*.py)",
    )
    parser.add_argument(
        "--top-level-dir",
        type=Path,
        default=None,
        help="import root directory (default: --start-dir; matches unittest discover -t)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=default_jobs(),
        help="maximum parallel worker subprocesses (default: min(4, cpu_count))",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="per-file timeout in seconds (default: 300.0)",
    )
    parser.add_argument(
        "--require-venv",
        action="store_true",
        help="fail fast if Python is not running inside a virtual environment",
    )
    parser.add_argument(
        "--forbid-module",
        action="append",
        default=[],
        metavar="MOD",
        help="fail fast if MOD is importable in this Python environment (repeatable)",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        metavar="PATH",
        help="write a JSON summary report to PATH",
    )
    # Internal worker mode flags used when spawning per-file subprocesses.
    parser.add_argument("--_worker-module", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-top-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-result", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    worker_args = (
        args._worker_module,
        args._worker_file,
        args._worker_top_dir,
        args._worker_result,
    )
    if any(val is not None for val in worker_args):
        if not all(val is not None for val in worker_args):
            parser.error("incomplete internal worker arguments")
        return _run_worker(
            module_name=args._worker_module,
            expected_file=args._worker_file,
            top_level_dir=args._worker_top_dir,
            result_path=args._worker_result,
        )

    if args.start_dir is None:
        parser.error("the following arguments are required: --start-dir")
    if args.jobs <= 0:
        parser.error("--jobs must be > 0")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite number > 0")

    isolation_error = check_isolation(args.require_venv, args.forbid_module)
    if isolation_error is not None:
        print(isolation_error, file=sys.stderr, flush=True)
        return 2

    started = time.monotonic()
    try:
        start_dir = args.start_dir.resolve()
        top_level_dir = start_dir if args.top_level_dir is None else args.top_level_dir.resolve()
        modules = discover_test_modules(
            start_dir=args.start_dir,
            pattern=args.pattern,
            top_level_dir=args.top_level_dir,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1

    if not modules:
        elapsed = time.monotonic() - started
        report = build_report(
            start_dir=start_dir,
            pattern=args.pattern,
            jobs=args.jobs,
            results=[],
            duration_s=elapsed,
        )
        if args.json is not None:
            _write_json_report(args.json, report)
        print(
            f"ERROR: discovered 0 test files in {start_dir} matching {args.pattern!r}; failing closed.",
            file=sys.stderr,
            flush=True,
        )
        print(f"Ran 0 tests across 0 files in {elapsed:.2f}s (jobs={args.jobs})", flush=True)
        print("FAILED (failed_files=0, skipped=0)", flush=True)
        return 1

    cwd = os.getcwd()
    results: list[FileResult] = []
    max_workers = min(args.jobs, len(modules))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(run_test_module, item, top_level_dir, cwd, args.timeout)
            for item in modules
        ]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    elapsed = time.monotonic() - started
    results.sort(key=lambda r: r.module)
    report = build_report(
        start_dir=start_dir,
        pattern=args.pattern,
        jobs=args.jobs,
        results=results,
        duration_s=elapsed,
    )

    if args.json is not None:
        _write_json_report(args.json, report)

    for res in results:
        if not res.passed:
            rc_label = "None" if res.returncode is None else str(res.returncode)
            detail = f", {res.reason}" if res.reason else ""
            print(
                f"=== FAIL: {res.module} (exit={rc_label}, {res.duration_s:.2f}s{detail}) ===",
                flush=True,
            )
            if res.output:
                print(res.output, end="" if res.output.endswith("\n") else "\n", flush=True)
            else:
                print("(no output captured)", flush=True)

    files_total = int(report["files_total"])
    files_failed = int(report["files_failed"])
    tests_run = int(report["tests_run"])
    skipped = int(report["skipped"])
    suite_passed = bool(report["passed"])

    if files_failed == 0 and tests_run == 0:
        print(
            f"ERROR: 0 tests ran across {files_total} file(s); failing closed.",
            file=sys.stderr,
            flush=True,
        )

    print(
        f"Ran {tests_run} tests across {files_total} files in {elapsed:.2f}s (jobs={args.jobs})",
        flush=True,
    )
    if suite_passed:
        if skipped > 0:
            print(f"OK (skipped={skipped})", flush=True)
        else:
            print("OK", flush=True)
        return 0

    print(f"FAILED (failed_files={files_failed}, skipped={skipped})", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

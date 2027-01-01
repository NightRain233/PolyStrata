"""Tests for persistent user dirs, multi-dir model discovery, `polystrata setup`, and `polystrata serve`."""
from __future__ import annotations

import io
import json
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = TERMINAL_DIR.parent
for _p in (str(TERMINAL_DIR), str(TERMINAL_DIR / "tools"), str(REPO_ROOT / "engine" / "metal")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import polystrata  # noqa: E402
import setup as setup_mod  # noqa: E402
import setup_mac as setup_mac_mod  # noqa: E402
from polystrata_cli import probe as probe_mod  # noqa: E402
from polystrata_cli import serve_cmd, setup_cmd, user_dirs  # noqa: E402
from serve import models as registry  # noqa: E402


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_kv(key: str, type_id: int, payload: bytes) -> bytes:
    return _gguf_str(key) + struct.pack("<I", type_id) + payload


def _gguf_str_array(items: list[str]) -> bytes:
    return struct.pack("<IQ", 8, len(items)) + b"".join(_gguf_str(x) for x in items)


def _write_synthetic_gguf(
    path: Path,
    *,
    arch: str = "qwen4exp",
    name: str | None = "Test Qwen4",
    context_length: int | None = 32768,
    nextn_predict_layers: int | None = None,
    split_count: int | None = None,
    include_tokenizer: bool = True,
    tokens: list[str] | None = None,
    merges: list[str] | None = None,
) -> Path:
    """Write a minimal valid GGUF v3 file with zero tensors for reader/tokenizer tests."""
    kvs: list[bytes] = []
    if arch:
        kvs.append(_gguf_kv("general.architecture", 8, _gguf_str(arch)))
    if name is not None:
        kvs.append(_gguf_kv("general.name", 8, _gguf_str(name)))
    if arch and context_length is not None:
        kvs.append(_gguf_kv(f"{arch}.context_length", 4, struct.pack("<I", context_length)))
    if arch and nextn_predict_layers is not None:
        kvs.append(_gguf_kv(f"{arch}.nextn_predict_layers", 4, struct.pack("<I", nextn_predict_layers)))
    if split_count is not None:
        kvs.append(_gguf_kv("split.count", 2, struct.pack("<H", split_count)))
    if include_tokenizer:
        tok_list = tokens if tokens is not None else ["!", "a", "b", "ab", "c"]
        merge_list = merges if merges is not None else ["a b"]
        kvs.append(_gguf_kv("tokenizer.ggml.model", 8, _gguf_str("gpt2")))
        kvs.append(_gguf_kv("tokenizer.ggml.pre", 8, _gguf_str("qwen35")))
        kvs.append(_gguf_kv("tokenizer.ggml.tokens", 9, _gguf_str_array(tok_list)))
        kvs.append(_gguf_kv("tokenizer.ggml.merges", 9, _gguf_str_array(merge_list)))

    header = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs)) + b"".join(kvs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header)
    return path


def _make_fake_engine_dir(base: Path, *, with_vision: bool = True, with_strata: bool = False) -> Path:
    eng = base / "engine"
    eng.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if os.name == "nt" else ""
    (eng / f"strata-poly{ext}").write_bytes(b"fake-poly")
    (eng / f"strata-poly{ext}").chmod(0o755)
    if with_vision:
        (eng / f"strata-vision{ext}").write_bytes(b"fake-vision")
        (eng / f"strata-vision{ext}").chmod(0o755)
    if with_strata:
        (eng / f"strata{ext}").write_bytes(b"fake-strata")
        (eng / f"strata{ext}").chmod(0o755)
    return eng


def _make_fake_tokenizer(tok_dir: Path) -> Path:
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "vocab.json").write_text('{"a": 0}', encoding="utf-8")
    return tok_dir


def _write_model_config(
    cfg_dir: Path,
    filename: str,
    *,
    model_id: str,
    exe: Path,
    tok_dir: Path,
    port: int = 8080,
    host: str | None = None,
    api_key: str | None = None,
    extra: dict | None = None,
) -> Path:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "exe": str(exe),
        "args": ["--max-context", "8192"],
        "tokenizer": str(tok_dir),
        "model_name": model_id,
        "port": port,
    }
    if host is not None:
        cfg["host"] = host
    if api_key is not None:
        cfg["api_key"] = api_key
    if extra:
        cfg.update(extra)
    p = cfg_dir / filename
    p.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return p


class TestUserDirs(unittest.TestCase):
    def test_packaged_mode_and_env_overrides(self) -> None:
        self.assertFalse(user_dirs.is_packaged_mode({}))
        self.assertFalse(user_dirs.is_packaged_mode({"POLYSTRATA_BUNDLE_ROOT": "   "}))
        for var in (
            "POLYSTRATA_BUNDLE_ROOT",
            "POLYSTRATA_ENGINE_DIR",
            "POLYSTRATA_CONFIG_DIR",
            "POLYSTRATA_MODELS_DIR",
        ):
            self.assertTrue(user_dirs.is_packaged_mode({var: "/opt/ps"}), var)

    def test_windows_and_posix_paths_without_creating_dirs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-ud-") as td:
            base = Path(td)
            home = base / "home"
            local_app = base / "LocalApp"
            win_cfg = user_dirs.persistent_config_dir({"LOCALAPPDATA": str(local_app)}, windows=True, home=home)
            win_data = user_dirs.persistent_data_dir({"LOCALAPPDATA": str(local_app)}, windows=True, home=home)
            win_models = user_dirs.persistent_models_dir({"LOCALAPPDATA": str(local_app)}, windows=True, home=home)
            self.assertEqual(win_cfg, local_app / "PolyStrata" / "config")
            self.assertEqual(win_data, local_app / "PolyStrata")
            self.assertEqual(win_models, local_app / "PolyStrata" / "models")
            self.assertFalse(win_cfg.exists())
            self.assertFalse(win_models.exists())

            xdg_cfg = base / "xdg-cfg"
            xdg_data = base / "xdg-data"
            xdg_state = base / "xdg-state"
            env = {
                "XDG_CONFIG_HOME": str(xdg_cfg),
                "XDG_DATA_HOME": str(xdg_data),
                "XDG_STATE_HOME": str(xdg_state),
            }
            self.assertEqual(user_dirs.persistent_config_dir(env, windows=False, home=home), xdg_cfg / "polystrata")
            self.assertEqual(user_dirs.persistent_data_dir(env, windows=False, home=home), xdg_data / "polystrata")
            self.assertEqual(
                user_dirs.persistent_models_dir(env, windows=False, home=home),
                xdg_data / "polystrata" / "models",
            )
            self.assertEqual(
                user_dirs.serve_cache_dir(env, windows=False, home=home),
                xdg_state / "polystrata" / "serve-cache",
            )
            self.assertFalse(xdg_cfg.exists())

            ctrl_dir = base / "ctrl"
            self.assertEqual(
                user_dirs.persistent_config_dir(
                    {"STRATA_CONTROL_INSTALL": "1", "STRATA_INSTALL_DIR": str(ctrl_dir)},
                    windows=False,
                    home=home,
                ),
                ctrl_dir,
            )

    def test_bundled_engine_dir_and_cross_drive_dedup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-eng-") as td:
            base = Path(td)
            eng = _make_fake_engine_dir(base / "bundle")
            self.assertEqual(user_dirs.bundled_engine_dir({"POLYSTRATA_ENGINE_DIR": str(eng)}), eng)
            self.assertEqual(user_dirs.bundled_engine_dir({"POLYSTRATA_BUNDLE_ROOT": str(base / "bundle")}), eng)
            self.assertIsNone(user_dirs.bundled_engine_dir({"POLYSTRATA_ENGINE_DIR": str(base / "missing")}))

            # Cross-drive Windows paths must never raise ValueError during deduplication.
            dirs_explicit = user_dirs.config_search_dirs(
                Path(r"C:\PolyStrata\terminal"),
                {"POLYSTRATA_CONFIG_DIR": r"D:\models\config", "LOCALAPPDATA": r"E:\Users\dev\AppData\Local"},
                windows=True,
                home=Path(r"C:\Users\dev"),
            )
            self.assertEqual(dirs_explicit, [Path(r"D:\models\config"), Path(r"C:\PolyStrata\terminal")])
            dirs_default = user_dirs.config_search_dirs(
                Path(r"C:\PolyStrata\terminal"),
                {"LOCALAPPDATA": r"E:\Users\dev\AppData\Local"},
                windows=True,
                home=Path(r"C:\Users\dev"),
            )
            self.assertEqual(
                dirs_default,
                [Path(r"E:\Users\dev\AppData\Local") / "PolyStrata" / "config", Path(r"C:\PolyStrata\terminal")],
            )
            self.assertNotEqual(
                user_dirs.path_dedup_key(r"C:\PolyStrata\config"),
                user_dirs.path_dedup_key(r"D:\PolyStrata\config"),
            )
            self.assertEqual(
                user_dirs.path_dedup_key(r"D:\Models\Foo\..\Bar\\"),
                user_dirs.path_dedup_key(r"d:/models/bar"),
            )


class TestDiscoverDirs(unittest.TestCase):
    def test_priority_mtime_tiebreak_overrides_corrupt_and_readonly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-disc-") as td:
            base = Path(td)
            exe = _make_fake_engine_dir(base) / ("strata-poly.exe" if os.name == "nt" else "strata-poly")
            tok = _make_fake_tokenizer(base / "tok")
            d_explicit = base / "explicit"
            d_persist = base / "persist"
            d_legacy = base / "legacy"
            d_missing = base / "does-not-exist"

            # Same id in explicit, persist, and legacy -> explicit wins.
            _write_model_config(d_explicit, "strata-shared.json", model_id="shared", exe=exe, tok_dir=tok, port=9001)
            _write_model_config(d_persist, "strata-shared.json", model_id="shared", exe=exe, tok_dir=tok, port=9002)
            _write_model_config(d_legacy, "strata-shared.json", model_id="shared", exe=exe, tok_dir=tok, port=9003)

            # Corrupt JSON and shared-settings.json are ignored cleanly.
            (d_explicit / "strata-broken.json").write_text("{not-json", encoding="utf-8")
            (d_explicit / "strata-shared.shared-settings.json").write_text('{"exe": "x", "args": []}', encoding="utf-8")

            # Two configs for same id in persist dir -> newer mtime wins.
            old_p = _write_model_config(d_persist, "strata-dup-old.json", model_id="dup", exe=exe, tok_dir=tok, port=8101)
            new_p = _write_model_config(d_persist, "strata-dup-new.json", model_id="dup", exe=exe, tok_dir=tok, port=8102)
            now = time.time()
            os.utime(old_p, (now - 100, now - 100))
            os.utime(new_p, (now, now))

            # Unique model in legacy dir with merged models.json overrides across dirs.
            _write_model_config(d_legacy, "strata-leg.json", model_id="legacy-only", exe=exe, tok_dir=tok, port=8200)
            (d_explicit / "models.json").write_text(
                json.dumps({"legacy-only": {"notes": "from-explicit", "id": "HACK", "status": "unavailable"}}),
                encoding="utf-8",
            )
            (d_legacy / "models.json").write_text(
                json.dumps({"legacy-only": {"notes": "from-legacy", "display_name": "Legacy Pretty"}}),
                encoding="utf-8",
            )

            # Duplicate directory entries and missing dirs handled cleanly.
            before = registry.discover_dirs([d_explicit, d_persist, d_explicit, d_missing, d_legacy])
            after = registry.discover_dirs([d_explicit, d_persist, d_explicit, d_missing, d_legacy])
            self.assertEqual(before, after)
            self.assertFalse(d_missing.exists())

            by_id = {m["id"]: m for m in before}
            self.assertEqual(sorted(by_id), ["dup", "legacy-only", "shared"])
            self.assertEqual(Path(by_id["shared"]["config"]), d_explicit / "strata-shared.json")
            self.assertEqual(Path(by_id["dup"]["config"]), d_persist / "strata-dup-new.json")
            self.assertEqual(by_id["legacy-only"]["notes"], "from-explicit")
            self.assertEqual(by_id["legacy-only"]["display_name"], "Legacy Pretty")
            self.assertEqual(by_id["legacy-only"]["id"], "legacy-only")
            self.assertEqual(by_id["legacy-only"]["status"], "available")

            # discover(root) remains strictly scoped to root.
            only_legacy = registry.discover(d_legacy)
            self.assertEqual(sorted(m["id"] for m in only_legacy), ["legacy-only", "shared"])


class TestSetupCmdAndBundledReuse(unittest.TestCase):
    def test_help_and_validation_errors(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        rc = setup_cmd.run_setup_cli(["--help"], stdout=out, stderr=err)
        self.assertEqual(rc, 0)
        self.assertIn("polystrata setup", out.getvalue())

        with tempfile.TemporaryDirectory(prefix="ps-setup-val-") as td:
            f = Path(td) / "not-a-dir.gguf"
            f.write_bytes(b"x")
            for bad_argv in (
                ["--gguf-dir", str(Path(td) / "missing")],
                ["--gguf-dir", str(f)],
                ["--host", "0.0.0.0"],
                ["--host", "0.0.0.0", "--api-key", ""],
                ["--host", "0.0.0.0", "--api-key", "none"],
                ["--host", "0.0.0.0", "--api-key", "NONE"],
                ["--port", "0"],
                ["--port", "70000"],
                ["--port", "abc"],
            ):
                err = io.StringIO()
                rc = setup_cmd.run_setup_cli(bad_argv, env={}, stdout=io.StringIO(), stderr=err)
                self.assertEqual(rc, 2, f"{bad_argv}: {err.getvalue()}")

            for bad_env in ({"STRATA_API_KEY": "none"}, {"POLYSTRATA_API_KEY": "None"}):
                err = io.StringIO()
                rc = setup_cmd.run_setup_cli(
                    ["--host", "0.0.0.0"], env=bad_env, stdout=io.StringIO(), stderr=err
                )
                self.assertEqual(rc, 2, f"{bad_env}: {err.getvalue()}")

    def test_env_key_not_on_argv_and_packaged_cwd_forwarding(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-setup-run-") as td:
            base = Path(td)
            gguf_dir = base / "my ggufs"
            gguf_dir.mkdir()
            eng_dir = _make_fake_engine_dir(base / "bundle")
            cfg_dir = base / "user-cfg"
            data_dir = base / "user-data"
            captured: dict = {}

            def fake_runner(cmd, **kw):
                captured["cmd"] = list(cmd)
                captured["kw"] = dict(kw)
                return mock.Mock(returncode=0)

            env = {
                "POLYSTRATA_BUNDLE_ROOT": str(base / "bundle"),
                "POLYSTRATA_CONFIG_DIR": str(cfg_dir),
                "POLYSTRATA_DATA_DIR": str(data_dir),
                "POLYSTRATA_API_KEY": "super-secret-env-key",
            }
            argv = [
                "--family", "qwen4", "--yes",
                "--gguf-dir", str(gguf_dir),
                "--models-dir", str(data_dir / "models"),
                "--no-start",
                "--host", "0.0.0.0",
            ]
            rc = setup_cmd.run_setup_cli(argv, env=env, runner=fake_runner, stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc, 0)
            self.assertTrue(cfg_dir.is_dir())
            self.assertEqual(captured["kw"]["cwd"], str(cfg_dir))
            self.assertEqual(captured["kw"]["env"]["POLYSTRATA_ENGINE_DIR"], str(eng_dir))
            self.assertEqual(captured["kw"]["env"]["POLYSTRATA_CONFIG_DIR"], str(cfg_dir))
            self.assertEqual(captured["kw"]["env"]["POLYSTRATA_DATA_DIR"], str(data_dir))
            self.assertEqual(captured["kw"]["env"]["STRATA_API_KEY"], "super-secret-env-key")
            self.assertNotIn("super-secret-env-key", captured["cmd"])
            self.assertNotIn("--api-key", captured["cmd"])
            self.assertEqual(captured["cmd"][2:], argv)

    def test_setup_py_and_setup_mac_reuse_bundled_engine(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-bundled-") as td:
            base = Path(td)
            eng_dir = _make_fake_engine_dir(base / "bundle", with_vision=True)
            cfg_dir = base / "cfg"
            with mock.patch.dict(os.environ, {"POLYSTRATA_ENGINE_DIR": str(eng_dir), "POLYSTRATA_CONFIG_DIR": str(cfg_dir)}, clear=False):
                self.assertEqual(setup_mod.bundled_poly_dir(), eng_dir.resolve())
                self.assertEqual(setup_mod.home(), cfg_dir)
                if os.name != "nt":
                    self.assertEqual(setup_mac_mod.bundled_engine_dir(), eng_dir.resolve())
                    with mock.patch.object(setup_mac_mod, "metal_cpp", side_effect=AssertionError("must not fetch metal-cpp")), \
                            mock.patch.object(setup_mac_mod.subprocess, "call", side_effect=AssertionError("must not compile")):
                        exe = setup_mac_mod.build_engine(None, poly=True)
                        self.assertEqual(exe, (eng_dir / "strata-poly").resolve())
                        vexe = setup_mac_mod.build_vision(None)
                        self.assertEqual(vexe, (eng_dir / "strata-vision").resolve())

            # Source checkout mode remains ROOT, and POLYSTRATA_DATA_DIR alone overrides only data dir.
            clean_env = {k: v for k, v in os.environ.items() if k not in user_dirs.PACKAGED_ENV_VARS}
            clean_env.pop("POLYSTRATA_DATA_DIR", None)
            with mock.patch.dict(os.environ, clean_env, clear=True):
                self.assertIsNone(setup_mod.bundled_poly_dir())
                self.assertEqual(setup_mod.home(), setup_mod.ROOT)
                custom_data = base / "only-data"
                with mock.patch.dict(os.environ, {"POLYSTRATA_DATA_DIR": str(custom_data)}, clear=False):
                    self.assertFalse(user_dirs.is_packaged_mode())
                    self.assertEqual(setup_mod.home(), setup_mod.ROOT)
                    self.assertEqual(setup_mod._default_data_dir(), custom_data)

    def test_install_qwen4_packaged_mode_reuses_bundle_and_writes_to_config_dir(self) -> None:
        import argparse

        with tempfile.TemporaryDirectory(prefix="ps-q4-pkg-") as td:
            base = Path(td)
            bundle = base / "bundle"
            eng_dir = _make_fake_engine_dir(bundle, with_vision=False)
            cfg_dir = base / "user-cfg"
            data_dir = base / "user-data"
            models_dir = data_dir / "models"
            cfg_dir.mkdir(parents=True)
            data_dir.mkdir(parents=True)
            fam = setup_mod.QWEN4_FAMILIES["qwen4"]
            model = next(iter(fam["models"]))
            tag = fam["tag"] + model
            model_folder = models_dir / tag
            model_folder.mkdir(parents=True)
            shards = [model_folder / fam["file"].format(q=model, i=i) for i in range(1, fam["shards"] + 1)]
            for s in shards:
                _write_synthetic_gguf(s, arch="qwen4exp")
            pack_dir = data_dir / "packs" / tag.lower()
            _make_fake_tokenizer(pack_dir / "tokenizer")

            env_patch = {
                "POLYSTRATA_BUNDLE_ROOT": str(bundle),
                "POLYSTRATA_ENGINE_DIR": str(eng_dir),
                "POLYSTRATA_CONFIG_DIR": str(cfg_dir),
                "POLYSTRATA_DATA_DIR": str(data_dir),
                "POLYSTRATA_MODELS_DIR": str(models_dir),
            }
            args = argparse.Namespace(
                model=model,
                context=8192,
                vision="yes",
                vision_tokens=None,
                kv=None,
                kv_streaming="auto",
                basinkv=False,
                basinkv_qsa=False,
                basinkv_hot_quant=None,
                basinkv_pool_mib=None,
                gguf_dir=str(model_folder),
                models_dir=str(models_dir),
                build=False,
                max_compatibility=False,
                yes=True,
                no_start=True,
                gpu=None,
                layer_split=None,
                host=None,
                api_key=None,
                browser=None,
                parallel=None,
                vram_reserve_mib=None,
                drafter=None,
                dflash2_drafter=None,
                mtp="off",
                no_draft=True,
                warm_start=None,
                _custom_gguf_shards=None,
            )
            gpu = {"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "arch": 89, "driver": "581.57", "count": 1}
            with mock.patch.dict(os.environ, env_patch, clear=False), \
                    mock.patch.object(setup_mod, "pip_install", side_effect=AssertionError("must not pip_install")), \
                    mock.patch.object(setup_mod, "get_poly_prebuilt", side_effect=AssertionError("must not fetch engine")), \
                    mock.patch.object(setup_mod, "build_engine_poly", side_effect=AssertionError("must not build engine")), \
                    mock.patch.object(setup_mod, "get_poly_prebuilt_hip", side_effect=AssertionError("must not fetch hip")), \
                    mock.patch.object(setup_mod, "build_engine_poly_hip", side_effect=AssertionError("must not build hip")), \
                    mock.patch.object(setup_mod, "download", side_effect=AssertionError("must not download")), \
                    mock.patch.object(setup_mod, "verify_sha256"), \
                    mock.patch.object(setup_mod, "check_shards"), \
                    mock.patch.object(setup_mod, "mark_whole_unless_pinned"), \
                    mock.patch.object(setup_mod, "run"), \
                    mock.patch.object(setup_mod, "prepare_expert_profile", return_value=pack_dir / "expert-profile.txt"), \
                    mock.patch("sys.stdout", io.StringIO()):
                rc = setup_mod.install_qwen4(args, "qwen4", gpu, False, 13, [], 32.0, data_dir, [], 8080, None)

            self.assertEqual(rc, 0)
            cfg_path = cfg_dir / f"strata-{tag.lower()}.json"
            self.assertTrue(cfg_path.is_file())
            self.assertFalse((setup_mod.ROOT / f"strata-{tag.lower()}.json").exists())
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(Path(cfg["exe"]).resolve(), (eng_dir / setup_mod.POLY_EXE).resolve())
            self.assertEqual(Path(cfg["cwd"]), cfg_dir)
            self.assertEqual(Path(cfg["log"]).parent, cfg_dir)
            self.assertNotIn("vision", cfg)
            self.assertIn(str(eng_dir.resolve()), cfg["lib_dirs"])

    def test_kept_mark_uses_home_and_run_script_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-marks-rs-") as td:
            base = Path(td)
            cfg_dir = base / "cfg"
            fake_root = base / "fake-root"
            (fake_root / "serve").mkdir(parents=True)
            (fake_root / "serve" / "server.py").write_text(
                "import os, sys\nprint(os.environ.get('STRATA_API_KEY', '<UNSET>'))\n",
                encoding="utf-8",
            )
            cfg_dir.mkdir()
            target = base / "ro.gguf"
            target.write_bytes(b"GGUF")

            with mock.patch.dict(os.environ, {"POLYSTRATA_CONFIG_DIR": str(cfg_dir)}, clear=False):
                self.assertEqual(setup_mod._kept_mark(target).parent, cfg_dir / "marks")
                self.assertEqual(setup_mod._alt_reader_mark(target).parent, cfg_dir / "marks")

                loop_cfg = cfg_dir / "strata-loop.json"
                loop_cfg.write_text('{"host": "127.0.0.1", "port": 8080}', encoding="utf-8")
                loop_script = setup_mod.write_run_script("loop", loop_cfg, 8080, open_browser=False)
                loop_text = loop_script.read_text(encoding="utf-8")
                self.assertNotIn("STRATA_API_KEY", loop_text)
                self.assertNotIn("POLYSTRATA_API_KEY", loop_text)

                net_cfg = cfg_dir / "strata-net.json"
                net_cfg.write_text('{"host": "0.0.0.0", "port": 8080}', encoding="utf-8")
                with mock.patch.object(setup_mod, "ROOT", fake_root):
                    net_script = setup_mod.write_run_script("net", net_cfg, 8080, open_browser=False)
                    with mock.patch.object(setup_mod, "WIN", True):
                        bat_script = setup_mod.write_run_script("netwin", net_cfg, 8080, open_browser=False)

                bat_bytes = bat_script.read_bytes()
                self.assertEqual(bat_bytes.count(b"\n"), bat_bytes.count(b"\r\n"))
                self.assertNotIn("%", setup_mod._ENV_KEY_WRAPPER)
                self.assertNotIn("!", setup_mod._ENV_KEY_WRAPPER)
                self.assertNotIn('"', setup_mod._ENV_KEY_WRAPPER)
                self.assertIn(setup_mod._ENV_KEY_WRAPPER, bat_bytes.decode("utf-8"))

                if os.name != "nt":
                    import subprocess

                    base_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
                    for bad_env in (
                        {},
                        {"STRATA_API_KEY": ""},
                        {"STRATA_API_KEY": "   "},
                        {"STRATA_API_KEY": " none "},
                        {"POLYSTRATA_API_KEY": "   "},
                        {"POLYSTRATA_API_KEY": " none "},
                        {"POLYSTRATA_API_KEY": "none, none"},
                        {"POLYSTRATA_API_KEY": " none ", "STRATA_API_KEY": "real"},
                    ):
                        r_bad = subprocess.run(
                            ["sh", str(net_script)],
                            env={**base_env, **bad_env},
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(r_bad.returncode, 2, f"{bad_env}: {r_bad.stdout} {r_bad.stderr}")

                    r_poly = subprocess.run(
                        ["sh", str(net_script)],
                        env={**base_env, "POLYSTRATA_API_KEY": "secret123"},
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(r_poly.returncode, 0, r_poly.stderr)
                    self.assertEqual(r_poly.stdout.strip(), "secret123")

                    r_prec = subprocess.run(
                        ["sh", str(net_script)],
                        env={**base_env, "POLYSTRATA_API_KEY": "poly-wins", "STRATA_API_KEY": "strata-loses"},
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(r_prec.returncode, 0, r_prec.stderr)
                    self.assertEqual(r_prec.stdout.strip(), "poly-wins")

                # Non-executable strata-poly on POSIX is skipped by bundled_poly_dir().
                if os.name != "nt":
                    nx_eng = base / "nx-eng"
                    nx_eng.mkdir()
                    nx_bin = nx_eng / setup_mod.POLY_EXE
                    nx_bin.write_bytes(b"#!/bin/sh\n")
                    nx_bin.chmod(0o644)
                    with mock.patch.dict(os.environ, {"POLYSTRATA_ENGINE_DIR": str(nx_eng)}, clear=False):
                        self.assertIsNone(setup_mod.bundled_poly_dir())

    def test_settings_path_and_data_dir_env_precedence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-env-prec-") as td:
            base = Path(td)
            cfg_dir = base / "custom-cfg"
            app_settings = base / "app-settings.json"
            stale_data = base / "stale-data"
            env_data = base / "env-data"
            cfg_dir.mkdir()
            stale_data.mkdir()
            (stale_data / "models").mkdir()
            (stale_data / "models" / "keep.gguf").write_bytes(b"GGUF")
            (cfg_dir / "settings.json").write_text(
                json.dumps({"data_dir": str(stale_data)}),
                encoding="utf-8",
            )

            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in (*user_dirs.PACKAGED_ENV_VARS, "STRATA_SETTINGS_FILE", "POLYSTRATA_DATA_DIR")
            }
            with mock.patch.dict(os.environ, {**clean_env, "POLYSTRATA_CONFIG_DIR": str(cfg_dir)}, clear=True):
                self.assertEqual(setup_mod.settings_path(), cfg_dir / "settings.json")
                with mock.patch.dict(os.environ, {"STRATA_SETTINGS_FILE": str(app_settings)}, clear=False):
                    self.assertEqual(setup_mod.settings_path(), app_settings)

                with mock.patch.dict(os.environ, {"POLYSTRATA_DATA_DIR": str(env_data)}, clear=False):
                    in_place, held_ip = setup_mod.data_folder_in_place()
                    self.assertEqual(in_place, env_data)
                    self.assertEqual(held_ip, [])

                    with mock.patch("sys.stdout", io.StringIO()):
                        got, held = setup_mod.data_folder(None, move=False, yes=True)
                    self.assertEqual(got, env_data.resolve())
                    self.assertTrue(env_data.is_dir())
                    self.assertTrue(any(p.resolve() == stale_data.resolve() for p in held))
                    self.assertEqual((stale_data / "models" / "keep.gguf").read_bytes(), b"GGUF")

    def test_bundled_poly_default_family_linux_and_windows(self) -> None:
        import types

        def _make_args(**overrides):
            defaults = dict(
                family=None,
                model=None,
                build=False,
                custom_gguf=None,
                _custom_gguf_shards=None,
            )
            defaults.update(overrides)
            return types.SimpleNamespace(**defaults)

        # Verify _poly_families() excludes OWN_PATH_FAMILIES and HY4_FAMILIES while covering strata-poly families.
        poly_fams = setup_mod._poly_families()
        self.assertIn("qwen4", poly_fams)
        for excluded in (*setup_mod.OWN_PATH_FAMILIES, *setup_mod.HY4_FAMILIES):
            self.assertNotIn(excluded, poly_fams)

        with tempfile.TemporaryDirectory(prefix="ps-bundled-default-fam-") as td:
            base = Path(td)
            poly_only_eng = _make_fake_engine_dir(base / "poly-only", with_vision=False, with_strata=False)
            both_eng = _make_fake_engine_dir(base / "both", with_vision=False, with_strata=True)

            # 1. Packaged strata-poly-only dir with family=None, model=None -> defaults to qwen4 and prints notice.
            a1 = _make_args()
            out1 = io.StringIO()
            with mock.patch.object(setup_mod, "bundled_poly_dir", return_value=poly_only_eng), \
                    mock.patch("sys.stdout", out1):
                applied = setup_mod._apply_bundled_poly_default_family(a1)
            self.assertTrue(applied)
            self.assertEqual(a1.family, "qwen4")
            self.assertIn("defaulting to --family qwen4", out1.getvalue())

            # 2. Explicit model="UD-Q4_K_XL" without --family -> fails with hint listing matching strata-poly families.
            a2 = _make_args(model="UD-Q4_K_XL")
            with mock.patch.object(setup_mod, "bundled_poly_dir", return_value=poly_only_eng), \
                    mock.patch.object(setup_mod, "fail", side_effect=SystemExit(2)) as m_fail:
                with self.assertRaises(SystemExit):
                    setup_mod._apply_bundled_poly_default_family(a2)
            m_fail.assert_called_once()
            msg2, hint2 = m_fail.call_args.args
            self.assertIn("UD-Q4_K_XL", msg2)
            self.assertIn("--family", msg2)
            self.assertIn("qwen4", hint2)
            self.assertIsNone(a2.family)

            # 3. Explicit unknown model without --family -> fails with generic --list-models hint.
            a3 = _make_args(model="NONEXISTENT")
            with mock.patch.object(setup_mod, "bundled_poly_dir", return_value=poly_only_eng), \
                    mock.patch.object(setup_mod, "fail", side_effect=SystemExit(2)) as m_fail3:
                with self.assertRaises(SystemExit):
                    setup_mod._apply_bundled_poly_default_family(a3)
            m_fail3.assert_called_once()
            msg3, hint3 = m_fail3.call_args.args
            self.assertIn("NONEXISTENT", msg3)
            self.assertIn("--list-models", hint3)

            # 4. Non-packaged source checkout (bundled_poly_dir() -> None) -> leaves family=None untouched.
            a4 = _make_args()
            with mock.patch.object(setup_mod, "bundled_poly_dir", return_value=None):
                self.assertFalse(setup_mod._apply_bundled_poly_default_family(a4))
            self.assertIsNone(a4.family)

            # 5. Guard conditions: bundled dir also contains strata/strata.exe, --build, explicit family,
            #    or custom_gguf / _custom_gguf_shards -> leaves family untouched.
            guard_cases = (
                ("has_strata", both_eng, _make_args(), None),
                ("build_flag", poly_only_eng, _make_args(build=True), None),
                ("explicit_family", poly_only_eng, _make_args(family="gemma4"), "gemma4"),
                ("custom_gguf", poly_only_eng, _make_args(custom_gguf="/tmp/m.gguf"), None),
                ("custom_shards", poly_only_eng, _make_args(_custom_gguf_shards=[Path("/tmp/m.gguf")]), None),
            )
            for label, eng_ret, ns, expected_fam in guard_cases:
                with self.subTest(label=label):
                    with mock.patch.object(setup_mod, "bundled_poly_dir", return_value=eng_ret):
                        self.assertFalse(setup_mod._apply_bundled_poly_default_family(ns))
                    self.assertEqual(ns.family, expected_fam)

            # 6. _bundled_poly_will_default(a) checks non-packaged checkouts and --gguf-dir non-poly families.
            with mock.patch.object(setup_mod, "bundled_poly_dir", return_value=None):
                self.assertFalse(setup_mod._bundled_poly_will_default(_make_args()))
            with mock.patch.object(setup_mod, "bundled_poly_dir", return_value=poly_only_eng), \
                    mock.patch.object(setup_mod, "gguf_dir_choices", return_value=[("qwen", "IQ3_S")]):
                self.assertFalse(setup_mod._bundled_poly_will_default(_make_args(gguf_dir=str(base))))
            with mock.patch.object(setup_mod, "bundled_poly_dir", return_value=poly_only_eng), \
                    mock.patch.object(setup_mod, "gguf_dir_choices", return_value=[("gemma4", "UD-Q4_K_XL")]):
                self.assertTrue(setup_mod._bundled_poly_will_default(_make_args(gguf_dir=str(base))))

            # 7. End-to-end setup.main() on simulated 16 GB RAM + 8 GB VRAM packaged Linux/Windows PC
            #    with `--yes --no-start` (no --family, no --model):
            #    Step 1 passes poly=True to cuda_choice, skips Qwen3.8's 32 GB RAM confirm_risk/fail,
            #    and Step 2 defaults to qwen4 and dispatches to install_qwen4().
            fake_gpu = {
                "index": 0,
                "name": "NVIDIA GeForce RTX 4060",
                "vram_gb": 8.0,
                "arch": "89",
                "driver": f"{setup_mod.MIN_DRIVER}.00",
                "uma": False,
            }
            cuda_choice_calls: list[dict] = []

            def _fake_cuda_choice(archs, requested, drv, *, poly=False):
                cuda_choice_calls.append({"archs": archs, "requested": requested, "drv": drv, "poly": poly})
                return 13, ""

            dispatched: list[str] = []

            def _fake_install_qwen4(a, family, *rest):
                dispatched.append(family)
                return 0

            data_dir = base / "data"
            data_dir.mkdir(exist_ok=True)
            out_main = io.StringIO()
            import contextlib

            with contextlib.ExitStack() as stack:
                for cm in (
                    mock.patch.object(sys, "platform", "linux"),
                    mock.patch.object(sys, "argv", ["setup.py", "--yes", "--no-start"]),
                    mock.patch.object(setup_mod, "WIN", False),
                    mock.patch.object(setup_mod, "CONTROL", False),
                    mock.patch.object(setup_mod, "bundled_poly_dir", return_value=poly_only_eng),
                    mock.patch.object(setup_mod, "move_over_old_layout"),
                    mock.patch.object(setup_mod, "installed_configs", return_value=[]),
                    mock.patch.object(setup_mod, "retired_configs", return_value=[]),
                    mock.patch.object(setup_mod, "data_folder_for", return_value=(data_dir, [])),
                    mock.patch.object(setup_mod, "previous_config", return_value=None),
                    mock.patch.object(setup_mod, "load_settings", return_value={}),
                    mock.patch.object(setup_mod, "gpus", return_value=[fake_gpu]),
                    mock.patch.object(setup_mod, "amd_gpus", return_value=[]),
                    mock.patch.object(setup_mod, "gpu_info", return_value=dict(fake_gpu)),
                    mock.patch.object(setup_mod, "cuda_choice", side_effect=_fake_cuda_choice),
                    mock.patch.object(setup_mod, "ram_gb", return_value=16.0),
                    mock.patch.object(setup_mod, "cpu_info", return_value=("Test CPU", True, False)),
                    mock.patch.object(setup_mod, "page_file_gb", return_value=None),
                    mock.patch.object(setup_mod, "is_arm64", return_value=False),
                    mock.patch.object(setup_mod, "pcie_link", return_value=None),
                    mock.patch.object(
                        setup_mod, "confirm_risk", side_effect=AssertionError("must not hit 32 GB RAM gate")
                    ),
                    mock.patch.object(setup_mod, "fail", side_effect=AssertionError("must not fail on 16 GB RAM")),
                    mock.patch.object(setup_mod, "install_qwen4", side_effect=_fake_install_qwen4),
                    mock.patch("sys.stdout", out_main),
                ):
                    stack.enter_context(cm)
                rc_main = setup_mod.main()
            self.assertEqual(rc_main, 0)
            self.assertEqual(len(cuda_choice_calls), 1)
            self.assertTrue(cuda_choice_calls[0]["poly"], cuda_choice_calls)
            self.assertEqual(dispatched, ["qwen4"])
            self.assertIn("defaulting to --family qwen4", out_main.getvalue())


class TestServeCmd(unittest.TestCase):
    def _base_env(self, base: Path, *, with_engine: bool = True, with_vision: bool = True) -> dict[str, str]:
        env = {
            "XDG_CONFIG_HOME": str(base / "xdg-cfg"),
            "XDG_DATA_HOME": str(base / "xdg-data"),
            "XDG_STATE_HOME": str(base / "xdg-state"),
            "LOCALAPPDATA": str(base / "local-appdata"),
            "APPDATA": str(base / "roaming-appdata"),
        }
        if with_engine:
            eng = _make_fake_engine_dir(base / "bundle", with_vision=with_vision)
            env["POLYSTRATA_ENGINE_DIR"] = str(eng)
        return env

    def test_direct_gguf_launch_and_atomic_idempotent_tokenizer_cache(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-serve-ok-") as td:
            base = Path(td)
            env = self._base_env(base)
            gguf = _write_synthetic_gguf(base / "models" / "My Model 测试.gguf", arch="qwen4exp", context_length=65536)
            calls: list[dict] = []

            def fake_runner(cmd, **kw):
                cfg_idx = cmd.index("--config") + 1
                cfg_text = Path(cmd[cfg_idx]).read_text(encoding="utf-8")
                calls.append({"cmd": list(cmd), "cfg": json.loads(cfg_text), "env": dict(kw["env"])})
                return 0

            hw = {"backend": "metal", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": 32.0}
            rc1 = serve_cmd.run_serve_cli(
                [str(gguf), "--port", "8099"],
                env=env,
                runner=fake_runner,
                probe_hw=lambda: hw,
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc1, 0)
            self.assertEqual(len(calls), 1)
            cfg = calls[0]["cfg"]
            self.assertEqual(cfg["arch"], "qwen4exp")
            self.assertIn("--max-context", cfg["args"])
            self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "32768")
            self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8_0")
            self.assertNotIn("api_key", cfg)
            self.assertNotIn("STRATA_API_KEY", calls[0]["env"])
            tok_dir = Path(cfg["tokenizer"])
            self.assertTrue((tok_dir / "vocab.json").is_file())
            self.assertTrue((tok_dir / "merges.txt").is_file())

            # Second run reuses cached tokenizer without re-running extract_tok.
            rc2 = serve_cmd.run_serve_cli(
                [str(gguf), "--port", "8099"],
                env=env,
                runner=fake_runner,
                probe_hw=lambda: hw,
                extract_tok=lambda *_a: (_ for _ in ()).throw(AssertionError("should reuse cached tokenizer")),
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(calls[1]["cfg"]["tokenizer"], str(tok_dir))

            # No leftover temp dirs in serve-cache.
            cache_root = user_dirs.serve_cache_dir(env=env)
            self.assertEqual([p.name for p in cache_root.iterdir() if p.name.startswith(".")], [])

    def test_sharding_unicode_spaces_and_windows_filename_parsing(self) -> None:
        self.assertEqual(
            serve_cmd.parse_shard_filename(r"D:\models\Qwen4 测试-00002-of-00002.gguf"),
            ("Qwen4 测试", 2, 2),
        )
        self.assertEqual(
            serve_cmd.parse_shard_filename("foo/bar-00001-of-00003.gguf"),
            ("bar", 1, 3),
        )
        self.assertIsNone(serve_cmd.parse_shard_filename(r"D:\models\single.gguf"))

        with tempfile.TemporaryDirectory(prefix="ps-serve-shards-") as td:
            base = Path(td)
            folder = base / "模型 文件夹"
            s1 = _write_synthetic_gguf(folder / "DemoModel-00001-of-00002.gguf", split_count=2)
            s2 = _write_synthetic_gguf(folder / "DemoModel-00002-of-00002.gguf", split_count=2)

            # Shard 1, shard 2, and folder all normalize to shard 1.
            self.assertEqual(serve_cmd.normalize_shard_path(s1), (s1, [s1, s2]))
            self.assertEqual(serve_cmd.normalize_shard_path(s2), (s1, [s1, s2]))
            self.assertEqual(serve_cmd.normalize_shard_path(folder), (s1, [s1, s2]))

            # Missing shard names the missing file.
            s2.unlink()
            with self.assertRaises(serve_cmd.ServeError) as ctx:
                serve_cmd.normalize_shard_path(s1)
            self.assertIn("DemoModel-00002-of-00002.gguf", ctx.exception.message)

            # Multi-model folder rejected.
            _write_synthetic_gguf(folder / "OtherModel.gguf")
            with self.assertRaises(serve_cmd.ServeError) as ctx2:
                serve_cmd.normalize_shard_path(folder)
            self.assertIn("multiple models", ctx2.exception.message)

    def test_companion_detection_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-serve-comp-") as td:
            d = Path(td)
            main_g = _write_synthetic_gguf(d / "qwen4-35b-Q4.gguf")
            mm1 = d / "mmproj-qwen4-BF16.gguf"
            mm1.write_bytes(b"mm1")
            dr1 = d / "mtp-qwen4-Q8_0.gguf"
            dr1.write_bytes(b"dr1")

            # Unambiguous auto mmproj + draft when no embedded MTP.
            res = serve_cmd.detect_companions(main_g, [main_g], has_embedded_mtp=False)
            self.assertEqual(res["mmproj"], mm1)
            self.assertEqual(res["draft"], dr1)
            self.assertEqual(res["warnings"], [])

            # Embedded MTP skips sibling draft.
            res_mtp = serve_cmd.detect_companions(main_g, [main_g], has_embedded_mtp=True)
            self.assertIsNone(res_mtp["draft"])

            # --no-draft skips sibling draft; conflicts with --draft.
            res_nodraft = serve_cmd.detect_companions(main_g, [main_g], has_embedded_mtp=False, no_draft=True)
            self.assertIsNone(res_nodraft["draft"])
            with self.assertRaises(serve_cmd.ServeError):
                serve_cmd.detect_companions(main_g, [main_g], has_embedded_mtp=False, draft_override=str(dr1), no_draft=True)

            # Ambiguous mmproj skipped with warning.
            mm2 = d / "mmproj-other-BF16.gguf"
            mm2.write_bytes(b"mm2")
            mm3 = d / "mmproj-third-BF16.gguf"
            mm3.write_bytes(b"mm3")
            # Remove unique stem overlap match by using unrelated names.
            plain_g = _write_synthetic_gguf(d / "alpha.gguf")
            res_amb = serve_cmd.detect_companions(plain_g, [plain_g], has_embedded_mtp=True)
            self.assertIsNone(res_amb["mmproj"])
            self.assertTrue(any("multiple mmproj" in w for w in res_amb["warnings"]))

            # Missing explicit override fails.
            with self.assertRaises(serve_cmd.ServeError):
                serve_cmd.detect_companions(main_g, [main_g], has_embedded_mtp=True, mmproj_override=str(d / "nope.gguf"))

    def test_dflash_gguf_skipped_and_dflash2_safetensors_or_hf_dir_supported(self) -> None:
        hw = {"backend": "metal", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": 32.0, "gpu_count": 1}

        # 1. Unsloth Muse-Glimmer directory layout: picks main model, attaches mmproj, skips dflash GGUF with warning.
        with tempfile.TemporaryDirectory(prefix="ps-serve-muse-") as td:
            base = Path(td)
            env = self._base_env(base, with_engine=True, with_vision=True)
            muse_dir = base / "Muse-Glimmer-1.5-30B"
            main_g = _write_synthetic_gguf(
                muse_dir / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
                arch="muse-glimmer",
                name="Muse-Glimmer-1.5-30B",
            )
            mmproj = _write_synthetic_gguf(
                muse_dir / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
                arch="clip",
                name="mmproj",
                include_tokenizer=False,
            )
            dflash_gguf = _write_synthetic_gguf(
                muse_dir / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
                arch="dflash",
                name="dflash",
                include_tokenizer=False,
            )

            out = io.StringIO()
            err = io.StringIO()
            rc = serve_cmd.run_serve_cli(
                [str(muse_dir), "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out,
                stderr=err,
            )
            self.assertEqual(rc, 0, err.getvalue())
            plan = json.loads(out.getvalue())
            self.assertEqual(plan["shards"], [str(main_g)])
            self.assertEqual(plan["config"]["vision"]["mmproj"], str(mmproj))
            self.assertNotIn("--draft-model", plan["config"]["args"])
            self.assertTrue(
                any(
                    "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" in w and ".safetensors" in w
                    for w in plan["warnings"]
                ),
                plan["warnings"],
            )

            # --no-draft suppresses the skipped GGUF DFlash warning.
            out_nd = io.StringIO()
            rc_nd = serve_cmd.run_serve_cli(
                [str(muse_dir), "--no-draft", "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_nd,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_nd, 0)
            plan_nd = json.loads(out_nd.getvalue())
            self.assertIn("--no-draft", plan_nd["config"]["args"])
            self.assertNotIn("--draft-model", plan_nd["config"]["args"])
            self.assertEqual(plan_nd["warnings"], [])

            # 3. Explicit --draft dflash-*.gguf fails cleanly with exit code 2.
            err_df = io.StringIO()
            rc_df = serve_cmd.run_serve_cli(
                [str(main_g), "--draft", str(dflash_gguf), "--dry-run"],
                env=env,
                probe_hw=lambda: hw,
                stdout=io.StringIO(),
                stderr=err_df,
            )
            self.assertEqual(rc_df, 2)
            self.assertIn(".safetensors", err_df.getvalue())
            self.assertIn("Hugging Face", err_df.getvalue())

            # 4. Explicit --draft /path/to/dflash2-hf/ succeeds; invalid directories fail with exit code 2.
            hf_dir = base / "dflash2-hf"
            hf_dir.mkdir()
            (hf_dir / "config.json").write_text(
                json.dumps({"architectures": ["DFlashDraftModel"], "dflash_config": {"block_size": 8}}),
                encoding="utf-8",
            )
            (hf_dir / "model.safetensors").write_bytes(b"fake-safetensors")
            out_hf = io.StringIO()
            rc_hf = serve_cmd.run_serve_cli(
                [str(main_g), "--draft", str(hf_dir), "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_hf,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_hf, 0)
            plan_hf = json.loads(out_hf.getvalue())
            args_hf = plan_hf["config"]["args"]
            self.assertIn("--draft-model", args_hf)
            self.assertEqual(args_hf[args_hf.index("--draft-model") + 1], str(hf_dir))

            # Invalid dirs: (a) missing model.safetensors, (b) wrong safetensors filename, (c) config lacks dflash_config.
            bad_missing_st = base / "bad-missing-st"
            bad_missing_st.mkdir()
            (bad_missing_st / "config.json").write_text('{"dflash_config": {"block_size": 8}}', encoding="utf-8")

            bad_wrong_name = base / "bad-wrong-name"
            bad_wrong_name.mkdir()
            (bad_wrong_name / "config.json").write_text('{"dflash_config": {"block_size": 8}}', encoding="utf-8")
            (bad_wrong_name / "weights.safetensors").write_bytes(b"fake-st")

            bad_no_df_cfg = base / "bad-no-dflash-cfg"
            bad_no_df_cfg.mkdir()
            (bad_no_df_cfg / "config.json").write_text('{"architectures": ["LlamaForCausalLM"]}', encoding="utf-8")
            (bad_no_df_cfg / "model.safetensors").write_bytes(b"fake-st")

            for bad_dir in (bad_missing_st, bad_wrong_name, bad_no_df_cfg):
                with self.subTest(bad_dir=bad_dir.name):
                    err_bad = io.StringIO()
                    rc_bad = serve_cmd.run_serve_cli(
                        [str(main_g), "--draft", str(bad_dir), "--dry-run"],
                        env=env,
                        probe_hw=lambda: hw,
                        stdout=io.StringIO(),
                        stderr=err_bad,
                    )
                    self.assertEqual(rc_bad, 2)
                    self.assertIn("model.safetensors", err_bad.getvalue())
                    self.assertIn("dflash_config", err_bad.getvalue())

            # 5a-i. Standalone sibling muse-dflash2.safetensors WITHOUT sibling DFlash2 config.json is skipped
            #       with a clear non-blocking warning (would otherwise crash strata-poly on startup).
            st_draft = muse_dir / "muse-dflash2.safetensors"
            st_draft.write_bytes(b"fake-st")
            out_st_nocfg = io.StringIO()
            rc_st_nocfg = serve_cmd.run_serve_cli(
                [str(muse_dir), "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_st_nocfg,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_st_nocfg, 0)
            plan_st_nocfg = json.loads(out_st_nocfg.getvalue())
            self.assertNotIn("--draft-model", plan_st_nocfg["config"]["args"])
            self.assertTrue(
                any("muse-dflash2.safetensors" in w and "dflash_config" in w for w in plan_st_nocfg["warnings"]),
                plan_st_nocfg["warnings"],
            )

            # 5a-ii. With valid sibling config.json containing dflash_config, muse-dflash2.safetensors
            #        auto-attaches cleanly (superseding skipped dflash-*.gguf with zero warning).
            (muse_dir / "config.json").write_text('{"dflash_config": {"block_size": 8}}', encoding="utf-8")
            out_st = io.StringIO()
            rc_st = serve_cmd.run_serve_cli(
                [str(muse_dir), "--dry-run", "--json"],
                env=env,
                probe_hw=lambda: hw,
                stdout=out_st,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_st, 0)
            plan_st = json.loads(out_st.getvalue())
            args_st = plan_st["config"]["args"]
            self.assertIn("--draft-model", args_st)
            self.assertEqual(args_st[args_st.index("--draft-model") + 1], str(st_draft))
            self.assertEqual(plan_st["warnings"], [])

        # 2. Arbitrarily named arch=dflash GGUF excluded from directory mode, skipped by auto-detect,
        #    and rejected with exit code 2 when served directly.
        with tempfile.TemporaryDirectory(prefix="ps-serve-custom-df-") as td:
            base = Path(td)
            env = self._base_env(base, with_engine=True, with_vision=False)
            folder = base / "custom-folder"
            main_g = _write_synthetic_gguf(folder / "Muse.gguf", arch="muse-glimmer", name="Muse")
            custom_df = _write_synthetic_gguf(
                folder / "custom_drafter.gguf",
                arch="dflash",
                name="custom-drafter",
                include_tokenizer=False,
            )
            self.assertEqual(serve_cmd.normalize_shard_path(folder), (main_g, [main_g]))
            comp = serve_cmd.detect_companions(main_g, [main_g], has_embedded_mtp=False)
            self.assertIsNone(comp["draft"])
            self.assertTrue(any("custom_drafter.gguf" in w for w in comp["warnings"]), comp["warnings"])

            err_direct = io.StringIO()
            rc_direct = serve_cmd.run_serve_cli(
                [str(custom_df), "--dry-run"],
                env=env,
                probe_hw=lambda: hw,
                stdout=io.StringIO(),
                stderr=err_direct,
            )
            self.assertEqual(rc_direct, 2)
            self.assertIn("DFlash", err_direct.getvalue())
            self.assertIn(".safetensors", err_direct.getvalue())

        # 5b. Valid MTP and DSpark GGUF drafters continue auto-attaching cleanly (zero regressions).
        with tempfile.TemporaryDirectory(prefix="ps-serve-mtp-dspark-") as td:
            base = Path(td)
            d_mtp = base / "qwen-dir"
            q_main = _write_synthetic_gguf(d_mtp / "qwen36-Q4_K_M.gguf", arch="qwen35moe", name="Qwen3.6")
            q_mtp = _write_synthetic_gguf(d_mtp / "mtp-qwen.gguf", arch="qwen35moe", name="MTP", include_tokenizer=False)
            res_mtp = serve_cmd.detect_companions(q_main, [q_main], has_embedded_mtp=False)
            self.assertEqual(res_mtp["draft"], q_mtp)
            self.assertEqual(res_mtp["warnings"], [])

            d_dsp = base / "inkling-dir"
            i_main = _write_synthetic_gguf(d_dsp / "inkling2-Q4_K_M.gguf", arch="inkling2", name="Inkling 2")
            i_dsp = _write_synthetic_gguf(
                d_dsp / "dspark-inkling.gguf",
                arch="inkling2",
                name="DSpark",
                include_tokenizer=False,
            )
            res_dsp = serve_cmd.detect_companions(i_main, [i_main], has_embedded_mtp=False)
            self.assertEqual(res_dsp["draft"], i_dsp)
            self.assertEqual(res_dsp["warnings"], [])

    def test_invalid_gguf_inputs_and_missing_engine(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-serve-bad-") as td:
            base = Path(td)
            env = self._base_env(base)
            not_gguf = base / "readme.txt"
            not_gguf.write_text("hi", encoding="utf-8")
            trunc = base / "trunc.gguf"
            trunc.write_bytes(b"GGUF\x03")
            mmproj = _write_synthetic_gguf(base / "mmproj-foo.gguf", arch="clip")
            unsup = _write_synthetic_gguf(base / "llama.gguf", arch="llama")
            notok = _write_synthetic_gguf(base / "notok.gguf", arch="qwen4exp", include_tokenizer=False)
            bad_tok_model = base / "bad-tok-model.gguf"
            kvs = [
                _gguf_kv("general.architecture", 8, _gguf_str("qwen4exp")),
                _gguf_kv("tokenizer.ggml.model", 8, _gguf_str("llama")),
                _gguf_kv("tokenizer.ggml.tokens", 9, _gguf_str_array(["a", "b"])),
                _gguf_kv("tokenizer.ggml.merges", 9, _gguf_str_array(["a b"])),
            ]
            bad_tok_model.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs)) + b"".join(kvs))

            cases = [
                (str(base / "missing.gguf"), "not found"),
                (str(not_gguf), ".gguf"),
                (str(trunc), "cannot read GGUF"),
                (str(mmproj), "mmproj"),
                (str(unsup), "unsupported GGUF architecture"),
                (str(notok), "tokenizer metadata"),
                (str(bad_tok_model), "unsupported tokenizer model"),
            ]
            for target, snippet in cases:
                with self.subTest(target=target):
                    err = io.StringIO()
                    rc = serve_cmd.run_serve_cli([target, "--dry-run"], env=env, stdout=io.StringIO(), stderr=err)
                    self.assertEqual(rc, 2)
                    self.assertIn(snippet, err.getvalue())

            # ensure_tokenizer wraps extraction ValueError into ServeError(exit_code=2).
            good_tok = _write_synthetic_gguf(base / "tokwrap.gguf", arch="qwen4exp")
            with self.assertRaises(serve_cmd.ServeError) as ctx_tok:
                serve_cmd.ensure_tokenizer(
                    good_tok,
                    base / "tok-cache",
                    extract_fn=lambda *_a: (_ for _ in ()).throw(ValueError("bad pre-tokenizer")),
                )
            self.assertEqual(ctx_tok.exception.exit_code, 2)
            self.assertIn("bad pre-tokenizer", ctx_tok.exception.message)

            # Missing engine binary -> exit 5 (with PATH cleared so no system binary interferes).
            good = _write_synthetic_gguf(base / "good.gguf", arch="qwen4exp")
            no_eng_env = self._base_env(base, with_engine=False)
            no_eng_env["PATH"] = ""
            err = io.StringIO()
            with mock.patch.object(serve_cmd, "ROOT", base / "empty-term"):
                rc = serve_cmd.run_serve_cli(
                    [str(good), "--dry-run"],
                    env=no_eng_env,
                    terminal_root=base / "empty-term",
                    stdout=io.StringIO(),
                    stderr=err,
                )
            self.assertEqual(rc, 5)
            self.assertIn("strata-poly", err.getvalue())

    def test_security_redline_and_dry_run_redaction(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-serve-sec-") as td:
            base = Path(td)
            env = self._base_env(base)
            gguf = _write_synthetic_gguf(base / "m.gguf", arch="qwen4exp")

            # Non-loopback without key or with explicit "none" (CLI or env) blocked.
            for bad_extra, bad_env in (
                (["--host", "0.0.0.0"], env),
                (["--host", "0.0.0.0", "--api-key", "none"], env),
                (["--host", "0.0.0.0", "--api-key", "NONE"], env),
                (["--host", "0.0.0.0"], {**env, "STRATA_API_KEY": "none"}),
                (["--host", "0.0.0.0"], {**env, "POLYSTRATA_API_KEY": "none"}),
            ):
                err = io.StringIO()
                rc = serve_cmd.run_serve_cli([str(gguf), *bad_extra], env=bad_env, stdout=io.StringIO(), stderr=err)
                self.assertEqual(rc, 2, f"{bad_extra}: {err.getvalue()}")
                self.assertIn("API key", err.getvalue())

            # Empty --api-key rejected.
            err = io.StringIO()
            rc = serve_cmd.run_serve_cli([str(gguf), "--api-key", ""], env=env, stdout=io.StringIO(), stderr=err)
            self.assertEqual(rc, 2)

            # Both positional target and --model rejected.
            err = io.StringIO()
            rc = serve_cmd.run_serve_cli([str(gguf), "--model", "foo"], env=env, stdout=io.StringIO(), stderr=err)
            self.assertEqual(rc, 2)

            # Dry-run JSON redacts api_key (CLI or env) and creates no tokenizer cache.
            secret = "top-secret-key-123"
            out = io.StringIO()
            rc = serve_cmd.run_serve_cli(
                [str(gguf), "--host", "0.0.0.0", "--api-key", secret, "--dry-run", "--json"],
                env={**env, "STRATA_API_KEY": "env-secret-456"},
                probe_hw=lambda: {"backend": "cpu", "ram_gib": 16.0, "ram_avail_gib": 8.0, "vram_gib": None},
                stdout=out,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc, 0)
            self.assertNotIn(secret, out.getvalue())
            self.assertNotIn("env-secret-456", out.getvalue())
            plan = json.loads(out.getvalue())
            self.assertTrue(plan["api_key_configured"])
            self.assertFalse(user_dirs.serve_cache_dir(env=env).exists())

            # Live launch passes STRATA_API_KEY via env, NOT argv or temp config JSON.
            captured: dict = {}

            def fake_runner(cmd, **kw):
                cfg_idx = cmd.index("--config") + 1
                captured["cmd"] = list(cmd)
                captured["cfg_raw"] = Path(cmd[cfg_idx]).read_text(encoding="utf-8")
                captured["env"] = dict(kw["env"])
                return 0

            rc_live = serve_cmd.run_serve_cli(
                [str(gguf), "--host", "0.0.0.0", "--api-key", secret],
                env=env,
                runner=fake_runner,
                probe_hw=lambda: {"backend": "cpu", "ram_gib": 16.0, "ram_avail_gib": 8.0, "vram_gib": None},
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_live, 0)
            self.assertEqual(captured["env"]["STRATA_API_KEY"], secret)
            self.assertNotIn(secret, captured["cmd"])
            self.assertNotIn(secret, captured["cfg_raw"])

    def test_installed_model_mode_and_non_loopback_config_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-serve-inst-") as td:
            base = Path(td)
            env = self._base_env(base)
            exe = Path(env["POLYSTRATA_ENGINE_DIR"]) / ("strata-poly.exe" if os.name == "nt" else "strata-poly")
            tok = _make_fake_tokenizer(base / "tok")
            cfg_dir = base / "cfg"
            env["POLYSTRATA_CONFIG_DIR"] = str(cfg_dir)

            # Zero installed models -> exit 2.
            err = io.StringIO()
            rc = serve_cmd.run_serve_cli([], env=env, terminal_root=base / "empty-term", stdout=io.StringIO(), stderr=err)
            self.assertEqual(rc, 2)
            self.assertIn("polystrata setup", err.getvalue())

            # Non-loopback host in config without api_key or with api_key="none" -> blocked.
            _write_model_config(cfg_dir, "strata-net.json", model_id="net-model", exe=exe, tok_dir=tok, host="0.0.0.0")
            err = io.StringIO()
            rc_blk = serve_cmd.run_serve_cli(["net-model"], env=env, terminal_root=base / "empty-term", stdout=io.StringIO(), stderr=err)
            self.assertEqual(rc_blk, 2)
            self.assertIn("API key", err.getvalue())

            _write_model_config(
                cfg_dir, "strata-none.json", model_id="none-model", exe=exe, tok_dir=tok, host="0.0.0.0", api_key="none"
            )
            for bad_extra, bad_env in (
                ([], env),
                (["--api-key", "none"], env),
                ([], {**env, "STRATA_API_KEY": "none"}),
            ):
                err = io.StringIO()
                rc_none = serve_cmd.run_serve_cli(
                    ["none-model", *bad_extra], env=bad_env, terminal_root=base / "empty-term",
                    stdout=io.StringIO(), stderr=err,
                )
                self.assertEqual(rc_none, 2, f"{bad_extra}: {err.getvalue()}")
                self.assertIn("API key", err.getvalue())

            # Direct-only flags in installed-model mode fail fast instead of being silently ignored.
            for bad_flag in (
                ["--context", "4096"],
                ["--kv", "q8_0"],
                ["--mmproj", str(base / "mm.gguf")],
                ["--draft", str(base / "dr.gguf")],
                ["--no-draft"],
                ["--gpu", "0"],
                ["--gpus", "0,1"],
            ):
                err = io.StringIO()
                rc_flag = serve_cmd.run_serve_cli(
                    ["net-model", "--api-key", "abc-key", *bad_flag],
                    env=env,
                    terminal_root=base / "empty-term",
                    stdout=io.StringIO(),
                    stderr=err,
                )
                self.assertEqual(rc_flag, 2, f"{bad_flag}: {err.getvalue()}")
                self.assertIn(bad_flag[0], err.getvalue())
                self.assertIn("strata-net.json", err.getvalue())

            # Passing --api-key unlocks it via env; dry-run redacts both config and env keys.
            _write_model_config(
                cfg_dir, "strata-sec.json", model_id="sec-model", exe=exe, tok_dir=tok,
                host="0.0.0.0", api_key="cfg-secret-999",
            )
            out = io.StringIO()
            rc_ok = serve_cmd.run_serve_cli(
                ["sec-model", "--dry-run", "--json"],
                env={**env, "STRATA_API_KEY": "env-secret-888"},
                terminal_root=base / "empty-term",
                stdout=out,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_ok, 0)
            self.assertNotIn("cfg-secret-999", out.getvalue())
            self.assertNotIn("env-secret-888", out.getvalue())
            plan = json.loads(out.getvalue())
            self.assertEqual(plan["mode"], "installed-model")
            self.assertTrue(plan["api_key_configured"])

            # Existing directory named after an installed model does NOT shadow the installed model.
            cwd_shadow = base / "shadow-cwd"
            (cwd_shadow / "sec-model").mkdir(parents=True)
            old_cwd = os.getcwd()
            try:
                os.chdir(cwd_shadow)
                out_shadow = io.StringIO()
                rc_shadow = serve_cmd.run_serve_cli(
                    ["sec-model", "--dry-run", "--json"],
                    env=env,
                    terminal_root=base / "empty-term",
                    stdout=out_shadow,
                    stderr=io.StringIO(),
                )
                self.assertEqual(rc_shadow, 0)
                self.assertEqual(json.loads(out_shadow.getvalue())["mode"], "installed-model")
            finally:
                os.chdir(old_cwd)

            # winjob.start_contained OSError is wrapped into ServeError(exit_code=5).
            with mock.patch.object(serve_cmd.winjob, "start_contained", side_effect=OSError("spawn denied")):
                with self.assertRaises(serve_cmd.ServeError) as ctx_sp:
                    serve_cmd._run_foreground(["nope"], child_env={}, cwd=base, runner=None)
                self.assertEqual(ctx_sp.exception.exit_code, 5)

    def test_gpu_selection_top_level_config_and_posix_exec_bit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-serve-gpu-") as td:
            base = Path(td)
            env = self._base_env(base)
            gguf = _write_synthetic_gguf(base / "gpu.gguf", arch="qwen4exp")
            hw2 = {"backend": "cuda", "ram_gib": 64.0, "ram_avail_gib": 48.0, "vram_gib": 48.0, "gpu_count": 2}
            hw1 = {"backend": "cuda", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": 24.0, "gpu_count": 1}
            hw_hip = {"backend": "hip", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": 16.0, "gpu_count": 1}
            hw_metal = {"backend": "metal", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": 32.0, "gpu_count": 1}
            hw_cpu = {"backend": "cpu", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": None, "gpu_count": 0}
            hw_unk = {"backend": "hip", "ram_gib": 32.0, "ram_avail_gib": 24.0, "vram_gib": None, "gpu_count": None}

            # backend key set for cuda/hip/metal and omitted for cpu
            for hw_case, want_backend in (
                (hw2, "cuda"),
                (hw_hip, "hip"),
                (hw_metal, "metal"),
                (hw_cpu, None),
            ):
                out_b = io.StringIO()
                self.assertEqual(
                    serve_cmd.run_serve_cli(
                        [str(gguf), "--dry-run", "--json"],
                        env=env, probe_hw=lambda h=hw_case: h, stdout=out_b, stderr=io.StringIO(),
                    ),
                    0,
                )
                cfg_b = json.loads(out_b.getvalue())["config"]
                self.assertEqual(cfg_b.get("backend"), want_backend)

            # --gpu 1 -> cfg["gpu"] == 1, NOT in cfg["args"]
            out1 = io.StringIO()
            rc1 = serve_cmd.run_serve_cli(
                [str(gguf), "--gpu", "1", "--dry-run", "--json"],
                env=env, probe_hw=lambda: hw2, stdout=out1, stderr=io.StringIO(),
            )
            self.assertEqual(rc1, 0)
            cfg1 = json.loads(out1.getvalue())["config"]
            self.assertEqual(cfg1["gpu"], 1)
            self.assertNotIn("layer_split", cfg1)
            self.assertNotIn("--gpu", cfg1["args"])
            self.assertNotIn("--gpus", cfg1["args"])

            # --gpus 0,2 -> cfg["gpu"] == [0, 2], cfg["layer_split"] == "auto", NOT in cfg["args"]
            out2 = io.StringIO()
            rc2 = serve_cmd.run_serve_cli(
                [str(gguf), "--gpus", "0,2", "--dry-run", "--json"],
                env=env, probe_hw=lambda: hw2, stdout=out2, stderr=io.StringIO(),
            )
            self.assertEqual(rc2, 0)
            cfg2 = json.loads(out2.getvalue())["config"]
            self.assertEqual(cfg2["gpu"], [0, 2])
            self.assertEqual(cfg2["layer_split"], "auto")
            self.assertNotIn("--gpus", cfg2["args"])
            self.assertNotIn("--gpu", cfg2["args"])

            # --gpus 0,0 -> exit 2 (duplicate)
            err_dup = io.StringIO()
            rc_dup = serve_cmd.run_serve_cli(
                [str(gguf), "--gpus", "0,0", "--dry-run"],
                env=env, probe_hw=lambda: hw2, stdout=io.StringIO(), stderr=err_dup,
            )
            self.assertEqual(rc_dup, 2)
            self.assertIn("duplicate", err_dup.getvalue())

            # --gpus all with 2 GPUs -> [0, 1] + auto; with 1 GPU -> 0; with unknown count -> exit 2
            out_all2 = io.StringIO()
            self.assertEqual(
                serve_cmd.run_serve_cli(
                    [str(gguf), "--gpus", "all", "--dry-run", "--json"],
                    env=env, probe_hw=lambda: hw2, stdout=out_all2, stderr=io.StringIO(),
                ),
                0,
            )
            cfg_all2 = json.loads(out_all2.getvalue())["config"]
            self.assertEqual(cfg_all2["gpu"], [0, 1])
            self.assertEqual(cfg_all2["layer_split"], "auto")

            out_all1 = io.StringIO()
            self.assertEqual(
                serve_cmd.run_serve_cli(
                    [str(gguf), "--gpus", "all", "--dry-run", "--json"],
                    env=env, probe_hw=lambda: hw1, stdout=out_all1, stderr=io.StringIO(),
                ),
                0,
            )
            cfg_all1 = json.loads(out_all1.getvalue())["config"]
            self.assertEqual(cfg_all1["gpu"], 0)
            self.assertNotIn("layer_split", cfg_all1)

            err_unk = io.StringIO()
            self.assertEqual(
                serve_cmd.run_serve_cli(
                    [str(gguf), "--gpus", "all", "--dry-run"],
                    env=env, probe_hw=lambda: hw_unk, stdout=io.StringIO(), stderr=err_unk,
                ),
                2,
            )

            # Non-executable strata-poly on POSIX is skipped by find_poly_engine.
            if os.name != "nt":
                nonexec_dir = base / "nonexec-eng"
                nonexec_dir.mkdir()
                bad_bin = nonexec_dir / "strata-poly"
                bad_bin.write_bytes(b"#!/bin/sh\n")
                bad_bin.chmod(0o644)
                with self.assertRaises(serve_cmd.ServeError) as ctx_nx:
                    serve_cmd.find_poly_engine(
                        {"POLYSTRATA_ENGINE_DIR": str(nonexec_dir), "PATH": ""},
                        terminal_root=base / "empty-term",
                    )
                self.assertEqual(ctx_nx.exception.exit_code, 5)

    def test_choose_defaults_across_hardware_tiers(self) -> None:
        info_q4 = {"backend": "qwen4exp", "trained_context": 262144}
        info_short = {"backend": "qwen4exp", "trained_context": 16384}
        info_other = {"backend": "glm5-next", "trained_context": 131072}

        self.assertEqual(
            serve_cmd.choose_defaults(info_q4, {"backend": "metal", "ram_gib": 16.0, "vram_gib": 16.0})["max_context"],
            8192,
        )
        mid = serve_cmd.choose_defaults(info_q4, {"backend": "cuda", "ram_gib": 32.0, "vram_gib": 24.0})
        self.assertEqual(mid["max_context"], 32768)
        self.assertEqual(mid["kv"], "q8_0")
        self.assertTrue(mid["vision_gpu"])

        mid_other = serve_cmd.choose_defaults(info_other, {"backend": "cuda", "ram_gib": 32.0, "vram_gib": 24.0})
        self.assertEqual(mid_other["max_context"], 16384)
        self.assertIsNone(mid_other["kv"])

        hi = serve_cmd.choose_defaults(info_q4, {"backend": "hip", "ram_gib": 64.0, "vram_gib": None})
        self.assertEqual(hi["max_context"], 65536)
        self.assertEqual(hi["kv"], "q8_0")
        self.assertFalse(hi["vision_gpu"])

        cpu = serve_cmd.choose_defaults(info_q4, {"backend": "cpu", "ram_gib": 48.0, "vram_gib": None})
        self.assertEqual(cpu["max_context"], 32768)
        self.assertIsNone(cpu["kv"])

        clamped = serve_cmd.choose_defaults(
            info_short,
            {"backend": "metal", "ram_gib": 64.0, "vram_gib": 64.0},
            context_override=65536,
        )
        self.assertEqual(clamped["max_context"], 16384)
        self.assertTrue(any("clamped" in w for w in clamped["warnings"]))

    def test_discover_runtime_lib_dirs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ps-libdirs-") as td:
            base = Path(td)
            eng_dir = base / "engine"
            rocm_bin = eng_dir / "rocm" / "bin"
            rocm_bin.mkdir(parents=True)
            poly_exe = eng_dir / "strata-poly"
            poly_exe.write_bytes(b"fake")
            (eng_dir / "BUILD.json").write_text(
                json.dumps({"lib_dirs": ["rocm/bin", "rocm/bin"]}),
                encoding="utf-8",
            )

            # HIP keeps engine dir + validated relative BUILD.json["lib_dirs"], deduplicated, ignoring CUDA_PATH.
            cuda_win = base / "cuda-win"
            (cuda_win / "bin").mkdir(parents=True)
            hip_dirs = serve_cmd._discover_runtime_lib_dirs(
                poly_exe, "hip", {"CUDA_PATH": str(cuda_win)}, windows=True, search_paths=[],
            )
            self.assertEqual(hip_dirs, [str(eng_dir), str(rocm_bin)])

            # Windows CUDA discovers site-packages/nvidia/cu13/bin/x86_64/cublas64_13.dll + CUDA_PATH/bin, deduplicated.
            sp = base / "site-packages"
            nv_win13 = sp / "nvidia" / "cu13" / "bin" / "x86_64"
            nv_win13.mkdir(parents=True)
            (nv_win13 / "cublas64_13.dll").write_bytes(b"dll")
            win_dirs = serve_cmd._discover_runtime_lib_dirs(
                poly_exe,
                "cuda",
                {"CUDA_PATH": str(cuda_win)},
                windows=True,
                search_paths=[str(sp), str(sp)],
            )
            self.assertIn(str(eng_dir), win_dirs)
            self.assertIn(str(rocm_bin), win_dirs)
            self.assertIn(str(nv_win13), win_dirs)
            self.assertIn(str(cuda_win / "bin"), win_dirs)
            self.assertEqual(len(win_dirs), len({user_dirs.path_dedup_key(d) for d in win_dirs}))

            # POSIX CUDA discovers CUDA_PATH/lib64 + libcublas.so.12* first when BUILD.json hints CUDA 12.4.
            cuda_posix = base / "cuda-posix"
            (cuda_posix / "lib64").mkdir(parents=True)
            nv_lin12 = sp / "nvidia" / "cublas" / "lib"
            nv_lin13 = sp / "nvidia" / "cu13" / "lib"
            nv_lin12.mkdir(parents=True)
            nv_lin13.mkdir(parents=True)
            (nv_lin12 / "libcublas.so.12").write_bytes(b"so12")
            (nv_lin13 / "libcublas.so.13").write_bytes(b"so13")
            (eng_dir / "BUILD.json").write_text(
                json.dumps({"cuda": "12.4"}),
                encoding="utf-8",
            )
            posix_dirs = serve_cmd._discover_runtime_lib_dirs(
                poly_exe,
                "cuda",
                {"CUDA_PATH": str(cuda_posix)},
                windows=False,
                search_paths=[str(sp)],
            )
            self.assertEqual(posix_dirs[0], str(eng_dir))
            self.assertLess(posix_dirs.index(str(nv_lin12)), posix_dirs.index(str(nv_lin13)))
            self.assertIn(str(cuda_posix / "lib64"), posix_dirs)

            # build_ephemeral_config forwards env to _discover_runtime_lib_dirs.
            gguf = _write_synthetic_gguf(base / "m.gguf", arch="qwen4exp")
            native_cuda = cuda_win if os.name == "nt" else cuda_posix
            native_sub = "bin" if os.name == "nt" else "lib64"
            with mock.patch.object(serve_cmd.sys, "path", [str(sp)]):
                cfg, _ = serve_cmd.build_ephemeral_config(
                    first_shard=gguf,
                    poly_exe=poly_exe,
                    vision_exe=None,
                    tok_dir=base / "tok",
                    cache_dir=base / "cache",
                    info={"arch": "qwen4exp", "display_name": "m"},
                    defaults={"max_context": 8192, "kv": None, "vision_gpu": False},
                    companions={"mmproj": None, "draft": None},
                    port=8080,
                    backend="cuda",
                    env={"CUDA_PATH": str(native_cuda)},
                )
            self.assertIn(str(native_cuda / native_sub), cfg["lib_dirs"])


class TestDispatchAndProbeHints(unittest.TestCase):
    def test_list_models_live_direct_gguf_and_installed(self) -> None:
        from contextlib import redirect_stdout

        # (a) No installed models, live direct-GGUF server returns {"model": None, "name": "qwen4-direct", "loaded": True}.
        buf_a = io.StringIO()
        with mock.patch.object(polystrata, "_installed_models", return_value=[]), \
                mock.patch.object(
                    polystrata.terminal,
                    "api",
                    return_value=(200, {"model": None, "name": "qwen4-direct", "loaded": True}),
                ), \
                redirect_stdout(buf_a):
            rc_a = polystrata.list_models(18891, "")
        self.assertEqual(rc_a, 0)
        self.assertIn("qwen4-direct", buf_a.getvalue())
        self.assertIn("running (direct GGUF)", buf_a.getvalue())
        self.assertIn("port 18891", buf_a.getvalue())

        # (b) No installed models and unreachable server returns 1 with existing hint.
        buf_b = io.StringIO()
        with mock.patch.object(polystrata, "_installed_models", return_value=[]), \
                mock.patch.object(polystrata.terminal, "api", return_value=(0, {})), \
                redirect_stdout(buf_b):
            rc_b = polystrata.list_models(8080, "")
        self.assertEqual(rc_b, 1)
        self.assertIn(
            "no model is installed: run `polystrata setup` or `polystrata serve /path/to/model.gguf`",
            buf_b.getvalue(),
        )

        # (c) Installed model + different live direct-GGUF model prints both and returns 0.
        fake_entry = {
            "id": "installed-m",
            "config": "/tmp/strata-installed-m.json",
            "params_total": None,
            "params_active": None,
            "quantization": "Q4_K_M",
            "backend": "qwen4exp",
            "context": 8192,
            "multimodal": False,
            "mtp": False,
            "ram_gb": None,
            "vram_gb": None,
            "status": "available",
            "problem": None,
        }
        buf_c = io.StringIO()
        with mock.patch.object(polystrata, "_installed_models", return_value=[fake_entry]), \
                mock.patch.object(
                    polystrata.terminal,
                    "api",
                    return_value=(200, {"model": None, "name": "qwen4-direct", "loaded": True}),
                ), \
                redirect_stdout(buf_c):
            rc_c = polystrata.list_models(18892, "")
        self.assertEqual(rc_c, 0)
        self.assertIn("installed-m", buf_c.getvalue())
        self.assertIn("qwen4-direct", buf_c.getvalue())
        self.assertIn("running (direct GGUF)", buf_c.getvalue())
        self.assertIn("port 18892", buf_c.getvalue())

    def test_polystrata_dispatch_setup_and_serve(self) -> None:
        with mock.patch("polystrata_cli.run_setup_cli", return_value=0) as m_setup, \
                mock.patch.object(polystrata, "_notify_update_safe") as m_notify:
            self.assertEqual(polystrata.main(["setup", "--help"]), 0)
            m_setup.assert_called_once_with(["--help"])
            m_notify.assert_not_called()

        with mock.patch("polystrata_cli.run_setup_cli", return_value=0) as m_setup, \
                mock.patch.object(polystrata, "_notify_update_safe") as m_notify:
            self.assertEqual(polystrata.main(["setup", "--check"]), 0)
            m_setup.assert_called_once_with(["--check"])
            m_notify.assert_called_once_with("setup")

        with mock.patch("polystrata_cli.run_serve_cli", return_value=0) as m_serve, \
                mock.patch.object(polystrata, "_notify_update_safe") as m_notify:
            self.assertEqual(polystrata.main(["serve", "--help"]), 0)
            m_serve.assert_called_once_with(["--help"])
            m_notify.assert_not_called()

        with mock.patch("polystrata_cli.run_serve_cli", return_value=0) as m_serve, \
                mock.patch.object(polystrata, "_notify_update_safe") as m_notify:
            self.assertEqual(polystrata.main(["serve", "m.gguf", "--dry-run", "--json"]), 0)
            m_serve.assert_called_once_with(["m.gguf", "--dry-run", "--json"])
            m_notify.assert_called_once_with("serve", as_json=True)

    def test_probe_unreachable_hint(self) -> None:
        with mock.patch.object(probe_mod, "_http_get_json", side_effect=ConnectionError("refused")):
            with self.assertRaises(probe_mod.ProbeError) as ctx:
                probe_mod.probe_server("http://127.0.0.1:18080")
        self.assertIn("polystrata setup", ctx.exception.message)
        self.assertIn("polystrata serve /path/to/model.gguf", ctx.exception.message)


if __name__ == "__main__":
    unittest.main()

"""Tests for start-up RAM hygiene and launcher leftover cleanup."""
from __future__ import annotations

import io
import re
import signal
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from abot_world.iris.utils import memory_hygiene as mh  # noqa: E402


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


class ProcessEnvTests(unittest.TestCase):
    def test_defaults_applied_when_missing(self):
        env = {}
        applied = mh.configure_process_env(env)
        self.assertEqual(env["MALLOC_ARENA_MAX"], "2")
        self.assertEqual(env["TORCHINDUCTOR_COMPILE_THREADS"], "4")
        self.assertEqual(applied, mh.DEFAULT_ENV)

    def test_user_values_are_kept(self):
        env = {"MALLOC_ARENA_MAX": "4", "TORCHINDUCTOR_COMPILE_THREADS": "1"}
        applied = mh.configure_process_env(env)
        self.assertEqual(applied, {})
        self.assertEqual(env, {"MALLOC_ARENA_MAX": "4", "TORCHINDUCTOR_COMPILE_THREADS": "1"})

    def test_blank_value_counts_as_missing(self):
        env = {"MALLOC_ARENA_MAX": " "}
        mh.configure_process_env(env)
        self.assertEqual(env["MALLOC_ARENA_MAX"], "2")

    def test_prepare_process_is_repeatable(self):
        env = {}
        mh.prepare_process(env)
        mh.prepare_process(env)
        self.assertEqual(env["MALLOC_ARENA_MAX"], "2")

    def test_compile_threads_cap_is_small(self):
        self.assertLessEqual(int(mh.DEFAULT_ENV["TORCHINDUCTOR_COMPILE_THREADS"]), 4)


class TrimTests(unittest.TestCase):
    def test_trim_runs_gc_and_malloc_trim(self):
        with patch.object(mh.gc, "collect") as collect, patch.object(mh, "malloc_trim") as trim:
            mh.trim_cpu_memory(cuda=False)
        collect.assert_called_once()
        trim.assert_called_once()

    def test_trim_never_imports_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            mh.trim_cpu_memory(cuda=True)  # must not raise

    @unittest.skipUnless(sys.platform.startswith("linux"), "glibc only")
    def test_malloc_trim_available_on_linux(self):
        self.assertIsNotNone(mh._get_libc())
        mh.malloc_trim()  # returns bool, must not raise

    @unittest.skipUnless(sys.platform.startswith("linux"), "/proc only")
    def test_memory_stats_and_log(self):
        stats = mh.memory_stats()
        self.assertGreater(stats["rss_mib"], 0)
        buf = io.StringIO()
        with redirect_stdout(buf):
            mh.release_stage("unit test stage", cuda=False)
        self.assertRegex(buf.getvalue(), r"\[MEM\] unit test stage: rss=\d+ MiB")


class ExitCleanupTests(unittest.TestCase):
    def setUp(self):
        mh._cleanup_done = False

    def test_run_exit_cleanup_idempotent(self):
        with patch.object(mh, "_shutdown_compile_workers") as stop, patch.object(mh, "trim_cpu_memory"):
            mh.run_exit_cleanup()
            mh.run_exit_cleanup()
        stop.assert_called_once()

    def test_sigterm_becomes_keyboard_interrupt(self):
        handler = mh._make_signal_handler(signal.SIG_DFL)
        with patch.object(mh, "run_exit_cleanup") as cleanup:
            with self.assertRaises(KeyboardInterrupt):
                handler(signal.SIGTERM, None)
        cleanup.assert_called_once()

    def test_previous_python_handler_is_chained(self):
        seen = []
        handler = mh._make_signal_handler(lambda s, f: seen.append(s))
        with patch.object(mh, "run_exit_cleanup"):
            handler(signal.SIGINT, None)
        self.assertEqual(seen, [signal.SIGINT])


class LoaderSourceTests(unittest.TestCase):
    def test_generator_loads_in_bf16(self):
        src = _text("abot_world/iris/utils/wan_wrapper.py")
        self.assertGreaterEqual(src.count('setdefault("torch_dtype", torch.bfloat16)'), 2)

    def test_text_encoder_skeleton_is_built_on_meta(self):
        src = _text("abot_world/iris/utils/wan_wrapper.py")
        self.assertIn("device=torch.device('meta')", src)
        self.assertNotIn("device=torch.device('cpu')\n        ).eval()", src)
        self.assertIn("device='meta').eval()", _text("abot_world/iris/wan/modules/t5.py"))

    def test_stage_trims_present(self):
        src = _text("abot_world/iris/pipeline/causal_inference.py")
        for stage in ("after generator weights load", "after FP8 quantization", "after moving generator to GPU"):
            self.assertIn(stage, src)
        mem = _text("abot_world/iris/utils/memory.py")
        self.assertIn("trim_cpu_memory", mem)

    def test_app_prepares_process_before_heavy_imports(self):
        src = _text("web_client/app.py")
        self.assertLess(src.index("_prepare_process()"), src.index("import gradio"))
        self.assertIn("_install_exit_cleanup()", src)

    def test_session_cleanup_trims(self):
        self.assertIn('log_memory("session cleanup")', _text("web_client/inference.py"))


class LauncherTests(unittest.TestCase):
    def test_compose_sets_memory_env_and_init(self):
        src = _text("portable/docker/docker-compose.yml")
        self.assertRegex(src, r'MALLOC_ARENA_MAX:\s*"2"')
        self.assertRegex(src, r"TORCHINDUCTOR_COMPILE_THREADS:\s*\$\{TORCHINDUCTOR_COMPILE_THREADS:-4\}")
        self.assertRegex(src, r"(?m)^\s*init:\s*true")

    def test_play_clears_leftovers_before_compose_up(self):
        src = _text("portable/tools/play.ps1")
        clear = src.index("Clear-IrisLeftovers $docker)")
        up = src.index("compose -f $Compose -p $inst.Project up -d")
        self.assertLess(clear, up)
        self.assertIn("--remove-orphans", src[up:up + 120])

    def test_stop_uses_compose_down_remove_orphans(self):
        src = _text("portable/tools/stop.ps1")
        self.assertRegex(src, r"compose -f \$Compose -p \$inst\.Project down --remove-orphans")
        self.assertIn("Clear-IrisLeftovers", src)

    def test_leftover_matcher_covers_names_and_image(self):
        src = _text("portable/tools/common.ps1")
        self.assertIn("function Clear-IrisLeftovers", src)
        for needle in ("'abot-iris-'", "'abot-world-iris'", "ancestor=$($script:Image)", r"app\.py"):
            self.assertIn(needle, src)

    def test_shell_launchers_set_env(self):
        for rel in ("web_client/run.sh", "docker/run.sh"):
            src = _text(rel)
            self.assertIn("MALLOC_ARENA_MAX", src, rel)
            self.assertIn("TORCHINDUCTOR_COMPILE_THREADS", src, rel)


if __name__ == "__main__":
    unittest.main()

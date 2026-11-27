"""Tests for the live loading bar, its plain-English stages, and the Stop / Kill controls."""
from __future__ import annotations

import os
import re
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from abot_world.iris.utils import loading_progress as lp  # noqa: E402


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


class FakeClock:
    def __init__(self, t: float = 100.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class StageDefinitionTests(unittest.TestCase):
    def test_stages_cover_every_real_loading_step_in_order(self):
        self.assertEqual(
            lp.STAGE_KEYS,
            ("prepare", "decoder", "generator", "fp8", "to_gpu", "image_encoder", "text_encoder", "finalize"),
        )

    def test_every_stage_has_a_plain_english_title_and_detail(self):
        for stage in lp.STAGES:
            self.assertTrue(stage.title and stage.title[0].isupper(), stage.key)
            # A real explanation (what + why), not a one-word label.
            self.assertGreater(len(stage.detail), 80, stage.key)
            self.assertTrue(stage.detail.endswith("."), stage.key)
            self.assertGreater(stage.weight, 0)
            self.assertGreater(stage.expected_sec, 0)

    def test_explanations_translate_jargon(self):
        by_key = {s.key: s for s in lp.STAGES}
        self.assertIn("graphics card", by_key["prepare"].detail)
        self.assertIn("pictures you see", by_key["decoder"].detail)
        self.assertIn("RAM", by_key["generator"].detail)
        self.assertIn("FP8", by_key["fp8"].title)
        self.assertIn("half the memory", by_key["fp8"].detail)
        self.assertIn("VRAM", by_key["to_gpu"].detail)
        self.assertIn("prompts", by_key["text_encoder"].detail)

    def test_percent_math(self):
        self.assertEqual(lp.stage_start_percent(0), 0.0)
        self.assertAlmostEqual(lp.compute_percent(len(lp.STAGES) - 1, 1.0), 100.0)
        last = -1.0
        for i in range(len(lp.STAGES)):
            for frac in (0.0, 0.25, 0.5, 1.0):
                pct = lp.compute_percent(i, frac)
                self.assertGreaterEqual(pct, last)
                last = pct
        # End of one stage == start of the next.
        for i in range(len(lp.STAGES) - 1):
            self.assertAlmostEqual(lp.compute_percent(i, 1.0), lp.stage_start_percent(i + 1))
        # Out-of-range fractions are clamped.
        self.assertEqual(lp.compute_percent(0, -3), 0.0)
        self.assertAlmostEqual(lp.compute_percent(len(lp.STAGES) - 1, 9), 100.0)

    def test_time_creep_is_smooth_and_capped(self):
        self.assertEqual(lp.time_creep_fraction(0, 5), 0.0)
        a = lp.time_creep_fraction(1, 5)
        b = lp.time_creep_fraction(5, 5)
        c = lp.time_creep_fraction(500, 5)
        self.assertTrue(0 < a < b < c <= 0.9)


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.p = lp.LoadingProgress(clock=self.clock)

    def test_idle_before_start(self):
        snap = self.p.snapshot()
        self.assertEqual(snap["status"], "idle")
        self.assertEqual(snap["percent"], 0.0)

    def test_start_and_stage_progression(self):
        self.p.start()
        snap = self.p.snapshot()
        self.assertEqual(snap["status"], "loading")
        self.assertEqual(snap["stage_index"], 1)
        self.assertEqual(snap["total_stages"], 8)
        self.assertEqual(snap["stage_title"], lp.STAGES[0].title)
        self.assertEqual(snap["detail"], lp.STAGES[0].detail)
        for i, key in enumerate(lp.STAGE_KEYS):
            self.p.begin_stage(key)
            self.clock.advance(1.0)
            snap = self.p.snapshot()
            self.assertEqual(snap["stage_index"], i + 1)
            self.assertEqual(snap["stage_key"], key)
            self.assertGreaterEqual(snap["percent"], round(lp.stage_start_percent(i), 1))
            self.assertLess(snap["percent"], 100.0)

    def test_begin_stage_never_goes_backwards(self):
        self.p.start()
        self.p.begin_stage("fp8")
        self.p.begin_stage("decoder")
        self.assertEqual(self.p.snapshot()["stage_key"], "fp8")

    def test_begin_stage_without_start_starts_loading(self):
        self.p.begin_stage("decoder")
        snap = self.p.snapshot()
        self.assertEqual(snap["status"], "loading")
        self.assertEqual(snap["stage_index"], 2)

    def test_fp8_layer_sub_progress(self):
        self.p.start()
        self.p.begin_stage("fp8", "Format: fp8-per-token")
        fp8 = lp.STAGE_KEYS.index("fp8")
        self.p.sub_progress(340, 685, "layer")
        snap = self.p.snapshot()
        self.assertEqual((snap["sub_done"], snap["sub_total"], snap["sub_label"]), (340, 685, "layer"))
        self.assertAlmostEqual(snap["percent"], round(lp.compute_percent(fp8, 340 / 685), 1), places=1)
        self.p.sub_progress(685, 685, "layer")
        self.assertAlmostEqual(self.p.snapshot()["percent"], round(lp.stage_start_percent(fp8 + 1), 1), places=1)
        # Sub progress resets on the next stage.
        self.p.begin_stage("to_gpu")
        self.assertEqual(self.p.snapshot()["sub_total"], 0)

    def test_time_creep_moves_but_never_finishes_a_stage(self):
        self.p.start()
        self.p.begin_stage("decoder")
        first = self.p.snapshot()["percent"]
        self.clock.advance(3)
        mid = self.p.snapshot()["percent"]
        self.clock.advance(1000)
        late = self.p.snapshot()["percent"]
        self.assertLess(first, mid)
        self.assertLess(mid, late)
        self.assertLess(late, lp.stage_start_percent(2))

    def test_percent_is_monotonic(self):
        self.p.start()
        self.p.begin_stage("generator")
        self.clock.advance(100)  # creeps to ~90% of the stage
        high = self.p.snapshot()["percent"]
        self.p.begin_stage("generator")  # same stage again must not drop the bar
        self.assertGreaterEqual(self.p.snapshot()["percent"], high)

    def test_elapsed_and_ready(self):
        self.p.start()
        self.clock.advance(12.34)
        self.assertAlmostEqual(self.p.snapshot()["elapsed_sec"], 12.3, places=1)
        self.clock.advance(13.66)
        self.p.mark_ready()
        self.clock.advance(50)
        snap = self.p.snapshot()
        self.assertEqual(snap["status"], "ready")
        self.assertEqual(snap["percent"], 100.0)
        self.assertEqual(snap["load_seconds"], 26.0)
        self.assertEqual(snap["elapsed_sec"], 26.0)  # frozen once ready
        self.assertTrue(snap["stage_title"].startswith("Ready"))
        # Late loader calls after ready are ignored.
        self.p.begin_stage("fp8")
        self.assertEqual(self.p.snapshot()["status"], "ready")

    def test_error_is_reported_in_plain_english(self):
        self.p.start()
        self.p.begin_stage("text_encoder")
        self.clock.advance(1)
        before = self.p.snapshot()["percent"]
        self.clock.advance(1)  # no poll in between: the error must still freeze the real position
        self.p.mark_error("FileNotFoundError: models_t5_umt5-xxl-enc-bf16.pth")
        snap = self.p.snapshot()
        self.assertEqual(snap["status"], "error")
        self.assertEqual(snap["stage_title"], lp.ERROR_TITLE)
        self.assertIn("models_t5_umt5", snap["detail"])
        self.assertIn("PLAY.bat", snap["detail"])
        self.assertIn("language reader", snap["detail"])
        self.assertGreater(snap["percent"], before)
        self.assertLess(snap["percent"], lp.stage_start_percent(lp.STAGE_KEYS.index("finalize")))
        self.clock.advance(30)
        self.assertEqual(self.p.snapshot()["percent"], snap["percent"])  # frozen

    def test_error_before_any_poll_keeps_progress(self):
        self.p.start()
        self.p.begin_stage("fp8")
        self.p.sub_progress(340, 685, "layer")
        self.p.mark_error("boom")
        fp8 = lp.STAGE_KEYS.index("fp8")
        self.assertAlmostEqual(self.p.snapshot()["percent"], round(lp.compute_percent(fp8, 340 / 685), 1), places=1)

    def test_css_media_rules_are_not_double_scoped(self):
        css = _text("web_client/theme.css")
        for block in re.findall(r"@media[^{]*\{(.*?)\n\}", css, flags=re.S):
            if "iris-" in block:
                self.assertNotIn(".gradio-container .iris-", block)

    def test_stop_resume_and_kill_states(self):
        self.p.start()
        self.p.mark_stopped()  # ignored while loading
        self.assertEqual(self.p.status, "loading")
        self.p.mark_ready()
        self.p.mark_stopped()
        snap = self.p.snapshot()
        self.assertEqual(snap["status"], "stopped")
        self.assertIn("Awaken your world", snap["detail"])
        self.p.resume()
        self.assertEqual(self.p.status, "ready")
        self.p.mark_killing()
        snap = self.p.snapshot()
        self.assertEqual(snap["status"], "killing")
        self.assertIn("Shutting down Iris and freeing GPU/RAM", snap["detail"])
        self.assertIn("PLAY.bat", snap["detail"])

    def test_unknown_stage_rejected(self):
        with self.assertRaises(KeyError):
            self.p.begin_stage("nope")

    def test_thread_safety(self):
        self.p.start()
        self.p.begin_stage("fp8")
        errors = []

        def writer():
            try:
                for i in range(2000):
                    self.p.sub_progress(i % 686, 685, "layer")
            except Exception as e:  # pragma: no cover
                errors.append(e)

        def reader():
            try:
                for _ in range(2000):
                    s = self.p.snapshot()
                    assert 0 <= s["percent"] <= 100
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=f) for f in (writer, writer, reader, reader)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_iter_with_progress_reports_layers(self):
        fresh = lp.LoadingProgress()
        with patch.object(lp, "tracker", fresh):
            fresh.start()
            fresh.begin_stage("fp8")
            seen = []
            for item in lp.iter_with_progress(range(685), "layer", every=5):
                seen.append(item)
            snap = fresh.snapshot()
        self.assertEqual(len(seen), 685)
        self.assertEqual((snap["sub_done"], snap["sub_total"]), (685, 685))


class LoaderHookTests(unittest.TestCase):
    """Every real loading step reports to the tracker, in the order it actually runs."""

    def _order(self, src: str, needles):
        idx = [src.index(n) for n in needles]
        self.assertEqual(idx, sorted(idx), needles)

    def test_pipeline_constructor_hooks(self):
        src = _text("abot_world/iris/pipeline/causal_inference.py")
        self._order(src, [
            'begin_stage("generator")',
            "self.generator = WanDiffusionWrapper(",
            'begin_stage("fp8"',
            "apply_fp8_quantization(",
            'begin_stage("to_gpu")',
            "self.generator.to(device)",
            'begin_stage("image_encoder")',
            'begin_stage("text_encoder")',
            "self.text_encoder = WanTextEncoder(",
        ])

    def test_builder_and_loader_hooks(self):
        src = _text("abot_world/iris/utils/inference_loader.py")
        self._order(src, ['begin_stage("decoder"', "create_vae_from_config(config)",
                          "CausalInferencePipeline(config", 'begin_stage("finalize"'])
        src = _text("abot_world/iris/interactive_loader.py")
        self._order(src, ['begin_stage("prepare")', "build_pipeline(config, device)", 'begin_stage("finalize")'])

    def test_fp8_quantizer_reports_layers(self):
        src = _text("abot_world/iris/quantizer/quant/ptq.py")
        self.assertEqual(src.count('iter_with_progress(named_modules, "layer"'), 2)

    def test_app_reports_start_ready_and_errors(self):
        src = _text("web_client/app.py")
        src = src[src.index("def _load_pipeline_background"):]
        self._order(src, ["loading_progress.tracker.start()", "get_pipeline(",
                          "loading_progress.tracker.mark_error(", "loading_progress.tracker.mark_ready()"])


class StatusPayloadTests(unittest.TestCase):
    def setUp(self):
        from web_client import loading_progress as wlp
        self.wlp = wlp
        self.clock = FakeClock()
        self.p = lp.LoadingProgress(clock=self.clock)

    def test_loading_payload_polls_fast_and_has_layer_text(self):
        self.p.start()
        self.p.begin_stage("fp8")
        self.p.sub_progress(340, 685, "layer")
        with patch.object(self.wlp, "memory_hint", return_value={"ram_used_mib": 2048, "ram_free_mib": 8192,
                                                                  "vram_used_mib": 6144, "vram_total_mib": 16303}):
            d = self.wlp.status_payload(MagicMock(is_running=False), progress=self.p)
        self.assertEqual(d["poll_ms"], self.wlp.POLL_MS_LOADING)
        self.assertEqual(d["sub_text"], "Layer 340 / 685")
        self.assertIn("Graphics card memory: 6.0 / 15.9 GB", d["memory_text"])
        self.assertIn("Iris RAM: 2.0 GB (free: 8.0 GB)", d["memory_text"])
        for key in ("stage_index", "total_stages", "stage_title", "detail", "percent", "elapsed_sec", "status"):
            self.assertIn(key, d)

    def test_ready_payload_polls_slowly_without_memory(self):
        self.p.start()
        self.p.mark_ready()
        d = self.wlp.status_payload(MagicMock(is_running=False), progress=self.p)
        self.assertEqual(d["status"], "ready")
        self.assertEqual(d["poll_ms"], self.wlp.POLL_MS_IDLE)
        self.assertEqual(d["memory_text"], "")

    def test_awaken_after_stop_returns_to_ready_badge(self):
        self.p.start()
        self.p.mark_ready()
        self.p.mark_stopped()
        d = self.wlp.status_payload(MagicMock(is_running=True), progress=self.p)
        self.assertEqual(d["status"], "ready")
        self.assertTrue(d["generating"])

    def test_memory_hint_is_cheap_and_safe(self):
        mem = self.wlp.memory_hint()
        self.assertIsInstance(mem, dict)
        self.assertEqual(self.wlp.format_memory_hint({}), "")


class StopTests(unittest.TestCase):
    def test_stop_stops_generation_keeps_model_and_tidies_memory(self):
        from web_client import inference as inf
        from web_client.state import state

        saved = (state.model_ready, state.is_running, state.is_stopping)
        fresh = lp.LoadingProgress()
        fresh.start()
        fresh.mark_ready()
        try:
            state.model_ready = True
            state.is_running = True
            with patch.object(inf, "loading_tracker", fresh), \
                    patch.object(inf.threading, "Thread") as thread_cls:
                out = inf.on_stop()
            self.assertFalse(state.is_running)
            self.assertTrue(state.model_ready)  # model stays loaded
            self.assertEqual(fresh.status, "stopped")
            thread_cls.assert_called_once()
            self.assertIs(thread_cls.call_args.kwargs["target"], inf._release_memory_after_stop)
            thread_cls.return_value.start.assert_called_once()
            self.assertIn("Awaken your world", out[1])
            self.assertEqual(len(out), 6)
        finally:
            state.model_ready, state.is_running, state.is_stopping = saved

    def test_release_after_stop_trims_memory(self):
        from web_client import inference as inf
        from web_client.state import state

        saved = (state.is_running, state.is_stopping)
        try:
            state.is_running = False
            state.is_stopping = False
            with patch.object(inf, "trim_cpu_memory") as trim, patch.object(inf, "log_memory"):
                inf._release_memory_after_stop(timeout=1)
            trim.assert_called_once_with(cuda=True)
        finally:
            state.is_running, state.is_stopping = saved


class KillTests(unittest.TestCase):
    def setUp(self):
        from web_client import loading_progress as wlp
        self.wlp = wlp
        wlp._reset_kill_for_tests()

    def tearDown(self):
        self.wlp._reset_kill_for_tests()
        lp.tracker.reset()

    def test_kill_marks_killing_then_exits_after_delay(self):
        exited = threading.Event()
        calls = []
        state = MagicMock(is_running=True)

        def fake_exit(code):
            calls.append(("exit", code))
            exited.set()

        t0 = time.monotonic()
        self.assertTrue(self.wlp.schedule_kill(state, delay=0.05, exit_fn=fake_exit,
                                               cleanup_fn=lambda: calls.append(("cleanup",))))
        self.assertEqual(lp.tracker.status, "killing")
        self.assertFalse(state.is_running)
        self.assertFalse(exited.is_set())  # response gets a head start
        self.assertTrue(exited.wait(2))
        self.assertGreaterEqual(time.monotonic() - t0, 0.05)
        self.assertEqual(calls, [("cleanup",), ("exit", 0)])
        # A second click does not schedule a second exit.
        self.assertFalse(self.wlp.schedule_kill(state, delay=0, exit_fn=fake_exit))

    def test_default_delay_is_short(self):
        self.assertAlmostEqual(self.wlp.KILL_EXIT_DELAY_SEC, 0.4)

    def test_container_stays_stopped_after_kill(self):
        compose = _text("portable/docker/docker-compose.yml")
        self.assertNotRegex(compose, r"(?m)^\s*restart\s*:\s*(always|unless-stopped|on-failure)")

    def test_http_routes(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import web_client.app as app_mod

        api = FastAPI()
        app_mod.install_loading_routes(api)
        client = TestClient(api)
        r = client.get(self.wlp.STATUS_ROUTE)
        self.assertEqual(r.status_code, 200)
        self.assertIn("status", r.json())
        self.assertEqual(r.headers.get("cache-control"), "no-store")
        with patch.object(app_mod.loading_progress, "schedule_kill", return_value=True) as kill:
            r = client.post(self.wlp.KILL_ROUTE)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["kill_scheduled"])
        kill.assert_called_once()
        self.assertEqual(client.get(self.wlp.KILL_ROUTE).status_code, 405)  # GET never kills


class LayoutTests(unittest.TestCase):
    def test_source_order_title_then_bar_then_video(self):
        src = _text("web_client/app.py")
        header = src.index("# ABot-World - Real-time Interactive World Model")
        panel = src.index("loading_progress.LOADING_PANEL_HTML")
        video = src.index('elem_id="iris-viewport-wrap"')
        self.assertLess(header, panel)
        self.assertLess(panel, video)

    def test_rendered_layout(self):
        import web_client.app as app_mod

        cfg = app_mod.demo.config
        comps = {c["id"]: c for c in cfg["components"]}

        def props(cid):
            return comps[cid].get("props", {})

        order = []
        parents = {}

        def walk(node, parent=None):
            order.append(node["id"])
            parents[node["id"]] = parent
            for child in node.get("children", []) or []:
                walk(child, node["id"])

        walk(cfg["layout"])
        by_elem = {props(cid).get("elem_id"): cid for cid in order if cid in comps and props(cid).get("elem_id")}
        header = next(cid for cid in order if cid in comps and "fe-header" in (props(cid).get("elem_classes") or []))
        panel = by_elem["iris-loading-panel-wrap"]
        viewport = by_elem["iris-viewport-wrap"]
        side = by_elem["iris-side-controls"]
        # Bar sits between the title and the video window, with nothing visible in between.
        self.assertLess(order.index(header), order.index(panel))
        self.assertLess(order.index(panel), order.index(viewport))
        between = order[order.index(panel) + 1:order.index(viewport)]
        for cid in between:
            if cid in comps:
                self.assertIn(props(cid).get("visible", True), (True, "hidden", False))
                self.assertNotEqual(comps[cid].get("type"), "html")
        self.assertIn('id="iris-loading-panel"', props(panel)["value"])
        # Stop / Kill strip lives inside the video stage (positioned to its right by CSS).
        p = parents[side]
        while p is not None and p != viewport:
            p = parents[p]
        self.assertEqual(p, viewport)
        self.assertEqual(parents[by_elem["iris-stop-btn"]], side)
        self.assertEqual(parents[by_elem["iris-kill-btn"]], side)
        self.assertEqual(props(by_elem["iris-stop-btn"])["value"], "Stop")
        self.assertEqual(props(by_elem["iris-kill-btn"])["value"], "Kill")

    def test_css_places_strip_right_of_video_and_clear_of_fullscreen_button(self):
        css = _text("web_client/theme.css")
        block = css[css.index(".gradio-container .iris-side-controls {"):]
        block = block[:block.index("}")]
        self.assertIn("position: absolute", block)
        self.assertIn("left: calc(100% + 14px)", block)
        fs = css[css.index("#iris-viewport-wrap:fullscreen .iris-side-controls"):]
        fs = fs[:fs.index("}")]
        self.assertIn("top: 62px", fs)  # below the 10px-top fullscreen button
        for cls in (".iris-loading-panel.is-ready", ".iris-loading-panel.is-stopped",
                    ".iris-loading-panel.is-killing", ".iris-loading-panel.is-error", ".iris-load-fill"):
            self.assertIn(cls, css)

    def test_js_polls_and_kills(self):
        js = _text("web_client/key_handler.js")
        for needle in ("/iris/loading-status", "/iris/kill", "method: 'POST'", "window.irisKill",
                       "window.confirm(", "Shutting down Iris and freeing GPU/RAM", "PLAY.bat",
                       "d.poll_ms", "#iris-side-controls"):
            self.assertIn(needle, js, needle)
        from web_client import loading_progress as wlp
        self.assertEqual(wlp.POLL_MS_LOADING, 400)

    def test_panel_html_lists_every_stage(self):
        from web_client import loading_progress as wlp
        for i, stage in enumerate(lp.STAGES, 1):
            self.assertIn(f'data-stage="{stage.key}"', wlp.LOADING_PANEL_HTML)
            self.assertIn(f"{i}. {stage.title}", wlp.LOADING_PANEL_HTML)
        for el in ("iris-load-fill", "iris-load-detail", "iris-load-pct", "iris-load-mem", "iris-load-elapsed"):
            self.assertIn(f'id="{el}"', wlp.LOADING_PANEL_HTML)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Live Prompt Switch (local_prompt / EventAlign channel)."""
from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web_client.custom_actions import CustomActionRunner
from web_client.live_event import (
    DEFAULT_LIVE_EVENT_BLOCKS,
    LiveEventRunner,
    resolve_block_local_prompt,
    select_local_caption,
)
from web_client.live_world import (
    GLOBAL_PROMPT_MAX_TOKENS,
    LiveWorldPrompt,
    compose_global_prompt,
    estimate_tokens,
    strip_atmosphere_cues,
)


SCENE = "A third-person view of a character walking along a sunny road."
CAR = "Drop me a red car."
POTATO = "A giant potato appears ahead"
GET_IN = "Get in the red car."
BODY = "The character is walking forward."
CUSTOM_PROMPT = "The character performs a spinning sword slash."


class FakeSkill:
    def __init__(self):
        self._prompt = ""
        self._remaining = 0

    def request(self, prompt: str, blocks: int = 4) -> bool:
        if self._remaining:
            return False
        self._prompt = prompt
        self._remaining = blocks
        return True

    def caption(self, *, interrupt: bool = False) -> str:
        if interrupt:
            self._remaining = 0
            self._prompt = ""
        return self._prompt if self._remaining else ""

    def advance(self) -> None:
        self._remaining = max(0, self._remaining - 1)
        if self._remaining == 0:
            self._prompt = ""


class FakePipeline:
    """Mirrors CausalInferencePipeline.set_prompt_embeddings cache invalidation."""

    def __init__(self):
        self.calls = []
        self.conditional_dict = {}
        self.crossattn_cache = [
            {"is_init": True, "k": object(), "v": object()},
            {"is_init": True, "k": object(), "v": object()},
        ]
        self.device = "cpu"
        self.torch_dtype = None

    def set_prompt_embeddings(self, embedding, device=None):
        if self.conditional_dict is None:
            self.conditional_dict = {}
        self.conditional_dict["prompt_embeds"] = embedding
        if self.crossattn_cache is not None:
            for cache in self.crossattn_cache:
                cache["is_init"] = False

    def set_condition_text(self, global_prompt, local_prompt="", device=None):
        self.calls.append((global_prompt, local_prompt))
        self.set_prompt_embeddings(("emb", global_prompt, local_prompt), device)


def _custom_runner(prompt=CUSTOM_PROMPT, mode="tap", duration=3, action_id="spin"):
    runner = CustomActionRunner([{
        "id": action_id,
        "name": "Spin",
        "mode": mode,
        "key": "E",
        "duration_blocks": duration,
        "prompt_text": prompt,
    }])
    return runner


def _resolve(live, custom=None, skill=None, *, held=(), tapped=(), held_custom=(),
             tapped_custom=(), body=BODY):
    custom = custom or CustomActionRunner([])
    return resolve_block_local_prompt(
        live, custom, skill,
        held=held, tapped=tapped, held_custom=held_custom,
        tapped_custom=tapped_custom, body_caption=body,
    )


class LiveEventRunnerTest(unittest.TestCase):
    def test_trigger_and_auto_expiry_return_to_idle(self):
        runner = LiveEventRunner()
        buf = io.StringIO()
        with redirect_stdout(buf):
            status = runner.trigger(CAR)
            self.assertEqual(status, f"Active event: {CAR}")
            self.assertEqual(runner.remaining(), DEFAULT_LIVE_EVENT_BLOCKS)
            for _ in range(DEFAULT_LIVE_EVENT_BLOCKS):
                self.assertEqual(runner.step(), CAR)
                runner.advance()
            self.assertEqual(runner.step(), "")
            self.assertEqual(runner.status(), "")
        self.assertIn(">>> live_event start: Drop me a red car.", buf.getvalue())
        self.assertIn(">>> live_event cleared", buf.getvalue())

    def test_blank_trigger_is_a_noop(self):
        runner = LiveEventRunner()
        runner.trigger(CAR)
        self.assertEqual(runner.trigger("   "), f"Active event: {CAR}")
        self.assertEqual(runner.step(), CAR)

    def test_replace_is_immediate(self):
        runner = LiveEventRunner()
        runner.trigger(CAR, blocks=8)
        runner.advance()
        runner.advance()
        self.assertEqual(runner.remaining(), 6)
        runner.trigger(GET_IN, blocks=8)
        self.assertEqual(runner.step(), GET_IN)
        self.assertEqual(runner.remaining(), 8)

    def test_clear_is_immediate(self):
        runner = LiveEventRunner()
        runner.trigger(POTATO)
        buf = io.StringIO()
        with redirect_stdout(buf):
            status = runner.clear()
        self.assertEqual(status, "")
        self.assertEqual(runner.step(), "")
        self.assertIn(">>> live_event cleared", buf.getvalue())
        self.assertEqual(runner.clear(), "")  # idle clear is silent and safe

    def test_hold_pins_until_cleared_or_unheld(self):
        runner = LiveEventRunner()
        runner.trigger(CAR, hold=True)
        self.assertTrue(runner.is_held())
        for _ in range(20):
            self.assertEqual(runner.step(), CAR)
            runner.advance()
        self.assertEqual(runner.status(), f"Active event: {CAR} (held)")
        runner.set_hold(False)
        self.assertFalse(runner.is_held())
        self.assertEqual(runner.remaining(), DEFAULT_LIVE_EVENT_BLOCKS)
        for _ in range(DEFAULT_LIVE_EVENT_BLOCKS):
            self.assertEqual(runner.step(), CAR)
            runner.advance()
        self.assertEqual(runner.step(), "")


class PriorityAndMovementTest(unittest.TestCase):
    def test_live_event_beats_body_caption_and_leaves_room_for_walk(self):
        live = LiveEventRunner()
        live.trigger(CAR)
        local, _, live_caption, _, custom_caption = _resolve(
            live, held=("W",), tapped=(), body=BODY,
        )
        self.assertEqual(live_caption, CAR)
        self.assertEqual(local, CAR)
        self.assertEqual(custom_caption, "")

    def test_held_wasd_ijkl_does_not_cancel_live_event(self):
        live = LiveEventRunner()
        live.trigger(CAR, blocks=8)
        for keys in (("W",), ("A",), ("S",), ("D",), ("I",), ("J",), ("K",), ("L",),
                     ("W", "I"), ("Space",), ("Shift",)):
            local, *_ = _resolve(live, held=keys, tapped=(), body=BODY)
            self.assertEqual(local, CAR, keys)
        # A freshly tapped body action (Space / W) also must not clear it.
        local, *_ = _resolve(live, held=("W",), tapped=("W", "Space"), body=BODY)
        self.assertEqual(local, CAR)
        self.assertEqual(live.step(), CAR)

    def test_replacing_live_event_wins_immediately_in_resolver(self):
        live = LiveEventRunner()
        live.trigger(CAR)
        local, *_ = _resolve(live, held=("W",), body=BODY)
        self.assertEqual(local, CAR)
        live.trigger(GET_IN)
        local, *_ = _resolve(live, held=("W",), body=BODY)
        self.assertEqual(local, GET_IN)

    def test_clear_and_expiry_return_to_body_captions(self):
        live = LiveEventRunner()
        live.trigger(POTATO, blocks=2)
        self.assertEqual(_resolve(live, body=BODY)[0], POTATO)
        live.advance()
        self.assertEqual(_resolve(live, body=BODY)[0], POTATO)
        live.advance()
        self.assertEqual(_resolve(live, held=("W",), body=BODY)[0], BODY)
        live.trigger(CAR, blocks=3)
        live.clear()
        self.assertEqual(_resolve(live, body=BODY)[0], BODY)

    def test_custom_move_tap_replaces_live_event(self):
        live = LiveEventRunner()
        custom = _custom_runner()
        live.trigger(CAR)
        local, is_tap, live_caption, _, custom_caption = _resolve(
            live, custom, tapped_custom=("spin",), body=BODY,
        )
        self.assertEqual(live_caption, "")
        self.assertEqual(custom_caption, CUSTOM_PROMPT)
        self.assertEqual(local, CUSTOM_PROMPT)
        self.assertTrue(is_tap)
        self.assertEqual(live.step(), "")

    def test_live_event_overrides_held_custom_until_it_expires(self):
        live = LiveEventRunner()
        custom = _custom_runner(mode="hold")
        # Hold is already down, then the user types a live event.
        live.trigger(CAR, blocks=2)
        local, *_ = _resolve(live, custom, held_custom=("spin",), body=BODY)
        self.assertEqual(local, CAR)
        live.advance()
        live.advance()
        local, *_ = _resolve(live, custom, held_custom=("spin",), body=BODY)
        self.assertEqual(local, CUSTOM_PROMPT)

    def test_select_local_caption_order_and_back_compat(self):
        self.assertEqual(select_local_caption("", "", BODY), BODY)
        self.assertEqual(select_local_caption("", "skill", BODY), "skill")
        self.assertEqual(select_local_caption(CAR, "custom", "skill", BODY), CAR)
        # Original 3-arg call (custom, skill, body) still works.
        self.assertEqual(select_local_caption("custom", "skill", BODY), "custom")


class PipelineConditionTest(unittest.TestCase):
    def test_set_condition_text_uses_live_local_and_leaves_shared_prompt(self):
        from web_client.state import state

        previous = state.shared_prompt
        state.shared_prompt = SCENE
        live = LiveEventRunner()
        pipe = FakePipeline()
        live.trigger(CAR)
        local, *_ = _resolve(live, held=("W",), body=BODY)
        pipe.set_condition_text(state.shared_prompt, local, device="cpu")
        try:
            self.assertEqual(state.shared_prompt, SCENE)
            self.assertEqual(pipe.calls, [(SCENE, CAR)])
            self.assertTrue(all(cache["is_init"] is False for cache in pipe.crossattn_cache))
        finally:
            state.shared_prompt = previous

    def test_real_set_prompt_embeddings_invalidates_crossattn_cache(self):
        torch = __import__("torch")
        from abot_world.iris.pipeline.causal_inference import CausalInferencePipeline

        class Dummy:
            device = "cpu"
            torch_dtype = torch.bfloat16
            conditional_dict = {}
            crossattn_cache = [{"is_init": True}, {"is_init": True}]

        pipe = Dummy()
        embedding = torch.zeros(1, 512, 4, dtype=torch.bfloat16)
        CausalInferencePipeline.set_prompt_embeddings(pipe, embedding, device="cpu")
        self.assertTrue(all(cache["is_init"] is False for cache in pipe.crossattn_cache))
        embeds = pipe.conditional_dict["prompt_embeds"]
        self.assertEqual(tuple(embeds.shape), (1, 512, 4))

    def test_real_set_condition_text_invalidates_cache_and_keeps_global(self):
        torch = __import__("torch")
        from abot_world.iris.pipeline.causal_inference import CausalInferencePipeline

        class FakeText:
            def __init__(self):
                self.global_prompt = SCENE
                self.calls = []

            def encode_local(self, local_prompt):
                self.calls.append(("local", local_prompt))
                return torch.zeros(1, 512, 4, dtype=torch.bfloat16)

            def prepare(self, global_prompt, local_prompts):
                self.calls.append(("prepare", global_prompt, list(local_prompts)))
                return {p: torch.zeros(1, 512, 4, dtype=torch.bfloat16) for p in local_prompts}

        class Dummy:
            device = "cpu"
            torch_dtype = torch.bfloat16
            conditional_dict = {}
            crossattn_cache = [{"is_init": True}, {"is_init": True}]
            text_encoder = object()
            set_prompt_embeddings = CausalInferencePipeline.set_prompt_embeddings

        pipe = Dummy()
        pipe._inference_text = FakeText()
        CausalInferencePipeline.set_condition_text(pipe, SCENE, CAR, device="cpu")
        self.assertEqual(pipe._inference_text.calls, [("local", CAR)])
        self.assertTrue(all(cache["is_init"] is False for cache in pipe.crossattn_cache))
        self.assertEqual(pipe._inference_text.global_prompt, SCENE)


class SessionClearTest(unittest.TestCase):
    def test_reshape_and_seal_and_start_clear_live_event(self):
        import inspect
        from web_client import inference as inf
        from web_client.state import state

        src = inspect.getsource(inf.update_state)
        self.assertIn("live_event.clear()", src)
        self.assertIn("live_world.set_baseline", src)
        src = inspect.getsource(inf.on_stop)
        self.assertIn("live_event.clear()", src)
        self.assertIn("live_world.discard_overlay()", src)
        src = inspect.getsource(inf.start_stream)
        self.assertIn("live_event.clear()", src)
        self.assertIn("live_world.set_baseline", src)

        previous = state.shared_prompt
        state.shared_prompt = SCENE
        state.live_event.trigger(CAR)
        self.assertEqual(state.live_event.step(), CAR)
        try:
            with patch.object(inf, "gr") as gr:
                gr.update.return_value = "btn"
                inf.update_state("A quiet forest path.")
            self.assertEqual(state.live_event.step(), "")
            self.assertEqual(state.shared_prompt, "A quiet forest path.")
            self.assertEqual(state.live_world.baseline(), "A quiet forest path.")
            self.assertEqual(state.live_world.overlay(), "")

            state.live_event.trigger(POTATO)
            self.assertEqual(state.live_event.step(), POTATO)
            with patch.object(inf, "gr") as gr:
                gr.update.return_value = "x"
                inf.on_stop()
            self.assertEqual(state.live_event.step(), "")
        finally:
            state.shared_prompt = previous
            state.is_running = False
            state.is_stopping = False
            state.waiting_for_new_frames = False
            state.live_event.clear()
            state.live_world.set_baseline(previous, clear_overlay=True)

    def test_example_skill_request_clears_live_event(self):
        import inspect
        from web_client.inference import on_example_skill

        self.assertIn("live_event.clear()", inspect.getsource(on_example_skill))

    def test_worker_uses_resolver_and_does_not_interrupt_live_on_movement(self):
        import inspect
        from web_client import inference as inf

        src = inspect.getsource(inf._inference_worker)
        self.assertIn("resolve_block_local_prompt", src)
        self.assertIn("live_event.advance", src)
        # Movement must not be passed as an interrupt to the live runner.
        self.assertNotIn("live_event.caption", src)
        self.assertIn("set_condition_text(sp, local", src)


class FrontendContractTest(unittest.TestCase):
    def test_ui_and_keyboard_wiring_are_present(self):
        app = (ROOT / "web_client" / "app.py").read_text(encoding="utf-8")
        js = (ROOT / "web_client" / "key_handler.js").read_text(encoding="utf-8")
        css = (ROOT / "web_client" / "theme.css").read_text(encoding="utf-8")
        for needle in (
            'elem_id="live-event-input"',
            'elem_id="live-event-send-btn"',
            'elem_id="live-event-clear-btn"',
            "Character action (local prompt)",
            "iris-viewport-wrap",
            "iris-fullscreen-btn",
            "on_live_event_submit",
            "live_event_input.submit",
            'elem_id="live-world-input"',
            'elem_id="live-world-apply-btn"',
            'elem_id="live-world-reset-btn"',
            "Global world (weather, fog, lighting, time of day, scenery - updates live, no reset)",
            "on_live_world_apply",
            "on_live_world_reset",
            "live_world_input.submit",
            "Apply live",
        ):
            self.assertIn(needle, app, needle)
        for needle in (
            "live-event-input",
            "live-world-input",
            "iris-fullscreen-btn",
            "requestFullscreen",
            "exitFullscreen",
            "iris-fullscreen",
            "fullscreenchange",
            "#live-event-input, #live-world-input",
        ):
            self.assertIn(needle, js, needle)
        # Enter in the live box blurs so WASD can resume; Escape is not swallowed.
        self.assertIn("blur()", js)
        self.assertIn("e.key !== 'Escape'", js or True)
        self.assertIn("iris-fullscreen", css)
        self.assertIn("live-event-input", css)
        self.assertIn("live-world-input", css)
        self.assertIn("iris-live-world-row", css)
        self.assertIn("iris-live-bars", css)
        # Game keys stay blocked while typing in a text input (covers both live boxes).
        self.assertIn("function isGameKeysBlockedTarget", js)
        self.assertIn("TEXTAREA", js)



FOGGY_BASELINE = (
    "Rear third-person view of the original human hiker wearing the original "
    "outdoor clothes and backpack, standing on the same forest path among giant "
    "trees in dense fog and misty weather. The air is thick with fog. "
    "Keep the original human anatomy, clothes, backpack, forest, lighting and camera view."
)
CLEAR_FOG = "Clear the fog, bright sunny blue sky and warm sunlight"
AURORA_BASELINE = (
    "Third-person rear view of the original person in orange winter clothes "
    "on the same snowy shore under green aurora. Keep the original human body, "
    "clothes, snow, shoreline, right-side sign and camera."
)


class GlobalPromptComposeTest(unittest.TestCase):
    def test_empty_overlay_returns_baseline(self):
        self.assertEqual(compose_global_prompt(FOGGY_BASELINE, ""), FOGGY_BASELINE)
        self.assertEqual(compose_global_prompt(FOGGY_BASELINE, "   "), FOGGY_BASELINE)
        self.assertEqual(compose_global_prompt("", ""), "")

    def test_clear_fog_overrides_conflicting_weather_and_keeps_character(self):
        composed = compose_global_prompt(FOGGY_BASELINE, CLEAR_FOG)
        low = composed.lower()
        self.assertIn(CLEAR_FOG.lower(), low)
        self.assertIn("no fog, mist, or haze", low)
        for banned in ("dense fog", "misty weather", "thick with fog"):
            self.assertNotIn(banned, low, banned)
        # Character and setting from the baseline stay.
        self.assertIn("hiker", low)
        self.assertIn("backpack", low)
        self.assertIn("forest path", low)
        # "lighting" is dropped from the keep-the-original list so it cannot fight the overlay.
        self.assertIn("forest and camera view", low)
        self.assertNotIn("forest, lighting and camera", low)
        # The user's description comes first, before leftover baseline text.
        self.assertLess(low.index("clear the fog"), low.index("hiker"))
        self.assertLessEqual(estimate_tokens(composed), GLOBAL_PROMPT_MAX_TOKENS)

    def test_aurora_and_official_presets_keep_setting_and_drop_sky_cues(self):
        import json

        stripped = strip_atmosphere_cues(AURORA_BASELINE)
        low = stripped.lower()
        self.assertIn("snowy shore", low)
        self.assertIn("orange winter clothes", low)
        self.assertNotIn("aurora", low)

        composed = compose_global_prompt(AURORA_BASELINE, CLEAR_FOG)
        self.assertIn("snowy shore", composed.lower())
        self.assertNotIn("aurora", composed.lower())
        self.assertIn(CLEAR_FOG, composed)

        scenes = json.loads((ROOT / "examples" / "scenes.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(scenes), 6)
        for scene in scenes:
            result = compose_global_prompt(scene["scene_prompt"], CLEAR_FOG)
            rlow = result.lower()
            self.assertIn(CLEAR_FOG.lower(), rlow, scene["label"])
            self.assertLess(rlow.index("clear the fog"), rlow.index("view"), scene["label"])
            self.assertTrue(
                any(word in rlow for word in (
                    "human", "person", "camel", "hiker", "traveler", "character",
                )),
                scene["label"],
            )
            self.assertLessEqual(estimate_tokens(result), GLOBAL_PROMPT_MAX_TOKENS, scene["label"])

    def test_token_budget_preserves_overlay_and_trims_baseline(self):
        huge = ("A third-person view of a hiker on a forest path. " * 80).strip()
        composed = compose_global_prompt(huge, CLEAR_FOG)
        self.assertIn(CLEAR_FOG, composed)
        self.assertLessEqual(estimate_tokens(composed), GLOBAL_PROMPT_MAX_TOKENS)
        # Overlay stays complete even when the baseline is huge.
        self.assertTrue(composed.startswith("Current weather, atmosphere, lighting and time of day"))
        self.assertIn("Clear the fog, bright sunny blue sky and warm sunlight.", composed)


class LiveWorldPromptStateTest(unittest.TestCase):
    def test_apply_reset_and_baseline_sync(self):
        runner = LiveWorldPrompt()
        runner.set_baseline(FOGGY_BASELINE)
        self.assertEqual(runner.baseline(), FOGGY_BASELINE)
        self.assertEqual(runner.overlay(), "")
        self.assertEqual(runner.status(), "")
        self.assertEqual(runner.composed(), FOGGY_BASELINE)

        buf = io.StringIO()
        with redirect_stdout(buf):
            composed = runner.apply(CLEAR_FOG)
        self.assertIn(">>> live_world update: Clear the fog, bright sunny blue sky and warm sunlight", buf.getvalue())
        self.assertEqual(runner.overlay(), CLEAR_FOG)
        self.assertEqual(runner.status(), f"Active world: {CLEAR_FOG}")
        self.assertEqual(composed, runner.composed())
        self.assertIn(CLEAR_FOG, composed)
        self.assertNotIn("dense fog", composed.lower())
        # Baseline is unchanged while an overlay is active.
        self.assertEqual(runner.baseline(), FOGGY_BASELINE)

        buf = io.StringIO()
        with redirect_stdout(buf):
            restored = runner.reset()
        self.assertIn(">>> live_world reset", buf.getvalue())
        self.assertEqual(restored, FOGGY_BASELINE)
        self.assertEqual(runner.overlay(), "")
        self.assertEqual(runner.status(), "")
        self.assertEqual(runner.composed(), FOGGY_BASELINE)

    def test_blank_apply_is_a_noop(self):
        runner = LiveWorldPrompt()
        runner.set_baseline(FOGGY_BASELINE)
        runner.apply(CLEAR_FOG)
        before = runner.composed()
        buf = io.StringIO()
        with redirect_stdout(buf):
            result = runner.apply("   ")
        self.assertEqual(result, before)
        self.assertEqual(runner.overlay(), CLEAR_FOG)
        self.assertEqual(buf.getvalue(), "")

    def test_set_baseline_clears_overlay_by_default(self):
        runner = LiveWorldPrompt()
        runner.set_baseline(FOGGY_BASELINE)
        runner.apply(CLEAR_FOG)
        new_base = "Rear third-person view of a traveler beside an alpine lake."
        result = runner.set_baseline(new_base)
        self.assertEqual(result, new_base)
        self.assertEqual(runner.overlay(), "")
        self.assertEqual(runner.baseline(), new_base)

    def test_discard_overlay_is_silent(self):
        runner = LiveWorldPrompt()
        runner.set_baseline(FOGGY_BASELINE)
        runner.apply(CLEAR_FOG)
        buf = io.StringIO()
        with redirect_stdout(buf):
            runner.discard_overlay()
        self.assertEqual(buf.getvalue(), "")
        self.assertEqual(runner.overlay(), "")
        self.assertEqual(runner.baseline(), FOGGY_BASELINE)


class LiveWorldInferenceHookTest(unittest.TestCase):
    def test_apply_updates_shared_prompt_without_resetting_the_stream(self):
        from web_client import inference as inf
        from web_client.state import state

        previous = state.shared_prompt
        previous_reset = state.reset_world_requested
        state.live_event.clear()
        state.live_world.set_baseline(FOGGY_BASELINE, clear_overlay=True)
        state.shared_prompt = FOGGY_BASELINE
        state.reset_world_requested = False
        state.live_event.trigger(CAR)
        try:
            cleared, status = inf.on_live_world_apply(CLEAR_FOG)
            self.assertEqual(cleared, "")
            self.assertEqual(status, f"Active world: {CLEAR_FOG}")
            self.assertIn(CLEAR_FOG, state.shared_prompt)
            self.assertNotIn("dense fog", state.shared_prompt.lower())
            self.assertFalse(state.reset_world_requested)
            # Character-action events stay active.
            self.assertEqual(state.live_event.step(), CAR)

            cleared, status = inf.on_live_world_reset()
            self.assertEqual(cleared, "")
            self.assertEqual(status, "")
            self.assertEqual(state.shared_prompt, FOGGY_BASELINE)
            self.assertFalse(state.reset_world_requested)
            self.assertEqual(state.live_event.step(), CAR)
        finally:
            state.shared_prompt = previous
            state.reset_world_requested = previous_reset
            state.live_event.clear()
            state.live_world.set_baseline(previous, clear_overlay=True)

    def test_reshape_rebinds_baseline_and_worker_still_applies_live_text(self):
        import inspect
        from web_client import inference as inf
        from web_client.state import state

        src = inspect.getsource(inf.update_state)
        self.assertIn("live_world.set_baseline", src)
        self.assertNotIn("reset_world_requested = True", src)
        src = inspect.getsource(inf.on_live_world_apply)
        self.assertNotIn("reset_world_requested = True", src)
        src = inspect.getsource(inf._inference_worker)
        self.assertIn("set_condition_text(sp, local", src)
        # Location recall must not rebind the stored baseline.
        world_ui = (ROOT / "web_client" / "world_ui.py").read_text(encoding="utf-8")
        self.assertNotIn("live_world", world_ui)
        app = (ROOT / "web_client" / "app.py").read_text(encoding="utf-8")
        self.assertIn("live_world.set_baseline(example.scene_prompt", app)
        self.assertIn("live_world.set_baseline(preset.prompt", app)
        self.assertIn("live_world.set_baseline(INITIAL_PROMPT", app)

        previous = state.shared_prompt
        state.live_world.set_baseline(FOGGY_BASELINE, clear_overlay=True)
        state.shared_prompt = FOGGY_BASELINE
        state.live_world.apply(CLEAR_FOG)
        try:
            with patch.object(inf, "gr") as gr:
                gr.update.return_value = "btn"
                inf.update_state("A quiet forest path.")
            self.assertEqual(state.live_world.baseline(), "A quiet forest path.")
            self.assertEqual(state.live_world.overlay(), "")
            self.assertEqual(state.shared_prompt, "A quiet forest path.")
        finally:
            state.shared_prompt = previous
            state.waiting_for_new_frames = False
            state.live_world.set_baseline(previous, clear_overlay=True)
            state.live_event.clear()

if __name__ == "__main__":
    unittest.main()


class TestLiveInputVisibility(unittest.TestCase):
    def test_live_inputs_do_not_hide_label_wrapper(self):
        css = Path("web_client/theme.css").read_text(encoding="utf-8")
        self.assertNotIn("#live-event-input label,", css)
        self.assertNotIn("#live-world-input label {", css)
        app = Path("web_client/app.py").read_text(encoding="utf-8")
        self.assertIn("show_label=False", app)

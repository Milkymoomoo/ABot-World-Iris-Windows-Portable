"""Tests for Unlimited Sessions, World Location Persistence, and Progress Snapshots.

Model-free: a small fake pipeline stands in for Iris, and the real causal
attention KV path runs on CPU with tiny dimensions. Never touches the GPU or
Docker. Run from the repo root:

    python -m unittest tests.test_world_persistence -v
    (Windows: docker exec <your Iris container> python -m unittest tests.test_world_persistence -v)
"""
from __future__ import annotations

import importlib
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("ABOTWORLD_DEBUG_FRONTEND", "1")

import numpy as np
import torch

from abot_world.iris.utils import stream_state
from web_client import world_memory as wm
from web_client import world_runtime as wr

LAT = (48, 4, 6)  # latent C, H, W used by the fake pipeline


def _frame(value: int = 128, h: int = 8, w: int = 12):
    return np.full((h, w, 3), value % 256, dtype=np.uint8)


def _fingerprint(latent_shape=LAT, nfpb=3, local=21):
    c, h, w = latent_shape
    return wm.config_fingerprint(
        config_name="model_inference_480p_fp8.yaml", height=h * 16, width=w * 16, latent_channels=c,
        latent_height=h, latent_width=w, local_attn_size=local, num_frame_per_block=nfpb,
        vae_type="fantasydecoder",
    )


class FakeGenerator:
    """Writes tokens into the KV ring like the real model (sizes only)."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.calls = []

    def __call__(self, *, noisy_image_or_video, conditional_dict, timestep, kv_cache, crossattn_cache,
                 current_start, **_):
        frames = noisy_image_or_video.shape[1]
        self.calls.append({"frames": frames, "timestep": timestep.clone(), "current_start": current_start})
        tokens = frames * self.pipe.frame_seq_length
        for cache in kv_cache:
            size = cache["k"].shape[1]
            ref = int(cache["ref_token_len"].item())
            local = int(cache["local_end_index"].item())
            if current_start == 0:
                ref = self.pipe.kv_cache_extra_tokens
                cache["ref_token_len"].fill_(ref)
                local = ref
            if local + tokens > size:  # evict oldest video tokens, keep the ref prefix
                evict = local + tokens - size
                keep = local - evict - ref
                cache["k"][:, ref:ref + keep] = cache["k"][:, ref + evict:ref + evict + keep].clone()
                cache["v"][:, ref:ref + keep] = cache["v"][:, ref + evict:ref + evict + keep].clone()
                local -= evict
            cache["k"][:, local:local + tokens] = float(current_start + 1)
            cache["v"][:, local:local + tokens] = -float(current_start + 1)
            cache["local_end_index"].fill_(local + tokens)
            cache["global_end_index"].fill_(ref + current_start + tokens)
        return None, noisy_image_or_video


class FakePipeline:
    """Duck-typed stand-in for CausalInferencePipeline (no weights)."""

    def __init__(self, *, layers=3, heads=2, head_dim=4, frame_seq=2, local=21, nfpb=3, ref_tokens=8,
                 latent_shape=LAT, max_frames=None):
        self.frame_seq_length = frame_seq
        self.num_frame_per_block = nfpb
        self.local_attn_size = local
        self.layers, self.heads, self.head_dim = layers, heads, head_dim
        self.ref_tokens = ref_tokens
        self.latent_shape = latent_shape
        self.current_start_frame = 0
        self.num_input_frames = 0
        self.args = SimpleNamespace(context_noise=0)
        self.torch_dtype = torch.bfloat16
        self.conditional_dict = {"ref_latents": torch.zeros(1, 5, latent_shape[0], 1, 4, 4)}
        self.kv_cache1 = None
        self.crossattn_cache = None
        self.kv_cache_extra_tokens = 0
        self.generator = FakeGenerator(self)
        self.acts = []
        self.first_frame = "unset"
        self.text = []
        self.max_frames = max_frames
        self.independent_first_frame = True

    # cache management (mirrors CausalInferencePipeline._ensure_stream_caches)
    def _ensure_stream_caches(self, batch_size, dtype, device):
        if self.kv_cache1 is not None and self.kv_cache_extra_tokens == self.ref_tokens:
            return
        size = self.local_attn_size * self.frame_seq_length + self.ref_tokens
        self.kv_cache1 = []
        for _ in range(self.layers):
            cache = {
                "k": torch.zeros(batch_size, size, self.heads, self.head_dim, dtype=dtype, device=device),
                "v": torch.zeros(batch_size, size, self.heads, self.head_dim, dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long),
                "local_end_index": torch.tensor([0], dtype=torch.long),
                "ref_token_len": torch.tensor([0], dtype=torch.long),
            }
            cache["k_raw"] = cache["k"]  # relative RoPE aliases k_raw to k
            self.kv_cache1.append(cache)
        self.crossattn_cache = [{"is_init": True} for _ in range(self.layers)]
        self.kv_cache_extra_tokens = self.ref_tokens

    def reset_stream(self, batch_size=1, dtype=torch.bfloat16, device="cpu", initial_latent=None):
        if self.kv_cache1 is not None:
            for cache in self.kv_cache1:
                cache["global_end_index"].fill_(0)
                cache["local_end_index"].fill_(0)
        self.current_start_frame = 0

    def set_act(self, keys, height, width, num_frames, device):
        self.acts.append((dict(keys), num_frames))

    def set_condition_text(self, global_prompt, local_prompt="", device=None):
        self.text.append((global_prompt, local_prompt))

    def set_first_frame_latent(self, path, height=0, width=0, device=None):
        self.first_frame = path

    def encode_image_latent(self, path, height=0, width=0, device=None):
        return torch.ones(1, 1, *self.latent_shape, dtype=torch.bfloat16)

    def generate_next_block(self, noise):
        if self.current_start_frame == 0:
            self._ensure_stream_caches(1, torch.bfloat16, "cpu")
        f = noise.shape[1]
        out = torch.randn(1, f, *self.latent_shape).to(torch.bfloat16)
        self.generator(noisy_image_or_video=out, conditional_dict=self.conditional_dict,
                       timestep=torch.zeros(1, f, dtype=torch.int64), kv_cache=self.kv_cache1,
                       crossattn_cache=self.crossattn_cache,
                       current_start=self.current_start_frame * self.frame_seq_length)
        self.current_start_frame += f
        return out

    def max_stream_latent_frames(self):
        return self.max_frames

    # delegates identical to CausalInferencePipeline
    def capture_stream_indices(self):
        return stream_state.capture_indices(self)

    def iter_stream_kv_layers(self, indices):
        return stream_state.iter_kv_layers(self, indices)

    def restore_stream_kv(self, indices, load_layer, *, batch_size=1, dtype=torch.bfloat16, device="cpu"):
        stream_state.restore_kv_state(self, indices, load_layer, batch_size=batch_size, dtype=dtype, device=device)

    def inject_clean_context(self, latents, *, key_snapshots=None, height, width, device="cpu"):
        return stream_state.inject_clean_context(self, latents, key_snapshots=key_snapshots, height=height,
                                                 width=width, device=device)


def fake_decode(pipeline, latents, *, final=False):
    if latents is None:
        return []
    return [_frame(i * 10) for i in range(latents.shape[1] * 4)]


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="abot-world-test-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def files_under(self, folder: Path):
        return [p for p in Path(folder).rglob("*") if p.is_file()] if Path(folder).exists() else []


# ══════════════════════════════════════════════════════════════════════════════
# Feature 1: Unlimited sessions
# ══════════════════════════════════════════════════════════════════════════════

class UnlimitedConfigTests(unittest.TestCase):
    def _reload_config(self, value):
        import web_client.config as cfg
        old = os.environ.get("ABOT_MAX_BLOCKS")
        try:
            if value is None:
                os.environ.pop("ABOT_MAX_BLOCKS", None)
            else:
                os.environ["ABOT_MAX_BLOCKS"] = value
            return importlib.reload(cfg).MAX_BLOCKS
        finally:
            if old is None:
                os.environ.pop("ABOT_MAX_BLOCKS", None)
            else:
                os.environ["ABOT_MAX_BLOCKS"] = old
            importlib.reload(cfg)

    def test_default_is_unlimited(self):
        self.assertEqual(self._reload_config(None), 0)

    def test_env_cap_and_invalid_values(self):
        self.assertEqual(self._reload_config("600"), 600)
        self.assertEqual(self._reload_config("lots"), 0)
        self.assertEqual(self._reload_config("-5"), 0)


class ProgressBarTests(unittest.TestCase):
    def test_unlimited_bar(self):
        from web_client.ui_helpers import format_progress_bar_html
        html = format_progress_bar_html(4968, 4977, 0)
        self.assertIn("Played 4968 frames", html)
        self.assertIn("Generated 4977 frames (Unlimited)", html)
        self.assertIn("fe-progress-stream", html)
        self.assertNotIn("/7201", html)
        self.assertEqual(format_progress_bar_html(0, 0, 0), "")

    def test_finite_bar_and_label_escaping(self):
        from web_client.ui_helpers import format_progress_bar_html
        html = format_progress_bar_html(10, 20, 7201, world_label='Recalled: <b>"Camp"</b>')
        self.assertIn("Played 10/7201 frames", html)
        self.assertIn("&lt;b&gt;", html)
        self.assertNotIn("<b>", html)


class RopeSafetyTests(unittest.TestCase):
    def _fake_model(self, relative: bool):
        blocks = [SimpleNamespace(self_attn=SimpleNamespace(use_relative_rope=relative)) for _ in range(3)]
        return SimpleNamespace(generator=SimpleNamespace(model=SimpleNamespace(blocks=blocks,
                                                                               freqs=torch.zeros(1024, 8))))

    def test_relative_rope_is_unlimited(self):
        self.assertIsNone(stream_state.max_stream_latent_frames(self._fake_model(True)))

    def test_absolute_rope_reports_table_limit(self):
        self.assertEqual(stream_state.max_stream_latent_frames(self._fake_model(False)), 1024)

    def test_shipped_configs_use_relative_rope(self):
        from omegaconf import OmegaConf
        cfg = OmegaConf.to_container(OmegaConf.load(ROOT / "configs" / "iris" / "long_forcing_dmd.yaml"))

        def values(node, key):
            if isinstance(node, dict):
                for k, v in node.items():
                    if k == key:
                        yield v
                    yield from values(v, key)
            elif isinstance(node, list):
                for v in node:
                    yield from values(v, key)

        rope = list(values(cfg, "use_relative_rope"))
        self.assertTrue(rope and all(rope), "every use_relative_rope entry must be true")
        self.assertEqual(set(values(cfg, "local_attn_size")), {21})

    def test_real_kv_attention_runs_past_rope_table(self):
        """Real CausalWanSelfAttention KV path, tiny dims on CPU, 1200+ latent frames."""
        import torch.nn.functional as F
        from abot_world.iris.wan.modules import causal_model as cm
        from abot_world.iris.wan.modules.model import rope_params

        def sdpa(q, k, v, **_):
            return F.scaled_dot_product_attention(
                q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
            ).transpose(1, 2).to(q.dtype)

        original = cm.attention
        cm.attention = sdpa
        try:
            d = 32
            freqs = torch.cat([rope_params(1024, d - 4 * (d // 6)), rope_params(1024, 2 * (d // 6)),
                               rope_params(1024, 2 * (d // 6))], dim=1)
            for ref_tokens in (0, 4):  # fast relative path, then the ref-token path used by the web UI
                torch.manual_seed(0)
                attn = cm.CausalWanSelfAttention(dim=64, num_heads=2, local_attn_size=21, sink_size=0,
                                                 use_relative_rope=True).eval()
                fs, f = 4, 3  # tokens per frame (2x2), frames per block
                size = 21 * fs + ref_tokens
                cache = {
                    "k": torch.zeros(1, size, 2, d), "v": torch.zeros(1, size, 2, d),
                    "global_end_index": torch.tensor([0]), "local_end_index": torch.tensor([0]),
                    "ref_token_len": torch.tensor([0]),
                }
                cache["k_raw"] = cache["k"]
                attn._ref_num_slots = 1 if ref_tokens else 0
                attn._ref_tokens_per_frame = ref_tokens or None
                attn._ref_grid_sizes = (1, 2, 2) if ref_tokens else None
                blocks = 420  # 1260 latent frames > 1024-entry rotary table
                with torch.no_grad():
                    for block in range(blocks):
                        first = block == 0 and ref_tokens > 0
                        attn._num_ref_tokens = ref_tokens
                        attn._query_ref_token_len = ref_tokens if first else 0
                        x = torch.randn(1, (ref_tokens if first else 0) + f * fs, 64)
                        out = attn(x, torch.tensor([f * fs]), torch.tensor([[f, 2, 2]]), freqs,
                                   kv_cache=cache, current_start=block * f * fs)
                        self.assertTrue(torch.isfinite(out).all())
                self.assertEqual(cache["k"].shape[1], size, "KV buffer must not grow")
                self.assertEqual(int(cache["local_end_index"].item()), size)
                self.assertEqual(int(cache["global_end_index"].item()), ref_tokens + blocks * f * fs)
        finally:
            cm.attention = original


class UnlimitedWorkerTests(TempDirCase):
    """Drive the real inference worker with a fake pipeline."""

    def setUp(self):
        super().setUp()
        import web_client.inference as inference
        from web_client.state import state
        self.inference, self.state = inference, state
        self._decode = inference.decode_block_to_frames
        inference.decode_block_to_frames = fake_decode
        self._max_blocks = inference.MAX_BLOCKS
        state.locations = wr.LocationRuntime()
        state.stream_memory = wr.StreamMemory()
        state.worker_tasks = wr.WorkerTasks()
        state.locations.configure(self.tmp, "world-test")
        state.frontend_pressed, state.frontend_activated = set(), set()
        state.reset_stats()
        state.worker_error = None
        state.session_end_reason = None

    def tearDown(self):
        self.inference.decode_block_to_frames = self._decode
        self.state.is_running = False
        super().tearDown()

    def _run(self, pipe, blocks: int, *, pressed=frozenset(), max_blocks=0):
        import web_client.config as cfg
        state = self.state
        cfg.MAX_BLOCKS = max_blocks
        state.stream_memory.begin(pipeline=pipe, window_frames=21, fingerprint=_fingerprint(),
                                  world_key="world-test", ref_dir="")
        state.frontend_pressed = set(pressed)
        state.is_running = True
        q = queue.Queue(maxsize=1)
        noise = torch.zeros(1, 3, *LAT, dtype=torch.bfloat16)
        worker = threading.Thread(target=self.inference._inference_worker,
                                  args=(pipe, noise, "cpu", q, 3, None), daemon=True)
        worker.start()
        items = 0
        try:
            while True:
                item = q.get(timeout=30)
                if item is None:
                    break
                items += 1
                if state.block_count >= blocks:
                    state.is_running = False
        finally:
            cfg.MAX_BLOCKS = 0
            worker.join(timeout=30)
        self.assertFalse(worker.is_alive())
        return items

    def test_runs_past_old_cap_with_flat_memory(self):
        pipe = FakePipeline()
        self._run(pipe, 650)  # old cap was 600 blocks / 7201 frames
        self.assertGreaterEqual(self.state.block_count, 650)
        self.assertGreater(self.state.frame_count, 7201)
        self.assertEqual(self.state.completion_status, "stopped")
        memory = self.state.stream_memory
        self.assertLessEqual(len(memory.window), 21)
        self.assertEqual(memory.last_block.shape[1], 3)
        self.assertEqual(pipe.kv_cache1[0]["k"].shape[1], 21 * 2 + 8)
        self.assertEqual(self.files_under(self.tmp), [], "persistence off must write nothing")

    def test_finite_cap_still_supported(self):
        pipe = FakePipeline()
        self._run(pipe, 10**9, max_blocks=5)
        self.assertEqual(self.state.block_count, 5)
        self.assertEqual(self.state.completion_status, "completed")

    def test_absolute_rope_limit_ends_cleanly(self):
        pipe = FakePipeline(max_frames=30)
        self._run(pipe, 10**9)
        self.assertEqual(self.state.block_count, 10)
        self.assertIn("absolute positions", self.state.session_end_reason)
        self.assertEqual(self.state.completion_status, "completed")
        self.assertIsNone(self.state.worker_error)

    def test_persistence_on_saves_areas_while_walking(self):
        self.state.locations.enabled = True
        self.state.locations.set_sector_size(2)
        pipe = FakePipeline()

        def paced_decode(pipeline, latents, *, final=False):
            time.sleep(0.15)  # real blocks take ~1 s; lets the 2-write SSD cap drain
            return fake_decode(pipeline, latents, final=final)

        self.inference.decode_block_to_frames = paced_decode
        self._run(pipe, 12, pressed={"W"})
        self.state.locations.flush()
        records = self.state.locations.store().list()
        self.assertGreaterEqual(len(records), 3)
        for record in records:
            self.assertTrue(record.thumb.is_file())
            self.assertTrue(record.has_latents)
            self.assertEqual(tuple(wm.torch_load_cpu(record.latents_path).shape), (1, 3, *LAT))

    def test_worker_task_runs_between_blocks(self):
        pipe = FakePipeline()
        seen = {}

        def task(pipeline, device, frame_queue):
            seen["start"] = pipeline.current_start_frame
            return "ok"

        t = self.state.worker_tasks.submit(task, "test")
        self._run(pipe, 3)
        self.assertEqual(t.wait(1), "ok")
        self.assertEqual(seen["start"] % 3, 0)


# ══════════════════════════════════════════════════════════════════════════════
# Feature 2: World Location Persistence
# ══════════════════════════════════════════════════════════════════════════════

class PoseTests(unittest.TestCase):
    def test_dead_reckoning(self):
        t = wm.PoseTracker(8)
        for _ in range(4):
            t.step({"W": True})
        self.assertAlmostEqual(t.pose.y, 4.0)
        for _ in range(6):
            t.step({"L": True})
        self.assertAlmostEqual(t.pose.yaw, 90.0)
        t.step({"W": True}, running=True)
        self.assertAlmostEqual(t.pose.x, 2.0)
        t.step({"J": True})
        self.assertAlmostEqual(t.pose.yaw, 75.0)
        t.reset({"x": 1, "y": 2, "yaw": 370})
        self.assertEqual((t.pose.x, t.pose.y, t.pose.yaw), (1.0, 2.0, 10.0))

    def test_sector_keys(self):
        self.assertEqual(wm.sector_key(wm.Pose(0, 0, 0), 8), "0:0:N")
        self.assertEqual(wm.sector_key(wm.Pose(9, -1, 90), 8), "1:-1:E")
        self.assertEqual(wm.sector_key(wm.Pose(-0.1, 15.9, 200), 8), "-1:1:S")
        self.assertEqual(wm.sector_key(wm.Pose(0, 0, 315), 8), "0:0:N")
        self.assertEqual(wm.clamp_sector_size("bad"), wm.DEFAULT_SECTOR_SIZE)
        self.assertEqual(wm.clamp_sector_size(1000), wm.MAX_SECTOR_SIZE)


class LocationStoreTests(TempDirCase):
    def test_save_list_delete_clear(self):
        store = wm.LocationStore(self.tmp, "world-forest")
        self.assertEqual(self.files_under(self.tmp), [], "creating a store writes nothing")
        lat = torch.randn(1, 3, *LAT).to(torch.bfloat16)
        a = store.save(name="Camp", pose=wm.Pose(1, 2, 3), sector="0:0:N", frame_index=12, prompt="p",
                       image=_frame(), latents=lat, pinned=True, fingerprint=_fingerprint())
        b = store.save(name="", pose=wm.Pose(9, 0, 0), sector="1:0:N", frame_index=24, prompt="q",
                       image=_frame(50))
        self.assertEqual({r.id for r in store.list()}, {a.id, b.id})
        got = store.get(a.id)
        self.assertEqual(got.name, "Camp")
        self.assertTrue(got.pinned and got.has_latents and got.thumb.is_file())
        self.assertTrue(torch.equal(store.load_latents(got), lat))
        self.assertTrue(b.name.startswith("Area"))
        self.assertFalse(b.has_latents)
        self.assertEqual(store.by_sector()["0:0:N"].id, a.id)
        store.delete(b.id)
        self.assertIsNone(store.get(b.id))
        self.assertEqual(store.clear(), 1)
        self.assertEqual(store.list(), [])

    def test_prune_keeps_pinned(self):
        store = wm.LocationStore(self.tmp, "world-x", max_auto=2)
        pin = store.save(name="Home", pose=wm.Pose(), sector="0:0:N", frame_index=0, prompt="",
                         image=_frame(), pinned=True)
        for i in range(4):
            store.save(name=f"a{i}", pose=wm.Pose(i * 10, 0, 0), sector=f"{i}:0:N", frame_index=i,
                       prompt="", image=_frame(i))
            time.sleep(1.05)  # distinct timestamps (seconds resolution)
        records = store.list()
        self.assertEqual(sum(1 for r in records if not r.pinned), 2)
        self.assertIn(pin.id, {r.id for r in records})
        self.assertEqual({r.name for r in records if not r.pinned}, {"a2", "a3"})

    def test_path_traversal_is_blocked(self):
        for bad in ("..", "../x", "a/b", "a\\b", ".hidden", "", "x" * 200, "C:", "con/"):
            with self.assertRaises(wm.WorldSaveError):
                wm.safe_child(self.tmp, bad)
        store = wm.LocationStore(self.tmp, "world-a")
        self.assertIsNone(store.get("../../etc"))
        with self.assertRaises(wm.WorldSaveError):
            wm.LocationStore(self.tmp, "../escape")
        self.assertEqual(wm.world_key_for(custom_preset_id="../../evil"), "preset-evil")
        self.assertTrue(wm.name_to_id("../../..", "snapshot").startswith("snapshot-"))

    def test_world_keys(self):
        self.assertEqual(wm.world_key_for(example_label="Sunny Valley City"), "world-sunny-valley-city")
        img = self.tmp / "x.png"
        wm.save_image(img, _frame(), fmt="PNG")
        key = wm.world_key_for(image_path=str(img))
        self.assertTrue(key.startswith("image-") and len(key) == 18)


class LocationRuntimeTests(TempDirCase):
    def test_off_means_zero_disk_writes(self):
        loc = wr.LocationRuntime()
        loc.configure(self.tmp, "world-a")
        loc.set_sector_size(2)
        loc.begin_session()
        for _ in range(50):
            self.assertIsNone(loc.on_block({"W": True}, running=False))
        self.assertEqual(self.files_under(self.tmp), [])
        self.assertFalse((self.tmp / "world-a").exists())

    def test_capture_then_auto_recall_with_cooldown(self):
        loc = wr.LocationRuntime()
        loc.configure(self.tmp, "world-a")
        loc.enabled = True
        loc.set_sector_size(4)
        loc.begin_session()
        decisions = []

        def step(keys):
            d = loc.on_block(keys, running=False)
            decisions.append(d.kind if d else None)
            if d and d.kind == "capture":
                loc.save_async(sector=loc.sector(), frame=_frame(), latents=None, frame_index=0,
                               prompt="p", fingerprint={})
                loc.flush()
            return d

        step({}); step({})                      # dwell in the start area -> capture
        self.assertEqual(decisions.count("capture"), 1)
        for _ in range(6):
            step({"W": True})                   # walk north into new areas
        for _ in range(12):
            step({"L": True})                   # turn around (180 degrees)
        for _ in range(4):
            step({"W": True})                   # walk back south into the start cell (y=2)
        for _ in range(12):
            step({"L": True})                   # face north again (same facing as the capture)
        recalls = [d for d in decisions if d == "recall"]
        self.assertGreaterEqual(len(recalls), 1)
        self.assertGreaterEqual(len(loc.store().list()), 3)
        n = len(recalls)
        for _ in range(3):
            step({})                            # standing still: cooldown, no repeat recall
        self.assertEqual(len([d for d in decisions if d == "recall"]), n)

    def test_recall_location_injects_into_fixed_window(self):
        """VRAM-safe recall: injected frames take normal window slots; refs untouched."""
        store = wm.LocationStore(self.tmp, "world-a")
        lat = torch.randn(1, 3, *LAT).to(torch.bfloat16)
        rec = store.save(name="Camp", pose=wm.Pose(), sector="0:0:N", frame_index=0, prompt="p",
                         image=_frame(), latents=lat, fingerprint=_fingerprint())
        pipe = FakePipeline()
        for _ in range(10):
            pipe.generate_next_block(torch.zeros(1, 3, *LAT))
        refs_before = pipe.conditional_dict["ref_latents"].clone()
        size_before = pipe.kv_cache1[0]["k"].shape[1]
        start = pipe.current_start_frame
        memory = wr.StreamMemory()
        frames, how = wr.recall_location(pipe, store, rec, fingerprint=_fingerprint(), height=64, width=96,
                                         device="cpu", decode_fn=fake_decode, memory=memory)
        self.assertEqual(how, "saved latents")
        self.assertEqual(len(frames), 12)
        self.assertEqual(pipe.current_start_frame, start + 3)
        self.assertEqual(pipe.kv_cache1[0]["k"].shape[1], size_before, "no extra KV tokens")
        self.assertEqual(pipe.kv_cache_extra_tokens, 8, "ref prefix (5 character views) unchanged")
        self.assertTrue(torch.equal(pipe.conditional_dict["ref_latents"], refs_before))
        call = pipe.generator.calls[-1]
        self.assertEqual(call["frames"], 3)
        self.assertTrue(torch.all(call["timestep"] == 0), "clean context timestep")
        self.assertEqual(len(memory.window), 3)

    def test_recall_reencodes_when_resolution_changed(self):
        store = wm.LocationStore(self.tmp, "world-a")
        rec = store.save(name="Old", pose=wm.Pose(), sector="0:0:N", frame_index=0, prompt="p",
                         image=_frame(), latents=torch.randn(1, 3, 48, 2, 2).to(torch.bfloat16),
                         fingerprint=_fingerprint((48, 2, 2)))
        pipe = FakePipeline()
        frames, how = wr.recall_location(pipe, store, rec, fingerprint=_fingerprint(), height=64, width=96,
                                         device="cpu", decode_fn=fake_decode)
        self.assertIn("re-encoded", how)
        self.assertEqual(pipe.current_start_frame, 1)

    def test_inject_chunking(self):
        self.assertEqual(stream_state._chunk_sizes(7, 3), [1, 3, 3])
        self.assertEqual(stream_state._chunk_sizes(21, 3), [3] * 7)
        self.assertEqual(stream_state._chunk_sizes(2, 3), [2])


# ══════════════════════════════════════════════════════════════════════════════
# Feature 3: Progress Snapshots
# ══════════════════════════════════════════════════════════════════════════════

class SnapshotTests(TempDirCase):
    def _played_pipeline(self, blocks=12):
        pipe = FakePipeline()
        memory = wr.StreamMemory()
        memory.begin(pipeline=pipe, window_frames=21, fingerprint=_fingerprint(), world_key="world-a", ref_dir="")
        for i in range(blocks):
            lat = pipe.generate_next_block(torch.zeros(1, 3, *LAT))
            memory.record_latents(lat, {"W": i % 2 == 0}, block_frames=3)
            memory.record_frame(_frame(i))
        memory.total_played, memory.frame_count, memory.block_count = 140, 150, blocks
        return pipe, memory

    def _save(self, pipe, memory, *, name="Run 1", exact=True, live=True, fp=None, refs=None):
        store = wm.SnapshotStore(self.tmp, "world-a")
        sid, staging = store.begin(name)
        payload = wr.export_stream_for_snapshot(memory, pipe, include_exact=exact, staging=staging, live=live)
        meta = {"name": name, "timestamp": "2026-11-27T10:00:00", "preset_slug": "world-a",
                "played_frame_count": memory.total_played, "frame_count": memory.frame_count,
                "block_count": memory.block_count, "shared_prompt": "a forest", "pose": {"x": 3, "y": 4, "yaw": 90},
                "persistence_enabled": True, "custom_actions": [], "fingerprint": fp or memory.fingerprint}
        return store, wr.write_snapshot(store, snapshot_id=sid, staging=staging, payload=payload, meta=meta,
                                        ref_dir=refs, ref_slots=("head", "front"), ref_exts=(".png",))

    def test_save_list_load_delete_and_overwrite(self):
        pipe, memory = self._played_pipeline()
        refs = self.tmp / "refs_src"
        refs.mkdir()
        wm.save_image(refs / "head.png", _frame(), fmt="PNG")
        store, rec = self._save(pipe, memory, refs=refs)
        self.assertTrue(rec.frame_path.is_file() and rec.state_path.is_file() and rec.has_exact_kv)
        self.assertEqual(len(list(rec.kv_dir.glob("layer_*.pt"))), 3)
        self.assertTrue((rec.refs_dir / "head.png").is_file())
        self.assertEqual(rec.meta["character_ref_views"], 1)
        self.assertGreater(rec.meta["size_bytes"], 0)
        self.assertIn("frames", rec.label())
        self.assertIn("Run 1", rec.summary_md())
        _, again = self._save(pipe, memory, exact=False)  # same name -> replaced in place
        self.assertEqual([r.id for r in store.list()], [again.id])
        self.assertFalse(store.get(again.id).has_exact_kv)
        self.assertEqual([p.name for p in store.folder.iterdir()], [again.id], "no temp/trash leftovers")
        store.delete(again.id)
        self.assertEqual(store.list(), [])

    def test_interrupted_save_leaves_nothing(self):
        store = wm.SnapshotStore(self.tmp, "world-a")
        sid, staging = store.begin("crash")
        (staging / "partial.bin").write_bytes(b"x")
        self.assertEqual(store.list(), [])       # staging folders are invisible
        store.begin("next")                      # sweeps leftovers
        self.assertFalse(staging.exists())

    def test_exact_round_trip(self):
        pipe, memory = self._played_pipeline()
        before = pipe.capture_stream_indices()
        k0 = [c["k"].clone() for c in pipe.kv_cache1]
        v0 = [c["v"].clone() for c in pipe.kv_cache1]
        store, rec = self._save(pipe, memory)
        state = wm.torch_load_cpu(rec.state_path)
        self.assertEqual(state["format"], wr.STATE_FORMAT)
        self.assertEqual(tuple(state["latent_window"].shape), (1, 21, *LAT))
        self.assertEqual(len(state["window_keys"]), 21)
        self.assertEqual(state["kv_indices"]["current_start_frame"], 36)

        fresh = FakePipeline()
        fresh_memory = wr.StreamMemory()
        fresh_memory.begin(pipeline=fresh, window_frames=21, fingerprint=_fingerprint(), world_key="world-a",
                           ref_dir="")
        plan = wr.plan_from_snapshot(store.get(rec.id), "world-a")
        frames, mode, msg = wr.apply_resume(fresh, plan, fingerprint=_fingerprint(), height=64, width=96,
                                            device="cpu", decode_fn=fake_decode, memory=fresh_memory,
                                            reset_fn=fresh.reset_stream)
        self.assertEqual(mode, "exact", msg)
        self.assertEqual(fresh.first_frame, "")
        self.assertEqual(fresh.current_start_frame, before["current_start_frame"])
        self.assertEqual(fresh.capture_stream_indices()["layers"], before["layers"])
        for i, cache in enumerate(fresh.kv_cache1):
            used = before["layers"][i]["local_end_index"]
            self.assertTrue(torch.equal(cache["k"][:, :used], k0[i][:, :used]))
            self.assertTrue(torch.equal(cache["v"][:, :used], v0[i][:, :used]))
            self.assertIs(cache["k_raw"], cache["k"])
        self.assertEqual(len(frames), 12)            # last block decoded to warm the decoder
        self.assertEqual(len(fresh_memory.window), 21)
        self.assertEqual(plan.counts, {"played_frame_count": 140, "frame_count": 150, "block_count": 12})
        # streaming continues from the restored spot
        start = fresh.current_start_frame
        fresh.generate_next_block(torch.zeros(1, 3, *LAT))
        self.assertEqual(fresh.generator.calls[-1]["current_start"], start * fresh.frame_seq_length)

    def test_save_after_seal_uses_frozen_indices(self):
        pipe, memory = self._played_pipeline()
        memory.freeze(pipe.capture_stream_indices())
        expected = memory.frozen_indices
        pipe.reset_stream()  # what start_stream's finally does; buffers are kept
        _, rec = self._save(pipe, memory, live=False)
        self.assertTrue(rec.has_exact_kv)
        self.assertEqual(wm.torch_load_cpu(rec.state_path)["kv_indices"], expected)

    def test_exact_unavailable_is_reported(self):
        pipe, memory = self._played_pipeline()
        store = wm.SnapshotStore(self.tmp, "world-a")
        sid, staging = store.begin("x")
        payload = wr.export_stream_for_snapshot(memory, pipe, include_exact=True, staging=staging, live=False)
        self.assertIn("not available", payload["exact_error"])
        self.assertIsNone(payload["indices"])
        store.abort(staging)

    def test_window_resume_when_no_exact(self):
        pipe, memory = self._played_pipeline()
        store, rec = self._save(pipe, memory, exact=False)
        fresh = FakePipeline()
        plan = wr.plan_from_snapshot(store.get(rec.id), "world-a")
        frames, mode, msg = wr.apply_resume(fresh, plan, fingerprint=_fingerprint(), height=64, width=96,
                                            device="cpu", decode_fn=fake_decode, memory=wr.StreamMemory(),
                                            reset_fn=fresh.reset_stream)
        self.assertEqual(mode, "window")
        self.assertEqual(fresh.current_start_frame, 21)
        self.assertEqual([c["frames"] for c in fresh.generator.calls], [3] * 7)
        self.assertEqual(len(frames), 12)

    def test_config_mismatch_falls_back_to_last_frame(self):
        pipe, memory = self._played_pipeline()
        store, rec = self._save(pipe, memory)
        fresh = FakePipeline(latent_shape=(48, 6, 10))  # e.g. 480p save loaded under 720p
        plan = wr.plan_from_snapshot(store.get(rec.id), "world-a")
        frames, mode, msg = wr.apply_resume(fresh, plan, fingerprint=_fingerprint((48, 6, 10)), height=96,
                                            width=160, device="cpu", decode_fn=fake_decode,
                                            memory=wr.StreamMemory(), reset_fn=fresh.reset_stream)
        self.assertEqual(mode, "frame")
        self.assertIn("resolution/config changed", msg)
        self.assertEqual(Path(fresh.first_frame), rec.frame_path)
        self.assertEqual(frames, [])
        self.assertEqual(fresh.generator.calls, [])

    def test_kv_layout_mismatch_falls_back_to_window(self):
        pipe, memory = self._played_pipeline()
        store, rec = self._save(pipe, memory)
        fresh = FakePipeline(ref_tokens=12)  # different reference prefix -> layout differs
        plan = wr.plan_from_snapshot(store.get(rec.id), "world-a")
        frames, mode, msg = wr.apply_resume(fresh, plan, fingerprint=_fingerprint(), height=64, width=96,
                                            device="cpu", decode_fn=fake_decode, memory=wr.StreamMemory(),
                                            reset_fn=fresh.reset_stream)
        self.assertEqual(mode, "window")
        self.assertIn("Exact AI memory could not be used", msg)

    def test_snapshots_are_scoped_per_preset(self):
        from web_client.presets import save_custom_preset
        from web_client.example_scenes import DEFAULT_EXAMPLE
        presets_dir = self.tmp / "custom_presets"
        img = self.tmp / "start.png"
        wm.save_image(img, _frame(), fmt="PNG")
        preset = save_custom_preset(presets_dir, name="My Meadow", prompt="meadow", first_frame_src=img,
                                    char_ref_dir=None, use_custom_char_refs=False, skills=[],
                                    custom_actions=[], bundled_labels=[])
        custom_key, custom_name = wr.describe_world(custom_preset_id=preset.id, ref_image_path=str(img),
                                                    custom_presets_dir=presets_dir)
        bundled_key, bundled_name = wr.describe_world(custom_preset_id=None,
                                                      ref_image_path=str(DEFAULT_EXAMPLE.first_frame),
                                                      custom_presets_dir=presets_dir)
        upload_key, _ = wr.describe_world(custom_preset_id=None, ref_image_path=str(img),
                                          custom_presets_dir=presets_dir)
        self.assertEqual((custom_key, custom_name), ("preset-my-meadow", "My Meadow"))
        self.assertEqual(bundled_name, DEFAULT_EXAMPLE.label)
        self.assertTrue(bundled_key.startswith("world-"))
        self.assertTrue(upload_key.startswith("image-"))
        self.assertEqual(len({custom_key, bundled_key, upload_key}), 3)
        for key in (custom_key, bundled_key):
            store = wm.SnapshotStore(self.tmp / "saves", key)
            sid, staging = store.begin(f"save in {key}")
            wm.save_image(staging / wm.SNAPSHOT_FRAME, _frame(), fmt="PNG")
            store.commit(sid, staging, {"name": key, "timestamp": "t"})
        self.assertEqual([r.name for r in wm.SnapshotStore(self.tmp / "saves", custom_key).list()], [custom_key])
        self.assertEqual([r.name for r in wm.SnapshotStore(self.tmp / "saves", bundled_key).list()], [bundled_key])


# ══════════════════════════════════════════════════════════════════════════════
# Repo hygiene: never commit or ship personal saves
# ══════════════════════════════════════════════════════════════════════════════

class ReleaseExclusionTests(unittest.TestCase):
    def test_gitignore(self):
        text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("web_client/world_saves/", text)
        self.assertIn("web_client/.bak_*/", text)

    def test_release_builder_excludes(self):
        text = (ROOT / "portable" / "tools" / "build_release.ps1").read_text(encoding="utf-8")
        for pattern in ("'web_client/world_saves'", "'web_client/world_saves/*'",
                        "'web_client/.bak_*'", "'web_client/.bak_*/*'"):
            self.assertIn(pattern, text)
        self.assertIn("personal data would be packed", text)

    def test_pipeline_exposes_stream_helpers(self):
        from abot_world.iris.pipeline.causal_inference import CausalInferencePipeline, STREAM_TIMING_HISTORY
        for name in ("_ensure_stream_caches", "max_stream_latent_frames", "capture_stream_indices",
                     "iter_stream_kv_layers", "restore_stream_kv", "inject_clean_context", "encode_image_latent"):
            self.assertTrue(callable(getattr(CausalInferencePipeline, name)), name)
        self.assertGreater(STREAM_TIMING_HISTORY, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

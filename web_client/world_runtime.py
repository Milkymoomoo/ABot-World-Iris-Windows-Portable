"""Runtime glue for Unlimited Sessions, World Location Persistence, and
Progress Snapshots.

The inference worker owns the GPU while a world is streaming, so anything that
reads or changes the pipeline's streaming state (KV window, decoder) runs on
the worker thread *between blocks* through :class:`WorkerTasks`. When no world
is streaming, the same functions run directly on the caller's thread.

Nothing in this module writes to disk on its own: location files are only
written while the opt-in checkbox is on, and snapshots only when the player
clicks Save.
"""
from __future__ import annotations

import os
import threading
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch

from web_client.world_memory import (
    LocationRecord, LocationStore, Pose, PoseTracker, SnapshotRecord, SnapshotStore,
    SNAPSHOT_FRAME, SNAPSHOT_KV_DIR, SNAPSHOT_REFS_DIR, SNAPSHOT_STATE,
    DEFAULT_SECTOR_SIZE, WorldSaveError, atomic_torch_save, clamp_sector_size,
    copy_ref_images, format_bytes, latents_compatible, save_image, torch_load_cpu,  # noqa: F401
)

STATE_FORMAT = "abot-iris-progress-snapshot"
STATE_VERSION = 1
# Blocks the player must stay inside a new area before it is auto-saved, so
# the keyframe shows the area and not the turn/walk that led into it.
AUTO_CAPTURE_DWELL_BLOCKS = 2
# The same saved area is not recalled again within this many blocks.
RECALL_COOLDOWN_BLOCKS = 12
MAX_PENDING_LOCATION_WRITES = 2
DEFAULT_MAX_AUTO_LOCATIONS = int(os.environ.get("ABOT_MAX_AUTO_LOCATIONS", "120") or 120)
WORKER_TASK_TIMEOUT = 600.0  # seconds; an exact AI-memory save can take a while on slow disks


# ── Worker task hand-off ─────────────────────────────────────────────────────────

class WorkerTask:
    def __init__(self, fn, label: str):
        self.fn = fn
        self.label = label
        self.done = threading.Event()
        self.result = None
        self.error: BaseException | None = None

    def run(self, *args):
        try:
            self.result = self.fn(*args)
        except BaseException as exc:  # reported to the waiting caller
            self.error = exc
            traceback.print_exc()
        finally:
            self.done.set()

    def wait(self, timeout: float | None = WORKER_TASK_TIMEOUT):
        if not self.done.wait(timeout):
            raise WorldSaveError(f"Timed out waiting for the world to {self.label}.")
        if self.error is not None:
            raise self.error
        return self.result


class WorkerTasks:
    """Run a callable on the inference worker thread between two blocks."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending: deque[WorkerTask] = deque()

    def submit(self, fn, label: str) -> WorkerTask:
        task = WorkerTask(fn, label)
        with self._lock:
            self._pending.append(task)
        return task

    def run_pending(self, *args) -> int:
        count = 0
        while True:
            with self._lock:
                if not self._pending:
                    return count
                task = self._pending.popleft()
            task.run(*args)
            count += 1

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._pending)


# ── In-RAM stream memory (bounded) ───────────────────────────────────────────────

class StreamMemory:
    """What the last/current stream needs for snapshots and location saves.

    Bounded by design: ``window`` holds at most ``local_attn_size`` latent frames
    (about 3 MB at 480p), plus one decoded frame. Nothing grows with play time.
    """

    def __init__(self):
        self.lock = threading.RLock()
        self.window: deque = deque(maxlen=21)
        self.window_keys: deque = deque(maxlen=21)
        self.last_block = None          # CPU latents [1, F, C, H, W] of the newest block
        self.last_frame = None          # newest frame shown (numpy HxWx3 uint8)
        self.frozen_indices = None      # KV indices captured right before reset_stream
        self.pipeline = None
        self.fingerprint: dict = {}
        self.world_key: str | None = None
        self.local_caption = ""
        self.ref_dir: str | None = None
        self.total_played = 0           # frames shown this session (not reset by Reshape)
        self.block_count = 0
        self.frame_count = 0

    def begin(self, *, pipeline, window_frames: int, fingerprint: dict, world_key: str, ref_dir: str):
        with self.lock:
            size = max(1, int(window_frames))
            self.window = deque(maxlen=size)
            self.window_keys = deque(maxlen=size)
            self.last_block = None
            self.last_frame = None
            self.frozen_indices = None
            self.pipeline = pipeline
            self.fingerprint = dict(fingerprint)
            self.world_key = world_key
            self.local_caption = ""
            self.ref_dir = ref_dir
            self.total_played = 0
            self.block_count = 0
            self.frame_count = 0

    def clear_window(self):
        with self.lock:
            self.window.clear()
            self.window_keys.clear()
            self.last_block = None

    def record_latents(self, latents, keys=None, block_frames: int | None = None):
        """Remember clean latents that are now part of the KV window (CPU copy).

        ``keys`` is one control dict for every frame, or a list with one per frame.
        """
        cpu = latents.detach().to("cpu")
        per_frame = keys if isinstance(keys, (list, tuple)) else None
        with self.lock:
            for i in range(cpu.shape[1]):
                self.window.append(cpu[0, i].clone())
                frame_keys = per_frame[i] if per_frame is not None and i < len(per_frame) else keys
                self.window_keys.append(dict(frame_keys or {}) if isinstance(frame_keys, dict) else {})
            take = int(block_frames or cpu.shape[1])
            self.last_block = cpu[:, -take:].clone()

    def record_frame(self, frame):
        self.last_frame = frame

    def window_tensor(self):
        with self.lock:
            if not self.window:
                return None, []
            return torch.stack(list(self.window), dim=0).unsqueeze(0), list(self.window_keys)

    def freeze(self, indices):
        with self.lock:
            self.frozen_indices = indices


# ── Location persistence runtime ─────────────────────────────────────────────────

@dataclass
class LocationDecision:
    kind: str                      # "capture" | "recall"
    record: LocationRecord | None = None


class LocationRuntime:
    """Pose tracking plus automatic save/recall of explored areas."""

    def __init__(self):
        self.tracker = PoseTracker(DEFAULT_SECTOR_SIZE)
        self.enabled = False
        self.auto_recall = True
        self.restore_prompt = True
        self.world_key: str | None = None
        self.root: Path | None = None
        self.max_auto = DEFAULT_MAX_AUTO_LOCATIONS
        self._lock = threading.Lock()
        self._index: dict[str, LocationRecord] = {}
        self._in_flight: set[str] = set()
        self._cooldown: dict[str, int] = {}
        self._sector: str | None = None
        self._start_sector: str | None = None
        self._left_start = False
        self._dwell = 0
        self._block = 0
        self.recalled_label = ""
        self.last_error = ""
        self._writer: ThreadPoolExecutor | None = None
        self._pending_writes = 0

    # store / index
    def configure(self, root: Path, world_key: str):
        with self._lock:
            changed = (self.world_key != world_key) or (self.root != Path(root))
            self.root = Path(root)
            self.world_key = world_key
        if changed:
            self.refresh_index()

    def store(self) -> LocationStore:
        if self.root is None or not self.world_key:
            raise WorldSaveError("Pick a world first.")
        return LocationStore(self.root, self.world_key, max_auto=self.max_auto)

    def refresh_index(self):
        try:
            index = self.store().by_sector()
        except WorldSaveError:
            index = {}
        with self._lock:
            self._index = index

    def set_sector_size(self, size):
        self.tracker.sector_size = clamp_sector_size(size)
        with self._lock:
            self._sector = self.tracker.sector()
            self._dwell = 0
        self.refresh_index()

    # session lifecycle
    def begin_session(self, pose: Pose | dict | None = None):
        self.tracker.reset(pose)
        with self._lock:
            self._sector = self.tracker.sector()
            self._start_sector = self._sector
            self._left_start = False
            self._dwell = 0
            self._block = 0
            self._cooldown = {}
            self.recalled_label = ""
        self.refresh_index()

    # per-block decision (worker thread)
    def on_block(self, keys: dict, *, running: bool) -> LocationDecision | None:
        self.tracker.step(keys, running=running)
        sector = self.tracker.sector()
        with self._lock:
            self._block += 1
            if sector != self._sector:
                self._sector = sector
                self._dwell = 0
                if sector != self._start_sector:
                    self._left_start = True
            self._dwell += 1
            if not self.enabled or self._dwell < AUTO_CAPTURE_DWELL_BLOCKS:
                return None
            known = self._index.get(sector)
            if known is None:
                if sector in self._in_flight or self._pending_writes >= MAX_PENDING_LOCATION_WRITES:
                    return None
                self._in_flight.add(sector)
                return LocationDecision("capture")
            if (self.auto_recall and self._left_start and self._dwell == AUTO_CAPTURE_DWELL_BLOCKS
                    and self._block - self._cooldown.get(known.id, -10**9) >= RECALL_COOLDOWN_BLOCKS):
                self._cooldown[known.id] = self._block
                return LocationDecision("recall", known)
        return None

    def mark_recalled(self, record: LocationRecord):
        with self._lock:
            self._cooldown[record.id] = self._block
            self.recalled_label = f"Recalled: {record.name} (x={record.x:.0f}, y={record.y:.0f})"

    def save_async(self, *, sector: str, frame, latents, frame_index: int, prompt: str,
                   fingerprint: dict, name: str = "", pinned: bool = False):
        """Queue a location write on a single background writer thread."""
        if frame is None:
            with self._lock:
                self._in_flight.discard(sector)
            return None
        store = self.store()
        pose = Pose(**self.tracker.pose.to_dict())
        with self._lock:
            if self._writer is None:
                self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="world-locations")
            self._pending_writes += 1

        def _write():
            try:
                record = store.save(name=name, pose=pose, sector=sector, frame_index=frame_index,
                                    prompt=prompt, image=frame, latents=latents, pinned=pinned,
                                    fingerprint=fingerprint)
                with self._lock:
                    current = self._index.get(sector)
                    if current is None or pinned or not current.pinned:
                        self._index[sector] = record
                return record
            except Exception as exc:
                self.last_error = f"Could not save a location: {exc}"
                print(f"[WORLD] {self.last_error}", flush=True)
                raise
            finally:
                with self._lock:
                    self._pending_writes -= 1
                    self._in_flight.discard(sector)

        return self._writer.submit(_write)

    def flush(self, timeout: float = 30.0):
        """Wait for queued location writes (used by tests and on shutdown)."""
        writer = self._writer
        if writer is None:
            return
        done = threading.Event()
        writer.submit(done.set)
        done.wait(timeout)

    def sector(self) -> str:
        return self.tracker.sector()

    def pose(self) -> Pose:
        return self.tracker.pose


# ── Pipeline operations (run on the worker thread or while stopped) ────────────────

def encode_image_latents(pipeline, image_path, *, height: int, width: int, device):
    """Encode a saved keyframe into one clean latent frame [1, 1, C, H, W]."""
    return pipeline.encode_image_latent(str(image_path), height=height, width=width, device=device)


def recall_location(pipeline, store: LocationStore, record: LocationRecord, *, fingerprint: dict,
                    height: int, width: int, device, decode_fn, memory: StreamMemory | None = None):
    """Inject a saved area into the live KV window and decode it for display.

    Returns ``(frames, how)`` where ``how`` says which data was used.
    """
    latents = None
    how = "saved latents"
    if record.has_latents and latents_compatible(record.fingerprint, fingerprint):
        latents = store.load_latents(record)
    if latents is None:
        if not record.thumb.is_file():
            raise WorldSaveError("That saved location is missing its picture.")
        latents = encode_image_latents(pipeline, record.thumb, height=height, width=width, device=device)
        how = ("picture re-encoded (the resolution or model changed since it was saved)"
               if record.has_latents else "picture re-encoded")
    latents = latents.to(device=device, dtype=torch.bfloat16)
    pipeline.inject_clean_context(latents, height=height, width=width, device=device)
    if memory is not None:
        memory.record_latents(latents, {}, block_frames=latents.shape[1])
    frames = decode_fn(pipeline, latents)
    return frames, how


def export_stream_for_snapshot(memory: StreamMemory, pipeline, *, include_exact: bool,
                               staging: Path, live: bool):
    """Collect resume data. Call on the worker thread (live) or while stopped.

    Returns a dict with the latent window, per-frame controls and, when asked
    for, writes the exact KV window to ``staging/exact_kv/`` one layer at a time.
    """
    with memory.lock:
        window, window_keys = memory.window_tensor()
        frame = memory.last_frame
        payload = {
            "window": window, "window_keys": window_keys, "frame": frame,
            "indices": None, "kv_bytes": 0, "local_caption": memory.local_caption,
        }
        if not include_exact:
            return payload
        indices = None
        if pipeline is not None:
            indices = pipeline.capture_stream_indices() if live else memory.frozen_indices
        if indices is None:
            payload["exact_error"] = (
                "Exact AI memory was not available (no world has streamed since the model "
                "loaded), so only the recent frames were saved.")
            return payload
        kv_dir = staging / SNAPSHOT_KV_DIR
        kv_dir.mkdir(parents=True, exist_ok=True)
        total = 0
        for layer, tensors in pipeline.iter_stream_kv_layers(indices):
            atomic_torch_save(kv_dir / f"layer_{layer:03d}.pt", tensors)
            total += sum(t.numel() * t.element_size() for t in tensors.values())
        payload["indices"] = indices
        payload["kv_bytes"] = total
        return payload


def write_snapshot(store: SnapshotStore, *, snapshot_id: str, staging: Path, payload: dict,
                   meta: dict, ref_dir: str | None, ref_slots, ref_exts) -> SnapshotRecord:
    frame = payload.get("frame")
    if frame is None:
        raise WorldSaveError("No frame has been shown yet, so there is nothing to save.")
    save_image(staging / SNAPSHOT_FRAME, frame, fmt="PNG")
    window = payload.get("window")
    state = {
        "format": STATE_FORMAT,
        "version": STATE_VERSION,
        "latent_window": window.to(torch.bfloat16).contiguous() if window is not None else None,
        "window_keys": list(payload.get("window_keys") or []),
        "kv_indices": payload.get("indices"),
        "local_caption": str(payload.get("local_caption") or ""),
    }
    atomic_torch_save(staging / SNAPSHOT_STATE, state)
    refs_copied = copy_ref_images(Path(ref_dir) if ref_dir else None, staging / SNAPSHOT_REFS_DIR,
                                  ref_slots, ref_exts)
    meta = dict(meta)
    meta.update({
        "has_latent_window": window is not None,
        "latent_window_frames": int(window.shape[1]) if window is not None else 0,
        "has_exact_kv": payload.get("indices") is not None,
        "exact_kv_bytes": int(payload.get("kv_bytes") or 0),
        "character_ref_views": refs_copied,
    })
    return store.commit(snapshot_id, staging, meta)


@dataclass
class ResumePlan:
    world_key: str
    record: SnapshotRecord
    prompt: str
    pose: dict
    counts: dict
    custom_actions: list | None = None
    persistence_enabled: bool = False
    state: dict | None = field(default=None, repr=False)

    def load_state(self) -> dict | None:
        if self.state is None and self.record.state_path.is_file():
            data = torch_load_cpu(self.record.state_path)
            if isinstance(data, dict) and data.get("format") == STATE_FORMAT:
                self.state = data
        return self.state

    @property
    def refs_dir(self) -> Path:
        return self.record.folder / SNAPSHOT_REFS_DIR


def plan_from_snapshot(record: SnapshotRecord, world_key: str) -> ResumePlan:
    meta = record.meta
    return ResumePlan(
        world_key=world_key,
        record=record,
        prompt=str(meta.get("shared_prompt", "")),
        pose=dict(meta.get("pose") or {}),
        counts={key: int(meta.get(key, 0) or 0) for key in ("played_frame_count", "frame_count", "block_count")},
        custom_actions=meta.get("custom_actions"),
        persistence_enabled=bool(meta.get("persistence_enabled", False)),
    )


def apply_resume(pipeline, plan: ResumePlan, *, fingerprint: dict, height: int, width: int, device,
                 decode_fn, memory: StreamMemory, reset_fn):
    """Restore a snapshot into a freshly reset stream.

    Order of preference: exact AI memory (KV window) → recent latent window →
    the saved last frame as a new starting image. Returns ``(frames, mode, message)``.
    """
    state = plan.load_state() or {}
    window = state.get("latent_window")
    keys = list(state.get("window_keys") or [])
    saved_fp = plan.record.meta.get("fingerprint") or {}
    same_shape = latents_compatible(saved_fp, fingerprint)
    reasons = []

    def _warm_decoder():
        if window is None or window.shape[1] == 0:
            return []
        block = int(fingerprint.get("num_frame_per_block") or 3)
        tail = window[:, -block:].to(device=device, dtype=torch.bfloat16)
        memory.record_latents(window.to(torch.bfloat16), keys, block_frames=block)
        return decode_fn(pipeline, tail)

    if plan.record.has_exact_kv and state.get("kv_indices") and same_shape:
        kv_dir = plan.record.kv_dir
        try:
            pipeline.set_first_frame_latent("", height=height, width=width, device=device)
            pipeline.restore_stream_kv(
                state["kv_indices"],
                lambda layer: torch_load_cpu(kv_dir / f"layer_{layer:03d}.pt"),
                batch_size=1, dtype=torch.bfloat16, device=device,
            )
            return _warm_decoder(), "exact", "Resumed with exact AI memory."
        except Exception as exc:  # layout mismatch or unreadable file
            reasons.append(str(exc))
            reset_fn()
    elif plan.record.has_exact_kv and not same_shape:
        reasons.append("resolution or model changed")

    if window is not None and window.shape[1] > 0 and same_shape:
        pipeline.set_first_frame_latent("", height=height, width=width, device=device)
        pipeline.inject_clean_context(window, key_snapshots=keys, height=height, width=width, device=device)
        note = "Resumed from your saved recent frames."
        if reasons:
            note += f" (Exact AI memory could not be used: {reasons[0]}.)"
        return _warm_decoder(), "window", note

    pipeline.set_first_frame_latent(str(plan.record.frame_path), height=height, width=width, device=device)
    why = ("the resolution/config changed since it was saved" if not same_shape
           else "this save has no recent-frame data")
    return [], "frame", f"Resumed from the saved frame because {why}."


__all__ = [
    "WorkerTasks", "StreamMemory", "LocationRuntime", "LocationDecision", "ResumePlan",
    "recall_location", "export_stream_for_snapshot", "write_snapshot", "plan_from_snapshot",
    "apply_resume", "format_bytes",
]


# ── Which world (preset) is selected ─────────────────────────────────────────────

def describe_world(*, custom_preset_id: str | None, ref_image_path: str | None,
                   custom_presets_dir: Path) -> tuple[str, str]:
    """Return ``(world_key, display_name)`` for the currently selected world.

    Works for bundled worlds (examples/), custom presets (custom_presets/), and
    an uploaded image that has not been saved as a preset.
    """
    from web_client.example_scenes import EXAMPLE_SCENES
    from web_client.presets import get_preset
    from web_client.world_memory import world_key_for

    if custom_preset_id:
        preset = get_preset(custom_presets_dir, custom_preset_id)
        if preset is not None:
            return world_key_for(custom_preset_id=preset.id), preset.name
    example = EXAMPLE_SCENES.get(ref_image_path) if ref_image_path else None
    if example is not None:
        return world_key_for(example_label=example.label, example_hash=example.image_hash), example.label
    if ref_image_path:
        return world_key_for(image_path=ref_image_path), "Uploaded image (not saved as a preset)"
    return "world-default", "Default world"

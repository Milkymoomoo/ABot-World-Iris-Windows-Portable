"""Gradio callbacks for the "World Persistence & Progress Snapshots" panel."""
from __future__ import annotations

import time
from datetime import datetime

import gradio as gr

from web_client.config import WORLD_SAVES_DIR
from web_client.custom_actions import (
    apply_custom_actions_from_preset, dropdown_choices as custom_action_choices,
    export_custom_actions_for_preset, render_custom_actions_html,
)
from web_client.inference import (
    CHAR_REF_IMAGE_EXTS, CHAR_REF_SLOT_NAMES, STREAM_HEIGHT, STREAM_WIDTH,
    current_world, on_click_update_prompt, queue_frames,
)
from web_client.state import state
from web_client.world_memory import (
    LocationStore, SnapshotStore, WorldSaveError, format_bytes, timestamp_name,
)
from web_client.world_runtime import (
    export_stream_for_snapshot, plan_from_snapshot, recall_location, write_snapshot,
)
from abot_world.iris.interactive_loader import decode_block_to_frames

RECALL_TIMEOUT_SECONDS = 120


# ── helpers ──────────────────────────────────────────────────────────────────

def _location_store() -> LocationStore:
    key, _ = current_world()
    state.locations.configure(WORLD_SAVES_DIR, key)
    return state.locations.store()


def _snapshot_store() -> SnapshotStore:
    key, _ = current_world()
    return SnapshotStore(WORLD_SAVES_DIR, key)


def _location_choices(store: LocationStore) -> list[tuple[str, str]]:
    return [(record.label(), record.id) for record in store.list()]


def _snapshot_choices(store: SnapshotStore) -> list[tuple[str, str]]:
    return [(record.label(), record.id) for record in store.list()]


def _location_preview(store: LocationStore, location_id: str | None):
    record = store.get(location_id) if location_id else None
    if record is None:
        return gr.update(value=None), ""
    prompt = " ".join(record.prompt.split())
    if len(prompt) > 140:
        prompt = prompt[:139] + "…"
    info = (
        f"**{record.name}** — position ({record.x:.0f}, {record.y:.0f}), facing {record.yaw:.0f}° · "
        f"area {record.sector} · {'pinned' if record.pinned else 'saved automatically'}  \n"
        f"Saved {record.timestamp.replace('T', ' ')} at frame {record.frame_index} · "
        f"{'latents + picture' if record.has_latents else 'picture only'}  \n"
        f"Prompt: {prompt or '(empty)'}"
    )
    return gr.update(value=str(record.thumb) if record.thumb.is_file() else None), info


def _snapshot_preview(store: SnapshotStore, snapshot_id: str | None):
    record = store.get(snapshot_id) if snapshot_id else None
    if record is None:
        return gr.update(value=None), ""
    return gr.update(value=str(record.frame_path)), record.summary_md()


def world_title_md() -> str:
    _, name = current_world()
    return f"Saves for world: **{name}**"


def world_status_md() -> str:
    """Live one-line status (position, area, persistence) for the panel."""
    loc = state.locations
    pose = loc.pose()
    parts = [
        f"Position ({pose.x:.0f}, {pose.y:.0f}), facing {pose.yaw:.0f}°",
        f"area {loc.sector()}",
        "Location Persistence **ON**" if loc.enabled else "Location Persistence OFF (nothing is written to disk)",
    ]
    label = loc.recalled_label or state.world_hud_label
    if label:
        parts.append(label)
    if loc.last_error:
        parts.append(f"⚠ {loc.last_error}")
    return " · ".join(parts)


# ── panel refresh (preset switch, app load) ─────────────────────────────────────

def refresh_world_panel():
    """Re-scope both lists to the selected world. Reads only; writes nothing."""
    try:
        locations = _location_store()
        snapshots = _snapshot_store()
        loc_choices, snap_choices = _location_choices(locations), _snapshot_choices(snapshots)
    except WorldSaveError as exc:
        gr.Info(exc.message)
        loc_choices, snap_choices = [], []
    return (
        world_title_md(),
        gr.update(choices=loc_choices, value=None),
        gr.update(value=None),
        "",
        gr.update(choices=snap_choices, value=None),
        gr.update(value=None),
        "",
    )


# ── Location Persistence ──────────────────────────────────────────────────────────

def on_persistence_toggle(enabled: bool):
    state.locations.enabled = bool(enabled)
    if enabled:
        _location_store()
        state.locations.refresh_index()
        gr.Info("World Location Persistence is on: explored areas will be saved to disk for this world.")
    else:
        gr.Info("World Location Persistence is off: no location data will be written to disk.")
    return world_status_md()


def on_auto_recall_toggle(enabled: bool):
    state.locations.auto_recall = bool(enabled)


def on_restore_prompt_toggle(enabled: bool):
    state.locations.restore_prompt = bool(enabled)


def on_sector_size_change(size):
    state.locations.set_sector_size(size)
    return world_status_md()


def on_location_select(location_id):
    try:
        return _location_preview(_location_store(), location_id)
    except WorldSaveError as exc:
        gr.Info(exc.message)
        return gr.update(value=None), ""


def on_pin_location(name: str):
    """Save the current spot as a named place (only while persistence is on)."""
    if not state.locations.enabled:
        gr.Info("Turn on World Location Persistence first: pinning saves the place to disk.")
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    memory = state.stream_memory
    with memory.lock:
        frame = memory.last_frame
        latents = memory.last_block.clone() if memory.last_block is not None else None
        fingerprint = dict(memory.fingerprint)
    if frame is None:
        gr.Info("Awaken your world first: there is no frame to pin yet.")
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    try:
        store = _location_store()
        loc = state.locations
        record = store.save(
            name=name, pose=loc.pose(), sector=loc.sector(), frame_index=memory.frame_count,
            prompt=state.shared_prompt, image=frame, latents=latents, pinned=True,
            fingerprint=fingerprint,
        )
    except (WorldSaveError, OSError) as exc:
        gr.Info(getattr(exc, "message", None) or f"Could not pin this location: {exc}")
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    state.locations.refresh_index()
    gr.Info(f"Pinned '{record.name}' at ({record.x:.0f}, {record.y:.0f}).")
    image, info = _location_preview(store, record.id)
    return gr.update(choices=_location_choices(store), value=record.id), image, info, gr.update(value="")


def on_recall_location(location_id, prompt_value: str):
    """Recall a saved area: live injection while streaming, else the next start point."""
    if not location_id:
        gr.Info("Pick a saved location first.")
        return gr.skip(), gr.skip(), gr.skip()
    try:
        store = _location_store()
    except WorldSaveError as exc:
        gr.Info(exc.message)
        return gr.skip(), gr.skip(), gr.skip()
    record = store.get(location_id)
    if record is None:
        gr.Info("That saved location no longer exists.")
        return gr.skip(), gr.skip(), gr.skip()
    loc = state.locations
    if state.is_running:
        def _task(pipeline, device, frame_queue):
            if frame_queue is None:
                raise WorldSaveError("The world was sealed before the recall could run.")
            memory = state.stream_memory
            frames, how = recall_location(
                pipeline, store, record, fingerprint=memory.fingerprint, height=STREAM_HEIGHT,
                width=STREAM_WIDTH, device=device, decode_fn=decode_block_to_frames, memory=memory,
            )
            loc.mark_recalled(record)
            if loc.restore_prompt and record.prompt:
                state.shared_prompt = record.prompt
            if frames:
                state.frame_count += len(frames)
                queue_frames(frame_queue, (frames, 0.0, state.shared_prompt, time.monotonic()))
            return how

        try:
            how = state.worker_tasks.submit(_task, "recall that location").wait(RECALL_TIMEOUT_SECONDS)
        except Exception as exc:
            gr.Info(getattr(exc, "message", None) or f"Could not recall that location: {exc}")
            return gr.skip(), gr.skip(), world_status_md()
        gr.Info(f"{loc.recalled_label} ({how}).")
        prompt_update = gr.update(value=record.prompt) if loc.restore_prompt and record.prompt else gr.skip()
        return prompt_update, gr.skip(), world_status_md()

    key, _ = current_world()
    state.start_override = {
        "world_key": key, "image": str(record.thumb), "pose": record.to_json(), "name": record.name,
    }
    gr.Info(f"Next start point: '{record.name}'. Click Awaken your world to begin there.")
    prompt_update = (gr.update(value=record.prompt)
                     if loc.restore_prompt and record.prompt and record.prompt != prompt_value else gr.skip())
    return prompt_update, gr.update(value=str(record.thumb)), world_status_md()


def on_delete_location(location_id):
    if not location_id:
        gr.Info("Pick a saved location first.")
        return gr.skip(), gr.skip(), gr.skip()
    try:
        store = _location_store()
        record = store.delete(location_id)
    except (WorldSaveError, OSError) as exc:
        gr.Info(getattr(exc, "message", None) or f"Could not delete: {exc}")
        return gr.skip(), gr.skip(), gr.skip()
    state.locations.refresh_index()
    gr.Info(f"Deleted location '{record.name}'.")
    return gr.update(choices=_location_choices(store), value=None), gr.update(value=None), ""


def on_clear_locations(confirmed: bool):
    if not confirmed:
        return gr.skip(), gr.skip(), gr.skip()
    try:
        store = _location_store()
        count = store.clear()
    except (WorldSaveError, OSError) as exc:
        gr.Info(getattr(exc, "message", None) or f"Could not clear locations: {exc}")
        return gr.skip(), gr.skip(), gr.skip()
    state.locations.refresh_index()
    gr.Info(f"Deleted {count} saved location(s) for this world.")
    return gr.update(choices=[], value=None), gr.update(value=None), ""


# ── Progress Snapshots ──────────────────────────────────────────────────────────

def on_snapshot_select(snapshot_id):
    try:
        return _snapshot_preview(_snapshot_store(), snapshot_id)
    except WorldSaveError as exc:
        gr.Info(exc.message)
        return gr.update(value=None), ""


def on_save_snapshot(name: str, include_exact: bool):
    """Save where you are (works mid-play and after Seal). Only writes on click."""
    memory = state.stream_memory
    if memory.last_frame is None:
        gr.Info("Awaken your world first: there is nothing to save yet.")
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    world_key, world_name = current_world()
    if memory.world_key and memory.world_key != world_key:
        gr.Info("The last session was in a different world. Select that world (or play this one) to save it.")
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    store = SnapshotStore(WORLD_SAVES_DIR, world_key)
    display_name = (name or "").strip() or timestamp_name()
    try:
        snapshot_id, staging = store.begin(display_name)
    except (WorldSaveError, OSError) as exc:
        gr.Info(getattr(exc, "message", None) or f"Could not save: {exc}")
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    try:
        if state.is_running:
            def _task(pipeline, device, frame_queue):
                return export_stream_for_snapshot(memory, pipeline, include_exact=bool(include_exact),
                                                  staging=staging, live=True)
            payload = state.worker_tasks.submit(_task, "save a snapshot").wait()
        else:
            payload = export_stream_for_snapshot(memory, memory.pipeline, include_exact=bool(include_exact),
                                                 staging=staging, live=False)
        pose = state.locations.pose().to_dict()
        meta = {
            "name": display_name,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "preset_slug": world_key,
            "preset_name": world_name,
            "played_frame_count": int(memory.total_played),
            "frame_count": int(memory.frame_count),
            "block_count": int(memory.block_count),
            "shared_prompt": state.shared_prompt,
            "pose": pose,
            "persistence_enabled": bool(state.locations.enabled),
            "custom_actions": export_custom_actions_for_preset(),
            "fingerprint": dict(memory.fingerprint),
        }
        record = write_snapshot(store, snapshot_id=snapshot_id, staging=staging, payload=payload, meta=meta,
                                ref_dir=memory.ref_dir, ref_slots=CHAR_REF_SLOT_NAMES,
                                ref_exts=CHAR_REF_IMAGE_EXTS)
    except Exception as exc:
        store.abort(staging)
        gr.Info(getattr(exc, "message", None) or f"Could not save the snapshot: {exc}")
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    note = f"Saved snapshot '{record.name}' ({format_bytes(int(record.meta.get('size_bytes', 0)))})."
    if payload.get("exact_error"):
        note += " " + payload["exact_error"]
    elif record.has_exact_kv:
        note += " Includes exact AI memory."
    gr.Info(note)
    image, info = _snapshot_preview(store, record.id)
    return gr.update(choices=_snapshot_choices(store), value=record.id), image, info, gr.update(value="")


def on_load_snapshot(snapshot_id):
    """Prepare a resume. Returns UI updates plus whether to start streaming now."""
    skips = (gr.skip(),) * 6
    if not snapshot_id:
        gr.Info("Pick a snapshot first.")
        return (*skips, False)
    world_key, _ = current_world()
    record = SnapshotStore(WORLD_SAVES_DIR, world_key).get(snapshot_id)
    if record is None:
        gr.Info("That snapshot no longer exists.")
        return (*skips, False)
    plan = plan_from_snapshot(record, world_key)
    state.resume_plan = plan
    state.locations.enabled = plan.persistence_enabled
    bar_update = select_update = gr.skip()
    if plan.custom_actions is not None:
        actions = apply_custom_actions_from_preset(plan.custom_actions)
        state.custom_action_runner.set_actions(actions)
        bar_update = gr.update(value=render_custom_actions_html(actions))
        select_update = gr.update(choices=custom_action_choices(actions), value=None)
    start_now = state.model_ready and not state.is_running and not state.is_stopping
    if state.is_running:
        state.is_stopping = True
        state.is_running = False
        state.waiting_for_new_frames = False
        gr.Info(f"Loaded '{record.name}'. Your current world is sealing; click Awaken your world to resume.")
    elif not state.model_ready:
        gr.Info(f"Loaded '{record.name}'. Click Awaken your world once the model has loaded.")
    else:
        gr.Info(f"Resuming '{record.name}'…")
    image_update = gr.skip() if state.is_stopping else gr.update(value=str(record.frame_path))
    return (
        gr.update(value=plan.prompt),
        image_update,
        gr.update(value=plan.persistence_enabled),
        bar_update,
        select_update,
        world_status_md(),
        bool(start_now),
    )


def resume_stream_if_ready(prompt: str, start_now: bool):
    """Second step of Load Snapshot & Resume: start streaming from the snapshot."""
    if not start_now:
        yield (gr.skip(),) * 6
        return
    yield from on_click_update_prompt(prompt)


def on_delete_snapshot(snapshot_id, confirmed: bool):
    if not confirmed:
        return gr.skip(), gr.skip(), gr.skip()
    if not snapshot_id:
        gr.Info("Pick a snapshot first.")
        return gr.skip(), gr.skip(), gr.skip()
    store = _snapshot_store()
    try:
        record = store.delete(snapshot_id)
    except (WorldSaveError, OSError) as exc:
        gr.Info(getattr(exc, "message", None) or f"Could not delete: {exc}")
        return gr.skip(), gr.skip(), gr.skip()
    if state.resume_plan is not None and state.resume_plan.record.id == record.id:
        state.resume_plan = None
    gr.Info(f"Deleted snapshot '{record.name}'.")
    return gr.update(choices=_snapshot_choices(store), value=None), gr.update(value=None), ""


def world_status_tick():
    return world_status_md()

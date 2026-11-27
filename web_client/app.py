"""
ABot-World - Real-time Interactive World Model Gradio UI

Entry point: Gradio UI layout, event bindings, and server startup.
Business logic lives in the config / state / keyboard / inference / pipeline_loader modules.
"""

# ── A. Environment bootstrap (must run before any project imports)────────────────────────────────
import sys
import os
import shutil
import time
import threading
from functools import partial
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
os.chdir(_project_root)
os.environ["PROJECT_ROOT"] = str(_project_root)

# Prefer /dev/shm inside Docker; fall back to TEMP on Windows so the UI can also be imported there.
_gradio_tmp = Path(os.environ.get("GRADIO_TEMP_DIR") or (
    "/dev/shm/gradio_cache" if Path("/dev/shm").is_dir() else str(Path(os.environ.get("TEMP", "/tmp")) / "abot_gradio_cache")
))
_gradio_tmp.mkdir(parents=True, exist_ok=True)
os.environ["GRADIO_TEMP_DIR"] = str(_gradio_tmp)

# RAM-safe process defaults (MALLOC_ARENA_MAX, TORCHINDUCTOR_COMPILE_THREADS), applied
# before torch is imported so they hold however app.py is started (PLAY.bat, compose,
# docker run, or `python web_client/app.py` by hand inside the container).
from abot_world.iris.utils.memory_hygiene import (  # noqa: E402
    install_exit_cleanup as _install_exit_cleanup,
    log_memory as _log_memory,
    prepare_process as _prepare_process,
)
_prepare_process()

# ── B. Imports ─────────────────────────────────────────────────────────────────
import gradio as gr

from web_client.config import (
    WEB_DIR, DEBUG_FRONTEND_ONLY, STREAM_HEIGHT, WORLD_SAVES_DIR,
    SERVER_NAME, SERVER_PORT, SHUTDOWN_GRACE_SECONDS,
    VAE_TYPE,
    USE_FP8_GEMM,
    QUANT_TYPE,
)
from web_client.state import state
from web_client.example_scenes import DEFAULT_EXAMPLE, EXAMPLE_SCENES, SKILLS_PER_EXAMPLE
from web_client.keyboard import on_key_update
from web_client.inference import (
    on_click_update_prompt, on_stop, check_model_ready_ui, show_completion_toast,
    on_example_skill, on_record_mp4_toggle,
    on_live_event_submit, on_live_event_clear, on_live_event_hold_toggle,
    live_event_status_tick,
    on_live_world_apply, on_live_world_reset, live_world_status_tick,
)
from web_client.presets import (
    PresetError,
    apply_preset_refs_to_active_dir,
    delete_custom_preset,
    export_custom_preset,
    gallery_entries as build_preset_gallery_entries,
    get_preset,
    import_custom_preset,
    list_custom_presets,
    save_custom_preset,
)
from web_client.custom_actions import (
    CustomActionError,
    DEFAULT_DURATION_BLOCKS,
    MODES as CUSTOM_ACTION_MODES,
    apply_custom_actions_from_preset,
    delete_custom_action,
    dropdown_choices as custom_action_choices,
    export_custom_actions_for_preset,
    get_custom_action,
    load_custom_actions,
    render_custom_actions_html,
    upsert_custom_action,
)
from web_client.ui_helpers import format_current_prompt_md
from web_client import world_ui
from web_client import loading_progress
from web_client.world_memory import DEFAULT_SECTOR_SIZE, MAX_SECTOR_SIZE, MIN_SECTOR_SIZE
from abot_world.iris.interactive_loader import get_pipeline, _init_lock

# ── C. Frontend asset loading ─────────────────────────────────────────────────────────
_KEY_HUD_WASD_HTML = (WEB_DIR / "key_hud_wasd.html").read_text(encoding="utf-8")
_KEY_HUD_IJKL_HTML = (WEB_DIR / "key_hud_ijkl.html").read_text(encoding="utf-8")
_KEY_HANDLER_JS = (WEB_DIR / "key_handler.js").read_text(encoding="utf-8")

_FULLSCREEN_BTN_HTML = '''<button type="button" id="iris-fullscreen-btn" class="iris-fullscreen-btn" title="Fullscreen / Exit fullscreen (Esc)" aria-label="Fullscreen / Exit fullscreen (Esc)" aria-pressed="false">
  <svg class="iris-fs-icon iris-fs-icon--enter" viewBox="0 0 24 24" aria-hidden="true">
    <path d="M8 3H3v5M16 3h5v5M8 21H3v-5M16 21h5v-5"/>
  </svg>
  <svg class="iris-fs-icon iris-fs-icon--exit" viewBox="0 0 24 24" aria-hidden="true">
    <path d="M8 3v5H3M16 3v5h5M8 21v-5H3M16 21v-5h5"/>
  </svg>
</button>'''

# ── D. Theme CSS (loaded from external files)─────────────────────────────────────────
_theme_path = WEB_DIR / "theme.css"
_THEME_CSS = _theme_path.read_text(encoding="utf-8") if _theme_path.is_file() else ""
_HUD_CSS = (WEB_DIR / "key_hud.css").read_text(encoding="utf-8")
_PROMPT_BTNS_CSS = (WEB_DIR / "prompt_buttons.css").read_text(encoding="utf-8")
_CHAR_REF_CSS = """
.fe-char-refs { margin: 0.35rem 0 0.85rem; }
.fe-char-ref-slots { gap: 8px; }
.fe-char-ref-controls { align-items: center; gap: 12px; margin-top: 0.15rem; }
.fe-preset-actions { align-items: center; gap: 8px; margin: 0.35rem 0 0.15rem; }
.fe-preset-export-file { margin: 0.15rem 0 0.35rem; }
.fe-world-status { font-size: 0.85rem; opacity: 0.9; }
.fe-world-row { align-items: flex-start; gap: 12px; }
.fe-world-actions { gap: 8px; }
"""
_COMBINED_CSS = _THEME_CSS + "\n" + _HUD_CSS + "\n" + _PROMPT_BTNS_CSS + "\n" + _CHAR_REF_CSS

# ── E. Example gallery ───────────────────────────────────────────────────────────
GALLERY_EXAMPLES = tuple(EXAMPLE_SCENES.values())
INITIAL_PROMPT = DEFAULT_EXAMPLE.scene_prompt
state.ref_image_path = str(DEFAULT_EXAMPLE.first_frame)
state.live_world.set_baseline(INITIAL_PROMPT, clear_overlay=True)


def _bundled_labels() -> list[str]:
    return [example.label for example in GALLERY_EXAMPLES]


def _builtin_gallery_entries() -> list[tuple[str, str]]:
    return [(str(example.first_frame), example.label) for example in GALLERY_EXAMPLES]


_CUSTOM_REF_DIR = WEB_DIR / "custom_refs"
_CUSTOM_REF_DIR.mkdir(parents=True, exist_ok=True)

# Persistent 5-slot character references. Names and extensions must match
# abot_world.iris.pipeline.causal_inference._resolve_ref_image_path.
CHAR_REF_SLOTS = ("head", "front", "left", "right", "back")
CHAR_REF_LABELS = {
    "head": "Head",
    "front": "Front",
    "left": "Left",
    "right": "Right",
    "back": "Back",
}
CHAR_REF_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif")

_CHAR_REF_DIR = _CUSTOM_REF_DIR / "character"
_CHAR_REF_DIR.mkdir(parents=True, exist_ok=True)


def _char_ref_path_for_slot(slot: str) -> Path | None:
    """Return the existing file for a slot, using the pipeline's extension order."""
    for ext in CHAR_REF_IMAGE_EXTS:
        for variant in (ext, ext.upper()):
            candidate = _CHAR_REF_DIR / f"{slot}{variant}"
            if candidate.is_file():
                return candidate
    return None


def _char_refs_exist() -> bool:
    return any(_char_ref_path_for_slot(slot) is not None for slot in CHAR_REF_SLOTS)


def _load_existing_char_refs() -> tuple[list[str | None], bool]:
    values = [str(path) if (path := _char_ref_path_for_slot(slot)) is not None else None
              for slot in CHAR_REF_SLOTS]
    return values, any(value is not None for value in values)


def _iter_slot_files(slot: str):
    for path in _CHAR_REF_DIR.glob(f"{slot}.*"):
        if path.suffix.lower() in CHAR_REF_IMAGE_EXTS and path.is_file():
            yield path


def _clear_char_ref_slot(slot: str, keep: Path | None = None) -> None:
    keep_resolved = keep.resolve() if keep is not None and keep.exists() else None
    for path in list(_iter_slot_files(slot)):
        if keep_resolved is not None and path.resolve() == keep_resolved:
            continue
        try:
            path.unlink()
        except OSError:
            pass


def _save_char_ref_slot(slot: str, file_obj) -> str | None:
    """Persist or clear one character-ref slot. Returns the saved path, or None if cleared."""
    if not file_obj:
        _clear_char_ref_slot(slot)
        return None
    src_path = Path(file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", str(file_obj)))
    if not src_path.is_file():
        existing = _char_ref_path_for_slot(slot)
        return str(existing) if existing is not None else None
    ext = src_path.suffix.lower()
    if ext not in CHAR_REF_IMAGE_EXTS:
        ext = ".png"
    dest = _CHAR_REF_DIR / f"{slot}{ext}"
    try:
        same_file = src_path.resolve() == dest.resolve()
    except OSError:
        same_file = False
    if not same_file:
        shutil.copy2(src_path, dest)
    _clear_char_ref_slot(slot, keep=dest)
    return str(dest)


def on_char_ref_slot_change(slot: str, file_obj):
    """Save or clear one character-ref slot and sync the use-refs checkbox (never writes back to image)."""
    existing = _char_ref_path_for_slot(slot)
    dest = _save_char_ref_slot(slot, file_obj)
    # Programmatic gallery updates re-set the same saved path — don't override the checkbox.
    if (
        existing is not None
        and dest is not None
        and Path(existing).resolve() == Path(dest).resolve()
    ):
        return gr.update(value=state.use_custom_char_refs)
    if not _char_refs_exist():
        state.use_custom_char_refs = False
    elif dest is not None:
        state.use_custom_char_refs = True
    return gr.update(value=state.use_custom_char_refs)


def on_use_char_refs_toggle(checked: bool):
    """Honor a manual checkbox toggle; enabling requires at least one saved slot."""
    state.use_custom_char_refs = bool(checked) and _char_refs_exist()
    return gr.update(value=state.use_custom_char_refs)


def on_clear_all_char_refs():
    """Remove all persisted character-ref files and disable the checkbox."""
    for slot in CHAR_REF_SLOTS:
        _clear_char_ref_slot(slot)
    state.use_custom_char_refs = False
    return [gr.update(value=None) for _ in CHAR_REF_SLOTS] + [gr.update(value=False)]


state.custom_char_ref_dir = str(_CHAR_REF_DIR)
_INITIAL_CHAR_REFS, _INITIAL_USE_CHAR_REFS = _load_existing_char_refs()
state.use_custom_char_refs = _INITIAL_USE_CHAR_REFS


def on_custom_ref_upload(file_obj):
    """Copy an uploaded custom reference image to a persistent folder and select it."""
    if not file_obj:
        return gr.skip()
    src_path = Path(file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", str(file_obj)))
    if not src_path.is_file():
        return gr.skip()
    ext = src_path.suffix.lower() or ".png"
    dest = _CUSTOM_REF_DIR / f"custom_{int(time.time() * 1000)}{ext}"
    shutil.copy2(src_path, dest)
    path = str(dest)
    state.ref_image_path = path

    state.selected_custom_preset_id = None

    if state.is_running:
        state.is_stopping = True
        state.is_running = False
        state.waiting_for_new_frames = False
        return gr.skip()

    return gr.update(value=path)


_CUSTOM_PRESETS_DIR = WEB_DIR / "custom_presets"
_CUSTOM_PRESETS_DIR.mkdir(parents=True, exist_ok=True)


def all_gallery_entries() -> list[tuple[str, str]]:
    """Built-in worlds first, then every saved custom preset (unlimited)."""
    return build_preset_gallery_entries(
        _builtin_gallery_entries(),
        list_custom_presets(_CUSTOM_PRESETS_DIR),
    )


def _current_skills_payload() -> list[dict]:
    example = EXAMPLE_SCENES.get(state.ref_image_path) if state.ref_image_path else None
    if example is not None:
        return [{"name": skill.name, "prompt": skill.prompt} for skill in example.skills]
    if state.selected_custom_preset_id:
        existing = get_preset(_CUSTOM_PRESETS_DIR, state.selected_custom_preset_id)
        if existing is not None:
            return list(existing.skills)
    return []


def _skill_button_updates(skills) -> list:
    updates = []
    for i in range(SKILLS_PER_EXAMPLE):
        if skills and i < len(skills):
            item = skills[i]
            name = item.get("name") if isinstance(item, dict) else str(item)
            updates.append(gr.update(value=name or f"Skill {i + 1}"))
        else:
            updates.append(gr.update(value=""))
    return updates


def _gallery_select_skips():
    return (
        gr.skip(),
        gr.skip(),
        gr.skip(),
        *(gr.skip() for _ in range(SKILLS_PER_EXAMPLE)),
        *(gr.skip() for _ in CHAR_REF_SLOTS),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
    )


def _stop_running_stream():
    if state.is_running:
        state.is_stopping = True
        state.is_running = False
        state.waiting_for_new_frames = False
        return True
    return False


def on_ref_gallery_select(evt: gr.SelectData):
    """Gallery selection for built-in worlds and saved custom presets.

    Built-in: same as stock (prompt, first frame, skills). Does not wipe the
    user's saved files in custom_refs/character/ or force the refs checkbox.
    Custom: loads prompt, first frame, and character refs, and fills the
    preset name box so Save can overwrite that preset in place.
    """
    if not isinstance(evt.index, int) or evt.index < 0:
        return _gallery_select_skips()

    n_builtin = len(GALLERY_EXAMPLES)
    if evt.index < n_builtin:
        example = GALLERY_EXAMPLES[evt.index]
        path = str(example.first_frame)
        state.ref_image_path = path
        state.selected_custom_preset_id = None
        state.live_world.set_baseline(example.scene_prompt, clear_overlay=True)
        skill_buttons = [gr.update(value=skill.name) for skill in example.skills]
        char_skips = [gr.skip() for _ in CHAR_REF_SLOTS]
        running = _stop_running_stream()
        image_out = gr.skip() if running else gr.update(value=path)
        return (
            example.scene_prompt,
            image_out,
            example.image_hash,
            *skill_buttons,
            *char_skips,
            gr.skip(),
            gr.update(value=""),
            gr.skip(),
            gr.skip(),
        )

    custom = list_custom_presets(_CUSTOM_PRESETS_DIR)
    custom_index = evt.index - n_builtin
    if not 0 <= custom_index < len(custom):
        return _gallery_select_skips()

    preset = custom[custom_index]
    if preset.first_frame is None or not preset.first_frame.is_file():
        gr.Info("That custom preset is missing its starting image.")
        return _gallery_select_skips()

    path = str(preset.first_frame)
    state.ref_image_path = path
    state.selected_custom_preset_id = preset.id
    ref_values, has_refs = apply_preset_refs_to_active_dir(preset, _CHAR_REF_DIR)
    state.use_custom_char_refs = bool(preset.use_custom_char_refs) and has_refs
    state.live_world.set_baseline(preset.prompt, clear_overlay=True)
    skill_buttons = _skill_button_updates(preset.skills)
    char_updates = [gr.update(value=value) for value in ref_values]
    if preset.custom_actions is not None:
        # Presets saved before custom moves existed leave the active list alone.
        bar_update, select_update = _custom_actions_ui_updates(
            _sync_custom_actions(apply_custom_actions_from_preset(preset.custom_actions)), selected=None,
        )
    else:
        bar_update, select_update = gr.skip(), gr.skip()
    running = _stop_running_stream()
    image_out = gr.skip() if running else gr.update(value=path)
    return (
        preset.prompt,
        image_out,
        None,
        *skill_buttons,
        *char_updates,
        gr.update(value=state.use_custom_char_refs),
        gr.update(value=preset.name),
        bar_update,
        select_update,
    )


def on_save_preset(name: str, prompt: str):
    """Save the current prompt, starting image, and character refs as a preset."""
    try:
        preset = save_custom_preset(
            _CUSTOM_PRESETS_DIR,
            name=name,
            prompt=prompt or "",
            first_frame_src=state.ref_image_path or DEFAULT_EXAMPLE.first_frame,
            char_ref_dir=_CHAR_REF_DIR,
            use_custom_char_refs=state.use_custom_char_refs,
            skills=_current_skills_payload(),
            custom_actions=export_custom_actions_for_preset(),
            bundled_labels=_bundled_labels(),
        )
    except PresetError as exc:
        gr.Info(exc.message)
        return gr.skip(), gr.skip()
    except OSError as exc:
        gr.Info(f"Could not save preset: {exc}")
        return gr.skip(), gr.skip()
    state.selected_custom_preset_id = preset.id
    gr.Info(f"Saved preset '{preset.name}'")
    return gr.update(value=all_gallery_entries()), gr.update(value=preset.name)


def on_delete_preset():
    """Delete the selected custom preset only (never a built-in world)."""
    preset_id = state.selected_custom_preset_id
    if not preset_id:
        gr.Info("Select a saved custom preset to delete. Built-in worlds can't be deleted.")
        return gr.skip(), gr.skip()
    try:
        deleted = delete_custom_preset(_CUSTOM_PRESETS_DIR, preset_id)
    except PresetError as exc:
        gr.Info(exc.message)
        return gr.skip(), gr.skip()
    state.selected_custom_preset_id = None
    gr.Info(f"Deleted preset '{deleted.name}'")
    return gr.update(value=all_gallery_entries()), gr.update(value="")


def on_export_preset():
    """Zip the selected custom preset and reveal a downloadable file."""
    preset_id = state.selected_custom_preset_id
    if not preset_id:
        gr.Info("Select a saved custom preset to export.")
        return gr.update(value=None, visible=False)
    preset = get_preset(_CUSTOM_PRESETS_DIR, preset_id)
    try:
        zip_path = export_custom_preset(_CUSTOM_PRESETS_DIR, preset_id)
    except PresetError as exc:
        gr.Info(exc.message)
        return gr.update(value=None, visible=False)
    except OSError as exc:
        gr.Info(f"Could not export preset: {exc}")
        return gr.update(value=None, visible=False)
    shown = preset.name if preset is not None else zip_path.stem
    gr.Info(f"Exported preset '{shown}'")
    return gr.update(value=str(zip_path), visible=True)


def on_import_preset(file_obj):
    """Import a preset zip into custom_presets/ and refresh the gallery."""
    if not file_obj:
        return gr.skip(), gr.skip()
    src = Path(file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", str(file_obj)))
    try:
        preset = import_custom_preset(
            _CUSTOM_PRESETS_DIR,
            src,
            bundled_labels=_bundled_labels(),
        )
    except PresetError as exc:
        gr.Info(exc.message)
        return gr.skip(), gr.skip()
    except OSError as exc:
        gr.Info(f"Could not import preset: {exc}")
        return gr.skip(), gr.skip()
    gr.Info(f"Imported preset '{preset.name}'")
    return gr.update(value=all_gallery_entries()), gr.update(value=preset.name)


# ── Custom moves & actions (text prompts) ──────────────────────────────────


def _sync_custom_actions(actions: list[dict]) -> list[dict]:
    """Push the saved list into the live worker runner and return it."""
    state.custom_action_runner.set_actions(actions)
    return actions


def _custom_actions_ui_updates(actions: list[dict], selected: str | None):
    return (
        gr.update(value=render_custom_actions_html(actions)),
        gr.update(choices=custom_action_choices(actions), value=selected),
    )


def _custom_action_form(action: dict | None):
    if action is None:
        return (
            None,
            gr.update(value=""),
            gr.update(value="tap"),
            gr.update(value=""),
            gr.update(value=DEFAULT_DURATION_BLOCKS),
            gr.update(value=""),
        )
    return (
        action["id"],
        gr.update(value=action["name"]),
        gr.update(value=action["mode"]),
        gr.update(value=action["key"]),
        gr.update(value=action["duration_blocks"]),
        gr.update(value=action["prompt_text"]),
    )


def on_custom_action_select(action_id):
    """Load a saved action into the editor (bound with .input(), never .change())."""
    return _custom_action_form(get_custom_action(action_id) if action_id else None)


def on_custom_action_new():
    return (gr.update(value=None), *_custom_action_form(None))


def on_custom_action_save(editing_id, name, mode, key, duration, prompt_text):
    try:
        action, actions = upsert_custom_action(
            name=name,
            prompt_text=prompt_text,
            mode=mode,
            key=key,
            duration_blocks=duration,
            action_id=editing_id,
        )
    except CustomActionError as exc:
        gr.Info(exc.message)
        return (gr.skip(),) * 8
    except OSError as exc:
        gr.Info(f"Could not save move/action: {exc}")
        return (gr.skip(),) * 8
    _sync_custom_actions(actions)
    gr.Info(f"Saved move/action '{action['name']}'")
    bar, select = _custom_actions_ui_updates(actions, action["id"])
    return (bar, select, *_custom_action_form(action))


def on_custom_action_delete(editing_id, selected_id):
    target_id = editing_id or selected_id
    try:
        deleted, actions = delete_custom_action(target_id)
    except CustomActionError as exc:
        gr.Info(exc.message)
        return (gr.skip(),) * 8
    except OSError as exc:
        gr.Info(f"Could not delete move/action: {exc}")
        return (gr.skip(),) * 8
    _sync_custom_actions(actions)
    gr.Info(f"Deleted move/action '{deleted['name']}'")
    bar, select = _custom_actions_ui_updates(actions, None)
    return (bar, select, *_custom_action_form(None))


_INITIAL_CUSTOM_ACTIONS = _sync_custom_actions(load_custom_actions())

_GAMEPAD_BINDER_HTML = (
    '<div id="fe-gamepad-binder-root" class="fe-gp-root">'
    '<div class="fe-gp-loading">Loading gamepad binder…</div></div>'
)


def on_video_gallery_select(evt: gr.SelectData):
    """Videos gallery selection callback: show the video player and play the selected video.
    
    Gallery entries are (thumbnail path, video path). evt.value looks like:
    {'image': {...}, 'caption': 'video path'}
    """
    try:
        # evt.value is a dict; the video path is in the caption field
        video_path = None
        if isinstance(evt.value, dict):
            video_path = evt.value.get('caption')
        elif isinstance(evt.value, str):
            video_path = evt.value

        if video_path and Path(video_path).exists():
            return gr.update(value=video_path), gr.update(visible=True)
        return gr.skip(), gr.skip()
    except Exception:
        return gr.skip(), gr.skip()


def on_close_video_player():
    """Close the video player."""
    return gr.update(value=None), gr.update(visible=False)


# ── F. Gradio Blocks UI definition ────────────────────────────────────────────────
with gr.Blocks(title="ABot-World - Real-time Interactive World Model", delete_cache=(60, 60)) as demo:
    gr.Markdown(
        "# ABot-World - Real-time Interactive World Model\n\n",
        elem_classes=["fe-header", "fe-header--intro-gap"],
    )
    # --- Keyboard interaction: hidden Textbox used by JS to report key presses ---
    # Gradio: visible=False omits the block from the DOM, so key_handler cannot find #key-state-input.
    # visible="hidden" takes no layout space but stays in the DOM, and can be fully hidden with .key-state-hidden.
    key_state_input = gr.Textbox(
        value="",
        elem_id="key-state-input",
        visible="hidden",
        label=None,
        elem_classes=["key-state-hidden"],
    )
    # ── Live loading bar: sits in the gap between the big blue title and the video window.
    # key_handler.js fills it from GET /iris/loading-status (0.4 s while loading), then shrinks
    # it to a slim green "Ready" badge; it grows again for Stopped / Shutting down / errors.
    loading_panel = gr.HTML(
        loading_progress.LOADING_PANEL_HTML,
        elem_id="iris-loading-panel-wrap",
        elem_classes=["iris-loading-panel-wrap"],
    )
    # ── Main area: live view ────────────────────────────────────────────────────────
    with gr.Column(elem_classes=["fe-video-wrap"]):
        with gr.Column(elem_id="iris-viewport-wrap", elem_classes=["fe-viewport-stage"]):
            with gr.Column(elem_classes=["fe-viewport-frame"]):
                overlay_label = gr.HTML(
                    '<div class="fe-video-overlay-label">Connecting to your world</div>',
                    visible=not DEBUG_FRONTEND_ONLY,
                    elem_classes=["fe-overlay-wrapper"],
                )
                # No initial image: strip all placeholder icons
                image_output = gr.Image(
                    label=None,
                    value=state.ref_image_path,
                    visible=True,
                    height=STREAM_HEIGHT,
                    show_label=False,
                    elem_id="abot-world-view",
                    elem_classes=["fe-video-fixed"],
                    format="webp",
                    interactive=False,
                    buttons=[],
                )
                gr.HTML(
                    _FULLSCREEN_BTN_HTML,
                    elem_classes=["iris-fullscreen-btn-wrap"],
                )
            # Stop / Kill strip on the right side of the video window (see theme.css).
            with gr.Column(elem_id="iris-side-controls", elem_classes=["iris-side-controls"], min_width=0):
                gr.HTML(loading_progress.SIDE_CONTROLS_TITLE_HTML, elem_classes=["iris-side-html"])
                side_stop_btn = gr.Button(
                    "Stop", elem_id="iris-stop-btn", elem_classes=["iris-side-btn", "iris-side-btn--stop"],
                    min_width=0,
                )
                side_kill_btn = gr.Button(
                    "Kill", elem_id="iris-kill-btn", elem_classes=["iris-side-btn", "iris-side-btn--kill"],
                    min_width=0,
                )
                gr.HTML(loading_progress.SIDE_CONTROLS_HINT_HTML, elem_classes=["iris-side-html"])
            with gr.Column(elem_classes=["iris-live-bars"]):
                gr.Markdown(
                    "**Character action (local prompt)** - character moves, skills, and spawning objects",
                    elem_classes=["iris-live-bar-label"],
                )
                with gr.Row(elem_classes=["iris-live-event-row"]):
                    live_event_input = gr.Textbox(
                        label="Character action (local prompt)",
                        show_label=False,
                        interactive=True,
                        placeholder='e.g. "Drop me a red car." or "A giant potato appears ahead"',
                        lines=1,
                        max_lines=1,
                        elem_id="live-event-input",
                        scale=6,
                    )
                    live_event_hold = gr.Checkbox(
                        label="Hold",
                        value=False,
                        elem_id="live-event-hold",
                        scale=0,
                        min_width=80,
                    )
                    live_send_btn = gr.Button(
                        "Send", elem_id="live-event-send-btn", scale=0, min_width=80,
                    )
                    live_clear_btn = gr.Button(
                        "Clear", elem_id="live-event-clear-btn", scale=0, min_width=80,
                    )
                live_event_status = gr.Markdown(
                    "",
                    elem_id="live-event-status",
                    elem_classes=["iris-live-event-status"],
                )
                gr.Markdown(
                    "**Global world (weather, fog, lighting, time of day, scenery - updates live, no reset)**",
                    elem_classes=["iris-live-bar-label"],
                )
                with gr.Row(elem_classes=["iris-live-world-row"]):
                    live_world_input = gr.Textbox(
                        label="Global world (weather, fog, lighting, time of day, scenery - updates live, no reset)",
                        show_label=False,
                        interactive=True,
                        placeholder="e.g., Clear the fog, bright sunny blue sky and warm sunlight",
                        lines=1,
                        max_lines=1,
                        elem_id="live-world-input",
                        scale=6,
                    )
                    live_world_apply_btn = gr.Button(
                        "Apply live", elem_id="live-world-apply-btn", scale=0, min_width=100,
                    )
                    live_world_reset_btn = gr.Button(
                        "Reset", elem_id="live-world-reset-btn", scale=0, min_width=80,
                    )
                live_world_status = gr.Markdown(
                    "",
                    elem_id="live-world-status",
                    elem_classes=["iris-live-world-status"],
                )

        # ── Progress bar: frame generation and playback progress ──────────────────────────────────────────
        progress_bar = gr.HTML(
            value="",
            elem_classes=["fe-progress-container"],
            visible=True,
        )

        gr.Markdown(
            "**Basic actions** · `Ctrl` crouch, `Shift` run, `Space` jump, `Alt` roll · "
            "Hold right-click in the view to aim, drag to look (or use `IJKL` / arrows), left-click to attack · "
            "Gamepads work too (see **Gamepad Controls** below) · "
            "Type a mid-play character action in **Character action** under the view (Enter to send), "
            "e.g. `Drop me a red car.` · Use **Global world** under that to change weather, fog, lighting, time of day, or scenery live (no reset), "
            "e.g. `Clear the fog, bright sunny blue sky and warm sunlight` · Use the fullscreen button in the upper-right of the view (`Esc` to exit)"
        )

        # ── Controls: one row, left|center|right (model status and current prompt are in the debug panel at the bottom; toggle with Ctrl+D)──
        with gr.Column(elem_classes=["fe-controls-stack"]):
            with gr.Row(elem_classes=["fe-bottom-row"]):
                with gr.Column(scale=9, min_width=132, elem_classes=["fe-hud-col", "fe-hud-cyber"]):
                    key_display_wasd = gr.HTML(_KEY_HUD_WASD_HTML)

                with gr.Column(scale=30, elem_classes=["fe-prompt-col"]):
                    prompt_input = gr.Textbox(
                        label="Describe your world",
                        lines=5,
                        placeholder="Scene and character (world prompt). For mid-play character actions use Character action under the view; for weather, fog, lighting, or time of day use Global world under that (updates live, no reset).",
                        value=INITIAL_PROMPT,
                    )
                    with gr.Row(elem_classes=["fe-prompt-btns"]):
                        update_btn = gr.Button("Awaken your world", variant="primary", interactive=DEBUG_FRONTEND_ONLY)
                        stop_btn = gr.Button("Seal your world", variant="stop")
                    record_mp4_checkbox = gr.Checkbox(
                        label="Record session MP4 to outputs/",
                        value=False,
                    )
                    example_selection = gr.State(DEFAULT_EXAMPLE.image_hash)
                    with gr.Row():
                        example_skill_buttons = [
                            gr.Button(skill.name) for skill in DEFAULT_EXAMPLE.skills
                        ]
                    # Live trigger buttons for every saved custom move (plain HTML handled by
                    # key_handler.js, so there is no fixed slot limit). Also carries the JSON
                    # that the keyboard + gamepad binder read.
                    custom_actions_bar = gr.HTML(
                        render_custom_actions_html(_INITIAL_CUSTOM_ACTIONS),
                        elem_id="fe-custom-actions-bar",
                        elem_classes=["fe-ca-bar-wrap"],
                    )

                with gr.Column(scale=9, min_width=132, elem_classes=["fe-hud-col", "fe-hud-cyber"]):
                    key_display_ijkl = gr.HTML(_KEY_HUD_IJKL_HTML)

    # ── Scene presets (Explore Parallel Worlds)────────────────────────────────────────
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Row():
                gr.Markdown("**Explore Parallel Worlds**", elem_classes=["fe-ref-title"])
                custom_ref_upload = gr.UploadButton(
                    "Upload custom image",
                    file_types=["image"],
                    file_count="single",
                    scale=0,
                )
            ref_gallery = gr.Gallery(
                value=all_gallery_entries(),
                label=None,
                columns=None,  # Adaptive single-row horizontal layout
                rows=1,
                height=172,
                object_fit="cover",
                show_label=False,
                allow_preview=False,
                interactive=False,
                elem_classes=["fe-ref-gallery-hscroll"],
            )
            with gr.Row(elem_classes=["fe-preset-actions"]):
                preset_name_input = gr.Textbox(
                    placeholder="Preset name (e.g. Misty Meadow)",
                    show_label=False,
                    scale=3,
                )
                save_preset_btn = gr.Button("Save Current as Preset", variant="secondary", scale=1)
                delete_preset_btn = gr.Button("Delete Selected Preset", variant="stop", scale=1)
            with gr.Row(elem_classes=["fe-preset-actions"]):
                export_preset_btn = gr.Button("Export Preset", variant="secondary", scale=1)
                import_preset_btn = gr.UploadButton(
                    "Import Preset (.zip)",
                    file_types=[".zip"],
                    file_count="single",
                    scale=1,
                )
            export_preset_file = gr.File(
                label="Exported Preset",
                visible=False,
                file_count="single",
                interactive=False,
                elem_classes=["fe-preset-export-file"],
            )

    # ── Persistent character reference views (anti-drift) ──
    with gr.Column(elem_classes=["fe-char-refs"]):
        gr.Markdown(
            "**My Character Reference Views (anti-drift)**",
            elem_classes=["fe-ref-title", "fe-char-refs-title"],
        )
        with gr.Row(elem_classes=["fe-char-ref-slots"]):
            char_ref_images = [
                gr.Image(
                    label=CHAR_REF_LABELS[slot],
                    type="filepath",
                    height=160,
                    value=_INITIAL_CHAR_REFS[idx],
                    sources=["upload", "clipboard"],
                    elem_classes=["fe-char-ref-slot"],
                )
                for idx, slot in enumerate(CHAR_REF_SLOTS)
            ]
        with gr.Row(elem_classes=["fe-char-ref-controls"]):
            use_char_refs_checkbox = gr.Checkbox(
                label="Use my character refs (persists across worlds & sessions)",
                value=_INITIAL_USE_CHAR_REFS,
            )
            clear_char_refs_btn = gr.Button("Clear all character refs")

    # ── World Location Persistence + Progress Snapshots ──
    with gr.Accordion("World Persistence & Progress Snapshots", open=False, elem_classes=["fe-world-accordion"]) as world_accordion:
        world_title = gr.Markdown(world_ui.world_title_md())
        world_status = gr.Markdown(world_ui.world_status_md(), elem_classes=["fe-world-status"])
        gr.Markdown(
            "**World Location Persistence** helps Iris remember places beyond its short visual memory. "
            "While it is on, each new area you explore is saved (a picture plus Iris's own compact "
            "description of it), and walking back into a saved area — or clicking **Recall Location** — "
            "feeds that place back into Iris's memory. Your position is estimated from your movement "
            "inputs (W/A/S/D, turning with J/L, mouse-look, or a gamepad). **Off by default: while off, "
            "nothing about locations is written to disk.**"
        )
        with gr.Row():
            persistence_checkbox = gr.Checkbox(
                label="Enable World Location Persistence (save & recall explored areas)",
                value=False,
            )
            auto_recall_checkbox = gr.Checkbox(
                label="Auto-recall a saved area when I walk back into it", value=True,
            )
            restore_prompt_checkbox = gr.Checkbox(
                label="Also restore a recalled area's scene prompt", value=True,
            )
        sector_size_slider = gr.Slider(
            label="Area size for automatic saves (movement steps; one step ≈ one second of walking)",
            minimum=MIN_SECTOR_SIZE, maximum=MAX_SECTOR_SIZE, step=1, value=DEFAULT_SECTOR_SIZE,
        )
        with gr.Row(elem_classes=["fe-world-actions"]):
            pin_name_input = gr.Textbox(
                placeholder="Name this place (optional, e.g. Forest Clearing)", show_label=False, scale=3,
            )
            pin_location_btn = gr.Button("Pin Current Location", variant="secondary", scale=1)
        with gr.Row(elem_classes=["fe-world-row"]):
            with gr.Column(scale=3):
                location_select = gr.Dropdown(
                    choices=[], value=None, label="Saved locations in this world", interactive=True,
                )
                location_info = gr.Markdown("")
                with gr.Row(elem_classes=["fe-world-actions"]):
                    recall_location_btn = gr.Button("Recall Location", variant="primary")
                    delete_location_btn = gr.Button("Delete Location", variant="stop")
                    clear_locations_btn = gr.Button("Clear Preset Locations", variant="stop")
            with gr.Column(scale=2):
                location_preview = gr.Image(
                    label="Location preview", type="filepath", interactive=False, height=180, buttons=[],
                )
        gr.Markdown(
            "**Progress Snapshots** save exactly where you are in the selected world so you can load "
            "back in later and keep going. A snapshot stores the last frame, your prompt, position, "
            "character reference views, custom moves, and Iris's recent visual memory. Works for "
            "built-in worlds and your custom presets, mid-play or right after **Seal your world**. "
            "Snapshots are only written when you click **Save Progress Snapshot**."
        )
        with gr.Row(elem_classes=["fe-world-actions"]):
            snapshot_name_input = gr.Textbox(
                placeholder="Snapshot name (optional, defaults to the date and time)", show_label=False, scale=3,
            )
            save_snapshot_btn = gr.Button("Save Progress Snapshot", variant="primary", scale=1)
        include_exact_checkbox = gr.Checkbox(
            label="Include exact AI memory (large file: about 3.5 GB at 480p, about 7 GB at 720p)",
            value=False,
        )
        with gr.Row(elem_classes=["fe-world-row"]):
            with gr.Column(scale=3):
                snapshot_select = gr.Dropdown(
                    choices=[], value=None, label="Progress Snapshots for this world", interactive=True,
                )
                snapshot_info = gr.Markdown("")
                with gr.Row(elem_classes=["fe-world-actions"]):
                    load_snapshot_btn = gr.Button("Load Snapshot & Resume", variant="primary")
                    delete_snapshot_btn = gr.Button("Delete Snapshot", variant="stop")
            with gr.Column(scale=2):
                snapshot_preview = gr.Image(
                    label="Snapshot preview", type="filepath", interactive=False, height=180, buttons=[],
                )
        # The browser's confirm() answer must reach the server, so this is a hidden
        # component (a gr.State input would keep its server value and ignore it).
        world_confirm = gr.Checkbox(value=False, visible="hidden", label="Confirmed", container=False)
        resume_start_now = gr.State(False)

    # ── Custom moves & actions (text prompts) ──
    with gr.Accordion("Custom Moves & Actions (Text Prompts)", open=False, elem_classes=["fe-ca-accordion"]):
        gr.Markdown(
            "Write your own moves the same way the built-in skills work: the **Action Prompt Text** is "
            "sent to Iris as the action caption. **Tap** plays the move for *Duration* blocks (a new tap "
            "interrupts it); **Hold** stays active while its key / gamepad input / button is held. "
            "Trigger moves with their keyboard key, the **Moves** buttons under the prompt box, or any "
            "gamepad input bound in **Gamepad Controls**. Moves are saved to **web_client/custom_actions.json** "
            "and included in custom presets + exports.",
            elem_classes=["fe-ca-help"],
        )
        custom_action_editing_id = gr.State(None)
        with gr.Row(elem_classes=["fe-ca-row"]):
            custom_action_select = gr.Dropdown(
                choices=custom_action_choices(_INITIAL_CUSTOM_ACTIONS),
                value=None,
                label="Saved moves / actions (select to edit)",
                interactive=True,
                scale=3,
            )
            custom_action_new_btn = gr.Button("New Move/Action", variant="secondary", scale=1)
        with gr.Row(elem_classes=["fe-ca-row"]):
            custom_action_name = gr.Textbox(label="Action Name", placeholder="e.g. Spin Attack", max_lines=1, scale=3)
            custom_action_mode = gr.Radio(
                choices=list(CUSTOM_ACTION_MODES), value="tap", label="Mode", scale=2,
            )
            custom_action_key = gr.Textbox(
                label="Keyboard Key (optional)", placeholder="E, Q, F, 1-9", max_lines=1, scale=1,
            )
            custom_action_duration = gr.Slider(
                label="Duration (blocks, tap)", value=DEFAULT_DURATION_BLOCKS,
                minimum=1, maximum=20, step=1, scale=2,
            )
        custom_action_prompt = gr.Textbox(
            label="Action Prompt Text (what the character does)",
            placeholder="e.g. The character performs a fast 360-degree spinning sword slash.",
            lines=3,
        )
        with gr.Row(elem_classes=["fe-ca-row"]):
            custom_action_save_btn = gr.Button("Save Move/Action", variant="primary")
            custom_action_delete_btn = gr.Button("Delete Move/Action", variant="stop")

    # ── Gamepad: visual input binder (built entirely by key_handler.js) ──
    with gr.Accordion("Gamepad Controls & Visual Input Binder", open=False, elem_classes=["fe-gp-accordion"]):
        gr.HTML(_GAMEPAD_BINDER_HTML)

    # ── Debug panel: hidden by default; toggle from the frontend with Ctrl+D (see key_handler.js / theme .fe-debug-panel)──
    with gr.Column(elem_classes=["fe-debug-panel"]):
        with gr.Row(elem_classes=["fe-meta-below-row", "fe-debug-panel__row"]):
            with gr.Column(scale=1, min_width=0, elem_classes=["fe-meta-slot-3-wrap"]):
                status_output = gr.Markdown(
                    value="**[Frontend debug only]** The model is not loaded; the UI is fully usable." if DEBUG_FRONTEND_ONLY else "**Loading the model…** Awaken your world will become available once loading finishes.",
                    elem_classes=["fe-status", "fe-status-inline", "fe-meta-slot-3"],
                )
            with gr.Column(scale=1, min_width=0, elem_classes=["fe-meta-slot-4-wrap", "fe-vae-hud-wrap"]):
                current_prompt_display = gr.Markdown(
                    value=format_current_prompt_md(INITIAL_PROMPT),
                    elem_classes=["fe-current-prompt", "fe-status-inline"],
                )

    model_ready_timer = gr.Timer(2)
    model_ready_timer.tick(
        fn=check_model_ready_ui,
        inputs=[],
        outputs=[status_output, update_btn, overlay_label],
    )
    model_ready_timer.tick(
        fn=world_ui.world_status_tick,
        inputs=[],
        outputs=[world_status],
        queue=False,
    )

    # ── G. Event bindings ───────────────────────────────────────────────────────────
    stream_event = update_btn.click(
        fn=on_click_update_prompt,
        inputs=[prompt_input],
        outputs=[image_output, status_output, current_prompt_display, update_btn, overlay_label, progress_bar],
    ).then(
        fn=show_completion_toast,
        inputs=[],
        outputs=[],
    )

    _world_panel_outputs = [
        world_title, location_select, location_preview, location_info,
        snapshot_select, snapshot_preview, snapshot_info,
    ]
    _stream_outputs = [image_output, status_output, current_prompt_display, update_btn, overlay_label, progress_bar]

    ref_gallery.select(
        fn=on_ref_gallery_select,
        inputs=None,
        outputs=[
            prompt_input,
            image_output,
            example_selection,
            *example_skill_buttons,
            *char_ref_images,
            use_char_refs_checkbox,
            preset_name_input,
            custom_actions_bar,
            custom_action_select,
        ],
    ).then(fn=world_ui.refresh_world_panel, inputs=[], outputs=_world_panel_outputs)

    save_preset_btn.click(
        fn=on_save_preset,
        inputs=[preset_name_input, prompt_input],
        outputs=[ref_gallery, preset_name_input],
        queue=False,
    ).then(fn=world_ui.refresh_world_panel, inputs=[], outputs=_world_panel_outputs)

    delete_preset_btn.click(
        fn=on_delete_preset,
        inputs=[],
        outputs=[ref_gallery, preset_name_input],
        queue=False,
    ).then(fn=world_ui.refresh_world_panel, inputs=[], outputs=_world_panel_outputs)

    export_preset_btn.click(
        fn=on_export_preset,
        inputs=[],
        outputs=[export_preset_file],
        queue=False,
    )

    import_preset_btn.upload(
        fn=on_import_preset,
        inputs=[import_preset_btn],
        outputs=[ref_gallery, preset_name_input],
        queue=False,
    )

    live_event_input.submit(
        fn=on_live_event_submit,
        inputs=[live_event_input, live_event_hold],
        outputs=[live_event_input, live_event_status],
        queue=False,
    )
    live_send_btn.click(
        fn=on_live_event_submit,
        inputs=[live_event_input, live_event_hold],
        outputs=[live_event_input, live_event_status],
        queue=False,
    )
    live_clear_btn.click(
        fn=on_live_event_clear,
        inputs=[],
        outputs=[live_event_status],
        queue=False,
    )
    live_event_hold.change(
        fn=on_live_event_hold_toggle,
        inputs=[live_event_hold],
        outputs=[live_event_status],
        queue=False,
    )
    live_event_timer = gr.Timer(0.75)
    live_event_timer.tick(
        fn=live_event_status_tick,
        inputs=[],
        outputs=[live_event_status],
        queue=False,
    )
    live_world_input.submit(
        fn=on_live_world_apply,
        inputs=[live_world_input],
        outputs=[live_world_input, live_world_status],
        queue=False,
    )
    live_world_apply_btn.click(
        fn=on_live_world_apply,
        inputs=[live_world_input],
        outputs=[live_world_input, live_world_status],
        queue=False,
    )
    live_world_reset_btn.click(
        fn=on_live_world_reset,
        inputs=[],
        outputs=[live_world_input, live_world_status],
        queue=False,
    )
    live_world_timer = gr.Timer(0.75)
    live_world_timer.tick(
        fn=live_world_status_tick,
        inputs=[],
        outputs=[live_world_status],
        queue=False,
    )

    record_mp4_checkbox.input(
        fn=on_record_mp4_toggle,
        inputs=[record_mp4_checkbox],
        outputs=[],
        queue=False,
    )

    custom_ref_upload.upload(
        fn=on_custom_ref_upload,
        inputs=[custom_ref_upload],
        outputs=[image_output],
    ).then(fn=world_ui.refresh_world_panel, inputs=[], outputs=_world_panel_outputs)

    # ── World Persistence & Progress Snapshots ──
    demo.load(fn=world_ui.refresh_world_panel, inputs=[], outputs=_world_panel_outputs)
    # The panel starts collapsed and Gradio renders its contents lazily, so refresh the
    # lists whenever it is opened (also picks up saves made since the page loaded).
    world_accordion.expand(fn=world_ui.refresh_world_panel, inputs=[], outputs=_world_panel_outputs)
    persistence_checkbox.input(
        fn=world_ui.on_persistence_toggle, inputs=[persistence_checkbox], outputs=[world_status],
    )
    auto_recall_checkbox.input(
        fn=world_ui.on_auto_recall_toggle, inputs=[auto_recall_checkbox], outputs=[], queue=False,
    )
    restore_prompt_checkbox.input(
        fn=world_ui.on_restore_prompt_toggle, inputs=[restore_prompt_checkbox], outputs=[], queue=False,
    )
    sector_size_slider.release(
        fn=world_ui.on_sector_size_change, inputs=[sector_size_slider], outputs=[world_status], queue=False,
    )
    pin_location_btn.click(
        fn=world_ui.on_pin_location, inputs=[pin_name_input],
        outputs=[location_select, location_preview, location_info, pin_name_input],
    )
    location_select.input(
        fn=world_ui.on_location_select, inputs=[location_select],
        outputs=[location_preview, location_info],
    )
    recall_location_btn.click(
        fn=world_ui.on_recall_location, inputs=[location_select, prompt_input],
        outputs=[prompt_input, image_output, world_status],
    )
    delete_location_btn.click(
        fn=world_ui.on_delete_location, inputs=[location_select],
        outputs=[location_select, location_preview, location_info],
    )
    clear_locations_btn.click(
        fn=world_ui.on_clear_locations, inputs=[world_confirm],
        outputs=[location_select, location_preview, location_info],
        js="(confirmed) => [confirm('Delete ALL saved locations for this world? This cannot be undone.')]",
    )
    save_snapshot_btn.click(
        fn=world_ui.on_save_snapshot, inputs=[snapshot_name_input, include_exact_checkbox],
        outputs=[snapshot_select, snapshot_preview, snapshot_info, snapshot_name_input],
    )
    snapshot_select.input(
        fn=world_ui.on_snapshot_select, inputs=[snapshot_select],
        outputs=[snapshot_preview, snapshot_info],
    )
    resume_event = load_snapshot_btn.click(
        fn=world_ui.on_load_snapshot, inputs=[snapshot_select],
        outputs=[prompt_input, image_output, persistence_checkbox, custom_actions_bar,
                 custom_action_select, world_status, resume_start_now],
    ).then(
        fn=world_ui.resume_stream_if_ready, inputs=[prompt_input, resume_start_now], outputs=_stream_outputs,
    ).then(fn=show_completion_toast, inputs=[], outputs=[])
    delete_snapshot_btn.click(
        fn=world_ui.on_delete_snapshot, inputs=[snapshot_select, world_confirm],
        outputs=[snapshot_select, snapshot_preview, snapshot_info],
        js="(snapshotId, confirmed) => [snapshotId, confirm('Delete this Progress Snapshot? This cannot be undone.')]",
    )

    for slot, image in zip(CHAR_REF_SLOTS, char_ref_images):
        image.input(
            fn=partial(on_char_ref_slot_change, slot),
            inputs=[image],
            outputs=[use_char_refs_checkbox],
            queue=False,
        )

    use_char_refs_checkbox.input(
        fn=on_use_char_refs_toggle,
        inputs=[use_char_refs_checkbox],
        outputs=[use_char_refs_checkbox],
        queue=False,
    )

    clear_char_refs_btn.click(
        fn=on_clear_all_char_refs,
        inputs=[],
        outputs=[*char_ref_images, use_char_refs_checkbox],
        queue=False,
    )

    _custom_action_form_outputs = [
        custom_action_editing_id,
        custom_action_name,
        custom_action_mode,
        custom_action_key,
        custom_action_duration,
        custom_action_prompt,
    ]

    custom_action_select.input(
        fn=on_custom_action_select,
        inputs=[custom_action_select],
        outputs=_custom_action_form_outputs,
        queue=False,
    )

    custom_action_new_btn.click(
        fn=on_custom_action_new,
        inputs=[],
        outputs=[custom_action_select, *_custom_action_form_outputs],
        queue=False,
    )

    custom_action_save_btn.click(
        fn=on_custom_action_save,
        inputs=[
            custom_action_editing_id,
            custom_action_name,
            custom_action_mode,
            custom_action_key,
            custom_action_duration,
            custom_action_prompt,
        ],
        outputs=[custom_actions_bar, custom_action_select, *_custom_action_form_outputs],
        queue=False,
    )

    custom_action_delete_btn.click(
        fn=on_custom_action_delete,
        inputs=[custom_action_editing_id, custom_action_select],
        outputs=[custom_actions_bar, custom_action_select, *_custom_action_form_outputs],
        queue=False,
    )

    for slot, button in enumerate(example_skill_buttons):
        button.click(fn=partial(on_example_skill, slot), inputs=[example_selection], queue=False)

    stop_btn.click(
        fn=on_stop,
        outputs=_stream_outputs,
        cancels=[stream_event, resume_event],
    )
    # Side strip: Stop = same as Seal (stop live video, keep the model loaded, tidy memory).
    side_stop_btn.click(
        fn=on_stop,
        outputs=_stream_outputs,
        cancels=[stream_event, resume_event],
    )
    # Kill = shut the Iris process down (POST /iris/kill from key_handler.js, which asks
    # for confirmation and shows the shutdown message). Pure JS so it works even if the
    # Gradio queue is busy or stuck.
    side_kill_btn.click(fn=None, js="() => { if (window.irisKill) { window.irisKill(); } }")

    key_state_input.change(
        fn=on_key_update,
        inputs=[key_state_input],
        outputs=[],
        concurrency_limit="default",
        concurrency_id="key_update",
    )

demo.queue(default_concurrency_limit=2)


def _kill_cleanup():
    """Best-effort tidy-up right before the Kill exit (saves pending locations, stops workers)."""
    state.is_running = False
    try:
        state.locations.flush(timeout=min(2.0, float(SHUTDOWN_GRACE_SECONDS)))
    except Exception:
        pass
    try:
        from abot_world.iris.utils.memory_hygiene import run_exit_cleanup
        run_exit_cleanup()
    except Exception:
        pass


def install_loading_routes(server_app) -> None:
    """Plain JSON routes outside Gradio's queue, so they answer instantly even mid-load."""
    from fastapi.responses import JSONResponse

    def _loading_status():
        return JSONResponse(loading_progress.status_payload(state), headers={"Cache-Control": "no-store"})

    def _kill():
        scheduled = loading_progress.schedule_kill(state, cleanup_fn=_kill_cleanup)
        payload = loading_progress.status_payload(state, include_memory=False)
        payload["kill_scheduled"] = scheduled
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    server_app.add_api_route(loading_progress.STATUS_ROUTE, _loading_status, methods=["GET"])
    server_app.add_api_route(loading_progress.KILL_ROUTE, _kill, methods=["POST"])

# ── H. Main entry + launch ─────────────────────────────────────────────────────
if __name__ == "__main__":
    # docker stop (SIGTERM) / Ctrl+C -> graceful shutdown + compile-worker cleanup.
    _install_exit_cleanup()
    _log_memory("process start")
    if DEBUG_FRONTEND_ONLY:
        state.model_ready = True
        loading_progress.tracker.mark_ready()
    else:
        def _load_pipeline_background():
            """Load the model in the background, then set state.model_ready so the Timer can enable Awaken your world."""
            print("[INIT] Loading pipeline in background...")
            loading_progress.tracker.start()
            try:
                with _init_lock:
                    get_pipeline(
                        vae_type=VAE_TYPE,
                        use_fp8_gemm=USE_FP8_GEMM,
                        quant_type=QUANT_TYPE,
                    )
            except BaseException as exc:  # shown in the loading bar instead of dying silently
                import traceback
                traceback.print_exc()
                loading_progress.tracker.mark_error(f"{type(exc).__name__}: {exc}")
                print("[INIT] Pipeline failed to load; see the error above.", flush=True)
                return
            state.model_ready = True
            loading_progress.tracker.mark_ready()
            print("[INIT] Pipeline ready. Awaken your world is now available.")

        threading.Thread(target=_load_pipeline_background, daemon=True).start()
        print("[INIT] Web UI starting (model loads in background).")

    try:
        server_app, _local_url, _share_url = demo.launch(
            server_name=SERVER_NAME,
            server_port=SERVER_PORT,
            js=_KEY_HANDLER_JS,
            css=_COMBINED_CSS,
            footer_links=[],  # Hide the default Gradio footer (API / Built with Gradio / Settings)
            # Location / snapshot previews may live outside the project folder (ABOT_WORLD_SAVES_DIR).
            allowed_paths=[str(WORLD_SAVES_DIR)],
            prevent_thread_lock=True,  # add the loading-status / kill routes, then block below
        )
        install_loading_routes(server_app)
        demo.block_thread()
    except KeyboardInterrupt:
        pass
    finally:
        state.is_running = False
        state.locations.flush(timeout=SHUTDOWN_GRACE_SECONDS)
        # Give worker threads up to SHUTDOWN_GRACE_SECONDS to exit, then force-kill the process
        # (GPU inference threads cannot be interrupted; os._exit is the only reliable way to exit)
        def _force_exit():
            time.sleep(SHUTDOWN_GRACE_SECONDS)
            os._exit(0)
        threading.Thread(target=_force_exit, daemon=True).start()

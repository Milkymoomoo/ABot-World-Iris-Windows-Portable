"""
web_client/inference.py — Inference worker, streaming generation control, and Gradio callbacks.
"""
import os
import time
import traceback
import queue
import threading
from datetime import datetime
from pathlib import Path

import imageio
import numpy as np
import torch
import gradio as gr
from PIL import Image

from web_client.config import (
    WEB_DIR, STREAM_HEIGHT, STREAM_WIDTH, DEFAULT_REF_IMAGE, DEBUG_FRONTEND_ONLY,
    LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH,
    FRAME_QUEUE_SIZE, QUEUE_POLL_TIMEOUT, WORKER_JOIN_TIMEOUT,
    VAE_TYPE, USE_FP8_GEMM, QUANT_TYPE, OUTPUT_DIR, VIDEO_FPS, VIDEO_CODEC, VIDEO_QUALITY,
    MAX_BLOCKS, FRAMES_PER_BLOCK, FIRST_BLOCK_FRAMES, WORLD_SAVES_DIR,
)
from web_client.state import state
from web_client.example_scenes import EXAMPLE_SCENES, ExampleSkill
from abot_world.iris.interactive_loader import get_pipeline, decode_block_to_frames, _init_lock
from abot_world.iris.utils.memory_hygiene import log_memory, trim_cpu_memory
from web_client.ui_helpers import format_current_prompt_md, format_status_md, format_progress_bar_html
from web_client.loading_progress import tracker as loading_tracker, stop_status_message
from abot_world.iris.utils.action_conditions import ActionConditions
from web_client.custom_actions import select_local_caption  # noqa: F401  (re-exported / tests)
from web_client.live_event import resolve_block_local_prompt
from web_client.world_memory import config_fingerprint
from web_client.world_runtime import apply_resume, describe_world, recall_location

_SENTINEL = None  # worker end sentinel
MIN_SLEEP = 0.005  # 5ms: skips sleeps shorter than this to reduce scheduler jitter

CHAR_REF_SLOT_NAMES = ("head", "front", "left", "right", "back")
CHAR_REF_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif")
# Directory with no slot files; passing it masks all 5 character-ref slots to zeros.
EMPTY_CHARACTER_REF_DIR = WEB_DIR / "custom_refs" / "_empty_character_refs"


def _char_ref_dir_has_files(ref_dir: Path) -> bool:
    """True if at least one head/front/left/right/back image exists in ref_dir."""
    if not ref_dir.is_dir():
        return False
    for name in CHAR_REF_SLOT_NAMES:
        for ext in CHAR_REF_IMAGE_EXTS:
            for variant in (ext, ext.upper()):
                if (ref_dir / f"{name}{variant}").is_file():
                    return True
    return False


def _resolve_character_ref_dir(ref_image_path: str | None, example=None) -> str:
    """Pick the directory passed to pipeline.set_ref_latent_mask_from_exists_paths().

    Custom character refs win when the checkbox is on and at least one slot file
    exists. Preset worlds otherwise keep their built-in reference_dir. A custom
    starting image without character refs uses an empty directory so all 5 slots
    are masked to zeros (never a preset character, even on an MD5 collision).
    """
    if example is None and ref_image_path:
        example = EXAMPLE_SCENES.get(ref_image_path)
    custom_dir = Path(state.custom_char_ref_dir) if state.custom_char_ref_dir else None
    if state.use_custom_char_refs and custom_dir is not None and _char_ref_dir_has_files(custom_dir):
        return str(custom_dir)
    if example is not None:
        return str(example.reference_dir)
    return str(EMPTY_CHARACTER_REF_DIR)


def _apply_character_refs(pipeline, device, ref_image_path: str | None, example=None,
                          ref_dir_override: str | None = None) -> str:
    """Encode the 5-slot character references into the pipeline KV condition.

    ``ref_dir_override`` (a Progress Snapshot's saved ``refs/`` folder) wins so a
    resumed world uses exactly the character views it was saved with.
    """
    ref_dir = ref_dir_override or _resolve_character_ref_dir(ref_image_path, example)
    print(f"[REF] Using character ref dir: {ref_dir}", flush=True)
    pipeline.set_ref_latent_mask_from_exists_paths(ref_dir=str(ref_dir), device=device)
    return ref_dir




# ── Worker ───────────────────────────────────────────────────────────────────

CUSTOM_PRESETS_DIR = WEB_DIR / "custom_presets"


def current_world() -> tuple[str, str]:
    """(world_key, display name) of the world selected in Explore Parallel Worlds."""
    return describe_world(
        custom_preset_id=state.selected_custom_preset_id,
        ref_image_path=state.ref_image_path,
        custom_presets_dir=CUSTOM_PRESETS_DIR,
    )


def queue_frames(frame_queue, item) -> bool:
    """Put into the bounded frame queue without hanging once the stream stops."""
    while True:
        try:
            frame_queue.put(item, timeout=QUEUE_POLL_TIMEOUT)
            return True
        except queue.Full:
            if not state.is_running:
                return False


def _put_sentinel(frame_queue) -> None:
    """Tell start_stream the worker is done (it may already have stopped reading)."""
    deadline = time.monotonic() + WORKER_JOIN_TIMEOUT
    while time.monotonic() < deadline:
        try:
            frame_queue.put(_SENTINEL, timeout=QUEUE_POLL_TIMEOUT)
            return
        except queue.Full:
            if not state.is_running:
                try:
                    frame_queue.get_nowait()  # consumer is gone; make room
                except queue.Empty:
                    pass


def _session_limit_reached(pipeline, num_fpb: int, latent_limit) -> bool:
    if latent_limit is None or pipeline.current_start_frame + num_fpb <= latent_limit:
        return False
    state.session_end_reason = (
        f"This model config uses absolute positions, so one session can hold at most "
        f"{latent_limit} latent frames. Seal and Awaken your world to keep playing."
    )
    return True


def _handle_location_decision(decision, pipeline, device, frames, frame_queue, prompt):
    """Auto-save a new area or recall a saved one (worker thread, between blocks)."""
    locations = state.locations
    memory = state.stream_memory
    if decision.kind == "capture":
        with memory.lock:
            latents = memory.last_block.clone() if memory.last_block is not None else None
        locations.save_async(
            sector=locations.sector(), frame=frames[-1] if frames else None, latents=latents,
            frame_index=state.frame_count, prompt=state.shared_prompt,
            fingerprint=memory.fingerprint,
        )
        return
    record = decision.record
    recalled_frames, how = recall_location(
        pipeline, locations.store(), record, fingerprint=memory.fingerprint,
        height=STREAM_HEIGHT, width=STREAM_WIDTH, device=device,
        decode_fn=decode_block_to_frames, memory=memory,
    )
    locations.mark_recalled(record)
    print(f"[WORLD] {locations.recalled_label} using {how}", flush=True)
    if locations.restore_prompt and record.prompt and record.prompt != state.shared_prompt:
        state.shared_prompt = record.prompt
    if recalled_frames:
        state.frame_count += len(recalled_frames)
        memory.frame_count = state.frame_count
        queue_frames(frame_queue, (recalled_frames, 0.0, prompt, time.monotonic()))


def _inference_worker(pipeline, noise, device, frame_queue, num_fpb, example_skill: ExampleSkill | None = None):
    """Runs in a background thread: generates blocks and pushes
    (frames, block_elapsed) tuples into frame_queue.
    Each block updates the action condition with set_act(..., height, width, num_frames, device) before generating.

    Sessions are unlimited unless ABOT_MAX_BLOCKS sets a cap: the loop runs until
    Seal. Memory stays flat: the KV window and decoder caches are fixed-size,
    frames go through a 1-slot queue, and StreamMemory keeps only the latent
    window (at most local_attn_size frames).
    """
    from web_client.config import MAX_BLOCKS
    from web_client.keyboard import _sample_key_snapshot  # avoid a circular import
    current_prompt = state.shared_prompt
    current_local = ""
    actions = ActionConditions()
    custom_runner = state.custom_action_runner
    custom_runner.cancel()
    memory = state.stream_memory
    locations = state.locations
    tasks = state.worker_tasks
    latent_limit = pipeline.max_stream_latent_frames()  # None = unlimited (relative RoPE)

    try:
        while state.is_running and (MAX_BLOCKS <= 0 or state.block_count < MAX_BLOCKS):
            # Snapshot saves / location recalls requested from the UI run here, between blocks.
            tasks.run_pending(pipeline, device, frame_queue)
            if not state.is_running or _session_limit_reached(pipeline, num_fpb, latent_limit):
                break
            sp = state.shared_prompt

            key_snapshot, held, tapped, held_custom, tapped_custom = _sample_key_snapshot()
            # Live Prompt Switch beats body captions and is not canceled by WASD/IJKL.
            # A freshly tapped custom move or preset skill replaces the live event.
            _, body_caption = actions.step(held, tapped)
            local, custom_is_tap, live_caption, skill_caption, custom_caption = resolve_block_local_prompt(
                state.live_event,
                custom_runner,
                example_skill,
                held=held,
                tapped=tapped,
                held_custom=held_custom,
                tapped_custom=tapped_custom,
                body_caption=body_caption,
            )

            if state.reset_world_requested:
                # "Reshape your world": re-pin character refs and reset the KV cache to frame 0
                state.reset_world_requested = False
                print(">>> reshape: re-applying prompts, character refs, and first frame", flush=True)
                pipeline.set_condition_text(sp, local, device=device)
                current_prompt, current_local = sp, local
                _apply_character_refs(pipeline, device, state.ref_image_path)
                pipeline.reset_stream(batch_size=1, dtype=torch.bfloat16, device=device, initial_latent=None)
                pipeline.set_first_frame_latent(
                    state.ref_image_path or DEFAULT_REF_IMAGE,
                    height=STREAM_HEIGHT, width=STREAM_WIDTH, device=device,
                )
                memory.clear_window()
                locations.begin_session()
                trim_cpu_memory(cuda=False)  # drop the old world's leftover CPU buffers
                print(">>> reshape done", flush=True)
            elif sp != current_prompt or local != current_local:
                pipeline.set_condition_text(sp, local, device=device)
                current_prompt, current_local = sp, local
            block_start = time.monotonic()

            lat_block = None
            while lat_block is None:
                pipeline.set_act(
                    key_snapshot,
                    height=STREAM_HEIGHT, width=STREAM_WIDTH,
                    num_frames=num_fpb, device=device,
                )

                lat_block = pipeline.generate_next_block(noise)
                noise = torch.randn_like(noise)

            frames = decode_block_to_frames(pipeline, lat_block)
            memory.record_latents(lat_block, key_snapshot, block_frames=num_fpb)
            memory.local_caption = local
            if live_caption:
                state.live_event.advance()
            if custom_is_tap:
                custom_runner.advance()
            if skill_caption and not custom_caption:
                example_skill.advance()
            block_end = time.monotonic()
            block_elapsed = block_end - block_start

            state.block_count += 1
            state.frame_count += len(frames)
            memory.block_count, memory.frame_count = state.block_count, state.frame_count
            queue_frames(frame_queue, (frames, block_elapsed, current_prompt, block_end))

            decision = locations.on_block(key_snapshot, running="Shift" in held)
            if decision is not None:
                try:
                    _handle_location_decision(decision, pipeline, device, frames, frame_queue, current_prompt)
                except Exception as exc:  # a bad save must never end the session
                    locations.last_error = f"Location {decision.kind} failed: {exc}"
                    print(f"[WORLD] {locations.last_error}", flush=True)
                    traceback.print_exc()

        if state.is_running and MAX_BLOCKS > 0 and state.block_count >= MAX_BLOCKS:
            started = time.monotonic()
            frames = decode_block_to_frames(pipeline, None, final=True)
            ended = time.monotonic()
            if frames:
                state.frame_count += len(frames)
                queue_frames(frame_queue, (frames, ended - started, current_prompt, ended))

    except Exception as e:
        state.worker_error = str(e)
        print("[ERROR] inference worker failed:", flush=True)
        traceback.print_exc()
    finally:
        # Finish UI requests that arrived during the last block while the KV
        # window is still intact (start_stream resets it after this thread ends).
        tasks.run_pending(pipeline, device, None)
        # A finite cap (ABOT_MAX_BLOCKS) or model limit is a normal finish; Seal is "stopped".
        capped = MAX_BLOCKS > 0 and state.block_count >= MAX_BLOCKS
        if state.worker_error is None and (capped or state.session_end_reason):
            state.completion_status = "completed"
        else:
            state.completion_status = "stopped"
        _put_sentinel(frame_queue)


# ── Stream control ───────────────────────────────────────────────────────────


def _btn_update():
    """Compute the button value and interactive state from global status."""
    if not state.model_ready and not DEBUG_FRONTEND_ONLY:
        return gr.update(value="Awaken your world", interactive=False)
    if state.is_stopping:
        return gr.update(value="Stopping...", interactive=False)
    if state.is_running:
        return gr.update(value="Reshape your world", interactive=not state.waiting_for_new_frames)
    return gr.update(value="Awaken your world", interactive=True)


def on_record_mp4_toggle(checked: bool):
    """Enable or disable session MP4 recording. Default is off (no SSD writes)."""
    state.record_mp4 = bool(checked)


def update_state(prompt: str, ref_image_path=None):
    """Steer the live world mid-play (while a stream is already running).

    Only updates state.shared_prompt so the worker hits
    ``pipeline.set_condition_text(...)`` and continues in place. This does
    *not* reset the KV cache or jump back to frame 0 — use Seal your world
    then Awaken your world for a full reset to the starting image and
    character refs.

    waiting_for_new_frames / played_frame_count match stock behavior: the
    Reshape button is briefly disabled until the next block arrives (to
    avoid click spam) and the progress count restarts. The viewport keeps
    showing live frames and is not blanked or frozen.
    """
    prompt = (prompt or "").strip()
    state.live_world.set_baseline(prompt, clear_overlay=True)
    state.shared_prompt = prompt
    state.live_event.clear()
    state.waiting_for_new_frames = True
    state.played_frame_count = 0
    status_data = state.get_status_data(state.shared_prompt)
    status_md = format_status_md(status_data)
    prompt_md = format_current_prompt_md(state.shared_prompt)
    return (
        status_md,
        prompt_md,
        _btn_update(),
    )


def start_stream(prompt: str, ref_image_path=None, vae_type: str | None = None, use_fp8_gemm: bool | None = None):
    """Start streaming generation and yield (frame, status, current_prompt_md, btn_update, overlay_visible) frame by frame."""
    prompt = prompt.strip()
    state.live_world.set_baseline(prompt, clear_overlay=True)
    state.shared_prompt = prompt
    state.live_event.clear()
    resume_plan, state.resume_plan = state.resume_plan, None
    start_override, state.start_override = state.start_override, None
    state.session_end_reason = None
    state.world_hud_label = ""
    example = EXAMPLE_SCENES.get(ref_image_path)
    example_skill = ExampleSkill(example) if example else None
    state.example_skill = example_skill
    state.is_running = True
    state.played_frame_count = 0
    state.reset_world_requested = False
    state.reset_stats()

    # Initialize variables (so the except block can access them)
    video_path = None
    thumbnail_path = None
    video_writer = None
    first_frame_saved = False
    first_frame_yielded = False  # tracks whether the first frame has been yielded, used to hide the overlay
    total_frames = 0  # finite cap only: decoded frame count for MAX_BLOCKS; stays 0 when unlimited

    def _open_session_recorder():
        """Create an MP4 writer and thumbnail path. Call only when recording is on."""
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        v_path = str(OUTPUT_DIR / f"stream_{ts}.mp4")
        t_path = str(OUTPUT_DIR / f"stream_{ts}.png")
        writer = imageio.get_writer(
            v_path,
            fps=VIDEO_FPS,
            format="FFMPEG",
            codec="libx264",
            ffmpeg_params=[
                "-crf", "18",          # visually lossless
                "-preset", "fast",# higher compression, slower encode
                "-pix_fmt", "yuv420p",  # matches x264rgb
            ],
        )
        state.current_video_writer = writer
        state.current_video_path = v_path
        state.current_thumbnail_path = t_path
        return v_path, t_path, writer

    def _close_session_recorder(writer, v_path, t_path, thumb_saved):
        """Finalize the current MP4 (if any) and clear writer state."""
        if writer is None:
            return
        try:
            writer.close()
            if not thumb_saved and v_path and Path(v_path).exists():
                try:
                    reader = imageio.get_reader(v_path)
                    first_frame = reader.get_data(0)
                    reader.close()
                    img = Image.fromarray(first_frame)
                    img.save(t_path)
                except Exception:
                    try:
                        ref_img_path = state.ref_image_path or DEFAULT_REF_IMAGE
                        if Path(ref_img_path).exists():
                            import shutil
                            shutil.copy(ref_img_path, t_path)
                    except Exception:
                        pass
        except Exception:
            pass
        state.current_video_writer = None
        state.current_video_path = None
        state.current_thumbnail_path = None
        state.invalidate_video_cache()

    # Only create an MP4 / thumbnail when the user has recording turned on.
    if state.record_mp4:
        video_path, thumbnail_path, video_writer = _open_session_recorder()

    _vae_type = VAE_TYPE if vae_type is None else str(vae_type)
    fp8 = USE_FP8_GEMM if use_fp8_gemm is None else bool(use_fp8_gemm)
    with _init_lock:
        pipeline, config, device = get_pipeline(
            vae_type=_vae_type,
            use_fp8_gemm=fp8,
            quant_type=QUANT_TYPE,
        )

    num_fpb = int(getattr(
        config, "num_frame_per_block",
        getattr(config, "model_kwargs", {}).get("num_frame_per_block", 1),
    ))
    _vae_for_shape = pipeline.encoder if pipeline.encoder is not None else pipeline.vae
    vae_upsampling_factor = getattr(_vae_for_shape, "upsampling_factor", 8)
    latent_channels = _vae_for_shape.z_dim
    latent_height = STREAM_HEIGHT // vae_upsampling_factor
    latent_width = STREAM_WIDTH // vae_upsampling_factor
    noise = torch.randn([1, num_fpb, latent_channels, latent_height, latent_width], device=device, dtype=torch.bfloat16)

    state.ref_image_path = ref_image_path if ref_image_path else None
    final_ref_image = state.ref_image_path or DEFAULT_REF_IMAGE
    world_key, _world_name = current_world()
    if resume_plan is not None and resume_plan.world_key != world_key:
        gr.Info("The loaded snapshot belongs to a different world, so this world starts fresh.")
        resume_plan = None
    if start_override is not None and start_override.get("world_key") != world_key:
        start_override = None

    fingerprint = config_fingerprint(
        config_name=Path(os.environ.get("ABOTWORLD_CONFIG", "") or "model_inference.yaml").name,
        height=STREAM_HEIGHT, width=STREAM_WIDTH, latent_channels=latent_channels,
        latent_height=latent_height, latent_width=latent_width,
        local_attn_size=int(pipeline.local_attn_size), num_frame_per_block=num_fpb,
        vae_type=_vae_type,
    )
    ref_override = None
    if resume_plan is not None:
        ref_override = str(resume_plan.refs_dir if _char_ref_dir_has_files(resume_plan.refs_dir)
                           else EMPTY_CHARACTER_REF_DIR)

    pipeline.torch_dtype = torch.bfloat16
    print(">>> set_prompts start", flush=True)
    pipeline.conditional_dict = None
    pipeline.set_condition_text(prompt, device=device)
    print(">>> set_prompts done", flush=True)
    print(">>> set_ref start", flush=True)
    ref_dir_used = _apply_character_refs(pipeline, device, final_ref_image, example, ref_override)
    print(">>> set_ref done", flush=True)
    memory = state.stream_memory
    with memory.lock:  # waits for a snapshot export of the previous stream to finish
        window_frames = pipeline.local_attn_size if pipeline.local_attn_size > 0 else num_fpb * 7
        memory.begin(pipeline=pipeline, window_frames=window_frames, fingerprint=fingerprint,
                     world_key=world_key, ref_dir=ref_dir_used)
    pipeline.reset_stream(batch_size=1, dtype=torch.bfloat16, device=device, initial_latent=None)

    def _reset():
        pipeline.reset_stream(batch_size=1, dtype=torch.bfloat16, device=device, initial_latent=None)

    warm_frames = []
    start_pose = None
    if resume_plan is not None:
        print(f">>> resume snapshot '{resume_plan.record.name}' start", flush=True)
        warm_frames, mode, message = apply_resume(
            pipeline, resume_plan, fingerprint=fingerprint, height=STREAM_HEIGHT,
            width=STREAM_WIDTH, device=device, decode_fn=decode_block_to_frames,
            memory=memory, reset_fn=_reset,
        )
        start_pose = resume_plan.pose
        state.world_hud_label = f"Resumed: {resume_plan.record.name}"
        gr.Info(message)
        print(f">>> resume done ({mode}): {message}", flush=True)
    else:
        start_image = final_ref_image
        if start_override is not None:
            start_image = start_override["image"]
            start_pose = start_override.get("pose")
            state.world_hud_label = f"Started at: {start_override.get('name', 'saved place')}"
        print(">>> set_first_frame_latent start", flush=True)
        pipeline.set_first_frame_latent(
            start_image,
            height=STREAM_HEIGHT, width=STREAM_WIDTH, device=device,
        )
        print(">>> set_first_frame_latent done", flush=True)

    state.locations.configure(WORLD_SAVES_DIR, world_key)
    state.locations.begin_session(start_pose)
    if resume_plan is not None:
        for key in ("block_count", "frame_count"):
            setattr(state, key, resume_plan.counts.get(key, 0))
        memory.block_count, memory.frame_count = state.block_count, state.frame_count
        memory.total_played = resume_plan.counts.get("played_frame_count", 0)
        state.played_frame_count = memory.total_played

    frame_queue = queue.Queue(maxsize=FRAME_QUEUE_SIZE)
    if warm_frames:
        state.frame_count += len(warm_frames)
        frame_queue.put((warm_frames, 0.0, prompt, time.monotonic()))
    worker = threading.Thread(
        target=_inference_worker,
        args=(pipeline, noise, device, frame_queue, num_fpb, example_skill),
        daemon=True,
    )
    worker.start()

    try:
        while True:
            try:
                item = frame_queue.get(timeout=QUEUE_POLL_TIMEOUT)
            except queue.Empty:
                if not state.is_running:
                    break
                continue

            if item is _SENTINEL:
                if getattr(state, "worker_error", None):
                    state.is_running = False
                    yield (
                        gr.skip(),
                        f"**Error**:{state.worker_error}",
                        format_current_prompt_md(state.shared_prompt),
                        _btn_update(),
                        gr.update(visible=False),
                        "",
                    )
                    state.worker_error = None
                break

            frames, block_elapsed, current_prompt, block_end = item
            # Finite cap only: expected total frame count from the actual decoded length.
            # Unlimited sessions (MAX_BLOCKS = 0) keep total_frames = 0 -> no ceiling in the HUD.
            if total_frames == 0 and MAX_BLOCKS > 0:
                total_frames = FIRST_BLOCK_FRAMES + (MAX_BLOCKS - 1) * FRAMES_PER_BLOCK
                if pipeline.independent_first_frame and latent_channels == 48:
                    total_frames += 4  # Separate clean latent prefix adds four decoded frames.
            status_data = state.get_status_data(current_prompt)
            status_md = format_status_md(status_data)
            prompt_md = format_current_prompt_md(current_prompt)

            if state.waiting_for_new_frames:
                state.waiting_for_new_frames = False
            update_btn_state = _btn_update()

            frames_count = len(frames)
            if not frames_count:
                continue

            pk_start = time.monotonic()
            # Target end time = generation end time + generation duration (when the next block is expected to finish)
            pk_end_target = block_end + block_elapsed

            for i, frame in enumerate(frames):
                # Start / stop the session recorder if the checkbox is toggled mid-play.
                if state.record_mp4 and video_writer is None:
                    try:
                        video_path, thumbnail_path, video_writer = _open_session_recorder()
                        first_frame_saved = False
                    except Exception:
                        video_writer = None
                elif (not state.record_mp4) and video_writer is not None:
                    _close_session_recorder(video_writer, video_path, thumbnail_path, first_frame_saved)
                    video_writer = None
                    first_frame_saved = False

                # Write the frame (a numpy array) to the video file only when recording.
                if state.record_mp4 and video_writer is not None:
                    try:
                        video_writer.append_data(np.array(frame))
                    except Exception:
                        pass

                    # Save the first recorded frame as a thumbnail
                    if not first_frame_saved and thumbnail_path:
                        try:
                            img = Image.fromarray(np.array(frame))
                            img.save(thumbnail_path)
                            first_frame_saved = True
                        except Exception:
                            pass

                # Swap the image every frame, but skip re-pushing status/button updates when they are unchanged, to reduce flicker from replacing the Markdown DOM
                out_status = status_md if i == 0 else gr.skip()
                out_prompt = prompt_md if i == 0 else gr.skip()
                out_btn = update_btn_state if i == 0 else gr.skip()
                # Hide the overlay label when the first frame arrives
                if not first_frame_yielded:
                    first_frame_yielded = True
                    out_overlay = gr.update(visible=False)
                else:
                    out_overlay = gr.skip()
                # Update playback progress
                state.played_frame_count += 1
                memory.total_played += 1
                memory.record_frame(frame)
                progress_html = format_progress_bar_html(
                    state.played_frame_count, state.frame_count, total_frames,
                    world_label=state.locations.recalled_label or state.world_hud_label,
                )
                yield frame, out_status, out_prompt, out_btn, out_overlay, progress_html

                # Pace only the gaps between frames; push the first frame as soon as possible
                if i < frames_count - 1:
                    alpha_next = (i + 1) / (frames_count - 1)
                    target_next = pk_start + alpha_next * (pk_end_target - pk_start)
                    sleep_time = target_next - time.monotonic()
                    if sleep_time > MIN_SLEEP:
                        time.sleep(sleep_time)

        # After the stream ends: close the video writer (if any), refresh the UI, and switch back to the reference image
        state.is_running = False

        _close_session_recorder(video_writer, video_path, thumbnail_path, first_frame_saved)
        video_writer = None
        
        if state.session_end_reason:
            gr.Info(state.session_end_reason, duration=20)
        final_ref = state.ref_image_path or DEFAULT_REF_IMAGE
        yield (
            final_ref,
            "**Generation stopped.**",
            format_current_prompt_md(state.shared_prompt),
            _btn_update(),
            gr.update(visible=False),
            "",
        )

    except Exception as e:
        print("[ERROR] start_stream failed:", flush=True)
        traceback.print_exc()
        state.is_running = False
        # Also try to close the video writer on exceptions
        _close_session_recorder(video_writer, video_path, thumbnail_path, first_frame_saved)
        video_writer = None
        yield (
            gr.skip(),
            f"**Error**:{e}",
            format_current_prompt_md(state.shared_prompt),
            _btn_update(),
            gr.update(visible=False),
            "",
        )
    finally:
        state.is_running = False
        state.played_frame_count = 0
        worker.join(timeout=WORKER_JOIN_TIMEOUT)
        # reset_stream only zeroes the KV indices and keeps the buffers, so capture
        # where the stream was first: "Save Progress Snapshot" after Seal can then
        # still export the exact AI memory until the next world starts.
        try:
            memory.freeze(None if worker.is_alive() else pipeline.capture_stream_indices())
        except Exception:
            memory.freeze(None)
        try:
            pipeline.reset_stream(batch_size=1, dtype=torch.bfloat16, device=device, initial_latent=None)
        except Exception:
            pass
        try:
            if hasattr(pipeline.vae, "model") and hasattr(pipeline.vae.model, "clear_cache"):
                pipeline.vae.model.clear_cache()
            elif hasattr(pipeline.vae, "taehv") and hasattr(pipeline.vae.taehv, "reset"):
                pipeline.vae.taehv.reset()
        except Exception:
            pass
        try:
            # Session over: return freed frames/decoder buffers to the OS and the
            # CUDA cache, so back-to-back worlds never pile up RAM.
            trim_cpu_memory(cuda=True)
            log_memory("session cleanup")
        except Exception:
            pass
        state.is_stopping = False


# ── Gallery refresh ─────────────────────────────────────────────────────────────

def refresh_video_gallery():
    """Refresh the video gallery; reused when generation ends or is stopped."""
    entries = state.get_video_gallery_entries()
    return gr.update(
        value=entries,
        columns=max(1, min(5, len(entries)))
    )


def show_completion_toast():
    """Show a toast when a capped session (ABOT_MAX_BLOCKS) completes; used from a .then() chain."""
    if state.completion_status == "completed" and not state.session_end_reason:
        gr.Info("✅ Video generation complete", duration=20)
    # Reset state so the toast is not shown twice
    state.completion_status = None


# ── Gradio callbacks ───────────────────────────────────────────────────────────────

def check_model_ready_ui():
    """Used by the Timer poll: return the current status text, button state, and overlay visibility."""
    if state.model_ready:
        if DEBUG_FRONTEND_ONLY:
            return "**[Frontend debug only]** The model is not loaded; the UI is fully usable.", _btn_update(), gr.skip()
        if state.is_running:
            # During inference, start_stream yields detailed fps/status updates; the Timer must not overwrite them
            return gr.skip(), _btn_update(), gr.skip()
        return "**Ready** — enter a prompt and click Awaken your world.", _btn_update(), gr.update(visible=False)
    return "**Loading the model…** Awaken your world will become available once loading finishes.", _btn_update(), gr.skip()


def on_click_update_prompt(prompt: str):
    """Button callback: either just update status or start a stream, depending on whether generation is already running.
    The reference image comes from state.ref_image_path (updated when a gallery item is selected).
    Exceptions are shown only in the status text, not as a popup.
    """
    pm = format_current_prompt_md((prompt or "").strip())
    if DEBUG_FRONTEND_ONLY:
        yield gr.skip(), "**[Frontend debug only]** The model is not loaded; this click has no effect.", pm, _btn_update(), gr.skip(), gr.skip()
        return
    if not state.model_ready:
        yield gr.skip(), "**Loading the model…** Please wait and try again.", pm, _btn_update(), gr.skip(), gr.skip()
        return
    if state.is_stopping:
        yield gr.skip(), "**Stopping…**", pm, _btn_update(), gr.skip(), gr.skip()
        return
    ref_path = state.ref_image_path
    if state.is_running:
        status_md, prompt_md, btn_state = update_state(prompt, ref_path)
        yield gr.skip(), status_md, prompt_md, btn_state, gr.skip(), gr.skip()
        return
    try:
        # Show the overlay label ("live video") before starting; start_stream hides it when the first frame arrives
        yield gr.skip(), "**Preparing…**", pm, _btn_update(), gr.update(visible=True), gr.skip()
        yield from start_stream(prompt, ref_path)
    except Exception as e:
        print("[ERROR] on_click_update_prompt failed:", flush=True)
        traceback.print_exc()
        state.is_running = False
        state.is_stopping = False
        yield gr.skip(), f"**Error**:{e}", format_current_prompt_md(state.shared_prompt), _btn_update(), gr.update(visible=False), ""


def on_example_skill(slot: int, image_hash: str | None):
    skill = state.example_skill
    if (not state.is_running or not state.played_frame_count or skill is None
            or skill.scene.image_hash != image_hash
            or state.ref_image_path != str(skill.scene.first_frame)):
        gr.Info("Start the example scene, then trigger a skill after the picture appears.")
        return
    if not skill.request(slot):
        gr.Info("A skill is already playing. Try again when it finishes.")
        return
    state.live_event.clear()


def _release_memory_after_stop(timeout: float = 15.0) -> None:
    """Once the stream has wound down, hand freed RAM / CUDA cache back (model stays loaded)."""
    deadline = time.monotonic() + timeout
    while (state.is_stopping or state.is_running) and time.monotonic() < deadline:
        time.sleep(0.1)
    if state.is_running:
        return  # a new world was started in the meantime; nothing to tidy
    try:
        trim_cpu_memory(cuda=True)
        log_memory("after Stop")
    except Exception:
        pass


def on_stop():
    """Stop / Seal your world callback: stop live generation but keep the model loaded."""
    was_running = state.is_running
    if state.model_ready and not DEBUG_FRONTEND_ONLY:
        loading_tracker.mark_stopped()
        threading.Thread(target=_release_memory_after_stop, name="iris-stop-release", daemon=True).start()
    state.live_event.clear()
    state.live_world.discard_overlay()
    state.is_running = False
    state.waiting_for_new_frames = False
    state.reset_world_requested = False
    state.played_frame_count = 0
    if was_running:
        state.is_stopping = True
    final_ref = state.ref_image_path or DEFAULT_REF_IMAGE
    return (
        final_ref,
        stop_status_message(),
        format_current_prompt_md(state.shared_prompt),
        _btn_update(),
        gr.update(visible=False),
        "",
    )


def on_live_event_submit(text: str, hold: bool = False):
    """Send a Live Prompt Switch line into the 128-token local event channel.

    Leaves ``state.shared_prompt`` (the 384-token global scene prompt) untouched.
    A new event immediately replaces any previous one, and cancels a playing
    custom tap move or preset skill (last explicit action wins).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return "", state.live_event.status()
    state.custom_action_runner.cancel()
    skill = state.example_skill
    if skill is not None:
        skill.caption(interrupt=True)
    status = state.live_event.trigger(cleaned, hold=bool(hold))
    return "", status


def on_live_event_clear():
    """Clear the active Live Prompt Switch immediately."""
    return state.live_event.clear()


def on_live_event_hold_toggle(hold: bool):
    """Pin or unpin the current live event. Turning Hold off starts a fresh block window."""
    return state.live_event.set_hold(bool(hold))


def live_event_status_tick():
    return state.live_event.status()


def on_live_world_apply(text: str):
    """Apply a live global-world change to the 384-token shared prompt.

    Updates ``state.shared_prompt`` without setting ``reset_world_requested``,
    so the running worker applies it on the next block with
    ``pipeline.set_condition_text(sp, local)`` and does not reset the stream.
    Does not clear an active character-action (local) event.
    """
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "", state.live_world.status()
    if not state.live_world.baseline():
        state.live_world.set_baseline(state.shared_prompt or "", clear_overlay=False)
    composed = state.live_world.apply(cleaned)
    state.shared_prompt = composed
    return "", state.live_world.status()


def on_live_world_reset():
    """Restore the preset / reshaped baseline global prompt live, with no stream reset."""
    state.shared_prompt = state.live_world.reset()
    return "", state.live_world.status()


def live_world_status_tick():
    return state.live_world.status()

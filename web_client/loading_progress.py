"""
web_client/loading_progress.py — Live loading bar + Stop / Kill support for the web UI.

The model code reports its progress to ``abot_world.iris.utils.loading_progress.tracker``;
this module turns that into:
  * ``status_payload()``  — the JSON the browser polls (``GET /iris/loading-status``)
  * ``LOADING_PANEL_HTML`` — the bar shown between the title and the video window
  * ``SIDE_CONTROLS_*``    — labels for the Stop / Kill strip beside the video
  * ``schedule_kill()``    — shut the whole Iris process down so GPU VRAM + RAM are freed

key_handler.js draws the bar from the JSON (every 0.4 s while loading, slower once
ready), so the browser keeps updating even while Gradio's queue is busy.
"""
from __future__ import annotations

import os
import sys
import threading
import time

from abot_world.iris.utils.loading_progress import (  # noqa: F401  (re-exported)
    STAGES, STATUS_ERROR, STATUS_IDLE, STATUS_KILLING, STATUS_LOADING, STATUS_READY,
    STATUS_STOPPED, LoadingProgress, tracker,
)
from abot_world.iris.utils.memory_hygiene import memory_stats

STATUS_ROUTE = "/iris/loading-status"
KILL_ROUTE = "/iris/kill"
KILL_EXIT_DELAY_SEC = 0.4
POLL_MS_LOADING = 400
POLL_MS_IDLE = 2000

_MEM_CACHE_SEC = 1.0
_mem_lock = threading.Lock()
_mem_cache: tuple[float, dict] = (0.0, {})


def _gpu_memory() -> dict:
    """VRAM used / total in MiB, only if CUDA is already up (never initialises it from here)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return {}
    try:
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return {}
        free_b, total_b = torch.cuda.mem_get_info()
        return {"vram_used_mib": round((total_b - free_b) / 2**20), "vram_total_mib": round(total_b / 2**20)}
    except Exception:
        return {}


def memory_hint() -> dict:
    """Cheap, cached GPU/RAM readout for the loading bar (at most one read per second)."""
    global _mem_cache
    now = time.monotonic()
    with _mem_lock:
        ts, cached = _mem_cache
        if now - ts < _MEM_CACHE_SEC:
            return dict(cached)
    stats = {}
    try:
        ram = memory_stats()
        if ram:
            stats["ram_used_mib"] = ram.get("rss_mib", 0)
            if "host_avail_mib" in ram:
                stats["ram_free_mib"] = ram["host_avail_mib"]
    except Exception:
        pass
    stats.update(_gpu_memory())
    with _mem_lock:
        _mem_cache = (now, stats)
    return dict(stats)


def format_memory_hint(mem: dict) -> str:
    parts = []
    if "vram_used_mib" in mem and "vram_total_mib" in mem:
        parts.append(f"Graphics card memory: {mem['vram_used_mib'] / 1024:.1f} / {mem['vram_total_mib'] / 1024:.1f} GB")
    if "ram_used_mib" in mem:
        txt = f"Iris RAM: {mem['ram_used_mib'] / 1024:.1f} GB"
        if "ram_free_mib" in mem:
            txt += f" (free: {mem['ram_free_mib'] / 1024:.1f} GB)"
        parts.append(txt)
    return " · ".join(parts)


def status_payload(state=None, progress: LoadingProgress | None = None, include_memory: bool = True) -> dict:
    """Everything the browser needs to draw the loading bar / badge."""
    progress = progress or tracker
    if state is not None and getattr(state, "is_running", False):
        progress.resume()  # Awaken clicked again after a Stop -> back to the slim ready badge
    snap = progress.snapshot()
    snap["generating"] = bool(getattr(state, "is_running", False)) if state is not None else False
    snap["poll_ms"] = POLL_MS_LOADING if snap["status"] in (STATUS_LOADING, STATUS_IDLE, STATUS_KILLING) else POLL_MS_IDLE
    if snap["status"] == STATUS_LOADING and snap["sub_total"]:
        snap["sub_text"] = f"{snap['sub_label'].capitalize() or 'Step'} {snap['sub_done']} / {snap['sub_total']}"
    else:
        snap["sub_text"] = ""
    mem = memory_hint() if include_memory and snap["status"] in (STATUS_LOADING, STATUS_STOPPED, STATUS_ERROR) else {}
    snap["memory"] = mem
    snap["memory_text"] = format_memory_hint(mem)
    return snap


def stop_status_message() -> str:
    return ("**Generation stopped.** Iris is still loaded — click **Awaken your world** any time to start again.")


# ── Kill ───────────────────────────────────────────────────────────────────────
_kill_lock = threading.Lock()
_kill_scheduled = False


def schedule_kill(state=None, delay: float = KILL_EXIT_DELAY_SEC, exit_fn=None, cleanup_fn=None) -> bool:
    """Mark Iris as shutting down, then exit the process after ``delay`` seconds.

    The short delay lets the HTTP response (with the "Shutting down..." message) reach the
    browser first. Under Docker this process is the container's main command (tini is
    PID 1 with ``init: true``), so exiting stops the container and frees all GPU VRAM and
    RAM at once; compose has no restart policy, so it stays stopped until PLAY.bat.
    Returns False if a kill was already scheduled.
    """
    global _kill_scheduled
    with _kill_lock:
        if _kill_scheduled:
            return False
        _kill_scheduled = True
    tracker.mark_killing()
    if state is not None:
        try:
            state.is_running = False
            state.waiting_for_new_frames = False
        except Exception:
            pass
    print("[KILL] Kill requested from the web UI: shutting down Iris and freeing GPU/RAM...", flush=True)

    def _do_exit():
        time.sleep(max(0.0, delay))
        try:
            if cleanup_fn is not None:
                cleanup_fn()
        except Exception:
            pass
        print("[KILL] Iris process exiting now. Run PLAY.bat to start again.", flush=True)
        (exit_fn or os._exit)(0)

    threading.Thread(target=_do_exit, name="iris-kill", daemon=True).start()
    return True


def _reset_kill_for_tests() -> None:
    global _kill_scheduled
    with _kill_lock:
        _kill_scheduled = False


# ── HTML ───────────────────────────────────────────────────────────────────────
def _stage_list_html() -> str:
    items = "".join(
        f'<li class="iris-load-step" data-stage="{s.key}"><span class="iris-load-step-dot"></span>'
        f'<span class="iris-load-step-name">{i}. {s.title}</span></li>'
        for i, s in enumerate(STAGES, 1)
    )
    return f'<ol class="iris-load-steps">{items}</ol>'


LOADING_PANEL_HTML = (
    '<div id="iris-loading-panel" class="iris-loading-panel is-loading" data-status="loading" '
    'role="status" aria-live="polite">'
    '<div class="iris-load-head">'
    '<span class="iris-load-badge-dot"></span>'
    '<span class="iris-load-title" id="iris-load-title">Starting Iris…</span>'
    '<span class="iris-load-stage" id="iris-load-stage"></span>'
    '<span class="iris-load-pct" id="iris-load-pct">0%</span>'
    '</div>'
    '<div class="iris-load-track"><div class="iris-load-fill" id="iris-load-fill" style="width:0%"></div></div>'
    '<div class="iris-load-body">'
    '<div class="iris-load-detail" id="iris-load-detail">Checking what Iris is doing right now…</div>'
    '<div class="iris-load-meta">'
    '<span id="iris-load-sub"></span>'
    '<span id="iris-load-elapsed"></span>'
    '<span id="iris-load-mem"></span>'
    '</div>'
    + _stage_list_html() +
    '</div>'
    '</div>'
)

SIDE_CONTROLS_TITLE_HTML = '<div class="iris-side-title">Power</div>'
SIDE_CONTROLS_HINT_HTML = (
    '<div class="iris-side-hint" id="iris-side-hint">'
    '<b>Stop</b> pauses the video (Iris stays loaded).<br>'
    '<b>Kill</b> shuts Iris down and frees the graphics card and RAM.'
    '</div>'
)

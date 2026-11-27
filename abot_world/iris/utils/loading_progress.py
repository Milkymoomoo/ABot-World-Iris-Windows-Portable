"""Thread-safe, plain-English loading progress for the Iris model.

The loader (interactive_loader / inference_loader / CausalInferencePipeline /
the FP8 quantizer) calls :func:`begin_stage` and :func:`sub_progress` as it
works; the web UI polls :func:`snapshot` (see ``web_client/loading_progress.py``)
and draws a live progress bar with a layman's-terms explanation of each step.

Pure Python with no torch / gradio imports, so it is cheap to import from the
model code and easy to unit-test. Every call is a no-op-safe update of one
global tracker; code paths that never start a tracker (scripts, tests) simply
update a tracker nobody reads.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

STATUS_IDLE = "idle"
STATUS_LOADING = "loading"
STATUS_READY = "ready"
STATUS_STOPPED = "stopped"
STATUS_KILLING = "killing"
STATUS_ERROR = "error"
STATUSES = (STATUS_IDLE, STATUS_LOADING, STATUS_READY, STATUS_STOPPED, STATUS_KILLING, STATUS_ERROR)


@dataclass(frozen=True)
class LoadingStage:
    key: str
    title: str
    detail: str
    weight: float          # share of the whole bar (relative)
    expected_sec: float    # typical duration, used to keep the bar creeping smoothly


# Weights roughly follow the measured boot on an RTX 5070 Ti 16 GB (~26 s total).
STAGES: tuple[LoadingStage, ...] = (
    LoadingStage(
        "prepare", "Getting ready",
        "Reading the settings file and checking how much free memory your graphics card "
        "(GPU) has, so Iris can decide where each part of the AI should live.",
        4, 1.5,
    ),
    LoadingStage(
        "decoder", "Loading the picture painter (video decoder)",
        "Iris thinks in a compact, shorthand version of images. The decoder is the part that "
        "turns that shorthand back into the real pictures you see in the video window. Its "
        "weights are read from disk and placed on the graphics card first, while the card is "
        "still empty.",
        22, 4.5,
    ),
    LoadingStage(
        "generator", "Loading the world brain (5-billion-parameter generator)",
        "This is the main AI that imagines every new frame of your world. It is about 10 GB of "
        "numbers, so it is read from disk into normal memory (RAM) first. This is the heaviest "
        "file and can take a moment, especially right after the PC starts.",
        16, 4.0,
    ),
    LoadingStage(
        "fp8", "Shrinking the world brain to fit your graphics card (FP8)",
        "The brain is too big to fit on a 16 GB graphics card as-is, so Iris squeezes each of its "
        "building blocks into a smaller number format called FP8, one layer at a time. It looks "
        "and plays almost the same but uses about half the memory.",
        20, 5.0,
    ),
    LoadingStage(
        "to_gpu", "Moving the world brain onto the graphics card",
        "Copying the shrunken brain from normal memory (RAM) into the graphics card's own fast "
        "memory (VRAM), where it can run in real time. RAM is freed again right after.",
        5, 1.0,
    ),
    LoadingStage(
        "image_encoder", "Loading the picture reader (image encoder)",
        "This part does the opposite of the painter: it looks at your starting picture and "
        "character reference photos and turns them into the shorthand the brain understands.",
        15, 2.5,
    ),
    LoadingStage(
        "text_encoder", "Loading the language reader (UMT5 text encoder)",
        "This is what reads your typed prompts (scene, character actions, weather) and turns "
        "the words into meaning the brain can follow. It is an 11 GB file, so Iris maps it "
        "straight from disk instead of copying it all into RAM.",
        8, 1.5,
    ),
    LoadingStage(
        "finalize", "Final touches and warming up",
        "Switching on speed-ups, putting every part in its final place (graphics card or RAM), "
        "loading pre-written prompt translations and tidying up leftover memory so playing "
        "stays smooth.",
        10, 3.0,
    ),
)
STAGE_KEYS = tuple(s.key for s in STAGES)
_TOTAL_WEIGHT = float(sum(s.weight for s in STAGES))
# A stage without real sub-progress creeps toward this share of itself, never past it,
# so the bar always moves but never claims a stage finished before it really did.
_TIME_CREEP_CAP = 0.9

READY_TITLE = "Ready — Iris is loaded"
READY_DETAIL = "Everything is in place. Pick a world and click Awaken your world to start playing."
STOPPED_TITLE = "Generation stopped"
STOPPED_DETAIL = ("The live video is paused and its working memory has been tidied up. Iris itself is "
                  "still loaded, so click Awaken your world any time to start again instantly.")
KILLING_TITLE = "Shutting down Iris"
KILLING_DETAIL = ("Shutting down Iris and freeing GPU/RAM... Everything Iris was using on your graphics "
                  "card and in memory is being released. Run PLAY.bat when you want to start again.")
ERROR_TITLE = "Loading failed"


def _stage_index(key: str) -> int:
    try:
        return STAGE_KEYS.index(key)
    except ValueError:
        raise KeyError(f"unknown loading stage: {key!r}") from None


def stage_start_percent(index: int) -> float:
    """Percent of the bar completed when stage ``index`` (0-based) begins."""
    done = sum(s.weight for s in STAGES[:max(0, min(index, len(STAGES)))])
    return 100.0 * done / _TOTAL_WEIGHT


def compute_percent(index: int, fraction: float) -> float:
    """Overall percent for stage ``index`` that is ``fraction`` (0..1) done."""
    index = max(0, min(index, len(STAGES) - 1))
    fraction = 0.0 if fraction is None or math.isnan(fraction) else max(0.0, min(1.0, fraction))
    return min(100.0, stage_start_percent(index) + 100.0 * STAGES[index].weight * fraction / _TOTAL_WEIGHT)


def time_creep_fraction(elapsed: float, expected: float) -> float:
    """Smooth 0..cap fraction for a stage that has no measurable sub-steps."""
    if elapsed <= 0 or expected <= 0:
        return 0.0
    return _TIME_CREEP_CAP * (1.0 - math.exp(-elapsed / expected))


class LoadingProgress:
    """One shared, lock-protected view of where loading is right now."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._reset_locked()

    def _reset_locked(self) -> None:
        self._status = STATUS_IDLE
        self._index = -1
        self._sub_done = 0
        self._sub_total = 0
        self._sub_label = ""
        self._note = ""
        self._error = ""
        self._t_start = None
        self._t_stage = None
        self._t_end = None
        self._max_percent = 0.0
        self._load_seconds = None

    # -- writers -------------------------------------------------------------
    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def start(self) -> None:
        """Begin a fresh load (stage 1)."""
        with self._lock:
            self._reset_locked()
            now = self._clock()
            self._status = STATUS_LOADING
            self._t_start = now
            self._t_stage = now
            self._index = 0

    def begin_stage(self, key: str, note: str = "") -> None:
        """Enter stage ``key``. Starts the tracker implicitly if needed; never moves backwards."""
        index = _stage_index(key)
        with self._lock:
            now = self._clock()
            if self._status not in (STATUS_LOADING,):
                if self._status in (STATUS_IDLE, STATUS_ERROR):
                    self._reset_locked()
                    self._status = STATUS_LOADING
                    self._t_start = now
                else:
                    return  # already ready / stopped / killing: ignore late loader calls
            if index < self._index:
                return
            if index != self._index:
                self._t_stage = now
                self._sub_done = self._sub_total = 0
                self._sub_label = ""
            self._index = index
            self._note = note or ""

    def sub_progress(self, done: int, total: int, label: str = "") -> None:
        """Report measurable progress inside the current stage (e.g. layer 340 / 685)."""
        with self._lock:
            if self._status != STATUS_LOADING or total <= 0:
                return
            self._sub_done = max(0, min(int(done), int(total)))
            self._sub_total = int(total)
            self._sub_label = label or ""

    def set_note(self, note: str) -> None:
        with self._lock:
            self._note = note or ""

    def mark_ready(self) -> None:
        with self._lock:
            now = self._clock()
            if self._t_start is not None and self._load_seconds is None:
                self._load_seconds = now - self._t_start
            if self._t_start is None:
                self._t_start = now
                self._load_seconds = 0.0
            self._status = STATUS_READY
            self._index = len(STAGES) - 1
            self._sub_done = self._sub_total = 0
            self._sub_label = ""
            self._note = ""
            self._error = ""
            self._t_end = now
            self._max_percent = 100.0

    def mark_error(self, message: str) -> None:
        with self._lock:
            if self._status == STATUS_LOADING:
                self._max_percent = max(self._max_percent, self._loading_percent_locked(self._clock()))
            self._status = STATUS_ERROR
            self._error = (message or "Unknown error").strip()
            self._t_end = self._clock()

    def mark_stopped(self) -> None:
        """Live generation was stopped (model stays loaded). Only meaningful once ready."""
        with self._lock:
            if self._status in (STATUS_READY, STATUS_STOPPED):
                self._status = STATUS_STOPPED

    def resume(self) -> None:
        """Generation started again after a Stop: back to the slim ready badge."""
        with self._lock:
            if self._status == STATUS_STOPPED:
                self._status = STATUS_READY

    def mark_killing(self) -> None:
        with self._lock:
            self._status = STATUS_KILLING
            self._t_end = self._clock()

    def _loading_percent_locked(self, now: float) -> float:
        idx = max(0, self._index)
        if self._sub_total > 0:
            frac = self._sub_done / self._sub_total
        else:
            t_stage = self._t_stage if self._t_stage is not None else now
            frac = time_creep_fraction(now - t_stage, STAGES[idx].expected_sec)
        return compute_percent(idx, frac)

    # -- reader --------------------------------------------------------------
    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    def snapshot(self) -> dict:
        """Plain dict for the UI / JSON endpoint."""
        with self._lock:
            now = self._clock()
            status = self._status
            total = len(STAGES)
            idx = self._index
            elapsed = 0.0
            if self._t_start is not None:
                end = now if status == STATUS_LOADING else (self._t_end or now)
                elapsed = max(0.0, end - self._t_start)
            sub_done, sub_total, sub_label = self._sub_done, self._sub_total, self._sub_label

            if status == STATUS_IDLE:
                percent, title, detail = 0.0, "Waiting to start", "Iris has not started loading yet."
                stage_index = 0
            elif status in (STATUS_READY, STATUS_STOPPED, STATUS_KILLING):
                percent = 100.0
                stage_index = total
                title, detail = {
                    STATUS_READY: (READY_TITLE, READY_DETAIL),
                    STATUS_STOPPED: (STOPPED_TITLE, STOPPED_DETAIL),
                    STATUS_KILLING: (KILLING_TITLE, KILLING_DETAIL),
                }[status]
            else:
                stage = STAGES[max(0, idx)]
                stage_index = max(0, idx) + 1
                percent = self._loading_percent_locked(now)
                if status == STATUS_LOADING:
                    percent = max(percent, self._max_percent)
                    self._max_percent = percent
                else:  # error: freeze where it failed
                    percent = self._max_percent
                title = stage.title if status == STATUS_LOADING else ERROR_TITLE
                if status == STATUS_ERROR:
                    detail = (f"Something went wrong while \"{stage.title.lower()}\": {self._error}. "
                              "Click Kill (or run STOP.bat), then PLAY.bat to try again. The black "
                              "PLAY window / Docker logs show the full details.")
                else:
                    detail = stage.detail
            return {
                "status": status,
                "stage_index": stage_index,
                "total_stages": total,
                "stage_key": STAGES[idx].key if 0 <= idx < total and status in (STATUS_LOADING, STATUS_ERROR) else status,
                "stage_title": title,
                "detail": detail,
                "note": self._note if status == STATUS_LOADING else "",
                "sub_done": sub_done if status == STATUS_LOADING else 0,
                "sub_total": sub_total if status == STATUS_LOADING else 0,
                "sub_label": sub_label if status == STATUS_LOADING else "",
                "percent": round(percent, 1),
                "elapsed_sec": round(elapsed, 1),
                "load_seconds": None if self._load_seconds is None else round(self._load_seconds, 1),
                "error": self._error if status == STATUS_ERROR else "",
            }


# Process-wide tracker used by the loader and the web UI.
tracker = LoadingProgress()


def begin_stage(key: str, note: str = "") -> None:
    tracker.begin_stage(key, note)


def sub_progress(done: int, total: int, label: str = "") -> None:
    tracker.sub_progress(done, total, label)


def set_note(note: str) -> None:
    tracker.set_note(note)


def iter_with_progress(items, label: str = "layer", every: int = 1):
    """Yield ``items`` while reporting ``label i / n`` sub-progress to the tracker."""
    items = list(items)
    total = len(items)
    for i, item in enumerate(items, 1):
        yield item
        if i == total or i % max(1, every) == 0:
            sub_progress(i, total, label)

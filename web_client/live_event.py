"""Live Prompt Switch — mid-play events on Iris's 128-token local prompt channel.

Iris concatenates two text slots into 512 tokens:

* ``global_prompt`` (384 tokens): static scene + character identity
  (``state.shared_prompt``). This module never writes that slot.
* ``local_prompt`` (128 tokens): live events, skills, and mid-play spawns.
  Every official demo trick ("Drop me a red car.", "Get in the red car.", a
  potato appearing, and so on) is injected here.

The official ModelScope demo's Prompt Switch bar types a line and sends it
into the local slot (EventAlign) without changing the scene description.
This module is the generic, thread-safe runner for that channel.

Priority (last explicit action wins among the event channels):

1. Live Prompt Switch — beats basic body captions, and is never canceled by
   held or tapped WASD / IJKL / Space / other built-in body actions (in the
   demo the character keeps walking while a car is dropped).
2. Custom move (tap or hold) — a freshly tapped custom move clears and
   replaces an active Live Prompt Switch.
3. Preset example skill — triggering a skill button clears and replaces an
   active Live Prompt Switch (cleared at request time; also guarded here).
4. Basic body captions (walk, jump, and so on).

A new Live Prompt Switch immediately replaces the previous one. Triggering
one also cancels a playing custom tap move and a playing preset skill, so
when the live event expires the world returns to body captions (or a still
held custom move). Clicking Clear, Seal your world, or Reshape your world
clears any active live event. Hold (optional, default off) pins the event
until Clear, Seal, Reshape, or a replacing action.
"""
from __future__ import annotations

import threading

from web_client.custom_actions import select_local_caption

# Longer than ExampleSkill (4 blocks) so a spawned object has time to appear
# and settle. At 3 latent frames per block this is ~24 frames, about 3–4
# seconds of video.
DEFAULT_LIVE_EVENT_BLOCKS = 8
MIN_LIVE_EVENT_BLOCKS = 1
MAX_LIVE_EVENT_BLOCKS = 20


def _clamp_blocks(blocks: int | None, default: int) -> int:
    value = default if blocks is None else int(blocks)
    return max(MIN_LIVE_EVENT_BLOCKS, min(MAX_LIVE_EVENT_BLOCKS, value))


class LiveEventRunner:
    """Thread-safe live-event prompt that lasts for N generated blocks (or until cleared / un-held)."""

    def __init__(self, default_blocks: int = DEFAULT_LIVE_EVENT_BLOCKS):
        self._lock = threading.Lock()
        self._text = ""
        self._remaining = 0
        self._held = False
        self._default_blocks = _clamp_blocks(default_blocks, DEFAULT_LIVE_EVENT_BLOCKS)

    def trigger(self, text: str, blocks: int | None = None, hold: bool = False) -> str:
        """Start (or immediately replace) a live event. Does not touch shared_prompt."""
        cleaned = " ".join((text or "").split())
        if not cleaned:
            return self.status()
        duration = _clamp_blocks(blocks, self._default_blocks)
        with self._lock:
            self._text = cleaned
            self._held = bool(hold)
            self._remaining = 0 if self._held else duration
        print(f">>> live_event start: {cleaned}", flush=True)
        return self.status()

    def clear(self) -> str:
        """Drop the active live event immediately. Safe to call when idle."""
        with self._lock:
            was_active = bool(self._text)
            self._text, self._remaining, self._held = "", 0, False
        if was_active:
            print(">>> live_event cleared", flush=True)
        return self.status()

    def set_hold(self, hold: bool) -> str:
        """Pin or unpin the current event. Turning Hold off starts a fresh block window."""
        with self._lock:
            if not self._text:
                self._held = False
                self._remaining = 0
                return ""
            if hold:
                self._held = True
                self._remaining = 0
            elif self._held:
                self._held = False
                self._remaining = self._default_blocks
        return self.status()

    def step(self) -> str:
        """Return the active live-event prompt for this block (does not decrement)."""
        with self._lock:
            if not self._text:
                return ""
            if self._held or self._remaining > 0:
                return self._text
            return ""

    def advance(self) -> None:
        """Consume one generated block. No-op while the event is pinned with Hold."""
        expired = False
        with self._lock:
            if self._held or not self._text:
                return
            if self._remaining > 0:
                self._remaining -= 1
                if self._remaining == 0:
                    self._text = ""
                    expired = True
        if expired:
            print(">>> live_event cleared", flush=True)

    def active(self) -> bool:
        return bool(self.step())

    def status(self) -> str:
        text = self.step()
        if text:
            suffix = " (held)" if self.is_held() else ""
            return f"Active event: {text}{suffix}"
        return ""

    def is_held(self) -> bool:
        with self._lock:
            return bool(self._held and self._text)

    def remaining(self) -> int:
        with self._lock:
            return int(self._remaining)


# select_local_caption is re-exported from custom_actions for callers/tests.

def resolve_block_local_prompt(
    live_runner: LiveEventRunner,
    custom_runner,
    example_skill,
    *,
    held=(),
    tapped=(),
    held_custom=(),
    tapped_custom=(),
    body_caption: str = "",
) -> tuple[str, bool, str, str, str]:
    """Pick the local prompt for one generated block.

    Held or tapped WASD / IJKL / other built-in body keys never clear or
    interrupt an active Live Prompt Switch. A freshly tapped custom move
    does replace it (last explicit action wins).

    Returns ``(local, custom_is_tap, live_caption, skill_caption, custom_caption)``.
    """
    # Custom / skill interrupt flags stay as they were: a body tap (Space, …)
    # can still stop a playing custom tap or preset skill. The live event is
    # intentionally not given that interrupt.
    custom_caption, custom_is_tap = custom_runner.step(
        held_custom, tapped_custom, interrupt=bool(tapped),
    )
    skill_caption = (
        example_skill.caption(interrupt=bool(tapped) or bool(tapped_custom))
        if example_skill else ""
    )
    if tapped_custom:
        live_runner.clear()
    live_caption = live_runner.step()
    local = select_local_caption(live_caption, custom_caption, skill_caption, body_caption)
    return local, custom_is_tap, live_caption, skill_caption, custom_caption

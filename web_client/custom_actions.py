"""User-defined custom moves / actions driven by text captions.

Works like the developers' text-conditioned controls:

- ``tap`` actions behave like ``ExampleSkill``: one press plays the action
  caption for ``duration_blocks`` generation blocks and a new press interrupts
  the move that is still playing.
- ``hold`` actions behave like ``ActionConditions`` body actions: the caption
  stays active while the keyboard key, gamepad input, or on-screen button is
  held down.

The frontend reports custom actions as ``CUSTOM:<id>`` tokens in the same
``#key-state-input`` JSON as W/A/S/D, Shift, MouseLeft, and so on. The worker
feeds the active caption into ``pipeline.set_condition_text(scene, local)``.

The active list persists in ``web_client/custom_actions.json`` on disk (never
the Gradio RAM cache). This module is stdlib-only so it can be unit-tested
without Gradio, PyTorch, or the Iris pipeline.
"""
from __future__ import annotations

import html
import json
import os
import re
import tempfile
import threading
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
CUSTOM_ACTIONS_PATH = WEB_DIR / "custom_actions.json"

TOKEN_PREFIX = "CUSTOM:"
MODES = ("tap", "hold")
DEFAULT_MODE = "tap"
DEFAULT_DURATION_BLOCKS = 3
MIN_DURATION_BLOCKS = 1
MAX_DURATION_BLOCKS = 20
MAX_NAME_LEN = 60
MAX_PROMPT_LEN = 600
# Movement / camera letters are owned by the built-in controls.
RESERVED_KEYS = frozenset("WASDIJKL")
_KEY_ALIASES = {"KEY": "", "NONE": "", "-": ""}


class CustomActionError(Exception):
    """User-facing error; ``message`` is safe to show in a Gradio toast."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


# ── Normalization ────────────────────────────────────────────────────────────


def slugify_action_id(name: str) -> str:
    text = (name or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_{2,}", "_", text).strip("_")[:48]


def normalize_key(key) -> str:
    """Return a clean single-key binding ('E', 'Q', '1'…) or '' for none.

    Raises CustomActionError for keys the built-in controls already use.
    """
    raw = str(key or "").strip().upper()
    raw = raw.replace("KEY ", "").replace("DIGIT", "").replace("NUMPAD", "")
    raw = _KEY_ALIASES.get(raw, raw)
    if not raw:
        return ""
    if raw in ("SPACE", "SHIFT", "CTRL", "CONTROL", "ALT") or raw.startswith("ARROW"):
        raise CustomActionError(f"'{raw.title()}' is already a built-in control. Pick a letter or number key.")
    if not re.fullmatch(r"[A-Z0-9]", raw):
        raise CustomActionError("Keyboard key must be a single letter or number (e.g. E, Q, F, 1-9), or blank.")
    if raw in RESERVED_KEYS:
        raise CustomActionError(f"'{raw}' is used for movement/camera (WASD / IJKL). Pick another key.")
    return raw


def normalize_mode(mode) -> str:
    value = str(mode or DEFAULT_MODE).strip().lower()
    return value if value in MODES else DEFAULT_MODE


def normalize_duration(value) -> int:
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        number = DEFAULT_DURATION_BLOCKS
    return max(MIN_DURATION_BLOCKS, min(MAX_DURATION_BLOCKS, number))


def _clean_text(value, limit: int) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def normalize_action(item) -> dict | None:
    """Lenient normalizer for stored/imported data. Returns None if unusable."""
    if not isinstance(item, dict):
        return None
    name = _clean_text(item.get("name"), MAX_NAME_LEN)
    prompt = _clean_text(item.get("prompt_text") or item.get("prompt"), MAX_PROMPT_LEN)
    action_id = slugify_action_id(str(item.get("id") or "")) or slugify_action_id(name)
    if not name or not prompt or not action_id:
        return None
    try:
        key = normalize_key(item.get("key", ""))
    except CustomActionError:
        key = ""
    return {
        "id": action_id,
        "name": name,
        "prompt_text": prompt,
        "mode": normalize_mode(item.get("mode")),
        "key": key,
        "duration_blocks": normalize_duration(item.get("duration_blocks", DEFAULT_DURATION_BLOCKS)),
    }


def normalize_custom_actions(items) -> list[dict]:
    """Drop invalid entries, duplicate ids, and duplicate keys (first one wins)."""
    result: list[dict] = []
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    for item in items or []:
        action = normalize_action(item)
        if action is None or action["id"] in seen_ids:
            continue
        if action["key"] and action["key"] in seen_keys:
            action["key"] = ""
        seen_ids.add(action["id"])
        if action["key"]:
            seen_keys.add(action["key"])
        result.append(action)
    return result


# ── Persistence / CRUD ───────────────────────────────────────────────────────


def _path(path: str | Path | None) -> Path:
    return Path(path) if path is not None else CUSTOM_ACTIONS_PATH


def load_custom_actions(path: str | Path | None = None) -> list[dict]:
    file = _path(path)
    if not file.is_file():
        return []
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, dict):
        data = data.get("actions", [])
    return normalize_custom_actions(data if isinstance(data, list) else [])


def save_custom_actions(actions, path: str | Path | None = None) -> list[dict]:
    """Atomically write the normalized list and return it."""
    file = _path(path)
    clean = normalize_custom_actions(actions)
    file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"version": 1, "actions": clean}, ensure_ascii=False, indent=2) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=".custom_actions_", suffix=".tmp", dir=str(file.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp, file)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return clean


def get_custom_action(action_id: str, actions=None, path: str | Path | None = None) -> dict | None:
    items = load_custom_actions(path) if actions is None else actions
    return next((a for a in items if a["id"] == action_id), None)


def upsert_custom_action(
    *,
    name: str,
    prompt_text: str,
    mode: str = DEFAULT_MODE,
    key: str = "",
    duration_blocks=DEFAULT_DURATION_BLOCKS,
    action_id: str | None = None,
    path: str | Path | None = None,
) -> tuple[dict, list[dict]]:
    """Create or update one action (matched by id, then by name). Ids stay stable on edit."""
    clean_name = _clean_text(name, MAX_NAME_LEN)
    clean_prompt = _clean_text(prompt_text, MAX_PROMPT_LEN)
    if not clean_name:
        raise CustomActionError("Enter an action name first.")
    if not clean_prompt:
        raise CustomActionError("Describe what the character does in the Action Prompt Text.")
    clean_key = normalize_key(key)
    actions = load_custom_actions(path)

    existing = None
    if action_id:
        existing = next((a for a in actions if a["id"] == action_id), None)
    if existing is None:
        needle = clean_name.casefold()
        existing = next((a for a in actions if a["name"].casefold() == needle), None)

    if existing is not None:
        new_id = existing["id"]
    else:
        base = slugify_action_id(clean_name)
        if not base:
            raise CustomActionError("Enter an action name that includes letters or numbers.")
        new_id, n = base, 2
        taken = {a["id"] for a in actions}
        while new_id in taken:
            new_id, n = f"{base}_{n}", n + 1

    if clean_key:
        clash = next((a for a in actions if a["key"] == clean_key and a["id"] != new_id), None)
        if clash is not None:
            raise CustomActionError(f"Key '{clean_key}' is already used by '{clash['name']}'.")

    action = {
        "id": new_id,
        "name": clean_name,
        "prompt_text": clean_prompt,
        "mode": normalize_mode(mode),
        "key": clean_key,
        "duration_blocks": normalize_duration(duration_blocks),
    }
    if existing is not None:
        actions = [action if a["id"] == new_id else a for a in actions]
    else:
        actions.append(action)
    return action, save_custom_actions(actions, path)


def delete_custom_action(action_id: str, path: str | Path | None = None) -> tuple[dict, list[dict]]:
    actions = load_custom_actions(path)
    target = next((a for a in actions if a["id"] == action_id), None) if action_id else None
    if target is None:
        raise CustomActionError("Select a saved move/action to delete.")
    remaining = [a for a in actions if a["id"] != action_id]
    return target, save_custom_actions(remaining, path)


def export_custom_actions_for_preset(path: str | Path | None = None) -> list[dict]:
    """Snapshot of the active list for storing inside preset.json."""
    return [dict(a) for a in load_custom_actions(path)]


def apply_custom_actions_from_preset(actions, path: str | Path | None = None) -> list[dict]:
    """Replace the active list with a preset's actions (persisted) and return it."""
    return save_custom_actions(actions or [], path)


# ── Runtime: token parsing + per-block caption selection ─────────────────────


def token_for(action_id: str) -> str:
    return f"{TOKEN_PREFIX}{action_id}"


def split_custom_tokens(keys) -> tuple[set, set]:
    """Split a key-state set into (built-in keys, custom action ids)."""
    base, custom = set(), set()
    for key in keys or ():
        if isinstance(key, str) and key.startswith(TOKEN_PREFIX):
            action_id = key[len(TOKEN_PREFIX):]
            if action_id:
                custom.add(action_id)
        else:
            base.add(key)
    return base, custom


def select_local_caption(*captions: str) -> str:
    """Priority for Iris's ``local`` condition: first non-empty caption wins.

    Typical order: live event, custom move, preset skill, basic body action.
    The original three-argument call (custom, skill, body) still works.
    """
    for caption in captions:
        if caption:
            return caption
    return ""


class CustomActionRunner:
    """Consume one held/tapped custom-token snapshot per generated block (thread-safe)."""

    def __init__(self, actions=None):
        self._lock = threading.Lock()
        self._actions: dict[str, dict] = {}
        self._order: list[str] = []
        self._tap_id: str | None = None
        self._tap_prompt = ""
        self._remaining = 0
        self.set_actions(actions or [])

    def set_actions(self, actions) -> None:
        clean = normalize_custom_actions(actions)
        with self._lock:
            self._actions = {a["id"]: a for a in clean}
            self._order = [a["id"] for a in clean]
            if self._tap_id is not None and self._tap_id not in self._actions:
                self._tap_id, self._tap_prompt, self._remaining = None, "", 0

    def actions(self) -> list[dict]:
        with self._lock:
            return [dict(self._actions[i]) for i in self._order]

    def request(self, action_id: str) -> bool:
        """Queue a tap move (interrupting any tap move that is still playing)."""
        with self._lock:
            return self._start_tap_locked(action_id)

    def _start_tap_locked(self, action_id: str) -> bool:
        action = self._actions.get(action_id)
        if action is None:
            return False
        self._tap_id = action_id
        self._tap_prompt = action["prompt_text"]
        self._remaining = action["duration_blocks"] if action["mode"] == "tap" else 1
        return True

    def cancel(self) -> None:
        with self._lock:
            self._tap_id, self._tap_prompt, self._remaining = None, "", 0

    def step(self, held_ids=(), tapped_ids=(), *, interrupt: bool = False) -> tuple[str, bool]:
        """Return (caption, is_tap) for the next block.

        ``interrupt`` (a fresh built-in action tap such as Space/Alt) stops a
        playing tap move, like ``ExampleSkill.caption(interrupt=True)``.
        """
        with self._lock:
            held = {i for i in held_ids if i in self._actions}
            tapped = {i for i in tapped_ids if i in self._actions}
            tapped_taps = [i for i in self._order if i in tapped and self._actions[i]["mode"] == "tap"]
            tapped_holds = [i for i in self._order if i in tapped and self._actions[i]["mode"] == "hold"]
            if tapped_taps:
                self._start_tap_locked(tapped_taps[-1])
            elif tapped_holds or interrupt:
                self._tap_id, self._tap_prompt, self._remaining = None, "", 0
            if self._remaining > 0 and self._tap_prompt:
                return self._tap_prompt, True
            # Hold actions: active while held (a quick press still gets this block).
            active_holds = [i for i in self._order
                            if self._actions[i]["mode"] == "hold" and (i in held or i in tapped)]
            if active_holds:
                return self._actions[active_holds[-1]]["prompt_text"], False
            return "", False

    def advance(self) -> None:
        with self._lock:
            self._remaining = max(0, self._remaining - 1)
            if self._remaining == 0:
                self._tap_id, self._tap_prompt = None, ""


# ── UI rendering (live trigger bar + data for key_handler.js) ────────────────


def dropdown_choices(actions) -> list[tuple[str, str]]:
    choices = []
    for a in actions or []:
        bits = [a["name"], a["mode"]]
        if a.get("key"):
            bits.append(f"[{a['key']}]")
        choices.append((" · ".join(bits), a["id"]))
    return choices


def render_custom_actions_html(actions) -> str:
    """Trigger buttons for every saved action + JSON data read by key_handler.js.

    Buttons are plain HTML handled by key_handler.js (event delegation), so the
    number of actions is unlimited and no Gradio slots are involved.
    """
    clean = normalize_custom_actions(actions)
    data = [{"id": a["id"], "name": a["name"], "mode": a["mode"], "key": a["key"],
             "token": token_for(a["id"])} for a in clean]
    attr = html.escape(json.dumps(data, ensure_ascii=False), quote=True)
    parts = [f'<div id="fe-custom-actions-data" class="fe-ca-bar" data-actions="{attr}">']
    if not clean:
        parts.append('<span class="fe-ca-empty">No custom moves yet — add one under '
                     '<b>Custom Moves &amp; Actions</b>.</span>')
    else:
        parts.append('<span class="fe-ca-label">Moves</span>')
        for a in clean:
            key_badge = f'<kbd>{html.escape(a["key"])}</kbd>' if a["key"] else ""
            mode_cls = "fe-ca-btn--hold" if a["mode"] == "hold" else "fe-ca-btn--tap"
            title = html.escape(f'{a["mode"].upper()}: {a["prompt_text"]}', quote=True)
            parts.append(
                f'<span role="button" tabindex="0" class="fe-ca-btn {mode_cls}" '
                f'data-custom-action-id="{html.escape(a["id"], quote=True)}" '
                f'data-custom-action-mode="{a["mode"]}" title="{title}">'
                f'{key_badge}<span>{html.escape(a["name"])}</span></span>'
            )
    parts.append("</div>")
    return "".join(parts)

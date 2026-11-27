"""
web_client/keyboard.py — Keyboard state management and conflict resolution.
"""
import json
import sys
from pathlib import Path

# Ensure the web_client module is on the path
_web_client_dir = Path(__file__).parent
if str(_web_client_dir) not in sys.path:
    sys.path.insert(0, str(_web_client_dir))

from web_client.config import KEY_ORDER, CONFLICT_GROUPS
from web_client.state import state
from abot_world.iris.utils.action_conditions import CONTROL_TEXT
from web_client.custom_actions import TOKEN_PREFIX, split_custom_tokens

_MAX_TOKENS = 64
_MAX_TOKEN_LEN = 80


def _resolve_conflicts(keys: set, high_priority: set) -> set:
    """Conflict resolution: for each conflict pair, if both keys are present, keep the one in high_priority.
    If both or neither are in high_priority, keep both (do not drop either).
    """
    result = set(keys)
    for a, b in CONFLICT_GROUPS:
        if a not in result or b not in result:
            continue
        # Both keys are present; drop one according to priority
        a_is_high = a in high_priority
        b_is_high = b in high_priority
        if a_is_high and not b_is_high:
            result.discard(b)
        elif b_is_high and not a_is_high:
            result.discard(a)
        # Both or neither are in high_priority: leave them for the upper layer
    return result


def _sample_key_snapshot():
    """Sample the key state once before each block starts.

    Merge rule: combined = pressed ∪ activated; on conflict, activated wins over pressed.
    Clear activated after sampling (consume it); leave pressed alone so held keys keep applying.

    Return the move/look dictionary, held and tapped basic-action sets, and
    held and tapped custom-action ids (from ``CUSTOM:<id>`` tokens).
    """
    with state._key_lock:
        pressed = state.frontend_pressed
        activated = state.frontend_activated
        combined = pressed | activated
        combined = _resolve_conflicts(combined, high_priority=activated)
        held_actions = pressed & CONTROL_TEXT.keys()
        tapped_actions = activated & CONTROL_TEXT.keys()
        _, held_custom = split_custom_tokens(pressed)
        _, tapped_custom = split_custom_tokens(activated)
        state.frontend_activated.clear()
    snapshot = {k: (k in combined) for k in KEY_ORDER}
    state.key_snapshot = snapshot
    return snapshot, held_actions, tapped_actions, held_custom, tapped_custom


def _clean_tokens(values) -> set:
    """Keep only short string tokens (built-in key names or CUSTOM:<id>)."""
    tokens = set()
    for value in values or []:
        if isinstance(value, str) and 0 < len(value) <= _MAX_TOKEN_LEN:
            tokens.add(value)
            if len(tokens) >= _MAX_TOKENS:
                break
    return tokens


def on_key_update(key_json: str):
    """Accept key-state JSON from the frontend and update StreamState."""
    if not key_json or not key_json.strip():
        return
    try:
        data = json.loads(key_json)
        pressed = _clean_tokens(data.get("pressed", []))
        activated = _clean_tokens(data.get("activated", []))
    except Exception:
        return
    with state._key_lock:
        state.frontend_pressed = pressed
        # |= merge so short taps are not overwritten; activated has priority and a newly reported activated key wins conflicts
        merged = state.frontend_activated | activated
        state.frontend_activated = _resolve_conflicts(merged, high_priority=activated)

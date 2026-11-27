"""Live global-world prompt composition (384-token global_prompt / shared_prompt).

The Character action bar writes only the 128-token local slot (moves, skills,
and mid-play spawns). Weather, fog, lighting, time of day, and scenery live in
``state.shared_prompt`` (the 384-token global slot). This module composes a
mid-stream global update that:

* keeps the preset / reshaped character and setting
* overrides conflicting weather, fog, atmosphere, lighting, and sky cues
* stays inside the 384-token budget, always preferring the user's new global
  description over leftover baseline text
* never requests a stream reset

The official baseline (preset load, Awaken your world, or Reshape your world)
is stored separately so Reset can restore it live.
"""
from __future__ import annotations

import re
import threading

# Iris encodes the global row with max_length=384 (see inference_text.py).
GLOBAL_PROMPT_MAX_TOKENS = 384

# Lead-in that tells the model the new atmosphere replaces earlier cues.
_OVERLAY_LEAD = (
    "Current weather, atmosphere, lighting and time of day "
    "(this replaces any other weather, fog, mist, lighting or sky described later): "
)

_CLEAR_VISIBILITY_RE = re.compile(
    r"\b(?:clear(?:ing|s|ed)?|remove(?:s|d|ing)?|lift(?:s|ed|ing)?|"
    r"dispel(?:s|led|ling)?|disperse(?:s|d)?|without|no)\b"
    r".{0,48}\b(?:fog|mist|haze|smog)\b"
    r"|"
    r"\b(?:fog|mist|haze|smog)\b.{0,48}\b"
    r"(?:clear(?:s|ed)?|gone|lifts|lifted|disperses|vanishes|vanished)\b",
    re.IGNORECASE | re.DOTALL,
)

# Atmosphere nouns and adjectives we strip from the baseline so they cannot
# fight the live overlay. Landscape words such as "snowy shore" or "snowfield"
# are intentionally not in this list.
_WEATHER_NOUNS = (
    r"fog|fogs|mist|mists|haze|smog|vapor|vapours|vapors|"
    r"rain|rains|rainfall|drizzle|storm|storms|thunderstorm|"
    r"overcast(?:\s+sky)?|clouds?|skies|sky|"
    r"aurora|auroras|sunlight|sunshine|moonlight|starlight|daylight|"
    r"twilight|dusk|dawn|sunrise|sunset|weather"
)
_WEATHER_ADJECTIVES = (
    r"foggy|misty|hazy|rainy|stormy|overcast|cloudy|sunny|sunlit|moonlit|"
    r"gloomy|murky|drizzling"
)
_TIME_NOUNS = (
    r"morning|evening|night|nighttime|afternoon|noon|midnight|daytime"
)
_INTENSIFIERS = (
    r"dense|thick|heavy|light|thin|low|rolling|gray|grey|white|dark|green|"
    r"bright|warm|cold|soft|pale|deep|dim"
)
_PREPS = r"in|under|beneath|through|amid(?:st)?|with|into|during|at|on|across"

_MODIFIERS = rf"(?:(?:{_WEATHER_ADJECTIVES}|{_INTENSIFIERS})\s+)*"
_ARTICLE = r"(?:the\s+|a\s+|an\s+)?"
_WEATHER_NP = rf"{_ARTICLE}{_MODIFIERS}(?:{_WEATHER_NOUNS})"
_TIME_NP = rf"{_ARTICLE}{_MODIFIERS}(?:{_WEATHER_ADJECTIVES}\s+)?(?:{_TIME_NOUNS})"

# "in dense fog and misty weather", "under green aurora", "on a foggy morning"
_PREP_PHRASE_RE = re.compile(
    rf"\b(?:{_PREPS})\s+(?:{_WEATHER_NP}|{_TIME_NP})"
    rf"(?:\s+and\s+(?:{_WEATHER_NP}|{_TIME_NP}))?",
    re.IGNORECASE,
)

# Leftover attributive weather adjectives: "misty weather" already handled;
# also "the foggy forest path" -> "the forest path".
_ATTR_ADJ_RE = re.compile(
    rf"\b(?:{_WEATHER_ADJECTIVES})\s+(?=(?:weather|path|road|forest|shore|air|hill|field|trail|ground|landscape|scene|morning|evening|night|day)\b)",
    re.IGNORECASE,
)

_BARE_WEATHER_RE = re.compile(
    rf"\b(?:{_WEATHER_ADJECTIVES}|{_WEATHER_NOUNS})\b",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

# Setting / character terms that keep a sentence even if it also mentions sky.
_SETTING_RE = re.compile(
    r"\b(?:character|person|human|hiker|traveler|traveller|camel|hunter|"
    r"anatomy|clothes|clothing|coat|shirt|trousers|backpack|cloak|"
    r"camera|view|third-person|path|trail|road|forest|trees|lake|"
    r"mountain|shore|shoreline|dunes|desert|castle|rocks|fields|"
    r"snowfield|snowy|snow)\b",
    re.IGNORECASE,
)

# After stripping, drop remnant sentences that no longer say anything useful.
_EMPTY_REMNANT_RE = re.compile(
    r"^(?:the\s+air\s+is(?:\s+thick)?|it\s+is|there\s+is|the\s+weather\s+is"
    r"|lighting\s+is|the\s+sky\s+is)[\s.]*$",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Overestimate UMT5/T5 tokens so we stay inside the 384-token global slot."""
    if not text:
        return 0
    pieces = _WORD_RE.findall(text)
    # Subword splits plus a small constant margin; also a chars/3 floor.
    return max(len(pieces) + max(len(pieces) // 3, 1), (len(text) + 2) // 3)


def _clean_spaces(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "")
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r",\s*,+", ", ", text)
    text = re.sub(r"\band\s+and\b", "and", text)
    text = re.sub(r",\s*and\s+and\b", " and", text)
    text = re.sub(r"\(\s*\)", "", text)
    return text.strip(" ,;:-")


def _drop_keep_list_item(text: str, item: str) -> str:
    """Remove a word such as 'lighting' from 'keep the original a, b, lighting and c' lists."""
    token = re.escape(item)
    text = re.sub(rf",\s*{token}\s+and\s+", " and ", text, flags=re.IGNORECASE)
    text = re.sub(rf",\s*{token}\b", "", text, flags=re.IGNORECASE)
    text = re.sub(rf"\band\s+{token}\b", "", text, flags=re.IGNORECASE)
    text = re.sub(rf"\b{token}\s+and\s+", "", text, flags=re.IGNORECASE)
    return text


def _format_overlay(overlay: str) -> str:
    text = overlay.strip()
    if text and text[-1] not in ".!?":
        text += "."
    return _OVERLAY_LEAD + text


def _reinforcement_for(overlay: str) -> str:
    """Add a short explicit 'no fog' cue when the user is clearly clearing visibility."""
    if _CLEAR_VISIBILITY_RE.search(overlay or ""):
        return "The air is completely clear, with no fog, mist, or haze."
    return ""


def _cleanup_sentence(sentence: str) -> str:
    text = _clean_spaces(sentence)
    if not text:
        return ""
    if _EMPTY_REMNANT_RE.match(text.rstrip(".")):
        return ""
    # Too little left (just a preposition / article leftover).
    words = re.findall(r"[A-Za-z']+", text)
    if len(words) < 3:
        return ""
    if text[-1] not in ".!?":
        text += "."
    # Restore leading capital if we stripped the start of a sentence.
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def strip_atmosphere_cues(text: str) -> str:
    """Remove weather, fog, lighting, sky, and time-of-day cues from a baseline prompt.

    Character, clothing, anatomy, camera, and landscape wording is kept, including
    setting words such as "snowy shore". 'lighting' is dropped from keep-the-original
    lists so it cannot fight a live lighting change.
    """
    raw = " ".join((text or "").split())
    if not raw:
        return ""
    raw = _drop_keep_list_item(raw, "lighting")
    kept: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(raw):
        sentence = sentence.strip()
        if not sentence:
            continue
        scrubbed = _PREP_PHRASE_RE.sub("", sentence)
        scrubbed = _ATTR_ADJ_RE.sub("", scrubbed)
        # If a sentence is now only atmosphere (no setting/character terms) and
        # still has weather words, drop it rather than leave conflicting cues.
        leftover = _clean_spaces(scrubbed)
        if _BARE_WEATHER_RE.search(leftover) and not _SETTING_RE.search(leftover):
            continue
        # Strip remaining bare weather tokens that would still fight the overlay,
        # but only when they are not part of a setting phrase already allowed.
        if _BARE_WEATHER_RE.search(leftover):
            leftover = _BARE_WEATHER_RE.sub("", leftover)
        cleaned = _cleanup_sentence(leftover)
        if cleaned:
            kept.append(cleaned)
    return _clean_spaces(" ".join(kept))


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    text = (text or "").strip()
    if not text or max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    sentences = _SENTENCE_SPLIT_RE.split(text)
    kept: list[str] = []
    for sent in sentences:
        candidate = " ".join(kept + [sent]).strip()
        if estimate_tokens(candidate) <= max_tokens:
            kept.append(sent)
        else:
            break
    if kept:
        return " ".join(kept).strip()
    words = text.split()
    kept_words: list[str] = []
    for word in words:
        candidate = " ".join(kept_words + [word])
        if estimate_tokens(candidate) <= max_tokens:
            kept_words.append(word)
        else:
            break
    return " ".join(kept_words).strip()


def compose_global_prompt(
    baseline: str,
    overlay: str,
    max_tokens: int = GLOBAL_PROMPT_MAX_TOKENS,
) -> str:
    """Build a 384-token global prompt from a stored baseline plus a live overlay.

    The user's overlay is always kept in full (unless it alone exceeds the
    budget). Conflicting atmosphere cues are stripped from the baseline, and
    any leftover baseline is added after the overlay and trimmed to fit.
    """
    baseline = " ".join((baseline or "").split())
    overlay = " ".join((overlay or "").split())
    if not overlay:
        return _truncate_to_tokens(baseline, max_tokens) if baseline else ""

    parts = [_format_overlay(overlay)]
    reinforcement = _reinforcement_for(overlay)
    if reinforcement:
        parts.append(reinforcement)
    lead_block = " ".join(parts)
    remaining = max_tokens - estimate_tokens(lead_block)
    if remaining <= 0:
        return _truncate_to_tokens(lead_block, max_tokens)

    cleaned = strip_atmosphere_cues(baseline) if baseline else ""
    if not cleaned:
        return lead_block
    trimmed = _truncate_to_tokens(cleaned, remaining)
    if not trimmed:
        return lead_block
    return f"{lead_block} {trimmed}".strip()


class LiveWorldPrompt:
    """Thread-safe live global-world overlay on top of a stored baseline prompt."""

    def __init__(self):
        self._lock = threading.Lock()
        self._baseline = ""
        self._overlay = ""

    def set_baseline(self, text: str, *, clear_overlay: bool = True) -> str:
        """Store the official preset / reshaped global prompt.

        When ``clear_overlay`` is true (the default), any live change is dropped
        and the returned prompt is the new baseline.
        """
        cleaned = " ".join((text or "").split())
        with self._lock:
            self._baseline = cleaned
            if clear_overlay:
                self._overlay = ""
            overlay = self._overlay
        if overlay:
            return compose_global_prompt(cleaned, overlay)
        return cleaned

    def apply(self, overlay: str) -> str:
        """Apply a live global change on top of the baseline. Does not reset the stream."""
        cleaned = " ".join((overlay or "").split())
        if not cleaned:
            return self.composed()
        with self._lock:
            self._overlay = cleaned
            baseline = self._baseline
        composed = compose_global_prompt(baseline, cleaned)
        print(f">>> live_world update: {cleaned}", flush=True)
        return composed

    def reset(self) -> str:
        """Restore the stored baseline live, with no stream reset."""
        with self._lock:
            self._overlay = ""
            baseline = self._baseline
        print(">>> live_world reset", flush=True)
        return baseline

    def discard_overlay(self) -> None:
        """Drop a live change silently (e.g. Seal / Awaken) without logging Reset."""
        with self._lock:
            self._overlay = ""

    def composed(self) -> str:
        with self._lock:
            baseline, overlay = self._baseline, self._overlay
        return compose_global_prompt(baseline, overlay)

    def baseline(self) -> str:
        with self._lock:
            return self._baseline

    def overlay(self) -> str:
        with self._lock:
            return self._overlay

    def status(self) -> str:
        text = self.overlay()
        if text:
            return f"Active world: {text}"
        return ""

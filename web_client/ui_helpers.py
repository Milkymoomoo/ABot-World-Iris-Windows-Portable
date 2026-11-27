"""
web_client/ui_helpers.py — UI formatting helpers (view layer).
"""
import html

# Approximate monospaced character budget for one status-bar line (display only; works with CSS single-line ellipsis)
PROMPT_STATUS_DISPLAY_MAX_CHARS = 56


def truncate_prompt_one_line(prompt: str, max_chars: int = PROMPT_STATUS_DISPLAY_MAX_CHARS) -> str:
    """Collapse to a single line and cap the length, using an ellipsis if needed (keeps status Markdown from wrapping and relayout-flickering)."""
    t = " ".join((prompt or "").split())
    if max_chars <= 0:
        return ""
    if len(t) <= max_chars:
        return t
    if max_chars == 1:
        return "…"
    return t[: max_chars - 1] + "…"


def format_current_prompt_md(prompt: str) -> str:
    """Right slot: show the active prompt on one line (the inference-side prompt wins if it differs from the text box)."""
    line = truncate_prompt_one_line(prompt)
    return f"**Current prompt**: {line}"


def format_status_md(data: dict) -> str:
    """Left status bar: counts and speed only (no prompt)."""
    return (
        f"Generated: {data['block_count']} blocks | {data['frame_count']} frames | {data['elapsed']:.1f}s\n"
        f"Inference speed: {data['bps']:.2f} blocks/s | {data['fps']:.1f} fps"
    )


def format_progress_bar_html(played: int, generated: int, total: int, world_label: str = "") -> str:
    """Build the cyberpunk dual progress-bar HTML.

    ``total > 0``: a finite session cap (ABOT_MAX_BLOCKS) —
        Played = magenta (#ff2a6d), generated but not yet played = cyan (#05d9e8),
        not yet generated = dark background.
    ``total <= 0``: unlimited session — a live streaming bar with frame counts
        and no ceiling, until the player clicks Seal.
    ``world_label`` (optional, e.g. "Recalled: Forest Clearing (x=12, y=-4)") is
    shown as a third status line.
    """
    world_html = (
        f'<div class="fe-progress-world-label">{html.escape(world_label)}</div>'
        if world_label else ""
    )
    if total <= 0:
        if played <= 0 and generated <= 0:
            return ""
        return (
            f'<div class="fe-progress-wrap fe-progress-wrap--unlimited">'
            f'<div class="fe-progress-track fe-progress-track--unlimited">'
            f'<div class="fe-progress-stream"></div></div>'
            f'<div class="fe-progress-label">'
            f'<span class="fe-progress-played-label">Played {played} frames</span>'
            f'<span class="fe-progress-generated-label">Generated {generated} frames (Unlimited)</span>'
            f'</div>{world_html}</div>'
        )

    played_pct = min(100.0, max(0.0, played / total * 100))
    generated_pct = min(100.0, max(0.0, generated / total * 100))

    return (
        f'<div class="fe-progress-wrap">'
        f'<div class="fe-progress-track">'
        f'<div class="fe-progress-generated" style="width: {generated_pct:.1f}%">'
        f'<div class="fe-progress-played" style="width: {(played_pct / generated_pct * 100) if generated_pct > 0 else 0:.1f}%">'
        f'</div></div></div>'
        f'<div class="fe-progress-label">'
        f'<span class="fe-progress-played-label">Played {played}/{total} frames</span>'
        f'<span class="fe-progress-generated-label">Generated {generated}/{total} frames</span>'
        f'</div>{world_html}</div>'
    )

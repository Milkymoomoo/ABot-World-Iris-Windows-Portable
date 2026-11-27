"""
web_client/config.py — Global config: paths, reference-image directories, streaming resolution, and other constants.
"""
import os
from pathlib import Path

from abot_world.common.examples import DEFAULT_EXAMPLE
from abot_world.iris.config import (
    KEY_ORDER, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH, OUTPUT_DIR,
    PROJECT_ROOT, STREAM_HEIGHT, STREAM_WIDTH, VIDEO_FPS,
    load_interactive_config as load_ui_config,
)

# ── Paths ────────────────────────────────────────────────────────────────────
WEB_DIR = Path(__file__).resolve().parent

# ── Debug mode ─────────────────────────────────────────────────────────────────
# Frontend-only debug: start the web UI without loading the model. Enable with ABOTWORLD_DEBUG_FRONTEND=1
DEBUG_FRONTEND_ONLY = os.environ.get(
    "ABOTWORLD_DEBUG_FRONTEND", ""
).strip().lower() in ("1", "true", "yes")

# ── Reference images ───────────────────────────────────────────────────────────────────
DEFAULT_REF_IMAGE = str(DEFAULT_EXAMPLE.first_frame)

def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"[CONFIG] Ignoring {name}={raw!r}: not a whole number; using {default}.", flush=True)
        return default


# ── Runtime thresholds ───────────────────────────────────────────────────────────────
FRAME_QUEUE_SIZE = 1                 # Maximum frame-queue depth (1 = less pre-buffer lag)
QUEUE_POLL_TIMEOUT = 0.5             # Queue poll timeout (seconds)
WORKER_JOIN_TIMEOUT = 10             # Worker thread join timeout (seconds)
SHUTDOWN_GRACE_SECONDS = 3           # Graceful shutdown wait (seconds)
# Session length cap in blocks. 0 (default) = unlimited: the world streams until
# you click Seal. Set ABOT_MAX_BLOCKS (e.g. 600 = the old 7201-frame cap) to stop
# automatically after that many blocks.
MAX_BLOCKS = max(0, _env_int("ABOT_MAX_BLOCKS", 0))
FRAMES_PER_BLOCK = 12                # Standard decoded frame count per block
FIRST_BLOCK_FRAMES = 9              # Decoded frame count of the first block (includes the reference image; fewer than a standard block)

# ── World saves (Location Persistence + Progress Snapshots) ─────────────────
# User data only: gitignored and excluded from drop-in release zips. Lives inside
# the repo folder, so the Docker deploy (bind-mounted repo) and the native
# Windows deploy share the same saves. ABOT_WORLD_SAVES_DIR can move it.
WORLD_SAVES_DIR = Path(os.environ.get("ABOT_WORLD_SAVES_DIR", "").strip() or (WEB_DIR / "world_saves"))

# ── Video output ───────────────────────────────────────────────────────────────────
VIDEO_CODEC = "libx264"                # Video codec
VIDEO_QUALITY = 8                      # Video quality (1-10, lower is higher quality)
MAX_VIDEO_HISTORY = 10                 # Maximum number of videos shown in the gallery
AUTO_DELETE_OLD_VIDEOS = True          # Automatically delete older videos on disk when over the limit

# ── Keyboard ─────────────────────────────────────────────────────────────────────
CONFLICT_GROUPS = [
    ("W", "S"),  # forward/back
    ("A", "D"),  # left/right
    ("I", "K"),  # up/down
    ("J", "L"),  # left/right
]

# ── Server ───────────────────────────────────────────────────────────────────
SERVER_NAME = os.environ.get("ABOTWORLD_SERVER_NAME", "127.0.0.1")
SERVER_PORT = int(os.environ.get("ABOTWORLD_SERVER_PORT", "2233"))
# SSL is disabled; use HTTP

_merged_ui_cfg = load_ui_config()
# Unified VAE type: wan2.2 | taew2_2 | mg_lightvae | mg_lightvae_v2
_vae_type = str(getattr(_merged_ui_cfg, "vae_type", "")).strip().lower()
if not _vae_type:
    _vae_type = "taew2_2"
VAE_TYPE = _vae_type
USE_FP8_GEMM = bool(getattr(_merged_ui_cfg, "use_fp8_gemm", False))
QUANT_TYPE = str(getattr(_merged_ui_cfg, "quant_type", "fp8-per-token")).strip().lower() or "fp8-per-token"

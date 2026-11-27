"""Iris configuration shared by the CLI and Gradio."""

import os
from pathlib import Path

from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs" / "iris"
DEFAULT_STREAM_CONFIG = CONFIG_DIR / "model_inference.yaml"
LOW_MEMORY_THRESHOLD_GB = 40
STREAM_HEIGHT = 704
STREAM_WIDTH = 1280
LATENT_CHANNELS = 48
LATENT_HEIGHT = STREAM_HEIGHT // 16
LATENT_WIDTH = STREAM_WIDTH // 16
OUTPUT_DIR = PROJECT_ROOT / "outputs"
VIDEO_FPS = 12
KEY_ORDER = list("WASDIJKL")


def load_iris_config(overlay=None):
    paths = [CONFIG_DIR / "default_config.yaml", CONFIG_DIR / "long_forcing_dmd.yaml"]
    if overlay:
        overlay = Path(overlay)
        if not overlay.is_absolute():
            overlay = PROJECT_ROOT / overlay
        paths.append(overlay)
    return OmegaConf.merge(*(OmegaConf.load(path) for path in paths))


def load_interactive_config():
    overlay = os.environ.get("ABOTWORLD_CONFIG")
    return load_iris_config(overlay if overlay else None)


def apply_stream_resolution(config=None):
    """Set STREAM_* / LATENT_* from image_or_video_shape (latent * 16)."""
    global STREAM_HEIGHT, STREAM_WIDTH, LATENT_HEIGHT, LATENT_WIDTH
    cfg = config if config is not None else load_interactive_config()
    shape = cfg.get("image_or_video_shape") if cfg is not None else None
    if shape is not None and len(shape) >= 5:
        LATENT_HEIGHT = int(shape[3])
        LATENT_WIDTH = int(shape[4])
        STREAM_HEIGHT = LATENT_HEIGHT * 16
        STREAM_WIDTH = LATENT_WIDTH * 16
    return STREAM_HEIGHT, STREAM_WIDTH


# Honor ABOTWORLD_CONFIG so Gradio and helpers follow the same 480p/720p shape.
apply_stream_resolution()

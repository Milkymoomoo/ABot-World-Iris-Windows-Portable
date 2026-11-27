"""
web_client/state.py — Global shared state (singleton).
"""
import os
import time
import threading
from pathlib import Path

from web_client.config import MAX_VIDEO_HISTORY, AUTO_DELETE_OLD_VIDEOS, OUTPUT_DIR
from web_client.example_scenes import ExampleSkill
from web_client.custom_actions import CustomActionRunner, load_custom_actions
from web_client.live_event import LiveEventRunner
from web_client.live_world import LiveWorldPrompt
from web_client.world_runtime import LocationRuntime, StreamMemory, WorkerTasks


class StreamState:
    def __init__(self):
        self.shared_prompt: str = ""
        self.is_running: bool = False
        self.waiting_for_new_frames: bool = False
        self.block_count: int = 0
        self.frame_count: int = 0
        self.start_time: float = 0.0
        self.ref_image_path: str | None = None
        self.example_skill: ExampleSkill | None = None
        # Keyboard interaction state
        self.frontend_pressed: set = set()    # keys currently held down
        self.frontend_activated: set = set()  # keys activated since the last report (not yet consumed by the worker)
        self.key_snapshot: dict = {}           # key state from the latest block sample (uppercase key name -> bool)
        self._key_lock = threading.Lock()     # lock protecting reads/writes of activated
        self.worker_error: str | None = None  # set when the worker raises; start_stream shows it in status and then clears it
        self.model_ready: bool = False  # True after the background model load finishes; Reshape your world can then be clicked
        self.is_stopping: bool = False  # Stopping transition flag: set by on_stop, cleared in start_stream's finally
        self.completion_status: str | None = None  # completion status: "completed" | "stopped" | None
        self.completion_deadline: float | None = None  # monotonic deadline for the completion toast
        self.played_frame_count: int = 0  # number of frames already played (yielded)
        # Video generation state (only for the video currently being written)
        self.current_video_writer = None       # video writer currently being written to
        self.current_video_path: str | None = None  # current video file path
        self.current_thumbnail_path: str | None = None  # current thumbnail file path
        self._video_cache: list[tuple[str, str, float]] | None = None  # (video path, thumbnail path, mtime) cache
        self._cache_time: float = 0.0  # cache update time
        # Persistent 5-slot character reference views (head / front / left / right / back)
        self.use_custom_char_refs: bool = False
        self.custom_char_ref_dir: str = ""
        # Unused by "Reshape your world" (mid-play prompt steering). Kept so a full
        # in-stream reset can still be requested if a caller sets this flag.
        self.reset_world_requested: bool = False
        # Session MP4 recording (default OFF: no writes to outputs/ during play)
        self.record_mp4: bool = False
        # Currently selected custom preset id, or None when a built-in world is selected
        self.selected_custom_preset_id: str | None = None
        # User-defined text moves/actions (CUSTOM:<id> tokens from keyboard, gamepad, or UI buttons)
        self.custom_action_runner = CustomActionRunner(load_custom_actions())
        # Mid-play Live Prompt Switch (128-token local_prompt). Never writes shared_prompt.
        self.live_event = LiveEventRunner()
        # Mid-play global-world overlay (384-token shared_prompt). Never resets the stream.
        self.live_world = LiveWorldPrompt()
        # ── World Location Persistence + Progress Snapshots ──
        # UI requests that must touch the live pipeline (save snapshot, recall a
        # location) run on the inference worker between blocks.
        self.worker_tasks = WorkerTasks()
        # Bounded in-RAM memory of the current/last stream (latent window, last frame).
        self.stream_memory = StreamMemory()
        # Pose tracking + opt-in location saves (OFF by default: zero disk writes).
        self.locations = LocationRuntime()
        # Set by "Load Snapshot & Resume"; consumed by the next Awaken.
        self.resume_plan = None
        # Set by "Recall Location" while no world is streaming; consumed by the next Awaken.
        self.start_override = None
        # One-line world status shown under the progress bar (e.g. "Resumed: ...").
        self.world_hud_label: str = ""
        # Why the last session ended on its own (finite cap / model limit), if it did.
        self.session_end_reason: str | None = None

    def reset_stats(self):
        self.block_count = 0
        self.frame_count = 0
        self.played_frame_count = 0
        self.start_time = time.time()
        self.completion_status = None
        self.completion_deadline = None

    def get_status_data(self, current_prompt: str) -> dict:
        """Return raw status data without any HTML formatting."""
        elapsed = time.time() - self.start_time if self.start_time > 0 else 0
        return {
            "prompt": current_prompt or "",
            "block_count": self.block_count,
            "frame_count": self.frame_count,
            "elapsed": elapsed,
            "bps": self.block_count / elapsed if elapsed > 0 else 0,
            "fps": self.frame_count / elapsed if elapsed > 0 else 0,
        }

    def format_status(self, current_prompt: str) -> str:
        """Deprecated: use get_status_data() + format_status_md() instead."""
        from ui_helpers import format_status_md
        return format_status_md(self.get_status_data(current_prompt))

    def _scan_outputs_dir(self) -> list[tuple[str, str, float]]:
        """Scan the outputs directory and return [(video path, thumbnail path, mtime), ...].
        
        Sorted by mtime descending (newest first).
        """
        videos = []
        if not OUTPUT_DIR.exists():
            return videos
        
        # Find all video files
        for video_file in OUTPUT_DIR.glob("stream_*.mp4"):
            # Find the matching thumbnail
            thumbnail_file = video_file.with_suffix(".png")
            if not thumbnail_file.exists():
                continue
            
            try:
                mtime = video_file.stat().st_mtime
                videos.append((str(video_file), str(thumbnail_file), mtime))
            except OSError:
                continue
        
        # Sort by mtime descending
        videos.sort(key=lambda x: x[2], reverse=True)
        return videos

    def _cleanup_old_videos(self, videos: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
        """Clean up old videos that exceed the limit.
        
        Returns:
            the video list after cleanup
        """
        if len(videos) <= MAX_VIDEO_HISTORY:
            return videos
        
        # videos to delete (the oldest ones)
        to_remove = videos[MAX_VIDEO_HISTORY:]
        for video_path, thumbnail_path, _ in to_remove:
            if AUTO_DELETE_OLD_VIDEOS:
                try:
                    os.remove(video_path)
                except FileNotFoundError:
                    pass
                except Exception:
                    pass
                try:
                    os.remove(thumbnail_path)
                except FileNotFoundError:
                    pass
                except Exception:
                    pass
        
        return videos[:MAX_VIDEO_HISTORY]

    def get_video_gallery_entries(self) -> list[tuple[str, str]]:
        """Get the entry list needed by the Videos gallery.
        
        Scan the outputs directory and return [(thumbnail path, video path), ...].
        Use a cache to avoid frequent I/O; the cache is valid for 1 second.
        """
        now = time.time()
        
        # Cache is valid; return it directly
        if self._video_cache is not None and (now - self._cache_time) < 1.0:
            return [(thumb, video) for video, thumb, _ in self._video_cache]
        
        # Scan the directory
        videos = self._scan_outputs_dir()
        
        # Clean up old videos
        videos = self._cleanup_old_videos(videos)
        
        # Update the cache
        self._video_cache = videos
        self._cache_time = now

        return [(thumb, video) for video, thumb, _ in videos]

    def invalidate_video_cache(self):
        """Invalidate the video cache so the next fetch rescans the directory."""
        self._video_cache = None
        self._cache_time = 0.0


# Global singleton
state = StreamState()

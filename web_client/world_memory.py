"""World Location Persistence and Progress Snapshot storage.

Everything here is plain Python + pathlib so it behaves the same in the Docker
(Linux) deploy and the native Windows portable deploy. Heavy libraries (torch,
numpy, Pillow) are only imported inside the functions that need them, and no
Gradio code lives here, so this module is easy to unit-test.

Folder layout (``web_client/world_saves/`` is gitignored and never shipped)::

    world_saves/<world_key>/locations/<location_id>/
        meta.json      id, name, x, y, yaw, sector, frame_index, prompt, ...
        thumb.webp     keyframe of the area (also used to re-encode if needed)
        latents.pt     clean latent frames of that moment (CPU, bf16, ~0.5 MB)
    world_saves/<world_key>/snapshots/<snapshot_id>/
        snapshot.json        name, counts, prompt, pose, config fingerprint, ...
        last_frame.png       exact last frame shown (also the preview)
        pipeline_state.pt    latent window + per-frame controls (+ KV indices)
        exact_kv/layer_NNN.pt  optional exact AI memory, one file per layer
        refs/                the character reference views that were in use

Writes are atomic: files go to a temporary name first and are swapped in with
``os.replace``; snapshot folders are built under ``.tmp-*`` and renamed into
place, so a crash or power cut never leaves a half-written save behind.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

try:
    from web_client.presets import slugify
except ImportError:  # pragma: no cover - running from inside web_client/
    from presets import slugify

LOCATIONS_DIR_NAME = "locations"
SNAPSHOTS_DIR_NAME = "snapshots"
LOCATION_META = "meta.json"
LOCATION_THUMB = "thumb.webp"
LOCATION_LATENTS = "latents.pt"
SNAPSHOT_META = "snapshot.json"
SNAPSHOT_FRAME = "last_frame.png"
SNAPSHOT_STATE = "pipeline_state.pt"
SNAPSHOT_KV_DIR = "exact_kv"
SNAPSHOT_REFS_DIR = "refs"
TMP_PREFIX = ".tmp-"
TRASH_PREFIX = ".trash-"

_SAFE_ID = re.compile(r"^[\w][\w-]{0,95}$", re.UNICODE)
MAX_NAME_LEN = 80
MAX_PROMPT_LEN = 4000

# ── Dead-reckoning pose tuning (one step = one generated block ≈ 1 second) ──
MOVE_UNITS_PER_BLOCK = 1.0
RUN_MULTIPLIER = 2.0
YAW_DEGREES_PER_BLOCK = 15.0
DEFAULT_SECTOR_SIZE = 8.0
MIN_SECTOR_SIZE = 2.0
MAX_SECTOR_SIZE = 64.0
FACINGS = "NESW"  # the same spot looks different when you turn around


class WorldSaveError(Exception):
    """User-facing error; ``message`` is safe to show in the UI."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


# ── Paths and names ──────────────────────────────────────────────────────────

def safe_id(value: str) -> str:
    """Validate an id that becomes a folder name (no separators, no dots)."""
    text = str(value or "")
    if not _SAFE_ID.match(text):
        raise WorldSaveError("That save name is not valid.")
    return text


def safe_child(root: Path, name: str) -> Path:
    """``root / name`` guaranteed to stay inside ``root`` (path-traversal safe)."""
    root = Path(root)
    child = root / safe_id(name)
    try:
        child.resolve().relative_to(root.resolve())
    except ValueError as exc:  # pragma: no cover - safe_id already blocks this
        raise WorldSaveError("That save name is not valid.") from exc
    return child


def clean_name(value: str, fallback: str) -> str:
    text = " ".join(str(value or "").split())[:MAX_NAME_LEN]
    return text or fallback


def name_to_id(name: str, fallback_prefix: str) -> str:
    slug = slugify(name)[:60].strip("-")
    if not slug or not _SAFE_ID.match(slug):
        slug = f"{fallback_prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    return slug


def world_key_for(*, custom_preset_id: str | None = None, example_label: str | None = None,
                  example_hash: str | None = None, image_path: str | None = None) -> str:
    """Stable folder key for the world (preset) the player is in.

    Custom presets use their preset id, bundled worlds their label, and an
    uploaded image that was never saved as a preset uses a hash of the file.
    """
    if custom_preset_id:
        slug = slugify(custom_preset_id)
        if slug:
            return f"preset-{slug}"[:96]
    if example_label or example_hash:
        slug = slugify(example_label or "") or slugify(example_hash or "")
        if slug:
            return f"world-{slug}"[:96]
    if image_path and Path(image_path).is_file():
        digest = hashlib.sha1(Path(image_path).read_bytes()).hexdigest()[:12]
        return f"image-{digest}"
    return "world-default"


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f"{TMP_PREFIX}{uuid.uuid4().hex[:8]}-{path.name}")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_json(path: Path, data: dict) -> None:
    _atomic_write_bytes(Path(path), json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))


def atomic_torch_save(path: Path, obj) -> None:
    import torch
    path = Path(path)
    tmp = path.with_name(f"{TMP_PREFIX}{uuid.uuid4().hex[:8]}-{path.name}")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def torch_load_cpu(path: Path):
    """Load a save made by this module. ``weights_only`` refuses arbitrary code."""
    import torch
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def save_image(path: Path, image, *, fmt: str) -> None:
    """Save a numpy HxWx3 uint8 array, PIL image, or image file path atomically."""
    from PIL import Image
    import io
    if isinstance(image, (str, Path)):
        img = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        img = image.convert("RGB")
    else:
        import numpy as np
        img = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    buffer = io.BytesIO()
    if fmt.upper() == "WEBP":
        img.save(buffer, format="WEBP", quality=88, method=4)
    else:
        img.save(buffer, format=fmt.upper())
    _atomic_write_bytes(Path(path), buffer.getvalue())


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _remove_tree(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=False)
    elif path.exists():
        path.unlink()


def _sweep_temp_dirs(folder: Path) -> None:
    """Remove leftovers of interrupted saves (``.tmp-*`` / ``.trash-*``)."""
    if not folder.is_dir():
        return
    for child in folder.iterdir():
        if child.name.startswith((TMP_PREFIX, TRASH_PREFIX)):
            try:
                _remove_tree(child)
            except OSError:
                pass


def dir_size_bytes(folder: Path) -> int:
    total = 0
    for path in Path(folder).rglob("*"):
        if path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                pass
    return total


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("bytes", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "bytes" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"  # pragma: no cover


# ── Pose tracking ────────────────────────────────────────────────────────────

@dataclass
class Pose:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0  # degrees, 0 = the direction you faced when the world started

    def to_dict(self) -> dict:
        return {"x": round(self.x, 3), "y": round(self.y, 3), "yaw": round(self.yaw, 2)}

    @classmethod
    def from_dict(cls, data) -> "Pose":
        data = data if isinstance(data, dict) else {}
        def num(key):
            try:
                value = float(data.get(key, 0.0))
            except (TypeError, ValueError):
                return 0.0
            return value if math.isfinite(value) else 0.0
        return cls(num("x"), num("y"), num("yaw") % 360.0)


class PoseTracker:
    """Lightweight dead-reckoning of where the player is, from movement inputs.

    Iris has no real coordinates, so this is an estimate: W/S walk forward/back,
    A/D strafe, J/L turn (mouse-look and gamepad sticks arrive as the same
    I/J/K/L keys), and Shift doubles the walking speed. One update per block.
    """

    def __init__(self, sector_size: float = DEFAULT_SECTOR_SIZE):
        self.pose = Pose()
        self.sector_size = clamp_sector_size(sector_size)

    def reset(self, pose: Pose | dict | None = None) -> None:
        self.pose = pose if isinstance(pose, Pose) else Pose.from_dict(pose)

    def step(self, keys: dict, *, running: bool = False, blocks: float = 1.0) -> Pose:
        keys = keys or {}
        turn = (1.0 if keys.get("L") else 0.0) - (1.0 if keys.get("J") else 0.0)
        self.pose.yaw = (self.pose.yaw + turn * YAW_DEGREES_PER_BLOCK * blocks) % 360.0
        forward = (1.0 if keys.get("W") else 0.0) - (1.0 if keys.get("S") else 0.0)
        strafe = (1.0 if keys.get("D") else 0.0) - (1.0 if keys.get("A") else 0.0)
        if forward or strafe:
            speed = MOVE_UNITS_PER_BLOCK * (RUN_MULTIPLIER if running else 1.0) * blocks
            norm = math.hypot(forward, strafe)
            rad = math.radians(self.pose.yaw)
            # yaw 0 faces +y; turning right (L) rotates toward +x.
            dx = (forward * math.sin(rad) + strafe * math.cos(rad)) / norm
            dy = (forward * math.cos(rad) - strafe * math.sin(rad)) / norm
            self.pose.x += dx * speed
            self.pose.y += dy * speed
        return self.pose

    def sector(self) -> str:
        return sector_key(self.pose, self.sector_size)


def clamp_sector_size(value) -> float:
    try:
        size = float(value)
    except (TypeError, ValueError):
        size = DEFAULT_SECTOR_SIZE
    if not math.isfinite(size):
        size = DEFAULT_SECTOR_SIZE
    return min(MAX_SECTOR_SIZE, max(MIN_SECTOR_SIZE, size))


def sector_key(pose: Pose, sector_size: float = DEFAULT_SECTOR_SIZE) -> str:
    """Grid cell + facing bucket, e.g. ``"3:-1:E"``."""
    size = clamp_sector_size(sector_size)
    sx = math.floor(pose.x / size)
    sy = math.floor(pose.y / size)
    step = 360.0 / len(FACINGS)
    facing = FACINGS[int(((pose.yaw % 360.0) + step / 2) // step) % len(FACINGS)]
    return f"{sx}:{sy}:{facing}"


def config_fingerprint(*, config_name: str, height: int, width: int, latent_channels: int,
                       latent_height: int, latent_width: int, local_attn_size: int,
                       num_frame_per_block: int, vae_type: str) -> dict:
    return {
        "config_name": str(config_name),
        "resolution": f"{int(width)}x{int(height)}",
        "latent_channels": int(latent_channels),
        "latent_shape": [int(latent_channels), int(latent_height), int(latent_width)],
        "local_attn_size": int(local_attn_size),
        "num_frame_per_block": int(num_frame_per_block),
        "vae_type": str(vae_type),
    }


def latents_compatible(saved_fp: dict | None, current_fp: dict | None) -> bool:
    """Saved latents can be fed to the current model only if their shape matches."""
    if not saved_fp or not current_fp:
        return False
    return list(saved_fp.get("latent_shape") or []) == list(current_fp.get("latent_shape") or [])


# ── Location store ─────────────────────────────────────────────────────────────

@dataclass
class LocationRecord:
    id: str
    name: str
    x: float
    y: float
    yaw: float
    sector: str
    frame_index: int
    prompt: str
    timestamp: str
    world_key: str
    pinned: bool = False
    fingerprint: dict = field(default_factory=dict)
    has_latents: bool = False
    folder: Path = field(default_factory=Path)

    @property
    def thumb(self) -> Path:
        return self.folder / LOCATION_THUMB

    @property
    def latents_path(self) -> Path:
        return self.folder / LOCATION_LATENTS

    def label(self) -> str:
        kind = "Pinned" if self.pinned else "Auto"
        return f"{self.name} · ({self.x:.0f}, {self.y:.0f}) · {kind} · {self.timestamp.replace('T', ' ')}"

    def to_json(self) -> dict:
        return {
            "id": self.id, "name": self.name, "x": round(self.x, 3), "y": round(self.y, 3),
            "yaw": round(self.yaw, 2), "sector": self.sector, "frame_index": int(self.frame_index),
            "prompt": self.prompt, "timestamp": self.timestamp, "preset_slug": self.world_key,
            "pinned": bool(self.pinned), "fingerprint": dict(self.fingerprint),
            "has_latents": bool(self.has_latents),
        }


class LocationStore:
    """Saved areas for one world. Creating the store writes nothing to disk."""

    def __init__(self, root: Path, world_key: str, *, max_auto: int = 120):
        self.world_key = safe_id(world_key)
        self.root = Path(root)
        self.folder = self.root / self.world_key / LOCATIONS_DIR_NAME
        self.max_auto = max(1, int(max_auto))

    def list(self) -> list[LocationRecord]:
        if not self.folder.is_dir():
            return []
        records = []
        for child in self.folder.iterdir():
            if not child.is_dir() or child.name.startswith((TMP_PREFIX, TRASH_PREFIX)):
                continue
            record = self._load(child)
            if record is not None:
                records.append(record)
        records.sort(key=lambda r: r.timestamp, reverse=True)
        return records

    def _load(self, folder: Path) -> LocationRecord | None:
        data = _read_json(folder / LOCATION_META)
        if data is None or data.get("id") != folder.name:
            return None
        try:
            return LocationRecord(
                id=folder.name, name=clean_name(data.get("name"), folder.name),
                x=float(data.get("x", 0.0)), y=float(data.get("y", 0.0)),
                yaw=float(data.get("yaw", 0.0)), sector=str(data.get("sector", "")),
                frame_index=int(data.get("frame_index", 0)),
                prompt=str(data.get("prompt", ""))[:MAX_PROMPT_LEN],
                timestamp=str(data.get("timestamp", "")), world_key=self.world_key,
                pinned=bool(data.get("pinned", False)),
                fingerprint=dict(data.get("fingerprint") or {}),
                has_latents=(folder / LOCATION_LATENTS).is_file(), folder=folder,
            )
        except (TypeError, ValueError):
            return None

    def get(self, location_id: str) -> LocationRecord | None:
        try:
            folder = safe_child(self.folder, location_id)
        except WorldSaveError:
            return None
        return self._load(folder) if folder.is_dir() else None

    def save(self, *, name: str, pose: Pose, sector: str, frame_index: int, prompt: str,
             image, latents=None, pinned: bool = False, fingerprint: dict | None = None) -> LocationRecord:
        """Write one location (thumbnail, metadata, optional latents)."""
        if image is None:
            raise WorldSaveError("No frame is available yet to save this location.")
        _sweep_temp_dirs(self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        location_id = f"{'pin' if pinned else 'auto'}-{stamp}-{uuid.uuid4().hex[:6]}"
        final = safe_child(self.folder, location_id)
        staging = self.folder / f"{TMP_PREFIX}{location_id}"
        staging.mkdir(parents=True)
        try:
            save_image(staging / LOCATION_THUMB, image, fmt="WEBP")
            if latents is not None:
                atomic_torch_save(staging / LOCATION_LATENTS, latents.detach().to("cpu").contiguous())
            record = LocationRecord(
                id=location_id,
                name=clean_name(name, f"Area {sector}" if not pinned else "Pinned place"),
                x=pose.x, y=pose.y, yaw=pose.yaw, sector=sector, frame_index=int(frame_index),
                prompt=str(prompt or "")[:MAX_PROMPT_LEN], timestamp=_now_iso(),
                world_key=self.world_key, pinned=pinned, fingerprint=dict(fingerprint or {}),
                has_latents=latents is not None, folder=final,
            )
            atomic_write_json(staging / LOCATION_META, record.to_json())
            os.replace(staging, final)
        finally:
            if staging.exists():
                _remove_tree(staging)
        if not pinned:
            self.prune_auto()
        return record

    def load_latents(self, record: LocationRecord):
        return torch_load_cpu(record.latents_path) if record.latents_path.is_file() else None

    def delete(self, location_id: str) -> LocationRecord:
        record = self.get(location_id)
        if record is None:
            raise WorldSaveError("That saved location no longer exists.")
        _remove_tree(record.folder)
        return record

    def clear(self) -> int:
        records = self.list()
        for record in records:
            _remove_tree(record.folder)
        _sweep_temp_dirs(self.folder)
        return len(records)

    def prune_auto(self) -> int:
        """Keep at most ``max_auto`` automatic saves (pinned places are never pruned)."""
        auto = [r for r in self.list() if not r.pinned]
        removed = 0
        for record in auto[self.max_auto:]:
            _remove_tree(record.folder)
            removed += 1
        return removed

    def by_sector(self) -> dict[str, LocationRecord]:
        """Newest pinned (else newest auto) location for each sector."""
        best: dict[str, LocationRecord] = {}
        for record in self.list():  # newest first
            current = best.get(record.sector)
            if current is None or (record.pinned and not current.pinned):
                best[record.sector] = record
        return best


# ── Snapshot store ─────────────────────────────────────────────────────────────

@dataclass
class SnapshotRecord:
    id: str
    meta: dict
    folder: Path

    @property
    def name(self) -> str:
        return clean_name(self.meta.get("name"), self.id)

    @property
    def frame_path(self) -> Path:
        return self.folder / SNAPSHOT_FRAME

    @property
    def state_path(self) -> Path:
        return self.folder / SNAPSHOT_STATE

    @property
    def kv_dir(self) -> Path:
        return self.folder / SNAPSHOT_KV_DIR

    @property
    def refs_dir(self) -> Path:
        return self.folder / SNAPSHOT_REFS_DIR

    @property
    def has_exact_kv(self) -> bool:
        return bool(self.meta.get("has_exact_kv")) and self.kv_dir.is_dir()

    def label(self) -> str:
        stamp = str(self.meta.get("timestamp", "")).replace("T", " ")
        return f"{self.name} · {stamp} · {int(self.meta.get('played_frame_count', 0))} frames"

    def summary_md(self) -> str:
        meta = self.meta
        pose = Pose.from_dict(meta.get("pose"))
        prompt = " ".join(str(meta.get("shared_prompt", "")).split())
        if len(prompt) > 140:
            prompt = prompt[:139] + "…"
        memory = ("exact AI memory + recent frames" if self.has_exact_kv
                  else "recent frames (latent window)" if meta.get("has_latent_window")
                  else "saved picture only")
        fp = meta.get("fingerprint") or {}
        resume = [memory, fp.get("resolution"), f"size on disk: {format_bytes(int(meta.get('size_bytes', 0)))}"]
        return (
            f"**{self.name}** — saved {str(meta.get('timestamp', '')).replace('T', ' ')}  \n"
            f"Frames played: {int(meta.get('played_frame_count', 0))} · generated: "
            f"{int(meta.get('frame_count', 0))} · position ({pose.x:.0f}, {pose.y:.0f}), "
            f"facing {pose.yaw:.0f}°  \n"
            f"Resume data: {' · '.join(part for part in resume if part)}  \n"
            f"Prompt: {prompt or '(empty)'}"
        )


class SnapshotStore:
    """Progress snapshots for one world. Creating the store writes nothing."""

    def __init__(self, root: Path, world_key: str):
        self.world_key = safe_id(world_key)
        self.root = Path(root)
        self.folder = self.root / self.world_key / SNAPSHOTS_DIR_NAME

    def list(self) -> list[SnapshotRecord]:
        if not self.folder.is_dir():
            return []
        records = []
        for child in self.folder.iterdir():
            if not child.is_dir() or child.name.startswith((TMP_PREFIX, TRASH_PREFIX)):
                continue
            record = self.get(child.name)
            if record is not None:
                records.append(record)
        records.sort(key=lambda r: str(r.meta.get("timestamp", "")), reverse=True)
        return records

    def get(self, snapshot_id: str) -> SnapshotRecord | None:
        try:
            folder = safe_child(self.folder, snapshot_id)
        except WorldSaveError:
            return None
        meta = _read_json(folder / SNAPSHOT_META) if folder.is_dir() else None
        if meta is None or not (folder / SNAPSHOT_FRAME).is_file():
            return None
        return SnapshotRecord(id=folder.name, meta=meta, folder=folder)

    def begin(self, name: str) -> tuple[str, Path]:
        """Create a private staging folder for a new snapshot."""
        _sweep_temp_dirs(self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        snapshot_id = name_to_id(name, "snapshot")
        staging = self.folder / f"{TMP_PREFIX}{snapshot_id}-{uuid.uuid4().hex[:6]}"
        staging.mkdir(parents=True)
        return snapshot_id, staging

    def commit(self, snapshot_id: str, staging: Path, meta: dict) -> SnapshotRecord:
        """Finish a staged snapshot and swap it into place (replacing a same-name save)."""
        if not (staging / SNAPSHOT_FRAME).is_file():
            raise WorldSaveError("The snapshot is missing its saved frame.")
        meta = dict(meta)
        meta["id"] = snapshot_id
        meta["size_bytes"] = dir_size_bytes(staging)
        atomic_write_json(staging / SNAPSHOT_META, meta)
        final = safe_child(self.folder, snapshot_id)
        trash = None
        if final.exists():
            trash = self.folder / f"{TRASH_PREFIX}{snapshot_id}-{uuid.uuid4().hex[:6]}"
            os.replace(final, trash)
        try:
            os.replace(staging, final)
        except OSError:
            if trash is not None:
                os.replace(trash, final)
            raise
        if trash is not None:
            _remove_tree(trash)
        return SnapshotRecord(id=snapshot_id, meta=meta, folder=final)

    def abort(self, staging: Path) -> None:
        if staging.exists():
            _remove_tree(staging)

    def delete(self, snapshot_id: str) -> SnapshotRecord:
        record = self.get(snapshot_id)
        if record is None:
            raise WorldSaveError("That snapshot no longer exists.")
        _remove_tree(record.folder)
        return record


def copy_ref_images(src_dir: Path | None, dest_dir: Path, slot_names, exts) -> int:
    """Copy the character reference views in use into a snapshot (``refs/``)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    if src_dir is None or not Path(src_dir).is_dir():
        return 0
    for slot in slot_names:
        for ext in exts:
            match = next((p for p in (Path(src_dir) / f"{slot}{ext}", Path(src_dir) / f"{slot}{ext.upper()}")
                          if p.is_file()), None)
            if match is not None:
                shutil.copy2(match, dest_dir / f"{slot}{match.suffix.lower()}")
                copied += 1
                break
    return copied


def timestamp_name(prefix: str = "Snapshot") -> str:
    return f"{prefix} {datetime.now().strftime('%Y-%m-%d %H-%M-%S')}"


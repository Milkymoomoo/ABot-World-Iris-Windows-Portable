"""Persistent user-defined scene presets for the ABot-World web UI.

Each preset lives in ``<presets_dir>/<slug>/``:

- ``preset.json`` — id, name, prompt, use_custom_char_refs, skills, custom_actions
- ``first_frame.<ext>`` — starting frame
- ``refs/`` — optional head/front/left/right/back images

This module is intentionally stdlib-only so it can be unit-tested without
loading Gradio, PyTorch, or the Iris pipeline.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath

try:
    from web_client.custom_actions import normalize_custom_actions
except ImportError:  # pragma: no cover - running from inside web_client/
    from custom_actions import normalize_custom_actions

CHAR_REF_SLOT_NAMES = ("head", "front", "left", "right", "back")
CHAR_REF_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif")
PRESET_JSON_NAME = "preset.json"
FIRST_FRAME_STEM = "first_frame"
EXPORTS_DIR_NAME = "_exports"

# Safety caps for imported zip members (images are typically well under these).
_MAX_ZIP_MEMBER_BYTES = 50 * 1024 * 1024
_MAX_ZIP_TOTAL_BYTES = 200 * 1024 * 1024


class PresetError(Exception):
    """User-facing preset error; ``message`` is safe to show in a Gradio toast."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


@dataclass
class CustomPreset:
    id: str
    name: str
    prompt: str
    use_custom_char_refs: bool
    skills: list[dict] = field(default_factory=list)
    folder: Path = field(default_factory=Path)
    first_frame: Path | None = None
    refs: dict[str, Path] = field(default_factory=dict)
    # None = preset saved before custom moves existed (leave the active list alone on select)
    custom_actions: list[dict] | None = None

    def to_json(self) -> dict:
        data = {
            "id": self.id,
            "name": self.name,
            "prompt": self.prompt,
            "use_custom_char_refs": bool(self.use_custom_char_refs),
            "skills": list(self.skills),
        }
        if self.custom_actions is not None:
            data["custom_actions"] = normalize_custom_actions(self.custom_actions)
        return data


def presets_dir(root: Path) -> Path:
    """Return the custom-presets directory, creating it if needed."""
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def exports_dir(root: Path) -> Path:
    path = presets_dir(root) / EXPORTS_DIR_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def slugify(name: str) -> str:
    """Build a filesystem-safe folder id from a display name."""
    text = (name or "").strip().lower()
    text = re.sub(r"[^\w]+", "-", text, flags=re.UNICODE)
    text = re.sub(r"-{2,}", "-", text).strip("-")
    return text


def is_reserved_bundled_name(name: str, bundled_labels: list[str] | tuple[str, ...]) -> bool:
    needle = (name or "").strip().casefold()
    if not needle:
        return False
    return any(needle == (label or "").strip().casefold() for label in bundled_labels)


def _iter_slot_files(folder: Path, slot: str):
    if not folder.is_dir():
        return
    for path in folder.glob(f"{slot}.*"):
        if path.is_file() and path.suffix.lower() in CHAR_REF_IMAGE_EXTS:
            yield path


def find_slot_file(folder: Path, slot: str) -> Path | None:
    if not folder.is_dir():
        return None
    for ext in CHAR_REF_IMAGE_EXTS:
        for variant in (ext, ext.upper()):
            candidate = folder / f"{slot}{variant}"
            if candidate.is_file():
                return candidate
    # Fallback: any matching glob (covers unusual casing of the stem).
    for path in _iter_slot_files(folder, slot):
        return path
    return None


def find_first_frame(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    for ext in CHAR_REF_IMAGE_EXTS:
        for variant in (ext, ext.upper()):
            candidate = folder / f"{FIRST_FRAME_STEM}{variant}"
            if candidate.is_file():
                return candidate
    return None


def collect_ref_files(folder: Path) -> dict[str, Path]:
    refs: dict[str, Path] = {}
    for slot in CHAR_REF_SLOT_NAMES:
        path = find_slot_file(folder, slot)
        if path is not None:
            refs[slot] = path
    return refs


def _normalize_skills(skills) -> list[dict]:
    normalized: list[dict] = []
    if not skills:
        return normalized
    for item in skills:
        if isinstance(item, dict):
            name = str(item.get("name", "") or "")
            prompt = str(item.get("prompt", "") or "")
            entry = {"name": name, "prompt": prompt}
            extra = {k: v for k, v in item.items() if k not in entry}
            entry.update(extra)
            normalized.append(entry)
        else:
            normalized.append({"name": str(item), "prompt": ""})
    return normalized


def _load_preset_from_folder(folder: Path) -> CustomPreset | None:
    json_path = folder / PRESET_JSON_NAME
    if not folder.is_dir() or not json_path.is_file():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    preset_id = str(data.get("id") or folder.name).strip() or folder.name
    name = str(data.get("name") or preset_id).strip() or preset_id
    prompt = str(data.get("prompt") or "")
    use_refs = bool(data.get("use_custom_char_refs", False))
    skills = _normalize_skills(data.get("skills") or [])
    raw_actions = data.get("custom_actions")
    custom_actions = normalize_custom_actions(raw_actions) if isinstance(raw_actions, list) else None
    first_frame = find_first_frame(folder)
    refs = collect_ref_files(folder / "refs")
    return CustomPreset(
        id=preset_id,
        name=name,
        prompt=prompt,
        use_custom_char_refs=use_refs,
        skills=skills,
        folder=folder,
        first_frame=first_frame,
        refs=refs,
        custom_actions=custom_actions,
    )


def list_custom_presets(root: Path) -> list[CustomPreset]:
    """List saved custom presets (unlimited). Skips internal folders such as ``_exports``."""
    base = Path(root)
    if not base.is_dir():
        return []
    presets: list[CustomPreset] = []
    for child in base.iterdir():
        if not child.is_dir() or child.name.startswith("_"):
            continue
        preset = _load_preset_from_folder(child)
        if preset is None or preset.first_frame is None:
            continue
        presets.append(preset)
    presets.sort(key=lambda item: (item.name.casefold(), item.id))
    return presets


def get_preset(root: Path, preset_id: str) -> CustomPreset | None:
    if not preset_id:
        return None
    direct = _load_preset_from_folder(Path(root) / preset_id)
    if direct is not None:
        return direct
    for preset in list_custom_presets(root):
        if preset.id == preset_id:
            return preset
    return None


def find_existing_preset(root: Path, *, name: str | None = None, slug: str | None = None) -> CustomPreset | None:
    """Find a custom preset by case-insensitive name, then by slug/id."""
    presets = list_custom_presets(root)
    if name and name.strip():
        needle = name.strip().casefold()
        for preset in presets:
            if preset.name.casefold() == needle:
                return preset
    if slug:
        for preset in presets:
            if preset.id == slug or preset.folder.name == slug:
                return preset
        loaded = _load_preset_from_folder(Path(root) / slug)
        if loaded is not None:
            return loaded
    return None


def _clear_first_frames(folder: Path) -> None:
    for path in list(folder.glob(f"{FIRST_FRAME_STEM}.*")):
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass


def _clear_refs_dir(refs_dir: Path) -> None:
    if refs_dir.is_dir():
        shutil.rmtree(refs_dir, ignore_errors=True)
    elif refs_dir.exists():
        try:
            refs_dir.unlink()
        except OSError:
            pass


def _copy_first_frame(src: Path, folder: Path) -> Path:
    if not src.is_file():
        raise PresetError("No starting image to save. Upload or pick a world first.")
    ext = src.suffix.lower() or ".png"
    if ext not in CHAR_REF_IMAGE_EXTS:
        ext = ".png"
    dest = folder / f"{FIRST_FRAME_STEM}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    return dest


def _copy_char_refs(src_dir: Path | None, refs_dir: Path) -> dict[str, Path]:
    _clear_refs_dir(refs_dir)
    refs_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, Path] = {}
    if src_dir is None or not Path(src_dir).is_dir():
        return copied
    source = Path(src_dir)
    for slot in CHAR_REF_SLOT_NAMES:
        src = find_slot_file(source, slot)
        if src is None:
            continue
        ext = src.suffix.lower() or ".png"
        if ext not in CHAR_REF_IMAGE_EXTS:
            ext = ".png"
        dest = refs_dir / f"{slot}{ext}"
        shutil.copy2(src, dest)
        copied[slot] = dest
    return copied


def _write_preset_json(folder: Path, preset: CustomPreset) -> None:
    path = folder / PRESET_JSON_NAME
    path.write_text(json.dumps(preset.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_custom_preset(
    root: Path,
    *,
    name: str,
    prompt: str,
    first_frame_src: str | Path | None,
    char_ref_dir: str | Path | None,
    use_custom_char_refs: bool,
    skills=None,
    custom_actions=None,
    bundled_labels: list[str] | tuple[str, ...] = (),
) -> CustomPreset:
    """Create or overwrite a custom preset. Never touches bundled ``examples/``."""
    display_name = (name or "").strip()
    if not display_name:
        raise PresetError("Enter a preset name first.")
    if is_reserved_bundled_name(display_name, bundled_labels):
        raise PresetError(
            f"'{display_name}' is a built-in world and can't be overwritten. Pick a different name."
        )
    slug = slugify(display_name)
    if not slug:
        raise PresetError("Enter a preset name that includes letters or numbers.")

    existing = find_existing_preset(root, name=display_name, slug=slug)
    preset_id = existing.id if existing is not None else slug
    folder = Path(root) / preset_id
    # Refuse to write into internal folders (e.g. _exports) even if a name slugifies oddly.
    if folder.name.startswith("_"):
        raise PresetError("That preset name is reserved. Pick a different name.")
    folder.mkdir(parents=True, exist_ok=True)

    if first_frame_src is None:
        raise PresetError("No starting image to save. Upload or pick a world first.")
    src = Path(first_frame_src)
    _clear_first_frames(folder)
    first_frame = _copy_first_frame(src, folder)
    refs = _copy_char_refs(Path(char_ref_dir) if char_ref_dir else None, folder / "refs")

    preset = CustomPreset(
        id=preset_id,
        name=display_name,
        prompt=prompt or "",
        use_custom_char_refs=bool(use_custom_char_refs) and bool(refs),
        skills=_normalize_skills(skills),
        folder=folder,
        first_frame=first_frame,
        refs=refs,
        custom_actions=normalize_custom_actions(custom_actions) if custom_actions is not None else None,
    )
    _write_preset_json(folder, preset)
    return preset


def delete_custom_preset(root: Path, preset_id: str) -> CustomPreset:
    preset = get_preset(root, preset_id)
    if preset is None:
        raise PresetError("Select a saved custom preset to delete.")
    shutil.rmtree(preset.folder, ignore_errors=True)
    return preset


def clear_slot_files(folder: Path, slot: str, keep: Path | None = None) -> None:
    keep_resolved = None
    if keep is not None:
        try:
            if keep.exists():
                keep_resolved = keep.resolve()
        except OSError:
            keep_resolved = None
    for path in list(_iter_slot_files(folder, slot)):
        try:
            if keep_resolved is not None and path.resolve() == keep_resolved:
                continue
            path.unlink()
        except OSError:
            pass


def apply_preset_refs_to_active_dir(preset: CustomPreset, active_dir: Path) -> tuple[list[str | None], bool]:
    """Copy this preset's character refs into the live 5-slot directory.

    Slots the preset does not have are cleared. Returns UI paths and whether
    any slot is filled.
    """
    active = Path(active_dir)
    active.mkdir(parents=True, exist_ok=True)
    values: list[str | None] = []
    for slot in CHAR_REF_SLOT_NAMES:
        src = preset.refs.get(slot)
        if src is None or not Path(src).is_file():
            clear_slot_files(active, slot)
            values.append(None)
            continue
        ext = Path(src).suffix.lower() or ".png"
        if ext not in CHAR_REF_IMAGE_EXTS:
            ext = ".png"
        dest = active / f"{slot}{ext}"
        try:
            same = dest.exists() and dest.resolve() == Path(src).resolve()
        except OSError:
            same = False
        if not same:
            shutil.copy2(src, dest)
        clear_slot_files(active, slot, keep=dest)
        values.append(str(dest))
    has_refs = any(value is not None for value in values)
    return values, has_refs


def gallery_entries(
    builtin_entries: list[tuple[str, str]] | tuple[tuple[str, str], ...],
    presets: list[CustomPreset],
) -> list[tuple[str, str]]:
    entries = list(builtin_entries)
    for preset in presets:
        if preset.first_frame is not None and preset.first_frame.is_file():
            entries.append((str(preset.first_frame), preset.name))
    return entries


# ── Export / import ──────────────────────────────────────────────────────────


def _safe_zip_path(name: str) -> PurePosixPath | None:
    raw = (name or "").replace("\\", "/").strip()
    if not raw or raw.endswith("/"):
        return None
    if raw.startswith("/") or re.match(r"^[a-zA-Z]:", raw):
        return None
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or path.as_posix().startswith("../"):
        return None
    return path


def _strip_common_root(paths: list[PurePosixPath]) -> list[PurePosixPath]:
    if not paths:
        return paths
    firsts = {p.parts[0] for p in paths if p.parts}
    if len(firsts) != 1:
        return paths
    root_name = next(iter(firsts))
    reserved = {PRESET_JSON_NAME, "refs", FIRST_FRAME_STEM}
    # Only strip if every member is nested under a single wrapper folder
    # (the folder itself is not a reserved root name like "refs").
    if root_name in reserved or root_name.startswith(FIRST_FRAME_STEM):
        return paths
    if all(len(p.parts) >= 2 for p in paths):
        return [PurePosixPath(*p.parts[1:]) for p in paths]
    return paths


def _is_allowed_preset_member(path: PurePosixPath) -> bool:
    parts = path.parts
    if not parts:
        return False
    if len(parts) == 1:
        name = parts[0]
        if name == PRESET_JSON_NAME:
            return True
        stem = Path(name).stem
        ext = Path(name).suffix.lower()
        return stem == FIRST_FRAME_STEM and ext in CHAR_REF_IMAGE_EXTS
    if len(parts) == 2 and parts[0] == "refs":
        stem = Path(parts[1]).stem.lower()
        ext = Path(parts[1]).suffix.lower()
        return stem in CHAR_REF_SLOT_NAMES and ext in CHAR_REF_IMAGE_EXTS
    return False


def export_custom_preset(root: Path, preset_id: str) -> Path:
    """Package a custom preset folder into a clean zip and return its path."""
    preset = get_preset(root, preset_id)
    if preset is None or preset.first_frame is None:
        raise PresetError("Select a saved custom preset to export.")

    out_dir = exports_dir(root)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = out_dir / f"{preset.id}_{ts}.zip"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(preset.folder / PRESET_JSON_NAME, PRESET_JSON_NAME)
        first_name = f"{FIRST_FRAME_STEM}{preset.first_frame.suffix.lower() or '.png'}"
        zf.write(preset.first_frame, first_name)
        for slot, src in preset.refs.items():
            if src.is_file():
                zf.write(src, f"refs/{slot}{src.suffix.lower() or '.png'}")
    return zip_path


def _extract_allowed_zip(zip_path: Path, staging: Path) -> None:
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise PresetError("That file is not a valid preset zip.") from exc

    with zf:
        raw_paths: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            safe = _safe_zip_path(info.filename)
            if safe is None:
                raise PresetError("The zip contains an unsafe path and was not imported.")
            raw_paths.append((info, safe))
        if not raw_paths:
            raise PresetError("The zip is empty.")
        stripped = _strip_common_root([path for _, path in raw_paths])
        allowed: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
        for (info, _), path in zip(raw_paths, stripped):
            if _is_allowed_preset_member(path):
                allowed.append((info, path))
        if not any(path.as_posix() == PRESET_JSON_NAME for _, path in allowed):
            raise PresetError("The zip is missing preset.json.")
        if not any(path.stem == FIRST_FRAME_STEM for _, path in allowed):
            raise PresetError("The zip is missing a first_frame image.")

        total = 0
        for info, path in allowed:
            size = info.file_size
            if size > _MAX_ZIP_MEMBER_BYTES:
                raise PresetError("The zip has a file that is too large to import.")
            total += size
            if total > _MAX_ZIP_TOTAL_BYTES:
                raise PresetError("The zip is too large to import.")
            dest = staging / path.as_posix()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(dest, "wb") as out:
                remaining = _MAX_ZIP_MEMBER_BYTES
                while True:
                    chunk = src.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise PresetError("The zip has a file that is too large to import.")
                    out.write(chunk)


def import_custom_preset(
    root: Path,
    zip_path: str | Path,
    bundled_labels: list[str] | tuple[str, ...] = (),
) -> CustomPreset:
    """Validate and import a preset zip into ``custom_presets/<slug>/``."""
    source = Path(zip_path)
    if not source.is_file():
        raise PresetError("Choose a preset .zip file to import.")

    with tempfile.TemporaryDirectory(prefix="iris_preset_import_") as tmp:
        staging = Path(tmp) / "staging"
        staging.mkdir()
        _extract_allowed_zip(source, staging)
        loaded = _load_preset_from_folder(staging)
        if loaded is None or loaded.first_frame is None:
            raise PresetError("The zip is not a valid custom preset.")
        # Reuse the normal save path so name/slug collisions and reserved
        # bundled labels are handled the same way as "Save Current as Preset".
        return save_custom_preset(
            root,
            name=loaded.name,
            prompt=loaded.prompt,
            first_frame_src=loaded.first_frame,
            char_ref_dir=staging / "refs",
            use_custom_char_refs=loaded.use_custom_char_refs,
            skills=loaded.skills,
            custom_actions=loaded.custom_actions,
            bundled_labels=bundled_labels,
        )

"""Download ABot-World 0.5 Iris checkpoints into <repo>/checkpoints (skip if present).

Usage (inside the container):  python portable/tools/fetch_models.py [--force] [--repo-id acvlab/ABot-World-0-5-5B-Iris]
SETUP.bat runs this inside the Iris Docker image (it has huggingface_hub), so nothing
is installed on Windows.  Resumable; re-run after
an interrupted download.  Set HF_ENDPOINT for a mirror, HF_TOKEN if gated.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PORTABLE = Path(__file__).resolve().parent.parent
REPO = PORTABLE.parent
DEFAULT_ID = "acvlab/ABot-World-0-5-5B-Iris"
DEST = REPO / "checkpoints" / "ABot-World-0-5-5B-Iris"

# Files the 480p/576p/720p profiles need (sizes from the release manifest.json).
REQUIRED = {
    "diffusion_pytorch_model.safetensors": 10540744264,
    "models_t5_umt5-xxl-enc-bf16.pth": 11361920418,
    "Wan2.2_VAE.pth": 2818839170,
    "FantasyDecoder/model.pt": 3053642406,
    "taew2_2.pth": 22884021,
    "google/umt5-xxl/tokenizer.json": 16837417,
    "google/umt5-xxl/spiece.model": 4548313,
}


def missing_files(dest: Path) -> list[str]:
    sizes = dict(REQUIRED)
    manifest = dest / "manifest.json"
    if manifest.is_file():
        try:
            for f in json.loads(manifest.read_text(encoding="utf-8")).get("files", []):
                if f.get("path") in sizes:
                    sizes[f["path"]] = int(f["bytes"])
        except Exception:  # noqa: BLE001
            pass
    bad = []
    for rel, size in sizes.items():
        p = dest / rel
        if not p.is_file() or p.stat().st_size != size:
            bad.append(rel)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default=os.environ.get("ABOT_HF_REPO", DEFAULT_ID))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true", help="only report, never download")
    args = ap.parse_args()

    bad = missing_files(DEST)
    if not bad and not args.force:
        print(f"[models] All Iris checkpoints present in {DEST} - skipping download.")
        return 0
    if args.check:
        print(f"[models] Missing/incomplete: {', '.join(bad)}")
        return 1
    print(f"[models] Need: {', '.join(bad) or '(forced)'}")
    print(f"[models] Downloading {args.repo_id} (~28 GB) -> {DEST}")
    free = None
    try:
        import shutil
        free = shutil.disk_usage(DEST.parent if DEST.parent.exists() else REPO).free
    except Exception:  # noqa: BLE001
        pass
    if free is not None and free < 32 * 2**30:
        print(f"[models] WARNING: only {free / 2**30:.1f} GiB free on this drive; ~30 GiB is needed.")

    from huggingface_hub import snapshot_download

    DEST.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=args.repo_id, local_dir=str(DEST))
    bad = missing_files(DEST)
    if bad:
        print(f"[models] ERROR: still missing/incomplete after download: {', '.join(bad)}")
        return 1
    print("[models] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

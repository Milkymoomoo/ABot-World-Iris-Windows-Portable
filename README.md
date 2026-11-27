<p align="center"><img src="docs/images/iris-overview-banner.png" alt="ABot-World Iris, Windows edition: SETUP.bat, then PLAY.bat, then play in your browser on a 16 GB RTX GPU" width="100%"></p>

# ABot-World Iris for Windows

**Real-time, playable AI worlds on your own NVIDIA graphics card, set up with a double-click.**
This is a Windows edition of [ABot-World 0.5 Iris](https://github.com/amap-cvlab/ABot-World). It runs inside Docker,
starts in about 37 seconds, and adds live prompts, Stop and Kill buttons, a real-time loading bar, saved places and
snapshots, gamepad support, and sessions with no time limit.

No coding, no Python install, no API keys. Everything runs on your PC.

<p align="center">
  <img alt="Windows 10/11" src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078D6?logo=windows&logoColor=white">
  <img alt="Docker Desktop + WSL 2" src="https://img.shields.io/badge/Docker%20Desktop-WSL%202-2496ED?logo=docker&logoColor=white">
  <img alt="NVIDIA RTX 16 GB+" src="https://img.shields.io/badge/NVIDIA%20RTX-16%20GB%2B-76B900?logo=nvidia&logoColor=white">
  <img alt="Cold boot about 37 s" src="https://img.shields.io/badge/cold%20boot-~37%20s-22d3ee">
  <img alt="Zero swap" src="https://img.shields.io/badge/swap-0%20GB-2dd4bf">
  <a href="LICENSE"><img alt="Licence: Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-blue"></a>
</p>

## Contents

- [Quick start (3 steps)](#quick-start-3-steps)
- [What you need](#what-you-need)
- [What's new in this edition](#whats-new-in-this-edition)
- [Which quality setting does my GPU get?](#which-quality-setting-does-my-gpu-get)
- [Troubleshooting](#troubleshooting)
- [Credits and licence](#credits-and-licence)
- More detail: **[portable/README-PORTABLE.md](portable/README-PORTABLE.md)** · original project README: [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)

## Quick start (3 steps)

1. **Download** this repo (green **Code** button, then **Download ZIP**) and unzip it anywhere, for example `C:\ABot-Iris\`.
2. Double-click **`SETUP.bat`**. It checks your graphics card and Docker Desktop (and can install Docker for you), then
   downloads the Iris Docker image and the model files (about 28 GB, one time only).
3. Double-click **`PLAY.bat`**. Your browser opens **http://localhost:7860** when Iris is ready.
   Double-click **`STOP.bat`** when you are done to free your graphics card and memory.

> [!TIP]
> Every copy of the folder gets its own container, so it never stops or replaces another copy. If port 7860 is busy,
> `PLAY.bat` picks the next free port and opens that instead.

## What you need

| | |
|---|---|
| **System** | Windows 10 or 11 (64-bit) |
| **Software** | [Docker Desktop](https://www.docker.com/products/docker-desktop/) with WSL 2 (`SETUP.bat` can install it) and an NVIDIA driver 570 or newer |
| **Graphics card** | NVIDIA RTX 30-series or newer. **16 GB or more** recommended (tested on an RTX 5070 Ti 16 GB) |
| **Disk** | About 50 GB free (the Docker image plus about 28 GB of models) |
| **Memory** | 32 GB of system RAM recommended |

## What's new in this edition

<p align="center"><img src="docs/images/ui-feature-guide.png" alt="Annotated browser UI showing the loading bar, Stop and Kill buttons, fullscreen, the Character action bar, the Global world bar, and saved places and snapshots" width="100%"></p>

### 🪟 Drop in and go on Windows

Three double-click files (`SETUP.bat`, `PLAY.bat`, `STOP.bat`) do everything through Docker. Leftover Iris containers
are cleaned up automatically on every start and stop. The models live in a shared Linux Docker volume
(`abot-world-checkpoints`), so every copy of the folder reuses one download and loads fast.

<details><summary>Technical details</summary>

PowerShell scripts in `portable/tools/` drive `portable/docker/docker-compose.yml` (all GPUs, `ipc: host`, large shared
memory, open-file limit 65536). Reading the 11 GB text encoder from a Windows folder through WSL 2 is very slow and can
freeze the PC, so models are always read from the Linux volume. An optional `.wslconfig` step lets Windows take its RAM
back after Iris stops (`autoMemoryReclaim=dropcache`) and keeps Docker's virtual disk (`docker_data.vhdx`) from creeping
up over time (`sparseVhd=true`). → [Read more](portable/README-PORTABLE.md)

</details>

### ⚡ Starts in about 37 seconds with zero swap

The original research code was written for big servers. On a normal gaming PC it briefly needed about 30 GB of RAM plus
swap and could hang for 15 minutes or more while thrashing the SSD. Now it boots in about 37 seconds and peaks at
4.7 GB of RAM, with no swap at all. Same weights, same picture quality.

<p align="center"><img src="docs/images/startup-memory-comparison.png" alt="Before vs after: 15+ minutes to 37 seconds, about 30 GB to 4.7 GB of memory, 12.6 GB swap to 0, 32 compile workers to 4" width="100%"></p>

<details><summary>Technical details</summary>

- **Text encoder (UMT5):** built as an empty "meta" skeleton and then filled straight from the file, instead of first
  creating about 23 GB of random FP32 placeholder weights.
- **World generator:** loaded directly as BF16 instead of being upcast to FP32 (10.5 GB would have become 21 GB) and
  shrunk back.
- **Compile workers:** 4 instead of 32, each of which cost RAM at startup.
- **Memory hygiene:** a glibc malloc arena cap and stage-by-stage cleanup (`abot_world/iris/utils/memory_hygiene.py`)
  hand memory back between loading stages.

</details>

### 📊 Real-time loading bar in plain English

A progress bar between the header and the video shows exactly what Iris is doing, in 8 stages: getting ready, loading
the picture painter (decoder), loading the world brain, shrinking it to FP8 (with a live `Layer X / 685` counter), moving
it to the graphics card, loading the image and language readers, warming up, and ready. It also shows the time so far and
live GPU and RAM use.

<details><summary>Technical details</summary>

`abot_world/iris/utils/loading_progress.py` records stage progress; `web_client/loading_progress.py` serves it outside
Gradio's queue and the page polls it every 0.4 s, so it keeps updating while the model loads.

</details>

### 🎬 Live Character action and Global world bars

- **Character action** (`local_prompt`): type a move, skill or object while you play, for example *"Drop me a red car."*
  Tick **Hold** to keep it going, or click **Clear** to end it. Without Hold it fades out after a few seconds.
- **Global world** (`global_prompt`): change weather, fog, lighting, time of day or scenery live, for example
  *"Clear the fog, bright sunny blue sky"*. No reset, the world keeps streaming.

> [!TIP]
> Iris responds best to clear, visual descriptions. Say how something enters the scene and what it looks like, rather
> than just naming it.

<details><summary>Technical details</summary>

`web_client/live_event.py` and `web_client/live_world.py` swap the pipeline's text conditioning between blocks and
invalidate the cross-attention cache, so new text takes effect on the next block without restarting the stream.

</details>

### ⏹️ Stop, Kill and fullscreen

- **Stop** ends the stream but keeps Iris loaded, so you can click **Awaken your world** again straight away.
- **Kill** saves your places and shuts the container down, freeing all GPU memory and RAM (WSL may take 10 to 30 seconds
  to hand the RAM back to Windows).
- **Fullscreen** fills the screen with just the world. Press `Esc` to come back.

### 🗺️ Unlimited sessions, saved places, snapshots and gamepad

- **Unlimited sessions:** a world streams until you click **Seal your world**. Memory stays flat however long you play.
  Set `ABOT_MAX_BLOCKS=600` for the old automatic stop.
- **World Location Persistence (opt-in, off by default):** saves each new area you explore. Walk back into it, or click
  **Recall Location**, and Iris remembers it. **Pin Current Location** saves a named place.
- **Progress Snapshots:** each world and custom preset keeps its own list. **Load Snapshot & Resume** continues from the
  same spot.
- **Gamepad support:** plug in a controller and bind its buttons and sticks in the visual input binder.
- Your saves stay on your PC in `web_client\world_saves\` and are never committed to git.

### 💬 Plain English everywhere

Every label, hint, loading stage and doc is written for people who do not code.

## Which quality setting does my GPU get?

| Your graphics card | Setting |
|---|---|
| RTX 40/50, up to 18 GB (e.g. RTX 5070 Ti 16 GB) | **480p FP8 + FantasyDecoder** (tested default) |
| RTX 40/50, 19 to 22 GB | 576p FP8 |
| RTX 40/50, 24 GB or more | 720p FP8 |
| RTX 30, 24 GB | 480p BF16 |
| RTX 30, under 24 GB | 480p INT8 (experimental) |

To pick a different one, run `PLAY.bat 576p` or `PLAY.bat nvfp4` from a Command Prompt in this folder.

## Troubleshooting

| Problem | Fix |
|---|---|
| "No NVIDIA graphics card found" | Install the latest NVIDIA driver (570 or newer), restart, then run `SETUP.bat` again. |
| Docker Desktop will not start | Open it yourself and finish its prompts (licence, WSL update, restart). Then run `SETUP.bat` again. |
| Setup stopped partway | Run `SETUP.bat` again. Finished steps are skipped and downloads resume. |
| Very slow, or GPU memory full | Close other GPU programs, or use `PLAY.bat 480p`. |
| Windows still uses lots of RAM after Stop or Kill | Wait 10 to 30 seconds. If it stays high, run `SETUP.bat`, say yes to the memory and disk setting, and restart Docker Desktop. |
| Docker's disk (`docker_data.vhdx`) keeps growing | Run `SETUP.bat` and say yes to the memory and disk setting. It adds `sparseVhd=true`, so freed space goes back to Windows. For a disk that already exists, close Docker Desktop and run `wsl --manage docker-desktop --set-sparse true`. |
| A text box will not take typing | Refresh the page (`Ctrl+F5`) after updating, so the browser loads the new styles. |

More fixes are in [portable/README-PORTABLE.md](portable/README-PORTABLE.md#troubleshooting).

## Credits and licence

- **ABot-World 0.5 Iris** by the ABot-World team at AMAP:
  [github.com/amap-cvlab/ABot-World](https://github.com/amap-cvlab/ABot-World) ·
  [model on Hugging Face](https://huggingface.co/acvlab/ABot-World-0-5-5B-Iris). All model weights and the core research
  code are theirs. This edition adds the Windows launcher, the startup memory fixes and the UI upgrades described above.
- The original README is kept at [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).
- Licence: [Apache-2.0](LICENSE), same as upstream. See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

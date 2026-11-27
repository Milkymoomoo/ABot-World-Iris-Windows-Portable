# ABot-World Iris for Windows: drop in, set up, play (Docker)

Iris runs inside **Docker Desktop**, using the official Linux image
`amapcvlab/abot-world:v0-env` (FlashAttention, fast FP8 maths and the NVFP4 kernels).
That is the fastest way to run it on Windows. Apart from Docker Desktop and the
NVIDIA driver, nothing is installed on your PC. The models and settings stay in this folder.

## Quick start (3 steps)

1. Put this folder anywhere, for example `C:\ABot-Iris\` (download the ZIP and unzip it, or `git clone`).
2. Double-click **`SETUP.bat`**. It walks you through six steps with plain-English messages:
   1. **Your PC**: finds your NVIDIA card and picks the best quality setting for it.
   2. **Docker Desktop**: checks it is installed and running. If it is missing, SETUP offers to install it with `winget`.
   3. **Memory and disk setting (optional)**: adds `autoMemoryReclaim=dropcache` and `sparseVhd=true` to your `.wslconfig` so Windows gets its RAM back after Iris stops and Docker's virtual disk stops creeping up. A backup is made first.
   4. **Iris image**: downloads `amapcvlab/abot-world:v0-env` once (about 15 GB).
   5. **Model files**: makes sure the ~28 GB of model files are in the fast Linux Docker volume
      `abot-world-checkpoints` (see below). Files already there are checked and skipped. If this
      folder's `checkpoints\` already has them, SETUP offers to copy them in instead of downloading.
   6. **Saves this folder's settings** and offers to start Iris.
3. Double-click **`PLAY.bat`**. It starts Iris, shows a live status line while the model
   loads, and opens your browser at **http://localhost:7860** as soon as the page is ready.
   Double-click **`STOP.bat`** when you are done. That frees the GPU and its memory.

If SETUP stops partway (no internet, a restart needed after installing Docker), just run it
again. It picks up where it stopped.

> **Author-tested default:** on 16 GB RTX 50-series cards, Iris uses
> `configs/iris/model_inference_480p_fp8.yaml` (832x480, FP8, FantasyDecoder). This is the
> exact setup the author runs and tested on an **RTX 5070 Ti 16 GB**.

## Which quality setting does my GPU get?

| Your graphics card | Setting | File |
|---|---|---|
| RTX 40/50, up to 18 GB (e.g. RTX 5070 Ti 16 GB) | **480p FP8 + FantasyDecoder (author-tested default)** | `configs/iris/model_inference_480p_fp8.yaml` |
| RTX 40/50, 19-22 GB | 576p FP8 | `portable/configs/iris_576p_fp8.yaml` |
| RTX 40/50, 24 GB or more | 720p FP8 | `portable/configs/iris_720p_fp8.yaml` |
| RTX 30, 24 GB | 480p BF16 | `portable/configs/iris_480p_bf16.yaml` |
| RTX 30, under 24 GB | 480p INT8 (experimental) | `portable/configs/iris_480p_int8.yaml` |
| RTX 50 (optional, pick it yourself) | 480p NVFP4 | `configs/iris/model_inference_480p_nvfp4_wan22.yaml` |

To choose a different setting, run it from a Command Prompt in this folder: `PLAY.bat 576p`,
`PLAY.bat nvfp4` or `PLAY.bat configs\iris\my_settings.yaml`. Running `SETUP.bat 576p`
makes that choice permanent.

## Why the models live in a Docker volume, not a Windows folder

The model files (about 28 GB) are kept in a **native Linux Docker volume called
`abot-world-checkpoints`**, not in a Windows folder. This is the same setup as the author's
own `START-WEB.bat` (`-v abot-world-checkpoints:/workspace/ABot-World/checkpoints`).

The reason: while you play, Iris reads the 11 GB text encoder straight from disk
(memory-mapped). If those files sit in a Windows folder, every read has to go through
WSL2's slow 9p file share between Windows and Linux. That makes the first start take many
minutes, and on some PCs it can freeze the whole computer. Inside a Linux volume the
same reads run at full SSD speed.

* **Shared:** every copy of this folder uses the same `abot-world-checkpoints` volume, so a
  copied or re-downloaded folder starts right away without downloading the models again.
* **Already have it?** If the volume already holds all the files (for example from `START-WEB.bat`),
  SETUP sees that in a second or two and skips the download.
* **Check it yourself:** the volume shows up in Docker Desktop under *Volumes*.
* **Download cache:** the Hugging Face download cache is kept on a second small Linux volume,
  `abot-world-hf-cache`.
* **Different volume names:** run `set ABOT_CKPT_VOLUME=` or `set ABOT_HF_VOLUME=` with the
  name you want before SETUP.bat or PLAY.bat.
* **Need the disk space back?** Delete the volume in Docker Desktop (*Volumes*), or run
  `docker volume rm abot-world-checkpoints`. SETUP.bat downloads the files again next time.

## Each folder gets its own container (safe to copy)

Every copy of this folder gets its own Docker container. The name comes from the folder name
plus a short fingerprint of the folder's full path:

| Folder | Container |
|---|---|
| `C:\WORLD_AI\repo` | `abot-iris-repo-xxxxxx` |
| `C:\WORLD_AI_TEST\repo` | `abot-iris-repo-yyyyyy` (different fingerprint) |

* PLAY.bat and STOP.bat only start, update or stop **this folder's** container. Each
  container is tagged with its folder's path, and the scripts check that tag before they
  touch anything. Containers from other folders, and ones you started yourself (for example
  `abot-world-iris`), are never replaced, stopped or reused.
* If you copy or move the folder, the copy notices it is in a new place and gets its own new
  name. It does not take over the original's container. In the rare case another folder
  already uses the name, the copy adds `-2`, `-3` and so on.
* **Web address:** the first copy uses port 7860. If 7860 is busy (another program, or another
  Iris copy is running), PLAY.bat uses the next free port (7861, 7862 and so on), tells you,
  and opens the right address. Next time it tries 7860 again first. To pick one yourself,
  run `set ABOT_PORT=7900` before `PLAY.bat`.
* This folder's choices are saved in `portable\instance.json` (ignored by git). Delete it to
  start fresh.
* Running `docker compose up` by hand in `portable\docker\` stops with an error on purpose,
  so a container is never created with a guessed name.

## Play features

* **Unlimited sessions.** A world streams until you click **Seal your world**. The progress
  bar shows `Played N frames | Generated N frames (Unlimited)`. Iris keeps a fixed-size memory
  window, so VRAM and RAM do not grow over a long session. To get the old automatic stop
  back, set `ABOT_MAX_BLOCKS=600` (600 blocks = 7201 frames) before starting.
* **World Location Persistence** (open **World Persistence & Progress Snapshots** under the
  character views). **Off by default, and while off it writes nothing to disk.** When on, each
  new area you explore is saved with a picture and Iris's compact memory of it. Walking back
  into a saved area, or clicking **Recall Location**, feeds that place back into Iris's memory.
  **Pin Current Location** saves a named place. Up to 120 automatic areas are kept per world
  (pinned places are never removed automatically; change the limit with
  `ABOT_MAX_AUTO_LOCATIONS`).
* **Progress Snapshots.** **Save Progress Snapshot** stores where you are in the selected
  world (built-in worlds and custom presets each keep their own list). **Load Snapshot &
  Resume** continues from the same spot, prompt, position, character views, custom moves and
  recent visual memory. A normal snapshot is a few MB. **Include exact AI memory** adds Iris's
  full attention memory for a bit-exact resume (about 3.5 GB at 480p, about 7 GB at 720p). If
  you load a snapshot under a different resolution or config, it resumes from the saved
  frame instead and says so.
* All of this is saved in `web_client\world_saves\` (or the folder in `ABOT_WORLD_SAVES_DIR`).
  It is ignored by git and never packed into release zips. Delete the folder to remove
  every save.

## What gets downloaded, and where

| What | Size | Where |
|---|---|---|
| Docker Desktop (only if missing, via `winget`) | ~600 MB | Program Files |
| Iris image `amapcvlab/abot-world:v0-env` | ~15 GB | Docker's own disk (WSL) |
| Iris model files | ~28 GB | Docker volume `abot-world-checkpoints` (shared by every copy) |
| Hugging Face download cache | small | Docker volume `abot-world-hf-cache` |

Docker volumes are stored on Docker Desktop's disk. To move that disk to another drive, use
Docker Desktop > *Settings* > *Resources* > *Disk image location*.

## Ready-made release ZIP (for the maintainer)

Double-click `portable\BUILD-DROPIN-RELEASE.bat`. It writes `portable\release\ABot-World-Iris-<date>.zip`
(about 80 MB, code only) and `SHA256SUMS.txt`. Upload both to one GitHub Release.
The ZIP never contains `checkpoints\`, `outputs\`, `web_client\world_saves\`, your custom presets or
refs, `web_client\.bak_*` backups, or `portable\instance.json`. The build checks this and stops if
any of them slips in. Users unzip it, double-click SETUP.bat, then PLAY.bat.

## Publishing to GitHub (for the maintainer)

```
git add SETUP.bat PLAY.bat STOP.bat portable README.md .gitignore configs/iris/model_inference_480p_fp8.yaml
git commit -m "Windows: 1-click Docker setup (SETUP/PLAY/STOP)"
git push
```

Also commit the code changes the web UI depends on (`abot_world/`, `web_client/`, `tests/`).
`.gitignore` already keeps out the models, recordings, saves and this PC's settings.

## Files

| File | What it does |
|---|---|
| `SETUP.bat` | One-time setup wizard. Options: `yes` (no questions), `nomodels`, `nowsl`, `nolaunch`, `dryrun` (check only, change nothing), or a quality setting such as `576p`. |
| `PLAY.bat` | Starts this folder's Iris and opens the browser. Options: a quality setting, `nobrowser`, `dryrun`. |
| `STOP.bat` | Stops this folder's Iris. Option `remove` also deletes its container (PLAY.bat creates it again). |
| `portable\docker\docker-compose.yml` | The same container settings as `START-WEB.bat`: all GPUs, `ipc: host`, 32 GB shared-memory RAM cache, open-file limit 65536, the same environment, container port 2233, and the models from the `abot-world-checkpoints` Linux volume. The web address is on this PC only. |
| `portable\docker\configure_wsl.ps1` | The optional `.wslconfig` memory and disk setting (backup first). |
| `portable\tools\` | The PowerShell scripts behind the .bat files, the model downloader (runs inside the image), and the release builder. |
| `portable\configs\` | Quality settings for GPUs other than the 16 GB default. |

## Troubleshooting

| Problem | Fix |
|---|---|
| "No NVIDIA graphics card found" | Install the latest NVIDIA driver (570 or newer), restart, then run SETUP.bat again. |
| Docker Desktop will not start | Open it yourself and finish its prompts (license, WSL update, restart). Then run SETUP.bat again. |
| Setup stopped partway | Run SETUP.bat again. Finished steps are skipped and downloads resume. |
| "Iris stopped while starting" | PLAY.bat shows the last log lines. If they mention memory or shm, lower `shm_size` in `portable\docker\docker-compose.yml`. |
| Very slow, GPU memory full | Close other GPU programs, or use `PLAY.bat 480p`. |
| Port 7860 is busy | Nothing to do: PLAY.bat picks the next free port and opens it. Or `set ABOT_PORT=` to a number you like. |
| First start takes ages or the PC freezes while loading | The models must come from the `abot-world-checkpoints` volume, not a Windows folder. This setup always does that. If you used an older copy of this folder, replace it with a fresh one. |
| Windows still uses lots of RAM after STOP | Run SETUP.bat and say yes to the memory setting, then restart Docker Desktop. |

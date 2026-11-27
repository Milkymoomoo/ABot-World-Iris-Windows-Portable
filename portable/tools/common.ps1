# Shared helpers for SETUP.bat / PLAY.bat / STOP.bat (Windows PowerShell 5.1 or newer).
# Docker-only: Iris always runs inside the official Linux image under Docker Desktop.
$script:Portable  = Split-Path -Parent $PSScriptRoot
$script:Repo      = Split-Path -Parent $script:Portable
$script:CkptDir   = Join-Path $script:Repo 'checkpoints\ABot-World-0-5-5B-Iris'
$script:Compose   = Join-Path $script:Portable 'docker\docker-compose.yml'
$script:InstFile  = Join-Path $script:Portable 'instance.json'
# Model weights live in a native Linux Docker volume, exactly like C:\WORLD_AI\START-WEB.bat
# (-v abot-world-checkpoints:/workspace/ABot-World/checkpoints). Iris memory-maps the 11 GB
# text encoder while you play; reading that from a Windows folder through WSL2's 9p file
# share is very slow and can freeze the whole PC. Every copy of this folder shares the volume.
$script:CkptVolume = if ($env:ABOT_CKPT_VOLUME) { $env:ABOT_CKPT_VOLUME } else { 'abot-world-checkpoints' }
$script:HFVolume   = if ($env:ABOT_HF_VOLUME) { $env:ABOT_HF_VOLUME } else { 'abot-world-hf-cache' }
$script:CkptSub    = 'ABot-World-0-5-5B-Iris'
$script:Image     = if ($env:ABOT_IMAGE) { $env:ABOT_IMAGE } else { 'amapcvlab/abot-world:v0-env' }
$script:AuthorCfg = 'configs/iris/model_inference_480p_fp8.yaml'
$script:AuthorNote = '480p FP8 + FantasyDecoder - the exact setup the author runs and tested on an RTX 5070 Ti 16 GB'

# ------------------------------------------------------------------ console
function Banner([string]$step, [string]$title, [string]$explain) {
  Write-Host ''
  Write-Host ('=' * 78) -ForegroundColor DarkCyan
  Write-Host ("  $step  $title") -ForegroundColor Cyan
  Write-Host ('=' * 78) -ForegroundColor DarkCyan
  if ($explain) { foreach ($l in ($explain -split "`n")) { Write-Host "  $l" -ForegroundColor Gray }; Write-Host '' }
}
function Ok([string]$m)   { Write-Host "  [ OK ] $m" -ForegroundColor Green }
function Info([string]$m) { Write-Host "  [ .. ] $m" }
function Warn([string]$m) { Write-Host "  [WARN] $m" -ForegroundColor Yellow }
function Fail([string]$m, [string]$fix) {
  Write-Host "  [FAIL] $m" -ForegroundColor Red
  if ($fix) { Write-Host "         How to fix: $fix" -ForegroundColor Yellow }
}
function Ask-YesNo([string]$q, [bool]$default = $true) {
  if ($script:AssumeYes) { return $default }
  $suffix = if ($default) { '[Y/n]' } else { '[y/N]' }
  $a = Read-Host "  $q $suffix"
  if ([string]::IsNullOrWhiteSpace($a)) { return $default }
  return ($a -match '^[Yy]')
}

# ------------------------------------------------------------------ GPU + profile
function Get-NvidiaSmi {
  $c = Get-Command nvidia-smi -ErrorAction SilentlyContinue
  if ($c) { return $c.Source }
  $p = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
  if (Test-Path $p) { return $p }
  return $null
}
function Get-GpuInfo {
  $smi = Get-NvidiaSmi
  if (-not $smi) { return $null }
  $rows = & $smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits 2>$null
  $gpus = foreach ($r in $rows) {
    $p = $r -split ',' | ForEach-Object { $_.Trim() }
    if ($p.Count -ge 5) {
      $cc = $p[3].Split('.')
      [pscustomobject]@{ Index = $p[0]; Name = $p[1]; MemMiB = [int][double]$p[2]
        Sm = ([int]$cc[0]) * 10 + ([int]$cc[1]); Driver = $p[4]; DriverMajor = [int]($p[4].Split('.')[0]) }
    }
  }
  if (-not $gpus) { return $null }
  if ($env:CUDA_ID) { $g = $gpus | Where-Object { $_.Index -eq $env:CUDA_ID } | Select-Object -First 1; if ($g) { return $g } }
  return ($gpus | Sort-Object MemMiB -Descending | Select-Object -First 1)
}

# Returns @(config path relative to the repo, plain-English reason).
function Select-Profile($gpu, [string]$override) {
  $map = @{ '480p' = $script:AuthorCfg
            '576p' = 'portable/configs/iris_576p_fp8.yaml'; '720p' = 'portable/configs/iris_720p_fp8.yaml'
            'bf16' = 'portable/configs/iris_480p_bf16.yaml'; 'int8' = 'portable/configs/iris_480p_int8.yaml'
            'nvfp4' = 'configs/iris/model_inference_480p_nvfp4_wan22.yaml' }
  if ($override -and $override -ne 'auto') {
    $k = $override.ToLower()
    if ($map.ContainsKey($k)) {
      $why = "you chose '$k'"; if ($k -eq '480p') { $why += " ($script:AuthorNote)" }
      return @($map[$k], $why)
    }
    if (Test-Path -LiteralPath (Join-Path $script:Repo $override) -PathType Leaf) { return @($override.Replace('\', '/'), 'your own yaml file') }
    throw "Unknown profile '$override'. Use auto, 480p, 576p, 720p, bf16, int8, nvfp4 or the path of a yaml file inside this folder."
  }
  if (-not $gpu) { return @($map['480p'], "GPU not detected, using the safe default: $script:AuthorNote") }
  if ($gpu.Sm -lt 80) { throw "$($gpu.Name) is too old for Iris. It needs an NVIDIA RTX 30-series card or newer." }
  $gb = [math]::Round($gpu.MemMiB / 1024)
  if ($gpu.Sm -lt 89) {
    if ($gpu.MemMiB -ge 23000) { return @($map['bf16'], "RTX 30-series card with $gb GB: 480p BF16 (this card has no FP8)") }
    return @($map['int8'], "RTX 30-series card with $gb GB: 480p INT8 (experimental, this card has no FP8)")
  }
  if ($gpu.MemMiB -ge 23000) { return @($map['720p'], "$gb GB of video memory: 720p FP8") }
  if ($gpu.MemMiB -ge 19000) { return @($map['576p'], "$gb GB of video memory: 576p FP8") }
  return @($map['480p'], "$gb GB of video memory: $script:AuthorNote")
}

# ------------------------------------------------------------------ checkpoints / disk / ports
$script:RequiredCkpt = [ordered]@{
  'diffusion_pytorch_model.safetensors' = 10540744264
  'models_t5_umt5-xxl-enc-bf16.pth'     = 11361920418
  'Wan2.2_VAE.pth'                      = 2818839170
  'FantasyDecoder\model.pt'             = 3053642406
  'taew2_2.pth'                         = 22884021
  'google\umt5-xxl\tokenizer.json'      = 16837417
  'google\umt5-xxl\spiece.model'        = 4548313
}
function Get-MissingCheckpoints([string]$dir = $script:CkptDir) {
  $missing = @()
  foreach ($k in $script:RequiredCkpt.Keys) {
    $f = Join-Path $dir $k
    if (-not (Test-Path -LiteralPath $f) -or (Get-Item -LiteralPath $f).Length -ne $script:RequiredCkpt[$k]) { $missing += $k }
  }
  return ,$missing
}
function Get-CkptRelPaths { return @($script:RequiredCkpt.Keys | ForEach-Object { $_.Replace('\', '/') }) }

# Does a Docker volume exist?
function Test-DockerVolume([string]$docker, [string]$name) {
  & $docker volume inspect $name *> $null
  return ($LASTEXITCODE -eq 0)
}
# Creates the model and download-cache volumes if they are missing (reuses existing ones).
function Ensure-DockerVolumes([string]$docker, [switch]$DryRun) {
  foreach ($v in @($script:CkptVolume, $script:HFVolume)) {
    if (Test-DockerVolume $docker $v) { continue }
    if ($DryRun) { Info "Dry run: would create the Docker volume $v"; continue }
    & $docker volume create $v *> $null
    if ($LASTEXITCODE -ne 0) { Fail "Could not create the Docker volume $v." 'Restart Docker Desktop and try again.'; return $false }
    Info "Created the Docker volume $v"
  }
  return $true
}
# Lists the required model files that are missing or incomplete INSIDE the Linux volume.
# Uses a throw-away container with the volume mounted read-only (takes 1-2 seconds).
# Returns $null if it could not check (volume or image missing).
function Get-VolumeMissingCheckpoints([string]$docker) {
  $all = Get-CkptRelPaths
  if (-not (Test-DockerVolume $docker $script:CkptVolume)) { return ,$all }
  & $docker image inspect $script:Image *> $null
  if ($LASTEXITCODE -ne 0) { return $null }
  $sh = "cd /ckpt/$($script:CkptSub) 2>/dev/null && stat -c %s=%n " + ($all -join ' ') + ' 2>/dev/null; exit 0'
  $out = & $docker run --rm --network none --entrypoint sh -v "$($script:CkptVolume):/ckpt:ro" $script:Image -c $sh 2>$null
  if ($LASTEXITCODE -ne 0) { return $null }
  $have = @{}
  foreach ($l in @($out)) { $kv = "$l".Trim() -split '=', 2; if ($kv.Count -eq 2) { $have[$kv[1]] = [int64]$kv[0] } }
  $missing = @()
  foreach ($k in $script:RequiredCkpt.Keys) {
    $r = $k.Replace('\', '/')
    if (-not $have.ContainsKey($r) -or $have[$r] -ne $script:RequiredCkpt[$k]) { $missing += $r }
  }
  return ,$missing
}
# Copies model files from a Windows checkpoints\ folder into the Linux volume (one time).
function Import-CheckpointsToVolume([string]$docker, [string[]]$files) {
  $src = Join-Path $script:Repo 'checkpoints'
  $sh = "set -e; cd /src/$($script:CkptSub); for f in " + ($files -join ' ') + "; do echo copying `$f; mkdir -p /dst/$($script:CkptSub)/`$(dirname `$f); cp -f `$f /dst/$($script:CkptSub)/`$f; done"
  & $docker run --rm --network none --entrypoint sh -v "${src}:/src:ro" -v "$($script:CkptVolume):/dst" $script:Image -c $sh
  return ($LASTEXITCODE -eq 0)
}
# Downloads the missing model files from Hugging Face straight into the Linux volume.
function Invoke-VolumeDownload([string]$docker) {
  & $docker run --rm --entrypoint python -w /workspace/ABot-World `
      -v "$($script:Repo):/workspace/ABot-World" -v "$($script:CkptVolume):/workspace/ABot-World/checkpoints" `
      -v "$($script:HFVolume):/root/.cache/huggingface" -e HF_ENDPOINT -e HF_TOKEN `
      $script:Image portable/tools/fetch_models.py
  return ($LASTEXITCODE -eq 0)
}

function Get-FreeGB([string]$path) {
  try { $d = (Get-Item -LiteralPath $path).PSDrive; return [math]::Round((Get-PSDrive $d.Name).Free / 1GB, 1) } catch { return -1 }
}
function Test-PortFree([int]$port) {
  try { $l = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $port); $l.Start(); $l.Stop() } catch { return $false }
  try { $l = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Any, $port); $l.Start(); $l.Stop() } catch { return $false }
  return $true
}
function Get-FreePort([int]$start = 7860, [int]$count = 40) {
  for ($p = $start; $p -lt $start + $count; $p++) { if (Test-PortFree $p) { return $p } }
  throw "No free network port between $start and $($start + $count - 1)."
}

# ------------------------------------------------------------------ Docker
function Find-Docker {
  $c = Get-Command docker -ErrorAction SilentlyContinue
  if ($c) { return $c.Source }
  $p = Join-Path $env:ProgramFiles 'Docker\Docker\resources\bin\docker.exe'
  if (Test-Path $p) { $env:PATH = (Split-Path $p) + ';' + $env:PATH; return $p }
  return $null
}
function Get-DockerDesktopExe {
  $p = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
  if (Test-Path $p) { return $p }
  return $null
}
function Test-DockerEngine([string]$docker) {
  if (-not $docker) { return $false }
  & $docker info *> $null
  return ($LASTEXITCODE -eq 0)
}
# Starts Docker Desktop if the engine is down. Never runs in dry-run mode.
function Start-DockerEngine([string]$docker, [switch]$DryRun) {
  if (Test-DockerEngine $docker) { return $true }
  $dd = Get-DockerDesktopExe
  if ($DryRun) { Info "Dry run: Docker is not running. A real run would start Docker Desktop$(if (-not $dd) { ' (but Docker Desktop.exe was not found)' })."; return $false }
  if (-not $dd) { Fail 'Docker is installed but not running, and Docker Desktop.exe was not found.' 'Start Docker Desktop yourself, then try again.'; return $false }
  Info 'Docker is not running yet. Starting Docker Desktop (this can take 1-2 minutes)...'
  Start-Process $dd
  $t0 = Get-Date
  while (((Get-Date) - $t0).TotalSeconds -lt 300) {
    Start-Sleep -Seconds 3
    if (Test-DockerEngine $docker) { Write-Host ''; return $true }
    Write-Host -NoNewline ("`r  [ .. ] Waiting for Docker to start... {0:N0}s " -f ((Get-Date) - $t0).TotalSeconds)
  }
  Write-Host ''
  Fail 'Docker did not start within 5 minutes.' 'Open Docker Desktop, finish any prompts (license, WSL update, restart), then try again.'
  return $false
}

# ------------------------------------------------------------------ this folder's own container
# Every copy of this folder gets its OWN Docker container and Compose project, named
# after the folder plus a short fingerprint of its full path, for example
#   C:\WORLD_AI\repo      ->  abot-iris-repo-1f3a9c
#   C:\WORLD_AI_TEST\repo ->  abot-iris-repo-77b02e
# so SETUP/PLAY/STOP in one folder can never replace, stop or reuse a container that
# belongs to another folder (or one you started by hand, such as abot-world-iris).
function Get-RepoKey { return ((Resolve-Path -LiteralPath $script:Repo).Path.TrimEnd('\')).ToLowerInvariant() }
function Get-BaseInstanceName {
  $key = Get-RepoKey
  $sha = [Security.Cryptography.SHA1]::Create()
  $hash = (($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($key)) | ForEach-Object { $_.ToString('x2') }) -join '').Substring(0, 6)
  $slug = ((Split-Path -Leaf $key) -replace '[^a-z0-9]+', '-').Trim('-')
  if ($slug.Length -gt 20) { $slug = $slug.Substring(0, 20).Trim('-') }
  if (-not $slug) { $slug = 'world' }
  return "abot-iris-$slug-$hash"
}
# Who owns an existing container? Returns 'none', 'ours' or 'other'.
function Get-ContainerOwner([string]$docker, [string]$name) {
  if (-not (Test-DockerEngine $docker)) { return 'none' }
  # No double quotes in the template: Windows PowerShell 5.1 mangles them for native commands.
  $raw = & $docker inspect --format '{{json .Config.Labels}}' $name 2>$null
  if ($LASTEXITCODE -ne 0) { return 'none' }
  $label = ''
  try { $labels = ("$raw" | ConvertFrom-Json); if ($labels) { $label = $labels.'io.abot.repo' } } catch { }
  if ("$label".Trim().ToLowerInvariant() -eq (Get-RepoKey)) { return 'ours' }
  return 'other'
}
function Read-Instance {
  if (-not (Test-Path -LiteralPath $script:InstFile)) { return $null }
  try { $i = Get-Content -Raw -LiteralPath $script:InstFile | ConvertFrom-Json } catch { return $null }
  if (-not $i -or -not $i.Container) { return $null }
  if ("$($i.RepoPath)".ToLowerInvariant() -ne (Get-RepoKey)) { $i | Add-Member -Force -NotePropertyName Moved -NotePropertyValue $true }
  return $i
}
function Write-Instance($inst) {
  $o = [ordered]@{ RepoPath = (Get-RepoKey); Container = $inst.Container; Project = $inst.Project
                   Port = [int]$inst.Port; Profile = "$($inst.Profile)"; Config = "$($inst.Config)"; Saved = (Get-Date).ToString('s') }
  ($o | ConvertTo-Json) | Set-Content -LiteralPath $script:InstFile -Encoding UTF8
}
# Picks this folder's container name. Reuses the saved one unless the folder was moved or
# copied; skips any name already used by a container from another folder (-2, -3, ...).
function Resolve-Instance([string]$docker) {
  $saved = Read-Instance
  if ($saved -and -not $saved.Moved -and (Get-ContainerOwner $docker $saved.Container) -ne 'other') { return $saved }
  $base = Get-BaseInstanceName
  for ($n = 1; $n -lt 50; $n++) {
    $name = if ($n -eq 1) { $base } else { "$base-$n" }
    if ((Get-ContainerOwner $docker $name) -ne 'other') {
      $port = 7860; $prof = 'auto'; $cfg = ''
      if ($saved -and $saved.Port) { $port = [int]$saved.Port }
      if ($saved -and $saved.Profile) { $prof = "$($saved.Profile)" }
      return [pscustomobject]@{ Container = $name; Project = $name; Port = $port; Profile = $prof; Config = $cfg
                                RepoPath = (Get-RepoKey); New = $true; WasMoved = [bool]($saved -and $saved.Moved) }
    }
  }
  throw 'Could not find a free container name for this folder.'
}
# Host port our container is published on right now (0 if not running).
function Get-ContainerPort([string]$docker, [string]$name) {
  $line = & $docker port $name 2233/tcp 2>$null | Select-Object -First 1
  if ($LASTEXITCODE -ne 0 -or -not $line) { return 0 }
  return [int](("$line" -split ':')[-1])
}
# Port for this run: ABOT_PORT if set, else 7860 (or the port this folder's running Iris
# already uses); moves to the next
# free port when another program (or another folder's container) already uses it.
function Select-Port([string]$docker, $inst) {
  $mine = 0
  if ((Get-ContainerOwner $docker $inst.Container) -eq 'ours') { $mine = Get-ContainerPort $docker $inst.Container }
  if ($env:ABOT_PORT) {
    $p = [int]$env:ABOT_PORT
    if ($p -eq $mine -or (Test-PortFree $p)) { return @($p, "set by ABOT_PORT") }
    throw "Port $p (from ABOT_PORT) is already used by another program. Pick another number or remove ABOT_PORT."
  }
  $want = 7860   # always try 7860 first, so the address stays the same whenever possible
  if ($want -eq $mine -and $mine -gt 0) { return @($want, 'already used by this folder''s Iris') }
  if (Test-PortFree $want) { return @($want, 'free') }
  $p = Get-FreePort 7860
  return @($p, "port $want is busy (another program or another Iris copy), so this folder uses $p")
}
function Set-ComposeEnv($inst, [string]$config, [int]$port, $gpu) {
  $env:ABOT_PROJECT   = $inst.Project
  $env:ABOT_CONTAINER = $inst.Container
  $env:ABOT_REPO_PATH = Get-RepoKey
  $env:ABOT_CONFIG    = $config
  $env:ABOT_PORT      = "$port"
  $env:ABOT_IMAGE     = $script:Image
  $env:ABOT_CKPT_VOLUME = $script:CkptVolume
  $env:ABOT_HF_VOLUME   = $script:HFVolume
  if ($gpu) { $env:CUDA_ID = "$($gpu.Index)" } elseif (-not $env:CUDA_ID) { $env:CUDA_ID = '0' }
}

# ------------------------------------------------------------------ leftovers / RAM cleanup
# Every Iris container on this PC: ones named abot-iris-* / abot-world-iris (any folder,
# START-WEB.bat, by hand) plus any container of the Iris image that runs web_client/app.py.
# Short-lived helper containers (model checks/downloads) are not matched.
function Get-IrisContainers([string]$docker) {
  $found = @()
  foreach ($pat in @('abot-iris-', 'abot-world-iris')) {
    $found += @(& $docker ps -a --filter "name=$pat" --format '{{.Names}}' 2>$null)
  }
  $rows = @(& $docker ps -a --no-trunc --filter "ancestor=$($script:Image)" --format '{{.Names}}|{{.Command}}' 2>$null)
  foreach ($row in $rows) {
    $parts = "$row" -split '\|', 2
    if ($parts.Count -eq 2 -and $parts[1] -match 'app\.py') { $found += $parts[0] }
  }
  return @($found | ForEach-Object { "$_".Trim() } | Where-Object { $_ } | Sort-Object -Unique)
}
# Gives the Docker/WSL VM's file cache back (harmless; it refills on demand) so the next
# model load starts with as much free RAM as possible.
function Clear-WslPageCache {
  try { & wsl.exe -d docker-desktop -u root sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' *> $null } catch { }
}
function Get-WslMemoryLine {
  try {
    $raw = & wsl.exe -d docker-desktop -u root free -m 2>$null
    $mem = @($raw | Where-Object { $_ -match '^Mem:' })[0] -split '\s+'
    $swp = @($raw | Where-Object { $_ -match '^Swap:' })[0] -split '\s+'
    if ($mem.Count -ge 7) { return ("Docker/WSL RAM: {0:N1} GB free of {1:N1} GB, swap used {2:N1} GB" -f ([int]$mem[6] / 1024), ([int]$mem[1] / 1024), ([int]$swp[2] / 1024)) }
  } catch { }
  return ''
}
# Stops and removes leftover Iris containers so none of them keeps holding RAM, swap,
# VRAM or the port. -Keep names one container to leave alone. Returns the removed names.
function Clear-IrisLeftovers([string]$docker, [string]$Keep = '', [switch]$DryRun) {
  $removed = @()
  foreach ($name in (Get-IrisContainers $docker)) {
    if ($Keep -and $name -eq $Keep) { continue }
    if ($DryRun) { Info "Dry run: would stop and remove leftover Iris container $name"; $removed += $name; continue }
    Info "Removing leftover Iris container $name (frees its RAM, swap and GPU memory)"
    & $docker stop -t 30 $name *> $null
    & $docker rm -f $name *> $null
    $removed += $name
  }
  if (-not $DryRun) { Clear-WslPageCache }
  return $removed
}

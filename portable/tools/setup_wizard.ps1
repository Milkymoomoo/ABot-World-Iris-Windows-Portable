<#
  ABot-World Iris - SETUP.bat wizard (Docker only). Plain-English, step by step.
    -Yes        accept every default answer (no questions)
    -NoModels   skip the ~28 GB checkpoint download
    -NoWsl      do not offer the WSL memory setting
    -NoLaunch   do not offer to start PLAY.bat at the end
    -DryRun     check everything and show what would happen, but change nothing:
                no install, no Docker start, no image pull, no download, no files written
#>
param([switch]$Yes, [switch]$NoModels, [switch]$NoWsl, [switch]$NoLaunch, [switch]$DryRun, [string]$Preset = 'auto')
$ErrorActionPreference = 'Continue'   # docker.exe calls report errors through exit codes
$ProgressPreference = 'SilentlyContinue'
. (Join-Path $PSScriptRoot 'common.ps1')
$script:AssumeYes = [bool]$Yes
$Host.UI.RawUI.WindowTitle = 'ABot-World Iris - Setup'

Write-Host ''
Write-Host '  ABot-World Iris - one-time setup' -ForegroundColor White
Write-Host '  Iris runs inside Docker Desktop, using the official Linux image (the fastest setup).'
Write-Host '  Everything Iris needs is kept in this folder. Nothing else on your PC is changed,'
Write-Host '  and any other Iris copies or Docker containers you already have are left alone.'
if ($DryRun) { Write-Host '  DRY RUN: checking only. Nothing will be installed, started, downloaded or saved.' -ForegroundColor Yellow }

# ------------------------------------------------------------------ 1
Banner 'STEP 1/6' 'Checking your PC' 'Looking for an NVIDIA graphics card and picking the best quality setting for it.'
$gpu = Get-GpuInfo
if (-not $gpu) {
  Fail 'No NVIDIA graphics card found (nvidia-smi is missing).' 'Install the latest NVIDIA driver from https://www.nvidia.com/Download/index.aspx, restart, then run SETUP.bat again.'
  exit 1
}
Ok "Graphics card: $($gpu.Name), $([math]::Round($gpu.MemMiB/1024)) GB video memory, driver $($gpu.Driver)"
if ($gpu.DriverMajor -lt 570) { Warn "Driver $($gpu.Driver) is old. The Iris image needs driver 570 or newer - please update it from nvidia.com." }
try { $sel = Select-Profile $gpu $Preset } catch { Fail $_.Exception.Message ''; exit 1 }
Ok "Quality setting: $($sel[1])"
Info "Settings file: $($sel[0])"
if ($sel[0] -eq $AuthorCfg) { Info 'This is the author''s tested default for 16 GB RTX 50-series cards (RTX 5070 Ti 16 GB).' }
$free = Get-FreeGB $Repo
if ($free -ge 0) {
  if ($free -lt 50) { Warn "Only $free GB free on this drive. Docker keeps the Iris image (~15 GB) and the model files (~28 GB) on its own disk (usually C:)." }
  else { Ok "Free space on this drive: $free GB" }
}

# ------------------------------------------------------------------ 2
Banner 'STEP 2/6' 'Docker Desktop' "Docker Desktop runs Iris's Linux container on Windows (through WSL2)."
$docker = Find-Docker
if (-not $docker) {
  Fail 'Docker Desktop is not installed.' 'Install it from https://www.docker.com/products/docker-desktop/ then run SETUP.bat again.'
  $winget = Get-Command winget -ErrorAction SilentlyContinue
  if ($DryRun) { Info "Dry run: a real run would offer to install Docker Desktop$(if ($winget) { ' with winget' })."; exit 0 }
  if ($winget -and (Ask-YesNo 'Install Docker Desktop now with winget? (Windows asks for admin approval; restart afterwards)' $false)) {
    & winget install -e --id Docker.DockerDesktop --accept-package-agreements --accept-source-agreements
    Warn 'When the install finishes: restart your PC, open Docker Desktop once and accept its terms, then run SETUP.bat again.'
  }
  exit 2
}
Ok "Docker is installed: $docker"
if (-not (Start-DockerEngine $docker -DryRun:$DryRun)) {
  if ($DryRun) { $engine = $false } else { exit 2 }
} else { $engine = $true; Ok 'Docker is running.' }
if ($engine) {
  & $docker compose version *> $null
  if ($LASTEXITCODE -ne 0) { Fail 'Docker Compose is missing.' 'Update Docker Desktop to the latest version.'; exit 2 }
}

# ------------------------------------------------------------------ 3
Banner 'STEP 3/6' 'Memory and disk setting (optional)' "Docker on Windows can hold on to RAM and disk space after Iris stops. Two settings in your`n.wslconfig file fix that: autoMemoryReclaim=dropcache gives unused RAM back to Windows, and`nsparseVhd=true lets Docker's virtual disk (docker_data.vhdx) shrink again instead of creeping up`nevery run. If you have no limit yet, it also caps Docker at about 60% of your RAM. A backup is made first."
$wslcfg = Join-Path $env:USERPROFILE '.wslconfig'
$hasDrop = (Test-Path $wslcfg) -and (Select-String -Path $wslcfg -Pattern '^\s*autoMemoryReclaim\s*=\s*dropcache' -Quiet)
$hasSparse = (Test-Path $wslcfg) -and (Select-String -Path $wslcfg -Pattern '^\s*sparseVhd\s*=\s*true' -Quiet)
if ($hasDrop -and $hasSparse) { Ok 'Already set in .wslconfig (RAM and disk space go back to Windows).' }
elseif ($NoWsl) { Info 'Skipped (you asked).' }
elseif ($DryRun) { Info 'Dry run: a real run would offer to add autoMemoryReclaim=dropcache (RAM) and sparseVhd=true (disk space) to .wslconfig, so Docker gives unused RAM and disk space back to Windows.' }
elseif (Ask-YesNo 'Add these settings now? (takes effect after Docker Desktop or the PC restarts)' $true) {
  & (Join-Path $Portable 'docker\configure_wsl.ps1') -Yes
} else { Info 'Skipped. You can run portable\docker\configure_wsl.ps1 later.' }

# ------------------------------------------------------------------ 4
Banner 'STEP 4/6' "Getting the Iris image ($Image)" 'First time only: about 15 GB. Later runs reuse it. If it stops, run SETUP.bat again - it resumes.'
if (-not $engine) { Info 'Dry run: a real run would download the image here if it is missing.' }
else {
  & $docker image inspect $Image *> $null
  if ($LASTEXITCODE -eq 0) { Ok 'Image is already on this PC.' }
  elseif ($DryRun) { Info 'Dry run: the image is missing; a real run would download it now.' }
  else {
    & $docker pull $Image
    if ($LASTEXITCODE -ne 0) { Fail 'The image download failed.' 'Check your internet connection and the free space in Docker Desktop, then run SETUP.bat again.'; exit 3 }
    Ok 'Image downloaded.'
  }
}

# ------------------------------------------------------------------ 5
Banner 'STEP 5/6' 'Model files' ("Iris needs about 28 GB of model files. They are kept in a fast Linux Docker volume called`n" +
  "'$CkptVolume' instead of a Windows folder: Iris reads the 11 GB text encoder straight from disk`n" +
  "while you play, and doing that through a Windows folder is very slow and can freeze the PC.`n" +
  "Every copy of this folder shares the same volume, so the models are only downloaded once.")
$missing = @()
if (-not $engine) {
  $local = Get-MissingCheckpoints
  Info "Dry run: Docker is not running, so the '$CkptVolume' volume cannot be checked right now."
  if ($local.Count -eq 0) { Info 'This folder''s checkpoints\ has a full copy that a real run could import into the volume.' }
} else {
  if (-not (Ensure-DockerVolumes $docker -DryRun:$DryRun)) { exit 4 }
  $missing = Get-VolumeMissingCheckpoints $docker
  if ($null -eq $missing) {
    if ($DryRun) { Info 'Dry run: the volume can be checked once the Iris image is on this PC.'; $missing = @() }
    else { Fail 'Could not look inside the model volume.' 'Make sure Docker Desktop is running, then run SETUP.bat again.'; exit 4 }
  }
  if ($missing.Count -eq 0 -and (Test-DockerVolume $docker $CkptVolume)) { Ok "All model files are already in the '$CkptVolume' volume - nothing to download." }
  elseif ($missing.Count -gt 0) {
    Info ("Missing in the volume: " + ($missing -join ', '))
    $local = Get-MissingCheckpoints
    $canImport = @($missing | Where-Object { $local -notcontains $_.Replace('/', '\') })
    if ($NoModels) { Warn 'Skipped (you asked). PLAY.bat will not start until the model files are there.' }
    elseif ($DryRun) {
      if ($canImport.Count -gt 0) { Info "Dry run: a real run would offer to copy $($canImport.Count) file(s) from this folder's checkpoints\ into the volume." }
      Info 'Dry run: a real run would download whatever is still missing straight into the volume.'
    } else {
      if ($canImport.Count -gt 0 -and (Ask-YesNo "This folder's checkpoints\ already has $($canImport.Count) of them. Copy those into the fast volume instead of downloading? (one time, 5-15 minutes)" $true)) {
        if (-not (Import-CheckpointsToVolume $docker $canImport)) { Warn 'Copying stopped early. Anything still missing will be downloaded instead.' }
      }
      $missing = Get-VolumeMissingCheckpoints $docker
      if ($missing.Count -gt 0) {
        Info "Downloading straight into the '$CkptVolume' volume (resumable; nothing is installed on Windows)..."
        [void](Invoke-VolumeDownload $docker)
        $missing = Get-VolumeMissingCheckpoints $docker
      }
      if ($missing.Count -gt 0) { Fail ("Still missing: " + ($missing -join ', ')) 'Run SETUP.bat again to resume. Behind a firewall? Set HF_ENDPOINT to a mirror first.'; exit 4 }
      Ok "All model files are in the '$CkptVolume' volume."
    }
  }
}

# ------------------------------------------------------------------ 6
Banner 'STEP 6/6' 'Saving this folder''s settings' "This folder gets its own Iris container, so it never touches other copies of Iris`nor containers you started yourself (for example abot-world-iris)."
$inst = Resolve-Instance $(if ($engine) { $docker } else { '' })
if ($inst.WasMoved) { Info 'This folder was moved or copied, so it gets its own new container name.' }
$inst.Profile = $Preset; $inst.Config = $sel[0]
if ($engine) { $pp = Select-Port $docker $inst } else { $pp = @($(if (Test-PortFree $inst.Port) { $inst.Port } else { Get-FreePort 7860 }), 'checked on this PC') }
$inst.Port = $pp[0]
Ok "Container name : $($inst.Container)"
Ok "Web address    : http://localhost:$($inst.Port)  ($($pp[1]))"
if ($DryRun) { Info "Dry run: would save these to portable\instance.json" }
else { Write-Instance $inst; Ok 'Saved to portable\instance.json' }

Write-Host ''
if ($DryRun) { Write-Host '  Dry run finished: nothing was changed. Run SETUP.bat without dryrun to set Iris up for real.' -ForegroundColor Yellow; exit 0 }
Write-Host '  All set! To play: double-click PLAY.bat. To stop Iris and free the GPU: double-click STOP.bat.' -ForegroundColor Green
Write-Host '  The first start takes a few minutes while the model loads onto the graphics card.'
Write-Host '  Controls: WASD to move, IJKL or the arrow keys to look, type a prompt to change the scene.'
if ($DryRun -or $NoLaunch -or @($missing).Count -gt 0) { exit 0 }
if (Ask-YesNo 'Start Iris now?' $true) {
  & (Join-Path $PSScriptRoot 'play.ps1')
  exit $LASTEXITCODE
}
exit 0

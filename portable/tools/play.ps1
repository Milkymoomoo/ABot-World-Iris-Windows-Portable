<#
  ABot-World Iris - PLAY.bat (Docker only).
  Starts THIS folder's Iris container, waits until the web page really answers, then opens
  your browser at http://localhost:<port>.
    -Preset     auto | 480p | 576p | 720p | bf16 | int8 | nvfp4 | path\to.yaml  (default: what SETUP chose)
    -NoBrowser  do not open the browser
    -DryRun     show what would happen; does not start Docker or any container, writes nothing
    -TimeoutMin how long to wait for the first start (default 20 minutes)
#>
param([string]$Preset = '', [switch]$NoBrowser, [switch]$DryRun, [int]$TimeoutMin = 20)
$ErrorActionPreference = 'Continue'   # docker.exe calls report errors through exit codes
$ProgressPreference = 'SilentlyContinue'
. (Join-Path $PSScriptRoot 'common.ps1')
$Host.UI.RawUI.WindowTitle = 'ABot-World Iris - Play'

Write-Host ''
Write-Host '  ABot-World Iris - starting' -ForegroundColor White
if ($DryRun) { Write-Host '  DRY RUN: nothing will be started or saved.' -ForegroundColor Yellow }

if (-not (Test-Path -LiteralPath $InstFile)) {
  Fail 'Iris is not set up in this folder yet.' 'Double-click SETUP.bat first.'
  exit 1
}
$docker = Find-Docker
if (-not $docker) { Fail 'Docker Desktop is not installed.' 'Run SETUP.bat - it explains how to install it.'; exit 2 }
if (-not (Start-DockerEngine $docker -DryRun:$DryRun)) { if ($DryRun) { $engine = $false } else { exit 2 } } else { $engine = $true }
$probe = if ($engine) { $docker } else { '' }

if ($engine) {
  if (-not (Ensure-DockerVolumes $docker -DryRun:$DryRun)) { exit 4 }
  $missing = Get-VolumeMissingCheckpoints $docker
  if ($null -eq $missing) { Fail "Could not look inside the '$CkptVolume' model volume (is the Iris image missing?)." 'Run SETUP.bat again.'; exit 4 }
  if ($missing.Count -gt 0) { Fail ("Model files are missing in the '$CkptVolume' volume: " + ($missing -join ', ')) 'Run SETUP.bat again to download them.'; exit 4 }
  Ok "Model files found in the fast Linux volume '$CkptVolume'."
}

$inst = Resolve-Instance $probe
if ($inst.WasMoved) { Info 'This folder was moved or copied, so it gets its own new Iris container.' }
$gpu = Get-GpuInfo
$want = if ($Preset) { $Preset } elseif ($inst.Profile) { "$($inst.Profile)" } else { 'auto' }
try { $sel = Select-Profile $gpu $want } catch { Fail $_.Exception.Message ''; exit 5 }
try {
  if ($engine) { $pp = Select-Port $docker $inst }
  else { $pp = @($(if (Test-PortFree $inst.Port) { [int]$inst.Port } else { Get-FreePort 7860 }), 'checked on this PC') }
} catch { Fail $_.Exception.Message 'Close the program using that port, or set ABOT_PORT to a free number.'; exit 6 }
$port = [int]$pp[0]
$url = "http://localhost:$port/"
if ($gpu) { Info "Graphics card : $($gpu.Name) ($([math]::Round($gpu.MemMiB/1024)) GB)" }
Info "Quality       : $($sel[1])"
Info "Settings file : $($sel[0])"
Info "Container     : $($inst.Container)  (this folder only)"
Info "Web address   : $url  ($($pp[1]))"
Set-ComposeEnv $inst $sel[0] $port $gpu

if ($DryRun) {
  Info "Dry run: would run 'docker compose -p $($inst.Project) up -d' for this folder only, wait for $url, then open the browser."
  if ($engine) {
    & $docker compose -f $Compose -p $inst.Project config --quiet
    if ($LASTEXITCODE -eq 0) { Ok 'Docker Compose settings are valid.' } else { Fail 'Docker Compose settings are invalid (see above).' ''; exit 6 }
  }
  exit 0
}

$inst.Port = $port; $inst.Config = $sel[0]; if ($Preset) { $inst.Profile = $Preset }
Write-Instance $inst

# Already running with the same settings? Then just open the page.
$running = (& $docker inspect -f '{{.State.Running}}' $inst.Container 2>$null)
$sameCfg = (& $docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' $inst.Container 2>$null) -contains "ABOTWORLD_CONFIG=$($sel[0])"
if ($running -eq 'true' -and $sameCfg -and (Get-ContainerPort $docker $inst.Container) -eq $port) {
  # Keep the healthy one, but clear any other Iris leftovers that would hold RAM/VRAM.
  $null = Clear-IrisLeftovers $docker -Keep $inst.Container
  Ok 'Iris is already running for this folder.'
} else {
  Banner 'PLAY' 'Starting Iris' 'Clearing any leftover Iris containers (they hold RAM, swap and GPU memory), then starting a fresh one.'
  $old = @(Clear-IrisLeftovers $docker)
  if ($old.Count -gt 0) { Ok ("Removed {0} leftover Iris container(s): {1}" -f $old.Count, ($old -join ', ')) } else { Ok 'No leftover Iris containers.' }
  $memLine = Get-WslMemoryLine
  if ($memLine) { Info $memLine }
  & $docker compose -f $Compose -p $inst.Project up -d --remove-orphans --force-recreate
  if ($LASTEXITCODE -ne 0) { Fail 'Docker could not start Iris (see the message above).' 'If it mentions memory or shm, lower shm_size in portable\docker\docker-compose.yml. Then run PLAY.bat again.'; exit 6 }
}

# Wait until the web page answers, with a live one-line status.
$t0 = Get-Date
$lastLog = ''
$tick = 0
while ($true) {
  $el = (Get-Date) - $t0
  if ($el.TotalMinutes -ge $TimeoutMin) {
    Write-Host ''
    Fail "Iris did not answer within $TimeoutMin minutes." 'Check the last log lines below. Run PLAY.bat again, or STOP.bat and then PLAY.bat.'
    & $docker logs --tail 40 $inst.Container
    exit 7
  }
  try {
    $r = Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 3 -ErrorAction Stop
    if ($r.StatusCode -ge 200 -and $r.StatusCode -lt 500) { break }
  } catch { }
  if ($tick % 2 -eq 0) {
    $state = (& $docker inspect -f '{{.State.Status}}' $inst.Container 2>$null)
    if ($state -ne 'running') {
      Write-Host ''
      Fail "Iris stopped while starting (container status: $state)." 'The last log lines are below. Fix the problem they mention, then run PLAY.bat again.'
      & $docker logs --tail 60 $inst.Container
      exit 8
    }
    $raw = (& $docker logs --tail 3 $inst.Container 2>&1 | Out-String)
    $parts = @($raw -split "[`r`n]+" | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    if ($parts.Count -gt 0) { $lastLog = $parts[-1] }
  }
  $msg = $lastLog; if ($msg.Length -gt 52) { $msg = $msg.Substring(0, 49) + '...' }
  $line = "  [ .. ] Loading Iris {0:mm\:ss}  |  {1}" -f $el, $msg
  Write-Host -NoNewline ("`r" + $line.PadRight(100).Substring(0, 100))
  $tick++
  Start-Sleep -Seconds 2
}
Write-Host ''
Ok "Iris is ready: $url"
if (-not $NoBrowser) { Start-Process $url; Ok 'Opened it in your web browser.' }
Write-Host ''
Write-Host '  Iris keeps running after you close this window. Double-click STOP.bat to stop it and free the GPU.'
exit 0

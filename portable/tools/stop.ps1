<#
  ABot-World Iris - STOP.bat. Stops and removes this folder's Iris container with
  `docker compose down --remove-orphans`, then also clears any other leftover Iris
  container on this PC (abot-iris-*, abot-world-iris, or the Iris image running
  web_client/app.py), so nothing keeps holding RAM, swap or GPU memory.
  PLAY.bat always creates a fresh container again.
    -Remove   accepted for compatibility (containers are always removed now)
    -DryRun   show what would happen without stopping anything
#>
param([switch]$Remove, [switch]$DryRun)
$ErrorActionPreference = 'Continue'   # docker.exe calls report errors through exit codes
. (Join-Path $PSScriptRoot 'common.ps1')
$docker = Find-Docker
if (-not $docker -or -not (Test-DockerEngine $docker)) { Ok 'Docker is not running, so Iris is already stopped.'; exit 0 }

$inst = Read-Instance
if ($inst -and -not $inst.Moved) {
  $owner = Get-ContainerOwner $docker $inst.Container
  if ($DryRun) {
    Info "Dry run: would run 'docker compose -p $($inst.Project) down --remove-orphans' (container: $($inst.Container), $owner)."
  } elseif ($owner -ne 'other') {
    Info "Stopping and removing $($inst.Container) ..."
    $cfg = if ($inst.Config) { "$($inst.Config)" } else { $script:AuthorCfg }
    $port = if ($inst.Port) { [int]$inst.Port } else { 7860 }
    Set-ComposeEnv $inst $cfg $port $null
    & $docker compose -f $Compose -p $inst.Project down --remove-orphans --timeout 30 *> $null
    if ($LASTEXITCODE -ne 0 -and $owner -eq 'ours') {
      # Fallback if Compose could not read its settings: remove the container directly.
      & $docker stop -t 30 $inst.Container *> $null
      & $docker rm -f $inst.Container *> $null
    }
  }
}

$old = @(Clear-IrisLeftovers $docker -DryRun:$DryRun)
if ($DryRun) { exit 0 }
if ($old.Count -gt 0) { Ok ("Also removed leftover Iris container(s): {0}" -f ($old -join ', ')) }
$memLine = Get-WslMemoryLine
if ($memLine) { Info $memLine }
Ok 'Iris stopped. The GPU, RAM and swap it used are free again. Double-click PLAY.bat to play again.'
exit 0
